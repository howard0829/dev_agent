"""세션 기록(트랜스크립트)을 클라 PC로 복제한다 — Phase 1 동기화.

설계: docs/design/client-owned-transcript.html §05·§06·§07 (D1·D3·D4·D5·D12·D13).

세션 기록의 **보존본은 클라에 둔다.** 서버 파일은 연결 동안의 작업 사본이고 연결이 끝나면
`Session.release()`가 지금처럼 지운다. 이 모듈은 그 사이에 늘어난 줄을 클라로 옮긴다.

- **파일에서 읽는다(D1).** SDK 스트림을 가로채지 않는다 — 실행 중인 턴의 경로에 아무것도
  끼우지 않으므로 턴 종료가 늦어지지 않고, SDK stdout 프레임 상한을 두 번 지나지도 않는다.
- **바이트 오프셋으로 이어 붙인다(D4).** 조각마다 서버 파일의 시작 위치를 싣고, 클라는 자기
  끝과 같을 때만 적용한다. 중복은 무시되고 빈틈은 클라가 알려 그 지점부터 다시 보낸다.
- **줄은 불투명 문자열이다(D3).** 개행으로 끝난 줄만 UTF-8로 풀어 그대로 싣는다 — 클라가 그
  문자열에 개행을 붙여 쓰면 서버 파일과 바이트 단위로 같다. 파싱하지 않는다.
- **확인응답 대기표는 브리지와 따로다(D5).** `bridge.request()`에 태우면 `_end_gate`가 "진행
  중인 위임 왕복"으로 오인하고 타임아웃 시 `tool_cancel`이 나간다. 전송만 `bridge.send()`.
- **턴 도중에도 일정 간격으로 보낸다(D13).** 끊김은 대부분 턴 도중에 일어나고, 끊기면 그 뒤로는
  아무것도 보낼 수 없다. CLI는 턴 도중 메시지 단위로 파일에 덧붙인다(실측 S12). 턴 도중에는
  commit을 보내지 않는다 — 턴 경계는 종료 동기화만 정한다.
- **턴 종료 통지를 기다리게 하지 않는다(D12).** handler의 `run_task` 완료 콜백에서 예약만 하고
  별도 태스크로 돈다. 예외는 밖으로 내지 않는다 — 실패는 다음 동기화가 같은 자리에서 다시 한다.

⚠ 로그에 줄 본문을 남기지 않는다(설계 §10 P4) — 세션 id·오프셋·바이트 수·사유만.
⚠ 모듈 수준 가변 상태 없음 — `Session`이 하나씩 소유한다.
"""

from __future__ import annotations

import asyncio
import glob
import logging
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import config
from .protocol import MessageType as MT
from .transcript_restore import line_ok

if TYPE_CHECKING:
    from .ws.session import Session

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 1
# 클라가 경로 성분으로 쓰므로 서버가 보낼 때도 같은 규칙으로 거른다(클라도 다시 검사한다, 설계 §08).
_SUBPATH_PART = re.compile(r"[A-Za-z0-9._-]+")      # fullmatch로만 — `$`는 끝 개행을 통과시킨다
_SUBPATH_MAX_DEPTH = 4
# gap 응답을 받고 같은 파일을 다시 맞추는 횟수 상한(한 번의 동기화 안에서).
_GAP_RETRIES = 3


def handshake_fields() -> dict | None:
    """`session_init.transcript` — 노브가 꺼져 있으면 키 자체를 넣지 않는다(D9)."""
    if not config.TRANSCRIPT_SYNC:
        return None
    fields = {
        "sync": PROTOCOL_VERSION,
        "chunk_bytes": config.TRANSCRIPT_CHUNK_BYTES,
        "max_line_bytes": config.TRANSCRIPT_MAX_LINE_BYTES,
        "max_restore_bytes": config.TRANSCRIPT_RESTORE_MAX_BYTES,
        "live_interval": config.TRANSCRIPT_LIVE_INTERVAL,
    }
    from .transcript_restore import restore_available
    if config.TRANSCRIPT_RESTORE and restore_available():
        fields["restore"] = PROTOCOL_VERSION
        fields["auto_continue"] = bool(config.TRANSCRIPT_AUTO_CONTINUE)
    return fields


def client_supports(meta: dict | None) -> bool:
    """`workspace_metadata.transcript.sync`가 1 이상인가. 없으면 구버전이거나 사용자가 껐다."""
    t = (meta or {}).get("transcript")
    if not isinstance(t, dict):
        return False
    v = t.get("sync")
    return isinstance(v, int) and not isinstance(v, bool) and v >= PROTOCOL_VERSION


def client_restores(meta: dict | None) -> bool:
    """`workspace_metadata.transcript.restore`가 1 이상인가 — 이 클라가 재접속 때 기록을 올려 복원하는가."""
    t = (meta or {}).get("transcript")
    v = t.get("restore") if isinstance(t, dict) else None
    return isinstance(v, int) and not isinstance(v, bool) and v >= PROTOCOL_VERSION


def _mb(n: int) -> str:
    return f"{n / (1024 * 1024):.1f}MB"


@dataclass(frozen=True)
class _File:
    sid: str
    subpath: str          # 메인 기록·별도 세션 파일이면 "" · 스풀 아래 서브에이전트면 "subagents/agent-x"
    path: str
    size: int             # 발견 시점의 크기 — 이번 동기화는 여기까지만 읽는다


class _AckTimeout(Exception):
    pass


class _Closed(Exception):
    pass


def _discover(session: "Session", sids: set[str]) -> list[_File]:
    """동기화 대상 파일과 크기 스냅샷. ⚠ 블로킹 IO — `to_thread`에서 부른다."""
    files: list[_File] = []
    for path in session.transcript_paths(sids):
        if not path.endswith(".jsonl"):
            continue
        try:
            files.append(_File(os.path.basename(path)[:-len(".jsonl")], "", path,
                               os.path.getsize(path)))
        except OSError:
            continue
    for spool in session.spool_dirs(sids):
        sid = os.path.basename(spool)
        for path in glob.glob(os.path.join(glob.escape(spool), "subagents", "**", "*.jsonl"),
                              recursive=True):
            if os.path.islink(path):
                continue
            rel = os.path.relpath(path, spool)[:-len(".jsonl")].replace(os.sep, "/")
            parts = rel.split("/")
            if (len(parts) > _SUBPATH_MAX_DEPTH
                    or any(p in (".", "..") or not _SUBPATH_PART.fullmatch(p) for p in parts)):
                logger.warning("세션 기록 동기화 — 경로 형식이 맞지 않아 건너뜀: %s", rel)
                continue
            try:
                files.append(_File(sid, rel, path, os.path.getsize(path)))
            except OSError:
                continue
    return files


def _read_chunk(path: str, start: int, end: int, chunk_bytes: int,
                max_line: int) -> tuple[list[str], int, str]:
    """`start`부터 `end`(스냅샷)까지 **개행으로 끝난 줄만** 읽어 한 조각을 만든다.

    반환: (줄들, 다음 오프셋, 오류). 오류는 "" · "line_too_large" · "read_error" · "line_invalid".
    `line_invalid` — 복원이 거절할 줄(JSON 객체가 아니거나 `type`이 없다). 여기서 멈춰야 commit의 `restorable`이
    사실과 맞는다(복원 검사 `transcript_restore.line_ok`와 한 세트).
    오류 줄 앞에 모은 정상 줄이 있으면 **그것을 먼저 돌려준다** — 오류는 다음 호출이 그 줄에서
    시작할 때 보고된다(앞의 정상 줄까지 버리면 멈춘 지점이 실제보다 앞당겨진다).
    ⚠ 블로킹 IO — `to_thread`에서 부른다.
    """
    lines: list[str] = []
    pos = start
    total = 0
    with open(path, "rb") as fh:
        fh.seek(start)
        while pos < end:
            raw = fh.readline(max_line + 2)
            if not raw:
                break
            if pos + len(raw) > end:
                break
            if not raw.endswith(b"\n"):
                if len(raw) > max_line:
                    return (lines, pos, "") if lines else ([], pos, "line_too_large")
                break
            body = raw[:-1]
            if len(body) > max_line:
                return (lines, pos, "") if lines else ([], pos, "line_too_large")
            if lines and total + len(raw) > chunk_bytes:
                break
            try:
                text = body.decode("utf-8")
            except UnicodeDecodeError:
                return (lines, pos, "") if lines else ([], pos, "read_error")
            if not line_ok(text):
                return (lines, pos, "") if lines else ([], pos, "line_invalid")
            lines.append(text)
            pos += len(raw)
            total += len(raw)
            if total >= chunk_bytes:
                break
    return lines, pos, ""


class TranscriptSync:
    """한 연결의 세션 기록 동기화. `Session`이 소유하고, 수신 루프와 같은 루프에서만 쓴다."""

    def __init__(self, session: "Session"):
        self.session = session
        self.offsets: dict[tuple[str, str], int] = {}
        self._stopped: dict[tuple[str, str], str] = {}
        self._paused: set[tuple[str, str]] = set()
        self._excluded: set[str] = set()
        self._waiters: dict[str, asyncio.Future] = {}
        self._task: asyncio.Task | None = None
        self._live_task: asyncio.Task | None = None
        self._turn: object | None = None
        self._rerun = False
        self._pending_commit: tuple[int | None] | None = None
        self._client_ok = False
        self._client_restore = False
        self._restore_warned: dict[str, int] = {}
        self._seq = 0
        self.epoch = 0

    # ── 상태 ──
    def note_client_capabilities(self, meta: dict | None) -> None:
        self._client_ok = client_supports(meta)
        self._client_restore = client_restores(meta)

    @property
    def active(self) -> bool:
        bridge = self.session.bridge
        return (config.TRANSCRIPT_SYNC and self._client_ok
                and bridge is not None and not bridge.is_closed)

    # ── 예약 (모두 동기 — 기다리지 않는다) ──
    def start_live(self, turn: object = None) -> None:
        """턴 시작. `LIVE_INTERVAL`마다 늘어난 줄만 보낸다(commit 없음, D13).

        ⚠ 클라 광고(`_client_ok`)는 여기서 보지 않는다 — `workspace_metadata`는 접속 1~2초 뒤에
          오는데, 재접속 직후 곧바로 보낸 턴(끊김 직후 = D13이 가장 필요한 순간)이 그 사이에
          시작하면 턴 도중 동기화가 끝까지 없게 된다. 광고는 tick마다 본다.
        """
        self._turn = turn
        self._paused.clear()
        self.stop_live()
        bridge = self.session.bridge
        if (not config.TRANSCRIPT_SYNC or config.TRANSCRIPT_LIVE_INTERVAL <= 0
                or bridge is None or bridge.is_closed):
            return
        self._live_task = asyncio.get_running_loop().create_task(self._live_loop())

    def stop_live(self) -> None:
        if self._live_task is not None:
            self._live_task.cancel()
            self._live_task = None

    def on_turn_done(self, client_turn: int | None, epoch: int, turn: object = None) -> None:
        """handler `run_task`의 완료 콜백 — 정상·예외·취소·중지 어느 경로든 정확히 한 번.

        태스크가 **실제로 끝난 뒤**(aclose·종합 쿼리 완료 후)라 파일이 완결돼 있다.
        - 새로고침·연결 종료 뒤에 온 옛 턴의 콜백은 세대가 달라 **아무것도 하지 않는다** — 세대를
          먼저 본다(턴 도중 동기화를 멈추는 것도 세대 검사 뒤다).
        - 중지된 턴의 정리가 늦어 **다음 턴이 이미 시작했으면**(handler `_drain_retired`의 상한 초과)
          그 턴의 동기화를 멈추지 않고, 옛 번호의 commit도 보내지 않는다 — 그 commit은 다음 턴의
          진행분까지 committed로 올려 "commit 뒤의 바이트 = 중단된 턴"(복원 D14)을 깨뜨린다.
          그 구간은 다음 턴의 commit이 덮는다.
        """
        if epoch != self.epoch:
            return
        if turn is not None and turn is not self._turn:
            return
        self.stop_live()
        self._turn = None
        self.schedule(client_turn)

    def schedule(self, client_turn: int | None) -> None:
        """턴 종료 동기화 + commit 예약. 턴이 거절돼 파일이 그대로여도 commit은 나간다."""
        if not self.active:
            return
        self._pending_commit = (client_turn,)
        self._kick()

    def _kick(self) -> None:
        if self._task is not None and not self._task.done():
            self._rerun = True
            return
        self._task = asyncio.get_running_loop().create_task(self._drain())

    async def _live_loop(self) -> None:
        while True:
            await asyncio.sleep(config.TRANSCRIPT_LIVE_INTERVAL)
            bridge = self.session.bridge
            if bridge is None or bridge.is_closed:
                return
            if self.active:
                self._kick()

    # ── 수신 ──
    def resolve(self, payload: dict) -> bool:
        """handler가 `sdk_transcript_ack`에서 부른다. 짝이 없으면(지각·중복) 거짓."""
        fut = self._waiters.get(str((payload or {}).get("id", "")))
        if fut is None or fut.done():
            return False
        fut.set_result(payload)
        return True

    def seed(self, sid: str, size: int) -> None:
        """복원 직후 — 클라가 이미 가진 바이트까지를 확인된 오프셋으로 둔다(이어서 덧붙인다)."""
        self.offsets[(sid, "")] = size
        self._stopped.pop((sid, ""), None)
        self._paused.discard((sid, ""))

    # ── 정리 (동기 — 종료 경로에 await를 늘리지 않는다) ──
    def reset(self) -> None:
        """새로고침. 이전 대화의 파일은 더 보내지 않는다(회수 집합은 `release()`가 따로 쓴다)."""
        self._cancel_all()
        self._excluded |= set(self.session.sdk_session_ids)
        self.offsets.clear()
        self._stopped.clear()
        self._paused.clear()

    def close(self) -> None:
        """연결 종료 — handler `finally`에서 `release()` **전에** 부른다."""
        self._cancel_all()

    def _cancel_all(self) -> None:
        self.epoch += 1
        self.stop_live()
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._task = None
        self._rerun = False
        self._pending_commit = None
        for fut in self._waiters.values():
            if not fut.done():
                fut.cancel()
        self._waiters.clear()

    # ── 본체 ──
    async def _drain(self) -> None:
        while True:
            self._rerun = False
            commit, self._pending_commit = self._pending_commit, None
            try:
                await self._pass(commit)
            except asyncio.CancelledError:
                raise
            except _Closed:
                return
            except Exception:  # noqa: BLE001 — 턴의 동작을 바꾸지 않는다(G4). 원인은 남긴다
                logger.exception("세션 기록 동기화 실패 — 다음 동기화가 같은 자리에서 다시 한다")
            if not self._rerun and self._pending_commit is None:
                return

    async def _pass(self, commit: tuple[int | None] | None) -> None:
        sids = set(self.session.sdk_session_ids) - self._excluded
        main = self.session.sdk_session_id
        files = await asyncio.to_thread(_discover, self.session, sids)
        files.sort(key=lambda f: (f.sid != main, f.subpath != "", f.subpath))
        reason = ""
        sent = 0
        for f in files:
            key = (f.sid, f.subpath)
            if key in self._stopped:
                reason = reason or self._stopped[key]
                continue
            if key in self._paused:
                continue
            try:
                n, why = await self._sync_file(f)
            except _AckTimeout:
                reason = "ack_timeout"
                logger.warning("세션 기록 동기화 — 확인응답 없음(%.0fs). 오프셋을 두고 다음 동기화로 "
                               "미룬다 (세션 %s)", config.TRANSCRIPT_ACK_TIMEOUT, f.sid)
                break
            sent += n
            if why:
                reason = reason or why
        if sent:
            logger.info("세션 기록 동기화 — %d바이트 전송 (파일 %d개, %s)",
                        sent, len(files), "턴 종료" if commit else "턴 도중")
        if commit is None or not self.active:
            return
        main_size = self.offsets.get((main, ""), 0) if main else 0
        too_large = bool(main) and main_size > config.TRANSCRIPT_RESTORE_MAX_BYTES
        main_stopped = self._stopped.get((main, "")) if main else None
        main_missing = bool(main) and (main, "") not in self.offsets and not any(
            f.sid == main and f.subpath == "" for f in files)
        if main_missing:
            logger.warning("세션 기록 동기화 — 메인 세션의 기록 파일을 찾지 못했다(%s). CLI 기록 위치가 바뀌었는지 "
                           "확인할 것 — 이 대화는 복원할 수 없다 (세션 %s)", config.CLAUDE_CONFIG_DIR, main)
        await self.session.bridge.send(MT.SDK_TRANSCRIPT_COMMIT, {
            "client_turn": commit[0],
            "resume_session_id": main or "",
            "complete": not reason and not main_missing,
            "restorable": bool(main) and not too_large and not main_stopped and not main_missing,
            "reason": main_stopped or ("too_large" if too_large else "") or ("no_file" if main_missing else "")
                      or reason,
            "files": [{"session_id": sid, "subpath": sp, "size": off}
                      for (sid, sp), off in self.offsets.items() if sid not in self._excluded],
        })
        if main and not main_stopped and not main_missing:
            await self._note_restore_budget(main, main_size)

    async def _note_restore_budget(self, sid: str, size: int) -> None:
        """메인 기록이 복원 상한의 `TRANSCRIPT_RESTORE_WARN_PERCENT`% 이상이면 채팅에 알린다 — 대화마다 기준 도달 1회 · 상한 초과 1회.

        연결이 끝나면 서버의 대화는 사라지고(`Session.release`) 다시 이어지는 길은 클라가 올리는 복원뿐이다. 상한을 넘은 대화는 복원이
        거절되어 서버 재기동·재연결 뒤 새 대화로 시작된다 — 그 사실은 종전에는 재연결한 뒤에야 보였다. 이미지가 기록을 빨리 키운다
        (한 장 0.4~1.3MB 실측). 2026-11-17 사용자 지시.
        - 크기는 commit의 `restorable` 판정과 같은 값(확인된 메인 오프셋)이다. 클라(`restoreSource`)와 서버(`validate_begin`)의 상한도 같은 값을 본다.
        - 복원이 실제로 가능한 연결에서만 알린다 — 서버(노브 · SDK)와 클라가 모두 복원을 광고할 때. 아니면 "복원 상한"이 뜻이 없다.
        - 턴이 끝난 뒤 보내지만 확장은 끝난 턴 뒤의 `status_update`도 타임라인에 남긴다(`transcript-buffer.ts` `push`) — 클라 변경 없음.
        - 기록은 줄지 않으므로 같은 대화에 다시 알리지 않는다. 재연결해 복원한 대화는 새 연결에서 한 번 더 알린다(상태는 연결 단위).
        """
        limit, percent = config.TRANSCRIPT_RESTORE_MAX_BYTES, config.TRANSCRIPT_RESTORE_WARN_PERCENT
        if percent <= 0 or not self._client_restore or not config.TRANSCRIPT_RESTORE:
            return
        from .transcript_restore import restore_available
        if not restore_available():
            return
        level = 2 if size > limit else 1 if size * 100 >= limit * percent else 0
        if level <= self._restore_warned.get(sid, 0):
            return
        self._restore_warned[sid] = level
        used = size * 100 // limit
        logger.warning("세션 기록이 복원 상한의 %d%% — %d / %d바이트(안내 기준 %d%%, 세션 %s)", used, size, limit, percent, sid)
        if level == 2:
            message = (f"이 대화의 세션 기록이 복원 상한({_mb(limit)})을 넘었습니다({_mb(size)}). 지금부터 연결이 끊겼다 다시 이어지면"
                       f"(서버 재기동 포함) 이 대화의 맥락을 복원할 수 없어 새 대화로 시작됩니다 — 이어갈 내용을 정리해 새 대화로 옮기세요.")
        else:
            message = (f"이 대화의 세션 기록이 복원 상한의 {used}%입니다({_mb(size)} / {_mb(limit)}). 상한을 넘으면 연결이 끊겼다 다시 "
                       f"이어질 때(서버 재기동 포함) 이 대화의 맥락을 복원할 수 없어 새 대화로 시작됩니다 — 이미지와 큰 도구 결과가 "
                       f"기록을 빨리 키웁니다. 길어질 작업이면 여기까지를 정리해 새 대화에서 이어가세요.")
        await self.session.bridge.send(MT.STATUS_UPDATE, {"message": message})

    async def _sync_file(self, f: _File) -> tuple[int, str]:
        """한 파일을 스냅샷 크기까지 보낸다. 반환: (보낸 바이트, 멈춘 사유)."""
        key = (f.sid, f.subpath)
        off = self.offsets.get(key, 0)
        replace = False
        if f.size < off:
            logger.info("세션 기록이 줄었다 — 처음부터 다시 보낸다 (세션 %s, %d → %d바이트)",
                        f.sid, off, f.size)
            off, replace = 0, True
        sent = 0
        gaps = 0
        while off < f.size:
            lines, nxt, err = await asyncio.to_thread(
                _read_chunk, f.path, off, f.size,
                config.TRANSCRIPT_CHUNK_BYTES, config.TRANSCRIPT_MAX_LINE_BYTES)
            if err:
                return sent, self._stop(key, err)
            if not lines:
                break
            ack = await self._send_append(f, off, nxt, replace, lines)
            synced = ack.get("synced_offset")
            synced = synced if isinstance(synced, int) and not isinstance(synced, bool) else None
            if ack.get("ok"):
                sent += nxt - off
                off = synced if synced is not None else nxt
                self.offsets[key] = off
                replace = False
                continue
            why = str(ack.get("reason") or "invalid")
            if why == "disabled":
                self._paused.add(key)
                logger.info("세션 기록 동기화 — 클라가 지금 이 대화를 저장하지 않는다. 다음 턴까지 쉰다 (세션 %s)", f.sid)
                return sent, ""
            if why == "gap" and synced is not None and 0 <= synced <= f.size and gaps < _GAP_RETRIES:
                gaps += 1
                off = synced
                self.offsets[key] = off
                continue
            return sent, self._stop(key, f"client_{why}" if why in ("io_error", "invalid") else why)
        return sent, ""

    async def _send_append(self, f: _File, off: int, nxt: int, replace: bool,
                           lines: list[str]) -> dict:
        bridge = self.session.bridge
        if bridge is None or bridge.is_closed:
            raise _Closed
        self._seq += 1
        rid = f"ts-{self.session.id}-{self._seq}"
        fut = asyncio.get_running_loop().create_future()
        self._waiters[rid] = fut
        payload = {"id": rid, "session_id": f.sid, "offset": off, "next_offset": nxt,
                   "replace": replace, "lines": lines}
        if f.subpath:
            payload["subpath"] = f.subpath
        try:
            await bridge.send(MT.SDK_TRANSCRIPT_APPEND, payload)
            if bridge.is_closed:
                raise _Closed
            try:
                return await asyncio.wait_for(fut, config.TRANSCRIPT_ACK_TIMEOUT)
            except asyncio.TimeoutError:
                raise _AckTimeout from None
        finally:
            self._waiters.pop(rid, None)

    def _stop(self, key: tuple[str, str], why: str) -> str:
        if key not in self._stopped:
            self._stopped[key] = why
            logger.warning("세션 기록 동기화를 이 파일에서 멈춘다 — 사유 %s (세션 %s%s)",
                           why, key[0], f", {key[1]}" if key[1] else "")
        return why
