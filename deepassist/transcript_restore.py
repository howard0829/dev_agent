"""세션 기록 복원(Phase 2) — 검증과 파일 쓰기.

설계: docs/design/client-owned-transcript.html §07 "복원 상태 기계" · D2 · D7 · D8 · §10.

재접속한 클라가 보존본(메인 기록 하나, D8)을 올리면 서버가 **표준 위치에 파일을 다시 만들고**
기존 resume 경로를 탄다(D2). 실측(설계 §12 S4·S6): 같은 바이트를 같은 경로에 다시 쓰면 resume이
이전 대화를 기억하고, 턴 도중 잘린 기록으로도 resume이 된다.

- **경로 성분은 서버가 정한다(D7).** 프로젝트 디렉토리는 SDK 공개 함수 `project_key_for_directory
  (AGENT_CWD)`로 계산하고, 클라가 보낸 값은 쓰지 않는다. 세션 id는 uuid 형식만 받는다.
- **메모리에 모으지 않고 임시 파일로 흘려 쓴다**(`.restore-<연결id>.part`). 끝에서 조각 수·줄 수·
  바이트를 대조한 뒤 **배타적으로** 대상 이름에 붙인다 — 대상이 이미 있으면 실패한다.
- **내용은 보지 않는다.** 줄마다 개행 없음 · JSON 객체 · `type`이 문자열인지만 본다(§10). 깨진
  기록은 CLI의 resume 실패로 나타나고 orchestrator의 `resume_not_found` 처리가 받는다.

⚠ 이 파일의 함수는 **블로킹 IO**다 — handler가 `asyncio.to_thread`로 부른다. SDK import도 그 안에서.
⚠ 모듈 수준 가변 상태 없음.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass

from . import cli_cache, config

logger = logging.getLogger(__name__)

# ⚠ fullmatch로만 쓴다 — `$`는 끝의 개행 앞에서도 맞아 "<uuid>\n" 같은 이름을 통과시켰다(2026-10-11 검증).
_SID = re.compile(r"[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_PART = re.compile(r"\.restore-[0-9a-f]{32}\.part")

# 복원 뒤 첫 턴의 프롬프트 앞에 **한 번** 붙이는 안내(설계 D14). 실측(S13)은 안내가 없어도 Claude가
# 상태를 먼저 확인했지만 운영 모델에서는 아직 재지 않았다 — 상태 확인 지시를 빼지 말 것.
INTERRUPTED_TURN_NOTE = (
    "[DeepAssist 안내] 직전 턴은 서버와의 연결이 끊겨 중단됐다. 위 기록은 중단 시점까지다. "
    "마지막 도구 호출의 결과는 기록에 없을 수 있다 — 그 도구가 실제로는 실행됐을 수 있다. "
    "파일 수정·명령 실행 같은 작업을 다시 하기 전에 반드시 현재 상태를 먼저 확인하라."
)


class RestoreError(Exception):
    """복원 실패. `reason`은 와이어의 `restore_result.reason` 값이다(설계 §06)."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


# 복원에 필요한 SDK 공개 함수 `project_key_for_directory`가 있는 버전. requirements.txt 하한과 같다.
# 2026-10-10 wheel 확인: 0.2.127 · 0.2.160 · 0.2.165에는 있고 0.1.50에는 없다(실제로 남아 있는 설치본).
_SDK_MIN_FOR_RESTORE = (0, 2, 160)


@functools.lru_cache(maxsize=1)
def restore_available() -> bool:
    """복원에 필요한 SDK가 설치돼 있는가 — **버전**으로 본다(SDK를 import하지 않는다, 루프에서 부른다).

    ⚠ 패키지 존재만 보면 안 된다. 하한 미만 설치본은 복원을 광고한 뒤 `project_dir()`의 import에서
    터져 그 연결의 수신 루프가 죽는다(2026-10-10 라이브 확인에서 0.1.50으로 재현).
    캐시한다 — 설치 버전은 프로세스 수명 동안 바뀌지 않는다(바꾸려면 재기동). 조회가 파일시스템을
    읽어(약 0.5ms) `session_init`마다 루프에서 반복할 이유가 없다. 세션 상태가 아니라 설치 사실이다.
    """
    from .subagent import installed_sdk_version, parse_version
    v = parse_version(installed_sdk_version())
    return v is not None and v >= _SDK_MIN_FOR_RESTORE


def project_dir() -> str:
    """AGENT_CWD의 CLI 프로젝트 디렉토리(D7). ⚠ SDK import — `to_thread`에서 부른다."""
    from claude_agent_sdk import project_key_for_directory
    return os.path.join(config.CLAUDE_CONFIG_DIR, "projects",
                        project_key_for_directory(config.AGENT_CWD))


@dataclass
class Upload:
    rid: str
    sid: str
    total_bytes: int
    total_lines: int
    partial: bool
    part: str
    target: str
    seq: int = 0
    nbytes: int = 0
    nlines: int = 0
    images: int = 0


_IMAGE_LINE_MARK = '"type":"image"'


def _nonneg_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def validate_begin(sid: str, total_bytes, total_lines) -> None:
    """복원 시작의 **순수** 전제(IO 없음) — 퇴거보다 먼저 본다(설계 §07). 잘못된 요청 하나로
    살아 있는 옛 연결을 닫으면 안 된다."""
    if not isinstance(sid, str) or not _SID.fullmatch(sid):
        raise RestoreError("invalid", "세션 id 형식이 아니다")
    if not _nonneg_int(total_bytes) or not _nonneg_int(total_lines) or total_lines == 0:
        raise RestoreError("invalid", "합계가 정수가 아니거나 비었다")
    if total_bytes > config.TRANSCRIPT_RESTORE_MAX_BYTES:
        raise RestoreError("too_large", f"{total_bytes}바이트")


def part_name(conn_id: str) -> str:
    """연결의 복원 임시 파일 이름 — `Session.release()`가 이 이름으로 찾아 지운다."""
    return f".restore-{conn_id}.part"


def open_upload(rid: str, sid: str, total_bytes, total_lines, partial: bool,
                conn_id: str) -> Upload:
    """복원 시작 — 전제를 확인하고 임시 파일을 연다."""
    validate_begin(sid, total_bytes, total_lines)
    if not re.fullmatch(r"[0-9a-f]{32}", conn_id or ""):
        raise RestoreError("invalid", "연결 id 형식이 아니다")
    d = project_dir()
    os.makedirs(d, mode=0o700, exist_ok=True)
    target = os.path.join(d, f"{sid}.jsonl")
    if os.path.lexists(target) or os.path.lexists(os.path.join(d, sid)):
        raise RestoreError("exists", "대상 기록이 이미 있다 — 주인을 확인할 수 없어 덮어쓰지 않는다")
    part = os.path.join(d, part_name(conn_id))
    with open(part, "wb"):
        pass
    os.chmod(part, 0o600)
    return Upload(rid, sid, total_bytes, total_lines, bool(partial), part, target)


def line_ok(text: str) -> bool:
    """복원할 수 있는 줄인가 — JSON 객체이고 `type`이 문자열이다(설계 §10). 동기화(`transcript_sync`)도 같은
    검사로 멈춘다 — 동기화는 통과시키고 복원만 거절하면 "복원 가능"이라 알린 기록이 복원에서 실패한다."""
    try:
        obj = json.loads(text)
    except (ValueError, RecursionError):
        return False
    return isinstance(obj, dict) and isinstance(obj.get("type"), str)


def _check_line(line) -> bytes:
    """줄 하나를 검사하고 쓸 바이트를 돌려준다. 계약상 잘못된 입력은 **모두** `invalid`다 — 다른 예외가
    새면 그 연결의 수신 루프가 죽는다(2026-10-10 검증: 홀로 선 surrogate · 깊은 중첩)."""
    if not isinstance(line, str) or "\n" in line:
        raise RestoreError("invalid", "줄 형식")
    try:
        data = line.encode("utf-8")
        obj = json.loads(line)
    except (ValueError, RecursionError):
        raise RestoreError("invalid", "UTF-8로 쓸 수 없거나 JSON이 아닌 줄") from None
    if not isinstance(obj, dict) or not isinstance(obj.get("type"), str):
        raise RestoreError("invalid", "type이 없는 줄")
    return data + b"\n"


def write_chunk(up: Upload, seq, lines) -> None:
    """조각 하나 — 순번·누적 바이트·줄 형식을 본 뒤 **받은 문자열 그대로** 덧붙인다.

    이미지 블록이 든 줄을 함께 센다(`Upload.images` → `Session.conversation_images`) — 복원한 대화도 기록의 이미지 때문에 비전을 못 보는
    모델에서 거절될 수 있다(`orchestrator._image_model_error`). CLI는 기록을 공백 없는 JSON으로 쓴다(실측) — 문자열 검사로 충분하고
    줄을 다시 파싱하지 않는다. 압축 뒤의 대화는 옛 이미지 줄이 파일에 남아 있어도 모델에 다시 실리지 않는다 — 많게 세는 쪽이다."""
    if seq != up.seq:
        raise RestoreError("invalid", f"순번 {seq} ≠ {up.seq}")
    if not isinstance(lines, list) or not lines:
        raise RestoreError("invalid", "빈 조각")
    data = b"".join(_check_line(line) for line in lines)
    if up.nbytes + len(data) > config.TRANSCRIPT_RESTORE_MAX_BYTES:
        raise RestoreError("too_large", "누적 바이트")
    if up.nbytes + len(data) > up.total_bytes:
        raise RestoreError("invalid", "알린 합계보다 많다")
    with open(up.part, "ab") as fh:
        fh.write(data)
    up.seq += 1
    up.nbytes += len(data)
    up.nlines += len(lines)
    up.images += sum(1 for line in lines if _IMAGE_LINE_MARK in line)


def finish_upload(up: Upload, chunks) -> int:
    """합계를 대조하고 대상 이름에 **배타적으로** 붙인다. 반환: 쓴 바이트."""
    try:
        if chunks != up.seq or up.nbytes != up.total_bytes or up.nlines != up.total_lines:
            raise RestoreError("invalid", f"합계 불일치 (조각 {chunks}/{up.seq} · 바이트 "
                                          f"{up.nbytes}/{up.total_bytes} · 줄 {up.nlines}/{up.total_lines})")
        try:
            os.link(up.part, up.target)
        except FileExistsError:
            raise RestoreError("exists", "대상 기록이 그사이 생겼다") from None
        except OSError:
            try:
                fd = os.open(up.target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                raise RestoreError("exists", "대상 기록이 그사이 생겼다") from None
            try:
                with os.fdopen(fd, "wb") as out, open(up.part, "rb") as src:
                    shutil.copyfileobj(src, out)
            except OSError:
                with contextlib.suppress(OSError):
                    os.unlink(up.target)
                raise
        return up.nbytes
    finally:
        abort_upload(up)


def abort_upload(up: Upload | None) -> None:
    if up is None:
        return
    try:
        os.unlink(up.part)
    except FileNotFoundError:
        pass
    except OSError as e:
        logger.warning("복원 임시 파일 삭제 실패: %s (%s)", up.part, e)


def sweep_orphans(min_age: float) -> int:
    """기동 시 — 비정상 종료로 남은 복원 임시 파일과 **고아 세션 기록**을 지운다(설계 O5).

    대상은 이 서버의 프로젝트 디렉토리(AGENT_CWD)뿐이다. 안전 패턴: 이름이 uuid(또는 복원 임시
    파일 형식) · 심볼릭 링크 제외 · `min_age`초보다 오래됨(막 생긴 것은 다른 인스턴스의 것일 수
    있다). ⚠ **같은 AGENT_CWD를 쓰는 서버 인스턴스는 하나**라는 전제다(.env.sample에 명시).
    """
    try:
        d = project_dir()
    except Exception as e:  # noqa: BLE001 — SDK 없음 등. 정리는 부가 기능이다
        logger.warning("기동 정리 생략 — 프로젝트 디렉토리를 계산하지 못했다: %s", e)
        return 0
    if not os.path.isdir(d):
        return 0
    now = time.time()
    removed = 0
    for name in os.listdir(d):
        path = os.path.join(d, name)
        try:
            st = os.lstat(path)
        except OSError:
            continue
        if os.path.islink(path):
            continue
        stem = name[:-len(".jsonl")] if name.endswith(".jsonl") else name
        is_part = bool(_PART.fullmatch(name))
        is_session = bool(_SID.fullmatch(stem)) and (name.endswith(".jsonl") or os.path.isdir(path))
        if not (is_part or is_session) or now - st.st_mtime < min_age:
            continue
        try:
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.unlink(path)
            removed += 1
        except OSError as e:
            logger.warning("기동 정리 실패: %s (%s)", path, e)
    if removed:
        logger.info("기동 정리 — 비정상 종료로 남은 세션 기록·임시 파일 %d개 삭제 (%s)", removed, d)
    return removed


# SDK가 띄우는 CLI의 명령줄 표식(SDK `SubprocessCLITransport._build_command`, 0.2.173 확인). 손으로 띄운 대화형
# `claude`에는 둘 다 붙지 않는다.
_CLI_SIGNATURE = ("--output-format stream-json", "--input-format stream-json")
_REAP_GRACE = 3.0


def _processes() -> list[tuple[int, int, str, str]]:
    """이 사용자의 프로세스 `(pid, ppid, 상태, 명령줄)`. Linux(운영)는 `/proc`, 그 밖(macOS 개발 박스)은 `ps`."""
    uid = os.getuid()
    out = []
    if os.path.isdir("/proc/self"):
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                if os.stat(f"/proc/{name}").st_uid != uid:
                    continue
                with open(f"/proc/{name}/stat", "rb") as f:
                    rest = f.read().rsplit(b")", 1)[1].split()
                with open(f"/proc/{name}/cmdline", "rb") as f:
                    argv = f.read().split(b"\0")
            except (OSError, IndexError):
                continue
            cmd = b" ".join(a for a in argv if a).decode("utf-8", "replace")
            out.append((int(name), int(rest[1]), rest[0].decode(), cmd))
        return out
    res = subprocess.run(["ps", "-axo", "pid=,ppid=,uid=,stat=,command="],
                         capture_output=True, text=True, check=True)
    for line in res.stdout.splitlines():
        parts = line.split(None, 4)
        if len(parts) == 5 and parts[2] == str(uid):
            out.append((int(parts[0]), int(parts[1]), parts[3], parts[4]))
    return out


def _cwd_of(pid: int) -> str | None:
    """프로세스의 작업 디렉토리(실경로). 읽지 못하면 None."""
    if os.path.isdir("/proc/self"):
        try:
            return os.path.realpath(os.readlink(f"/proc/{pid}/cwd"))
        except OSError:
            return None
    try:
        res = subprocess.run(["lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"],
                             capture_output=True, text=True)
    except OSError:
        return None
    for line in res.stdout.splitlines():
        if line.startswith("n"):
            return os.path.realpath(line[1:])
    return None


def _gone(pid: int) -> bool:
    """끝났는가 — 없거나 좀비(좀비는 파일을 쓰지 않는다. 부모가 살아 있으면 거두기 전까지 남는다)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    for p, _, state, _ in _processes():
        if p == pid:
            return state.startswith(("Z", "X"))
    return True


def _wait_gone(pids: list[int], timeout: float) -> list[int]:
    deadline = time.monotonic() + timeout
    left = [p for p in pids if not _gone(p)]
    while left and time.monotonic() < deadline:
        time.sleep(0.1)
        left = [p for p in left if not _gone(p)]
    return left


def reap_orphan_clis() -> int:
    """기동 시 — 이 `AGENT_CWD`에서 도는 **남의** SDK CLI를 끝낸다. 반환: 끝낸 수. `sweep_orphans`보다 **먼저** 부른다.

    서버가 죽어도 SDK가 띄운 CLI는 같이 죽지 않는다(SIGKILL이면 init에 입양, SIGTERM이면 옛 인스턴스가 잠금을 놓은 뒤에도
    한동안 자식으로 남는다). 그 CLI는 돌던 백그라운드 서브에이전트가 끝날 때까지 세션 기록을 계속 쓴다 — 기동 정리가 지운
    파일을 정리 **뒤에** 되살려, 재접속한 클라의 복원이 `exists`로 거절됐다(2026-10-23 실측: SIGKILL 1/4 · SIGTERM 0/2 성공).
    결과를 받을 서버가 없으니 그 작업은 누구에게도 가지 않는다.

    대상 = 같은 사용자 · 명령줄에 SDK 표식(`_CLI_SIGNATURE`) · 작업 디렉토리가 `AGENT_CWD` · 이 프로세스도 그 자식도 아님.
    ⚠ **인스턴스 잠금을 쥔 인스턴스만** 부른다 — 잠금을 쥐었다 = 이 `AGENT_CWD`를 쓰는 살아 있는 인스턴스는 나뿐이고,
      잠금을 놓은 인스턴스는 내려가는 중이다. 기동 단계라 이 프로세스의 CLI는 아직 없다.
    ⚠ `AGENT_CWD`에서 손으로 `claude -p --output-format stream-json --input-format stream-json`을 돌리면 그것도 끝낸다 —
      그 디렉토리에서 손으로 `claude`를 돌리지 말라는 전제(`sweep_orphans`와 같다).
    SIGTERM 뒤 `_REAP_GRACE`초 안에 끝나지 않으면 SIGKILL. 끝까지 남으면 WARNING — 정리는 그대로 돈다.
    ⚠ 블로킹 IO(프로세스 목록·대기) — `to_thread`에서 부른다.
    """
    me = os.getpid()
    cwd = os.path.realpath(config.AGENT_CWD)
    try:
        procs = _processes()
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning("고아 CLI 확인 생략 — 프로세스 목록을 읽지 못했다: %s", e)
        return 0
    targets = [pid for pid, ppid, state, cmd in procs
               if pid != me and ppid != me and not state.startswith(("Z", "X"))
               and all(sig in cmd for sig in _CLI_SIGNATURE) and _cwd_of(pid) == cwd]
    if not targets:
        return 0
    found = len(targets)
    logger.warning("기동 정리 — 이전 인스턴스가 남긴 CLI %d개가 %s에서 돌고 있다(pid %s). 기록을 다시 쓰기 전에 끝낸다",
                   found, cwd, ",".join(map(str, targets)))
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in targets:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, sig)
        targets = _wait_gone(targets, _REAP_GRACE)
        if not targets:
            break
    if targets:
        logger.warning("기동 정리 — CLI가 SIGKILL 뒤에도 남았다(pid %s). 세션 기록 정리 뒤 기록이 되살아나 복원이 "
                       "exists로 실패할 수 있다", ",".join(map(str, targets)))
    return found - len(targets)


_LOCK_NAME = ".deepassist-instance.lock"


def acquire_instance_lock():
    """`AGENT_CWD`에 대한 **인스턴스 잠금**. 얻으면 열린 파일 객체, 못 얻으면 None.

    기동 정리(`sweep_orphans`)는 이 디렉토리를 쓰는 인스턴스가 하나라는 전제 위에서만 안전하다 — 같은 호스트의
    다른 인스턴스(개발·스테이징)가 같은 `AGENT_CWD`를 쓰면 그쪽의 살아 있는 세션 기록을 지운다.
    ⚠ **노브와 SDK에 상관없이 모든 인스턴스가 기동 때 쥔다**(`main.lifespan`). 복원을 켠 인스턴스만 쥐면, 복원을
    끈 인스턴스·하한 미만 SDK 인스턴스의 기록을 복원을 켠 인스턴스가 지웠다(2026-10-11 검증). 그래서 잠금 파일은
    SDK 없이 정해지는 `AGENT_CWD` 안에 둔다. 잠금을 쥔 인스턴스만 정리한다. 반환값은 프로세스 수명 동안 쥔다.
    ⚠ v1.0.36 미만 인스턴스는 이 잠금을 쥐지 않는다 — 그쪽과의 공유는 여전히 .env.sample의 전제다.
    ⚠ 블로킹 IO — `to_thread`에서 부른다.
    """
    try:
        import fcntl
    except ImportError:
        return None
    d = config.AGENT_CWD
    os.makedirs(d, mode=0o700, exist_ok=True)
    fh = open(os.path.join(d, _LOCK_NAME), "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    fh.seek(0)
    fh.truncate()
    fh.write(f"{os.getpid()}\n")
    fh.flush()
    return fh


async def _acquire_instance_lock_waiting(timeout: float):
    """잠금을 얻을 때까지 `timeout`초 기다린다. 못 얻으면 None. 다른 인스턴스가 쥐었으면 그 사실과 기다린 시간을 남긴다."""
    import asyncio
    lock = await asyncio.to_thread(acquire_instance_lock)
    if lock is not None or timeout <= 0:
        return lock
    logger.warning("같은 AGENT_CWD의 인스턴스 잠금을 다른 DeepAssist가 쥐고 있다 — 놓을 때까지 최대 %.0f초 기다린다"
                   "(SIGTERM으로 내려가는 옛 인스턴스면 턴 정리 뒤 놓는다). 그동안 접속은 session_init을 기다린다", timeout)
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        await asyncio.sleep(0.2)
        lock = await asyncio.to_thread(acquire_instance_lock)
        if lock is not None:
            logger.info("인스턴스 잠금 획득 — %.1f초 기다렸다", time.monotonic() - start)
            return lock
    return None


async def prepare_at_startup(sdk_version: str):
    """기동 — 인스턴스 잠금을 쥐고(노브·SDK와 무관하게 **모든 인스턴스가**), 잠금을 쥐었고 복원이 켜졌으면 고아 세션
    파일을 정리한다. 반환: 잠금(프로세스 수명 동안 쥔다 — `app.state`) 또는 None. 기동을 막지 않는다.

    ⚠ 복원을 켠 인스턴스만 잠금을 쥐면, 복원을 끈 인스턴스·하한 미만 SDK 인스턴스의 살아 있는 기록을 복원을 켠
      인스턴스의 정리가 지웠다(2026-10-11 검증). 정리는 나이 조건 없이 돈다 — 잠금을 쥐었다 = 이 AGENT_CWD의 유일한
      인스턴스이므로 남은 파일은 죽은 이전 인스턴스의 것이다(나이 조건이 있으면 재시작 직전 턴 도중이던 세션의 파일이
      남아 몇 초 뒤 재접속한 클라의 복원이 `exists`로 실패했다).
    ⚠ 잠금을 쥐었으면 정리 **앞에서** 노브와 무관하게 이전 인스턴스가 남긴 CLI를 끝낸다(`reap_orphan_clis`). 살아 있는
      고아가 정리 뒤에 기록을 되살리면 나이 조건 없는 정리도 소용없다(2026-10-23 실측).
    ⚠ 잠금이 바쁘면 `config.INSTANCE_LOCK_WAIT`초까지 기다린다. SIGTERM을 받은 uvicorn은 포트부터 놓고 턴을 정리해, 새
      인스턴스가 옛 인스턴스와 겹쳤다 — 곧바로 포기하면 정리를 건너뛰고 재접속한 클라의 복원이 옛 인스턴스의 파일에 막혀
      `exists`로 거절됐다(2026-10-26 실측 0/3). 옛 인스턴스는 `lifespan`의 `finally`(턴 정리 뒤)에서 놓는다.
      그동안 접속은 `main.lifespan`의 준비 신호를 기다린다(`WSHandler`의 `startup`) — 정리 전에 세션이 기록을 만들면 정리가 지운다.
    """
    import asyncio
    lock = None
    try:
        lock = await _acquire_instance_lock_waiting(config.INSTANCE_LOCK_WAIT)
    except Exception:  # noqa: BLE001 — 잠금은 정리를 위한 것이다. 기동을 막지 않는다
        logger.exception("인스턴스 잠금을 만들지 못했다 — 기동 시 세션 기록 정리를 건너뛴다")
    if lock is not None:
        try:
            await asyncio.to_thread(reap_orphan_clis)
        except Exception:  # noqa: BLE001 — 정리는 부가 기능이다. 기동을 막지 않는다
            logger.exception("기동 시 고아 CLI 정리 실패")
        try:
            await asyncio.to_thread(sweep_mcp_logs)
        except Exception:  # noqa: BLE001 — 정리는 부가 기능이다. 기동을 막지 않는다
            logger.exception("기동 시 MCP 로그 정리 실패")
    if not (config.TRANSCRIPT_SYNC and config.TRANSCRIPT_RESTORE):
        return lock
    if not restore_available():
        logger.warning("세션 기록 복원이 켜져 있지만(DEEPASSIST_TRANSCRIPT_RESTORE, 기본 켬) claude-agent-sdk가 %s "
                       "미만이라 복원을 광고하지 않는다(설치본 %s) — requirements.txt 하한으로 올릴 것. 동기화만 돈다",
                       ".".join(map(str, _SDK_MIN_FOR_RESTORE)), sdk_version)
        return lock
    if lock is None:
        logger.warning("인스턴스 잠금을 얻지 못해(같은 AGENT_CWD의 다른 DeepAssist가 쥐었거나 파일 시스템이 잠금을 "
                       "지원하지 않는다) 기동 시 세션 기록 정리를 건너뛴다 — 인스턴스마다 DEEPASSIST_AGENT_CWD를 따로 둘 것")
        return None
    try:
        await asyncio.to_thread(sweep_orphans, 0)
    except Exception:  # noqa: BLE001 — 정리는 부가 기능이다. 기동을 막지 않는다
        logger.exception("기동 시 세션 기록 정리 실패")
    return lock


def sweep_mcp_logs() -> int:
    """기동 — 이 `AGENT_CWD` 슬러그의 MCP 로그를 모두 지운다(`cli_cache` 머리말). 잠금을 쥔 = 유일한 인스턴스라 남은 것은 지난 실행의 것이다."""
    try:
        from claude_agent_sdk import project_key_for_directory
    except ImportError:
        return 0
    n = cli_cache.remove_logs({project_key_for_directory(config.AGENT_CWD)}, None)
    if n:
        logger.info("기동 정리: 지난 실행의 MCP 로그 %d개", n)
    return n
