"""CLI가 실행마다 남기는 MCP 로그의 회수 — `<캐시>/claude-cli-nodejs/<cwd 슬러그>/mcp-logs-<서버>/<시각>.jsonl`.

CLI는 MCP 도구를 쓴 실행마다 파일 하나를 남기고, 스스로 지우는 정리(`cleanupPeriodDays`)는 DeepAssist 설정에서 돌지 않는다
(2026-12-05 실측 — 40일 전 파일이 남았다). 회수는 둘이다: 연결 종료 때 그 세션 id의 파일(`LogReclaimer` — 루프 밖), 기동 때 이 서버
`AGENT_CWD` 슬러그의 전부(`transcript_restore.sweep_mcp_logs`).

연결 종료의 회수 — `LogReclaimer`(`main.py`의 `app.state` 소유, 연결은 `Session.log_reclaimer`로 참조만):
- **작업 스레드는 서버에 하나다.** 연결마다 스레드를 띄우면 대량 끊김에 스레드가 끊김 수만큼 쌓이고 같은 폴더를 끊김 수만큼 다시
  훑었다(2026-12-08 실측 300 끊김 · 로그 5300개 → 스레드 300 · 21.8초). 밀린 요청은 **한 번 훑기에 모아** 처리한다.
- **연결의 회수 구간은 `[연결 시작 − 2초, 연결 종료]`의 수정 시각이다.** 소유권(`SessionRegistry.owned_by_other`)은 연결 종료 때 확인하고
  삭제는 뒤에 일어난다 — 그 사이에 같은 세션 id를 복원한 새 연결이 쓴 로그를 옛 연결의 회수가 지웠다(2026-12-08 재현). 연결
  종료 뒤에 수정된 파일은 그 연결의 것이 아니다(`release()`는 CLI가 끝난 뒤에 불린다).
- 스레드를 만들지 못해도(`RuntimeError`) 예외를 내지 않는다 — 그 요청은 버리고 기동 정리에 맡긴다(`release()`의 나머지 · `registry.detach`가 걸린다).

⚠ 검증(§11): 캐시 위치(Linux `$XDG_CACHE_HOME` 또는 `~/.cache`, macOS `~/Library/Caches`) · 슬러그가 `projects/`의 것과 같다 ·
  첫 줄에 그 실행의 `sessionId`가 있다(SDK 0.2.174 · CLI 2.1.310 실측 — 새 대화 `--session-id` · 이어가기 `--resume`, 위임 MCP · 외부 stdio
  MCP 모두). 어긋나면 찾지 못해 기동 정리까지 남길 뿐 남의 파일을 지우지 않는다.
⚠ 파일만 지운다 — 일반 파일 · 이름이 `.jsonl` · 심볼릭 링크 아님. 폴더는 남긴다. 블로킹 IO다.
⚠ 폴더 하나를 읽지 못해도(사라짐 · 권한) 나머지는 계속 훑는다(WARNING).
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_FIRST_LINE_MAX = 65536
_MTIME_GRACE = 2.0


def cache_root() -> str:
    if sys.platform == "darwin":
        base = os.path.join(os.path.expanduser("~"), "Library", "Caches")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "claude-cli-nodejs")


def _listdir(path: str) -> list[str]:
    try:
        return os.listdir(path)
    except FileNotFoundError:
        return []
    except OSError as e:
        logger.warning("MCP 로그 폴더를 읽지 못해 건너뛴다: %s (%s)", path, e)
        return []


def mcp_log_files(slug: str) -> list[str]:
    """그 슬러그 아래 `mcp-logs-*/`의 로그 파일들. 슬러그가 경로를 벗어나면 빈 목록."""
    if not slug or slug in (".", "..") or os.sep in slug or (os.altsep and os.altsep in slug):
        return []
    base = os.path.join(cache_root(), slug)
    if not os.path.isdir(base) or os.path.islink(base):
        return []
    found: list[str] = []
    for d in _listdir(base):
        sub = os.path.join(base, d)
        if not d.startswith("mcp-logs-") or os.path.islink(sub) or not os.path.isdir(sub):
            continue
        for name in _listdir(sub):
            path = os.path.join(sub, name)
            if name.endswith(".jsonl") and not os.path.islink(path) and os.path.isfile(path):
                found.append(path)
    return found


def _first_line(path: str) -> bytes | None:
    try:
        with open(path, "rb") as f:
            return f.readline(_FIRST_LINE_MAX)
    except OSError:
        return None


def _mentions(line: bytes, sids: set[str]) -> bool:
    """첫 줄에 그 세션 id(uuid)가 있는가 — JSON을 풀지 않는다(연결 종료마다 남의 로그까지 훑으므로 싸야 한다)."""
    return any(f'"sessionId":"{s}"'.encode() in line or f'"sessionId": "{s}"'.encode() in line for s in sids)


@dataclass(frozen=True)
class Claim:
    """연결 하나의 회수 요청 — 그 슬러그들에서, 수정 시각이 `[since − 2초, until]`이고 첫 줄이 `sids` 중 하나인 파일."""
    slugs: frozenset[str]
    sids: frozenset[str]
    since: float
    until: float

    def covers(self, mtime: float) -> bool:
        return self.since - _MTIME_GRACE <= mtime <= self.until


def _remove(path: str) -> bool:
    try:
        os.remove(path)
        return True
    except FileNotFoundError:
        return False
    except OSError as e:
        logger.warning("MCP 로그 회수 실패: %s (%s)", path, e)
        return False


def remove_claims(claims: list[Claim]) -> int:
    """회수 요청 여러 건을 **한 번 훑기로** 처리한다. 반환: 지운 파일 수."""
    removed = 0
    for slug in sorted({s for c in claims for s in c.slugs}):
        mine = [c for c in claims if slug in c.slugs]
        for path in mcp_log_files(slug):
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                continue
            due = [c for c in mine if c.covers(mtime)]
            if not due:
                continue
            line = _first_line(path)
            if line is not None and any(_mentions(line, set(c.sids)) for c in due) and _remove(path):
                removed += 1
    return removed


def remove_all(slugs: set[str]) -> int:
    """기동 정리 — 슬러그들 아래의 MCP 로그를 모두 지운다(잠금을 쥔 = 유일한 인스턴스, 연결을 받기 전)."""
    removed = 0
    for slug in slugs:
        for path in mcp_log_files(slug):
            if _remove(path):
                removed += 1
    return removed


class LogReclaimer:
    """연결 종료의 MCP 로그 회수 — 작업 스레드 하나 · 밀린 요청은 한 번 훑기로(머리말). `app.state`가 하나 소유한다.

    잠금은 `threading` 계열이다(`submit`은 루프에서, 처리는 작업 스레드에서). 스레드는 처음 요청 때 띄우고 서버 수명 동안 남는다(daemon).
    """

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._pending: list[Claim] = []
        self._thread: threading.Thread | None = None
        self._busy = False
        self.removed_total = 0
        self.dropped_total = 0

    def submit(self, claim: Claim) -> bool:
        """요청을 넣는다 — 막지 않고 예외도 내지 않는다. 반환: 받았는가(스레드를 못 만들면 False — 기동 정리에 맡긴다)."""
        with self._cond:
            if self._thread is None or not self._thread.is_alive():
                t = threading.Thread(target=self._run, name="mcp-log-reclaim", daemon=True)
                try:
                    t.start()
                except RuntimeError as e:
                    self.dropped_total += 1
                    logger.warning("MCP 로그 회수 스레드를 만들지 못해 이번 요청은 기동 정리에 맡긴다 (세션 %s): %s",
                                   ", ".join(sorted(claim.sids)), e)
                    return False
                self._thread = t
            self._pending.append(claim)
            self._cond.notify_all()
            return True

    def wait_idle(self, timeout: float) -> bool:
        """밀린 요청이 모두 끝날 때까지 기다린다(테스트 · 하네스). 반환: 시간 안에 비었는가."""
        with self._cond:
            return self._cond.wait_for(lambda: not self._pending and not self._busy, timeout)

    def snapshot(self) -> dict:
        with self._cond:
            return {"pending": len(self._pending), "removed_total": self.removed_total,
                    "dropped_total": self.dropped_total}

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: bool(self._pending))
                batch, self._pending = self._pending, []
                self._busy = True
            n = 0
            try:
                n = remove_claims(batch)
                if n:
                    logger.info("세션 산출물 회수: MCP 로그 %d개 (요청 %d건 · 세션 %s)", n, len(batch),
                                ", ".join(sorted({s for c in batch for s in c.sids})))
            except Exception:  # noqa: BLE001 — 회수는 부가 기능이다. 남은 것은 기동 정리가 지운다
                logger.exception("MCP 로그 회수 실패")
            finally:
                with self._cond:
                    self.removed_total += n
                    self._busy = False
                    self._cond.notify_all()
