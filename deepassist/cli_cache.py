"""CLI가 실행마다 남기는 MCP 로그의 회수 — `<캐시>/claude-cli-nodejs/<cwd 슬러그>/mcp-logs-<서버>/<시각>.jsonl`.

CLI는 MCP 도구를 쓴 실행마다 파일 하나를 남기고, 스스로 지우는 정리(`cleanupPeriodDays`)는 DeepAssist 설정에서 돌지 않는다
(2026-12-05 실측 — 40일 전 파일이 남았다). 회수는 둘이다: 연결 종료 때 그 세션 id의 파일(`Session.release` — 루프 밖), 기동 때 이 서버
`AGENT_CWD` 슬러그의 전부(`transcript_restore.sweep_mcp_logs`).

⚠ 검증(§11): 캐시 위치(Linux `$XDG_CACHE_HOME` 또는 `~/.cache`, macOS `~/Library/Caches`) · 슬러그가 `projects/`의 것과 같다 ·
  줄마다 `sessionId`가 있다(SDK 0.2.174 · CLI 2.1.310 실측). 어긋나면 찾지 못해 남길 뿐 남의 파일을 지우지 않는다.
⚠ 파일만 지운다 — 일반 파일 · 이름이 `.jsonl` · 심볼릭 링크 아님. 폴더는 남긴다. 블로킹 IO다.
"""

from __future__ import annotations

import logging
import os
import sys
import threading

logger = logging.getLogger(__name__)

_FIRST_LINE_MAX = 65536
# 훑기는 한 번에 하나 — 동시 끊김마다 스레드가 같은 폴더를 함께 훑으면 GIL을 다투어 루프가 120~185ms 멈췄다(2026-12-05 실측). 동기화 객체라 가변 상태가 아니다.
_scan_lock = threading.Lock()


def cache_root() -> str:
    if sys.platform == "darwin":
        base = os.path.join(os.path.expanduser("~"), "Library", "Caches")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "claude-cli-nodejs")


def mcp_log_files(slug: str) -> list[str]:
    """그 슬러그 아래 `mcp-logs-*/`의 로그 파일들. 슬러그가 경로를 벗어나면 빈 목록."""
    if not slug or slug in (".", "..") or os.sep in slug or (os.altsep and os.altsep in slug):
        return []
    base = os.path.join(cache_root(), slug)
    if not os.path.isdir(base) or os.path.islink(base):
        return []
    found: list[str] = []
    for d in os.listdir(base):
        sub = os.path.join(base, d)
        if not d.startswith("mcp-logs-") or os.path.islink(sub) or not os.path.isdir(sub):
            continue
        for name in os.listdir(sub):
            path = os.path.join(sub, name)
            if name.endswith(".jsonl") and not os.path.islink(path) and os.path.isfile(path):
                found.append(path)
    return found


def _first_line_mentions(path: str, sids: set[str]) -> bool:
    """첫 줄에 그 세션 id(uuid)가 있는가 — JSON을 풀지 않는다(연결 종료마다 남의 로그까지 훑으므로 싸야 한다). 읽지 못하면 False."""
    try:
        with open(path, "rb") as f:
            line = f.readline(_FIRST_LINE_MAX)
    except OSError:
        return False
    return any(f'"sessionId":"{s}"'.encode() in line or f'"sessionId": "{s}"'.encode() in line for s in sids)


def remove_logs(slugs: set[str], sids: set[str] | None, since: float | None = None) -> int:
    """슬러그들 아래의 MCP 로그를 지운다 — `sids`가 있으면 그 세션 id의 것만, None이면 전부(기동 정리).
    `since`(epoch 초)보다 먼저 고친 파일은 열지 않고 건너뛴다(그 연결이 만든 것일 수 없다)."""
    with _scan_lock:
        return _remove_logs(slugs, sids, since)


def _remove_logs(slugs: set[str], sids: set[str] | None, since: float | None) -> int:
    removed = 0
    for slug in slugs:
        for path in mcp_log_files(slug):
            if since is not None:
                try:
                    if os.path.getmtime(path) < since - 2:
                        continue
                except OSError:
                    continue
            if sids is not None and not _first_line_mentions(path, sids):
                continue
            try:
                os.remove(path)
                removed += 1
            except FileNotFoundError:
                pass
            except OSError as e:
                logger.warning("MCP 로그 회수 실패: %s (%s)", path, e)
    return removed
