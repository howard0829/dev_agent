"""CLI의 MCP 로그 회수(`deepassist/cli_cache.py`) — 실행마다 생기고 CLI가 스스로 지우지 않는다(2026-12-05 실측).

지키는 것: 연결 종료는 **그 세션 id의 파일만**, 기동은 이 서버 슬러그의 전부. 남의 세션 · 심볼릭 링크 · `.jsonl` 아닌 것 · 슬러그 밖은 남긴다.
"""

from __future__ import annotations

import json
import os

import pytest

from deepassist import cli_cache
from deepassist.ws import session as session_mod
from deepassist.ws.session import Session

SLUG = "-home-u--deepassist-agent"
MINE = "4eea7587-12ec-4773-b17c-c5abfb1844a1"
OTHER = "cdfa9654-f894-4a54-b9fe-292ce1f7ab54"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "claude-cli-nodejs"
    monkeypatch.setattr(cli_cache, "cache_root", lambda: str(root))
    return root


def _log(cache, sid, name, server="deepassist", slug=SLUG):
    d = cache / slug / f"mcp-logs-{server}"
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text(json.dumps({"debug": "Calling MCP tool: read", "sessionId": sid}) + "\n", encoding="utf-8")
    return p


def _join_reclaim():
    import threading
    for t in threading.enumerate():
        if t.name == "mcp-log-reclaim":
            t.join(5)


def test_release_removes_only_own_session_logs(cache):
    mine = [_log(cache, MINE, "a.jsonl"), _log(cache, MINE, "b.jsonl", server="knowledge")]
    other = _log(cache, OTHER, "c.jsonl")
    assert cli_cache.remove_logs({SLUG}, {MINE}) == 2
    assert not any(p.exists() for p in mine)
    assert other.exists(), "다른 세션의 로그를 지웠다"


def test_unsafe_entries_are_left(cache, tmp_path):
    outside = tmp_path / "outside.jsonl"
    outside.write_text(json.dumps({"sessionId": MINE}) + "\n", encoding="utf-8")
    d = cache / SLUG / "mcp-logs-deepassist"
    d.mkdir(parents=True)
    os.symlink(outside, d / "link.jsonl")
    (d / "note.txt").write_text(json.dumps({"sessionId": MINE}), encoding="utf-8")
    (d / "broken.jsonl").write_text("not json\n", encoding="utf-8")
    assert cli_cache.remove_logs({SLUG}, {MINE}) == 0
    assert outside.exists() and (d / "note.txt").exists() and (d / "broken.jsonl").exists()
    assert cli_cache.mcp_log_files("..") == [] and cli_cache.mcp_log_files("a/b") == []


def test_startup_sweep_removes_all_of_this_slug_only(cache):
    ours = [_log(cache, MINE, "a.jsonl"), _log(cache, OTHER, "b.jsonl")]
    elsewhere = _log(cache, MINE, "c.jsonl", slug="-home-u-other-project")
    assert cli_cache.remove_logs({SLUG}, None) == 2
    assert not any(p.exists() for p in ours)
    assert elsewhere.exists(), "다른 프로젝트(슬러그)의 로그를 지웠다"


def test_session_release_reclaims_its_mcp_logs(cache, monkeypatch):
    monkeypatch.setattr(session_mod, "_agent_cwd_slug", lambda: {SLUG})
    s = Session(bridge=None)        # type: ignore[arg-type]
    s.sdk_session_ids = {MINE}
    mine, other = _log(cache, MINE, "a.jsonl"), _log(cache, OTHER, "b.jsonl")
    s.release()
    _join_reclaim()
    assert not mine.exists() and other.exists()


def test_files_older_than_the_connection_are_not_opened(cache, monkeypatch):
    old = _log(cache, MINE, "old.jsonl")
    t = 1_000_000.0
    os.utime(old, (t, t))
    opened = []
    real = cli_cache._first_line_mentions
    monkeypatch.setattr(cli_cache, "_first_line_mentions", lambda p, s: opened.append(p) or real(p, s))
    assert cli_cache.remove_logs({SLUG}, {MINE}, since=t + 3600) == 0
    assert old.exists() and opened == []


def test_release_does_not_block_the_event_loop(cache, monkeypatch):
    """회수는 루프 밖(executor)에서 — 루프에서 돌면 동시 끊김 30개 · 로그 3000개에 1.5초 멈췄다(2026-12-05 리뷰)."""
    import asyncio
    import threading
    import time as _t
    gate = threading.Event()
    done = threading.Event()
    def slow(slugs, sids, since=None):
        gate.wait(5)
        done.set()
        return 0
    monkeypatch.setattr(cli_cache, "remove_logs", slow)
    monkeypatch.setattr(session_mod, "_agent_cwd_slug", lambda: {SLUG})
    s = Session(bridge=None)        # type: ignore[arg-type]
    s.sdk_session_ids = {MINE}

    async def main():
        t0 = _t.perf_counter()
        s.release()
        took = _t.perf_counter() - t0
        gate.set()
        await asyncio.get_running_loop().run_in_executor(None, done.wait, 5)
        return took

    assert asyncio.run(main()) < 0.5
    assert done.is_set()
