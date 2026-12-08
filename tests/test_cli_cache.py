"""CLI의 MCP 로그 회수(`deepassist/cli_cache.py`) — 실행마다 생기고 CLI가 스스로 지우지 않는다(2026-12-05 실측).

지키는 것: 연결 종료는 **그 세션 id · 그 연결 구간의 파일만**, 기동은 이 서버 슬러그의 전부. 남의 세션 · 심볼릭 링크 · `.jsonl` 아닌 것 ·
슬러그 밖은 남긴다. 연결 종료의 회수는 서버에 스레드 하나 · 밀린 요청은 한 번 훑기로 · 실패해도 `release()`를 깨지 않는다(2026-12-08).
"""

from __future__ import annotations

import json
import os
import threading
import time

import pytest

from deepassist import cli_cache
from deepassist.ws import session as session_mod
from deepassist.ws.registry import SessionRegistry
from deepassist.ws.session import Session

SLUG = "-home-u--deepassist-agent"
MINE = "4eea7587-12ec-4773-b17c-c5abfb1844a1"
OTHER = "cdfa9654-f894-4a54-b9fe-292ce1f7ab54"
ALWAYS = (0.0, 4_000_000_000.0)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "claude-cli-nodejs"
    monkeypatch.setattr(cli_cache, "cache_root", lambda: str(root))
    monkeypatch.setattr(session_mod, "_agent_cwd_slug", lambda: {SLUG})
    return root


@pytest.fixture
def reclaimer():
    return cli_cache.LogReclaimer()


def _log(cache, sid, name, server="deepassist", slug=SLUG):
    d = cache / slug / f"mcp-logs-{server}"
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text(json.dumps({"debug": "Calling MCP tool: read", "sessionId": sid}) + "\n", encoding="utf-8")
    return p


def _claim(*sids, since=ALWAYS[0], until=ALWAYS[1], slugs=(SLUG,)):
    return cli_cache.Claim(frozenset(slugs), frozenset(sids), since, until)


def _session(reclaimer, *sids, registry=None):
    s = Session(bridge=None)        # type: ignore[arg-type]
    s.sdk_session_ids = set(sids)
    s.log_reclaimer = reclaimer
    if registry is not None:
        s.registry = registry
        registry.attach(s.id, lambda: None, "e1")
    return s


def _reclaim_threads() -> int:
    return sum(1 for t in threading.enumerate() if t.name == "mcp-log-reclaim")


def test_release_removes_only_own_session_logs(cache):
    mine = [_log(cache, MINE, "a.jsonl"), _log(cache, MINE, "b.jsonl", server="knowledge")]
    other = _log(cache, OTHER, "c.jsonl")
    assert cli_cache.remove_claims([_claim(MINE)]) == 2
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
    assert cli_cache.remove_claims([_claim(MINE)]) == 0
    assert outside.exists() and (d / "note.txt").exists() and (d / "broken.jsonl").exists()
    assert cli_cache.mcp_log_files("..") == [] and cli_cache.mcp_log_files("a/b") == []


def test_startup_sweep_removes_all_of_this_slug_only(cache):
    ours = [_log(cache, MINE, "a.jsonl"), _log(cache, OTHER, "b.jsonl")]
    elsewhere = _log(cache, MINE, "c.jsonl", slug="-home-u-other-project")
    assert cli_cache.remove_all({SLUG}) == 2
    assert not any(p.exists() for p in ours)
    assert elsewhere.exists(), "다른 프로젝트(슬러그)의 로그를 지웠다"


def test_session_release_reclaims_its_mcp_logs(cache, reclaimer):
    s = _session(reclaimer, MINE)
    mine, other = _log(cache, MINE, "a.jsonl"), _log(cache, OTHER, "b.jsonl")
    s.release()
    assert reclaimer.wait_idle(5)
    assert not mine.exists() and other.exists()
    assert reclaimer.snapshot()["removed_total"] == 1


def test_release_without_reclaimer_leaves_logs_for_startup_sweep(cache):
    s = _session(None, MINE)
    mine = _log(cache, MINE, "a.jsonl")
    s.release()
    assert mine.exists()


def test_files_older_than_the_connection_are_not_opened(cache, monkeypatch):
    old = _log(cache, MINE, "old.jsonl")
    t = 1_000_000.0
    os.utime(old, (t, t))
    opened = []
    real = cli_cache._first_line
    monkeypatch.setattr(cli_cache, "_first_line", lambda p: opened.append(p) or real(p))
    assert cli_cache.remove_claims([_claim(MINE, since=t + 3600)]) == 0
    assert old.exists() and opened == []


def test_late_reclaim_keeps_logs_of_the_connection_that_restored_the_same_session(cache, reclaimer, monkeypatch):
    """옛 연결 A의 회수가 밀린 사이 같은 세션 id를 복원한 새 연결 B의 로그는 남는다 — 소유권은 종료 때 확인하고 삭제는 뒤에 일어난다.
    수정 전: A의 지연 회수가 B의 로그를 지웠다(2026-12-08 재현)."""
    gate = threading.Event()
    real = cli_cache.remove_claims
    monkeypatch.setattr(cli_cache, "remove_claims", lambda claims: gate.wait(5) and real(claims))
    reg = SessionRegistry()
    a = _session(reclaimer, MINE, registry=reg)
    a.note_sdk_session(MINE)
    a_log = _log(cache, MINE, "a.jsonl")
    a.release()
    reg.detach(a.id)
    b = _session(reclaimer, registry=reg)
    b.note_sdk_session(MINE)
    b_log = _log(cache, MINE, "b.jsonl")
    later = time.time() + 5
    os.utime(b_log, (later, later))
    gate.set()
    assert reclaimer.wait_idle(5)
    assert not a_log.exists(), "옛 연결의 로그를 회수하지 않았다"
    assert b_log.exists(), "옛 연결의 지연 회수가 같은 세션을 복원한 새 연결의 로그를 지웠다"


def test_mass_disconnect_uses_one_thread_and_one_scan_per_batch(cache, reclaimer, monkeypatch):
    """끊김마다 스레드를 띄우고 폴더를 다시 훑지 않는다 — 수정 전: 300 끊김에 스레드 300 · 훑기 300회(2026-12-08 실측)."""
    gate = threading.Event()
    scans = []
    real_files = cli_cache.mcp_log_files
    monkeypatch.setattr(cli_cache, "mcp_log_files", lambda slug: scans.append(slug) or real_files(slug))
    real = cli_cache.remove_claims
    monkeypatch.setattr(cli_cache, "remove_claims", lambda claims: gate.wait(5) and real(claims))
    baseline = _reclaim_threads()
    first = _session(reclaimer, OTHER)
    first.release()
    sessions, logs = [], []
    for i in range(50):
        sid = f"{i:08d}-0000-4000-8000-000000000000"
        sessions.append(_session(reclaimer, sid))
        logs.append(_log(cache, sid, f"{i}.jsonl"))
    for s in sessions:
        s.release()
    assert _reclaim_threads() - baseline == 1, "끊김마다 스레드를 띄웠다"
    gate.set()
    assert reclaimer.wait_idle(5)
    assert not any(p.exists() for p in logs)
    assert len(scans) <= 2, f"밀린 요청을 모으지 않고 {len(scans)}번 훑었다"


def test_thread_start_failure_does_not_break_release(cache, reclaimer, monkeypatch, tmp_path):
    """회수 스레드를 못 만들어도 `release()`는 예외 없이 끝까지 간다 — 수정 전: 예외가 새어 스풀 회수 · `registry.detach`를 건너뛰었다."""
    from deepassist import config
    root = tmp_path / ".claude"
    proj = root / "projects" / SLUG
    (proj / MINE / "tool-results").mkdir(parents=True)
    (proj / f"{MINE}.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(config, "CLAUDE_CONFIG_DIR", str(root))
    real_start = threading.Thread.start

    def boom(self):
        if self.name == "mcp-log-reclaim":
            raise RuntimeError("can't start new thread")
        return real_start(self)

    monkeypatch.setattr(threading.Thread, "start", boom)
    s = _session(reclaimer, MINE)
    s.release()
    assert not (proj / f"{MINE}.jsonl").exists() and not (proj / MINE).exists()
    assert reclaimer.snapshot()["dropped_total"] == 1
    monkeypatch.setattr(threading.Thread, "start", real_start)
    log = _log(cache, MINE, "a.jsonl")
    assert reclaimer.submit(_claim(MINE)) and reclaimer.wait_idle(5)
    assert not log.exists(), "한 번 실패한 뒤 회수기가 다시 서지 않는다"


def test_unreadable_folder_does_not_stop_the_scan(cache, monkeypatch):
    """폴더 하나를 읽지 못해도(권한 · 사라짐) 나머지 폴더를 훑는다 — 수정 전: 예외로 훑기 전체가 멈췄다."""
    logs = [_log(cache, MINE, "a.jsonl", server=s) for s in ("aaa", "bad", "zzz")]
    real = os.listdir

    def listdir(p):
        if str(p).endswith("mcp-logs-bad"):
            raise PermissionError(13, "Permission denied", p)
        if str(p).endswith("mcp-logs-zzz"):
            raise FileNotFoundError(2, "No such file or directory", p)
        return real(p)

    monkeypatch.setattr(cli_cache.os, "listdir", listdir)
    assert cli_cache.remove_claims([_claim(MINE)]) == 1
    assert cli_cache.remove_all({SLUG}) == 0
    monkeypatch.setattr(cli_cache.os, "listdir", real)
    assert [p.exists() for p in logs] == [False, True, True]


def test_release_does_not_block_the_event_loop(cache, reclaimer, monkeypatch):
    """회수는 루프 밖에서 — 루프에서 돌면 동시 끊김 30개 · 로그 3000개에 1.5초 멈췄다(2026-12-05 리뷰)."""
    import asyncio
    gate = threading.Event()
    done = threading.Event()

    def slow(claims):
        gate.wait(5)
        done.set()
        return 0

    monkeypatch.setattr(cli_cache, "remove_claims", slow)
    s = _session(reclaimer, MINE)

    async def main():
        t0 = time.perf_counter()
        s.release()
        took = time.perf_counter() - t0
        gate.set()
        await asyncio.get_running_loop().run_in_executor(None, done.wait, 5)
        return took

    assert asyncio.run(main()) < 0.5
    assert done.is_set()


def test_reclaimer_is_owned_by_app_state_and_wired_to_sessions():
    """모듈 수준 가변 상태 금지 — 회수기는 `app.state`가 하나 소유하고 핸들러가 생성자로 받아 세션에 건넨다(소스 대조, test_server_load와 같은 방식)."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "deepassist"
    main = (root / "main.py").read_text(encoding="utf-8")
    handler = (root / "ws" / "handler.py").read_text(encoding="utf-8")
    assert "app.state.log_reclaimer = LogReclaimer()" in main
    assert "websocket.app.state.log_reclaimer" in main
    assert "session.log_reclaimer = self.log_reclaimer" in handler
    src = (root / "cli_cache.py").read_text(encoding="utf-8")
    assert "\n_scan_lock" not in src and "= LogReclaimer()" not in src
