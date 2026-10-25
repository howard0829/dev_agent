"""기동 때 인스턴스 잠금 대기 — SIGTERM으로 내려가는 옛 인스턴스와 겹칠 때(`transcript_restore.prepare_at_startup` ·
`WSHandler`의 `startup` 게이트).

## 왜 이 테스트가 있나

SIGTERM을 받은 uvicorn은 듣기 소켓부터 닫고 열린 연결의 턴을 정리한다. 그 사이 새 인스턴스가 같은 포트로 떠서, 옛
인스턴스가 잠금과 세션 기록을 쥔 채 몇 초 겹쳤다. 새 인스턴스는 잠금을 곧바로 포기해 정리를 건너뛰었고, 재접속한 클라의
복원은 옛 인스턴스의 파일에 막혀 `exists`로 거절됐다(2026-10-26 종단 실측 0/3, 이전 rt-1·rt-2 포함 5/5 잠금 실패).

## 음성 대조
  · 수정 전 `transcript_restore.py`로 `test_startup_waits_for_lock_of_a_shutting_down_instance`가 실패(잠금 없음 · 정리 0회).
  · 수정 전 `ws/handler.py`로 `test_session_init_waits_for_startup_cleanup`이 실패(`startup` 인자 없음).
"""
from __future__ import annotations

import asyncio
import subprocess
import sys
import time

import pytest

from deepassist import config, transcript_restore as tr
from deepassist.protocol import MessageType as MT
from deepassist.serverload import ServerLoad
from deepassist.skills import SkillCatalog
from deepassist.ws import handler
from deepassist.ws.access_log import RepeatSuppressor
from deepassist.ws.registry import SessionRegistry

_HOLDER = ("import fcntl,sys,time\n"
           "f=open(sys.argv[1],'a+'); fcntl.flock(f.fileno(), fcntl.LOCK_EX); print('held', flush=True)\n"
           "time.sleep(float(sys.argv[2]))\n")


@pytest.fixture
def env(tmp_path, monkeypatch):
    agent = tmp_path / "agent"
    agent.mkdir()
    monkeypatch.setattr(config, "AGENT_CWD", str(agent))
    monkeypatch.setattr(config, "TRANSCRIPT_SYNC", True)
    monkeypatch.setattr(config, "TRANSCRIPT_RESTORE", True)
    monkeypatch.setattr(tr, "restore_available", lambda: True)
    monkeypatch.setattr(tr, "reap_orphan_clis", lambda: 0)
    swept: list = []
    monkeypatch.setattr(tr, "sweep_orphans", lambda age: swept.append(age) or 0)
    return agent, swept


def _hold(agent, seconds) -> subprocess.Popen:
    """옛 인스턴스 흉내 — 잠금을 쥐고 `seconds`초 뒤 끝난다(SIGTERM 뒤 턴 정리를 마치고 lifespan이 놓는 것과 같다)."""
    p = subprocess.Popen([sys.executable, "-c", _HOLDER, str(agent / tr._LOCK_NAME), str(seconds)],
                         stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "held"
    return p


def test_startup_waits_for_lock_of_a_shutting_down_instance(env, monkeypatch):
    agent, swept = env
    monkeypatch.setattr(config, "INSTANCE_LOCK_WAIT", 5.0)
    holder = _hold(agent, 0.8)
    try:
        t0 = time.monotonic()
        lock = asyncio.run(tr.prepare_at_startup("x"))
        waited = time.monotonic() - t0
    finally:
        holder.wait()
    assert lock is not None, "옛 인스턴스가 놓은 잠금을 기다려 얻어야 한다 — 포기하면 정리를 건너뛰고 복원이 exists로 진다"
    lock.close()
    assert swept == [0], "잠금을 얻었으면 정리한다"
    assert 0.5 < waited < 4.0


def test_startup_gives_up_after_the_bound_and_does_not_sweep(env, monkeypatch):
    """상한까지 못 얻으면 종전대로 — 같은 AGENT_CWD를 쓰는 살아 있는 인스턴스의 기록을 지우면 안 된다."""
    agent, swept = env
    monkeypatch.setattr(config, "INSTANCE_LOCK_WAIT", 0.5)
    holder = _hold(agent, 30)
    try:
        t0 = time.monotonic()
        assert asyncio.run(tr.prepare_at_startup("x")) is None
        assert time.monotonic() - t0 >= 0.5
    finally:
        holder.kill()
        holder.wait()
    assert swept == []


def test_zero_wait_keeps_the_previous_behavior(env, monkeypatch):
    agent, swept = env
    monkeypatch.setattr(config, "INSTANCE_LOCK_WAIT", 0)
    holder = _hold(agent, 30)
    try:
        t0 = time.monotonic()
        assert asyncio.run(tr.prepare_at_startup("x")) is None
        assert time.monotonic() - t0 < 0.5
    finally:
        holder.kill()
        holder.wait()
    assert swept == []


class _WS:
    def __init__(self):
        self.headers = {"x-gtas-employee-no": "E1"}
        self.client = type("C", (), {"host": "10.0.0.9"})()
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.sent: list[dict] = []

    async def accept(self):
        pass

    async def close(self, code=1000, reason=""):
        self.inbox.put_nowait(None)

    async def send_json(self, data):
        self.sent.append(data)

    async def receive_json(self):
        m = await self.inbox.get()
        if m is None:
            raise handler.WebSocketDisconnect()
        return m


def test_session_init_waits_for_startup_cleanup(monkeypatch):
    """정리 전에 세션이 시작되면 그 세션의 기록을 정리가 지운다 — session_init은 준비 신호 뒤에."""
    monkeypatch.setattr(config, "REQUIRE_IDENTITY", False)

    async def go():
        ready = asyncio.Event()
        ws = _WS()
        task = asyncio.create_task(handler.WSHandler(ws, ServerLoad(), RepeatSuppressor(), SessionRegistry(),
                                                     SkillCatalog(""), ready).handle())
        await asyncio.sleep(0.3)
        before = [m["type"] for m in ws.sent]
        ready.set()
        end = time.monotonic() + 3
        while MT.SESSION_INIT not in [m["type"] for m in ws.sent] and time.monotonic() < end:
            await asyncio.sleep(0.01)
        after = [m["type"] for m in ws.sent]
        ws.inbox.put_nowait(None)
        await asyncio.wait_for(task, 5)
        return before, after
    before, after = asyncio.run(go())
    assert MT.SESSION_INIT not in before, "기동 정리가 끝나기 전에 session_init이 나갔다"
    assert MT.SESSION_INIT in after
