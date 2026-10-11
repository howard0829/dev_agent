"""실행 태스크는 한 번만 취소한다 — 두 번째 취소가 `run()`의 정리(SDK `aclose()`)를 끊으면 CLI가 남는다.

중지·퇴거가 이미 취소한 실행 태스크를 연결 종료(`handle()`의 `finally`)가 다시 취소하면, 그 취소는 `run()`의
`finally`에서 위임 정산·`aclose()`를 기다리는 자리에 떨어진다. CancelledError는 `except Exception`을 지나므로
aclose가 건너뛰어지고 CLI 서브프로세스는 서버가 끝날 때까지 남는다(2026-10-11 실서버 실측: 퇴거마다·중지 직후
끊김마다 고아 CLI 1개 — 그 CLI가 서버 종료 때 LLM을 한 번 더 부르고 지운 세션 기록을 다시 만들었다).

가짜 오케스트레이터의 `run()`은 취소되면 `finally`에서 정리(aclose 흉내)를 기다리고, 끝까지 갔는지 기록한다.
"""
from __future__ import annotations

import asyncio

import pytest

from deepassist.skills import SkillCatalog
from deepassist import config
from deepassist.protocol import MessageType as MT
from deepassist.serverload import ServerLoad
from deepassist.ws import handler
from deepassist.ws.access_log import RepeatSuppressor
from deepassist.ws.registry import SessionRegistry

from test_transcript_handler import FakeWS
from test_transcript_sync import FakeClient

SID = "5c0ffee0-8a7d-4e43-9a51-3f7c0f2b9d10"


class CleanupOrchestrator:
    """취소되면 SDK aclose처럼 잠시 기다려 정리한다. `cleaned`: 정리가 끝까지 갔는가(끊겼으면 False)."""
    cleaned: list[bool] = []

    def __init__(self):
        pass

    async def run(self, session, prompt):
        session.note_sdk_session(SID)
        try:
            await asyncio.sleep(30)
        finally:
            try:
                await asyncio.sleep(0.2)           # aclose() — CLI 종료를 기다리는 자리
                CleanupOrchestrator.cleaned.append(True)
            except asyncio.CancelledError:
                CleanupOrchestrator.cleaned.append(False)
                raise

    async def finish_turn(self, session, stopped=False):
        await session.bridge.send(MT.AGENT_COMPLETE, {"response": ""})


@pytest.fixture
def wired(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CLAUDE_CONFIG_DIR", str(tmp_path / ".claude"))
    monkeypatch.setattr(config, "REQUIRE_IDENTITY", False)
    monkeypatch.setattr(handler, "Orchestrator", CleanupOrchestrator)
    CleanupOrchestrator.cleaned = []


def test_stop_then_disconnect_does_not_cut_cleanup(wired):
    ws = FakeWS(FakeClient())

    async def main():
        task = asyncio.create_task(handler.WSHandler(ws, ServerLoad(), RepeatSuppressor(), SessionRegistry(), SkillCatalog("")).handle())
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "hi"}})
        await asyncio.sleep(0.05)
        ws.inbox.put_nowait({"type": MT.STOP_REQUEST, "payload": {}})
        await asyncio.sleep(0.05)                # 중지된 턴이 정리(aclose)를 기다리는 중에
        ws.inbox.put_nowait(None)                # 연결 종료(재연결 버튼)
        await asyncio.wait_for(task, 5)

    asyncio.run(main())
    assert CleanupOrchestrator.cleaned == [True], "연결 종료가 중지된 턴의 정리를 다시 취소해 끊었다"


def test_eviction_does_not_cut_cleanup(wired):
    ws = FakeWS(FakeClient())
    registry = SessionRegistry()

    async def main():
        task = asyncio.create_task(handler.WSHandler(ws, ServerLoad(), RepeatSuppressor(), registry, SkillCatalog("")).handle())
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "hi"}})
        await asyncio.sleep(0.05)
        assert registry.owner_of(SID) is not None
        # 같은 사번의 다른 연결이 이 세션을 복원한다 — 옛 연결(턴 실행 중)을 퇴거한다.
        registry.attach("conn-b", lambda: None, "E1")
        why = await registry.evict(SID, "conn-b", 5)
        assert why == ""
        await asyncio.wait_for(task, 5)

    asyncio.run(main())
    assert CleanupOrchestrator.cleaned == [True], "퇴거 뒤 연결 정리가 실행 태스크를 다시 취소해 정리를 끊었다"
