"""형태가 잘못된 프레임 하나가 연결을 끝내지 않는다 — 진행 중인 턴도 그대로 간다.

## 왜 이 테스트가 있나

수신 루프는 `receive_json()`과 `decode()`를 예외 처리 없이 불렀다. JSON이 아닌 텍스트(`JSONDecodeError`) · 배열
(`AttributeError: 'list' object has no attribute 'get'`) · 비dict payload 하나로 `handle()`이 `except Exception`에 떨어져
`logger.exception` 뒤 `finally`로 갔다 — 그 연결의 **진행 중인 턴이 취소되고 세션이 회수된다**. 클라는 close 프레임도
받지 못했다(2026-11-04 `tools/harness/server_stability.py` 실서버 실측 "no close frame received or sent").

고정하는 계약
  · `decode()`는 어떤 입력에도 `(str, dict)`를 돌려준다.
  · JSON이 아닌 프레임 · type 없는 프레임은 WARNING 한 줄로 버리고 연결을 유지한다(뒤따르는 ping에 pong).
  · 진행 중인 턴은 취소되지 않는다(실행 태스크가 정상 종료까지 간다).

## 음성 대조 (수정 전 `protocol.py`·`ws/handler.py`로 이 파일을 돌려 실패를 확인했다, 2026-11-04)
  · decode 테스트와 handler 테스트 둘 다 실패한다 — 첫 잘못된 프레임에서 수신 루프가 끝나 pong이 없다.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from deepassist import config
from deepassist.protocol import MessageType as MT
from deepassist.protocol import decode
from deepassist.serverload import ServerLoad
from deepassist.skills import SkillCatalog
from deepassist.ws import handler
from deepassist.ws.access_log import RepeatSuppressor
from deepassist.ws.registry import SessionRegistry

from test_transcript_handler import FakeWS
from test_transcript_sync import FakeClient


@pytest.mark.parametrize("raw, expected", [
    ({"type": "ping", "payload": {"a": 1}}, ("ping", {"a": 1})),
    ({"type": "ping"}, ("ping", {})),
    ({"type": "ping", "payload": None}, ("ping", {})),
    ({"type": "ping", "payload": "str"}, ("ping", {})),
    ({"type": "ping", "payload": [1]}, ("ping", {})),
    ({"type": 3, "payload": {}}, ("", {})),
    ([1, 2], ("", {})),
    ("text", ("", {})),
    (None, ("", {})),
    (5, ("", {})),
])
def test_decode_never_raises(raw, expected):
    assert decode(raw) == expected


class RaisingWS(FakeWS):
    """inbox의 예외 인스턴스는 starlette `receive_json()`처럼 던진다(프레임은 이미 소비됨)."""

    async def receive_json(self):
        msg = await self.inbox.get()
        if isinstance(msg, BaseException):
            raise msg
        if msg is None:
            raise handler.WebSocketDisconnect()
        return msg


class SlowOrchestrator:
    finished: list[bool] = []

    def __init__(self):
        pass

    async def run(self, session, prompt, steer=None):
        try:
            await asyncio.sleep(0.3)
            SlowOrchestrator.finished.append(True)
        except asyncio.CancelledError:
            SlowOrchestrator.finished.append(False)
            raise
        await self.finish_turn(session)

    async def finish_turn(self, session, stopped=False):
        await session.bridge.send(MT.AGENT_COMPLETE, {"response": ""})


@pytest.fixture
def wired(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CLAUDE_CONFIG_DIR", str(tmp_path / ".claude"))
    monkeypatch.setattr(config, "REQUIRE_IDENTITY", False)
    monkeypatch.setattr(handler, "Orchestrator", SlowOrchestrator)
    SlowOrchestrator.finished = []


def test_malformed_frames_keep_connection_and_running_turn(wired, caplog):
    ws = RaisingWS(FakeClient())
    bad = [json.JSONDecodeError("Expecting value", "not json", 0), KeyError("text"),
           [1, 2], "str", {"payload": None}, {"type": "ping", "payload": "x"}]

    async def main():
        task = asyncio.create_task(handler.WSHandler(
            ws, ServerLoad(), RepeatSuppressor(), SessionRegistry(), SkillCatalog("")).handle())
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "hi"}})
        await asyncio.sleep(0.05)
        for b in bad:
            ws.inbox.put_nowait(b)
        ws.inbox.put_nowait({"type": MT.PING, "payload": {}})
        await asyncio.sleep(0.6)
        alive = not task.done()
        ws.inbox.put_nowait(None)
        await asyncio.wait_for(task, 5)
        return alive

    alive = asyncio.run(main())
    assert alive, "잘못된 프레임에서 수신 루프가 끝났다"
    assert len(ws.of(MT.PONG)) == 2, "잘못된 프레임 뒤의 ping에 응답하지 않았다"
    assert SlowOrchestrator.finished == [True], "잘못된 프레임이 진행 중인 턴을 취소했다"
    assert len(ws.of(MT.AGENT_COMPLETE)) == 1
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
