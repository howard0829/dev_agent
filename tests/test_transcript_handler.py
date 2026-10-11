"""세션 기록 동기화의 handler 배선 — 수신 루프를 실제로 돌린다.

설계: docs/design/client-owned-transcript.html §07 "예약 지점은 handler의 run_task 완료 콜백" ·
§06 핸드셰이크 · §18 L2(busy의 client_turn 에코).

가짜 WebSocket이 클라 역할을 한다: `sdk_transcript_append`를 받으면 오프셋 규칙대로 확인응답을
수신 큐에 넣는다. 가짜 오케스트레이터는 CLI처럼 **턴 도중에** 세션 파일에 줄을 덧붙인다.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from deepassist.skills import SkillCatalog
from deepassist import config
from deepassist.protocol import MessageType as MT
from deepassist.serverload import ServerLoad
from deepassist.ws import handler
from deepassist.ws.access_log import RepeatSuppressor
from deepassist.ws.registry import SessionRegistry

from test_transcript_sync import FakeClient, line

SID = "7b1f0c1e-8a7d-4e43-9a51-3f7c0f2b9d10"


class FakeWS:
    def __init__(self, client: FakeClient):
        self.headers = {"x-gtas-employee-no": "E1"}
        self.client = type("C", (), {"host": "10.0.0.9"})()
        self.peer = client
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.sent: list[dict] = []

    async def accept(self):
        pass

    async def close(self, code=1000, reason=""):
        pass

    async def send_json(self, data):
        data = json.loads(json.dumps(data))
        self.sent.append(data)
        if data["type"] == MT.SDK_TRANSCRIPT_APPEND:
            ack = self.peer.on_append(data["payload"])
            if ack is not None:
                self.inbox.put_nowait({"type": MT.SDK_TRANSCRIPT_ACK, "payload": ack})

    async def receive_json(self):
        msg = await self.inbox.get()
        if msg is None:
            raise handler.WebSocketDisconnect()
        return msg

    def of(self, t):
        return [m["payload"] for m in self.sent if m["type"] == t]


class FakeOrchestrator:
    """CLI처럼 턴 도중 세션 파일에 한 줄씩 덧붙이는 실행."""
    path = None
    lines_per_turn = 4
    step = 0.06

    def __init__(self):
        pass

    async def run(self, session, prompt):
        session.note_sdk_session(SID)
        FakeOrchestrator.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            for i in range(self.lines_per_turn):
                with FakeOrchestrator.path.open("ab") as fh:
                    fh.write(line(i, pad=20))
                await asyncio.sleep(self.step)
        except asyncio.CancelledError:
            # 취소돼도 CLI는 정리하며 마지막 줄을 쓴다 — 완료 콜백은 그 뒤에 발화한다.
            with FakeOrchestrator.path.open("ab") as fh:
                fh.write(line(99))
            raise
        await session.bridge.send(MT.AGENT_COMPLETE, {"response": "ok"})

    async def finish_turn(self, session, stopped=False):
        await session.bridge.send(MT.AGENT_COMPLETE, {"response": ""})


@pytest.fixture
def wired(tmp_path, monkeypatch):
    root = tmp_path / ".claude"
    monkeypatch.setattr(config, "CLAUDE_CONFIG_DIR", str(root))
    monkeypatch.setattr(config, "REQUIRE_IDENTITY", False)
    monkeypatch.setattr(config, "TRANSCRIPT_SYNC", True)
    monkeypatch.setattr(config, "TRANSCRIPT_LIVE_INTERVAL", 0.05)
    monkeypatch.setattr(config, "TRANSCRIPT_ACK_TIMEOUT", 1.0)
    monkeypatch.setattr(handler, "Orchestrator", FakeOrchestrator)
    FakeOrchestrator.path = root / "projects" / "-srv-agent" / f"{SID}.jsonl"
    return FakeOrchestrator.path


async def _drive(ws: FakeWS, script, registry: SessionRegistry | None = None):
    task = asyncio.create_task(handler.WSHandler(ws, ServerLoad(), RepeatSuppressor(),
                                                 registry or SessionRegistry(), SkillCatalog("")).handle())
    await script(ws)
    ws.inbox.put_nowait(None)                 # 연결 종료
    await asyncio.wait_for(task, 5)


def test_turn_syncs_live_then_commits_and_bytes_match(wired):
    path = wired
    client = FakeClient()
    ws = FakeWS(client)
    snapshot = {}

    async def script(ws):
        ws.inbox.put_nowait({"type": MT.WORKSPACE_METADATA, "payload": {"transcript": {"sync": 1}}})
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "hi", "client_turn": 1}})
        for _ in range(100):                   # commit이 올 때까지
            await asyncio.sleep(0.02)
            if ws.of(MT.SDK_TRANSCRIPT_COMMIT):
                break
        snapshot["server"] = path.read_bytes()  # release()가 지우기 전에

    asyncio.run(_drive(ws, script))
    init = ws.of(MT.SESSION_INIT)[0]
    assert init["transcript"]["sync"] == 1
    appends = ws.of(MT.SDK_TRANSCRIPT_APPEND)
    commits = ws.of(MT.SDK_TRANSCRIPT_COMMIT)
    assert len(appends) >= 2, "턴 도중 조각과 종료 조각이 따로 나가야 한다(D13)"
    first_commit_at = next(i for i, m in enumerate(ws.sent) if m["type"] == MT.SDK_TRANSCRIPT_COMMIT)
    first_append_at = next(i for i, m in enumerate(ws.sent) if m["type"] == MT.SDK_TRANSCRIPT_APPEND)
    complete_at = next(i for i, m in enumerate(ws.sent) if m["type"] == MT.AGENT_COMPLETE)
    assert first_append_at < complete_at, "턴이 끝나기 전에 이미 조각이 나갔다"
    assert complete_at < first_commit_at, "commit은 턴 종료 통지 뒤다(D12 — 종료를 기다리게 하지 않는다)"
    assert [c["client_turn"] for c in commits] == [1]
    assert commits[0]["resume_session_id"] == SID and commits[0]["complete"]
    assert bytes(client.files[(SID, "")]) == snapshot["server"]
    assert not path.exists(), "연결 종료 시 서버 작업 사본은 지금처럼 회수된다(G1)"


def test_busy_rejection_echoes_client_turn(wired):
    client = FakeClient()
    ws = FakeWS(client)
    FakeOrchestrator.step = 0.1

    async def script(ws):
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "a", "client_turn": 1}})
        await asyncio.sleep(0.05)
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "b", "client_turn": 2}})
        await asyncio.sleep(0.6)

    try:
        asyncio.run(_drive(ws, script))
    finally:
        FakeOrchestrator.step = 0.06
    busy = [e for e in ws.of(MT.ERROR) if e.get("code") == "busy"]
    assert busy and busy[0]["client_turn"] == 2


def test_busy_without_client_turn_keeps_old_shape(wired):
    client = FakeClient()
    ws = FakeWS(client)

    async def script(ws):
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "a"}})
        await asyncio.sleep(0.02)
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "b"}})
        await asyncio.sleep(0.4)

    asyncio.run(_drive(ws, script))
    busy = [e for e in ws.of(MT.ERROR) if e.get("code") == "busy"]
    assert busy and "client_turn" not in busy[0], "구버전 클라에는 필드를 더하지 않는다"


def test_knob_off_means_no_transcript_traffic(wired, monkeypatch):
    monkeypatch.setattr(config, "TRANSCRIPT_SYNC", False)
    client = FakeClient()
    ws = FakeWS(client)

    async def script(ws):
        ws.inbox.put_nowait({"type": MT.WORKSPACE_METADATA, "payload": {"transcript": {"sync": 1}}})
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "hi", "client_turn": 1}})
        await asyncio.sleep(0.5)

    asyncio.run(_drive(ws, script))
    assert "transcript" not in ws.of(MT.SESSION_INIT)[0]
    assert not ws.of(MT.SDK_TRANSCRIPT_APPEND) and not ws.of(MT.SDK_TRANSCRIPT_COMMIT)


def test_reset_mid_conversation_stops_old_files(wired):
    client = FakeClient()
    ws = FakeWS(client)

    async def script(ws):
        ws.inbox.put_nowait({"type": MT.WORKSPACE_METADATA, "payload": {"transcript": {"sync": 1}}})
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "hi", "client_turn": 1}})
        await asyncio.sleep(0.1)                # 턴이 도는 중에 새로고침
        n = len(ws.of(MT.SDK_TRANSCRIPT_APPEND))
        ws.inbox.put_nowait({"type": MT.SESSION_RESET, "payload": {}})
        await asyncio.sleep(0.4)
        ws.n_before = n

    asyncio.run(_drive(ws, script))
    assert len(ws.of(MT.SDK_TRANSCRIPT_APPEND)) == ws.n_before, "새로고침 뒤 옛 대화를 더 보내지 않는다"
    assert not ws.of(MT.SDK_TRANSCRIPT_COMMIT), "옛 턴의 완료 콜백이 commit을 보내면 안 된다"
