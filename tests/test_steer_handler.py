"""실행 중 추가 지시 — handler 배선(설계 docs/design/mid-turn-steering.html §06·§07 handler 절 · D4·D10·D14).

가짜 WebSocket(test_transcript_handler의 FakeWS)이 클라 역할을 하고, 가짜 오케스트레이터가 CLI처럼 채널의 lifecycle을
올린다. 종료 통지는 **실제** `Orchestrator.finish_turn`을 거쳐 `agent_complete.steers`가 와이어에 실리는지 본다.

고정하는 계약
  · 광고(`session_init.config.steer`·`steer_limits`)와 수신 분기는 같은 판정값 — 광고 없는 연결의 `user_steer`는 `unsupported`.
  · 유휴면 `not_running`, 실행 중이면 `accepted` → lifecycle 전이가 `steer_status`로 중계된다.
  · 중지(`stop_request`)는 채널을 **동기로** 닫는다 — 즉시 나가는 `agent_complete.steers`에 미종결이 `dropped/stopped`로 적힌다(D14).
  · 노브가 꺼진 연결은 `run(session, prompt)` 호출 형태까지 종전과 같다.

음성 대조(2026-10-11): stop_request 분기의 동기 `close("stopped")`를 지우면 `test_stop_closes_channel_before_notice`가
실패한다(요약이 열린 채널을 읽어 사유가 비거나 상태가 남는다).
"""
from __future__ import annotations

import asyncio

import pytest

from deepassist import config
from deepassist.orchestrator import Orchestrator
from deepassist.protocol import MessageType as MT
from deepassist.ws import handler

from test_transcript_handler import FakeClient, FakeWS, _drive


class SteerOrchestrator:
    """CLI처럼 행동하는 실행: 추가 지시가 들어오면 lifecycle을 올리고, `hold`초 뒤에 턴을 끝낸다."""
    hold = 0.3
    calls: list[dict] = []

    async def run(self, session, prompt, steer=None):
        SteerOrchestrator.calls.append({"prompt": prompt, "steer": steer})
        session.begin_turn()
        try:
            t0 = asyncio.get_running_loop().time()
            while asyncio.get_running_loop().time() - t0 < self.hold:
                await asyncio.sleep(0.02)
                if steer is not None:
                    for item in list(steer.items.values()):
                        if item.state == "accepted":
                            steer.on_lifecycle(item.id, "queued")
                            steer.on_lifecycle(item.id, "started")
        except asyncio.CancelledError:
            if steer is not None:
                steer.close("stopped")
            raise
        if steer is not None:
            for item in steer.items.values():
                steer.on_lifecycle(item.id, "completed")
            steer.close("turn_ending")
        await Orchestrator.finish_turn(Orchestrator(), session, {"response": "ok"})

    async def finish_turn(self, session, result_payload=None, *, stopped=False):
        await Orchestrator.finish_turn(Orchestrator(), session, result_payload, stopped=stopped)


@pytest.fixture
def wired(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CLAUDE_CONFIG_DIR", str(tmp_path / ".claude"))
    monkeypatch.setattr(config, "REQUIRE_IDENTITY", False)
    monkeypatch.setattr(config, "TRANSCRIPT_SYNC", False)
    monkeypatch.setattr(config, "STEER_MAX_CHARS", 50)
    monkeypatch.setattr(handler, "Orchestrator", SteerOrchestrator)
    SteerOrchestrator.calls = []
    SteerOrchestrator.hold = 0.3
    return monkeypatch


def _steer_on(monkeypatch, on: bool):
    monkeypatch.setattr(handler._steer, "steer_supported", lambda: on)


def _statuses(ws, sid):
    return [(p["state"], p.get("reason")) for p in ws.of(MT.STEER_STATUS) if p["id"] == sid]


async def _settle(ws, msg_type, n=1, timeout=3.0):
    for _ in range(int(timeout / 0.02)):
        if len(ws.of(msg_type)) >= n:
            return
        await asyncio.sleep(0.02)


def test_advertised_only_when_supported(wired):
    for on in (True, False):
        _steer_on(wired, on)
        ws = FakeWS(FakeClient())

        async def script(ws):
            await asyncio.sleep(0.05)
        asyncio.run(_drive(ws, script))
        cfg = ws.of(MT.SESSION_INIT)[0]["config"]
        if on:
            assert cfg["steer"] is True
            assert cfg["steer_limits"] == {"max_chars": 50, "max_per_turn": config.STEER_MAX_PER_TURN}
        else:
            assert "steer" not in cfg and "steer_limits" not in cfg, "꺼져 있으면 키 자체를 넣지 않는다"


def test_off_connection_rejects_steer_and_calls_run_like_before(wired):
    _steer_on(wired, False)
    ws = FakeWS(FakeClient())

    async def script(ws):
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "a"}})
        await asyncio.sleep(0.05)
        ws.inbox.put_nowait({"type": MT.USER_STEER, "payload": {"id": "s1s1s1s1", "prompt": "x"}})
        await _settle(ws, MT.AGENT_COMPLETE)
    asyncio.run(_drive(ws, script))
    assert _statuses(ws, "s1s1s1s1") == [("rejected", "unsupported")]
    assert SteerOrchestrator.calls[0]["steer"] is None
    assert "steers" not in ws.of(MT.AGENT_COMPLETE)[0]


def test_idle_rejects_not_running(wired):
    _steer_on(wired, True)
    ws = FakeWS(FakeClient())

    async def script(ws):
        ws.inbox.put_nowait({"type": MT.USER_STEER, "payload": {"id": "s1s1s1s1", "prompt": "x"}})
        await _settle(ws, MT.STEER_STATUS)
    asyncio.run(_drive(ws, script))
    assert _statuses(ws, "s1s1s1s1") == [("rejected", "not_running")]


def test_not_running_leaves_a_warning_with_diagnostics(wired, caplog):
    _steer_on(wired, True)
    ws = FakeWS(FakeClient())

    async def script(ws):
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "a", "client_turn": 7}})
        await _settle(ws, MT.AGENT_COMPLETE)
        await asyncio.sleep(0.1)
        ws.inbox.put_nowait({"type": MT.USER_STEER, "payload": {"id": "s9s9s9s9", "prompt": "x"}})
        await _settle(ws, MT.STEER_STATUS)
    with caplog.at_level("INFO", logger="deepassist.ws.handler"):
        asyncio.run(_drive(ws, script))
    assert _statuses(ws, "s9s9s9s9") == [("rejected", "not_running")]
    lines = [r for r in caplog.records if "not_running" in r.getMessage()]
    assert lines, "not_running 거절이 로그에 남지 않았다"
    assert all(r.levelname == "WARNING" for r in lines), "기본 로그 레벨(WARNING)에서 보이려면 WARNING이어야 한다"
    text = lines[0].getMessage()
    assert "직전 턴 종료 통지 전송=True" in text and "client_turn=7" in text, text


def test_pong_reports_whether_a_turn_is_running_and_echoes_seq(wired):
    _steer_on(wired, True)
    ws = FakeWS(FakeClient())

    async def script(ws):
        ws.inbox.put_nowait({"type": MT.PING, "payload": {"seq": 1}})
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "a", "client_turn": 1}})
        ws.inbox.put_nowait({"type": MT.PING, "payload": {"seq": 2}})
        await _settle(ws, MT.AGENT_COMPLETE)
        await asyncio.sleep(0.1)
        ws.inbox.put_nowait({"type": MT.PING, "payload": {"seq": 3}})
        ws.inbox.put_nowait({"type": MT.PING, "payload": {}})
        await _settle(ws, MT.PONG, n=4)
    asyncio.run(_drive(ws, script))
    pongs = ws.of(MT.PONG)
    assert pongs == [{"turn_running": False, "seq": 1}, {"turn_running": True, "seq": 2},
                     {"turn_running": False, "seq": 3}, {"turn_running": False}], pongs


def test_idle_pong_always_follows_the_completion_notice(wired):
    _steer_on(wired, True)
    ws = FakeWS(FakeClient())

    async def script(ws):
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "a", "client_turn": 1}})
        for seq in range(1, 40):
            ws.inbox.put_nowait({"type": MT.PING, "payload": {"seq": seq}})
            await asyncio.sleep(0.01)
        await _settle(ws, MT.AGENT_COMPLETE)
        await asyncio.sleep(0.1)
    asyncio.run(_drive(ws, script))
    seen = [m for m in ws.sent if m["type"] in (MT.PONG, MT.AGENT_COMPLETE)]
    done_at = next(i for i, m in enumerate(seen) if m["type"] == MT.AGENT_COMPLETE)
    pongs = [(i, m["payload"]["turn_running"]) for i, m in enumerate(seen) if m["type"] == MT.PONG]
    assert all(i > done_at for i, running in pongs if not running), \
        "turn_running=false pong이 완료 통지보다 앞서면 클라가 멀쩡한 턴을 잃은 것으로 오판한다"
    assert any(running for _, running in pongs), "양성 대조: 턴이 도는 동안의 pong은 true여야 한다"


def test_turn_received_and_connection_end_are_logged_without_the_prompt_text(wired, caplog):
    _steer_on(wired, True)
    ws = FakeWS(FakeClient())

    async def script(ws):
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "비밀번호는 abc123", "client_turn": 5}})
        await _settle(ws, MT.AGENT_COMPLETE)
        await asyncio.sleep(0.1)
    with caplog.at_level("INFO", logger="deepassist.ws.access"):
        asyncio.run(_drive(ws, script))
    lines = [r.getMessage() for r in caplog.records if r.name == "deepassist.ws.access"]
    received = [l for l in lines if l.startswith("턴 수신")]
    ended = [l for l in lines if l.startswith("연결 종료")]
    assert len(received) == 1 and "client_turn=5" in received[0] and "프롬프트 12자" in received[0], lines
    assert "abc123" not in " ".join(lines), "프롬프트 본문을 로그에 남기면 안 된다"
    assert len(ended) == 1 and "받은 턴 1건" in ended[0] and "마지막 턴 종료 통지 전송=예" in ended[0], ended


def test_connection_end_line_separates_never_received_from_lost_notice():
    ident = {"emp_no": "E1"}
    assert "받은 턴 0건" in handler.format_connection_end_line(ident, "s", 0, False, False)
    assert "전송=해당 없음" in handler.format_connection_end_line(ident, "s", 0, False, False)
    assert "전송=아니오" in handler.format_connection_end_line(ident, "s", 2, False, True)
    assert "종료 시 실행 중 턴=있음" in handler.format_connection_end_line(ident, "s", 2, False, True)
    assert handler.pong_payload({"seq": True}, True) == {"turn_running": True}
    assert handler.pong_payload({"seq": "1"}, False) == {"turn_running": False}
    assert handler.pong_payload(None, False) == {"turn_running": False}


def test_accepted_then_lifecycle_relayed_and_summarized(wired):
    _steer_on(wired, True)
    ws = FakeWS(FakeClient())

    async def script(ws):
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "a"}})
        await asyncio.sleep(0.05)
        ws.inbox.put_nowait({"type": MT.USER_STEER, "payload": {"id": "s1s1s1s1", "prompt": "보안만"}})
        ws.inbox.put_nowait({"type": MT.USER_STEER, "payload": {"id": "s2s2s2s2", "prompt": "x" * 51}})
        await _settle(ws, MT.AGENT_COMPLETE)
        await asyncio.sleep(0.05)
    asyncio.run(_drive(ws, script))
    assert _statuses(ws, "s1s1s1s1") == [("accepted", None), ("queued", None), ("started", None), ("completed", None)]
    assert _statuses(ws, "s2s2s2s2") == [("rejected", "too_long")]
    done = ws.of(MT.AGENT_COMPLETE)[0]
    assert done["steers"] == [{"id": "s1s1s1s1", "state": "completed"}]
    ch = SteerOrchestrator.calls[0]["steer"]
    assert ch is not None and ch.closed_reason == "turn_ending"


def test_stop_closes_channel_before_notice(wired):
    """D14 — stop_request의 agent_complete는 run()의 finally보다 먼저 나간다. 그때 채널은 이미 닫혀 있어야 한다."""
    _steer_on(wired, True)
    SteerOrchestrator.hold = 5.0
    ws = FakeWS(FakeClient())

    async def script(ws):
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "a"}})
        await asyncio.sleep(0.05)
        ws.inbox.put_nowait({"type": MT.USER_STEER, "payload": {"id": "s1s1s1s1", "prompt": "보안만"}})
        await _settle(ws, MT.STEER_STATUS, 3)
        ws.inbox.put_nowait({"type": MT.STOP_REQUEST, "payload": {}})
        await _settle(ws, MT.AGENT_COMPLETE)
        ws.inbox.put_nowait({"type": MT.USER_STEER, "payload": {"id": "s3s3s3s3", "prompt": "late"}})
        await _settle(ws, MT.STEER_STATUS, 5)
    asyncio.run(_drive(ws, script))
    done = ws.of(MT.AGENT_COMPLETE)[0]
    assert done["stopped"] is True
    assert done["steers"] == [{"id": "s1s1s1s1", "state": "dropped", "reason": "stopped"}]
    assert _statuses(ws, "s1s1s1s1")[-1] == ("dropped", "stopped")
    assert _statuses(ws, "s3s3s3s3") == [("rejected", "not_running")]


def test_second_user_message_still_busy(wired):
    """추가 지시가 생겨도 `user_message`의 busy 거절은 그대로다(구버전 클라 경로 · D3)."""
    _steer_on(wired, True)
    SteerOrchestrator.hold = 0.4
    ws = FakeWS(FakeClient())

    async def script(ws):
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "a", "client_turn": 1}})
        await asyncio.sleep(0.05)
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "b", "client_turn": 2}})
        await _settle(ws, MT.AGENT_COMPLETE)
    asyncio.run(_drive(ws, script))
    errs = ws.of(MT.ERROR)
    assert errs and errs[0]["code"] == "busy" and errs[0]["client_turn"] == 2
