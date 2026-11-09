"""실행 중 추가 지시 — 종료 게이트(설계 docs/design/mid-turn-steering.html §05 경우 A·B·C · D6 · D13).

실물 `Orchestrator.run`과 실물 `SteerChannel`을 돌리고, SDK `query`만 가짜로 바꾼다. 가짜 스트림은 CLI처럼 입력 스트림
(`SteerChannel.stream`)에서 추가 지시를 꺼내 lifecycle(`queued`→`started`→`completed`)을 채널에 올린다.

고정하는 계약
  · 경우 A — 도구 실행 중에 온 추가 지시는 `completed`로 마감되고 게이트를 막지 않는다.
  · 경우 B — 최종 답을 쓰는 중에 온 추가 지시가 큐에 있으면 첫 ResultMessage에서 닫지 않는다(게이트 사유 `steer`, D6).
    최종 답은 큐에서 꺼낸 후속 턴의 result #2다.
  · D13 — result #2가 오류이거나 비면 result #1을 유지한다(오류 안내는 따로 나간다).
  · 경우 C — 게이트가 비는 판정과 창 닫기 사이에 await가 없다. 그 틈에 도착한 추가 지시는 `turn_ending`으로 **거절**되어
    클라가 다음 메시지로 다시 보낸다 — 수락된 뒤 닫기에 휩쓸려 `dropped`로 사라지지 않는다.

음성 대조(2026-11-05): 게이트의 `gate = "steer"`를 지우면 경우 B가 result #1로 끝나 실패하고, `if gate is None:` 다음에
`await asyncio.sleep(0)`을 넣으면 경우 C의 늦은 지시가 수락(None)되어 실패한다(이 파일이 그 경합을 실제로 만든다).
"""
from __future__ import annotations

import asyncio

import pytest

from deepassist import orchestrator as orch_mod
from deepassist.orchestrator import Orchestrator
from deepassist.protocol import MessageType as MT
from deepassist.steer import SteerChannel, new_id

from test_subagent_notifications import (AssistantMessage, ResultMessage, TextBlock, ToolResultBlock, ToolUseBlock,
                                         UserMessage, _of, _session)

SID = "steer-0001"
LATE = "steer-late-01"


def error_result() -> ResultMessage:
    """오류 result. ⚠ 하위 클래스로 만들지 말 것 — `_translate`는 클래스 **이름**으로 가린다(§11 방어 패턴). 첫 초안은
    `class ErrorResult(ResultMessage)`라 메시지가 통째로 무시됐고, "R1 유지" 단언은 그 상태에서도 통과했다."""
    m = ResultMessage("")
    m.subtype, m.is_error = "error_during_execution", True
    return m


async def _none():
    return None


async def _no_disk(_s):
    return []


def _run(monkeypatch, make_stream, *, driver=None, gate_hook=None):
    """턴 하나를 돌린다. `make_stream(ch, ev)`가 가짜 query를, `driver(ch, ev)`가 사용자(추가 지시 보내기)를 맡는다."""
    session = _session()
    ch = SteerChannel(new_id(), max_chars=2000, max_per_turn=5, queue_timeout=10.0)
    session.active_steer = ch
    ev = {"tool_running": asyncio.Event, "writing": asyncio.Event}
    monkeypatch.setattr(orch_mod, "_SETTLE_STREAM_SECONDS", 1.0, raising=False)
    monkeypatch.setattr(orch_mod, "_SDK_OK", True)
    monkeypatch.setattr(orch_mod, "build_tap_transport", lambda prompt, options, cb: None)
    monkeypatch.setattr(Orchestrator, "_build_options", lambda self, s: object())
    monkeypatch.setattr(Orchestrator, "_synthesize", lambda self, s, c, o: _none())
    monkeypatch.setattr(orch_mod, "harvest_from_transcripts", _no_disk)
    if gate_hook is not None:
        real = Orchestrator._end_gate

        async def gate(s, **kw):
            result = await real(s, **kw)
            if result is None:
                gate_hook(ch)
            return result
        monkeypatch.setattr(Orchestrator, "_end_gate", staticmethod(gate))

    async def main():
        events = {k: v() for k, v in ev.items()}
        monkeypatch.setattr(orch_mod, "query", make_stream(ch, events), raising=False)
        task = asyncio.create_task(Orchestrator().run(session, "고쳐 줘", steer=ch))
        if driver is not None:
            await driver(ch, events)
        await asyncio.wait_for(task, 20)
    asyncio.run(main())
    return session, ch


async def _send_when(ch, event):
    await event.wait()
    assert ch.submit(SID, "보안만 봐 줘") is None


def _complete(session) -> dict:
    (done,) = _of(session, MT.AGENT_COMPLETE)
    return done


# ── 경우 A ──

def _case_a(ch, ev):
    async def fake_query(prompt, options):
        first = await prompt.__anext__()
        ch.on_lifecycle(first["uuid"], "started")
        yield AssistantMessage([ToolUseBlock("mcp__deepassist__read", "t1", {"file_path": "/src/a.py"})])
        ev["tool_running"].set()
        steer_msg = await prompt.__anext__()
        assert steer_msg["origin"] == {"kind": "human"} and steer_msg["priority"] == "next"
        ch.on_lifecycle(steer_msg["uuid"], "queued")
        ch.on_lifecycle(steer_msg["uuid"], "started")
        yield UserMessage([ToolResultBlock("t1", "본문")])
        yield AssistantMessage([TextBlock("A-FINAL")])
        ch.on_lifecycle(steer_msg["uuid"], "completed")
        yield ResultMessage("A-FINAL")
        await asyncio.sleep(30)
    return fake_query


def test_case_a_steer_during_tool_completes_and_turn_ends(monkeypatch):
    s, ch = _run(monkeypatch, _case_a, driver=lambda ch, ev: _send_when(ch, ev["tool_running"]))
    done = _complete(s)
    assert done["response"] == "A-FINAL"
    assert done["steers"] == [{"id": SID, "state": "completed"}]
    assert ch.closed_reason == "turn_ending"


# ── 경우 B · D13 ──

def _case_b(second):
    def make(ch, ev):
        async def fake_query(prompt, options):
            first = await prompt.__anext__()
            ch.on_lifecycle(first["uuid"], "started")
            yield AssistantMessage([TextBlock("R1")])
            ev["writing"].set()
            steer_msg = await prompt.__anext__()
            ch.on_lifecycle(steer_msg["uuid"], "queued")
            yield ResultMessage("R1")
            ch.on_lifecycle(steer_msg["uuid"], "started")
            yield AssistantMessage([TextBlock("R2")])
            yield second
            ch.on_lifecycle(steer_msg["uuid"], "completed")
            await asyncio.sleep(30)
        return fake_query
    return make


def test_case_b_queued_steer_holds_the_turn_and_result_2_is_final(monkeypatch):
    s, _ = _run(monkeypatch, _case_b(ResultMessage("R2")), driver=lambda ch, ev: _send_when(ch, ev["writing"]))
    done = _complete(s)
    assert done["response"] == "R2", "첫 ResultMessage에서 닫으면 큐의 추가 지시가 aclose와 함께 사라진다(D6)"
    assert done["steers"] == [{"id": SID, "state": "completed"}]


@pytest.mark.parametrize("second, label", [(error_result(), "오류"), (ResultMessage("   "), "빈 응답")])
def test_d13_failed_or_empty_result_2_keeps_result_1(monkeypatch, caplog, second, label):
    caplog.set_level("INFO", logger="deepassist.orchestrator")
    s, _ = _run(monkeypatch, _case_b(second), driver=lambda ch, ev: _send_when(ch, ev["writing"]))
    assert _complete(s)["response"] == "R1", f"{label}인 result #2가 직전 답을 덮었다"
    seen = [r for r in caplog.records if r.getMessage().startswith("ResultMessage 수신")]
    assert len(seen) == 2, "result #2가 처리되지 않았다 — 이 단언 없이는 위 단언이 판별력을 잃는다"
    if label == "오류":
        assert _of(s, MT.ERROR), "오류 안내는 덮지 않아도 사용자에게 나가야 한다"


# ── 경우 C ──

def _case_c(ch, ev):
    async def fake_query(prompt, options):
        first = await prompt.__anext__()
        ch.on_lifecycle(first["uuid"], "started")
        yield AssistantMessage([TextBlock("C-FINAL")])
        yield ResultMessage("C-FINAL")
        await asyncio.sleep(30)
    return fake_query


def test_case_c_steer_in_the_closing_gap_is_rejected_not_swallowed(monkeypatch):
    late: list = []

    def submit_at_next_tick(ch):
        asyncio.get_running_loop().call_soon(lambda: late.append(ch.submit(LATE, "이것도 해 줘")))

    s, ch = _run(monkeypatch, _case_c, gate_hook=submit_at_next_tick)
    assert late == ["turn_ending"], "판정과 닫기 사이에 await가 끼면 늦은 지시가 수락된 뒤 dropped로 사라진다"
    assert LATE not in ch.items
    assert "steers" not in _complete(s)
