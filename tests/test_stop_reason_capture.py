""""예고만 하고 종료"의 원인을 가르는 `stop_reason` 관측 (2026-10-23).

"~을 먼저 확인하겠습니다"만 남기고 턴이 끝나는 신고가 세 번째(2026-07-26 · 07-29 · 10-23)다. 서버 로그로는
① 모델이 스스로 멈춤(`end_turn`) ② 도구를 부르려 했는데 게이트웨이가 tool_use 블록을 떨어뜨림(`tool_use`인데
블록 0개) ③ 출력 상한에 잘림(`max_tokens`)이 똑같이 보였다. `stop_reason`은 SDK 메시지 객체에 없고
`message_delta` 스트림 이벤트에만 실리므로 `_translate`가 거기서 건져 턴 요약에 `stop=`으로 찍고, ②③은 WARNING.

⚠ 음성 대조(2026-10-23): 구현 전 코드에서는 `turn_stop_reasons`가 없어 전부 AttributeError/실패.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
from pathlib import Path

import pytest

from deepassist.orchestrator import Orchestrator
from deepassist.turn_summary import log_turn_summary

_spec = importlib.util.spec_from_file_location("nf", Path(__file__).with_name("test_subagent_notifications.py"))
F = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(F)


class StreamEvent:
    def __init__(self, event, parent_tool_use_id=None):
        self.event = event
        self.parent_tool_use_id = parent_tool_use_id


def _delta(stop_reason, parent=None):
    return StreamEvent({"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": {}}, parent)


def _records(caplog, session, response="먼저 확인하겠습니다."):
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="deepassist.turn_summary"):
        log_turn_summary(session, {"response": response, "metrics": {"num_turns": 1}}, stopped=False)
    return [r.getMessage() for r in caplog.records]


def test_translate_records_stop_reason_from_message_delta():
    s = F._session()
    asyncio.run(Orchestrator()._translate(s, _delta("tool_use")))
    asyncio.run(Orchestrator()._translate(s, _delta("end_turn")))
    assert s.turn_stop_reasons == ["tool_use", "end_turn"]


def test_subagent_stream_events_are_not_counted():
    """서브에이전트(parent_tool_use_id 있음)의 stop_reason은 메인 턴 판정을 오염시키지 않는다."""
    s = F._session()
    asyncio.run(Orchestrator()._translate(s, _delta("max_tokens", parent="toolu_sub")))
    assert s.turn_stop_reasons == []


def test_begin_turn_resets_stop_reasons():
    s = F._session()
    s.turn_stop_reasons.append("end_turn")
    s.begin_turn()
    assert s.turn_stop_reasons == []


def test_summary_shows_last_stop_reason_or_question_mark(caplog):
    s = F._session()
    assert any("stop=?" in m for m in _records(caplog, s))
    s.turn_stop_reasons = ["tool_use", "end_turn"]
    assert any("stop=end_turn" in m for m in _records(caplog, s))


def test_tool_use_without_tool_blocks_is_a_gateway_warning(caplog):
    """**신고 케이스의 판별** — 모델은 도구를 부르려 했는데(stop_reason=tool_use) 블록이 안 왔다 → 게이트웨이."""
    s = F._session(); s.turn_stop_reasons = ["tool_use"]
    msgs = _records(caplog, s)
    assert any("stop_reason=tool_use" in m and "게이트웨이" in m for m in msgs)


def test_tool_use_with_tool_blocks_is_normal(caplog):
    s = F._session(); s.turn_stop_reasons = ["tool_use"]; s.turn_tool_uses = {"t1": "mcp__knowledge__rag_search"}
    assert not any("게이트웨이" in m for m in _records(caplog, s))


def test_max_tokens_is_a_warning(caplog):
    s = F._session(); s.turn_stop_reasons = ["max_tokens"]
    assert any("stop_reason=max_tokens" in m for m in _records(caplog, s))


def test_end_turn_without_tools_is_not_a_gateway_warning(caplog):
    """모델이 스스로 멈춘 경우(end_turn)는 프롬프트/모델 행동 — 게이트웨이·상한 경고가 뜨면 오진이다."""
    s = F._session(); s.turn_stop_reasons = ["end_turn"]
    msgs = _records(caplog, s)
    assert not any("게이트웨이" in m or "stop_reason=max_tokens" in m for m in msgs)
    assert any("stop=end_turn" in m for m in msgs)


def test_stopped_turn_does_not_warn(caplog):
    s = F._session(); s.turn_stop_reasons = ["tool_use"]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="deepassist.turn_summary"):
        log_turn_summary(s, {"response": "", "metrics": {}}, stopped=True)
    assert not any("게이트웨이" in r.getMessage() for r in caplog.records)
