"""서브에이전트 라이프사이클 — 스폰 → ack → 종료가 `_translate`를 통해 이어지는가.

개념: `docs/concepts/subagent-spawn-vs-harvest.html`

## 왜 이 파일이 생겼나

`subagent.py`를 분리하면서 `_SUBAGENT_ACK_SECONDS` 임포트를 빠뜨렸는데 **279건이 전부
통과했다.** 이 경로를 지나는 테스트가 하나도 없었기 때문이다 — 손으로 스폰↔종료를 돌려
보고서야 `NameError`가 드러났다. 그 구멍을 메운다.

## 여기서 고정하는 것

  ① **스폰을 관측한다** — Agent ToolUseBlock을 보면 active_agents에 등록되고 UI에 알린다.
  ② **ack는 완료가 아니다** — 즉시(<ACK 임계) 돌아온 성공은 "백그라운드로 띄웠다"는 신호일
     뿐이다. 완료로 세면 active_agents가 비어 턴이 끝나고 **모델이 결과를 회수할 기회를 잃는다.**
  ③ **산출물 본문을 버리지 않는다** — 자연 완료한 서브에이전트의 ToolResult 내용은
     모델이 회수하지 않았더라도 서버가 담아 둔다(회수 안전망의 마지막 고리).
  ④ **서브에이전트 텍스트는 메인 답변으로 새지 않는다** — parent가 있는 메시지는
     `agent_text`가 아니라 활동 신호로만 나간다.
"""

from __future__ import annotations

import asyncio

import pytest

from deepassist.orchestrator import Orchestrator
from deepassist.protocol import MessageType as MT
from deepassist.subagent import _SUBAGENT_ACK_SECONDS
from deepassist.ws.session import Session


class FakeBridge:
    def __init__(self):
        self.sent: list[tuple[str, dict]] = []

    async def send(self, msg_type, payload):
        self.sent.append((msg_type, payload))

    def send_soon(self, msg_type, payload):
        self.sent.append((msg_type, payload))


def _session() -> Session:
    s = Session(FakeBridge())
    s.begin_turn()
    return s


def _of(session: Session, msg_type: str) -> list[dict]:
    return [p for t, p in session.bridge.sent if t == msg_type]


# ── 덕타이핑 SDK 메시지(실제 클래스명만 맞추면 _translate이 처리한다) ──
class ToolUseBlock:
    def __init__(self, name, tid, inp=None):
        self.name, self.id, self.input, self.type = name, tid, inp or {}, "tool_use"


class ToolResultBlock:
    def __init__(self, tid, content, is_error=False):
        self.tool_use_id, self.content, self.is_error = tid, content, is_error
        self.type = "tool_result"


class TextBlock:
    def __init__(self, text):
        self.text, self.type = text, "text"


class AssistantMessage:
    def __init__(self, content, parent=None):
        self.content, self.parent_tool_use_id, self.session_id = content, parent, "sid-1"


class UserMessage:
    def __init__(self, content, parent=None):
        self.content, self.parent_tool_use_id, self.session_id = content, parent, "sid-1"


def _run(*messages):
    """메시지들을 순서대로 _translate에 흘려보내고 세션을 돌려준다."""
    session = _session()
    orc = Orchestrator()

    async def go():
        for m in messages:
            await orc._translate(session, m)
    asyncio.run(go())
    return session


class TestSpawn:

    def test_spawn_is_observed_and_announced(self):
        s = _run(AssistantMessage([ToolUseBlock("Agent", "t1", {"description": "코드 검토"})]))
        assert "t1" in s.active_agents, "스폰을 놓치면 종료도 못 보고 턴이 먼저 끝난다"
        assert s.turn_agents_spawned == 1
        start = _of(s, MT.AGENT_ACTIVITY)[0]
        assert start["event"] == "start" and "코드 검토" in start["name"]

    def test_task_alias_is_also_a_spawn(self):
        # SDK v2.1.63에서 Task → Agent로 개명됐다. 두 이름을 모두 감시한다(§11).
        s = _run(AssistantMessage([ToolUseBlock("Task", "t9")]))
        assert "t9" in s.active_agents


class TestAckIsNotCompletion:

    def test_immediate_success_is_an_ack_not_an_end(self):
        """②  즉시 돌아온 성공은 '띄웠다'는 신호일 뿐 — 살려 두어야 회수 기회가 남는다."""
        s = _session()
        orc = Orchestrator()

        async def go():
            await orc._translate(s, AssistantMessage([ToolUseBlock("Agent", "t1")]))
            # start를 방금 찍었으므로 경과 시간은 ACK 임계 미만이다.
            await orc._translate(s, UserMessage([ToolResultBlock("t1", "started in background")]))
        asyncio.run(go())

        assert "t1" in s.active_agents, "ack를 완료로 세면 턴이 먼저 끝나 산출물을 잃는다"
        events = [p["event"] for p in _of(s, MT.AGENT_ACTIVITY)]
        assert events == ["start", "progress"], "ack는 진행 신호로만 노출한다"
        assert s.turn_agents == {}, "종료 카운터가 올라가면 안 된다"

    def test_slow_success_is_a_real_end(self):
        """ACK 임계를 넘겨 돌아오면 그것은 진짜 완료다."""
        s = _session()
        orc = Orchestrator()

        async def go():
            await orc._translate(s, AssistantMessage([ToolUseBlock("Agent", "t1")]))
            s.active_agents["t1"]["start"] -= (_SUBAGENT_ACK_SECONDS + 5)   # 오래 걸린 것으로
            await orc._translate(s, UserMessage([ToolResultBlock("t1", "검토 결과: 문제 3건")]))
        asyncio.run(go())

        assert "t1" not in s.active_agents
        assert s.turn_agents == {"done": 1}
        assert _of(s, MT.AGENT_ACTIVITY)[-1]["event"] == "end"

    def test_error_result_ends_as_error(self):
        s = _session()
        orc = Orchestrator()

        async def go():
            await orc._translate(s, AssistantMessage([ToolUseBlock("Agent", "t1")]))
            await orc._translate(s, UserMessage([ToolResultBlock("t1", "boom", is_error=True)]))
        asyncio.run(go())

        assert s.turn_agents == {"error": 1}, "실패는 즉시 돌아와도 ack가 아니다"


class TestHarvestSafetyNet:

    def test_completed_output_is_kept_even_without_model_harvest(self):
        """③  모델이 안 읽어도 서버가 담아 둔다 — 회수 안전망의 마지막 고리."""
        s = _session()
        orc = Orchestrator()

        async def go():
            await orc._translate(s, AssistantMessage([ToolUseBlock("Agent", "t1")]))
            s.active_agents["t1"]["start"] -= (_SUBAGENT_ACK_SECONDS + 5)
            await orc._translate(s, UserMessage([ToolResultBlock("t1", "핵심 발견 3건")]))
        asyncio.run(go())

        assert s.collected_outputs == ["핵심 발견 3건"], \
            "본문을 버리면 모델이 회수하지 않은 작업이 통째로 사라진다"

    def test_read_tool_counts_as_harvest_but_list_does_not(self):
        # 상태 조회를 회수로 세면 "회수했다"는 거짓 로그가 남는다(2026-07-30 실측).
        s = _run(AssistantMessage([ToolUseBlock("TaskOutput", "r1"),
                                   ToolUseBlock("TaskList", "r2")]))
        assert s.turn_harvests == 1 and s.turn_polls == 1


class TestSubagentTextDoesNotLeak:

    def test_inner_text_becomes_activity_not_answer(self):
        """④  서브에이전트 내부 발화가 메인 답변으로 새면 사용자가 남의 중간 결과를 읽는다."""
        s = _session()
        orc = Orchestrator()

        async def go():
            await orc._translate(s, AssistantMessage([ToolUseBlock("Agent", "t1")]))
            await orc._translate(s, AssistantMessage([TextBlock("내부 진행 중…")], parent="t1"))
        asyncio.run(go())

        assert _of(s, MT.AGENT_TEXT) == [], "메인 답변으로 새면 안 된다"
        assert _of(s, MT.AGENT_ACTIVITY)[-1]["event"] == "progress"

    def test_unknown_parent_is_ignored(self):
        # 시작을 못 본 부모의 진행 신호는 버린다(좀비 카드 방지).
        s = _run(AssistantMessage([TextBlock("고아 진행")], parent="없는-id"))
        assert _of(s, MT.AGENT_ACTIVITY) == []
