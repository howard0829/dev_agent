"""병렬 서브에이전트를 기다리는 턴의 **drain 예산** — 일하는 에이전트는 시계로 끊지 않고, 끊었으면 사용자에게 알린다.

배경(2026-11-10, `tools/harness/subagent_parallel.py` 실측 — 실제 서버·SDK 0.2.174·CLI 2.1.310 · 가짜 LLM): 서브에이전트 10개가
진행을 계속 보고하며 일하는데도 첫 터미널 결과(예고문) 뒤 3600s(`_SUBAGENT_COLLECT_MAX_SECONDS`)에 drain 예산이 일괄로 끊었다.
남은 10개는 `finish_turn`이 `incomplete`로 닫아 화면에는 "완료 알림 없이 멈춤", 최종 답변은 예고문, 오류 프레임은 0건이었다
— 사용자에게는 "계속 진행돼야 할 턴이 조용히 끝남"이다. 경위: `memory/trouble_shootings/orchestration.md` 2026-11-10.

## 여기서 고정하는 것
  ① 진행 신호가 계속 오는 동안에는 벽시계 상한이 턴을 끊지 않는다(음성 대조: 종전 코드는 상한에서 끊는다).
  ② 무활동 창(`_DRAIN_BUDGET_SECONDS`)은 그대로 안전망이다 — 아무 신호도 없으면 끊는다.
  ③ 예산으로 끊은 턴은 `agent_complete` **앞에** `turn_truncated` 오류로 알린다(종전에는 WARNING 로그뿐).
"""

from __future__ import annotations

import asyncio

from deepassist import orchestrator as orch_mod
from deepassist.protocol import MessageType as MT

from test_subagent_notifications import (AssistantMessage, ResultMessage, SystemMessage, TextBlock, ToolResultBlock,
                                         ToolUseBlock, UserMessage, _of, _run_turn, notified)

PLACEHOLDER = "서브에이전트의 결과가 아직 오지 않아, 완료를 기다리는 중입니다."
FINAL = "최종 정리: 파트 A 검토 완료 — 이슈 3건."


def _spawn():
    yield AssistantMessage([ToolUseBlock("Agent", "t1", {"description": "파트 A 검토", "run_in_background": True})])
    yield SystemMessage("task_started", {"task_id": "a1", "tool_use_id": "t1", "task_type": "local_agent",
                                         "description": "파트 A 검토", "is_backgrounded": True})
    yield UserMessage([ToolResultBlock("t1", "Async agent launched successfully.")])
    yield AssistantMessage([TextBlock(PLACEHOLDER)])
    yield ResultMessage(PLACEHOLDER)


def _progress(k):
    return SystemMessage("task_progress", {"task_id": "a1", "tool_use_id": "t1", "description": f"read {k}",
                                           "usage": {"tool_uses": k}})


def _truncation_notice(*a):
    return orch_mod._truncation_notice(*a)


def _types(session):
    return [t for t, _ in session.bridge.sent]


class TestWorkingAgentsAreNotCutByTheClock:

    def test_progressing_agent_outlives_the_old_wall_clock_cap(self, monkeypatch):
        """① 무활동 창(1.0s)보다 짧은 간격으로 진행이 오면, 종전 절대 상한(1.0s로 줄임)을 3배 넘겨도 끝까지 기다린다.

        음성 대조: 종전 코드는 `orchestrator._SUBAGENT_COLLECT_MAX_SECONDS`로 클램프해 1s에 끊고 예고문 · `incomplete`로 끝났다.
        새 코드에서는 그 이름을 읽지 않으므로 아래 setattr은 무효다(`raising=False`).
        """
        monkeypatch.setattr(orch_mod, "_DRAIN_BUDGET_SECONDS", 1.0)
        monkeypatch.setattr(orch_mod, "_SUBAGENT_COLLECT_MAX_SECONDS", 1.0, raising=False)

        async def fake_query(prompt, options):
            for m in _spawn():
                yield m
            for k in range(10):
                await asyncio.sleep(0.3)
                yield _progress(k + 1)
            yield notified("t1", "a1", summary="SUB-A 결과")
            yield AssistantMessage([TextBlock(FINAL)])
            yield ResultMessage(FINAL)
            await asyncio.sleep(30)
        s = _run_turn(monkeypatch, fake_query)
        assert _of(s, MT.AGENT_COMPLETE)[0]["response"] == FINAL, "일하던 에이전트의 결과 전에 턴이 끝났다"
        assert s.turn_agents == {"done": 1}
        assert _of(s, MT.ERROR) == []
        waits = [p for p in _of(s, MT.STATUS_UPDATE) if "기다리는 중" in (p.get("message") or "")]
        assert waits and all(p.get("transient") is True for p in waits), \
            "지금 상태 안내는 transient여야 클라가 타임라인에 남기지 않는다(protocol.py STATUS_UPDATE)"


class TestInactivityStillEndsAndTellsTheUser:

    def _silent_turn(self, monkeypatch):
        monkeypatch.setattr(orch_mod, "_DRAIN_BUDGET_SECONDS", 0.6)

        async def fake_query(prompt, options):
            for m in _spawn():
                yield m
            await asyncio.sleep(30)
        return _run_turn(monkeypatch, fake_query)

    def test_silent_agent_ends_by_inactivity_window(self, monkeypatch):
        """② 아무 신호도 없으면 무활동 창이 끊는다 — 안전망은 남아 있다."""
        s = self._silent_turn(monkeypatch)
        assert _of(s, MT.AGENT_COMPLETE)[0]["response"] == PLACEHOLDER
        assert s.turn_agents == {"incomplete": 1}

    def test_truncated_turn_reaches_the_user_before_agent_complete(self, monkeypatch):
        """③ 끊은 턴은 사용자에게 사유가 닿는다 — 음성 대조: 종전 코드는 오류 프레임 0건으로 정상 완료처럼 끝났다."""
        s = self._silent_turn(monkeypatch)
        errs = _of(s, MT.ERROR)
        assert len(errs) == 1 and errs[0]["code"] == "turn_truncated"
        assert "서브에이전트 1개" in errs[0]["message"]
        types = _types(s)
        assert types.index(MT.ERROR) < types.index(MT.AGENT_COMPLETE), "오류는 종료 통지보다 먼저 가야 그 턴에 붙는다"


class TestNoticeAfterRecovery:

    def test_notice_says_finished_agents_results_were_used(self, monkeypatch):
        """리뷰 지적 1 — 둘 중 하나는 끝나 알림을 보냈고 하나는 잘렸다. 서버가 끝난 쪽 결과로 답변을 채우면 카드도 그렇게 말한다.

        음성 대조: 회수 전에 보내던 코드는 "결과는 받지 못했습니다"만 말하고, 뒤이어 회수한 결과로 쓴 답변이 나왔다.
        """
        monkeypatch.setattr(orch_mod, "_DRAIN_BUDGET_SECONDS", 0.6)

        async def fake_query(prompt, options):
            yield AssistantMessage([ToolUseBlock("Agent", "t1", {"description": "파트 A", "run_in_background": True}),
                                    ToolUseBlock("Agent", "t2", {"description": "파트 B", "run_in_background": True})])
            for tid, task in (("t1", "a1"), ("t2", "a2")):
                yield SystemMessage("task_started", {"task_id": task, "tool_use_id": tid, "task_type": "local_agent",
                                                     "description": tid, "is_backgrounded": True})
                yield UserMessage([ToolResultBlock(tid, "Async agent launched successfully.")])
            yield AssistantMessage([TextBlock(PLACEHOLDER)])
            yield ResultMessage(PLACEHOLDER)
            yield notified("t1", "a1", summary="SUB-A 결과: 파트 A 검토 완료")
            await asyncio.sleep(30)
        s = _run_turn(monkeypatch, fake_query)
        errs = _of(s, MT.ERROR)
        assert len(errs) == 1 and errs[0]["code"] == "turn_truncated"
        assert "서브에이전트 1개가" in errs[0]["message"]
        assert "결과 1건으로 답변을 정리했습니다" in errs[0]["message"], errs[0]["message"]
        assert "SUB-A 결과" in _of(s, MT.AGENT_COMPLETE)[0]["response"]
        types = _types(s)
        assert types.index(MT.ERROR) < types.index(MT.AGENT_COMPLETE)

    def test_cut_agents_are_closed_before_synthesis(self, monkeypatch):
        """리뷰 지적 2 — 종합(최대 180s) 동안 상태 줄이 이미 끊긴 에이전트를 "N개 실행 중"으로 보이지 않게, 종합 전에 미완으로 닫는다.

        음성 대조: 종전에는 `finish_turn`(종합 뒤)에서야 닫아, 종합이 시작될 때 장부에 1개가 남아 있었다.
        """
        monkeypatch.setattr(orch_mod, "_DRAIN_BUDGET_SECONDS", 0.6)
        seen = {}

        async def synth(self, session, collected, original):
            seen["open_at_synthesis"] = len(session.active_agents)
            seen["ended_before"] = [p.get("status") for t, p in session.bridge.sent
                                    if t == MT.AGENT_ACTIVITY and p.get("event") == "end"]
            return None

        async def fake_query(prompt, options):
            yield AssistantMessage([ToolUseBlock("Agent", "t1", {"description": "파트 A", "run_in_background": True}),
                                    ToolUseBlock("Agent", "t2", {"description": "파트 B", "run_in_background": True})])
            for tid, task in (("t1", "a1"), ("t2", "a2")):
                yield SystemMessage("task_started", {"task_id": task, "tool_use_id": tid, "task_type": "local_agent",
                                                     "description": tid, "is_backgrounded": True})
                yield UserMessage([ToolResultBlock(tid, "Async agent launched successfully.")])
            yield AssistantMessage([TextBlock(PLACEHOLDER)])
            yield ResultMessage(PLACEHOLDER)
            yield notified("t1", "a1", summary="SUB-A 결과: 파트 A 검토 완료")
            await asyncio.sleep(30)
        s = _run_turn(monkeypatch, fake_query, synth=synth)
        assert seen["open_at_synthesis"] == 0
        assert sorted(seen["ended_before"]) == ["done", "incomplete"]
        assert s.turn_agents == {"done": 1, "incomplete": 1}, "미완 마감은 한 번만 — finish_turn이 다시 세지 않는다"


class TestTruncationNotice:

    def test_span_keeps_seconds_past_two_minutes(self):
        """리뷰 지적 5 — 150초를 "2분"으로 내리지 않는다."""
        assert orch_mod._span(150) == "2분 30초"
        assert orch_mod._span(1800) == "30분"
        assert orch_mod._span(20) == "20초"


    def test_natural_end_is_silent(self):
        assert _truncation_notice("stream_end", 3, 1) is None

    def test_settle_or_steer_timeout_with_nothing_left_is_silent(self):
        """게이트가 "남은 일 없음"으로 판정한 뒤의 상한 — 답변은 이미 받았으므로 오류 카드는 거짓 경보다."""
        assert _truncation_notice("settle_timeout", 0, 0) is None
        assert _truncation_notice("steer_timeout", 0, 0) is None

    def test_settle_timeout_with_work_left_is_reported(self):
        msg = _truncation_notice("settle_timeout", 2, 0)
        assert msg and "서브에이전트 2개" in msg

    def test_wording_reads_naturally(self, monkeypatch):
        """실제 VSCode 확인에서 "서브에이전트 2개이(가) 0분 동안"으로 보였다(2026-11-10) — 조사는 받침으로, 짧은 예산은 초로."""
        assert _truncation_notice("drain_budget", 2, 0).startswith("서브에이전트 2개가 30분 동안")
        assert _truncation_notice("drain_budget", 0, 1).startswith("위임 도구 1건이 30분 동안")
        monkeypatch.setattr(orch_mod, "_DRAIN_BUDGET_SECONDS", 20.0)
        assert "20초 동안" in _truncation_notice("drain_budget", 2, 0)

    def test_drain_budget_always_reports(self):
        assert "위임 도구 2건" in _truncation_notice("drain_budget", 0, 2)
        assert _truncation_notice("drain_budget", 0, 0)
