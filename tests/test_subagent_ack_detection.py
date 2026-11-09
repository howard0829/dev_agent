"""백그라운드 스폰 ack 판정 — 소요시간 하나에 의존하지 않는다(`subagent.is_background_ack`).

## 왜 이 테스트가 있나

종전 판정은 "Agent ToolResult가 1.0s 안에 돌아오면 ack"였다. 2026-10-05 검증에서 ack가 1.2s 뒤에
도착하는 상황을 재현하자 그 결과가 **완료**로 세어져 ① ack 문구("Async agent launched successfully…")
가 산출물로 저장되고 ② `active_agents`가 비어 종료 게이트가 풀렸다 — 에이전트가 돌고 있는데 턴이
닫히고 aclose로 죽는, 2026-09-16에 고친 바로 그 증상이다. 서버 이벤트 루프 지연·다중 사용자 부하·
CLI 지연이면 1.0s는 쉽게 넘는다.

이제 셋 중 하나면 ack다: `task_started`가 이 호출을 **백그라운드** 태스크로 묶었다 · 본문이 CLI의
스폰 확인 문구다 · 소요시간이 임계 미만이다(옛 CLI용 폴백).

## ⚠ 지키는 경계 — 오판의 반대편

동기 실행(포그라운드)의 진짜 완료 ToolResult를 ack로 보면 그 에이전트가 영원히 살아 게이트가 안 풀린다.
그래서 `task_started`가 `is_backgrounded=False`로 묶은 항목과, 문구가 없는 느린 실제 본문은 완료다.

## 음성 대조 (수정 전 `subagent.py`·`orchestrator.py`로 이 파일을 돌려 실패를 확인했다, 2026-10-05)
  · `TestLateAck` 전부 — 옛 코드는 1.0s를 넘긴 ack를 done으로 센다.
"""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

from deepassist.orchestrator import Orchestrator
from deepassist.protocol import MessageType as MT

# 가짜 SDK 메시지·세션은 알림 테스트의 것을 재사용한다(한 곳에서 유지).
_spec = importlib.util.spec_from_file_location(
    "notif_fixtures", Path(__file__).with_name("test_subagent_notifications.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

ACK_TEXT = "Async agent launched successfully. You will be notified when it completes."
LATE = 1.2            # 임계(1.0s)를 넘긴 ack 도착 — 재현 조건
CLI_2_1_310_ACK = (
    "Async agent launched successfully. (This tool result is internal metadata — never quote or paste any part of it, "
    "including the agentId below, into a user-facing reply.)\n"
    "agentId: a6d46ebfadc1e36cc (internal ID - do not mention to user. Use SendMessage with to: 'a6d46ebfadc1e36cc', "
    "summary: '<5-10 word recap>' to continue this agent.)\n"
    "The agent is working in the background. You will be notified automatically when it completes. You know nothing "
    "about its results until that notification arrives — do not report, assume, or predict them; continue other work "
    "or respond to the user in the meantime.\n"
    "Do not duplicate this agent's work — avoid working with the same files or topics it is using.\n"
    "output_file: /tmp/claude-0/-proj/75b8d96c-3637-52c2-99a8-312b4b461fcd/tasks/a6d46ebfadc1e36cc.output\n"
    "Do NOT Read or tail this file via the shell tool — it is the full subagent JSONL transcript and reading it will "
    "overflow your context. If the user asks for progress, say the agent is still running; you'll get a completion "
    "notification.")


def _spawn(session, orc):
    return orc._translate(session, F.AssistantMessage([F.ToolUseBlock("Agent", "t1", {"prompt": "검토"})]))


def _late(session, delta=LATE):
    session.active_agents["t1"]["start"] -= delta


def _result(session, orc, text, is_error=False):
    return orc._translate(session, F.UserMessage([F.ToolResultBlock("t1", text, is_error=is_error)]))


class TestLateAck:
    def test_bound_background_task_makes_a_late_result_an_ack(self):
        """① task_started가 먼저 묶어 둔 백그라운드 태스크 — 늦게 와도 ack다(신고 재현 조건)."""
        s, orc = F._session(), Orchestrator()

        async def go():
            await _spawn(s, orc)
            await orc._translate(s, F.started("t1", "a1"))
            _late(s)
            await _result(s, orc, ACK_TEXT)
        asyncio.run(go())
        assert "t1" in s.active_agents, "ack를 완료로 세면 게이트가 풀려 에이전트가 aclose로 죽는다"
        assert s.turn_agents == {}
        assert s.collected_outputs == [], "ack 문구가 산출물로 저장되면 안 된다"
        assert asyncio.run(Orchestrator._end_gate(s)) == "agents"

    def test_ack_text_alone_is_enough_without_task_started(self):
        """② 문구 시그니처 — task_started가 늦거나 없어도 CLI의 스폰 확인 문구면 ack다."""
        s, orc = F._session(), Orchestrator()

        async def go():
            await _spawn(s, orc)
            _late(s)
            await _result(s, orc, ACK_TEXT)
        asyncio.run(go())
        assert "t1" in s.active_agents and s.turn_agents == {}

    def test_current_cli_long_ack_without_task_started(self):
        """② CLI 2.1.310의 ack는 1044자다(2026-11-09 실측) — 고정 접두로 시작하면 길이 상한과 무관하게 ack.
        수정 전에는 `_BG_ACK_MAX_CHARS`(400)에 걸려 문구 판정이 한 번도 맞지 않았고, ack가 늦고 task_started가 없으면
        done으로 세어 ack 문구를 산출물로 저장했다."""
        s, orc = F._session(), Orchestrator()

        async def go():
            await _spawn(s, orc)
            _late(s)
            await _result(s, orc, [{"type": "text", "text": CLI_2_1_310_ACK}])
        asyncio.run(go())
        assert len(CLI_2_1_310_ACK) > 400
        assert "t1" in s.active_agents and s.turn_agents == {} and s.collected_outputs == []

    def test_legacy_phrase_started_in_background(self):
        s, orc = F._session(), Orchestrator()

        async def go():
            await _spawn(s, orc)
            _late(s)
            await _result(s, orc, "Agent started in background (id: a1)")
        asyncio.run(go())
        assert "t1" in s.active_agents

    def test_real_notification_after_late_ack_still_lands(self):
        """늦은 ack 뒤 진짜 완료 알림이 오면 — 추적이 살아 있으니 summary가 산출물로 잡힌다."""
        s, orc = F._session(), Orchestrator()

        async def go():
            await _spawn(s, orc)
            await orc._translate(s, F.started("t1", "a1"))
            _late(s)
            await _result(s, orc, ACK_TEXT)
            await orc._translate(s, F.notified("t1", "a1", summary="진짜 산출물"))
        asyncio.run(go())
        assert s.turn_agents == {"done": 1} and s.turn_notifications == 1
        assert s.collected_outputs == ["진짜 산출물"]
        assert [p["event"] for p in F._of(s, MT.AGENT_ACTIVITY)][-1] == "end"


class TestNotAnAck:
    def test_slow_real_completion_without_task_binding_is_done(self):
        """동기 실행의 진짜 완료 — 느리고, 문구가 아니고, 태스크로 묶이지 않았다 → 완료(종전 유지)."""
        s, orc = F._session(), Orchestrator()

        async def go():
            await _spawn(s, orc)
            _late(s, 5.0)
            await _result(s, orc, "검토 결과: 문제 3건\n- a.py:10 …")
        asyncio.run(go())
        assert "t1" not in s.active_agents and s.turn_agents == {"done": 1}
        assert s.collected_outputs == ["검토 결과: 문제 3건\n- a.py:10 …"]

    def test_foreground_task_binding_does_not_make_results_acks(self):
        """task_started가 is_backgrounded=False로 묶은 항목 — 느린 실제 본문은 완료다(영원히 살면 안 된다)."""
        s, orc = F._session(), Orchestrator()

        async def go():
            await _spawn(s, orc)
            await orc._translate(s, F.started("t1", "a1", is_backgrounded=False))
            _late(s, 5.0)
            await _result(s, orc, "검토 결과: 이상 없음")
        asyncio.run(go())
        assert "t1" not in s.active_agents and s.turn_agents == {"done": 1}

    def test_foreground_task_started_is_not_announced_as_background(self):
        """포그라운드 task_started를 "백그라운드 실행 중"으로 알리지 않는다 — CLI는 `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1`·
        `run_in_background: false`에서 `is_backgrounded: false`를 싣는다(2026-10-23 실측, CLI 2.1.309). 종전에는
        값을 저장만 하고 스폰 ack를 무조건 발행해 로그와 라이브 패널이 사실과 달랐다."""
        s, orc = F._session(), Orchestrator()

        async def go():
            await _spawn(s, orc)
            await orc._translate(s, F.started("t1", "a1", is_backgrounded=False))
            await orc._translate(s, F.SystemMessage("task_progress", {
                "task_id": "a1", "tool_use_id": "t1", "description": "조사: ws", "usage": {"tool_uses": 1}}))
        asyncio.run(go())
        info = s.active_agents["t1"]
        assert info["background"] is False and not info.get("acked")
        assert not [p for p in F._of(s, MT.AGENT_ACTIVITY) if p.get("background")], \
            "포그라운드 태스크에 background=True 진행 표시가 나갔다"

    def test_background_task_started_is_still_announced(self):
        """대조 — 백그라운드 task_started는 종전대로 스폰 ack를 1회 알린다."""
        s, orc = F._session(), Orchestrator()

        async def go():
            await _spawn(s, orc)
            await orc._translate(s, F.started("t1", "a1"))
        asyncio.run(go())
        assert s.active_agents["t1"]["acked"] is True
        assert len([p for p in F._of(s, MT.AGENT_ACTIVITY) if p.get("background")]) == 1

    def test_generic_phrase_in_a_real_report_is_not_an_ack(self):
        """"Server launched successfully"처럼 일반 어구가 든 **진짜 보고**는 ack가 아니다 — 시그니처는
        CLI 고유 표현('async agent launched'·'you will be notified')만 본다(검증 중 발견한 오판 위험)."""
        s, orc = F._session(), Orchestrator()
        report = ("작업 결과: 개발 서버를 띄웠습니다. Server launched successfully on :8000 and is now "
                  "running in the background. 확인한 로그 3줄은 아래와 같습니다.\n- ready\n- listening\n- ok")

        async def go():
            await _spawn(s, orc)
            _late(s, 5.0)
            await _result(s, orc, report)
        asyncio.run(go())
        assert "t1" not in s.active_agents and s.turn_agents == {"done": 1}

    def test_long_body_with_cli_phrase_is_not_an_ack(self):
        """CLI 문구가 들어 있어도 본문이 길면 보고다 — ack는 한두 문장이다(`_BG_ACK_MAX_CHARS`)."""
        s, orc = F._session(), Orchestrator()
        long_report = "검토 보고.\n" + ("- 발견 사항 줄\n" * 60) + "\n(참고: agent launched successfully 라는 로그 줄 발견)"

        async def go():
            await _spawn(s, orc)
            _late(s, 5.0)
            await _result(s, orc, long_report)
        asyncio.run(go())
        assert "t1" not in s.active_agents and s.turn_agents == {"done": 1}

    def test_cli_prefix_in_the_middle_of_a_report_is_not_an_ack(self):
        """접두 판정은 **시작**만 본다 — 긴 진짜 보고 중간에 "async agent launched"가 인용돼도 ack가 아니다."""
        s, orc = F._session(), Orchestrator()
        report = "검토 보고.\n" + ("- 발견 사항 줄\n" * 60) + "\n로그 인용: 'Async agent launched successfully.'"

        async def go():
            await _spawn(s, orc)
            _late(s, 5.0)
            await _result(s, orc, report)
        asyncio.run(go())
        assert "t1" not in s.active_agents and s.turn_agents == {"done": 1}

    def test_error_is_never_an_ack(self):
        s, orc = F._session(), Orchestrator()

        async def go():
            await _spawn(s, orc)
            await orc._translate(s, F.started("t1", "a1"))
            await _result(s, orc, "launched successfully? no: boom", is_error=True)
        asyncio.run(go())
        assert s.turn_agents == {"error": 1}

    def test_fast_result_is_still_an_ack(self):
        """③ 종전 판정 유지 — 1.0s 미만이면 문구·바인딩이 없어도 ack."""
        s, orc = F._session(), Orchestrator()

        async def go():
            await _spawn(s, orc)
            await _result(s, orc, "ok")
        asyncio.run(go())
        assert "t1" in s.active_agents
