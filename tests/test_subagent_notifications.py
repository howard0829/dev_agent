"""백그라운드 서브에이전트의 **완료 알림** 경로 — 턴이 알림을 기다리고, 후속 답변을 최종 답변으로 삼는가.

배경(실측 2026-09-16, CLI 2.1.272): 백그라운드 `Agent`의 완료는 Agent ToolResult로 오지 않는다.
`task_started` → `task_notification{status, summary}`로 오고, 그 알림은 **같은 CLI 프로세스 안에서**
모델을 다시 깨워 후속 ResultMessage를 만든다. 첫 ResultMessage에서 프로세스를 닫으면 그 경로가
사라지고, 다음 턴의 모델은 "아직 실행 중, 알림을 기다린다"를 영원히 반복한다(사용자 신고).
개념: `docs/concepts/subagent-spawn-vs-harvest.html` §gate · §history(변천).

## 여기서 고정하는 것
  ① `task_started`가 스폰 호출(Agent)과 태스크를 묶고, 모르는 tool_use_id(SendMessage 재개)면 새 항목을 만든다.
  ② `task_notification`이 서브에이전트의 **진짜 종료**다 — status 매핑·summary 보존·알림 계수.
  ③ `_end_gate`는 진행 중인 서브에이전트가 있으면 턴을 닫지 않는다(음성 대조: 옛 게이트는 닫는다).
  ④ 터미널 이후 ResultMessage는 산출물이 아니라 **최종 답변 갱신**이다.
  ⑤ 알림을 놓친 항목은 `background_tasks_changed` 대조로 유예 뒤 `incomplete` 마감된다(무한 대기 방지).
  ⑥ 모델이 알림 뒤 답을 갱신했으면 서버 수집분을 덧붙이지 않는다(중복 방지).
"""

from __future__ import annotations

import asyncio
import time

import pytest

from deepassist import orchestrator as orch_mod
from deepassist import subagent as sub_mod
from deepassist.orchestrator import Orchestrator
from deepassist.protocol import MessageType as MT
from deepassist.ws.session import Session
from deepassist.subagent import _SUBAGENT_ACK_SECONDS


# ── 가짜 브리지/세션 ──
class FakeBridge:
    def __init__(self):
        self.sent: list[tuple[str, dict]] = []

    async def send(self, msg_type, payload):
        self.sent.append((msg_type, payload))

    def send_soon(self, msg_type, payload):
        self.sent.append((msg_type, payload))

    @property
    def pending_ids(self):
        return []

    async def wait_settled(self, grace):
        return []


def _session() -> Session:
    s = Session(FakeBridge())
    s.begin_turn()
    return s


def _of(session: Session, msg_type: str) -> list[dict]:
    return [p for t, p in session.bridge.sent if t == msg_type]


# ── 덕타이핑 SDK 메시지 ──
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


class SystemMessage:
    """SDK 구버전: 모든 system 서브타입이 SystemMessage(subtype, data)로 온다."""
    def __init__(self, subtype, data):
        self.subtype, self.data, self.session_id = subtype, data, "sid-1"


class TaskNotificationMessage:
    """SDK 0.2.x: 전용 클래스. data 없이 필드만 있는 변형까지 견뎌야 한다(§11)."""
    def __init__(self, task_id, tool_use_id, status, summary):
        self.subtype = "task_notification"
        self.task_id, self.tool_use_id, self.status, self.summary = task_id, tool_use_id, status, summary
        self.session_id = "sid-1"


class ResultMessage:
    def __init__(self, result, num_turns=1):
        self.result, self.num_turns, self.subtype = result, num_turns, "success"
        self.usage, self.is_error, self.session_id = {}, False, "sid-1"
        self.parent_tool_use_id = None


def started(tuid, task_id, desc="검토", task_type="local_agent", **extra):
    d = {"task_id": task_id, "tool_use_id": tuid, "description": desc,
         "subagent_type": "general-purpose", "is_backgrounded": True, "task_type": task_type}
    d.update(extra)
    return SystemMessage("task_started", d)


def notified(tuid, task_id, status="completed", summary="REVIEW-ONE total_lines=2742"):
    return SystemMessage("task_notification", {"task_id": task_id, "tool_use_id": tuid,
                                               "status": status, "summary": summary,
                                               "output_file": "/x/y.output"})


def changed(*task_ids):
    return SystemMessage("background_tasks_changed",
                         {"tasks": [{"task_id": t, "task_type": "local_agent"} for t in task_ids]})


def _translate_all(*messages) -> Session:
    session = _session()
    orc = Orchestrator()

    async def go():
        for m in messages:
            await orc._translate(session, m)
    asyncio.run(go())
    return session


# ══════════════════════════════════════════════════════════════════════════════
class TestTaskStarted:

    def test_binds_task_to_spawn_call(self):
        """① Agent 호출 → task_started: 같은 항목에 task_id가 붙고 background로 확정된다."""
        s = _translate_all(AssistantMessage([ToolUseBlock("Agent", "t1", {"description": "코어 검토"})]),
                           started("t1", "a1"))
        assert s.active_agents["t1"]["task_id"] == "a1"
        assert s.active_agents["t1"]["background"] is True
        assert s.turn_agents_spawned == 1, "같은 에이전트를 두 번 세면 안 된다"

    def test_unknown_tool_use_id_creates_agent(self):
        """① SendMessage로 재개된 에이전트 — 스폰 호출을 못 봤어도 추적해야 게이트가 기다린다."""
        s = _translate_all(AssistantMessage([ToolUseBlock("SendMessage", "sm1", {"to": "a1"})]),
                           started("sm1", "a1", desc="Read core server files"))
        assert "sm1" in s.active_agents and s.active_agents["sm1"]["task_id"] == "a1"
        assert s.turn_agents_spawned == 1
        assert _of(s, MT.AGENT_ACTIVITY)[0]["event"] == "start"

    def test_ignores_subagent_owned_and_non_agent_tasks(self):
        s = _translate_all(started("b1", "bash1", task_type="local_bash", owned_by_subagent=True),
                           started("b2", "bash2", task_type="local_bash"))
        assert s.active_agents == {}


class TestNotificationIsTheRealEnd:

    def test_completed_ends_as_done_and_keeps_summary(self):
        """② 완료 알림 → done · summary가 산출물로 보존 · 알림 계수."""
        s = _translate_all(AssistantMessage([ToolUseBlock("Agent", "t1")]),
                           UserMessage([ToolResultBlock("t1", "Async agent launched successfully.")]),
                           started("t1", "a1"),
                           notified("t1", "a1"))
        assert "t1" not in s.active_agents
        assert s.turn_agents == {"done": 1}
        assert s.collected_outputs == ["REVIEW-ONE total_lines=2742"]
        assert s.turn_notifications == 1 and s.last_notification_at > 0
        assert _of(s, MT.AGENT_ACTIVITY)[-1]["status"] == "done"

    @pytest.mark.parametrize("status, expect", [("failed", "error"), ("stopped", "stopped"),
                                                ("killed", "stopped"), ("weird", "incomplete")])
    def test_non_success_statuses(self, status, expect):
        s = _translate_all(AssistantMessage([ToolUseBlock("Agent", "t1")]), started("t1", "a1"),
                           notified("t1", "a1", status=status, summary="didn't finish"))
        assert s.turn_agents == {expect: 1}
        assert s.collected_outputs == [], "실패·중단 요약은 산출물이 아니다"

    def test_notification_matched_by_task_id_only(self):
        s = _translate_all(AssistantMessage([ToolUseBlock("Agent", "t1")]), started("t1", "a1"),
                           notified(None, "a1"))
        assert s.turn_agents == {"done": 1}

    def test_typed_message_without_data_is_handled(self):
        s = _translate_all(AssistantMessage([ToolUseBlock("Agent", "t1")]), started("t1", "a1"),
                           TaskNotificationMessage("a1", "t1", "completed", "REVIEW-TWO"))
        assert s.turn_agents == {"done": 1} and s.collected_outputs == ["REVIEW-TWO"]

    def test_task_updated_alone_does_not_end(self):
        s = _translate_all(AssistantMessage([ToolUseBlock("Agent", "t1")]), started("t1", "a1"),
                           SystemMessage("task_updated", {"task_id": "a1", "patch": {"status": "completed"}}))
        assert "t1" in s.active_agents

    def test_untracked_notification_is_harmless(self):
        s = _translate_all(notified("zz", "unknown", status="stopped",
                                    summary="didn't finish before the previous session ended"))
        assert s.active_agents == {} and s.turn_notifications == 0


class TestEndGate:

    def test_gate_holds_while_agent_in_flight(self):
        """③ 진행 중인 서브에이전트가 있으면 턴을 닫지 않는다 — 여기서 닫는 것이 신고된 사고의 원인."""
        s = _translate_all(AssistantMessage([ToolUseBlock("Agent", "t1")]), started("t1", "a1"))
        assert asyncio.run(Orchestrator._end_gate(s)) == "agents"

    def test_gate_waits_for_followup_then_clears(self):
        """③ 알림 직후엔 모델의 후속 답변을 기다리고(`followup`), 그 ResultMessage가 오면 놓아준다.

        첫 구현은 마지막 에이전트가 끝나자마자 게이트를 열어 후속 답변이 오기 전에 프로세스를
        닫았다 — 사용자는 예고문만 받았을 것이다. 그 실수를 여기서 고정한다.
        """
        s = _translate_all(AssistantMessage([ToolUseBlock("Agent", "t1")]), started("t1", "a1"),
                           notified("t1", "a1"))
        assert asyncio.run(Orchestrator._end_gate(s)) == "followup"
        orc = Orchestrator()

        async def go():
            await orc._translate(s, ResultMessage("종합 답변"))
            s.last_result_at = time.monotonic()
            return await Orchestrator._end_gate(s)
        assert asyncio.run(go()) is None

    def test_followup_wait_is_bounded_by_idle(self, monkeypatch):
        monkeypatch.setattr(orch_mod, "_NOTIFICATION_FOLLOWUP_SECONDS", 10.0)
        s = _translate_all(AssistantMessage([ToolUseBlock("Agent", "t1")]), started("t1", "a1"),
                           notified("t1", "a1"))
        assert asyncio.run(Orchestrator._end_gate(s, idle_seconds=9.0)) == "followup"
        assert asyncio.run(Orchestrator._end_gate(s, idle_seconds=10.0)) is None

    def test_missing_from_live_list_is_reconciled_after_grace(self, monkeypatch):
        """⑤ 알림을 놓쳐도 live 목록 대조로 유예 뒤 마감 — 무한 대기 방지. 유예 전엔 기다린다."""
        monkeypatch.setattr(sub_mod, "_BG_RECONCILE_GRACE_SECONDS", 0.2)
        s = _translate_all(AssistantMessage([ToolUseBlock("Agent", "t1")]), started("t1", "a1"),
                           changed())

        async def go():
            first = await Orchestrator._end_gate(s)
            await asyncio.sleep(0.25)
            second = await Orchestrator._end_gate(s)
            return first, second
        assert asyncio.run(go()) == ("agents", None)
        assert s.turn_agents == {"incomplete": 1}

    def test_reappearing_in_live_list_cancels_reconcile(self):
        s = _translate_all(AssistantMessage([ToolUseBlock("Agent", "t1")]), started("t1", "a1"),
                           changed(), changed("a1"))
        assert s.active_agents["t1"]["missing_since"] is None


# ══════════════════════════════════════════════════════════════════════════════
# run() 전체 — 가짜 query()로 실측 스트림(재현 B1)을 재생한다.
PLACEHOLDER = "아직 끝나지 않았습니다. 완료 알림이 오면 정리하겠습니다."
FINAL = "두 에이전트 모두 완료됐습니다.\n\n| 에이전트 | 결과 |\n|---|---|\n| REVIEW-ONE | total_lines=2742 |\n" * 6


def _b1_stream(*, hold_after_result=1.2, deliver_notification=True):
    """재현 B1의 스트림: SendMessage 재개 → task_started → 예고문 Result → (대기) → 알림 → 최종 Result."""
    async def fake_query(prompt, options):
        yield AssistantMessage([ToolUseBlock("SendMessage", "sm1", {"to": "a1"})])
        yield SystemMessage("task_started", {"task_id": "a1", "tool_use_id": "sm1",
                                             "description": "Read core server files",
                                             "task_type": "local_agent", "is_backgrounded": True})
        yield UserMessage([ToolResultBlock("sm1", '{"success":true,"message":"Resuming agent a1"}')])
        yield AssistantMessage([TextBlock(PLACEHOLDER)])
        yield ResultMessage(PLACEHOLDER, num_turns=2)
        await asyncio.sleep(hold_after_result)
        if not deliver_notification:
            await asyncio.sleep(30)
            return
        yield SystemMessage("background_tasks_changed", {"tasks": []})
        yield SystemMessage("task_updated", {"task_id": "a1", "patch": {"status": "completed"}})
        yield notified("sm1", "a1", summary="REVIEW-ONE total_lines=2742")
        yield AssistantMessage([TextBlock(FINAL)])
        yield ResultMessage(FINAL, num_turns=1)
    return fake_query


def _run_turn(monkeypatch, stream, *, gate=None, synth=None, settle=1.0, steer=None, session=None):
    """가짜 스트림으로 run() 한 턴. `settle`은 게이트 해제 뒤 SDK가 스트림을 닫기를 기다리는 무활동 상한이다 — 가짜 스트림은
    끝에서 `sleep(30)`으로 "CLI가 살아 있다"를 흉내 내므로, 짧게 줘서 게이트 판정 뒤 곧 끝나게 한다(실제는 SDK가 닫는다).
    `steer`를 주면 추가 지시 채널을 단 턴이다(tap transport는 None으로 대체)."""
    session = _session() if session is None else session
    orc = Orchestrator()
    if steer is not None:
        monkeypatch.setattr(orch_mod, "build_tap_transport", lambda prompt, options, cb: None)
    monkeypatch.setattr(orch_mod, "_SETTLE_STREAM_SECONDS", settle, raising=False)
    monkeypatch.setattr(orch_mod, "_SDK_OK", True)
    monkeypatch.setattr(orch_mod, "query", stream, raising=False)
    monkeypatch.setattr(Orchestrator, "_build_options", lambda self, s: object())
    monkeypatch.setattr(Orchestrator, "_synthesize", synth or (lambda self, s, c, o: _none()))

    async def _no_disk(_s):
        return []
    monkeypatch.setattr(orch_mod, "harvest_from_transcripts", _no_disk)
    if gate is not None:
        monkeypatch.setattr(Orchestrator, "_end_gate", staticmethod(gate))
    asyncio.run(orc.run(session, "에이전트들 다 끝났어?", steer=steer))
    return session


async def _none():
    return None


class TestRunWaitsForNotification:

    def test_final_answer_is_the_post_notification_result(self, monkeypatch):
        """③④ 턴이 알림까지 열려 있고, 최종 답변은 알림 뒤 후속 ResultMessage다."""
        s = _run_turn(monkeypatch, _b1_stream())
        done = _of(s, MT.AGENT_COMPLETE)
        assert len(done) == 1, "종료 통지는 정확히 1회"
        assert done[0]["response"] == FINAL
        assert s.turn_agents == {"done": 1} and s.turn_notifications == 1
        statuses = [p.get("message") for p in _of(s, MT.STATUS_UPDATE)]
        assert any("완료를 기다리는 중" in (m or "") for m in statuses)

    def test_negative_control_old_gate_ends_with_placeholder(self, monkeypatch):
        """음성 대조 — 옛 게이트(위임 왕복만 기다림) + **게이트 해제 즉시 CLI를 끊는**(settle=0) 옛 종료 방식이면 예고문으로 끝난다.

        이것이 사용자가 본 증상이다(2026-09-16). 이 테스트가 실패하면(=그래도 FINAL이 나오면) 위 테스트는 판별력이 없다.
        """
        async def old_gate(session, **_):
            return "pending" if session.bridge.pending_ids else None
        s = _run_turn(monkeypatch, _b1_stream(), gate=old_gate, settle=0.0)
        assert _of(s, MT.AGENT_COMPLETE)[0]["response"] == PLACEHOLDER
        assert s.turn_agents == {"incomplete": 1}, "닫히는 순간 진행 중 에이전트는 미완으로 버려진다"

    def test_wrong_gate_no_longer_loses_the_answer(self, monkeypatch):
        """2026-11-09 재설계 — 게이트가 틀려도(옛 게이트) CLI를 끊지 않고 SDK가 스트림을 닫을 때까지 읽으면 최종 답변이 남는다.

        위 음성 대조와 같은 게이트·같은 스트림이고 다른 것은 "해제 뒤 기다림"뿐이다. 실 CLI로는
        `tools/harness/subagent_parallel.py --fault gate_blind`가 같은 것을 잰다.
        """
        async def old_gate(session, **_):
            return "pending" if session.bridge.pending_ids else None
        s = _run_turn(monkeypatch, _b1_stream(), gate=old_gate, settle=5.0)
        assert _of(s, MT.AGENT_COMPLETE)[0]["response"] == FINAL
        assert s.turn_agents == {"done": 1}

    def test_collected_summary_not_appended_when_model_integrated(self, monkeypatch):
        """⑥ 모델이 알림 뒤 답을 갱신했으면 서버 수집분(summary)을 덧붙이지 않는다."""
        s = _run_turn(monkeypatch, _b1_stream())
        resp = _of(s, MT.AGENT_COMPLETE)[0]["response"]
        assert "서브에이전트 산출물" not in resp and resp == FINAL
        assert s.collected_outputs == ["REVIEW-ONE total_lines=2742"], "수집은 하되 쓰지 않는다"

    def test_missing_notification_ends_via_reconcile_not_forever(self, monkeypatch):
        """⑤ 알림이 영영 안 오면 live 목록 대조가 유예 뒤 턴을 닫는다(무한 대기·30분 예산 대기 아님)."""
        monkeypatch.setattr(sub_mod, "_BG_RECONCILE_GRACE_SECONDS", 0.3)

        async def fake_query(prompt, options):
            yield AssistantMessage([ToolUseBlock("Agent", "t1", {"description": "검토"})])
            yield SystemMessage("task_started", {"task_id": "a1", "tool_use_id": "t1",
                                                 "task_type": "local_agent"})
            yield UserMessage([ToolResultBlock("t1", "Async agent launched successfully.")])
            yield ResultMessage(PLACEHOLDER)
            await asyncio.sleep(0.5)
            yield SystemMessage("background_tasks_changed", {"tasks": []})
            await asyncio.sleep(30)
        s = _run_turn(monkeypatch, fake_query)
        assert _of(s, MT.AGENT_COMPLETE)[0]["response"] == PLACEHOLDER
        assert s.turn_agents == {"incomplete": 1}

    def test_no_agents_ends_immediately_as_before(self, monkeypatch):
        """회귀 방어 — 서브에이전트가 없는 평범한 턴은 종전처럼 첫 ResultMessage에서 곧장 끝난다."""
        async def fake_query(prompt, options):
            yield AssistantMessage([TextBlock("안녕하세요")])
            yield ResultMessage("안녕하세요")
            await asyncio.sleep(30)
        import time
        t0 = time.monotonic()
        s = _run_turn(monkeypatch, fake_query)
        assert _of(s, MT.AGENT_COMPLETE)[0]["response"] == "안녕하세요"
        assert time.monotonic() - t0 < 5


class TestResumePreambleResult:
    """resume 프리앰블의 빈 ResultMessage(num_turns=0)는 턴 종료가 아니다(재현 B1 실측)."""

    def test_empty_zero_turn_result_before_any_assistant_is_ignored(self):
        s = _session(); orc = Orchestrator()

        async def go():
            r0 = await orc._translate(s, ResultMessage("", num_turns=0))
            await orc._translate(s, AssistantMessage([TextBlock("답")]))
            r1 = await orc._translate(s, ResultMessage("답", num_turns=1))
            return r0, r1
        r0, r1 = asyncio.run(go())
        assert r0 is None and r1 is not None and r1["response"] == "답"

    def test_genuinely_empty_answer_is_still_terminal(self):
        s = _session(); orc = Orchestrator()

        async def go():
            await orc._translate(s, AssistantMessage([TextBlock("")]))
            a = await orc._translate(s, ResultMessage("", num_turns=0))
            b = await orc._translate(_session(), ResultMessage("", num_turns=1))
            return a, b
        a, b = asyncio.run(go())
        assert a is not None and b is not None

    def test_error_result_with_zero_turns_is_terminal(self):
        s = _session(); orc = Orchestrator()
        m = ResultMessage("", num_turns=0); m.subtype = "error_during_execution"
        assert asyncio.run(orc._translate(s, m)) is not None


SHORT_FINAL = "두 에이전트 완료: REVIEW-ONE=2742, REVIEW-TWO=1428."   # 실질 답변이지만 300자 미만


class TestSettlementDoesNotOverrideModel:

    def _stream_short_final(self):
        async def fake_query(prompt, options):
            yield AssistantMessage([ToolUseBlock("Agent", "t1", {"description": "검토"})])
            yield SystemMessage("task_started", {"task_id": "a1", "tool_use_id": "t1",
                                                 "task_type": "local_agent"})
            yield UserMessage([ToolResultBlock("t1", "Async agent launched successfully.")])
            yield AssistantMessage([TextBlock("에이전트 1개를 띄웠습니다. 완료 알림을 기다리겠습니다.")])
            yield ResultMessage("에이전트 1개를 띄웠습니다. 완료 알림을 기다리겠습니다.", num_turns=2)
            await asyncio.sleep(0.4)
            yield notified("t1", "a1", summary="REVIEW-ONE total_lines=2742")
            yield AssistantMessage([TextBlock(SHORT_FINAL)])
            yield ResultMessage(SHORT_FINAL, num_turns=1)
        return fake_query

    def test_short_but_integrated_answer_is_kept_verbatim(self, monkeypatch):
        """짧아도 모델이 알림 뒤에 쓴 답이면 서버가 원문 dump로 덮어쓰지 않는다(SDK가 core agent)."""
        s = _run_turn(monkeypatch, self._stream_short_final())
        resp = _of(s, MT.AGENT_COMPLETE)[0]["response"]
        assert resp == SHORT_FINAL, "모델이 종합한 답을 서버 수집분으로 갈아치우면 안 된다"
        assert "서브에이전트 산출물" not in resp

    def test_old_cli_sync_path_safety_net_preserved(self, monkeypatch):
        """회귀 방어 — 알림이 없던 옛 CLI 경로: 스폰했는데 회수 0회면 서버 수집분을 살린다."""
        captured = {}

        async def synth(self, session, collected, original):
            captured["collected"] = list(collected)
            return None

        async def fake_query(prompt, options):
            yield AssistantMessage([ToolUseBlock("Agent", "t1", {"description": "검토"})])
            await asyncio.sleep(_SUBAGENT_ACK_SECONDS + 0.2)
            yield UserMessage([ToolResultBlock("t1", "검토 결과: 발견 3건 …")])
            yield ResultMessage("결과가 모이는 대로 정리하겠습니다.", num_turns=1)
        s = _run_turn(monkeypatch, fake_query, synth=synth)
        assert s.turn_notifications == 0 and s.turn_agents == {"done": 1}
        assert captured.get("collected") == ["검토 결과: 발견 3건 …"], \
            "옛 CLI 안전망(회수 0회 → 서버 수집)이 사라지면 안 된다"
