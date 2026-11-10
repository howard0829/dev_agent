"""병렬 서브에이전트 턴의 종료 판정 — CLI 실행 상태(`session_state_changed`)와 알림 병합의 빈 ResultMessage.

## 신고 (2026-11-09)

큰 파일을 병렬 서브에이전트로 나눠 처리하던 턴이 "서브에이전트의 결과가 아직 오지 않아, 완료를 기다리는 중입니다"로
끝났다. 다음 턴에 "위 내용을 확인해줘"라고 하자 모델은 "서브에이전트가 더 이상 실행 목록에 없다(완료 알림 없이 종료된
것으로 보임)"며 직접 grep으로 다시 했다.

## 재현과 원인 (실 CLI 2.1.310 · SDK 0.2.174 · `tools/harness/subagent_parallel.py`)

같은 길이로 나눈 서브에이전트가 한꺼번에 끝나면 CLI는 완료 알림을 **한 번의 모델 호출로 묶고**, 묶인 알림마다
빈 `ResultMessage(num_turns=0, result="", origin={"kind": "task-notification"})`를 **후속 답변보다 먼저** 낸다.
`run()`이 그 빈 결과로 `last_result_at`을 밀어 `_end_gate`의 `followup`(알림보다 늦은 결과가 있는가)이 풀렸고,
`aclose()`가 막 시작한 후속 답변을 죽였다 — 사용자는 예고문만 받고, CLI가 닫혀 다음 턴에는 에이전트가 목록에 없다.
수정 전 코드로 `coalesced` 0/5 · 동시 3명 0/6 · 예고문 작성 중에 먼저 끝난 경우(`early`) 0/2.

## 여기서 고정하는 것
  ① `build_agent_env`가 `CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS=1`을 언제나 싣는다(SDK는 이 프레임을 우리에게 숨긴다).
  ② `session_state_changed`가 `session.cli_state`를 채운다 · 모르는 형태는 무시한다.
  ③ `_end_gate`: CLI가 `running`이면 `cli_running`, `idle`이면 장부의 `followup` 추정 없이 놓아준다(단 메인 답변의
     ResultMessage가 아직이면 기다린다 — `idle`이 결과보다 먼저 오는 순서), 무활동 상한을 넘으면 놓아준다, 상태를 보고하지
     않는 CLI는 종전 `followup` 판정.
  ④ 빈 결과(`bookkeeping`)는 후속 답변이 아니다 — 상태 신호가 **없어도** 실측 순서에서 최종 답변이 나온다(음성 대조:
     수정 전 코드는 예고문).
  ⑤ 예고문보다 알림이 먼저 온 경우(`early`)는 장부만으로는 가릴 수 없다 — 상태 신호가 있을 때만 최종 답변이 나온다.
  ⑥ 후속 답변이 **오류**로 끝나면 모델이 알림을 반영하지 못한 것이다 — 서버 수집분으로 보강한다(종전엔 반영한 것으로 셌다).

## 음성 대조 (수정 전 `orchestrator.py`·`llm/env.py`·`ws/session.py`로 이 파일을 돌려 실패를 확인했다, 2026-11-09)
  · ① · ② · ③ · ④ `test_coalesced_wire_without_state_frames` · ⑤ `test_early_notification_with_state_frames` · ⑥
"""

from __future__ import annotations

import asyncio
import importlib.util
import time

import pytest
from pathlib import Path

from deepassist import orchestrator as orch_mod
from deepassist.llm import env as env_mod
from deepassist.llm.base import ResolvedTarget
from deepassist.llm.providers import OpenAIProvider, VllmProvider
from deepassist.orchestrator import Orchestrator
from deepassist.protocol import MessageType as MT

_spec = importlib.util.spec_from_file_location(
    "notif_fixtures", Path(__file__).with_name("test_subagent_notifications.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

PLACEHOLDER = "서브에이전트의 결과가 아직 오지 않아, 완료를 기다리는 중입니다."
FINAL = "최종 정리: 파트 A·B·C 검토 완료 — 이슈 9건."


def state(value):
    return F.SystemMessage("session_state_changed", {"state": value})


def bookkeeping_result():
    """CLI 2.1.310 실측: 묶인 알림마다 나오는 빈 결과."""
    m = F.ResultMessage("", num_turns=0)
    m.origin = {"kind": "task-notification", "producer": "session-task"}
    return m


def notification_result(text):
    m = F.ResultMessage(text, num_turns=1)
    m.origin = {"kind": "task-notification", "producer": "session-task"}
    return m


def _spawn(n):
    for k in range(n):
        tid, task = f"t{k}", f"a{k}"
        yield F.AssistantMessage([F.ToolUseBlock("Agent", tid, {"description": f"part {k}",
                                                                 "run_in_background": True})])
        yield F.started(tid, task)
        yield F.UserMessage([F.ToolResultBlock(tid, "Async agent launched successfully. " + "x" * 1000)])


def _coalesced_stream(*, with_state: bool, n: int = 3):
    """실측 순서(`cap_stream2`): 스폰 n → 예고문 Result → 알림 n개(한꺼번에) → 빈 Result n-1개 → 최종 Result → idle."""
    async def fake_query(prompt, options):
        if with_state:
            yield state("running")
        for m in _spawn(n):
            yield m
        yield F.AssistantMessage([F.TextBlock(PLACEHOLDER)])
        yield F.ResultMessage(PLACEHOLDER, num_turns=n + 1)
        await asyncio.sleep(0.3)
        for k in range(n):
            yield F.SystemMessage("task_updated", {"task_id": f"a{k}", "patch": {"status": "completed"}})
            yield F.notified(f"t{k}", f"a{k}", summary=f"SUB-{k} 결과")
        for _ in range(n - 1):
            yield bookkeeping_result()
        await asyncio.sleep(0.6)
        yield F.AssistantMessage([F.TextBlock(FINAL)])
        yield notification_result(FINAL)
        if with_state:
            yield state("idle")
        await asyncio.sleep(30)
    return fake_query


def _early_stream(*, with_state: bool):
    """서브에이전트가 메인의 예고문보다 먼저 끝난다 — 알림 → 예고문 Result → (CLI가 알림으로 깨어남) → 최종 Result."""
    async def fake_query(prompt, options):
        if with_state:
            yield state("running")
        for m in _spawn(2):
            yield m
        for k in range(2):
            yield F.notified(f"t{k}", f"a{k}", summary=f"SUB-{k} 결과")
        await asyncio.sleep(0.2)
        yield F.AssistantMessage([F.TextBlock(PLACEHOLDER)])
        yield F.ResultMessage(PLACEHOLDER, num_turns=3)
        await asyncio.sleep(0.6)
        yield F.AssistantMessage([F.TextBlock(FINAL)])
        yield notification_result(FINAL)
        if with_state:
            yield state("idle")
        await asyncio.sleep(30)
    return fake_query


class TestEnvOptIn:
    def test_state_events_requested_in_every_mode(self):
        """① 두 인증 모드 · 두 프로바이더 모두, 부모 환경의 다른 값도 덮는다."""
        parent = {"PATH": "/usr/bin", "CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS": "0"}
        cases = [(VllmProvider(), ResolvedTarget("vLLM", "", "", "glm")),
                 (OpenAIProvider(), ResolvedTarget("OpenAI", "", "sk", "GLM-5.3"))]
        for mode in env_mod.AUTH_MODES:
            spec = env_mod.AgentEnvSpec(base_url="http://litellm:4000", litellm_key="proxy", small_model="m",
                                        disable_nonessential="1", mode=mode)
            for provider, target in cases:
                env = env_mod.build_agent_env(provider, target, spec, base_env=parent)
                assert env["CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS"] == "1", (mode, provider.label)


class TestStateTracking:
    def test_state_frame_sets_cli_state(self):
        s = F._translate_all(state("running"))
        assert s.cli_state == "running"
        s = F._translate_all(state("running"), state("idle"))
        assert s.cli_state == "idle"

    def test_malformed_state_is_ignored(self):
        """② 모르는 형태를 `running`으로 오해해 턴을 붙잡지 않는다 — 미보고와 같게 장부 판정으로."""
        s = F._translate_all(F.SystemMessage("session_state_changed", {"state": None}),
                             F.SystemMessage("session_state_changed", "running"))
        assert s.cli_state is None

    def test_state_is_turn_scoped(self):
        s = F._translate_all(state("running"))
        s.begin_turn()
        assert s.cli_state is None and s.last_answer_at == 0.0 and s.answer_open is False

    def test_bookkeeping_flag(self):
        s, orc = F._session(), Orchestrator()

        async def go():
            await orc._translate(s, F.AssistantMessage([F.TextBlock("답")]))
            err = F.ResultMessage("", num_turns=0)
            err.subtype = "error_during_execution"
            return [await orc._translate(s, m) for m in
                    (bookkeeping_result(), F.ResultMessage("답", num_turns=1), err, F.ResultMessage("", num_turns=1))]
        bk, answer, err, empty_one_turn = asyncio.run(go())
        assert bk["bookkeeping"] is True and bk["origin"] == "task-notification"
        assert answer["bookkeeping"] is False and answer["origin"] == ""
        assert err["bookkeeping"] is False, "오류 결과는 언제나 터미널"
        assert empty_one_turn["bookkeeping"] is False, "모델이 실제로 돈 빈 답변은 부산물이 아니다"


class TestEndGateState:
    def test_running_holds_idle_releases(self):
        """③ 서브에이전트가 다 끝났어도 CLI가 running이면 연다 · idle이면 장부의 followup 없이 놓는다."""
        s = F._translate_all(F.AssistantMessage([F.ToolUseBlock("Agent", "t1")]), F.started("t1", "a1"),
                             state("running"), F.ResultMessage(PLACEHOLDER), F.notified("t1", "a1"))
        assert s.answer_open is False
        s.last_result_at = s.last_answer_at = time.monotonic()
        assert asyncio.run(Orchestrator._end_gate(s)) == "cli_running"
        s.cli_state = "idle"
        s.last_result_at = 0.0
        assert asyncio.run(Orchestrator._end_gate(s)) is None

    def test_running_is_bounded_by_idle_seconds(self, monkeypatch):
        monkeypatch.setattr(orch_mod, "_CLI_RUNNING_IDLE_SECONDS", 10.0)
        s = F._translate_all(F.AssistantMessage([F.ToolUseBlock("Agent", "t1")]), F.started("t1", "a1"),
                             state("running"), F.ResultMessage(PLACEHOLDER), F.notified("t1", "a1"))
        assert asyncio.run(Orchestrator._end_gate(s, idle_seconds=9.0)) == "cli_running"
        assert asyncio.run(Orchestrator._end_gate(s, idle_seconds=10.0)) is None

    def test_plain_turn_is_not_held_by_state(self):
        """백그라운드 일이 없는 턴은 상태 신호에 묶지 않는다 — `idle`을 빠뜨리는 CLI에서 모든 턴이 상한까지 열리지 않게(리뷰 #2)."""
        s = F._translate_all(state("running"), F.AssistantMessage([F.TextBlock("답")]), F.ResultMessage("답"))
        assert asyncio.run(Orchestrator._end_gate(s)) is None

    def test_only_running_holds(self):
        """`requires_action`·모르는 상태는 `idle`과 같게 — 문자열이면 무엇이든 붙잡던 것을 고정(리뷰 #2)."""
        for st in ("requires_action", "paused"):
            s = F._translate_all(F.AssistantMessage([F.ToolUseBlock("Agent", "t1")]), F.started("t1", "a1"),
                                 F.ResultMessage(PLACEHOLDER), F.notified("t1", "a1"), state(st))
            assert asyncio.run(Orchestrator._end_gate(s)) is None, st

    def test_subagent_assistant_does_not_open_answer(self):
        """서브에이전트(parent 있음)의 AssistantMessage는 메인 답변이 아니다 — `answer_open`을 열면 idle 뒤에도 붙잡는다."""
        s = F._translate_all(F.AssistantMessage([F.ToolUseBlock("Agent", "t1")]), F.ResultMessage(PLACEHOLDER),
                             F.AssistantMessage([F.TextBlock("서브 진행")], parent="t1"))
        assert s.answer_open is False

    def test_ledger_agents_still_win_over_idle(self):
        """장부에 살아 있는 에이전트가 있으면 idle이어도 그쪽을 따른다(reconcile이 마감 — 누락 관측을 남긴다)."""
        s = F._translate_all(F.AssistantMessage([F.ToolUseBlock("Agent", "t1")]), F.started("t1", "a1"),
                             state("idle"))
        assert asyncio.run(Orchestrator._end_gate(s)) == "agents"

    def test_no_state_falls_back_to_followup_ledger(self):
        s = F._translate_all(F.AssistantMessage([F.ToolUseBlock("Agent", "t1")]), F.started("t1", "a1"),
                             F.notified("t1", "a1"))
        assert s.cli_state is None
        assert asyncio.run(Orchestrator._end_gate(s)) == "followup"


class TestRunCoalescedNotifications:
    def test_coalesced_wire_without_state_frames(self, monkeypatch):
        """④ 상태 신호 없이도: 빈 결과는 후속 답변이 아니므로 최종 답변까지 기다린다(수정 전: 예고문으로 종료)."""
        s = F._run_turn(monkeypatch, _coalesced_stream(with_state=False))
        done = F._of(s, MT.AGENT_COMPLETE)
        assert len(done) == 1 and done[0]["response"] == FINAL
        assert s.turn_agents == {"done": 3} and s.turn_notifications == 3

    def test_coalesced_wire_with_state_frames(self, monkeypatch):
        s = F._run_turn(monkeypatch, _coalesced_stream(with_state=True))
        done = F._of(s, MT.AGENT_COMPLETE)
        assert len(done) == 1 and done[0]["response"] == FINAL
        assert s.cli_state == "idle"

    def test_early_notification_with_state_frames(self, monkeypatch):
        """⑤ 알림이 예고문보다 먼저 와도 CLI가 running인 동안 연다 → 최종 답변."""
        s = F._run_turn(monkeypatch, _early_stream(with_state=True))
        assert F._of(s, MT.AGENT_COMPLETE)[0]["response"] == FINAL

    def test_early_notification_without_state_survives_the_ledger_limit(self, monkeypatch):
        """⑤ + 재설계 — 상태 신호가 없으면 장부는 예고문을 "알림 뒤 답변"으로 보고 게이트를 연다(장부의 원리적 한계). 그래도
        CLI를 끊지 않고 SDK가 스트림을 닫을 때까지 읽으므로 최종 답변이 남는다. 음성 대조: 게이트 해제 즉시 끊으면(settle=0) 예고문."""
        s = F._run_turn(monkeypatch, _early_stream(with_state=False))
        assert F._of(s, MT.AGENT_COMPLETE)[0]["response"] == FINAL
        s = F._run_turn(monkeypatch, _early_stream(with_state=False), settle=0.0)
        assert F._of(s, MT.AGENT_COMPLETE)[0]["response"] == PLACEHOLDER

    def test_idle_before_final_result_does_not_drop_it(self, monkeypatch):
        """`idle`이 최종 ResultMessage보다 먼저 와도(SDK 소스가 언급하는 순서) 그 결과를 버리지 않는다."""
        async def fake_query(prompt, options):
            yield state("running")
            for m in _spawn(1):
                yield m
            yield F.AssistantMessage([F.TextBlock(PLACEHOLDER)])
            yield F.ResultMessage(PLACEHOLDER, num_turns=2)
            await asyncio.sleep(0.2)
            yield F.notified("t0", "a0", summary="SUB-0 결과")
            yield F.AssistantMessage([F.TextBlock(FINAL)])
            yield state("idle")
            await asyncio.sleep(0.6)
            yield notification_result(FINAL)
            await asyncio.sleep(30)
        s = F._run_turn(monkeypatch, fake_query)
        assert F._of(s, MT.AGENT_COMPLETE)[0]["response"] == FINAL

    def test_plain_turn_waits_only_for_idle(self, monkeypatch):
        """회귀 방어 — 서브에이전트 없는 턴은 결과 직후 오는 idle에서 바로 끝난다."""
        async def fake_query(prompt, options):
            yield state("running")
            yield F.AssistantMessage([F.TextBlock("안녕하세요")])
            yield F.ResultMessage("안녕하세요")
            yield state("idle")
            await asyncio.sleep(30)
        t0 = time.monotonic()
        s = F._run_turn(monkeypatch, fake_query)
        assert F._of(s, MT.AGENT_COMPLETE)[0]["response"] == "안녕하세요"
        assert time.monotonic() - t0 < 5


class TestFailedFollowupIsNotIntegration:
    def test_failed_followup_uses_collected_outputs(self, monkeypatch):
        """⑥ 알림 뒤 후속 답변이 오류로 끝나면 '반영했다'가 아니다 — 서버가 알림 summary로 보강한다."""
        async def fake_query(prompt, options):
            for m in _spawn(1):
                yield m
            yield F.AssistantMessage([F.TextBlock(PLACEHOLDER)])
            yield F.ResultMessage(PLACEHOLDER, num_turns=2)
            await asyncio.sleep(0.2)
            yield F.notified("t0", "a0", summary="SUB-0 결과: 이슈 3건")
            err = F.ResultMessage("API Error: 500", num_turns=1)
            err.is_error = True
            yield err
        s = F._run_turn(monkeypatch, fake_query)
        resp = F._of(s, MT.AGENT_COMPLETE)[0]["response"]
        assert "SUB-0 결과: 이슈 3건" in resp and "서브에이전트 산출물" in resp


class ResultError(Exception):
    """SDK 0.2.174 `claude_agent_sdk.ResultError` 대역 — 판정은 클래스 이름으로 한다(`_is_reported_result_error`)."""


class TestNaturalStreamEnd:
    """2026-11-09 재설계 — 게이트는 입력만 닫고, 턴은 SDK가 스트림을 닫을 때 끝난다."""

    def test_blind_gate_keeps_every_report(self, monkeypatch):
        """판정이 완전히 틀려도(게이트가 언제나 "끝") 묶인 알림 뒤의 최종 답변을 잃지 않는다 — `--fault gate_blind`의 단위판."""
        async def blind(session, **_):
            return None

        async def ending(prompt, options):
            async for m in _coalesced_stream(with_state=False)(prompt, options):
                yield m
                if isinstance(m, F.ResultMessage) and m.result == FINAL:
                    return
        s = F._run_turn(monkeypatch, ending, gate=blind, settle=5.0)
        assert F._of(s, MT.AGENT_COMPLETE)[0]["response"] == FINAL
        assert s.turn_agents == {"done": 3}
        s = F._run_turn(monkeypatch, ending, gate=blind, settle=0.0)
        assert F._of(s, MT.AGENT_COMPLETE)[0]["response"] == PLACEHOLDER, "음성 대조 — 해제 즉시 끊으면 예고문"

    def test_result_error_after_error_result_is_one_error(self, monkeypatch):
        """오류 결과 뒤 CLI가 0이 아닌 코드로 끝나 SDK가 ResultError를 던져도 오류 카드는 한 번(리뷰 #3)."""
        async def fake_query(prompt, options):
            yield state("running")
            yield F.AssistantMessage([F.TextBlock("")])
            err = F.ResultMessage("API Error: 401 invalid key", num_turns=1)
            err.is_error = True
            yield err
            await asyncio.sleep(0.2)
            raise ResultError("Claude Code returned an error result: API Error: 401 (exit code: 1)")
        s = F._run_turn(monkeypatch, fake_query, settle=5.0)
        assert len(F._of(s, MT.ERROR)) == 1
        assert len(F._of(s, MT.AGENT_COMPLETE)) == 1

    def test_unexpected_crash_after_success_is_still_an_error(self, monkeypatch):
        """성공 결과 뒤의 같은 이름 예외는 부산물이 아니다 — 진짜 충돌은 삼키지 않는다."""
        async def fake_query(prompt, options):
            yield F.AssistantMessage([F.ToolUseBlock("Agent", "t1")])
            yield F.started("t1", "a1")
            yield F.ResultMessage(PLACEHOLDER, num_turns=2)
            await asyncio.sleep(0.2)
            raise ResultError("boom")
        s = F._run_turn(monkeypatch, fake_query, settle=5.0)
        assert len(F._of(s, MT.ERROR)) == 1 and len(F._of(s, MT.AGENT_COMPLETE)) == 1

    def test_idle_before_error_result_still_reports_it(self, monkeypatch):
        """알림 뒤 후속 호출이 AssistantMessage 없이 실패하고 `idle`이 결과보다 먼저 와도 오류 결과를 버리지 않는다(리뷰 #4)."""
        async def fake_query(prompt, options):
            yield state("running")
            for m in _spawn(1):
                yield m
            yield F.AssistantMessage([F.TextBlock(PLACEHOLDER)])
            yield F.ResultMessage(PLACEHOLDER, num_turns=2)
            await asyncio.sleep(0.2)
            yield F.notified("t0", "a0", summary="SUB-0 결과: 이슈 3건")
            yield state("idle")
            await asyncio.sleep(0.3)
            err = F.ResultMessage("API Error: 500", num_turns=1)
            err.is_error = True
            yield err
        s = F._run_turn(monkeypatch, fake_query, settle=5.0)
        assert len(F._of(s, MT.ERROR)) == 1
        assert "SUB-0 결과: 이슈 3건" in F._of(s, MT.AGENT_COMPLETE)[0]["response"]


class ProcessError(Exception):
    """SDK `ProcessError` 대역(이름으로 판정)."""
    def __init__(self, msg, exit_code=None):
        super().__init__(msg)
        self.exit_code = exit_code


class TestBareProcessErrorAfterErrorResult:
    def _stream(self, exc):
        async def fake_query(prompt, options):
            yield state("running")
            yield F.AssistantMessage([F.TextBlock("")])
            err = F.ResultMessage("API Error: 400 bad request", num_turns=1)
            err.is_error = True
            yield err
            await asyncio.sleep(0.1)
            raise exc
        return fake_query

    def test_exit_code_1_after_error_result_is_one_error(self, monkeypatch):
        """SDK가 ResultError로 못 바꾼 맨 ProcessError(종료 코드 1)도 이미 전한 오류 결과의 부산물이다."""
        s = F._run_turn(monkeypatch, self._stream(ProcessError("Command failed with exit code 1", exit_code=1)), settle=5.0)
        assert len(F._of(s, MT.ERROR)) == 1 and len(F._of(s, MT.AGENT_COMPLETE)) == 1

    def test_other_exit_code_is_still_reported(self, monkeypatch):
        """다른 종료 코드(예: 신호로 죽음 -9)는 부산물이 아니다 — 두 번째 안내로 드러낸다."""
        s = F._run_turn(monkeypatch, self._stream(ProcessError("killed", exit_code=-9)), settle=5.0)
        assert len(F._of(s, MT.ERROR)) == 2


_TAP_PROBE = r"""
import asyncio, json, sys
sys.path.insert(0, sys.argv[1])
from claude_agent_sdk import ClaudeAgentOptions
from claude_agent_sdk._internal.transport import subprocess_cli as sdk
from deepassist import steer
frames = [{"type": "result", "is_error": True},
          {"type": "command_lifecycle", "command_uuid": "u1", "state": "completed"},
          {"type": "system", "subtype": "session_state_changed", "state": "idle"}]
async def fake_read(self):
    for f in frames:
        yield f
sdk.SubprocessCLITransport.read_messages = fake_read
seen = []
tap = steer.build_tap_transport("x", ClaudeAgentOptions(cli_path="/bin/true"), lambda u, st: seen.append([u, st]))
async def go():
    return [f async for f in tap.read_messages()]
print(json.dumps({"seen": seen, "out": [f["type"] for f in asyncio.run(go())]}))
"""


class TestLifecycleTap:
    def test_tap_consumes_lifecycle_frames(self):
        """lifecycle 프레임은 콜백만 받고 SDK로 넘기지 않는다 — 넘기면 SDK가 오류 결과 뒤 종료를 맨 ProcessError + ERROR로 낸다.

        실제 SDK의 `SubprocessCLITransport`를 상속하는 클래스라 conftest 스텁 밖(하위 프로세스)에서 잰다. SDK가 없으면 건너뛴다.
        음성 대조: `build_tap_transport`의 `continue`를 지우면(종전처럼 흘리면) out에 command_lifecycle이 끼어 실패한다.
        """
        import json
        import subprocess
        import sys
        root = str(Path(__file__).resolve().parents[1])
        r = subprocess.run([sys.executable, "-c", _TAP_PROBE, root], capture_output=True, text=True, timeout=60)
        if r.returncode != 0 and "No module named 'claude_agent_sdk" in r.stderr:
            pytest.skip("claude-agent-sdk 미설치")
        assert r.returncode == 0, r.stderr[-2000:]
        got = json.loads(r.stdout.strip().splitlines()[-1])
        assert got["seen"] == [["u1", "completed"]]
        assert got["out"] == ["result", "system"]


class TestSteerTimeoutStillEndsTheTurn:
    """리뷰 #1 — 추가 지시가 CLI 큐에 들어갔는데 결과 없이 멈추면(`queued`에 머묾) SDK는 다시 열린 실행을 끝내지 못한다. 그 경우만
    종전처럼 `STEER_IDLE_SECONDS`에 턴을 끊는다 — 입력만 닫고 settle 상한(600s)까지 기다리지 않는다."""

    def test_stuck_steer_ends_at_steer_idle_not_settle(self, monkeypatch):
        from deepassist.steer import SteerChannel, new_id
        monkeypatch.setattr(orch_mod, "STEER_IDLE_SECONDS", 0.5)
        s = F._session()
        ch = SteerChannel(new_id(), max_chars=2000, max_per_turn=5, queue_timeout=10.0)
        s.active_steer = ch
        closed = []

        async def fake_query(prompt, options):
            first = await prompt.__anext__()
            ch.on_lifecycle(first["uuid"], "started")
            yield F.AssistantMessage([F.TextBlock("답")])
            assert ch.submit("steer-stuck-01", "하나 더") is None
            item = await prompt.__anext__()
            ch.on_lifecycle(item["uuid"], "queued")
            yield F.ResultMessage("답")
            try:
                await asyncio.sleep(60)
            finally:
                closed.append(True)
        t0 = time.monotonic()
        s2 = F._run_turn(monkeypatch, fake_query, settle=30.0, steer=ch, session=s)
        assert s2 is s and closed
        assert time.monotonic() - t0 < 5, "settle 상한이 아니라 STEER_IDLE_SECONDS에 끝나야 한다"
        assert ch.items["steer-stuck-01"].state == "dropped"
        assert len(F._of(s, MT.AGENT_COMPLETE)) == 1


class TestBookkeepingAfterErrorResult:
    def test_bookkeeping_result_does_not_forget_the_error(self, monkeypatch):
        """리뷰 #3 — 오류 결과 뒤 빈 결과(num_turns=0)가 끼어도 그 뒤의 종료 코드 1은 부산물이다 — 오류 카드 1회."""
        async def fake_query(prompt, options):
            yield state("running")
            yield F.AssistantMessage([F.TextBlock("")])
            err = F.ResultMessage("API Error: 400", num_turns=1)
            err.is_error = True
            yield err
            yield bookkeeping_result()
            await asyncio.sleep(0.1)
            raise ProcessError("Command failed with exit code 1", exit_code=1)
        s = F._run_turn(monkeypatch, fake_query, settle=5.0)
        assert len(F._of(s, MT.ERROR)) == 1 and len(F._of(s, MT.AGENT_COMPLETE)) == 1


class TestCancelDuringSettling:
    """게이트가 풀려 SDK의 스트림 종료를 기다리는 창(settling)에서 취소돼도 종료 통지 불변식이 선다 — `agent_complete` 1회 · `stopped`.

    재설계로 새로 생긴 창이다(종전엔 게이트 해제 = 즉시 종료라 이 창이 없었다). 중지·끊김은 handler가 `run_task.cancel()`로 들어온다.
    """

    @pytest.mark.parametrize("with_steer", [False, True])
    def test_cancel_in_settling_window(self, monkeypatch, with_steer):
        from deepassist.steer import SteerChannel, new_id
        s = F._session()
        orc = Orchestrator()
        ch = None
        if with_steer:
            ch = SteerChannel(new_id(), max_chars=2000, max_per_turn=5, queue_timeout=10.0)
            s.active_steer = ch
        monkeypatch.setattr(orch_mod, "_SDK_OK", True)
        monkeypatch.setattr(orch_mod, "build_tap_transport", lambda prompt, options, cb: None)
        monkeypatch.setattr(Orchestrator, "_build_options", lambda self, sess: object())
        monkeypatch.setattr(Orchestrator, "_synthesize", lambda self, sess, c, o: F._none())
        monkeypatch.setattr(orch_mod, "harvest_from_transcripts", lambda _s: _empty())
        cleared = asyncio.Event()
        real_gate = Orchestrator._end_gate

        async def gate(sess, **kw):
            r = await real_gate(sess, **kw)
            if r is None:
                cleared.set()
            return r
        monkeypatch.setattr(Orchestrator, "_end_gate", staticmethod(gate))
        closed = []

        async def fake_query(prompt, options):
            if with_steer:
                first = await prompt.__anext__()
                ch.on_lifecycle(first["uuid"], "started")
            yield F.AssistantMessage([F.TextBlock("답")])
            yield F.ResultMessage("답")
            try:
                await asyncio.sleep(60)
            finally:
                closed.append(True)
        monkeypatch.setattr(orch_mod, "query", fake_query, raising=False)

        async def go():
            task = asyncio.create_task(orc.run(s, "x", steer=ch))
            await asyncio.wait_for(cleared.wait(), 5)
            await asyncio.sleep(0.2)
            assert not s.turn_done, "settling 중에는 아직 끝나지 않았어야 한다"
            if ch is not None:
                ch.close("stopped")
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        asyncio.run(go())
        done = F._of(s, MT.AGENT_COMPLETE)
        assert len(done) == 1 and done[0]["stopped"] is True
        assert closed, "취소가 SDK 제너레이터까지 닿아야 한다(aclose)"


async def _empty():
    return []


class TestIntegrationJudgment:
    def test_early_notification_then_failed_followup_is_not_integrated(self, monkeypatch):
        """리뷰 #1 — 알림이 예고문보다 먼저 오고 CLI가 돌린 후속이 실패하면 예고문은 알림을 반영한 답이 아니다 → 보강."""
        async def fake_query(prompt, options):
            yield state("running")
            for m in _spawn(2):
                yield m
            for k in range(2):
                yield F.notified(f"t{k}", f"a{k}", summary=f"SUB-{k} 결과")
            yield F.AssistantMessage([F.TextBlock(PLACEHOLDER)])
            yield F.ResultMessage(PLACEHOLDER, num_turns=3)
            await asyncio.sleep(0.2)
            err = F.ResultMessage("API Error: 500", num_turns=1)
            err.is_error = True
            yield err
            yield state("idle")
        s = F._run_turn(monkeypatch, fake_query, settle=5.0)
        resp = F._of(s, MT.AGENT_COMPLETE)[0]["response"]
        assert "SUB-0 결과" in resp and "SUB-1 결과" in resp

    def test_bookkeeping_then_real_answer_is_integrated(self, monkeypatch):
        """대조 — 빈 결과(미채택) 뒤에 실제 답변이 오면 반영이다. 서버 수집분을 덧붙이지 않는다."""
        s = F._run_turn(monkeypatch, _coalesced_stream(with_state=True))
        resp = F._of(s, MT.AGENT_COMPLETE)[0]["response"]
        assert resp == FINAL and "서브에이전트 산출물" not in resp


class TestPlaceholderAfterNotificationsIsFlagged:
    """알림이 **메인 턴 도중**(예고문보다 먼저) 전달되면 CLI는 후속 턴을 돌리지 않는다 — 모델이 그 알림을 못 봤다면 턴은
    "기다리는 중"으로 끝나고, 시각 비교(`notifications_integrated`)는 그것을 "알림 뒤 답변"으로 본다(2026-11-10 운영 신고,
    재현 `subagent_parallel.py` `extra=1 sysblind=1`). 근본 수정은 `llm/env.py`(알림의 전달 형태)이고, 여기서는 운영
    로그(WARNING)만으로 그 턴을 가려낼 수 있음을 고정한다."""

    @staticmethod
    def _stream(final):
        async def fake_query(prompt, options):
            yield state("running")
            for m in _spawn(2):
                yield m
            yield F.notified("t0", "a0", summary="SUB-0 결과: 이슈 3건")
            yield F.notified("t1", "a1", summary="SUB-1 결과: 이슈 1건")
            yield F.AssistantMessage([F.TextBlock(final)])
            yield F.ResultMessage(final, num_turns=3)
            yield state("idle")
        return fake_query

    def test_placeholder_length_answer_after_all_notifications_warns(self, monkeypatch, caplog):
        caplog.set_level("WARNING", logger="deepassist.orchestrator")
        s = F._run_turn(monkeypatch, self._stream(PLACEHOLDER))
        assert F._of(s, MT.AGENT_COMPLETE)[0]["response"] == PLACEHOLDER
        hits = [r for r in caplog.records if "예고문 길이" in r.getMessage()]
        assert len(hits) == 1 and "알림 2건" in hits[0].getMessage().replace("완료 알림", "알림")

    def test_substantive_answer_does_not_warn(self, monkeypatch, caplog):
        caplog.set_level("WARNING", logger="deepassist.orchestrator")
        F._run_turn(monkeypatch, self._stream("최종 정리. " + "파트별 이슈와 근거를 정리했다. " * 30))
        assert not [r for r in caplog.records if "예고문 길이" in r.getMessage()]
