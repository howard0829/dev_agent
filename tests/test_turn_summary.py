"""턴 종료 요약 경고("산출물 없이 종료")의 **판별력** 테스트.

이 경고는 사용자 눈에 '완료'로 보이는 턴이 실제로는 빈 턴이었음을 알리는 유일한 창구다.
그래서 두 방향으로 모두 틀리면 안 된다:

- **오탐** — 정상 턴에 경고가 뜨면 경고가 도배돼 진짜 회귀가 묻힌다. 실제로 그렇게 됐다:
  도구 왕복이 0이면 SDK 루프는 첫 응답에서 끝나 `num_turns=1`이 되는데, 예전 판정식은
  답변 자체를 산출물로 세지 않아 **도구 없이 대화로 답한 모든 턴**이 경고 대상이었다.
- **미탐** — `incomplete`/`background-ack`(버려진 서브에이전트)를 산출물로 세면, 이 경고가
  원래 잡으려던 사고에서 되레 침묵한다.

⚠ 이 테스트의 핵심은 **정상 턴 시나리오를 통과시키는 것**이다. 사고 시나리오만 검증하면
판별력 0인 판정식도 "통과"한다 — 그것이 이 경고가 오탐을 달고 배포된 경위다.
경위: memory/trouble_shootings/orchestration.md
"""

from __future__ import annotations

import logging
import types

import pytest

from deepassist.orchestrator import Orchestrator
from deepassist.ws.session import Session

# (fastapi 미설치 환경에서 import를 통과시키는 스텁은 conftest.py에 있다)

_BARREN_MARK = "산출물 없이 종료"


def _session(**state):
    """bridge 없이 상태만 가진 Session — _log_turn_summary는 카운터만 읽는다."""
    s = Session.__new__(Session)
    Session.__init__(s, bridge=types.SimpleNamespace())
    for k, v in state.items():
        setattr(s, k, v)
    return s


def _barren_records(caplog, state, payload, *, stopped=False):
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="deepassist.orchestrator"):
        Orchestrator._log_turn_summary(_session(**state), payload, stopped=stopped)
    return [r for r in caplog.records
            if r.levelno >= logging.WARNING and _BARREN_MARK in r.getMessage()]


def _warned(caplog, state, payload, *, stopped=False) -> bool:
    return bool(_barren_records(caplog, state, payload, stopped=stopped))


# (id, 세션 상태, result_payload, stopped, 경고가_나야_하는가)
CASES = [
    # ── 정상 턴: 경고가 뜨면 안 된다 ──
    ("대화_답변만", dict(),
     {"response": "설명" * 921, "metrics": {"num_turns": 1}}, False, False),
    ("지식RAG만_사용", dict(turn_tool_uses={"t1": "mcp__knowledge__rag_search"}),
     {"response": "x" * 3000, "metrics": {"num_turns": 4}}, False, False),
    ("위임도구_사용", dict(turn_tool_calls=3, turn_tool_uses={"t1": "mcp__deepassist__read"}),
     {"response": "x" * 2000, "metrics": {"num_turns": 7}}, False, False),
    ("파일수정_짧은답변", dict(turn_tool_calls=1, modified_files={"a.py"},
                       turn_tool_uses={"t1": "mcp__deepassist__write"}),
     {"response": "완료", "metrics": {"num_turns": 5}}, False, False),
    ("서브에이전트_done_안전망수집", dict(turn_agents_spawned=2, turn_agents={"done": 2},
                                collected_outputs=["결과" * 200],
                                turn_tool_uses={"t1": "Agent"}),
     {"response": "정리했습니다." * 60, "metrics": {"num_turns": 8}}, False, False),
    # 사용자가 중지한 턴은 비어 있는 게 당연하다 — 경고 대상이 아니다.
    ("중지된_빈턴", dict(), {"response": "", "metrics": {"num_turns": 2}}, True, False),
    # 인사·잡담: 남길 산출물이 애초에 없다. 사용자가 "hi"를 칠 때마다 WARNING이 뜨던 것이
    # 이 경고의 주 노이즈원이었다(실측: 인사 18자와 예고문 25자가 같은 경고를 냈다).
    ("인사_턴", dict(),
     {"response": "안녕하세요! 무엇을 도와드릴까요?", "metrics": {"num_turns": 1}}, False, False),
    # ⚠ 의도적 미탐 — 도구를 하나도 안 쓰고 말로만 끝낸 턴은 이제 INFO다(attempted 게이트).
    #   응답 문구로 예고를 판별하는 안은 기각했다(말버릇·언어 의존). 이 케이스를 지우지 말 것 —
    #   기대값이 뒤집히면 그 결정을 되돌린 것이므로 근거를 남기고 바꿔야 한다.
    ("예고문만_남기고_종료_도구없음", dict(),
     {"response": "결과가 모이는 대로 정리해서 알려드리겠습니다.", "metrics": {"num_turns": 1}}, False, False),
    # ── 진짜 빈 턴: 반드시 경고해야 한다 ──
    ("예고문_남기고_종료_도구시도함", dict(turn_tool_uses={"t1": "mcp__deepassist__glob"},
                                turn_failed_tool_ids={"t1"}),
     {"response": "결과가 모이는 대로 정리해서 알려드리겠습니다.", "metrics": {"num_turns": 2}}, False, True),
    ("스폰5개_전부_incomplete", dict(turn_agents_spawned=5, turn_agents={"incomplete": 5},
                                 turn_polls=2, turn_tool_uses={"t1": "Agent", "t2": "TaskList"}),
     {"response": "", "metrics": {"num_turns": 9}}, False, True),
    ("스폰만_하고_ack만_받음", dict(turn_agents_spawned=3, turn_agents={"background-ack": 3},
                             turn_tool_uses={"t1": "Agent"}),
     {"response": "병렬로 3개 띄웠습니다. 결과가 모이면 정리하겠습니다.", "metrics": {"num_turns": 3}}, False, True),
]


@pytest.mark.parametrize("state,payload,stopped,expect_warn",
                         [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_barren_warning_discriminates(caplog, state, payload, stopped, expect_warn):
    assert _warned(caplog, state, payload, stopped=stopped) is expect_warn


def test_substantive_answer_alone_is_an_artifact(caplog):
    """도구를 하나도 안 써도 **실질 답변**이 있으면 빈 턴이 아니다(주 오탐의 회귀 방어)."""
    long_answer = {"response": "가" * 400, "metrics": {"num_turns": 1}}
    short_promise = {"response": "가" * 50, "metrics": {"num_turns": 1}}
    # ⚠ attempted를 **고정한 채** 길이만 바꾼다. 게이트가 생긴 뒤로 "도구도 안 쓴 짧은 답변"은
    #   경고 대상이 아니므로, 스폰을 준 상태에서 비교해야 길이의 판별력을 확인할 수 있다.
    started = dict(turn_agents_spawned=1, turn_agents={"background-ack": 1},
                   turn_tool_uses={"t1": "Agent"})
    assert _warned(caplog, started, long_answer) is False
    # 판별력 확인 — 같은 조건에서 답변만 짧아지면 경고가 나야 한다(둘 다 무경고면 무의미한 통과).
    assert _warned(caplog, started, short_promise) is True


CONVERSATIONAL = [
    "안녕하세요! 무엇을 도와드릴까요?",
    "hi",
    "Hello! How can I help you today?",
    "네, 알겠습니다.",
    "2 + 2 = 4 입니다.",
]


@pytest.mark.parametrize("response", CONVERSATIONAL)
def test_conversational_turn_is_not_a_warning(caplog, response):
    """인사·잡담 턴은 경고 대상이 아니다 — 남길 산출물이 애초에 없다.

    사용자가 습관적으로 "hi"를 치면 매번 WARNING이 떴다. 정상 경로에서 뜨는 경고는 경고가
    아니라 배경 소음이고, 그 상태에서는 진짜 빈 턴이 묻힌다.
    """
    assert _warned(caplog, dict(), {"response": response, "metrics": {"num_turns": 1}}) is False


def test_conversational_gate_still_warns_when_work_started(caplog):
    """게이트의 판별력 — **같은 짧은 응답**이라도 일을 시작했으면 경고해야 한다.

    이 대조가 없으면 "전부 INFO로 내려서 조용해진" 판정식도 위 테스트를 통과한다.
    """
    payload = {"response": "안녕하세요! 무엇을 도와드릴까요?", "metrics": {"num_turns": 1}}
    started = dict(turn_tool_uses={"t1": "mcp__deepassist__read"}, turn_failed_tool_ids={"t1"})
    assert _warned(caplog, started, payload) is True
    spawned = dict(turn_agents_spawned=1, turn_agents={"incomplete": 1},
                   turn_tool_uses={"t1": "Agent"})
    assert _warned(caplog, spawned, payload) is True


def test_failed_tools_do_not_suppress_barren_warning(caplog):
    """**실패한** 도구 시도는 산출물이 아니다 — 알리바이로 쓰이면 경고가 침묵한다.

    실측 사례: WebSearch가 503으로 실패하자 모델이 85자 예고문만 남기고 턴을 끝냈다.
    위임 왕복은 1회 있었으므로 옛 판정식에선 '정상 턴'이었다(왕복 0회 케이스만 잡혔다).
    """
    failed = dict(turn_tool_calls=1,
                  turn_tool_uses={"t1": "mcp__deepassist__web_search"},
                  turn_failed_tool_ids={"t1"})
    short = {"response": "검색이 실패했습니다. 다시 시도해 알려드리겠습니다.", "metrics": {"num_turns": 2}}
    assert _warned(caplog, failed, short) is True
    # 음성 대조 — 같은 호출이 **성공**했으면 경고가 나면 안 된다(판별력 확인).
    succeeded = dict(failed, turn_failed_tool_ids=set())
    assert _warned(caplog, succeeded, short) is False


def test_barren_warning_names_failed_tools(caplog):
    """도구 실패로 포기한 턴과 예고만 하고 끝난 턴은 대응이 다르므로 문구가 갈려야 한다."""
    failed = dict(turn_tool_calls=1,
                  turn_tool_uses={"t1": "mcp__deepassist__web_search"},
                  turn_failed_tool_ids={"t1"})
    (rec,) = _barren_records(caplog, failed, {"response": "", "metrics": {}})
    msg = rec.getMessage()
    assert "도구 실패 1건 후 포기" in msg and "mcp__deepassist__web_search" in msg
    # 실패가 없는 빈 턴은 같은 문구를 쓰면 안 된다 — 원인이 반대편(프롬프트/모델 행동)이다.
    # (attempted 게이트가 생긴 뒤로 경고 자체가 "일을 시작한 턴"에만 붙으므로 스폰을 준다.)
    spawned = dict(turn_agents_spawned=1, turn_agents={"incomplete": 1},
                   turn_tool_uses={"t1": "Agent"})
    (plain,) = _barren_records(caplog, spawned, {"response": "", "metrics": {}})
    assert "후 포기" not in plain.getMessage()


def test_subagent_spawn_is_not_an_alibi(caplog):
    """스폰·상태조회 호출 자체를 '활동'으로 세면 경고가 스스로 무력화된다."""
    spawned_only = dict(turn_agents_spawned=1, turn_agents={"incomplete": 1},
                        turn_tool_uses={"t1": "Agent", "t2": "TaskList"})
    assert _warned(caplog, spawned_only, {"response": "", "metrics": {}}) is True
