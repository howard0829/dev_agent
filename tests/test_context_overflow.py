"""컨텍스트 한도 초과의 **관측과 안내** — 계측(usage 로그) + 분류(오류 안내).

이 리포에는 컨텍스트 초과를 다루는 코드가 없었고, 초과는 두 경로로 들어온다.
둘 다 사용자에게는 원인이 보이지 않았다:

  ① 예외로 올라오는 경우 → `_classify_agent_error`가 미분류(`agent_error`)로 흘렸다.
  ② 터미널 `ResultMessage(subtype="error_during_execution")` → `_TERMINAL_RESULT_SUBTYPES`에
     들어 있어 **정상 종료로 처리**됐고, `result`가 비어 있어 **오류 표시 없는 빈 답변**이
     나갔다(사용자에게는 '완료'로 보인다).

⚠ 임계 경고는 **일부러 만들지 않았다.** 서버는 모델의 실제 컨텍스트 창을 모른다
  (CLI는 커스텀 모델명을 모르는 모델로 보고 200,000을 가정한다). 여기서 고정하는 것은
  "숫자가 로그에 남는가"와 "원인이 사용자에게 전달되는가"뿐이다.

음성 대조(판별력) — 아래 중 하나라도 되돌리면 이 파일이 실패해야 한다:
  · `format_usage` 호출을 요약에서 제거 → `test_summary_carries_token_numbers`
  · 캐시 토큰을 입력합에서 제외 → `test_cache_tokens_count_toward_context`
  · `_ERROR_HINTS`의 컨텍스트 항목 삭제 → `test_context_overflow_messages_classified`
  · auth 항목의 401을 맨 substring으로 되돌림 → `test_token_count_containing_401_is_not_auth`(2026-11-10까지는 "컨텍스트 항목을 auth 뒤로
    이동"이 판별 조건이었다 — 지금은 `_status(401)`이 원인을 없애 순서와 무관하게 통과한다, `test_error_status_codes.py`)
  · 터미널 오류 결과의 error 프레임 삭제 → `test_failed_result_sends_error_frame`
"""

from __future__ import annotations

import asyncio
import logging
import types

import pytest

from deepassist.orchestrator import Orchestrator, _classify_error_text
from deepassist.protocol import MessageType as MT
from deepassist.turn_summary import format_usage, log_turn_summary
from deepassist.ws.session import Session


# ── ① 계측: usage가 요약 한 줄에 남는가 ──────────────────────────────────────

def _session():
    """bridge 없이 상태만 가진 Session — 요약은 카운터만 읽는다."""
    s = Session.__new__(Session)
    Session.__init__(s, bridge=types.SimpleNamespace())
    return s


def _summary_line(caplog, payload) -> str:
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="deepassist.turn_summary"):
        log_turn_summary(_session(), payload, stopped=False)
    lines = [r.getMessage() for r in caplog.records if "턴 종료 요약" in r.getMessage()]
    assert len(lines) == 1, lines
    return lines[0]


def test_summary_carries_token_numbers(caplog):
    """usage가 오면 요약 한 줄에 숫자가 실린다 — 이 로그가 없으면 초과 직전 곡선을 못 본다."""
    line = _summary_line(caplog, {"response": "x" * 500, "metrics": {
        "num_turns": 3,
        "usage": {"input_tokens": 12345, "output_tokens": 678},
    }})
    assert "in=12,345" in line and "out=678" in line
    assert "입력합=12,345" in line


def test_summary_unchanged_without_usage(caplog):
    """usage가 없으면 문구를 늘리지 않는다(기존 로그 파싱·눈대중을 깨지 않기 위함)."""
    line = _summary_line(caplog, {"response": "x" * 500, "metrics": {"num_turns": 1}})
    assert "토큰" not in line


def test_cache_tokens_count_toward_context():
    """캐시 read/write는 `input_tokens`에서 빠지지만 **창은 그대로 차지한다** — 더해야 한다.

    빼고 보면 40k짜리 대화가 1k로 보여서 그 숫자로는 초과를 영영 예측할 수 없다.
    """
    text = format_usage({"input_tokens": 1000, "output_tokens": 50,
                         "cache_read_input_tokens": 30000,
                         "cache_creation_input_tokens": 9000})
    assert "입력합=40,000" in text
    assert "캐시(read 30,000/write 9,000)" in text


def test_unknown_usage_shape_is_visible_not_silent():
    """필드명이 바뀌면(§11) 0으로 조용히 사라지지 말고 **사실이 보여야** 한다."""
    assert format_usage({"prompt_tokens": 100}).strip() != ""
    assert "해석 실패" in format_usage({"prompt_tokens": 100})
    assert format_usage(None) == ""


# ── ② 분류: 원인이 사용자에게 전달되는가 ─────────────────────────────────────

# 백엔드마다 문구가 다르다 — 실제로 관측되는 형태를 모두 고정한다.
_OVERFLOW_MESSAGES = [
    # Anthropic 포맷(LiteLLM이 그대로 중계) · CLI가 사용자에게 보여주는 문구
    "BadRequestError: prompt is too long: 250000 tokens > 200000 maximum",
    # OpenAI/vLLM 호환 백엔드
    "This model's maximum context length is 32768 tokens. However, you requested 41000 tokens.",
    "Error code: 400 - {'error': {'code': 'context_length_exceeded'}}",
    # LiteLLM 예외 클래스명
    "ContextWindowExceededError: litellm.ContextWindowExceededError: ...",
    # CLI 자체 판정 문구
    "input is too long for requested model",
]


@pytest.mark.parametrize("text", _OVERFLOW_MESSAGES)
def test_context_overflow_messages_classified(text):
    code, hint = _classify_error_text(text)
    assert code == "llm_context_length_exceeded", text
    assert "새로고침" in hint


def test_token_count_containing_401_is_not_auth():
    """토큰 수에 우연히 섞인 "401"이 인증 실패로 오분류되면 안 된다.

    종전 auth 항목은 맨 substring "401"에 걸려, 컨텍스트 항목이 그 뒤에 있으면 "40100 tokens"가 "API Key를 확인하세요"라는 **완전히 틀린 안내**를
    냈다(순서로 막았다). 지금은 상태 코드를 홀로 선 숫자로만 찾는다(`orchestrator._status`).
    """
    code, _ = _classify_error_text(
        "This model's maximum context length is 32768 tokens. "
        "However, you requested 40100 tokens.")
    assert code == "llm_context_length_exceeded"


def test_real_auth_error_still_classified():
    """컨텍스트 항목을 앞에 끼운 뒤에도 진짜 401은 그대로 인증 실패여야 한다(오탐 방지)."""
    code, _ = _classify_error_text("AuthenticationError: 401 unauthorized")
    assert code == "llm_auth_failed"


def test_ordinary_error_stays_unclassified():
    """추측 금지 — 확정할 수 없는 오류에 그럴듯한 안내를 붙이지 않는다."""
    assert _classify_error_text("ValueError: something else")[0] == "agent_error"


# ── ② 터미널 ResultMessage가 오류로 끝난 경우 ────────────────────────────────

class _RecordingBridge:
    def __init__(self):
        self.sent: list[tuple[str, dict]] = []

    async def send(self, msg_type, payload):
        self.sent.append((msg_type, payload))


def _translate_result(**fields):
    """오케스트레이터에 ResultMessage 흉내 객체를 먹이고 나간 프레임을 돌려준다."""
    bridge = _RecordingBridge()
    session = Session.__new__(Session)
    Session.__init__(session, bridge=bridge)
    msg = type("ResultMessage", (), {})()
    for k, v in fields.items():
        setattr(msg, k, v)
    payload = asyncio.run(Orchestrator()._translate(session, msg))
    return payload, bridge.sent


def test_failed_result_sends_error_frame():
    """오류 subtype + 빈 result → **오류 없는 빈 답변**이 아니라 error 프레임이 나가야 한다."""
    payload, sent = _translate_result(
        subtype="error_during_execution", result="", is_error=True,
        usage={"input_tokens": 199000}, num_turns=7)
    errors = [p for t, p in sent if t == MT.ERROR]
    assert len(errors) == 1
    assert errors[0]["code"] == "agent_error"
    assert "error_during_execution" in errors[0]["message"]
    assert payload is not None


def test_failed_result_classifies_context_overflow():
    """result 본문이 원인을 담고 있으면 그 원인을 사람 말로 전달한다."""
    _, sent = _translate_result(
        subtype="error_during_execution",
        result="API Error: prompt is too long: 250000 tokens > 200000 maximum",
        is_error=True, usage={}, num_turns=2)
    errors = [p for t, p in sent if t == MT.ERROR]
    assert len(errors) == 1
    assert errors[0]["code"] == "llm_context_length_exceeded"
    assert "새로고침" in errors[0]["message"]
    assert "prompt is too long" in errors[0]["message"]


def test_success_result_sends_no_error_frame():
    """정상 턴에 오류 토스트가 뜨면 안 된다(오탐이 나면 이 기능 전체가 무력해진다)."""
    _, sent = _translate_result(subtype="success", result="답변", is_error=False,
                                usage={"input_tokens": 10}, num_turns=1)
    assert [t for t, _ in sent if t == MT.ERROR] == []


def test_missing_subtype_sends_no_error_frame():
    """§11 회귀(필드명 변경)로 subtype이 None이 되어도 **정상 턴 전부**에 토스트를 쏘지 않는다."""
    _, sent = _translate_result(result="답변", usage={}, num_turns=1)
    assert [t for t, _ in sent if t == MT.ERROR] == []


def test_error_send_failure_does_not_drop_result():
    """안내 전송이 실패해도 **모델의 답변은 살아야 한다**(부가 기능이 본체를 잡아먹지 않게).

    끊긴 연결에서 `session.send`가 던지는데 그 예외가 새면, 이 payload가 `run()`의 except로
    흘러 답변이 통째로 사라진다. 방어 코드가 **실제로 불리는지**를 여기서 고정한다.
    """
    class _BrokenBridge(_RecordingBridge):
        async def send(self, msg_type, payload):
            raise ConnectionError("연결 끊김")

    session = Session.__new__(Session)
    Session.__init__(session, bridge=_BrokenBridge())
    msg = type("ResultMessage", (), {})()
    for k, v in dict(subtype="error_during_execution", result="답변 일부",
                     is_error=True, usage={}, num_turns=2).items():
        setattr(msg, k, v)
    payload = asyncio.run(Orchestrator()._translate(session, msg))
    assert payload is not None and payload["response"] == "답변 일부"
