"""오류 분류표의 HTTP 상태 코드는 **홀로 선 숫자**로만 맞는다 — 원문의 다른 숫자(포트 · 토큰 수 · id)에 걸리지 않는다.

배경(2026-11-10, 실제 VSCode(code-server 4.145.2) + 실제 서버·CLI 2.1.310 확인 중): 메인의 LLM 호출이 HTTP 500으로 끝났는데 오류 카드가
`llm_rate_limited` "요청이 일시적으로 제한되었습니다(429)"였다. CLI 원문의 게이트웨이 주소 `127.0.0.1:42915`에 맨 substring "429"가 걸렸다.
같은 500이 포트 36393에서는 `agent_error`였다. 같은 부류로 맨 "401"은 토큰 수에 걸린 적이 있다(`test_context_overflow.py`).
"""

from __future__ import annotations

import pytest

from deepassist.orchestrator import _classify_error_text

CLI_500 = ("ResultMessage(subtype=success): API Error: 500 harness: forced. This is a server-side issue, usually temporary "
           "— try again in a moment. If it persists, check your inference gateway (127.0.0.1:{port}).")


@pytest.mark.parametrize("text", [
    CLI_500.format(port=42915),
    CLI_500.format(port=4010),
    CLI_500.format(port=40429),
    CLI_500.format(port=404),
    "API Error: 500 upstream failed (request_id=req_9f404ab1, trace 7f42901c)",
    "API Error: 503 overloaded after 1.429s",
    "API Error: 500 gateway 10.0.4.1:4290/v1/messages",
])
def test_numbers_inside_addresses_and_ids_are_not_status_codes(text):
    """음성 대조: 맨 substring으로 찾던 코드는 첫 줄을 llm_rate_limited, 이하를 auth·rate·model_not_found로 오분류한다."""
    assert _classify_error_text(text)[0] == "agent_error", text


@pytest.mark.parametrize("text, code", [
    ("API Error: 429 Too Many Requests", "llm_rate_limited"),
    ("Error code: 429 - {'error': {'message': 'slow down'}}", "llm_rate_limited"),
    ("RateLimitError: status_code=429", "llm_rate_limited"),
    ("요청 제한(429)", "llm_rate_limited"),
    ("API Error: 401 {\"type\":\"error\"}", "llm_auth_failed"),
    ("HTTP/1.1 401", "llm_auth_failed"),
    ("API Error: 404 {\"error\":\"no such deployment\"}", "llm_model_not_found"),
])
def test_real_status_code_forms_still_classify(text, code):
    assert _classify_error_text(text)[0] == code, text
