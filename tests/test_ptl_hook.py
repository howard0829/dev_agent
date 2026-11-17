"""LiteLLM 콜백의 초과 문구 변환(`tools/litellm/ptl_hook.rewrite`) — `docs/design/context-window.html` §08.

## 왜 이 테스트가 있나

CLI의 반응형 압축(초과 오류 → 요약 → 같은 요청 재시도)은 오류 문구에 `prompt is too long`이 있어야 발동한다. vLLM 원문과
LiteLLM 예외 문구에는 그 문구가 없어, 한 번에 큰 내용이 들어온 턴이 오류로 끝나고 같은 대화는 이후 매 턴 실패했다.
콜백이 문구를 바꾸면 CLI가 회복한다(실측 `tools/harness/context_overflow.py` J1 → J2 · 실제 LiteLLM 1.109.1의
`/v1/messages` 응답 대조 2026-11-17).

고정하는 계약
  · 컨텍스트 초과만 바꾼다. 다른 오류와 이미 바뀐 문구는 그대로 둔다(None).
  · `prompt is too long: <N> tokens > <M> maximum (<원문>)` — 원문이 남아야 서버 `_ERROR_HINTS`가 종전대로 분류한다.
  · 입력 토큰 수를 못 읽으면 한도 + 1을 적는다(수를 지어내 크게 적지 않는다).

LiteLLM이 설치돼 있지 않아도 돈다 — `rewrite`는 순수 함수다.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "litellm"))

from ptl_hook import PromptTooLong, rewrite  # noqa: E402

from deepassist.orchestrator import _classify_error_text  # noqa: E402

# LiteLLM 1.109.1이 hosted_vllm/ 모델의 초과에 낸 예외 문구(실측)
LITELLM = ("litellm.ContextWindowExceededError: litellm.BadRequestError: ContextWindowExceededError: "
           "Hosted_vllmException - {\"error\": {\"message\": \"This model's maximum context length is 262144 tokens. "
           "However, you requested 32000 output tokens and your prompt contains at least 315508 input tokens, "
           "for a total of at least 347508 tokens.\"}}")
OLD_VLLM = ("This model's maximum context length is 131072 tokens. However, you requested 140000 tokens "
            "(135000 in the messages, 5000 in the completion). Please reduce the length of the messages.")


def test_vllm_overflow_becomes_the_phrase_the_cli_recognizes():
    out = rewrite(LITELLM)
    assert out.startswith("prompt is too long: 315508 tokens > 262144 maximum (")
    assert "maximum context length is 262144" in out


def test_older_vllm_wording_is_parsed():
    assert rewrite(OLD_VLLM).startswith("prompt is too long: 135000 tokens > 131072 maximum (")


def test_unknown_input_count_uses_limit_plus_one():
    assert rewrite("maximum context length is 8192 tokens.").startswith("prompt is too long: 8193 tokens > 8192 maximum")


@pytest.mark.parametrize("text", ["", None, "rate limit exceeded", "Invalid API key",
                                  "prompt is too long: 9 tokens > 8 maximum (maximum context length is 8)",
                                  "input is too long for requested model (maximum context length is 8)"])
def test_other_errors_and_already_rewritten_text_are_left_alone(text):
    assert rewrite(text) is None


def test_rewritten_text_is_still_classified_as_context_overflow_by_the_server():
    """회복에 실패한 경우에도 사용자 안내가 바뀌지 않는다."""
    assert _classify_error_text(rewrite(LITELLM))[0] == "llm_context_length_exceeded"


def test_original_is_truncated_so_the_message_stays_bounded():
    out = rewrite("maximum context length is 10 tokens. " + "x" * 5000)
    assert len(out) < 400


def test_hook_rewrites_the_exception_in_place():
    """LiteLLM의 `/v1/messages` 경로는 훅의 반환값을 버리고 같은 예외 객체의 `message`로 응답을 만든다.

    반환값(`HTTPException`)은 fastapi가 있어야 만들어진다. 테스트 환경의 fastapi 스텁에는 그 이름이 없어 ImportError가
    나지만, 제자리 교체는 그 앞에서 끝난다 — 여기서 고정하는 것은 교체다.
    """
    class Boom(Exception):
        def __init__(self, message):
            super().__init__(message)
            self.message = message

    exc = Boom(LITELLM)
    try:
        asyncio.run(PromptTooLong().async_post_call_failure_hook({}, exc, None))
    except ImportError:
        pass
    assert exc.message.startswith("prompt is too long: 315508 tokens > 262144 maximum")
    assert exc.args == (exc.message,)


def test_hook_ignores_unrelated_failures():
    exc = Exception("rate limit exceeded")
    assert asyncio.run(PromptTooLong().async_post_call_failure_hook({}, exc, None)) is None
    assert exc.args == ("rate limit exceeded",)
