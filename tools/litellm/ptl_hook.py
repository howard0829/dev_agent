"""LiteLLM proxy 콜백 — 백엔드의 컨텍스트 초과 400을 CLI가 알아보는 문구로 바꾼다(설계 B).

설계: `docs/design/context-window.html` §08(ADR-0009). **이 파일은 DeepAssist 서버가 import하지 않는다** — 리포 밖 LiteLLM
proxy에 거는 콜백이고, 여기에는 그 원본과 설정 예시를 둔다.

왜 필요한가
    Claude Code CLI는 한도를 넘은 요청에 "반응형 압축"으로 대응한다 — 대화를 요약하고 같은 요청을 다시 보낸다. 그런데 그
    판정은 오류 **문구**로 한다: `prompt is too long`(또는 `input is too long for requested model`)이 있어야 발동한다. vLLM의
    원문 `This model's maximum context length is …`과 LiteLLM의 클래스명 `ContextWindowExceededError`에는 그 문구가 없어,
    CLI는 이것을 그냥 400으로 보고 턴을 오류로 끝낸다. 그 뒤 같은 대화는 매 턴 같은 자리에서 다시 실패한다(회복 불가).
    한 번에 큰 내용(큰 파일 · 긴 도구 결과)이 들어오면 창 노브가 맞아도 이 경로를 탄다 — 선제 압축이 마지막 큰 메시지를
    남기기 때문이다. 이 콜백이 문구를 바꾸면 같은 상황에서 CLI가 요약하고 재시도해 턴이 이어진다
    (실측 `tools/harness/context_overflow.py` J1 → J2).

거는 법 (LiteLLM proxy의 `config.yaml`과 같은 폴더에 이 파일을 둔다)
    litellm_settings:
      callbacks: ptl_hook.proxy_handler_instance

    빼면 즉시 종전 동작으로 돌아간다.

동작
    실패한 호출의 예외 문구에서 `maximum context length is <M>`을 찾는다. 있으면 입력 토큰 수 N을 함께 읽어
    `prompt is too long: <N> tokens > <M> maximum (<원문 앞 300자>)`로 바꾼다. 원문을 괄호 안에 남기는 이유: DeepAssist의
    `orchestrator._ERROR_HINTS`가 회복에 실패한 경우를 여전히 `llm_context_length_exceeded`로 분류해 같은 안내를 낸다.
    초과가 아닌 오류와 이미 바뀐 문구는 건드리지 않는다.

⚠ LiteLLM 내부 구현에 의존한다. `/v1/messages` 경로는 `async_post_call_failure_hook`의 반환값을 버리고 **같은 예외
  객체의 `message`**로 응답을 만든다(1.108 `proxy/anthropic_endpoints/endpoints.py`). 그래서 예외를 제자리에서 고친다.
  반환하는 `HTTPException`은 chat completions 경로용이다. **운영 LiteLLM 버전에서 확인한 뒤 걸고, 버전을 올릴 때 다시
  확인한다** — 확인법: 한도를 넘는 요청을 `/v1/messages`로 보내 응답 본문에 `prompt is too long`이 있는지 본다.
  문구 판정(`rewrite`)은 `tests/test_ptl_hook.py`가 고정한다.
⚠ 판정 문구(`prompt is too long`)는 CLI 내부 계약이다. CLI를 올리면 `tools/harness/context_overflow.py`의 J2를 다시 돌린다.
"""
from __future__ import annotations

import re

try:
    from litellm.integrations.custom_logger import CustomLogger
except ImportError:  # LiteLLM 없이도 `rewrite`를 import할 수 있어야 한다(리포 테스트)
    CustomLogger = object  # type: ignore[assignment,misc]

_LIMIT = re.compile(r"maximum context length is (\d+)", re.IGNORECASE)
_INPUT = (
    re.compile(r"contains (?:at least )?(\d+) input tokens", re.IGNORECASE),
    re.compile(r"(\d+) in the messages", re.IGNORECASE),
    re.compile(r"requested (\d+) tokens", re.IGNORECASE),
    re.compile(r"request has (\d+) input tokens", re.IGNORECASE),
)
_ALREADY = ("prompt is too long", "input is too long for requested model")
_KEEP = 300


def rewrite(text: str) -> str | None:
    """백엔드 오류 문구 → CLI가 초과로 알아보는 문구. 컨텍스트 초과가 아니거나 이미 그 문구면 None.

    입력 토큰 수를 읽지 못하면 한도보다 1 큰 값을 적는다 — CLI는 두 수의 차이로 덜어낼 양을 정하므로, 수가 빠지면
    형식이 깨지고 수를 지어내 크게 적으면 필요 이상으로 덜어낸다.
    """
    if not isinstance(text, str) or not text:
        return None
    lowered = text.lower()
    if any(mark in lowered for mark in _ALREADY):
        return None
    limit = _LIMIT.search(text)
    if not limit:
        return None
    maximum = int(limit.group(1))
    tokens = 0
    for pattern in _INPUT:
        found = pattern.search(text)
        if found:
            tokens = int(found.group(1))
            break
    if tokens <= maximum:
        tokens = maximum + 1
    return f"prompt is too long: {tokens} tokens > {maximum} maximum ({text[:_KEEP]})"


class PromptTooLong(CustomLogger):
    """실패한 호출의 예외 문구를 `rewrite`로 바꾼다. 초과가 아니면 아무것도 하지 않는다."""

    async def async_post_call_failure_hook(self, request_data, original_exception, user_api_key_dict,
                                           traceback_str=None):
        new = rewrite(str(getattr(original_exception, "message", "") or original_exception))
        if new is None:
            return None
        try:
            original_exception.message = new
            original_exception.args = (new,)
        except Exception:  # noqa: BLE001 — 고치지 못한 예외는 원문 그대로 나간다(종전 동작)
            return None
        from fastapi import HTTPException
        return HTTPException(status_code=400, detail=new)


proxy_handler_instance = PromptTooLong()
