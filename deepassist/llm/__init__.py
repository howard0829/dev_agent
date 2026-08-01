"""LLM 프로바이더 패키지.

전신은 단일 모듈 `deepassist/llm.py`였다. 프로바이더 지식이 `if/elif`로 하드코딩돼 있어
프로바이더 추가 비용이 컸으므로 패키지로 승격하고 registry 기반으로 재구성했다(ADR-0003).

**기존 호출부(`ws/handler.py`)는 그대로 동작한다** — 아래 두 함수의 시그니처를 보존한다.
새 코드는 `registry.resolve()`를 직접 쓸 것.
"""

from __future__ import annotations

from .base import Capabilities, LLMProvider, ResolvedTarget, normalize_base_url
from .providers import OpenAICompatProvider, OpenAIProvider, VllmProvider
from . import registry

__all__ = [
    "Capabilities", "LLMProvider", "ResolvedTarget", "normalize_base_url",
    "OpenAICompatProvider", "OpenAIProvider", "VllmProvider",
    "registry", "fetch_vllm_models", "test_llm_connection",
]


async def fetch_vllm_models(vllm_url: str = "") -> tuple[list[str], str]:
    """vLLM 서빙 모델 조회 → (모델 id 목록, 에러문자열).

    Args:
        vllm_url: base URL. 비우면 서버 `.env`(VLLM_BASE_URL)로 폴백.
    """
    provider = registry.get("vLLM")
    if provider is None:                       # 등록이 사라지면 조용히 빈 목록 대신 알린다
        return [], "vLLM 프로바이더가 등록되어 있지 않습니다"
    return await provider.list_models(provider.resolve({"vllm_url": vllm_url}))


async def test_llm_connection(
    provider: str,
    vllm_url: str = "",
    openai_base_url: str = "",
    api_key: str = "",
    model: str = "",
) -> tuple[bool, str]:
    """설정 패널 연결 테스트 — 서버 망에서 프로바이더 엔드포인트 검증.

    ⚠ 실행 경로와 **같은 `registry.resolve()`** 를 지난다. 클라가 빈값을 보내면 서버 `.env`로
    폴백하는 규칙도 공유하므로, 여기서 통과한 설정은 실행에서도 같은 곳을 가리킨다.
    """
    impl = registry.get(provider)
    if impl is None:
        return False, f"지원하지 않는 provider: {provider}"
    target = impl.resolve({
        "vllm_url": vllm_url,
        "openai_base_url": openai_base_url,
        "api_key": api_key,
        "model": model,
    })
    return await impl.test_connection(target)
