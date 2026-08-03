"""LLM 프로바이더 패키지.

전신은 단일 모듈 `deepassist/llm.py`였다. 프로바이더 지식이 `if/elif`로 하드코딩돼 있어
프로바이더 추가 비용이 컸으므로 패키지로 승격하고 registry 기반으로 재구성했다(ADR-0003).

**기존 호출부(`ws/handler.py`)는 그대로 동작한다** — 아래 두 함수의 시그니처를 보존한다.
새 코드는 `registry.resolve()`를 직접 쓸 것.
"""

from __future__ import annotations

import dataclasses

from .. import config
from .base import Capabilities, LLMProvider, ResolvedTarget
from .providers import OpenAIProvider, VllmProvider
from . import registry

__all__ = [
    "Capabilities", "LLMProvider", "ResolvedTarget",
    "OpenAIProvider", "VllmProvider", "registry",
    "fetch_models", "fetch_vllm_models",
    "test_llm_connection", "test_llm_generation",
]


async def fetch_models(provider_id: str = "") -> tuple[list[str], str]:
    """설정 패널 모델 목록 → (목록, 에러문자열) (ADR-0004).

    **출처는 LiteLLM이다** — 실행이 실제로 요청하는 이름(`model_name`)을 그대로 보여줘야
    사용자가 고른 값이 그대로 동작한다. 접두사(`vllm/`·`openai/`)로 프로바이더 그룹을 나누고,
    접두사가 없는 이름은 모든 그룹에 남긴다.

    조회가 실패하면 **빈 목록 + 원인 문자열**을 돌려준다. 프로바이더 엔드포인트 직접 조회
    폴백은 폐기됐다 — 그 목록은 LiteLLM `model_name`과 다를 수 있어, 고르면 실행에서 404가
    났다(ADR-0004 §3).
    """
    from .env import AgentEnvSpec
    from . import litellm_gateway

    spec = AgentEnvSpec.from_config()
    models, error = await litellm_gateway.list_models(spec)
    if not models:
        # ⚠ 폴백이 없다. 예전에는 프로바이더 엔드포인트를 직접 조회했지만, 그 목록은
        #   LiteLLM `model_name`과 다를 수 있어 고르면 실행에서 404가 났다. 조용히 틀린
        #   목록을 주느니 **빈 목록 + 원인**을 준다(ADR-0004 §3).
        return [], error or "LiteLLM에 등록된 모델이 없습니다 (config.yaml의 model_list 확인)"
    provider = registry.get(provider_id)
    if provider is None:
        return models, ""
    grouped = litellm_gateway.group_by_provider(
        models, [p.id for p in registry.all_providers()])
    return grouped.get(provider.id, models), ""


async def fetch_vllm_models(vllm_url: str = "") -> tuple[list[str], str]:
    """구버전 vsix 호환용 별칭 — vLLM 그룹의 모델 목록.

    ⚠ `vllm_url`은 **무시된다.** 조회 출처는 LiteLLM 하나뿐이고 백엔드 주소는 LiteLLM
      `config.yaml`이 정한다(ADR-0004). 인자는 구버전 클라이언트가 계속 보내기 때문에만 남아 있다.
    """
    return await fetch_models("vLLM")


async def test_llm_connection(
    provider: str,
    vllm_url: str = "",
    openai_base_url: str = "",
    api_key: str = "",
    model: str = "",
    base_url: str = "",
) -> tuple[bool, str]:
    """연결 확인(**무료**) — LiteLLM에 그 모델이 등록되어 있는지 본다 (ADR-0004 §4).

    실행이 지나는 곳(LiteLLM)을 그대로 확인한다. 예전에는 프로바이더 엔드포인트를 직접
    찔렀는데, 그 주소는 실행에 쓰이지 않아 **테스트와 실행이 서로 다른 곳을 보는** 오탐이
    생겼다(실측 2026-08-03: vLLM은 멀쩡한데 401 실패).

    ⚠ 한계: 목록에 이름이 있다는 것은 `config.yaml`에 적혀 있다는 뜻일 뿐 **백엔드 생존을
      보장하지 않는다.** 그것까지 확인하려면 `test_llm_generation()`(과금)을 쓴다.

    ⚠ URL 인자 3종은 **무시된다** — 구버전 vsix 호환을 위해 시그니처만 남겼다.
    """
    impl = registry.get(provider)
    if impl is None:
        return False, f"지원하지 않는 provider: {provider}"
    target = impl.resolve({"api_key": api_key, "model": model})

    models, error = await fetch_models(impl.id)
    if error and not models:
        return False, f"LiteLLM 모델 목록을 가져오지 못했습니다: {error}"
    if not models:
        return False, (f"LiteLLM에 {impl.label} 모델이 없습니다 — "
                       f"config.yaml의 model_list를 확인하세요")
    if target.model and target.model not in models:
        return False, (f"'{target.model}'이 LiteLLM에 없습니다. "
                       f"사용 가능: {', '.join(models[:5])}")
    chosen = target.model or "(미선택)"
    return True, (f"{impl.label} 연결 OK — LiteLLM 등록 확인 (모델: {chosen}). "
                  f"백엔드 생존은 '생성 테스트'로 확인하세요")


async def test_llm_generation(
    provider: str,
    api_key: str = "",
    model: str = "",
) -> tuple[bool, str]:
    """생성 테스트(**과금**) — `max_tokens=1` 실제 호출로 실행 경로 전체를 검증한다.

    프록시 인증 → BYOK 헤더 전달 → 업스트림 인증 → 예산 → 백엔드 생존까지 한 번에 걸린다.
    OpenAI를 고르면 사용자 예산에서 차감되므로 UI가 별도 버튼으로 분리하고 그 사실을 알린다.
    """
    from .env import AgentEnvSpec, MissingCredential
    from . import litellm_gateway

    impl = registry.get(provider)
    if impl is None:
        return False, f"지원하지 않는 provider: {provider}"
    target = impl.resolve({"api_key": api_key, "model": model})
    if not target.model:
        target = dataclasses.replace(target, model=config.DEEPASSIST_MODEL)
    try:
        return await litellm_gateway.probe_generation(
            impl, target, AgentEnvSpec.from_config())
    except MissingCredential as e:
        return False, str(e)
