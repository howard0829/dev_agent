"""LLM 프로바이더 패키지.

전신은 단일 모듈 `deepassist/llm.py`였다. 프로바이더 지식이 `if/elif`로 하드코딩돼 있어
프로바이더 추가 비용이 컸으므로 패키지로 승격하고 registry 기반으로 재구성했다(ADR-0003).

**기존 호출부(`ws/handler.py`)는 그대로 동작한다** — 아래 두 함수의 시그니처를 보존한다.
새 코드는 `registry.resolve()`를 직접 쓸 것.
"""

from __future__ import annotations

from .base import Capabilities, LLMProvider, ResolvedTarget
from .providers import OpenAIProvider, VllmProvider
from . import registry

__all__ = [
    "Capabilities", "LLMProvider", "ResolvedTarget",
    "OpenAIProvider", "VllmProvider", "registry",
    "fetch_models", "fetch_vllm_models", "test_llm_connection",
    "check_model_ownership",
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
    """연결 테스트 — **실행과 똑같은 경로로 1토큰을 실제 생성**한다 (ADR-0004 §4).

    3단으로 확인한다. 앞 두 단계는 네트워크 없이/싸게 원인을 좁히기 위한 것이고, 실제
    검증은 마지막 생성이다:

    1. **모델↔프로바이더 소속** — `vLLM`을 골랐는데 `openai/…` 모델이면 거부. 접두사가
       없으면 판단하지 않는다(ADR-0004 §1 명명 규칙).
    2. **LiteLLM 등록 여부** — 없는 이름이면 생성 요청 전에 사람이 읽을 수 있는 메시지로 끊는다.
    3. **1토큰 생성** — 프록시 인증 → BYOK 전달 → 업스트림 인증 → 예산 → 백엔드 생존.

    ⚠ 2단계까지만 하던 시절에는 **잘못된 API Key가 그대로 통과**했다(실측 2026-08-03).
      사용자 키는 목록 조회 경로에 등장하지 않기 때문이다 — 키를 검증하는 유일한 방법은
      업스트림에 실제 요청을 보내는 것이다. 이 함수를 다시 조회만으로 되돌리지 말 것.

    ⚠ URL 인자 3종은 **무시된다** — 구버전 vsix 호환을 위해 시그니처만 남겼다.
    """
    from .env import AgentEnvSpec, MissingCredential
    from . import litellm_gateway

    impl = registry.get(provider)
    if impl is None:
        return False, f"지원하지 않는 provider: {provider}"
    target = impl.resolve({"api_key": api_key, "model": model})

    ok, message = check_model_ownership(impl.id, target.model)
    if not ok:
        return False, message

    models, error = await fetch_models(impl.id)
    if not models:
        return False, f"LiteLLM 모델 목록을 가져오지 못했습니다: {error}"
    if target.model and target.model not in models:
        return False, (f"'{target.model}'이 LiteLLM에 없습니다. "
                       f"사용 가능: {', '.join(models[:5])}")

    try:
        return await litellm_gateway.probe_generation(
            impl, target, AgentEnvSpec.from_config())
    except MissingCredential as e:
        return False, str(e)


def check_model_ownership(provider_id: str, model: str) -> tuple[bool, str]:
    """선택한 모델이 그 프로바이더의 것인가 → (ok, 사용자에게 보일 메시지).

    ⚠ 연결 테스트와 **실행이 같은 함수를 쓴다**. 한쪽에만 두면 "테스트는 막는데 실행은
      통과"(또는 그 반대)가 되어, 프로바이더를 잘못 골라도 조용히 다른 백엔드로 나간다
      — 실제로 그렇게 vLLM 선택에서 OpenAI 모델이 돌았다(실측 2026-08-03).
    """
    from . import litellm_gateway

    ids = [p.id for p in registry.all_providers()]
    if litellm_gateway.belongs_to_provider(model, provider_id, ids):
        return True, ""
    owner = (model or "").partition("/")[0]
    return False, (f"'{model}'은(는) {owner} 모델입니다 — 지금 선택된 프로바이더는 "
                   f"{provider_id}입니다. 프로바이더를 바꾸거나 {provider_id} 모델을 지정하세요.")
