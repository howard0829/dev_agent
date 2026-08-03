"""프로바이더 구현 — vLLM · OpenAI (ADR-0003).

두 프로바이더의 와이어 포맷은 같다(OpenAI 호환). 차이는 `capabilities`(키 필요 여부·모델
라이브 조회 가능 여부)와 `.env` 기본값뿐이므로 공통 구현 하나를 두고 서브클래스는 그 둘만
선언한다. 다음 OpenAI 호환 백엔드(TGI·SGLang 등)를 붙일 때도 상속 한 줄이면 된다.

⚠ Phase 1 범위: 여기의 조회·테스트는 **프로바이더 엔드포인트를 직접** 찌른다(종전 `llm.py`와
  동일한 동작). 실행 트래픽은 여전히 LiteLLM 한 곳으로 나간다. 조회 출처를 LiteLLM으로 옮기고
  연결 테스트를 1토큰 생성으로 바꾸는 것은 Phase 2(ADR-0004)다.
"""

from __future__ import annotations

from typing import ClassVar

from .base import Capabilities, LLMProvider, ResolvedTarget


class OpenAICompatProvider(LLMProvider):
    """OpenAI 호환 백엔드 공통 구현."""

    capabilities: ClassVar[Capabilities] = Capabilities()

    async def list_models(self, target: ResolvedTarget) -> tuple[list[str], str]:
        if not target.base_url:
            return [], "Base URL이 비어 있습니다 (.env 또는 설정 패널에 입력)"
        data, error = await self._get_json(f"{target.base_url}/models", target)
        if error:
            return [], error
        items = (data or {}).get("data")
        if not isinstance(items, list):
            return [], "응답에 data 배열이 없습니다"
        return [m.get("id", "") for m in items
                if isinstance(m, dict) and m.get("id")], ""

    async def test_connection(self, target: ResolvedTarget) -> tuple[bool, str]:
        """연결 테스트. **실행과 동일한 `ResolvedTarget`을 받는다** — 테스트는 통과하는데
        실행은 다른 엔드포인트로 나가는 오탐이 구조적으로 생길 수 없다.
        """
        if self.capabilities.needs_api_key and not target.api_key:
            return False, f"{self.label} API Key가 없습니다 (.env 또는 설정 패널에 입력)"
        models, error = await self.list_models(target)
        if error:
            return False, f"{self.label} 연결 실패: {error}"
        if not models:
            return False, f"{self.label} 응답에 모델이 없습니다 (/models 비어 있음)"
        if target.model and target.model not in models:
            return False, (f"모델 '{target.model}' 미서빙. "
                           f"사용 가능: {', '.join(models[:5])}")
        return True, f"{self.label} 연결 OK — 모델: {', '.join(models[:5])}"


class VllmProvider(OpenAICompatProvider):
    """외부 vLLM. 인증 없이(또는 공통 키 1개로) 열려 있고 서빙 모델을 라이브 조회한다.

    ⚠ 사용자별 예산이 없는 프로바이더다. 그래서 BYOK(Bring Your Own Key — 사용자 키를
      업스트림으로 전달) 대상이 아니며,
      `needs_api_key=False`가 **실행 시 키 미주입**의 근거가 된다(Phase 2 / ADR-0002).
    """

    id = "vLLM"
    label = "vLLM"
    capabilities = Capabilities(needs_api_key=False, supports_model_listing=True,
                                editable_base_url=True)
    # ⚠ 현재 확장은 `vllm_url` 키로 보낸다(Phase 3에서 `base_url`로 통일 예정).
    client_url_keys = ("vllm_url", "base_url")

    def env_base_url(self) -> str:
        from .. import config
        return config.VLLM_BASE_URL

    def env_model(self) -> str:
        # vLLM은 보통 모델 1개만 서빙하므로 `.env`에 이름을 박지 않고 라이브 조회로 고른다.
        return ""


class OpenAIProvider(OpenAICompatProvider):
    """OpenAI 및 OpenAI 호환 상용 엔드포인트. API Key 필수, 모델명은 직접 입력."""

    id = "OpenAI"
    label = "OpenAI"
    capabilities = Capabilities(needs_api_key=True, supports_model_listing=False,
                                editable_base_url=True)
    client_url_keys = ("openai_base_url", "base_url")

    def env_base_url(self) -> str:
        from .. import config
        return config.OPENAI_BASE_URL

    def env_model(self) -> str:
        from .. import config
        return config.OPENAI_MODEL

    def env_api_key(self) -> str:
        from .. import config
        return config.OPENAI_API_KEY
