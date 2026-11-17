"""프로바이더 구현 — vLLM · OpenAI (ADR-0003).

두 프로바이더의 와이어 포맷은 같다(OpenAI 호환). 차이는 `capabilities`(키 필요 여부)와
`.env` 기본값뿐이므로 공통 구현 하나를 두고 서브클래스는 그 둘만 선언한다. 다음 OpenAI 호환
백엔드(TGI·SGLang 등)를 붙일 때도 상속 한 줄이면 된다.

⚠ 여기의 조회·테스트는 **프로바이더 엔드포인트를 직접** 찌른다. 실행 트래픽은 LiteLLM 한 곳으로
  나가므로 **두 경로는 겹치지 않는다** — 즉 연결 테스트는 LiteLLM 오설정을 잡지 못하고, 잡게
  만들려고 범위를 넓히지도 않는다(결정 — 2026-08-03). LiteLLM 쪽 검증은 리포 루트
  `litellm.config.sample.yaml`의 curl 절차로 분리해서 한다.

**컨텍스트 창 대조**(ADR-0009 · `docs/design/context-window.html` D7). vLLM은 `/v1/models` 항목에 실제 서빙 길이
`max_model_len`을 싣는다. `list_models`는 그 값을 프로바이더의 창 노브(`env_max_context_tokens`)와 대조해, 노브가 더 크면
WARNING을 남긴다 — 그 상태에서는 CLI가 압축하기 전에 업스트림이 400을 낸다. 값은 바꾸지 않는다(사람이 적은 값이 이긴다).
반환 계약도 그대로다. ⚠ 검증(§11): 필드 이름 `max_model_len`은 vLLM의 것이다. 다른 OpenAI 호환 백엔드는 싣지 않을 수
있고, 그때는 대조 없이 지나간다. 조회가 LiteLLM을 거치는 경로(`llm/__init__.py` `fetch_models`의 1차)에는 이 필드가 없다 —
대조는 연결 테스트와 직접 조회 폴백에서만 일어난다.
"""

from __future__ import annotations

import logging
from typing import ClassVar

from .base import Capabilities, LLMProvider, ResolvedTarget

logger = logging.getLogger(__name__)


def served_context_tokens(items: list) -> int:
    """`/v1/models`의 `data` 항목들에서 가장 작은 `max_model_len`. 없으면 0.

    한 프로바이더 안의 모델끼리 길이가 다르면 창 노브는 가장 작은 값에 맞춰야 한다(노브는 프로바이더 단위다).
    """
    lengths = [m.get("max_model_len") for m in items if isinstance(m, dict)]
    lengths = [n for n in lengths if isinstance(n, int) and not isinstance(n, bool) and n > 0]
    return min(lengths) if lengths else 0


class OpenAICompatProvider(LLMProvider):
    """OpenAI 호환 백엔드 공통 구현."""

    capabilities: ClassVar[Capabilities] = Capabilities()

    async def list_models(self, target: ResolvedTarget) -> tuple[list[str], str]:
        if not target.base_url:
            return [], "Base URL이 비어 있습니다 (서버 .env를 확인하세요)"
        data, error = await self._get_json(f"{target.base_url}/models", target)
        if error:
            return [], error
        items = (data or {}).get("data")
        if not isinstance(items, list):
            return [], "응답에 data 배열이 없습니다"
        served, knob = served_context_tokens(items), self.env_max_context_tokens()
        if served and knob > served:
            logger.warning("%s 컨텍스트 창 노브(%d)가 실제 서빙 길이(max_model_len %d)보다 크다 — CLI가 압축하기 전에 "
                           "업스트림이 400을 낸다. .env의 노브를 서빙 길이 이하로 낮출 것", self.id, knob, served)
        return [m.get("id", "") for m in items
                if isinstance(m, dict) and m.get("id")], ""

    async def test_connection(self, target: ResolvedTarget) -> tuple[bool, str]:
        """연결 테스트. **실행과 동일한 `ResolvedTarget`을 받는다** — 테스트는 통과하는데
        실행은 다른 엔드포인트로 나가는 오탐이 구조적으로 생길 수 없다.
        """
        if self.capabilities.needs_api_key and not target.api_key:
            return False, f"{self.label} API Key가 없습니다 (설정 패널 또는 서버 .env에 입력)"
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
    """외부 vLLM. 인증 없이(또는 공통 키 1개로) 열려 있다.

    ⚠ 사용자별 예산이 없는 프로바이더다. 그래서 BYOK(Bring Your Own Key — 사용자 키를
      업스트림으로 전달) 대상이 아니며,
      `needs_api_key=False`가 **실행 시 키 미주입**의 근거가 된다(Phase 2 / ADR-0002).
    """

    id = "vLLM"
    label = "vLLM"
    # 사내망 주소는 클라에 알리지 않는다 — 사용자가 바꿀 수도 없는 값이고, 다중 사용자
    # 서버에서 굳이 내보낼 이유가 없다. `ui_meta()`가 default_url을 비워서 내려보낸다.
    capabilities = Capabilities(needs_api_key=False, exposes_endpoint=False)

    def env_base_url(self) -> str:
        from .. import config
        return config.VLLM_BASE_URL

    def env_models(self) -> list[str]:
        from .. import config
        return config.VLLM_MODELS

    def env_max_context_tokens(self) -> int:
        from .. import config
        return config.VLLM_MAX_CONTEXT_TOKENS


class OpenAIProvider(OpenAICompatProvider):
    """OpenAI 및 OpenAI 호환 상용 엔드포인트. API Key 필수."""

    id = "OpenAI"
    label = "HCP"
    # 공개 엔드포인트(또는 사용자가 이미 아는 상용 주소)라 숨길 이유가 없다 — 자기 키가
    # 어디로 나가는지는 오히려 보여야 한다.
    capabilities = Capabilities(needs_api_key=True, exposes_endpoint=True)

    def env_base_url(self) -> str:
        from .. import config
        return config.OPENAI_BASE_URL

    def env_models(self) -> list[str]:
        """드롭다운 선택지 — `OPENAI_MODELS`만이 출처다."""
        from .. import config
        return config.OPENAI_MODELS

    def env_model(self) -> str:
        """기본 모델 = 목록의 첫 항목, 목록이 없으면 구형 단일 노브 `OPENAI_MODEL`.

        ⚠ 단일 노브를 **1개짜리 목록으로 승격하지 않는다.** 승격하면 `OPENAI_MODEL`만
          설정한 기존 배포에서 모델 칸이 선택지 하나뿐인 드롭다운으로 바뀌어, 다른
          모델을 적어 넣던 경로가 사라진다 — 목록을 켜는 것은 운영자의 명시적 선언
          (`OPENAI_MODELS`)이어야 한다.
        """
        from .. import config
        return super().env_model() or config.OPENAI_MODEL

    def env_api_key(self) -> str:
        from .. import config
        return config.OPENAI_API_KEY

    def env_max_context_tokens(self) -> int:
        from .. import config
        return config.OPENAI_MAX_CONTEXT_TOKENS
