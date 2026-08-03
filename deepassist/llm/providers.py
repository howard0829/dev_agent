"""프로바이더 구현 — vLLM · OpenAI (ADR-0003 · ADR-0004).

**프로바이더는 이제 "LiteLLM 모델 그룹의 이름표"다.** 예전에는 각자 엔드포인트를 들고
직접 조회·연결 테스트를 했지만(`VLLM_BASE_URL`·`OPENAI_BASE_URL`), 그 주소들은 **실행에
전혀 쓰이지 않으면서** 연결 테스트만 다른 곳을 찔러 오탐을 만들었다 — 실측 2026-08-03:
vLLM은 키 없이 멀쩡히 떠 있는데 연결 테스트가 401로 실패했다(OpenAI용 주소가 따라간 것).

지금은 모든 트래픽(실행·모델 조회·연결 테스트)이 LiteLLM 한 곳으로 나가고, 백엔드 주소는
LiteLLM `config.yaml`의 `api_base`가 정한다. 그래서 여기 남는 것은 **UI 렌더링 규칙
(capabilities)과 `.env` 기본값**뿐이다.

새 프로바이더를 붙이려면 여전히 클래스 1개 + `registry.py` 1줄이면 된다.
"""

from __future__ import annotations

from typing import ClassVar

from .base import Capabilities, LLMProvider


class VllmProvider(LLMProvider):
    """사내 vLLM으로 라우팅되는 LiteLLM 모델 그룹.

    ⚠ 사용자별 예산이 없는 프로바이더다. 그래서 BYOK(Bring Your Own Key — 사용자 키를
      업스트림으로 전달) 대상이 아니며, `needs_api_key=False`가 **실행 시 키 미주입**의
      근거가 된다(ADR-0002). vLLM에 키를 실으면 사내 엔드포인트로 외부 벤더 자격증명이
      새므로, 이 플래그를 UI 표시용으로만 여기지 말 것.
    """

    id = "vLLM"
    label = "vLLM"
    # ⚠ supports_model_listing=False — 설정 패널은 **드롭다운이 아니라 텍스트 입력**이다.
    #   목록을 띄우면 LiteLLM `/v1/models` 전체가 오는데, 접두사 없는 이름은 어느 그룹에도
    #   속하지 않아 **vLLM 칸에 OpenAI 모델까지 함께 뜬다**(실측 2026-08-03). 프로바이더마다
    #   쓰는 모델이 정해져 있는 운영에서는 `.env` 기본값을 보여주고 고치게 하는 편이 맞다.
    #   (목록 조회 자체는 연결 확인이 서버측에서 계속 쓴다 — 이름이 LiteLLM에 있는지 검증.)
    capabilities: ClassVar[Capabilities] = Capabilities(
        needs_api_key=False, supports_model_listing=False)

    def env_model(self) -> str:
        from .. import config
        return config.VLLM_MODEL


class OpenAIProvider(LLMProvider):
    """OpenAI로 라우팅되는 LiteLLM 모델 그룹. 사용자별 키(BYOK) 대상이다."""

    id = "OpenAI"
    label = "OpenAI"
    capabilities: ClassVar[Capabilities] = Capabilities(
        needs_api_key=True, supports_model_listing=False)

    def env_model(self) -> str:
        from .. import config
        return config.OPENAI_MODEL

    def env_api_key(self) -> str:
        from .. import config
        return config.OPENAI_API_KEY
