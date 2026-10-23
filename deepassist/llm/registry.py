"""LLM 프로바이더 레지스트리 — 단일 출처(SSOT) (ADR-0003).

프로바이더 목록·UI 메타·세션 설정 해석이 모두 여기서 파생한다. `config.llm_providers()`도
이 모듈을 호출하므로 **프로바이더 추가는 아래 PROVIDERS에 한 줄**이면 된다
(`tools/registry.py`가 도구에 대해 하는 일과 같은 패턴).

인스턴스를 모듈 수준에 두는 것이 안전한 이유: 프로바이더는 **무상태**다. `.env` 값은 호출
시점에 `config`에서 읽고, 세션별 값은 `resolve(cfg)` 인자로만 들어온다(리포 불변식
"모듈 수준 가변 상태 금지"에 저촉되지 않는다).

⚠ Ollama는 LLM 프로바이더로 폐기됐다 — 여기 등록하지 말 것. RAG 임베딩 백엔드로 쓰이던
  Ollama도 폐기됐다(`rag/`는 이제 OpenAI 호환 `EMBEDDING_URL`을 쓴다).

⚠ `resolve()`가 돌려주는 API Key는 **LLM 실행(BYOK 업스트림 전달)에만** 쓰인다. 문서 RAG는
  이 함수를 쓰지 않는다 — `tools/knowledge.py` `_rag_api_key`가 `provider_config["api_key"]`(패널
  입력값)를 직접 보고 비면 게이트웨이 키로 간다(ADR-0016). `resolve()`를 거치면 `.env`의 **벤더 키**
  (`OPENAI_API_KEY`) 폴백까지 rag로 흘러 운영자 벤더 키가 사내 게이트웨이로 나간다 — 되살리지 말 것.
"""

from __future__ import annotations

from .base import LLMProvider, ResolvedTarget
from .providers import OpenAIProvider, VllmProvider

# ── 등록 (표시 순서 = 설정 패널 표시 순서) ──
PROVIDERS: tuple[LLMProvider, ...] = (
    VllmProvider(),
    OpenAIProvider(),
)

_BY_ID: dict[str, LLMProvider] = {p.id.lower(): p for p in PROVIDERS}


def all_providers() -> tuple[LLMProvider, ...]:
    return PROVIDERS


def get(provider_id: str) -> LLMProvider | None:
    """id로 조회(대소문자 무시). 없으면 None."""
    return _BY_ID.get((provider_id or "").strip().lower())


def default_provider() -> LLMProvider:
    """`.env` DEEPASSIST_DEFAULT_PROVIDER. 값이 잘못됐으면 첫 프로바이더."""
    from .. import config
    return get(config.DEFAULT_PROVIDER) or PROVIDERS[0]


def for_config(cfg: dict | None) -> LLMProvider:
    """세션 provider_config → 프로바이더. 미지정·미등록이면 `.env` 기본값.

    폐기된 프로바이더(Ollama)가 클라 settings.json에 남아 있어도 여기서 기본값으로 흡수된다.
    """
    return get(((cfg or {}).get("provider") or "").strip()) or default_provider()


def resolve(cfg: dict | None) -> tuple[LLMProvider, ResolvedTarget]:
    """세션 provider_config → (프로바이더, 실제 접속 정보).

    실행·연결 테스트·모델 조회가 **모두 이 함수 하나를 지난다.**
    """
    provider = for_config(cfg)
    return provider, provider.resolve(cfg)


def ui_meta() -> list[dict]:
    """설정 패널(webview)에 내려보낼 프로바이더 메타."""
    return [p.ui_meta() for p in PROVIDERS]
