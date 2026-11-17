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


def model_fallback_warnings() -> list[str]:
    """기동 점검 — 서버측 모델 폴백이 비어 있는 사실을 문장으로 돌려준다(없으면 빈 목록).

    실행 모델이 비면 `ANTHROPIC_MODEL=""`로 나가 CLI가 자기 기본 Anthropic 모델명(`claude-…`)을 요청하고,
    LiteLLM에서 404가 난다. 실패한 턴의 경고(`orchestrator._resolve_target`)만으로는 사용자가 오류를 겪은 뒤에야
    드러나므로(2026-10-26) 기동 때 먼저 알린다. 값을 채워 넣지 않는다 — 하드코딩 기본값을 두지 않는 규칙 그대로.
    보조(small/fast) 모델은 프로바이더 폴백을 타지 않고 `config.SMALL_MODEL` 하나만 본다.
    """
    from .. import config
    out: list[str] = []
    if not config.DEEPASSIST_MODEL:
        bare = [p.id for p in PROVIDERS if not p.env_model()]
        if bare:
            out.append(f"DEEPASSIST_MODEL이 비었다 — 프로바이더 {', '.join(bare)}에 서버 폴백 모델이 없어, 사용자가 "
                       f"설정 패널에서 모델을 고르지 않으면 CLI가 기본 Anthropic 모델명(claude-…)을 요청해 LiteLLM에서 "
                       f"404가 난다. .env에 LiteLLM model_name을 적을 것")
    if not config.SMALL_MODEL:
        out.append("DEEPASSIST_SMALL_MODEL·DEEPASSIST_MODEL이 모두 비었다 — CLI 보조 호출(small/fast)이 기본 "
                   "Anthropic 모델명으로 나가 실패한다")
    return out


def max_context_tokens() -> dict[str, int]:
    """프로바이더 id → 컨텍스트 창 노브 값(0 = 주입 안 함). `AgentEnvSpec.from_config`와 `/api/health`가 읽는다."""
    return {p.id: p.env_max_context_tokens() for p in PROVIDERS}


def ui_meta() -> list[dict]:
    """설정 패널(webview)에 내려보낼 프로바이더 메타."""
    return [p.ui_meta() for p in PROVIDERS]
