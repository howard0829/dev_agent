"""LLM 프로바이더 추상화 테스트 (ADR-0003 / Phase 1).

이 저장소 최초의 테스트다. **네트워크도 SDK도 필요 없다** — HTTP는 `Fetcher` 스텁으로
주입하고, 프로바이더는 순수 계약이라 단독으로 다룰 수 있다.

⚠ `orchestrator._build_options()`는 여기서 호출할 수 없다 — 개발 환경의 claude-agent-sdk가
  0.1.50이라 `skills` 옵션이 없어 `ClaudeAgentOptions(**opts)`가 TypeError를 낸다(리포 하한
  0.1.60). 그래서 Phase 2에서는 env 조립을 SDK를 모르는 순수 함수로 분리해 테스트한다.

실행:  pytest tests/ -q          (리포 루트에서 — rag/deepassist 절대 import 해석)
"""

from __future__ import annotations

import asyncio
import json

import pytest

from deepassist import config
from deepassist.llm import registry
from deepassist.llm.base import Capabilities, normalize_base_url
from deepassist.llm.providers import OpenAIProvider, VllmProvider


# ── 헬퍼 ──────────────────────────────────────────────────────────

def run(coro):
    """pytest-asyncio 없이 코루틴 실행(추가 의존성 회피)."""
    return asyncio.run(coro)


def stub_fetch(status: int = 200, payload: dict | None = None,
               error: str = "", record: list | None = None):
    """`Fetcher` 스텁 — 네트워크 없이 응답을 고정한다.

    record를 주면 (url, headers)를 순서대로 적재해 호출 형태까지 검증할 수 있다.
    """
    body = json.dumps(payload or {}).encode("utf-8")

    async def _fetch(url, headers, timeout):
        if record is not None:
            record.append((url, dict(headers)))
        return status, body, error

    return _fetch


def models_payload(*ids: str) -> dict:
    return {"data": [{"id": i} for i in ids]}


@pytest.fixture
def env(monkeypatch):
    """`config` 모듈 속성을 직접 통제한다(프로바이더는 호출 시점에 config를 읽는다).

    ⚠ 이 fixture는 **config의 `.env` 해석 로직을 타지 않는다.** `os.getenv(...) or "기본값"`
      같은 하드코딩 폴백이 되살아나도 여기서는 잡히지 않는다(음성 대조로 확인된 맹점).
      해석 로직 자체는 아래 `reload_config`로 검증한다.
    """
    def _set(**kwargs):
        values = {"OPENAI_MODELS": [], "VLLM_MODELS": []}
        values.update(kwargs)
        for key, value in values.items():
            monkeypatch.setattr(config, key, value, raising=False)
    return _set


_ENV_KEYS = ("OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_MODELS", "OPENAI_API_KEY",
             "VLLM_BASE_URL", "VLLM_MODELS",
             "DEEPASSIST_MODEL", "DEEPASSIST_DEFAULT_PROVIDER")


@pytest.fixture
def reload_config(monkeypatch):
    """실제 환경변수 → `config` 재로딩. `.env` 해석 로직을 그대로 태운다.

    `load_dotenv`를 무력화해 개발자 머신의 `.env` 유무와 무관하게 결정적으로 만든다.
    """
    import importlib
    import dotenv

    def _reload(**env_vars):
        monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
        for key in _ENV_KEYS:
            monkeypatch.delenv(key, raising=False)
        for key, value in env_vars.items():
            monkeypatch.setenv(key, value)
        return importlib.reload(config)

    yield _reload
    monkeypatch.undo()
    importlib.reload(config)


# ── base: URL 정규화 ──────────────────────────────────────────────

@pytest.mark.parametrize("raw,expected", [
    ("http://host:8080", "http://host:8080/v1"),      # vLLM 관례 — /v1 없음
    ("http://host:8080/", "http://host:8080/v1"),
    ("https://api.openai.com/v1", "https://api.openai.com/v1"),   # OpenAI 관례 — 이미 포함
    ("https://api.openai.com/v1/", "https://api.openai.com/v1"),
    ("", ""),                                          # 미설정은 빈칸 유지 (요구 2)
    ("   ", ""),
])
def test_normalize_base_url(raw, expected):
    assert normalize_base_url(raw) == expected


# ── resolve: 모델·키는 클라 입력 > .env, 엔드포인트는 언제나 .env ───

def test_resolve_prefers_client_over_env_for_model_and_key(env):
    env(OPENAI_BASE_URL="https://env.example/v1", OPENAI_MODEL="env-model",
        OPENAI_API_KEY="env-key")
    target = OpenAIProvider().resolve({"model": "client-model", "api_key": "client-key"})
    assert (target.model, target.api_key) == ("client-model", "client-key")
    assert target.base_url == "https://env.example/v1"


def test_resolve_falls_back_to_env_when_client_blank(env):
    env(OPENAI_BASE_URL="https://env.example/v1", OPENAI_MODEL="env-model",
        OPENAI_API_KEY="env-key")
    target = OpenAIProvider().resolve({"model": "", "api_key": ""})
    assert (target.base_url, target.model, target.api_key) == \
           ("https://env.example/v1", "env-model", "env-key")


def test_resolve_blank_when_env_also_blank(env):
    """`.env`도 비면 빈칸이 나와야 한다 — 하드코딩 기본값이 되살아나면 이 테스트가 잡는다."""
    env(OPENAI_BASE_URL="", OPENAI_MODEL="", OPENAI_API_KEY="")
    target = OpenAIProvider().resolve({})
    assert (target.base_url, target.model, target.api_key) == ("", "", "")


@pytest.mark.parametrize("key", ["base_url", "vllm_url", "openai_base_url"])
def test_resolve_ignores_client_supplied_base_url(env, key):
    """엔드포인트의 출처는 서버 `.env` 하나다 (ADR-0005).

    ⚠ 이 테스트가 존재하는 이유: 구버전 vsix는 아직 URL을 실어 보낸다. 그 값이 다시
      먹히기 시작하면 settings.json에 남은 stale 주소가 서버 `.env`를 이기던 회귀가
      그대로 되살아난다(과거 실측 사고 — "테스트는 통과하는데 실행은 다른 데로 나간다").
    """
    env(VLLM_BASE_URL="http://env-vllm:8080")
    assert VllmProvider().resolve({key: "http://client:9000"}).base_url \
        == "http://env-vllm:8080/v1"


def test_redacted_never_exposes_key():
    target = OpenAIProvider().resolve({"api_key": "sk-secret-tail1234"})
    dumped = json.dumps(target.redacted())
    assert "sk-secret-tail1234" not in dumped
    assert target.redacted()["api_key"] == "***1234"


# ── capabilities: UI 렌더링과 키 주입의 단일 근거 ─────────────────

def test_capabilities_are_provider_specific():
    assert VllmProvider().capabilities.needs_api_key is False
    assert OpenAIProvider().capabilities.needs_api_key is True
    assert VllmProvider().capabilities.exposes_endpoint is False
    assert OpenAIProvider().capabilities.exposes_endpoint is True


def test_capabilities_as_dict_shape():
    """플래그는 **프로바이더마다 실제로 다른 것**만 남긴다 (ADR-0005).

    `editable_base_url`·`supports_model_listing`은 두 프로바이더가 같은 값을 갖게 되어
    폐기했다 — 되살아나면 UI가 다시 분기 없는 분기를 갖게 되므로 여기서 잡는다.
    """
    assert set(Capabilities().as_dict()) == {"needs_api_key", "exposes_endpoint"}


# ── registry ─────────────────────────────────────────────────────

def test_registry_lookup_is_case_insensitive():
    assert registry.get("vllm") is registry.get("vLLM")
    assert registry.get("OPENAI").id == "OpenAI"


def test_ollama_is_not_registered():
    """Ollama는 LLM 프로바이더로 폐기됐다(ADR-0003). 되살아나면 여기서 잡는다."""
    assert registry.get("Ollama") is None
    assert "ollama" not in {p.id.lower() for p in registry.all_providers()}


def test_for_config_absorbs_unknown_provider(env):
    """클라 settings.json에 남은 폐기 프로바이더는 .env 기본값으로 흡수된다."""
    env(DEFAULT_PROVIDER="OpenAI")
    assert registry.for_config({"provider": "Ollama"}).id == "OpenAI"
    assert registry.for_config({}).id == "OpenAI"
    assert registry.for_config(None).id == "OpenAI"


def test_default_provider_falls_back_when_env_invalid(env):
    env(DEFAULT_PROVIDER="NoSuchProvider")
    assert registry.default_provider() is registry.all_providers()[0]


def test_resolve_returns_provider_and_target(env):
    env(DEFAULT_PROVIDER="OpenAI", OPENAI_BASE_URL="https://x/v1",
        VLLM_BASE_URL="http://v:8080")
    provider, target = registry.resolve({"provider": "vLLM"})
    assert provider.id == "vLLM"
    assert target.provider == "vLLM" and target.base_url == "http://v:8080/v1"


# ── ui_meta: .env → UI 초기값, 없으면 빈칸 (요구 2) ────────────────

def test_ui_meta_reflects_env(env):
    env(VLLM_BASE_URL="http://vllm:8080", OPENAI_BASE_URL="https://api.openai.com/v1",
        OPENAI_MODEL="gpt-4o-mini", OPENAI_API_KEY="sk-abc")
    meta = {m["id"]: m for m in registry.ui_meta()}
    assert meta["OpenAI"]["default_url"] == "https://api.openai.com/v1"
    assert meta["OpenAI"]["default_model"] == "gpt-4o-mini"
    assert meta["OpenAI"]["default_api_key"] == "sk-abc"
    assert meta["OpenAI"]["has_env_api_key"] is True


def test_ui_meta_withholds_endpoint_when_not_exposed(env):
    """`exposes_endpoint=False`면 주소를 **아예 내려보내지 않는다** (ADR-0005).

    ⚠ UI에서 숨기는 것으로는 부족하다 — session_init에 실려 가면 개발자 도구에서 그대로
      보인다. 사내망 vLLM 주소가 webview로 새지 않는다는 것을 여기서 고정한다.
      실행·연결 테스트는 서버 `.env`를 그대로 쓰므로 영향받지 않는다.
    """
    env(VLLM_BASE_URL="http://internal-vllm:8080")
    meta = {m["id"]: m for m in registry.ui_meta()}
    assert meta["vLLM"]["default_url"] == ""
    assert VllmProvider().resolve({}).base_url == "http://internal-vllm:8080/v1"


def test_ui_meta_model_falls_back_to_deepassist_model(env):
    """프로바이더 전용 모델 노브가 없으면 실행이 실제로 쓰는 최종 폴백을 보여준다.

    이 값은 **재연결 때마다 UI 모델 칸을 되돌리는 기준**이기도 하다(ADR-0005). 빈칸을
    보여주면 사용자는 무엇으로 도는지 알 수 없다 — vLLM은 전용 노브가 없으므로 여기서
    `DEEPASSIST_MODEL`이 나와야 한다.
    """
    env(VLLM_BASE_URL="http://vllm:8080", DEEPASSIST_MODEL="fallback-model")
    meta = {m["id"]: m for m in registry.ui_meta()}
    assert meta["vLLM"]["default_model"] == "fallback-model"


def test_ui_meta_blank_when_env_unset(env):
    """요구 2 — `.env`에 값이 없으면 UI 초기값도 빈칸이어야 한다.

    (모델만 예외 — `DEEPASSIST_MODEL` 폴백이 있다. 위 테스트가 그쪽을 고정한다.)
    """
    env(OPENAI_BASE_URL="", OPENAI_MODEL="", OPENAI_API_KEY="", DEEPASSIST_MODEL="")
    meta = {m["id"]: m for m in registry.ui_meta()}["OpenAI"]
    assert meta["default_url"] == ""
    assert meta["default_model"] == ""
    assert meta["default_api_key"] == ""
    assert meta["has_env_api_key"] is False


# ── 모델 목록(드롭다운 선택지) — ADR-0006 ────────────────────────
#
# 목록의 출처는 서버 `.env` 하나다. 클라는 "목록이 비었는가"만 보고 드롭다운/텍스트를
# 정하므로, 여기서 고정하는 것이 곧 UI 계약이다.

@pytest.mark.parametrize("raw,expected", [
    ('["model-a", "model-b"]', ["model-a", "model-b"]),
    ('["model-a", "model-b",]', ["model-a", "model-b"]),        # 사람이 흔히 적는 뒤 콤마
    ("model-a, model-b", ["model-a", "model-b"]),              # 대괄호·따옴표 없이
    ("['model-a']", ["model-a"]),                              # 홑따옴표
    ('["a", "", "a", "b"]', ["a", "b"]),                       # 빈 항목·중복 제거
    # ⚠ `.env`에는 홑따옴표로 적는다(셸이 source하므로) — 셸·dotenv 모두 바깥 따옴표를
    #   벗기지만, 벗기지 않는 경로를 지나와도 같은 결과가 되어야 한다. 안 벗기면 첫 항목이
    #   `["a`가 되어 **드롭다운이 있지도 않은 모델을 자신 있게 보여준다.**
    ('\'["a", "b"]\'', ["a", "b"]),
    ('"[\'a\', \'b\']"', ["a", "b"]),
    ("", []),
    ("   ", []),
])
def test_model_list_parsing_is_lenient(reload_config, raw, expected):
    """⚠ `json.loads`로 되돌리면 뒤 콤마 케이스가 실패한다.

    엄격 파서는 예외를 삼켜 빈 목록으로 떨어지고, 그 결과가 **드롭다운이 조용히
    사라지는 것**이라 사용자는 `.env`를 고쳤는데 아무 일도 안 일어난 것으로 본다.
    """
    assert reload_config(OPENAI_MODELS=raw).OPENAI_MODELS == expected


def test_ui_meta_carries_model_list_and_first_is_default(env):
    """요구사항 그대로 — 목록을 내려보내고 **첫 항목이 기본**이다."""
    env(OPENAI_MODELS=["model-a", "model-b"], VLLM_MODELS=["model-c"])
    meta = {m["id"]: m for m in registry.ui_meta()}
    assert meta["OpenAI"]["models"] == ["model-a", "model-b"]
    assert meta["OpenAI"]["default_model"] == "model-a"
    assert meta["vLLM"]["models"] == ["model-c"]
    assert meta["vLLM"]["default_model"] == "model-c"


def test_default_model_is_always_in_the_list(env):
    """목록 밖 값을 기본으로 내려보내면 드롭다운이 그것을 표시할 수 없다.

    = "UI가 보여주는 모델"과 "실행 모델"이 갈리는 상태. 구형 단일 노브가 목록을
    이기지 못하게 하는 것이 그 보장이다.
    """
    env(OPENAI_MODEL="목록에-없는-모델", OPENAI_MODELS=["model-a", "model-b"])
    meta = {m["id"]: m for m in registry.ui_meta()}["OpenAI"]
    assert meta["default_model"] in meta["models"]
    assert meta["default_model"] == "model-a"


def test_single_model_knob_still_works_without_list(env):
    """구형 `OPENAI_MODEL`을 죽은 설정으로 만들지 않는다(목록이 없으면 그 값이 산다)."""
    env(OPENAI_MODEL="gpt-4o-mini", OPENAI_MODELS=[])
    meta = {m["id"]: m for m in registry.ui_meta()}["OpenAI"]
    assert meta["default_model"] == "gpt-4o-mini"
    assert meta["models"] == []


def test_ui_meta_models_blank_when_env_unset(env):
    """`.env`가 비면 목록도 빈 리스트 — 종전 UI(텍스트 입력)가 그대로 유지된다."""
    env(OPENAI_MODEL="", DEEPASSIST_MODEL="fallback")
    meta = {m["id"]: m for m in registry.ui_meta()}
    assert meta["OpenAI"]["models"] == [] and meta["vLLM"]["models"] == []
    assert meta["vLLM"]["default_model"] == "fallback"


def test_client_model_still_wins_over_list(env):
    """목록은 **UI 선택지**일 뿐 실행 규칙이 아니다 (ADR-0005의 resolve 규칙 유지).

    서버가 목록 밖 모델을 거부하게 만들지 말 것 — 구버전 vsix·수동 설정이 즉시 막히고,
    유효성 확인은 여전히 "연결 테스트" 하나가 담당한다.
    """
    env(OPENAI_BASE_URL="https://env/v1", OPENAI_MODELS=["model-a", "model-b"])
    assert OpenAIProvider().resolve({"model": "model-b"}).model == "model-b"
    assert OpenAIProvider().resolve({"model": "목록-밖"}).model == "목록-밖"
    assert OpenAIProvider().resolve({}).model == "model-a"


def test_ui_meta_carries_capabilities():
    """클라가 프로바이더 이름을 몰라도 렌더링할 수 있어야 한다(ADR-0003)."""
    meta = {m["id"]: m for m in registry.ui_meta()}
    assert meta["OpenAI"]["capabilities"]["needs_api_key"] is True
    assert meta["vLLM"]["capabilities"]["needs_api_key"] is False


def test_config_llm_providers_delegates_to_registry():
    """config.llm_providers()가 리터럴로 되돌아가면 잡는다."""
    assert config.llm_providers() == registry.ui_meta()


# ── config의 `.env` 해석 자체 (하드코딩 폴백 금지 — 요구 1·2) ──────

def test_env_unset_stays_blank(reload_config):
    """`.env`에 없으면 빈 문자열이어야 한다.

    ⚠ 이 테스트가 존재하는 이유: 모듈 속성을 monkeypatch하는 방식으로는
      `os.getenv(...) or "https://api.openai.com/v1"` 같은 하드코딩 폴백 부활을
      잡지 못한다(음성 대조로 확인). 여기서는 재로딩으로 해석 경로를 직접 태운다.
    """
    cfg = reload_config()
    assert cfg.OPENAI_BASE_URL == ""
    assert cfg.OPENAI_MODEL == ""
    assert cfg.OPENAI_API_KEY == ""
    meta = {m["id"]: m for m in cfg.llm_providers()}["OpenAI"]
    assert meta["default_url"] == "" and meta["default_api_key"] == ""


def test_env_values_are_read_and_trimmed(reload_config):
    cfg = reload_config(OPENAI_BASE_URL="  https://api.openai.com/v1  ",
                        OPENAI_MODEL=" gpt-4o-mini ", OPENAI_API_KEY=" sk-abc ")
    assert cfg.OPENAI_BASE_URL == "https://api.openai.com/v1"
    assert cfg.OPENAI_MODEL == "gpt-4o-mini"
    assert cfg.OPENAI_API_KEY == "sk-abc"


def test_default_model_and_provider(reload_config):
    """요구 2·3 — 미설정 시의 기본값을 고정한다.

    ⚠ 모델에는 **하드코딩 기본값이 없다.** 예전엔 특정 배포의 이름이
    박혀 있어서, 그 이름을 서빙하지 않는 LiteLLM에 붙으면 "설정한 적 없는 모델"로 404가
    났고 원인 추적이 `.env`가 아니라 소스까지 내려가야 했다. 빈 값은 빈 값으로 둔다.
    """
    cfg = reload_config()
    assert cfg.DEEPASSIST_MODEL == ""
    assert cfg.DEFAULT_PROVIDER == "OpenAI"


def test_env_overrides_defaults(reload_config):
    cfg = reload_config(DEEPASSIST_MODEL="other-model",
                        DEEPASSIST_DEFAULT_PROVIDER="vLLM")
    assert cfg.DEEPASSIST_MODEL == "other-model"
    assert cfg.DEFAULT_PROVIDER == "vLLM"


# ── 조회·연결 테스트 (네트워크 없음) ───────────────────────────────

def test_list_models_parses_payload(env):
    env(VLLM_BASE_URL="http://vllm:8080")
    provider = VllmProvider(fetch=stub_fetch(payload=models_payload("a", "b")))
    models, error = run(provider.list_models(provider.resolve({})))
    assert (models, error) == (["a", "b"], "")


def test_list_models_requires_base_url(env):
    env(OPENAI_BASE_URL="")
    provider = OpenAIProvider(fetch=stub_fetch(payload=models_payload("a")))
    models, error = run(provider.list_models(provider.resolve({})))
    assert models == [] and "Base URL" in error


def test_list_models_surfaces_http_error(env):
    env(VLLM_BASE_URL="http://vllm:8080")
    provider = VllmProvider(fetch=stub_fetch(status=503, payload={"detail": "down"}))
    models, error = run(provider.list_models(provider.resolve({})))
    assert models == [] and "503" in error


def test_list_models_surfaces_transport_error(env):
    env(VLLM_BASE_URL="http://vllm:8080")
    provider = VllmProvider(fetch=stub_fetch(error="Connection refused"))
    models, error = run(provider.list_models(provider.resolve({})))
    assert models == [] and "Connection refused" in error


def test_probe_url_and_auth_header(env):
    """URL 조립과 Authorization 부착을 함께 고정한다.

    vLLM은 키가 없으므로 Authorization을 붙이지 않는다 — Phase 2에서 이 성질이
    "vLLM 요청에 OpenAI 키를 싣지 않는다"는 누출 방지 규칙으로 이어진다(ADR-0002).
    """
    env(VLLM_BASE_URL="http://vllm:8080", OPENAI_BASE_URL="https://api.openai.com/v1")

    seen: list = []
    vllm = VllmProvider(fetch=stub_fetch(payload=models_payload("m"), record=seen))
    run(vllm.list_models(vllm.resolve({})))
    assert seen[0][0] == "http://vllm:8080/v1/models"
    assert "Authorization" not in seen[0][1]

    seen.clear()
    openai = OpenAIProvider(fetch=stub_fetch(payload=models_payload("m"), record=seen))
    run(openai.list_models(openai.resolve({"api_key": "sk-1"})))
    assert seen[0][0] == "https://api.openai.com/v1/models"
    assert seen[0][1]["Authorization"] == "Bearer sk-1"


def test_test_connection_requires_key_when_capability_says_so(env):
    env(OPENAI_BASE_URL="https://api.openai.com/v1", OPENAI_API_KEY="")
    provider = OpenAIProvider(fetch=stub_fetch(payload=models_payload("gpt-4o-mini")))
    ok, message = run(provider.test_connection(provider.resolve({})))
    assert ok is False and "API Key" in message


def test_test_connection_ok(env):
    env(VLLM_BASE_URL="http://vllm:8080")
    provider = VllmProvider(fetch=stub_fetch(payload=models_payload("qwen3-32b")))
    ok, message = run(provider.test_connection(provider.resolve({})))
    assert ok is True and "qwen3-32b" in message


def test_test_connection_detects_unserved_model(env):
    env(VLLM_BASE_URL="http://vllm:8080")
    provider = VllmProvider(fetch=stub_fetch(payload=models_payload("qwen3-32b")))
    ok, message = run(provider.test_connection(provider.resolve({"model": "absent"})))
    assert ok is False and "absent" in message


def test_test_connection_rejects_empty_model_list(env):
    env(VLLM_BASE_URL="http://vllm:8080")
    provider = VllmProvider(fetch=stub_fetch(payload={"data": []}))
    ok, message = run(provider.test_connection(provider.resolve({})))
    assert ok is False and "모델이 없습니다" in message


# ── ws/handler.py가 호출하는 진입점 ────────────────────────────────

def test_handler_entrypoints_exist():
    from deepassist import llm
    assert callable(llm.fetch_models)
    assert callable(llm.test_llm_connection)


def test_test_llm_connection_rejects_unknown_provider():
    from deepassist import llm
    ok, message = run(llm.test_llm_connection(provider="Ollama"))
    assert ok is False and "지원하지 않는" in message


def test_test_llm_connection_takes_no_base_url(env):
    """URL 인자를 되살리면 잡는다 — 엔드포인트의 출처는 서버 `.env` 하나다(ADR-0005)."""
    import inspect
    from deepassist import llm
    params = set(inspect.signature(llm.test_llm_connection).parameters)
    assert params == {"provider", "api_key", "model"}


# ── api_key_source: 키가 **어디서 왔는가**(진단 전용) ────────────────
#
# 존재 이유: `.env` 폴백이 있는 동안에는 클라 키가 서버까지 오지 못해도 `.env`가 받아내
# 아무도 몰랐다. `.env`를 비우면 이 경로가 유일한 전달 수단이 되므로, 실패 시 "사용자가
# 입력을 안 한 것"과 "입력했지만 전달되지 못한 것"을 갈라 말할 수단이 필요하다.

def test_api_key_source_marks_client_input(env):
    env(OPENAI_BASE_URL="https://env.example/v1", OPENAI_API_KEY="env-key")
    assert OpenAIProvider().resolve({"api_key": "client-key"}).api_key_source == "client"


def test_api_key_source_marks_env_fallback(env):
    env(OPENAI_BASE_URL="https://env.example/v1", OPENAI_API_KEY="env-key")
    assert OpenAIProvider().resolve({"api_key": ""}).api_key_source == "env"


def test_api_key_source_blank_when_both_empty(env):
    """양쪽 다 비면 빈 문자열 — 이 상태가 곧 MissingCredential의 원인이다."""
    env(OPENAI_BASE_URL="https://env.example/v1", OPENAI_API_KEY="")
    target = OpenAIProvider().resolve({"api_key": ""})
    assert (target.api_key, target.api_key_source) == ("", "")


def test_redacted_reports_key_source(env):
    """로그에 출처가 남아야 한다 — 원문은 남기지 않는다."""
    env(OPENAI_BASE_URL="https://env.example/v1", OPENAI_API_KEY="")
    red = OpenAIProvider().resolve({"api_key": "sk-abcdef"}).redacted()
    assert red["api_key_source"] == "client"
    assert red["api_key"] == "***cdef"
    assert "sk-abcdef" not in str(red)


# ── 기동 점검: 서버측 모델 폴백 (2026-10-26, DEEPASSIST_MODEL 미설정으로 claude-opus-5-5 404) ──

def test_model_fallback_warns_when_server_fallbacks_blank(env):
    env(DEEPASSIST_MODEL="", SMALL_MODEL="", OPENAI_MODEL="")
    warnings = registry.model_fallback_warnings()
    assert len(warnings) == 2
    assert "DEEPASSIST_MODEL" in warnings[0] and "vLLM" in warnings[0] and "OpenAI" in warnings[0]
    assert "DEEPASSIST_SMALL_MODEL" in warnings[1]


def test_model_fallback_names_only_providers_without_env_model(env):
    env(DEEPASSIST_MODEL="", SMALL_MODEL="sm", OPENAI_MODEL="", VLLM_MODELS=["glm"])
    warnings = registry.model_fallback_warnings()
    assert len(warnings) == 1 and "OpenAI" in warnings[0] and "vLLM" not in warnings[0]


def test_model_fallback_silent_when_deepassist_model_set(env):
    env(DEEPASSIST_MODEL="GLM-5.3", SMALL_MODEL="GLM-5.3", OPENAI_MODEL="")
    assert registry.model_fallback_warnings() == []
