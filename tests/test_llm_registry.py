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
from deepassist.llm.base import Capabilities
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
        for key, value in kwargs.items():
            monkeypatch.setattr(config, key, value, raising=False)
    return _set


# 폐기된 두 변수도 지운다 — 개발자 셸에 남아 있어도 테스트가 흔들리지 않게 하고,
# config가 그것들을 다시 읽기 시작하면 아래 hasattr 단언이 잡는다(ADR-0004 §3).
_ENV_KEYS = ("OPENAI_MODEL", "OPENAI_API_KEY", "VLLM_MODEL",
             "DEEPASSIST_DEFAULT_PROVIDER",
             # 폐기된 노브 — 되살아나면 아래 hasattr 단언이 잡는다.
             "OPENAI_BASE_URL", "VLLM_BASE_URL", "DEEPASSIST_MODEL",
             "DEEPASSIST_SMALL_MODEL", "DEEPASSIST_LITELLM_KEY", "ANTHROPIC_AUTH_TOKEN")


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
    # 전역 모듈 상태를 건드렸으므로 반드시 되돌린다 — 안 하면 뒤 테스트가 오염된다.
    monkeypatch.undo()
    importlib.reload(config)


# ── resolve: 클라 입력 > .env ─────────────────────────────────────

def test_resolve_prefers_client_over_env(env):
    env(OPENAI_MODEL="env-model", OPENAI_API_KEY="env-key")
    target = OpenAIProvider().resolve({"model": "client-model", "api_key": "client-key"})
    assert (target.model, target.api_key) == ("client-model", "client-key")


def test_resolve_falls_back_to_env_when_client_blank(env):
    env(OPENAI_MODEL="env-model", OPENAI_API_KEY="env-key")
    target = OpenAIProvider().resolve({"model": "", "api_key": ""})
    assert (target.model, target.api_key) == ("env-model", "env-key")


def test_resolve_blank_when_env_also_blank(env):
    """`.env`도 비면 빈칸이 나와야 한다 — 하드코딩 기본값이 되살아나면 이 테스트가 잡는다."""
    env(OPENAI_MODEL="", OPENAI_API_KEY="")
    target = OpenAIProvider().resolve({})
    assert (target.model, target.api_key) == ("", "")


def test_resolve_ignores_every_client_url_key(env):
    """⚠ 엔드포인트는 LiteLLM 하나뿐이다 — 클라가 보내는 URL 키는 **전부 무시**된다.

    구버전 vsix는 `vllm_url`·`openai_base_url`을, 신버전은 `base_url`을 보낸다. 이 값을
    다시 읽기 시작하면 "연결 테스트만 다른 곳을 찌르는" 오탐이 돌아온다
    (실측 2026-08-03: vLLM은 키 없이 멀쩡한데 OpenAI용 주소가 따라가 401).
    ResolvedTarget에 base_url 필드 자체가 없으므로 되살리려면 이 테스트가 먼저 깨진다.
    """
    env(OPENAI_MODEL="env-model", OPENAI_API_KEY="env-key")
    for cfg in ({"vllm_url": "http://client:9000"},
                {"base_url": "http://client:9000"},
                {"openai_base_url": "https://evil.example/v1"}):
        target = OpenAIProvider().resolve(cfg)
        assert not hasattr(target, "base_url")
        assert (target.model, target.api_key) == ("env-model", "env-key")


def test_redacted_never_exposes_key():
    target = OpenAIProvider().resolve({"api_key": "sk-secret-tail1234"})
    dumped = json.dumps(target.redacted())
    assert "sk-secret-tail1234" not in dumped
    assert target.redacted()["api_key"] == "***1234"


# ── capabilities: UI 렌더링과 키 주입의 단일 근거 ─────────────────

def test_capabilities_are_provider_specific():
    assert VllmProvider().capabilities.needs_api_key is False
    assert OpenAIProvider().capabilities.needs_api_key is True
    # ⚠ 둘 다 **드롭다운이 아니라 텍스트 입력**이다(2026-08-03). 목록을 띄우면 접두사 없는
    #   이름이 모든 그룹에 들어가 "vLLM 칸에 OpenAI 모델이 함께 뜨는" 혼선이 생겼다.
    assert VllmProvider().capabilities.supports_model_listing is False
    assert OpenAIProvider().capabilities.supports_model_listing is False


def test_capabilities_as_dict_shape():
    keys = set(Capabilities().as_dict())
    # ⚠ editable_base_url은 폐기됐다(ADR-0004) — 되살아나면 여기서 잡힌다.
    assert keys == {"needs_api_key", "supports_model_listing"}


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
    env(DEFAULT_PROVIDER="OpenAI")
    provider, target = registry.resolve({"provider": "vLLM", "model": "vllm/qwen3-32b"})
    assert provider.id == "vLLM"
    assert target.provider == "vLLM" and target.model == "vllm/qwen3-32b"


# ── ui_meta: .env → UI 초기값, 없으면 빈칸 (요구 2) ────────────────

def test_ui_meta_reflects_env(env):
    env(OPENAI_MODEL="gpt-4o-mini", OPENAI_API_KEY="sk-abc")
    meta = {m["id"]: m for m in registry.ui_meta()}
    assert meta["OpenAI"]["default_model"] == "gpt-4o-mini"
    assert meta["OpenAI"]["default_api_key"] == "sk-abc"
    assert meta["OpenAI"]["has_env_api_key"] is True
    # ⚠ default_url은 폐기됐다 — 엔드포인트를 UI가 정하지 않는다(ADR-0004).
    assert "default_url" not in meta["OpenAI"]


def test_ui_meta_blank_when_env_unset(env):
    """요구 2 — `.env`에 값이 없으면 UI 초기값도 빈칸이어야 한다."""
    env(OPENAI_MODEL="", OPENAI_API_KEY="")
    meta = {m["id"]: m for m in registry.ui_meta()}["OpenAI"]
    assert meta["default_model"] == ""
    assert meta["default_api_key"] == ""
    assert meta["has_env_api_key"] is False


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
    assert cfg.OPENAI_MODEL == ""
    assert cfg.OPENAI_API_KEY == ""
    # 폐기된 노브가 되살아나면 잡는다(ADR-0004 §3).
    assert not hasattr(cfg, "OPENAI_BASE_URL")
    assert not hasattr(cfg, "VLLM_BASE_URL")
    # UI 초기값까지 빈칸으로 전파되는지 (요구 2)
    meta = {m["id"]: m for m in cfg.llm_providers()}["OpenAI"]
    assert meta["default_api_key"] == ""


def test_env_values_are_read_and_trimmed(reload_config):
    cfg = reload_config(OPENAI_MODEL=" gpt-4o-mini ", OPENAI_API_KEY=" sk-abc ")
    assert cfg.OPENAI_MODEL == "gpt-4o-mini"
    assert cfg.OPENAI_API_KEY == "sk-abc"


def test_default_model_and_provider(reload_config):
    """요구 2·3 — 미설정 시의 기본값을 고정한다."""
    cfg = reload_config()
    # ⚠ 전역 모델(구 DEEPASSIST_MODEL)은 폐기 — 기본값은 프로바이더별이고, 미설정이면 빈칸이다.
    assert not hasattr(cfg, "DEEPASSIST_MODEL")
    assert cfg.VLLM_MODEL == "" and cfg.OPENAI_MODEL == ""
    assert cfg.DEFAULT_PROVIDER == "OpenAI"


def test_env_overrides_defaults(reload_config):
    cfg = reload_config(VLLM_MODEL="minimax-m2.5", OPENAI_MODEL="glm-5.2",
                        DEEPASSIST_DEFAULT_PROVIDER="vLLM")
    assert (cfg.VLLM_MODEL, cfg.OPENAI_MODEL) == ("minimax-m2.5", "glm-5.2")
    assert cfg.DEFAULT_PROVIDER == "vLLM"


# ── 조회·연결 테스트: 출처는 LiteLLM 하나 (네트워크 없음) ─────────

def test_fetch_models_has_no_direct_fallback(env, monkeypatch):
    """LiteLLM 조회가 실패하면 **빈 목록 + 원인**이다 — 직접 조회 폴백은 폐기됐다.

    폴백 목록은 LiteLLM `model_name`과 다를 수 있어, 고르면 실행에서 404가 났다(ADR-0004 §3).
    조용히 틀린 목록을 주느니 비워서 원인을 보인다.
    """
    from deepassist import llm
    from deepassist.llm import litellm_gateway

    async def _dead(spec, **kw):
        return [], "Connection refused"

    monkeypatch.setattr(litellm_gateway, "list_models", _dead)
    models, error = run(llm.fetch_models("vLLM"))
    assert models == [] and "Connection refused" in error


def test_fetch_models_groups_by_prefix(env, monkeypatch):
    from deepassist import llm
    from deepassist.llm import litellm_gateway

    async def _list(spec, **kw):
        return ["vllm/qwen3-32b", "openai/gpt-4o-mini", "minimax-m2.5"], ""

    monkeypatch.setattr(litellm_gateway, "list_models", _list)
    vllm_models, _ = run(llm.fetch_models("vLLM"))
    openai_models, _ = run(llm.fetch_models("OpenAI"))
    # 접두사 없는 이름은 양쪽에 남는다(LiteLLM 명명 규칙을 강제하지 않는다).
    assert vllm_models == ["vllm/qwen3-32b", "minimax-m2.5"]
    assert openai_models == ["openai/gpt-4o-mini", "minimax-m2.5"]


def test_connection_test_actually_generates(env, monkeypatch):
    """⚠ 연결 테스트는 **1토큰을 실제로 생성**한다 — 등록 조회만으로는 부족하다.

    조회만 하던 시절에는 사용자 키가 경로에 등장하지 않아 **잘못된 API Key가 통과**했다
    (실측 2026-08-03). 아래 두 단언이 그 회귀를 막는다: ① 생성 요청이 실제로 나간다
    ② 업스트림이 401을 주면 실패로 보고한다.
    """
    from deepassist import llm
    from deepassist.llm import litellm_gateway

    async def _list(spec, **kw):
        return ["vllm/qwen3-32b"], ""

    monkeypatch.setattr(litellm_gateway, "list_models", _list)

    calls: list = []

    async def _ok(provider, target, spec, **kw):
        calls.append(target.model)
        return True, "generated"

    monkeypatch.setattr(litellm_gateway, "probe_generation", _ok)
    ok, message = run(llm.test_llm_connection(provider="vLLM", model="vllm/qwen3-32b"))
    assert ok is True and calls == ["vllm/qwen3-32b"]

    async def _unauthorized(provider, target, spec, **kw):
        return False, "HTTP 401 — 인증 실패(API Key 또는 LiteLLM 프록시 키를 확인하세요)"

    monkeypatch.setattr(litellm_gateway, "probe_generation", _unauthorized)
    ok, message = run(llm.test_llm_connection(provider="vLLM", model="vllm/qwen3-32b"))
    assert ok is False and "401" in message


def test_connection_test_rejects_unregistered_model(env, monkeypatch):
    from deepassist import llm
    from deepassist.llm import litellm_gateway

    async def _list(spec, **kw):
        return ["vllm/qwen3-32b"], ""

    monkeypatch.setattr(litellm_gateway, "list_models", _list)
    ok, message = run(llm.test_llm_connection(provider="vLLM", model="vllm/absent"))
    assert ok is False and "vllm/absent" in message


def test_model_ownership_is_enforced_on_both_paths(env, monkeypatch):
    """⚠ vLLM을 골랐는데 `openai/…` 모델이면 **연결 테스트도 실행도** 거부한다.

    한쪽에만 두면 "테스트는 막는데 실행은 통과"가 되어 조용히 다른 백엔드로 나간다.
    접두사가 없는 이름은 분류 불가라 통과시킨다 — 근거 없이 막으면 정상 구성이 안 돈다.
    """
    from types import SimpleNamespace
    from deepassist import llm
    from deepassist.llm.env import MissingCredential
    from deepassist.orchestrator import _resolve_target

    assert llm.check_model_ownership("vLLM", "openai/glm-5.2")[0] is False
    assert llm.check_model_ownership("vLLM", "vllm/minimax-m2.5")[0] is True
    assert llm.check_model_ownership("vLLM", "minimax-m2.5")[0] is True     # 분류 불가

    session = SimpleNamespace(provider_config={"provider": "vLLM", "model": "openai/glm-5.2"})
    with pytest.raises(MissingCredential):
        _resolve_target(session)

    ok, message = run(llm.test_llm_connection(provider="vLLM", model="openai/glm-5.2"))
    assert ok is False and "openai" in message


def test_agent_env_is_translated_from_gateway_headers(env):
    """⚠ 인증 판단은 `build_gateway_headers()` 한 곳 — env는 그것의 **번역**이다.

    두 곳에서 각자 `if mode == byok`를 판단하면 갈라지고, 갈라지는 순간 "확인은 통과하는데
    실행은 실패"가 생긴다. byok에서 vLLM(키 불필요)에 사용자 키를 싣지 않는 누출 방지
    규칙(ADR-0002)까지 같은 판단에서 나오는지 함께 고정한다.
    """
    from deepassist.llm.env import (AUTH_MODE_BYOK, AgentEnvSpec, LITELLM_KEY_HEADER,
                                    USER_KEY_HEADER, build_agent_env, build_gateway_headers)

    spec = AgentEnvSpec(base_url="http://litellm:4000", litellm_key="proxy-key",
                        disable_nonessential="1", mode=AUTH_MODE_BYOK)

    vllm = VllmProvider()
    target = vllm.resolve({"model": "minimax-m2.5", "api_key": "sk-user"})
    headers = build_gateway_headers(vllm, target, spec)
    env_vars = build_agent_env(vllm, target, spec, base_env={})
    assert headers[LITELLM_KEY_HEADER] == "proxy-key"
    assert USER_KEY_HEADER not in headers                      # 누출 방지
    assert env_vars["ANTHROPIC_CUSTOM_HEADERS"] == f"{LITELLM_KEY_HEADER}: proxy-key"
    assert "ANTHROPIC_API_KEY" not in env_vars
    # small/fast 모델은 선택한 모델과 항상 같다(별도 노브 폐기).
    assert env_vars["ANTHROPIC_SMALL_FAST_MODEL"] == "minimax-m2.5"

    openai = OpenAIProvider()
    target = openai.resolve({"model": "glm-5.2", "api_key": "sk-user"})
    headers = build_gateway_headers(openai, target, spec)
    env_vars = build_agent_env(openai, target, spec, base_env={})
    assert headers[USER_KEY_HEADER] == "sk-user"               # BYOK 전달
    assert env_vars["ANTHROPIC_API_KEY"] == "sk-user"


def test_model_is_required(env):
    """모델이 비면 CLI가 기본 Anthropic 이름을 요청해 404가 난다 — 사람 말로 먼저 막는다."""
    from deepassist.llm.env import AgentEnvSpec, MissingCredential, build_agent_env

    env(VLLM_MODEL="")
    spec = AgentEnvSpec(base_url="http://litellm:4000", litellm_key="k", disable_nonessential="1")
    vllm = VllmProvider()
    with pytest.raises(MissingCredential):
        build_agent_env(vllm, vllm.resolve({}), spec, base_env={})


# ── 하위 호환 seam (ws/handler.py가 그대로 호출한다) ───────────────

def test_legacy_entrypoints_still_exist():
    from deepassist import llm
    assert callable(llm.fetch_vllm_models)
    assert callable(llm.test_llm_connection)
    # 생성 테스트는 UI에서 폐기됐다(2026-08-03) — 서버 경로도 함께 제거.
    assert not hasattr(llm, "test_llm_generation")


def test_legacy_test_llm_connection_rejects_unknown_provider():
    from deepassist import llm
    ok, message = run(llm.test_llm_connection(provider="Ollama"))
    assert ok is False and "지원하지 않는" in message
