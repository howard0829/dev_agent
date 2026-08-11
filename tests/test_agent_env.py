"""SDK 서브프로세스 환경변수 조립 테스트 (ADR-0002 / Phase 2).

**여기서 검증하는 것이 이 리포에서 가장 위험한 결정이다** — 어떤 자격증명이 어느 백엔드로
나가는가. `orchestrator._build_options()`는 `ClaudeAgentOptions(**opts)`를 만들어 개발 환경의
SDK(0.1.50, `skills` 필드 없음)로는 호출할 수 없으므로, 그 결정을 SDK를 모르는 순수 함수
`llm/env.py`로 분리해 여기서 직접 검증한다.

BYOK = Bring Your Own Key — 서버 소유 공용 키가 아니라 사용자가 가져온 자기 벤더 키로 실행해
각자 계정에서 과금되게 하는 모드다. 테스트 이름의 `byok`는 모두 이 모드를 가리킨다.

⚠ 누출 방지 테스트(`test_byok_never_injects_key_for_vllm` 등)를 지우거나 약화시키지 말 것.
  깨지면 사내 vLLM 엔드포인트로 외부 벤더 키가 나간다.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from deepassist import config
from deepassist.llm.base import ResolvedTarget
from deepassist.llm.env import (
    AUTH_MODE_BYOK,
    AUTH_MODE_LEGACY,
    LITELLM_KEY_HEADER,
    AgentEnvSpec,
    MissingCredential,
    build_agent_env,
    redact_env,
)
from deepassist.llm.providers import OpenAIProvider, VllmProvider

PROXY_KEY = "sk-litellm-proxy"
USER_KEY = "sk-user-vendor-9999"


def spec(mode: str = AUTH_MODE_LEGACY) -> AgentEnvSpec:
    return AgentEnvSpec(
        base_url="http://litellm:4000",
        litellm_key=PROXY_KEY,
        small_model="small-model",
        disable_nonessential="1",
        mode=mode,
    )


def target(provider_id: str, *, model: str = "m", api_key: str = "") -> ResolvedTarget:
    return ResolvedTarget(provider=provider_id, base_url="", api_key=api_key, model=model)


# 부모 환경 흉내 — main.py가 os.environ에 심어 두는 값을 포함한다.
BASE_ENV = {
    "PATH": "/usr/bin",
    "HOME": "/home/svc",
    "ANTHROPIC_AUTH_TOKEN": "inherited-token",
    "ANTHROPIC_API_KEY": "inherited-key",
    "ANTHROPIC_CUSTOM_HEADERS": "x-stale: 1",
}


# ── legacy 모드 — 현행 동작 보존 ──────────────────────────────────

def test_legacy_uses_proxy_key_in_both_headers():
    env = build_agent_env(OpenAIProvider(), target("OpenAI", api_key=USER_KEY),
                          spec(AUTH_MODE_LEGACY), base_env=BASE_ENV)
    assert env["ANTHROPIC_AUTH_TOKEN"] == PROXY_KEY
    assert env["ANTHROPIC_API_KEY"] == PROXY_KEY
    # legacy에서는 사용자 키가 실행에 쓰이지 않는다(= 현행 동작)
    assert USER_KEY not in env.values()
    # 상속된 stale 커스텀 헤더는 제거한다
    assert "ANTHROPIC_CUSTOM_HEADERS" not in env


def test_byok_is_the_default_mode():
    """기본 모드 고정 — 2026-08-02 legacy → byok 전환.

    오타·미지정으로 legacy에 떨어지면 **조용히** 서버 공용 키 과금으로 되돌아가므로,
    기본값이 무엇인지는 테스트로 못박는다.
    """
    assert AgentEnvSpec(base_url="", litellm_key="", small_model="",
                        disable_nonessential="1").mode == AUTH_MODE_BYOK


# ── byok 모드 — 사용자 키를 업스트림으로 ──────────────────────────

def test_byok_sends_user_key_and_proxy_header_for_openai():
    env = build_agent_env(OpenAIProvider(), target("OpenAI", api_key=USER_KEY),
                          spec(AUTH_MODE_BYOK), base_env=BASE_ENV)
    # 사용자 키 → x-api-key → 업스트림(과금 주체)
    assert env["ANTHROPIC_API_KEY"] == USER_KEY
    # 프록시 인증은 커스텀 헤더로
    assert env["ANTHROPIC_CUSTOM_HEADERS"] == f"{LITELLM_KEY_HEADER}: {PROXY_KEY}"


def test_byok_removes_inherited_auth_token():
    """⚠ 상속된 ANTHROPIC_AUTH_TOKEN이 남으면 LiteLLM이 그 토큰으로 인증해
    x-litellm-api-key 경로가 무력화된다(main.py가 os.environ에 setdefault로 심는다)."""
    env = build_agent_env(OpenAIProvider(), target("OpenAI", api_key=USER_KEY),
                          spec(AUTH_MODE_BYOK), base_env=BASE_ENV)
    assert "ANTHROPIC_AUTH_TOKEN" not in env


def test_byok_never_injects_key_for_vllm():
    """⚠ 누출 방지의 핵심 — vLLM은 needs_api_key=False다.

    BYOK 전달이 켜진 상태에서 vLLM 요청에 키가 실리면, 사내 엔드포인트로 외부 벤더
    자격증명이 나간다. 세션에 키가 있어도(다른 프로바이더에서 입력했더라도) 실려선 안 된다.
    """
    env = build_agent_env(VllmProvider(), target("vLLM", api_key=USER_KEY),
                          spec(AUTH_MODE_BYOK), base_env=BASE_ENV)
    assert "ANTHROPIC_API_KEY" not in env, "vLLM 요청에 API Key가 실렸다 — 자격증명 누출"
    assert USER_KEY not in env.values()
    assert "ANTHROPIC_AUTH_TOKEN" not in env
    # 프록시 인증은 여전히 필요하다
    assert env["ANTHROPIC_CUSTOM_HEADERS"] == f"{LITELLM_KEY_HEADER}: {PROXY_KEY}"


def test_byok_removes_inherited_api_key_for_vllm():
    """상속된 ANTHROPIC_API_KEY(부모 환경)도 제거되어야 한다 — 덮어쓰지 않고 지운다."""
    env = build_agent_env(VllmProvider(), target("vLLM"), spec(AUTH_MODE_BYOK),
                          base_env=BASE_ENV)
    assert "ANTHROPIC_API_KEY" not in env
    assert "inherited-key" not in env.values()


# ── 자격증명 누락 ─────────────────────────────────────────────────

def test_missing_credential_raises_for_key_requiring_provider():
    with pytest.raises(MissingCredential) as exc:
        build_agent_env(OpenAIProvider(), target("OpenAI", api_key=""),
                        spec(AUTH_MODE_BYOK), base_env=BASE_ENV)
    assert "API Key" in str(exc.value)


def test_missing_credential_names_both_empty_sources():
    """⚠ "키가 없다"만 말하면 다음 행동이 정해지지 않는다.

    `resolve()`가 `클라 입력 or .env`로 병합하므로 결과가 비었다는 것은 **양쪽 모두
    비었다**는 확정 사실이다. 그 둘을 갈라 말해야 "사용자가 입력을 안 했다"와 "입력했지만
    클라에서 서버까지 오지 못했다"를 구분할 수 있다 — 이 정보가 없어 실제로 진단이 막혔다.
    문구를 한 줄로 줄이지 말 것.
    """
    with pytest.raises(MissingCredential) as exc:
        build_agent_env(OpenAIProvider(), target("OpenAI", api_key=""),
                        spec(AUTH_MODE_BYOK), base_env=BASE_ENV)
    message = str(exc.value)
    assert "클라이언트" in message and ".env" in message
    assert "OpenAI" in message          # 어느 프로바이더로 해석됐는지


def test_missing_credential_raises_in_legacy_too():
    """legacy에서도 키가 없으면 거부한다 — 모드에 따라 판정이 갈리면 혼란만 커진다."""
    with pytest.raises(MissingCredential):
        build_agent_env(OpenAIProvider(), target("OpenAI", api_key=""),
                        spec(AUTH_MODE_LEGACY), base_env=BASE_ENV)


def test_no_credential_needed_for_vllm():
    env = build_agent_env(VllmProvider(), target("vLLM", api_key=""),
                          spec(AUTH_MODE_BYOK), base_env=BASE_ENV)
    assert env["ANTHROPIC_MODEL"] == "m"


# ── 공통 값·격리 ──────────────────────────────────────────────────

@pytest.mark.parametrize("mode", [AUTH_MODE_LEGACY, AUTH_MODE_BYOK])
def test_common_values_and_parent_env_passthrough(mode):
    env = build_agent_env(VllmProvider(), target("vLLM", model="qwen3-32b"),
                          spec(mode), base_env=BASE_ENV)
    assert env["ANTHROPIC_BASE_URL"] == "http://litellm:4000"
    assert env["ANTHROPIC_MODEL"] == "qwen3-32b"
    assert env["ANTHROPIC_SMALL_FAST_MODEL"] == "small-model"
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    # 부모 환경(PATH·HOME)은 그대로 전달되어야 SDK 서브프로세스가 실행된다
    assert env["PATH"] == "/usr/bin" and env["HOME"] == "/home/svc"


@pytest.mark.parametrize("mode", [AUTH_MODE_LEGACY, AUTH_MODE_BYOK])
def test_never_sets_claude_config_dir(mode):
    """⚠ 주면 CLI 설정 파일이 <home>/.claude/ 안으로 옮겨가 기존 설정과 단절된다."""
    env = build_agent_env(VllmProvider(), target("vLLM"), spec(mode), base_env=BASE_ENV)
    assert "CLAUDE_CONFIG_DIR" not in env


def test_base_env_is_not_mutated():
    """다중 클라이언트 — 공유 dict를 건드리면 다른 세션에 새어 나간다."""
    before = dict(BASE_ENV)
    build_agent_env(VllmProvider(), target("vLLM"), spec(AUTH_MODE_BYOK), base_env=BASE_ENV)
    assert BASE_ENV == before


def test_two_sessions_do_not_cross_contaminate():
    """서로 다른 키를 가진 두 세션이 같은 부모 환경에서 조립돼도 섞이지 않아야 한다."""
    env_a = build_agent_env(OpenAIProvider(), target("OpenAI", api_key="sk-aaa"),
                            spec(AUTH_MODE_BYOK), base_env=BASE_ENV)
    env_b = build_agent_env(VllmProvider(), target("vLLM"),
                            spec(AUTH_MODE_BYOK), base_env=BASE_ENV)
    assert env_a["ANTHROPIC_API_KEY"] == "sk-aaa"
    assert "ANTHROPIC_API_KEY" not in env_b
    assert "sk-aaa" not in env_b.values()


def test_spec_from_config_reads_config(monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_BASE_URL", "http://x:4000")
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "sk-k")
    monkeypatch.setattr(config, "SMALL_MODEL", "sm")
    monkeypatch.setattr(config, "DISABLE_NONESSENTIAL_TRAFFIC", "1")
    monkeypatch.setattr(config, "AUTH_MODE", AUTH_MODE_BYOK)
    s = AgentEnvSpec.from_config()
    assert (s.base_url, s.litellm_key, s.small_model, s.mode) == \
           ("http://x:4000", "sk-k", "sm", AUTH_MODE_BYOK)


def test_auth_mode_env_parsing(monkeypatch):
    """`.env` 해석 — 미지정·오타는 기본 모드(byok)로, 유효값은 그대로.

    ⚠ 오타를 legacy로 떨어뜨리면 오설정이 **조용히** 서버 공용 키 과금으로 되돌아간다.
      byok로 떨어져야 키 없는 사용자가 즉시 막혀 오설정이 드러난다.
    """
    monkeypatch.delenv("DEEPASSIST_AUTH_MODE", raising=False)
    assert config._auth_mode() == AUTH_MODE_BYOK

    monkeypatch.setenv("DEEPASSIST_AUTH_MODE", "byok2")     # 오타
    assert config._auth_mode() == AUTH_MODE_BYOK

    monkeypatch.setenv("DEEPASSIST_AUTH_MODE", " LEGACY ")  # 공백·대문자 허용
    assert config._auth_mode() == AUTH_MODE_LEGACY


# ── 로그 마스킹 ───────────────────────────────────────────────────

def test_redact_env_masks_secrets():
    env = build_agent_env(OpenAIProvider(), target("OpenAI", api_key=USER_KEY),
                          spec(AUTH_MODE_BYOK), base_env=BASE_ENV)
    dumped = str(redact_env(env))
    assert USER_KEY not in dumped and PROXY_KEY not in dumped
    assert redact_env(env)["api_key"] == "***9999"
    # 커스텀 헤더는 이름만 남긴다(값에 프록시 키가 들어 있다)
    assert redact_env(env)["custom_headers"] == LITELLM_KEY_HEADER


def test_redact_env_reports_routing_fields():
    env = build_agent_env(VllmProvider(), target("vLLM", model="qwen3-32b"),
                          spec(AUTH_MODE_LEGACY), base_env=BASE_ENV)
    r = redact_env(env)
    assert r["base_url"] == "http://litellm:4000" and r["model"] == "qwen3-32b"


# ── orchestrator 배선 헬퍼 (SDK 없이 호출 가능한 부분) ─────────────

def test_resolve_target_falls_back_to_deepassist_model(monkeypatch):
    from deepassist.orchestrator import _resolve_target
    monkeypatch.setattr(config, "DEEPASSIST_MODEL", "minimax-m2.5")
    monkeypatch.setattr(config, "OPENAI_MODEL", "")
    session = SimpleNamespace(provider_config={"provider": "OpenAI"})
    _, resolved = _resolve_target(session)
    assert resolved.model == "minimax-m2.5"


def test_resolve_target_prefers_client_model(monkeypatch):
    from deepassist.orchestrator import _resolve_target
    monkeypatch.setattr(config, "DEEPASSIST_MODEL", "minimax-m2.5")
    session = SimpleNamespace(provider_config={"provider": "vLLM", "model": "picked"})
    provider, resolved = _resolve_target(session)
    assert provider.id == "vLLM" and resolved.model == "picked"


@pytest.mark.parametrize("text,expected_code", [
    ("HTTP 401 unauthorized", "llm_auth_failed"),
    ("insufficient_quota: You exceeded your current quota", "llm_budget_exceeded"),
    ("429 rate limit exceeded", "llm_rate_limited"),
    ("404 model not found: gpt-9", "llm_model_not_found"),
    ("connection reset by peer", "agent_error"),
])
def test_classify_agent_error(text, expected_code):
    from deepassist.orchestrator import _classify_agent_error
    code, hint = _classify_agent_error(RuntimeError(text))
    assert code == expected_code
    assert bool(hint) is (expected_code != "agent_error")


def test_quota_wins_over_rate_limit():
    """quota 오류는 보통 429로도 온다 — 더 구체적인 원인이 이겨야 한다."""
    from deepassist.orchestrator import _classify_agent_error
    code, _ = _classify_agent_error(
        RuntimeError("429 insufficient_quota: billing hard limit reached"))
    assert code == "llm_budget_exceeded"
