"""모델 목록 일원화 테스트 (ADR-0004 / Phase 3).

설정 패널이 보여주는 모델 이름과 실행이 요구하는 이름이 **같은 네임스페이스**여야 한다.
예전에는 UI가 vLLM 서빙 id를, 실행이 LiteLLM `model_name`을 요구해 고른 값이 404가 났고,
그래서 "vLLM이면 모델을 항상 비워 보내는" 회피가 생겨 셀렉트박스가 장식이 됐다.

⚠ 실서버 LiteLLM 응답은 여기서 확인할 수 없다(ADR-0004 §검증 ③). 조회 실패 시 프로바이더
  직접 조회로 폴백하는 경로를 테스트로 고정해, ③이 실패해도 UI가 죽지 않게 한다.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from deepassist import config
from deepassist.llm import fetch_models, litellm_gateway, registry
from deepassist.llm.env import AgentEnvSpec


def run(coro):
    return asyncio.run(coro)


def spec(base_url: str = "http://litellm:4000", key: str = "sk-proxy") -> AgentEnvSpec:
    return AgentEnvSpec(base_url=base_url, litellm_key=key,
                        small_model="", disable_nonessential="1")


def stub_fetch(status: int = 200, payload=None, error: str = "", record: list | None = None):
    body = json.dumps(payload if payload is not None else {}).encode("utf-8")

    async def _fetch(url, headers, timeout):
        if record is not None:
            record.append((url, dict(headers)))
        return status, body, error

    return _fetch


def models_payload(*ids: str) -> dict:
    return {"data": [{"id": i} for i in ids]}


# ── group_by_provider ────────────────────────────────────────────

def test_group_by_prefix():
    grouped = litellm_gateway.group_by_provider(
        ["vllm/qwen3-32b", "openai/gpt-4o-mini"], ["vLLM", "OpenAI"])
    assert grouped["vLLM"] == ["vllm/qwen3-32b"]
    assert grouped["OpenAI"] == ["openai/gpt-4o-mini"]


def test_group_prefix_is_case_insensitive():
    grouped = litellm_gateway.group_by_provider(["VLLM/a", "OpenAI/b"], ["vLLM", "OpenAI"])
    assert grouped["vLLM"] == ["VLLM/a"] and grouped["OpenAI"] == ["OpenAI/b"]


def test_unprefixed_model_appears_in_every_group():
    """`config.yaml`의 명명 규칙을 이 리포가 강제할 수 없다.

    기존 배포의 `minimax-m2.5` 같은 이름이 어느 프로바이더를 골라도 사라지면 안 된다.
    """
    grouped = litellm_gateway.group_by_provider(
        ["minimax-m2.5", "openai/gpt-4o-mini"], ["vLLM", "OpenAI"])
    assert grouped["vLLM"] == ["minimax-m2.5"]
    assert grouped["OpenAI"] == ["minimax-m2.5", "openai/gpt-4o-mini"]


def test_unknown_prefix_is_treated_as_plain_name():
    """등록되지 않은 접두사(`bedrock/…`)는 그룹 이름이 아니라 이름의 일부로 본다."""
    grouped = litellm_gateway.group_by_provider(["bedrock/claude"], ["vLLM", "OpenAI"])
    assert grouped["vLLM"] == ["bedrock/claude"]
    assert grouped["OpenAI"] == ["bedrock/claude"]


def test_group_returns_all_providers_even_when_empty():
    grouped = litellm_gateway.group_by_provider([], ["vLLM", "OpenAI"])
    assert grouped == {"vLLM": [], "OpenAI": []}


# ── litellm_gateway.list_models ──────────────────────────────────

def test_list_models_parses_and_authenticates():
    seen: list = []
    models, error = run(litellm_gateway.list_models(
        spec(), fetch=stub_fetch(payload=models_payload("a", "b"), record=seen)))
    assert (models, error) == (["a", "b"], "")
    assert seen[0][0] == "http://litellm:4000/v1/models"
    # 프록시 인증은 Authorization으로 — LiteLLM이 소비하고 업스트림에 전달하지 않는다.
    assert seen[0][1]["Authorization"] == "Bearer sk-proxy"


def test_list_models_requires_base_url():
    models, error = run(litellm_gateway.list_models(spec(base_url=""),
                                                    fetch=stub_fetch()))
    assert models == [] and "ANTHROPIC_BASE_URL" in error


@pytest.mark.parametrize("fetch,needle", [
    (stub_fetch(status=503, payload={"detail": "down"}), "503"),
    (stub_fetch(error="Connection refused"), "Connection refused"),
    (stub_fetch(payload={"nope": 1}), "data 배열"),
])
def test_list_models_surfaces_errors(fetch, needle):
    models, error = run(litellm_gateway.list_models(spec(), fetch=fetch))
    assert models == [] and needle in error


def test_list_models_omits_auth_when_no_key():
    seen: list = []
    run(litellm_gateway.list_models(spec(key=""),
                                    fetch=stub_fetch(payload=models_payload("a"), record=seen)))
    assert "Authorization" not in seen[0][1]


# ── fetch_models — LiteLLM 우선, 실패 시 폴백 ──────────────────────

@pytest.fixture
def gateway(monkeypatch):
    """`litellm_gateway.list_models`를 통제한다(fetch_models가 내부에서 호출)."""
    def _set(models, error=""):
        async def _list(_spec, **kwargs):
            return models, error
        monkeypatch.setattr(litellm_gateway, "list_models", _list)
    return _set


def test_fetch_models_groups_by_requested_provider(gateway):
    gateway(["vllm/qwen3-32b", "openai/gpt-4o-mini"])
    assert run(fetch_models("vLLM")) == (["vllm/qwen3-32b"], "")
    assert run(fetch_models("OpenAI")) == (["openai/gpt-4o-mini"], "")


def test_fetch_models_returns_all_when_provider_unknown(gateway):
    """프로바이더 미지정·미등록이면 그룹을 나누지 않고 전체를 준다."""
    gateway(["a", "openai/b"])
    assert run(fetch_models("")) == (["a", "openai/b"], "")
    assert run(fetch_models("Ollama")) == (["a", "openai/b"], "")


def test_fetch_models_falls_back_to_provider_probe(gateway, monkeypatch):
    """LiteLLM 조회가 실패해도 UI가 죽지 않아야 한다(ADR-0004 §검증 ③ 실패 대비).

    ⚠ 폴백 목록은 LiteLLM model_name과 다를 수 있어 실행에서 404가 날 수 있다 —
      그래서 경고 문자열을 함께 돌려주고 UI가 표시한다. 조용히 성공한 척하지 않는다.
    """
    gateway([], "Connection refused")

    async def _probe(self, _target):
        return ["served-id-only"], ""
    monkeypatch.setattr(type(registry.get("vLLM")), "list_models", _probe)

    models, error = run(fetch_models("vLLM"))
    assert models == ["served-id-only"]
    assert "Connection refused" in error and "직접 조회" in error


def test_fetch_models_falls_back_for_every_provider(gateway, monkeypatch):
    """폴백에 프로바이더별 예외를 두지 않는다 (ADR-0005).

    예전에는 `supports_model_listing=False`인 프로바이더(OpenAI)를 폴백에서 제외했다.
    그 플래그는 셀렉트박스 유무를 정하던 것인데 셀렉트박스가 사라졌으므로, 목록은
    **모든 프로바이더에서 힌트로** 쓰인다.
    """
    gateway([], "boom")
    monkeypatch.setattr(config, "DEFAULT_PROVIDER", "OpenAI")

    async def _probe(self, _target):
        return ["gpt-4o-mini"], ""
    monkeypatch.setattr(type(registry.get("OpenAI")), "list_models", _probe)

    models, error = run(fetch_models("OpenAI"))
    assert models == ["gpt-4o-mini"] and "boom" in error


def test_fetch_models_reports_failure_when_fallback_also_fails(gateway, monkeypatch):
    gateway([], "gateway down")

    async def _probe(self, _target):
        return [], "vllm down"
    monkeypatch.setattr(type(registry.get("vLLM")), "list_models", _probe)

    models, error = run(fetch_models("vLLM"))
    assert models == [] and error == "vllm down"
