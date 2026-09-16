"""knowledge 도구가 rag에 넘기는 **API Key의 출처와 시점**을 고정한다 (ADR-0012).

## 왜 테스트인가

문서 RAG의 임베딩·리랭커는 원격 **게이트웨이**(`EMBEDDING_URL`·`RERANKER_URL`)를 부르고,
그 자격증명은 서버 `.env`의 게이트웨이 키(`config.LITELLM_PROXY_KEY`)다 — LLM 실행이 같은
게이트웨이를 인증하는 데 쓰는 바로 그 키. 예전에는 이 키를 **사용자의 LLM 프로바이더 키**
(`llm_registry.resolve(session.provider_config).api_key`)에서 가져왔고, 그 결과:

- vLLM(`needs_api_key=False`)을 고르면 설정 패널이 키 입력란을 숨겨 그 값이 채워질 경로가
  없고, rag_search는 "설정 패널에서 API Key를 입력하세요"만 돌려줬다 — **실행 불가능한 지시**.
- OpenAI를 고르면 **사용자 벤더 키가 사내 게이트웨이로** 나갔다(LLM 실행 경로는 vLLM에
  벤더 키를 싣지 않도록 막아 둔 것과 정반대).

둘 다 단일 사용자·OpenAI 세션 테스트만으로는 통과한다. 그래서 여기서 고정한다.

⚠ 음성 대조(2026-09-16): 아래 vLLM 케이스를 수정 전 코드에 돌리면 rag가 받는 `api_key`가
  `''`이고 도구 결과가 `❌ API Key가 설정되지 않았습니다 — 설정 패널에서 …`였다
  (`memory/trouble_shootings/rag.md` 해당 항목).
"""

from __future__ import annotations

import asyncio

import pytest

from deepassist import config
from deepassist.tools import knowledge, registry


def _handler_of(built):
    """`tool()`이 돌려주는 것에서 실제 핸들러를 꺼낸다.

    conftest의 SDK 스텁은 함수를 그대로 돌려주고, 실제 SDK는 핸들러를 감싼 객체를 돌려준다.
    둘 다에서 돌아야 한다(스텁에서만 도는 테스트는 서버 환경을 검증하지 못한다).
    """
    return getattr(built, "handler", built)


@pytest.fixture
def rag_calls(monkeypatch):
    """rag 호출을 대역으로 바꾸고 넘어온 kwargs를 모은다."""
    calls: list[dict] = []

    async def _fake_call(fn_name, **kwargs):
        calls.append({"fn": fn_name, **kwargs})
        return {"content": []}

    monkeypatch.setattr(knowledge, "_call", _fake_call)
    return calls


def _run(handler, **args):
    return asyncio.run(handler(args))


# ── 클라가 user_message에 동봉하는 provider_config를 그대로 흉내 낸다 ──
# vLLM: 설정 패널에 키 입력란이 없으므로 키체인 칸이 비어 `api_key=''`로 온다.
VLLM_SESSION_CONFIG = {"provider": "vLLM", "model": "vllm-glm-5.3-flash", "api_key": ""}
OPENAI_SESSION_CONFIG = {"provider": "OpenAI", "model": "GLM-5.2", "api_key": "sk-user-vendor"}


def test_api_key_is_the_gateway_key(monkeypatch):
    """키의 출처는 `config.LITELLM_PROXY_KEY` 하나다."""
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "sk-gateway")
    assert knowledge._rag_api_key() == "sk-gateway"


def test_vllm_session_still_gets_a_key(monkeypatch, rag_calls):
    """**신고된 케이스** — vLLM을 골라도(사용자 키 없음) rag는 게이트웨이 키를 받는다.

    도구는 세션을 모르므로 provider_config가 무엇이든 결과가 같아야 한다. 이 테스트는
    수정 전 코드에서 `api_key == ''`로 실패했다(음성 대조 — 모듈 docstring).
    """
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "sk-gateway")
    handler = _handler_of(knowledge._make_knowledge_tool(registry.KNOWLEDGE[0]))
    # 세션이 vLLM이라는 사실은 도구 밖(orchestrator)에 있고 여기엔 전달 경로가 없다 —
    # 그것이 곧 계약이다. 아래 상수는 "이 시나리오"를 문서화하는 용도.
    assert VLLM_SESSION_CONFIG["api_key"] == ""
    _run(handler, query="배포 절차")
    assert rag_calls[0]["api_key"] == "sk-gateway"


def test_user_vendor_key_never_reaches_rag(monkeypatch, rag_calls):
    """OpenAI 사용자 키는 사내 게이트웨이로 나가지 않는다 — LLM 실행의 누출 방지와 같은 방향."""
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "sk-gateway")
    handler = _handler_of(knowledge._make_knowledge_tool(registry.KNOWLEDGE[0]))
    _run(handler, query="무엇이든")
    assert rag_calls[0]["api_key"] == "sk-gateway"
    assert rag_calls[0]["api_key"] != OPENAI_SESSION_CONFIG["api_key"]


def test_key_is_read_at_call_time_not_at_build_time(monkeypatch, rag_calls):
    """도구를 만든 뒤 키가 바뀌면 **다음 호출부터** 새 키를 쓴다.

    ⚠ 판별력: 키를 도구 생성 시점에 굳히는 구현이면 두 번째 호출에서 옛 키가 나와 실패한다.
    """
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "sk-first")
    spec = registry.KNOWLEDGE[0]
    handler = _handler_of(knowledge._make_knowledge_tool(spec))

    _run(handler, query="무엇이든")
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "sk-second")
    _run(handler, query="무엇이든")

    assert [c["api_key"] for c in rag_calls] == ["sk-first", "sk-second"]
    assert rag_calls[0]["fn"] == spec.rag_fn
    assert rag_calls[0]["query"] == "무엇이든"
    # 기존 extra_kwargs(top_k 등)가 사라지지 않았는지도 함께 고정한다.
    for key, value in spec.extra_kwargs.items():
        assert rag_calls[0][key] == value


def test_build_knowledge_server_takes_no_session():
    """서버 빌더는 세션을 받지 않는다 — 세션 의존이 다시 생기면 키 출처가 흔들린 것이다."""
    import inspect
    assert list(inspect.signature(knowledge.build_knowledge_server).parameters) == []
