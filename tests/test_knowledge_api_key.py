"""knowledge 도구가 rag에 넘기는 **API Key의 출처와 시점**을 고정한다.

## 왜 테스트인가

문서 RAG의 임베딩·리랭커는 이제 원격 엔드포인트라 API Key가 필요하고, 그 키는 사용자마다
다른 **설정 패널 입력값**이다. 두 가지가 조용히 어긋날 수 있다:

1. **출처** — 키를 `session.provider_config`에서 직접 꺼내면 "클라 입력 > `.env`" 규칙이
   `llm/base.py`의 `resolve()`와 별개로 한 벌 더 생긴다(ADR-0005가 없애려던 바로 그 상태).
2. **시점** — 도구를 만들 때 키를 굳히면, 사용자가 턴 중간에 키를 바꿔도 서버 재기동 전까지
   옛 키로 검색이 나간다. 오류가 나지 않아 알아채지 못한다.

둘 다 단일 사용자·단일 턴 테스트는 통과한다. 그래서 여기서 고정한다.
"""

from __future__ import annotations

from types import SimpleNamespace

from deepassist.tools import knowledge


def test_api_key_comes_from_the_shared_resolver():
    """클라가 보낸 키가 그대로 나온다 — 별도 해석 경로를 만들지 않는다."""
    session = SimpleNamespace(provider_config={"provider": "OpenAI", "api_key": "sk-client"})
    assert knowledge._session_api_key(session) == "sk-client"


def test_api_key_is_read_at_call_time_not_at_build_time():
    """세션이 키를 바꾸면 **다음 호출부터** 새 키를 쓴다."""
    session = SimpleNamespace(provider_config={"provider": "OpenAI", "api_key": "sk-old"})
    assert knowledge._session_api_key(session) == "sk-old"

    session.provider_config = {"provider": "OpenAI", "api_key": "sk-new"}
    assert knowledge._session_api_key(session) == "sk-new"


def test_no_session_yields_empty_key():
    """세션 없이 만든 서버(테스트·CLI 경로)는 키가 없다 — rag가 안내 문자열을 돌려준다."""
    assert knowledge._session_api_key(None) == ""


def test_missing_provider_config_does_not_raise():
    """구버전 클라가 provider_config를 안 보내도 도구가 죽지 않는다."""
    assert isinstance(knowledge._session_api_key(SimpleNamespace()), str)


def _handler_of(built):
    """`tool()`이 돌려주는 것에서 실제 핸들러를 꺼낸다.

    conftest의 SDK 스텁은 함수를 그대로 돌려주고, 실제 SDK는 핸들러를 감싼 객체를 돌려준다.
    둘 다에서 돌아야 한다(스텁에서만 도는 테스트는 서버 환경을 검증하지 못한다).
    """
    return getattr(built, "handler", built)


def test_handler_passes_the_session_key_to_rag(monkeypatch):
    """도구 핸들러가 **호출 시점의** 세션 키를 rag에 넘긴다.

    ⚠ 판별력: 키를 도구 생성 시점에 굳히는 구현이면 두 번째 호출에서 옛 키가 나와 실패한다.
      (`_session_api_key`만 직접 부르는 테스트로는 이 실수를 잡지 못한다 — 클로저가 무엇을
      붙들었는지가 쟁점이라서다.)
    """
    import asyncio

    from deepassist.tools import registry

    calls: list[dict] = []

    async def _fake_call(fn_name, **kwargs):
        calls.append({"fn": fn_name, **kwargs})
        return {"content": []}

    monkeypatch.setattr(knowledge, "_call", _fake_call)

    session = SimpleNamespace(provider_config={"provider": "OpenAI", "api_key": "sk-first"})
    spec = registry.KNOWLEDGE[0]
    handler = _handler_of(knowledge._make_knowledge_tool(spec, session))

    asyncio.run(handler({"query": "무엇이든"}))
    session.provider_config = {"provider": "OpenAI", "api_key": "sk-second"}
    asyncio.run(handler({"query": "무엇이든"}))

    assert [c["api_key"] for c in calls] == ["sk-first", "sk-second"]
    assert calls[0]["fn"] == spec.rag_fn
    assert calls[0]["query"] == "무엇이든"
    # 기존 extra_kwargs(top_k 등)가 사라지지 않았는지도 함께 고정한다.
    for key, value in spec.extra_kwargs.items():
        assert calls[0][key] == value
