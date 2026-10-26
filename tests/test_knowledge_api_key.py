"""knowledge 도구가 rag에 넘기는 **API Key의 출처·순서·시점**을 고정한다 (ADR-0016, ADR-0012 대체).

## 왜 테스트인가

문서 RAG의 임베딩·리랭커는 원격 **게이트웨이**(`EMBEDDING_URL`·`RERANKER_URL`)를 부른다. 그 자격증명은
① 클라가 현재 프로바이더와 무관하게 실어 보내는 저장 키(`provider_config["rag_api_key"]`, 클라 v1.2.2+),
② 구버전 클라 호환으로 현재 프로바이더 키(`provider_config["api_key"]`), ③ 둘 다 없으면 서버 `.env`의
게이트웨이 키(`config.LITELLM_PROXY_KEY`) 순이다. 한 단계만 있던 두 시기가 각각 사고를 냈다:

- **②만**(ADR-0012, 2026-09-16 ~ 2026-10-23): 실운영 게이트웨이가 공용 키 `DEEPASSIST_LITELLM_KEY`(=dummy)를
  거부해 임베딩이 401 — 사용자가 패널에 넣은 키는 무시됐다. 전원에게 문서 검색이 죽었다.
- **①만**(2026-08-26 ~ 09-16): vLLM(`needs_api_key=False`)은 패널에 키 입력란이 없어 `api_key=''`로 오고,
  rag_search는 "설정 패널에서 API Key를 입력하세요"만 돌려줬다 — **실행 불가능한 지시**.

둘 다 단일 프로바이더 테스트만으로는 통과한다. 그래서 두 분기를 여기서 함께 고정한다.

⚠ 음성 대조(2026-10-23): ①을 넣기 전 코드(`_rag_api_key()`가 무인자·게이트웨이 키만)에 이 파일을 돌리면
  `test_client_key_wins`·`test_key_follows_provider_config_between_turns`가 실패하고 시그니처 테스트가 TypeError로
  죽는다(`memory/trouble_shootings/rag.md` 해당 항목).
"""

from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace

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


def _session(provider_config):
    """`Session`에서 knowledge가 보는 것은 `provider_config` 하나다 — 그만 흉내 낸다."""
    return SimpleNamespace(provider_config=provider_config)


# ── 클라가 user_message에 동봉하는 provider_config를 그대로 흉내 낸다 ──
# vLLM: 설정 패널에 키 입력란이 없으므로 키체인 칸이 비어 `api_key=''`로 온다.
# 클라 v1.2.2+는 rag_api_key(현재 프로바이더 키 → 없으면 저장된 키)를 함께 싣는다. 구버전 클라는 그 필드가 없다.
VLLM_SESSION_CONFIG = {"provider": "vLLM", "model": "vllm-glm-5.3-flash", "api_key": ""}
OPENAI_SESSION_CONFIG = {"provider": "OpenAI", "model": "GLM-5.3", "api_key": "sk-user-key"}
VLLM_WITH_SAVED_KEY = {**VLLM_SESSION_CONFIG, "rag_api_key": "sk-saved-under-openai"}
OPENAI_NEW_CLIENT = {**OPENAI_SESSION_CONFIG, "rag_api_key": "sk-user-key"}


def test_vllm_with_saved_key_uses_it(monkeypatch):
    """**사용자 요구(2026-10-23)** — vLLM을 골라도 OpenAI 칸에 저장해 둔 키가 있으면 그 키로 문서 검색한다."""
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "dummy")
    key, source = knowledge._rag_api_key(_session(VLLM_WITH_SAVED_KEY))
    assert (key, source) == ("sk-saved-under-openai", knowledge.RAG_KEY_SOURCE_CLIENT)


def test_rag_api_key_outranks_api_key(monkeypatch):
    """두 필드가 다르면 `rag_api_key`가 이긴다 — 클라가 RAG용으로 고른 값이 그 필드다."""
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "dummy")
    cfg = {**OPENAI_SESSION_CONFIG, "rag_api_key": "sk-rag"}
    assert knowledge._rag_api_key(_session(cfg))[0] == "sk-rag"


def test_old_client_without_rag_field_still_uses_api_key(monkeypatch):
    """구버전 클라(`rag_api_key` 없음)는 현재 프로바이더 키로 — 필드는 추가만, 종전 동작 유지."""
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "dummy")
    assert "rag_api_key" not in OPENAI_SESSION_CONFIG
    assert knowledge._rag_api_key(_session(OPENAI_SESSION_CONFIG))[0] == "sk-user-key"


def test_non_string_rag_api_key_is_ignored(monkeypatch):
    """클라 페이로드는 신뢰 경계 밖 — 문자열이 아니면 없는 것으로 본다."""
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "sk-gateway")
    assert knowledge._rag_api_key(_session({"api_key": "", "rag_api_key": 42}))[0] == "sk-gateway"


def test_client_key_wins(monkeypatch):
    """**신고된 케이스(2026-10-23)** — 패널에 키를 넣었으면 그 키가 rag로 간다. 게이트웨이 키가 아니다."""
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "dummy")
    key, source = knowledge._rag_api_key(_session(OPENAI_SESSION_CONFIG))
    assert (key, source) == ("sk-user-key", knowledge.RAG_KEY_SOURCE_CLIENT)


def test_vllm_session_falls_back_to_gateway_key(monkeypatch):
    """**ADR-0012의 신고 케이스** — vLLM(패널에 입력란 없음)은 게이트웨이 키로 받는다. 빈 키가 가면 안 된다."""
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "sk-gateway")
    assert VLLM_SESSION_CONFIG["api_key"] == ""
    key, source = knowledge._rag_api_key(_session(VLLM_SESSION_CONFIG))
    assert (key, source) == ("sk-gateway", knowledge.RAG_KEY_SOURCE_GATEWAY)


@pytest.mark.parametrize("provider_config", [{}, {"api_key": "   "}, {"api_key": "", "rag_api_key": "  "}, None])
def test_blank_or_missing_client_key_counts_as_absent(monkeypatch, provider_config):
    """공백·키 없음·provider_config 자체가 없음 — 전부 '없음'으로 보고 게이트웨이 키로 간다."""
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "sk-gateway")
    assert knowledge._rag_api_key(_session(provider_config))[0] == "sk-gateway"


def test_env_vendor_key_is_not_a_fallback(monkeypatch):
    """`.env`의 벤더 키(`OPENAI_API_KEY`)는 rag 폴백이 아니다 — `llm_registry.resolve()`를 거치지 않는다.

    ⚠ 판별력: `resolve()`로 바꾸면 env 벤더 키가 rag로 흘러 이 테스트가 실패한다.
    """
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "sk-gateway")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-operator-vendor")
    key, _ = knowledge._rag_api_key(_session(VLLM_SESSION_CONFIG))
    assert key == "sk-gateway"


def test_handler_passes_key_and_source(monkeypatch, rag_calls):
    """핸들러는 rag에 `api_key`를, 로그용으로 `key_source`를 함께 넘긴다 — 나머지 인자는 종전대로."""
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "sk-gateway")
    spec = registry.KNOWLEDGE[0]
    handler = _handler_of(knowledge._make_knowledge_tool(spec, _session(OPENAI_SESSION_CONFIG)))
    _run(handler, query="배포 절차")
    call = rag_calls[0]
    assert call["api_key"] == "sk-user-key"
    assert call["key_source"] == knowledge.RAG_KEY_SOURCE_CLIENT
    assert call["fn"] == spec.rag_fn
    assert call["query"] == "배포 절차"
    for key, value in spec.extra_kwargs.items():
        assert call[key] == value


def test_key_source_is_not_forwarded_to_rag(monkeypatch):
    """`key_source`는 로그 라벨이다 — `_call_sync`가 떼어내고 rag 함수에는 넘기지 않는다."""
    seen: dict = {}

    def fake_fn(**kwargs):
        seen.update(kwargs)
        return "결과"

    monkeypatch.setattr(knowledge, "_rag", lambda: (SimpleNamespace(search_knowledge=fake_fn), ""))
    knowledge._call_sync("search_knowledge", key_source="client", api_key="k", query="q")
    assert seen == {"api_key": "k", "query": "q"}


def test_key_follows_provider_config_between_turns(monkeypatch, rag_calls):
    """`provider_config`는 `user_message`마다 갱신된다 — 도구는 **호출 시점**의 값을 본다.

    ⚠ 판별력: 키를 도구 생성 시점에 굳히는 구현이면 두 번째 호출에서 옛 키가 나와 실패한다.
    """
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "sk-gateway")
    session = _session(dict(VLLM_SESSION_CONFIG))
    handler = _handler_of(knowledge._make_knowledge_tool(registry.KNOWLEDGE[0], session))

    _run(handler, query="무엇이든")
    session.provider_config = dict(OPENAI_SESSION_CONFIG)
    _run(handler, query="무엇이든")
    session.provider_config = dict(VLLM_SESSION_CONFIG)
    monkeypatch.setattr(config, "LITELLM_PROXY_KEY", "sk-gateway-rotated")
    _run(handler, query="무엇이든")

    assert [c["api_key"] for c in rag_calls] == ["sk-gateway", "sk-user-key", "sk-gateway-rotated"]


def test_build_knowledge_server_takes_the_session():
    """서버 빌더는 세션을 받는다 — 1순위 키가 그 세션 사용자의 패널 입력값이라서(ADR-0016).

    orchestrator `_build_options`가 `build_knowledge_server(session)`으로 부른다 — 인자가 바뀌면 함께.
    """
    assert list(inspect.signature(knowledge.build_knowledge_server).parameters) == ["session"]


# ── 실패 로그: rag가 **문자열로** 돌려주는 실패에도 키 출처가 남는다 (2026-10-23) ──
#
# `rag.search.search_knowledge`는 예외를 던지지 않고 `❌ …` 안내를 돌려준다 — 임베딩 401도 그렇다. 예전 `_call_sync`는
# 예외 경로에서만 키 출처를 남겨, 실제 401에서는 WARNING이 **0건**이었다(실측). 이제 rag는 실패 사유를 반환값의
# `error`에 싣고(`SearchText`), `_call_sync`가 그것을 본다.
# 음성 대조(2026-10-23): `_call_sync`의 `error` 분기를 지우면 `test_string_failure_logs_key_source`가,
# `rag/search.py`의 `SearchText` 반환을 되돌리면 `test_rag_search_failure_carries_error`가 실패한다.

class _Failed(str):
    """rag `SearchText`의 덕타이핑 — rag(langchain)를 import하지 않고 `_call_sync`만 본다."""
    def __new__(cls, text, error):
        obj = super().__new__(cls, text)
        obj.error = error
        return obj


KEY = "sk-user-0123456789"


def _rag_returning(monkeypatch, output):
    monkeypatch.setattr(knowledge, "_rag", lambda: (SimpleNamespace(search_knowledge=lambda **kw: output), ""))


def test_string_failure_logs_key_source(monkeypatch, caplog):
    _rag_returning(monkeypatch, _Failed("❌ 문서 검색 중 오류가 발생했습니다: 401",
                                        f"AuthenticationError: Error code: 401 - invalid key {KEY}"))
    with caplog.at_level("WARNING", logger=knowledge.logger.name):
        out = knowledge._call_sync("search_knowledge", key_source="client", api_key=KEY, query="q")
    assert out["content"][0]["text"].startswith("❌ 문서 검색 중 오류")
    (rec,) = [r for r in caplog.records if r.levelname == "WARNING"]
    assert "키 출처=client" in rec.getMessage() and "401" in rec.getMessage()
    assert KEY not in rec.getMessage(), "로그에 키 원문이 남았다"


def test_success_and_plain_strings_stay_quiet(monkeypatch, caplog):
    """`error`가 없는 반환(정상 결과·구버전 rag의 plain str)에는 경고를 내지 않는다."""
    for output in (_Failed("[결과 1] …", None), "❌ 구축된 Knowledge DB가 없습니다."):
        _rag_returning(monkeypatch, output)
        with caplog.at_level("WARNING", logger=knowledge.logger.name):
            knowledge._call_sync("search_knowledge", key_source="gateway", api_key=KEY, query="q")
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_exception_log_scrubs_key(monkeypatch, caplog):
    def boom(**kw):
        raise RuntimeError(f"401 for key {KEY}")
    monkeypatch.setattr(knowledge, "_rag", lambda: (SimpleNamespace(search_knowledge=boom), ""))
    with caplog.at_level("WARNING", logger=knowledge.logger.name):
        knowledge._call_sync("search_knowledge", key_source="gateway", api_key=KEY, query="q")
    (rec,) = [r for r in caplog.records if r.levelname == "WARNING"]
    assert "키 출처=gateway" in rec.getMessage() and KEY not in rec.getMessage()


def test_rag_search_failure_carries_error(monkeypatch, caplog, tmp_path):
    """실제 `rag.search` — 검색 중 예외는 `error`가 찬 `SearchText`로, `search_knowledge_docs`는 WARNING과 `[]`로 끝난다.

    langchain이 없는 환경에서는 건너뛴다(rag.search가 top-level에서 langchain_core를 import한다).
    """
    pytest.importorskip("langchain_core")
    from rag import search as rs

    monkeypatch.setattr(rs, "_list_all_dbs", lambda: [{"path": str(tmp_path)}])
    monkeypatch.setattr(rs, "_match_dbs_by_query", lambda q, dbs: dbs)

    def boom(path, query, top_k):
        raise RuntimeError("Error code: 401 - invalid key")
    monkeypatch.setattr(rs, "_load_and_search", boom)
    from rag import config as rc
    monkeypatch.setattr(rc.Config, "problem", lambda self: None)

    out = rs.search_knowledge("q", api_key=KEY)
    assert isinstance(out, str) and out.startswith("❌ 문서 검색 중 오류")
    assert out.error == "RuntimeError: Error code: 401 - invalid key"

    with caplog.at_level("WARNING", logger=rs.logger.name):
        assert rs.search_knowledge_docs("q", api_key=KEY) == []
    assert any("401" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")

    monkeypatch.undo()
    missing = rs.search_knowledge("q", api_key="")
    assert missing.startswith("❌") and missing.error
