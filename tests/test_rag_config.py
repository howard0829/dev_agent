"""RAG 임베딩·리랭커 접속 정보가 **호출 단위로 격리되는가**.

## 왜 테스트인가

임베딩·리랭커가 Ollama/로컬 CrossEncoder에서 **OpenAI 호환 원격 엔드포인트**로 바뀌면서
API Key가 생겼다. 그런데 `rag/search.py`의 `_rag_cache`는 FAISS 인덱스를 재로드하지 않으려고
RAG 인스턴스를 **프로세스 전역에** 담아 두고, 그 인스턴스가 임베딩 객체를 붙들고 있다.

여기에 키를 구워 넣으면 먼저 접속한 사용자의 키로 다음 사용자의 질의가 임베딩된다 —
**조용히**(검색은 정상 동작하고 과금만 남의 계정으로 나간다). 그리고 이 사고는
**단일 클라이언트 테스트를 100% 통과한다.** 그래서 여기서 두 스레드를 동시에 활성 구간에
넣고 확인한다.

⚠ 판별력 확인(음성 대조)은 `test_negative_control_...`이 한다 — 같은 시나리오를
  "모듈 전역 한 벌" 구현에 돌려 **실제로 실패하는지** 먼저 보인다. 그게 없으면 아래
  통과들은 무의미하다(이 리포에 가짜 통과 전례가 있다).

## 왜 파일을 직접 로드하는가

`import rag.config`는 `rag/__init__.py`를 거쳐 langchain·faiss를 끌어온다. 이 테스트가
검증하는 것은 **설정 계약**이라 그 무게가 필요 없고, `requirements-dev.txt`만 깔린 환경에서도
돌아야 한다. `rag/config.py`가 표준 라이브러리 + python-dotenv에만 의존한다는 것 자체가
지켜야 할 성질이므로, 파일 단위 로드가 그 성질까지 함께 고정한다.
"""

from __future__ import annotations

import importlib.util
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent


def _load_isolated(name: str, relpath: str):
    """패키지 __init__을 거치지 않고 모듈 파일 하나만 로드한다."""
    spec = importlib.util.spec_from_file_location(name, _ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cfgmod = _load_isolated("rag_config_isolated", "rag/config.py")


@pytest.fixture
def env(monkeypatch):
    """엔드포인트 `.env` 값을 고정한다 — 실행 환경의 `.env`에 좌우되지 않도록."""
    monkeypatch.setattr(cfgmod, "EMBEDDING_URL", "http://gw:4000/v1")
    monkeypatch.setattr(cfgmod, "EMBEDDING_MODEL", "bge-m3")
    monkeypatch.setattr(cfgmod, "RERANKER_URL", "http://gw:4000/v1/rerank")
    monkeypatch.setattr(cfgmod, "RERANKER_MODEL", "bge-reranker-v2-m3")
    return cfgmod


# ══════════════════════════════════════════════════════════════
# 키 규칙 — 폴백 없음
# ══════════════════════════════════════════════════════════════

def test_api_key_comes_only_from_caller(env):
    """키는 **호출자가 준 것만** 쓴다. 엔드포인트·모델은 서버 `.env`."""
    cfg = env.load_config("sk-from-ui")
    assert cfg.openai_api_key == "sk-from-ui"
    assert cfg.embedding_url == "http://gw:4000/v1"
    assert cfg.embedding_model == "bge-m3"
    assert cfg.problem() == ""


def test_missing_key_is_reported_not_silently_defaulted(env, monkeypatch):
    """`.env`에 어떤 키를 심어 두어도 폴백하지 않는다.

    다중 사용자 서버에서 공용 키를 깔면 전원이 소유자 예산을 쓴다. 그래서 폴백을
    두지 않았고, 이 테스트가 그 결정을 고정한다 — 나중에 "편의를 위해" 되살아나기 쉬운
    종류의 결정이라서다.
    """
    for name in ("RAG_API_KEY", "OPENAI_API_KEY", "EMBEDDING_API_KEY"):
        monkeypatch.setenv(name, "sk-should-not-be-used")
    cfg = env.load_config("")
    assert cfg.openai_api_key == ""
    assert "API Key" in cfg.problem()


def test_problem_reports_the_first_missing_piece(env, monkeypatch):
    """무엇이 비었는지 **구체적으로** 말한다 — "검색 실패"만으로는 진단이 안 된다."""
    monkeypatch.setattr(cfgmod, "EMBEDDING_URL", "")
    assert "EMBEDDING_URL" in env.load_config("sk-x").problem()

    monkeypatch.setattr(cfgmod, "EMBEDDING_URL", "http://gw:4000/v1")
    monkeypatch.setattr(cfgmod, "EMBEDDING_MODEL", "")
    assert "EMBEDDING_MODEL" in env.load_config("sk-x").problem()


def test_whitespace_only_key_counts_as_missing(env):
    assert env.load_config("   ").problem() != ""


# ══════════════════════════════════════════════════════════════
# 리랭커 — 설정 여부로 켜고 끈다(패키지 설치 여부가 아니라)
# ══════════════════════════════════════════════════════════════

def test_reranker_enabled_requires_url_model_and_key(env, monkeypatch):
    assert env.reranker_enabled(env.load_config("sk-x")) is True
    assert env.reranker_enabled(env.load_config("")) is False

    monkeypatch.setattr(cfgmod, "RERANKER_URL", "")
    assert env.reranker_enabled(env.load_config("sk-x")) is False


def test_disabled_reranker_is_silent(env, monkeypatch):
    """리랭커 비활성은 **기본 상태**다(2026-10-05) — 기동 로그에 아무 말도 남기지 않는다.

    종전엔 "켜 두는 것이 기본"이라 꺼진 상태를 WARNING으로 알렸다. 운영 결정으로 기본을 뒤집고
    고지 자체를 없앴다 — 이 테스트는 그 결정이 되돌아가지 않게 고정한다.
    """
    monkeypatch.setattr(cfgmod, "RERANKER_URL", "")
    assert env._startup_warnings() == []
    assert not hasattr(env, "_startup_notice")


def test_enabled_reranker_is_silent(env):
    """정상 설정(켜짐)에서도 아무 말도 하지 않는다."""
    assert env._startup_warnings() == []


def test_legacy_reranker_path_is_called_out(env, monkeypatch):
    """옛 `.env`(로컬 모델 경로)가 남아 있으면 400/404 나기 전에 알려준다."""
    monkeypatch.setattr(cfgmod, "RERANKER_MODEL", "~/.deepassist/models/reranker")
    assert any("경로처럼 보입니다" in w for w in env._startup_warnings())


def test_reranker_off_does_not_break_embedding(env, monkeypatch):
    """리랭커 미설정은 **정상 상태**다 — 검색은 그대로 돌아야 한다."""
    monkeypatch.setattr(cfgmod, "RERANKER_URL", "")
    monkeypatch.setattr(cfgmod, "RERANKER_MODEL", "")
    cfg = env.load_config("sk-x")
    assert cfg.problem() == ""
    assert env.reranker_enabled(cfg) is False


# ══════════════════════════════════════════════════════════════
# 호출 단위 격리 (다중 사용자)
# ══════════════════════════════════════════════════════════════

def _race(activate, observe) -> dict:
    """두 스레드를 **동시에** 활성 구간 안에 넣고, 각자 관측한 값을 돌려준다.

    Barrier가 **둘** 필요하다:
      ① 둘 다 활성화를 마친 뒤에 읽기 시작한다.
      ② 둘 다 읽기를 마친 뒤에 활성 구간을 빠져나간다.

    ②가 없으면 전역 구현도 통과한다 — 먼저 깨어난 스레드가 값을 되돌려 놓고 나가버려서
    나중 스레드가 "자기 값"을 보기 때문이다(실제로 이 테스트를 처음 썼을 때 그렇게
    가짜 통과했다). 읽기 구간을 겹치게 만들어야 판별력이 생긴다.
    """
    keys = ["sk-A", "sk-B"]
    entered = threading.Barrier(len(keys))
    observed = threading.Barrier(len(keys))
    seen: dict = {}

    def body(key: str):
        with activate(key):
            entered.wait(timeout=5)
            seen[key] = observe()
            observed.wait(timeout=5)

    threads = [threading.Thread(target=body, args=(k,)) for k in keys]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    return seen


def test_concurrent_sessions_do_not_share_a_key(env):
    """서로 다른 키를 가진 두 세션이 동시에 검색해도 섞이지 않는다."""
    @contextmanager
    def activate(key: str):
        with env.use_config(env.load_config(key)):
            yield

    seen = _race(activate, lambda: env.active_config().openai_api_key)
    assert seen == {"sk-A": "sk-A", "sk-B": "sk-B"}


def test_negative_control_module_global_fails_the_same_race(env):
    """**음성 대조** — "모듈 전역 한 벌" 구현은 위 시나리오에서 실제로 깨진다.

    이걸 보이지 않으면 위 통과가 "테스트가 무르다"인지 "구현이 맞다"인지 알 수 없다.
    """
    holder = {"value": ""}

    @contextmanager
    def activate_global(key: str):
        prev = holder["value"]
        holder["value"] = key          # ← 전역 한 벌: 나중에 설정한 쪽이 이긴다
        try:
            yield
        finally:
            holder["value"] = prev

    seen = _race(activate_global, lambda: holder["value"])
    assert seen != {"sk-A": "sk-A", "sk-B": "sk-B"}


def test_config_does_not_leak_outside_the_call(env):
    """블록을 벗어나면 키가 남지 않는다 — 다음 호출이 남의 키를 주워 쓰면 안 된다."""
    assert env.active_config().openai_api_key == ""
    with env.use_config(env.load_config("sk-A")):
        assert env.active_config().openai_api_key == "sk-A"
    assert env.active_config().openai_api_key == ""


def test_nested_activation_restores_the_outer_config(env):
    with env.use_config(env.load_config("sk-outer")):
        with env.use_config(env.load_config("sk-inner")):
            assert env.active_config().openai_api_key == "sk-inner"
        assert env.active_config().openai_api_key == "sk-outer"


def test_config_is_frozen(env):
    """활성화된 뒤 필드가 갈아끼워지면 호출 단위 격리가 무너진다."""
    cfg = env.load_config("sk-A")
    with pytest.raises(Exception):
        cfg.openai_api_key = "sk-B"      # type: ignore[misc]


# ══════════════════════════════════════════════════════════════
# 리랭커 응답 파싱 (langchain 설치 환경에서만)
# ══════════════════════════════════════════════════════════════

def _base_module():
    pytest.importorskip("langchain_core", reason="rag/base.py는 langchain에 의존한다")
    pytest.importorskip("langchain_community")
    pytest.importorskip("langchain_openai")
    import sys
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from rag import base
    return base


def _real_config():
    """`rag.base`가 실제로 쓰는 **바로 그** config 모듈.

    ⚠ 위쪽 `cfgmod`는 패키지를 거치지 않고 파일만 로드한 **별개의 모듈 객체**다.
      ContextVar도 예외 클래스도 다르므로, base를 검증할 때 `cfgmod.use_config()`를 쓰면
      `base`는 활성 Config를 보지 못한다 — 리랭커가 꺼진 것처럼 동작해 **테스트가 거짓으로
      통과**한다(실제로 처음 작성했을 때 그랬다). base 관련 테스트는 반드시 이쪽을 쓴다.
    """
    _base_module()                      # importorskip + sys.path 보정
    from rag import config as real_cfg
    return real_cfg


def _stub_rerank(monkeypatch, base, payload, status=200, text=""):
    """리랭커 HTTP를 스텁으로 갈아끼운다. 네트워크 없이 응답 처리만 검증한다."""
    import types

    class _Resp:
        status_code = status

        def __init__(self):
            self.text = text

        def json(self):
            return payload

    class _Session:
        def post(self, *a, **k):
            return _Resp()

        def close(self):
            pass

    monkeypatch.setattr(base, "requests", types.SimpleNamespace(Session=_Session))


def _docs(base, letters):
    from langchain_core.documents import Document
    return [Document(page_content=c, metadata={}) for c in letters]


def _rerank_cfg():
    rc = _real_config()
    return rc.Config(openai_api_key="sk-x", embedding_url="http://gw/v1",
                     embedding_model="m", reranker_url="http://gw/v1/rerank",
                     reranker_model="rr")


def test_rerank_response_maps_back_to_original_order():
    """게이트웨이가 돌려준 index를 **원본 문서 순서**로 되돌린다.

    여기가 어긋나면 검색 결과가 조용히 엉뚱한 문서를 가리킨다 — 오류도 나지 않는다.
    """
    base = _base_module()
    payload = {"results": [{"index": 2, "relevance_score": 0.1},
                           {"index": 0, "relevance_score": 0.9}]}
    assert base._parse_rerank_results(payload, 3) == [(0, 0.9), (2, 0.1)]


def test_rerank_response_tolerates_alternate_field_names():
    base = _base_module()
    payload = {"data": [{"index": 1, "score": 0.5}]}
    assert base._parse_rerank_results(payload, 2) == [(1, 0.5)]


def test_rerank_response_drops_out_of_range_index():
    """잘못된 index가 IndexError로 검색 전체를 죽이면 "리랭킹 실패"가 "검색 실패"가 된다."""
    base = _base_module()
    payload = {"results": [{"index": 9, "relevance_score": 0.9},
                           {"index": 1, "relevance_score": 0.2}]}
    assert base._parse_rerank_results(payload, 2) == [(1, 0.2)]


def test_rerank_response_without_results_raises():
    """형태가 다르면 **예외로 올린다** — 호출자가 경고를 남기고 원본 순서로 폴백한다.
    조용히 빈 리스트를 돌려주면 "리랭커가 꺼져 있음"과 구분되지 않는다.
    """
    base = _base_module()
    with pytest.raises(ValueError):
        base._parse_rerank_results({"detail": "not found"}, 2)


# ══════════════════════════════════════════════════════════════
# DB 구축 — 키가 없으면 **일하기 전에** 거절한다
# ══════════════════════════════════════════════════════════════

def _search_module():
    pytest.importorskip("langchain_core", reason="rag/search.py는 langchain에 의존한다")
    pytest.importorskip("langchain_openai")
    pytest.importorskip("faiss")
    import sys
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from rag import search
    return search


def test_build_refuses_without_a_key_before_doing_work(tmp_path):
    """키가 없으면 청킹·임베딩을 시작하지 않고 즉시 안내를 돌려준다.

    문서를 다 청킹한 뒤에 인증 실패로 죽으면 사용자가 그 시간을 통째로 버린다.
    디스크에 반쯤 만들어진 DB가 남지 않는 것도 함께 확인한다.
    """
    search = _search_module()
    source = tmp_path / "doc.md"
    source.write_text("# 제목\n\n본문입니다.\n", encoding="utf-8")
    db_path = tmp_path / "db"

    result = search.build_knowledge_db(str(source), db_path=str(db_path), api_key="")

    assert result.startswith("❌") and "API Key" in result
    assert not (db_path / "faiss_index").exists()
    assert not (db_path / "bm25_retriever.pkl").exists()


# ══════════════════════════════════════════════════════════════
# 리랭커 응답 이상 케이스 — 결과 리스트가 조용히 망가지지 않는가
#
# 아래 세 가지는 종전 CrossEncoder 구현에서는 **일어날 수 없던** 일이다(로컬 추론이라
# 응답 형태가 고정). 원격 게이트웨이로 바뀌면서 새로 생긴 경로라, 실측으로 확인한 뒤
# 여기에 고정한다 — 셋 다 오류 없이 **검색 품질만 조용히 떨어뜨린다.**
# ══════════════════════════════════════════════════════════════

def test_rerank_response_coerces_numeric_strings():
    """index/score가 문자열로 와도 버리지 않는다 — 버리면 그만큼 결과가 줄어든다."""
    base = _base_module()
    payload = {"results": [{"index": "1", "relevance_score": "0.9"}]}
    assert base._parse_rerank_results(payload, 2) == [(1, 0.9)]


def test_rerank_never_returns_the_same_document_twice(monkeypatch):
    """같은 index를 두 번 돌려주는 게이트웨이가 있어도 결과에 중복이 없다."""
    base = _base_module()
    _stub_rerank(monkeypatch, base, {"results": [
        {"index": 0, "relevance_score": 0.9},
        {"index": 0, "relevance_score": 0.8},
        {"index": 2, "relevance_score": 0.7},
    ]})
    with _real_config().use_config(_rerank_cfg()):
        out = base.rerank_documents("q", _docs(base, "ABCD"), 3)
    contents = [d.page_content for d in out]
    assert len(contents) == len(set(contents)) == 3


def test_rerank_backfills_when_gateway_returns_fewer(monkeypatch):
    """요청한 top_k보다 적게 오면 원본 순서로 채운다.

    조용히 짧은 결과를 내면 검색 품질만 떨어지고 아무도 알아채지 못한다
    (리랭커를 끈 경로는 top_k개를 채워 주므로 동작이 갈리기도 한다).
    """
    base = _base_module()
    _stub_rerank(monkeypatch, base, {"results": [{"index": 1, "relevance_score": 0.9}]})
    with _real_config().use_config(_rerank_cfg()):
        out = base.rerank_documents("q", _docs(base, "ABCD"), 3)
    assert [d.page_content for d in out] == ["B", "A", "C"]
    # 리랭커가 실제로 점수를 준 문서만 rerank_score를 갖는다(채운 것은 점수 없음).
    assert out[0].metadata.get("rerank_score") == 0.9
    assert "rerank_score" not in out[1].metadata


def test_backfilled_documents_drop_a_stale_score(monkeypatch):
    """채워 넣은 문서에 **이전 질의의 점수**가 남아 있으면 안 된다.

    BM25 리트리버는 같은 Document 객체를 질의마다 재사용한다. 남아 있으면 이번 질의가
    점수를 매기지 않은 문서가 "리랭커가 고른 문서"처럼 보인다.
    """
    base = _base_module()
    _stub_rerank(monkeypatch, base, {"results": [{"index": 1, "relevance_score": 0.9}]})
    docs = _docs(base, "ABCD")
    docs[0].metadata["rerank_score"] = 0.42        # 이전 질의의 잔재
    with _real_config().use_config(_rerank_cfg()):
        out = base.rerank_documents("q", docs, 3)
    assert [d.page_content for d in out] == ["B", "A", "C"]
    assert "rerank_score" not in out[1].metadata


def test_rerank_http_error_falls_back_to_original_order(monkeypatch):
    """인증 실패·5xx에도 검색은 계속된다 — 리랭킹만 건너뛴다."""
    base = _base_module()
    _stub_rerank(monkeypatch, base, None, status=401, text="unauthorized")
    with _real_config().use_config(_rerank_cfg()):
        out = base.rerank_documents("q", _docs(base, "ABCD"), 2)
    assert [d.page_content for d in out] == ["A", "B"]
    assert all("rerank_score" not in d.metadata for d in out)


def test_rerank_skipped_entirely_when_not_configured(monkeypatch):
    """`.env`에 리랭커가 없으면 왕복하지 않는다(설정 누락은 정상 상태)."""
    base = _base_module()

    def _boom(*a, **k):
        raise AssertionError("리랭커 미설정인데 HTTP를 호출했다")

    import types
    monkeypatch.setattr(base, "requests", types.SimpleNamespace(Session=_boom))
    cfg = _real_config().Config(openai_api_key="sk-x", embedding_url="http://gw/v1",
                        embedding_model="m")
    with _real_config().use_config(cfg):
        out = base.rerank_documents("q", _docs(base, "ABCD"), 2)
    assert [d.page_content for d in out] == ["A", "B"]


def test_runtime_embeddings_holds_no_credential(monkeypatch):
    """캐시되는 임베딩 객체에 키가 남지 않고, 호출마다 활성 Config를 쓴다."""
    base = _base_module()
    made: list = []

    class _FakeEmb:
        def __init__(self, **kw):
            made.append(kw)

        def embed_query(self, text):
            return [0.0]

    monkeypatch.setattr(base, "OpenAIEmbeddings", _FakeEmb)
    proxy = base._RuntimeEmbeddings()          # `_rag_cache`에 담기는 그 객체
    assert not any("key" in name.lower() for name in vars(proxy))

    for key in ("sk-A", "sk-B"):
        with _real_config().use_config(_real_config().Config(openai_api_key=key,
                                             embedding_url="http://gw/v1",
                                             embedding_model="m")):
            proxy.embed_query("질문")

    assert [m["api_key"] for m in made] == ["sk-A", "sk-B"]
    # OpenAI 호환 서버가 토큰 ID 배열을 거부하는 경우가 있어 두 플래그를 끈다.
    assert made[0]["check_embedding_ctx_length"] is False
    assert made[0]["tiktoken_enabled"] is False


def test_runtime_embeddings_refuses_without_a_key():
    """키가 없으면 빈 벡터를 조용히 돌려주지 않고 예외로 올린다."""
    base = _base_module()
    proxy = base._RuntimeEmbeddings()
    with _real_config().use_config(_real_config().Config(embedding_url="http://gw/v1", embedding_model="m")):
        with pytest.raises(_real_config().RagConfigError):
            proxy.embed_query("질문")


def test_repr_masks_the_api_key(env):
    """로그·예외에 자격증명이 새지 않는다.

    dataclass 기본 repr는 키를 그대로 찍는다. `logger.debug("%s", cfg)` 한 줄이면
    서버 로그에 키가 남는데, 그건 되돌릴 수 없다.
    """
    text = repr(env.load_config("sk-super-secret"))
    assert "sk-super-secret" not in text
    assert "***" in text
    # 진단에 필요한 나머지는 보인다 — 마스킹이 디버깅을 막으면 안 된다.
    assert "http://gw:4000/v1" in text and "bge-m3" in text


def test_repr_of_empty_key_is_not_masked_into_a_lie(env):
    """키가 아예 없을 때 `***`로 보이면 "설정됐는데 틀렸다"로 오진한다."""
    assert "***" not in repr(env.load_config(""))


# ══════════════════════════════════════════════════════════════
# top_k — SSOT 일치와 후보 수 전파
# ══════════════════════════════════════════════════════════════

def test_tool_top_k_matches_the_rag_default():
    """모델이 쓰는 도구의 top_k가 rag 기본값과 같은가.

    `deepassist/tools/registry.py`는 `rag.config`를 import할 수 없어(서버 부팅이 langchain
    설치에 묶인다) 값을 리터럴로 복제한다. 어긋나면 **모델이 쓰는 경로만** 다른 개수를
    받는데, CLI로 확인하면 정상으로 보여서 알아채기 어렵다.
    """
    from deepassist.tools import registry
    spec = next(t for t in registry.KNOWLEDGE if t.name == "rag_search")
    assert spec.extra_kwargs["top_k"] == cfgmod.DEFAULT_TOP_K


def test_set_k_reaches_both_retrievers():
    """후보 수(k)가 BM25와 **FAISS 양쪽**에 실제로 반영되는가.

    ⚠ 이 테스트가 잡는 것: 예전 `retrieve()`는 FAISS 쪽을
      `vector_store.override_search_kwargs = {...}` 로 설정했는데 **langchain에 없는 속성**이라
      아무 효과가 없었다. FAISS는 계속 8개만 가져왔고, 오류가 나지 않아 드러나지 않았다
      (리랭커에 들어가는 후보만 조용히 적어진다).
    """
    base = _base_module()

    class _FakeVS:
        def __init__(self):
            self.made = None

        def as_retriever(self, search_kwargs):
            self.made = types_simple(search_kwargs=dict(search_kwargs))
            return self.made

    import types as _t

    def types_simple(**kw):
        return _t.SimpleNamespace(**kw)

    rag = base.BaseRAG.__new__(base.BaseRAG)      # __init__의 임베딩 초기화를 건너뛴다
    rag.vector_store = _FakeVS()
    rag.bm25_retriever = _t.SimpleNamespace(k=0)
    rag.faiss_retriever = None
    rag.ensemble_retriever = None

    original_ensemble = base.EnsembleRetriever
    base.EnsembleRetriever = lambda **kw: _t.SimpleNamespace(**kw)
    try:
        rag._setup_ensemble(faiss_k=8, bm25_k=8)
        assert rag.faiss_retriever is not None, "FAISS 리트리버 핸들을 보관해야 한다"
        rag.set_k(24)
    finally:
        base.EnsembleRetriever = original_ensemble

    assert rag.bm25_retriever.k == 24
    assert rag.faiss_retriever.search_kwargs["k"] == 24


def test_set_k_tolerates_an_unloaded_db():
    """DB 로드 전에 불려도 죽지 않는다(리트리버가 아직 없다)."""
    base = _base_module()
    rag = base.BaseRAG.__new__(base.BaseRAG)
    rag.bm25_retriever = None
    rag.faiss_retriever = None
    rag.set_k(10)          # 예외가 나지 않으면 통과


def test_dead_env_knobs_are_gone():
    """읽는 사람이 없는 노브를 되살리지 않는다.

    선언만 있고 참조가 없으면 운영자가 값을 바꿔도 아무 일이 없는데, 그 사실을 알 방법이
    없다 — "설정했는데 왜 안 먹지"의 전형이다. 되살리려면 **읽는 코드와 함께** 넣을 것.
    """
    dead = ("CHUNK_SEARCH_BUDGET", "CHUNK_MIN_SIZE", "LARGE_FUNCTION_THRESHOLD",
            "HUGE_FUNCTION_THRESHOLD", "CHUNK_AUTO_MERGE_RATIO",
            "RETRIEVAL_INITIAL_TOP_K", "RETRIEVAL_RRF_K")
    present = [name for name in dead if hasattr(cfgmod, name)]
    assert not present, f"참조 없는 설정이 다시 생겼다: {present}"


# ══════════════════════════════════════════════════════════════
# --db 없이 구축한 DB의 경로 — 구축과 검색 목록이 같은 디렉토리를 본다
# ══════════════════════════════════════════════════════════════

import os  # noqa: E402 — 아래 두 테스트만 쓴다


def test_auto_db_path_lives_under_knowledge_base_dir(monkeypatch, tmp_path):
    """`KNOWLEDGE_BASE_DIR`를 바꾼 배포에서 `python -m rag build SRC`가 검색(`_list_all_dbs`)이 보는 곳에 만든다.
    예전 search.py 사본은 `~/.deepassist/knowledge`를 박아 두어 검색이 그 DB를 영영 찾지 못했다(2026-10-11)."""
    monkeypatch.setattr(cfgmod, "KNOWLEDGE_BASE_DIR", str(tmp_path / "kb"))
    p = cfgmod.auto_db_path("/docs/guide")
    assert os.path.dirname(p) == str(tmp_path / "kb")
    assert os.path.basename(p).startswith("guide_")


def test_build_and_cli_use_the_single_auto_db_path(monkeypatch, tmp_path):
    """구축 경로(search)와 CLI(__main__)가 rag/config.py의 정의 하나를 쓴다 — 사본이 생기면 다시 갈린다."""
    search = _search_module()
    from rag import config as real_cfg
    monkeypatch.setattr(real_cfg, "KNOWLEDGE_BASE_DIR", str(tmp_path / "kb"))
    assert os.path.dirname(search._auto_db_path("/docs/guide")) == str(tmp_path / "kb")
    # rag/__main__.py는 import하면 CLI가 실행된다 — 소스로 확인한다(자체 정의가 없고 config 것을 쓴다).
    cli_src = (_ROOT / "rag" / "__main__.py").read_text(encoding="utf-8")
    assert "def _auto_db_path" not in cli_src and "auto_db_path" in cli_src
    assert "def _auto_db_path" not in (_ROOT / "rag" / "search.py").read_text(encoding="utf-8")
