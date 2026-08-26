"""
rag/base.py — BaseRAG 공통 인프라

임베딩 모델 초기화, FAISS/BM25 벡터 스토어 관리, 앙상블 검색 설정 등
MarkdownRAG(마크다운 문서 RAG)의 기반 클래스.

## 임베딩·리랭커 백엔드

둘 다 **OpenAI 호환 HTTP 엔드포인트**를 쓴다(예전 Ollama 임베딩 + 로컬
sentence-transformers CrossEncoder 리랭커는 폐기됐다 — 되살리지 말 것).
접속 정보는 `rag/config.py`의 **호출 단위 Config**에서 온다.
"""

import logging
import os
import pickle
import tempfile
from typing import List, Optional, Sequence, Tuple

import requests
from tqdm import tqdm

from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from rag.config import (
    Config, RagConfigError, active_config, reranker_enabled,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════
# 임베딩 — 호출 시점에 활성 Config로 위임하는 프록시
# ══════════════════════════════════════════════════════════════

class _RuntimeEmbeddings(Embeddings):
    """자격증명을 **보관하지 않는** 임베딩 프록시.

    ## 왜 프록시인가

    `rag/search.py`의 `_rag_cache`는 FAISS 인덱스를 재로드하지 않으려고 RAG 인스턴스를
    `db_path`만으로 캐시한다. 그런데 `FAISS.load_local(path, embeddings)`가 임베딩 객체를
    벡터 스토어 안에 붙들고, 그 객체는 **검색할 때마다 질의를 임베딩하는 데 쓰인다.**
    여기에 API Key를 구워 넣으면 먼저 접속한 사용자의 키가 캐시에 남아 다음 사용자의
    질의를 임베딩한다 — 조용히, 서버 재시작 전까지.

    그래서 이 객체는 키를 들지 않고, 실제 호출 순간에 `active_config()`로 그 호출의
    Config를 찾아 `OpenAIEmbeddings`를 만들어 위임한다. 캐시에는 인덱스만 남는다.
    (객체 생성 비용은 HTTP 클라이언트 준비뿐이라 네트워크 왕복에 비해 무시할 수준이고,
    메모이즈하면 다시 "키를 들고 있는 캐시"가 생기므로 하지 않는다.)

    ⚠ `FAISS.save_local()`은 docstore와 index만 직렬화하고 임베딩 객체는 저장하지
      않는다 — 이 프록시가 `.pkl`에 섞여 들어가지 않는다.
    """

    def __init__(self, model_override: str = ""):
        self._model_override = (model_override or "").strip()

    def _client(self) -> OpenAIEmbeddings:
        cfg: Config = active_config()
        model = self._model_override or cfg.embedding_model
        problem = cfg.problem()
        if problem:
            raise RagConfigError(problem)
        return OpenAIEmbeddings(
            base_url=cfg.embedding_url,          # ⚠ 검증(§11) — langchain_openai 별칭
            model=model,
            api_key=cfg.openai_api_key,
            timeout=cfg.timeout,
            # OpenAI 호환 서버(vLLM·TEI·infinity 등)는 langchain이 tiktoken으로 토큰화해
            # 보내는 **토큰 ID 배열**을 거부하는 경우가 있다. 두 플래그를 끄면 원문
            # 문자열을 그대로 보낸다. (check_...=False면 tiktoken 경로 자체를 타지 않아
            # tiktoken_enabled는 사실상 무효지만, 의도를 명시하려고 함께 둔다.)
            check_embedding_ctx_length=False,
            tiktoken_enabled=False,
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._client().embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._client().embed_query(text)


# ══════════════════════════════════════════════════════════════
# 리랭커 — OpenAI 호환 rerank 엔드포인트
# ══════════════════════════════════════════════════════════════

def reranker_active() -> bool:
    """현재 호출 컨텍스트에서 리랭커를 쓸 수 있는가(설정 여부로 판정)."""
    return reranker_enabled(active_config())


def _parse_rerank_results(payload: dict, doc_count: int) -> List[Tuple[int, float]]:
    """rerank 응답을 (원본 인덱스, 점수) 목록으로 바꾼다. 점수 내림차순.

    표준 형태는 `{"results": [{"index": 0, "relevance_score": 0.9}, ...]}`.
    일부 게이트웨이가 `data`/`score`를 쓰므로 함께 받는다.
    ⚠ 범위를 벗어난 index는 버린다 — 잘못된 응답이 IndexError로 검색 전체를 죽이면
      "리랭킹만 실패"가 "검색 실패"로 번진다.
    """
    if not isinstance(payload, dict):
        raise ValueError(f"예상치 못한 rerank 응답 타입: {type(payload).__name__}")
    rows = payload.get("results")
    if rows is None:
        rows = payload.get("data")
    if not isinstance(rows, list):
        raise ValueError(f"rerank 응답에 results/data 배열이 없습니다: {str(payload)[:200]}")

    ranked: List[Tuple[int, float]] = []
    dropped = 0
    for row in rows:
        if not isinstance(row, dict):
            dropped += 1
            continue
        # 숫자 문자열("1", "0.9")도 받는다 — 게이트웨이마다 직렬화가 다르고, 여기서 조용히
        # 버리면 그 행만큼 검색 결과가 이유 없이 줄어든다(실측으로 확인한 경로).
        try:
            idx = int(row.get("index"))
            score = float(row.get("relevance_score", row.get("score")))
        except (TypeError, ValueError):
            dropped += 1
            continue
        if not (0 <= idx < doc_count):
            dropped += 1
            continue
        ranked.append((idx, score))
    if dropped:
        logger.warning("⚠️ rerank 응답 %d건을 해석하지 못해 제외했습니다(전체 %d건)",
                       dropped, len(rows))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def run_reranker(query: str, documents: Sequence[str], top_n: int) -> List[Tuple[int, float]]:
    """리랭커 엔드포인트에 POST해 (원본 인덱스, 점수) 목록을 받는다.

    자격증명·엔드포인트는 활성 Config에서 읽는다(호출 단위 — `rag/config.py` 참조).
    실패는 예외로 올린다. 검색을 죽일지 말지는 호출자(`rerank_documents`)가 정한다.
    """
    cfg: Config = active_config()
    sess = requests.Session()
    try:
        http_header = {
            "Authorization": "Bearer " + cfg.openai_api_key,
            "Content-Type": "application/json",
        }
        http_body = {
            "model": cfg.reranker_model,
            "top_n": top_n,
            "query": query,
            "documents": list(documents),
        }
        resp = sess.post(cfg.reranker_url, headers=http_header,
                         json=http_body, timeout=cfg.timeout)
        if resp.status_code >= 400:
            # 본문을 잘라 남긴다 — 상태코드만으로는 모델명 오타와 인증 실패를 못 가른다.
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        return _parse_rerank_results(resp.json(), len(documents))
    finally:
        sess.close()


# 리랭커에 보낼 문서 1건의 최대 길이(문자). 종전 CrossEncoder 입력과 동일하게 유지한다.
RERANK_DOC_MAX_CHARS = 512


def rerank_documents(query: str, docs: List[Document], top_k: int) -> List[Document]:
    """리랭커로 문서를 재순위화한다.

    각 문서의 metadata["rerank_score"]에 점수를 기록한다.
    리랭커 미설정·호출 실패 시 원본 순서 상위 top_k를 반환한다(검색은 계속된다).
    """
    if not docs or len(docs) <= top_k:
        return docs
    if top_k <= 0:
        # 종전(CrossEncoder)도 결과가 빈 리스트였다. 굳이 왕복하지 않는다.
        return []
    if not reranker_active():
        return docs[:top_k]
    try:
        texts = [doc.page_content[:RERANK_DOC_MAX_CHARS] for doc in docs]
        ranked = run_reranker(query, texts, top_k)
        if not ranked:
            logger.warning("⚠️ Rerank 결과가 비었습니다, 원본 순서 유지")
            return docs[:top_k]

        result: List[Document] = []
        used: set = set()
        for idx, score in ranked:
            if len(result) >= top_k:
                break
            if idx in used:          # 같은 문서를 두 번 돌려주는 게이트웨이 방어
                continue
            doc = docs[idx]
            doc.metadata["rerank_score"] = float(score)
            used.add(idx)
            result.append(doc)

        # 리랭커가 요청(top_n)보다 적게 돌려줬거나 일부 행을 해석하지 못한 경우.
        # 조용히 짧은 결과를 내면 **검색 품질만 이유 없이 떨어지고** 아무도 알아채지 못한다
        # (리랭커 없는 경로는 top_k개를 채워 준다). 원본 순서로 채우고 경고를 남긴다.
        if len(result) < top_k:
            logger.warning("⚠️ Rerank가 %d건 요청에 %d건만 반환 — 부족분은 원본 순서로 채웁니다",
                           top_k, len(result))
            for i, doc in enumerate(docs):
                if len(result) >= top_k:
                    break
                if i not in used:
                    # ⚠ 리트리버(BM25)는 **같은 Document 객체**를 질의마다 재사용한다.
                    #   이전 질의의 rerank_score가 남아 있으면, 이번 질의가 점수를 매기지
                    #   않은 문서가 "리랭커가 고른 문서"처럼 보인다(한 리스트 안에 점수 있는
                    #   것과 없는 것이 섞이므로 특히 오해하기 쉽다). 이 경로에서만 지운다 —
                    #   폴백 경로(원본 상위 top_k)는 종전 동작을 유지한다.
                    doc.metadata.pop("rerank_score", None)
                    used.add(i)
                    result.append(doc)
        return result
    except Exception as e:
        logger.warning(f"⚠️ Rerank 실패, 원본 순서 유지: {e}")
        return docs[:top_k]


class BaseRAG:
    """MarkdownRAG(마크다운 문서 RAG)의 기반 클래스.

    임베딩 모델 초기화, FAISS/BM25 벡터 스토어 관리, 앙상블 검색 설정 등
    양쪽 RAG에서 동일하게 사용하는 인프라를 제공한다.
    """

    def __init__(self, db_store_path: str = "./knowledge_base",
                 embedding_model_override: Optional[str] = None):
        """BaseRAG 초기화.

        Args:
            db_store_path: DB를 저장/로드할 디렉토리 경로
            embedding_model_override: 기본 임베딩 모델 대신 사용할 모델명
        """
        if not db_store_path or not db_store_path.strip():
            raise ValueError("db_store_path가 비어 있습니다. DB 저장 경로를 지정하세요.")
        self.db_store_path = db_store_path
        self.faiss_path = os.path.join(self.db_store_path, "faiss_index")
        self.bm25_path = os.path.join(self.db_store_path, "bm25_retriever.pkl")

        self.vector_store: Optional[FAISS] = None
        self.bm25_retriever: Optional[BM25Retriever] = None
        self.faiss_retriever = None          # 검색 시 k를 조정하려면 **이 핸들**이 필요하다
        self.ensemble_retriever: Optional[EnsembleRetriever] = None

        self.embeddings = self._init_embeddings(embedding_model_override)

    def _init_embeddings(self, model_override: Optional[str] = None):
        """임베딩 프록시를 만든다.

        ⚠ 여기서 엔드포인트·키를 확정하지 않는다 — 인스턴스가 캐시돼 여러 사용자에게
          재사용되기 때문이다. 실제 접속 정보는 임베딩이 호출되는 순간의 활성 Config에서
          온다(`_RuntimeEmbeddings` 참조).
        """
        return _RuntimeEmbeddings(model_override or "")

    def _setup_ensemble(self, faiss_k: int = 8, bm25_k: int = 8,
                        weights: Optional[List[float]] = None):
        """FAISS와 BM25를 묶어 Hybrid Retriever를 구성한다.

        ⚠ 여기서 만든 FAISS 리트리버를 `self.faiss_retriever`에 **보관한다.** 검색 시점에
          후보 수(k)를 늘리려면 그 리트리버의 `search_kwargs`를 고쳐야 하기 때문이다 —
          벡터 스토어 쪽에 무언가를 설정해도 리트리버는 보지 않는다(`set_k()` 참조).
        """
        if weights is None:
            weights = [0.4, 0.6]
        self.faiss_retriever = self.vector_store.as_retriever(search_kwargs={"k": faiss_k})
        self.bm25_retriever.k = bm25_k
        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.faiss_retriever],
            weights=weights,
        )

    def set_k(self, k: int):
        """이번 검색에서 각 리트리버가 가져올 후보 수를 맞춘다.

        ## 왜 함수로 떼어냈나

        예전 `retrieve()`는 BM25는 `bm25_retriever.k`로 제대로 늘리면서, FAISS 쪽은
        `vector_store.override_search_kwargs = {"k": fetch_k}`로 설정했다. **그런 속성은
        langchain에 없다** — `VectorStoreRetriever`는 자기 `search_kwargs`만 보므로 그 줄은
        인스턴스에 속성 하나를 붙일 뿐 아무 효과가 없었고, FAISS는 계속 `_setup_ensemble`의
        기본값(8)으로 검색했다. 오류가 나지 않아 드러나지 않는 종류의 결함이라
        (리랭커에 들어가는 후보만 조용히 적어진다) 함수로 모으고 테스트로 고정한다.

        ⚠ 리트리버 상태를 바꾸므로 **호출을 직렬화하는 쪽**(`knowledge._rag_lock`)에
          의존한다. `_rag_cache`가 인스턴스를 여러 세션에 공유하기 때문이다.
        """
        if self.bm25_retriever is not None:
            self.bm25_retriever.k = k
        if self.faiss_retriever is not None:
            # dict를 **제자리에서** 고친다(속성 대입 아님) — langchain 리트리버는 pydantic
            # 모델이라 모델 설정(frozen 등)에 따라 속성 대입이 막힐 수 있지만, 이미 들고 있는
            # dict를 고치는 것은 그 경로를 타지 않는다.
            self.faiss_retriever.search_kwargs["k"] = k

    # FAISS 배치 빌드 크기 (대규모 문서셋에서 메모리 효율 향상)
    FAISS_BATCH_SIZE = 10000

    def _save_vector_stores(self, all_splits: List[Document],
                            bm25_preprocess_func=None):
        """FAISS 벡터 DB와 BM25 인덱스를 구축하고 디스크에 저장한다."""
        total_chunks = len(all_splits)
        logger.info(f"총 {total_chunks}개의 청크(Chunk)로 분할되었습니다. 임베딩 진행 중...")
        os.makedirs(self.db_store_path, exist_ok=True)

        # 배치 단위로 FAISS에 추가 (메모리 효율)
        total_batches = (total_chunks - 1) // self.FAISS_BATCH_SIZE + 1
        vs = None
        with tqdm(total=total_chunks, desc="📦 FAISS 임베딩", unit="chunk") as pbar:
            for i in range(0, total_chunks, self.FAISS_BATCH_SIZE):
                batch = all_splits[i:i + self.FAISS_BATCH_SIZE]
                if vs is None:
                    vs = FAISS.from_documents(batch, self.embeddings)
                else:
                    vs.add_documents(batch)
                pbar.update(len(batch))
        self.vector_store = vs
        self.vector_store.save_local(self.faiss_path)

        logger.info("🔤 BM25 인덱스 구축 중...")
        kwargs = {}
        if bm25_preprocess_func:
            kwargs["preprocess_func"] = bm25_preprocess_func
        self.bm25_retriever = BM25Retriever.from_documents(all_splits, **kwargs)

        # atomic write — temp 파일에 쓴 뒤 rename. 중간 crash 시 기존 파일 보존
        _dir = os.path.dirname(self.bm25_path) or "."
        _fd, _tmp = tempfile.mkstemp(dir=_dir, prefix=".bm25.", suffix=".tmp")
        try:
            with os.fdopen(_fd, "wb") as f:
                pickle.dump(self.bm25_retriever, f)
            os.replace(_tmp, self.bm25_path)
        except BaseException:
            try:
                os.unlink(_tmp)
            except OSError:
                pass
            raise

    def _load_vector_stores(self):
        """디스크에서 FAISS 벡터 DB와 BM25 인덱스를 로드한다."""
        self.vector_store = FAISS.load_local(
            self.faiss_path, self.embeddings, allow_dangerous_deserialization=True,
        )
        with open(self.bm25_path, "rb") as f:
            self.bm25_retriever = pickle.load(f)
