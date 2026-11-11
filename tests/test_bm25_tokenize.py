"""BM25가 **단어 단위로** 색인·질의되는가, 글자 단위로 만든 기존 DB가 단어 단위로 옮겨지는가.

## 왜 테스트인가

`BM25Retriever`의 `preprocess_func`는 토큰 리스트를 돌려줘야 한다. 그런데 2026-11-11까지 빌더는
문자열을 돌려주는 `bm25_preprocessor`를 그대로 넘겼고, `rank_bm25`는 문자열을 한 글자씩 순회해
**글자 단위로** 색인했다. 오류는 나지 않는다. 검색은 결과를 내고, 결과만 조용히 나빠진다
("nvme"가 n·v·m·e 글자가 많은 아무 청크와 매칭된다). 질의 1회 비용도 질의 길이(글자 수)만큼 커진다.

⚠ 판별력(음성 대조)은 `test_negative_control_char_level_ranks_wrong_chunk_first`가 맡는다.
  같은 순위 판정을 종전 함수로 만든 리트리버에 돌려 **실제로 실패하는지** 먼저 보인다.

경위: `memory/trouble_shootings/rag.md` "BM25가 글자 단위로 색인되고 있었다".
"""

from __future__ import annotations

import logging
import os
import pickle

import pytest

pytest.importorskip("langchain_core", reason="rag/base.py는 langchain에 의존한다")
pytest.importorskip("langchain_community")
pytest.importorskip("langchain_openai")
pytest.importorskip("rank_bm25")
pytest.importorskip("faiss")

from langchain_community.retrievers import BM25Retriever  # noqa: E402
from langchain_community.vectorstores import FAISS  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402

from rag import MarkdownRAG  # noqa: E402
from rag.utils import bm25_preprocessor, bm25_tokenize, is_char_level_bm25  # noqa: E402

TARGET = "NVMe controller creates the admin queue first."
DECOYS = [
    "Seven men never even remember the evening; women move even more evenly than men.",
    "Venom remains inventive; ventmen mend even seven vents every November.",
    "Link power management covers L0s and L1 entry conditions.",
]


def _docs() -> list[Document]:
    return [Document(page_content=t, metadata={"source": "spec.md"}) for t in [TARGET, *DECOYS]]


def _top(retriever, query: str) -> str:
    retriever.k = 1
    return retriever.invoke(query)[0].page_content


def _legacy_db(tmp_path) -> str:
    """종전 빌더가 남긴 것과 같은 DB — BM25를 `bm25_preprocessor`(문자열 반환)로 만든다."""
    db = str(tmp_path / "legacy_db")
    os.makedirs(db)
    docs = _docs()
    FAISS.from_documents(docs, DeterministicFakeEmbedding(size=8)).save_local(os.path.join(db, "faiss_index"))
    with open(os.path.join(db, "bm25_retriever.pkl"), "wb") as f:
        pickle.dump(BM25Retriever.from_documents(docs, preprocess_func=bm25_preprocessor), f)
    return db


def _load_pickle(db: str):
    with open(os.path.join(db, "bm25_retriever.pkl"), "rb") as f:
        return pickle.load(f)


def test_tokenize_returns_words_and_keeps_requirement_ids():
    assert bm25_tokenize("NVMe-oF 컨트롤러의 TEL-6 요구사항!") == ["nvme", "of", "컨트롤러의", "tel-6", "요구사항"]
    assert isinstance(bm25_preprocessor("NVMe"), str)


def test_negative_control_char_level_ranks_wrong_chunk_first():
    legacy = BM25Retriever.from_documents(_docs(), preprocess_func=bm25_preprocessor)
    assert is_char_level_bm25(legacy)
    assert "n" in legacy.vectorizer.doc_freqs[0]
    assert _top(legacy, "nvme") != TARGET


def test_word_level_ranks_the_matching_chunk_first():
    fixed = BM25Retriever.from_documents(_docs(), preprocess_func=bm25_tokenize)
    assert not is_char_level_bm25(fixed)
    assert "nvme" in fixed.vectorizer.doc_freqs[0]
    assert _top(fixed, "nvme") == TARGET


def test_builder_indexes_by_word(tmp_path):
    src = tmp_path / "spec.md"
    src.write_text("# Spec\n\n## Queue\n\n" + TARGET + "\n\n## Noise\n\n" + "\n\n".join(DECOYS) + "\n",
                   encoding="utf-8")
    rag = MarkdownRAG(db_store_path=str(tmp_path / "db"))
    rag.embeddings = DeterministicFakeEmbedding(size=8)
    rag.build_db_from_files([str(src)])

    stored = _load_pickle(rag.db_store_path)
    assert stored.preprocess_func is bm25_tokenize
    assert not is_char_level_bm25(stored)


def test_load_converts_legacy_db_in_memory_without_touching_disk(tmp_path, caplog):
    db = _legacy_db(tmp_path)
    before = open(os.path.join(db, "bm25_retriever.pkl"), "rb").read()

    rag = MarkdownRAG(db_store_path=db)
    with caplog.at_level(logging.WARNING, logger="rag.markdown"):
        rag.load_db()

    assert not is_char_level_bm25(rag.bm25_retriever)
    assert rag.ensemble_retriever.retrievers[0] is rag.bm25_retriever
    assert _top(rag.bm25_retriever, "nvme") == TARGET
    assert "migrate-bm25" in caplog.text
    assert open(os.path.join(db, "bm25_retriever.pkl"), "rb").read() == before


def test_migrate_persists_only_bm25_and_is_idempotent(tmp_path):
    db = _legacy_db(tmp_path)
    faiss_file = os.path.join(db, "faiss_index", "index.faiss")
    faiss_before = open(faiss_file, "rb").read()

    assert MarkdownRAG(db_store_path=db).migrate_bm25(dry_run=True) == len(_docs())
    assert is_char_level_bm25(_load_pickle(db))

    assert MarkdownRAG(db_store_path=db).migrate_bm25() == len(_docs())
    migrated = _load_pickle(db)
    assert migrated.preprocess_func is bm25_tokenize
    assert _top(migrated, "nvme") == TARGET
    assert open(faiss_file, "rb").read() == faiss_before

    assert MarkdownRAG(db_store_path=db).migrate_bm25() is None


def test_migrate_keeps_file_mode(tmp_path):
    db = _legacy_db(tmp_path)
    pkl = os.path.join(db, "bm25_retriever.pkl")
    os.chmod(pkl, 0o644)

    MarkdownRAG(db_store_path=db).migrate_bm25()

    assert os.stat(pkl).st_mode & 0o777 == 0o644


def test_rebuild_keeps_k_and_bm25_params(tmp_path):
    rag = MarkdownRAG(db_store_path=str(tmp_path / "db"))
    rag.bm25_retriever = BM25Retriever.from_documents(
        _docs(), bm25_params={"k1": 1.2, "b": 0.5}, preprocess_func=bm25_preprocessor)
    rag.bm25_retriever.k = 13

    assert rag._rebuild_bm25(bm25_tokenize) == len(_docs())
    assert rag.bm25_retriever.k == 13
    assert (rag.bm25_retriever.vectorizer.k1, rag.bm25_retriever.vectorizer.b) == (1.2, 0.5)


def test_pickled_tokenizer_reference_is_rag_utils():
    blob = pickle.dumps(BM25Retriever.from_documents(_docs(), preprocess_func=bm25_tokenize))
    assert b"rag.utils" in blob and b"bm25_tokenize" in blob
