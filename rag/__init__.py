"""
rag — FAISS + BM25 하이브리드 RAG 패키지 (마크다운 기술문서 전용)

아키텍처:
  BaseRAG          — 공통 인프라 (임베딩, FAISS/BM25, 앙상블 검색, Reranker)
  └── MarkdownRAG  — 마크다운 기술문서 전용 (헤더 경계 청킹, 용어 인덱스)

기존 import 호환:
  from rag import MarkdownRAG, BaseRAG
"""

from rag.base import BaseRAG
from rag.markdown import MarkdownRAG

# pickle 역직렬화 호환: `bm25_retriever.pkl`(BM25Retriever)은 토큰화 함수를 정의 위치
# (`rag.utils.bm25_preprocessor` — 2026-11-11 이전 DB, `rag.utils.bm25_tokenize` — 이후 DB)로
# 직렬화한다. ⚠ 두 함수의 이름·위치를 바꾸거나 이 재노출을 지우지 말 것 — 기존 DB 로드가 깨진다.
from rag.utils import bm25_preprocessor, bm25_tokenize

__all__ = [
    "BaseRAG",
    "MarkdownRAG",
    "bm25_preprocessor",
    "bm25_tokenize",
]
