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

# pickle 역직렬화 호환: 기존 .pkl 파일(BM25Retriever)에 rag.bm25_preprocessor 경로로
# 저장된 함수 참조를 유지한다. ⚠ 이 재노출을 지우면 기존 문서 DB 로드가 깨진다.
from rag.utils import bm25_preprocessor

__all__ = [
    "BaseRAG",
    "MarkdownRAG",
    "bm25_preprocessor",
]
