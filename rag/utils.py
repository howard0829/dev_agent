"""
rag/utils.py — RAG 공용 유틸리티

BM25 전처리, 청크 문맥 추출 등 마크다운 RAG와 검색 계층이 공유하는 함수.
"""

import logging
import re
from typing import List

from rag.constants import (
    _HEADER_RE, _TABLE_ROW_RE, _TABLE_SEP_RE,
    _REQ_ID_RE, _REQ_ID_EXCLUDE,
)

logger = logging.getLogger(__name__)


def bm25_preprocessor(text: str) -> str:
    """마크다운 BM25 전처리: 특수문자 제거, Requirement ID 하이픈 보존 후 소문자화.

    "TEL-6" → "tel-6" (하이픈 보존, 단일 토큰 유지)
    "NVMe-oF" → "nvme of" (일반 하이픈은 공백 치환)

    ⚠ **토크나이저가 아니다 — `BM25Retriever`의 `preprocess_func`로 넘기지 말 것.**
      `preprocess_func`는 토큰 리스트를 돌려줘야 하는데 이 함수는 문자열을 돌려준다.
      `rank_bm25`는 문자열을 한 글자씩 순회하므로 색인과 질의가 **글자 단위**가 된다
      (2026-11-11까지 구축된 DB가 그렇다 — `memory/trouble_shootings/rag.md`).
      토큰화는 `bm25_tokenize()`가 한다.

    ⚠ 이름·위치(`rag.utils.bm25_preprocessor`)를 바꾸지 않는다. 그때까지 구축된
      `bm25_retriever.pkl`이 이 경로로 함수 참조를 직렬화해 두어, 사라지면 로드가 깨진다.
    """
    processed = _REQ_ID_RE.sub(
        lambda m: m.group(0).replace('-', '\x00') if m.group(0) not in _REQ_ID_EXCLUDE else m.group(0),
        text,
    )
    processed = re.sub(r'[^a-zA-Z0-9가-힣\s\x00]', ' ', processed)
    processed = processed.replace('\x00', '-')
    return processed.lower()


def bm25_tokenize(text: str) -> List[str]:
    """BM25 토큰화: `bm25_preprocessor`로 정규화한 뒤 공백으로 나눈 **단어 목록**.

    `BM25Retriever.from_documents(..., preprocess_func=bm25_tokenize)`의 계약 —
    색인(청크)과 질의가 같은 함수를 지나야 같은 토큰 공간에 놓인다.

    ⚠ 이름·위치(`rag.utils.bm25_tokenize`)를 바꾸지 않는다. 구축된 `bm25_retriever.pkl`이
      이 경로로 함수 참조를 직렬화한다.
    """
    return bm25_preprocessor(text).split()


def is_char_level_bm25(retriever) -> bool:
    """BM25 리트리버가 **글자 단위로 색인돼 있는가**.

    `preprocess_func`가 문자열을 돌려주면 `rank_bm25`가 그 문자열을 글자로 순회해
    색인한 것이다(`bm25_preprocessor`를 그대로 넘겨 구축한 DB, 같은 실수를 한 외부 DB).
    함수 이름이 아니라 **반환 타입**으로 판정한다 — 외부 파이프라인의 다른 함수도 같은
    결함을 가질 수 있다.
    """
    func = getattr(retriever, "preprocess_func", None)
    if func is None:
        return False
    return isinstance(func("bm25 probe"), str)


def _extract_chunk_context(page_content: str) -> str:
    """원본 청크에서 2차 분할 시 서브 청크에 주입할 구조적 문맥을 추출.

    추출 대상:
    - [source | 섹션: ...] 접두사
    - 마크다운 헤더 (# ~ ######)
    - 테이블 헤더행 + 구분선 (첫 번째 테이블만)
    """
    context_lines: List[str] = []
    lines = page_content.split('\n')
    table_header_found = False

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('[') and '섹션:' in stripped:
            context_lines.append(line)
            continue
        if _HEADER_RE.match(stripped):
            context_lines.append(line)
            continue
        if (not table_header_found
                and _TABLE_ROW_RE.match(stripped)
                and i + 1 < len(lines)
                and _TABLE_SEP_RE.match(lines[i + 1].strip())):
            context_lines.append(line)
            context_lines.append(lines[i + 1])
            table_header_found = True

    return '\n'.join(context_lines)
