"""
rag/constants.py — 공통 상수, 정규식 패턴

마크다운 RAG(`markdown.py`)와 공용 유틸(`utils.py`)이 공유하는 상수를 담당한다.
"""

import logging
import re

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════
# 공통 상수 및 정규식 패턴
# ══════════════════════════════════════════════════════════════

# ── 마크다운 전용 패턴 ─────────────────────────────────────────
_HEADER_RE = re.compile(r'^(#{1,6})\s+(.*)')
_PAGE_RE = re.compile(r'<!--\s*page:\s*(\d+)\s*-->')
_TABLE_ROW_RE = re.compile(r'^\|(?![-|:\s]+\|$)')
_TABLE_SEP_RE = re.compile(r'^\|[-|:\s]+\|$')

# ── 공통 패턴 (markdown.py + utils.py 공용) ───────────────────
# 경계: `\b`는 한글을 `\w`로 취급해 `STD-LOG-23을` 같은 한글 조사 인접 시 매칭 실패.
# lookaround로 ASCII letter/digit/underscore 인접만 차단(기존 `\b`와 동일 의미)하면
# 한글·공백·구두점·하이픈은 통과. 하이픈은 차단하지 않아 부분 매칭(`STD-LOG-23-9` → `STD-LOG-23`) 보존.
_REQ_ID_RE = re.compile(r'(?<![A-Za-z0-9_])([A-Z]{2,}[A-Z0-9]*(?:-[A-Z][A-Z0-9]*)*-\d+)(?![A-Za-z0-9_])')
_REQ_ID_EXCLUDE = {'UTF-8', 'AES-128', 'AES-256', 'SHA-256', 'SHA-384', 'SHA-512',
                    'FIPS-140', 'IEEE-1667', 'SP-800', 'X-509',
                    'JESD218B-02', 'JESD218A-01'}
_ABBR_DEF_RE = re.compile(r'([A-Z][a-zA-Z]+(?: [A-Z][a-zA-Z]+)*)\s*\(([A-Z][A-Z0-9]{1,})\)')
