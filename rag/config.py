"""
RAG 전용 설정 — 임베딩/리랭커 엔드포인트, Knowledge DB 경로

이 모듈은 rag/ 패키지가 프로젝트 루트의 config.py에 의존하지 않고
독립적으로 동작할 수 있도록 합니다.
rag/ 폴더만 복사하면 다른 환경에서 바로 사용 가능합니다.

⚠ **이 파일은 무거운 의존성을 import하지 않는다**(표준 라이브러리 + python-dotenv만).
  langchain/faiss가 없는 환경에서도 설정 계약을 테스트할 수 있어야 하기 때문이다
  (`tests/test_rag_config.py`가 패키지 __init__을 거치지 않고 이 파일만 로드한다).

## 자격증명(API Key)은 왜 모듈 전역이 아닌가

서버는 **단일 프로세스에 여러 사용자 세션**을 태우고, 각 사용자는 설정 패널에 **자기
API Key**를 넣는다. 키를 모듈 전역에 한 벌 두거나 캐시된 RAG 인스턴스에 구워 넣으면,
먼저 접속한 사람의 키로 다음 사람의 질의가 임베딩된다 — 그것도 **조용히**(과금만 남의
계정으로 나가고 검색은 정상 동작한다). 단일 클라이언트 테스트로는 100% 통과한다.

그래서 Config는 **호출 단위**로 만들어 `use_config()`로 활성화하고, 임베딩·리랭커가
실제로 호출되는 순간 `active_config()`로 조회한다. ContextVar이므로
`asyncio.to_thread` 오프로드(서버 knowledge 도구)에서도 호출별로 격리되고,
블록을 벗어나면 원복된다.
"""

import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv 미설치 시 환경변수 직접 사용

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# 임베딩 · 리랭커 엔드포인트 (OpenAI 호환)
# ──────────────────────────────────────────────
# ⚠ 두 URL은 **모양이 다르다.**
#   EMBEDDING_URL — OpenAI 클라이언트의 base URL. 라이브러리가 뒤에 `/embeddings`를 붙인다.
#                   (예: http://gateway:4000/v1)
#   RERANKER_URL  — 우리가 직접 POST하는 **전체 엔드포인트**. (예: http://gateway:4000/v1/rerank)
#   섞어 쓰면 404가 난다.

EMBEDDING_URL: str = os.getenv("EMBEDDING_URL", "").strip().rstrip("/")
"""임베딩 서버 base URL (OpenAI 호환). 예: http://gateway:4000/v1"""

EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "").strip()
"""임베딩 모델명. ⚠ DB 구축 시점과 검색 시점이 **같아야** 한다(벡터 차원·공간이 다르면 검색이 깨진다)."""

RERANKER_URL: str = os.getenv("RERANKER_URL", "").strip()
"""리랭커 엔드포인트 전체 경로. 비우면 리랭킹을 건너뛴다(검색은 정상 동작)."""

RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "").strip()
"""리랭커 모델명. 비우면 리랭킹을 건너뛴다."""

RAG_HTTP_TIMEOUT: float = float(os.getenv("RAG_HTTP_TIMEOUT", "30"))
"""임베딩·리랭커 HTTP 타임아웃(초)."""

def _startup_warnings() -> list:
    """기동 시 한 번 알릴 설정 문제 목록.

    **리랭커는 켜져 있는 것이 기본 운영 상태다.** 꺼져도 검색은 돌지만 정밀도가 떨어지고,
    그 사실이 아무 데도 드러나지 않는다(결과가 조금 나빠질 뿐 오류가 없다). 그래서 기동
    시점에 말한다 — 이 리포에서 반복된 "조용히 성능만 나빠지는" 부류의 사고를 막기 위함.

    테스트 가능하도록 함수로 분리했다(모듈 상수를 바꿔 놓고 호출하면 된다).
    """
    out = []
    # 예전 `RERANKER_MODEL`은 **로컬 HuggingFace 모델 경로**였다(cross-encoder 리랭커).
    # 지금은 원격 게이트웨이에 보낼 **모델 이름**이라, 옛 `.env`가 그대로 남아 있으면 경로가
    # 모델명으로 전송돼 400/404가 난다. 차단하지는 않는다(그런 이름을 쓰는 게이트웨이도 있을 수
    # 있다) — 대신 증상("리랭킹만 조용히 실패")과 원인을 이어 준다.
    if RERANKER_MODEL and (RERANKER_MODEL.startswith(("~", "/", "."))
                           or os.sep in RERANKER_MODEL):
        out.append(
            f"⚠️ RERANKER_MODEL이 경로처럼 보입니다({RERANKER_MODEL}). 이제 이 값은 로컬 모델 "
            "경로가 아니라 리랭커 게이트웨이에 보낼 **모델 이름**입니다 — .env를 확인하세요.")
    elif not (RERANKER_URL and RERANKER_MODEL):
        out.append(
            "⚠️ 리랭커가 꺼져 있습니다(RERANKER_URL·RERANKER_MODEL 중 빈 값). 검색은 동작하지만 "
            "Ensemble 순서 그대로 상위 top_k를 쓰므로 정밀도가 떨어집니다 — .env를 확인하세요.")
    return out


for _msg in _startup_warnings():
    logger.warning("%s", _msg)

# ──────────────────────────────────────────────
# Knowledge DB 설정
# ──────────────────────────────────────────────

KNOWLEDGE_BASE_DIR: str = os.path.expanduser(
    os.getenv("KNOWLEDGE_BASE_DIR", "~/.deepassist/knowledge")
)

# ──────────────────────────────────────────────
# 코드 청킹 설정
# ──────────────────────────────────────────────

CHUNK_SEARCH_BUDGET: int = int(os.getenv("CHUNK_SEARCH_BUDGET", "256"))
"""검색 청크 예산 (비공백 문자 기준, 기본 256 × 4 = 1024자 초과 시 분할)."""

CHUNK_MIN_SIZE: int = int(os.getenv("CHUNK_MIN_SIZE", "64"))
"""최소 청크 크기 (비공백 문자 기준, 이보다 작으면 인접 청크와 병합)."""

LARGE_FUNCTION_THRESHOLD: int = int(os.getenv("LARGE_FUNCTION_THRESHOLD", "500"))
"""대형 함수 판정 기준 (라인 수). 이상이면 2-level 분할."""

HUGE_FUNCTION_THRESHOLD: int = int(os.getenv("HUGE_FUNCTION_THRESHOLD", "1000"))
"""초대형 함수 판정 기준 (라인 수). 이상이면 3-level 분할."""

CHUNK_AUTO_MERGE_RATIO: float = float(os.getenv("CHUNK_AUTO_MERGE_RATIO", "0.6"))
"""인접 소형 청크 자동 병합 비율."""

# ──────────────────────────────────────────────
# 검색 설정
# ──────────────────────────────────────────────

RETRIEVAL_INITIAL_TOP_K: int = int(os.getenv("RETRIEVAL_INITIAL_TOP_K", "100"))
"""하이브리드 검색 시 초기 후보 수."""

RETRIEVAL_RRF_K: int = int(os.getenv("RETRIEVAL_RRF_K", "60"))
"""RRF (Reciprocal Rank Fusion) 파라미터."""


# ══════════════════════════════════════════════════════════════
# 호출 단위 Config
# ══════════════════════════════════════════════════════════════

class RagConfigError(RuntimeError):
    """임베딩 설정이 불완전할 때. 메시지는 그대로 사용자에게 보여도 되는 한국어."""


@dataclass(frozen=True)
class Config:
    """한 번의 RAG 호출이 쓸 접속 정보.

    frozen인 이유: 활성화된 뒤에 누가 필드를 갈아끼우면 호출 단위 격리가 무너진다.
    """

    openai_api_key: str = ""
    embedding_url: str = ""
    embedding_model: str = ""
    reranker_url: str = ""
    reranker_model: str = ""
    timeout: float = RAG_HTTP_TIMEOUT

    def __repr__(self) -> str:            # noqa: D105
        """키를 마스킹한다.

        dataclass 기본 repr는 `openai_api_key='sk-...'`를 그대로 찍는다. 로그 한 줄·
        예외 메시지 하나로 자격증명이 서버 로그에 남는 사고가 흔하다(`llm/env.py`의
        `redact_env`도 같은 이유로 있다). 값이 필요하면 필드를 직접 읽을 것.
        """
        key = "***" if self.openai_api_key else ""
        return (f"Config(openai_api_key={key!r}, embedding_url={self.embedding_url!r}, "
                f"embedding_model={self.embedding_model!r}, reranker_url={self.reranker_url!r}, "
                f"reranker_model={self.reranker_model!r}, timeout={self.timeout!r})")

    def problem(self) -> str:
        """임베딩을 쓸 수 없는 이유. 쓸 수 있으면 빈 문자열.

        ⚠ 폴백 키를 두지 않는다 — UI에서 입력한 키가 없으면 검색은 동작하지 않는다.
          서버 `.env`에 공용 키를 두면 다중 사용자 서버에서 전원이 소유자 예산을 쓴다.
        """
        if not self.openai_api_key:
            return "API Key가 설정되지 않았습니다 — 설정 패널에서 API Key를 입력하세요."
        if not self.embedding_url:
            return "임베딩 엔드포인트(EMBEDDING_URL)가 서버 .env에 설정되지 않았습니다."
        if not self.embedding_model:
            return "임베딩 모델(EMBEDDING_MODEL)이 서버 .env에 설정되지 않았습니다."
        return ""


def load_config(api_key: str = "") -> Config:
    """서버 `.env` + 호출자가 넘긴 API Key로 Config를 만든다.

    엔드포인트·모델은 언제나 서버 `.env`다(클라가 보낸 값을 쓰지 않는다 — ADR-0005와
    같은 이유: 사내망 주소는 서버의 사실이고, stale 값이 `.env`를 이기면 안 된다).
    키만 호출자가 준다.
    """
    return Config(
        openai_api_key=(api_key or "").strip(),
        embedding_url=EMBEDDING_URL,
        embedding_model=EMBEDDING_MODEL,
        reranker_url=RERANKER_URL,
        reranker_model=RERANKER_MODEL,
        timeout=RAG_HTTP_TIMEOUT,
    )


def reranker_enabled(cfg: "Config") -> bool:
    """리랭커를 호출할 수 있는 상태인가.

    예전에는 `sentence-transformers` **설치 여부**가 기준이었다. 이제는 `.env` 설정
    여부다 — 둘 중 하나라도 비면 리랭킹을 건너뛰고 검색은 그대로 동작한다.
    """
    return bool(cfg.reranker_url and cfg.reranker_model and cfg.openai_api_key)


# 활성 Config. 기본값은 **빈 Config**라 `active_config()`가 예외를 던지지 않는다
# (설정 누락은 problem()이 사람 말로 보고한다).
_ACTIVE: ContextVar[Config] = ContextVar("rag_active_config", default=Config())


def active_config() -> Config:
    """지금 이 호출의 Config. `use_config()` 밖이면 빈 Config."""
    return _ACTIVE.get()


@contextmanager
def use_config(cfg: Config):
    """블록 동안 cfg를 활성 Config로 만든다(블록을 벗어나면 원복).

    ⚠ 캐시된 RAG 인스턴스는 키를 들고 있지 않다. 임베딩·리랭커가 키를 얻는 경로는
      이 ContextVar **하나뿐**이므로, 이 블록 밖에서 retrieve()를 부르면 키가 없다.
    """
    token = _ACTIVE.set(cfg)
    try:
        yield cfg
    finally:
        _ACTIVE.reset(token)
