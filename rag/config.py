"""
RAG 전용 설정 — 임베딩/리랭커 엔드포인트, Knowledge DB 경로

이 모듈은 rag/ 패키지가 프로젝트 루트의 config.py에 의존하지 않고
독립적으로 동작할 수 있도록 합니다.
rag/ 폴더만 복사하면 다른 환경에서 바로 사용 가능합니다.

⚠ **이 파일은 무거운 의존성을 import하지 않는다**(표준 라이브러리 + python-dotenv만).
  langchain/faiss가 없는 환경에서도 설정 계약을 테스트할 수 있어야 하기 때문이다
  (`tests/test_rag_config.py`가 패키지 __init__을 거치지 않고 이 파일만 로드한다).

## 자격증명(API Key)은 왜 모듈 전역이 아닌가

**키의 출처는 이 패키지가 정하지 않는다** — 호출자가 `load_config(api_key)`로 넘긴다.
DeepAssist 서버는 게이트웨이 키(`.env DEEPASSIST_LITELLM_KEY`, ADR-0012)를, CLI(`python -m rag`)는
`--api-key`/대화형 입력을 넘긴다. 여기에 `.env` 폴백을 두지 않는 이유: 어떤 키를 어디로
보낼지는 배포 정책(서버 공용 키인가, 사용자별 키인가)이고 rag/는 그 정책을 모른다.

서버는 **단일 프로세스에 여러 사용자 세션**을 태운다. 호출자가 사용자별 키를 넘기는 배포라면,
키를 모듈 전역에 한 벌 두거나 캐시된 RAG 인스턴스에 구워 넣는 순간 먼저 접속한 사람의 키로
다음 사람의 질의가 임베딩된다 — 그것도 **조용히**(과금만 남의 계정으로 나가고 검색은 정상
동작한다). 단일 클라이언트 테스트로는 100% 통과한다.

그래서 Config는 **호출 단위**로 만들어 `use_config()`로 활성화하고, 임베딩·리랭커가
실제로 호출되는 순간 `active_config()`로 조회한다. ContextVar이므로
`asyncio.to_thread` 오프로드(서버 knowledge 도구)에서도 호출별로 격리되고,
블록을 벗어나면 원복된다. 지금 서버가 모든 세션에 같은 게이트웨이 키를 넘기더라도 이 구조는
그대로 둔다 — 재사용 패키지의 성질이고, 되돌리면 사용자별 키 호출자가 생기는 순간 위 사고가 난다.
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
    """기동 시 한 번 알릴 **설정 문제** 목록(WARNING).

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
    return out


# 리랭커가 꺼져 있다는 사실은 **로그에 남기지 않는다**(2026-10-05 운영 결정 — 기본 비활성이고
# 사용자가 고지 자체를 원하지 않았다). 종전엔 "켜 두는 것이 기본"이라 WARNING으로 알렸다.
# 실제로 어떤 값으로 떴는지가 필요하면 `rag.config.RERANKER_URL`을 직접 확인한다.
for _msg in _startup_warnings():
    logger.warning("%s", _msg)

# ──────────────────────────────────────────────
# Knowledge DB 설정
# ──────────────────────────────────────────────

KNOWLEDGE_BASE_DIR: str = os.path.expanduser(
    os.getenv("KNOWLEDGE_BASE_DIR", "~/.deepassist/knowledge")
)


def auto_db_path(source_path: str) -> str:
    """`--db` 없이 구축할 때의 DB 경로 = `KNOWLEDGE_BASE_DIR`/<소스 이름>_<절대경로 MD5 앞 8자>.

    구축(`search.build_knowledge_db`·`__main__`)과 검색 목록(`search._list_all_dbs`)이 **같은 디렉토리**를 봐야 한다.
    예전에는 `search.py`에 `~/.deepassist/knowledge`를 박은 사본이 따로 있어, `KNOWLEDGE_BASE_DIR`를 바꾼 배포에서
    `python -m rag build SRC`가 검색이 보지 않는 곳에 DB를 만들었다(2026-10-11 발견). 정의는 여기 하나다.
    """
    import hashlib
    abs_path = os.path.abspath(os.path.expanduser(source_path))
    basename = os.path.splitext(os.path.basename(abs_path))[0]
    hash8 = hashlib.md5(abs_path.encode()).hexdigest()[:8]
    return os.path.join(KNOWLEDGE_BASE_DIR, f"{basename}_{hash8}")

# ──────────────────────────────────────────────
# 검색 설정
# ──────────────────────────────────────────────
#
# ⚠ 여기에 **읽는 사람이 없는 노브를 두지 말 것.** 예전에 `CHUNK_*`·`LARGE/HUGE_FUNCTION_THRESHOLD`
#   (코드 RAG 잔재)·`RETRIEVAL_INITIAL_TOP_K`·`RETRIEVAL_RRF_K` 일곱 개가 선언만 된 채 남아
#   있었다. 운영자가 값을 바꿔도 아무 일이 일어나지 않는데 그 사실을 알 방법이 없다 —
#   "설정했는데 왜 안 먹지"의 전형이라 2026-08-26에 전부 지웠다.
#   (RRF 파라미터는 `search._rrf_merge(k=60)` 기본 인자가 실제 출처다.)

DEFAULT_TOP_K: int = 8
"""문서 검색이 돌려줄 기본 결과 수 — **이 값이 SSOT다.**

`search_knowledge()`·`MarkdownRAG.retrieve()`·`python -m rag` CLI가 모두 이걸 기본값으로 쓴다.

⚠ **한 곳은 이 상수를 import할 수 없다** — `deepassist/tools/registry.py`의
`rag_search` 스펙(`extra_kwargs`)이다. 모듈 정의 시점에 값이 필요한데, 거기서 `rag.config`를
import하면 서버 부팅이 langchain 설치에 묶인다(지연 import 규칙). 그래서 리터럴로 복제하고
`tests/test_rag_config.py`가 두 값의 일치를 고정한다 — 어긋나면 **모델이 쓰는 도구만**
다른 개수를 받는다.

검색 파이프라인에서 파생되는 값들:
  - 후보 확보(`fetch_k`) = top_k × 2 (리랭커가 켜져 있을 때)
  - 용어 pinned 상한 = top_k × `MarkdownRAG.MAX_TERM_RATIO`(0.5)
  - 리랭커 `top_n` = top_k − pinned 수
"""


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

        ⚠ 이 패키지는 폴백 키를 두지 않는다 — 호출자가 넘긴 키가 비면 검색은 동작하지 않는다.
          어디서 키를 가져올지는 호출자의 결정이므로 안내문도 호출자별 출처를 가리킨다.
          (예전 문구 "설정 패널에서 API Key를 입력하세요"는 vLLM 패널에 그 입력란이 없어
          실행 불가능한 지시였다 — ADR-0012.)
        """
        if not self.openai_api_key:
            return ("임베딩·리랭커 API Key가 비어 있습니다 — 호출자가 키를 넘기지 않았습니다 "
                    "(DeepAssist 서버: .env DEEPASSIST_LITELLM_KEY · CLI: --api-key).")
        if not self.embedding_url:
            return "임베딩 엔드포인트(EMBEDDING_URL)가 서버 .env에 설정되지 않았습니다."
        if not self.embedding_model:
            return "임베딩 모델(EMBEDDING_MODEL)이 서버 .env에 설정되지 않았습니다."
        return ""


def load_config(api_key: str = "") -> Config:
    """서버 `.env` + 호출자가 넘긴 API Key로 Config를 만든다.

    엔드포인트·모델은 언제나 서버 `.env`다(클라가 보낸 값을 쓰지 않는다 — ADR-0005와
    같은 이유: 사내망 주소는 서버의 사실이고, stale 값이 `.env`를 이기면 안 된다).
    키만 호출자가 준다(서버는 게이트웨이 키 — `deepassist/tools/knowledge.py` `_rag_api_key`).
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
