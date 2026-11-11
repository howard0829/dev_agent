# RAG 모듈

FAISS + BM25 하이브리드 Retrieval-Augmented Generation 패키지다.
**마크다운 기술문서 전용**이다(코드 RAG는 폐기되었다).

## 아키텍처

```
BaseRAG (base.py)             -- 공통 인프라: 임베딩, FAISS/BM25, 앙상블, Reranker
  └── MarkdownRAG (markdown.py)  -- 마크다운 기술문서 (헤더 경계 청킹, 용어 인덱스)

search.py                     -- 검색 핵심 로직: DB 검색, 웹 검색/스크래핑, Wikipedia
config.py                     -- 엔드포인트/DB 설정 + 호출 단위 Config (환경변수 기반)
constants.py                  -- 공유 상수, 정규식 패턴
utils.py                      -- BM25 전처리, 청크 문맥 추출 공용 함수
__main__.py                   -- CLI (build / query / list / interactive / migrate-bm25 / TESTS 실행)
```

### 클래스 계층

**BaseRAG** (`base.py`):
- 임베딩 (OpenAI 호환 엔드포인트 — `EMBEDDING_URL`·`EMBEDDING_MODEL`)
- FAISS 벡터 스토어 + BM25 인덱스 구축/저장/로드
- 앙상블 리트리버 설정 (가중치 BM25 0.4 : FAISS 0.6). 후보 수 k는 검색 시점에 `set_k(fetch_k)`가 **양쪽 모두** 맞춘다
- 배치 FAISS 임베딩으로 메모리 효율 확보 (`FAISS_BATCH_SIZE = 10000`)
- Reranker (OpenAI 호환 rerank 엔드포인트 — `RERANKER_URL`·`RERANKER_MODEL`). 각 문서에 `rerank_score` 메타데이터 기록. 미설정 시 리랭킹만 건너뛰고 검색은 정상 동작

**MarkdownRAG** (`markdown.py`):
- 헤더 경계 청킹: 마크다운 헤더(`#` ~ `######`) 기준 분할, 테이블 구조 보존
- 2단계 분할: 1차 헤더 경계 → 2차 `RecursiveCharacterTextSplitter`로 대형 청크 재분할
- 용어 인덱스: Requirement ID (예: `TEL-6`, `STD-LOG-23` 등 다중 하이픈 ID 지원)와 약어 (예: `NVMe`)를 청크에 매핑하여 정확 매칭 지원
- 하이브리드 검색: 키워드 직접 매칭 상위 고정(pinned, `MAX_TERM_RATIO=0.5`) → 앙상블(FAISS + BM25) 보충 → Reranker로 나머지 슬롯 채움. pinned 초과 시 Reranker로 관련성 높은 것만 선별
- 용어 인덱스가 없는 DB(외부 RAG 산출물)에서는 pinned 단계를 건너뛰고 **Ensemble→rerank로 폴백** — 아래 [DB 디렉토리 구성](#db-디렉토리-구성--필수-vs-선택) 참조

### 검색 모듈 (`search.py`)

서버(`deepassist/tools/knowledge.py`)와 CLI(`__main__.py`)가 쓰는 공개 API다. 서버 도구 `mcp__knowledge__rag_search`가 부르는 것은 `search_knowledge` 하나다(`deepassist/tools/registry.py` `KNOWLEDGE`).

- **`search_knowledge(query, db_path, top_k, api_key)`** — Knowledge DB 하이브리드 검색. 복수 DB fan-out과 RRF 병합을 지원한다. 포맷된 문자열(`SearchText`)을 돌려주고, 실패면 `error`에 사유를 싣는다
- **`search_knowledge_docs(query, db_path, top_k, api_key)`** — 같은 검색이되 `Document` 리스트를 돌려준다. `pinned`·`rerank_score` 메타데이터를 볼 수 있다. 실패는 WARNING과 `[]`다(서버는 쓰지 않는다)
- **`build_knowledge_db(source_path, db_path, force_rebuild, api_key)`** — 마크다운 파일/폴더에서 벡터 DB를 구축한다. `.md`가 없는 소스는 거부한다
- **`list_knowledge_dbs()`** — `KNOWLEDGE_BASE_DIR` 아래 Knowledge DB 목록. `doc_meta.pkl`이 있으면 `MARKDOWN`, 없으면 `EXTERNAL`(외부 RAG 산출물)로 표시한다
- **`search_web_and_scrape(query, max_results)`** — DuckDuckGo 웹 검색과 페이지 스크래핑(requests+BS4, trafilatura 폴백)
- **`search_wikipedia(query, lang, top_k, mode)`** — Wikipedia 검색(MediaWiki API, 요약/전문 모드, ko→en 자동 폴백)

⚠ `api_key`는 임베딩·리랭커 호출에 쓰인다. **폴백이 없다.** 비면 검색하지 않고 안내 문자열을 돌려준다.

## 설정

모든 설정은 환경변수(`.env` 지원)에서 읽는다. SSOT는 `rag/config.py`이고, `SEARCH_PROXY`만 `search.py`가 직접 읽는다.

| 변수 | 코드 기본값 | `.env.sample` | 설명 |
|------|--------|--------|------|
| `EMBEDDING_URL` | (빈 값) | `http://localhost:4000/v1` | 임베딩 서버 **base URL**(OpenAI 호환). 라이브러리가 `/embeddings`를 붙인다 |
| `EMBEDDING_MODEL` | (빈 값) | `bge-m3` | 임베딩 모델명. ⚠ 구축 시점과 검색 시점이 같아야 한다 |
| `RERANKER_URL` | (빈 값) | (빈 값) | 리랭커 **전체 엔드포인트**. 예: `http://gw:4000/v1/rerank` |
| `RERANKER_MODEL` | (빈 값) | (빈 값) | 리랭커 모델명. 둘 중 하나라도 비면 리랭킹을 건너뛴다(로그 고지 없음) |
| `RAG_HTTP_TIMEOUT` | `30` | `30` | 임베딩·리랭커 HTTP 타임아웃(초) |
| `KNOWLEDGE_BASE_DIR` | `~/.deepassist/knowledge` | 같음 | 구축된 DB 저장 디렉토리 |
| `SEARCH_PROXY` | (빈 값) | (없음) | 웹 검색용 프록시(예: `socks5://host:port`) |

⚠ **API Key는 환경변수로 받지 않는다.** 호출자가 인자로 넘긴다(서버는 설정 패널에 저장된 키, 없으면 게이트웨이 키 `DEEPASSIST_LITELLM_KEY` —
`deepassist/tools/knowledge.py` `_rag_api_key`, ADR-0016 · CLI는 `--api-key`/대화형 입력). 어떤 키를 어디로 보낼지는
배포 정책이라 호출자가 정한다(`rag/config.py` 머리말).

⚠ **두 URL은 모양이 다르다.** `EMBEDDING_URL`은 base URL, `RERANKER_URL`은 전체 경로다. 섞으면 404가 난다.

## 사용법

### Python API

```python
from rag import MarkdownRAG
from rag.config import load_config, use_config

# --- 마크다운 RAG ---
md_rag = MarkdownRAG(db_store_path="./my_knowledge_db")

# 임베딩·리랭커 키는 use_config 블록 안에서만 보인다(인스턴스에 남지 않는다)
with use_config(load_config(API_KEY)):
    # 단일 .md 파일 또는 .md 파일 폴더에서 구축
    md_rag.build_or_load("/path/to/documents")

    # 검색
    results = md_rag.retrieve("큐 제출 메커니즘은 어떻게 동작하나요?")   # 기본 top_k=8
for doc in results:
    print(doc.metadata["section"], doc.page_content[:200])

```

### 검색 모듈 사용

```python
from rag.search import search_knowledge, build_knowledge_db, list_knowledge_dbs

# Knowledge DB 구축 (마크다운 전용)
print(build_knowledge_db("/path/to/source", api_key=API_KEY))

# 구축된 DB 목록 확인
print(list_knowledge_dbs())

# 전체 DB 검색 (쿼리 키워드로 관련 DB 자동 선택)
print(search_knowledge("NVMe 큐 메커니즘", api_key=API_KEY))

# 특정 DB 검색
print(search_knowledge("Telemetry 로그 페이지", db_path="/path/to/db1,/path/to/db2", api_key=API_KEY))

# 웹 검색 + 스크래핑
from rag.search import search_web_and_scrape
print(search_web_and_scrape("Python async 모범 사례", max_results=3))

# Wikipedia 검색
from rag.search import search_wikipedia
print(search_wikipedia("NVMe", lang="en", mode="full"))
```

### CLI — DB 구축 · 검색

CLI로 DB를 만들고 바로 검색할 수 있다.

**API Key는 실행할 때 따로 입력받는다**(`getpass` 프롬프트, 화면에 찍히지 않음). `--api-key`로
미리 줄 수도 있지만 셸 히스토리와 `ps` 출력에 남으므로 비대화형 실행(CI·파이프)에서만 쓴다.
`.env` 폴백은 없다. `list`·`migrate-bm25`는 임베딩을 부르지 않으므로 키가 필요 없다.

```bash
# 마크다운 파일/폴더 → 벡터 DB 구축 (경로 미지정 시 KNOWLEDGE_BASE_DIR 아래 자동 결정)
python -m rag build /path/to/docs
python -m rag build /path/to/spec.md --db ~/.deepassist/knowledge/spec --force
#   API Key (임베딩·리랭커용): ******

# 구축된 DB 목록 확인
python -m rag list

# 단일 쿼리 (DB 1개면 자동 선택, 여러 개면 번호 선택)
python -m rag query "TEL-3 설명"

# DB 직접 지정 + top_k 변경
python -m rag query "큐 제출 메커니즘" --db ~/.deepassist/knowledge/nvme_abc12345 --top_k 8

# 인터랙티브 모드 (연속 쿼리, quit으로 종료)
python -m rag interactive
python -m rag interactive --db /path/to/db --top_k 4

# 글자 단위로 색인된 BM25를 단어 단위로 다시 저장 (BM25 파일만, 임베딩·키 불필요)
python -m rag migrate-bm25 --dry-run
python -m rag migrate-bm25                 # KNOWLEDGE_BASE_DIR 아래 전부
python -m rag migrate-bm25 --db /path/to/db
```

> ⚠ **2026-11-11 이전에 구축한 DB는 BM25가 글자 단위다**(아래 "BM25 토큰화"). 서버는 로드할 때 메모리에서
> 변환해 쓰지만 매 기동 반복되고(청크 8만 개 기준 약 9초, 검색 락 안), 그동안 다른 사용자의 검색이 기다린다.
> 배포 후 **서버 계정으로** `migrate-bm25`를 한 번 돌린다. 서버가 돌고 있어도 된다(원자적 교체).

인터랙티브 모드는 프롬프트에서 쿼리를 연속으로 받는다.
```
🔎 쿼리 (6): STD-LOG-23 설명
[Q1] 🔍 쿼리: STD-LOG-23 설명
  📊 결과: 6건 (pinned: 2건)
============================================================
  결과 1 [📌 pinned] | 문서: spec.md | 섹션: Logging > STD-LOG-23
  내용: ...
  --------------------------------------------------------
  결과 2 [📌 pinned] | 문서: spec.md | 섹션: Logging > Overview
  내용: ...
  --------------------------------------------------------
  결과 3 [score: 3.45] | 문서: spec.md | 섹션: Logging > Architecture
  내용: ...
📊 8개 결과 (top_k=8 | pinned: 2 | max_score: 3.45)

🔎 쿼리 (8): /top_k 4     ← top_k 실시간 변경
🔎 쿼리 (4): NVMe 큐 메커니즘
  ... 검색 결과 ...
🔎 쿼리 (4): quit          ← 종료
```

### TESTS 기반 테스트

```bash
# __main__.py TESTS 리스트에 정의된 전체 테스트 실행
python -m rag

# 마크다운 테스트만 실행
python -m rag markdown
```

소스 경로와 쿼리는 `rag/__main__.py`의 `TESTS` 리스트에서 설정한다.

### Reranker 운영

리랭커는 **원격 엔드포인트**이고 로컬 모델 다운로드가 필요 없다. 예전의 다운로드 스크립트와
`sentence-transformers` CrossEncoder는 torch 의존과 함께 폐기되었다.

```bash
# .env
RERANKER_URL=http://gw:4000/v1/rerank
RERANKER_MODEL=bge-reranker-v2-m3
```

⚠ `RERANKER_MODEL`은 이전에는 로컬 모델 경로였고, 지금은 게이트웨이에 보낼 **모델 이름**이다.
옛 값(`~/.deepassist/models/reranker`)이 남아 있으면 400/404가 난다(`rag/config.py`가 기동 시 경고한다).

**기본은 비활성이다.** 둘 중 하나라도 비면 리랭킹을 건너뛰고 Ensemble 순서대로 상위 `top_k`를 쓴다.
꺼져 있다는 사실은 기동 로그에 남기지 않는다. 켜진 상태에서 호출이 실패하면 경고를 남기고 같은 폴백을 탄다.
검색이 통째로 실패하지는 않는다.

⚠ 끄려면 **값을 비운 줄을 남겨 둔다**(줄 삭제·주석 처리 금지). 서버 `start.sh`가 `.env`를 `source`로
export하므로, 줄이 없으면 셸에 남은 옛 값이 살아남아 비웠는데도 리랭커가 호출된다.

## 검색 파이프라인 상세

### Query → 결과 전체 흐름

```
에이전트 → rag_search(query)  (서버가 top_k=8을 붙여 search_knowledge 호출)
             │
             ▼
        search.py: DB 자동 선택
        ├─ db_path 지정 시 → 해당 DB만 검색
        └─ db_path 미지정 시 → 쿼리 키워드로 DB명/폴더명 매칭 → 관련 DB 선별
             │
             ▼
        MarkdownRAG.retrieve(query, top_k)
             │
             ▼
        ┌─────────────────────────────────────────┐
        │ ① Term 추출                              │
        │   ├─ Requirement ID: TEL-3, STD-LOG-23   │
        │   │   (다중 하이픈 지원)                  │
        │   └─ 약어: NVMe, PCIe 등 (대문자 2자+)  │
        │                                          │
        │ ② 희귀 용어 판정 (히트 ≤ 10건)          │
        │   ├─ [있음] → 직접 매칭 → pinned         │
        │   │   (metadata["pinned"]=True 태깅)     │
        │   └─ [없음] → Ensemble 검색만 수행       │
        │   ※ term_index 자체가 없는 DB(외부 RAG   │
        │     산출물)는 ①~③을 통째로 건너뛴다     │
        │                                          │
        │ ③ pinned 상한 적용 (MAX_TERM_RATIO=0.5)  │
        │   ├─ 상한 이내 → 그대로 상위 고정        │
        │   └─ 초과 → Reranker로 상위만 선별       │
        │                                          │
        │ ④ Ensemble 검색 (pinned 중복 제거)       │
        │   ├─ FAISS: 벡터 유사도 (k=fetch_k)      │
        │   ├─ BM25: 어휘 매칭 (k=fetch_k)         │
        │   │   fetch_k = top_k×2 (리랭커 켜짐)    │
        │   └─ 가중 병합: BM25 0.4 + FAISS 0.6    │
        │                                          │
        │ ⑤ Reranking (Ensemble 결과만)            │
        │   ├─ 원격 endpoint (RERANKER_URL)        │
        │   ├─ (query, doc) 쌍의 관련성 점수 계산  │
        │   ├─ metadata["rerank_score"] 기록        │
        │   └─ 나머지 슬롯(top_k - pinned) 채움    │
        │                                          │
        │ ⑥ 최종 병합: pinned + reranked = top_k   │
        └─────────────────────────────────────────┘
             │
             ▼
        [복수 DB 시] RRF 병합
        score(doc) = Σ 1/(60 + rank + 1) (각 DB의 순위별)
             │
             ▼
        _format_results() → 포맷된 문자열로 에이전트에 반환
```

### 구축 파이프라인

1. **소스 검증**: `.md` 파일 존재 확인 (없으면 명시적 거부 — 코드 인덱싱은 폐기)
2. **청킹**: 헤더 경계 분할 → 대형 청크 2차 분할
3. **인덱싱**:
   - FAISS 벡터 인덱스 (배치 임베딩, `FAISS_BATCH_SIZE = 10000`)
   - BM25 어휘 인덱스 (도메인 특화 전처리 + 단어 단위 토큰화 `bm25_tokenize`)
   - 용어 인덱스 (Requirement ID·약어 정확 매칭용)
4. **영속화**: 모든 인덱스를 `db_store_path`에 FAISS 인덱스 + pickle 파일로 저장

### BM25 토큰화

`BM25Retriever`의 `preprocess_func`는 **토큰 리스트**를 돌려줘야 한다. 이 리포는 `rag.utils.bm25_tokenize`
(= `bm25_preprocessor`로 정규화 → 공백 분할)를 넘긴다. 2026-11-11까지는 문자열을 돌려주는 `bm25_preprocessor`를
그대로 넘겨 `rank_bm25`가 **글자 단위로** 색인했다. 이 리포의 문서 409청크로 잰 BM25 단독 정확도(본문 단어 5개 질의 405개):

| | 정답 청크 1위 | top-8 안 | 질의당 |
|---|---|---|---|
| 글자 단위(종전) | 43.2% | 81.2% | 1.73 ms |
| 단어 단위(현재) | 94.3% | 100.0% | 0.50 ms |

`load_db()`는 `preprocess_func`가 문자열을 돌려주는 리트리버(판정 `is_char_level_bm25`)를 만나면 자기 청크로
메모리에서 다시 색인하고 WARNING을 남긴다. 디스크 반영은 `python -m rag migrate-bm25`다.

### DB 디렉토리 구성 — 필수 vs 선택

`is_db_exists()`가 요구하는 것은 **아래 2개뿐**이다. 나머지는 이 리포의 빌더가 남기는 부가
산출물이라 없으면 해당 기능만 꺼지고 검색은 계속된다. 그래서 외부 RAG가 만든 DB(FAISS + BM25만 보유)도 검색된다.

| 파일 | 필수 | 없으면 |
|---|---|---|
| `faiss_index/` | ✅ | DB로 인식되지 않음 (검색 제외) |
| `bm25_retriever.pkl` | ✅ | DB로 인식되지 않음 (검색 제외) |
| `term_index.pkl` | ⬜ | 희귀 용어 pinned 없이 **Ensemble(BM25+FAISS)→rerank로 폴백** |
| `doc_meta.pkl` | ⬜ | 문서명(`doc_name`)을 알 수 없어 폴더명으로 표시, 목록 타입 `EXTERNAL` |

> ⚠ **`doc_meta.pkl`은 있는데 `term_index.pkl`만 없다면 외부 DB가 아니라 구축이 중단된 DB다.**
> 구축 순서가 `faiss → bm25 → doc_meta → term_index`이기 때문이다. `load_db()`가 이 조합만 골라
> 경고하며, `force_rebuild=True`로 재구축하면 pinned가 복구된다.

### 검색 결과 형식

#### 마크다운 RAG 결과

```
[결과 1] 문서: NVMe_OCP_2.6spec | 파일: /path/to/spec.md | 섹션: 3.2 TEL-3 Temperature
NVMe OCP 2.6 spec에서 TEL-3는 Temperature Telemetry...
(청크 본문)
--------------------------------------------------
[결과 2] 문서: NVMe_OCP_2.6spec | 파일: /path/to/spec.md | 섹션: 4.1 Telemetry Overview
...
```

**metadata 필드**:

| 필드 | 설명 |
|------|------|
| `source` | 원본 파일 경로 |
| `doc_name` | 문서명 (파일명 기반) |
| `section` | 마크다운 헤더 (소속 섹션) |
| `page` | 페이지 번호 (있는 경우) |
| `pinned` | 키워드 직접 매칭 여부 (`True`/없음) |
| `rerank_score` | 리랭커 관련성 점수 (Reranker 통과 시) |

### Document 객체 구조

`MarkdownRAG.retrieve()`와 `search_knowledge_docs()`는 `langchain_core.documents.Document` 리스트를 돌려준다.

```python
Document(
    page_content="실제 청크 텍스트 내용...",
    metadata={
        # 마크다운: source, doc_name, section, page, requirement_ids
        # 검색 시 추가: pinned, rerank_score
    }
)
```

### top_k

기본값은 **8**이며 `rag/config.py`의 `DEFAULT_TOP_K`가 SSOT다. `search_knowledge()`·`retrieve()`·CLI가 이 값을 쓴다.
⚠ `deepassist/tools/registry.py`의 `rag_search` `extra_kwargs`만 리터럴로 복제하고, `tests/test_rag_config.py`가 일치를 고정한다
(이유는 [`CLAUDE.md`](CLAUDE.md) "top_k · 후보 수").

| 파생값 | 계산 |
|---|---|
| 후보 확보 `fetch_k` | `top_k × 2` (리랭커 켜짐) / `top_k` (꺼짐) |
| 용어 pinned 상한 | `int(top_k × MAX_TERM_RATIO)` = `top_k`의 절반 |
| 리랭커 `top_n` | `top_k − pinned 수` |

## 의존성

**필수:**
- `langchain`, `langchain-core`, `langchain-community`, `langchain-openai` — 앙상블 리트리버·텍스트 분할, 벡터 스토어, 리트리버, 임베딩
- `faiss-cpu` — 벡터 유사도 검색
- `rank-bm25` — BM25 어휘 검색
- `tqdm` — 진행률 표시

리랭커는 별도 패키지가 필요 없다. `requests`로 엔드포인트에 POST한다.

**선택:**
- `duckduckgo-search`, `requests`, `beautifulsoup4` — 웹 검색
- `trafilatura` — 웹 스크래핑 폴백
