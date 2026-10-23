# 모듈: rag (`rag/`)

> 세션 스코프 컨텍스트. 사용법은 [`README.md`](README.md), 전체 지도는 [`docs/module-map.md`](../docs/module-map.md).

## 책임

**자기완결 지식/벡터 서브시스템**(`dev_agent_client`에서 재사용). **마크다운 기술문서**를 청킹·임베딩해 벡터 DB에
저장하고 의미 검색(FAISS + BM25 하이브리드 + 리랭커)을 제공한다.

- `search.py` — public API 진입점(서버가 쓰는 seam). `markdown.py` — 헤더 경계 청킹·용어 인덱스. `base.py` — 임베딩/FAISS/BM25/리랭커
  공통 기반. `constants.py`·`utils.py` — 패턴·전처리. 각 모듈의 동작 원리는 그 파일 머리말에 있다.

> ⚠ **코드 RAG는 폐기되었다.** `code.py`·`parser/`·`chunker/`·`storage/`·`models.py`·`enricher.py`와 심볼/아웃라인/콜그래프 도구,
> tree-sitter 의존성이 모두 제거되었다. 소스코드 열람은 위임 도구(`mcp__deepassist__glob/grep/read`)로 클라 워크스페이스에서 한다. 되살리지 말 것.

## seam (다른 도메인이 의존하는 계약)

`deepassist/tools/knowledge.py`가 `rag.search`의 **`search_knowledge(query, top_k, api_key)`** 를 이름으로 호출한다.
시그니처를 바꾸면 `knowledge.py`도 함께 고칠 것.

- 반환값은 **문자열**(`SearchText` — `str` 하위 클래스)이고, 실패(설정 문제 · 검색 중 예외)면 `error`에 사유가 실린다. "DB 없음"·"결과 없음"은
  실패가 아니다. ⚠ 예외를 문자열로 바꾸는 계약은 유지하되 **실패 사유를 버리지 말 것** — 예전에는 사유가 문자열 안에만 있어 서버의 실패 로그
  (`키 출처=…`)가 한 번도 남지 않았다(2026-10-23). `error`에는 예외 원문이 들어가므로 로그에서 키를 지우는 것은 호출자 몫이다.
- `search_knowledge_docs`(Document 반환)는 돌려줄 문자열이 없으므로 설정 문제·예외를 **WARNING**으로 남기고 `[]`를 돌려준다.

## 임베딩·리랭커 — OpenAI 호환 원격 엔드포인트 (자격증명은 호출 단위)

**둘 다 HTTP로 나간다.** 임베딩은 `langchain_openai.OpenAIEmbeddings`(`.env EMBEDDING_URL`·`EMBEDDING_MODEL`), 리랭커는
`RERANKER_URL`·`RERANKER_MODEL`에 `requests`로 직접 POST(`base.py` 머리말). ⚠ Ollama 임베딩·로컬 CrossEncoder는 폐기 — 되살리지 말 것.

**리랭커는 기본 비활성**(2026-10-05 운영 결정 — `.env.sample`의 두 값이 빈 값). 둘 다 채우면 켜지고, 꺼져 있으면 Ensemble 순서
상위 top_k를 쓴다. 꺼진 사실은 기동 로그에 남기지 않는다(`tests/test_rag_config.py::test_disabled_reranker_is_silent`) — 실효값은
`rag.config.RERANKER_URL`을 직접 본다. ⚠ **끄려면 빈 값으로 두되 줄을 지우거나 주석 처리하지 말 것** — `start.sh`가 `.env`를 `source`하므로
줄이 없으면 셸의 옛 값이 살아남고 python-dotenv도 기존 환경변수를 덮지 않는다("비웠는데 호출된다" 신고의 유력 후보, `memory/trouble_shootings/rag.md`).

- ⚠ **두 URL은 모양이 다르다.** `EMBEDDING_URL`은 base URL(라이브러리가 `/embeddings`를 붙인다), `RERANKER_URL`은 POST하는 전체 경로. 섞으면 404.
- `OpenAIEmbeddings`는 `check_embedding_ctx_length=False`·`tiktoken_enabled=False`로 만든다 — OpenAI 호환 서버(vLLM·TEI·infinity)가 tiktoken
  토큰 ID 배열을 거부하는 경우가 있어 원문 문자열을 보낸다(`_RuntimeEmbeddings._client`, `tests/test_rag_config.py`).
- rerank 응답은 게이트웨이마다 다르다(실측): `index`·점수가 숫자 문자열로, 같은 index가 두 번, `top_n`보다 적게. `_parse_rerank_results`·
  `rerank_documents`가 수용·중복 제거·원본 순서 보충(+WARNING)으로 흡수한다 — 조용히 버리면 결과가 이유 없이 줄어든다. HTTP 오류는 응답 본문
  앞 300자를 함께 올린다(상태코드만으로는 모델명 오타와 인증 실패를 가를 수 없다).
- BM25 리트리버는 같은 `Document` 객체를 질의마다 재사용해 `metadata["rerank_score"]`가 잔재로 남을 수 있다 — 보충 경로는 점수를 지운다
  (`test_backfilled_documents_drop_a_stale_score`); 폴백 경로(원본 상위 top_k)는 종전대로.
- **키의 출처는 호출자가 정한다 — 이 패키지는 `load_config(api_key)`로 받기만 한다.** 서버는 `tools/knowledge.py`의 `_rag_api_key(session)`이
  **패널에 저장된 키(프로바이더 무관, `provider_config.rag_api_key`) → 없으면 게이트웨이 키** 순으로 넘기고(ADR-0016 — 게이트웨이 키만 쓰다 실운영에서 401로 전원 불가였던 경위는
  `deepassist/tools/CLAUDE.md`), CLI는 `--api-key`/대화형 입력. 세션마다 키가 다르므로 아래 호출 단위 격리가 **실제로 쓰인다**.
- ⚠ **API Key를 인스턴스·모듈 전역에 두지 말 것.** `search.py`의 `_rag_cache`는 **모든 세션이 공유**한다 — 키를 구워 넣으면 먼저 접속한 사람의
  키로 다음 사람의 질의가 임베딩된다(단일 클라 테스트는 100% 통과). `Config`는 호출 단위(`use_config()` ContextVar → `_RuntimeEmbeddings`가
  `active_config()`로 조회 — 구조는 `config.py`·`base.py` 머리말). **캐시에는 인덱스만, 키는 어디에도 남지 않는다.** 고정: `tests/test_rag_config.py`
  (음성 대조 포함) — 약화시키지 말 것.
- **`rag/`에 폴백 키를 두지 마라.** `.env`를 여기서 읽으면 배포 정책이 호출자·rag 두 곳으로 갈린다. 키가 비면 `search_knowledge()`가 사람이
  읽을 안내 문자열을 돌려준다(예외 아님 — 트레이스백은 모델이 원인을 모른 채 재시도하게 만든다).
- ⚠ **임베딩 모델을 바꾸면 DB를 재구축해야 한다.** 차원·공간이 어긋나면 로드는 통과하고 **검색 시점에** 깨진다(또는 조용히 무의미한 결과).
- ⚠ `rag/config.py`는 **표준 라이브러리 + python-dotenv에만** 의존한다 — 테스트가 패키지 `__init__`(→ langchain·faiss)을 거치지 않고 이 파일만 로드한다.

## top_k · 후보 수 (k)

- **`config.DEFAULT_TOP_K`가 SSOT**(현재 8). ⚠ **한 곳만 복제** — `deepassist/tools/registry.py`의 `rag_search` `extra_kwargs`(모듈 정의 시점에
  값이 필요한데 rag를 import하면 부팅이 langchain에 묶인다). 양쪽을 함께 고칠 것(`tests/test_rag_config.py`).
- **검색 시점 후보 수는 `BaseRAG.set_k()` 하나로** — BM25와 FAISS 양쪽. ⚠ 예전의 `vector_store.override_search_kwargs`는 langchain에 없는 속성이라
  무효였고 FAISS는 계속 8개만 가져왔다(오류 없이 리랭커 후보만 줄었다). `set_k()`는 `search_kwargs["k"]`를 제자리에서 고친다(속성 재대입 아님 —
  langchain 리트리버는 pydantic 모델이라 대입이 막힐 수 있다).
- **참조 없는 설정을 두지 말 것.** `CHUNK_*`·`*_FUNCTION_THRESHOLD`·`RETRIEVAL_*` 일곱 개가 선언만 남아 있다가 2026-08-26 제거됐다 — 되살리려면 읽는 코드와 함께.

## 문서 RAG 무손상 규칙 (필수)

- **`rag/__init__.py`의 `bm25_preprocessor` 재노출을 지우지 말 것** — 기존 `.pkl`(BM25Retriever)이 `rag.bm25_preprocessor` 경로로 함수 참조를
  직렬화해 두어, 사라지면 기존 문서 DB 로드가 깨진다.
- `_format_results`의 마크다운 헤더는 `source`·`doc_name`·`section`(`Header 2` 폴백)·`page`를 쓴다(`markdown.py`가 심는 메타데이터) — 필드를 지우면 표시가 조용히 손상된다.
- 과거 코드 RAG DB(`symbol_index.pkl`/`project_meta.pkl` 보유)는 `_is_code_db()`가 목록·로드에서 제외한다 — 없애면 문서 검색 결과가 오염된다.
- **DB 필수 파일은 `faiss_index`·`bm25_retriever.pkl` 둘뿐**(`is_db_exists()`). `term_index.pkl`·`doc_meta.pkl`은 선택 — **다시 필수로 올리지 말 것**
  (외부 RAG DB에는 없어 통째로 빠진다; 폴백 경로는 `search.py` 머리말). ⚠ `doc_meta.pkl`은 있는데 `term_index.pkl`만 없으면 **구축이 중단된 DB**다
  (순서: faiss → bm25 → doc_meta → term_index) — `load_db()`가 이 경우만 경고한다.

## 경계 규칙

- `rag/`는 **자기완결** — `deepassist/`를 import하지 않는다(역의존 금지).
- `from rag.X` 절대 import를 쓰므로 **리포 루트에서 실행**해야 한다(`python -m deepassist.main` · `python -m rag`).
- 무거운 의존성(langchain·faiss·langchain-openai)은 호출부(`knowledge.py`)가 지연 import + graceful 처리한다 — rag 내부에서 top-level 필수화 주의.

## 검증

```bash
python -m py_compile rag/*.py
python -m pytest tests/test_rag_config.py tests/test_knowledge_api_key.py -q
python -m rag list                          # 문서 DB 목록 (코드 DB는 제외되어야 정상)
python -m rag build <소스경로>               # 구축 (API Key를 프롬프트로 입력)
python -m rag query "<실제 문서 쿼리>"        # 검색 회귀 확인
```

⚠ API Key는 **실행 시 입력받는다**(폴백 없음). `--api-key`는 셸 히스토리에 남으므로 비대화형에서만. 임베딩·리랭커 엔드포인트는 **서버에서 도달 가능**해야 한다.
