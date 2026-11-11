# 모듈: rag (`rag/`)

> 세션 스코프 컨텍스트. 사용법·노브 표는 [`README.md`](README.md), 전체 지도는 [`docs/module-map.md`](../docs/module-map.md),
> 사고 경위는 [`memory/trouble_shootings/rag.md`](../memory/trouble_shootings/rag.md)에 있다. 동작 원리는 각 파일 머리말과 docstring이 맡고,
> 여기에는 지켜야 할 규칙만 적는다.

## 책임

`rag/`는 **자기완결 지식/벡터 서브시스템**이다(`dev_agent_client`에서 재사용). 마크다운 기술문서를 청킹·임베딩해 벡터 DB에
저장하고 의미 검색(FAISS + BM25 하이브리드 + 리랭커)을 제공한다. `search.py`는 public API 진입점(서버가 쓰는 seam),
`markdown.py`는 헤더 경계 청킹·용어 인덱스, `base.py`는 임베딩·FAISS·BM25·리랭커 공통 기반, `config.py`는 노브와 호출 단위
`Config`, `constants.py`·`utils.py`는 패턴·전처리, `__main__.py`는 CLI다.

⚠ **코드 RAG는 폐기되었다. 되살리지 않는다.** 코드 인덱싱 모듈(code.py·models.py·enricher.py, parser/·chunker/·storage/),
심볼/아웃라인/콜그래프 도구, tree-sitter 의존성은 삭제되었다. 소스코드 열람은 위임 도구(`mcp__deepassist__glob/grep/read`)로
클라 워크스페이스에서 한다.

## seam (다른 도메인이 의존하는 계약)

`deepassist/tools/knowledge.py`가 `rag.search`의 **`search_knowledge(query, db_path, top_k, api_key)`** 를 이름으로 부르고
`query`·`top_k`·`api_key`를 키워드 인자로 넘긴다. 시그니처를 바꾸면 `knowledge.py`도 함께 고친다.

- 반환값은 문자열(`SearchText`, `str` 하위 클래스)이고 예외를 던지지 않는다. 실패(설정 문제, 검색 중 예외)면 `error`에 사유를 싣는다.
  "DB 없음"·"결과 없음"은 실패가 아니다.
- ⚠ **실패 사유를 버리지 않는다.** `error`가 비면 서버의 실패 로그(`키 출처=…`)가 남지 않는다. `error`에는 예외 원문이 들어가므로
  로그에서 키를 지우는 일은 호출자 몫이다.
- `search_knowledge_docs`(Document 반환)는 설정 문제와 예외를 WARNING으로 남기고 `[]`를 돌려준다.

## 임베딩·리랭커 — OpenAI 호환 원격 엔드포인트

둘 다 HTTP로 나간다. 임베딩은 `langchain_openai.OpenAIEmbeddings`(`EMBEDDING_URL`·`EMBEDDING_MODEL`), 리랭커는 `requests` 직접 POST
(`RERANKER_URL`·`RERANKER_MODEL`)다. 노브의 SSOT는 `rag/config.py`이고 `deepassist/config.py`가 아니다. ⚠ Ollama 임베딩과 로컬
CrossEncoder는 폐기되었다. 되살리지 않는다.

- ⚠ **두 URL은 모양이 다르다.** `EMBEDDING_URL`은 base URL(라이브러리가 `/embeddings`를 붙인다), `RERANKER_URL`은 POST하는 전체 경로다.
  섞으면 404가 난다.
- ⚠ **임베딩 모델을 바꾸면 DB를 재구축한다.** 차원·공간이 어긋나도 로드는 통과하고, 검색 시점에 깨지거나 무의미한 결과를 낸다.
- **리랭커는 기본 비활성이다**(`.env.sample`의 두 값이 빈 값). 둘 다 채우면 켜지고, 꺼져 있으면 Ensemble 순서 상위 top_k를 쓴다.
  꺼진 사실은 기동 로그에 남기지 않는다(`tests/test_rag_config.py::test_disabled_reranker_is_silent`). 실효값은 `rag.config.RERANKER_URL`로 본다.
- ⚠ **리랭커를 끄려면 빈 값 줄을 남긴다.** 줄을 지우거나 주석 처리하지 않는다. `start.sh`가 `.env`를 `source`하므로 줄이 없으면 셸의 옛 값이
  살아남고, python-dotenv도 기존 환경변수를 덮지 않는다.
- `OpenAIEmbeddings`는 `check_embedding_ctx_length=False`·`tiktoken_enabled=False`로 만든다(`_RuntimeEmbeddings._client`). OpenAI 호환 서버
  (vLLM·TEI·infinity)가 tiktoken 토큰 ID 배열을 거부하는 경우가 있어 원문 문자열을 보낸다.
- rerank 응답은 게이트웨이마다 다르다. `index`·점수가 숫자 문자열로 오거나, 같은 index가 두 번 오거나, `top_n`보다 적게 온다.
  `_parse_rerank_results`·`rerank_documents`가 수용·중복 제거·원본 순서 보충(+WARNING)으로 흡수한다. 조용히 버리면 결과가 이유 없이 줄어든다.
- rerank HTTP 오류는 응답 본문 앞 300자를 함께 올린다. 상태코드만으로는 모델명 오타와 인증 실패를 가를 수 없다.
- BM25 리트리버는 같은 `Document` 객체를 질의마다 재사용하므로 `metadata["rerank_score"]`가 잔재로 남을 수 있다. 보충 경로는 점수를 지우고
  (`test_backfilled_documents_drop_a_stale_score`), 폴백 경로(원본 상위 top_k)는 지우지 않는다.

## 자격증명 — 호출 단위

- **키의 출처는 호출자가 정한다.** 이 패키지는 `load_config(api_key)`로 받기만 한다. 서버는 `tools/knowledge.py`의 `_rag_api_key(session)`이
  패널에 저장된 키(`provider_config.rag_api_key`, 프로바이더 무관), 없으면 게이트웨이 키 순으로 넘긴다(ADR-0016, 경위는 `deepassist/tools/CLAUDE.md`).
  CLI는 `--api-key` 또는 대화형 입력을 쓴다.
- ⚠ **API Key를 인스턴스나 모듈 전역에 두지 않는다.** `search.py`의 `_rag_cache`는 모든 세션이 공유한다. 키를 구워 넣으면 먼저 접속한 사람의
  키로 다음 사람의 질의가 임베딩되고, 단일 클라 테스트는 모두 통과한다.
- `Config`는 호출 단위다. `use_config()`가 ContextVar에 싣고 `_RuntimeEmbeddings`가 `active_config()`로 조회한다. 캐시에는 인덱스만 남고 키는
  어디에도 남지 않는다. `tests/test_rag_config.py`가 음성 대조와 함께 고정한다. 약화시키지 않는다.
- ⚠ **`rag/`에 폴백 키를 두지 않는다.** `.env`를 여기서 읽으면 배포 정책이 호출자와 rag 두 곳으로 갈린다. 키가 비면 `search_knowledge()`는
  예외 대신 안내 문자열을 돌려준다. 트레이스백은 모델이 원인을 모른 채 재시도하게 만든다.
- ⚠ `rag/config.py`는 표준 라이브러리와 python-dotenv에만 의존한다. 테스트가 패키지 `__init__`(langchain·faiss)을 거치지 않고 이 파일만 로드한다.

## top_k · 후보 수 (k)

- **`config.DEFAULT_TOP_K`가 SSOT이다**(현재 8). ⚠ 복제는 `deepassist/tools/registry.py`의 `rag_search` `extra_kwargs` 한 곳뿐이다.
  모듈 정의 시점에 값이 필요한데 rag를 import하면 부팅이 langchain에 묶이기 때문이다. 양쪽을 함께 고친다(`tests/test_rag_config.py`).
- **검색 시점 후보 수는 `BaseRAG.set_k()` 하나로 BM25·FAISS 양쪽에 맞춘다.** `set_k()`는 `search_kwargs["k"]`를 제자리에서 고친다.
  langchain 리트리버는 pydantic 모델이라 속성 재대입이 막힐 수 있다. ⚠ 예전의 `vector_store.override_search_kwargs`는 langchain에 없는
  속성이라 오류 없이 무효였다(FAISS가 8개만 가져왔다). `set_k()`는 캐시된 인스턴스의 상태를 바꾸므로 호출 직렬화(`knowledge._rag_lock`)에 의존한다.
- **참조 없는 설정을 두지 않는다.** `CHUNK_*`·`*_FUNCTION_THRESHOLD`·`RETRIEVAL_*` 일곱 개는 선언만 남아 있다가 제거되었다
  (`test_dead_env_knobs_are_gone`). 되살리려면 읽는 코드와 함께 넣는다.

## 문서 RAG 무손상 규칙 (필수)

- **`rag.utils`의 `bm25_preprocessor`·`bm25_tokenize`는 이름·위치를 바꾸지 않는다**(`rag/__init__.py` 재노출도 유지). `bm25_retriever.pkl`이
  토큰화 함수를 정의 위치(`rag.utils.<이름>`)로 직렬화한다 — 2026-11-11 이전 DB는 `bm25_preprocessor`, 이후 DB는 `bm25_tokenize`.
  ⚠ 그래서 이후 구축한 DB는 그 이전 코드로 되돌리면 로드되지 않는다.
- ⚠ **BM25 `preprocess_func`는 토큰 리스트를 돌려줘야 한다.** 문자열을 넘기면 `rank_bm25`가 글자 단위로 색인하고, 오류 없이 결과만 나빠진다
  (종전 결함). 빌더는 `bm25_tokenize`를 넘기고, `load_db()`는 글자 단위 리트리버(`is_char_level_bm25`, 반환 타입으로 판정)를 자기 청크로
  메모리에서 다시 색인한다. 디스크 반영은 `python -m rag migrate-bm25`(BM25 파일만, 키 불필요, 원자적 교체·권한 비트 보존).
  ⚠ 메모리 변환은 `knowledge._rag_lock` 안에서 돈다(청크 8만 개 약 9초) — 배포 후 마이그레이션을 돌리는 것이 적용 절차다.
  고정 `tests/test_bm25_tokenize.py`(음성 대조 포함).
- `_format_results`의 헤더는 `source`·`doc_name`·`section`(`Header 2` 폴백)·`page`를 쓴다(`markdown.py`가 심는 메타데이터). 필드를 지우면
  표시가 조용히 손상된다.
- 과거 코드 RAG DB(`symbol_index.pkl`·`project_meta.pkl` 보유)는 `_is_code_db()`가 목록·로드에서 제외한다. 없애면 문서 검색 결과가 오염된다.
- **DB 필수 파일은 `faiss_index`·`bm25_retriever.pkl` 둘뿐이다**(`is_db_exists()`). `term_index.pkl`·`doc_meta.pkl`은 선택이며 다시 필수로
  올리지 않는다. 외부 RAG DB에는 없어서 그 DB가 통째로 검색에서 빠진다. 폴백 경로는 `MarkdownRAG.retrieve()` docstring에 있다.
- ⚠ `doc_meta.pkl`은 있는데 `term_index.pkl`만 없으면 구축이 중단된 DB다(구축 순서: faiss → bm25 → doc_meta → term_index).
  `load_db()`가 이 경우만 경고한다.
- **자동 DB 경로의 정의는 `config.auto_db_path()` 하나다.** 구축과 검색 목록이 같은 `KNOWLEDGE_BASE_DIR`를 봐야 한다
  (`test_build_and_cli_use_the_single_auto_db_path`). 경로 계산을 다른 파일에 복제하지 않는다.

## 경계 규칙

- `rag/`는 자기완결이다. `deepassist/`를 import하지 않는다(역의존 금지).
- `from rag.X` 절대 import를 쓰므로 리포 루트에서 실행한다(`python -m deepassist.main` · `python -m rag`).
- 무거운 의존성(langchain·faiss·langchain-openai)은 호출부(`knowledge.py`)가 지연 import하고 graceful하게 처리한다. rag 내부에서 이를
  top-level 필수 의존으로 만들 때 주의한다.

## 검증

```bash
python -m py_compile rag/*.py
python -m pytest tests/test_rag_config.py tests/test_knowledge_api_key.py tests/test_bm25_tokenize.py -q
python -m rag list                          # 문서 DB 목록 (코드 DB는 제외되어야 정상)
python -m rag migrate-bm25 --dry-run        # 글자 단위 BM25가 남은 DB 확인
python -m rag build <소스경로>               # 구축 (API Key를 프롬프트로 입력)
python -m rag query "<실제 문서 쿼리>"        # 검색 회귀 확인
```

⚠ API Key는 실행 시 입력받는다(폴백 없음). `--api-key`는 셸 히스토리에 남으므로 비대화형 실행에서만 쓴다.
임베딩·리랭커 엔드포인트는 서버에서 도달 가능해야 한다.
