# 모듈: rag (`rag/`)

> 규칙만 적는다. 사용법·노브 표는 [`README.md`](README.md), 근거는 각 파일 머리말·docstring, 사고 경위는
> [`memory/trouble_shootings/rag.md`](../memory/trouble_shootings/rag.md), 지도는 [`docs/module-map.md`](../docs/module-map.md).

## 책임

**자기완결 문서 RAG 서브시스템**(`dev_agent_client`에서 재사용). 마크다운을 청킹·임베딩해 FAISS + BM25 하이브리드 + 리랭커로 검색한다.
`search.py`(public API — 서버가 쓰는 seam) · `markdown.py`(청킹 · 용어 인덱스) · `base.py`(임베딩 · FAISS · BM25 · 리랭커) · `config.py`(노브 · 호출 단위 `Config`) · `__main__.py`(CLI).

⚠ **코드 RAG는 폐기되었다. 되살리지 않는다**(코드 인덱싱 모듈 · 심볼/콜그래프 도구 · tree-sitter). 소스 열람은 위임 도구(`mcp__deepassist__glob/grep/read`)로 한다.

## seam (다른 도메인이 의존하는 계약)

`deepassist/tools/knowledge.py`가 `rag.search`의 **`search_knowledge(query, db_path, top_k, api_key)`** 를 이름으로 부른다(`query` · `top_k` · `api_key` 키워드 인자).
시그니처를 바꾸면 `knowledge.py`도 고친다.

- 반환값은 문자열(`SearchText`)이고 **예외를 던지지 않는다.** 실패면 `error`에 사유를 싣는다("DB 없음" · "결과 없음"은 실패가 아니다).
- ⚠ **실패 사유를 버리지 않는다** — `error`가 비면 서버의 실패 로그(`키 출처=…`)가 남지 않는다. 로그에서 키를 지우는 일은 호출자 몫이다.
- `search_knowledge_docs`(Document 반환)는 WARNING을 남기고 `[]`를 돌려준다.

## 임베딩·리랭커 — OpenAI 호환 원격 엔드포인트

체인: SSOT **`rag/config.py`**(`EMBEDDING_*` · `RERANKER_*` — `deepassist/config.py`가 아니다) → `base.py` → `search.py` → `tools/knowledge.py`.
⚠ Ollama 임베딩과 로컬 CrossEncoder는 폐기되었다. 되살리지 않는다.

- ⚠ **두 URL은 모양이 다르다.** `EMBEDDING_URL`은 base URL(라이브러리가 `/embeddings`를 붙인다), `RERANKER_URL`은 POST하는 전체 경로다.
- ⚠ **임베딩 모델을 바꾸면 DB를 재구축한다**(로드는 통과하고 검색에서 깨지거나 무의미한 결과가 나온다).
- **리랭커는 기본 비활성이다**(두 값이 빈 값 — 둘 다 채우면 켜진다). 꺼진 사실을 기동 로그에 남기지 않는다.
  ⚠ **끄려면 `.env`에 빈 값 줄을 남긴다**(줄을 지우면 `start.sh`의 `source`와 python-dotenv가 셸의 옛 값을 살린다).
- `OpenAIEmbeddings`는 `check_embedding_ctx_length=False` · `tiktoken_enabled=False`로 만든다(호환 서버가 토큰 ID 배열을 거부한다).
- rerank 응답의 변형(숫자 문자열 · 중복 index · `top_n` 미달)은 `_parse_rerank_results` · `rerank_documents`가 수용 · 중복 제거 · 원본 순서 보충(+WARNING)으로
  흡수한다 — 조용히 버리지 않는다. HTTP 오류는 응답 본문 앞부분을 함께 올린다.
- BM25 리트리버는 `Document` 객체를 재사용한다 — 보충 경로는 `metadata["rerank_score"]` 잔재를 지운다.

## 자격증명 — 호출 단위

- **키의 출처는 호출자가 정한다**(`load_config(api_key)`). 서버 쪽 순서는 `tools/knowledge.py` `_rag_api_key`(ADR-0016, `deepassist/tools/CLAUDE.md`). CLI는
  `--api-key` 또는 대화형 입력.
- ⚠ **API Key를 인스턴스나 모듈 전역에 두지 않는다.** `search.py`의 `_rag_cache`는 모든 세션이 공유한다(먼저 접속한 사람의 키로 다음 사람의 질의가
  나간다 — 단일 클라 테스트는 통과한다). `Config`는 `use_config()`의 ContextVar로 호출 단위다. 고정 `tests/test_rag_config.py`(음성 대조 — 약화 금지).
- ⚠ **`rag/`에 폴백 키를 두지 않고 키를 `.env`·환경변수에서 읽지 않는다**(엔드포인트·모델 노브는 `rag/config.py`가 읽는다). 키가 비면 `search_knowledge()`는 예외 대신 안내 문자열을 돌려준다.
- ⚠ `rag/config.py`는 표준 라이브러리와 python-dotenv에만 의존한다(테스트가 이 파일만 로드한다).

## top_k · 후보 수 (k)

- **`config.DEFAULT_TOP_K`가 SSOT.** ⚠ 복제는 `deepassist/tools/registry.py`의 `rag_search` `extra_kwargs` 한 곳 — 양쪽을 함께 고친다(`tests/test_rag_config.py`).
- **후보 수는 `BaseRAG.set_k()` 하나로 BM25·FAISS 양쪽에** 맞춘다(`search_kwargs["k"]`를 제자리 수정 — 속성 재대입은 조용히 무효일 수 있다).
  캐시된 인스턴스의 상태를 바꾸므로 호출 직렬화(`knowledge._rag_lock`)에 의존한다.
- **참조 없는 설정을 두지 않는다**(`test_dead_env_knobs_are_gone`). 되살리려면 읽는 코드와 함께.

## 문서 RAG 무손상 규칙 (필수)

- **`rag.utils`의 `bm25_preprocessor` · `bm25_tokenize`는 이름·위치를 바꾸지 않는다**(`rag/__init__.py` 재노출 포함). `bm25_retriever.pkl`이 정의 위치로
  직렬화한다. ⚠ `bm25_tokenize`로 구축한 DB는 그 이전 코드로 되돌리면 로드되지 않는다.
- ⚠ **BM25 `preprocess_func`는 토큰 리스트를 돌려준다**(문자열이면 글자 단위로 색인되고 오류 없이 결과만 나빠진다). `load_db()`는 글자 단위
  리트리버(`is_char_level_bm25`)를 메모리에서 다시 색인한다 — 이 변환은 `knowledge._rag_lock` 안에서 돌아 느리므로, **배포 후
  `python -m rag migrate-bm25`를 돌리는 것이 적용 절차다.** 고정 `tests/test_bm25_tokenize.py`.
- `_format_results`의 헤더 필드(`source` · `doc_name` · `section`(`Header 2` 폴백) · `page`)를 지우지 않는다(표시가 조용히 손상된다).
- 과거 코드 RAG DB는 `_is_code_db()`가 목록·로드에서 제외한다. 없애면 문서 검색이 오염된다.
- **DB 필수 파일은 `faiss_index` · `bm25_retriever.pkl` 둘뿐이다**(`is_db_exists()`). `term_index.pkl` · `doc_meta.pkl`을 필수로 올리지 않는다(외부 RAG DB가
  통째로 빠진다). `doc_meta.pkl`만 있고 `term_index.pkl`이 없으면 구축이 중단된 DB다(`load_db()`가 경고).
- **자동 DB 경로의 정의는 `config.auto_db_path()` 하나다.** 경로 계산을 복제하지 않는다(`test_build_and_cli_use_the_single_auto_db_path`).

## 경계 규칙

- `rag/`는 `deepassist/`를 import하지 않는다(역의존 금지).
- `from rag.X` 절대 import를 쓰므로 리포 루트에서 실행한다.
- 무거운 의존성(langchain · faiss · langchain-openai)은 호출부(`knowledge.py`)가 지연 import한다 — rag 내부에서 top-level 필수로 만들 때 주의.

## 검증

```bash
python -m py_compile rag/*.py
python -m pytest tests/test_rag_config.py tests/test_knowledge_api_key.py tests/test_bm25_tokenize.py -q
python -m rag list                          # 문서 DB 목록 (코드 DB는 제외되어야 정상)
python -m rag migrate-bm25 --dry-run        # 글자 단위 BM25가 남은 DB 확인
python -m rag query "<실제 문서 쿼리>"        # 검색 회귀 확인 (구축은 build <소스경로>)
```

⚠ API Key는 실행 시 입력받는다(폴백 없음). `--api-key`는 셸 히스토리에 남으므로 비대화형 실행에서만 쓴다.
