# 트러블슈팅 — rag

> 도메인: `rag/` — 자기완결 문서 지식/벡터 서브시스템(markdown·base·search, **마크다운 전용**).
> `rag.search`의 public 함수 시그니처가 `tools/knowledge.py`와의 seam. `rag/`는 절대 import라
> **리포 루트에서 실행**(`python -m deepassist.main`)해야 해석된다. 작성법·양식은 [README](README.md).
> 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-11-11 | [BM25가 글자 단위로 색인되고 있었다 — 문자열을 돌려주는 전처리를 `preprocess_func`로 넘겼다](#bm25가-글자-단위로-색인되고-있었다--문자열을-돌려주는-전처리를-preprocess_func로-넘겼다) | 해결(`bm25_tokenize` + 로드 시 메모리 변환 + `migrate-bm25`) · 실측 + 음성 대조 · 운영 DB 마이그레이션 미확인 |
| 2026-10-23 | [임베딩 401에도 키 출처 로그가 한 건도 남지 않았다 — rag가 예외를 문자열로 바꿔 돌려줘 knowledge의 except에 닿지 않았다](#임베딩-401에도-키-출처-로그가-한-건도-남지-않았다--rag가-예외를-문자열로-바꿔-돌려줘-knowledge의-except에-닿지-않았다) | 해결 (`rag.search.SearchText.error` + `knowledge._call_sync`) · 운영 레벨(WARNING) 실서버 확인 · 음성 대조 |
| 2026-10-23 | [UI에 넣은 API Key가 RAG에 전달되지 않아 임베딩 401 — 게이트웨이 키만 쓰던 ADR-0012의 전제가 운영에서 틀렸다](#ui에-넣은-api-key가-rag에-전달되지-않아-임베딩-401--게이트웨이-키만-쓰던-adr-0012의-전제가-운영에서-틀렸다) | 해결(패널 키 → 게이트웨이 키 두 단계, ADR-0016) · 실측 + 음성 대조 |
| 2026-10-11 | [KNOWLEDGE_BASE_DIR를 바꾸면 --db 없이 구축한 DB를 검색이 못 찾는다 — 경로 계산의 사본](#knowledge_base_dir를-바꾸면---db-없이-구축한-db를-검색이-못-찾는다--경로-계산의-사본) | 해결(정의를 `rag/config.py` 하나로) · 실측 + 음성 대조 |
| 2026-10-05 | [리랭커를 비웠는데 호출되고 실패 — 기본 비활성으로 전환](#리랭커를-비웠는데-호출되고-실패--기본-비활성으로-전환) | 운영 결정(비활성) · 원인 미확정 |
| 2026-09-16 | [vLLM을 고르면 문서 검색이 안 됨 — RAG 키를 사용자 프로바이더 키에서 가져왔다](#vllm을-고르면-문서-검색이-안-됨--rag-키를-사용자-프로바이더-키에서-가져왔다) | 해결 |
| 2026-08-26 | [임베딩·리랭커를 OpenAI 호환 엔드포인트로 — 캐시에 남는 남의 API Key](#임베딩리랭커를-openai-호환-엔드포인트로--캐시에-남는-남의-api-key) | 해결 |
| 2026-08-25 | [외부 RAG DB가 검색에서 빠짐 — term_index를 존재 조건으로 삼았다](#외부-rag-db가-검색에서-빠짐--term_index를-존재-조건으로-삼았다) | 해결 |
| 2026-07-29 | [코드 RAG 폐기 — 문서 RAG를 깨뜨리지 않고 분리하기](#코드-rag-폐기--문서-rag를-깨뜨리지-않고-분리하기) | 해결 |

---

## BM25가 글자 단위로 색인되고 있었다 — 문자열을 돌려주는 전처리를 `preprocess_func`로 넘겼다
- **날짜** 2026-11-11 · **기준 커밋** `d32b9fb` · 고정 `tests/test_bm25_tokenize.py`

### 증상
없었다 — 오류도 경고도 나지 않고 검색은 결과를 냈다. "문서를 늘리면 성능이 어떻게 되나"를 살피다 BM25 질의 비용이
질의 **글자 수**에 비례하는 것을 보고 찾았다. 색인을 열어 보면 토큰이 `['n', 'v', 'm', 'e', ' ', '컨', '트', ...]`였다.

### 원인
`BM25Retriever.from_documents(preprocess_func=...)`는 **토큰 리스트**를 돌려주는 함수를 받는데(기본값 `text.split()`),
빌더가 **문자열**을 돌려주는 `rag.utils.bm25_preprocessor`를 그대로 넘겼다. `rank_bm25`는 문서를 `for word in document`로
순회하므로 문자열이면 글자가 토큰이 된다. 질의도 같은 함수를 지나 글자 단위가 되어 색인과 질의는 서로 맞았고, 그래서 아무것도 깨지지 않았다.
"nvme"는 n·v·m·e가 많은 아무 청크와 매칭되고, 공백도 토큰이었다.

### 영향 (이 리포 문서 409청크, BM25 단독, 본문 단어 5개 질의 405개)
정답 청크 1위 43.2% → 94.3%, top-8 안 81.2% → 100.0%, 질의당 1.73 → 0.50 ms. 합성 8만 청크에서는 질의당 673 → 207 ms.
Ensemble(BM25 0.4 + FAISS 0.6)이라 최종 결과에 미친 크기는 FAISS가 얼마나 메웠느냐에 따라 다르다 — 운영 DB로 재지 않았다(미확인).

### 해결
- `rag.utils.bm25_tokenize`(정규화 → 공백 분할)를 빌더가 넘긴다. `bm25_preprocessor`는 그대로 둔다 — 기존 pickle이 이 이름으로 참조한다.
- `MarkdownRAG.load_db()`가 `is_char_level_bm25()`(반환 타입이 `str`인가)로 기존 DB를 알아보고 **자기 청크로 메모리에서 다시 색인**한다.
  BM25는 임베딩을 쓰지 않으므로 재구축과 결과가 같고 API Key도 필요 없다. k와 k1·b·epsilon은 보존한다.
- 디스크 반영은 `python -m rag migrate-bm25`. BM25 파일만 원자적으로 교체하고 기존 파일의 권한 비트를 이어받는다
  (`mkstemp`의 0600 그대로면 다른 계정으로 돌린 마이그레이션이 서버의 읽기 권한을 빼앗는다 — 구현 중 실측으로 발견).

### 적용 절차
1. 서버 배포 → 재기동. 첫 검색 때 DB마다 WARNING(`migrate-bm25` 안내)과 함께 메모리 변환(8만 청크 약 9초, `knowledge._rag_lock` 안).
2. 서버 계정으로 `python -m rag migrate-bm25 --dry-run` → `python -m rag migrate-bm25`. 서버를 멈출 필요 없다.
3. 다음 기동부터 변환 없이 로드된다. `migrate-bm25`를 다시 돌리면 전부 "이미 단어 단위"여야 한다.

### 검증
- 음성 대조: 빌더·로드 경로를 수정 전으로 되돌리면 `test_builder_indexes_by_word`·`test_load_converts_...`·`test_migrate_...` 3건 실패,
  권한 보존을 빼면 `test_migrate_keeps_file_mode` 실패. 순위 판정 자체의 판별력은 `test_negative_control_char_level_ranks_wrong_chunk_first`.
- CLI 실측: 글자 단위로 만든 409청크 DB에 `--dry-run` → 변환 → 재실행("이미 단어 단위").
- **미확인**: 운영 DB의 마이그레이션, 실제 임베딩으로 Ensemble 최종 결과 비교.

### 교훈
- **라이브러리 콜백의 반환 타입은 이름이 아니라 계약으로 확인한다.** `str`도 iterable이라 `List[str]` 자리에 넣어도 파이썬은 아무 말도 하지 않는다.
- 검색 품질 결함은 예외를 내지 않는다. 품질을 판별할 수단(정답이 알려진 질의 세트)이 없으면 "결과가 나온다"를 "동작한다"로 착각한다.

---

## 임베딩 401에도 키 출처 로그가 한 건도 남지 않았다 — rag가 예외를 문자열로 바꿔 돌려줘 knowledge의 except에 닿지 않았다
- **날짜** 2026-10-23 · **기준 커밋** `b949c41` · 관련: 아래 ADR-0016 항목

### 증상 · 원인
ADR-0016이 약속한 `키 출처=client|gateway` 로그가 실제 401에서 0건이었다. 운영 레벨(WARNING)에서는 401의 흔적 자체가 없었다. `rag.search._search_text`가
예외를 `❌ …` 문자열로 바꿔 돌려줘(rag의 계약) `knowledge._call_sync`의 `except`에 닿지 않았다. 단위 테스트는 예외를 던지는 가짜만 썼다.
`search_knowledge_docs`도 예외를 로그 없이 `[]`로 삼켰다.

### 해결
rag가 실패 사유를 반환값의 `error`에 싣고(`rag.search.SearchText`, 문자열 계약 유지) `_call_sync`가 키 출처와 함께 WARNING(키 원문 제거).
`search_knowledge_docs` 예외 경로도 WARNING. 실서버(WARNING 레벨)에서 client/gateway 401 모두 확인. 고정 `tests/test_knowledge_api_key.py`.

### 교훈
"이 로그가 남는다"는 약속은 **실제 실패로** 확인한다 — 실패가 어떤 모양(예외/문자열)으로 오는지 가짜는 모른다.

---

## UI에 넣은 API Key가 RAG에 전달되지 않아 임베딩 401 — 게이트웨이 키만 쓰던 ADR-0012의 전제가 운영에서 틀렸다
- **날짜** 2026-10-23 · **기준 커밋** `49bcc1b+` · **결정** `docs/adr/0016-rag-user-key-first.html`(ADR-0012 대체)
- 관련: `deepassist/tools/knowledge.py` `_rag_api_key` · `deepassist/orchestrator.py` `_build_options` · `tests/test_knowledge_api_key.py`

### 증상
실운영 평가에서 `rag_search`가 임베딩·리랭커 게이트웨이를 부를 때 **항상** `.env`의 `DEEPASSIST_LITELLM_KEY`(=`dummy`)만 써서
401이 났다. 사용자가 설정 패널에 넣은 API Key는 무시됐다. 프로바이더와 무관하게 **전원**의 문서 검색이 죽었고, 서버 로그의
`knowledge.search_knowledge 오류: …401…`만으로는 패널 키가 나간 것인지 공용 키가 나간 것인지 알 수 없었다.

### 원인
ADR-0012(2026-09-16)가 RAG 키를 게이트웨이 키 **하나**로 못 박았다. 그 ADR은 검증 절에 "⚠ 미확인: 실제 게이트웨이에
`DEEPASSIST_LITELLM_KEY`로 임베딩 호출이 통과하는지"를 남겼는데, **그 전제가 틀렸다** — 실운영 게이트웨이는 공용 키를 열어 두지
않고(각자 과금), 사용자가 패널에 넣은 키는 벤더 키가 아니라 **게이트웨이가 발급한 사용자별 키**다. ADR-0012는 "사용자 키 있으면 그것,
없으면 게이트웨이 키" 안을 "OpenAI 벤더 키가 사내 게이트웨이로 샌다"는 이유로 기각했지만, 그 근거는 사용자 키가 벤더 키인 배포에만 성립한다.
증상을 가린 것은 `config.LITELLM_PROXY_KEY`의 `"dummy"` 폴백 — "키 누락"이 "임베딩 401"로 나타났다.

### 해결
- **클라 v1.2.2**(`ws-client.ts` `ragApiKey`): 매 `user_message`의 `provider_config`에 `rag_api_key`를 따로 싣는다 — 현재 프로바이더 키, 없으면
  저장된 키 중 하나(id 정렬순). **vLLM을 골라도 OpenAI 칸에 저장한 키가 온다**(사용자 요구: "이미 UI에서 저장한 키를 쓰라"). `api_key`에 섞지
  않는다 — 연결 테스트가 그 값을 vLLM 엔드포인트로 보낸다(ADR-0005 누출 경로).
- 서버 `_rag_api_key(session)` → ① `rag_api_key` ② `api_key`(구버전 클라) ③ `config.LITELLM_PROXY_KEY`. **호출 시점**에 읽는다
  (`provider_config`는 `user_message`마다 갱신). `build_knowledge_server(session)`, orchestrator 호출부 동기화.
- **vLLM 회귀 방지**: 저장 키가 있으면 ①, 없으면 ③ — ADR-0012의 신고(실행 불가능한 안내)는 재발하지 않는다. 구버전 클라(≤1.2.1)의 vLLM은 ③.
- `llm_registry.resolve()`는 **쓰지 않는다** — 그 폴백은 `.env`의 벤더 키(`OPENAI_API_KEY`)라 운영자 벤더 키가 게이트웨이로 나간다.
- 관측: 실패 로그에 `키 출처=client|gateway`(`_call_sync(key_source=)`, rag로는 넘기지 않음). `rag/config.py` `problem()` 문구에 두 출처.
- rag/ 계약(`load_config(api_key)`·호출 단위 격리·폴백 없음)은 불변 — 세션별 키가 다시 들어가므로 2026-08-26의 격리가 **실제로 쓰인다**.
- 고치지 않은 것(명시): `LITELLM_PROXY_KEY`의 `"dummy"` 폴백(LLM 실행 경로와 공유 — CLI가 아무 토큰이나 보내던 관행). 로그 `키 출처=gateway`+401이 그 신호.

### 검증
- **실측**(운영자): 패널 키 우선으로 바꾼 뒤 `rag_search`가 401 없이 결과를 돌려줌.
- **음성 대조(서버)**: ADR-0012 코드(`git stash`)에 새 `tests/test_knowledge_api_key.py`를 돌리면 전부 실패(패널 키 우선은 값 불일치,
  나머지는 시그니처 TypeError). 수정 후 15건 통과. `tests/test_rag_config.py` 그대로 통과.
- **음성 대조(클라)**: 변경 전 `ws-client.ts`에 `test/ws-rag-api-key.test.js` 3건 전부 실패 → 변경 후 통과. `tsc --noEmit` 통과.
- e2e 하네스(실제 `Session`→`_build_options`→핸들러, SDK 스텁, 커밋 안 함): 두 세션 교차 호출에서 키 불혼합 · rag kwargs 종전 동일 · 로그에 키 원문 없음.
- ⚠ **미확인**: 패널 키가 *벤더 키*인 배포(OpenAI 직결)에서 그 키가 게이트웨이로 가는 영향 — 한계로 ADR-0016에 명시.

### 교훈 (재발 방지)
- **ADR의 "미확인" 항목은 배포 전 확인 목록이다.** ADR-0012가 미확인으로 남긴 한 줄이 그대로 장애가 됐다. 미확인 전제가 있는 결정은
  그 전제가 깨졌을 때의 증상(여기선 임베딩 401)과 판별 수단(어느 키가 나갔는가)을 **같은 커밋에서** 로그에 심어 둘 것 — 이번에 `키 출처` 라벨을 추가한 이유.
- **같은 이름의 "키"가 배포마다 다른 것을 가리킨다.** 설정 패널의 API Key가 벤더 키인지 게이트웨이 발급 키인지는 서버가 알 수 없다.
  "어떤 키를 어디로"를 정하는 코드는 그 전제를 docstring에 적고, 전제가 다른 배포에서의 동작(한계)을 ADR에 남긴다.
- **한 단계 폴백만 두면 반대편 분기가 죽는다.** 패널 키만(vLLM 불가) → 게이트웨이 키만(전원 불가). 프로바이더별 분기가 있는 자격증명은
  각 분기를 테스트에 하나씩 둔다(이 파일의 vLLM·OpenAI 두 케이스).
- **"프로바이더별 키"(ADR-0005)는 LLM 엔드포인트 누출을 막는 규칙이지, 사용자가 가진 키를 다른 자원에 못 쓰게 하는 규칙이 아니다.**
  게이트웨이 키는 프로바이더 선택과 무관하게 유효하므로 **별도 필드**로 싣는다 — 같은 칸(`api_key`)에 섞는 순간 ADR-0005가 다시 깨진다.

---

## KNOWLEDGE_BASE_DIR를 바꾸면 --db 없이 구축한 DB를 검색이 못 찾는다 — 경로 계산의 사본
- **날짜** 2026-10-11 · **기준 커밋** `c93e1ec` · RAG 키 회귀 실서버 점검 중 발견(사용자 신고 없음)
- 관련: `rag/config.py` `auto_db_path` · `rag/search.py` · `rag/__main__.py` · `tests/test_rag_config.py`

### 증상
`KNOWLEDGE_BASE_DIR`를 기본값이 아닌 곳으로 둔 배포에서 `python -m rag build SRC`(`--db` 없이)가
`~/.deepassist/knowledge/<이름>_<hash>`에 DB를 만든다. 검색(`_list_all_dbs`)은 `KNOWLEDGE_BASE_DIR`만 보므로 그 DB를
찾지 못한다 — 오류 없이 "구축된 DB가 없습니다".

### 원인
`--db` 미지정 경로 계산(`_auto_db_path`)이 두 벌이었다. `__main__.py`의 것은 `KNOWLEDGE_BASE_DIR`를 썼고, 실제 구축이
부르는 `search.py`의 것은 `~/.deepassist/knowledge`를 박아 두었다.

### 해결
정의를 `rag/config.py`의 `auto_db_path` 하나로 옮기고 두 모듈이 그것을 쓴다. 테스트가 사본이 다시 생기는지 소스로
확인한다(`rag/__main__.py`는 import하면 CLI가 돈다). 수정 전 2건 실패(음성 대조). 실측: 스텁 임베딩으로
`KNOWLEDGE_BASE_DIR=<tmp> python -m rag build`가 `<tmp>` 아래에 만들고 `rag list`가 찾는다. 홈 경로에는 생기지 않았다.

### 교훈
- 같은 규칙을 두 곳에 두면 한쪽만 설정을 읽는 순간 "구축은 성공, 검색은 빈손"이 된다 — 경로 규칙은 설정 모듈 하나에.

## 리랭커를 비웠는데 호출되고 실패 — 기본 비활성으로 전환
- **날짜** 2026-10-05 · **기준 커밋** `057e850+` · 파일 `.env.sample` · `rag/config.py`(`_startup_warnings`) ·
  테스트 `tests/test_rag_config.py::test_disabled_reranker_is_silent`

### 증상
실서비스 `.env`의 리랭커 항목을 비웠는데도 리랭커가 호출되고 실패했다(`⚠️ Rerank 실패, 원본 순서 유지`).

### 원인
⚠ **확정하지 못했다** — 서버의 `.env` 원문·기동 셸의 `env | grep RERANK`·실패 로그 원문을 받지 못했다.
HEAD 코드는 `reranker_enabled()`가 `RERANKER_URL`·`RERANKER_MODEL`이 **둘 다 있을 때만** 호출하므로,
빈 값으로 떴다면 호출 자체가 일어날 수 없다. 코드 밖의 유력 후보:
1. **셸에 남은 옛 값.** `start.sh`는 `set -a; source .env`로 export한다. `RERANKER_URL=`(빈 값)은 옛 값을
   덮지만, **줄을 지우거나 주석 처리하면** 기동 셸에 이미 export된 옛 값이 그대로 살아남는다.
   python-dotenv(`load_dotenv`)도 이미 있는 환경변수는 덮지 않는다.
2. `.env` 수정 뒤 **재기동하지 않음**(모듈 상수는 import 시점에 한 번 읽는다).
3. 배포 서버가 2026-08-26(`3c83ed9`, env 기준 게이트) 이전 코드.

### 해결 (운영 결정)
- **리랭커 기본 비활성** — `.env.sample`의 `RERANKER_URL`·`RERANKER_MODEL`을 **빈 값 줄로** 두고,
  "줄을 지우거나 주석 처리하지 말 것"을 명시. 둘 다 채우면 켜진다.
- 꺼진 상태의 기동 경고(`리랭커가 꺼져 있습니다`)를 **제거** — 기본 상태이고 사용자가 고지 자체를 원하지
  않았다. `_startup_warnings()`에는 옛 로컬 모델 경로 경고만 남는다. 문서(`rag/CLAUDE.md`·`README.md`·
  `docs/reading/walkthrough-7-rag.html`·루트 CLAUDE.md 확산 표) 동기화.
- 서버 조치(코드 밖): `.env`에 `RERANKER_URL=`·`RERANKER_MODEL=` 빈 줄을 두고 재기동.

### 검증
- `tests/test_rag_config.py` 통과(비활성 시 경고 없음 · 켜짐 시 경고 없음 · 옛 경로 경고 유지).
- ⚠ **미확인**: 위 후보 1~3 중 실제 원인. 재발하면 기동 셸에서 `env | grep RERANK`와 `git log -1`을 먼저.

### 교훈 (재발 방지)
- **`source`로 export하는 `.env`에서 "끈다"는 "빈 값 줄을 남긴다"다.** 줄 삭제·주석은 옛 값을 지우지 않는다.
  끄는 법을 `.env.sample` 주석에 적어 둘 것.
- **"비웠는데 동작한다"는 코드보다 프로세스 환경을 먼저 의심한다.** 환경변수는 세 겹(셸 export · dotenv ·
  코드 기본값)이고 우선순위가 직관과 다르다.

---

## vLLM을 고르면 문서 검색이 안 됨 — RAG 키를 사용자 프로바이더 키에서 가져왔다
- **날짜** 2026-09-16 · **기준 커밋** `1fbf862+` · **결정** `docs/adr/0012-rag-gateway-credential.html`

### 증상
설정 패널에서 **vLLM**을 고른 사용자는 `rag_search`가 검색 대신
`❌ API Key가 설정되지 않았습니다 — 설정 패널에서 API Key를 입력하세요.`만 돌려줬다.
vLLM 패널에는 **API Key 입력란이 없어** 사용자가 따를 수 없는 지시였다. OpenAI를 고르면 동작.
vLLM 연결 테스트는 "OK"라 UI상 이상이 없고, 실패는 도구 결과로 모델에게만 갔다.
레거시 키 이관으로 vLLM 칸에 옛 키가 남은 사용자만 동작 → "저 사람은 되는데 나는 안 된다".

### 원인
`tools/knowledge.py`의 `_session_api_key()`가 `llm_registry.resolve(provider_config).api_key` —
**사용자의 LLM 프로바이더 키** — 를 rag 임베딩·리랭커 키로 썼다. 그런데 임베딩·리랭커가 부르는 곳은
사용자 벤더가 아니라 `EMBEDDING_URL`의 **사내 게이트웨이**(LLM 실행은 이걸 `DEEPASSIST_LITELLM_KEY`로
인증한다). vLLM은 `needs_api_key=False` → 패널이 입력란을 숨김 → 클라 `api_key=''` →
`VllmProvider.env_api_key()`도 `''` → 키 없음. "벤더 키 필요 여부" 플래그를 "게이트웨이 키" 용도로
재사용한 것. 반대로 OpenAI 사용자는 **벤더 키가 사내 게이트웨이로** 나가고 있었다.

### 해결
- `_rag_api_key()` → `config.LITELLM_PROXY_KEY`. `build_knowledge_server()`가 세션을 받지 않는다.
- `rag/config.py`의 `problem()` 문구를 호출자별 출처(서버 `.env DEEPASSIST_LITELLM_KEY` · CLI `--api-key`)로.
  rag/ 계약(`load_config(api_key)`·호출 단위 격리·폴백 없음)은 **불변**.
- 2026-08-26 항목의 "폴백 키 금지" 근거는 *사용자별 과금 벤더 키*에 대한 것이었다 — 게이트웨이 키에는
  적용되지 않는다. rag/ 내부의 폴백 금지는 "정책은 호출자 한 곳"이라는 다른 근거로 유지.

### 검증
- 재현 하네스(서버 체인을 네트워크·SDK 없이 태움): 수정 전 vLLM 세션 → `api_key=''` → `❌ …`
  (음성 대조), OpenAI 세션 → 사용자 키가 rag로 전달. 수정 후 양쪽 모두 게이트웨이 키.
- `tests/test_knowledge_api_key.py` 재작성(vLLM 케이스·벤더 키 비전달·호출 시점·무인자 시그니처).
- ⚠ **미확인**: 실제 LiteLLM에 `DEEPASSIST_LITELLM_KEY`로 임베딩 호출이 통과하는지(실서버).

### 교훈 (재발 방지)
- **자격증명은 "누구를 인증하는가"로 묶는다, "어디서 왔는가"로 묶지 않는다.** 같은 `resolve()`를
  재사용해 규칙을 한 곳에 두려던 의도가, 다른 자원의 키를 한 값으로 섞는 결과가 됐다.
- **UI가 숨긴 입력란을 가리키는 안내문은 실행 불가능한 지시다.** 안내문을 쓸 때 그 조작이 모든
  프로바이더/화면에서 가능한지 확인할 것.
- **기존 테스트가 OpenAI 케이스만 덮었다.** 프로바이더별 분기(`capabilities`)가 있는 기능은 각 분기를
  최소 하나씩 테스트에 넣는다.

---

## 임베딩·리랭커를 OpenAI 호환 엔드포인트로 — 캐시에 남는 남의 API Key
- **날짜** 2026-08-26 · **기준 커밋** `1f3890e+`

### 배경
임베딩은 Ollama(`OllamaEmbeddings`), 리랭커는 로컬 `sentence-transformers` CrossEncoder였다.
둘 다 **OpenAI 호환 HTTP 엔드포인트**로 바꾸면서 처음으로 **API Key**가 생겼다.

### 발견한 함정 (구현 전에 잡았다 — 사고로 이어지지 않았다)
키를 `BaseRAG.__init__`에서 만들어 `self.embeddings`에 두는 것이 가장 자연스러운 구현인데,
**그렇게 하면 사용자 사이에 키가 샌다.**

- `rag/search.py`의 `_rag_cache`는 FAISS 인덱스를 재로드하지 않으려고 RAG 인스턴스를
  **`db_path`만으로** 캐시한다(프로세스 전역).
- `FAISS.load_local(path, embeddings)`가 임베딩 객체를 벡터 스토어 안에 붙들고, 그 객체는
  **검색할 때마다 질의를 임베딩하는 데** 쓰인다.
- 결과: 먼저 접속한 사용자 A의 키가 캐시에 남아, B의 질의가 **A의 키로** 임베딩된다.
  검색은 정상 동작하고 과금만 A에게 간다 — **오류가 나지 않아 알아채지 못한다.**
  그리고 **단일 클라이언트 테스트는 100% 통과한다.**

### 해결
- `rag/config.py`에 `@dataclass Config` + `use_config()`(ContextVar) + `active_config()`.
  자격증명은 **호출 단위**로만 존재하고 블록을 벗어나면 사라진다. `asyncio.to_thread`
  오프로드(서버 knowledge 도구)에서도 컨텍스트가 복사돼 스레드별로 격리된다.
- `rag/base.py`의 `_RuntimeEmbeddings` — **키를 보관하지 않는 프록시**. `embed_query()`가
  불릴 때마다 활성 Config로 `OpenAIEmbeddings`를 만들어 위임한다. 캐시에는 인덱스만 남는다.
  (메모이즈하지 않는다 — 하는 순간 "키를 든 캐시"가 다시 생긴다.)
- 리랭커는 `run_reranker()`가 `requests`로 `RERANKER_URL`에 POST. 미설정·실패 시 경고 1줄 +
  원본 순서 상위 `top_k` 폴백(검색은 죽지 않는다).
- 키 폴백을 **두지 않았다.** `.env`에 공용 키를 깔면 다중 사용자 서버에서 전원이 소유자 예산을
  쓴다. 키가 없으면 `search_knowledge()`가 사람이 읽을 안내 문자열을 돌려준다(예외 아님 —
  트레이스백은 모델이 원인을 모른 채 재시도하게 만든다).
- CLI(`python -m rag build|query|interactive`)는 키를 **`getpass`로 따로 입력받는다** —
  `--api-key`도 받지만 셸 히스토리·`ps`에 남으므로 비대화형 실행용이다. `build`는 문서를 다
  청킹한 뒤 인증 실패로 죽지 않도록 **일 시작 전에** 키·엔드포인트를 확인하고 거절한다
  (단, "기존 DB 재사용" 경로는 임베딩을 부르지 않으므로 키 없이도 정상 응답한다).
- ~~세션 키는 `tools/knowledge.py`의 `_session_api_key()`가 `llm_registry.resolve()`로 얻는다~~
  → **2026-09-16 대체됨**(ADR-0012): 게이트웨이 키 `DEEPASSIST_LITELLM_KEY`만 — vLLM에서 검색이 죽던 원인이 이 줄이었다.
  → **2026-10-23 다시 바뀜**(위 항목·ADR-0016): `_rag_api_key(session)`이 패널 키 → 없으면 게이트웨이 키. 세션별 키가 다시 rag로
  들어가므로 이 항목이 만든 호출 단위 격리가 실제로 쓰인다.

### 검증
- `tests/test_rag_config.py` — 두 스레드를 동시에 활성 구간에 넣고 각자 자기 키를 보는지.
- **음성 대조**: 같은 시나리오를 "모듈 전역 한 벌" 구현에 돌려 실패를 확인.
  ⚠ 처음 쓴 대조는 **가짜로 통과했다** — 전역 구현이 `finally`에서 값을 복원하는데, 먼저 깨어난
  스레드가 되돌려 놓고 나가버려 나중 스레드가 "자기 값"을 봤다. Barrier를 **둘**(활성화 후·읽기
  후) 두어 읽기 구간을 강제로 겹치게 만든 뒤에야 판별력이 생겼다.

### 교훈 (재발 방지)
- **전역 캐시에 자격증명을 넣지 마라.** "성능을 위한 캐시"와 "사용자별 비밀"이 같은 객체에
  들어가는 순간, 증상 없는 교차 사용이 생긴다. 캐시에는 **비용이 큰 것만**(인덱스), 비밀은
  호출 단위로.
- **동시성 테스트는 겹침을 강제해야 한다.** 두 스레드를 띄우는 것만으로는 부족하고, "둘 다
  들어간 뒤에 읽고, 둘 다 읽은 뒤에 나간다"를 Barrier로 못 박아야 잘못된 구현이 실제로 깨진다.
  겹치지 않으면 전역 구현도 통과한다.
- **`RERANKER_MODEL`처럼 이름은 같은데 의미가 바뀌는 값**은 옛 `.env`가 그대로 살아남아
  조용히 오동작한다(경로가 모델명으로 전송돼 400/404). 기동 시 형태를 보고 경고하도록 했다.
- **임베딩 모델을 바꾸면 벡터 DB를 재구축해야 한다.** 차원이 어긋나면 로드는 통과하고
  **검색 시점에** 깨진다 — 증상이 늦게, 엉뚱한 곳에서 드러난다.

---

## 외부 RAG DB가 검색에서 빠짐 — term_index를 존재 조건으로 삼았다
- **날짜** 2026-08-25 · **기준 커밋** `9d2223c+`

### 증상
외부 RAG(FAISS + BM25 인덱스만 만드는 별도 파이프라인)가 구축한 DB를
`KNOWLEDGE_BASE_DIR`에 두어도 **검색에 전혀 잡히지 않았다.** `_list_all_dbs()` 목록에는
`[UNKNOWN]`으로 뜨는데 검색 결과는 언제나 0건이라, 원인이 목록인지 검색인지 로그만으로는
구분되지 않았다(건너뛸 때 아무 로그도 남기지 않았다).

### 원인
`MarkdownRAG.is_db_exists()`가 **`term_index.pkl`까지 있어야** 참을 반환했다.
`_load_and_search()`는 이 판정이 거짓이면 조용히 빈 리스트를 돌려주므로, 파일 하나가 없다는
이유로 DB가 통째로 **"존재하지 않는 DB"** 로 분류됐다.

`term_index.pkl`(희귀 용어 pinned용)과 `doc_meta.pkl`(문서명)은 **이 리포의 빌더만 남기는
부가 산출물**이지 검색의 전제가 아니다. 실제 검색에 필요한 것은 `faiss_index`와
`bm25_retriever.pkl` 둘뿐이고, 이 둘만 있으면 Ensemble(BM25+FAISS)→rerank 경로는 그대로 돈다.
**부가 기능의 입력을 존재 판정에 섞은 것**이 결함이다.

### 해결
- `is_db_exists()`의 필수 조건을 `faiss_index` + `bm25_retriever.pkl`로 축소.
  `term_index.pkl`·`doc_meta.pkl`은 선택 사항으로 내렸다.
- `load_db()`는 두 파일을 **있으면 쓰고 없으면 건너뛴다.** 단 **파일이 있는데 읽기가 실패하면
  예외를 그대로 올린다** — 손상된 인덱스를 조용히 빈 값으로 갈아치우면 pinned가 사라진 이유를
  추적할 수 없다.
- `retrieve()`의 pinned 계산부를 `_pinned_by_terms()`로 **그대로** 분리하고 호출을
  `if self.term_index`로 감쌌다. term_index가 있으면 종전 경로, 비면 pinned를 건너뛴다.
- `_list_all_dbs()`는 `doc_meta.pkl`이 없어도 `bm25_retriever.pkl`이 있으면 `type: "external"`로
  목록에 남긴다(이름은 폴더명 — `_match_dbs_by_query`가 폴더명도 키워드로 쓴다).
- `_load_and_search()`가 DB를 건너뛸 때 **사유를 로그로** 남긴다(증상의 "원인 구분 불가" 제거).
- **중단된 DB 감지**: 구축 순서가 `faiss → bm25 → doc_meta → term_index`이므로
  **`doc_meta` 있음 + `term_index` 없음**은 외부 DB가 아니라 **구축이 중단된 DB**임이 확정된다.
  느슨해진 판정 탓에 종전이라면 자동 재구축되던 이 DB가 조용히 pinned 없이 로드되므로,
  `load_db()`가 이 조합만 골라 경고하고 `build_knowledge_db()`의 "기존 DB 재사용" 응답도
  term_index 부재를 명시한다(재구축하러 온 호출이 조용한 무동작이 되지 않도록).

### 검증
`rag` 의존성(langchain·faiss·Ollama) 미설치 환경이라 **런타임 미확인**이다. 대신
새 `_pinned_by_terms()`를 `retrieve()`에 되돌려 인라인한 뒤 `git show HEAD:rag/markdown.py`의
`retrieve()`와 **토큰 단위로 대조해 28라인 완전 일치**를 확인했다(리팩터링 동작 변화 0).
가드가 순수 단축임은 추적으로 확인 — `term_index`가 `{}`면 기존 블록도
`rare_terms`는 전부 통과하지만 `{}.get(term, [])`가 비어 `pinned == []`,
`term_limit == min(0, 3) == 0`이라 같은 값을 낸다.

### 교훈 (재발 방지)
- **"존재 판정"에 부가 기능의 입력을 섞지 마라.** 검색이 실제로 요구하는 최소 집합
  (`faiss_index`+`bm25_retriever.pkl`)과 있으면 좋은 것(`term_index`·`doc_meta`)을 분리한다.
  섞으면 부가 파일 하나가 없다는 이유로 **기능 전체가 사라지고**, 증상은 "DB가 없다"로 위장된다.
- **조용한 `return []`은 진단을 지운다.** 건너뛰는 분기에는 사유 로그를 남겨야
  "목록 문제인가 검색 문제인가"를 로그만으로 가를 수 있다.
- **폴백을 추가하면 그 폴백이 덮어버릴 결함을 함께 찾아라.** 여기서는 "구축이 중단된 DB"가
  폴백에 묻힐 뻔했다 — 파일 생성 순서가 그 둘을 가르는 판별 신호였다.
- **동작 무변경은 "고치지 않았다"가 아니라 증명 대상이다.** 실행이 불가능한 환경이면
  분리한 코드를 다시 인라인해 원본과 텍스트로 대조하는 것만으로도 리팩터링 동치는 증명된다.

## 코드 RAG 폐기 — 문서 RAG를 깨뜨리지 않고 분리하기
- **날짜** 2026-07-29 · **기준 커밋** `789b064+`

### 증상
코드 RAG(심볼·아웃라인·콜그래프·AST 인덱싱)를 폐기하려는데, `rag/`가 마크다운 RAG와
**같은 파일·같은 함수**를 공유해 잘못 지우면 **문서 RAG가 조용히 손상**될 수 있는 구조였다.

### 원인
공유 지점이 이름으로는 드러나지 않았다. 특히 함정 3가지:

1. **`rag/__init__.py`의 `bm25_preprocessor` 재노출** — 단순 import처럼 보이지만, 기존 문서 DB의
   `.pkl`(BM25Retriever)이 **`rag.bm25_preprocessor` 경로로 함수 참조를 직렬화**해 두었다.
   지우면 기존 문서 DB 로드가 즉시 깨진다(코드 쪽 `code_bm25_preprocessor`만 제거해야 함).
2. **`rag/storage/doc_store.py`는 이름과 달리 "문서(Document) RAG"가 아니다** — CodeRAG의
   소스코드 청크 저장소이며 참조처는 `code.py` 하나뿐. 이름만 보고 남기면 dead code가 된다.
3. **`_format_results`의 `source` 필드는 코드/마크다운 양쪽이 쓴다** — 코드 분기를 지우면서 함께
   지우기 쉬운데, 마크다운 헤더(`파일: {source}`)가 이를 사용한다.

또 하나: 디스크에 남은 **기존 코드 DB**를 그대로 두면 `_detect_rag_type` 제거 후
`MarkdownRAG`로 잘못 로드되어 **문서 검색 결과가 오염**된다.

### 해결
- 삭제: `code.py`·`models.py`·`enricher.py`·`parser/`·`chunker/`·`storage/`(약 3,360 LOC),
  knowledge 도구 3종, tree-sitter 의존성 5개, `CODE_EMBEDDING_MODEL`.
- **보존**: `bm25_preprocessor` 재노출, `base.py`·`utils.py` 무수정, `_format_results`의 `source`.
- **가드 추가**: `_is_code_db()`(`symbol_index.pkl`/`project_meta.pkl` 보유 판정)로
  `_list_all_dbs`·`_load_and_search`·CLI에서 코드 DB를 **제외**(디스크의 DB 자체는 삭제하지 않음).
- `build_knowledge_db`는 `.md` 없는 소스를 **명시적으로 거부**(조용한 오인덱싱 방지).
- 무거운 `from rag import MarkdownRAG`보다 **가드를 먼저** 실행하도록 순서 조정.

### 교훈 (재발 방지)
- **공유 서브시스템에서 한쪽 기능만 뗄 때는 "삭제 목록"이 아니라 "보존 목록"을 먼저 확정**하라.
  이름이 비슷하거나(`doc_store`) 무해해 보이는 재노출(`bm25_preprocessor`)이 실제 계약이다.
- **pickle로 저장된 DB는 코드 심볼 경로에 의존한다.** 모듈/함수를 옮기거나 지우기 전에
  기존 `.pkl`이 그 경로를 참조하는지 확인할 것 — import 정리가 데이터 손상으로 이어진다.
- **py_compile은 미정의 이름을 못 잡는다.** 삭제한 심볼의 잔여 참조는 AST 스캔이나 실제 실행으로
  확인해야 한다(이번에 `_load_rag_from_db`의 `CodeRAG` 잔여 참조가 컴파일을 통과했다).
- **동작 무변경 주장은 실행으로 증명하라.** 삭제 전(HEAD)/후 함수를 각각 로드해 같은 입력으로
  출력을 비교하는 것이 가장 확실하다(langchain 미설치 환경에서도 스텁 주입으로 가능).
