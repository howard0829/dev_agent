# 트러블슈팅 — rag

> 도메인: `rag/` — 자기완결 문서 지식/벡터 서브시스템(markdown·base·search, **마크다운 전용**).
> `rag.search`의 public 함수 시그니처가 `tools/knowledge.py`와의 seam. `rag/`는 절대 import라
> **리포 루트에서 실행**(`python -m deepassist.main`)해야 해석된다. 작성법·양식은 [README](README.md).
> 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-08-25 | [외부 RAG DB가 검색에서 빠짐 — term_index를 존재 조건으로 삼았다](#외부-rag-db가-검색에서-빠짐--term_index를-존재-조건으로-삼았다) | 해결 |
| 2026-07-29 | [코드 RAG 폐기 — 문서 RAG를 깨뜨리지 않고 분리하기](#코드-rag-폐기--문서-rag를-깨뜨리지-않고-분리하기) | 해결 |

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
