# 트러블슈팅 — rag

> 도메인: `rag/` — 자기완결 문서 지식/벡터 서브시스템(markdown·base·search, **마크다운 전용**).
> `rag.search`의 public 함수 시그니처가 `tools/knowledge.py`와의 seam. `rag/`는 절대 import라
> **리포 루트에서 실행**(`python -m deepassist.main`)해야 해석된다. 작성법·양식은 [README](README.md).
> 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-07-29 | [코드 RAG 폐기 — 문서 RAG를 깨뜨리지 않고 분리하기](#코드-rag-폐기--문서-rag를-깨뜨리지-않고-분리하기) | 해결 |

---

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
