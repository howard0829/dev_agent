# 모듈: rag (`rag/`)

> 세션 스코프 컨텍스트. 상세 사용법은 이 폴더 [`README.md`](README.md), 전체 지도는
> [`docs/module-map.md`](../docs/module-map.md).

## 책임

**자기완결 지식/벡터 서브시스템** (`dev_agent_client`에서 재사용). **마크다운 기술문서**를 청킹·임베딩해
벡터 DB에 저장하고 의미 검색(FAISS + BM25 하이브리드 + 리랭커)을 제공한다.

- `search.py` — **public API 진입점**(서버가 쓰는 seam). `markdown.py` — 헤더 경계 청킹·용어 인덱스,
  `base.py` — 임베딩/FAISS/BM25/리랭커 공통 기반, `constants.py`·`utils.py` — 패턴·전처리.

> ⚠ **코드 RAG는 폐기되었다.** `code.py`·`parser/`·`chunker/`·`storage/`·`models.py`·`enricher.py`와
> 심볼/아웃라인/콜그래프 도구, tree-sitter 의존성이 모두 제거되었다. 소스코드 열람은 지식 DB가 아니라
> 위임 도구(`mcp__deepassist__glob/grep/read`)로 클라 워크스페이스에서 직접 한다. 되살리지 말 것.

## seam (다른 도메인이 의존하는 계약)

`deepassist/tools/knowledge.py`가 **`rag.search`의 아래 함수를 이름으로** 호출한다. **시그니처를 바꾸면
knowledge 도구가 깨진다:**

- `search_knowledge(query, top_k)`

이 이름·인자를 바꾸면 `deepassist/tools/knowledge.py`도 함께 고칠 것.

## 문서 RAG 무손상 규칙 (필수)

- **`rag/__init__.py`의 `bm25_preprocessor` 재노출을 지우지 말 것.** 기존 `.pkl`(BM25Retriever)이
  `rag.bm25_preprocessor` 경로로 함수 참조를 직렬화해 두어, 사라지면 **기존 문서 DB 로드가 깨진다.**
- `_format_results`의 마크다운 헤더는 `source`·`doc_name`·`section`(`Header 2` 폴백)·`page`를 쓴다
  (`markdown.py`가 심는 메타데이터). 필드를 지우면 검색 결과 표시가 조용히 손상된다.
- 과거 코드 RAG DB(`symbol_index.pkl`/`project_meta.pkl` 보유)는 `_is_code_db()`가 목록·로드에서
  **제외**한다. 이 가드를 없애면 코드 DB가 마크다운으로 잘못 로드되어 문서 검색 결과가 오염된다.

## 경계 규칙

- `rag/`는 **자기완결**이다 — `deepassist/`를 import하지 않는다(역의존 금지). 서버가 rag를 쓰지 그 반대가
  아니다.
- `from rag.X` **절대 import**를 쓰므로 **리포 루트에서 실행**해야 해석된다(`python -m deepassist.main`
  또는 `python -m rag`).
- 무거운 의존성(langchain·faiss·sentence-transformers)은 미설치 환경에서도 서버가 죽지
  않도록 호출부(knowledge.py)가 지연 import + graceful 처리한다 — rag 내부에서 top-level 필수화 주의.

## 검증

```bash
python -m py_compile rag/*.py
python -m rag list                      # 문서 DB 목록 (코드 DB는 제외되어야 정상)
python -m rag query "<실제 문서 쿼리>"   # 검색 회귀 확인
```
