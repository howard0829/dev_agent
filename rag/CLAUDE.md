# 모듈: rag (`rag/`)

> 세션 스코프 컨텍스트. 상세 사용법은 이 폴더 [`README.md`](README.md), 전체 지도는
> [`docs/module-map.md`](../docs/module-map.md).

## 책임

**자기완결 지식/벡터 서브시스템** (`dev_agent_client`에서 재사용). 코드·문서를 파싱·청킹·임베딩해
벡터 DB에 저장하고 의미 검색·심볼 조회·콜그래프를 제공한다.

- `search.py` — **public API 진입점**(서버가 쓰는 seam). `parser/` — 언어별 AST 파서(C·Python 등),
  `chunker/` — AST 기반 청킹, `storage/` — doc/graph 저장소, `enricher.py`·`code.py`·`markdown.py` 등.

## seam (다른 도메인이 의존하는 계약)

`deepassist/tools/knowledge.py`가 **`rag.search`의 아래 함수를 이름으로** 호출한다. **시그니처를 바꾸면
knowledge 도구가 깨진다:**

- `search_knowledge(query, top_k)` · `lookup_symbol(symbol)` ·
  `get_file_outline(file_path)` · `get_callgraph(function_name)`

이 4개의 이름·인자를 바꾸면 `deepassist/tools/knowledge.py`도 함께 고칠 것.

## 경계 규칙

- `rag/`는 **자기완결**이다 — `deepassist/`를 import하지 않는다(역의존 금지). 서버가 rag를 쓰지 그 반대가
  아니다.
- `from rag.X` **절대 import**를 쓰므로 **리포 루트에서 실행**해야 해석된다(`python -m deepassist.main`
  또는 `python -m rag`).
- 무거운 의존성(langchain·faiss·sentence-transformers·tree-sitter)은 미설치 환경에서도 서버가 죽지
  않도록 호출부(knowledge.py)가 지연 import + graceful 처리한다 — rag 내부에서 top-level 필수화 주의.

## 검증

```bash
python -m py_compile rag/*.py rag/**/*.py
```
