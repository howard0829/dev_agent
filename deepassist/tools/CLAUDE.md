# 모듈: tools (`deepassist/tools/`)

> 세션 스코프 컨텍스트. 전체 지도는 [`docs/module-map.md`](../../docs/module-map.md), 파급 규칙은
> 루트 [`CLAUDE.md`](../../CLAUDE.md) "변경 시 확산" 표.

## 책임

Agent SDK MCP 도구 정의. **두 종류**를 구분한다:

- `delegated.py` — **위임형**. 워크스페이스 도구(bash/read/write/edit/glob/grep)를 서버 FS가 아니라
  **클라 PC에서** 실행. `_delegate()`가 `bridge.request(TOOL_REQUEST, {tool_name, arguments})`로 위임하고
  `tool_result`를 기다린 뒤 부수효과(`modified_files`/`diffs`)를 세션에 반영. 경로 인자는 백슬래시→슬래시
  정규화(Windows JSON 이스케이프 방어). `build_delegated_server(session)`이 세션 bridge에 바인딩.
- `knowledge.py` — **서버직접**. 위임하지 않고 서버에서 `rag/` 모듈을 직접 호출(문서 RAG 의미 검색).
  rag 의존성 미설치 시 graceful 메시지(지연 import). `build_knowledge_server()`.
  코드 RAG(심볼·아웃라인·콜그래프)는 폐기 — 소스코드는 위임 도구(glob/grep/read)로 본다.

## 넘으면 안 되는 계약 (읽기만)

- `..config.CLIENT_TOOL_NAME` — 위임 시 클라 tool-executor가 기대하는 도구명 매핑. 불일치 시 도구 실패.
- `..config.DELEGATED_TOOLS` / `DISABLED_BUILTINS` — 도구 집합의 SSOT.
- `rag.search`의 함수명: `search_knowledge` (knowledge.py가 이 이름으로 호출 — rag 도메인과의 seam).
- `..ws.bridge.AsyncBridge.request` 시그니처 · `..protocol.MessageType`.

## ⚠ 도구 추가/삭제는 "한 세트"

워크스페이스 도구를 하나 추가/삭제하면 **아래 4~5곳을 함께** 고친다(하나만 고치면 조용히 깨짐):
1. `config.DELEGATED_TOOLS` (+ 내장 대체면 `DISABLED_BUILTINS`, `CLIENT_TOOL_NAME`)
2. `tools/delegated.py` `build_delegated_server`의 `@tool` 정의
3. `orchestrator._build_options`의 `allowed_tools`
4. `prompts.py`의 도구 지침(모델이 쓰는 법)

## 검증

```bash
python -m py_compile deepassist/tools/*.py
```
