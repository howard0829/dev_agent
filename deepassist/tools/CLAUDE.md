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

## ⚠ 불변식: 서버직접 도구는 이벤트 루프를 막지 마라

DeepAssist는 **단일 이벤트 루프에 다수 클라이언트**를 태운다. `knowledge.py`처럼 위임하지 않고
서버에서 직접 도는 도구가 동기 CPU/IO 작업을 루프에서 그대로 실행하면, 그 시간 동안 **모든
클라이언트**의 WS 수신 루프·위임 왕복·heartbeat·**중지 요청**이 함께 멈춘다.
(실측: 2s짜리 rag 검색 = 이벤트 루프 지연 2.05s → offload 후 63ms.)

- 동기 라이브러리 호출은 **`asyncio.to_thread`로 offload**한다(`llm/base.py`의 `urllib_fetch`도 같은 패턴).
  무거운 지연 import(`from rag import search`가 langchain·faiss·sentence-transformers를 끌어온다)도
  스레드 안에 두어야 한다 — 첫 호출의 모델 로드가 가장 오래 막는다.
- `rag/`는 **락 없는 모듈 전역 상태**를 쓴다 — `rag.search._rag_cache`(DB 캐시),
  `rag.base._reranker_model`(리랭커). 여러 스레드가 동시에 캐시 미스를 내면 같은 인덱스/모델을
  중복 로드하고 딕셔너리를 동시에 갱신한다. `rag/`는 재사용 코드라 손대지 않고 `knowledge._rag_lock`
  으로 **호출을 직렬화**해 막는다. 검색은 큐잉되지만 이벤트 루프는 계속 돈다.
  ⚠ 락 범위는 **rag 호출 구간만**이다. 지연 import는 락 **밖**에 둔다 — 파이썬 import 락으로
  이미 스레드 안전한데 우리 락까지 씌우면 첫 호출이 끝날 때까지 뒤 요청이 불필요하게 줄선다.
- 동기화 객체는 **`threading.Lock`**을 쓴다(`asyncio.Semaphore` 아님). SDK가 in-process MCP handler를
  WSHandler와 **다른 이벤트 루프/스레드**에서 호출할 수 있어(`ws/bridge.py` 참조) 루프에 묶인
  객체는 그 경우 깨진다.

새 서버직접 도구를 추가할 때 이 세 가지를 그대로 따를 것.

**검증은 실측으로** — 루프 블로킹은 단일 클라 테스트를 100% 통과한다. 백그라운드 태스크로 이벤트 루프
tick 지연을 재고(`asyncio.sleep(0.01)` 반복 + 실제 경과 시간 비교) 도구를 돌린다.
⚠ **관측 태스크를 작업 직후 취소하면 지연이 기록되기 전에 죽어 "가짜 통과"가 된다** — 실제로 한 번
놓칠 뻔했다. 관측을 충분히 더 돌린 뒤 종료할 것.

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
