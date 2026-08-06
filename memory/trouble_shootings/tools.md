# 트러블슈팅 — tools

> 도메인: `deepassist/tools/` — 위임 MCP(`delegated`) + knowledge MCP(`knowledge`) 정의.
> 도구 이름·클라이언트명·비활성 내장의 SSOT는 `tools/registry.py`. 작성법·양식은 [README](README.md).
> 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-08-06 | 모델 생성 `python -c` 코드의 SyntaxError(`!r`)·`ModuleNotFoundError` — bash 도구 설명 보강 (본문: [vscode-client.md](vscode-client.md#webfetch가-http-4xx의-사유를-버린다--상태-코드만-보고-엔드포인트를-헤맴)) | 억제 (도구 설명) |
| 2026-07-29 | [RAG 도구가 이벤트 루프를 막아 다중 클라이언트 전체가 정지](#rag-도구가-이벤트-루프를-막아-다중-클라이언트-전체가-정지) | 해결 |

---

## RAG 도구가 이벤트 루프를 막아 다중 클라이언트 전체가 정지
- **날짜** 2026-07-29 · **기준 커밋** `83b332b` · **교차** [ws-transport.md](ws-transport.md) · **상세 보고서** `docs/rev_history/2026-07-29_turn-lifecycle-and-multiclient.html`

### 증상
다중 클라이언트 동시 접속 정밀 검증 중 발견. 한 클라이언트가 `mcp__knowledge__rag_search`를
호출하는 동안 **다른 모든 클라이언트가 멈췄다.** 실측: 2초짜리 검색 = 이벤트 루프 지연 2053ms,
다른 클라의 ping 왕복 2006ms(유휴 기준선 51ms).

### 원인
`knowledge._make_knowledge_tool`의 `_handler`는 `async def`였지만, 내부 `_call`이
`rag.search.search_knowledge(...)`를 **동기로 그대로 호출**했다. DeepAssist는 단일 이벤트 루프에
다수 클라이언트를 태우므로, 이 CPU 작업(FAISS 조회 + CrossEncoder 리랭킹, 첫 호출은 모델 로드까지)이
도는 동안 WS 수신 루프·위임 왕복·heartbeat·**중지 요청**이 전부 정지했다.
(`from rag import search` 지연 import가 langchain·faiss·sentence-transformers를 끌어오는 첫 호출이 최악.)

부가로 `rag/`는 **락 없는 모듈 전역 상태**를 쓴다 — `rag.search._rag_cache`(DB 캐시),
`rag.base._reranker_model`(리랭커). 스레드로 옮기기만 하면 동시 캐시 미스 시 같은 인덱스/모델을
중복 로드하고 딕셔너리를 동시에 갱신하게 된다.

### 해결
- `_call`을 async로 바꾸고 `asyncio.to_thread(_call_sync, ...)`로 offload(지연 import 포함).
- `_call_sync`를 `_rag_lock`(**`threading.Lock`**)으로 감싸 호출을 직렬화 — `rag/`는 재사용 코드라
  손대지 않고 이쪽에서 보호한다. `asyncio.Semaphore`를 쓰지 않은 이유: SDK가 in-process MCP
  handler를 WSHandler와 다른 이벤트 루프/스레드에서 호출할 수 있어(ws/bridge.py) 루프에 묶인
  동기화 객체는 깨진다.
- `tools/CLAUDE.md`에 "서버직접 도구는 이벤트 루프를 막지 마라" 불변식 신설.

### 검증
동시 접속 하니스 17/17. 루프 지연 **2053ms → 63ms**, 다른 클라 ping 2006ms → 58ms.
3대 동시 RAG 호출 시 rag 동시 진입 최대 1(직렬화 확인), 3대 모두 정상 완료, 루프 지연 54ms.
같이 확인된 것(이상 없음): 세션 작업 디렉토리·`sdk_session_id`·부수효과·`agent_complete` 귀속 격리,
위임 요청 id 전역 유일(오배정 불가), 한 클라의 중지/끊김이 다른 클라에 무영향.

### 교훈 (재발 방지)
- **단일 이벤트 루프 = 한 클라의 동기 작업이 전원의 장애다.** 서버직접 도구(위임하지 않는 것)에
  동기 라이브러리를 쓸 땐 무조건 `asyncio.to_thread`. 무거운 **지연 import도 스레드 안에** 둘 것.
- 재사용 코드(`rag/`)의 전역 상태를 스레드로 노출시키기 전에 **락을 어디서 잡을지 먼저 정하라.**
  남의 모듈을 고치는 대신 호출측에서 직렬화하는 편이 경계를 지킨다.
- SDK handler는 **다른 루프/스레드에서 호출될 수 있다** — 동기화 객체는 루프에 묶이지 않는
  `threading` 계열로.
- 성능/블로킹 측정에서 **관측 태스크를 작업 직후 취소하지 마라.** 지연이 기록되기 전에 죽어
  "통과"로 오독된다(이 이슈도 첫 측정에서 그렇게 놓칠 뻔했다).
