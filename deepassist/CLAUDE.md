# 모듈: orchestration + core/infra (`deepassist/`)

> 세션 스코프 컨텍스트. 하위 폴더 `ws/`·`tools/`는 각자 `CLAUDE.md`가 있다. 전체 지도는
> [`docs/module-map.md`](../docs/module-map.md), 파급 규칙은 루트 [`CLAUDE.md`](../CLAUDE.md) 확산 표.

이 폴더는 **두 성격**이 섞여 있다 — 세션으로 다룰 땐 구분할 것.

## A. orchestration (도메인 — 여기서 작업)

> **대원칙: Claude Agent SDK가 core agent다 — 중복 제어 금지.** SDK가 하는 일(에이전트 루프·도구 실행
> 결정·서브에이전트 스폰·계획/재시도)을 여기서 재구현하거나 스트림을 가로채 강제하지 말 것. 특별한
> 요청이 없으면 이 도메인의 역할은 **① `query()` 옵션 조립, ② 클라이언트로의 흐름 제어(위임 왕복·turn
> 종료·서브에이전트 라이프사이클 관측/drain·`_translate` 번역)** 뿐이다. SDK 동작 변경은 옵션(허용
> 도구·프롬프트)으로만 유도한다. 루트 [`CLAUDE.md`](../CLAUDE.md) "지켜야 할 것들" 첫 항목 참조.

- `orchestrator.py` — `Orchestrator`. `_build_options()`가 `ClaudeAgentOptions`(위임 MCP + knowledge MCP +
  skills + system_prompt + permission + env)를 조립하고, `run()`이 `query()` 메시지를 `_translate()`로
  UI 프로토콜로 번역. 종료형 `ResultMessage`를 보면 **남은 서브에이전트가 없을 때 즉시 종료**(조기 종료
  회귀 방어 유지), 있으면 **끝날 때까지 drain**(흐름 제어, 유한 예산)한 뒤 `aclose()`. `AGENT_COMPLETE`는
  루프 종료 후 **1회만** 전송(조기 종료 방지). 서브에이전트는 정의하지 않고(`agents=` 미지정) SDK 내장
  `Agent`/`Task`만 사전승인 — 스폰은 SDK/모델이 결정, 여기선 관측·drain만. SDK 메시지는
  `type(msg).__name__`+`getattr`로 방어적 처리.
- `prompts.py` — 시스템 프롬프트 보강(`DEEPASSIST_TOOL_GUIDE`). 위임 도구 사용법·슬래시 경로·RAG 근거
  규칙. 클라 OS 컨텍스트는 orchestrator가 런타임에 덧붙인다.

### ⚠ 첨부 경로는 클라이언트 소유 — 서버에서 열지 않는다

`attached_paths`·`attached_snippets`·활성 파일의 실제 내용은 **클라 워크스페이스에만** 있다.
`_augment_prompt()`는 경로를 **불투명 라벨로 제시만** 하고 절대 열지 않는다 — 서버 FS에 그 파일이 없다.
모델이 첨부를 읽는 유일한 경로는 위임 도구(`mcp__deepassist__read/glob/grep/write/edit`)이며,
"서버가 Linux라 Windows 경로를 못 읽는다"는 거부는 **틀렸다**(§9.1 프롬프트가 이를 각인).
프롬프트를 손볼 때 이 각인을 약화시키지 말 것.

### ⚠ 모듈 수준 가변 상태 금지 (다중 클라이언트)

서버는 단일 프로세스에 여러 사용자 세션을 태운다. 모든 가변 상태는 **`Session`/`AsyncBridge` 소유**다 —
`deepassist/` 어디에도 모듈 수준 가변 상태(전역 dict·캐시·카운터·마지막 요청 기억 등)를 만들지 말 것.
만드는 순간 세션 간에 조용히 새어 나가고, 단일 클라 테스트는 100% 통과한다. 피할 수 없는 재사용 코드의
전역 상태(`rag/`의 락 없는 캐시)는 **호출측에서 직렬화**한다([`tools/CLAUDE.md`](tools/CLAUDE.md)).

### ⚠ 턴 종료 통지는 `finish_turn()` 하나로 (불변식)

**`agent_complete`는 어떤 종료 경로에서든 정확히 1회 나가야 한다 — 정상·중지·오류·연결종료.**
UI가 실행 중 상태를 되돌리는 프레임은 이것뿐이라(webview `handleAgentComplete`), 한 경로라도
빠지면 사용자는 "종료되지 않는다"고 느낀다. 종료 통지를 여러 곳에 복제하지 말고 **멱등
`Orchestrator.finish_turn()`**(`session.turn_done` 가드)만 부를 것. 중지/리셋 시에는 `ws/handler.py`가
SDK 정리를 기다리지 않고 **먼저** 호출해 체감 지연을 0으로 만든다 — 전체 규칙은
[`ws/CLAUDE.md`](ws/CLAUDE.md) "불변식: 사용자의 중단 조작" 참조.

## B. core/infra (계약층 ⚑ — 바꾸면 전 도메인 파급, 원칙 읽기만)

- `config.py` — **모든 환경변수의 SSOT.** 포트·타임아웃·모델명·도구 목록·`CLIENT_TOOL_NAME`. 값을
  다른 곳에 복제하지 말 것.
- `protocol.py` — 와이어 계약(`MessageType`). 재사용 확장의 `shared/protocol.py`와 **필드명 완전 일치**.
- `llm.py` — 외부 LiteLLM/vLLM 연결 조회(설정 패널의 모델 목록·연결 테스트).
- `main.py` — FastAPI 앱·`/ws`·health 진입점.

core/infra를 바꿔야 하면 단독 수정 금지 — 루트 CLAUDE.md 확산 표의 해당 행을 전개한다.

## 자주 하는 작업

- 조기/미종료 등 턴 종료 동작 → `orchestrator.run()` 루프(위 A절 불변식 유지: 서브에이전트 drain·`aclose`·완료 통지 1회).
- 모델 지시 튜닝 → `prompts.py` (도구 지침은 tools 도메인과 한 세트).
- 옵션 kwarg·SDK 메시지 필드는 `⚠ 검증(§11)` — 방어적 접근 패턴 유지.

## 검증

```bash
python -m py_compile deepassist/*.py deepassist/ws/*.py deepassist/tools/*.py
python -m deepassist.main   # 리포 루트에서 (rag 절대 import 해석 위해)
```
