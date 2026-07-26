# 모듈: orchestration + core/infra (`deepassist/`)

> 세션 스코프 컨텍스트. 하위 폴더 `ws/`·`tools/`는 각자 `CLAUDE.md`가 있다. 전체 지도는
> [`docs/module-map.md`](../docs/module-map.md), 파급 규칙은 루트 [`CLAUDE.md`](../CLAUDE.md) 확산 표.

이 폴더는 **두 성격**이 섞여 있다 — 세션으로 다룰 땐 구분할 것.

## A. orchestration (도메인 — 여기서 작업)

- `orchestrator.py` — `Orchestrator`. `_build_options()`가 `ClaudeAgentOptions`(위임 MCP + knowledge MCP +
  skills + system_prompt + permission + env)를 조립하고, `run()`이 `query()` 메시지를 `_translate()`로
  UI 프로토콜로 번역. **종료형 `ResultMessage`에서 능동 `break` + `aclose()`**, `AGENT_COMPLETE`는 루프
  종료 후 **1회만** 전송(조기 종료 방지). SDK 메시지는 `type(msg).__name__`+`getattr`로 방어적 처리.
- `prompts.py` — 시스템 프롬프트 보강(`DEEPASSIST_TOOL_GUIDE`). 위임 도구 사용법·슬래시 경로·RAG 근거
  규칙. 클라 OS 컨텍스트는 orchestrator가 런타임에 덧붙인다.

## B. core/infra (계약층 ⚑ — 바꾸면 전 도메인 파급, 원칙 읽기만)

- `config.py` — **모든 환경변수의 SSOT.** 포트·타임아웃·모델명·도구 목록·`CLIENT_TOOL_NAME`. 값을
  다른 곳에 복제하지 말 것.
- `protocol.py` — 와이어 계약(`MessageType`). 재사용 확장의 `shared/protocol.py`와 **필드명 완전 일치**.
- `llm.py` — 외부 LiteLLM/vLLM 연결 조회(설정 패널의 모델 목록·연결 테스트).
- `main.py` — FastAPI 앱·`/ws`·health 진입점.

core/infra를 바꿔야 하면 단독 수정 금지 — 루트 CLAUDE.md 확산 표의 해당 행을 전개한다.

## 자주 하는 작업

- 조기/미종료 등 턴 종료 동작 → `orchestrator.run()` 루프(break·aclose·1회 완료 통지 불변식 유지).
- 모델 지시 튜닝 → `prompts.py` (도구 지침은 tools 도메인과 한 세트).
- 옵션 kwarg·SDK 메시지 필드는 `⚠ 검증(§11)` — 방어적 접근 패턴 유지.

## 검증

```bash
python -m py_compile deepassist/*.py deepassist/ws/*.py deepassist/tools/*.py
python -m deepassist.main   # 리포 루트에서 (rag 절대 import 해석 위해)
```
