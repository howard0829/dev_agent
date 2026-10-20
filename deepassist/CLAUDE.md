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
  ⚠ **스폰과 회수는 다른 동작이다** — 스폰 도구만 승인하면 모델이 결과를 못 읽어 "결과가 모이는
  대로 정리하겠다"로 끝난다(2026-07-26~30 다섯 번 재발). 왜 그런지·무엇이 조용히 사라지는지는 개념
  문서 [`docs/concepts/subagent-spawn-vs-harvest.html`](../docs/concepts/subagent-spawn-vs-harvest.html)
  — 서브에이전트 관련 상수·프롬프트를 건드리기 전에 읽을 것.
  ⚠ 노브를 만지면 **`.env(.sample)` → `config.py` → `subagent.py`의 `_SUBAGENT_TOOL_NAMES`와
  `_SUBAGENT_HARVEST_TOOLS`를 한 세트로 → `orchestrator._build_options` + `prompts.py`(회수 지시)**
  까지 함께 간다. 스폰만 승인하면 모델이 결과를 못 읽어 "결과가 모이는 대로 정리하겠다"로 끝난다.
  ⚠ **완료 알림 경로는 SDK 버전이 전제다** — 첫 ResultMessage 뒤에도 stdin을 열어 두는 것은
  claude-agent-sdk 0.2.127+(권고 0.2.160). 그 아래 설치본은 위임 MCP 서버가 있으면 첫 결과에서 stdin을
  닫아 **코드가 맞아도 에이전트가 턴과 함께 죽는다**(2026-10-05 검증, 0.1.50 소스로 확인). 하한은
  `requirements.txt`, 상수는 `subagent.py` "SDK 버전 전제", 설치본은 기동 로그·`/api/health`의
  `sdk_version`. 하한을 바꾸면 `tests/test_sdk_version_gate.py`가 대조한다.
  ⚠ **스폰 ack 판정은 `subagent.is_background_ack` 한 곳** — task_started 바인딩·CLI 문구·소요시간
  셋 중 하나. 시간 임계(1.0s)만 보던 시절엔 부하로 ack가 늦게 오면 완료로 세어 게이트가 풀렸다.
- `subagent.py` · `turn_summary.py` · `transcript.py` · `env_notes.py` — orchestrator에서 떼어낸
  네 덩어리. 서브에이전트(상수 + 라이프사이클 관측) / 턴 종료 요약과 barren 판정 /
  트랜스크립트 jsonl 폴백 회수 / 모델에게 줄 환경 안내 문구.
  ⚠ `subagent.py`의 라이프사이클 함수는 **관측과 표시만** 한다 — 스폰 여부·종료 시점은
  SDK/모델이 정한다(중복 제어 금지).
  ⚠ 트랜스크립트 폴백이 보강으로 알아낸 서브에이전트 sid는 **회수 대상(`sdk_session_ids`)에도 등록**한다 —
  빠지면 `release()`를 피해 사용자 대화가 서버에 남는다. 파일 파싱은 스레드에서, 세션 상태 변경은 이벤트 루프에서만.
  ⚠ `subagent.py`의 식별자는 **밑줄 접두사를 유지**한다 — 문서·`.env.sample`·트러블슈팅이 그 이름을
  키로 참조하므로 리네임은 동작을 안 바꾸면서 문서 6곳을 건드린다(그 파일 docstring에 근거).
- `transcript_sync.py` — **세션 기록을 클라 PC로 복제한다**(Phase 1, 노브 `DEEPASSIST_TRANSCRIPT_SYNC` 기본
  켬 — 2026-10-11, `0`이 롤백). `Session`이 하나씩 소유한다. SDK 스트림이 아니라 **파일을 읽는다** — 실행 중인 턴의 경로에
  아무것도 끼우지 않으므로 턴 종료가 늦어지지 않는다(설계 D1). 되돌리면 안 되는 것:
  ⚠ 확인응답 대기표는 **브리지와 따로**다 — `bridge.request()`에 태우면 `_end_gate`가 진행 중인 위임
  왕복으로 오인하고 타임아웃에 `tool_cancel`이 나간다(D5).
  ⚠ 개행으로 끝난 줄만 보내고 줄을 **건너뛰지 않는다**(큰 줄·깨진 UTF-8은 그 파일을 멈춘다) —
  기록의 줄은 서로를 가리킨다. 문제 줄 **앞의 정상 줄은 먼저 보낸다**(테스트가 실제로 잡은 결함).
  ⚠ 로그에 줄 본문을 남기지 않는다. 고정: `tests/test_transcript_sync.py` · `tests/test_transcript_handler.py`.
  ⚠ 클라의 `disabled` 확인응답은 **일시 정지**다(다음 턴에 풀린다) — 영구 정지로 되돌리면 그 연결의 나머지 대화가
  복원 불가가 된다. 클라 사유(`io_error`·`invalid`)는 `client_*`로 적는다. 복원이 거절할 줄(`transcript_restore.line_ok`)
  에서 동기화도 멈춘다(`line_invalid`) — 검사를 둘로 나누면 "복원 가능"이 거짓이 된다.
  ⚠ 조각·한 줄 상한은 `config._fit_restore_frames`가 WS 수신 상한의 절반 아래로 맞춘다(복원 프레임은 이스케이프로 2배).
  ⚠ 턴 도중 동기화는 **소유 턴**을 기억한다(`start_live(turn)`) — 중지한 옛 턴의 완료 콜백이 다음 턴의
  동기화를 멈추고 옛 번호로 commit하던 결함이 있었다. 루프는 클라 광고 전에도 시작하고 주기마다 광고를 본다.
  설계: [`docs/design/client-owned-transcript.html`](../docs/design/client-owned-transcript.html)
- `transcript_restore.py` — **세션 기록 복원**(Phase 2, 노브 `DEEPASSIST_TRANSCRIPT_RESTORE` 기본 켬 — 2026-10-11).
  클라가 올린 줄을 검증해 표준 위치에 다시 쓰고 기존 resume 경로를 탄다(D2). 블로킹 IO라 handler가
  `to_thread`로 부른다. 되돌리면 안 되는 것:
  ⚠ **경로는 서버가 계산한다**(SDK `project_key_for_directory(AGENT_CWD)`, D7) — 클라 값을 쓰지 않는다.
  2026-10-10 라이브 확인(SDK 0.2.165)으로 실제 CLI 위치와 같음을 확인했다.
  ⚠ 대상이 이미 있으면 **덮어쓰지 않는다**(`exists`) — 주인을 확인할 수 없다. 붙이기는 배타적이다.
  ⚠ 복원 가능 판정은 **설치 버전**으로 한다(`_SDK_MIN_FOR_RESTORE` = `requirements.txt` 하한). 패키지
  존재만 보면 0.1.50 같은 옛 설치본이 광고한 뒤 import에서 터져 그 연결의 수신 루프가 죽는다.
  ⚠ **기동 정리(`sweep_orphans`)는 인스턴스 잠금(`acquire_instance_lock`, `flock`)을 쥔 인스턴스만** 한다 —
  같은 `AGENT_CWD`의 다른 인스턴스(개발·스테이징)의 살아 있는 기록을 지울 수 있었다. ⚠ **잠금은 노브·SDK와 무관하게
  모든 인스턴스가 기동 때 쥔다**(`prepare_at_startup` — 잠금 파일은 SDK 없이 정해지는 `AGENT_CWD` 안). 복원을 켠
  인스턴스만 쥐면 복원을 끈 인스턴스의 기록을 지웠다(2026-10-11 검증). 잠금은 `app.state`가 쥔다. 정리는 SYNC·RESTORE를
  모두 켜고 잠금을 쥐었을 때만, 나이 조건 없이 돈다. v1.0.36 미만 인스턴스와의 공유는 여전히 .env.sample의 전제다.
  ⚠ commit의 `restorable`은 **메인 기록의 동기화가 멈췄으면 거짓**이다(`transcript_sync`) — 클라 사본이 그 앞까지라
  복원하면 이후 턴이 조용히 빠진다.
  ⚠ 복원 뒤 첫 턴의 중단 안내(`INTERRUPTED_TURN_NOTE`)에서 "상태를 먼저 확인하라"를 빼지 말 것 —
  위임 도구는 멱등하지 않다(ADR-0007). 고정: `tests/test_transcript_restore.py`.
- `skills.py` — **운영자 기본 스킬 카탈로그 SSOT**(ADR-0014 · 설계 `docs/design/skills-ui.html`). 폴더 스캔·점검 등급·
  `SkillCatalog`(`app.state` 소유, 불변 스냅샷 교체 · 재스캔은 비차단 잠금) · `build_catalog`(기동) · 점검 명령
  `python -m deepassist.skills check`. 되돌리면 안 되는 것:
  ⚠ **`plugins`는 스킬을 고른 턴에만** 싣는다(`orchestrator._plugins_option`) — 상시 탑재하면 스킬을 고르지 않은 사용자의
  턴에 스킬 설명이 들어간다. `setting_sources=[]`는 그대로(2026-08-01). 스킬 없는 턴의 LLM 요청이 종전과 같음을 실서버로 대조했다.
  ⚠ 카탈로그는 **서버 스캔으로만** 만든다 — CLI `init.skills`로 만들면 내장 스킬이 섞인다. 스킬 id는 `<네임스페이스>:<디렉토리 이름>`
  (CLI 규칙 실측), frontmatter `name`이 다르면 오류로 뺀다. frontmatter의 ` #` 줄 끝 주석은 YAML처럼 버린다(CLI와 같게 읽기).
  ⚠ 검증은 `run()`의 **바깥 `try` 안**(`_skill_rejection`) — 밖이면 조회 예외가 종료 통지 없이 턴을 죽인다. 캐시만 본다(루프 IO 금지).
  ⚠ 슬래시는 프롬프트 **0번 위치**여야 디스패치된다 — 복원 뒤 첫 스킬 턴의 중단 안내는 `UserPromptSubmit` 훅으로 싣는다(`hooks.py`).
  system prompt로 되돌리지 말 것 — CLI는 이어가는 세션에서 첫 턴의 시스템 프롬프트를 다시 써 바뀐 `append`를 버린다(2026-10-11 실검증).
  **내 스킬**(사용자 PC 원본 → 연결 단위 세션 사본, `DEEPASSIST_SESSION_SKILLS_ROOT` — 빈 값 = 꺼짐)도 이 모듈이 SSOT다:
  `validate_user_skill`/`validate_sync`(allowlist · 제어 문자 · UTF-8 바이트 상한) · `materialize`(`.part` → `os.replace`, 집합 단위
  원자적) · `rotate` · `remove_session` · `sweep` · `user_root_problem` · `acquire_root_lock`. 연결 쪽 상태는 `ws/skills_sync.UserSkills`.
  ⚠ 사용자 frontmatter는 **allowlist**(`USER_FM_KEYS`) — `model`·`context`·`allowed-tools` 한 줄로 모델 전환·서브에이전트·도구 사전
  승인이 열리지 않게. 키를 지우고 저장하지 말고 거부한다(쓴 것과 도는 것이 달라진다). 규칙을 바꾸면 클라 사본(`src/skills/skill-rules.ts`)과
  공용 말뭉치를 **같은 커밋에서**(`tests/test_skill_rules_pair.py`).
  ⚠ 루트가 홈·`AGENT_CWD`·기본 스킬 폴더·`~/.claude`·`/`와 같거나 그 조상이면 기동 때 내 스킬을 끈다 — 회수·sweep이 그 아래를 지운다.
  sweep은 **루트 잠금**을 쥔 인스턴스만(잠금은 `AGENT_CWD`가 아니라 루트 자체에 — AGENT_CWD만 다른 두 인스턴스를 가리기 위해).
  ⚠ 내 스킬 턴은 그 순간의 버전을 **실행 태스크 수명 동안** 고정한다(`UserSkills.pin` — 완료 콜백이 푼다). 턴 상태(`begin_turn`이 비우는
  값)에 두면 중지된 턴이 정리되는 동안 다음 턴이 덮어 회전이 쓰는 중인 버전을 지운다.
  고정: `tests/test_skills_catalog.py` · `test_skill_turn.py` · `test_skills_handshake.py` · `test_skill_id_pair.py` ·
  `test_user_skills.py` · `test_user_skill_turn.py` · `test_skills_sync_handler.py` · `test_skill_rules_pair.py`.
- `hooks.py` — **SDK 훅 SSOT**(`ClaudeAgentOptions(hooks=...)`). 승인 게이트의 `PreToolUse` keep-alive와 이번 턴의 추가 맥락
  (`UserPromptSubmit` `additionalContext` — 지금은 복원 뒤 첫 스킬 턴의 중단 안내)을 `build_hooks` 하나가 조립한다. 오케스트레이터에서
  훅을 직접 만들지 말 것(`hooks`는 이벤트 이름이 키인 dict라 두 곳에서 만들면 덮는다 — `tests/test_sdk_hooks.py`가 `HookMatcher` 위치까지 고정).
  ⚠ **턴마다 달라야 하는 글을 `system_prompt.append`에 두지 말 것** — 이어가는 세션에서는 첫 턴의 것만 모델에 닿는다.
  ⚠ `prompt_context_hook`은 **1회만 발화**한다 — 실행 중 추가 지시가 큐에서 꺼내질 때 CLI가 UserPromptSubmit을 다시 울린다(0단계 실측 P0-13, D16).
  (환경 안내 `session_context_note`도 같은 제약을 받는다 — 세션 첫 턴의 값으로 고정된다.)
- `steer.py` — **실행 중 추가 지시**(mid-turn steering, 1단계 서버 · 노브 `DEEPASSIST_STEER` 기본 꺼짐 — 2026-10-11).
  설계 [`docs/design/mid-turn-steering.html`](../docs/design/mid-turn-steering.html) · ADR-0015 · 0단계 실측 `tools/harness/steer_phase0.py`.
  전달은 **CLI 명령 큐**가 한다(끼워 넣을 시점·문구를 서버가 정하지 않는다 — 중복 제어 금지). 서버는 ① `SteerChannel.stream()`으로
  SDK 입력을 턴 수명 동안 열어 두고 ② CLI `command_lifecycle`을 `steer_status`로 중계하며 ③ 미종결 추가 지시가 있으면 `_end_gate`
  뒤 **같은 동기 구간**에서 게이트 사유 `steer`를 세우고, 비면 `close("turn_ending")`하고 루프를 나간다. 되돌리면 안 되는 것:
  ⚠ lifecycle 프레임은 최상위 `type: "command_lifecycle"`이라 **SDK 파서가 버린다**(0단계 실측) — `_translate`의 SystemMessage
  분기로는 받을 수 없고 `build_tap_transport`(`query(transport=)`, `SubprocessCLITransport` 상속)가 파서 앞에서 받는다(D15·K11).
  ⚠ 채널은 **실행 태스크 소유**(`Session.active_steer`는 참조 · 완료 콜백이 자기 것일 때만 비움 · `begin_turn`은 건드리지 않음, D10).
  ⚠ 중지·리셋은 handler가 `_cancel_once` 직후 **동기로** `close("stopped")` — 취소는 `finish_turn`의 첫 await에서야 처리되므로
  `run()`의 finally에만 맡기면 요약이 열린 채널을 읽는다(D14, `tests/test_steer_handler.py`).
  ⚠ `finish_turn`의 `steers`는 payload 리터럴 **앞**에서 try로 받는다 — 리터럴 안의 예외는 종료 통지를 통째로 삼킨다.
  ⚠ 턴 요약(`turn_summary.steer_note` → `counts()`)은 `summary()`보다 **먼저** 찍힌다 — `counts()`는 닫힌 채널의 미종결을 유실로 센다(와이어와 같은 말, 2026-10-12).
  ⚠ 추가 지시 메시지의 `origin: {kind: "human"}`은 필수(없으면 `role: system`으로 들어간다, F13) · `priority: "next"` 명시.
  ⚠ 추가 지시만 붙드는 게이트의 상한은 `STEER_IDLE_SECONDS`(180s)이고 accepted→queued는 `STEER_QUEUE_TIMEOUT`(10s) — 서브에이전트
  drain 예산(30/60분)을 쓰지 않는다(D12). 감시선 D11: 첫 메시지의 lifecycle `started`가 첫 AssistantMessage까지 없으면 WARNING + `unsupported`.
  ⚠ 노브가 꺼진 연결은 `run(session, prompt)` 호출 형태까지 종전과 같다(`0`이 롤백). 고정: `tests/test_steer_channel.py` ·
  `test_steer_handler.py` · `test_sdk_hooks.py`(1회 발화) · `test_agent_complete_wire.py`(steers) · `test_sdk_version_gate.py`.
  운영 SDK 0.2.165 · CLI 2.1.294 재실측 완료(2026-10-12 — 0단계 판정 · 실 서버 · 클라 끝단 모두 0.2.160과 같음). 클라 2단계는 v1.2.0에 구현(광고가 없으면 클라는 종전처럼 잠긴다 — `deepassist-vscode/CLAUDE.md` "실행 중 추가 지시") · 실제 VSCode(macOS)·실제 모델 검증 완료(2026-10-12) · 운영 게시와 노브 켬은 미완.
- `prompts.py` — 시스템 프롬프트 보강(`DEEPASSIST_IDENTITY` + `DEEPASSIST_TOOL_GUIDE`). 제품 정체성
  각인 / 위임 도구 사용법·슬래시 경로·RAG 근거 규칙. 클라 OS 컨텍스트는 orchestrator가 런타임에
  덧붙인다. ⚠ 정체성은 **preset `claude_code` + append**로만 덮는다 — preset을 교체하면 프리셋의
  작업 지침이 통째로 사라진다(성능 저하). ⚠ `system_prompt.append`에서 정체성 문구는 **맨 앞**이다 — 뒤쪽의 긴
  도구 지침에 묻히지 않게 하는 순서이므로 조립 순서를 바꾸지 말 것.
  ⚠ **에이전트가 진행 여부를 묻게 하지 말 것** — 확인은 지시가 서로 모순되거나 되돌릴 수 없는 변경일 때뿐이다
  (2026-10-11 사용자 지시 · `[컨텍스트 한도]` "작업 나누기" · `tests/test_tool_range_args.py`). 한 턴에 못 끝내면 끝낸·남은 범위를
  밝히고 다음 메시지에서 이어간다. 승인 게이트(`DEEPASSIST_APPROVAL_TOOLS`)도 같은 이유로 기본 꺼짐이다.

### 외부 MCP 서버 등록 (`DEEPASSIST_MCP_SERVERS`)

`.env`의 JSON dict를 `config`가 파싱하고 `_build_options()`가 in-process MCP(위임·knowledge)와 함께
SDK `mcp_servers`에 병합한다. 두 형태를 받는다:

- stdio — `{"name": {"command": "python", "args": ["path/to/server.py"]}}`
- http — `{"name": {"type": "http", "url": "https://..."}}`

⚠ 등록 서버의 도구는 `allowed_tools`에 **`mcp__<서버명>__*` glob으로 자동 사전승인**된다. 서버명만
알고 도구 목록을 몰라도 통째 허용되므로 introspection이 필요 없다 — 다만 **`__*`가 빠지면 프리픽스만
남아 SDK가 무시**하고 모든 도구가 승인되지 않는다. 등록 자체가 사용자 opt-in이라 통째 승인은 안전하다
(잘못된 JSON이어도 서버는 떠야 하므로 `config`가 빈 dict로 폴백한다).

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

⚠ **예외처럼 보이는 것 하나** — `serverload.ServerLoad`(동시 접속·동시 턴 게이지)는 세션 하나의
값이 아니라 **모든 세션의 합**이라 세션이 소유할 수 없다. 그래서도 모듈에 두지 않는다: 인스턴스는
`main.py`의 `app.state`가 소유하고 `WSHandler`가 **생성자로 받는다**. 새로 생기는 프로세스 단위
수치도 같은 방식으로 — 모듈 최상위에 `_LOAD = ...`를 만들지 말 것(`tests/test_server_load.py`가 고정).
게이지를 **줄이는 자리**도 계약이다 — 접속은 `handle()`의 `finally`, 턴은 `run_task`의 done 콜백. 예외·끊김·중지로
끝나는 경로가 정상 종료보다 흔해 다른 자리에 두면 게이지가 남는다.

### ⚠ 턴 종료 통지는 `finish_turn()` 하나로 (불변식)

**`agent_complete`는 어떤 종료 경로에서든 정확히 1회 나가야 한다 — 정상·중지·오류·연결종료.**
UI가 실행 중 상태를 되돌리는 프레임은 이것뿐이라(webview `handleAgentComplete`), 한 경로라도
빠지면 사용자는 "종료되지 않는다"고 느낀다. 종료 통지를 여러 곳에 복제하지 말고 **멱등
`Orchestrator.finish_turn()`**(`session.turn_done` 가드)만 부를 것. 중지/리셋 시에는 `ws/handler.py`가
SDK 정리를 기다리지 않고 **먼저** 호출해 체감 지연을 0으로 만든다 — 전체 규칙은
[`ws/CLAUDE.md`](ws/CLAUDE.md) "불변식: 사용자의 중단 조작" 참조.
⚠ `finish_turn`은 `agent_complete` **앞에서** `session.text.finish()`로 잔여 델타를 비운다 — `agent_complete` 뒤에
도착한 텍스트는 클라가 턴을 닫은 뒤라 버리므로, 순서를 바꾸면 병합 창이 텍스트를 삼킨 것처럼 보인다.

### ⚠ 불변식: 오류는 **사용자에게 도달**해야 한다 (종료 통지만으로는 부족)

**턴이 오류로 끝났다면 사용자는 ① 끝났다는 것과 ② 왜 끝났는지를 모두 알아야 한다.**
`finish_turn()`은 ①만 책임진다 — ②가 빠지면 사용자에게는 "쓰다 말고 조용히 멈춤"으로 보이고,
그 상태에서 다시 입력하면 아무 반응이 없어(진행 중이면 `busy`) **"세션이 죽었다"**가 된다.
2026-09-03에 정확히 그랬다(SDK↔CLI 스트림이 1MB 프레임 상한에 걸려 턴이 통째로 사망).

- **오류 원문을 지우지 않는다.** `detail = f"{type(e).__name__}: {e}"`는 분류가 틀렸거나
  미분류일 때 유일한 진단 단서다. 안내 문구는 **덧붙이는 것**이지 대체가 아니다.
- **확정할 수 있는 원인만 사람 말로 바꾼다**(`_ERROR_HINTS`). 추측 금지. 새 부류를 추가할 땐
  **순서가 곧 우선순위**임을 기억할 것 — 맨 substring 매칭이라 뒤 항목의 문구를 앞 항목이
  가로챌 수 있다(`401`이 토큰 수에 우연히 섞이던 사고). `tests/test_context_overflow.py`·
  `tests/test_stream_broken.py`가 서로를 삼키지 않는지 고정한다.
- **표면은 채팅이다.** `MT.ERROR`는 확장에서 토스트로만 뜨던 시절이 있었고 webview에는
  분기 자체가 없었다 — 토스트는 놓치면 끝이고 대화 기록에 남지 않는다. 클라 계약은
  [`deepassist-vscode/CLAUDE.md`](../deepassist-vscode/CLAUDE.md) "오류는 대화에 남긴다".
- **원인을 사후에 가릴 수단을 함께 남긴다.** 예외 문구만으로 갈리지 않는 부류가 있다 —
  스트림 파손은 "어느 프레임이 컸는가"가 예외에 실려 오지 않는다(SDK가 버퍼를 버린다).
  그래서 오류 경로에서 `_log_cli_stderr_tail()`로 CLI stderr 꼬리를 남기고, 도구 결과 크기는
  `tools.note_tool_output_size()`가 상시 관측한다. 판정 절차는
  [`docs/observability/sdk-stream-broken.html`](../docs/observability/sdk-stream-broken.html).
- **오류 `ResultMessage`의 통지 조건은 `is_error or (subtype is not None and subtype != "success")`다.** 예전엔
  `error_during_execution`을 정상 종료로 다뤄 **오류 표시 없는 빈 답변**이 나갔다(컨텍스트 한도 초과가 이 경로로 왔다).
  `subtype is None`을 제외하는 이유: SDK가 필드명을 바꾸면(§11) 정상 턴 전부에 오류 프레임이 가므로, 그 회귀는
  "subtype 예상 밖" WARNING에 맡긴다.

### ⚠ SDK stdout 프레임에는 상한이 있다 — 큰 결과를 무심코 왕복시키지 말 것

도구 결과·모델 응답·서브에이전트 결과는 전부 **CLI stdout NDJSON 한 프레임**으로 돌아온다.
SDK 전송 계층이 그것을 누적하다 상한(`config.SDK_MAX_BUFFER_BYTES`, SDK 기본 1MB)을 넘기면
**리더 태스크가 죽고 재동기화 없이 그 턴이 끝난다.** 새 기능이 큰 텍스트를 SDK로 되돌리게
된다면(스풀 본문·대용량 도구 결과·서브에이전트 산출물 종합) 이 한계를 먼저 계산할 것.
⚠ 상한을 올리는 것은 **완화이지 수정이 아니다** — 원인이 둘(큰 프레임 / 파서 누적 desync)이고
**로그로만 갈린다.** 올릴 땐 남은 근본 원인을 함께 적는다.

노브 셋은 `.env(.sample)` → `config.py`(값·근거 SSOT)에서 파생한다 —
`DEEPASSIST_SDK_MAX_BUFFER_BYTES`(`_build_options`의 `max_buffer_size`) ·
`DEEPASSIST_TOOL_OUTPUT_WARN_CHARS`(`tools/__init__.py`의 `note_tool_output_size` — **모든 도구
결과가 지나는 한 곳**) · `DEEPASSIST_CLI_STDERR_TAIL_LINES`(`ws/session.py`가 턴마다 비우고
오류 경로에서 꼬리를 남긴다). 판정 절차는
[`docs/observability/sdk-stream-broken.html`](../docs/observability/sdk-stream-broken.html),
고정은 `tests/test_stream_broken.py`.

### ⚠ 와이어 페이로드에 SDK 값을 **그대로** 싣지 않는다

`_translate`가 SDK 메시지에서 꺼낸 값(`getattr(msg, ...)`)은 **형태가 보장되지 않는다**(§11).
`getattr(msg, "x", None) or {}` 패턴이 막는 것은 **필드 부재**뿐이고 **타입은 막지 않는다** —
객체가 오면 그대로 통과해 `ws.send_json`의 `json.dumps`에서 터진다.

- **클라로 나가는 값은 열거해서 만든다.** `finish_turn`의 `wire_metrics`가 그 예다(SDK
  `usage`를 싣지 않는다 — 클라가 읽지도 않는다). "지우기"가 아니라 "열거"인 이유: 지우면
  같은 dict에 값을 추가할 때 재발하고, 열거하면 그 부류가 닫힌다.
- **소스에서 빼지 말고 전송 경계에서 걸러낸다.** `log_turn_summary`가 같은 dict의 `usage`로
  토큰 계측을 찍는다(컨텍스트 초과 곡선 관측). 로그가 먼저·전송이 나중이라 경계에서만
  걸러야 관측이 산다. 소비자가 둘인 값은 **한쪽만 강화하면 반쪽 방어**가 된다 — 실제로
  로그 경로(`_usage_get`)만 형태 방어를 갖고 와이어는 없던 기간이 있었다.
- **종료 통지 전송은 실패에 견뎌야 한다.** 여기서 예외가 새면 셋이 겹쳐 **완전 무음**이
  된다: `turn_done`이 이미 True(재시도 멱등 가드에 막힘) · `run()`의 마지막 호출은 try
  **밖** · 태스크 예외는 handler가 `contextlib.suppress`로 회수. 서버 로그 0줄에 UI는
  재접속까지 '실행 중'이고, 직전 턴 요약은 정상으로 보여 오진까지 부른다.
  경위·검증: `memory/trouble_shootings/orchestration.md` · `tests/test_agent_complete_wire.py`

## B. core/infra (계약층 ⚑ — 바꾸면 전 도메인 파급, 원칙 읽기만)

- `config.py` — **모든 환경변수의 SSOT.** 포트·타임아웃·모델명·도구 목록·`CLIENT_TOOL_NAME`. 값을
  다른 곳에 복제하지 말 것.
  ⚠ **`CLAUDE_CONFIG_DIR`는 env 노브가 아니다 — `.env`·`main.py`·`options.env` 어디에도 넣지 말 것.**
  주는 순간 CLI 설정 파일이 `<home>/.claude.json` → `<home>/.claude/.claude.json`로 옮겨가 기존
  설정과 단절된다(트랜스크립트 위치는 그대로). `_pin_claude_config_dir()`가 import 시점에 상속값을
  제거하고 같은 절대경로를 `config.CLAUDE_CONFIG_DIR`로 계산해 **회수에만** 쓴다.
  경위: `memory/trouble_shootings/core-infra.md`.
- `protocol.py` — 와이어 계약(`MessageType`). 확장 `ws-client.ts`의 메시지 타입과 **필드명 완전 일치**.
- `llm/` — **LLM 프로바이더 추상화**(ADR-0003). `registry.py`가 프로바이더 SSOT이고
  `config.llm_providers()`가 여기서 파생한다. `base.py`의 `resolve()`를 연결 테스트와 실행이
  공유하므로 "테스트는 통과하는데 실행은 다른 데로"가 생기지 않는다. 규칙은 항목마다 다르다
  (ADR-0005): **모델·키는 클라 입력 > `.env`, 엔드포인트는 언제나 `.env`.**
  ⚠ 클라가 보낸 `base_url`·`vllm_url`·`openai_base_url`을 다시 읽지 말 것 — 구버전 vsix가
  아직 보내지만 무시하는 것이 의도다(stale 주소가 서버 `.env`를 이기던 반복 사고의 제거).
  프로바이더 추가 = 클래스 1개 + registry 1줄(UI는 `capabilities`로 그려져 vsix 재배포 불필요).
  HTTP는 `Fetcher` 주입 seam이라 테스트가 네트워크 없이 돈다(`tests/test_llm_registry.py`).
  ⚠ **`llm/env.py`는 SDK 서브프로세스 env 조립의 유일한 출처**다(`build_agent_env`).
  `_build_options()`가 `ClaudeAgentOptions(**opts)`를 만드는 탓에 SDK 없이는 호출할 수 없어,
  *어떤 자격증명이 어느 백엔드로 나가는가*라는 가장 위험한 결정을 SDK 비의존 순수 함수로
  떼어냈다. 인증 모드(`legacy`/`byok` — Bring Your Own Key, 사용자가 가져온 자기 벤더 키로
  실행)와 **vLLM에 사용자 벤더 키를 싣지 않는 누출 방지**(자리는 게이트웨이 키 — 비우면 CLI가 "Not logged in"으로
  거절하고, `options.env`에서 `pop`한 키는 부모 `os.environ` 값으로 되살아난다 — 2026-10-11)가 여기 있으니,
  `tests/test_agent_env.py`의 대조 테스트를 약화시키지 말 것.
- `__init__.py` — `__version__` **하나만 있는 파일**. `/api/health`의 `version`으로 그대로 나가
  *붙어 있는 서버가 어느 릴리스인가*를 알려주는 유일한 표면이다.
  ⚠ **클라 `deepassist-vscode/package.json`의 version과 항상 같은 번호**로 유지한다 — 올릴 계기는
  늘 클라 쪽에 있고(확장 version 상향은 배포 조건), 서버 값이 뒤처져도 **아무 증상이 없어**
  리뷰로 잡히지 않는다(2026-09-03: 클라가 두 번 오르는 동안 서버는 `1.0.10`에 정지).
  `tests/test_version_alignment.py`가 고정 — 클라를 올렸는데 이 테스트가 실패하면 여기를 올릴 차례다.
- `main.py` — FastAPI 앱·`/ws`·health 진입점. health는 설정값(`model`·`anthropic_base_url`·
  keepalive)에 더해 **실측 부하**(`load`)를 함께 돌려준다 — 워크스테이션 1대에 모든 사용자가
  타므로 "몇 명까지 초대해도 되는가"의 근거가 여기서 나온다(`serverload.py`).
  ⚠ **관측일 뿐 상한이 아니다** — 동시성 제한·사용자별 쿼터는 이 값을 실측한 뒤에 정한다.
  ⚠ `uvicorn.run`에 **`ws_ping_interval`·`ws_ping_timeout`을 명시**한다(기본값에 의존 금지 —
  uvicorn 기본 20s/20s가 코드에 안 보여 끊김 원인으로 의심되지 못했다). `lifespan`은
  `_loop_lag_monitor`를 띄우고 `finally`에서 반드시 회수한다 — 종료 통지를 막지 않을 것.
  연결 수명 계약은 [`ws/CLAUDE.md`](ws/CLAUDE.md) "keepalive는 3계층".
  ⚠ `logging.basicConfig`의 폴백 레벨은 `config.LOG_LEVEL` 기본값(WARNING)과 같게 둔다(오타로 폴백에 떨어졌을 때
  "기본이 WARNING"이 거짓이 되지 않게). 접속 한 줄은 `deepassist.ws.access` 로거만 INFO로 올려 기본 레벨과 무관하게
  보이게 한다 — 전체를 INFO로 올리지 말 것(진짜 경고가 묻힌다). 접속 로그를 줄이려면 레벨이 아니라 클라 헤더 쪽
  (`GTAS_DIRECTORY_URL` 비움 → 이름·부서 없이 사번만)이다.

### 모델·엔드포인트·키가 정해지는 경로 (llm 4종 노브)

루트 확산 표의 llm 관련 항목은 전부 이 절로 모인다. **네 개가 서로 다른 규칙을 따르므로
한 덩어리로 기억하지 말 것.**

**① 프로바이더 목록** (`DEEPASSIST_DEFAULT_PROVIDER`·`OPENAI_*`·`VLLM_BASE_URL`)
`.env` → `config.py` → **`llm/registry.py`(SSOT: 목록·capabilities·`ui_meta`)** →
`config.llm_providers()` → `ws/handler.py`(session_init `providers`) → 클라 설정 패널.
프로바이더 추가는 클래스 1개 + registry 1줄이면 되고, UI는 서버가 내려주는 `capabilities`로
그려지므로 **vsix 재배포가 필요 없다**(ADR-0003).
⚠ **`OPENAI_API_KEY`는 설정 패널 초기값으로 webview에 내려간다** — 다중 사용자 서버에서는
`.env`를 비울 것(채워 두면 전원이 소유자 예산을 쓰고, 고갈되는 순간 전원이 멈춘다).

**② 값 해석** — **`llm/base.py`의 `resolve()` 한 곳**을 연결 테스트와 실행이 공유한다.
그래서 "테스트는 통과하는데 실행은 다른 데로 나간다"가 구조적으로 생길 수 없다.
규칙은 항목마다 다르다(ADR-0005): **모델·키는 클라 입력 > `.env`, 엔드포인트는 언제나 `.env`.**
⚠ 클라가 보낸 `base_url`·`vllm_url`을 다시 읽지 말 것 — 구버전 vsix가 아직 보내지만 **무시하는
것이 의도다**(stale 주소가 서버 `.env`를 이기던 반복 사고의 제거).

**③ 모델 선택지 목록** (`OPENAI_MODELS`·`VLLM_MODELS`)
`.env` → `config.py` → **`llm/providers.py`의 `env_models()`가 파생 규칙 SSOT** → `ui_meta()`의
`models`·`default_model` → session_init → 클라 설정 패널.
**목록이 비었는가 하나로 드롭다운/텍스트 입력이 갈린다 — capability 플래그를 새로 만들지 말 것**
(ADR-0006). ⚠ `default_model`은 **언제나 목록 안**이어야 한다(밖이면 드롭다운이 표시하지 못해
*보이는 모델 ≠ 도는 모델*이 된다). ⚠ 값 전체를 홑따옴표로 감쌀 것 — `start.sh`가 `.env`를
`source`하므로 따옴표 없는 공백은 변수를 통째로 비운다(기동 방식에 따라 증상이 갈린다).
⚠ 테스트는 `OPENAI_MODELS`·`VLLM_MODELS`를 비우고 돈다 — `.env`를 source한 셸에서는 첫 항목이 `default_model`이 되어
폴백 경로를 타지 않는 오탐이 실제로 났다(`tests/test_agent_env.py`·`tests/test_llm_registry.py`).
구 메시지 `fetch_vllm_models`는 `fetch_models`와 같은 분기(`ws/handler.py`)로 받는다 — 구버전 vsix 호환 경로이므로
상수(`protocol.FETCH_VLLM_MODELS`)와 분기를 지우지 말 것.

**④ 이름 네임스페이스** — **LiteLLM `model_name` 하나다**(ADR-0004). 설정 패널 목록도 실행 모델
(`ANTHROPIC_MODEL`)도 이 이름을 쓰고, `llm/litellm_gateway.py`가 `/v1/models`로 조회한다.
LiteLLM 안쪽에서 `litellm_params.model` == 실제 vLLM `--served-model-name`이어야 하는데
**그 일치는 리포 밖 `config.yaml` 소관이라 UI 목록에 뜨는지로만 확인된다.**
`.env`의 `DEEPASSIST_MODEL`은 클라·프로바이더가 모두 빈 경우의 최종 폴백이고,
실행 모델 폴백은 `orchestrator._resolve_target`.

**⑤ 자격증명 조립** (`ANTHROPIC_BASE_URL`·`DEEPASSIST_LITELLM_KEY`·`DEEPASSIST_AUTH_MODE`)
위 B절 `llm/env.py` 참조 — `build_agent_env()`가 유일한 출처다.
⚠ `DEEPASSIST_LITELLM_KEY`는 **문서 RAG의 임베딩·리랭커도 쓴다**(`tools/knowledge.py`
`_rag_api_key`, ADR-0012) — 사용자 프로바이더 키(②의 `resolve().api_key`)는 rag로 가지 않는다.
⚠ `byok`(기본값)는 **리포 밖 LiteLLM `config.yaml`을 전제로 한다**(샘플
`litellm.config.sample.yaml`). 전제가 깨지면 증상이 **"설정 패널 연결 테스트는 통과하는데
에이전트만 인증 실패"** 로 나온다 — 테스트는 프로바이더 엔드포인트를 **직접** 찌르고 실행만
LiteLLM을 지나기 때문에 **두 경로가 겹치지 않는다**(`memory/trouble_shootings/core-infra.md`).
⚠ `run()`의 "query 시작" INFO 한 줄(`redact_env(options.env)`·인증 모드)은 **에이전트가 실제로 어디로 나갔는가의
유일한 관측 지점**이다 — 연결 테스트는 서버 프로세스가, 에이전트는 SDK 서브프로세스가 하므로 env 주입 어긋남
(2026-08-01 `settings.json` 덮어쓰기)은 테스트로 잡히지 않는다. 지우거나 DEBUG로 내리지 말 것. 자격증명은
`redact_env`로 마스킹한다 — 원문 로깅 금지.

core/infra를 바꿔야 하면 단독 수정 금지 — 루트 CLAUDE.md 확산 표의 해당 행을 전개한다.

## 자주 하는 작업

- 조기/미종료 등 턴 종료 동작 → `orchestrator.run()` 루프(위 A절 불변식 유지: 서브에이전트 drain·`aclose`·완료 통지 1회).
- 모델 지시 튜닝 → `prompts.py` (도구 지침은 tools 도메인과 한 세트).
- 옵션 kwarg·SDK 메시지 필드는 외부 계약 가정이다(§11) — 방어적 접근 패턴 유지. 마커는 함수 밖(모듈 머리말·docstring)과
  `docs/design/architecture.md` §11.2에 둔다(함수 본문에는 주석을 두지 않는다).

## 미완 골격 (§11) — 켜기 전에 확인할 것

아래 둘은 **`_build_options()`에 배선만 되어 있고 런타임 검증이 안 됐다.** 관련 기능을 추가하기 전에
설계 문서(`docs/design/architecture.md`)의 해당 절을 먼저 읽을 것.

- **토큰 단위 스트리밍** — 배선 완료, **기본 on**(`DEEPASSIST_STREAM_PARTIAL=1`, 2026-08-15 승격).
  `_translate()`에 `StreamEvent` 분기가 있고 발송은 `textstream.AgentTextEmitter`로 모았다(중복
  억제·채널 분리·델타 병합). ⚠ **다중 클라 부하 실측은 아직 하지 않았다** — 델타는 WS 메시지를
  수십 배로 늘리는데 이 서버는 단일 루프에 여러 사용자를 태운다. 여러 명이 붙었을 때만 나타나는
  도구 타임아웃·heartbeat 지연·중지 반응 지연은 **이것부터 의심**하고, 완화는
  `STREAM_COALESCE_SEC` 상향 → 그래도 남으면 `STREAM_PARTIAL=0`(답변은 그대로, 흐름만 블록 단위).
  실측 방법·기준은 `docs/design/progress-streaming.html` §10. 방어 패턴
  (`type(msg).__name__`+`getattr`)은 새 분기에도 그대로 유지할 것.
  `agent_text` 계약 둘: ① `block_id` 하나에는 채널 하나 — 채널(answer/reasoning)이 바뀌면 새 `block_id`를 발급한다
  (클라가 `block_id`로 세그먼트를 찾아 병합하므로 한 id에 섞으면 서로 덮어쓴다). ② `channel`은 answer일 때도 항상
  싣는다(클라가 "없으면 answer"로 추측하지 않게).
- **승인 게이트** — `canUseTool` → `approval_request`. SDK가 콜백을 부르려면 **세 조건이 함께** 필요하다:
  ① 스트리밍 입력(`run()`의 `_as_user_stream`) ② `PreToolUse` keep-alive 훅(`hooks.py`) ③ 대상 도구를
  `allowed_tools`에서 제외. `config.APPROVAL_TOOLS`가 비면(기본) 이 경로 전체를 건너뛰므로 기본 동작은
  무변경이다 — ⚠ **기본은 꺼짐으로 둔다**: 켜면 대상 도구마다 승인 카드가 떠 "묻지 않고 진행"하는 기본 흐름이 바뀐다.
  요청 payload는 webview 승인 카드의 계약이다(`orchestrator.approval_request_payload` — `id`=`request_id` · `title` ·
  `summary` · `timeout_seconds` · `on_timeout: "reject"`). 무응답은 거부이고 `approval_resolved`로 카드를 닫는다
  (예전엔 `id`만 실어 카드가 그려지지 않았다). 2026-10-11 실 CLI 2.1.294 · SDK 0.2.165로 승인·거부·무응답과
  실제 VSCode의 카드 렌더·승인을 확인했다(`tests/test_approval_gate.py` · 클라 `test/chat-approval-gate.test.js`).

## 검증

```bash
python -m py_compile deepassist/*.py deepassist/ws/*.py deepassist/tools/*.py
python -m deepassist.main   # 리포 루트에서 (rag 절대 import 해석 위해)
```
