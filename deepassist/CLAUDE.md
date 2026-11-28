# 모듈: orchestration + core/infra (`deepassist/`)

> 세션 스코프 컨텍스트다. 하위 폴더 `ws/`·`tools/`는 각자 `CLAUDE.md`를 둔다. 전체 지도는 [`docs/module-map.md`](../docs/module-map.md),
> 파급 규칙은 루트 [`CLAUDE.md`](../CLAUDE.md) 확산 표에 있다. 메커니즘의 동작 원리와 설계 결정 번호(D·K·P)는 모듈 머리말과 docstring에 있다.
> 여기에는 **지켜야 할 규칙**만 적는다. 사고 경위는 [`memory/trouble_shootings/`](../memory/trouble_shootings/README.md)에 있다.

이 폴더에는 성격이 다른 두 부류가 있다. A는 여기서 작업하는 도메인이고 B는 전 도메인이 공유하는 계약층이다.

## A. orchestration (도메인 — 여기서 작업)

> **대원칙: Claude Agent SDK가 core agent다 — 중복 제어 금지.** SDK가 하는 일(에이전트 루프, 도구 실행 결정, 서브에이전트 스폰, 계획·재시도)을
> 재구현하거나 스트림을 가로채 강제하지 않는다. 이 도메인의 역할은 ① `query()` 옵션 조립 ② 클라이언트로의 흐름 제어(위임 왕복, turn 종료,
> 서브에이전트 라이프사이클 관측, `_translate` 번역)뿐이다. SDK 동작은 옵션(허용 도구·프롬프트)으로만 바꾼다.

### `orchestrator.py`

`_build_options()`가 `ClaudeAgentOptions`(위임 MCP, knowledge MCP, skills, system_prompt, permission, env)를 조립하고, `run()`이 SDK 메시지를
`_translate()`로 UI 프로토콜로 옮긴다. 서브에이전트는 정의하지 않는다(`agents=` 미지정). SDK 내장 `Agent`/`Task`만 사전승인하고 스폰은 SDK와 모델이
정한다. SDK 메시지는 `type(msg).__name__`과 `getattr`로 방어적으로 읽는다.

**턴 종료**

- **턴은 SDK가 스트림을 닫을 때 끝난다.** 종료형 `ResultMessage` 뒤 `_end_gate`는 입력(추가 지시)을 닫을 시점만 정한다. 게이트가 풀려도
  `break`·`aclose()`하지 않는다. 입력이 끝나면 SDK가 CLI의 실행 종료(`idle` 또는 자체 태스크 장부)를 기다려 stdin을 닫고 CLI가 스스로 끝난다.
  SDK와 CLI는 한 패키지로 고정되므로 그 판정은 늘 짝이 맞고, 우리 판정이 틀려도 결과를 잃지 않는다. 근거는 `_SETTLE_STREAM_SECONDS` 머리말에 있다.
- **CLI를 끊는 경로는 넷뿐이다.** 중지·끊김 / drain 예산(`drain_budget`) / 입력을 닫은 뒤 SDK가 스트림을 닫지 않음(`_SETTLE_STREAM_SECONDS`,
  `settle_timeout`) / 미종결 추가 지시 무활동(`STEER_IDLE_SECONDS`, `steer_timeout`). 마지막 경로를 둔 이유: 결과 없는 추가 지시로 다시 열린 실행은
  SDK가 끝내지 못한다.
- **예산은 무활동으로만 잰다 — 벽시계 상한을 다시 넣지 않는다.** 종전 3600s 절대 상한(`_SUBAGENT_COLLECT_MAX_SECONDS`, 폐기)은 진행을 보고하며
  일하던 병렬 서브에이전트 10개를 1시간에 일괄 `incomplete`로 버리고 예고문으로 턴을 끝냈다(2026-11-10). 멈춘 에이전트는 CLI stall watchdog(무진행
  600s → `failed` 알림)과 무활동 창이 끊고, 일하는 에이전트를 끝내는 것은 사용자의 중지뿐이다.
- **예산으로 끊은 턴은 사용자에게 알린다.** `_truncation_notice` → `MT.ERROR{code: turn_truncated}`를 **회수 뒤 · 종합 전 · `agent_complete` 앞에** 보낸다
  (회수 전에 보내면 "못 받았다" 카드 뒤에 회수한 결과로 쓴 답변이 이어진다). 종합 전에는 남은 서브에이전트를 미완으로 닫는다 — 상태 줄이 개수 대신
  `transient` 종합 안내를 말하게(`_synthesize` docstring). `drain_budget`은
  언제나, `settle_timeout`·`steer_timeout`은 남은 서브에이전트·위임이 있을 때만(게이트가 "남은 일 없음"으로 본 뒤라 대개 잃은 것이 없다). 고정 `tests/test_drain_budget.py`.
- **입력을 닫을 시점은 CLI 실행 상태로 판단한다.** `_end_gate`는 `pending`, `agents`(장부) 다음에 `session.cli_state`
  (`system/session_state_changed`)를 본다. 이 턴에 백그라운드 일이 있었고 값이 정확히 `running`이면 연다. 그 밖의 값(`idle`·`requires_action`·모르는
  값)이면 닫되, 메인 답변의 `ResultMessage`가 아직이면(`answer_open`) 기다린다. 시각으로 추정하는 `followup`은 상태를 보고하지 않는 CLI의 폴백이다.
  `llm/env.py`의 `CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS=1`을 빼지 않는다. SDK는 이 프레임을 호출자에게 숨긴다.
- **알림이 메인 턴 도중에 전달되면 후속 턴은 없다.** 그때 "알림을 반영했는가"는 답변 내용에 달렸고 시각 비교(`notifications_integrated`)로는
  가릴 수 없다. 그래서 알림은 모델이 읽는 형태로 가야 하고(`llm/env.py` `MODEL_CAPABILITIES`), 알림 뒤 답변이 예고문 길이면 WARNING을 남긴다.
- **빈 결과는 답변이 아니다.** 터미널 이후의 `ResultMessage(num_turns=0)`(`bookkeeping`)는 CLI가 병렬 완료 알림을 묶을 때 낸다. 후속 답변으로
  세지 않는다. "알림을 반영했다"는 `subagent.notifications_integrated`(채택한 답변이 마지막 알림과 마지막 미채택 후속 결과보다 늦은가)로만 판정한다.
- 자연 종료 때 오류 결과 뒤에 오는 `ResultError`와 종료 코드 1의 `ProcessError`는 `_is_reported_result_error`가 부산물로 분류한다. 오류 카드가
  두 번 나가는 것을 막는다.
- `AGENT_COMPLETE`는 루프 종료 후 1회만 보낸다.
- 고정: `tests/test_cli_session_state.py`(`TestNaturalStreamEnd` 외) · `tests/test_subagent_notifications.py`(음성 대조 `settle=0`). 실측: `tools/harness/subagent_parallel.py`
  (`--fault all`로 판정 고장을 주입한다). 경위: `memory/trouble_shootings/orchestration.md` 2026-11-09 두 항목.

**서브에이전트**

- **스폰과 회수는 다른 동작이다.** 스폰 도구만 승인하면 모델이 결과를 읽지 못해 예고만 하고 끝난다(2026-07-26~30 다섯 번 재발). 노브를 만지면
  `.env(.sample)` → `config.py` → `subagent.py`의 `_SUBAGENT_TOOL_NAMES`·`_SUBAGENT_HARVEST_TOOLS` → `orchestrator._build_options` + `prompts.py`(회수 지시)를
  한 세트로 본다. 상수와 프롬프트를 건드리기 전에 [`docs/concepts/subagent-spawn-vs-harvest.html`](../docs/concepts/subagent-spawn-vs-harvest.html)을 읽는다.
- **완료 알림 경로는 SDK 버전이 전제다.** 첫 `ResultMessage` 뒤에도 stdin을 열어 두는 것은 claude-agent-sdk 0.2.127+(권고 0.2.160)다. 그 아래에서는
  에이전트가 턴과 함께 죽는다. 하한은 `requirements.txt`, 상수는 `subagent.py` "SDK 버전 전제", 대조는 `tests/test_sdk_version_gate.py`다.
- **스폰 ack 판정은 `subagent.is_background_ack` 한 곳에서 한다.** task_started 바인딩, CLI 문구, 소요시간 중 하나면 ack다. 시간 임계만 보면 부하로
  ack가 늦을 때 완료로 센다.

**SDK 호출**

- **SDK 호출은 `_sdk_query`로만 한다**(`run()`·`_synthesize`). 공개 `query()`는 닫혀도 안쪽 제너레이터를 닫지 않아 CLI 종료를 기다리지 않는다. 그러면
  `agent_complete`와 `Session.release()`가 CLI 종료보다 먼저 돌아, 회수한 기록 파일이 되살아난다(2026-10-23). transport를 직접 만들어 닫는 안은 SDK의
  옵션 조정(`_configure_can_use_tool`)이 빠져 승인 게이트가 깨지므로 기각했다. `tests/test_sdk_query_close.py`의 특성 테스트가 실패하면 SDK가 고친 것이다.

### `subagent.py` · `turn_summary.py` · `transcript.py` · `env_notes.py`

각각 서브에이전트 상수와 라이프사이클 관측, 턴 종료 요약과 barren 판정, 트랜스크립트 jsonl 폴백 회수, 모델에게 줄 환경 안내를 맡는다.

- `subagent.py`의 라이프사이클 함수는 **관측과 표시만** 한다. 스폰 여부와 종료 시점은 SDK와 모델이 정한다.
- `subagent.py`의 식별자는 **밑줄 접두사를 유지한다.** 문서, `.env.sample`, 트러블슈팅이 그 이름을 키로 참조한다.
- 트랜스크립트 폴백이 보강으로 알아낸 서브에이전트 sid는 **회수 대상(`sdk_session_ids`)에도 등록한다.** 빠지면 `release()`를 피해 대화가 서버에 남는다.
- 폴백 ③(`subagents/agent-<id>.jsonl`)은 **이번 턴에 끝난 태스크 id**(`Session.turn_task_ids`에서 아직 장부에 남은 — 방금 잘린 — 에이전트를 뺀 것)로만
  고르고, 모든 폴백 경로는 **이번 턴에 쓰인 레코드**(`timestamp` ≥ 턴 시작)만 읽는다. 수정 시각으로 되돌리지 않는다 — 5초 안에 이어진 턴이 앞 턴의 결과를,
  `SendMessage`로 재개한 에이전트(같은 task_id·같은 파일)가 앞 턴의 보고를 이번 턴 산출물로 내보냈다(2026-11-10, `tests/test_harvest_turn_scope.py`).
- 파일 파싱은 스레드에서, 세션 상태 변경은 이벤트 루프에서만 한다.

### `transcript_sync.py` — 세션 기록을 클라 PC로 복제

Phase 1이다. `DEEPASSIST_TRANSCRIPT_SYNC`는 기본 켬이고 `0`이 롤백이다. `Session`이 소유한다. SDK 스트림이 아니라 **파일을 읽는다**(D1).
되돌리면 안 되는 것은 다음과 같다. 이유는 모듈 머리말에 있다.

- 확인응답 대기표는 **브리지와 따로** 둔다(D5).
- 개행으로 끝난 줄만 보내고 줄을 **건너뛰지 않는다.** 문제 줄 앞의 정상 줄은 먼저 보낸다.
- 로그에 줄 본문을 남기지 않는다.
- 클라의 `disabled`는 **일시 정지**다. 다음 턴에 풀린다. 영구 정지로 다루면 나머지 대화를 복원할 수 없다.
- 복원이 거절할 줄(`transcript_restore.line_ok`)에서 동기화도 멈춘다(`line_invalid`).
- 조각과 한 줄 상한은 `config._fit_restore_frames`가 WS 수신 상한의 절반 아래로 맞춘다.
- 턴 도중 동기화는 **소유 턴**을 기억한다(`start_live(turn)`).
- **복원 상한에 다가가면 알린다**(`_note_restore_budget`, `DEEPASSIST_TRANSCRIPT_RESTORE_WARN_PERCENT` 기본 80, 2026-11-17 사용자 지시). 턴 종료 commit 뒤에만,
  대화마다 기준 도달 1회 · 상한 초과 1회. 크기는 commit의 `restorable`과 같은 값이다. 서버(노브 · SDK)와 클라가 모두 복원을 광고하는 연결에서만 —
  아니면 "복원 상한"이 뜻이 없다. 상한을 넘은 대화는 재연결 · 서버 재기동 뒤 새 대화로 시작된다.

고정: `tests/test_transcript_sync.py` · `tests/test_transcript_handler.py`. 설계: [`docs/design/client-owned-transcript.html`](../docs/design/client-owned-transcript.html).

### `transcript_restore.py` — 세션 기록 복원

Phase 2다. `DEEPASSIST_TRANSCRIPT_RESTORE`는 기본 켬이다. 클라가 올린 줄을 검증해 표준 위치에 다시 쓰고 기존 resume 경로를 탄다(D2). 블로킹 IO라
handler가 `to_thread`로 부른다. 되돌리면 안 되는 것은 다음과 같다.

- **경로는 서버가 계산한다**(`project_key_for_directory(AGENT_CWD)`, D7).
- 대상이 이미 있으면 **덮어쓰지 않는다**(`exists`).
- 복원 가능 판정은 **설치 버전**으로 한다(`_SDK_MIN_FOR_RESTORE` ≤ `requirements.txt` 고정 버전). 패키지 존재만 보면 옛 설치본이 광고한 뒤 import에서
  터져 수신 루프가 죽는다.
- **기동 정리(`sweep_orphans`)는 인스턴스 잠금(`acquire_instance_lock`)을 쥔 인스턴스만 한다.** 잠금은 노브·SDK와 무관하게 **모든 인스턴스가** 기동 때
  쥔다(`prepare_at_startup`, `app.state` 소유). 복원을 켠 인스턴스만 쥐면 끈 인스턴스의 기록을 지운다(2026-10-11).
- 잠금을 쥐면 정리 **앞에서** 이 `AGENT_CWD`의 남의 SDK CLI를 끝낸다(`reap_orphan_clis`). 죽은 서버의 CLI가 서브에이전트를 마저 돌며 정리 뒤 기록을
  되살려, 복원이 `exists`로 거절됐다(2026-10-23). 고정: `tests/test_orphan_cli_reap.py`.
- 잠금이 바쁘면 `config.INSTANCE_LOCK_WAIT`초 기다린다. SIGTERM을 받은 uvicorn은 포트부터 놓아 옛 인스턴스와 겹친다(2026-10-26). 그래서 준비는
  lifespan을 막지 않는 태스크(`main._prepare_instance`)이고, 접속은 `session_init` 전에 `app.state.startup_ready`를 기다린다. 포트를 닫아 두면 클라 자동
  재연결 3회가 먼저 멈춘다. 고정: `tests/test_instance_lock_wait.py`.
- commit의 `restorable`은 메인 기록의 동기화가 멈췄으면 거짓이다.
- 복원 뒤 첫 턴의 `INTERRUPTED_TURN_NOTE`에서 "상태를 먼저 확인하라"를 빼지 않는다. 위임 도구는 멱등하지 않다(ADR-0007).

고정: `tests/test_transcript_restore.py`.

### `spawn_gate.py` — CLI 생성은 한 번에 하나씩, 사이에 루프 한 바퀴

SDK가 CLI를 띄우는 `uv_spawn`(uvloop)은 **루프 스레드에서** 자식 exec까지 동기로 기다린다. 동시에 준비된 턴들이 한 루프 바퀴 안에서 연달아
생성하면 그 합만큼 모든 사용자의 루프가 멈췄다(54연결 1.4~2.2s, 2026-11-28 — `memory/trouble_shootings/ws-transport.md`). `SpawnGate`(`app.state` 소유)가
transport의 `connect`를 감싸 생성을 하나씩, 생성 뒤 한 틱 있다가 다음 차례로 넘긴다. 되돌리면 안 되는 것은 다음과 같다.

- **SDK를 부르는 모든 경로가 게이트를 지난다**: `run()`의 추가 지시 켬(`steer.build_tap_transport`) · 꺼짐(`spawn_gate.plain_transport`) · `_synthesize`.
  새 경로를 만들면 `spawn_gate.gated(…, session.spawn_gate)`로 감싼 transport를 넘긴다. SDK에 transport를 맡기면 감쌀 수 없다.
- **우리가 만드는 transport는 SDK가 만들 때와 같은 옵션 조정을 거친다**(`spawn_gate.transport_options` = SDK `_configure_can_use_tool`). 빠뜨리면 승인 콜백이 있는
  턴의 CLI에 `--permission-prompt-tool stdio`가 빠진다(2026-11-28 전 추가 지시 켬 경로가 그랬다). `materialize_resume_session`(옵션 `session_store`)은 transport를
  주면 SDK가 건너뛴다 — 우리는 `session_store`를 쓰지 않는다. 쓰게 되면 이 경로를 다시 본다.
- **생성 뒤 양보를 `connect()` 안의 `await`로 하지 않는다.** SDK는 `connect()`를 정리 블록 밖에서 부르므로 거기서 취소되면 띄운 CLI가 남는다. 잠금을 한 틱 뒤에 푼다(`call_later`).
- **SDK 버전 확인(`claude -v`)은 끈다**(`config._skip_sdk_version_probe` — 서버 프로세스 환경 `CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK=1`, `setdefault`). 켜면 출력을 최대 2초
  기다리는 그 확인까지 게이트 안에서 직렬화된다. SDK · CLI는 정확히 고정이라 중복이다(`sdk_cli.py`). 운영자가 빈 값으로 두면 다시 켜진다(그때는 이 게이트의 전제가 깨진다).
- 잠금은 `asyncio.Lock`이다("동기화 객체는 threading 계열"의 예외 — `connect()`는 언제나 서버 루프의 실행 태스크에서 불리고, 기다림이 루프를 막으면 안 된다).
- 관측: `/api/health`의 `spawn_gate`(`spawned` · `waiting` · `max_waiting` · `max_wait_seconds`) · 차례를 10초 넘게 기다리면 WARNING.

고정: `tests/test_spawn_gate.py`(막힘이 생성 1회 크기 · 게이트 없으면 합 — 파일 안 음성 대조 · 세 경로 배선 · 옵션 조정은 실물 SDK 하위 프로세스) · `tests/test_server_load.py`(핸들러가 게이트를 만들지 않는다).
실측: `tools/harness/multi_tab_concurrency.py --users 8 --tabs 6`(`--strace` → `loop_stall_probe.py --loop-iterations`).

### `sdk_cli.py` — SDK·CLI 버전은 고정이다

`requirements.txt`의 `claude-agent-sdk==`가 버전의 유일한 출처다. SDK가 함께 담은 CLI를 `_build_options`가 `cli_path`로 넘긴다. 없으면 SDK가 PATH의
자동 업데이트 `claude`로 넘어가고, 기동 ERROR와 `/api/health`의 `cli.bundled=false`로 드러난다. 실제로 돈 CLI는 턴마다 "CLI init — CLI <버전>" INFO에 남는다.

- 하한(`>=`)으로 풀지 않는다. `cli_path`를 빼지 않는다. CLI 2.1.304+의 MCP 도구 지연 로딩이 배포 없이 들어와 첫 턴이 도구 0으로 끝난 적이 있다(2026-10-26).
- **올리는 절차**(한 커밋): 고정 버전을 바꾼다 → `python tools/harness/tool_search_probe.py` · `server_builtins_probe.py` · `skills_phase0.py` ·
  `steer_phase0.py` · `subagent_parallel.py` · `context_overflow.py` → 운영 GLM에서 `tools/harness/first_turn_ab.js`로 첫 턴 비교 → 결과를 커밋 `검증`에 적는다. `steer_phase0.py`는 끝에서만
  출력하고 20분 안팎 걸린다(멈춘 것이 아니다).
- SDK↔CLI 짝은 설치된 SDK 패키지의 `_cli_version.py`에 있다(0.2.160=2.1.283 · 0.2.165=2.1.294 · 0.2.173=2.1.309 · 0.2.174=2.1.310).

고정: `tests/test_sdk_cli.py` · `tests/test_sdk_version_gate.py`.

### `skills.py` — 운영자 기본 스킬 카탈로그 SSOT

ADR-0014, [`docs/design/skills-ui.html`](../docs/design/skills-ui.html). 폴더 스캔, 점검 등급, `SkillCatalog`(`app.state` 소유, 불변 스냅샷 교체),
`build_catalog`, `python -m deepassist.skills check`를 맡는다. 되돌리면 안 되는 것은 다음과 같다.

- **`plugins`는 스킬을 고른 턴에만 싣는다**(`orchestrator._plugins_option`). `setting_sources=[]`는 그대로 둔다(B절 ⑤).
- 카탈로그는 **서버 스캔으로만** 만든다. CLI `init.skills`에는 내장 스킬이 섞인다.
- 스킬 id는 `<네임스페이스>:<디렉토리 이름>`이다. frontmatter `name`이 다르면 오류다.
- 검증은 `run()`의 **바깥 `try` 안**에서 한다(`_skill_rejection`). 밖이면 조회 예외가 종료 통지 없이 턴을 죽인다.
- 슬래시는 프롬프트 **0번 위치**여야 디스패치된다. 복원 뒤 첫 스킬 턴의 중단 안내는 `UserPromptSubmit` 훅으로 싣는다(`hooks.py`). system prompt로
  되돌리지 않는다. CLI는 이어가는 세션에서 첫 턴의 시스템 프롬프트를 다시 쓴다(2026-10-11).

**내 스킬**(사용자 PC 원본 → 연결 단위 세션 사본, `DEEPASSIST_SESSION_SKILLS_ROOT`, 빈 값이면 꺼짐)도 이 모듈이 SSOT다(`validate_user_skill`/`validate_sync` ·
`materialize` · `rotate` · `remove_session` · `sweep` · `user_root_problem` · `acquire_root_lock`). 연결 쪽은 `ws/skills_sync.UserSkills`다.

- frontmatter는 **allowlist**다(`USER_FM_KEYS`). `model`·`context`·`allowed-tools` 한 줄로 모델 전환, 서브에이전트, 도구 사전승인이 열리지 않게 한다.
  허용하지 않는 키는 지우고 저장하지 말고 거부한다.
- 규칙을 바꾸면 클라 사본(`src/skills/skill-rules.ts`)과 공용 말뭉치를 **같은 커밋에서** 고친다(`tests/test_skill_rules_pair.py`).
- 루트가 홈, `AGENT_CWD`, 기본 스킬 폴더, `~/.claude`, `/`와 같거나 그 조상이면 기동 때 끈다.
- sweep은 **루트 잠금**을 쥔 인스턴스만 한다. 잠금은 루트 자체에 건다.
- 내 스킬 턴은 그 버전을 **실행 태스크 수명 동안** 고정한다(`UserSkills.pin`). `begin_turn`이 비우는 값에 두지 않는다.

고정: `tests/test_skills_catalog.py` · `test_skill_turn.py` · `test_skills_handshake.py` · `test_skill_id_pair.py` · `test_user_skills.py` ·
`test_user_skill_turn.py` · `test_skills_sync_handler.py`.

### `hooks.py` — SDK 훅 SSOT

`ClaudeAgentOptions(hooks=...)`에 실을 훅을 `build_hooks` 하나가 조립한다. 승인 게이트의 `PreToolUse` keep-alive와 이번 턴의 추가 맥락
(`UserPromptSubmit` `additionalContext`)이 들어간다.

- 오케스트레이터에서 훅을 직접 만들지 않는다. `hooks`는 이벤트 이름이 키인 dict라 두 곳에서 만들면 덮는다(`tests/test_sdk_hooks.py`).
- **턴마다 달라야 하는 글을 `system_prompt.append`에 두지 않는다.** 이어가는 세션에서는 첫 턴의 것만 모델에 닿는다. `session_context_note`도 같은 제약을 받는다.
- 지금 싣는 글은 둘이다. 복원 뒤 첫 스킬 턴의 중단 안내와 되돌리기 피드백이다(`orchestrator._turn_prompt_context`). 일반 턴은 같은 글을
  `_augment_prompt`가 프롬프트 앞에 붙인다.
- `prompt_context_hook`은 **1회만 발화한다.** 실행 중 추가 지시가 큐에서 꺼내질 때 CLI가 UserPromptSubmit을 다시 울린다(P0-13, D16).

### `steer.py` — 실행 중 추가 지시

mid-turn steering이다. `DEEPASSIST_STEER`는 기본 켬이고 `0`이 롤백이다. 설계는 [`docs/design/mid-turn-steering.html`](../docs/design/mid-turn-steering.html)과
ADR-0015, 실측은 `tools/harness/steer_phase0.py`다. 전달은 **CLI 명령 큐**가 한다(중복 제어 금지). 서버가 하는 일은 셋이다.
① `SteerChannel.stream()`으로 SDK 입력을 턴 수명 동안 열어 둔다. ② CLI `command_lifecycle`을 `steer_status`로 중계한다. ③ 미종결 추가 지시가 있으면
`_end_gate` 뒤 **같은 동기 구간**에서 게이트 사유 `steer`를 세운다. 되돌리면 안 되는 것은 다음과 같다. 근거는 모듈 머리말 D10~D16에 있다.

- lifecycle 프레임은 SDK 파서가 버린다. `build_tap_transport`(`query(transport=)`)가 파서 앞에서 받고 **SDK로 넘기지 않는다**(`is_lifecycle_frame`).
  넘기면 SDK가 오류 결과 뒤의 종료를 `ResultError`로 묶지 못해 오류 턴마다 ERROR와 트레이스백이 남는다(2026-11-09).
- 채널은 **실행 태스크가 소유한다.** `Session.active_steer`는 참조이고 `begin_turn`은 건드리지 않는다.
- 중지·리셋은 handler가 `_cancel_once` 직후 **동기로** `close("stopped")`를 부른다(`tests/test_steer_handler.py`).
- `finish_turn`의 `steers`는 payload 리터럴 **앞**에서 try로 만든다.
- 턴 요약(`turn_summary.steer_note`)은 `summary()`보다 **먼저** 찍는다.
- 메시지에는 `origin: {kind: "human"}`과 `priority: "next"`가 필수다.
- 게이트 상한은 `STEER_IDLE_SECONDS`(180s)와 `STEER_QUEUE_TIMEOUT`(10s)이다. 서브에이전트 drain 예산을 쓰지 않는다.
- 노브가 꺼진 연결은 `run(session, prompt)` 호출 형태까지 종전과 같다.

고정: `tests/test_steer_channel.py` · `test_steer_handler.py` · `test_steer_gate.py`(종료 게이트 경우 A·B·C, D13) · `test_sdk_hooks.py` ·
`test_agent_complete_wire.py` · `test_sdk_version_gate.py`(SDK 하한 `_SDK_MIN_FOR_STEER`).
운영 SDK 0.2.165 · CLI 2.1.294에서 재실측했다(2026-10-12). 클라 2단계는 v1.2.0, 노브 기본 켬은 2026-10-23(`b949c41`)이다.

### `prompts.py` — 시스템 프롬프트 보강

`DEEPASSIST_IDENTITY` + `DEEPASSIST_TOOL_GUIDE`.

- 정체성은 **preset `claude_code` + append**로만 싣는다. preset을 교체하면 작업 지침이 통째로 사라진다.
- `system_prompt.append`에서 정체성 문구는 **맨 앞**에 둔다. 뒤쪽의 긴 도구 지침에 묻히지 않게 조립 순서를 바꾸지 않는다.
- **에이전트가 진행 여부를 묻게 하지 않는다.** 확인은 지시가 모순되거나 되돌릴 수 없는 변경일 때뿐이다(2026-10-11 사용자 지시, `tests/test_tool_range_args.py`).
- **턴을 도중에 끝내라는 지시를 넣지 않는다**(`test_guide_never_permits_ending_the_turn_midway`).

### 외부 MCP 서버 등록 (`DEEPASSIST_MCP_SERVERS`)

`.env`의 JSON dict(stdio `{"name": {"command", "args"}}` / http `{"name": {"type": "http", "url"}}`)를 `config`가 파싱하고 `_build_options()`가 in-process
MCP와 함께 `mcp_servers`에 병합한다.

- 등록 서버의 도구는 `allowed_tools`에 **`mcp__<서버명>__*` glob으로 자동 사전승인**된다. `__*`가 빠지면 프리픽스만 남아 SDK가 무시한다.
- 등록 자체가 opt-in이라 안전하다. JSON이 잘못돼도 서버는 떠야 하므로 `config`가 빈 dict로 폴백한다.

### ⚠ 첨부 경로는 클라이언트 소유 — 서버에서 열지 않는다

`attached_paths`, `attached_snippets`, 활성 파일의 내용은 **클라 워크스페이스에만** 있다. `_augment_prompt()`는 경로를 **불투명 라벨로 제시만** 한다.
모델이 첨부를 읽는 유일한 경로는 위임 도구다. "서버가 Linux라 Windows 경로를 못 읽는다"는 거부는 틀렸고(§9.1 프롬프트가 각인한다), 프롬프트를 손볼 때
이 각인을 약화시키지 않는다.

### ⚠ 모듈 수준 가변 상태 금지 (다중 클라이언트)

모든 가변 상태는 **`Session`/`AsyncBridge`가 소유한다.** `deepassist/` 어디에도 모듈 수준 가변 상태(전역 dict, 캐시, 카운터)를 만들지 않는다. 만들면
세션 간에 새고, 단일 클라 테스트는 전부 통과한다. 재사용 코드의 전역 상태(`rag/`)는 **호출측에서 직렬화한다**([`tools/CLAUDE.md`](tools/CLAUDE.md)).

`serverload.ServerLoad`(동시 접속·동시 턴 게이지)는 모든 세션의 합이라 세션이 소유할 수 없다. 모듈에도 두지 않는다. `main.py`의 `app.state`가 소유하고
`WSHandler`가 **생성자로 받는다**(`tests/test_server_load.py`). 게이지를 **줄이는 자리**도 계약이다. 접속은 `handle()`의 `finally`, 턴은 `run_task`의
done 콜백에서 줄인다. 예외·끊김·중지로 끝나는 경로가 더 흔하기 때문이다.

### ⚠ 턴 종료 통지는 `finish_turn()` 하나로 (불변식)

**`agent_complete`는 어떤 종료 경로에서든 정확히 1회 나간다**(정상·중지·오류·연결종료). UI가 실행 중 상태를 되돌리는 프레임은 이것뿐이다.

- 종료 통지를 복제하지 않는다. **멱등 `Orchestrator.finish_turn()`**(`session.turn_done` 가드)만 부른다.
- 중지·리셋 시 `ws/handler.py`가 SDK 정리를 기다리지 않고 **먼저** 부른다([`ws/CLAUDE.md`](ws/CLAUDE.md) "사용자의 중단 조작").
- `finish_turn`은 `agent_complete` **앞에서** `session.text.finish()`로 잔여 델타를 비운다. 뒤에 온 텍스트는 클라가 버리므로, 순서를 바꾸면 병합 창이
  텍스트를 삼킨 것처럼 보인다.

### ⚠ 불변식: 오류는 **사용자에게 도달**해야 한다 (종료 통지만으로는 부족)

턴이 오류로 끝나면 사용자는 ① 끝났다는 것과 ② 왜 끝났는지를 모두 알아야 한다. `finish_turn()`은 ①만 책임진다. ②가 빠지면 "쓰다 말고 조용히 멈춤"이
되고, 다시 입력하면 `busy`라 세션이 죽은 것처럼 보인다(2026-09-03).

- **오류 원문을 지우지 않는다.** `detail = f"{type(e).__name__}: {e}"`는 미분류일 때 유일한 단서다. 안내 문구는 덧붙인다.
- **확정할 수 있는 원인만 사람 말로 바꾼다**(`_ERROR_HINTS`). substring 매칭이라 **순서가 우선순위**다. `tests/test_context_overflow.py`와
  `tests/test_stream_broken.py`가 서로를 삼키지 않는지 고정한다.
- **HTTP 상태 코드는 맨 substring으로 넣지 않는다 — `_status(코드)`로 넣는다**(홀로 선 숫자만). 원문의 포트·토큰 수·id에 걸린다: 맨 "429"가 게이트웨이
  주소 `127.0.0.1:42915`에 걸려 HTTP 500을 "요청 제한(429)"으로 안내했다(2026-11-10, `tests/test_error_status_codes.py`).
- **표면은 채팅이다.** 토스트는 놓치면 끝이다. 클라 계약은 [`deepassist-vscode/CLAUDE.md`](../deepassist-vscode/CLAUDE.md) "오류는 대화에 남긴다"에 있다.
- **이미지가 든 대화에서 비전을 못 보는 모델로 바꾼 턴의 거절은 다음 수를 알린다**(`_image_model_error` → `llm_image_unsupported`, 2026-11-17 사용자 지시).
  CLI가 기록의 이미지를 매 요청 다시 실어 그 모델로는 매 턴 실패한다 — 안내는 "이미지를 볼 수 있는 모델로 바꾸거나 새로고침으로 세션을 초기화"다.
  판정은 업스트림 문구가 아니라 서버가 아는 사실 넷(표의 다른 원인 아님 · `Session.conversation_images` > 0 · 이 턴 모델이 `VISION_MODELS` 밖 · 400이거나
  이미지 관련 단어)이다 — 운영 vLLM·LiteLLM 문구는 아직 재지 않았다(설계 D12). 원문은 안내 뒤에 남는다. 고정 `tests/test_image_result.py` · 실측
  `tools/harness/image_e2e.py` S1 · `vscode_image_e2e.py` H.
- **CLI가 재시도하는 동안에도 알린다.** `system/api_retry`는 `_relay_api_retry`가 오류 상태별로 턴당 1회 `status_update`와 WARNING으로 낸다
  (`tests/test_api_retry_relay.py`). 재시도 횟수와 간격은 CLI 몫이라 바꾸지 않는다.
- **한도에 다가가는 것과 압축도 알린다**(ADR-0009, `docs/design/context-window.html`). 압축과 재시도는 CLI가 한다 — 서버는 관측하고 표시만 한다.
  - `system/compact_boundary` → `_relay_compaction`이 `status_update` 한 줄(토큰 수)을 남긴다. `system/status`의 `compacting`은 일시 표시다.
  - 메인 대화의 요청 하나가 창의 `CONTEXT_WARN_PERCENT`%(기본 85) 이상을 쓰면 `_note_context_usage`가 턴당 1회 알린다. **요청 단위 usage만**
    읽는다(스트림 이벤트 · `AssistantMessage.usage`). `ResultMessage.usage`는 누적일 수 있어 쓰지 않는다.
  - 창을 모르는 턴(노브가 빈 프로바이더)과 서브에이전트의 usage에는 알리지 않는다. 비율이 거짓이 된다.
  - 기준은 CLI의 압축 지점(창 − 약 33k, 262,144에서 약 87%)보다 낮게 둔다. 높이면 꾸준히 자라는 대화에서 압축이 먼저 나와 안내가 뜻을 잃는다.
  - 고정: `tests/test_context_window.py`. 실측: `tools/harness/context_overflow.py`(CLI 직결) · `tools/harness/context_gateway.py`(실제 LiteLLM 경유).
- **원인을 사후에 가릴 수단을 함께 남긴다.** 오류 경로에서 `_log_cli_stderr_tail()`을 부른다. 도구 결과 크기는 `tools.note_tool_output_size()`가 상시
  관측한다. 판정: [`docs/observability/sdk-stream-broken.html`](../docs/observability/sdk-stream-broken.html).
- **오류 `ResultMessage`의 통지 조건은 `is_error or (subtype is not None and subtype != "success")`다.** `error_during_execution`을 정상 종료로 다루면
  오류 표시 없는 빈 답변이 나간다. `subtype is None`을 제외하는 이유: SDK가 필드명을 바꾸면(§11) 정상 턴 전부에 오류 프레임이 가므로, 그 회귀는
  "subtype 예상 밖" WARNING에 맡긴다.

### ⚠ SDK stdout 프레임에는 상한이 있다 — 큰 결과를 무심코 왕복시키지 말 것

도구 결과, 모델 응답, 서브에이전트 결과는 모두 **CLI stdout NDJSON 한 프레임**으로 돌아온다. SDK의 누적 상한(`config.SDK_MAX_BUFFER_BYTES`, 기본 8MB.
SDK 자체 기본은 1MB이고 그 아래로는 내리지 않는다)을 넘기면 **리더 태스크가 죽고 재동기화 없이 그 턴이 끝난다.**

- 큰 텍스트를 SDK로 되돌리는 기능(스풀 본문, 대용량 도구 결과, 산출물 종합)은 이 한계를 먼저 계산한다.
- 상한을 올리는 것은 **완화**다. 원인은 둘(큰 프레임 / 파서 누적 desync)이고 로그로만 갈린다.
- 노브 셋은 `.env(.sample)` → `config.py`(SSOT)를 따른다. `DEEPASSIST_SDK_MAX_BUFFER_BYTES`(`_build_options`의 `max_buffer_size`),
  `DEEPASSIST_TOOL_OUTPUT_WARN_CHARS`(`tools/__init__.py`의 `note_tool_output_size`, 모든 도구 결과가 지나는 한 곳), `DEEPASSIST_CLI_STDERR_TAIL_LINES`(`ws/session.py`).

고정: `tests/test_stream_broken.py`.

### ⚠ 와이어 페이로드에 SDK 값을 **그대로** 싣지 않는다

`_translate`가 꺼낸 값은 형태가 보장되지 않는다(§11). `getattr(msg, "x", None) or {}`는 부재만 막고 타입은 막지 않아, 객체가 `ws.send_json`에서 터진다.

- **클라로 나가는 값은 열거해서 만든다**(`finish_turn`의 `wire_metrics`). SDK `usage`를 싣지 않는다.
- **소스에서 빼지 말고 전송 경계에서 걸러낸다.** `log_turn_summary`가 같은 dict의 `usage`로 토큰 계측을 찍는다. 로그가 먼저이고 전송이 나중이다.
- **종료 통지 전송은 실패에 견뎌야 한다.** 여기서 새면 `turn_done` 멱등 가드, try 밖에 있는 `run()`의 마지막 호출, handler의 `contextlib.suppress`가
  겹쳐 완전 무음이 된다.

경위와 검증: `memory/trouble_shootings/orchestration.md` · `tests/test_agent_complete_wire.py`.

## B. core/infra (계약층 ⚑ — 바꾸면 전 도메인 파급, 원칙 읽기만)

core/infra를 바꿔야 하면 단독으로 고치지 않는다. 루트 확산 표의 해당 행을 전개한다.

- **`config.py`** — 모든 환경변수의 SSOT다. **`CLAUDE_CONFIG_DIR`는 env 노브가 아니다.** `.env`, `main.py`, `options.env` 어디에도 넣지 않는다. 주면 CLI
  설정 파일이 옮겨가 기존 설정과 단절된다. `_pin_claude_config_dir()`가 import 시점에 상속값을 제거하고 같은 절대경로를 **회수에만** 쓴다
  (`memory/trouble_shootings/core-infra.md`).
- **`protocol.py`** — 와이어 계약(`MessageType`)이다. 확장 `ws-client.ts`와 **필드명이 완전히 일치해야 한다.**
- **`llm/`** — LLM 프로바이더 추상화다(ADR-0003). `registry.py`가 SSOT이고 `base.py`의 `resolve()`를 연결 테스트와 실행이 공유한다. 규칙은 아래
  "모델·엔드포인트·키가 정해지는 경로"에 있다.
- **`__init__.py`** — `__version__` 하나만 있는 파일이다. `/api/health`의 `version`으로 나가며, 붙어 있는 서버 릴리스를 알려주는 유일한 표면이다.
  **클라 `package.json`의 version과 항상 같은 번호여야 한다.** 서버 값이 뒤처져도 증상이 없어 리뷰로 잡히지 않는다(2026-09-03).
  `tests/test_version_alignment.py`가 고정한다.
- **`main.py`** — FastAPI 앱, `/ws`, health다.
  - health는 설정값에 더해 **실측 부하**(`load`, `serverload.py`)를 돌려준다. 관측일 뿐 상한이 아니다.
  - `uvicorn.run`에 **`ws_ping_interval`·`ws_ping_timeout`을 명시한다.** 기본값에 의존하지 않는다([`ws/CLAUDE.md`](ws/CLAUDE.md) "keepalive는 3계층").
  - `lifespan`은 `_loop_lag_monitor`를 띄우고 `finally`에서 회수한다.
  - `logging.basicConfig`의 폴백 레벨은 `config.LOG_LEVEL` 기본값(WARNING)과 같게 둔다. 접속 한 줄은 `deepassist.ws.access` 로거만 INFO로 낸다.
    전체를 INFO로 올리면 진짜 경고가 묻힌다. 접속 로그를 줄이려면 레벨이 아니라 클라 헤더 쪽(`GTAS_DIRECTORY_URL` 비움)을 본다.

### 모델·엔드포인트·키가 정해지는 경로 (llm 4종 노브)

루트 확산 표의 llm 항목은 모두 이 절로 모인다. 항목마다 규칙이 다르다(ADR-0005). **모델과 키는 클라 입력이 `.env`보다 우선하고, 엔드포인트는 언제나
`.env`를 따른다.**

**① 프로바이더 목록**(`DEEPASSIST_DEFAULT_PROVIDER`·`OPENAI_*`·`VLLM_BASE_URL`) — `.env` → `config.py` → **`llm/registry.py`(SSOT)** →
`config.llm_providers()` → `ws/handler.py`(session_init `providers`) → 클라 설정 패널.

- 프로바이더 추가는 클래스 1개와 registry 1줄이다. UI는 `capabilities`로 그려져 vsix 재배포가 필요 없다. HTTP는 `Fetcher` 주입 seam을 쓴다
  (`tests/test_llm_registry.py`).
- **`OPENAI_API_KEY`는 설정 패널 초기값으로 webview에 내려간다.** 다중 사용자 서버에서는 `.env`를 비운다.

**② 값 해석** — **`llm/base.py`의 `resolve()` 한 곳**에서 한다. 클라가 보낸 `base_url`·`vllm_url`·`openai_base_url`은 **무시하는 것이 의도다.**
구버전 vsix가 아직 보내며, stale 주소가 `.env`를 이기던 사고를 없앤 것이다.

**③ 모델 선택지 목록**(`OPENAI_MODELS`·`VLLM_MODELS`) — `.env` → `config.py` → **`llm/providers.py`의 `env_models()`(SSOT)** → `ui_meta()`의
`models`·`default_model` → session_init → 클라.

- **목록이 비었는가 하나로 드롭다운과 텍스트 입력이 갈린다.** capability 플래그를 새로 만들지 않는다(ADR-0006).
- `default_model`은 **언제나 목록 안**에 있어야 한다.
- 값 전체를 홑따옴표로 감싼다. `start.sh`가 `source`하므로 따옴표 없는 공백은 변수를 비운다.
- 테스트는 두 변수를 비우고 돈다. `.env`를 source한 셸에서는 첫 항목이 `default_model`이 되어 폴백 경로를 타지 않는다
  (`tests/test_agent_env.py`·`tests/test_llm_registry.py`).
- 구 메시지 `fetch_vllm_models`는 `fetch_models`와 같은 분기다(`ws/handler.py`). 구버전 vsix 호환이므로 상수와 분기를 지우지 않는다.

**④ 이름 네임스페이스** — **LiteLLM `model_name` 하나**다(ADR-0004). 설정 패널 목록도 실행 모델(`ANTHROPIC_MODEL`)도 이 이름이고,
`llm/litellm_gateway.py`가 `/v1/models`로 조회한다. `litellm_params.model` == vLLM `--served-model-name` 일치는 **리포 밖 `config.yaml` 소관**이다.
`.env`의 `DEEPASSIST_MODEL`은 최종 폴백이고, 실행 모델 폴백은 `orchestrator._resolve_target`이 맡는다.

**⑤ 자격증명 조립**(`ANTHROPIC_BASE_URL`·`DEEPASSIST_LITELLM_KEY`·`DEEPASSIST_AUTH_MODE`) — **`llm/env.py`의 `build_agent_env()`가 SDK 서브프로세스 env
조립의 유일한 출처다.** SDK 비의존 순수 함수로 떼어 "어떤 자격증명이 어느 백엔드로 나가는가"를 테스트한다.

- 인증 모드(`legacy`/`byok`)와 **vLLM에 사용자 벤더 키를 싣지 않는 누출 방지**가 여기 있다. 그 자리에는 게이트웨이 키를 넣는다. 비우면 CLI가
  "Not logged in"을 내고, `pop`한 키는 부모 `os.environ`으로 되살아난다(2026-10-11). `tests/test_agent_env.py`를 약화시키지 않는다.
- `DEEPASSIST_LITELLM_KEY`는 **문서 RAG의 임베딩·리랭커 폴백 키**이기도 하다(`tools/knowledge.py` `_rag_api_key`, ADR-0016). 패널 키가 있으면 그 키를,
  없으면 이 값을 쓴다. 비면 `dummy`가 나가 임베딩 401로 보인다.
- `byok`(기본)는 **리포 밖 LiteLLM `config.yaml`을 전제한다**(샘플 `litellm.config.sample.yaml`). 깨지면 "연결 테스트는 통과하는데 에이전트만 인증 실패"가
  된다. 테스트는 프로바이더를 직접 부르고 실행만 LiteLLM을 지나, 두 경로가 겹치지 않는다(`memory/trouble_shootings/core-infra.md`).
- `build_agent_env`는 다음을 언제나 싣는다.
  - `CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS=1` — 종료 게이트가 읽는 CLI 상태 신호다(A절 `orchestrator.py`).
  - 모델 별칭 4개(`ANTHROPIC_DEFAULT_{FABLE,OPUS,SONNET,HAIKU}_MODEL`) = 이 턴의 모델, `CLAUDE_CODE_SUBAGENT_MODEL=inherit` — 비우면 `Agent(model="haiku")`
    같은 별칭을 CLI가 내장 id(`claude-haiku-5-5`)로 풀어 게이트웨이가 400을 내고 서브에이전트가 전부 즉시 실패한다(2026-11-10).
  - `CLAUDE_CODE_MODEL_CAPABILITIES=-mid_conv_system` — 빼면 CLI가 메인 턴 도중 끝난 서브에이전트의 완료 알림(과 첫 턴의 환경 안내)을 대화 중간
    `role: system` 메시지로 싣는다. 그 메시지가 모델에 보이지 않는 백엔드에서는 턴이 "기다리는 중" 예고문으로 끝난다(2026-11-10). CLI를 올리면
    `tools/harness/subagent_parallel.py --only custom --spec "[[MAIN waves=1,4,7,8 sleep=0.5 mhold=3 hold=1 extra=1 sysblind=1]]"`을 돌린다.
  - `ENABLE_TOOL_SEARCH=false` — 빼면 CLI 2.1.304+가 MCP 도구(우리 워크스페이스 도구 전부)를 지연 로딩해 대화 첫 턴이 도구 0으로 끝난다
    (2026-10-26). CLI를 올리면 `tools/harness/tool_search_probe.py`를 돌린다.
  - `CLAUDE_CODE_DISABLE_CRON=1` — 빼면 CLI의 예약 기능이 켜진다. `CronCreate`(`durable: true`)는 작업 폴더의 `.claude/scheduled_tasks.json`에 예약을
    적고, 작업 폴더(`AGENT_CWD`)는 모든 접속이 함께 쓰므로 한 대화의 모델이 만든 예약이 그 뒤에 접속한 다른 사용자의 대화에 사용자 메시지로 들어간다
    (2026-11-15). 예약 도구를 `disallowed_tools`로 빼는 것(`tools/registry.SERVER_SIDE_BUILTINS`)만으로는 남아 있는 예약 파일이 계속 터진다.
    CLI를 올리면 `tools/harness/server_builtins_probe.py`를 돌린다.
- `build_agent_env`가 **조건부로** 싣는 것이 하나 있다. `CLAUDE_CODE_MAX_CONTEXT_TOKENS` — 이 턴의 프로바이더에 창 노브
  (`VLLM_MAX_CONTEXT_TOKENS` · `OPENAI_MAX_CONTEXT_TOKENS`, 실제 서빙 길이)가 있을 때만 그 값으로 싣는다(ADR-0009). CLI는 모르는 모델명의 창을
  200,000으로 가정하고 그보다 약 33k 앞에서 압축한다. 서빙 길이가 더 짧으면 압축 전에 400이 나고, 그 대화는 이후 매 턴 실패한다.
  - 값을 다른 프로바이더의 턴에 싣지 않는다. CLI env는 그 프로세스의 모든 요청에 걸린다.
  - 프로세스 환경의 같은 이름은 `config._drop_inherited_context_window`가 import 시점에 지운다. `build_agent_env`에서 `pop`해도 SDK가
    `os.environ`을 다시 합쳐 되살아난다.
  - `CLAUDE_CODE_AUTO_COMPACT_WINDOW`로 바꾸지 않는다(창을 내리기만 한다). 형식이 틀린 노브를 보정하지 않는다(ERROR + 주입 안 함).
  - CLI를 올리면 `tools/harness/context_overflow.py`를 돌린다(env 이름 · 압축 임계 · 초과 판정 문구 · `compact_boundary` 형태는 CLI 내부 계약).
    LiteLLM을 올리거나 모델 접두사를 바꾸면 `tools/harness/context_gateway.py --litellm <실행 파일>`을 돌린다(usage 전달 · 초과 문구 변환 콜백).
- `run()`의 "query 시작" INFO 한 줄(`redact_env(options.env)`, 인증 모드)은 **에이전트가 실제로 어디로 나갔는가의 유일한 관측 지점**이다. env 주입
  어긋남은 테스트로 잡히지 않는다. 지우거나 DEBUG로 내리지 않는다. 자격증명은 `redact_env`로 마스킹하고 원문을 로깅하지 않는다.
- `setting_sources=[]`를 지우지 않는다. SDK(0.1.70+)는 `skills`가 지정되면 자동으로 `["user","project"]`를 넣는다. 그러면 CLI가
  `~/.claude/settings.json`을 읽고, 그 `env` 블록이 우리 env를 덮어 에이전트가 남의 엔드포인트로 나간다(2026-08-01). 대가로 `~/.claude/skills`와
  프로젝트 스킬은 탐색되지 않는다. 스킬은 `plugins`로 싣는다(ADR-0014).

## 자주 하는 작업

- 조기 종료·미종료 등 턴 종료 동작 → `orchestrator.run()` 루프와 `_end_gate`. 완료 통지 1회를 유지한다.
- 모델 지시 튜닝 → `prompts.py`. 도구 지침은 tools 도메인과 한 세트다.
- 옵션 kwarg와 SDK 메시지 필드는 외부 계약 가정이다(§11). 방어적 접근 패턴을 유지한다. 마커는 함수 밖(모듈 머리말·docstring)과
  `docs/design/architecture.md` §11.2에 둔다.

## 미완 골격 (§11) — 켜기 전에 확인할 것

- **토큰 단위 스트리밍** — 배선을 마쳤고 **기본 on**이다(`DEEPASSIST_STREAM_PARTIAL=1`, 2026-08-15). `_translate()`의 `StreamEvent` 분기가 받고,
  `textstream.AgentTextEmitter`가 중복 억제, 채널 분리, 델타 병합을 거쳐 발송한다.
  - 다중 클라 부하는 `tools/harness/server_stability.py`(실제 SDK·CLI, 가짜 LLM, 같은 호스트)로 1차 측정했다(2026-11-04). 10클라 동시 스트리밍에서
    앱 ping p95 16ms, 최대 40ms다.
  - 실제 vLLM 지연, 원격 망을 낀 운영 부하는 운영에서 검증됐다(운영자 확인, 2026-11-17 기록). 그래도 여러 명이 붙었을 때만 나타나는 도구 타임아웃,
    heartbeat 지연, 중지 반응 지연은 이것부터 의심한다. 완화는 `STREAM_COALESCE_SEC` 상향, 그다음 `STREAM_PARTIAL=0`이다. 실측 기준은 `docs/design/progress-streaming.html` §10에 있다.
  - `agent_text` 계약은 둘이다. ① `block_id` 하나에는 채널 하나만 싣는다. 채널이 바뀌면 새 `block_id`를 쓴다. 한 id에 섞으면 클라 병합이 서로
    덮어쓴다. ② `channel`은 answer일 때도 항상 싣는다.
- **승인 게이트** — `canUseTool` → `approval_request`. **기본은 꺼짐**이다. `config.APPROVAL_TOOLS`(`DEEPASSIST_APPROVAL_TOOLS`)가 비면 경로 전체를
  건너뛴다. 켜면 "묻지 않고 진행"하는 기본 흐름이 바뀐다.
  - 콜백이 불리려면 **네 조건이 함께** 필요하다. ① 스트리밍 입력(`_as_user_stream` · 추가 지시 켬이면 `SteerChannel.stream`) ② `PreToolUse` keep-alive 훅(`hooks.py`) ③ 대상 도구를
    `allowed_tools`에서 제외 ④ CLI에 `--permission-prompt-tool stdio` — SDK는 transport를 **스스로 만들 때만** 이 조정(`_configure_can_use_tool`)을 한다. 우리가 만드는 transport는
    `spawn_gate.transport_options`를 거친다. ⚠ 빠지면 승인 요청이 클라에 가지 않고 CLI가 곧바로 거부한다("…haven't granted it yet") — 2026-10-23(추가 지시 기본 켬)부터
    2026-11-28(`10de232`)까지 그랬다(`memory/trouble_shootings/orchestration.md`).
  - 요청 payload는 webview 카드의 계약이다(`orchestrator.approval_request_payload`: `id`=`request_id` · `title` · `summary` · `timeout_seconds` ·
    `on_timeout: "reject"` · 위임 도구면 `access` — 카드가 "읽을 파일" · "거부"처럼 도구의 성격에 맞는 문구를 고른다, 2026-11-28). `id`만 실으면 카드가 그려지지 않는다.
  - 무응답은 거부이고 `approval_resolved`로 카드를 닫는다. 실 CLI 2.1.294 · SDK 0.2.165로 확인했다(2026-10-11, `tests/test_approval_gate.py`,
    클라 `test/chat-approval-gate.test.js`). 실 CLI 2.1.310 · SDK 0.2.174 재실측(2026-11-28): `tools/harness/approval_e2e.py`(추가 지시 켬 · 꺼짐 × read · write · bash · edit · web_search · web_fetch의 승인 · 거절 + read 무응답 + 비대상 grep, 174/174) ·
    실제 VSCode 카드 `vscode_multi_tab_e2e.py --only V17`(같은 여섯 도구 승인 · 거절 — write · bash · edit는 워크스페이스에 남은 흔적으로, 웹 도구는 도구 카드로 실행 여부를 잰다, 59/59). SDK·CLI를 올리거나 transport 조립을 바꾸면 둘 다 다시 돌린다.

## 검증

```bash
python -m py_compile deepassist/*.py deepassist/ws/*.py deepassist/tools/*.py
python -m deepassist.main   # 리포 루트에서 (rag 절대 import 해석 위해)
```
