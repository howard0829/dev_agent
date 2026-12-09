# 모듈: orchestration + core/infra (`deepassist/`)

> **지켜야 할 규칙만** 적는다. 근거·설계 결정 번호(D·K·P)는 모듈 머리말·docstring, 사고 경위는
> [`memory/trouble_shootings/`](../memory/trouble_shootings/README.md)(`orchestration.md` · `core-infra.md`), 파급은 루트 [`CLAUDE.md`](../CLAUDE.md) 확산 표,
> 지도는 [`docs/module-map.md`](../docs/module-map.md). 하위 `ws/` · `tools/` · `llm/`은 각자 `CLAUDE.md`를 둔다.
> **모듈을 고치기 전에 그 모듈의 머리말을 읽는다** — 아래 한 줄 규칙의 이유가 거기 있다.

## A. orchestration (도메인 — 여기서 작업)

대원칙은 루트 "중복 제어 금지"다. 이 도메인은 ① `query()` 옵션 조립 ② 클라 흐름 제어(위임 왕복 · 턴 종료 · 서브에이전트 관측 · `_translate`)만
하고, SDK 동작은 옵션으로만 바꾼다. 옵션만으로 되지 않아 SDK 안쪽에 닿는 곳은 셋이고 근거는 각 절에 있다: `steer.build_tap_transport`(lifecycle 프레임
관측 — 전달은 CLI 큐) · `_sdk_query`(공개 `query()`가 CLI 종료를 기다리지 않는 것의 우회) · `_synthesize`(서버가 회수한 서브에이전트 산출물로 종합 쿼리 1회).
더할 때는 우회임과 근거를 그 절에 적는다.

### `orchestrator.py`

`_build_options()`가 옵션을 조립하고 `run()`이 SDK 메시지를 `_translate()`로 옮긴다. `agents=`는 정의하지 않는다(내장 `Agent`/`Task` 사전승인만).
SDK 메시지는 `type(msg).__name__` + `getattr`로 읽는다.

**턴 종료**

- **턴은 SDK가 스트림을 닫을 때 끝난다. CLI를 끝내는 것은 SDK다.** `_end_gate`는 입력을 닫을 시점만 정한다 — 게이트가 풀려도 `break`·`aclose()`하지
  않는다(`_SETTLE_STREAM_SECONDS` 머리말).
- **메인 턴의 CLI를 끊는 경로는 넷뿐**: 중지·끊김 / `drain_budget` / `settle_timeout`(`_SETTLE_STREAM_SECONDS`) / `steer_timeout`(`STEER_IDLE_SECONDS`).
  `_synthesize`의 종합 쿼리는 별개다 — 첫 결과에서 닫고 `_SYNTHESIS_BUDGET_SECONDS`로 끊는다.
- **예산은 무활동으로만 잰다.** 벽시계 상한을 다시 넣지 않는다(일하는 서브에이전트를 일괄 버린다).
- **예산으로 끊은 턴은 알린다**(`_truncation_notice` → `MT.ERROR{code: turn_truncated}`). 순서: 회수 뒤 · 종합 전 · `agent_complete` 앞.
  통지는 남은 서브에이전트를 미완으로 닫기 **전에** 보낸다(문구가 `active_agents` 수를 센다) — 미완 마감은 통지 뒤 · 종합 전이다. `drain_budget`은 언제나, 나머지 둘은 남은 서브에이전트·위임이 있을 때만.
- **입력을 닫을 시점은 CLI 실행 상태로**: `pending` → `agents` 장부 → `session.cli_state`(`session_state_changed`). 백그라운드 일이 있었고 값이
  정확히 `running`이면 연다. 그 밖이면 닫되 `answer_open`이면 기다린다. `followup`(시각 추정)은 상태를 보고하지 않는 CLI의 폴백이다.
- **완료 알림은 모델이 읽는 형태(`<system-reminder>`)로 가야 한다**(`llm/env.py` `MODEL_CAPABILITIES`) — 메인 턴 도중 전달되면 후속 턴이 없다.
  알림 뒤 답변이 예고문 길이면 WARNING.
- **빈 `ResultMessage(num_turns=0)`(`bookkeeping`)는 답변이 아니다.** "알림을 반영했다"는 `subagent.notifications_integrated`로만 판정한다.
- 자연 종료의 `ResultError` · 종료 코드 1 `ProcessError`는 `_is_reported_result_error`가 부산물로 분류한다(오류 카드 중복 방지).
- `AGENT_COMPLETE`는 루프 종료 후 1회.
- 고정 `tests/test_cli_session_state.py` · `test_subagent_notifications.py` · `test_drain_budget.py` · 실측 `tools/harness/subagent_parallel.py`(`--fault all`).

**서브에이전트**

- **스폰과 회수는 다른 동작이다.** 스폰 도구만 승인하면 모델이 결과를 읽지 못해 예고만 하고 끝난다. `subagent.py`의 `_SUBAGENT_TOOL_NAMES` ·
  `_SUBAGENT_HARVEST_TOOLS` · `prompts.py` 회수 지시는 한 세트 — 건드리기 전에 [`docs/concepts/subagent-spawn-vs-harvest.html`](../docs/concepts/subagent-spawn-vs-harvest.html).
- **SDK 하한이 전제다**: `subagent._SDK_MIN_FOR_BG_NOTIFICATIONS` · `_SDK_RECOMMENDED` ↔ `requirements.txt`(`tests/test_sdk_version_gate.py`).
- **스폰 ack 판정은 `subagent.is_background_ack` 한 곳.** 시간 임계만 보지 않는다.

**SDK 호출**

- **`_sdk_query`로만 부른다**(`run()` · `_synthesize`). 공개 `query()`는 닫혀도 CLI 종료를 기다리지 않아 `Session.release()` 뒤에 기록이 되살아난다
  (`tests/test_sdk_query_close.py` — 특성 테스트가 실패하면 SDK가 고친 것이다). 모든 호출은 `spawn_gate`를 지난다(아래).

### `subagent.py` · `turn_summary.py` · `transcript.py` · `env_notes.py`

- `subagent.py`의 라이프사이클 함수는 **관측과 표시만** 한다. 식별자의 **밑줄 접두사를 유지한다**(`CLAUDE.md` · 개념·관측 문서 · 트러블슈팅이 키로 참조).
- 폴백이 알아낸 서브에이전트 sid는 **회수 대상(`sdk_session_ids`)에도 등록한다.**
- 폴백 ③(`subagents/agent-<id>.jsonl`)은 **이번 턴에 끝난 태스크 id**(`Session.turn_task_ids` − 아직 장부에 남은 것)로만 고르고, 모든 폴백은
  **이번 턴에 쓰인 레코드**(`timestamp` ≥ 턴 시작)만 읽는다. 수정 시각으로 되돌리지 않는다(`tests/test_harvest_turn_scope.py`).
- 파일 파싱은 스레드에서, 세션 상태 변경은 이벤트 루프에서만.
- `env_notes.interpreter_note`는 클라 실측의 `{}`(못 잡음)와 `null`(실측 수단 없음)을 갈라 읽는다 — 합치지 않는다(클라 `util/workspace-metadata.ts`와 한 쌍).

### `transcript_sync.py` — 세션 기록을 클라 PC로 복제

`DEEPASSIST_TRANSCRIPT_SYNC`(기본 켬, `0`이 롤백) · `Session` 소유 · 설계 [`docs/design/client-owned-transcript.html`](../docs/design/client-owned-transcript.html) · 배선 [`ws/CLAUDE.md`](ws/CLAUDE.md).

- SDK 스트림이 아니라 **파일을 읽는다**(D1). 확인응답 대기표는 **브리지와 따로**(D5).
- 개행으로 끝난 줄만 보내고 줄을 **건너뛰지 않는다**(문제 줄 앞의 정상 줄은 먼저). 로그에 줄 본문을 남기지 않는다.
- 클라의 `disabled`는 **일시 정지**다(다음 턴에 풀린다).
- 복원이 거절할 줄(`transcript_restore.line_ok`)에서 동기화도 멈춘다(`line_invalid`).
- 조각·한 줄 상한은 `config._fit_restore_frames`가 WS 수신 상한의 절반 아래로 맞춘다.
- 턴 도중 동기화는 **소유 턴**을 기억한다(`start_live(turn)`).
- 복원 상한 안내(`_note_restore_budget`, `DEEPASSIST_TRANSCRIPT_RESTORE_WARN_PERCENT`): 턴 종료 commit 뒤에만 · 대화마다 기준 도달 1회 + 초과 1회 ·
  크기는 commit의 `restorable`과 같은 값 · 서버와 클라가 모두 복원을 광고하는 연결에서만.
- 고정 `tests/test_transcript_sync.py` · `test_transcript_handler.py`.

### `transcript_restore.py` — 세션 기록 복원

`DEEPASSIST_TRANSCRIPT_RESTORE`(기본 켬). 클라가 올린 줄을 검증해 표준 위치에 쓰고 기존 resume 경로를 탄다(D2). 블로킹 IO — handler가 `to_thread`로 부른다.

- **경로는 서버가 계산한다**(`project_key_for_directory(AGENT_CWD)`, D7). 대상이 있으면 **덮어쓰지 않는다**(`exists`).
- 복원 가능 판정은 **설치 버전**으로(`_SDK_MIN_FOR_RESTORE` ↔ `requirements.txt`). 패키지 존재만 보지 않는다.
- **인스턴스 잠금(`acquire_instance_lock`)은 노브·SDK와 무관하게 모든 인스턴스가 기동 때 쥔다**(`prepare_at_startup`, `app.state` 소유).
  기동 정리(`sweep_orphans`)는 잠금을 쥔 인스턴스만, 그 **앞에서** 이 `AGENT_CWD`의 남의 SDK CLI를 끝낸다(`reap_orphan_clis`). MCP 로그 정리(`sweep_mcp_logs`)는 노브와 무관하게 돈다.
- ⚠ 기동 정리는 `AGENT_CWD`의 uuid 세션을 주인과 무관하게 지운다 — 거기서 손으로 `claude`를 돌리지 않는다.
- 잠금이 바쁘면 `config.INSTANCE_LOCK_WAIT`초 기다린다. 준비는 lifespan을 막지 않는 태스크(`main._prepare_instance`)이고 접속은 `session_init`
  전에 `app.state.startup_ready`를 기다린다 — 포트를 닫아 두지 않는다(클라 자동 재연결이 먼저 멈춘다).
- commit의 `restorable`은 메인 기록의 동기화가 멈췄으면 거짓이다.
- `INTERRUPTED_TURN_NOTE`에서 "상태를 먼저 확인하라"를 빼지 않는다(위임 도구는 멱등하지 않다, ADR-0007).
- 고정 `tests/test_transcript_restore.py` · `test_orphan_cli_reap.py` · `test_instance_lock_wait.py`.

### `spawn_gate.py` — CLI 생성은 한 번에 하나씩, 사이에 루프 한 바퀴

CLI 생성(`uv_spawn`)은 루프 스레드를 잡는다. `SpawnGate`(`app.state` 소유)가 transport의 `connect`를 감싸 하나씩 넘긴다(경위 `memory/trouble_shootings/ws-transport.md`).

- **SDK를 부르는 모든 경로가 게이트를 지난다**: `run()`의 추가 지시 켬(`steer.build_tap_transport`) · 꺼짐(`spawn_gate.plain_transport`) · `_synthesize`.
  새 경로는 `spawn_gate.gated(…, session.spawn_gate)`로 감싼 transport를 넘긴다(SDK에 transport를 맡기면 감쌀 수 없다).
- **우리가 만드는 transport는 `spawn_gate.transport_options`를 거친다**(= SDK `_configure_can_use_tool`). 빠지면 승인 콜백이 있는 턴의 CLI에
  `--permission-prompt-tool stdio`가 빠진다. `session_store`를 쓰게 되면 이 경로를 다시 본다(`materialize_resume_session`을 SDK가 건너뛴다).
- **생성 뒤 양보를 `connect()` 안의 `await`로 하지 않는다**(취소되면 띄운 CLI가 남는다). 잠금은 한 틱 뒤에 푼다(`call_later`).
- **SDK 버전 확인(`claude -v`)은 끈다**(`config._skip_sdk_version_probe` — `CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK=1`, `setdefault`). 켜면 그 기다림이
  게이트 안에서 직렬화된다.
- 잠금은 `asyncio.Lock`이다(`connect()`는 언제나 서버 루프에서 불린다 — 루트의 `threading` 규칙은 MCP handler가 닿는 상태에 걸린다).
- 관측: `/api/health`의 `spawn_gate` · 차례를 10초 넘게 기다리면 WARNING.
- 고정 `tests/test_spawn_gate.py` · `test_server_load.py` · 실측 `tools/harness/multi_tab_concurrency.py --users 8 --tabs 6`(`--strace` → `loop_stall_probe.py --loop-iterations`).

### `sdk_cli.py` — SDK·CLI 버전은 고정이다

`requirements.txt`의 `claude-agent-sdk==`가 유일한 출처다. SDK가 함께 담은 CLI를 `_build_options`가 `cli_path`로 넘긴다(없으면 기동 ERROR ·
`/api/health`의 `cli.bundled=false`. 실제로 돈 CLI는 턴마다 "CLI init" INFO).

- **하한(`>=`)으로 풀지 않는다. `cli_path`를 빼지 않는다**(재설치 한 번에 CLI가 바뀐다).
- **올리는 절차**(한 커밋): 고정 버전 변경 → 기능별 하한 상수(`subagent._SDK_RECOMMENDED` · `steer._SDK_MIN_FOR_STEER` ·
  `transcript_restore._SDK_MIN_FOR_RESTORE`) 대조 → `tools/harness/`의 `tool_search_probe.py` · `server_builtins_probe.py` · `skills_phase0.py` ·
  `steer_phase0.py`(끝에서만 출력한다 — 오래 걸려도 멈춘 것이 아니다) · `subagent_parallel.py` · `context_overflow.py` · `image_phase0.py` · `approval_e2e.py` → `cli_cache.py` 가정(캐시 위치 · 슬러그 · `sessionId`) 대조 → 운영 GLM에서
  `first_turn_ab.js` → 결과를 커밋 `검증`에. SDK↔CLI 짝은 설치된 SDK의 `_cli_version.py`.
- 고정 `tests/test_sdk_cli.py` · `test_sdk_version_gate.py`.

### `skills.py` — 운영자 기본 스킬 카탈로그 SSOT

ADR-0014 · [`docs/design/skills-ui.html`](../docs/design/skills-ui.html) · 운영 `docs/ops/default-skills.html`. `SkillCatalog`는 `app.state` 소유(불변 스냅샷 교체). 점검: `python -m deepassist.skills check`.

- **`plugins`는 스킬을 고른 턴에만 싣는다**(`orchestrator._plugins_option`). `setting_sources=[]`는 그대로(B절 ⑤).
- 카탈로그는 **서버 스캔으로만** 만든다(CLI `init.skills`에는 내장 스킬이 섞인다).
- 스킬 id는 `<네임스페이스>:<디렉토리 이름>`(frontmatter `name`이 다르면 오류). 형식은 클라와 한 쌍(`tests/test_skill_id_pair.py`).
- **스캔은 CLI의 스킬 탐색과 같게 찾는다**(`plugin.json` `skills` 선언 경로 · 순서 · 깊이 · 이름 충돌 · 형식). 어긋나면 목록과 CLI가
  갈린다. SDK·CLI를 올리면 `skills_phase0.py` V4로 다시 대조한다.
- `context: fork` 스킬은 서브에이전트가 꺼져 있으면(`config.ALLOW_SUBAGENTS`) 점검이 경고한다 — 노브를 바꾸면 이 점검도 본다.
- 검증은 `run()`의 **바깥 `try` 안**에서(`_skill_rejection` — 밖이면 예외가 종료 통지 없이 턴을 죽인다).
- 슬래시는 프롬프트 **0번 위치**여야 디스패치된다. 복원 뒤 첫 스킬 턴의 중단 안내는 `UserPromptSubmit` 훅으로 — system prompt로 되돌리지 않는다.
- 스킬 마켓 링크(`DEEPASSIST_SKILL_MARKET_URL`)는 값이 있을 때만 `session_init.config.skill_market_url`로, http(s) 절대 URL만(`tests/test_skill_market.py`).

**내 스킬**(PC 원본 → 연결 단위 세션 사본, `DEEPASSIST_SESSION_SKILLS_ROOT`, 빈 값이면 꺼짐)도 이 모듈이 SSOT다. 연결 쪽은 `ws/skills_sync.UserSkills`.

- frontmatter는 **allowlist**(`USER_FM_KEYS`). 그 밖의 키(`model` · `context` · `allowed-tools` …)는 지우고 저장하지 말고 **거부한다.**
- 규칙을 바꾸면 클라 사본(`src/skills/skill-rules.ts`)과 공용 말뭉치를 **같은 커밋에서**(`tests/test_skill_rules_pair.py`).
- 루트가 홈 · `AGENT_CWD` · 기본 스킬 폴더 · `~/.claude` · `/`와 같거나 그 조상이면 기동 때 끈다(`user_root_problem`).
- sweep은 **루트 잠금**(`acquire_root_lock`, 루트 자체에 건다)을 쥔 인스턴스만.
- 내 스킬 턴은 그 버전을 **실행 태스크 수명 동안** 고정한다(`UserSkills.pin`). `begin_turn`이 비우는 값에 두지 않는다.
- 고정 `tests/test_skills_catalog.py` · `test_skill_turn.py` · `test_skills_handshake.py` · `test_user_skills.py` · `test_user_skill_turn.py` ·
  `test_skills_sync_handler.py` · 실측 `tools/harness/skills_phase0.py`.

### `hooks.py` — SDK 훅 SSOT

- `ClaudeAgentOptions(hooks=...)`는 `build_hooks` 하나가 조립한다. 오케스트레이터에서 직접 만들지 않는다(이벤트 이름이 키인 dict라 두 곳에서 만들면
  덮는다, `tests/test_sdk_hooks.py`).
- **턴마다 달라야 하는 글을 `system_prompt.append`에 두지 않는다**(이어가는 세션에서는 첫 턴의 것만 모델에 닿는다). `append`에 싣는
  `session_context_note` · `image_guide` · `project_rules_note`(DeepAssist.md)도 같은 제약을 받는다(대화 도중 바뀌어도 첫 턴의 것이 남는다).
- 지금 싣는 글은 둘: 복원 뒤 첫 스킬 턴의 중단 안내 · 되돌리기 피드백(`orchestrator._turn_prompt_context`). 일반 턴은 `_augment_prompt`가 프롬프트
  앞에 붙인다.
- `prompt_context_hook`은 **1회만 발화한다**(추가 지시가 큐에서 꺼내질 때 CLI가 `UserPromptSubmit`을 다시 울린다, D16).

### `steer.py` — 실행 중 추가 지시

`DEEPASSIST_STEER`(기본 켬, `0`이 롤백) · 설계 [`docs/design/mid-turn-steering.html`](../docs/design/mid-turn-steering.html) · ADR-0015 · 근거는 머리말·docstring(D7 · D10~D12 · D15, D14는 `turn_summary.steer_note`, D16은 `hooks.py`)과 설계 문서 D1~D16. 전달은 **CLI 명령 큐**가 한다.
서버는 ① `SteerChannel.stream()`으로 SDK 입력을 턴 수명 동안 열고 ② CLI `command_lifecycle`을 `steer_status`로 중계하고 ③ 미종결 추가 지시가
있으면 `_end_gate` 뒤 **같은 동기 구간**에서 게이트 사유 `steer`를 세운다.

- lifecycle 프레임은 `build_tap_transport`가 SDK 파서 앞에서 받고 **SDK로 넘기지 않는다**(`is_lifecycle_frame`).
- 채널은 **실행 태스크가 소유한다.** `Session.active_steer`는 참조이고 `begin_turn`은 건드리지 않는다.
- 중지·리셋은 handler가 `_cancel_once` 직후 **동기로** `close("stopped")`를 부른다. **게이트 판정과 `close` 사이에 `await`를 두지 않는다.**
- `finish_turn`의 `steers`는 payload 리터럴 **앞**에서 try로 만든다. `turn_summary.steer_note`는 `summary()`보다 **먼저** 찍는다.
- 메시지에는 `origin: {kind: "human"}`과 `priority: "next"`가 필수다.
- 게이트 상한은 `STEER_IDLE_SECONDS` · `STEER_QUEUE_TIMEOUT`이다(서브에이전트 drain 예산을 쓰지 않는다).
- 노브가 꺼진 연결은 `run(session, prompt)` 호출 형태까지 종전과 같다.
- SDK 하한 `steer._SDK_MIN_FOR_STEER` ↔ `requirements.txt`.
- 고정 `tests/test_steer_channel.py` · `test_steer_handler.py` · `test_steer_gate.py` · `test_sdk_hooks.py` · `test_agent_complete_wire.py` ·
  `test_sdk_version_gate.py` · 실측 `tools/harness/steer_phase0.py`.

### `prompts.py` — 시스템 프롬프트 보강

- 정체성(`DEEPASSIST_IDENTITY`)은 **preset `claude_code` + append**로만, `append`의 **맨 앞**에 싣는다(preset을 교체하면 작업 지침이 사라진다).
- **에이전트가 진행 여부를 묻게 하지 않는다**(확인은 지시가 모순되거나 되돌릴 수 없는 변경일 때뿐, `tests/test_tool_range_args.py`).
- **턴을 도중에 끝내라는 지시를 넣지 않는다**(`test_guide_never_permits_ending_the_turn_midway`).
- 도구 지침(`DEEPASSIST_TOOL_GUIDE`)은 tools 도메인과 한 세트다([`tools/CLAUDE.md`](tools/CLAUDE.md)).

### 외부 MCP 서버 등록 (`DEEPASSIST_MCP_SERVERS`)

`.env`의 JSON dict(stdio `{"name": {"command", "args"}}` / http `{"name": {"type": "http", "url"}}`)를 `_build_options()`가 `mcp_servers`에 병합한다.
도구는 **`mcp__<서버명>__*` glob**으로 사전승인된다(`__*`가 빠지면 SDK가 무시한다). JSON이 잘못돼도 서버는 뜬다(빈 dict 폴백).

### ⚠ 첨부 경로는 클라이언트 소유 — 서버에서 열지 않는다

`attached_paths` · `attached_snippets`의 내용은 **클라 워크스페이스에만** 있다(활성 파일 자동 첨부는 폐지 — `active_file`은 항상 `null`). `_augment_prompt()`는 경로를 **불투명 라벨로 제시만**
하고, 모델이 읽는 유일한 경로는 위임 도구다. 프롬프트의 이 각인(§9.1)을 약화시키지 않는다.

### ⚠ 모듈 수준 가변 상태 금지 (다중 클라이언트)

- 가변 상태는 **`Session`/`AsyncBridge`가 소유한다.** `deepassist/` 어디에도 모듈 수준 가변 상태(전역 dict · 캐시 · 카운터)를 만들지 않는다 —
  세션 간에 새고 단일 클라 테스트는 전부 통과한다. `rag/`의 전역 상태는 호출측에서 직렬화한다([`tools/CLAUDE.md`](tools/CLAUDE.md)).
- 세션을 가로지르는 상태(`serverload.ServerLoad` · `RepeatSuppressor` · `SessionRegistry` · `SkillCatalog` · `SpawnGate` · `cli_cache.LogReclaimer` · 기동 준비 신호 `startup_ready`)는
  `main.py`의 `app.state`가 소유하고 `WSHandler`가 **생성자로 받는다**(`tests/test_server_load.py`). 인스턴스 잠금은 `app.state`만 쥔다.
- 게이지를 **줄이는 자리**도 계약이다: 접속은 `handle()`의 `finally`, 턴은 `run_task`의 done 콜백.

### ⚠ 턴 종료 통지는 `finish_turn()` 하나로 (불변식)

- **`agent_complete`는 어떤 종료 경로에서든 정확히 1회 나간다**(UI가 실행 중 상태를 되돌리는 유일한 프레임). 복제하지 않고 **멱등
  `Orchestrator.finish_turn()`**(`session.turn_done` 가드)만 부른다.
- 중지·리셋 시 `ws/handler.py`가 SDK 정리를 기다리지 않고 **먼저** 부른다([`ws/CLAUDE.md`](ws/CLAUDE.md) "사용자의 중단 조작").
- `agent_complete` **앞에서** `session.text.finish()`로 잔여 델타를 비운다(뒤에 온 텍스트는 클라가 버린다).

### ⚠ 불변식: 오류는 사용자에게 도달해야 한다 (종료 통지만으로는 부족)

사용자는 ① 끝났다는 것과 ② 왜 끝났는지를 모두 알아야 한다. `finish_turn()`은 ①만 책임진다. 표면은 채팅이다 —
[`deepassist-vscode/CLAUDE.md`](../deepassist-vscode/CLAUDE.md) "오류는 대화에 남긴다".

- **오류 원문을 지우지 않는다**(`detail = f"{type(e).__name__}: {e}"`). 안내 문구는 덧붙인다.
- **확정할 수 있는 원인만 사람 말로 바꾼다**(`_ERROR_HINTS`). 첫 일치가 이긴다 — **순서가 우선순위**다(quota가 rate limit보다 앞,
  `tests/test_agent_env.py` `test_quota_wins_over_rate_limit`). 항목끼리 문구가 겹치지 않는지는 `tests/test_context_overflow.py` · `test_stream_broken.py`.
- **HTTP 상태 코드는 `_status(코드)`로 넣는다** — 맨 숫자는 원문의 포트·토큰 수·id에 걸린다(`tests/test_error_status_codes.py`).
- **오류 `ResultMessage`의 통지 조건은 `is_error or (subtype is not None and subtype != "success")`다**(`error_during_execution`도 오류다).
  `subtype is None`은 넣지 않는다 — SDK가 필드명을 바꾸면 정상 턴 전부에 오류가 간다. 그 회귀는 "subtype 예상 밖" WARNING에 맡긴다.
- **이미지가 든 대화에서 목록 밖 모델로 바꾼 턴의 거절**은 `_image_model_error` → `llm_image_unsupported`(모델 변경 · 새로고침 안내). 판정은 업스트림
  문구가 아니라 서버가 아는 사실이다(`Session.conversation_images` > 0 · 이 턴 모델이 `VISION_MODELS` 밖 · 표의 다른 원인 아님 · 400이거나 이미지 관련
  단어). 원문은 안내 뒤에 남긴다. 고정 `tests/test_image_result.py` · 실측 `tools/harness/image_e2e.py` · `vscode_image_e2e.py`.
- **CLI가 재시도하는 동안에도 알린다**: `system/api_retry` → `_relay_api_retry`(오류 상태별 턴당 1회 `status_update` + WARNING,
  `tests/test_api_retry_relay.py`). 재시도 횟수·간격은 CLI 몫이다.
- **압축과 한도 접근도 알린다**(ADR-0009). 압축은 CLI가 하고 서버는 관측·표시만 한다.
  - `system/compact_boundary` → `_relay_compaction`. `system/status`의 `compacting`은 일시 표시(`_relay_cli_status`).
  - 메인 대화의 요청 하나가 창의 `CONTEXT_WARN_PERCENT`%(기본 85) 이상이면 `_note_context_usage`가 턴당 1회 알린다. **요청 단위 usage만** 읽는다
    (`ResultMessage.usage`는 누적일 수 있다). 창을 모르는 턴과 서브에이전트의 usage에는 알리지 않는다. 기준은 CLI의 압축 지점(창 − 약 33k)보다 낮게 둔다.
  - 고정 `tests/test_context_window.py` · 실측 `tools/harness/context_overflow.py` · `context_gateway.py`.
- **원인을 사후에 가릴 수단을 남긴다**: 오류 경로에서 `_log_cli_stderr_tail()`. 판정 [`docs/observability/sdk-stream-broken.html`](../docs/observability/sdk-stream-broken.html).

### ⚠ SDK stdout 프레임에는 상한이 있다 — 큰 결과를 무심코 왕복시키지 말 것

도구 결과 · 모델 응답 · 서브에이전트 결과는 **CLI stdout NDJSON 한 프레임**으로 돌아온다. 누적 상한(`config.SDK_MAX_BUFFER_BYTES`)을 넘기면
**리더 태스크가 죽고 그 턴이 끝난다.**

- 큰 텍스트를 SDK로 되돌리는 기능(스풀 본문 · 대용량 도구 결과 · 산출물 종합)은 이 한계를 먼저 계산한다.
- 상한을 올리는 것은 **완화**다(SDK 자체 기본 아래로는 내리지 않는다). 원인은 둘(큰 프레임 / 파서 누적 desync)이고 로그로만 갈린다.
- 노브(`.env(.sample)` → `config.py`): `DEEPASSIST_SDK_MAX_BUFFER_BYTES`(`_build_options`의 `max_buffer_size`) · `DEEPASSIST_TOOL_OUTPUT_WARN_CHARS`
  (`tools/__init__.py` `note_tool_output_size`) · `DEEPASSIST_CLI_STDERR_TAIL_LINES`(`ws/session.py`).
- 고정 `tests/test_stream_broken.py`.

### ⚠ 와이어 페이로드에 SDK 값을 그대로 싣지 않는다

`_translate`가 꺼낸 값은 형태가 보장되지 않는다(§11).

- **클라로 나가는 값은 열거해서 만든다**(`finish_turn`의 `wire_metrics`). SDK `usage`를 싣지 않는다.
- **소스에서 빼지 말고 전송 경계에서 거른다**(`log_turn_summary`가 같은 dict의 `usage`로 토큰 계측을 찍는다).
- **종료 통지 전송은 실패에 견뎌야 한다**(여기서 새면 완전 무음이 된다). 고정 `tests/test_agent_complete_wire.py`.

## B. core/infra (계약층 ⚑ — 바꾸면 전 도메인 파급, 원칙 읽기만)

단독으로 고치지 않고 루트 확산 표의 해당 행을 전개한다.

- **`config.py`** — 서버 환경변수의 SSOT(문서 RAG 블록은 `rag/config.py`, `GTAS_*`는 클라 빌드 주입). **`CLAUDE_CONFIG_DIR`는 env 노브가 아니다** — `.env` · `main.py` · `options.env` 어디에도 넣지 않는다
  (`_pin_claude_config_dir()`가 상속값을 지운다, `memory/trouble_shootings/core-infra.md`).
- **`protocol.py`** — 와이어 계약(`MessageType`). 확장 `ws-client.ts`와 필드명이 완전히 일치해야 한다.
- **`__init__.py`** — `__version__`은 **클라 `package.json`의 version과 항상 같은 번호**다(`/api/health`의 `version` — 뒤처져도 증상이 없다,
  `tests/test_version_alignment.py`).
- **`main.py`** — health의 `load`(`serverload.py`)는 관측이지 상한이 아니다 · `uvicorn.run`에 **`ws_ping_interval`·`ws_ping_timeout`을 명시한다**
  ([`ws/CLAUDE.md`](ws/CLAUDE.md) "keepalive는 3계층") · `lifespan`은 `_loop_lag_monitor`를 띄우고 `finally`에서 회수한다 · `logging.basicConfig`의 폴백
  레벨은 `config.LOG_LEVEL` 기본값(WARNING)과 같게, INFO는 `deepassist.ws.access` 로거만(접속 로그를 줄이려면 레벨이 아니라 클라
  `GTAS_DIRECTORY_URL`을 본다).
- **`llm/`** — 프로바이더 추상화(ADR-0003). 아래 절.

### 모델·엔드포인트·키가 정해지는 경로 (llm 4종 노브)

**모델과 키는 클라 입력이 `.env`보다 우선하고, 엔드포인트는 언제나 `.env`를 따른다**(ADR-0005). 규칙 전문은 [`llm/CLAUDE.md`](llm/CLAUDE.md)(번호가 같다) —
`llm/`이나 아래 노브를 만지기 전에 읽는다.

- **① 프로바이더 목록**(`DEEPASSIST_DEFAULT_PROVIDER` · `OPENAI_*` · `VLLM_BASE_URL`) — SSOT `llm/registry.py`.
- **② 값 해석** — `llm/base.py`의 `resolve()` 한 곳. 클라가 보낸 주소는 무시하는 것이 의도다.
- **③ 모델 선택지 목록**(`OPENAI_MODELS` · `VLLM_MODELS`) — SSOT `llm/providers.py`의 `env_models()`.
- **④ 이름 네임스페이스** — LiteLLM `model_name` 하나(ADR-0004). 실행 모델 폴백은 `orchestrator._resolve_target`.
- **⑤ 자격증명 · CLI env 조립**(`ANTHROPIC_BASE_URL` · `DEEPASSIST_LITELLM_KEY` · `DEEPASSIST_AUTH_MODE` · 컨텍스트 창) — `llm/env.py`의
  `build_agent_env()`가 유일한 출처다. orchestrator 쪽에서 지킬 것:
  - `run()`의 "query 시작" INFO(`redact_env(options.env)` · 인증 모드)를 지우거나 DEBUG로 내리지 않는다 — 에이전트가 실제로 어디로 나갔는가의 유일한
    관측 지점이다(env 주입 어긋남은 테스트로 잡히지 않는다). 자격증명 원문은 로깅하지 않는다.
  - `setting_sources=[]`를 지우지 않는다. SDK는 `skills`가 지정되면 `["user","project"]`를 넣고, 그러면 `~/.claude/settings.json`의 `env`가 우리 env를
    덮어 에이전트가 남의 엔드포인트로 나간다. 스킬은 `plugins`로 싣는다(ADR-0014).

## 자주 하는 작업

- 턴 종료 동작 → `orchestrator.run()` 루프와 `_end_gate`. 완료 통지 1회를 유지한다.
- 옵션 kwarg와 SDK 메시지 필드는 외부 계약 가정이다(§11). 방어적 접근을 유지하고 마커(`⚠ 검증(§11)`)는 함수 밖(모듈 머리말·docstring)과
  `docs/design/architecture.md` §11.2에 둔다.

## 미완 골격 (§11) — 스트리밍(기본 켬) · 승인 게이트(기본 꺼짐)

- **토큰 단위 스트리밍** — 기본 on(`DEEPASSIST_STREAM_PARTIAL=1`, `textstream.AgentTextEmitter`). `reasoning.py`의 `_OPEN_TAGS`(`<think>` · `<thinking>`)는 클라
  `webview/chat`의 태그 처리와 한 쌍이다(대조 테스트 없음).
  - 여러 명이 붙었을 때만 나타나는 도구 타임아웃 · heartbeat 지연 · 중지 반응 지연은 이것부터 의심한다. 완화는 `STREAM_COALESCE_SEC` 상향 →
    `STREAM_PARTIAL=0`. 실측 `tools/harness/server_stability.py` · 기준 `docs/design/progress-streaming.html` §10.
  - `agent_text` 계약: ① `block_id` 하나에는 채널 하나만(채널이 바뀌면 새 `block_id`) ② `channel`은 answer일 때도 항상 싣는다.
- **승인 게이트** — `canUseTool` → `approval_request`. **기본 꺼짐**(`config.APPROVAL_TOOLS` = `DEEPASSIST_APPROVAL_TOOLS`가 비면 경로 전체를 건너뛴다).
  켜면 "묻지 않고 진행"하는 기본 흐름이 바뀐다.
  - 콜백이 불리려면 **네 조건이 함께** 필요하다: ① 스트리밍 입력(`_as_user_stream` · 추가 지시 켬이면 `SteerChannel.stream`) ② `PreToolUse`
    keep-alive 훅(`hooks.py`) ③ 대상 도구를 `allowed_tools`에서 제외 ④ CLI의 `--permission-prompt-tool stdio`(`spawn_gate.transport_options`) —
    ④가 빠지면 요청이 클라에 가지 않고 CLI가 곧바로 거부한다.
  - 요청 payload는 webview 카드의 계약이다(`orchestrator.approval_request_payload`: `id` · `title` · `summary` · `timeout_seconds` ·
    `on_timeout: "reject"` · 위임 도구면 `access`). `id`만 실으면 카드가 그려지지 않는다. 무응답은 거부이고 `approval_resolved`로 카드를 닫는다.
  - 고정 `tests/test_approval_gate.py` · 클라 `test/chat-approval-gate.test.js`. SDK·CLI를 올리거나 transport 조립을 바꾸면
    `tools/harness/approval_e2e.py` · `vscode_multi_tab_e2e.py --only V17`.

## 검증

```bash
python -m py_compile deepassist/*.py deepassist/ws/*.py deepassist/tools/*.py deepassist/llm/*.py
python -m pytest tests -q
python -m deepassist.main   # 리포 루트에서 (rag 절대 import 해석 위해)
```
