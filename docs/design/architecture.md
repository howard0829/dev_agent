# DeepAssist 아키텍처 설계안

DeepAssist는 VSCode UI 기반 AI 코딩 에이전트/오케스트레이터다. 전신 `dev_agent_client`의 VSCode UI와 위임(delegation) 구조를 이어받고, 자체 제작 에이전트 엔진을 **Claude Agent SDK**로 바꿨다. LLM은 원격 공유 서버의 **LiteLLM 프록시**를 거쳐 vLLM/OpenAI에 연결한다.

> 상태: 구현·실배포 완료(베타 운용 중). 이 문서는 "무엇을 왜 그렇게 설계했는가"의 권위 있는 출처다. 코드의 `§N`은 이 문서의 절 번호이므로 절 번호를 바꾸지 않는다. 우리가 소유하지 않은 외부 계약에 대한 가정과 검증 상태는 §11에 모은다.

---

## 1. 목표와 범위

- **Orchestrator = DeepAssist.** Claude Agent SDK의 `query()` 옵션을 조립하고 워크스페이스 도구 위임 브리지를 운영하는 서버측 계층이다. MCP 서버·RAG·skills를 관리해 core agent에 넘긴다.
- **Core agent = Claude Agent SDK**(Python). 에이전트 루프를 직접 구현하지 않는다.
- **UI = VSCode 확장.** WebSocket 위임 프로토콜(`tool_request`/`tool_result` 등)로 서버와 통신한다.
- **LLM proxy = LiteLLM, provider = vLLM/OpenAI.** 원격 공유 서버에 둔다. LiteLLM과 vLLM은 이 리포 밖에서 실행한다.
- 파일·셸·웹 도구만 위임한다. LSP는 범위 밖이다.

---

## 2. 핵심 설계 결정 (요약)

| 항목 | 결정 | 근거 |
|---|---|---|
| 실행 토폴로지 | 원격 공유 서버에 Agent SDK를 두고 워크스페이스 도구만 클라에 위임한다 | SDK는 통제된 서버 환경에서 도는 것이 설계 의도다. 확장 host에서 subprocess를 구동하는 위험을 피한다 |
| 언어 | 서버 Python, 클라 TypeScript | Python RAG·MCP 자산과 TS 확장을 재활용한다 |
| UI 재사용 범위 | 위임 프로토콜을 유지한다 | 위임 토폴로지와 맞는다. `protocol.py`와 `tool-executor.ts`를 재사용한다 |
| 워크스페이스 도구 | SDK 내장 Bash/Read/Write/Edit/Glob/Grep/WebSearch/WebFetch를 끄고 같은 책임의 **위임형 SDK MCP 도구**로 대체한다 | 내장 도구는 서버 FS와 서버 망에서 실행된다. 훅(PreToolUse/PostToolUse)은 실행 위치를 바꾸지 못한다 |
| LLM 연결 | `ANTHROPIC_BASE_URL` → LiteLLM `/v1/messages` | Agent SDK의 표준 커스텀 엔드포인트 방식이다. 자격증명 조립은 `llm/env.py` `build_agent_env()` 한 곳이다 |
| LSP | 제외 | 범위 축소 |

---

## 3. 아키텍처 개요

```
┌──────────────────────── 클라이언트 (VSCode 확장, TS) ────────────────────────┐
│  webview UI (chat / settings)                                                 │
│  ws-client  ──────────────── WebSocket ──────────────┐                        │
│  tool-executor (파일·셸·웹 native 실행, 위험명령 판별) │                        │
└────────────────────────────────────────────────────────┼─────────────────────┘
                                                          │  user_message
                     tool_request ▲   ▼ tool_result       │  agent_text
                     approval_*   ▲   ▼ approval_response  │  agent_complete …
┌─────────────────────────────────────────────────────────┼─────────────────────┐
│  원격 공유 서버 (Python, :8000)                           ▼                     │
│  ┌───────────── ws/handler · bridge · session ───────────────────┐             │
│  │                    (연결 단위 위임 브리지)                       │             │
│  └───────────────┬───────────────────────────────┬───────────────┘             │
│                  │                               │                             │
│        ┌─────────▼──────────┐          ┌─────────▼────────────┐                │
│        │ DeepAssist         │          │ 위임형 SDK MCP 도구   │                │
│        │ (오케스트레이터)    │─────────▶│ bash/read/write/…     │──▶ bridge ──▶ 클라│
│        │ query() 옵션 조립   │          │ (handler가 클라 위임) │                │
│        └─────────┬──────────┘          └──────────────────────┘                │
│                  │ query(prompt, options)                                       │
│        ┌─────────▼──────────┐   ANTHROPIC_BASE_URL                              │
│        │ Claude Agent SDK   │──────────────┐                                    │
│        │ (에이전트 루프)     │              ▼            (리포 밖)                │
│        └────────────────────┘      ┌──────────────┐   ┌──────────────┐         │
│        ┌────────────────────┐      │ LiteLLM 프록시│──▶│ vLLM / OpenAI│         │
│        │ 서버직접 MCP 도구   │      │ /v1/messages │   └──────────────┘         │
│        │ 문서 RAG           │      └──────────────┘                            │
│        └────────────────────┘                                                  │
└────────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. 구성요소 상세

### 4.1 클라이언트 (VSCode 확장, TypeScript)

- **webview UI** — `chat/`와 `settings/` 화면이다. 스트리밍 텍스트, 도구 호출, diff 카드, 승인 카드를 그린다. 실행 중 표시는 `webview/chat/progress.js`의 진행 패널(`ProgressTracker`), 서브에이전트 패널(`AgentsTracker`), 입력창 위 상태 줄(`TurnStatus`)이 맡는다. `TurnStatus`는 클라가 실제로 받은 프레임(`tool_call_*` · `agent_activity` · `agent_text` 채널 · `status_update`)만으로 상태를 정한다. 턴이 끝나면 대화에 턴 끝 표시 줄(`.turn-end`)을 남긴다.
- **ws-client**(`src/connection/ws-client.ts`) — 서버와 WebSocket으로 통신한다. 메시지 타입과 필드명은 `deepassist/protocol.py`와 같아야 한다.
- **tool-executor**(`src/executor/`) — `tool_request`를 받아 클라 OS와 워크스페이스에서 도구를 실행하고 `tool_result`를 돌려준다. 위험명령 판별(`dangerous-commands`), 셸 감지(`shell-detector`), 턴마다 고친 파일의 전 · 후(`turn-changes.ts`)와 되돌리기가 여기 있다(ADR-0019). 되돌리기는 `user_reject_change`로, 되돌리기 취소는 `user_unreject_change`로 서버에 알린다. 서버는 `Session.note_change_feedback`으로 모아 다음 턴에 모델에게 전한다.
- **update**(`src/update/`) — 확장 자동 업데이트다. 서버가 `session_init.client_update`로 알린 배포본이 설치본보다 높으면 알린다. 내려받기 직전에 매니페스트를 다시 읽어(`manifest_path`) 그 값으로 sha256과 크기를 검증한다. 설치 경로는 내장 명령 → `code` CLI → 수동의 셋이다. 폐쇄망에서는 내장 명령이 확장 갤러리에 붙어 실패한다(ADR-0008). 폴링하지 않고 접속 핸드셰이크에 얹는다.
- **transcript**(`src/transcript/`) — 서버가 복제해 보내는 세션 기록을 PC에 보존하고, 재접속·재시작 때 올려 이전 대화를 이어간다. 저장된 대화 목록 UI는 `src/features.ts`의 `CONVERSATION_LIST_ENABLED = false`로 꺼 두었다. 보존·복원·이어가기는 그와 무관하게 동작한다. 설계: [`client-owned-transcript.html`](client-owned-transcript.html).
- **skills**(`src/skills/`) — 사용자 PC의 내 스킬 폴더를 관리하고 접속·변경 때 서버로 `skills_sync`한다. 채팅의 `/` 팝업이 서버 카탈로그(기본 스킬 + 내 스킬)를 보여 준다(ADR-0014).

### 4.2 서버 (Python)

**DeepAssist 오케스트레이터**(`orchestrator.py`)의 역할은 다섯이다.

1. 턴마다 `ClaudeAgentOptions`를 조립한다(§8).
2. 위임형 SDK MCP 도구를 세션의 bridge에 바인딩해 등록한다(§5.2).
3. 서버직접 MCP 도구(문서 RAG)와 외부 MCP 서버를 등록한다.
4. 시스템 프롬프트, permission 정책, 스킬(`plugins`), SDK 훅(`hooks.build_hooks`)을 싣는다. 서브에이전트는 정의하지 않고 SDK 내장 `Agent`/`Task`와 회수 도구를 사전승인한다.
5. SDK가 yield하는 메시지를 UI 프로토콜 메시지로 번역한다(§7).

**Claude Agent SDK**는 에이전트 루프, 컨텍스트 관리, 도구 호출 결정을 맡는다. 서버 프로세스가 SDK를 통해 Claude Code CLI를 서브프로세스로 띄운다. CLI는 SDK 패키지에 함께 든 것을 `cli_path`로 지정하므로 SDK 버전이 곧 CLI 버전이다(`sdk_cli.py`, `requirements.txt`의 `claude-agent-sdk==`).

**LiteLLM 프록시**는 Anthropic 포맷 `/v1/messages`를 받아 vLLM/OpenAI 백엔드로 변환한다. Anthropic 고유 필드의 변환 확인 상태는 §11.3-1에 있다.

**문서 RAG**는 리포의 자기완결 패키지 `rag/`가 맡는다. `tools/knowledge.py`가 위임 없이 호출해 서버직접 MCP 도구 `mcp__knowledge__rag_search` 하나로 노출한다. 마크다운 문서 전용이다. 코드 RAG는 폐기했고 소스코드는 위임 도구로 클라 워크스페이스에서 읽는다. 외부 MCP 서버는 `DEEPASSIST_MCP_SERVERS`(JSON)로 `mcp_servers`에 병합한다.

**클라이언트 배포 채널**(`client_dist.py` + `/api/client/*`) — 서버가 vsix 배포처를 겸한다. 폐쇄망에는 확장 마켓플레이스가 없고 모든 클라이언트가 이미 이 서버에 붙어 있기 때문이다. `build_client.sh`가 게시한 매니페스트를 `read_manifest`로 검증해 `session_init.client_update`에 싣고, 바이트는 `/api/client/download`로 내보낸다. 매니페스트 읽기는 접속을 막지 않는다. `ws/handler.py`의 `_read_manifest_safely`가 `to_thread`, 시간 상한, 예외 격리로 감싼다. 결정과 기각안은 ADR-0008에 있다.

**세션 기록의 클라 보존**(`transcript_sync.py` · `transcript_restore.py` · `ws/registry.py`) — CLI 기록 파일(`projects/<슬러그>/<세션id>.jsonl`)을 턴 종료 때와 턴 도중 일정 간격(`DEEPASSIST_TRANSCRIPT_LIVE_INTERVAL`, 기본 5초)마다 클라로 복제한다(`TranscriptSync`). 줄은 불투명 문자열로 다룬다. 재접속한 클라가 보존본을 올리면 서버가 계산한 경로에 다시 쓰고 `resume`으로 이어간다. 같은 대화를 쥔 옛 연결은 `SessionRegistry`가 퇴거시킨다(close 4409). 퇴거는 같은 사번의 연결끼리만 한다. 노브 `DEEPASSIST_TRANSCRIPT_SYNC`·`DEEPASSIST_TRANSCRIPT_RESTORE`는 기본 켬이고, 서버는 클라의 지원 광고를 본 연결에만 보낸다. 설계: [`client-owned-transcript.html`](client-owned-transcript.html).

**스킬**(`skills.py` · `ws/skills_sync.py`) — 운영자 기본 스킬(`DEEPASSIST_SKILLS_DIR`)은 기동 때 카탈로그로 만든다(`build_catalog`). 사용자 PC의 내 스킬은 `skills_sync`로 받아 연결 단위 세션 사본으로 둔다(`UserSkills`, 루트는 `DEEPASSIST_SESSION_SKILLS_ROOT`). 이 노브가 비면 내 스킬이 꺼진다. `config.py` 기본값은 빈 값이고 `.env.sample`은 `~/.deepassist/session-skills`다. 스킬이 SDK 옵션에 실리는 방식은 §8에 있다. 설계: ADR-0014 · [`skills-ui.html`](skills-ui.html).

**실행 중 추가 지시**(`steer.py`) — 진행 중인 턴에 사용자가 보낸 `user_steer`를 CLI 명령 큐로 흘린다. 전달 시점은 CLI가 정하고, 서버는 SDK 입력 스트림을 턴 수명 동안 열어 두고 상태(`steer_status`)를 중계한다. `DEEPASSIST_STEER`는 기본 켬이다. 설계: ADR-0015 · [`mid-turn-steering.html`](mid-turn-steering.html).

### 4.3 LLM 프로바이더

- 프로바이더는 vLLM(사내 로컬 모델)과 OpenAI다. 목록의 SSOT는 `llm/registry.py`이고 LiteLLM이 라우팅한다.
- 모델 이름의 네임스페이스는 LiteLLM `model_name` 하나다(ADR-0004).
- 설정 패널의 연결 테스트(`test_llm_connection`)와 모델 목록 조회(`fetch_models`)는 서버 망을 거친다. 모델 목록의 출처는 LiteLLM이고, 조회가 실패하면 프로바이더 엔드포인트 직접 조회로 폴백한다. 구 이름 `fetch_vllm_models`는 구버전 vsix 호환을 위해 같은 분기를 탄다(`ws/handler.py`).

---

## 5. 도구 아키텍처

### 5.1 분류: 서버직접 vs 클라위임

모든 도구를 SDK MCP 도구로 정의하고 handler 안에서 위임 여부가 갈린다. 전신의 `execute=callable(서버직접) / None(클라위임)` 구도를 계승했다. 도구 목록의 SSOT는 `tools/registry.py`다.

| 분류 | 도구 | 실행 위치 | 구현 |
|---|---|---|---|
| **클라 위임** | `bash` · `read` · `write` · `edit` · `glob` · `grep` · `web_search` · `web_fetch` (모델에는 `mcp__deepassist__<이름>`) | 클라 워크스페이스 · 클라 PC의 망 | `tools/delegated.py`의 handler가 `bridge.request`로 위임 |
| **서버 직접** | 문서 RAG 검색 `mcp__knowledge__rag_search` | 서버 | `tools/knowledge.py`가 `rag/`를 직접 호출 |
| **비활성화** | SDK 내장 Bash/Read/Write/Edit/Glob/Grep/WebSearch/WebFetch(위임 도구로 바꾼 8종)와 서버에서만 도는 CronCreate/CronDelete/CronList/ScheduleWakeup/NotebookEdit/EnterWorktree/ExitWorktree/Workflow(8종, `registry.SERVER_SIDE_BUILTINS`) | — | `disallowed_tools`로 제거(`registry.DISABLED_BUILTINS`). 예약 기능은 env `CLAUDE_CODE_DISABLE_CRON=1`로도 끈다 |
| **제외** | LSP 계열 | — | 범위 밖 |

설계 시점에 서버직접 도구로 함께 꼽았던 scratch, 거대파일 변환, ask_user는 구현하지 않았다.

### 5.2 위임 메커니즘

위임형 MCP 도구는 내장 도구와 같은 책임을 지되 실행을 클라에 맡긴다(대체 근거는 §2).

```
모델: mcp__deepassist__bash(command="pytest")
  → SDK가 handler 호출 (서버, async)                       # tools/delegated._delegate
     → tool_call_start 발송
     → await bridge.request(TOOL_REQUEST, {tool_name: "Bash", arguments: {command, …}})
        → ws로 tool_request 전송 → 클라 tool-executor 실행
        ← tool_result(output, success, side_effects)
     → 부수효과 반영(modified_file_diff 발송) · tool_call_update 발송
  ← handler가 결과 content 반환 → SDK 루프 계속
```

- `tool_name`은 `registry.py`의 `client_name`이고 클라 `tool-executor`의 `case` 이름과 같아야 한다(`config.CLIENT_TOOL_NAME`).
- handler는 세션의 bridge를 클로저로 캡처한다. bridge는 연결마다 `ws/handler.py`가 만들고 `Session`이 소유한다. `build_delegated_server(session)`이 턴마다 MCP 서버를 구성한다.
- 장시간 도구는 클라가 `tool_progress` heartbeat를 보내 bridge deadline을 연장한다. 절대 상한은 `DEEPASSIST_TOOL_MAX_TIMEOUT`이다.
- 턴이 끝난 뒤(`session.turn_done`) 들어온 위임 요청은 클라로 보내지 않고 서버에서 차단한다.
- CLI가 서버 디스크에 떨어뜨린 큰 도구 결과(`tool-results/`)를 모델이 `read`로 다시 읽으면 위임하지 않고 서버에서 직접 읽는다(`_is_server_spool_path`, §11.4).
- 왕복의 상세는 [`docs/concepts/async-bridge-roundtrip.html`](../concepts/async-bridge-roundtrip.html)에 있다.

---

## 6. 데이터 흐름 (요청 라이프사이클)

```
1. 사용자 프롬프트   클라 → 서버 : user_message(prompt, workspace, provider_config, attached_*, skill …)
2. 턴 준비           Session.begin_turn() → _build_options()(§8) → _augment_prompt()(첨부·안내 주입)
3. 에이전트 실행     async for msg in _sdk_query(prompt, options): _translate(session, msg)   # 매핑은 §7
     - 위임 도구는 handler 안에서 tool_request ↔ tool_result 왕복(§5.2)
4. 종료 판정         첫 터미널 ResultMessage 뒤 _end_gate를 폴링한다.
                     게이트가 풀리면 입력을 닫고, SDK가 스트림을 끝낼 때까지 계속 읽는다.
5. 완료              finish_turn() → agent_complete(response, modified_files, diffs, metrics, stopped[, steers])
```

- 4단계에서 게이트가 정하는 것은 입력을 닫을 시점뿐이다. 턴은 SDK가 스트림을 닫을 때 끝난다. 게이트의 판정 순서와 우리가 CLI를 끊는 네 경로는 [`docs/concepts/subagent-spawn-vs-harvest.html`](../concepts/subagent-spawn-vs-harvest.html)에, 이 동작이 기대는 외부 계약은 §11.2에 있다.
- `agent_complete`는 정상·중지·오류·연결종료 어느 경로에서든 `finish_turn()`이 정확히 1회 보낸다.
- 모델이 서브에이전트의 완료 알림을 답변에 반영하지 못한 채 턴이 끝나면 서버가 수집한 산출물로 답변을 보강한다(`subagent.notifications_integrated`, `_synthesize`).

---

## 7. WebSocket 프로토콜 ↔ Agent SDK 이벤트 매핑

프로토콜은 `deepassist/protocol.py`의 `MessageType`이다. `orchestrator._translate`가 SDK 메시지를 아래처럼 번역한다. 메인 세션의 메시지만 답변으로 다루고, `parent_tool_use_id`가 있는 메시지는 서브에이전트의 것으로 본다.

| Agent SDK 메시지 | UI 프로토콜 메시지 | 비고 |
|---|---|---|
| `StreamEvent` `content_block_delta`(`text_delta`) | `agent_text`(`delta=true`) | 토큰 델타. `DEEPASSIST_STREAM_PARTIAL=1`(기본)일 때 온다. 발송은 `textstream.AgentTextEmitter`가 단독으로 맡고 `DEEPASSIST_STREAM_COALESCE_SEC` 창으로 병합한다. 서브에이전트의 델타는 버린다 |
| `AssistantMessage` text 블록 | `agent_text` | 완결 경로. 델타로 이미 나간 블록은 다시 보내지 않는다(`emit_block`). `<think>` 구간은 `reasoning` 채널로 나눈다(`reasoning.py`) |
| `AssistantMessage` tool_use 블록 | `Agent`/`Task`면 `agent_activity`(start), 그 밖은 발송 없음 | 도구 이름을 로그에 남기고 회수·조회 횟수를 센다. 도구 카드는 아래 위임 handler가 보낸다 |
| 서브에이전트의 `AssistantMessage`·`UserMessage` | `agent_activity`(progress) | `subagent.emit_subagent_progress` |
| `UserMessage` tool_result 블록 | 서브에이전트 호출의 결과면 `agent_activity`(스폰 ack는 progress, 완료는 end) | ack 판정은 `subagent.is_background_ack`. 메인의 도구 실패는 WARNING 로그만 남긴다 |
| 위임 MCP handler(`tools/delegated.py`) | `tool_call_start` → `tool_request` ↔ `tool_result` → `tool_call_update` | 종료 통지 `tool_call_update`(`ok`)는 성공·실패·타임아웃·취소 모든 경로에서 보낸다. 서버가 왕복을 포기하면 bridge가 `tool_cancel`을 보낸다 |
| `tool_result`의 `side_effects` | `modified_file_diff` | `Session.apply_side_effects`가 도구 결과 직후 보낸다 |
| `can_use_tool` 콜백 | `approval_request` ↔ `approval_response`, 무응답이면 `approval_resolved`(거부) | 승인 게이트. `DEEPASSIST_APPROVAL_TOOLS`가 비면(기본) 콜백을 붙이지 않는다(§11.2) |
| `SystemMessage`(`init`) | 발송 없음 | 세션 id를 수집한다. CLI가 로드한 스킬 목록을 로그로 남기고(`_log_cli_skills`), 고른 스킬이 없거나 `tools`에 `ToolSearch`가 있으면 WARNING을 남긴다(`_warn_tool_search`). `session_init`은 SDK와 무관하게 연결 직후 `ws/handler.py`가 보낸다 |
| `system` 서브타입 `task_started`·`task_progress`·`task_notification`·`task_updated` | `agent_activity` | 서브에이전트 라이프사이클(`subagent.note_task_*`). `background_tasks_changed`는 발송 없이 장부 대조에만 쓴다 |
| `SystemMessage`(`api_retry`) | `status_update` | CLI가 LLM 요청을 재시도하는 동안의 안내(`_relay_api_retry`, 오류 상태별 턴당 1회). 재시도는 CLI가 한다 |
| `SystemMessage`(`compact_boundary` · `status`) | `status_update` | CLI가 대화를 압축했다는 사실을 타임라인에 남긴다(`_relay_compaction`). 압축 중(`status: compacting`)은 일시 표시다. 압축은 CLI가 정하고 CLI가 한다(§11.2) |
| `SystemMessage`(`session_state_changed`) | 발송 없음 | CLI의 실행 상태를 `session.cli_state`에 적는다(`_note_cli_state`). `_end_gate`의 1차 근거다(§11.2) |
| CLI `command_lifecycle` 프레임 | `steer_status` | 추가 지시의 상태. `steer.build_tap_transport`가 SDK 파서 앞에서 받고 SDK로 넘기지 않는다. 접수·거절은 `ws/handler.py`가 직접 보낸다 |
| `ResultMessage` | 오류 결과면 `error`, 루프 종료 뒤 `agent_complete` 1회 | 터미널 이후의 후속 결과는 최종 응답을 갱신한다. 실패했거나 본문이 빈 후속 결과는 직전 답변을 유지하고, 모델 실행이 없는 빈 결과(`bookkeeping`)는 세지 않는다(§11.2) |
| 그 밖의 메시지·블록·서브타입 | 발송 없음 | 종류별로 턴당 1회 INFO 로그로 관측한다(§11.1-3) |

- `agent_complete`의 `metrics`에는 `num_turns`만 싣는다. SDK `usage`는 턴 요약 로그에만 쓴다.
- `status_update`는 `api_retry` 밖에도 서브에이전트 완료 대기, 산출물 종합, 중지 안내에 쓴다.
- 세션 기록(`sdk_transcript_*`)과 스킬(`skills_sync*`) 메시지는 SDK 스트림과 무관하게 각 모듈이 보낸다(§4.2).
- 클라 `ws-client.ts`의 타입 선언에는 `protocol.py`에 없는 전신의 타입이 남아 있다. `clarification_request`/`clarification_response` · `phase_enter`/`phase_exit` · `finding_added` · `progress_update` · `config_push`는 서버가 보내지도 받지도 않는다. 클라가 파일 변경 때 보내던 `workspace_event`(전신의 캐시 무효화 신호, 서버는 처리한 적이 없다)는 v1.2.9에서 송신 코드를 지웠다.

---

## 8. Agent SDK `query()` 옵션 구성

옵션 조립은 `orchestrator._build_options()` 한 곳이다. 아래는 그 본문의 뒷부분이다.

```python
opts = dict(
    model=model,
    system_prompt={
        "type": "preset", "preset": "claude_code",
        "append": guide,
    },
    disallowed_tools=disabled_builtins,
    allowed_tools=allowed,
    mcp_servers=mcp_servers,
    permission_mode=config.PERMISSION_MODE,
    skills=config.skills_option(),
    include_partial_messages=config.STREAM_PARTIAL,
    max_buffer_size=config.SDK_MAX_BUFFER_BYTES,
    stderr=session.note_cli_stderr,
    setting_sources=[],
    env=agent_env,
)
opts["cwd"] = session.ensure_agent_cwd()
bundled = sdk_cli.bundled_cli()
if bundled:
    opts["cli_path"] = bundled.path
if session.sdk_session_id:
    opts["resume"] = session.sdk_session_id
plugins = _plugins_option(session)
if plugins is not None:
    opts["plugins"] = plugins
if config.APPROVAL_TOOLS:
    opts["can_use_tool"] = self._make_can_use_tool(session)
hooks = build_hooks(approval_gate=bool(config.APPROVAL_TOOLS), prompt_context=_turn_prompt_context(session))
if hooks is not None:
    opts["hooks"] = hooks
return ClaudeAgentOptions(**opts)
```

| 옵션 | 값의 출처 | 지킬 것 |
|---|---|---|
| `system_prompt` | preset `claude_code`에 `prompts.py`의 `DEEPASSIST_IDENTITY` + `DEEPASSIST_TOOL_GUIDE`와 환경 안내(`env_notes.session_context_note`) · 워크스페이스 `DeepAssist.md`(`project_rules_note`)를 `append`한다(§9.1) | ⚠ `append`는 세션 첫 턴의 것만 모델에 닿는다. CLI는 이어가는 세션(`resume`)에서 첫 턴의 시스템 프롬프트를 기록에서 다시 쓴다(§11.2). 턴마다 달라야 하는 글은 `append`에 두지 않는다 |
| `disallowed_tools` | `config.DISABLED_BUILTINS`(위임 대체 8종 + 서버에서만 도는 8종). `DEEPASSIST_ALLOW_SUBAGENTS=0`이면 서브에이전트 도구도 더한다 | `tools/registry.py`에서 파생한다 |
| `allowed_tools` | 위임 도구(`mcp__deepassist__*`), `mcp__knowledge__rag_search`, 외부 MCP(`mcp__<서버>__*`), 서브에이전트 스폰·회수 도구 | 승인 게이트 대상 도구는 뺀다. 스폰과 회수 도구는 한 세트로 승인한다 |
| `mcp_servers` | `deepassist`(위임) · `knowledge`(서버직접) · `config.MCP_SERVERS`(외부) | — |
| `permission_mode` | `DEEPASSIST_PERMISSION_MODE`(기본 `acceptEdits`) | — |
| `skills` · `plugins` · `setting_sources` | `skills`는 로드된 스킬 중 허용 범위를 고르는 필터다(`DEEPASSIST_SKILLS`, 기본 `all`). 스킬을 고른 턴에만 `plugins=[{"type": "local", "path": …}]`를 싣는다(`_plugins_option`). 경로는 기본 스킬이면 `DEEPASSIST_SKILLS_DIR`, 내 스킬이면 그 연결의 세션 사본이다 | ⚠ `setting_sources=[]`를 지우지 않는다. `skills`를 지정하면 SDK가 `["user","project"]`를 넣어 CLI가 `~/.claude/settings.json`을 읽고, 그 `env` 블록이 `options.env`를 덮어쓴다(실측 2026-08-01). 스킬 없는 턴의 opts에는 `plugins` 키가 없다(ADR-0014) |
| `include_partial_messages` | `DEEPASSIST_STREAM_PARTIAL`(기본 켬) | 운영 규모의 다중 클라 부하는 운영에서 검증됐다(운영자 확인, 2026-11-17 기록). 완화와 되돌리기 경로는 [`progress-streaming.html`](progress-streaming.html) §10에 있다 |
| `max_buffer_size` · `stderr` | `DEEPASSIST_SDK_MAX_BUFFER_BYTES`(기본 8MB) · `Session.note_cli_stderr` | 상한을 올리는 것은 완화다. 판정은 [`docs/observability/sdk-stream-broken.html`](../observability/sdk-stream-broken.html) |
| `env` | `llm/env.py` `build_agent_env()` | `ENABLE_TOOL_SEARCH=false` · `CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS=1` · 모델 별칭 4개(`ANTHROPIC_DEFAULT_{FABLE,OPUS,SONNET,HAIKU}_MODEL`) = 이 턴의 모델 · `CLAUDE_CODE_SUBAGENT_MODEL=inherit` · `CLAUDE_CODE_MODEL_CAPABILITIES=-mid_conv_system` · `CLAUDE_CODE_DISABLE_CRON=1`을 언제나 싣는다 |
| `cwd` | `config.AGENT_CWD`. 모든 세션이 공유하는 고정 경로다 | 클라 경로가 아니다(§11.4) |
| `cli_path` | SDK에 함께 든 CLI(`sdk_cli.bundled_cli()`) | 빼지 않는다. 빠지면 SDK가 PATH의 자동 업데이트 `claude`로 넘어간다 |
| `resume` | 이어가는 세션의 `session.sdk_session_id` | — |
| `session_id` | 새 대화(`resume` 없음)는 서버가 정한 uuid(`Session.reserve_sdk_session`) | CLI 보고 전에 끊겨도 회수할 id를 안다(§11.2) |
| `can_use_tool` · `hooks` | 승인 게이트가 켜진 때의 콜백과 `PreToolUse` keep-alive, 스킬 턴의 추가 맥락(`UserPromptSubmit`의 `additionalContext`). 훅 조립은 `hooks.build_hooks` 한 곳이다 | 실을 것이 없으면 `hooks` 키를 넣지 않는다 |

- `agents=`는 넘기지 않는다. 서브에이전트는 허용·차단 도구로만 통제한다.
- SDK 호출은 `_sdk_query`로만 한다(§11.2). transport는 우리가 만들어 넘긴다 — 추가 지시 채널이 있는 턴은 `steer.build_tap_transport(...)`, 없는 턴과 종합은 `spawn_gate.plain_transport(...)` — 그리고 셋 다 `spawn_gate.gated`로 CLI 생성 차례를 건다(서버 전체 한 번에 하나, 2026-11-28).
- SDK 의존 모듈은 `_build_options()` 안에서 지연 import한다. SDK가 없어도 서버가 부팅돼야 한다.

---

## 9. 충돌 처리

### 9.1 도구 이름·시스템 프롬프트 정합성

MCP 도구는 이름이 항상 `mcp__<server>__<name>`이라 `Bash`·`Edit`가 될 수 없다. `claude_code` 프리셋은 내장 도구 이름을 가리키므로 어긋난다. 프리셋은 유지하고 `append`로 위임 도구의 이름·용도·사용 규칙을 명시한다(`prompts.py`). 프리셋을 교체하면 작업 지침이 통째로 사라진다. 이 지침은 모델과 함께 재평가하는 튜닝 지점이다(§11.3-3).

### 9.2 Edit/Read 의미론 재현

설계 의도는 내장 Edit의 "Read 후 수정" 규약을 위임 도구가 재현하는 것이다. 클라 `edit`는 실행 시점의 파일을 읽어 `old_string`을 대조한다. 턴마다 고친 파일의 전 · 후(`TurnChanges`), diff, 되돌리기(`user_reject_change`)는 클라가 소유한다.

### 9.3 지연 누적

도구 호출마다 서버↔클라 왕복이 생긴다. Agent SDK는 도구 호출이 잦아 지연이 쌓인다. 전신도 같은 특성을 감수했다. 장시간 도구는 `tool_progress` heartbeat로 타임아웃을 연장한다.

---

## 10. 재사용 vs 신규 구현 매핑

가운데 열은 전신 리포 `dev_agent_client`의 경로이고 이 리포에는 없다.

| 영역 | 전신의 위치 | DeepAssist |
|---|---|---|
| webview UI | `g-tas-vscode/webview` | 재사용 → `deepassist-vscode/webview` |
| 클라 도구 실행 | `tool-executor.ts` 등 | 재사용(LSP 제외) → `deepassist-vscode/src/executor/` |
| WebSocket 프로토콜 | `shared/protocol.py` | 재사용 → `deepassist/protocol.py` |
| ws handler·bridge·session | `g_tas_server/ws` | 재구성. 위임 왕복 구도는 계승하고 브리지는 `asyncio.Future` 기반 `AsyncBridge`로 새로 썼다(§11.3-2). 세션은 연결 단위 `Session`이다 |
| RAG / MCP | `g_tas_server/rag`, `mcp` | 이전 → `rag/`(마크다운 문서 전용)를 서버직접 MCP 도구로 래핑. 외부 MCP는 `DEEPASSIST_MCP_SERVERS` |
| 에이전트 엔진 | `agent/deepassist_agent.py` · `pipelines/` | 폐기 → Claude Agent SDK |
| 도구 레지스트리 | `tools/_ALL_TOOLS` | 재구성 → `tools/registry.py`(위임·서버직접 SDK MCP 도구) |
| 오케스트레이션 | (에이전트 내부) | 신규 → `orchestrator.py` |
| LLM 호출 | `llm_providers.py` | LiteLLM 프록시로 대체. 프로바이더 메타는 `llm/` |

---

## 11. 검증·리스크 항목 — 외부 계약 가정

이 절은 문서로 확정할 수 없고 실제로 돌려 봐야 아는 것의 목록이다. 대상은 **우리가 소유하지 않은 계약**이다. Claude Agent SDK의 메시지 클래스·옵션 kwarg·`@tool` 스키마, Claude Code CLI의 프레임과 파일 배치 규칙, LiteLLM의 헤더 처리, 재사용 확장의 실패 문구가 여기 든다. 우리 코드 안의 계약(`protocol.py` 필드명, `registry.py` 도구 목록)은 SSOT를 고치면 끝나므로 대상이 아니다.

코드에는 `⚠ 검증(§11)` 또는 `§11 미검증`(일부는 `§11-미검증`)으로 표시한다. 함수 본문에는 주석을 두지 않으므로 마커는 모듈 머리말, docstring, 스코프 `CLAUDE.md`에 있다. 마커 수는 문서에 고정하지 않고 아래 명령으로 확인한다.

```bash
grep -rnE '⚠ 검증\(§11\)|§11[ -]미검증' deepassist deepassist-vscode/src rag tests
```

⚠ 코드의 `§11`은 아래 번호 항목을 가리키는 포인터가 아니라 "이것은 외부 계약 가정이다"라는 분류 라벨이다. 가정의 인벤토리는 §11.2다.

### 11.1 §11 항목을 다루는 규칙

1. **방어적으로 접근한다.** `isinstance` 대신 `type(msg).__name__`을 쓰고, 필드는 `getattr(…, default)`로 읽고, 블록은 클래스명과 `.type`을 둘 다 본다(`orchestrator._translate`). SDK가 클래스를 옮기거나 필드명을 바꿔도 조용히 죽지 않게 하기 위함이다.
2. **가정에는 마커를 남긴다.** 함수 밖(모듈 머리말·docstring)과 §11.2 표에 심볼 이름으로 적는다. 마커 없는 가정은 다음 사람에게 확정된 계약으로 읽힌다.
3. **틀렸을 때 조용히 넘어가지 않는다.** 제어흐름은 그대로 두고 경고로 관측한다. 예상 밖 `ResultMessage.subtype`은 WARNING만 남기고 종료 처리를 유지한다. 종료를 subtype으로 게이팅하면 턴이 끝나지 않는 freeze가 재발한다. 삼켜서 조용하게 만드는 것은 루트 `CLAUDE.md`의 최우선 원칙(회피·은폐 금지) 위반이다.
4. **해소는 실측이나 테스트 고정으로만 한다.** `tests/conftest.py`의 SDK 스텁은 import를 통과시키는 용도다. 그 위에서 `@tool` 스키마를 검증했다고 하면 가짜 통과다. 해소한 가정은 §11.4로 옮기고 코드 마커를 지운다.
5. **미검증 가정 위에 강제를 쌓지 않는다.** 프롬프트로 특정 인자를 강제했다가 그 인자가 실재하지 않아 도구 호출이 통째로 실패한 전례가 있다(`memory/trouble_shootings/orchestration.md`). 방어는 하되 강요하지 않는다.

### 11.2 현재 열려 있는 가정 (코드 마커 인벤토리)

가정 하나를 한 행에 적는다. 2026-11-09의 종료 판정 재설계가 기대는 가정은 "CLI 실행 상태", "빈 결과", "스트림 종료" 세 행이다. 그 경위는 `memory/trouble_shootings/orchestration.md`의 2026-11-09 두 항목에 있다.

| 분류 | 가정 | 심볼 | 깨지면 | 안전망 |
|---|---|---|---|---|
| **SDK 메시지** | `ResultMessage`에는 `parent_tool_use_id`가 없다 | `_translate`의 ResultMessage 분기 | 서브에이전트의 결과를 메인 턴의 종료로 오인한다 | 필드가 있으면 무시한다. 없어도 `_end_gate`가 입력만 닫고 스트림은 SDK가 닫으므로("스트림 종료" 행) 후속 결과가 최종 답변을 갱신한다 |
| | 종결 `subtype`은 `success`·`error_max_turns`·`error_during_execution`이다 | `_TERMINAL_RESULT_SUBTYPES` | 종료 판정이 흔들린다 | 예상 밖 값은 WARNING만 남기고 종료 처리를 유지한다 |
| | **빈 결과.** 병렬 서브에이전트의 완료 알림이 한 번의 모델 호출로 묶이면 CLI가 묶인 알림마다 빈 `ResultMessage`(`num_turns=0`, `result=""`, `origin={"kind": "task-notification"}`)를 후속 답변보다 먼저 낸다. `origin` 필드는 SDK 0.2.174에 있고 사용자 프롬프트면 `None`이다(CLI 2.1.310 실측) | `_translate`의 `bookkeeping` · `run()` · `_result_origin` · `subagent.notifications_integrated` | 빈 결과를 후속 답변으로 세면 게이트가 일찍 풀려 추가 지시 창이 일찍 닫히고, 알림 반영 판정이 틀려 서버 수집분 보강을 건너뛴다 | 성공이고 `num_turns == 0`이며 본문이 빈 후속 결과는 세지 않는다. `origin`은 판정에 쓰지 않고 로그에만 남긴다. 알림 반영은 `last_answer_at >= last_notification_at and last_answer_at > last_unadopted_at`으로만 판정한다. 모델 발화 전의 빈 결과도 턴 종료로 보지 않는다. `tests/test_cli_session_state.py` · `tools/harness/subagent_parallel.py` |
| | **CLI 실행 상태.** `system/session_state_changed` 프레임은 `data.state`(`running`·`idle`·`requires_action`)를 싣고 `CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS=1`일 때만 호출자 스트림에 온다. SDK는 같은 프레임을 `sdk_host_only`로 받아 숨긴다. `idle`은 진행 중 턴, 살아 있는 서브에이전트, 밀린 완료 알림이 모두 없다는 CLI의 판정이다. CLI 2.1.310에서 `idle`은 마지막 ResultMessage 뒤에 온다 | `llm/env.py` 머리말 · `_note_cli_state` · `_end_gate` | 프레임이 오지 않으면 게이트가 장부(`followup`)로만 판정한다. `idle`이 일찍 오면 추가 지시 창이 일찍 닫힌다. 끝내 오지 않으면 게이트가 무활동 상한까지 열린다 | 상태 문자열이 아니면 무시한다. 백그라운드 일이 있던 턴(`turn_agents_spawned or turn_notifications`)에서만 판정에 쓰고 정확히 `running`일 때만 붙잡는다. `idle`이어도 메인 답변의 ResultMessage가 아직이면(`answer_open`) 기다린다. 장부에 서브에이전트가 남아 있으면 장부를 따른다. `running` 무활동이 `_CLI_RUNNING_IDLE_SECONDS`(600s)를 넘으면 WARNING을 남기고 게이트를 푼다. `tests/test_cli_session_state.py` |
| | **스트림 종료.** 입력이 끝나면 SDK가 CLI 실행 종료를 기다려 stdin을 닫고 CLI가 스스로 끝나 스트림이 닫힌다. SDK 0.2.174 `Query.stream_input` → `wait_for_result_and_end_input`이 `idle`을 기다리고, 상태를 내지 않는 CLI면 자체 태스크 장부(상한 600초)를 쓴다. 오류 결과 뒤에는 CLI가 0이 아닌 코드로 끝나고 SDK가 `ResultError`(`ProcessError` 하위)를 던진다. 오류 결과 뒤에 다른 프레임이 끼면 맨 `ProcessError`(종료 코드 1)가 된다 | `_SETTLE_STREAM_SECONDS` 머리말 · `run()`의 `settling_since` · `_is_reported_result_error` · `steer.is_lifecycle_frame` | SDK가 스트림을 닫지 않으면 게이트가 풀린 턴이 무활동 상한까지 열린다. 예외의 이름이나 조건이 바뀌면 이미 전한 오류가 `error`로 두 번 보이거나 정상 종료가 오류로 보인다 | 게이트는 입력만 닫고 `aclose()`하지 않는다. 그래서 게이트 판정이 틀려도 결과를 잃지 않는다(`subagent_parallel.py --fault all`: 게이트 해제가 곧 종료이던 코드 5/5 실패, 현재 72/72 통과). 해제 뒤 무활동이 `_SETTLE_STREAM_SECONDS`(600s)를 넘으면 WARNING + `aclose()`(exit `settle_timeout`). drain 예산은 그대로 적용한다. 스트림 끝의 예외는 마지막 결과가 실패이고 이름이 `ResultError`이거나 종료 코드 1의 `ProcessError`일 때만 부산물로 보고 stderr 꼬리를 남긴다. `tests/test_cli_session_state.py`(`TestNaturalStreamEnd`) · `tests/test_subagent_notifications.py` |
| | 세션 id는 `session_id` 속성에 있다. init `SystemMessage`에는 속성이 없고 `data["session_id"]`에만 있다(SDK 0.2.174) | `_translate` 상단과 docstring | 트랜스크립트 회수와 `resume`이 실패한다. 첫 토큰 전에 끊기면 기록이 서버에 남는다 | 메시지 종류와 무관하게 상단에서 수집하고 init의 `data`도 읽는다. init의 id는 resume 대상이 비었을 때만 채운다. init 전에 끊기는 경우는 새 대화의 id를 서버가 미리 정해 막는다(`reserve_sdk_session`) |
| | CLI는 MCP 도구를 쓴 실행마다 `<캐시>/claude-cli-nodejs/<cwd 슬러그>/mcp-logs-<서버>/*.jsonl`을 남기고(줄마다 `sessionId` — 첫 줄이 그 실행의 세션 id다. 새 대화 `--session-id` · 이어가기 `--resume` · 위임 MCP · 외부 stdio MCP 모두) 우리 설정에서는 스스로 지우지 않는다. 슬러그는 `project_key_for_directory`와 같다 | `cli_cache.py` 머리말 | 서버 디스크에 무기한 쌓인다 | 연결 종료 때 그 세션 id · 그 연결 구간(수정 시각)의 것 · 기동 때 이 슬러그의 전부를 지운다. 어긋나면 기동까지 남길 뿐 남의 파일은 지우지 않는다. SDK 0.2.174 · CLI 2.1.310 실측 |
| | init `SystemMessage`의 `data` 키는 `skills`·`slash_commands`·`plugins`·`tools`·`claude_code_version`이다. `tools`에 `ToolSearch`가 있으면 MCP 도구 지연 로딩이 켜진 것이다 | `_log_cli_skills` · `_warn_tool_search` | 스킬 로드 대조와 지연 로딩 감지가 빗나간다 | 형태가 다르면 그 사실을 로그로 남긴다. `ToolSearch`가 있으면 WARNING. SDK 0.2.165·CLI 2.1.294, CLI 2.1.303·2.1.310 실측 |
| | `system/api_retry`의 필드는 `attempt`·`max_retries`·`retry_delay_ms`·`error_status`·`error`다 | `_relay_api_retry` | 재시도 안내가 빈약해진다 | 아는 필드만 싣는다. CLI 2.1.310 번들 기준 |
| | `ToolResult.content`의 형태는 SDK 버전마다 다르다 | `subagent._stringify_tool_result` | 도구 결과 직렬화가 실패한다 | 문자열·리스트·dict·블록 객체를 모두 처리한다. 블록 객체는 값의 참·거짓이 아니라 `hasattr`로 판정한다. 빈 `TextBlock`은 falsy라 repr이 답변에 실린다 |
| | `include_partial_messages=True`일 때 오는 `StreamEvent`의 구조와 종류 | `_translate`의 StreamEvent 분기 | 델타가 화면에 뜨지 않거나 완결본과 겹쳐 두 번 보인다 | 미분류 이벤트·델타 종류를 턴당 1회 INFO로 관측한다. 중복은 "델타로 나간 블록은 완결본에서 다시 보내지 않는다"가 흡수한다. 실측 순서는 델타 → `content_block_stop` → 완결 `AssistantMessage` → 메시지 경계다. `AgentTextEmitter.message_done()`이 완결 블록보다 먼저 불리면 중복 억제가 풀린다(`tests/test_text_stream.py`). 되돌리기는 `DEEPASSIST_STREAM_PARTIAL=0` |
| | `ResultMessage.usage`가 마지막 요청의 입력인지 턴 누적인지 확정하지 못했다 | `turn_summary._USAGE_FIELDS` · `_usage_get` | 컨텍스트 창 점유를 과대·과소평가한다 | 숫자만 로그로 남기고 이 값에는 임계 경고를 붙이지 않는다. 점유 안내는 아래 요청 단위 usage로 한다 |
| | 요청 단위 usage는 스트림 이벤트 `message_start.message.usage` · `message_delta.usage`와 `AssistantMessage.usage`에 온다. 게이트웨이에 따라 입력 토큰이 `message_delta`에만 실린다. 서브에이전트의 스트림 이벤트는 호출자에게 오지 않고 `AssistantMessage`는 `parent_tool_use_id`와 함께 온다 | `orchestrator._note_context_usage` | 점유 안내(창의 85%)가 나가지 않거나, 서브에이전트의 점유가 메인 대화의 것으로 섞인다 | 같은 요청의 값 중 최댓값만 쓴다. 읽지 못하면 안내 없이 턴 요약의 `컨텍스트` 조각이 빈다. CLI 2.1.309 · `tools/harness/context_overflow.py`(`--usage-at delta`, P2) · 실제 LiteLLM 1.109.1 경유는 `context_gateway.py` |
| | `system/compact_boundary`의 `data.compact_metadata`에 `trigger`·`pre_tokens`·`post_tokens`·`duration_ms`가 있다. `system/status`의 `status`는 `requesting`·`compacting`·`null`이다. 서브에이전트의 압축은 이 프레임을 내지 않는다 | `orchestrator._relay_compaction` · `_relay_cli_status` | 압축 알림에 숫자가 빠지거나 알림이 나가지 않는다 | 형태가 다르면 숫자 없이 사실만 알린다. 모르는 `status` 값은 턴당 1회 INFO. CLI 2.1.309 실측 |
| | in-process MCP 결과의 `{"type": "image", "data", "mimeType"}`는 SDK가 그대로 CLI에 넘기고, CLI가 Messages API 이미지 블록으로 바꾼다. CLI는 긴 변을 2000px로 줄이고 약 0.25~0.5MB를 넘는 이미지를 JPEG로 다시 인코딩하며, 틀린 `media_type`을 고치고, 이미지 뒤에 `[Image: source: <서버 tool-results 경로>]`를 붙여 원본을 그 경로에 저장한다. 세션 기록의 그 줄에는 리사이즈본이 두 번 들어간다 | `tools/delegated._image_block` · `_spool_image_result` · `config._fit_image_bytes` | 이미지가 모델에 가지 않거나, 기록 한 줄이 상한을 넘어 동기화가 멈추거나, 모델이 스풀 경로를 다시 읽어 깨진 텍스트가 컨텍스트에 든다 | CLI 2.1.309 실측(`tools/harness/image_phase0.py`). 스풀 이미지는 텍스트로 읽지 않는다(D13). CLI를 올리면 하네스를 다시 돌린다 |
| | CLI는 대화 기록의 이미지를 **매 요청 다시 싣는다**(압축 뒤에는 요약으로 바뀐다). 세션 기록 파일은 공백 없는 JSON이라 이미지 블록 줄에 `"type":"image"`가 그대로 있다 | `orchestrator._image_model_error` · `transcript_restore.write_chunk`(`Upload.images`) | 대화 도중 비전 미지원 모델로 바꾼 턴의 안내가 나가지 않거나, 복원한 대화의 이미지를 세지 못한다 | CLI 2.1.309 실측(`image_e2e.py` S1 · `vscode_image_e2e.py` H — 복원한 실제 기록에서 이미지 줄 3개). 직렬화 형식이 바뀌면 많게 · 적게 셀 수 있다(안내는 실제 400이 났을 때만 나간다) |
| | LiteLLM은 도구 결과의 이미지를 업스트림 형식으로 바꿀 때 **도구 결과 뒤의 user 메시지**로 옮긴다(chat completions `image_url` · Responses API `input_image`) | 리포 밖 | 업스트림이 그 형태를 받지 않으면 이미지 턴이 400으로 끝난다 | LiteLLM 1.109.1 실측(`image_phase0.py --litellm`). 운영 LiteLLM · vLLM의 수용은 운영에서 확인한다 |
| | CLI는 `CLAUDE_CODE_MAX_CONTEXT_TOKENS`를 `claude-`로 시작하지 않는 모델명의 컨텍스트 창으로 쓰고, 창 − 약 33k에서 압축한다. 초과 오류 문구에 `prompt is too long`이 있어야 반응형 압축이 발동한다 | `llm/env.build_agent_env` · `tools/litellm/ptl_hook.py` | 노브가 무시되어 압축 전에 400이 나거나, 초과가 회복되지 않는다 | `ResultMessage.model_usage`의 `contextWindow`가 노브와 같은지 하네스가 대조한다(`context_overflow.py` M1·M2·J2). CLI를 올리면 다시 돌린다 |
| **SDK 옵션·패키지** | `ClaudeAgentOptions`의 kwarg `max_buffer_size`·`stderr`·`plugins`(`{"type": "local", "path"}`, CLI `--plugin-dir`)가 있다 | `config.SDK_MAX_BUFFER_BYTES` · `_build_options` · `skills.py`의 필드 확인 | kwarg가 사라지면 `_build_options`가 TypeError를 낸다. `plugins`가 무시되면 슬래시가 평문으로 모델에 간다 | dataclass 생성자라 조용히 무시되지 않는다. 기동 때 `plugins` 필드가 없으면 스킬 기능을 끈다(`build_catalog`). init의 로드 목록과 대조해 WARNING. stderr가 한 줄도 없으면 그 사실을 남긴다 |
| | 동봉 CLI의 버전은 설치된 SDK 패키지 안 `_cli_version.py`의 `__cli_version__`에 있다. CLI 실행 파일은 `_bundled/` 아래에 있다 | `sdk_cli.py` 머리말 · `bundled_cli` | 동봉 CLI를 판독하지 못한다 | SDK 0.2.160·0.2.165·0.2.173·0.2.174 sdist에서 확인. 없으면 기동 ERROR와 `/api/health`의 `cli.bundled=false` |
| | 공개 `query()`는 `aclose()`돼도 안쪽 `process_query`를 닫지 않는다(PEP 533). 우회에 private `claude_agent_sdk._internal.client.InternalClient`를 쓴다 | `orchestrator._sdk_query` | `agent_complete`와 `Session.release()`가 CLI 종료보다 먼저 돌아, 회수 뒤 CLI가 기록 파일을 다시 쓴다(2026-10-23 실측 10/10) | `_sdk_query`가 안쪽까지 닫아 CLI 종료를 기다린다. `InternalClient`가 없으면 공개 `query()`로 폴백하고 기동 WARNING을 남긴다. `tests/test_sdk_query_close.py`의 특성 테스트가 실패하면 SDK가 고친 것이다 |
| | private `SubprocessCLITransport(prompt, options)` 생성자가 있고 `read_messages()`가 dict를 yield한다. CLI `command_lifecycle` 프레임은 SDK 파서가 버린다 | `steer.build_tap_transport` | 추가 지시 상태가 갱신되지 않는다 | 첫 `AssistantMessage`까지 lifecycle이 오지 않으면 `SteerChannel.mark_unsupported`가 WARNING을 남기고 채널을 닫는다. 0.2.160 소스 기준 · `tools/harness/steer_phase0.py` |
| | `InternalClient._process_query_inner`는 transport를 받으면 그것을 쓰고 `transport.connect()`를 **정리 블록 밖에서** 부른다. `connect()`는 CLI 생성(`anyio.open_process`, uvloop `uv_spawn` — 자식 exec까지 루프 스레드에서 동기 대기)을 한 번 한다. SDK가 스스로 만들 때의 옵션 조정은 private `_configure_can_use_tool`이다. 버전 확인은 서버 프로세스 환경 `CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK`로 끈다 | `spawn_gate` · `config._skip_sdk_version_probe` | 게이트가 생성 하나를 감싸지 못해 동시 턴의 생성이 다시 한 바퀴에 몰리거나, 승인 콜백의 stdio가 빠진다 | `tests/test_spawn_gate.py`(옵션 조정은 실물 SDK 하위 프로세스) · 실측 `multi_tab_concurrency.py --strace`. SDK 0.2.174 소스 기준 |
| | 훅 콜백의 시그니처는 `(input_data, tool_use_id, context)`다. `UserPromptSubmit`의 `additionalContext`는 슬래시 디스패치를 깨지 않고 그 턴의 메시지에 실린다. CLI는 이어가는 세션에서 첫 턴의 시스템 프롬프트를 기록에서 다시 쓴다 | `hooks.py` 머리말 | 복원 뒤 중단 안내가 모델에 닿지 않아 모델이 상태 확인 없이 같은 수정을 다시 적용한다 | SDK 0.2.165 · CLI 2.1.294 실측(새 세션 · resume · 스트리밍 입력). 조립 형태는 `tests/test_sdk_hooks.py`가 고정한다 |
| | `can_use_tool` 콜백의 시그니처와 반환 타입. 콜백이 불리려면 스트리밍 입력, `PreToolUse` keep-alive 훅, 대상 도구의 `allowed_tools` 제외가 함께 필요하다 | `_make_can_use_tool` · `hooks.keepalive_pre_tool_use` · `_as_user_stream` | 게이트가 동작하지 않거나 턴 전체가 실패한다 | 기본 비활성이다. 2026-10-11 CLI 2.1.294 · SDK 0.2.165로 세 조건에서 승인·거부·무응답(`approval_resolved`)을 확인했다. ⚠ 네 번째 조건 — 우리가 만든 transport도 SDK의 `_configure_can_use_tool`을 거쳐야 CLI에 `--permission-prompt-tool stdio`가 간다(`spawn_gate.transport_options`). 추가 지시 켬 경로는 2026-10-23~11-28 이것이 빠져 승인 요청 없이 CLI가 거부했다. 2026-11-28 CLI 2.1.310 · SDK 0.2.174 재실측 `tools/harness/approval_e2e.py` 174/174(read · write · bash · edit · web_search · web_fetch) · 실제 VSCode V17 59/59. 요청 payload는 `approval_request_payload`다. SDK·CLI를 올리면 다시 확인한다 |
| **`@tool` 스키마** | 단순 dict 스키마를 SDK가 모든 키 required로 펼친다(`_build_schema`) | `tools/registry.py` `_optional_path_schema` | 선택 인자를 생략한 정상 호출이 `'path' is a required property`로 거부된다(실측 2026-08-07) | 선택 인자가 있는 도구는 JSON Schema를 직접 쓴다. `tests/test_tool_schema.py`가 required 목록을 값으로 고정한다 |
| **서브에이전트** | 스폰·회수 도구명은 `Task*`와 `Agent*` 두 계열이다(v2.1.63 개명). `Agent` tool_use의 `input` 키도 확정하지 못했다 | `subagent._SUBAGENT_TOOL_NAMES` · `_SUBAGENT_HARVEST_TOOLS` · `subagent_label` | 회수 도구가 승인되지 않아 모델이 결과를 읽지 못하고 예고문으로 턴을 끝낸다 | 양쪽 이름을 모두 등재한다(없는 이름은 무해하다). 스폰·조회·수확·중단을 한 세트로 승인한다 |
| | 백그라운드 스폰은 완료를 ToolResult로 보고하지 않고 ack만 준다. ack 본문은 "Async agent launched …"로 시작한다. CLI 2.1.310의 ack는 1044자다 | `subagent.is_background_ack` · `_BG_ACK_PREFIXES` · `_BG_ACK_HINTS` · `_SUBAGENT_ACK_SECONDS` | ack를 완료로 세면 에이전트가 도는 중에 게이트가 풀린다 | ack 근거는 셋이고 하나라도 맞으면 ack다: `task_started`의 백그라운드 바인딩, CLI 문구(접두로 시작하거나 짧은 본문에 확인 문구), 소요시간. 완료는 `task_notification`으로 받는다(`note_task_terminal`). 놓친 항목은 `reconcile_missing_agents`가 유예 뒤 마감한다. `tests/test_subagent_ack_detection.py` |
| | 턴 종료 통지 뒤에도 SDK가 살아 도구를 부를 수 있다 | `tools/delegated._delegate`의 `turn_done` 가드 · `subagent.begin_subagent` | 아무도 읽지 않을 작업이 사용자 PC에서 계속 돈다 | 턴 종료 뒤의 위임 요청은 서버에서 차단하고, 스폰 관측은 WARNING으로 남긴다 |
| | **모델 별칭.** 서브에이전트의 `model`(`sonnet`·`opus`·`haiku`·`fable`)과 에이전트 정의의 `model`은 `ANTHROPIC_DEFAULT_{FABLE,OPUS,SONNET,HAIKU}_MODEL`로 풀리고, 비어 있으면 내장 Anthropic id(CLI 2.1.310: `claude-haiku-5-5` 등)가 된다. `CLAUDE_CODE_SUBAGENT_MODEL`이 서브에이전트 기본 모델이다(`inherit` = 메인과 같음) | `llm/env.py` `MODEL_ALIAS_ENV` · `build_agent_env` | 서브에이전트가 게이트웨이에 없는 모델을 불러 400으로 즉시 실패한다(2026-11-10 운영) | `tests/test_agent_env.py` · 하네스 `subagent_parallel.py` `strict=1`(모르는 모델 400) — CLI를 올리면 `smodel=haiku`·`sonnet`·`opus`·`fable`로 다시 잰다 |
| | **완료 알림의 전달 형태.** 메인이 일하는 도중 끝난 서브에이전트의 알림은 다음 모델 요청에 끼워 넣어지고(후속 턴 없음), 모르는 모델명에서 CLI 기본 형태는 대화 중간 `role: "system"`이다. `CLAUDE_CODE_MODEL_CAPABILITIES=-mid_conv_system`이면 `user` 메시지의 `<system-reminder>`로 간다. CLI는 400·422 거절 때만 스스로 끈다(CLI 2.1.294·2.1.310 번들 확인) | `llm/env.py` `MODEL_CAPABILITIES` · `orchestrator.run`의 "예고문 길이" WARNING | 그 메시지를 못 보는 백엔드에서 턴이 "기다리는 중"으로 끝나고, 시각 비교(`notifications_integrated`)는 반영으로 본다 | `tests/test_agent_env.py` · `test_cli_session_state.py` `TestPlaceholderAfterNotificationsIsFlagged` · 하네스 `waves=… extra=1 sysblind=1`. ⚠ 운영 GLM이 중간 `system`을 실제로 못 보는지는 미확인(정황) |
| | 서브에이전트가 시스템 프롬프트의 도구 지침을 받는지 확인하지 못했다 | `prompts.py` 머리말 · `tools/registry.py` · `delegated._read_continuation_hint` | 서브에이전트가 범위 인자와 이어 읽기 규칙을 모른다 | 닿아야 하는 내용은 도구 설명과 도구 결과에도 둔다 |
| **CLI 파일 배치** | 설정 디렉토리의 기본값은 `join(homedir(), ".claude")`다 | `config.CLAUDE_CONFIG_DIR` | 트랜스크립트와 스풀 회수가 조용히 빗나간다 | 회수 0건이 이어지면 여기부터 의심한다. `CLAUDE_CONFIG_DIR`는 노브를 두지 않고 import 시점에 상속값을 제거한다 |
| | `projects/<cwd 슬러그>`의 슬러그 생성 규칙 | `Session.transcript_paths` · `deepassist/ws/CLAUDE.md` · `transcript_restore.project_dir` | 회수나 복원 경로가 빗나간다 | 회수는 슬러그를 재구성하지 않고 세션 id(uuid)로 찾아 지운다. 복원은 SDK 공개 함수 `project_key_for_directory`로 계산한다 |
| | 트랜스크립트 jsonl의 서브에이전트 레이아웃은 셋이다: ① 자기 세션 파일 ② 부모 파일에 `isSidechain: true`로 혼재 ③ `<메인sid>/subagents/agent-<taskId>.jsonl`(CLI 2.1.27x) | `transcript._read_transcript_outputs` · `harvest_from_transcripts` | 산출물 디스크 폴백이 0건이거나 같은 산출물이 두 번 실린다 | 세 레이아웃을 모두 읽고 0건이면 WARNING. `tasks/<taskId>.output`은 ③의 심링크라 따로 읽지 않는다. ②는 ①이 0건일 때만 본다 |
| | 세션 id가 실려 오는 키는 `sessionId`·`session_id`·`agentSessionId`·`agent_session_id`이고 id 형식은 확정하지 못했다 | `transcript._SID_KEYS` · `_looks_like_sid` | 서브에이전트 트랜스크립트가 회수 대상에서 빠진다 | 후보 넷을 모두 스캔하고 최소 형태만 거른다. 깊이 상한으로 폭주를 막는다 |
| **클라 계약** | `config.CLIENT_TOOL_NAME`의 값이 확장 `tool-executor`의 `case` 이름과 같다 | `config.py` · `tools/registry.py` | 도구가 통째로 실패한다 | `registry.py`가 SSOT다. 확장을 고치면 version을 올린다 |
| | Windows 영문 로케일의 실패 문구(`is not recognized as …`) | `tool-executor.ts` `EXIT1_FAILURE_SIGNATURES` | `exit 1` 분류에서 빠진다 | 매치하지 않으면 종전 동작(success)을 유지한다 |
| | 확장 설치 CLI를 후보 세 계열(`process.execPath` → `appRoot` 유추 → `PATH`)로 찾을 수 있다 | `update/installer.ts` `resolveCodeCli` | 자동 설치가 수동 설치 안내로 떨어진다 | 실행 중인 VSCode 자신(`execPath`)을 최우선 후보로 둔다. 후보는 절대 경로만 쓴다(상대 경로는 cwd의 같은 이름 파일을 실행한다). 못 찾으면 파일을 남기고 안내한다 |
| | Windows의 `code.cmd`는 셸을 거쳐야 spawn된다(Node CVE-2024-27980 이후) | `update/installer.ts` `buildCliSpawn` | Windows에서만 CLI 폴백이 죽는다 | 플랫폼을 인자로 받는 순수 함수로 떼어 양쪽을 테스트로 고정한다. 실기능 점검은 `docs/ops/client-update-test.html` |
| | `VSCODE_CLI_TEST_NO_GALLERY=1`이 CLI의 갤러리 접근을 줄인다 | `update/installer.ts` `installViaCli` | 없어도 동작해야 한다 | 판정은 종료 코드로만 한다 |
| | 창의 프로필은 `<사용자 데이터>/User/globalStorage/storage.json`의 `profileAssociations.workspaces[<워크스페이스 URI>]`(기본 `__default__profile__`)에, id와 이름의 짝은 같은 파일의 `userDataProfiles`(`[{location, name}]`)에 있다. 확장의 `globalStorageUri`는 프로필과 무관하게 `User/globalStorage/<확장 id>`다(VSCode 1.148 Linux 실측) | `update/cli-target.ts` `resolveCliTarget` · `readWorkspaceProfile` | 기본이 아닌 프로필의 창이 CLI로 업데이트되지 않는다 | 짝을 못 찾으면 CLI로 깔지 않고 수동 설치 안내로 간다(기본 프로필에 깔면 거짓 "설치 완료"다). 다시 로드한 창의 버전 대조(`update-notice.checkAppliedAfterReload`)가 남은 경우를 드러낸다. 실측 `tools/harness/vscode_upgrade_e2e.py --layout profile` |
| **LiteLLM** | Anthropic 고유 필드(`cache_control`·`count_tokens`)를 vLLM/OpenAI로 변환하거나 패스스루한다 | §11.3-1 | 미확인 | 기본 `/v1/messages` 왕복은 실배포로 확인했다 |
| | `byok`는 `forward_llm_provider_auth_headers: true`(LiteLLM v1.82+)를 전제로 한다 | `llm/env.py` · ADR-0002 | 연결 테스트는 통과하는데 에이전트만 인증에 실패한다. 양쪽 로그에 흔적이 없다 | ⚠ 연결 테스트로는 잡히지 않는다. 두 경로가 겹치지 않기 때문이다. `litellm.config.sample.yaml`을 복사해 쓴다 |
| **모델 행동** | 위임 도구만 남겼을 때의 도구 선택 품질과 장기 스태미나(§11.3-3·4) | `prompts.py` | 없는 경로 반복 시도, 실패 후 포기, 회수 누락 | 도구 결과 본문에 서버 안내를 주입하고 턴 종료 요약이 경고한다 |

### 11.3 설계 시점 4항목의 현재 상태

> ⚠ 번호를 유지한다. `prompts.py`가 "§11 검증 항목 3"을 참조한다.

1. **LiteLLM `/v1/messages` 호환** — 부분 해소. 기본 왕복은 실배포 운용으로 확인했다. `cache_control`·`count_tokens`의 개별 패스스루는 확인하지 않았다. 설계 시점에 없던 전제 둘이 드러났다: `forward_llm_provider_auth_headers: true`(byok 필수)와 타임아웃 정합(`request_timeout` = `DEEPASSIST_TOOL_MAX_TIMEOUT`). 둘 다 리포 밖 `config.yaml` 소관이고 견본은 `litellm.config.sample.yaml`이다.
2. **위임 MCP handler ↔ bridge 연동** — 해소. `ws/bridge.py`의 `AsyncBridge.request()`가 세션 스코프 매칭을 한다. 설계 시점 가정보다 조건이 하나 더 있었다. SDK가 handler를 WSHandler와 다른 이벤트 루프·스레드에서 부를 수 있어, Future와 소유 루프를 쌍으로 기록하고 `call_soon_threadsafe`로 완료시킨다. 동기화 객체도 `threading.Lock`이어야 한다. 취소 경로에는 전용 `send_soon`이 있다. 취소 중에는 `await send()`가 되튕기기 때문이다.
3. **내장 도구 비활성화 후 도구 선택 품질** — 미해소(상시 항목). 모델이나 프롬프트가 바뀔 때마다 재평가한다. 튜닝 지점은 `prompts.py`(§9.1)이고 관측 수단은 턴 종료 요약의 barren 판정이다([`docs/observability/turn-summary-barren.html`](../observability/turn-summary-barren.html)).
4. **모델 능력** — 부분 해소. 도구 호출은 동작한다. 장기 스태미나의 한계는 반복되는 실패 형태로 드러났다: 스폰만 하고 회수하지 않음, 도구 1회 실패 후 포기, 없는 경로 반복 시도, `exit 127`을 같은 명령으로 재시도. 서버측 안내 주입과 수집 안전망으로 대응한다(§11.2 "모델 행동"). 모델을 바꾸면 전부 재평가한다.

### 11.4 해소된 가정 (기록 — 되살리지 말 것)

- **"터미널 `ResultMessage` 이후 CLI는 도구 결과를 쓸 수 없으므로 서브에이전트를 기다리지 않는다"** → 옛 SDK의 동작이었다. 옛 SDK는 첫 result에서 stdin을 닫았다. SDK 0.2.127+는 in-flight 태스크가 없을 때까지 stdin을 열어 두고(claude-agent-sdk #1088), 서브에이전트 완료는 `task_notification`으로 모델을 다시 깨운다(실측 2026-09-16, CLI 2.1.272). 그래서 `_end_gate`가 서브에이전트와 그 뒤의 후속 답변을 기다린다. 현재의 판정 근거는 §11.2의 "CLI 실행 상태"·"스트림 종료" 행이다. ⚠ 첫 ResultMessage에서 프로세스를 닫는 방향으로 되돌리면 "완료 알림을 영원히 기다림"이 재발한다. `requirements.txt`의 고정 버전과 `subagent._SDK_MIN_FOR_BG_NOTIFICATIONS`가 한 세트다(`tests/test_sdk_version_gate.py`).
- **"내장 설치 명령(`workbench.extensions.installExtension`)은 파일 `Uri`를 주면 네트워크 없이 동작한다"** → 거짓이다(2026-08-27 폐쇄망 실사고). 파일을 줘도 확장 갤러리에 붙어 `No Servers`로 거부된다. 폐쇄망 전제는 모든 경로에서 확인해야 한다. 대응은 CLI 폴백이다(ADR-0008 · `memory/trouble_shootings/vscode-client.md`).
- **"`AGENT_CWD`를 세션별로 쪼개야 한다"**(`[L-3]`) → 틀렸다. SDK는 cwd에 아무것도 쓰지 않는다. 쪼개면 접속 1회당 `projects/` 디렉토리가 하나씩 영구히 생긴다. 고정 경로로 되돌렸다.
- **"cwd 쪽에는 아무것도 쌓이지 않는다"**(`[L-4]`) → 부분적으로 틀렸다. CLI가 큰 도구 결과를 `projects/<슬러그>/<세션id>/tool-results/`에 spool하고 그 서버 경로를 모델에게 노출한다. `delegated._is_server_spool_path`가 그 경우만 위임을 우회해 서버에서 읽고, `Session.spool_dirs()`가 회수한다.
- **트랜스크립트 jsonl 레코드 포맷** → 실제 파일로 확인했다(2026-07-30). 서브에이전트 레이아웃은 §11.2에 남아 있다.

### 11.5 관련 문서

- `memory/onboarding.html` §10 "알려진 제약 · 미완" — 같은 영역을 운용 관점에서 다룬다. §11.2는 가정과 안전망을, 온보딩 §10은 그 가정이 만든 운용 이슈를 적는다. 한쪽을 고치면 다른 쪽도 본다. ⚠ 온보딩 문서의 §11은 "유지보수 규칙"이다. 코드의 `§11`은 언제나 이 문서를 가리킨다.
- `memory/trouble_shootings/<도메인>.md` — 각 가정이 실제로 깨졌을 때의 증상·원인·교훈.
- `docs/adr/` — 되돌리기 어려운 결정의 배경과 기각안.
- [`progress-streaming.html`](progress-streaming.html) — UI 진행 표시 설계안(Phase 0–4 구현 완료). 새 가정을 만들지 않도록 설계했다. 도구 이벤트는 우리가 소유한 `_delegate` 양끝에서 보내고, 완결본 중복은 어느 결과가 와도 옳은 방어 규칙으로 처리한다. `ThinkingBlock` 수신 여부는 `_translate`의 미분류 타입 로그로 관측하고, 확정되면 §11.2에 등재한다.

## 12. 미결정 / 향후

- Plan Mode·리뷰 파이프라인(`finding_added` 등) 재도입 여부.
- subagents 활용 범위.
- 멀티유저 동시성·vLLM 큐잉 정책.
- (해소, ADR-0014) skills 레지스트리 위치 — 운영자 기본 스킬은 서버 폴더(`DEEPASSIST_SKILLS_DIR`)에 두고 스킬 턴에만 `plugins`로 싣는다. 진입점은 채팅의 `/` 하나다. 내 스킬은 PC가 원본이고 접속마다 `skills_sync`한다([`skills-ui.html`](skills-ui.html)).
