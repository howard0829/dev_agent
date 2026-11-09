# DeepAssist 아키텍처 설계안

VSCode UI 기반 AI 코딩 에이전트/오케스트레이터. 전신 `dev_agent_client`의 **VSCode UI와 위임(delegation) 아키텍처를 재활용**하되, 자체 제작 에이전트 엔진을 **Claude Agent SDK**로 교체한다. LLM은 원격 공유 서버의 **LiteLLM 프록시**를 거쳐 **vLLM/OpenAI**에 연결한다.

> 상태: 설계 초안에서 출발해 **구현·실배포 완료**(베타 운용 중). 이 문서는 여전히 "무엇을 왜 그렇게 설계했는가"의 권위 있는 출처이며, **우리가 소유하지 않은 외부 계약에 대한 가정과 그 검증 상태는 §11**에 모아 둔다.

---

## 1. 목표와 범위

- **Orchestrator = DeepAssist**: MCP 서버·RAG·skills를 관리하여 core agent에 넘긴다. 실체는 "Claude Agent SDK의 `query()` 옵션을 조립하고, 워크스페이스 도구 위임 브리지를 운영하는 서버측 계층".
- **Core agent = Claude Agent SDK**(Python). 자체 에이전트 루프를 직접 구현하지 않는다.
- **UI = 기존 VSCode 확장을 그대로 사용**. 기존 WebSocket 위임 프로토콜(`tool_request`/`tool_result` 등)을 유지한다.
- **LLM proxy = LiteLLM**, **provider = vLLM / OpenAI**. 원격 공유 서버에 상주.
- 파일/셸만 위임한다. **LSP는 제외**(이번 범위 밖).

---

## 2. 핵심 설계 결정 (요약)

| 항목 | 결정 | 근거 |
|---|---|---|
| 실행 토폴로지 | **원격 공유 서버**에 Agent SDK 상주, 워크스페이스 도구만 클라 위임 | Agent SDK가 통제된 서버 환경에서 도는 게 설계 의도. 확장 host에서 subprocess 구동 리스크 회피 |
| 언어 | 서버 = **Python** / 클라 = **TypeScript** | 기존 Python RAG·MCP 자산 재활용, 기존 TS 확장 재활용 |
| UI 재사용 범위 | **기존 위임 프로토콜 그대로 유지** | 위임 토폴로지와 정합. `protocol.py` + `tool-executor.ts` 재사용 |
| 워크스페이스 도구 처리 | 내장 Bash/Read/Write/Edit/Glob/Grep(+ WebSearch/WebFetch) **비활성화** → 동일 책임의 **위임형 SDK MCP 도구**로 대체 | 훅으로는 "다른 곳에서 실행" 불가(내장이 서버에서 먼저 실행됨) |
| LLM 연결 | `ANTHROPIC_BASE_URL`/`ANTHROPIC_AUTH_TOKEN` → LiteLLM `/v1/messages` | Agent SDK 표준 커스텀 엔드포인트 방식 |
| LSP | 제외 | 범위 축소 |

---

## 3. 아키텍처 개요

```
┌──────────────────────── 클라이언트 (VSCode 확장, TS) ────────────────────────┐
│  webview UI (chat / settings)  — 기존 재사용                                  │
│  ws-client  ──────────────── WebSocket ──────────────┐                        │
│  tool-executor (파일/Bash native 실행, dangerous 체크) │  기존 재사용          │
└────────────────────────────────────────────────────────┼─────────────────────┘
                                                          │  user_message
                     tool_request ▲   ▼ tool_result       │  agent_text
                     approval_*   ▲   ▼ approval_response  │  agent_complete …
┌─────────────────────────────────────────────────────────┼─────────────────────┐
│  원격 공유 서버 (Python)                                  ▼                     │
│  ┌───────────── ws/handler · bridge · session ───────────────────┐             │
│  │                    (세션별 위임 브리지)                          │             │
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
│        │ (에이전트 루프)     │              ▼                                    │
│        └────────────────────┘      ┌──────────────┐   ┌──────────────┐         │
│        ┌────────────────────┐      │ LiteLLM 프록시│──▶│ vLLM / OpenAI│         │
│        │ 서버직접 MCP 도구   │      │ /v1/messages │   └──────────────┘         │
│        │ RAG / knowledge …  │      └──────────────┘                            │
│        └────────────────────┘                                                  │
└────────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. 구성요소 상세

### 4.1 클라이언트 (VSCode 확장, TypeScript) — 대부분 재사용

- **webview UI**: 기존 `chat/`, `settings/` 화면 그대로. 스트리밍 텍스트, 도구 호출 표시, diff 카드, 승인 카드.
  실행 중 표시는 `webview/chat/progress.js` — 진행 패널(`ProgressTracker`) · 서브에이전트 패널(`AgentsTracker`) ·
  입력창 위 상태 줄(`TurnStatus`)이고, "지금 무엇을 하는가"는 **클라가 실제로 받은 프레임**(`tool_call_*` · `agent_activity` ·
  `agent_text` 채널 · `status_update`)만으로 `TurnStatus`가 정한다. 턴이 끝나면 대화에 턴 끝 표시 줄(`.turn-end`)을 남긴다
  (v1.2.6 — 서버가 보내지 않는 값을 기다리던 도구·LLM 횟수 칸과 턴 진행 링은 걷어냈다).
- **ws-client**: 서버와 WebSocket 통신. 기존 프로토콜 유지.
- **tool-executor**: `tool_request` 수신 → 클라 OS/워크스페이스에서 파일·Bash native 실행 → `tool_result` 반환. `dangerous-commands`·`shell-detector`·변경전 콘텐츠 캐시·되돌리기(`user_reject_change`) 로직 재사용(서버 수신부는 2026-11-05에 구현 — `Session.note_change_feedback`이 모아 다음 턴에 모델에게 전한다. 되돌리기 취소는 `user_unreject_change`).
- **update**(`src/update/`): 확장 **자동 업데이트**. 서버가 `session_init.client_update`로 알려온
  최신 배포본이 설치본보다 높으면 알리고, **내려받기 직전에 매니페스트를 다시 읽어**
  (`manifest_path`) 그 값으로 sha256·크기를 검증한 뒤 설치한다 — 기대값과 바이트가 다른
  시점에서 오면 그 사이 재게시가 곧 "크기 불일치"가 된다(2026-09-04).
  설치는 **내장 명령 → `code` CLI → 수동** 3경로(폐쇄망에서는 내장 명령이 확장 갤러리에 붙어
  실패한다 — ADR-0008). 폴링하지 않고 이미 있는 핸드셰이크에 얹는다.
- **transcript**(`src/transcript/`): 서버가 복제해 보내는 세션 기록을 PC에 보존하고, 재접속·재시작 때 올려
  이전 대화를 이어간다(Phase 1–3). 저장된 대화 목록(Phase 4)은 구현돼 있으나 UI 진입점을 `src/features.ts`의
  `CONVERSATION_LIST_ENABLED = false`로 꺼 두었다(v1.1.0) — 보존·복원·이어가기는 그대로 돈다.
  설계: [`client-owned-transcript.html`](client-owned-transcript.html).
- **skills**(`src/skills/`): 사용자 PC의 내 스킬 폴더를 관리하고 접속·변경 때 서버로 `skills_sync`한다.
  채팅의 `/` 팝업이 서버 카탈로그(기본 스킬 + 내 스킬)를 보여 준다(ADR-0014).
- 신규/변경: 없음에 가깝다. 서버가 보내는 메시지 종류가 Agent SDK 이벤트 기반으로 바뀌므로, 표시 계층에서 매핑만 조정(§7).

### 4.2 서버 (Python)

**DeepAssist 오케스트레이터** — 이 프로젝트의 핵심 신규 계층. 역할:
1. 세션별로 Agent SDK `query()`의 `ClaudeAgentOptions`를 조립(§8).
2. **위임형 SDK MCP 도구**를 세션의 bridge에 바인딩하여 등록.
3. **서버직접 MCP 도구**(RAG/knowledge 등)를 등록.
4. skills(스킬을 고른 턴에만 `plugins`로 — ADR-0014)·subagents·시스템 프롬프트·permission 정책·SDK 훅(`hooks.build_hooks`) 주입.
5. Agent SDK가 yield하는 메시지를 UI 프로토콜 메시지로 번역(§7).

**Claude Agent SDK** — 에이전트 루프·컨텍스트 관리·도구 호출을 담당. 서버 프로세스에서 구동. `ANTHROPIC_BASE_URL`을 로컬 LiteLLM으로 지정.

**LiteLLM 프록시** — Anthropic 포맷 `/v1/messages`를 수신해 vLLM/OpenAI 백엔드로 변환. `cache_control`·`thinking`·`count_tokens` 등 Anthropic 고유 필드 처리 필요(§11 검증 항목 1).

**RAG / MCP** — 전신의 `g_tas_server/rag` 자산은 리포의 자기완결 패키지 `rag/`로 옮겼고, `tools/knowledge.py`가 위임 없이 호출해 **서버직접 MCP 도구** `mcp__knowledge__rag_search` 하나로 노출한다. **마크다운 문서 전용 — 코드 RAG는 폐기됐다**(소스코드는 위임 도구로 클라 워크스페이스에서 확인). 외부 MCP 서버는 `DEEPASSIST_MCP_SERVERS`(JSON)로 `mcp_servers`에 병합한다.

**클라이언트 배포 채널**(`client_dist.py` + `/api/client/*`) — 폐쇄망에는 확장 마켓플레이스가
없지만 **모든 클라이언트가 이미 이 서버에 붙어 있다.** 그래서 서버가 vsix 배포처를 겸한다:
`build_client.sh`가 게시한 매니페스트를 검증해(`read_manifest`) `session_init`에 필드로 얹고,
바이트는 `/api/client/download`로 내보낸다. ⚠ **부가 기능이 접속을 막지 않는다** — 매니페스트
읽기는 `to_thread` + 시간 상한 + 예외 격리(`_read_manifest_safely`). 결정·기각안은 ADR-0008.

**세션 기록의 클라 보존**(`transcript_sync.py` · `transcript_restore.py` · `ws/registry.py`) — CLI 기록 파일
(`projects/<슬러그>/<세션id>.jsonl`)을 턴 종료 때와 턴 도중 일정 간격(`DEEPASSIST_TRANSCRIPT_LIVE_INTERVAL`)마다 클라로
복제하고(`TranscriptSync`, 줄은 불투명 문자열),
재접속한 클라가 올린 보존본을 서버가 계산한 경로에 다시 써서 `resume`으로 이어간다. 같은 사번의 옛 연결은
`SessionRegistry`가 퇴거시킨다(close 4409). 노브(`DEEPASSIST_TRANSCRIPT_SYNC`·`…_RESTORE`)는 2026-10-11부터
기본 켬이고, 서버는 클라 광고를 본 뒤에만 보낸다. 설계: [`client-owned-transcript.html`](client-owned-transcript.html).

**스킬**(`skills.py` · `ws/skills_sync.py`) — 운영자 기본 스킬(`DEEPASSIST_SKILLS_DIR`)을 기동 때 카탈로그로
만들고(`build_catalog`), 사용자 PC의 내 스킬은 `skills_sync`로 받아 연결 단위 세션 사본
(`DEEPASSIST_SESSION_SKILLS_ROOT` 아래, 빈 값 = 꺼짐)으로 둔다(`UserSkills`). 스킬을 고른 턴에만 그 디렉토리를
`plugins`로 싣고 프롬프트를 `/<스킬>`로 시작한다 — `setting_sources=[]`는 유지한다(ADR-0014 · [`skills-ui.html`](skills-ui.html)).

### 4.3 LLM 프로바이더

- vLLM(사내 로컬 모델) 우선, OpenAI 호환. LiteLLM이 라우팅.
- 설정 패널의 연결 테스트·모델 목록 조회는 기존 `test_llm_connection`/`fetch_vllm_models` 방식(서버 망 경유) 재사용. 모델 목록은 지금 `fetch_models`이고 `fetch_vllm_models`는 구버전 vsix 호환으로 같은 분기를 탄다(`ws/handler.py`).

---

## 5. 도구 아키텍처

### 5.1 분류: 서버직접 vs 클라위임

전신 `dev_agent_client`의 `execute=callable(서버직접) / None(클라위임)` 구도를 그대로 계승한다. Agent SDK에서는 **모든 도구를 SDK MCP 도구로 정의**하되, handler 내부에서 위임 여부가 갈린다.

| 분류 | 도구 | 실행 위치 | 구현 |
|---|---|---|---|
| **클라 위임** | bash, read, write, edit, glob, grep, **web_search, web_fetch** | 클라 워크스페이스 | handler가 `bridge.request(tool_request)`로 위임 |
| **서버 직접** | RAG 문서 검색(`mcp__knowledge__rag_search`) — 설계 시점에 함께 꼽은 scratch·거대파일 변환·ask_user는 구현하지 않았다 | 서버 | handler가 서버 리소스 직접 호출 |
| **비활성화** | Agent SDK 내장 Bash/Read/Write/Edit/Glob/Grep **+ WebSearch/WebFetch**(8종) | — | `disallowed_tools`로 제거(서버 FS 오염 방지 · 웹 egress는 클라에서) |
| **제외** | LSP 계열 | — | 이번 범위 밖 |

### 5.2 위임 메커니즘 (핵심)

내장 도구는 서버 FS에서 실행되므로 반드시 **끄고**, 동일 책임의 위임형 MCP 도구로 대체한다. 훅(PreToolUse/PostToolUse)은 내장 도구가 서버에서 먼저 실행되는 문제 때문에 위임 용도로 부적합.

```
모델: mcp__deepassist__bash(command="pytest")
  → SDK가 handler 호출 (서버, async)
     → tool_call_start 발송 · payload {tool_name: "Bash", arguments: {command}} 조립   # tool_name = registry의 client_name
     → await bridge.request(TOOL_REQUEST, …)           # 기존 브리지 재사용
        → ws로 tool_request 전송 → 클라 tool-executor 실행
        ← tool_result(output, side_effects)
     → 필요시 modified_file_diff 등 부수효과 emit
  ← handler가 결과 content 반환 → SDK 루프 계속
```

- handler는 **세션의 bridge를 클로저로 캡처**한다(bridge는 연결마다 `ws/handler.py`가 만들어 `Session`이 소유한다). DeepAssist가 세션마다 MCP 서버를 구성하며 주입.
- 장시간 도구는 클라가 `tool_progress` heartbeat 발송 → bridge timeout 연장(기존 로직 재사용).

---

## 6. 데이터 흐름 (요청 라이프사이클)

```
1. 사용자 프롬프트        클라 → 서버 : user_message(prompt, workspace, provider_config …)
2. 세션 준비              DeepAssist: ClaudeAgentOptions 조립(위임 MCP + RAG MCP + system_prompt + 스킬 턴이면 plugins + hooks)
3. 에이전트 실행          for msg in query(prompt, options):
     - StreamEvent(text_delta)      → agent_text{delta:true}  (기본 경로 · STREAM_PARTIAL)
     - AssistantMessage(text 블록)  → agent_text  (델타로 이미 나간 블록은 재전송 안 함)
     - AssistantMessage(tool_use)   → 도구 로깅 · 서브에이전트 스폰 감지(Agent/Task면 agent_activity)
       └─ (위임 도구면) handler가 tool_request↔tool_result 왕복 수행
          └─ 완료 후 tool_call_update, 파일 수정 시 modified_file_diff 즉시 emit
     - canUseTool(위험 작업)        → approval_request ↔ approval_response  (승인 게이트 — 기본 비활성, §11.2)
     - SystemMessage(init)          → 발송 없음(고른 스킬을 CLI가 로드했는지 대조 로그)
     - SystemMessage(task_*)        → agent_activity(서브에이전트 라이프사이클)
     - SystemMessage(api_retry)     → status_update(CLI가 LLM 요청을 재시도 중 — 오류 상태별 턴당 1회)
     - SystemMessage(session_state_changed) → 발송 없음(CLI 실행 상태 — 종료 게이트의 1차 근거, §11.2)
4. 완료                   ResultMessage → agent_complete(response, modified_files, diffs, metrics)
```

---

## 7. WebSocket 프로토콜 ↔ Agent SDK 이벤트 매핑

전신의 프로토콜을 이어받아 `deepassist/protocol.py`에 두고, DeepAssist가 아래처럼 번역한다.

| Agent SDK (yield/callback) | UI 프로토콜 메시지 | 비고 |
|---|---|---|
| `AssistantMessage` text 블록 | `agent_text` | **완결 경로** — 블록 하나당 1건(`is_final=False`). 델타로 이미 나간 블록은 건너뛰므로, 기본(델타 on)에서는 델타가 오지 않은 블록만 이 경로로 나간다(`AgentTextEmitter.emit_block`) |
| `StreamEvent` content_block_delta(text_delta) | `agent_text`(토큰 델타 · `delta=true`) | **기본 on** — `DEEPASSIST_STREAM_PARTIAL=1`. 발송은 `textstream.AgentTextEmitter`가 단독 담당(델타로 나간 블록은 완결본에서 **재전송하지 않는다**). ⚠ 다중 클라 부하 실측은 미완 — 되돌리기·완화 경로는 [설계안](progress-streaming.html) §10 |
| `AssistantMessage` tool_use 블록 | (도구 카드는 직접 발송 없음 — 로깅·서브에이전트 감지) · `Agent`/`Task` 블록이면 `agent_activity`(start) | 도구 카드는 `tools/delegated.py`가 위임 왕복 양끝에서 보낸다 — 호출 시점 `tool_call_start`, 완료 시 `tool_call_update`(`call_id`·`ok`). [설계안](progress-streaming.html) Phase 1, 구현 완료 |
| 위임 MCP handler 내부 | `tool_request` → `tool_result` | 실제 위임 왕복 |
| 파일 수정 감지(side_effects) | `modified_file_diff` | 도구 결과 직후 즉시 |
| `canUseTool` 콜백(위험 작업) | `approval_request` ↔ `approval_response` · 무응답이면 `approval_resolved`(거부) | 승인 게이트 — **기본 비활성**(`DEEPASSIST_APPROVAL_TOOLS`가 비면 미부착, §11.2) |
| (ask_user 도구 — **미구현**) | `clarification_request` ↔ `clarification_response` | 설계 시점 항목. 서버에 도구가 없고 `protocol.py`에도 없다(클라에 수신 경로만 남아 있다) |
| `SystemMessage`(subtype=init) | (직접 발송 없음) | 고른 스킬이 CLI 로드 목록에 있는지 대조해 없으면 WARNING. `session_init`은 연결 직후 `ws/handler.py`가 보낸다 |
| `SystemMessage`(subtype=`task_started`·`task_progress`·`task_notification`·`task_updated`) | `agent_activity` | 서브에이전트 라이프사이클 관측(`subagent.note_task_*`) — 클라 서브에이전트 패널 |
| `SystemMessage`(subtype=`api_retry`) | `status_update` | CLI가 LLM 요청을 재시도하는 동안의 안내(`orchestrator._relay_api_retry`, 오류 상태별 턴당 1회). 재시도 자체는 CLI 몫 |
| `SystemMessage`(subtype=`session_state_changed`) | (직접 발송 없음) | CLI 자신의 실행 상태(`data.state` = `running`·`idle`·`requires_action`). `llm/env.py`의 `CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS=1`이어야 온다. `_note_cli_state`가 `session.cli_state`에 적고 `_end_gate`가 종료 판정의 1차 근거로 쓴다(§11.2) |
| CLI `command_lifecycle` 프레임(SDK 파서가 버린다) | `steer_status` | 실행 중 추가 지시(`user_steer`)의 상태. `steer.build_tap_transport`가 파서 앞에서 받는다 — 접수·거절은 `ws/handler.py`가 직접 보낸다([설계안](mid-turn-steering.html)) |
| `ResultMessage` | `agent_complete` | 최종 응답·수정 파일·메트릭. 터미널 이후의 후속 결과는 최종 응답을 갱신하되, 모델 실행이 없는 빈 결과(`num_turns=0`, `bookkeeping`)는 건너뛴다(§11.2) |

> `PhaseEnter/PhaseExit`, `finding_added` 등 리뷰/Phase 전용 메시지는 초기 범위에서 선택적. 필요 시 DeepAssist가 상태에 맞춰 발송.

---

## 8. Agent SDK `query()` 옵션 구성 (개략)

```python
options = ClaudeAgentOptions(
    model=provider_config.model,                 # per-query 모델 지정
    system_prompt={                              # 프리셋 + 위임 도구 지침 보강 (§9.1)
        "type": "preset", "preset": "claude_code",
        "append": DEEPASSIST_TOOL_GUIDE,
    },
    disallowed_tools=[                            # 내장 워크스페이스 도구 제거
        "Bash", "Read", "Write", "Edit", "Glob", "Grep",
    ],
    mcp_servers={                                # 위임형 + 서버직접
        "deepassist": create_sdk_mcp_server(
            name="deepassist",
            tools=[bash_tool, read_tool, write_tool, edit_tool,
                   glob_tool, grep_tool],        # handler가 bridge 위임
        ),
        "knowledge": create_sdk_mcp_server(
            name="knowledge", tools=[rag_search, ...],   # 서버직접
        ),
    },
    allowed_tools=[                              # 위임/서버직접 도구 사전 승인
        "mcp__deepassist__bash", "mcp__deepassist__read", ...,
        "mcp__knowledge__rag_search",
    ],
    permission_mode="default",                   # canUseTool로 위험작업 승인 게이트
    agents={...},                                # subagents (선택)
    skills="all" 또는 ["..."],                    # 로드된 스킬 중 허용 범위(필터 — 로드하는 옵션이 아니다)
    plugins=[{"type": "local", "path": SKILLS_DIR}],  # 스킬을 고른 턴에만(ADR-0014) — 기본 스킬이면 SKILLS_DIR,
                                                      #   내 스킬이면 그 연결의 세션 사본 버전 디렉토리
    include_partial_messages=config.STREAM_PARTIAL,  # 기본 on (§11.2 · 부하 실측 미완)
    cwd=config.AGENT_CWD,                        # 전 세션 공유 **고정** 경로 — 클라 경로 아님
    env={"ANTHROPIC_BASE_URL": litellm_url,
         "ANTHROPIC_AUTH_TOKEN": token},         # 또는 프로세스 환경
)
```

> `bash_tool` 등은 설명용 이름이다 — 실제로는 `tools/delegated.py`가 `tools/registry.py`의 항목마다 `@tool`을 만들고, handler가 세션 bridge를 캡처해 `tool_request`를 위임한다.

> ⚠ **이 블록은 설계 시점 개략이다 — 권위 있는 조립은 `orchestrator._build_options()`** 하나뿐이다.
> 값을 여기에 복제하지 말 것. 현재 실제와 다른 점: `permission_mode` 기본값은 `acceptEdits`
> (`DEEPASSIST_PERMISSION_MODE`) · `disallowed_tools`는 **8종**(위 6종 + `WebSearch`/`WebFetch`,
> `registry.py`에서 파생) · `agents=`는 넘기지 않는다(서브에이전트는 allowed/disallowed 도구로만 통제) ·
> **`setting_sources=[]`가 빠져 있다** — 이건 생략 가능한 항목이 아니라 **지우면 안 되는 항목**이다
> (`skills` 지정 시 SDK가 자동으로 `["user","project"]`로 켜서 `~/.claude/settings.json`의 `env`가
> `options.env`를 덮어쓴다, 실측 2026-08-01). 스킬은 그 대신 `plugins`로 넘기고 **스킬을 고른 턴에만** 싣는다 —
> 스킬 없는 턴은 opts에 `plugins` 키가 없다(ADR-0014 · `orchestrator._plugins_option`).
> 블록에 없는 kwarg도 실린다 — `cli_path`(SDK가 함께 담은 CLI, `sdk_cli.bundled_cli()`) · `max_buffer_size`(`DEEPASSIST_SDK_MAX_BUFFER_BYTES`) ·
> `stderr` · 이어가는 세션이면 `resume`, 추가 지시 채널(`steer.SteerChannel`)이 있는 턴이면 `_sdk_query(..., transport=steer.build_tap_transport(...))`.
> `hooks`는 `hooks.build_hooks` 한 곳에서 조립하고 실을 것이 없으면 키를 넣지 않는다 — 승인 게이트의
> `PreToolUse` keep-alive, 복원 뒤 첫 턴이 스킬 턴일 때의 중단 안내(`UserPromptSubmit`의 `additionalContext`).
> ⚠ `system_prompt.append`는 **세션 첫 턴의 것만** 모델에 닿는다 — CLI는 이어가는 세션(`resume`)에서 첫 턴의
> 시스템 프롬프트를 기록에서 다시 쓴다(CLI 2.1.294 실측). 턴마다 달라야 하는 글은 append에 두지 말 것.

---

## 9. 충돌 처리 (권장안 확정)

### 9.1 도구 이름·시스템 프롬프트 정합성 — **유일한 튜닝 지점**
- MCP 도구는 항상 `mcp__<server>__<name>` 프리픽스라 이름이 `Bash`/`Edit`가 될 수 없다. `claude_code` 프리셋은 "Bash/Read/Edit"를 지칭하므로 어긋난다.
- **처리**: 프리셋 + `append`로 위임 도구(`mcp__deepassist__*`)의 이름·용도·사용 규칙을 명시. 필요 시 프리셋 대신 커스텀 시스템 프롬프트. → 구현 초기 프롬프트 튜닝/스파이크 대상.

### 9.2 Edit/Read 의미론 재현
- 내장 Edit의 "Read 후 수정, staleness 검사" 규약을 위임 도구가 스스로 일관되게 구현.
- 기존 클라 `_beforeContentCache`·diff·`user_reject_change` 로직 재활용.

### 9.3 지연 누적
- 도구 호출마다 서버↔클라 왕복. Agent SDK는 도구 호출이 잦아 지연이 쌓임(전신 시스템이 이미 감수하던 특성).
- 완화: `tool_progress` heartbeat, 병렬 안전 도구는 병렬 실행 검토.

---

## 10. 재사용 vs 신규 구현 매핑

| 영역 | 전신 `dev_agent_client` | DeepAssist |
|---|---|---|
| webview UI | `g-tas-vscode/webview` | **재사용**(현 `deepassist-vscode/webview`) |
| 클라 도구 실행 | `tool-executor.ts` 등 | **재사용** (LSP 제외) |
| WebSocket 프로토콜 | `shared/protocol.py` | **재사용** |
| ws handler/bridge/session_pool | `g_tas_server/ws` | **재구성** — 위임 왕복 구도는 계승, 브리지는 `asyncio.Future` 기반 `AsyncBridge`로 새로 썼고(§11.3-2) 세션은 연결 단위 `Session`이 소유 |
| RAG / MCP | `g_tas_server/rag`, `mcp` | **이전** — 리포 `rag/`(마크다운 문서 전용, 코드 RAG 폐기)를 서버직접 MCP 도구로 래핑 · 외부 MCP는 `DEEPASSIST_MCP_SERVERS` |
| 에이전트 엔진 | `agent/deepassist_agent.py`, `pipelines/` | **폐기 → Claude Agent SDK** |
| 도구 레지스트리 | `tools/_ALL_TOOLS` | **재구성**: 위임/서버직접 SDK MCP 도구로 |
| 오케스트레이션 | (에이전트 내부) | **신규 DeepAssist 계층** |
| LLM 호출 | `llm_providers.py` | **LiteLLM 프록시로 대체** |

---

## 11. 검증·리스크 항목 — 외부 계약 가정

이 절은 **"문서로 확정할 수 없고 실제로 돌려봐야 아는 것"** 의 목록이다. 대상은 **우리가 소유하지 않은 계약** — Claude Agent SDK의 메시지 클래스·옵션 kwarg·`@tool` 스키마, Claude Code CLI의 파일 배치 규칙, LiteLLM의 헤더 처리, 재사용 확장 `tool-executor.ts`의 실패 문구다. 우리 코드 안의 계약(`protocol.py` 필드명, `registry.py` 도구 목록)은 여기 해당하지 않는다 — 그건 SSOT를 고치면 끝나는 문제다.

코드에는 `⚠ 검증(§11)` / `§11 미검증`으로 표시한다 — **함수 본문에는 주석을 두지 않으므로**(2026-10-19) 마커는 모듈 머리말·docstring·스코프 `CLAUDE.md`에만 남고, 가정 하나하나는 §11.2가 심볼 이름으로 가리킨다. 개수는 문서에 고정하지 말고 `grep -rnE '⚠ 검증\(§11\)|§11 미검증' deepassist deepassist-vscode/src rag tests`로 확인한다. ⚠ **`§11`은 아래 번호 매겨진 항목을 가리키는 포인터가 아니라 "이건 외부 계약 가정이다"라는 분류 라벨로 쓰인다.** 실제 인벤토리는 §11.2다.

### 11.1 §11 항목을 다루는 규칙

1. **방어적으로 접근한다.** `isinstance` 대신 `type(msg).__name__`, 필드는 `getattr(…, default)`, 블록 판별은 클래스명 **또는** `.type` 둘 다 본다(`orchestrator._translate`). SDK가 클래스를 옮기거나 필드명을 바꿔도 조용히 죽지 않기 위함이다 — **이 패턴을 유지할 것.**
2. **가정에는 마커를 남긴다** — 함수 밖(모듈 머리말·docstring)에, 그리고 §11.2 표에 심볼 이름으로. 마커 없는 가정은 다음 사람에게 *확정된 계약*으로 읽힌다.
3. **틀렸을 때 조용히 넘어가지 않는다 — 제어흐름은 그대로 두고 경고로 관측한다.** 예: 예상 밖 `ResultMessage.subtype`은 WARNING만 남기고 종료 처리를 유지한다(종료를 subtype으로 게이팅하면 `a10ba9a`가 고친 '턴 미종료 freeze'가 재발한다). 산출물 폴백이 0건이면 그 사실을 WARNING으로 남긴다. **삼켜서 조용하게 만드는 것은 `CLAUDE.md` 최우선 원칙("회피·은폐 금지") 위반이다.**
4. **해소는 실측 또는 테스트 고정으로만.** 스텁에 기댄 통과는 **가짜 통과**다(`tests/conftest.py`의 SDK 스텁은 import를 통과시키는 용도일 뿐 — 그 위에서 `@tool` 스키마를 "검증"하지 말 것). 해소하면 이 절에서 §11.4로 옮기고 코드 마커를 지운다.
5. **미검증 가정 위에 강제를 쌓지 마라.** 프롬프트로 "반드시 이 인자를 넣어라"라고 지시했다가 그 인자가 실재하지 않아 도구 호출이 통째로 실패한 전례가 있다(`memory/trouble_shootings/orchestration.md`). 방어는 하되 강요는 하지 않는다.

### 11.2 현재 열려 있는 가정 (코드 마커 인벤토리)

| 분류 | 가정 | 마커 | 틀리면 나타나는 증상 | 현재 안전망 |
|---|---|---|---|---|
| **SDK 메시지** | `ResultMessage`에는 `parent_tool_use_id`가 **없다**(Assistant/UserMessage와 달리) | `orchestrator.py` `_translate`(ResultMessage 분기) | 서브에이전트발 결과를 메인 턴 종료로 오인 → 조기 종료 | `_end_gate`(위임 왕복 · 서브에이전트 · CLI 실행 상태 · 상태 미보고 CLI는 알림 뒤 후속 턴 대기) — 풀려도 입력만 닫고 SDK가 스트림을 닫을 때까지 읽는다(아래 "입력이 끝나면" 행) + 후속 `ResultMessage`는 최종 답변을 갱신(오류·빈 결과면 직전 답변 유지) |
| | 병렬 서브에이전트의 완료 알림이 한 번의 모델 호출로 묶이면 CLI가 묶인 알림마다 빈 `ResultMessage`(`num_turns=0` · `result=""` · `origin={"kind": "task-notification"}`)를 **진짜 후속 답변보다 먼저** 낸다 · `ResultMessage.origin` 필드(SDK 0.2.174 — 사용자 프롬프트면 `None`). CLI 2.1.310 실측 | `_translate`(ResultMessage 분기의 `bookkeeping`) · `run()` · `_result_origin` | 빈 결과를 후속 답변으로 세면 게이트가 일찍 풀린다. 2026-11-09 1단계까지는 곧 `aclose()`라 후속 답변이 죽었다 — 사용자는 예고문만 받고 다음 턴에는 에이전트가 없었다. 2단계(게이트는 입력만 닫는다) 뒤로는 추가 지시 창이 일찍 닫히는 것으로 줄었다 | 실패가 아니고 `num_turns == 0`이며 본문이 빈 후속 결과는 `bookkeeping`으로 건너뛰어 `last_result_at`·`last_answer_at`을 갱신하지 않는다(INFO "모델 실행이 없는 빈 결과"). `origin`은 판정에 쓰지 않고 로그에만 남긴다(필드가 없는 SDK에서도 같은 판정). "알림을 반영했다"는 `subagent.notifications_integrated`(채택한 답변의 시각 `last_answer_at`이 마지막 알림과 마지막 미채택 후속 결과 `last_unadopted_at`보다 늦은가)로만 판정 · `tests/test_cli_session_state.py` · `tools/harness/subagent_parallel.py` |
| | CLI의 `system/session_state_changed` 프레임은 `data.state`(`running`·`idle`·`requires_action`)이고, `CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS=1`일 때만 호출자 스트림에 온다(SDK는 같은 프레임을 `sdk_host_only`로 받아 숨긴다) · `idle`은 "진행 중 턴·살아 있는 서브에이전트·밀린 완료 알림이 모두 없다"는 CLI의 판정이다. CLI 2.1.310 실측: 병렬 3개가 한꺼번에 끝나도 `idle`은 마지막(후속 답변) ResultMessage **뒤**에 온다 | `llm/env.py` 머리말(`build_agent_env`) · `orchestrator._note_cli_state` · `_end_gate` docstring | 프레임이 안 오면 게이트가 장부(`followup`)로만 판정한다 · `idle`이 일찍 오면 추가 지시 창이 일찍 닫히고(2026-11-09 2단계 전에는 후속 답변을 끊었다), 끝내 안 오면 게이트가 무활동 상한까지 열린다 | 상태 문자열이 아니면 무시(미보고와 같게 장부 판정) · 상태는 백그라운드 일이 있던 턴(`turn_agents_spawned or turn_notifications`)에서만 판정에 쓰고, 정확히 `running`일 때만 붙잡는다(`requires_action`·모르는 값은 `idle`과 같게) · `idle`이어도 메인 `AssistantMessage` 뒤 그 ResultMessage가 아직이면(`answer_open`) 기다린다 — SDK 소스는 "결과 직전에 보내는 호스트도 있다"고 적는다 · 장부에 서브에이전트가 남아 있으면 장부 우선 · `running` 무활동이 `_CLI_RUNNING_IDLE_SECONDS`(600s, SDK `DEFAULT_RUN_END_CEILING_MS`와 같게)를 넘으면 WARNING + 게이트 해제 · `tests/test_cli_session_state.py` |
| | 입력이 끝나면 SDK가 CLI 실행 종료를 기다려 stdin을 닫고 스트림을 끝낸다 — SDK 0.2.174 `Query.stream_input` → `wait_for_result_and_end_input`이 `session_state_changed: idle`(상태를 내지 않는 CLI면 SDK 자체 태스크 장부, 상한 600초)을 기다린 뒤 stdin을 닫고 CLI가 스스로 끝난다. SDK와 CLI는 함께 고정된다(`sdk_cli.py`) · 오류 결과 뒤에는 CLI가 0이 아닌 코드로 끝나고 SDK가 `ResultError`(`ProcessError` 하위)를 던진다(0.2.174+) | `orchestrator.py` `_SETTLE_STREAM_SECONDS` 머리말 · `run()`(`settling_since`) · `_is_reported_result_error` · `_end_gate` docstring | SDK가 스트림을 닫지 않으면 게이트가 풀린 턴이 무활동 상한까지 열린다 · `ResultError`의 이름이나 던지는 조건이 바뀌면 이미 전한 오류가 `MT.ERROR`로 두 번 보이거나 정상 종료가 오류로 보인다 | 게이트 해제 뒤 무활동 `_SETTLE_STREAM_SECONDS`(= `_CLI_RUNNING_IDLE_SECONDS`, 600s)면 WARNING + `aclose()`(사유 `settle_timeout`, `_LOOP_EXIT_TRUNCATED`) · drain 예산은 그대로 적용 · `ResultError`는 마지막 결과가 실패이고 클래스 이름이 일치할 때만 정상 종료(INFO), 그 밖의 예외는 종전대로 올린다 · `tests/test_cli_session_state.py`(`TestNaturalStreamEnd`) · `tests/test_subagent_notifications.py` · `tools/harness/subagent_parallel.py --fault`(2026-11-09: 게이트 해제 = 종료이던 코드 5/5 실패, 재설계 72/72 통과) |
| | 종결 `subtype` = `success`/`error_max_turns`/`error_during_execution` | `_TERMINAL_RESULT_SUBTYPES` · `_translate`의 subtype 분기 | 종료 판정이 흔들림 | 예상 밖 값은 **WARNING만** 남기고 break 유지 |
| | `session_id` 필드명 · init `SystemMessage`에는 속성이 없고 `data["session_id"]`에만 있다(SDK 0.2.174) | `_translate` 상단 · `_translate` docstring | 트랜스크립트 회수·`resume` 실패 — 첫 토큰 전에 끊기면 기록이 서버에 남는다(2026-11-04) | 메시지 종류와 무관하게 상단에서 1회 수집, init의 `data`도 읽는다(resume 대상이 비었을 때만 채움). 미관측 시 WARNING |
| | `ToolResult.content` 형태가 SDK 버전마다 다름 | `_stringify_tool_result` | 도구 결과 직렬화 실패 | 문자열/리스트/객체 다형 처리. 블록 객체는 `getattr(…, None)`의 참/거짓이 아니라 **`hasattr`**로 판정한다 — 빈 `TextBlock`은 falsy라 참/거짓 판정이면 repr 폴백으로 새어 `<TextBlock object at 0x…>`가 답변에 실린다 |
| | 토큰 스트리밍(`include_partial_messages=True`) 시 늘어나는 메시지 종류 | `_build_options` · `_translate`의 `StreamEvent` 분기 | 델타가 화면에 안 뜨거나 완결본과 겹쳐 두 번 보임 | **미분류 이벤트·델타 종류를 턴당 1회 INFO로 관측**(설계안 D7) + 되돌리기 노브(`DEEPASSIST_STREAM_PARTIAL=0`). 중복은 "델타로 나간 블록은 완결본에서 재전송 안 함" 규칙이 흡수한다. 실측 순서는 델타 → `content_block_stop` → 완결 `AssistantMessage` → 메시지 경계 — `AgentTextEmitter.message_done()`이 완결 블록보다 먼저 불리면 블록 카운터가 초기화되어 중복 억제가 풀린다(`tests/test_text_stream.py`) |
| | init `SystemMessage`의 `data` 키(`skills`·`slash_commands`·`plugins`·`tools`·`claude_code_version`) | `_log_cli_skills` · `_warn_tool_search` | 스킬 로드 대조와 MCP 도구 지연 로딩 감지가 빗나간다 | 형태가 다르면 그 사실을 로그로 남긴다 · `init.tools`에 `ToolSearch`가 있으면 WARNING. SDK 0.2.165 · CLI 2.1.294 / CLI 2.1.303·2.1.310 실측 |
| | `system/api_retry`의 필드(`attempt`·`max_retries`·`retry_delay_ms`·`error_status`·`error`) | `_relay_api_retry` | 재시도 안내가 빈약해진다 | 아는 필드만 싣는다. CLI 2.1.310 번들 기준 |
| | `ResultMessage.usage`가 마지막 요청의 입력인지 턴 누적인지 | `turn_summary.py` `_USAGE_FIELDS` · `_usage_get` | 컨텍스트 창 점유를 과대/과소평가 | 숫자만 로그로 남기고 임계 경고는 붙이지 않는다(확정 뒤에) |
| **SDK 옵션·패키지** | `ClaudeAgentOptions.max_buffer_size` kwarg | `config.SDK_MAX_BUFFER_BYTES` | (사라지면) `_build_options`가 TypeError | dataclass 생성자라 조용히 무시되지 않는다 |
| | 동봉 CLI 버전이 패키지 `_cli_version.py`의 `__cli_version__`에 있다 | `sdk_cli.py` 머리말 | 동봉 CLI 판독 실패 | SDK 0.2.160·0.2.165·0.2.173·0.2.174 sdist 확인(2026-10-26) · 없으면 기동 ERROR · `/api/health` `cli.bundled=false` |
| | private `SubprocessCLITransport(prompt, options)` 생성자와 `read_messages()`가 dict를 yield한다 — CLI `command_lifecycle` 프레임은 SDK 파서가 버린다 | `steer.build_tap_transport` | 추가 지시 상태가 갱신되지 않는다 | 첫 `AssistantMessage`까지 lifecycle이 오지 않으면 `SteerChannel.mark_unsupported`가 WARNING + 채널을 닫는다. 0.2.160 소스 기준 · `tools/harness/steer_phase0.py` |
| **서브에이전트** | 스폰/회수 도구명이 `Task*`·`Agent*` **두 계열**(v2.1.63 개명) | `subagent.py`의 `_SUBAGENT_TOOL_NAMES` · `_SUBAGENT_HARVEST_TOOLS` | 회수 도구 미승인 → 모델이 결과를 못 읽고 예고문으로 턴 종료 | **양쪽 이름을 모두 등재**(없는 이름은 무해). 스폰·조회·수확·중단을 **한 세트로** 승인 |
| | 백그라운드 스폰은 완료를 ToolResult로 보고하지 않는다(ack만 0.0s) | `subagent.py` `is_background_ack` · `_SUBAGENT_ACK_SECONDS` | ack를 완료로 세어 에이전트가 턴과 함께 죽음 | ack 판정은 task_started 바인딩·CLI 문구·소요시간을 함께 본다. 완료는 `task_notification`으로 받고(`note_task_terminal`), 놓친 항목은 `reconcile_missing_agents`가 유예 뒤 마감. drain 예산(무활동 창·절대 상한) |
| | CLI의 백그라운드 스폰 ack 본문은 고정 문장 "Async agent launched …"로 **시작**한다 — CLI 2.1.310(SDK 0.2.174)에서 1044자라 `_BG_ACK_MAX_CHARS`(400)를 넘는다 | `subagent.py` `_BG_ACK_PREFIXES` · `is_background_ack` | 문장이 바뀌면 접두 판정이 빗나가 ack 판정이 task_started 바인딩·소요시간에만 기댄다(2026-11-09 이전에는 길이 상한 탓에 문구 판정이 한 번도 맞지 않았다) | 접두는 ack 근거 셋 중 하나일 뿐이다(task_started 바인딩이 1차) · 접두가 없는 긴 본문은 보지 않는다 · `tests/test_subagent_ack_detection.py` |
| | SDK가 `aclose()` 이후에도 살아 도구를 부를 수 있다 | `tools/delegated.py` `turn_done` 가드 | 사용자 PC에서 아무도 읽지 않을 작업이 계속 돎 | 턴 종료 후 위임 요청은 클라로 보내지 않고 서버에서 차단. `subagent.begin_subagent`도 턴 종료 통지 후의 스폰 관측을 WARNING으로 남긴다(`_delegate`의 경고와 짝) — 둘이 없으면 "답변 출력 후 서브에이전트 실행"은 UI 착시로 판정한다 |
| | 공개 `query()`는 `aclose()`돼도 안쪽 `process_query`를 닫지 않는다(PEP 533) — CLI 종료 대기가 `aclose()` 안에서 돌지 않는다. 우회는 private `claude_agent_sdk._internal.client.InternalClient` | `orchestrator._sdk_query` | `agent_complete`·`Session.release()`가 CLI 종료보다 먼저 돌아, 턴 직후 끊으면 회수 뒤 CLI가 기록 파일(프롬프트 원문)을 다시 써 서버에 남는다(2026-10-23 실측 10/10) | `_sdk_query`가 안쪽까지 닫아 CLI 종료를 기다린다. `InternalClient`가 없으면 공개 `query()`로 폴백 + 기동 WARNING. `tests/test_sdk_query_close.py`의 특성 테스트(설치본 소스 정적 검사)가 **실패하면 SDK가 고친 것** — 그때 제거 검토 |
| **`@tool` 스키마** | 단순 dict 스키마를 SDK가 **모든 키 required**로 펼친다(`_build_schema`) | `tools/registry.py` `_optional_path_schema` | 선택 인자를 생략한 정상 호출이 `'path' is a required property`로 거부(실측 2026-08-07) | JSON Schema를 직접 기술 + `tests/test_tool_schema.py`가 **required 목록을 값으로 고정** |
| **승인 게이트**<br>(미완 골격) | `can_use_tool` 콜백 시그니처·반환 타입, 그리고 동작 3조건(스트리밍 입력 + `PreToolUse` keep-alive 훅 + 대상 도구를 `allowed_tools`에서 제외) | `_make_can_use_tool` · `hooks.keepalive_pre_tool_use` · `_as_user_stream` | 게이트 무동작 또는 턴 전체 실패 | **기본 비활성** — `DEEPASSIST_APPROVAL_TOOLS`가 비면 콜백·훅 미부착으로 경로 전체를 건너뛴다. 2026-10-11 실 CLI(2.1.294)·SDK(0.2.165)로 3조건에서 콜백이 불리고 승인·거부·무응답(거부 + `approval_resolved`)이 동작함을 확인 — 요청 payload는 카드 계약(`approval_request_payload`). SDK·CLI를 올리면 다시 확인 |
| **SDK 훅** | 훅 콜백 시그니처 `(input_data, tool_use_id, context)`와 반환 형태 · `UserPromptSubmit`의 `additionalContext`는 슬래시 디스패치를 깨지 않고 그 턴의 메시지에 실린다 · CLI는 이어가는 세션에서 첫 턴의 시스템 프롬프트를 기록에서 다시 쓴다 | `hooks.py` 머리말 · `_build_options` | 복원 뒤 중단 안내가 모델에 닿지 않아, 모델이 상태 확인 없이 같은 수정을 다시 적용 | SDK 0.2.165 · CLI 2.1.294 실측(새 세션 · resume · 스트리밍 입력). 조립 형태는 `tests/test_sdk_hooks.py`가 고정 · 실을 것이 없으면 `hooks` 키 자체를 넣지 않는다 |
| **스킬 `plugins`** | `plugins` kwarg와 `{"type": "local", "path"}` 형태(CLI `--plugin-dir`) | `_build_options` · `skills.py`의 필드 존재 확인 | 스킬 턴이 플러그인 없이 나가 슬래시가 평문으로 모델에 간다(오류 없음) | SDK 0.2.165 실측. 기동 때 `ClaudeAgentOptions`에 필드가 없으면 스킬 기능을 끈다(`build_catalog`) · `SystemMessage(init)`의 로드 목록과 대조해 WARNING |
| **CLI 파일 배치** | 설정 디렉토리 기본값 = `join(homedir(), ".claude")` | `config.CLAUDE_CONFIG_DIR` | 트랜스크립트·스풀 회수가 조용히 빗나감 | **회수 0건이 이어지면 여기부터 의심.** `CLAUDE_CONFIG_DIR`는 노브를 두지 않고 import 시점에 상속값을 제거 |
| | `projects/<cwd 슬러그>` 슬러그 생성 규칙 | `deepassist/ws/CLAUDE.md` | 경로 재구성이 빗나감 | 슬러그를 **재구성하지 않는다** — 세션 id(uuid)로 찾아 지운다 |
| | 트랜스크립트 jsonl의 서브에이전트 레이아웃 3종(① 자기 세션 파일 / ② 부모 파일에 `isSidechain: true` 혼재 / ③ `<메인sid>/subagents/agent-<taskId>.jsonl`, CLI 2.1.27x) | `_read_transcript_outputs` | 산출물 디스크 폴백이 0건 또는 같은 산출물이 두 번 실림 | **세 레이아웃 모두 지원** + 0건이면 WARNING. `tasks/<taskId>.output`은 ③으로의 심링크라 따로 읽지 않고, ②는 ①이 0건일 때만 본다(중복 적재 방지) |
| | 세션 id가 실려 오는 키 이름(`sessionId`/`session_id`/`agentSessionId`/`agent_session_id`) | `_SID_KEYS` | 서브에이전트 트랜스크립트가 회수 대상에서 누락 | 후보 4종 전부 스캔(깊이 상한으로 폭주만 차단) |
| **클라 계약** | `config.CLIENT_TOOL_NAME`의 값이 재사용 확장 `tool-executor`의 `case` 이름과 일치 | `config.py` | 도구가 통째로 실패 | `tools/registry.py` SSOT. 확장 수정 시 **version 상향 필수**(미상향 배포는 "알 수 없는 도구"로 나타난다) |
| | Windows 영문 로케일의 실패 문구(`is not recognized as …`) | `tool-executor.ts` `EXIT1_FAILURE_SIGNATURES` | `exit 1` 분류 누락 | 매치 실패 시 **종전 동작(success) 유지** — 오분류보다 안전한 방향 |
| | 확장 설치 CLI를 후보 3계열(`process.execPath` → `appRoot` 유추 → `PATH`)로 찾을 수 있다 | `update/installer.ts` `resolveCodeCli` | 자동 설치가 **수동 설치 안내로 떨어진다**(2026-08-28 Windows 실사고: appRoot·PATH 둘 다 빗나갔다 — PATH에는 설치 루트만 들어가고 CLI는 `bin/` 아래다) | 실행 중인 VSCode 자신(`execPath`)을 **최우선** 후보로. 후보는 **절대 경로만**(상대 경로는 cwd의 동명 파일을 실행한다). 못 찾으면 파일을 남기고 안내 |
| | Windows의 `code.cmd`는 **셸을 거쳐야** spawn된다(Node CVE-2024-27980 이후) | `update/installer.ts` `buildCliSpawn` | **Windows에서만** CLI 폴백이 죽는다(개발·CI가 Linux라 실행으로 안 드러남) | 플랫폼을 인자로 받는 순수 함수로 떼어 **양쪽을 테스트로 고정** + 실기능은 `docs/ops/client-update-test.html` |
| | `VSCODE_CLI_TEST_NO_GALLERY=1`이 CLI의 갤러리 접근을 줄인다 | `update/installer.ts` `installViaCli` | (있어도 없어도 동작해야 한다) | **판정은 종료 코드로만** — 이 노브에 기대지 않는다 |
| **LiteLLM** | Anthropic 고유 필드(`cache_control`·`count_tokens`)를 vLLM/OpenAI로 정상 변환/패스스루 | 아래 §11.3-1 | 미확인 | 기본 `/v1/messages` 왕복은 실배포로 확인됨 |
| | `byok`는 `forward_llm_provider_auth_headers: true`(LiteLLM v1.82+)를 전제로 한다 | `llm/env.py` · ADR-0002 | **"연결 테스트는 통과하는데 에이전트만 인증 실패"** — 키는 끝까지 갔는데 LiteLLM이 버려 양쪽 로그 어디에도 흔적이 없다 | ⚠ **연결 테스트로는 원리적으로 잡히지 않는다**(두 경로가 겹치지 않음). 복붙용 `litellm.config.sample.yaml` + README·`.env.sample` 링크 |
| **모델 행동** | 위임 도구만 남겼을 때의 도구 선택 품질 (= §11.3-3) | `prompts.py` | 없는 경로 반복 시도 · 실패 후 포기 · 회수 누락 | 도구 결과 본문에 **서버 안내 주입**(경로 반복·Bash 실패 유형별) + 턴 종료 요약 경고 |
| | 서브에이전트가 시스템 프롬프트의 도구 지침을 받는가 | `prompts.py` 머리말 · `tools/registry.py` · `delegated._read_continuation_hint` | 서브에이전트가 범위 인자·이어 읽기 규칙을 모른다 | 닿아야 하는 내용은 **도구 설명**과 **도구 결과**에도 둔다 |

### 11.3 설계 시점 4항목의 현재 상태

> ⚠ **번호를 유지한다** — `prompts.py`가 "§11 검증 항목 3"을 참조한다. 재번호하려면 그쪽도 함께 고칠 것.

1. **LiteLLM `/v1/messages` 호환** — 🟡 **부분 해소.** 기본 왕복은 실배포 운용으로 확인됐다. 다만 ⓐ `cache_control`·`count_tokens` 개별 패스스루는 여전히 개별 확인이 없고, ⓑ **설계 시점에 없던 전제 두 개가 드러났다**: `forward_llm_provider_auth_headers: true`(byok 필수) 및 타임아웃 정합(`request_timeout` = `DEEPASSIST_TOOL_MAX_TIMEOUT`). 둘 다 리포 밖 `config.yaml` 소관 → `litellm.config.sample.yaml`.
2. **위임 MCP handler ↔ bridge 연동** — ✅ **해소.** `ws/bridge.py`의 `AsyncBridge`가 세션 스코프 매칭을 수행한다. 실제로는 설계 시점 가정보다 조건이 **하나 더** 있었다: SDK가 handler를 **WSHandler와 다른 이벤트 루프/스레드**에서 부를 수 있어, Future와 그 **소유 루프를 쌍으로** 기록하고 `call_soon_threadsafe`로 완료시켜야 한다. 동기화도 `threading.Lock`이어야 한다(루프에 묶인 객체는 그 경우 깨진다). ⚠ 설계 초안의 `bridge.request_and_wait`는 **존재하지 않는 이름**이었다(§5 본문은 현재 API `AsyncBridge.request()`로 정정 완료). 취소 경로 전용 `send_soon`이 하나 더 있다 — 취소 중에는 `await send()`가 되튕긴다.
3. **내장 도구 비활성화 후 도구 선택 품질** — ⬜ **미해소(상시 항목).** 모델·프롬프트가 바뀔 때마다 재평가 대상이다. 튜닝 지점은 `prompts.py`(§9.1), 관측 수단은 턴 종료 요약의 "산출물 없이 종료"(barren) 판정 → `docs/observability/turn-summary-barren.html`.
4. **모델 능력** — 🟡 **부분.** 도구 호출 자체는 동작한다. 장기 에이전트 스태미나는 **반복되는 실패 형태**로 드러났다: 서브에이전트를 스폰만 하고 회수하지 않음 · 도구 1회 실패 후 포기 · 존재하지 않는 경로 반복 시도 · `exit 127`을 같은 명령으로 재시도. 현재는 **서버측 안내 주입과 수집 안전망**으로 대응 중이며(§11.2 "모델 행동"), 모델 교체 시 전부 재평가할 것.

### 11.4 해소된 가정 (기록 — 되살리지 말 것)
- **"터미널 `ResultMessage` 이후 CLI는 도구 결과를 쓸 수 없다 — 서브에이전트를 기다리지 않는다"** → 옛 SDK
  동작이었다. 옛 SDK는 첫 result에서 stdin을 닫아 `ProcessTransport is not ready for writing`이 났다(5개를 239초
  기다렸다 전부 버린 사례). 지금 SDK는 in-flight 태스크가 없을 때까지 stdin을 열어 두고(claude-agent-sdk #1088),
  서브에이전트 완료는 `task_notification`으로 모델을 다시 깨운다(실측 2026-09-16, CLI 2.1.272). 그래서 `_end_gate`가
  서브에이전트(`agents`)와 그 뒤의 일을 기다린다 — 2026-11-09부터는 CLI가 보고한 실행 상태(`cli_running`, `idle` 전까지)가
  1차 근거이고, 알림 뒤 후속 턴 장부(`followup`)는 상태를 보고하지 않는 CLI의 폴백이다(§11.2 `session_state_changed` 행).
  같은 날 2단계부터 게이트가 정하는 것은 입력을 닫을 시점뿐이다 — 풀려도 `aclose()`하지 않고 SDK가 CLI 실행 종료를 기다려 스트림을 닫는다(§11.2 "입력이 끝나면" 행). ⚠ 이 경로는 SDK 0.2.127+가 전제다 —
  `requirements.txt`의 고정 버전(`claude-agent-sdk==`)과 `subagent._SDK_MIN_FOR_BG_NOTIFICATIONS`가 한 세트(`tests/test_sdk_version_gate.py`).
  첫 ResultMessage에서 프로세스를 닫는 방향으로 되돌리면 "완료 알림을 영원히 기다림"이 재발한다.

- **"내장 설치 명령(`workbench.extensions.installExtension`)은 파일 `Uri`를 주면 네트워크 없이
  동작한다"** → **거짓으로 확인**(2026-08-27 폐쇄망 실사고). 파일을 줘도 내부적으로 확장
  갤러리에 붙어 `No Servers`로 거부된다. ⚠ 이 저장소가 사설 갤러리를 기각한 이유(갤러리가
  없다)가 **설치 경로에서 되돌아온** 사례다 — 폐쇄망 전제는 한 곳이 아니라 **모든 경로**에서
  확인해야 한다. 대응은 CLI 폴백(ADR-0008 · `memory/trouble_shootings/vscode-client.md`).

- **`AGENT_CWD`를 세션별로 쪼갤 필요가 있다**(`[L-3]`) → ❌ 틀렸다. SDK는 cwd에 **아무것도 쓰지 않는다**(spawn용 자리 표시자). 쪼개니 오히려 접속 1회당 `projects/` 디렉토리가 영구히 하나씩 생겼다 → 고정 경로로 복귀.
- **cwd에는 아무것도 쌓이지 않는다**(`[L-4]` 정정) → 부분적으로 틀렸다. `projects/<슬러그>/<세션id>/tool-results/`에 CLI가 큰 도구 결과를 spool하고 **그 서버 경로를 모델에게 노출**한다 → `delegated._is_server_spool_path`가 그 경우만 위임을 우회해 서버에서 직접 읽고, `Session.spool_dirs()`가 회수한다.
- **트랜스크립트 jsonl 레코드 포맷** → 실제 파일로 확인(2026-07-30). 단, 서브에이전트 **레이아웃**(자기 파일 vs sidechain 혼재)은 여전히 §11.2에 남아 있다.

### 11.5 관련 문서

- `memory/onboarding.html` §10 "알려진 제약 · 미완(§11 검증 영역)" — 같은 영역을 **운용 관점**에서 다룬다(베타 미해결 이슈 트래커). 역할 분담: **여기 §11.2 = 코드 마커 인벤토리**(가정 자체와 안전망), **온보딩 §10 = 그 가정이 만든 운용 이슈**(B-N 번호). 한쪽을 고치면 다른 쪽도 볼 것.
  ⚠ 이름 충돌 주의 — 온보딩 문서의 **§11은 "유지보수 규칙"**이라 이 절과 무관하다. 코드 주석의 `§11`은 언제나 **이 문서**를 가리킨다.
- `memory/trouble_shootings/<도메인>.md` — 각 가정이 실제로 깨졌을 때의 증상·원인·교훈.
- `docs/adr/` — 되돌리기 어려운 결정의 배경과 기각안.
- [`docs/design/progress-streaming.html`](progress-streaming.html) — **Phase 0–4 구현 완료**(2026-08-15) · 다중 클라
  부하 실측만 미완. UI 진행 표시를 append-only 타임라인으로 바꾼 설계안. 이 절과의 접점: **새 가정을 만들지 않는 방향으로 설계했다** —
  도구 이벤트는 우리가 소유한 `_delegate` 양끝에서 보내고(가정 0), 완결본 중복·최종 응답 관계는
  *어느 결과가 나와도 옳은* 방어 규칙으로 대체했다. 남은 두 가지(`include_partial_messages=True`의
  메시지 구조 · `ThinkingBlock` 수신 여부)는 **착수를 막는 스파이크가 아니라** `_translate`의
  미분류 타입 로깅으로 관측한다. 그 로그로 확정되면 §11.2에 등재할 것.

## 12. 미결정 / 향후

- Plan Mode·리뷰 파이프라인(`finding_added` 등) 재도입 여부.
- subagents 활용 범위.
- ~~skills 레지스트리 위치(서버 디렉토리 vs 원격 배포).~~ → **해소(2026-10-11, ADR-0014)**: 운영자 기본 스킬은 서버 폴더(`DEEPASSIST_SKILLS_DIR`) · `plugins`로 스킬 턴에만 · 진입점은 채팅의 `/` 하나. 1단계 구현(클라 v1.0.38). 사용자 PC의 내 스킬(2단계 — PC 원본 · 접속마다 `skills_sync` · 연결 단위 세션 사본 `DEEPASSIST_SESSION_SKILLS_ROOT`)은 클라 v1.1.0에서 구현([`skills-ui.html`](skills-ui.html) §06·§10·§12).
- 멀티유저 동시성·vLLM 큐잉 정책.
