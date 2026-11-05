# 모듈 지도 · 세션 분할 가이드

이 문서는 DeepAssist를 **기능 도메인으로 나눠 세션 단위로 작업**하기 위한 권위 지도다.
저장소를 물리적으로 쪼개지 않는다 — 경계는 **논리적**이고, 세션 스코프는 **폴더별 `CLAUDE.md` +
작업 디렉토리 지정**으로 실현한다. 상세 아키텍처는 [`docs/design/architecture.md`](design/architecture.md),
변경 파급 규칙은 루트 [`CLAUDE.md`](../CLAUDE.md)의 "변경 시 확산" 표를 함께 본다.

## 왜 논리적 분할인가

`protocol.py`(와이어 계약)·`config.py`(설정 SSOT)·`CLIENT_TOOL_NAME`(도구 계약)이 **여러 모듈을
관통**한다. 리포를 물리적으로 분리하면 이 계약들이 조용히 드리프트한다. 그래서 "경계는 논리적으로,
계약은 한 곳(SSOT)에" 두고, 세션은 자기 도메인 폴더에서 작업하되 **계약층은 읽기만** 한다.

## 도메인 지도

| 도메인 | 경로 (owner) | 책임 | 넘으면 안 되는 계약 (읽기만) |
|---|---|---|---|
| **ws-transport** | `deepassist/ws/` | 연결 수명주기·메시지 라우팅(`handler.py`)·위임 왕복 브리지(`bridge.py`)·연결 단위 상태(`session.py`)·세션 id 소유 등록부와 퇴거(`registry.py`)·연결 단위 내 스킬 사본과 동기화 태스크(`skills_sync.py`)·접속 로그 반복 억제(`access_log.py`) | `protocol.MessageType`, `AsyncBridge` API, `config.TOOL_*` |
| **orchestration** | `deepassist/orchestrator.py`, `prompts.py`, `textstream.py`, `reasoning.py`, `subagent.py`, `turn_summary.py`, `transcript.py`, `transcript_sync.py`, `transcript_restore.py`, `env_notes.py`, `skills.py`, `hooks.py`, `steer.py`, `sdk_cli.py` | SDK `query()` 옵션 조립·메시지 번역(`_translate`)·시스템 프롬프트·`agent_text` 발송·서브에이전트 라이프사이클·턴 요약 판정·트랜스크립트 폴백·세션 기록의 클라 복제와 복원·환경 안내 문구·운영자 기본 스킬 카탈로그·사용자 스킬 규칙과 세션 사본·스킬 턴 검증·SDK 훅 조립·실행 중 추가 지시(채널·lifecycle tap)·SDK 동봉 CLI 경로(`cli_path`) | `protocol.MessageType`, `Session` 상태, `config`, 도구 allow 목록 |
| **tools** | `deepassist/tools/` | 위임 MCP(`delegated`) + knowledge MCP(`knowledge`), 도구 목록 SSOT(`registry`) | `config.CLIENT_TOOL_NAME`·`DELEGATED_TOOLS`, `rag.search` API, `AsyncBridge.request` |
| **rag** | `rag/` | 자기완결 지식/벡터 서브시스템(마크다운 청킹·임베딩·검색). 코드 RAG는 폐기 | `rag.search`의 public 함수 시그니처 |
| **vscode-client** | `deepassist-vscode/` | connection·executor·providers·webview (클라 도구 native 실행)·자동 업데이트(`src/update/`)·세션 기록 보존과 복원(`src/transcript/`)·내 스킬 폴더와 동기화(`src/skills/`)·코드로 끄는 UI 기능(`src/features.ts` — 대화 목록 진입점은 v1.1.0에서 꺼 둠) | `protocol` 필드명, `CLIENT_TOOL_NAME`이 기대하는 도구명 |
| **core/infra** ⚑ | `config.py`·`protocol.py`·`llm/`·`main.py`·`client_dist.py`·`serverload.py`·`__init__.py` | 설정 SSOT·프로토콜 계약·LLM 연결·앱 진입·클라 배포본 매니페스트·서버 부하 게이지(`app.state` 소유)·제품 버전(`__version__` — 클라 `package.json`과 같은 번호) | **공유 계약층 — 세션 분할 대상 아님. 바꾸면 전 도메인 파급** |

⚑ `core/infra`는 "누구의 것도 아닌 공유 기반"이다. 여기를 바꾸는 작업은 단일 도메인 세션이 아니라
루트 CLAUDE.md의 확산 표를 전개하는 **교차 작업**으로 다룬다.

## 계약 카탈로그 (모듈 간 seam)

세션이 자기 도메인을 바꿀 때 **이 목록의 형태를 바꾸면 다른 도메인이 깨진다.** 변경 시 확산 필수.

- **와이어 프로토콜** — `deepassist/protocol.py`의 `MessageType`. 확장 `ws-client.ts`의 메시지 타입과
  필드명이 **1글자도 달라선 안 됨**. 능력 광고로 켜지는 쌍(`session_init.config.user_skills` ↔ `skills_sync` ·
  `session_init.config.steer` ↔ `user_steer`/`steer_status`, ADR-0015)은 **광고 없는 연결에서 신 클라가 보내지 않는다** —
  구 서버·구 클라 어느 쪽이든 종전 동작이다.
- **설정 SSOT** — `deepassist/config.py`. 포트·타임아웃·모델명·도구 목록의 유일 출처.
  값을 다른 파일에 복제하지 말 것.
- **도구 계약** — **SSOT는 `tools/registry.py`**다. `config.DELEGATED_TOOLS`(8개: 파일·셸 6 + 웹 2) ·
  `DISABLED_BUILTINS`(8) · `CLIENT_TOOL_NAME`(→ 클라 tool-executor 기대명)이 전부 여기서 파생된다.
  도구 추가/삭제는 **registry 항목 1개 + `prompts.py` 도구 지침** — 나머지는 자동으로 따라온다.
- **브리지 API** — `AsyncBridge.request/resolve/heartbeat/send/send_soon/pending_ids/wait_settled`.
  tools·ws가 공유. ⚠ `send_soon`은 **취소 경로 전용**(취소 중에는 `await send()`가 되튕긴다).
- **RAG API** — `rag.search`의 `search_knowledge`. `tools/knowledge.py`가 이 이름으로 호출한다.
  (코드 RAG의 `lookup_symbol`·`get_file_outline`·`get_callgraph`는 폐기되어 더 이상 계약이 아니다.)
- **클라 배포본** — `client_dist.read_manifest`가 SSOT. `build_client.sh`가 게시
  (`dist/client/{vsix,latest.json}` · 게시는 **빌드의 기본 동작**)하고, 서버는 **읽기만** 한다
  (`/api/client/*` · `session_init.client_update`). 매니페스트는 **신뢰 경계 밖**으로 다룬다
  (경로 순회·해시·크기·`min_version` 모순까지 검증). 클라 설치는 **내장 → CLI → 수동** 3경로 —
  폐쇄망에서 내장 명령은 확장 갤러리에 붙어 실패한다.
  → [`adr/0008-server-hosted-client-update.html`](adr/0008-server-hosted-client-update.html) ·
  점검 [`ops/client-update-test.html`](ops/client-update-test.html)
- **연결 수명(keepalive)** — 계층이 **셋**이고 서로를 모른다. ① uvicorn 프로토콜 PING
  (`config.WS_PING_INTERVAL/WS_PING_TIMEOUT` → `main.py`) ② 앱 레벨 ping(클라 `ws-client.ts`,
  서버 `handler.py`의 `MT.PING → PONG`) ③ 도구 heartbeat(클라 25초 `tool_progress` →
  `bridge.heartbeat` → `TOOL_TIMEOUT`/`TOOL_MAX_TIMEOUT`). **가장 촘촘한 계층이 연결을 끊고,
  그 순간 `ws/handler.py`의 finally가 실행 태스크를 취소한다** — 즉 keepalive는 성능 문제가
  아니라 **턴 생존 계약**이다. 하나만 조여도 증상이 안 사라지므로 셋을 함께 본다.
  → [`concepts/websocket-keepalive-layers.html`](concepts/websocket-keepalive-layers.html) ·
  분류법 [`observability/disconnect-triage.html`](observability/disconnect-triage.html)
- **세션 상태** — `ws/session.py`의 `Session` 필드(`workspace`·`provider_config`·`sdk_session_id`·
  `modified_files`·`diffs`·`open_tool_calls`·`text`(발송기) 등). orchestration·tools가 읽고 쓴다.
  ⚠ 턴 경계(`begin_turn`)에서 **비우는 것과 비우면 안 되는 것**이 나뉜다 — 근거는 `ws/CLAUDE.md`·`deepassist/CLAUDE.md`의 불변식이다(필드 주석은 2026-10-19 함수 본문 주석 제거 때 사라졌다).

## 세션 스코프 잡는 법

1. **작업 디렉토리를 도메인 폴더로 지정** — 예: `rag`만 볼 세션은 `rag/`를 cwd 또는 추가 작업
   디렉토리로. 그러면 루트 `CLAUDE.md` + 해당 폴더 `CLAUDE.md`만 컨텍스트에 얹힌다.
2. **도메인 `CLAUDE.md`를 읽고 시작** — 각 폴더의 `CLAUDE.md`가 그 모듈의 책임·계약·자주 하는
   작업·검증 방법을 담는다.
3. **계약층은 읽기만** — core/infra나 다른 도메인의 계약(위 카탈로그)을 바꿔야 하면, 단독 수정하지
   말고 확산 표를 전개하거나 교차 작업으로 승격한다.

## 병렬 멀티세션

- 서로 다른 도메인을 동시에 수정하는 세션은 **`git worktree`로 분리**해 충돌을 없앤다
  (읽기·검토만이면 worktree 불필요, 서브에이전트 fan-out으로 충분).
- 각 worktree는 작업 완료 후 저장소 정책대로 **`main`으로 머지·푸시**한다(루트 CLAUDE.md "Git 정책").

## 후속 (지금은 미도입)

도메인별 서브에이전트(`.claude/agents/`)는 실제 세션에서 필요할 때 추가한다 — 경계 지도와 모듈
`CLAUDE.md`가 자리 잡은 뒤 붙이는 것이 과설계를 피한다.
