# CLAUDE.md

리포 전역 규칙. **도메인 규칙은 각 폴더의 스코프 `CLAUDE.md`에 있다** — 그 폴더의 파일을 만지기 전에 읽는다.

## 무엇인가

VSCode UI 기반 AI 코딩 에이전트/오케스트레이터. Claude Agent SDK가 core agent이고, **DeepAssist**(서버측 오케스트레이션 계층)가
SDK `query()` 옵션을 조립해 워크스페이스 도구를 WebSocket으로 VSCode 확장에 위임한다. LLM API는 추상화 계층(현재 LiteLLM)을 거친다.

## 문서 지도

- **스코프 규칙** — [`deepassist/`](deepassist/CLAUDE.md)(orchestration · core/infra) · [`deepassist/ws/`](deepassist/ws/CLAUDE.md) ·
  [`deepassist/tools/`](deepassist/tools/CLAUDE.md) · [`deepassist/llm/`](deepassist/llm/CLAUDE.md) · [`rag/`](rag/CLAUDE.md) ·
  [`deepassist-vscode/`](deepassist-vscode/CLAUDE.md)(하위 폴더별 파일의 색인을 겸한다) · [`docs/`](docs/CLAUDE.md)(문체 · 검증)
- [`docs/design/architecture.md`](docs/design/architecture.md) — 권위 있는 설계. 코드의 `§N`이 이 문서의 절.
- [`docs/adr/`](docs/adr/index.html) — 결정의 근거와 기각안. 뒤집힌 ADR은 지우지 말고 `대체됨` + 후속 링크(채택된 적 없는 제안을 지우면 번호는 비워 둔다).
- [`docs/concepts/`](docs/concepts/async-bridge-roundtrip.html) — 메커니즘 하나를 서사로. 그 영역을 처음 만지기 전에.
- [`docs/observability/`](docs/observability/turn-summary-barren.html) — 로그 읽는 법(barren 판정 · 끊김 진단 · [`sdk_stream_broken`](docs/observability/sdk-stream-broken.html)). ⚠ 판정식·문구를 바꾸면 같은 커밋에서.
- [`docs/reading/`](docs/reading/index.html) — 코드를 실행 순서대로 낭독하는 입문 가이드. ⚠ 살아있는 문서.
- [`docs/module-map.md`](docs/module-map.md) — 6개 도메인 경계와 계약 카탈로그.
- [`memory/onboarding.html`](memory/onboarding.html) — 구조·개발환경·query 라이프사이클. ⚠ 살아있는 문서(§11 규칙대로 갱신).
- [`memory/trouble_shootings/`](memory/trouble_shootings/README.md) — 도메인별 증상·원인·해결·교훈. 한 도메인 작업 전 훑을 것.

## 배포 토폴로지

**서버와 클라이언트는 다른 머신이다.** 여러 사용자의 클라이언트가 서버 1대에 동시 접속한다.
- **서버** — Ubuntu 22.04 · Python 3.10+. 이 리포가 띄우는 것은 DeepAssist(8000)뿐, LiteLLM(4000)·vLLM(8080)은 리포 밖.
  `start.sh`·health의 `localhost`는 서버 호스트 기준.
- **클라이언트** — Windows/Linux VSCode(vsix 빌드 Node 20+). 파일·셸 도구를 **자기 OS에서** 실행.
- **연결** — `ws://<서버-IP>:8000`(`DEEPASSIST_HOST=0.0.0.0`, 방화벽 8000 개방).

## ⚠ 서버 코드 불변식 (서버측을 고칠 때 매번 확인)

**멀티 OS — 서버는 클라 OS를 가정하지 않는다.** 경로는 해석하지 않고(존재 확인 · 결합 · OS 판별 금지) **불투명 라벨**로 위임한다
(Windows `C:\...`와 Linux `/home/...`이 함께 온다 · CRLF/LF · 인코딩). 예외는 구분자 통일 하나 → `deepassist/tools/CLAUDE.md`. 셸 감지·위험명령 차단은 **클라 tool-executor 책임**.

**다중 클라이언트 — 단일 프로세스·단일 이벤트 루프에 여러 사용자 세션이 탄다.** "내 세션 하나"만 생각하면 남의 세션을 망가뜨린다.
- **이벤트 루프를 막지 마라.** 동기 CPU/IO·무거운 지연 import는 `asyncio.to_thread` → `deepassist/tools/CLAUDE.md`. CLI 생성도 루프를 잡는다 — SDK를 부르는 경로는 `spawn_gate`를 지난다 → `deepassist/CLAUDE.md`
- **가변 상태는 연결 단위로만**(`Session`/`AsyncBridge`). 모듈 수준 가변 상태 금지 → `deepassist/CLAUDE.md`
- **MCP handler가 닿는 상태의 동기화 객체는 `threading` 계열.** SDK가 handler를 다른 루프/스레드에서 부를 수 있다. 서버 루프에서만 쓰는 대기(`asyncio.Event` · `Lock` · `Queue`)는 asyncio로 둔다.
- **공유 자원(`AGENT_CWD`·`~/.claude`·rag 캐시)은 세션 소유가 아니다.** 회수는 자기 것만 확실한 키로 → `deepassist/ws/CLAUDE.md`
- **검증은 실측으로.** 다중 클라 문제는 단일 클라 테스트를 100% 통과한다 — 루프 tick 지연을 재고 여러 대를 동시에 붙인다.

**멀티 에이전트 — 턴 상태는 메인과 병렬 서브에이전트가 공유한다.** 서브에이전트는 같은 위임 MCP 서버를 쓰고
handler는 **누가 불렀는지 모른다**(§11). 턴 단위로 세거나·안내를 주입하거나·게이트를 거는 코드는 ① 병렬 호출이 섞여도
문구가 거짓이 되지 않는가 ② 임계가 교차 호출로 오탐을 내지 않는가를 확인하고, 호출자 구분이 필요하면 **지금은 불가능하다**는
전제로 설계해 한계를 `deepassist/tools/CLAUDE.md`에 적는다.

## 명령어 · 설치

[`README.md`](README.md) "개발 › 자주 쓰는 명령"(설치·기동·문법 검사·테스트·vsix 빌드). **`tests/`는 부분 커버리지다** —
네트워크·SDK 없는 순수 계약만 덮으므로 그 밖은 문법 검사와 실측 하네스(`tools/harness/`)로 확인한다.

**검증 시 `.env`가 없으면 `.env.sample`을 참조한다.** `.env`는 사용자 관리 파일이다 — 만들거나 복사하지 말 것. 노브 실효값은
`.env.sample`로 판단하고, `config.py` 기본값과 다르면 둘 다 적는다. 결론에는 "`.env.sample` 기준"임을 밝힌다.

## Git 정책

> ⚠️ **커밋·푸시는 언제나 `main`에만. 사용자가 명시적으로 요청하지 않는 한 브랜치·PR을 만들지 말 것**(단일 사용자 로컬 운용).
> 전제: `.claude/settings.json`의 `worktree.bgIsolation: "none"`.

- 커밋 메시지: 제목 `[FIX]/[DIAG]/docs` 등 + 본문 `증상/원인/수정/검증`.
- `.gitignore`: `.env`·`.env.*`·`__pycache__`·`*.pyc`·`deepassist-vscode/node_modules`·`deepassist-vscode/dist`·`/dist/client`·`*.vsix`. `.env.sample`은 추적.

## 아키텍처 요약

- **SDK는 서버, 워크스페이스 도구는 클라.** 내장 도구를 끄고(`config.DISABLED_BUILTINS`) 같은 책임의 위임 MCP 도구
  (`tools/delegated.py`)가 `tool_request`/`tool_result`로 클라에 맡긴다(§5.2). 첨부 경로·스니펫도 클라 소유 — 서버는 경로를 라벨로만 제시한다.
- **요청 경로** — `main.py`(/ws) → `ws/handler.py` → `orchestrator.run()` → `_build_options()` → `_sdk_query()`(SDK `query()` 래퍼) → `_translate()`.
- **브리지** — `ws/bridge.py`(`asyncio.Future` + 소유 루프). SDK가 위임 handler를 다른 루프·스레드에서 부를 수 있어 완료·전송은 소유 루프로 넘긴다.
- **LLM** — SDK → `ANTHROPIC_BASE_URL`(외부 LiteLLM) → vLLM/OpenAI. 자격증명 조립은 `llm/env.py` 한 곳.
- **문서 RAG(서버직접)** — `rag/`(자기완결, 마크다운 전용)를 `tools/knowledge.py`가 위임 없이 호출, `mcp__knowledge__rag_search` 하나로 노출.
  코드 RAG는 폐기(소스는 위임 도구로 클라 워크스페이스에서).
- **외부 MCP** — `.env`의 `DEEPASSIST_MCP_SERVERS`(JSON)를 orchestrator가 SDK `mcp_servers`에 병합.

## ⚠ 최우선 원칙: 회피·은폐 금지, 근본 원인을 제거한다

**문제가 생기면 덮지 말고 근본 원인을 찾아 제거한다.** 이 원칙은 아래 모든 규칙에 우선한다. 증상을 없애는 것은 문제를
더 찾기 어려운 곳으로 옮길 뿐이고, 이 저장소에서 실제로 반복된 사고다.

**금지(= 덮어버리기):** 기능을 꺼서 증상 없애기(실제 사례 `ALLOW_SUBAGENTS=0` — 진짜 원인은 회수 도구 미승인) ·
오류·경고 삼키기(정상 부산물로 **입증된** 것만 분류해 낮추고 미분류 예외는 트레이스백 유지) · 하류 방어로 상류 결함 상쇄 ·
재시도·타임아웃·지연을 늘려 경합 가리기 · "원인 불명이지만 되더라".

**해야 할 것:**
1. **재현부터.** 비결정적 증상은 경합의 지문 — 시행을 반복해 **불량률을 수치로** 잰다.
2. **원인을 한 문장으로 쓸 수 있을 때** 고친다.
3. **음성 대조** — 수정 전 코드에서 같은 테스트가 **실패하는지** 확인한다(가짜 통과 전례 있음).
4. **원인·경위·교훈을 남긴다** — `memory/trouble_shootings/<도메인>.md` + 필요 시 `docs/rev_history/`.
5. **부득이 우회하면 우회임을 명시한다** — docstring과 트러블슈팅 로그에 남은 근본 원인을 함께.

> 같은 문제가 **반복 재발**하면, 다음에 고칠 것은 또 하나의 추측이 아니라 **원인을 판별할 수단**(로그·계측·재현 하네스)이다.

## 이 저장소에서 지켜야 할 것들

- **Claude Agent SDK가 core agent다 — 중복 제어 금지.** SDK가 하는 일(에이전트 루프·도구 실행 결정·서브에이전트 스폰·계획/재시도)을
  재구현하거나 스트림을 가로채 강제하지 말 것. DeepAssist의 역할은 **① `query()` 옵션 조립 ② 클라이언트 흐름 제어**뿐이고,
  SDK 동작 변경은 **옵션으로만** → [`deepassist/CLAUDE.md`](deepassist/CLAUDE.md).
- **`deepassist/config.py`가 서버 환경변수의 SSOT**(문서 RAG 블록은 `rag/config.py`, `GTAS_*`는 클라 빌드 주입). 값·기본값을 다른 곳에 복제하지 말 것.
- **`deepassist/protocol.py` 필드명은 확장 `ws-client.ts`와 완전 일치.** 위임 `tool_name`(`config.CLIENT_TOOL_NAME`)도 확장 `tool-executor`와 일치.
- **SDK 연동은 런타임 미검증.** 옵션 kwarg·SDK 메시지 필드·`@tool` 스키마 가정은 **모듈 머리말·docstring과 `architecture.md` §11.2**에
  `⚠ 검증(§11)`로 표시. `_translate()`는 `type(msg).__name__`+`getattr`로 방어 처리 — 이 패턴 유지.
- **SDK 의존 모듈은 지연 import**(`_build_options()` 내부) — SDK 미설치 시에도 서버가 부팅돼야 한다.
- **언어**: docstring·UI 메시지·프롬프트는 **한국어**, 식별자는 **영어**(PEP 8). 영어 용어는 억지로 옮기지 않고 간결한 논문체로 쓴다.
- **함수 본문에는 주석을 두지 않는다.** 근거·장애 경위·외부 계약 가정은 **모듈 머리말·docstring·스코프 `CLAUDE.md`·`memory/trouble_shootings/`**
  에 한 곳만(중복 금지). 린터 pragma(`# noqa`·`# type: ignore`)와 테스트가 잘라 읽는 마커(`# >>> *-BEGIN`)는 계약이므로 예외.
- **문서에 코드 줄번호를 쓰지 않는다** — 심볼 이름으로 가리킨다.

### `CLAUDE.md`에 적는 것 · 적지 않는 것

`CLAUDE.md`는 그 폴더를 만지는 모든 세션의 컨텍스트에 통째로 실린다. 길어지면 규칙이 묻힌다.

- **적는다** — 어기면 조용히 깨지는 규칙(한 줄 + 이유 한 구절) · 함께 바꿀 곳(한 세트) · 상세·고정 테스트·실측 하네스의 위치.
- **적지 않는다** — 사고 경위 · 날짜 · 실측 수치 · 버전 · 커밋(→ `memory/trouble_shootings/` · `docs/rev_history/`) · 동작 설명(→ 모듈 머리말·docstring) ·
  설계 근거와 기각안(→ `docs/design/` · ADR).
- **규칙은 한 곳에만** — 그 규칙이 제약하는 파일에 가장 가까운 폴더의 `CLAUDE.md`. 다른 파일에서는 절 이름으로 가리킨다. 아래 확산 표에는 체인과 포인터만 둔다.
- **다른 문서·코드가 절 제목을 인용해 가리킨다** — 제목의 핵심 문구를 바꾸면 인용한 곳도 고친다.
- 규칙을 더할 때 같은 절의 낡은 줄을 지운다. 한 절이 화면 한 장을 넘으면 상세를 옮길 때다.

## 변경 시 확산(ripple) 확인 — 필수 절차

**한 곳을 바꾸면 그 값/계약을 참조하는 모든 곳을 함께 고친다.** 한쪽만 고치면 다른 파일·다른 OS·클라에서 조용히 깨진다.
변경 후 `python -m py_compile ...`·`bash -n ...`. 값·계약은 **SSOT 한 곳**에 두고, 부득이 복제한 값은 이 표에 등재한다.

표는 **체인(→) · 한 세트로 맞출 짝(↔) · 상세의 위치**만 적는다. 금지 사항·고정 테스트·실측 하네스는 가리킨 스코프 파일의 절에 있다.
공통 규칙 둘: ① **와이어 필드는 추가만** — 광고·필드가 없으면 종전 동작(구버전 클라·구 서버 호환). ② **클라(`deepassist-vscode/`) 동작을 바꾸면
`package.json` version 상향**(서버 `deepassist/__init__.py` `__version__`과 같은 번호) — 안 올리면 아무에게도 업데이트 알림이 가지 않는다.

| 바꾸는 것 | 체인 · 한 세트 · 상세 |
|---|---|
| **포트**(8000·4000·8080) | `.env(.sample)` · `start.sh` · `config.py` · `README.md`·`CLAUDE.md` · 클라 `gtas.serverUrl` · `GTAS_SERVER_URL` · 외부 LiteLLM·vLLM 실행 설정 |
| **클라가 접속할 서버 주소**(`GTAS_SERVER_URL`) | `.env(.sample)` → `build_client.sh` → esbuild define → `extension.ts`. 소스 하드코딩 금지 · 빈 값·자리표시자면 게시 거부. 상세: `deepassist-vscode/CLAUDE.md` "기본 서버 주소는 빌드 시점에" |
| **접속 사용자 신원**(`GTAS_DIRECTORY_URL`) | 조회·파싱은 클라(`util/identity.ts`), 서버는 헤더를 로그로만(인증이 아니라 관측 라벨). 한 세트: 헤더 이름(`ws-client.ts` `setIdentity` ↔ `ws/handler.py` `_IDENTITY_HEADERS`) · 사유(detail) 길이 상한 120(`MAX_DETAIL_LEN` ↔ `_IDENTITY_DETAIL_MAX_LEN`) · 거절 close 4401(`DEEPASSIST_REQUIRE_IDENTITY`). 상세: `deepassist-vscode/CLAUDE.md` "신원은 클라가 만들고" · `deepassist/ws/CLAUDE.md` |
| **클라 egress HTTP**(사내 CA·프록시) | SSOT `deepassist-vscode/src/util/http-dispatcher.ts` — CA는 웹 도구와 신원 조회가 공유, **프록시는 공유하지 않는다**. 상세: `deepassist-vscode/CLAUDE.md` "egress HTTP는 한 곳에서" |
| **클라 배포·자동 업데이트**(`DEEPASSIST_CLIENT_DIST_DIR`) | 게시 `build_client.sh` → 서빙 `main.py` `/api/client/*` → 판정 `client_dist.read_manifest`(매니페스트는 신뢰 경계 밖) → 통지 `session_init.client_update`. 게시 순서·원자성과 "방금 만든 그 버전만 게시"가 계약. ⚠ 클라 저장 형식(세션 기록 · 화면 사본 · 포인터)을 바꾸면 구버전 고정 자료 테스트(`test/legacy-transcripts.test.js`) · 실측 `vscode_upgrade_e2e.py --scenario legacy`. 상세: `deepassist-vscode/CLAUDE.md` "빌드" · "`version`은 배포 조건" · ADR-0008 · `docs/ops/client-update-test.html` |
| **SDK·CLI 버전**(`requirements.txt` `claude-agent-sdk==`) | **정확한 고정** — SDK가 함께 담은 CLI가 실행 CLI(`sdk_cli.py` → `cli_path`). 하한(`>=`)으로 되돌리지 말 것. 바꾸면 기능별 하한 상수(`subagent._SDK_RECOMMENDED` · `steer._SDK_MIN_FOR_STEER` · `transcript_restore._SDK_MIN_FOR_RESTORE`) · `cli_cache.py` 가정 대조 + 하네스 세트 결과를 커밋 `검증`에. 상세: `deepassist/CLAUDE.md` "SDK·CLI 버전은 고정이다" |
| **CLI 생성 차례 · SDK 버전 확인**(`spawn_gate` · `CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK`) | `main.py`(`app.state.spawn_gate`) → `ws/handler.py` → `Session.spawn_gate` → `orchestrator.run()` · `_synthesize` → `spawn_gate.gated`. SDK를 부르는 새 경로는 게이트를 지나는 transport를 넘긴다. 상세: `deepassist/CLAUDE.md` `spawn_gate.py` |
| **SDK stdout 프레임 상한 · 스트림 파손 관측** | `.env(.sample)` → `config.py`(SSOT) → `orchestrator` · `ws/session.py` · `tools/__init__.py`. 상한을 올리는 것은 완화다. 상세: `deepassist/CLAUDE.md` "SDK stdout 프레임에는 상한이 있다" |
| **컨텍스트 창 · 압축 알림 · 점유 안내**(`VLLM_MAX_CONTEXT_TOKENS`·`OPENAI_MAX_CONTEXT_TOKENS`·`DEEPASSIST_CONTEXT_WARN_PERCENT`) | `.env(.sample)` → `config.py` → `llm/providers.py`(`env_max_context_tokens`) → `llm/registry.py` → `llm/env.py`(`CLAUDE_CODE_MAX_CONTEXT_TOKENS`) → `orchestrator`(`_relay_compaction` · `_relay_cli_status` · `_note_context_usage`) · `turn_summary` · `main.py` health. 값은 모델 최대치가 아니라 **실제 서빙 길이**. 초과 문구 변환은 리포 밖 LiteLLM 콜백(`tools/litellm/ptl_hook.py` ↔ `litellm.config.sample.yaml`). 상세: `deepassist/llm/CLAUDE.md` ⑤ · `deepassist/CLAUDE.md` "오류는 사용자에게 도달" · `docs/design/context-window.html` · ADR-0009 |
| **이미지 입력**(`DEEPASSIST_VISION_MODELS`·`DEEPASSIST_IMAGE_MAX_BYTES`) | `.env(.sample)` → `config.py`(`vision_allowed` · `_fit_image_bytes` · `image_limits`) → `ws/handler.py`(`session_init.config` 광고) → `tools/delegated.py`(`_image_block` · `_spool_image_result`) ↔ 클라 `util/image-sniff.ts` · `executor/tool-executor.ts` · `util/pasted-images.ts` · `providers/chat-controller.ts` · `webview/chat`. 한 세트: 매직 바이트 판별(`_sniff_image` ↔ `sniffImage`) · 모델 판정(`vision_allowed` ↔ `visionAllowed`) · 원본 상한(WS 16MiB − 클라 output 4MiB − 여유). 넘길지는 **이 턴의 모델**로 서버가 정한다. 상세: `deepassist/tools/CLAUDE.md` "이미지 결과" · `deepassist-vscode/CLAUDE.md` "이미지 첨부" · `docs/design/image-input.html` |
| **도구 결과 크기 · WS 수신 상한**(`DEEPASSIST_WS_MAX_SIZE`) | 한 세트: 서버 `config.WS_MAX_SIZE`(16MiB) ↔ 클라 `src/util/tool-result-cap.ts` `TOOL_RESULT_MAX_BYTES`(4MiB). 서버 상한을 8MiB 아래로 내리면 클라 값도. 상세: `deepassist/tools/CLAUDE.md` "관측" · `deepassist-vscode/CLAUDE.md` "도구 결과에는 바이트 상한이 있다" |
| **오류를 사용자에게 보이는 방식**(`MT.ERROR`) | `orchestrator._ERROR_HINTS`(순서가 우선순위) → `MT.ERROR` → 클라 `session/chat-session.ts` → webview 오류 카드. 토스트만으로 끝내지 말 것. 상세: `deepassist/CLAUDE.md` "오류는 사용자에게 도달해야 한다" · `deepassist-vscode/CLAUDE.md` "오류는 대화에 남긴다" |
| **WS keepalive · 끊김 처리** | 계층 셋(uvicorn PING · 앱 ping · 도구 heartbeat), 끊기면 그 턴이 취소된다. 한 세트: `ping.seq` → `pong.seq` · `pong.turn_running`(`protocol.py` ↔ `ws/handler.py` `pong_payload` ↔ `ws-client.ts`) — 클라가 턴을 잃었는지는 이 필드로 판정한다(시간으로 추정하지 않는다). 상세: `deepassist/ws/CLAUDE.md` "keepalive는 3계층" · `deepassist-vscode/CLAUDE.md` "재연결 상태머신" |
| **세션 기록의 클라 보존**(`DEEPASSIST_TRANSCRIPT_*` · `sdk_transcript_*`) | `config.py` → `transcript_sync.py` · `transcript_restore.py` · `ws/registry.py` → `ws/handler.py` · `ws/session.py` → `protocol.py` ↔ 클라 `ws-client.ts` · `src/transcript/`. 한 세트: 퇴거 close 4409(`ws/registry.EVICT_CLOSE_CODE` ↔ `EVICTED_CLOSE_CODE`) · 복원 SDK 하한(`transcript_restore._SDK_MIN_FOR_RESTORE` ↔ `requirements.txt`). ⚠ 기동 정리가 `AGENT_CWD`의 세션 기록과 거기서 도는 SDK CLI를 지운다 — 거기서 손으로 `claude`를 돌리지 말 것. 상세: `deepassist/CLAUDE.md` `transcript_sync.py` · `transcript_restore.py` · `deepassist/ws/CLAUDE.md` · `deepassist-vscode/CLAUDE.md` "세션 기록은 클라가 보존한다" · `docs/design/client-owned-transcript.html` |
| **대화 탭**(`features.MULTI_TAB_ENABLED` · `MAX_CHAT_SESSIONS` · `gtas.chat.openTabs`) | 클라만(서버·와이어 무변경, ADR-0017). `features.ts` → `session/session-manager.ts` → `session/chat-session.ts` · `session/open-tabs.ts` ↔ `providers/chat-panel.ts` · `util/chat-group-lock.ts` · `providers/status-bar.ts` · `webview/chat/history.js` · `main.js`. 끝내는 절차의 순서가 계약 · 실행기·실행 표시·포인터는 세션 단위. 상세: `deepassist-vscode/CLAUDE.md` "대화 탭" · `docs/design/multi-session-tabs.html` |
| **수정 파일 카드 · 되돌리기**(`turn_changes` · `change_sets` · `user_reject_change`) | `executor/turn-changes.ts` → `tool-executor.ts`(`revertChange` · `restoreChange`) → `session/chat-session.ts` → `transcript-buffer.ts` → `webview/chat/main.js` ↔ 서버 `Session.note_change_feedback`. 상세: `deepassist-vscode/CLAUDE.md` "수정 파일" · ADR-0019 |
| **채팅으로 가는 메시지 종류**(서버→확장→webview) | 확장 `transcript-buffer.ts` 분류표 + `webview/chat/main.js` `dispatch()`. 분류표에 없으면 탭을 닫았다 열 때 사라진다. 상세: `deepassist-vscode/CLAUDE.md` "채팅 표면은 하나" |
| **WS 메시지 필드**(`protocol.py`) | 확장 `ws-client.ts` 타입 + 확장 src. 1글자만 달라도 조용히 무시/오동작 |
| **워크스페이스 도구 추가/삭제** | **`tools/registry.py`가 SSOT** — `config.DELEGATED_TOOLS`·`DISABLED_BUILTINS`·`CLIENT_TOOL_NAME`·`delegated.py`·`allowed_tools`가 파생. 손으로 맞출 곳은 `prompts.py` 지침 · `delegated.py`의 도구별 표 · 클라 `tool-executor.ts`. 서버 쪽 내장 도구는 `SERVER_SIDE_BUILTINS`(`llm/env.py`의 `CLAUDE_CODE_DISABLE_CRON`과 한 쌍). 상세: `deepassist/tools/CLAUDE.md` "도구 추가/삭제" |
| **위임 도구의 범위 인자 · 상한**(`DEEPASSIST_READ_MAX_LINES`·`GREP_MAX_MATCHES`·`GLOB_MAX_LIMIT`) | 선언·상한·지침이 한 세트(ADR-0010): `tools/registry.py` → `delegated._clamp_range_args`(값은 `config.py`) → `prompts.py` + `orchestrator._ERROR_HINTS` + 별칭 표 `_BUILTIN_ARG_ALIASES`. `read` 결과 헤더는 클라 문구이자 서버 계약. 상세: `deepassist/tools/CLAUDE.md` "범위 인자" |
| **웹 도구**(`web_search`·`web_fetch`) | `registry.py`(`shadows_builtin`) + `prompts.py` + 클라 `tool-executor.ts`. 모든 웹 egress는 클라 PC에서. 상세: `deepassist/tools/CLAUDE.md` "웹 도구" |
| **서브에이전트**(`DEEPASSIST_ALLOW_SUBAGENTS`·`_SUBAGENT_*_TOOLS`) | `config.py` → `orchestrator`(`_build_options` — 도구 목록은 `subagent.py`의 `_SUBAGENT_*` · `task_*` 분기 · `_end_gate`) · `skills.py`(`context: fork` 점검) + `prompts.py` + `turn_summary` + `llm/env.py`(`MODEL_CAPABILITIES` · 세션 상태 이벤트). CLI를 끝내는 것은 SDK다 — 게이트는 입력을 닫을 시점만 정한다. 한 세트: SDK 하한(`requirements.txt` ↔ `subagent._SDK_RECOMMENDED` · `_SDK_MIN_FOR_BG_NOTIFICATIONS`). 상세: `deepassist/CLAUDE.md` "턴 종료" · "서브에이전트" · `docs/concepts/subagent-spawn-vs-harvest.html` |
| **실행 중 추가 지시**(`DEEPASSIST_STEER*` · `user_steer`/`steer_status`) | `config.py` → `steer.py`(SSOT) → `ws/handler.py` · `orchestrator` · `hooks.py` · `turn_summary` → `protocol.py` ↔ 클라 `ws-client.ts` · `chat-controller.ts` · `transcript-buffer.ts` · `webview/chat`. 전달은 CLI 큐가 한다(ADR-0015). 한 세트: SDK 하한(`steer._SDK_MIN_FOR_STEER` ↔ `requirements.txt`). 상세: `deepassist/CLAUDE.md` `steer.py` · `deepassist-vscode/CLAUDE.md` "실행 중 추가 지시" · `docs/design/mid-turn-steering.html` |
| **스킬**(`DEEPASSIST_SKILLS_DIR`·`DEEPASSIST_SKILLS`·`DEEPASSIST_SESSION_SKILLS_ROOT`·`USER_SKILL_MAX_*`·`DEEPASSIST_SKILL_MARKET_URL`·`skills_sync`) | `config.py` → `skills.py`(SSOT) → `main.py` → `ws/handler.py` · `ws/skills_sync.py` → `orchestrator` · `hooks.py` ↔ 클라 `ws-client.ts` · `src/skills/` · `webview/`. `setting_sources=[]` 유지 — 스킬은 `plugins`로 고른 턴에만(ADR-0014). 복제 한 세트: 스킬 id 형식(`tests/test_skill_id_pair.py`) · 사용자 스킬 규칙(`src/skills/skill-rules.ts`, `tests/test_skill_rules_pair.py`). 상세: `deepassist/CLAUDE.md` `skills.py` · `deepassist-vscode/CLAUDE.md` "스킬" · `docs/ops/default-skills.html` |
| **LLM 프로바이더 · 모델 목록 · 모델 이름**(`DEEPASSIST_DEFAULT_PROVIDER`·`OPENAI_*`·`VLLM_*`·`*_MODELS`) | `.env(.sample)` → `config.py` → `llm/registry.py`(프로바이더 SSOT) · `llm/providers.py` `env_models()`(목록 SSOT) → `ui_meta()` → session_init → 클라 설정 패널(`capabilities`로 그려져 vsix 재배포 불필요). 값 해석은 `llm/base.py` `resolve()` 한 곳. 이름 네임스페이스는 LiteLLM `model_name` 하나(ADR-0004) — CLI 별칭도 `llm/env.py` `MODEL_ALIAS_ENV`가 이 턴의 모델로 묶는다. ⚠ `OPENAI_API_KEY`는 webview로 내려간다 — 다중 사용자 서버에서는 `.env`를 비울 것. 상세: `deepassist/llm/CLAUDE.md` ①~④ |
| **외부 LiteLLM 접속**(`ANTHROPIC_BASE_URL`·`DEEPASSIST_LITELLM_KEY`·`DEEPASSIST_AUTH_MODE`) | 조립은 `llm/env.py` `build_agent_env()` 한 곳. `byok`(기본)는 리포 밖 LiteLLM `config.yaml` 전제 — 깨지면 "연결 테스트는 통과하는데 에이전트만 인증 실패". 상세: `deepassist/llm/CLAUDE.md` ⑤ |
| **`CLAUDE_CONFIG_DIR`** | env 노브 없음 — `.env`·`main.py`·`options.env` 어디에도 넣지 말 것(`config._pin_claude_config_dir()`가 상속값 제거). 경위: `memory/trouble_shootings/core-infra.md` |
| **클라 LLM 설정 저장소** | 칸을 프로바이더끼리 공유하지 말 것(ADR-0005). 모델 `gtas.providerConfigs` · 키 `deepassist.apiKeys`. 상세: `deepassist-vscode/CLAUDE.md` "LLM 설정은 프로바이더 단위다" |
| **RAG `top_k`** | SSOT `rag/config.py` `DEFAULT_TOP_K`. ⚠ `deepassist/tools/registry.py`의 `rag_search` `extra_kwargs`에 리터럴 복제 — 둘 다(`tests/test_rag_config.py`). 상세: `rag/CLAUDE.md` |
| **RAG 임베딩·리랭커**(`EMBEDDING_*`·`RERANKER_*`) | SSOT `rag/config.py` → `rag/base.py` → `rag/search.py` → `tools/knowledge.py`. 키 우선순위 `provider_config.rag_api_key` → `api_key` → `DEEPASSIST_LITELLM_KEY`(ADR-0016, 클라 `ws-client.ts` `ragApiKey`) — `rag_api_key`를 `api_key`에 섞지 말 것. 임베딩 모델 변경 = DB 재구축. 상세: `rag/CLAUDE.md` |
| **서버 코드 일반** | 위 "서버 코드 불변식" 전체 |

## 구현 후 회귀 점검 — 커밋 전 마지막 단계

**동작 확인으로 끝내지 말고 "무엇을 깨뜨렸을 수 있는가"를 훑는다.**
- 종료·정리 경로에 추가 → 마지막 통지(`agent_complete`)를 막지 않는가
- 버퍼·배치·비동기 → 이벤트 순서 역전 · 버퍼에 갇혀 안 나가는 경로
- 와이어 계약 변경 → 구버전 클라가 종전대로 도는가(필드는 추가만)
- 턴/세션 상태 추가 → `begin_turn`에서 비울지를 근거로 답할 수 있는가 · 서브에이전트의 병렬 호출이 섞여도 맞는가
- 방어 코드 손댐 → 그게 실제로 불리는가("있다" ≠ "동작한다")
- 표시 변경 → 같은 데이터의 다른 표면(복사·요약 카드)이 함께 깨지지 않는가
- 테스트 추가 → 수정 전 코드에서 실패하는가(음성 대조)

고치지 않기로 한 것은 커밋 `검증` 절에 **미확인으로 명시**한다.
