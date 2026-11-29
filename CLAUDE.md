# CLAUDE.md

리포 전역 규칙. **도메인 상세는 각 폴더의 스코프 `CLAUDE.md`에 있다** — 여기 없는 내용은 문서 지도를 따라갈 것.

## 무엇인가

VSCode UI 기반 AI 코딩 에이전트/오케스트레이터. 현재는 Claude Agent SDK를 core agent로 쓰고,
**DeepAssist**(서버측 오케스트레이션 계층)가 SDK `query()` 옵션을 조립해 워크스페이스 도구를 WebSocket으로
VSCode 확장에 위임한다. LLM API는 추상화 계층(현재 LiteLLM)을 거친다.

## 문서 지도

- [`docs/reading/`](docs/reading/index.html) — 코드를 실행 순서대로 낭독하는 입문 가이드 12편("이 줄이 무슨 뜻인가"). ⚠ 살아있는 문서.
- [`docs/design/architecture.md`](docs/design/architecture.md) — 권위 있는 설계. 코드의 `§N`이 이 문서의 절.
- [`docs/adr/`](docs/adr/index.html) — 결정의 근거와 기각안. 뒤집힌 ADR은 지우지 말고 `대체됨` + 후속 링크.
- [`docs/concepts/`](docs/concepts/async-bridge-roundtrip.html) — 메커니즘 하나를 서사로. 그 영역을 처음 만지기 전에.
- [`docs/observability/`](docs/observability/turn-summary-barren.html) — 로그 읽는 법(barren 판정 · 끊김 진단 · [`sdk_stream_broken`](docs/observability/sdk-stream-broken.html)). ⚠ 판정식·문구를 바꾸면 같은 커밋에서.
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

**멀티 OS — 서버는 클라 OS를 가정하지 않는다.** 경로는 파싱·정규화하지 않고 **불투명 라벨**로 위임한다
(Windows `C:\...`와 Linux `/home/...`이 함께 온다 · CRLF/LF · 인코딩). 셸 감지·위험명령 차단은 **클라 tool-executor 책임**.

**다중 클라이언트 — 단일 프로세스·단일 이벤트 루프에 여러 사용자 세션이 탄다.** "내 세션 하나"만 생각하면 남의 세션을 망가뜨린다.
- **이벤트 루프를 막지 마라.** 동기 CPU/IO·무거운 지연 import는 `asyncio.to_thread` → `deepassist/tools/CLAUDE.md`. CLI 생성도 루프를 잡는다 — SDK를 부르는 경로는 `spawn_gate`를 지난다 → `deepassist/CLAUDE.md`
- **가변 상태는 연결 단위로만**(`Session`/`AsyncBridge`). 모듈 수준 가변 상태 금지 → `deepassist/CLAUDE.md`
- **동기화 객체는 `threading` 계열.** SDK가 MCP handler를 다른 루프/스레드에서 부를 수 있다.
- **공유 자원(`AGENT_CWD`·`~/.claude`·rag 캐시)은 세션 소유가 아니다.** 회수는 자기 것만 확실한 키로 → `deepassist/ws/CLAUDE.md`
- **검증은 실측으로.** 다중 클라 문제는 단일 클라 테스트를 100% 통과한다 — 루프 tick 지연을 재고 여러 대를 동시에 붙인다.

**멀티 에이전트 — 턴 상태는 메인과 병렬 서브에이전트가 공유한다.** 서브에이전트는 같은 위임 MCP 서버를 쓰고
handler는 **누가 불렀는지 모른다**(§11). 턴 단위로 세거나·안내를 주입하거나·게이트를 거는 코드는 ① 병렬 호출이 섞여도
문구가 거짓이 되지 않는가("지금 받은 이 결과를 쓰라"는 누구에게든 맞다) ② 임계가 교차 호출로 오탐을 내지 않는가를 확인하고,
호출자 구분이 필요하면 **지금은 불가능하다**는 전제로 설계해 한계를 `tools/CLAUDE.md`에 적는다.

## 명령어 · 설치

[`README.md`](README.md) "개발 › 자주 쓰는 명령"(설치·기동·문법 검사·테스트·vsix 빌드). **`tests/`는 부분 커버리지다** —
네트워크·SDK 없는 순수 계약만 덮으므로 그 밖은 문법 검사와 실측 하네스로 확인한다. 클라이언트 확장은
`deepassist-vscode/`([`deepassist-vscode/CLAUDE.md`](deepassist-vscode/CLAUDE.md)).

**검증 시 `.env`가 없으면 `.env.sample`을 참조한다.** 개발 박스에는 `.env`가 없을 수 있다(사용자 관리 파일 — 만들거나 복사하지 말 것).
그때 노브 실효값은 `.env.sample`의 값으로 판단하고, 그것이 `config.py` 기본값과 다르면 둘 다 적는다. 결론에는 "`.env.sample` 기준"임을 밝힌다 —
배포 서버의 실제 `.env`는 다를 수 있다.

## Git 정책

> ⚠️ **커밋·푸시는 언제나 `main`에만. 사용자가 명시적으로 요청하지 않는 한 브랜치·PR을 만들지 말 것**(단일 사용자 로컬 운용).
> 전제: `.claude/settings.json`의 `worktree.bgIsolation: "none"`.

- 커밋 메시지: 제목 `[FIX]/[DIAG]/docs` 등 + 본문 `증상/원인/수정/검증`.
- `.gitignore`: `.env`·`__pycache__`·`*.pyc`·`deepassist-vscode/node_modules`·`dist`·`*.vsix`. `.env.sample`은 추적.

## 아키텍처 요약

- **SDK는 서버, 워크스페이스 도구는 클라.** 내장 도구를 끄고(`config.DISABLED_BUILTINS`) 같은 책임의 위임 MCP 도구
  (`tools/delegated.py`)가 `tool_request`/`tool_result`로 클라에 맡긴다. 첨부·활성 파일도 클라 소유(§5.2).
- **요청 경로** — `main.py`(/ws) → `ws/handler.py` → `orchestrator.run()` → `_build_options()` → `query()` → `_translate()`.
- **브리지** — `ws/bridge.py`(`asyncio.Future`). 위임 handler와 `query()` 루프가 같은 이벤트 루프에서 돈다.
- **LLM** — SDK → `ANTHROPIC_BASE_URL`(외부 LiteLLM) → vLLM/OpenAI. 자격증명 조립은 `llm/env.py` 한 곳.

상세: [`deepassist/CLAUDE.md`](deepassist/CLAUDE.md) · [`docs/design/architecture.md`](docs/design/architecture.md).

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
- **`deepassist/config.py`가 모든 환경변수의 SSOT.** 값·기본값을 다른 곳에 복제하지 말 것.
- **`deepassist/protocol.py` 필드명은 확장 `ws-client.ts`와 완전 일치.** 위임 `tool_name`(`config.CLIENT_TOOL_NAME`)도 확장 `tool-executor`와 일치.
- **SDK 연동은 런타임 미검증.** 옵션 kwarg·SDK 메시지 필드·`@tool` 스키마 가정은 **모듈 머리말·docstring과 `architecture.md` §11.2**에
  `⚠ 검증(§11)`로 표시. `_translate()`는 `type(msg).__name__`+`getattr`로 방어 처리 — 이 패턴 유지.
- **SDK 의존 모듈은 지연 import**(`_build_options()` 내부) — SDK 미설치 시에도 서버가 부팅돼야 한다.
- **언어**: docstring·UI 메시지·프롬프트는 **한국어**, 식별자는 **영어**(PEP 8). 영어 용어는 억지로 옮기지 않고 간결한 논문체로 쓴다.
- **함수 본문에는 주석을 두지 않는다**(2026-10-19 전면 제거). 근거·장애 경위·외부 계약 가정은 **모듈 머리말·docstring·스코프
  `CLAUDE.md`·`memory/trouble_shootings/`** 에 한 곳만(중복 금지). 린터 pragma(`# noqa`·`# type: ignore`)와 테스트가 잘라 읽는
  마커(`# >>> *-BEGIN`)는 계약이므로 예외.

## 변경 시 확산(ripple) 확인 — 필수 절차

**한 곳을 바꾸면 그 값/계약을 참조하는 모든 곳을 함께 고친다.** 한쪽만 고치면 다른 파일·다른 OS·클라에서 조용히 깨진다.
변경 후 `python -m py_compile ...`·`bash -n ...`. 값·계약은 **SSOT 한 곳**에 두고, 부득이 복제한 값은 이 표에 등재한다.

| 바꾸는 것 | 함께 확인/수정할 곳 |
|---|---|
| **포트**(8000·4000·8080) | `.env(.sample)` · `start.sh` · `config.py` · `README.md`·`CLAUDE.md` · 클라 `gtas.serverUrl` · `GTAS_SERVER_URL` · 외부 LiteLLM·vLLM 실행 설정 |
| **클라가 접속할 서버 주소**(`GTAS_SERVER_URL`) | `.env(.sample)` → `build_client.sh` → esbuild define → `extension.ts`. 소스 하드코딩 금지. ⚠ 값이 비거나 자리표시자(`<...>`)면 게시를 거부한다(`--allow-no-url`로만 강행) — 판정 SSOT `URLGUARD-BEGIN~END` · 자리표시자 판정은 esbuild.js와 한 쌍 `URLPLACEHOLDER-BEGIN~END`(`tests/test_client_url_guard.py`). 상세: `deepassist-vscode/CLAUDE.md` "기본 서버 주소는 빌드 시점에" |
| **접속 사용자 신원**(사번·이름·부서·내부IP / `GTAS_DIRECTORY_URL`) | 조회·파싱은 전부 클라(`util/identity.ts`), 서버는 헤더 6개를 로그로만. ⚠ 한 세트: 헤더 이름(`ws-client.ts` `setIdentity` ↔ `ws/handler.py` `_IDENTITY_HEADERS`) · 길이 상한 120 · 거절 close 4401(`tests/test_identity_gate.py`). 인증이 아니라 관측 라벨; `DEEPASSIST_REQUIRE_IDENTITY=1`(기본)이면 사번 없는 접속만 거절. 상세: `deepassist-vscode/CLAUDE.md` "신원은 클라가 만들고" · `deepassist/ws/CLAUDE.md` |
| **클라 egress HTTP**(사내 CA·프록시) | SSOT `deepassist-vscode/src/util/http-dispatcher.ts` — CA 조립은 웹 도구와 신원 조회가 공유, **프록시는 공유하지 않는다**(웹=인터넷, 신원=사내 직접). version 상향. 상세: `deepassist-vscode/CLAUDE.md` "egress HTTP는 한 곳에서" |
| **클라 배포·자동 업데이트**(`DEEPASSIST_CLIENT_DIST_DIR`) | 게시 `build_client.sh` → 서빙 `main.py` `/api/client/*` → 판정 `client_dist.read_manifest`(매니페스트는 신뢰 경계 밖) → 통지 `session_init.client_update`(필드 추가만). ⚠ 게시 순서·원자성이 계약(`PUBLISH-BEGIN~END`를 `tests/test_client_publish.py`가 실행). ⚠ 패키징이 실패하면 멈추고 **방금 만든 그 버전**만 게시한다(`PACKAGE-BEGIN~END`, `tests/test_client_package.py` — 옛 vsix를 새 버전으로 게시한 전례). ⚠ `package.json` version을 안 올리면 아무에게도 알림이 가지 않는다. ⚠ CLI 설치에는 이 창의 확장 폴더 · 사용자 데이터 · 프로필을 넘긴다(`update/cli-target.ts`) · vsix에는 코드 · 아이콘과 확장 루트 README만, 그 밖의 문서는 싣지 않는다(`test/vsix-contents.test.js`). 실측 `tools/harness/vscode_upgrade_e2e.py`(실제 VSCode에서 구버전 → 새 버전, `--layout default|extdir|profile`). 상세: `deepassist-vscode/CLAUDE.md` "`version`은 배포 조건" · ADR-0008 · `docs/ops/client-update-test.html` |
| **SDK·CLI 버전**(`requirements.txt` `claude-agent-sdk==`) | **정확한 고정이다 — SDK가 함께 담은 CLI가 실행 CLI**(`sdk_cli.py`가 `cli_path`로 넘긴다). 이 한 줄을 바꾸면 기능별 하한 상수(`subagent._SDK_RECOMMENDED` · `steer._SDK_MIN_FOR_STEER` · `transcript_restore._SDK_MIN_FOR_RESTORE`) 이상인지(`tests/test_sdk_version_gate.py` · `test_transcript_restore.py`) + 하네스 세트(`tool_search_probe.py` · `server_builtins_probe.py` · `skills_phase0.py` · `steer_phase0.py` · `subagent_parallel.py` · `context_overflow.py` · `image_phase0.py` · 운영 GLM `first_turn_ab.js`) 결과를 커밋 `검증`에. ⚠ 하한(`>=`)으로 되돌리지 말 것 — 재설치 한 번에 CLI가 바뀐다(2026-10-26 MCP 도구 지연 로딩). 상세: `deepassist/CLAUDE.md` "SDK·CLI 버전은 고정이다" |
| **CLI 생성 차례 · SDK 버전 확인**(`spawn_gate` · `CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK`) | `main.py`(`app.state.spawn_gate`) → `ws/handler.py`(생성자) → `Session.spawn_gate` → `orchestrator.run()`(추가 지시 켬 · 꺼짐) · `_synthesize` → `spawn_gate.gated`. ⚠ SDK를 부르는 새 경로는 게이트를 지나는 transport를 넘긴다(아니면 그 경로의 동시 생성이 루프를 다시 막는다) · 우리가 만드는 transport는 `spawn_gate.transport_options`를 거친다(승인 콜백의 stdio). ⚠ 버전 확인은 `config._skip_sdk_version_probe`가 끈다 — 켜면 그 기다림이 게이트 안에서 직렬화된다. 고정 `tests/test_spawn_gate.py` · `test_server_load.py` · 실측 `tools/harness/multi_tab_concurrency.py --users 8 --tabs 6`(`--strace`). 상세: `deepassist/CLAUDE.md` `spawn_gate.py` · `memory/trouble_shootings/ws-transport.md` |
| **SDK stdout 프레임 상한 · 스트림 파손 관측** | `.env(.sample)` → `config.py`(SSOT) → `orchestrator` · `ws/session.py` · `tools/__init__.py`. ⚠ 상한을 올리는 것은 완화다. 상세: `deepassist/CLAUDE.md` "SDK stdout 프레임에는 상한이 있다" |
| **컨텍스트 창 · 압축 알림 · 점유 안내**(`VLLM_MAX_CONTEXT_TOKENS`·`OPENAI_MAX_CONTEXT_TOKENS`·`DEEPASSIST_CONTEXT_WARN_PERCENT`) | `.env(.sample)` → `config.py` → `llm/providers.py`(`env_max_context_tokens` · `max_model_len` 대조) → `llm/registry.py` → `llm/env.py`(`CLAUDE_CODE_MAX_CONTEXT_TOKENS`) → `orchestrator`(`_relay_compaction` · `_relay_cli_status` · `_note_context_usage`) · `turn_summary` · `main.py` health. ⚠ 값은 모델 최대치가 아니라 **실제 서빙 길이**다 — 크게 적으면 압축 전에 400. ⚠ 프로세스 환경의 `CLAUDE_CODE_MAX_CONTEXT_TOKENS`는 config가 지운다(프로바이더를 가리지 않는 값). ⚠ 점유 안내는 창을 아는 프로바이더의 메인 대화에만. 초과 문구 변환은 리포 밖 LiteLLM 콜백(`tools/litellm/ptl_hook.py` ↔ `litellm.config.sample.yaml`). 클라 변경 없음(`status_update`). ⚠ 안내 기준(기본 85%)은 CLI의 압축 지점(262,144에서 약 87%)보다 낮게. 고정 `tests/test_context_window.py` · `test_ptl_hook.py` · 실측 `tools/harness/context_overflow.py`(CLI 직결) · `context_gateway.py`(실제 LiteLLM 경유). 상세: `deepassist/CLAUDE.md` ⑤ · `docs/design/context-window.html` · ADR-0009 |
| **이미지 입력**(`DEEPASSIST_VISION_MODELS`·`DEEPASSIST_IMAGE_MAX_BYTES`) | `.env(.sample)` → `config.py`(`vision_allowed` · `_fit_image_bytes` · `image_limits`) → `ws/handler.py`(`session_init.config.image_input` · `vision_models` · `image_limits` 광고) → `tools/delegated.py`(`_image_block` · 스풀 이미지 `_spool_image_result`) ↔ 클라 `util/image-sniff.ts`(판별 · 광고 해석) · `executor/tool-executor.ts`(`read`의 `image` 필드) · `util/pasted-images.ts`(붙여넣기 저장 · 보존) · `providers/chat-controller.ts`(`paste_image` · `pick_attachment` · `drop_uris`) · `webview/chat`(붙여넣기 · 드롭 · 📎 · 미리보기). ⚠ 한 세트: 매직 바이트 판별(서버 `_IMAGE_MAGIC` ↔ 클라 `sniffImage`) · 모델 판정(`vision_allowed` ↔ `visionAllowed`, `*` = 전체) · 원본 상한(WS 16MiB − 클라 output 4MiB − 여유). ⚠ 넘길지는 **이 턴의 모델**로 서버가 정한다(목록 밖 모델에 가면 400 → 그 대화의 이후 턴이 전부 실패). ⚠ 서버 스풀의 이미지는 텍스트로 읽지 않는다(CLI가 붙이는 `[Image: source: …]`). ⚠ "이미지로 보인다"는 안내(`prompts.image_guide(model)` · 첨부 절)도 이 턴의 모델로 판정한다. ⚠ 이미지가 든 대화(`Session.conversation_images` — 복원한 기록 포함, 새로고침에서만 비운다)에서 목록 밖 모델로 바꾼 턴의 거절은 `orchestrator._image_model_error`가 `llm_image_unsupported`(모델 변경 · 새로고침 안내)로 바꾼다 — 업스트림 문구가 아니라 서버가 아는 사실로 판정한다. 필드는 추가만 · 광고가 없으면 종전 동작. version 상향. 고정 `tests/test_image_result.py` · 클라 `test/image-sniff.test.js` · `read-image.test.js` · `chat-image-attach.test.js` · `pasted-images.test.js` · 실측 `tools/harness/image_phase0.py`(SDK·CLI) · `image_e2e.py`(실제 서버 + 실제 확장 코드) · `webview_chromium.py`(실제 Chromium의 webview) · `vscode_image_e2e.py`(실제 VSCode — Cmd+V · 📎 · 드롭 · 탭 재열기 · 재연결 · 세션 기록 동기화 · 서버 재기동 뒤 복원 · 첨부 칩 + 스킬 칩 배치(넓은 창 · 사이드바 폭), macOS · Linux(`xvfb-run`) · playwright-core — Windows는 점검표 `docs/ops/image-input-windows-test.html`). 상세: `docs/design/image-input.html` · `deepassist/tools/CLAUDE.md` "이미지 결과" · `deepassist-vscode/CLAUDE.md` "이미지 첨부" |
| **도구 결과 크기 · WS 수신 상한**(`DEEPASSIST_WS_MAX_SIZE`) | 한 세트: 서버 `config.WS_MAX_SIZE`(16MiB — 넘는 프레임은 uvicorn이 1009로 닫고 그 턴이 취소된다) ↔ 클라 `src/util/tool-result-cap.ts` `TOOL_RESULT_MAX_BYTES`(4MiB, `extension.ts`가 `tool_result`를 보내기 직전에 자르고 본문에 적는다). 서버 상한을 8MiB 아래로 내리면 클라 값도. version 상향. 고정 클라 `test/tool-result-cap.test.js` · 실측 `tools/harness/server_stability.py`(`overflow`). 상세: `deepassist/tools/CLAUDE.md` "관측" · `deepassist-vscode/CLAUDE.md` "도구 결과에는 바이트 상한이 있다" |
| **오류를 사용자에게 보이는 방식**(`MT.ERROR`) | `orchestrator._ERROR_HINTS`(순서가 우선순위) → `MT.ERROR` → 클라 `extension.ts` → webview 오류 카드. ⚠ 토스트만으로 끝내지 말 것. version 상향. 상세: `deepassist/CLAUDE.md` "오류는 사용자에게 도달해야 한다" · `deepassist-vscode/CLAUDE.md` "오류는 대화에 남긴다" |
| **WS keepalive · 끊김 처리** | 계층 셋(uvicorn PING · 앱 ping · 도구 heartbeat), 끊기면 그 턴이 취소된다 — `deepassist/ws/CLAUDE.md` "keepalive는 3계층" · `deepassist-vscode/CLAUDE.md` "재연결 상태머신". ⚠ 앱 ping/pong 필드는 한 세트: `ping.seq` → `pong.seq` · `pong.turn_running`(`protocol.py` ↔ `ws/handler.py` `pong_payload` ↔ `ws-client.ts`, 필드는 추가만 · 없으면 "모름"으로 둔다). 클라가 턴을 잃었는지는 이 필드로 판정한다 — 시간으로 추정하지 않는다. 고정 `tests/test_steer_handler.py` ↔ 클라 `test/ws-turn-probe.test.js` · `lost-turn-e2e.test.js`. version 상향 |
| **세션 기록의 클라 보존**(`DEEPASSIST_TRANSCRIPT_*` · `sdk_transcript_*`) | ⚠ 복원 상한 안내(`…_RESTORE_WARN_PERCENT`, 기본 80)는 `transcript_sync._note_restore_budget` — commit의 `restorable`과 같은 크기를 본다(상한 노브를 바꾸면 안내 비율도 그 값 기준). `config.py` → `transcript_sync.py` · `transcript_restore.py` · `ws/registry.py` → `ws/handler.py` · `ws/session.py` → `protocol.py` ↔ 클라 `ws-client.ts` · `src/transcript/`. ⚠ 한 세트: 퇴거 close 4409(`ws/registry.EVICT_CLOSE_CODE` ↔ `EVICTED_CLOSE_CODE`) · 복원 SDK 하한(`transcript_restore._SDK_MIN_FOR_RESTORE` ↔ `requirements.txt`). 필드는 추가만 · 노브 기본 켬(`0`이 롤백). ⚠ 기동 정리는 `AGENT_CWD`의 uuid 세션을 주인과 무관하게 지우고, 그 앞에서 거기서 도는 SDK CLI를 끝낸다(`reap_orphan_clis`) — 거기서 손으로 `claude`를 돌리지 말 것. 잠금이 바쁘면 `DEEPASSIST_INSTANCE_LOCK_WAIT`초 기다리고 그동안 `session_init`을 미룬다(`main._prepare_instance` ↔ `WSHandler`의 `startup`). 상세: `deepassist/ws/CLAUDE.md` · `deepassist-vscode/CLAUDE.md` "세션 기록은 클라가 보존한다" · `docs/design/client-owned-transcript.html`. ⚠ 워크스페이스 포인터는 **탭별 칸**이다(`gtas.chat.openTabs`의 항목마다 — 첫 항목은 옛 키 `gtas.transcript.activeConversation`에도 쓴다). 보존 기본값(30일 · 새로고침은 보관 · 기록 한도 보관 제외 50개)은 다중 탭이 켜져 있고 사용자가 값을 정하지 않았을 때만(`extension.ts` `transcriptSetting` · `package.json` default와 한 세트 `test/multi-tab-flag.test.js`). 보관 표시(`kept`)한 대화는 기간 · 총량 · 개수 정리가 지우지 않는다(ADR-0018) |
| **대화 탭**(`features.MULTI_TAB_ENABLED` · `MAX_CHAT_SESSIONS` · `gtas.chat.openTabs`) | 클라만(서버·와이어 무변경, ADR-0017). `features.ts` → `session/session-manager.ts`(상한 · 활성/제어 세션 · 탭 닫기 수명 · 기록 · 기동 복원) → `session/chat-session.ts`(연결별 배선 — 배선 순서 불변식) · `session/open-tabs.ts` ↔ `providers/chat-panel.ts`(탭 키 짝짓기 · `tabButtons`) · `util/chat-group-lock.ts`(그룹 단위) · `providers/status-bar.ts`(세션 슬롯) · `webview/chat/history.js` · `main.js`(`tab_info` · `tab_notice` · `history_*` — **버퍼 밖**, `transcript-buffer.ts` `OUT_OF_BAND_TYPES`). ⚠ 끝내는 절차의 순서가 계약이다(commit 대기 → 재확인 → 화면 저장(`flush`) → 탭·실행 재확인과 `onRefresh('keep')`(되돌릴 수 없음)을 `await` 없이 붙여서 → 연결 종료). ⚠ 실행기 · 실행 표시 · 포인터는 세션 단위 — 공유하지 말 것. 플래그를 바꾸면 version 상향. ⚠ "끝낼 수 있는가"의 판정 계기(턴 종료 · commit 도착 · `session_init` …)를 빼지 말 것 · 제어 세션은 언제나 연결. ⚠ webview 스크립트 토큰을 더하면 하네스의 치환부(`lost_turn_e2e_client.js` · `webview_chromium.py`)도. 고정 `test/session-manager.test.js` · `chat-session-isolation.test.js` · `open-tabs.test.js` · `chat-history-panel.test.js` · `multi-tab-flag.test.js` · 실측 `tools/harness/multi_tab_e2e.py`(실제 서버 + 실제 세션 코드) · `multi_tab_ui_e2e.py`(+ 실제 Chromium webview · 실제 패널 provider) · `vscode_multi_tab_e2e.py`(실제 VSCode — Linux 1.148 54/54, `xvfb-run` · 비root · `--only V8`(닫은 탭 다시 열기 감시) · `V9`(서버를 내려 재연결 정지) · `V16`(같은 작업 공간의 두 창 — 창마다 확장 호스트 · 잠금 · 넘겨받기) — 하네스가 소스로 다시 빌드하므로 음성 대조는 소스를 되돌린 채로) · `multi_tab_phase0.py` · `multi_tab_concurrency.py`(확장 호스트 여럿 × 탭 동시 접속 — 사용자 N × 탭 M · 고장 주입 · 재시작 폭주 · `--stall-trace`로 루프 정체 표본). 상세: `deepassist-vscode/CLAUDE.md` "대화 탭" · `docs/design/multi-session-tabs.html` |
| **수정 파일 카드 · 되돌리기**(`turn_changes` · `change_sets` · `user_reject_change`) | `executor/turn-changes.ts` → `tool-executor.ts`(`revertChange` · `restoreChange`) → `session/chat-session.ts`(`postTurnChanges` · 확인 창 · `resendFeedback`) → `transcript-buffer.ts`(분류표 · `diffWindow`) → `webview/chat/main.js`(`appendFileCards` · `refreshFileCard` · `markTurnInterrupted`) ↔ 서버 `Session.note_change_feedback`. ⚠ 고친 파일을 자동으로 열지 않는다 · 대조 없이 덮지 않는다 · `turn_changes`는 턴을 닫는 통지 **앞**. 와이어 무변경. version 상향. 고정 `test/turn-changes.test.js` · `chat-file-cards.test.js` · 실측 `tools/harness/vscode_editing_e2e.py`(실제 VSCode — 타이핑 중 수정 · 턴 종료 · 되돌리기 · 읽는 화면). 상세: `deepassist-vscode/CLAUDE.md` "수정 파일" · ADR-0019 |
| **채팅으로 가는 메시지 종류**(서버→확장→webview) | 확장 `transcript-buffer.ts` 분류표 + `webview/chat/main.js` `dispatch()`. ⚠ 분류표에 없으면 live로는 보이는데 탭을 닫았다 열면 안 보인다. version 상향. 상세: `deepassist-vscode/CLAUDE.md` "채팅 표면은 하나" |
| **WS 메시지 필드**(`protocol.py`) | 확장 `ws-client.ts` 타입 + 확장 src. 1글자만 달라도 조용히 무시/오동작 |
| **워크스페이스 도구 추가/삭제** | **`tools/registry.py`가 SSOT** — `config.DELEGATED_TOOLS`·`DISABLED_BUILTINS`·`CLIENT_TOOL_NAME`·`delegated.py`·`allowed_tools`가 파생. 손으로 맞출 곳은 `prompts.py` 지침뿐. 위임 대체물이 없는 서버 쪽 내장 도구는 `SERVER_SIDE_BUILTINS`(예약은 `llm/env.py`의 `CLAUDE_CODE_DISABLE_CRON`과 한 쌍, `tests/test_server_side_builtins.py`). 상세: `deepassist/tools/CLAUDE.md` "도구 추가/삭제" |
| **위임 도구의 범위 인자 · 상한**(`DEEPASSIST_READ_MAX_LINES`·`GREP_MAX_MATCHES`·`GLOB_MAX_LIMIT`) | 선언·상한·지침이 한 세트(ADR-0010): `tools/registry.py` → `delegated._clamp_range_args`(값은 `config.py`) → `prompts.py` + `orchestrator._ERROR_HINTS`(`tests/test_tool_range_args.py`) + 별칭 표 `_BUILTIN_ARG_ALIASES`. `read` 결과 헤더는 클라 문구이자 서버 계약(`_read_continuation_hint`). 상세: `deepassist/tools/CLAUDE.md` "범위 인자" |
| **웹 도구**(`web_search`·`web_fetch`) | `registry.py`(`shadows_builtin`) + `prompts.py` + 클라 `tool-executor.ts`. ⚠ 모든 웹 egress는 클라 PC에서. version 상향. 상세: `deepassist/tools/CLAUDE.md` "웹 도구" |
| **서브에이전트**(`DEEPASSIST_ALLOW_SUBAGENTS`·`_SUBAGENT_*_TOOLS`) | `config.py` → `subagent.py` → `orchestrator`(`task_*` 분기 · `_end_gate`) + `prompts.py` + `turn_summary`. ⚠ 완료는 `task_notification`으로 돌아온다 — 모델에게는 `<system-reminder>`로 가야 한다(`llm/env.py` `MODEL_CAPABILITIES`, 대화 중간 `role: system`은 끈다). ⚠ **CLI를 끝내는 것은 SDK다** — 게이트는 입력을 닫을 시점만 정하고, 게이트 해제에 `aclose`하지 않는다. 입력을 닫을 시점의 1차 근거는 CLI 실행 상태(`session_state_changed`, `llm/env.py` opt-in)이고, 빈 `ResultMessage(num_turns=0)`는 답변이 아니다. 고정 `tests/test_cli_session_state.py` · 실측 `tools/harness/subagent_parallel.py`(`--fault all`). 한 세트: SDK 하한(`requirements.txt` ↔ `subagent._SDK_MIN_FOR_BG_NOTIFICATIONS`). 상세: `deepassist/CLAUDE.md` "턴 종료" · `docs/concepts/subagent-spawn-vs-harvest.html` |
| **실행 중 추가 지시**(`DEEPASSIST_STEER*` · `user_steer`/`steer_status`) | `config.py` → `steer.py`(SSOT) → `ws/handler.py` · `orchestrator` · `hooks.py` · `turn_summary` → `protocol.py` ↔ 클라 `ws-client.ts` · `chat-controller.ts` · `transcript-buffer.ts` · `webview/chat`. ⚠ 전달은 CLI 큐가 한다(ADR-0015) · lifecycle 프레임은 `steer.build_tap_transport`가 받는다 · 게이트 판정과 `close` 사이에 `await` 금지. 한 세트: SDK 하한(`steer._SDK_MIN_FOR_STEER` ↔ `requirements.txt`). 기본 켬(`0`이 롤백). 상세: `deepassist/CLAUDE.md` `steer.py` · `deepassist-vscode/CLAUDE.md` "실행 중 추가 지시" · `docs/design/mid-turn-steering.html` |
| **스킬**(`DEEPASSIST_SKILLS_DIR`·`DEEPASSIST_SKILLS`·`DEEPASSIST_SESSION_SKILLS_ROOT`·`USER_SKILL_MAX_*`·`DEEPASSIST_SKILL_MARKET_URL`·`skills_sync`) | `config.py` → `skills.py`(SSOT) → `main.py` → `ws/handler.py` · `ws/skills_sync.py` → `orchestrator` · `hooks.py` ↔ 클라 `ws-client.ts` · `src/skills/` · `webview/`. ⚠ `setting_sources=[]` 유지 — 스킬은 `plugins`로 고른 턴에만(ADR-0014). 복제 한 세트: 스킬 id 형식(`tests/test_skill_id_pair.py`) · 사용자 스킬 규칙(`src/skills/skill-rules.ts`, `tests/test_skill_rules_pair.py`). 상세: `deepassist/CLAUDE.md` `skills.py` · `deepassist-vscode/CLAUDE.md` "스킬" · `docs/ops/default-skills.html` |
| **모델 선택지 목록**(`OPENAI_MODELS`·`VLLM_MODELS`) | `.env(.sample)` → `config.py` → `llm/providers.py` `env_models()` → `ui_meta()` → session_init → 클라 설정 패널. 상세: `deepassist/CLAUDE.md` "모델·엔드포인트·키" ③ |
| **모델 이름 체인** | 네임스페이스는 LiteLLM `model_name` 하나(ADR-0004). CLI가 고르는 별칭(`sonnet`·`opus`·`haiku`·`fable` — 서브에이전트 `model`)도 `llm/env.py`가 이 턴의 모델로 묶는다(`MODEL_ALIAS_ENV`, `tests/test_agent_env.py`). `litellm_params.model` == vLLM `--served-model-name`은 리포 밖 `config.yaml` 소관. 상세: 같은 절 ④ |
| **외부 LiteLLM 접속**(`ANTHROPIC_BASE_URL`·`DEEPASSIST_LITELLM_KEY`·`DEEPASSIST_AUTH_MODE`) | 조립은 `llm/env.py` `build_agent_env()` 한 곳(`main.py`의 `setdefault`는 안전망). ⚠ `byok`(기본)는 리포 밖 LiteLLM `config.yaml` 전제 — 깨지면 "연결 테스트는 통과하는데 에이전트만 인증 실패". 상세: 같은 절 ⑤ |
| **RAG `top_k`** | SSOT `rag/config.py` `DEFAULT_TOP_K`. ⚠ `deepassist/tools/registry.py`의 `rag_search` `extra_kwargs`에 리터럴 복제 — 둘 다(`tests/test_rag_config.py`). 상세: `rag/CLAUDE.md` |
| **RAG 임베딩·리랭커**(`EMBEDDING_*`·`RERANKER_*`) | SSOT `rag/config.py` → `rag/base.py` → `rag/search.py` → `tools/knowledge.py`. 키는 `_rag_api_key(session)`이 호출 단위로 **`provider_config.rag_api_key`(클라가 프로바이더와 무관하게 실어 보내는 저장 키, `ws-client.ts` `ragApiKey`) → `api_key`(구버전 클라) → `DEEPASSIST_LITELLM_KEY`**(ADR-0016, `tests/test_knowledge_api_key.py` ↔ 클라 `test/ws-rag-api-key.test.js`). ⚠ `rag_api_key`를 `api_key`에 섞지 말 것(vLLM 누출). version 상향. ⚠ 임베딩 모델 변경 = DB 재구축 · 리랭커 기본 비활성(끄려면 `.env`에 빈 값 줄을 남길 것). 상세: `rag/CLAUDE.md` |
| **`CLAUDE_CONFIG_DIR`** | env 노브 없음 — `.env`·`main.py`·`options.env` 어디에도 넣지 말 것(`config._pin_claude_config_dir()`가 상속값 제거). 경위: `memory/trouble_shootings/core-infra.md` |
| **LLM 프로바이더**(`DEEPASSIST_DEFAULT_PROVIDER`·`OPENAI_*`·`VLLM_BASE_URL`) | `llm/registry.py`가 SSOT → session_init → 클라 설정 패널(`capabilities`로 그려져 vsix 재배포 불필요). 값 해석은 `llm/base.py` `resolve()` 한 곳. ⚠ `OPENAI_API_KEY`는 webview로 내려간다 — 다중 사용자 서버에서는 `.env`를 비울 것. 상세: 같은 절 ①② |
| **클라 LLM 설정 저장소** | 칸을 프로바이더끼리 공유하지 말 것(ADR-0005). 모델 `gtas.providerConfigs` · 키 `deepassist.apiKeys`. version 상향. 상세: `deepassist-vscode/CLAUDE.md` "LLM 설정은 프로바이더 단위다" |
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

고치지 않기로 한 것은 커밋 `검증` 절에 **미확인으로 명시**한다. ⚠ **문서에 코드 줄번호를 쓰지 말 것** — 심볼 이름으로 가리킨다.

## RAG · MCP

- **문서 RAG(서버직접)**: `rag/`(자기완결)를 `tools/knowledge.py`가 위임 없이 호출, `mcp__knowledge__rag_search` 하나로 노출.
  마크다운 전용 — 코드 RAG는 폐기(소스는 위임 도구로 클라 워크스페이스에서). → [`rag/CLAUDE.md`](rag/CLAUDE.md) · [`deepassist/tools/CLAUDE.md`](deepassist/tools/CLAUDE.md)
- **외부 MCP**: `.env`의 `DEEPASSIST_MCP_SERVERS`(JSON)를 orchestrator가 SDK `mcp_servers`에 병합. → [`deepassist/CLAUDE.md`](deepassist/CLAUDE.md)
