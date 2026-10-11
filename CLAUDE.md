# CLAUDE.md

리포 전역 규칙. **도메인 상세는 각 폴더의 스코프 `CLAUDE.md`에 있다** — 여기 없는 내용은 아래 문서 지도를 따라갈 것.

## 무엇인가

VSCode UI 기반 AI 코딩 에이전트/오케스트레이터. 자체 에이전트 루프를 구현하지 않고
**Claude Agent SDK를 core agent로 감싼다**. **DeepAssist**(서버측 오케스트레이션 계층)가
SDK의 `query()` 옵션을 조립하고, 워크스페이스 도구를 WebSocket으로 VSCode 확장에 위임한다.

## 문서 지도

- **[`docs/reading/`](docs/reading/index.html)** — **코드를 실행 순서대로 낭독**하는 입문 가이드 12편(문법 브리지 2 + 흐름 워크스루 8 + 리뷰 체크리스트). 파이썬·TS 문법을 모른다는 전제로 쓰였다 — 아래 문서들이 "왜/무엇"이라면 이쪽은 **"이 줄이 무슨 뜻인가"**. ⚠ 살아있는 문서(인용한 흐름이 바뀌면 같은 커밋에서).
- **[`docs/design/architecture.md`](docs/design/architecture.md)** — 권위 있는 설계. 코드의 `§N`이 이 문서의 절.
- **[`docs/adr/`](docs/adr/index.html)** — 결정의 **근거와 기각안**. 되돌리기 어려운 결정 전에 볼 것(뒤집힌 ADR은 지우지 말고 `대체됨` + 후속 링크).
- **[`docs/concepts/`](docs/concepts/async-bridge-roundtrip.html)** — 흩어진 메커니즘 하나를 서사로("왜 이렇게 동작하나"). 그 영역을 **처음 만지기 전에**.
- **[`docs/observability/`](docs/observability/turn-summary-barren.html)** — **로그를 어떻게 읽는가**(경고를 본 뒤). 턴이 비었다는 판정(barren) · 끊김 진단 · [**턴이 조용히 죽을 때**](docs/observability/sdk-stream-broken.html)(`sdk_stream_broken` — 답도 오류도 없이 멈추고 이후 무응답으로 보이는 증상). ⚠ 살아있는 문서 — 판정식·문구를 바꾸면 **같은 커밋에서**.
- **[`docs/module-map.md`](docs/module-map.md)** — 6개 도메인 경계와 계약 카탈로그. 도메인 폴더를 작업 디렉토리로 잡으면 그 스코프 `CLAUDE.md`만 얹힌다.
- **[`memory/onboarding.html`](memory/onboarding.html)** — 구조·개발환경·query 라이프사이클. ⚠ 살아있는 문서(그 문서 §11 규칙대로 갱신).
- **[`memory/trouble_shootings/`](memory/trouble_shootings/)** — 도메인별 증상·원인·해결·**교훈**. 한 도메인 작업 전 훑을 것([양식](memory/trouble_shootings/README.md)).

## 배포 토폴로지 · 실행 환경

**서버와 클라이언트는 물리적으로 다른 머신에서 동작한다. 로컬 단일 머신이 아니다.**

- **서버**: **Ubuntu 22.04 (Python 3.10+)** 워크스테이션 1대. **이 리포가 기동하는 것은 DeepAssist(8000)
  뿐**이고 **LiteLLM(4000)·vLLM(8080)은 리포 밖에서 별도 실행**한다. `start.sh`·health의
  `localhost`/`127.0.0.1`은 모두 **이 서버 호스트** 기준 — 클라이언트의 localhost가 아니다.
- **클라이언트**: **Windows 또는 Linux**의 VSCode(vsix 빌드는 Node 20 LTS+). 확장이 파일/셸 도구를
  **자기 OS에서 native 실행**한다. **여러 사용자의 클라이언트가 이 서버 1대에 동시 접속한다.**
- **연결**: 네트워크 WebSocket. `gtas.serverUrl = ws://<서버-IP>:8000`(localhost 아님). 서버는
  `DEEPASSIST_HOST=0.0.0.0`, 방화벽에서 8000 개방 필요.

## ⚠ 서버 코드 불변식 (서버측을 고칠 때 매번 확인)

**멀티 OS — 서버는 클라이언트 OS를 가정하지 않는다.**
- 경로를 파싱·정규화하지 말고 **불투명 라벨**로 전달한다(위임 도구 args를 그대로 클라에 위임).
  Windows `C:\...` / Linux `/home/...`이 함께 온다. 줄바꿈(CRLF/LF)·인코딩 차이에도 주의.
- 셸 감지·위험명령 차단은 **클라 tool-executor 책임**. 서버는 POSIX 셸을 가정한 명령을 합성하지 않는다.

**다중 클라이언트 — 단일 프로세스·단일 이벤트 루프에 여러 사용자 세션이 함께 탄다.**
"내 세션 하나"만 생각하고 짜면 남의 세션을 망가뜨린다.
- **이벤트 루프를 막지 마라.** 동기 CPU/IO는 `asyncio.to_thread`로 offload, **무거운 지연 import도 스레드
  안에**. 막는 동안 *모든* 클라의 수신 루프·위임 왕복·heartbeat·중지 요청이 함께 멈춘다
  → `deepassist/tools/CLAUDE.md`
- **가변 상태는 연결 단위로만.** `Session`/`AsyncBridge`가 소유한다. `deepassist/`에 모듈 수준 가변
  상태 금지 → `deepassist/CLAUDE.md`
- **동기화 객체는 `threading` 계열로.** SDK가 MCP handler를 다른 루프/스레드에서 부를 수 있어
  `asyncio.Lock/Semaphore`는 깨진다.
- **공유 자원(`AGENT_CWD`·`~/.claude`·rag 캐시)을 세션 소유로 착각하지 마라.** 회수는 **자기 것만**
  확실한 키로. 한 세션의 중지·끊김이 다른 세션에 영향을 주면 안 된다 → `deepassist/ws/CLAUDE.md`
- **검증은 실측으로.** 다중 클라 문제는 단일 클라 테스트를 100% 통과한다. 루프 tick 지연을 재고,
  여러 대를 동시에 붙여 상태 교차를 확인한다.

**멀티 에이전트 — 한 세션의 턴 상태는 메인 에이전트와 병렬 서브에이전트가 공유한다.**
서브에이전트는 같은 세션의 **같은 위임 MCP 서버**를 쓰고, handler는 **누가 불렀는지 모른다**(SDK가
tool_use에 에이전트 id를 싣지 않는다, §11). "메인 하나가 순서대로 부른다"고 가정하면 서브에이전트가
도는 순간 틀린다 — 턴 단위로 **세거나·안내를 주입하거나·게이트를 거는** 코드를 만들 때 확인한다:
- **병렬 호출이 섞여도 틀린 말이 되지 않는 문구인가.** "네가 이미 받았다"는 다른 에이전트의 첫 호출에
  거짓이 된다 — "지금 받은 이 결과를 쓰라"는 누구에게든 맞다(`tools/delegated._track_search_repeat`).
- **임계가 교차 호출로 오탐을 만들지 않는가.** 두 서브에이전트가 같은 grep을 한 번씩 하면 "2회 반복"이다.
  `turn_failed_paths`(없는 경로 반복)도 같은 한계를 갖는다.
- **호출자 구분이 필요하면 지금은 불가능하다** — 그 전제로 설계하고, 한계를 `tools/CLAUDE.md`에
  적는다. 되면 좋을 것을 있는 것처럼 짜지 말 것.

## 명령어 · 설치

[`README.md`](README.md) "개발 › 자주 쓰는 명령"에 모아 두었다(설치·기동·문법 검사·테스트·vsix 빌드).
**`tests/`는 부분 커버리지다** — 네트워크·SDK 없이 도는 순수 계약만 덮으므로, 그 밖의 경로는
문법 검사와 실측 하네스로 확인한다(특히 다중 클라·이벤트 루프 문제는 테스트로 잡히지 않는다).

**클라이언트 확장은 `deepassist-vscode/`**다. 수정 전 계약 확인·version 상향 규칙은 [`deepassist-vscode/CLAUDE.md`](deepassist-vscode/CLAUDE.md).

## Git 정책

> ⚠️ **커밋·푸시는 언제나 `main`에만 한다. 사용자가 명시적으로 요청하지 않는 한 브랜치·PR을 만들지 말 것.**
> (기본 브랜치 보호용 "브랜치 먼저 생성" 관습은 이 저장소에 적용하지 않음 — 단일 사용자 로컬 운용)
> ⚠ 전제: `.claude/settings.json`의 `worktree.bgIsolation: "none"` — 지우면 백그라운드 세션이 워크트리 브랜치를 만든다.

- 커밋 메시지: 제목 `[FIX]/[DIAG]/docs` 등 + 본문 `증상/원인/수정/검증`.
- 커밋 제외(.gitignore): `.env`·`__pycache__`·`*.pyc`·`deepassist-vscode/node_modules`·`dist`·`*.vsix`.
  템플릿 `.env.sample`은 추적한다.

## 아키텍처 (여러 파일을 읽어야 이해되는 큰 그림)

**핵심 결정 — SDK는 서버, 워크스페이스 도구는 클라 위임.** SDK 내장 도구(Bash/Read/Write/Edit/Glob/Grep)는
서버 FS에서 돌지만 서버엔 사용자 파일이 없다. 그래서 내장 도구를 `disallowed_tools`로 끄고
(`config.DISABLED_BUILTINS`) 같은 책임의 **위임형 SDK MCP 도구**(`tools/delegated.py`)로 대체한다.
각 handler는 세션 bridge로 `tool_request`를 보내고 `tool_result`를 기다린다. (훅으로는 위임 불가 —
내장 도구가 서버에서 먼저 실행되기 때문. §5.2) **첨부 파일·활성 파일도 클라 소유**라 파일 열람·편집의
유일한 경로는 위임 도구다 → [`deepassist/CLAUDE.md`](deepassist/CLAUDE.md).

**요청 경로.** `main.py`(/ws) → `ws/handler.py` 라우팅 → `user_message`면 `orchestrator.run()` 태스크 →
`_build_options()`가 `ClaudeAgentOptions`(위임 MCP + knowledge MCP + skills + system_prompt + permission)를
조립 → `async for msg in query(...)`가 SDK 메시지를 `_translate()`로 UI 프로토콜로 변환.

**async 브리지가 핵심.** `ws/bridge.py`는 `asyncio.Future` 기반(전신 `dev_agent_client`의 동기
`threading.Event` 브리지와 다름). 위임 handler와 `query()` 루프가 같은 루프에서 동시에 돌기 때문에
가능하다 — handler가 `await bridge.request(...)`, 수신 루프가 `resolve()`로 완료, `tool_progress`가
`heartbeat()`로 deadline 연장.

**LLM 연결.** SDK는 `ANTHROPIC_BASE_URL`(외부 LiteLLM)로 Anthropic 포맷 `/v1/messages`를 호출하고
LiteLLM이 vLLM/OpenAI로 변환한다(설정은 리포 밖). SDK가 native 서브프로세스를 spawn하므로 base URL·
토큰은 **3곳에서 주입** — 지점은 확산 표, 결정 배경은 [`docs/adr/`](docs/adr/index.html).

## ⚠ 최우선 원칙: 회피·은폐 금지, 근본 원인을 제거한다

**문제가 발생하면 회피하거나 덮어버리지 말고, 반드시 근본 원인을 찾아 제거한다.** 이 원칙은 아래 모든
규칙에 우선한다. 증상을 사라지게 만드는 것은 문제를 **더 찾기 어려운 곳으로 옮길 뿐**이고, 이 저장소에서
실제로 반복 발생한 사고다.

**금지 — 이런 것들이 "덮어버리기"다:**
- **기능을 꺼서 증상 없애기.** (실제 사례: 서브에이전트가 결과를 회수 못하자 `ALLOW_SUBAGENTS=0`으로
  꺼버린 것 → 철회했다. 진짜 원인은 "스폰만 승인하고 회수 도구를 승인하지 않은 것"이었다.)
- **오류·경고를 삼켜 조용하게 만들기**(로그 하향·`except: pass`). **정상 동작의 부산물임이 입증된
  것만** 분류해 낮추고(`bridge.is_disconnect()`·`_SDK_TEARDOWN_HINTS`), **미분류 예외는 트레이스백 유지.**
- **하류 방어 코드로 상류 결함 상쇄하기** — 계약이 흐려지고 다음 사람은 어느 쪽이 옳은지 알 수 없다.
- **재시도·타임아웃·지연을 늘려 경합 가리기** — 재현율만 낮추는 것은 수정이 아니다.
- **"원인 불명이지만 이렇게 하니 되더라"** — 왜 되는지 설명할 수 없으면 안 고친 것이다.

**해야 할 것:**
1. **재현부터.** 비결정적 증상("가끔", "몇 번 누르면 됨")은 **경합의 지문** — 시행을 반복해 **불량률을
   수치로** 재라(예: 클릭 1회 5/5 불량 vs 0회 8/8 정상 → 원인 위치가 즉시 좁혀졌다).
2. **원인을 한 문장으로 쓸 수 있을 때** 고친다. 못 쓰면 아직 모르는 것이다.
3. **음성 대조(negative control)** — 수정 전 코드에 같은 테스트를 돌려 **불량이 나오는지** 확인한다.
   판별력이 입증되지 않은 테스트의 "통과"는 무의미하다(가짜 통과 전례 있음).
4. **원인·경위·교훈을 남긴다** — `memory/trouble_shootings/<도메인>.md` + 필요 시 `docs/rev_history/`.
5. **부득이 우회하면 우회임을 명시한다** — 코드 주석과 트러블슈팅 로그에 **남은 근본 원인을 함께**
   기록. 조용히 우회하지 말 것.

> 같은 문제가 **반복 재발**하면, 다음에 고칠 것은 또 하나의 추측된 원인이 아니라
> **원인을 판별할 수단**(로그·계측·재현 하네스)이다.

## 이 저장소에서 지켜야 할 것들

- **Claude Agent SDK가 core agent다 — 중복 제어 금지.** 에이전트 루프·도구 실행 결정·서브에이전트
  스폰·계획/재시도처럼 **SDK가 이미 하는 일을 재구현하거나 스트림을 가로채 강제하지 말 것.** 특별한
  요청이 없으면 DeepAssist의 역할은 둘뿐이다: **①** `query()` 옵션 조립, **②** 클라이언트 흐름 제어(위임
  왕복·turn 종료 관측·서브에이전트 drain·`_translate`). SDK 동작 변경은 **옵션으로만 유도**한다.
  상세: [`deepassist/CLAUDE.md`](deepassist/CLAUDE.md).
- **`deepassist/config.py`가 모든 환경변수의 SSOT.** 값·기본값을 다른 곳에 복제하지 말 것.
- **`deepassist/protocol.py` 필드명은 확장 `ws-client.ts`의 메시지 타입과 완전 일치**
  해야 한다. 위임 `tool_name`(`config.CLIENT_TOOL_NAME`)도 확장 `tool-executor`가 기대하는 이름과 일치.
- **SDK 연동은 런타임 미검증.** 옵션 kwarg명·SDK 메시지 클래스/필드·`@tool` 스키마는 코드에
  `⚠ 검증(§11)`로 표시. `_translate()`는 `type(msg).__name__`+`getattr`로 방어 처리 — 이 패턴을 유지.
- **SDK 의존 모듈은 지연 import**(`_build_options()` 내부). SDK 미설치 시에도 서버가 부팅되고
  `user_message`에서만 `sdk_missing`을 반환하기 위함 — 최상단으로 끌어올리지 말 것.
- **언어 컨벤션**: docstring·주석·UI 메시지·프롬프트는 **한국어**, 코드 식별자는 **영어**(PEP 8).
- **문체**: 영어 용어를 억지로 한글로 옮기지 말고(통용되는 용어는 원어·관용 표기 그대로), 한국어 학술 논문의
  서술체를 참고해 간결한 논문체로 쓴다 — 번역투·과장·장식어 등 AI스러운 문장을 피한다.

## 변경 시 확산(ripple) 확인 — 필수 절차

**어느 한 곳을 바꾸면, 그 값/계약이 참조되는 다른 모든 곳을 함께 확인·수정한다.** 한쪽만 고치면 다른
파일·다른 OS·클라이언트에서 조용히 깨진다. 변경 후 `python -m py_compile ...`·`bash -n ...`로 재확인.

| 바꾸는 것 | 함께 확인/수정할 곳 |
|---|---|
| **포트**(8000·4000·8080) | `.env(.sample)` · `start.sh`(8000) · `config.py` · `README.md`·`CLAUDE.md` · **클라 `gtas.serverUrl`** · **`.env`의 `GTAS_SERVER_URL`**(아래 행) · 외부 LiteLLM(4000)·vLLM(8080) 실행 설정 |
| **클라가 접속할 서버 주소**(`GTAS_SERVER_URL`) | `.env(.sample)` → `build_client.sh` → esbuild define → `extension.ts`. **확장 소스에 하드코딩 금지.** ⚠ `.env.sample`에 현재 배포 IP가 들어 있다 — **배포 서버가 바뀌면 여기부터**. ⚠ **값이 비면 게시를 거부한다**(`--allow-no-url`로만 강행) — 주소가 안 구워진 vsix는 빌드가 성공하고 증상은 **받은 사람 PC에서만** 난다(2026-09-14). 판정 SSOT `URLGUARD-BEGIN~END`(`tests/test_client_url_guard.py`). 우선순위·재빌드 규칙: [`deepassist-vscode/CLAUDE.md`](deepassist-vscode/CLAUDE.md) "기본 서버 주소는 빌드 시점에" |
| **접속 사용자 신원**(사번·이름·부서·내부IP / `GTAS_DIRECTORY_URL`) | 조회·파싱은 **전부 클라**가 하고 서버는 업그레이드 헤더 6개를 받아 로그만 남긴다. 클라 `ws-client.ts`의 `setIdentity`와 서버 `ws/handler.py`의 `_IDENTITY_HEADERS`가 **한 세트 — 1글자만 달라도 조용히 미보고**. 길이 상한도 양쪽 한 세트(둘 다 120, `tests/test_client_identity.py`가 소스를 읽어 대조). URL 노브는 `GTAS_SERVER_URL`과 같은 빌드 주입 경로(`GTAS_DIRECTORY_URL`) — **바꾸면 재빌드·재배포**. ⚠ **관측용 라벨이지 인증이 아니다**(`docs/design/auth-and-analytics.md` §2.2(e)). 다만 **출입 통제에는 쓴다**: `DEEPASSIST_REQUIRE_IDENTITY=1`(기본)이면 사번 없는 접속을 accept 후 `error(identity_required)`+`close(4401)`로 거절한다(`handler.identity_rejection` — 기준은 **사번 유무 하나**, 조회 실패로는 거절하지 않는다). 4401은 클라 `ws-client.ts` `IDENTITY_REQUIRED_CLOSE_CODE`와 **한 세트**(`tests/test_identity_gate.py`가 대조) — 클라는 그 코드를 보면 자동 재연결을 예약하지 않는다. 신원 미보고 줄(거절 포함)은 같은 출처에서 30분에 한 줄로 줄인다(`ws/access_log.py` `RepeatSuppressor`, `app.state` 소유 · `tests/test_access_log_repeat.py`). 사번 있는 접속은 매번 남긴다. 캐시 수명·IP 산출·curl 폴백 등 되돌리면 안 되는 것들: [`deepassist-vscode/CLAUDE.md`](deepassist-vscode/CLAUDE.md) "신원은 클라가 만들고" |
| **클라 egress HTTP**(사내 CA·프록시) | **SSOT는 `deepassist-vscode/src/util/http-dispatcher.ts`** — CA 조립을 웹 도구와 신원 조회가 공유하되 **프록시는 공유하지 않는다**(웹=인터넷, 신원=사내 직접). 복제하면 한쪽만 고쳐도 오류 없이 "조회 실패"로만 보인다. 클라 전용 변경이므로 version 상향 필수. 전체 규칙(전역 dispatcher 누수·스킴별 프록시·타임아웃 밖 조립): [`deepassist-vscode/CLAUDE.md`](deepassist-vscode/CLAUDE.md) "egress HTTP는 한 곳에서" |
| **클라 배포·자동 업데이트**(`DEEPASSIST_CLIENT_DIST_DIR`) | 게시 `build_client.sh` → 서빙 `main.py` `/api/client/*` → 판정 `client_dist.read_manifest`(SSOT — 매니페스트는 **신뢰 경계 밖**) → 통지 `session_init.client_update`(**필드 추가만**). ⚠ **게시 순서와 원자성이 계약이다**(`.part`에 쓰고 mv → 매니페스트 교체 → 예전 vsix 정리) — `PUBLISH-BEGIN~END` 마커를 `tests/test_client_publish.py`가 잘라내 실행하므로 지우지 말 것. ⚠ `_read_manifest_safely()`가 시간 상한·예외 격리 — 부가 기능이 `session_init`을 막으면 안 된다. ⚠ **`package.json` version을 안 올리면 아무에게도 알림이 가지 않는다.** 클라측 규칙: [`deepassist-vscode/CLAUDE.md`](deepassist-vscode/CLAUDE.md) "`version`은 이제 **배포 조건**이다" · 결정 `docs/adr/0008-server-hosted-client-update.html` · 점검 `docs/ops/client-update-test.html` |
| **SDK stdout 프레임 상한 · 스트림 파손 관측** | `.env(.sample)` → `config.py`(값·근거 SSOT) → `orchestrator` · `ws/session.py` · `tools/__init__.py`. ⚠ **상한을 올리는 것은 완화이지 수정이 아니다.** 노브 셋·판정 절차: [`deepassist/CLAUDE.md`](deepassist/CLAUDE.md) "SDK stdout 프레임에는 상한이 있다" |
| **오류를 사용자에게 보이는 방식**(`MT.ERROR`) | `orchestrator._ERROR_HINTS`(**순서가 곧 우선순위**) → `MT.ERROR` → 클라 `extension.ts` → webview 오류 카드. ⚠ **토스트만으로 끝내지 말 것**(2026-09-03: 턴이 죽었는데 대화에 흔적이 0). 클라 변경이므로 version 상향 필수. 규칙: [`deepassist/CLAUDE.md`](deepassist/CLAUDE.md) "오류는 **사용자에게 도달**해야 한다" · [`deepassist-vscode/CLAUDE.md`](deepassist-vscode/CLAUDE.md) "오류는 대화에 남긴다" |
| **WS keepalive · 끊김 처리** | 계층이 셋(uvicorn PING · 앱 ping · 도구 heartbeat)이고 **끊기면 그 턴이 취소된다** — 상세는 [`deepassist/ws/CLAUDE.md`](deepassist/ws/CLAUDE.md) "keepalive는 3계층" · [`deepassist-vscode/CLAUDE.md`](deepassist-vscode/CLAUDE.md) "재연결 상태머신" |
| **세션 기록의 클라 보존**(`DEEPASSIST_TRANSCRIPT_*` · `sdk_transcript_*`) | `.env(.sample)` → `config.py` → **`transcript_sync.py`(서버 SSOT — 오프셋·조각·확인응답·commit)** → `ws/session.py`(소유) · `ws/handler.py`(예약 지점 = `run_task` 완료 콜백 · 새로고침 `reset()` · `finally`에서 `release()` **전에** `close()` · busy의 `client_turn` 에코) → `protocol.py`(8종 — 복원 포기 `restore_abort` 포함) ↔ 클라 `ws-client.ts` 타입 · `src/transcript/`(저장소·생애주기·복원·자동 이어가기) · `workspace_metadata.transcript` 광고 · `user_message.client_turn`·`auto`. **복원(Phase 2)**: `transcript_restore.py`(검증·쓰기 — 경로는 서버가 계산, D7) · `ws/registry.py`(`SessionRegistry`, `app.state` 소유 — `ServerLoad`와 같은 주입). ⚠ 퇴거 close 코드 **4409**는 `ws/registry.EVICT_CLOSE_CODE`와 클라 `ws-client.ts` `EVICTED_CLOSE_CODE`가 **한 세트**(퇴거는 같은 사번끼리만). ⚠ 복원은 **SDK 0.2.160+ 전제** — `transcript_restore._SDK_MIN_FOR_RESTORE`가 `requirements.txt` 하한과 한 세트(`tests/test_transcript_restore.py`가 대조). 미만이면 광고하지 않는다(0.1.50에는 `project_key_for_directory`가 없어 수신 루프가 죽었다). ⚠ 같은 `AGENT_CWD`의 서버 인스턴스는 하나라는 전제(기동 정리) — v1.0.36 이상은 **노브와 무관하게** 기동 때 `AGENT_CWD`의 잠금을 쥐고 잠금을 쥔 인스턴스만 정리한다(`transcript_restore.prepare_at_startup`). 그 미만과의 공유는 전제로만 남는다. ⚠ 기동 정리는 그 경로의 CLI 프로젝트 디렉토리의 uuid 세션을 주인과 무관하게 지운다 — 그 디렉토리에서 손으로 `claude`를 돌리지 말 것. ⚠ **필드는 추가만** — 서버는 클라 광고를 본 뒤에만 보내고, 노브가 꺼지면 `session_init.transcript`가 없다. ⚠ **노브는 2026-10-11부터 기본 켬**(SYNC·RESTORE — `0`이 롤백). 운영 서버 `.env`에 `=0` 줄이 남아 있으면 그 줄이 이긴다. **대화 목록(Phase 4)**은 클라 전용이고(⚠ UI 진입점은 지금 꺼져 있다 — 클라 `src/features.ts` `CONVERSATION_LIST_ENABLED`) 전환은 재시작 후 이어가기와 같은 길(세션 리셋 + 재연결 → 복원)이다 — 서버 계약을 늘리지 말 것. ⚠ 줄은 **불투명 문자열**(재직렬화 금지 — 바이트가 달라진다). ⚠ 클라 보존은 기본 켬 · **마지막 갱신 후 3일** · 새로고침은 즉시 삭제(D16). **재시작 후 이어가기(Phase 3)**: 화면 사본 `screen.json`·창 간 잠금 `lease.json`이 대화 디렉토리에 함께 있고 활성 대화는 `workspaceState` — 클라 전용 변경이다(서버 무변경). 클라 변경이므로 version 상향 필수. 설계·결정 근거: [`docs/design/client-owned-transcript.html`](docs/design/client-owned-transcript.html) |
| **채팅으로 가는 메시지 종류**(서버→확장→webview) | 확장 `transcript-buffer.ts`의 **분류표** + `webview/chat/main.js`의 `dispatch()`. ⚠ 분류표에 없으면 live로는 보이는데 **탭을 닫았다 열면 안 보인다**(버퍼가 종류마다 한 번 경고). 타임라인에 남는지·라이브 패널만 갱신하는지를 정해야 한다. 클라 변경이므로 version 상향 필수. 규칙: [`deepassist-vscode/CLAUDE.md`](deepassist-vscode/CLAUDE.md) "채팅 표면은 하나, 대화의 사본은 버퍼" |
| **WS 메시지 필드**(`protocol.py`) | 확장 `ws-client.ts`의 타입 + 확장 src. **1글자만 달라도 조용히 무시/오동작** |
| **워크스페이스 도구 추가/삭제** | **`tools/registry.py`가 SSOT — 항목 추가만으로 `config.DELEGATED_TOOLS`·`DISABLED_BUILTINS`·`CLIENT_TOOL_NAME`·`delegated.py`·`allowed_tools`가 파생된다.** 손으로 맞출 곳은 `prompts.py` 도구 지침뿐. ⚠ `CLIENT_TOOL_NAME`은 클라 `tool-executor`가 기대하는 이름과 일치해야 한다. 상세: [`deepassist/tools/CLAUDE.md`](deepassist/tools/CLAUDE.md) "도구 추가/삭제" |
| **위임 도구의 범위 인자 · 상한**(`DEEPASSIST_READ_MAX_LINES`·`GREP_MAX_MATCHES`·`GLOB_MAX_LIMIT`) | **선언 · 상한 · 지침이 한 세트다**(ADR-0010): `tools/registry.py`(스키마) → `tools/delegated.py`의 `_clamp_range_args`(상한 — 값은 `.env(.sample)` → `config.py`) → `prompts.py` `[컨텍스트 한도]` + `orchestrator._ERROR_HINTS`(가리키는 인자가 **선언돼 있어야** 한다 — `tests/test_tool_range_args.py`가 대조). ⚠ **인자만 열고 상한을 빠뜨리지 말 것** — `read`의 `max_lines`는 클라측 상한이 없다. ⚠ **모델은 내장 도구의 인자명(`offset`/`limit`·grep `glob`/`head_limit`)으로도 부른다** — MCP 검증이 미선언 인자를 통과시켜 조용히 무시됐다(2026-10-05). 뜻이 같은 이름은 `delegated._BUILTIN_ARG_ALIASES`로 접고, 나머지 미선언 인자는 버리되 **결과에 알린다**(`_drop_unknown_args`). 인자를 바꾸면 별칭 표도 함께. ⚠ `read` 결과 헤더(`(줄 1-500/3000)`)는 **클라가 만드는 문구이자 서버의 계약**이다(`_read_continuation_hint`) — 클라 포맷을 바꾸면 같은 커밋에서. ⚠ **지침으로 읽는 양을 줄이는 것은 완화이지 수정이 아니다** — 남은 원인은 CLI가 가정하는 창과 엔드포인트 서빙 길이의 불일치(ADR-0009). 상세: [`deepassist/tools/CLAUDE.md`](deepassist/tools/CLAUDE.md) "범위 인자" |
| **웹 도구**(`web_search`·`web_fetch`) | `registry.py`(`shadows_builtin`) + `prompts.py`(근거 우선순위) + **클라 `tool-executor.ts`**. ⚠ **모든 웹 egress는 폐쇄망 서버가 아니라 클라 PC에서** — 프록시·SSRF 거부는 클라 책임. 클라 변경이므로 version 상향 필수. 상세: [`deepassist/tools/CLAUDE.md`](deepassist/tools/CLAUDE.md) "웹 도구" · [`deepassist-vscode/CLAUDE.md`](deepassist-vscode/CLAUDE.md) "egress HTTP는 한 곳에서" |
| **서브에이전트**(`DEEPASSIST_ALLOW_SUBAGENTS`·`_SUBAGENT_*_TOOLS`) | `.env(.sample)` → `config.py` → **`subagent.py`(스폰 관측 + `note_task_*`/`reconcile_missing_agents` 라이프사이클)** → `orchestrator`(`_translate`가 `task_*` subtype 분기 · `_end_gate`가 `agents`/`followup` 대기) + `prompts.py`(알림 흐름 안내) + `turn_summary`(완료알림 계수). ⚠ **완료는 `task_notification`으로 돌아와 모델을 다시 깨운다 — 첫 ResultMessage에서 프로세스를 닫으면 그 경로가 사라져 "완료 알림을 영원히 기다림"이 된다**(2026-09-16, CLI 2.1.272 실측). `TaskList`/`TaskOutput`은 에이전트를 보지 못한다. ⚠ **그 경로는 SDK 0.2.127+(권고 0.2.160)가 전제다** — `requirements.txt` 하한·`subagent.py` `_SDK_MIN_FOR_BG_NOTIFICATIONS`가 한 세트(`tests/test_sdk_version_gate.py`), 설치본은 기동 로그·`/api/health`의 `sdk_version`으로 확인. ⚠ 스폰 ack 판정은 **소요시간 하나가 아니다**(`is_background_ack`: task_started 바인딩·문구·시간) — 시간만 보면 부하 시 ack를 완료로 세어 에이전트가 턴과 함께 죽는다(2026-10-05). 왜/경위: `docs/concepts/subagent-spawn-vs-harvest.html`(정정 절) · `memory/trouble_shootings/orchestration.md` |
| **스킬**(`DEEPASSIST_SKILLS_DIR`·`DEEPASSIST_SKILLS`·`DEEPASSIST_SESSION_SKILLS_ROOT`·`USER_SKILL_MAX_*`·`user_message.skill`·`session_init.skills`·`skills_sync`) | `.env(.sample)` → `config.py`(`SKILLS_DIR` — 빈 값 = 리포 `skills/`, 출고 0개 · `SESSION_SKILLS_ROOT` — 빈 값 = 내 스킬 꺼짐 · 상한은 `_fit_user_skill_frame`이 WS 프레임 안으로 맞춘다) → **`deepassist/skills.py`(카탈로그·점검 명령·사용자 스킬 규칙·세션 사본 쓰기/회전/회수/sweep SSOT)** → `main.py`(`build_catalog` — 루트 안전장치·루트 잠금·sweep, `app.state` 소유) → `ws/handler.py`(주입 · `session_init.skills` — **키는 언제나**, 부재 = 구 서버 · `config.user_skills`·`user_skill_limits` · `skills_sync` 분기 · finally의 회수 판정 분리) → `ws/skills_sync.py`(`UserSkills` — 연결 단위 사본·동기화 태스크·버전 고정) → `ws/session.py`(`turn_skill`·`turn_skill_plugin`·`user_skills`) → `orchestrator`(`_skill_rejection` · `_plugins_option` · 슬래시 접두) ↔ 클라 `ws-client.ts`(`skill`은 있을 때만 · `sendSkillsSync`) · `chat-controller.ts`(원본 `auto`면 버림 · 결과는 session_init에서 비움) · `transcript-buffer.ts`(`skill?` · 결과는 스냅샷 종류) · `src/skills/`(규칙 사본 · PC 폴더 · `SkillsState` · 명령) · `webview/chat`(팝업·칩·배지) · `settings-view.ts`·`webview/settings`(내 스킬 영역). ⚠ **`setting_sources=[]`는 그대로 — 스킬은 `plugins`로, 스킬을 고른 턴에만**(ADR-0014). ⚠ 카탈로그는 서버 스캔(+ 이 연결의 사본)으로만 — CLI 내장 스킬은 현상 유지·`/` 비노출. ⚠ 스킬 id 형식은 `orchestrator._SKILL_ID_RE` · webview `SKILL_ID_RE` · `settings-view.ts` **세 곳 복제**(`tests/test_skill_id_pair.py`가 대조). ⚠ 사용자 스킬 규칙(이름·allowlist·제어 문자·상한)은 `src/skills/skill-rules.ts`에 **사본**이 있다 — `tests/test_skill_rules_pair.py` + 공용 말뭉치 `deepassist-vscode/test/fixtures/skill-rules-corpus.json`을 양쪽 테스트가 읽는다. ⚠ 동기화 태스크는 끊김 때 **취소하지 않고** 기다린다(`to_thread`는 취소돼도 쓴다). ⚠ sweep은 **루트 잠금**을 쥔 인스턴스만 — 같은 `SESSION_SKILLS_ROOT`를 인스턴스끼리 공유하지 말 것. ⚠ `DEEPASSIST_SKILLS` 목록형·빈 값은 내장 스킬 노출도 바꾼다. SDK를 올리면 `tools/harness/skills_phase0.py`. 클라 변경이므로 version 상향 필수. 운영: [`docs/ops/default-skills.html`](docs/ops/default-skills.html) |
| **모델 선택지 목록**(`OPENAI_MODELS`·`VLLM_MODELS`) | `.env(.sample)` → `config.py` → `llm/providers.py`의 `env_models()` → `ui_meta()` → session_init → 클라 설정 패널. 클라 변경이므로 version 상향 필수. 규칙(빈 목록이 UI를 가른다·`default_model`은 목록 안·따옴표): [`deepassist/CLAUDE.md`](deepassist/CLAUDE.md) "모델·엔드포인트·키가 정해지는 경로" ③ |
| **모델 이름 체인** | **네임스페이스는 LiteLLM `model_name` 하나다**(ADR-0004). ⚠ LiteLLM 안쪽의 `litellm_params.model` == vLLM `--served-model-name` 일치는 **리포 밖 `config.yaml` 소관**이라 UI 목록에 뜨는지로만 확인된다. 상세: [`deepassist/CLAUDE.md`](deepassist/CLAUDE.md) "모델·엔드포인트·키가 정해지는 경로" ④ |
| **외부 LiteLLM 접속**(`ANTHROPIC_BASE_URL`·`DEEPASSIST_LITELLM_KEY`·`DEEPASSIST_AUTH_MODE`) | **조립은 `llm/env.py`의 `build_agent_env()` 한 곳**(`main.py`의 `os.environ.setdefault`는 안전망일 뿐 — **값 규칙을 복제하지 말 것**). ⚠ `byok`(기본값)는 리포 밖 LiteLLM `config.yaml`을 전제로 하고, 깨지면 **"연결 테스트는 통과하는데 에이전트만 인증 실패"**로 나온다. 상세: [`deepassist/CLAUDE.md`](deepassist/CLAUDE.md) "모델·엔드포인트·키가 정해지는 경로" ⑤ |
| **RAG `top_k`** | **SSOT는 `rag/config.py`의 `DEFAULT_TOP_K`.** ⚠ **`deepassist/tools/registry.py`의 `rag_search` `extra_kwargs`에만 리터럴로 복제**돼 있다(모듈 정의 시점에 값이 필요한데 거기서 rag를 import하면 부팅이 langchain에 묶인다) — **둘 다** 고칠 것(`tests/test_rag_config.py`가 고정). 상세: [`rag/CLAUDE.md`](rag/CLAUDE.md) "top_k · 후보 수" |
| **RAG 임베딩·리랭커**(`EMBEDDING_URL`·`EMBEDDING_MODEL`·`RERANKER_URL`·`RERANKER_MODEL`) | **SSOT는 `rag/config.py`**(deepassist/config.py 아님 — `rag/`는 자기완결 재사용 패키지) → `rag/base.py` → `rag/search.py` → `tools/knowledge.py`. ⚠ **API Key 노브는 따로 없다 — 게이트웨이 키 `DEEPASSIST_LITELLM_KEY`를 `tools/knowledge.py`의 `_rag_api_key()`가 호출 단위로 주입한다**(ADR-0012). 사용자 프로바이더 키를 쓰지 말 것 — vLLM 패널엔 키 입력란이 없어 문서 검색이 죽는다(2026-09-16). ⚠ **임베딩 모델을 바꾸면 벡터 DB 재구축 필수.** ⚠ **리랭커는 기본 비활성**(2026-10-05) — 끄려면 `.env`에 **빈 값 줄을 남길 것**(줄 삭제·주석 처리 시 `start.sh`가 export한 옛 값이 살아남아 "비웠는데 호출된다"). 상세: [`rag/CLAUDE.md`](rag/CLAUDE.md) "임베딩·리랭커" |
| **`CLAUDE_CONFIG_DIR`**(SDK 설정/기록 디렉토리) | **env 노브 없음 — `.env`·`main.py`·`options.env` 어디에도 넣지 말 것.** 주면 CLI 설정 파일이 옮겨가 기존 설정과 단절된다. `config._pin_claude_config_dir()`가 import 시점에 상속값을 제거한다. 경위: `memory/trouble_shootings/core-infra.md` · [`deepassist/CLAUDE.md`](deepassist/CLAUDE.md) `config.py` 항목 |
| **LLM 프로바이더**(`DEEPASSIST_DEFAULT_PROVIDER`·`OPENAI_*`·`VLLM_BASE_URL`) | **`llm/registry.py`가 SSOT** → session_init → 클라 설정 패널(`capabilities`로 그려지므로 **vsix 재배포 불필요**). **값 해석은 `llm/base.py`의 `resolve()` 한 곳.** ⚠ **`OPENAI_API_KEY`는 webview로 내려간다** — 다중 사용자 서버에서는 `.env`를 비울 것. 상세: [`deepassist/CLAUDE.md`](deepassist/CLAUDE.md) "모델·엔드포인트·키가 정해지는 경로" ①② |
| **클라 LLM 설정 저장소**(프로바이더별) | **칸을 프로바이더끼리 공유하지 말 것**(ADR-0005 — 공유가 "vLLM 값이 OpenAI에 남는" 신고의 원인이었다). 모델 `gtas.providerConfigs` · 키 `deepassist.apiKeys`(키체인). `package.json` 설정 스키마 변경이므로 **version 상향 필수**. 상세: [`deepassist-vscode/CLAUDE.md`](deepassist-vscode/CLAUDE.md) "LLM 설정은 프로바이더 단위다" |
| **서버 코드 일반** | 위 **"서버 코드 불변식"**(멀티 OS · 이벤트 루프 · 모듈 전역 상태 · 회수 범위) 전체 |

원칙: 값·계약은 **SSOT 한 곳**(코드 또는 `.env`)에 두고 나머지는 그곳을 참조. 부득이 복제한 값은 이
표에 등재해 드리프트를 막는다.

## 구현 후 회귀 점검 — 커밋 전 마지막 단계

**동작 확인으로 끝내지 말고 "무엇을 깨뜨렸을 수 있는가"를 훑는다.** 해당되는 줄만 본다.

- **종료·정리 경로에 추가** → 그것이 마지막 통지(`agent_complete`)를 막지 않는가
- **버퍼·배치·비동기** → 이벤트 순서 역전 · 버퍼에 갇혀 안 나가는 경로
- **와이어 계약 변경** → 구버전 클라가 종전대로 도는가(필드는 **추가만**)
- **턴/세션 상태 추가** → `begin_turn`에서 비울지 말지를 근거로 답할 수 있는가 · **서브에이전트의
  병렬 호출이 섞여도 맞는가**(위 "멀티 에이전트" 불변식 — handler는 호출자를 모른다)
- **방어 코드 손댐** → 그게 실제로 불리는가(**"있다" ≠ "동작한다"**)
- **표시 변경** → 같은 데이터의 다른 표면(복사·요약 카드)이 함께 깨지지 않는가
- **테스트 추가** → 수정 전 코드에서 실패하는가(**음성 대조**)

고치지 않기로 한 것은 커밋 `검증` 절에 **미확인으로 명시**한다 — "확인 못 했다"와 "문제없다"는 다르다.

⚠ **문서에 코드 줄번호(`file.py:123`)를 쓰지 말 것 — 심볼 이름으로 가리킨다.** 리팩터링 한 번에
전부 어긋나고, 일괄 치환으로 고치면 서로 다른 항목이 같은 번호로 수렴해 **더 틀린 문서**가 된다
(2026-08-16에 실제로 그랬다). 심볼은 grep으로 즉시 찾히고 드리프트하지 않는다.

## RAG · MCP

- **문서 RAG(서버직접)**: `rag/`(재사용·자기완결)를 `tools/knowledge.py`가 위임 없이 호출,
  `mcp__knowledge__rag_search` 하나로 노출. **마크다운 문서 전용 — 코드 RAG는 폐기됐다**(소스코드는
  위임 도구 glob/grep/read로 클라 워크스페이스에서 확인).
  임베딩·리랭커는 **OpenAI 호환 원격 엔드포인트**(기본 구성은 LiteLLM 게이트웨이)이고, API Key는
  **게이트웨이 키(`DEEPASSIST_LITELLM_KEY`)를 호출 단위로** 주입한다(ADR-0012) — 사용자 프로바이더
  키가 아니고, 캐시된 인스턴스에 키를 굽지도 말 것(위 확산 표 참조).
  → [`rag/CLAUDE.md`](rag/CLAUDE.md) · [`deepassist/tools/CLAUDE.md`](deepassist/tools/CLAUDE.md)
- **외부 MCP**: `.env`의 `DEEPASSIST_MCP_SERVERS`(JSON)를 orchestrator가 SDK `mcp_servers`에 병합.
  → [`deepassist/CLAUDE.md`](deepassist/CLAUDE.md)
