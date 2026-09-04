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

## 명령어 · 설치

[`README.md`](README.md) "개발 › 자주 쓰는 명령"에 모아 두었다(설치·기동·문법 검사·테스트·vsix 빌드).
**`tests/`는 부분 커버리지다** — 네트워크·SDK 없이 도는 순수 계약만 덮으므로, 그 밖의 경로는
문법 검사와 실측 하네스로 확인한다(특히 다중 클라·이벤트 루프 문제는 테스트로 잡히지 않는다).

**클라이언트 확장(`deepassist-vscode/`)은 형제 리포 `../dev_agent_client/g-tas-vscode`의 재사용 코드**다.
수정 전 계약 확인·version 상향 규칙은 [`deepassist-vscode/CLAUDE.md`](deepassist-vscode/CLAUDE.md).

## Git 정책

> ⚠️ **커밋·푸시는 언제나 `main`에만 한다. 사용자가 명시적으로 요청하지 않는 한 브랜치·PR을 만들지 말 것.**
> (기본 브랜치 보호용 "브랜치 먼저 생성" 관습은 이 저장소에 적용하지 않음 — 단일 사용자 로컬 운용)
> ⚠ 전제: `.claude/settings.json`의 `worktree.bgIsolation: "none"` — 지우면 백그라운드 세션이 워크트리 브랜치를 만든다.

- 커밋 메시지: 제목 `[FIX]/[DIAG]/docs` 등 + 본문 `증상/원인/수정/검증`, 마지막 줄
  `Co-Authored-By: Claude Opus 5 (1M context) <noreply@anthropic.com>`.
  ⚠ 모델명은 **실제로 작성한 모델**을 쓴다 — 이 줄은 귀속(attribution)이지 고정 문자열이 아니다.
  다른 모델로 작업했으면 그 이름으로 바꾸고, 이 템플릿도 함께 갱신할 것.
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
- **`deepassist/protocol.py` 필드명은 재사용 확장(`../dev_agent_client/shared/protocol.py`)과 완전 일치**
  해야 한다. 위임 `tool_name`(`config.CLIENT_TOOL_NAME`)도 확장 `tool-executor`가 기대하는 이름과 일치.
- **SDK 연동은 런타임 미검증.** 옵션 kwarg명·SDK 메시지 클래스/필드·`@tool` 스키마는 코드에
  `⚠ 검증(§11)`로 표시. `_translate()`는 `type(msg).__name__`+`getattr`로 방어 처리 — 이 패턴을 유지.
- **SDK 의존 모듈은 지연 import**(`_build_options()` 내부). SDK 미설치 시에도 서버가 부팅되고
  `user_message`에서만 `sdk_missing`을 반환하기 위함 — 최상단으로 끌어올리지 말 것.
- **언어 컨벤션**: docstring·주석·UI 메시지·프롬프트는 **한국어**, 코드 식별자는 **영어**(PEP 8).

## 변경 시 확산(ripple) 확인 — 필수 절차

**어느 한 곳을 바꾸면, 그 값/계약이 참조되는 다른 모든 곳을 함께 확인·수정한다.** 한쪽만 고치면 다른
파일·다른 OS·클라이언트에서 조용히 깨진다. 변경 후 `python -m py_compile ...`·`bash -n ...`로 재확인.

| 바꾸는 것 | 함께 확인/수정할 곳 |
|---|---|
| **포트**(8000·4000·8080) | `.env(.sample)` · `start.sh`(8000) · `config.py` · `README.md`·`CLAUDE.md` · **클라 `gtas.serverUrl`** · **`.env`의 `GTAS_SERVER_URL`**(아래 행) · 외부 LiteLLM(4000)·vLLM(8080) 실행 설정 |
| **클라가 접속할 서버 주소**(`GTAS_SERVER_URL`) | **확장 소스에 하드코딩 금지 — 주소는 이 노브 하나로만 관리한다.** `.env(.sample)`에 두고 `build_client.sh`가 그 한 줄을 뽑아 `esbuild.js`의 `define`으로 `__DEFAULT_SERVER_URL__`에 굽는다 → `extension.ts`가 읽는다. 확장은 서버와 **다른 머신**이라 `.env`를 런타임에 못 읽으므로 **빌드 시점 주입**이다. ⚠ `.env.sample`에 현재 배포 IP가 기본값으로 들어 있다(그대로 복사·빌드하면 종전 동작) — **배포 서버가 바뀌면 여기부터 고칠 것**. 런타임 우선순위는 `gtas.serverUrl` > 클라 `GTAS_SERVER_URL` > 빌드 주입값 |
| **접속 사용자 신원**(사번·이름·부서·내부IP / `GTAS_DIRECTORY_URL`) | **조회·파싱은 전부 클라가 하고, 서버는 헤더를 받아 로그만 남긴다.** 사번은 `util/identity.ts`의 `resolveEmployeeNo`(**`os.userInfo()`가 1순위 — 스폰 없음**, `whoami`는 폴백이고 그때도 `spawnCapture`+`decodeProcessOutput`를 쓴다: 동기 spawn은 WS를 끊고 한국어 Windows 출력은 CP949다). 조회는 `<GTAS_DIRECTORY_URL>/<사번>` → `data.NAME_KOR`·`data.DEPT_NAME_KOR`(⚠ **`data` 아래 한 겹**). 캐시는 `globalState`이고 유효성은 **사번 + URL + 상태별 수명 + 저장된 항목의 모양**으로 판정한다 — ⚠ **신원 구조체에 필드를 더하면 `usableCacheEntry`의 필수 필드 목록에 같이 넣을 것.** 구버전이 남긴 항목에는 그 필드가 **없는데** 캐시 경로가 그대로 되돌려주므로, 새 필드만 조용히 미보고가 된다(2026-09-04: `detail`이 그렇게 빠져 서버 로그에 `[lookup-failed]`만 남았다). ⚠ **캐시 키를 v2로 올려 때우지 말 것** — 이번 필드만 고치고 다음 추가에서 재발한다(실제로 `url` 때의 "키를 올릴 필요 없다"는 판단이 그대로 상속됐다). ⚠ `resolveIdentity`는 `activate()`에서 **한 번만** 돈다 — 한 번 오염되면 캐시 수명(10분)이 아니라 **그 창이 사는 내내** 그 헤더로 접속한다 — ⚠ **성공 12시간 / 실패 10분을 같은 값으로 되돌리지 말 것**(실패를 길게 캐시하면 URL 오타를 고쳐도 조회가 아예 나가지 않아 설정 단계가 갇히고, 로그만으로는 URL 탓인지 캐시 탓인지 갈리지 않는다 — 그래서 캐시된 실패를 쓸 때는 남은 시간을 로그에 남긴다). `no-url`은 캐시하지 않는다(설정을 넣으면 다음 리로드에 바로 반영돼야 한다). URL 노브는 `GTAS_SERVER_URL`과 같은 경로 — `.env(.sample)` → `build_client.sh`(한 줄 추출) → `esbuild.js` define `__DEFAULT_DIRECTORY_URL__` → `identity.ts`, 런타임 우선순위는 설정 `gtas.directoryUrl` > 빌드 주입값(⚠ 빌드 주입이라 **URL을 바꾸면 재빌드·재배포**가 필요하다). 전달은 **업그레이드 헤더 6개**(`x-gtas-employee-no`·`-user-name`·`-department`·`-identity-status`·`-identity-detail`·`x-gtas-client-ip`) — `ws-client.ts`의 `setIdentity`와 `ws/handler.py`의 `_IDENTITY_HEADERS`가 **한 세트이고 1글자만 달라도 조용히 미보고가 된다**. ⚠ **`-identity-detail`(실패 사유)을 빼지 말 것** — `status`는 부류(`lookup-failed`)고 `detail`이 갈래(`http-401`·`timeout`·`Failed to parse URL @<url>`·`data 키: …`)다. detail이 없으면 서버 로그를 보는 사람은 원인을 못 가려 사용자에게 클라 출력 채널을 열어 읽어 달라고 부탁해야 하고, 그러면 **서버 로그에 남기는 이 기능의 목적 자체가 없어진다**(2026-09-03에 실제로 그렇게 막혔다). ⚠ 사유가 **올 자리인데 안 온 경우**는 빈칸으로 두지 않고 `사유 미보고`로 찍는다(`_STATUS_WITHOUT_DETAIL`에 든 `no-url`·`no-account`는 status가 곧 전부라 예외) — 빈칸이면 "사유가 없음"과 "사유를 못 받음"이 로그에서 갈리지 않아 2026-09-04에 클라를 따로 태워 보고서야 원인을 알았다. 검증은 `lookupDirectory`(생성)·서버(해석)만이 아니라 **`resolveIdentity`→`setIdentity`→실제 헤더 구간**까지 — 값이 사라진 곳이 정확히 그 사이였다. 사유도 클라가 만든 문자열이라 같은 정리(제어문자 제거·길이 상한 `_IDENTITY_DETAIL_MAX_LEN`)를 거친다. ⚠ **길이 상한은 클라 `MAX_DETAIL_LEN`과 한 세트다(둘 다 120)** — 좁은 쪽이 실효 상한이고, 클라가 먼저 버린 정보는 서버가 넉넉해도 영영 오지 않는다(60자이던 시절 실제 사내 URL이 그 경계에 걸려 잘렸다, 2026-09-04). `tests/test_client_identity.py::test_client_and_server_caps_are_a_pair`가 소스를 읽어 대조한다. ⚠ **자를 땐 `…`를 붙여 잘렸다는 것을 보이게 한다** — 말없이 자르면 `…/emp/12`로 끝나는 사유를 원래 주소로 읽어 엉뚱한 곳을 판다. **내부(사설) IP**(`x-gtas-client-ip`)는 클라 `util/identity.ts`의 `resolveLocalIp`가 정한다 — ⚠ **인터페이스 목록에서 고르지 않는다**: `probeLocalIp`가 서버 호스트로 UDP 소켓을 `connect`해(**패킷은 나가지 않는다** — 커널 라우팅 조회일 뿐) "이 서버로 나갈 때 내 출발지 주소"를 그대로 얻는다. 그래서 `extension.ts`가 `resolveIdentity`에 **`wsUrl`을 넘긴다**(빼면 조용히 폴백으로 떨어진다). 폴백 `pickInterfaceIp`만 휴리스틱이고(사설 대역 우선 → 가상 어댑터 후순위 → 169.254 제외), 어느 경로가 답했는지는 클라 출력 채널에 남는다. ⚠ **IP는 캐시하지 않는다** — 사번·이름·부서와 수명이 다르다(Wi-Fi↔유선·VPN으로 접속마다 바뀐다). `globalState`에는 빈 값으로 저장하고 `resolveIdentity`가 매번 새로 구해 캐시 위에 덮는다(`tests/identity.test.js`가 고정). 서버는 이 값만 문자 집합을 좁혀 검사한다(`_IDENTITY_IP_RE` — 이름표가 `내부IP`인 자리에 임의 문장이 들어오는 것을 막는다. zone id `%eth0`은 통과시킨다). ⚠ **소켓의 peer 주소와 별개다** — `_format_where`가 `(내부IP … · peer …)`로 **둘 다** 찍는다: 같으면 NAT이 없다는 뜻이고 다르면 프록시/VPN을 지났다는 뜻이라, 중복으로 보고 한쪽을 지우면 그 구분이 사라진다. ⚠ `workspace_metadata`가 아니라 헤더인 이유: 서버가 `connection open` 직후에 찍어야 하는데 메타는 셸 감지·인터프리터 실측을 기다려 1~2초 뒤에 온다. ⚠ 값은 **`encodeURIComponent`↔`unquote`** — 한글이고 헤더는 latin-1이다. ⚠ 서버는 **제어문자를 제거하고 길이를 자른다**(`_clean_identity_value`) — 클라가 개행을 넣으면 **가짜 로그 줄**을 만들 수 있다. ⚠ 로그 줄이 보이는 것은 `main.py`가 **`deepassist.ws.access` 로거만 INFO로 고정**하기 때문이다(기본 `LOG_LEVEL`은 WARNING — 이 줄을 지우면 아무것도 안 보인다). ⚠ **관측용 라벨이지 인증이 아니다** — 인가에 쓰지 말 것(`docs/design/auth-and-analytics.md` §2.2(e)). 클라 변경이므로 version 상향 필수. ⚠ **정상 경로가 전송 단계에서 실패하면 OS `curl`로 한 번 더 시도한다**(`fetchViaCurl`) — `fetch`(undici)와 curl은 다른 스택이라(curl은 OS 인증서 저장소·네트워크 설정을 그대로 쓴다) "cmd에서 curl은 되는데 확장만 timeout"이 반복 신고됐다. ⚠ **전송 실패에만 폴백한다** — HTTP 상태·JSON 아닌 본문은 *서버가 준 답*이라 curl로 다시 물어도 같다. ⚠ 폴백도 `--noproxy *`(직접 접속 고정과 같게)이고 **`-k`를 넣지 말 것**(닿는 방법을 바꾸는 것이지 검증을 포기하는 게 아니다). 셸을 거치지 않는다(`spawnCapture` 인자 배열 — 셸 문자열 합성은 URL의 `&`가 명령을 쪼개는 주입 경로다). ⚠ **이것은 우회이므로 성공해도 남긴다**: `status: ok` + `detail: 'via-curl'`. 그래서 서버 `format_identity_line`이 **ok에도 detail이 있으면 찍는다** — 예전 규칙(ok면 detail을 버린다)을 좁혀 바꾼 것이고, 안 그러면 배포가 외부 바이너리에 의존하게 된 사실이 서버 로그 어디에도 남지 않는다(정상 성공에는 클라가 아무것도 붙이지 않으므로 조용함은 그대로). ⚠ 폴백 사유 표식은 **짧게**(`curl:exit-28`·`curl:no-exec?`) — detail 120자에서 길어지면 URL이 먼저 잘린다. 사람이 읽을 설명은 클라 로그가 진다. 고정: `tests/test_client_identity.py` · `deepassist-vscode/test/identity.test.js` |
| **클라 egress HTTP**(사내 CA·프록시) | **SSOT는 `deepassist-vscode/src/util/http-dispatcher.ts`** — CA 조립(`buildConnectOptions`)을 웹 도구(`tool-executor._httpGet`)와 신원 조회(`util/identity.ts`)가 공유한다. ⚠ **프록시는 공유하지 않는다.** 웹 도구는 폐쇄망에서 **인터넷으로 나가므로** `getProxyDispatcher()`, 신원 조회는 **사내 인트라넷 호스트**라 `getDirectDispatcher()`(프록시 미사용 고정)를 쓴다. 프록시 코드는 원래 웹서칭용으로 들어왔는데 신원 조회가 그대로 재사용하면서 딸려 들어왔고, **timeout 사고 원인 셋 중 둘(`NO_PROXY` 미처리·스킴 무시)이 그 경로에서만 생길 수 있는 것**이었다 — 잘못 잡힌 프록시가 사내 요청을 삼키면 거부가 아니라 조용히 매달린다(2026-09-04). ⚠ 되돌리지 말 것 — 디렉토리가 프록시 뒤에 있는 배포가 생기면 그때는 `ECONNREFUSED`로 **크게** 실패하므로 그걸 보고 노브를 넣는다. ⚠ 프록시를 안 타는 것과 **TLS를 대충 하는 것은 다르다** — 직접 연결에도 사내 CA는 그대로 싣는다. ⚠ **`http:`면 CA를 조립하지 않는다**(TLS가 없어 쓸 데가 없다 — 예전에는 무조건 조립해 `activate()`가 쓰지도 않을 인증서 전량 열거를 물었다). ⚠ 그래도 **dispatcher는 반드시 준다 — `undefined`를 돌려주지 말 것.** 안 주면 undici가 전역 dispatcher(`globalThis[Symbol.for('undici.globalDispatcher.1')]`)를 쓰는데, **확장 호스트는 모든 확장이 한 프로세스**라 남의 확장이 `setGlobalDispatcher`로 사내 프록시를 깔아 두면 우리 사내 조회가 그 프록시를 탄다 — 프록시를 없앤 고정이 뒷문으로 무효가 되고 증상은 또 원인 없는 `timeout`이다. 원래 `tool-executor`의 private 메서드였고, **복제하지 말 것**: CA 조립이 두 벌이 되면 한쪽만 고쳐도 아무 오류가 나지 않고 증상은 "조회 실패" 한 줄로만 나타난다. 세션 캐시(`_caBundle`)가 모듈 레벨인 것도 의도다 — 인스턴스별로 두면 Windows에서 PowerShell 인증서 전량 열거가 **접속 경로에서 두 번** 돈다(2026-08-27 사고). undici는 OS 저장소도 `NODE_EXTRA_CA_CERTS`도 `HTTP_PROXY`/`NO_PROXY`도 안 보고 `connect.ca`가 기본 저장소를 **대체**한다 — 그 넷을 이 한 곳이 해소한다. ⚠ **프록시 선택은 대상 스킴을 따른다** — SSOT는 같은 파일의 `resolveProxy(targetUrl)`이고 `getProxyDispatcher`도 이것을 쓴다. 스킴을 안 보고 `HTTPS_PROXY`를 최우선으로 집던 시절, `http://` 사내 주소가 HTTPS용 외부 프록시로 나가 매달렸다(curl은 `http://`에 `http_proxy`만 쓴다) — 증상은 또 원인 없는 `timeout`이었고 **`NO_PROXY` 처리가 이것을 가려 주지 않는다**(그 호스트가 목록에 없으면 우회 판정은 할 일이 없다, 2026-09-04 실사고). ⚠ 대문자 `HTTP_PROXY`는 curl과 달리 **계속 받는다** — 떨어뜨리면 그 변수로 나가던 웹 도구 egress가 조용히 직접 접속이 된다(정책 누수). ⚠ **`resolveProxy`의 `source`를 지우지 말 것** — 프록시를 탔는지가 어디에도 안 남아 서버 로그의 `timeout` 한 줄로 경로를 못 가린 것이 이 증상을 **세 번** 쫓게 만든 이유다. `lookupDirectory`가 같은 함수로 경로를 로그에 남기고 실패 사유에 경로 표식을 실어 서버까지 보낸다 — `direct`(프록시 없는 환경) · `direct(proxy-off)`(프록시가 설정돼 있으나 사내 조회라 안 탐) · `route?`(판정 전에 실패 — **`direct`로 뭉개면 없는 사실을 만들어 낸다**). 표식은 URL **앞**이다 — detail은 뒤부터 잘린다. ⚠ **`NO_PROXY` 판정에는 대상 주소가 필요하다** — `getProxyDispatcher(targetUrl)`에 URL을 넘기지 않으면 우회가 조용히 꺼지고, 사내 전용 호스트가 외부 프록시로 나가 **거부가 아니라 매달리다 `timeout`** 이 된다. 판정부는 순수 함수 `bypassesProxy`로 떼어 `test/http-dispatcher.test.js`가 고정한다(하위 도메인은 걸리되 `evilcorp.example`처럼 접미사만 같은 남의 도메인은 안 걸린다 — **과잉 우회는 정책이 새는 것**이라 더 위험하다). 실효값은 `http.noProxy`(배열) > `NO_PROXY`/`no_proxy`. ⚠ **CIDR은 미지원**(curl도 안 한다). ⚠ 우회할 때도 **CA는 계속 싣는다** — 투명 인터셉션은 프록시 설정과 무관하다. ⚠ **`getProxyDispatcher()`를 요청 타임아웃 안에 두지 말 것** — 세션 첫 호출은 OS 인증서 저장소를 훑고(Windows는 PowerShell 전량 열거, 자체 상한 8초) 그 시간이 예산을 먹으면 **패킷 한 장 나가기 전에** abort가 걸려 `timeout`으로 기록된다(= curl은 되는데 확장만 실패, 2026-09-04 실사고). 타이머는 dispatcher(`getProxyDispatcher`·`getDirectDispatcher`)를 받은 **뒤에** 건다 — `util/identity.ts`·`tool-executor._httpGet` 둘 다. 상한을 올리는 것은 완화다. ⚠ 이 비용을 처음 무는 것은 **디렉토리 URL이 `https:`일 때만** `activate()`의 신원 조회다. `http:`이거나 URL 미설정이면 조립을 건너뛰므로 **첫 `WebSearch`/`WebFetch`가 대신 문다**(둘 다 예산 밖이라 타임아웃은 안 나지만 첫 호출이 그만큼 느리다). 손대면 `WebSearch`/`WebFetch` 회귀 점검 필수 |
| **클라 배포·자동 업데이트**(`DEEPASSIST_CLIENT_DIST_DIR`) | 게시는 `build_client.sh`(**기본 동작** — `dist/client/`에 vsix + `latest.json`, 끄려면 `--no-publish`). ⚠ **게시 순서와 원자성이 계약이다**: `vsix를 .part에 쓰고 mv(rename) → latest.json 원자적 교체 → 예전 vsix 정리`. `cp`로 제자리에 덮어쓰면 같은 버전 재게시 때 **내려받는 중인 파일이 잘리고**, 정리를 먼저 하면 그 사이 클라가 404를 만난다(2026-09-04 실사고). 이 블록은 `PUBLISH-BEGIN`~`PUBLISH-END` 마커 사이를 `tests/test_client_publish.py`가 **잘라내 실행**하므로 마커를 지우지 말 것. 서빙은 `main.py`의 `/api/client/latest`·`/api/client/download`(경로 문자열은 `client_dist.MANIFEST_PATH`·`DOWNLOAD_PATH`와 한 세트), 통지는 `ws/handler.py`의 `session_init.client_update`(**필드 추가만** — 구버전 클라는 무시), 판정은 `client_dist.read_manifest`(SSOT — 매니페스트는 신뢰 경계 밖으로 다룬다: 경로 성분·해시·크기·`min_version` 모순까지 걸러내고, 클라 `normalize()`도 같은 검사를 다시 한다). ⚠ 읽기는 `_read_manifest_safely()`로 **시간 상한 + 예외 격리** — 부가 기능이 `session_init`을 막으면 안 된다. 클라는 `update/version.ts`(순수 판정 + payload 형태 검사 `normalizeUpdateInfo`)+`update/update-notice.ts`(알림·**리로드 제안 시점**)+`update/installer.ts`(다운로드·sha256/크기 검증·설치 **내장→CLI→수동** 3경로). ⚠ **내려받기 직전에 매니페스트를 다시 읽는다**(`update-notice.refreshed` → `manifest_path`) — 안 그러면 무결성 기대값은 **접속 시점**, 바이트는 **클릭 시점**이라 그 사이 재게시에 "크기 불일치"로 죽고, 같은 버전 재게시면 `notified` 억제 탓에 그 창이 **영영** 옛 값에 갇힌다(2026-09-04 실사고). ⚠ 실패는 **단계로 갈라 알린다**(`InstallOutcome.stage`) — 다운로드 실패를 "내장 명령과 code CLI 양쪽 모두"로 알리면 신고가 설치 경로를 가리킨다. ⚠ **재확인 결과가 설치본보다 높지 않으면 설치하지 않는다** — 알림 뒤 롤백되면 "새 버전이 있습니다"를 보고 누른 사용자에게 **더 낮은 버전이 깔린다**(재확인이 새로 연 경로). ⚠ 재확인 구간도 `withProgress`로 덮는다 — 진행률은 내려받기 시작에야 떠서 클릭 후 최대 10초가 무표시가 된다. ⚠ **내장 `installExtension`은 폐쇄망에서 갤러리에 붙어 실패한다** — CLI 폴백(`code --install-extension … --force`)을 지우지 말 것(2026-08-27 실사고). ⚠ CLI 탐색의 **최우선 후보는 `process.execPath`**(지금 도는 VSCode 자신) — appRoot 유추·PATH는 Windows에서 둘 다 빗나간다(2026-08-28 실사고). ⚠ **턴 실행 중에는 리로드를 제안하지 않는다**(끊기면 그 턴이 취소 — ADR-0007) — 미뤄 둔 제안은 턴 종료와 **재접속 양쪽**에서 재질의(둘 중 하나만 두면 영원히 미뤄진다). ⚠ **`deepassist-vscode/package.json`의 version을 올리지 않으면 아무에게도 알림이 가지 않는다**(VSCode도 같은 버전을 업데이트로 보지 않는다). ⚠ 다운로드 호스트는 **접속 중인 서버**에서만 파생한다 — payload에 절대 URL을 싣지 말 것. 동작 노브는 클라 설정 `gtas.autoUpdate`(`prompt`/`auto`/`off`) 하나 — `package.json` 스키마 + `update-notice.ts`가 한 세트(⚠ `off`여도 `min_version` 미달이면 알린다, `auto`도 건너뛰기를 존중). 접속 클라 버전은 `workspace_metadata.client_version`(가산 필드 — 확장 `ws-client.ts` + `extension.ts`가 채우고 `ws/handler.py`의 `_log_client_version`이 남긴다. **미달일 때만 WARNING** — 기본 레벨이 WARNING이라 정상 접속까지 올리면 진짜 경고가 묻힌다). 결정·기각안: `docs/adr/0008-server-hosted-client-update.html` · 릴리스 전 실기능 점검: `docs/ops/client-update-test.html`(확장 호스트가 있어야 확인되는 부분 — 테스트로 안 잡힌다) |
| **SDK stdout 프레임 상한 · 스트림 파손 관측**(`DEEPASSIST_SDK_MAX_BUFFER_BYTES`·`DEEPASSIST_TOOL_OUTPUT_WARN_CHARS`·`DEEPASSIST_CLI_STDERR_TAIL_LINES`) | `.env(.sample)` → `config.py`(값·근거 SSOT) → `orchestrator._build_options`(`max_buffer_size`·`stderr=session.note_cli_stderr`) · `ws/session.py`(`note_cli_stderr`/`cli_stderr_tail`, 턴마다 비움) · `tools/__init__.py`(`note_tool_output_size` — **모든 도구 결과가 지나는 한 곳**) · `orchestrator._log_cli_stderr_tail`(오류 경로). ⚠ **상한을 올리는 것은 완화이지 수정이 아니다** — 원인이 둘(큰 프레임 / 파서 누적 desync)이고 로그로만 갈린다. 판정: `docs/observability/sdk-stream-broken.html` · 고정: `tests/test_stream_broken.py` |
| **오류를 사용자에게 보이는 방식**(`MT.ERROR`) | 분류는 `orchestrator._ERROR_HINTS`(**순서가 우선순위** — 맨 substring 매칭이라 앞 항목이 뒤 항목 문구를 가로챌 수 있다) → `session.send(MT.ERROR, {code, message})` → 클라 `extension.ts`(`wsClient.on('error')` — 로그 + `chatController.postMessage`, 토스트는 `busy` 제외) → webview `chat/main.js`(`case 'error'` → `appendErrorCard`) + `chat/styles.css`(`.message.error`). ⚠ **토스트만으로 끝내지 말 것** — 2026-09-03 사고에서 턴이 죽었는데 대화에 흔적이 0이었다. 클라 변경이므로 version 상향 필수 |
| **WS keepalive · 끊김 처리** | 계층이 셋(uvicorn PING · 앱 ping · 도구 heartbeat)이고 **끊기면 그 턴이 취소된다** — 상세는 [`deepassist/ws/CLAUDE.md`](deepassist/ws/CLAUDE.md) "keepalive는 3계층" · [`deepassist-vscode/CLAUDE.md`](deepassist-vscode/CLAUDE.md) "재연결 상태머신" |
| **WS 메시지 필드**(`protocol.py`) | 재사용 확장 `../dev_agent_client/shared/protocol.py` + 확장 src. **1글자만 달라도 조용히 무시/오동작** |
| **워크스페이스 도구 추가/삭제** | `tools/registry.py`가 SSOT — 항목 추가만으로 `config.DELEGATED_TOOLS`·`DISABLED_BUILTINS`·`CLIENT_TOOL_NAME`·`delegated.py`·`orchestrator` allowed_tools가 파생된다. **손으로 맞출 곳은 `prompts.py` 도구 지침뿐.** `CLIENT_TOOL_NAME`은 클라 `tool-executor`가 기대하는 이름과 일치해야 함(불일치 시 도구 실패, §11) |
| **웹 도구**(`web_search`·`web_fetch`) | `registry.py`(`shadows_builtin="WebSearch"/"WebFetch"`) + `prompts.py`(근거 우선순위) + **클라 `tool-executor.ts`**(`case 'WebSearch'/'WebFetch'`). **모든 웹 egress는 폐쇄망 서버가 아니라 클라 PC에서** — 프록시·인터스티셜 감지·SSRF 거부는 **클라 책임**. 클라 변경이므로 version 상향 필수. 설계: `docs/design/web-search.html` |
| **서브에이전트**(`DEEPASSIST_ALLOW_SUBAGENTS`·`_SUBAGENT_*_TOOLS`) | `.env(.sample)` → `config.py` → **`subagent.py`**(`_SUBAGENT_TOOL_NAMES` **+ `_SUBAGENT_HARVEST_TOOLS`를 한 세트로**) → `orchestrator._build_options` + `prompts.py`(회수 지시). ⚠ **스폰만 승인하면 모델이 결과를 못 읽어 "결과가 모이는 대로 정리하겠다"로 끝난다.** 경위: `docs/rev_history/2026-07-29_…html` §12 |
| **모델 선택지 목록**(`OPENAI_MODELS`·`VLLM_MODELS`) | `.env(.sample)` → `config.py`(`_model_list()` 파싱) → **`llm/providers.py`의 `env_models()`가 파생 규칙 SSOT** → `llm/base.py` `ui_meta()`의 `models`·`default_model` → `ws/handler.py`(session_init) → 클라 `settings-view.ts`(`ProviderMeta.models` + 재연결 시 목록에 있는 값은 유지) · `webview/settings/main.js`(`renderModelField`) · `index.html`(`model-select`). **목록이 비었는가 하나로 드롭다운/텍스트가 갈린다 — capability 플래그를 새로 만들지 말 것**(ADR-0006). ⚠ `default_model`은 **언제나 목록 안**이어야 한다(밖이면 드롭다운이 표시하지 못해 보이는 모델 ≠ 도는 모델). 클라 변경이므로 version 상향 필수 |
| **모델 이름 체인** | **네임스페이스는 LiteLLM `model_name` 하나다** — 설정 패널 목록도 실행 모델(`ANTHROPIC_MODEL`)도 이 이름을 쓴다(`llm/litellm_gateway.py`가 `/v1/models`로 조회). `.env DEEPASSIST_MODEL`은 클라·프로바이더 `.env`가 모두 빈 경우의 최종 폴백이고 **그 자체에 하드코딩 기본값이 없다**(비면 빈 값이 실행까지 간다 → SDK가 기본 Anthropic 모델명을 요청해 404. 특정 배포의 모델명을 코드에 심지 말 것 — 어디서 온 이름인지 추적할 수 없게 된다). LiteLLM 안쪽에서 `litellm_params.model` == 실제 vLLM `--served-model-name`이어야 하고, 이 일치는 리포 밖 `config.yaml` 소관이라 **UI 목록에 뜨는지로만 확인된다** |
| **외부 LiteLLM 접속**(`ANTHROPIC_BASE_URL`·`DEEPASSIST_LITELLM_KEY`·`DEEPASSIST_AUTH_MODE`) | ⚠ **`byok`(기본값)는 리포 밖 LiteLLM `config.yaml`을 전제로 한다** — 샘플은 `litellm.config.sample.yaml`(README·`.env.sample`에서 링크). 전제가 깨지면 증상이 **"설정 패널 연결 테스트는 통과하는데 에이전트만 인증 실패"** 로 나온다: 연결 테스트는 프로바이더 엔드포인트를 **직접** 찌르고 실행만 LiteLLM을 지나기 때문이다(두 경로가 겹치지 않는다 — `memory/trouble_shootings/core-infra.md`). **권위 있는 조립은 `llm/env.py`의 `build_agent_env()` 한 곳**(SDK 비의존 순수 함수 — 어떤 자격증명이 어느 백엔드로 나가는지를 결정하므로 반드시 테스트로 고정). `orchestrator._build_options`가 결과를 `options.env`로 넘기고, `main.py`의 `os.environ.setdefault`는 그 경로를 타지 않는 호출용 안전망일 뿐이다(**값 규칙을 복제하지 말 것**). 인증 모드 `byok`(Bring Your Own Key — 사용자가 가져온 자기 벤더 키로 실행)에서는 상속된 `ANTHROPIC_AUTH_TOKEN`을 자식 env에서 **제거**해야 한다 |
| **RAG `top_k`** | **SSOT는 `rag/config.py`의 `DEFAULT_TOP_K`**. `rag/search.py`·`rag/markdown.py`(`retrieve`)·`rag/__main__.py`가 파생한다. ⚠ **`deepassist/tools/registry.py`의 `rag_search` `extra_kwargs`만 리터럴로 복제**되어 있다 — 모듈 정의 시점에 값이 필요한데 거기서 rag를 import하면 서버 부팅이 langchain 설치에 묶인다(지연 import 규칙). 바꿀 때 **둘 다** 고칠 것 — 어긋나면 모델이 쓰는 도구만 다른 개수를 받고 CLI로는 정상으로 보인다(`tests/test_rag_config.py`가 고정) |
| **RAG 임베딩·리랭커**(`EMBEDDING_URL`·`EMBEDDING_MODEL`·`RERANKER_URL`·`RERANKER_MODEL`) | **SSOT는 `rag/config.py`**(deepassist/config.py 아님 — `rag/`는 자기완결 재사용 패키지). `.env(.sample)` → `rag/config.py`(`load_config()`) → `rag/base.py`(`_RuntimeEmbeddings`·`run_reranker`) → `rag/search.py`(`use_config()`로 호출 구간에만 활성) → `deepassist/tools/knowledge.py`(`_session_api_key`) · `rag/__main__.py`(build/query CLI — 키를 `getpass`로 따로 입력받는다). ⚠ **API Key는 `.env`에 두지 않는다** — 설정 패널 입력값을 `llm_registry.resolve()`로 얻는다(폴백 없음; 공용 키를 깔면 다중 사용자가 전원 소유자 예산을 쓴다). ⚠ **키를 캐시된 RAG 인스턴스에 굽지 말 것** — `_rag_cache`는 `db_path`만으로 공유되므로 남의 키로 검색이 나간다(`tests/test_rag_config.py`가 고정). ⚠ 두 URL은 모양이 다르다(embedding=base URL, reranker=전체 경로). ⚠ **임베딩 모델을 바꾸면 벡터 DB 재구축 필수**(차원 불일치는 검색 시점에 터진다) |
| **`CLAUDE_CONFIG_DIR`**(SDK 설정/기록 디렉토리) | **env 노브 없음 — `.env`·`main.py`·`options.env` 어디에도 넣지 말 것.** 주면 CLI 설정 파일이 `<home>/.claude.json` → `<home>/.claude/.claude.json`로 **옮겨가 기존 설정과 단절**된다(트랜스크립트 위치는 불변). `config._pin_claude_config_dir()`가 import 시점에 상속값을 제거하고, 같은 절대경로를 `config.CLAUDE_CONFIG_DIR`로 계산해 회수에 쓴다 → `memory/trouble_shootings/core-infra.md` |
| **LLM 프로바이더**(`DEEPASSIST_DEFAULT_PROVIDER`·`OPENAI_*`·`VLLM_BASE_URL`) | `.env(.sample)` → `config.py`(값) → **`llm/registry.py`가 SSOT**(목록·capabilities·`ui_meta`) → `config.llm_providers()` → `ws/handler.py`(session_init `providers`) → 클라 `settings-view.ts`·`webview/settings/main.js`. **값 해석은 `llm/base.py`의 `resolve()` 한 곳** — 연결 테스트와 실행이 공유한다. 규칙이 항목마다 다르다(ADR-0005): **모델·키는 클라 입력 > `.env`, 엔드포인트는 언제나 `.env`**(클라가 보낸 URL은 무시 — stale 주소가 `.env`를 이기던 사고의 제거). 실행 모델 폴백은 `orchestrator._resolve_target`. ⚠ **`OPENAI_API_KEY`는 설정 패널 초기값으로 webview에 내려간다** — 다중 사용자 서버에서는 `.env`를 비울 것(README "LLM 프로바이더 · 키 운영") |
| **클라 LLM 설정 저장소**(프로바이더별) | **칸을 프로바이더끼리 공유하지 말 것**(ADR-0005 — 공유가 "vLLM 값이 OpenAI에 남는" 신고의 원인이었다). 모델 `gtas.providerConfigs` · 키 `deepassist.apiKeys`(키체인) → `settings-view.ts`(읽기/쓰기·재연결 시 모델만 `.env`로 리셋) · `webview/settings/main.js`(프로바이더별 상태) · `ws-client.ts`(`sendPrompt`의 `provider_config`) · `extension.ts`(`migrateToProviderScopedSettings`) · `package.json`(설정 스키마 + **version 상향**) |
| **서버 코드 일반** | 위 **"서버 코드 불변식"**(멀티 OS · 이벤트 루프 · 모듈 전역 상태 · 회수 범위) 전체 |

원칙: 값·계약은 **SSOT 한 곳**(코드 또는 `.env`)에 두고 나머지는 그곳을 참조. 부득이 복제한 값은 이
표에 등재해 드리프트를 막는다.

## 구현 후 회귀 점검 — 커밋 전 마지막 단계

**동작 확인으로 끝내지 말고 "무엇을 깨뜨렸을 수 있는가"를 훑는다.** 해당되는 줄만 본다.

- **종료·정리 경로에 추가** → 그것이 마지막 통지(`agent_complete`)를 막지 않는가
- **버퍼·배치·비동기** → 이벤트 순서 역전 · 버퍼에 갇혀 안 나가는 경로
- **와이어 계약 변경** → 구버전 클라가 종전대로 도는가(필드는 **추가만**)
- **턴/세션 상태 추가** → `begin_turn`에서 비울지 말지를 근거로 답할 수 있는가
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
  임베딩·리랭커는 **OpenAI 호환 원격 엔드포인트**이고, API Key는 **세션(설정 패널) 값을 호출 단위로**
  주입한다 — 캐시된 인스턴스에 키를 굽지 말 것(위 확산 표 참조).
  → [`rag/CLAUDE.md`](rag/CLAUDE.md) · [`deepassist/tools/CLAUDE.md`](deepassist/tools/CLAUDE.md)
- **외부 MCP**: `.env`의 `DEEPASSIST_MCP_SERVERS`(JSON)를 orchestrator가 SDK `mcp_servers`에 병합.
  → [`deepassist/CLAUDE.md`](deepassist/CLAUDE.md)
