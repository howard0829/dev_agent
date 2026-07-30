# CLAUDE.md

리포 전역 규칙. **도메인 상세는 각 폴더의 스코프 `CLAUDE.md`에 있다** — 여기 없는 내용은 아래 문서 지도를 따라갈 것.

## 무엇인가

VSCode UI 기반 AI 코딩 에이전트/오케스트레이터. 자체 에이전트 루프를 구현하지 않고
**Claude Agent SDK를 core agent로 감싼다**. **DeepAssist**(서버측 오케스트레이션 계층)가
SDK의 `query()` 옵션을 조립하고, 워크스페이스 도구를 WebSocket으로 VSCode 확장에 위임한다.

## 문서 지도

- **`docs/design/architecture.md`** — 권위 있는 설계 문서. 코드 주석의 `§N`이 이 문서의 절(예: `⚠ 검증(§11)`).
- **[`memory/onboarding.html`](memory/onboarding.html)** — 구조·개발환경·query 라이프사이클 다이어그램.
  **살아있는 문서** — 의미있는 구조/흐름/계약 변경 시 그 문서 "§11 유지보수 규칙"대로 함께 갱신할 것.
- **[`docs/module-map.md`](docs/module-map.md)** — 6개 논리 도메인(ws-transport / orchestration / tools /
  rag / vscode-client / core-infra) 경계와 "계약 카탈로그". 각 도메인 폴더에 스코프 `CLAUDE.md`가 있어
  **그 폴더를 작업 디렉토리로 지정하면 해당 파일만 얹힌다**. 병렬 세션은 도메인별 `git worktree`로 분리.
- **[`memory/trouble_shootings/`](memory/trouble_shootings/)** — 같은 6개 도메인별 문제·원인·해결·**교훈**.
  한 도메인 작업 전 해당 파일을 먼저 훑을 것(새 이슈는 [양식](memory/trouble_shootings/README.md)대로 추가).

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

## 명령어

```bash
cp .env.sample .env                 # 최초 1회 — ANTHROPIC_BASE_URL(외부 LiteLLM) 등 조정
pip install -r requirements.txt
./start.sh                          # DeepAssist(8000)만 기동/정리
python -m deepassist.main           # 단독 기동 (rag 절대 import 때문에 리포 루트에서)
curl http://localhost:8000/api/health
python -m py_compile deepassist/*.py deepassist/ws/*.py deepassist/tools/*.py   # 문법 검사
bash -n start.sh                    # 스크립트 문법 검사
./build_client.sh                   # VSCode 확장(deepassist-vscode/) → .vsix (Node 20+)
```

**테스트 스위트는 아직 없다** — 위 두 문법 검사가 현재 유일한 정적 확인 수단.

**클라이언트 확장(`deepassist-vscode/`)은 형제 리포 `../dev_agent_client/g-tas-vscode`의 재사용 코드**다
(ID는 `gtas.*` 유지, 표시 이름만 리브랜딩). 수정 전 서버 `protocol.py`·`CLIENT_TOOL_NAME` 호환을 먼저
확인할 것. **확장을 바꿨으면 `deepassist-vscode/package.json`의 version을 직접 올린다** —
`build_client.sh`는 자동 증가하지 않으므로 같은 버전 vsix는 업데이트로 인식되지 않는다.
상세: [`deepassist-vscode/CLAUDE.md`](deepassist-vscode/CLAUDE.md).

## Git 정책

> ⚠️ **커밋·푸시는 언제나 `main`에만 한다. 사용자가 명시적으로 요청하지 않는 한 브랜치·PR을 만들지 말 것.**
> (기본 브랜치 보호용 "브랜치 먼저 생성" 관습은 이 저장소에 적용하지 않음 — 단일 사용자 로컬 운용)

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
내장 도구가 서버에서 먼저 실행되기 때문. §5.2)

**첨부 파일/폴더도 클라이언트 소유다.** `attached_paths`·`attached_snippets`·활성 파일의 실제 내용은
클라 워크스페이스에만 있고 서버는 경로를 불투명 라벨로만 갖는다. **파일 편집·열람의 유일한 경로는
위임 도구**(`mcp__deepassist__read/glob/grep/write/edit`)다 — "서버가 Linux라 Windows 경로를 못 읽는다"는
거부는 틀렸다(§9.1 프롬프트가 각인).

**요청 경로.** `main.py`(/ws) → `ws/handler.py` 라우팅 → `user_message`면 `orchestrator.run()` 태스크 →
`_build_options()`가 `ClaudeAgentOptions`(위임 MCP + knowledge MCP + skills + system_prompt + permission)를
조립 → `async for msg in query(...)`가 SDK 메시지를 `_translate()`로 UI 프로토콜로 변환.

**async 브리지가 핵심.** `ws/bridge.py`는 `asyncio.Future` 기반(전신 `dev_agent_client`의 동기
`threading.Event` 브리지와 다름). 위임 handler와 `query()` 루프가 같은 루프에서 동시에 돌기 때문에
가능하다 — handler가 `await bridge.request(...)`, 수신 루프가 `resolve()`로 완료, `tool_progress`가
`heartbeat()`로 deadline 연장.

**LLM 연결.** SDK는 `.env`의 `ANTHROPIC_BASE_URL`(외부 LiteLLM, 기본 4000)로 Anthropic 포맷
`/v1/messages`를 호출하고, LiteLLM이 vLLM/OpenAI로 변환한다(LiteLLM 설정은 리포 밖). SDK가 native
서브프로세스를 spawn하므로 base URL·토큰은 **3곳에서 주입**(확산 표 참조).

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
| **포트**(8000·4000·8080) | `.env(.sample)` · `start.sh`(8000) · `config.py` · `README.md`·`CLAUDE.md` · **클라 `gtas.serverUrl`** · 외부 LiteLLM(4000)·vLLM(8080) 실행 설정 |
| **WS 메시지 필드**(`protocol.py`) | 재사용 확장 `../dev_agent_client/shared/protocol.py` + 확장 src. **1글자만 달라도 조용히 무시/오동작** |
| **워크스페이스 도구 추가/삭제** | `tools/registry.py`가 SSOT — 항목 추가만으로 `config.DELEGATED_TOOLS`·`DISABLED_BUILTINS`·`CLIENT_TOOL_NAME`·`delegated.py`·`orchestrator` allowed_tools가 파생된다. **손으로 맞출 곳은 `prompts.py` 도구 지침뿐.** `CLIENT_TOOL_NAME`은 클라 `tool-executor`가 기대하는 이름과 일치해야 함(불일치 시 도구 실패, §11) |
| **웹 도구**(`web_search`·`web_fetch`) | `registry.py`(`shadows_builtin="WebSearch"/"WebFetch"`) + `prompts.py`(근거 우선순위) + **클라 `tool-executor.ts`**(`case 'WebSearch'/'WebFetch'`). **모든 웹 egress는 폐쇄망 서버가 아니라 클라 PC에서** — 프록시·인터스티셜 감지·SSRF 거부는 **클라 책임**. 클라 변경이므로 version 상향 필수. 설계: `docs/design/web-search.html` |
| **서브에이전트**(`DEEPASSIST_ALLOW_SUBAGENTS`·`_SUBAGENT_*_TOOLS`) | `.env(.sample)` → `config.py` → `orchestrator`(`_SUBAGENT_TOOL_NAMES` **+ `_SUBAGENT_HARVEST_TOOLS`를 한 세트로**) + `prompts.py`(회수 지시). ⚠ **스폰만 승인하면 모델이 결과를 못 읽어 "결과가 모이는 대로 정리하겠다"로 끝난다.** 경위: `docs/rev_history/2026-07-29_…html` §12 |
| **모델 이름 체인** | `.env DEEPASSIST_MODEL` == **외부 LiteLLM** `model_name` == SDK가 요청하는 모델명. LiteLLM의 vLLM 라우팅 모델 == 실제 vLLM 서빙 id(`VLLM_BASE_URL/v1/models`) |
| **외부 LiteLLM 접속**(`ANTHROPIC_BASE_URL`·`ANTHROPIC_AUTH_TOKEN`) | `.env` → 주입 지점 **3곳**: `config.py`(env 기본값) · `main.py`(`os.environ.setdefault`) · `orchestrator._build_options`(`options.env`) |
| **`CLAUDE_CONFIG_DIR`**(SDK 설정/기록 디렉토리) | **env 노브 없음 — `.env`·`main.py`·`options.env` 어디에도 넣지 말 것.** 주면 CLI 설정 파일이 `<home>/.claude.json` → `<home>/.claude/.claude.json`로 **옮겨가 기존 설정과 단절**된다(트랜스크립트 위치는 불변). `config._pin_claude_config_dir()`가 import 시점에 상속값을 제거하고, 같은 절대경로를 `config.CLAUDE_CONFIG_DIR`로 계산해 회수에 쓴다 → `memory/trouble_shootings/core-infra.md` |
| **LLM 프로바이더 기본값**(`DEEPASSIST_DEFAULT_PROVIDER`·`OPENAI_*`) | `.env(.sample)` → `config.py`(값+`llm_providers()`) → `ws/handler.py`(session_init `providers`) → 클라 `extension.ts`·`settings-view.ts`·`webview/settings/main.js`. 실행 폴백은 `orchestrator._resolve_model`, KEY 폴백은 `llm.py`. **비밀(KEY)은 webview로 내보내지 않는다** |
| **서버 코드 일반** | 위 **"서버 코드 불변식"**(멀티 OS · 이벤트 루프 · 모듈 전역 상태 · 회수 범위) 전체 |

원칙: 값·계약은 **SSOT 한 곳**(코드 또는 `.env`)에 두고 나머지는 그곳을 참조. 부득이 복제한 값은 이
표에 등재해 드리프트를 막는다.

## RAG · MCP

- **문서 RAG(서버직접)**: 리포 루트 **`rag/`**(재사용·자기완결)를 `tools/knowledge.py`가 연결,
  `mcp__knowledge__rag_search` 하나로 노출. 위임 없이 서버의 `KNOWLEDGE_BASE_DIR`(기본
  `~/.deepassist/knowledge`)를 검색한다. **마크다운 문서 전용 — 코드 RAG는 폐기됐다**(소스코드는 위임
  도구 glob/grep/read로 클라 워크스페이스에서 직접 확인). 상세: [`rag/CLAUDE.md`](rag/CLAUDE.md) ·
  [`deepassist/tools/CLAUDE.md`](deepassist/tools/CLAUDE.md).
- **외부 MCP**: `.env`의 **`DEEPASSIST_MCP_SERVERS`**(JSON)를 `orchestrator`가 SDK `mcp_servers`에 병합.
  stdio(`{"n":{"command","args"}}`)·http(`{"n":{"type":"http","url"}}`). 등록 서버의 도구는
  `allowed_tools`에 **`mcp__<서버명>__*` glob으로 자동 사전승인**된다(프리픽스만은 무시되므로 `__*` 필수).

## 미완/후속 (§11)

토큰 단위 스트리밍(`include_partial_messages`)·승인 게이트(`canUseTool`→`approval_request`)는 골격만
존재. 새 기능 추가 전 설계 문서의 해당 절을 먼저 확인할 것.

**멀티턴 `resume`는 배선 완료**다(`_build_options`가 `session.sdk_session_id`로 주입, `_synthesize`도
같은 경로). ⚠ **터미널 이후 관측된 세션 id로 resume 대상을 갱신하지 말 것** — 서브에이전트 세션이라
다음 턴의 맥락이 끊긴다(`Session.note_sdk_session()` 잠금). 트랜스크립트 **회수** 대상(`sdk_session_ids`)은
반대로 본 id를 전부 모은다 — 목적이 다른 두 집합을 합치지 말 것.
