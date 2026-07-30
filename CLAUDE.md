# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 무엇인가

VSCode UI 기반 AI 코딩 에이전트/오케스트레이터. 자체 에이전트 루프를 구현하지 않고
**Claude Agent SDK를 core agent로 감싼다**. **DeepAssist**(서버측 오케스트레이션 계층)가
SDK의 `query()` 옵션을 조립하고, 워크스페이스 도구를 WebSocket으로 VSCode 확장에 위임한다.

권위 있는 설계 문서: **`docs/design/architecture.md`**. 코드 주석의 `§N`은 이 문서의 절을
가리킨다(예: `⚠ 검증(§11)`).

**프로젝트 구조 설명 가이드: [`memory/onboarding.html`](memory/onboarding.html)** — 전체 구조·개발
환경·query 라이프사이클 다이어그램. **살아있는 문서**이므로 의미있는 구조/흐름/계약 변경 시 그 문서
"§11 유지보수 규칙"에 따라 해당 섹션과 변경 이력을 함께 갱신할 것.

**기능 도메인 경계·세션 분할 가이드: [`docs/module-map.md`](docs/module-map.md).** 저장소는 6개 논리
도메인(ws-transport / orchestration / tools / rag / vscode-client / core-infra)으로 나뉘며, 각 도메인
폴더에 스코프 `CLAUDE.md`가 있다. **특정 도메인만 검토·수정하는 세션**은 그 폴더를 작업 디렉토리로
지정하면 해당 `CLAUDE.md`만 얹힌다. **동시 병렬 세션**은 도메인별 `git worktree`로 분리하고 각자
`main`으로 머지한다. 도메인을 관통하는 계약(`protocol`·`config` SSOT·`CLIENT_TOOL_NAME`·`rag.search`
API)은 module-map의 "계약 카탈로그"와 아래 "변경 시 확산" 표를 따른다.

**도메인별 트러블슈팅 로그: [`memory/trouble_shootings/`](memory/trouble_shootings/)** — 같은 6개 도메인
기준으로 문제·원인·해결·**교훈**을 누적한다. 한 도메인을 작업하기 전, 해당 도메인 파일을 먼저 훑어
같은 함정을 반복하지 말 것(새 이슈는 발생한 코드의 도메인 파일에 [양식](memory/trouble_shootings/README.md)대로 추가).

## 배포 토폴로지 · 실행 환경

**서버와 클라이언트는 물리적으로 다른 머신에서 동작한다. 로컬 단일 머신이 아니다.**

- **서버**: 고정된 **Ubuntu 22.04 워크스테이션 (Python 3.10+)** 1대. **DeepAssist(8000)만 이 리포가
  기동**하고, **LiteLLM(4000)·vLLM(8080)은 이 리포 밖에서 별도로 실행**한다(같은 서버든 다른 곳이든 무방).
  DeepAssist는 `.env`의 `ANTHROPIC_BASE_URL`로 외부 LiteLLM에 접속한다. `start.sh`·health의
  `localhost`/`127.0.0.1`은 모두 **이 서버 호스트** 기준이다 — 클라이언트 머신의 localhost가 아니다.
- **클라이언트**: **Windows 또는 Linux**의 VSCode (vsix 빌드는 Node.js 20 LTS+ 필요). 확장이
  파일/셸 도구를 **자기 OS에서 native 실행**한다. 서버는 클라이언트 워크스페이스를 직접 만지지
  않으며, 파일/셸은 위임 도구로 클라가 native 실행하고 서버는 경로를 **라벨로만 보유**한다.
  **여러 사용자의 클라이언트가 이 서버 1대에 동시 접속한다** — 아래 다중 클라이언트 불변식 참조.
- **연결**: 확장 ↔ 서버는 네트워크 WebSocket. 설정 `gtas.serverUrl = ws://<서버-IP>:8000`
  (localhost 아님). 서버는 `DEEPASSIST_HOST=0.0.0.0`으로 외부 접속을 받고, 방화벽/보안그룹에서
  8000 포트가 클라이언트에 열려 있어야 한다.

**멀티 OS 불변식 (서버 코드 수정 시 필수 고려) — 서버는 클라이언트 OS를 가정하지 말 것:**
- 경로 구분자·절대경로 형식이 Windows(`C:\...`)와 Linux(`/home/...`)에서 다르다. 서버는 경로를
  파싱·정규화하지 말고 **불투명 라벨**로 전달한다(위임 도구 args를 그대로 클라에 위임).
- 셸이 다르다(Linux `bash` vs Windows `git-bash`/`powershell`/`cmd`). 셸 감지·위험명령 차단은
  **클라이언트 tool-executor**가 담당한다. 서버는 POSIX 셸을 가정한 명령을 합성하지 않는다.
- 줄바꿈(CRLF/LF)·파일 인코딩 차이에 민감한 도구 결과 처리에 주의.

**다중 클라이언트 불변식 (서버 코드 수정 시 필수 고려) — 서버는 단일 프로세스·단일 이벤트 루프에
여러 사용자의 세션을 함께 태운다. "내 세션 하나"만 생각하고 짜면 남의 세션을 망가뜨린다:**
- **이벤트 루프를 막지 마라.** 한 클라의 동기 CPU/IO 작업이 도는 동안 **모든 클라**의 WS 수신
  루프·위임 왕복·heartbeat·중지 요청이 함께 멈춘다. 동기 라이브러리 호출(RAG 등 서버직접 도구)은
  반드시 `asyncio.to_thread`로 offload하고, **무거운 지연 import도 스레드 안에** 둔다.
  (실측 사례: 2초 rag 검색 = 루프 지연 2.05s → offload 후 63ms. `deepassist/tools/CLAUDE.md`)
- **상태는 연결 단위에만 둔다.** 모든 가변 상태는 `Session`/`AsyncBridge`가 소유한다.
  `deepassist/`에 **모듈 수준 가변 상태를 만들지 말 것** — 만드는 순간 세션 간에 새어 나간다.
  재사용 코드(`rag/`)의 락 없는 전역 캐시처럼 피할 수 없는 것은 **호출측에서 직렬화**한다.
- **동기화 객체는 `threading` 계열로.** SDK가 in-process MCP handler를 WSHandler와 **다른 이벤트
  루프/스레드**에서 호출할 수 있어(`ws/bridge.py`), 루프에 묶인 `asyncio.Lock/Semaphore`는 깨진다.
- **공유 자원을 세션 소유로 착각하지 마라.** SDK 작업 디렉토리(`AGENT_CWD`)·`~/.claude`·rag 캐시는
  전 세션 공용이다. 회수할 때는 **자기 것만** 확실한 키(세션 id 등)로 골라 지운다.
  한 세션의 중지·끊김이 다른 세션에 어떤 영향도 주면 안 된다(`deepassist/ws/CLAUDE.md`).
- **검증은 실측으로.** 다중 클라 문제는 단일 클라 테스트를 100% 통과한다. 이벤트 루프 tick 지연을
  재고, 클라를 여러 대 동시에 붙여 상태 교차·오배정을 확인한다. ⚠ 관측 태스크를 작업 직후
  취소하면 지연이 기록되기 전에 죽어 **가짜 통과**가 된다(실제로 한 번 놓칠 뻔했다).

## 명령어

```bash
cp .env.sample .env                 # 최초 1회 — ANTHROPIC_BASE_URL(외부 LiteLLM) 등 조정
pip install -r requirements.txt
./start.sh                          # DeepAssist(8000)만 기동/정리 (vLLM·LiteLLM은 외부에서 별도 실행)
python -m deepassist.main           # DeepAssist(8000)만 단독 기동
curl http://localhost:8000/api/health
python -m py_compile deepassist/*.py deepassist/ws/*.py deepassist/tools/*.py   # 문법 검사
bash -n start.sh                    # 스크립트 문법 검사
./build_client.sh                   # VSCode 확장(deepassist-vscode/) → .vsix (Node 20+)
```

**클라이언트 확장(`deepassist-vscode/`)은 형제 리포 `../dev_agent_client/g-tas-vscode`를
그대로 가져온 재사용 코드**다. 명령/뷰/설정 ID는 `gtas.*`로 남아 있고(표시 이름만 DeepAssist로
경량 리브랜딩), 서버와의 계약은 `protocol.py` 필드명·`CLIENT_TOOL_NAME`으로 맞춘다. 확장 내부
로직을 수정하기 전, 서버 protocol과의 호환을 먼저 확인할 것. `build_client.sh`는 `EXT_DIR`로
대상 지정(없으면 형제 리포로 폴백), **`package.json`에 기록된 버전 그대로 빌드**한다(자동 증가·
`NO_BUMP` 없음). 설치 후 webview 캐시 때문에 **Reload Window**가 필요할 수 있다.

> **규칙: 클라이언트 빌드가 필요한 변경(확장 src/webview 수정, 또는 서버 계약 변경으로 재빌드가
> 필요한 경우)은 `deepassist-vscode/package.json`의 version(revision)을 직접 올린다.**
> `build_client.sh`는 자동으로 올려주지 않으므로, 확장을 바꿨으면 커밋 전에 수동으로 version을
> 상향해 재설치가 업데이트로 인식되게 한다.

- **테스트 스위트는 아직 없다.** 위 두 문법 검사가 현재 유일한 정적 확인 수단.
- 포트: DeepAssist **8000**(이 리포가 기동) / LiteLLM **4000** · vLLM **8080**(이 리포 밖에서 별도 실행).

## Git 정책

> ⚠️ **커밋·푸시는 언제나 `main`에만 한다. 사용자가 명시적으로 요청하지 않는 한 브랜치·PR을 만들지 말 것.**

- **기본: `main`에 직접 커밋·푸시.** 사용자가 "커밋해줘"/"푸시해줘"라고 할 때 **별도 브랜치 언급이
  없으면 새 브랜치를 만들지 말고 `main`에 바로 커밋하고 `origin/main`으로 푸시**한다. (기본 브랜치
  보호용 "브랜치 먼저 생성" 관습은 이 저장소에서 적용하지 않음 — 단일 사용자 로컬 운용)
- 브랜치/PR이 필요하면 **사용자가 명시적으로 요청할 때만** 생성한다.
- 커밋 메시지 컨벤션: 제목 `[FIX]/[DIAG]/docs` 등 + 본문 `증상/원인/수정/검증`, 마지막 줄
  `Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>`.
- 커밋 제외(.gitignore): `.env`(개인 설정)·`__pycache__`·`*.pyc`·`deepassist-vscode/node_modules`·
  `dist`·`*.vsix`. 템플릿 `.env.sample`은 추적한다.

## 아키텍처 (여러 파일을 읽어야 이해되는 큰 그림)

**핵심 결정 — SDK는 서버, 워크스페이스 도구는 클라 위임.**
Claude Agent SDK는 통제된 서버에서 돌고, 그 **내장 도구(Bash/Read/Write/Edit/Glob/Grep)는
서버 파일시스템에서 실행**된다. 서버엔 사용자 파일이 없으므로, 이 내장 도구를
`disallowed_tools`로 **끄고**(`config.DISABLED_BUILTINS`), 같은 책임의 **위임형 SDK MCP
도구**(`tools/delegated.py`)로 대체한다. 각 handler는 세션 bridge로 `tool_request`를
클라에 보내고 `tool_result`를 기다린다 — 실제 실행은 VSCode 확장이 사용자 워크스페이스에서
한다. (훅으로는 위임 불가: 내장 도구가 서버에서 먼저 실행되기 때문. §5.2)

**첨부 파일/폴더도 클라이언트 소유다.** 사용자가 붙인 `attached_paths`·`attached_snippets`(및
활성 파일)의 실제 내용은 **클라 워크스페이스에만** 있고 서버엔 없다 — 서버는 그 경로를 불투명
라벨로만 보유한다(`orchestrator._augment_prompt`는 경로를 제시만 할 뿐 열지 않는다). 따라서
에이전트는 첨부 경로를 서버 로컬로 열려 하지 말고 **반드시 위임 도구(`mcp__deepassist__read/
glob/grep/write/edit`)로만 읽고 편집**해야 한다. "서버가 Linux라 Windows 경로를 못 읽는다" 같은
거부는 틀렸다(§9.1 프롬프트가 이를 각인). 즉 **파일 편집의 유일한 경로는 위임 도구다.**

**요청 경로.** `main.py`(/ws) → `ws/handler.py`가 메시지 라우팅 → `user_message`면
`orchestrator.run()`을 태스크로 시작 → `orchestrator._build_options()`가
`ClaudeAgentOptions`(위임 MCP + knowledge MCP + skills + system_prompt + permission)를 조립 →
`async for msg in query(...)` 루프가 SDK 메시지를 `_translate()`로 UI 프로토콜로 변환.

**async 브리지가 핵심.** `ws/bridge.py`는 `asyncio.Future` 기반(전신 `dev_agent_client`의 동기
`threading.Event` 브리지와 다름). 위임 도구 handler와 `query()` 루프가 **같은 이벤트
루프에서 동시에** 돌기 때문에 가능하다: handler가 `await bridge.request(...)`로 Future를
대기하고, 수신 루프가 `tool_result` 도착 시 `bridge.resolve()`로 완료시킨다.
`tool_progress`는 `bridge.heartbeat()`로 deadline을 연장한다.

**LLM 연결.** Agent SDK는 `.env`의 `ANTHROPIC_BASE_URL`(외부 LiteLLM, 기본 4000)로 붙어 Anthropic
포맷 `/v1/messages`를 호출한다. **외부 LiteLLM**이 vLLM/OpenAI로 변환한다(LiteLLM 설정·실행은 이
리포 밖에서 관리). base URL과 토큰은 `orchestrator._build_options()`의 `env=`와 `main.py`의
`os.environ.setdefault`로 이중 주입(SDK가 native 서브프로세스를 spawn하므로).

## ⚠ 최우선 원칙: 회피·은폐 금지, 근본 원인을 제거한다

**문제가 발생하면 회피하거나 덮어버리지 말고, 반드시 근본 원인을 찾아 제거하는 방향으로 진행한다.**
이 원칙은 아래 모든 규칙에 우선한다. 증상을 사라지게 만드는 것과 원인을 없애는 것은 다르다 —
전자는 문제를 **더 찾기 어려운 곳으로 옮길 뿐**이고, 이 저장소에서 실제로 반복해서 발생한 사고다.

**금지 — 이런 것들이 "덮어버리기"다:**
- **기능을 꺼서 증상을 없애기.** (실제 사례: 서브에이전트가 결과를 회수하지 못하자
  `DEEPASSIST_ALLOW_SUBAGENTS=0`으로 꺼버린 것 → 회피였고 철회했다. 진짜 원인은
  "스폰만 승인하고 회수 도구를 승인하지 않은 것"이었다.)
- **오류·경고를 삼켜서 조용하게 만들기.** 로그를 낮추거나 `except: pass`로 가리는 것.
  예외적으로 **정상 동작의 부산물임이 입증된 것만** 분류해 낮추고(`bridge.is_disconnect()`·
  `_SDK_TEARDOWN_HINTS`), **미분류 예외는 반드시 트레이스백을 유지**한다. 과잉 억제는 진짜 버그를 가린다.
- **하류에 방어 코드를 덧대 상류 결함을 상쇄하기.** 잘못된 값이 오는 것을 고치지 않고 받는 쪽에서
  보정하면, 계약이 흐려지고 다음 사람은 어느 쪽이 옳은지 알 수 없게 된다.
- **재시도·타임아웃·지연을 늘려 경합을 가리기.** 타이밍을 바꿔 재현율만 낮추는 것은 수정이 아니다.
- **"원인 불명이지만 이렇게 하니 되더라"로 마무리하기.** 왜 되는지 설명할 수 없으면 안 고친 것이다.

**해야 할 것:**
1. **재현부터.** 추측으로 고치지 말고 실패를 손에 쥔다. 비결정적 증상("가끔", "몇 번 누르면 됨")은
   **경합의 지문**이다 — 시행을 반복해 **불량률을 수치로** 재라(예: 클릭 1회 5/5 불량 vs 0회 8/8 정상 →
   원인 위치가 즉시 좁혀졌다).
2. **원인을 한 문장으로 쓸 수 있을 때** 고친다. 못 쓰면 아직 모르는 것이다.
3. **음성 대조(negative control)** — 수정 전 코드에 같은 테스트를 돌려 **불량이 나오는지** 확인한다.
   판별력이 입증되지 않은 테스트의 "통과"는 아무 의미가 없다(가짜 통과 전례 있음).
4. **원인·경위·교훈을 남긴다** — `memory/trouble_shootings/<도메인>.md` + 필요 시 `docs/rev_history/`.
5. **부득이 우회해야 하면 우회임을 명시한다.** 근본 수정이 이번 범위 밖이면, 임시 조치임을 코드
   주석과 트러블슈팅 로그에 적고 **남은 근본 원인을 함께 기록**한다. 조용히 우회하지 말 것.

> 같은 문제가 **반복 재발**하면, 다음에 고칠 것은 또 하나의 추측된 원인이 아니라
> **원인을 판별할 수단**(로그·계측·재현 하네스)이다.

## 이 저장소에서 지켜야 할 것들

- **Claude Agent SDK가 core agent다 — 중복 제어 금지, 클라이언트 흐름 제어에 집중.** 에이전트
  루프·도구 실행 결정·서브에이전트 스폰·계획/재시도 등 **SDK가 이미 하는 일을 DeepAssist에서
  재구현하거나 스트림을 가로채 강제하지 말 것.** 특별한 요청이 없는 한 DeepAssist의 역할은 딱 둘이다:
  **(1)** `query()` 옵션 조립(허용 도구·프롬프트·MCP·permission), **(2)** 클라이언트로의 **흐름 제어**
  — 위임 도구 왕복(`bridge`), turn 종료 관측, 서브에이전트 라이프사이클 관측/미완 drain, UI 프로토콜
  번역(`_translate`). SDK 동작을 바꿔야 하면 **옵션(허용 도구·시스템 프롬프트)으로만 유도**하고
  내부 제어를 흉내내지 말 것. (예: 서브에이전트는 정의·통제하지 않는다 — `agents=` 미지정으로
  스폰 결정은 SDK/모델에 맡기고, DeepAssist는 종료까지 흐름만 제어한다.)
- **`deepassist/config.py`가 모든 환경변수의 SSOT.** 값·기본값을 다른 곳에 복제하지 말 것.
- **`deepassist/protocol.py`의 메시지 필드명은 재사용하는 VSCode 확장(`../dev_agent_client`의
  `shared/protocol.py`)과 반드시 일치**해야 한다. 확장은 이 프로젝트에서 재구현하지 않고 그대로
  쓴다. 마찬가지로 위임 `tool_name`(`config.CLIENT_TOOL_NAME`)은 확장 `tool-executor`가
  기대하는 이름과 맞아야 한다(§11 검증 항목).
- **SDK 연동은 런타임 미검증.** 옵션 kwarg명, SDK 메시지 클래스/필드, `@tool` 스키마 형태 등은
  코드에 `⚠ 검증(§11)`로 표시. SDK 메시지는 클래스명 변경에 견디도록 `_translate()`에서
  `type(msg).__name__` + `getattr`로 방어적으로 처리한다 — 이 패턴을 유지할 것.
- **SDK 의존 모듈은 지연 import.** `orchestrator._build_options()`가 `tools/*`를 함수 내부에서
  import한다. SDK 미설치 시에도 서버가 부팅되고 `user_message`에서만 `sdk_missing`을 반환하기
  위함 — 최상단으로 끌어올리지 말 것.
- **언어 컨벤션**: docstring·주석·UI 메시지·프롬프트는 **한국어**, 코드 식별자는 **영어**
  (PEP 8). 형제 저장소 `../dev_agent_client`의 관습을 따른다 — RAG·MCP·UI 재사용 시 참고.

## 변경 시 확산(ripple) 확인 — 필수 절차

**어느 한 곳을 바꾸면, 그 값/계약이 참조되는 다른 모든 곳을 확산 전개하여 함께 확인·수정한다.**
한쪽만 고치면 다른 파일·다른 OS·클라이언트에서 조용히 깨진다. 변경 전 아래 표에서 해당 항목의
"함께 확인할 곳"을 모두 점검하고, 변경 후 `python -m py_compile ...`·`bash -n ...`로 재확인한다.

| 바꾸는 것 | 함께 확인/수정할 곳 |
|---|---|
| **포트**(8000·4000·8080) | `.env(.sample)` · `start.sh`(8000) · `deepassist/config.py` · `README.md`·`CLAUDE` · **클라이언트 `gtas.serverUrl`(8000)** · 외부 LiteLLM(4000)·vLLM(8080) 실행 설정 |
| **WS 메시지 필드**(`protocol.py`) | 재사용 확장 `../dev_agent_client/shared/protocol.py` + 확장 src. 필드명이 1글자만 달라도 확장이 조용히 무시/오동작 |
| **위임 도구명**(`config.CLIENT_TOOL_NAME`) | 클라이언트 `tool-executor`가 기대하는 tool_name. 불일치 시 도구 실행 실패(§11) |
| **워크스페이스 도구 추가/삭제** | `config.DELEGATED_TOOLS` + `config.DISABLED_BUILTINS` + `tools/delegated.py`(build_delegated_server) + `orchestrator` allowed_tools + `prompts.py`(도구 지침). **5곳이 한 세트**. (단, `tools/registry.py`가 SSOT이므로 실제로는 registry 항목 추가만으로 config·delegated·orchestrator가 자동 파생됨 — 손으로 맞출 곳은 `prompts.py` 문구뿐) |
| **웹 도구**(`web_search`·`web_fetch`) | `tools/registry.py`(DelegatedTool 2줄, `shadows_builtin="WebSearch"/"WebFetch"` → 빌트인 OFF·`CLIENT_TOOL_NAME` 자동 파생) + `prompts.py`(사용법·근거 우선순위) + **클라 `tool-executor.ts`**(`case 'WebSearch'`/`'WebFetch'` + `webSearch`/`webFetch`). **모든 웹 egress는 서버(폐쇄망)가 아니라 클라 PC에서** 실행 — 프록시(VSCode `http.proxy`→`undici.ProxyAgent`)·보안 인터스티셜 감지·SSRF(사설/루프백 거부)는 **클라 책임**. 클라 변경이므로 `package.json` version 상향 필수. 설계: `docs/design/web-search.html` |
| **서브에이전트**(`DEEPASSIST_ALLOW_SUBAGENTS`·`_SUBAGENT_*_TOOLS`) | `.env(.sample)` → `config.py` → `orchestrator`(`_SUBAGENT_TOOL_NAMES` **+ `_SUBAGENT_HARVEST_TOOLS`를 한 세트로** allowed/disallowed) + `prompts.py`(회수 지시). ⚠ **스폰만 승인하면 모델이 결과를 못 읽어 “결과가 모이는 대로 정리하겠다”로 끝난다** — `[H-2]`와 같은 부류의 실수. 경위: `docs/rev_history/2026-07-29_…html` §12 |
| **모델 라우팅** | `.env DEEPASSIST_MODEL` == **외부 LiteLLM**의 `model_name`. Agent SDK가 요청하는 모델명과 반드시 일치 |
| **vLLM 모델** | 외부 LiteLLM의 vLLM 라우팅 모델 == 실제 vLLM 서빙 id(`VLLM_BASE_URL/v1/models`) |
| **외부 LiteLLM 접속**(`ANTHROPIC_BASE_URL`·`ANTHROPIC_AUTH_TOKEN`) | `.env`(URL/토큰 기록) → 주입 지점 **3곳**: `config.py`(env 기본값) · `main.py`(os.environ.setdefault) · `orchestrator._build_options`(options.env) |
| **LLM 프로바이더 기본값**(`DEEPASSIST_DEFAULT_PROVIDER`·`OPENAI_MODEL`·`OPENAI_BASE_URL`·`OPENAI_API_KEY`) | `.env(.sample)` → `config.py`(값+`llm_providers()`) → `ws/handler.py`(session_init `providers`·`default_provider`) → 클라 `extension.ts`(전달)·`settings-view.ts`(seed/hydrate)·`webview/settings/main.js`(프리필). OpenAI 모델 실행 폴백은 `orchestrator._resolve_model`, KEY 폴백은 `llm.py`. **비밀(KEY)은 webview로 내보내지 않고 서버측만 폴백** |
| **서버 코드 일반** | 위 **"멀티 OS 불변식"**(클라 OS를 가정하는 경로/셸 처리 금지) + **"다중 클라이언트 불변식"**(이벤트 루프 블로킹·모듈 전역 가변 상태·공유 자원 회수 범위). 도메인별 상세: `deepassist/ws/CLAUDE.md`(세션 격리·리소스 회수) · `deepassist/tools/CLAUDE.md`(서버직접 도구 offload) |

원칙: 값·계약은 **SSOT 한 곳**(코드 또는 `.env`)에 두고 나머지는 그곳을 참조. 부득이 복제한 값은
이 표에 등재해 드리프트를 막는다.

## RAG · MCP

- **문서 RAG(서버직접)**: 리포 루트 **`rag/`**(dev_agent_client 재사용, 자기완결)를 `tools/knowledge.py`가
  연결. `mcp__knowledge__rag_search` 하나로 노출. 벡터 DB는
  서버의 `KNOWLEDGE_BASE_DIR`(기본 `~/.deepassist/knowledge`)를 그대로 검색(위임 없이 서버 실행).
  rag 의존성(langchain·faiss·sentence-transformers…) 미설치 시 graceful 메시지 반환.
  `rag/`는 `from rag.X` 절대 import라 **리포 루트에서 실행**(`python -m deepassist.main`)해야 해석됨.
  **마크다운 문서 전용이다 — 코드 RAG(심볼·아웃라인·콜그래프·AST 인덱싱)는 폐기되었다.** 소스코드는
  지식 DB가 아니라 위임 도구(glob/grep/read)로 클라 워크스페이스에서 직접 확인한다. 디스크에 남은
  과거 코드 DB(`symbol_index.pkl`/`project_meta.pkl` 보유)는 `rag.search`가 목록·로드에서 제외한다.
- **외부 MCP**: `.env`의 **`DEEPASSIST_MCP_SERVERS`**(JSON)를 `orchestrator`가 Agent SDK `mcp_servers`에
  병합. stdio(`{"n":{"command","args"}}`)·http(`{"n":{"type":"http","url"}}`) 등록 가능. 등록한 서버의
  도구는 `allowed_tools`에 **`mcp__<서버명>__*` glob으로 자동 사전승인**된다(도구 목록 introspection
  불필요; 프리픽스만은 무시되므로 `__*` 필수). [H-2]

## 미완/후속 (§11)

토큰 단위 스트리밍(`include_partial_messages`)·승인 게이트(`canUseTool`→`approval_request`)·멀티턴
`resume`는 골격만 존재. 새 기능 추가 전 설계 문서의 해당 절을 먼저 확인할 것.
