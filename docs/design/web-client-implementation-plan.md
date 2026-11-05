# ADR-0011 구현 계획 — 브라우저 UI + 로컬 데몬, VSIX와 한 몸

> 결정의 근거는 [`docs/adr/0011-web-client-daemon-split.html`](../adr/0011-web-client-daemon-split.html)에 있다.
> 이 문서는 **그 결정을 코드로 옮기는 순서**다 — 무엇을, 어느 파일의 어느 심볼에서, 어떤 검증으로.
> 작성 2026-09-14. 단계가 끝날 때마다 "완료 기준" 표를 갱신하고, 끝난 단계는 `rev_history`로 넘긴다.
>
> **2026-11-05 기준 상태**: P0~P5 모두 미착수(`client/` 작업공간·`DEEPASSIST_TLS_CERT`·`channel_hello`·`PairingRegistry` 없음).
> 단 작성 뒤 2026-09-28에 **사번 게이트**가 먼저 들어갔다 — `ws/handler.py` `identity_rejection`이 사번(`emp_no`) 없는 접속을
> accept 뒤 `error(identity_required)` → `close(4401)`로 거절하고(노브 `DEEPASSIST_REQUIRE_IDENTITY`, 기본 1),
> 클라 `ws-client.ts`는 4401(`IDENTITY_REQUIRED_CLOSE_CODE`)을 받으면 자동 재연결하지 않는다. 고정 `tests/test_identity_gate.py`.
> 기준은 사번 유무 하나이고 `status`는 보지 않는다 — 아래 §3.3의 `status != ok` 판정·`DEEPASSIST_IDENTITY_GATE` 노브는 이 위에 얹을 제안이다.

## 0. 한눈에

| 단계 | 목표 | 산출물 | 기존 VSIX 영향 | 추정 |
|---|---|---|---|---|
| **P0** 기반·검증 | TLS · 게이트 입력(캐시 보고·빌드 가드) · 음성 대조 기준선 | `wss://` 기동, `identity.ts` 캐시 보고, `GTAS_DIRECTORY_URL` 가드 | 재빌드·재배포 1회(스킴 변경) | 1주 |
| **P1** 서버 | 채널 분리 · 신원 게이트 · 페어링 레지스트리 | `Session` 채널 2개, `channel_hello`, `PairingRegistry`, 4401 | **무영향**(hello 없으면 legacy=both) | 2–3주 |
| **P2** 클라 core | `client/core` 추출 · 워크폴더 경계 · VSIX가 core 사용 | npm workspaces, `resolvePath` 경계, `_writeFileSynced` 훅 분리 | version 상향 · 경계 정책 체감 | 1–2주 |
| **P3** 데몬 | core + 껍데기 · 페어링 코드 · `fs.watch` · 자체 업데이트 | `client/daemon`, 서비스 설치 스크립트 | 없음 | 2주 |
| **P4** 웹 UI | transport shim · 페어링 화면 · 폴더 열기 · Monaco 편집기/탐색기/diff | `client/web-ui`, 서버 `/` 정적 서빙 | 없음(UI 코드 공유로 VSIX도 같은 번들) | 3–4주 |
| **P5** 배포·전환 | 데몬 배포 채널 · 게이트 on · 문서 갱신 · ADR 채택 | `build_client.sh`, `/api/client/daemon/*`, CLAUDE.md 확산 표 | 게이트 on 공지 | 1주 |

추정은 1인 기준이고 **실측 하네스(§7) 시간을 포함**한다. P2는 P1과 병행 가능, P4의 Monaco 부분은 P3와 병행 가능.
순서를 바꾸면 안 되는 것: **P1이 P3·P4보다 먼저**(서버가 채널을 모르면 데몬·웹이 붙을 곳이 없다), **P0의 TLS가 P4보다 먼저**(브라우저 secure context).

## 1. 설계 결정 중 구현에 직접 영향을 주는 것 (요약)

- 위임 왕복은 `Session.bridge.request()`(도구 채널), UI 통지는 `Session.send()`(UI 채널). **오케스트레이터는 이미 이 둘을 구분해 쓰고 있다** — `orchestrator.py`의 `session.send(...)` 10곳, `delegated.py`의 `session.bridge.request` 2곳. 채널 분리는 `Session`에 bridge를 하나 더 두고 `send()`의 대상을 바꾸는 것으로 끝난다. **오케스트레이터·delegated는 무수정.**
- VSIX는 소켓 하나가 두 채널을 겸한다 → `Session.ui is Session.bridge`(같은 객체). 구버전 VSIX는 `channel_hello`를 보내지 않으므로 **hello 부재 = legacy(both)** 로 처리한다. 이것이 "P1이 VSIX에 무영향"의 근거다.
- 신원 게이트의 입력은 **이미 서버에 도착하는** `x-gtas-identity-status`(`read_client_identity`)다. 서버 변경은 판정 한 줄 + `close(4401)`. 클라는 캐시-폴백 시 `status: ok` + `detail: from-cache`를 보고하도록 `identity.ts`만 고친다.
- 워크폴더 경계는 `client/core`의 `resolvePath` 한 곳. 서버는 경로를 판정하지 않는다(멀티 OS 불변식).
- 끊김은 ADR-0007 유지: 어느 채널이 끊겨도 그 턴은 취소.

## 2. P0 — 기반·검증 (착수 전)

**목표**: 뒤 단계가 전제하는 것을 먼저 세우고, "고치기 전 상태"를 기록한다.

| # | 작업 | 위치(심볼) | 검증 |
|---|---|---|---|
| 0.1 | `wss://` 기동 — uvicorn `ssl_certfile`/`ssl_keyfile`을 `config.py` 노브(`DEEPASSIST_TLS_CERT`/`_KEY`)로. 비면 종전 `ws://` | `main.py main()`, `config.py`, `.env.sample`, `start.sh` | Windows·Linux 브라우저와 Node `ws`(사내 CA) 양쪽에서 핸드셰이크 통과. `rejectUnauthorized:false` 금지 |
| 0.2 | 클라 `ws` 접속에 CA 번들 주입 — `http-dispatcher.ts`의 CA 조립을 재사용(복제 금지) | `ws-client.ts connect()`, `util/http-dispatcher.ts` | 자체 서명 CA로 wss 접속 성공/실패 케이스 |
| 0.3 | `GTAS_SERVER_URL` 스킴 `wss://`로 · `gtas.serverUrl` 기본값 | `.env.sample`, `build_client.sh`, `extension.ts` | `tests/test_client_url_guard.py` 통과 |
| 0.4 | `identity.ts` 캐시-폴백 보고: 조회 실패 + 캐시 유효 → `status: ok`, `detail: from-cache` | `util/identity.ts resolveIdentity()` | `tests/test_client_identity.py` 확장(소스 대조) |
| 0.5 | 빌드 가드: `GTAS_DIRECTORY_URL` 비면 게시 거부(`--allow-no-directory-url`로만 강행) | `build_client.sh` `URLGUARD` 옆에 `DIRGUARD-BEGIN~END` | `tests/test_client_url_guard.py`와 같은 방식으로 마커를 잘라 실행 |
| 0.6 | **음성 대조 기준선 기록**: 현 서버에서 `status≠ok`·헤더 없음 접속이 **허용**됨을 로그로 남긴다 | 서버 로그 `connection open` 옆 신원 줄 | `memory/trouble_shootings/core-infra.md`에 기준선 첨부 |
| 0.7 | 서버 정적 파일 서빙 자리 확보 — `/`에 `StaticFiles`(비어 있으면 404) | `main.py` | `/api/health`가 종전대로 응답 |

**완료 기준**: `wss://`로 기존 VSIX가 붙고 턴이 돈다 · 0.4·0.5 테스트가 **수정 전 코드에서 실패**하는 것을 확인했다.

## 3. P1 — 서버: 채널 분리 · 신원 게이트 · 페어링

**목표**: 서버가 "소켓"이 아니라 "역할"을 본다. VSIX는 이 단계 뒤에도 무수정으로 붙는다.

### 3.1 `Session`에 채널 둘

```
Session
  .bridge : AsyncBridge   # 도구 채널 — request/resolve/heartbeat/send_soon(tool_cancel). 기존 그대로
  .ui     : AsyncBridge   # UI 채널   — send()의 대상. VSIX/legacy는 .bridge와 같은 객체
  .send() → self.ui.send()
```

- `ws/session.py Session.__init__(bridge, ui=None)`: `ui or bridge`.
- `Session.attach_ui(bridge)` / `detach_ui()` — 페어링·UI 끊김에서 호출.
- `run_task`·`retired`를 **handler 지역변수에서 `Session` 필드로** 옮긴다(`session.run_task`, `session.retired`). 두 핸들러(UI 소켓·도구 소켓)가 한 세션의 실행을 함께 봐야 하기 때문. `_drain_retired`·stop·reset 분기는 그대로 이 필드를 쓴다.
- `AsyncBridge`는 무수정. `close()`는 자기 pending만 정리하므로 채널별로 안전.

### 3.2 `channel_hello` — 첫 메시지로 역할 선언

```
{"type": "channel_hello", "payload": {"role": "ui" | "tool" | "both", "client": "vsix" | "daemon" | "web",
                                       "version": "1.0.28", "pair_code": "…"(ui만)}}
```

- `protocol.py`에 `CHANNEL_HELLO`·`PAIR_RESULT`·`PAIR_CODE` **추가만**. 확장 `ws-client.ts`의 타입과 1글자까지 일치.
- `WSHandler.handle()`: accept → 신원 읽기 → **첫 프레임을 짧은 상한(예 3s)으로 기다린다.** hello면 역할대로, 아니면(구버전 VSIX가 `workspace_metadata`/`ping`부터 보냄) **legacy=both**로 간주하고 그 프레임을 정상 루프로 넘긴다. 상한 초과도 legacy.
- 역할별 수신 루프 분기표:

| 메시지 | ui | tool | both(legacy) |
|---|---|---|---|
| `user_message`·`stop_request`·`approval_response`·`session_reset`·`fetch_models`·`test_llm_connection`·`ping` | ○ | ✗(무시+경고) | ○ |
| `tool_result`·`tool_progress`·`workspace_metadata` | ✗ | ○ | ○ |
| `workspace_open`(신규) | ○ → 서버가 tool 채널로 중계 | 응답 `workspace_opened` | ○(자기 자신에게) |

### 3.3 신원 게이트

- `config.IDENTITY_GATE`(`DEEPASSIST_IDENTITY_GATE`, 기본 `0` — **P5에서 `1`로 전환**). SSOT는 `config.py`.
- `handle()`에서 `read_client_identity()` 뒤: 게이트 on이고 역할이 `tool`/`both`인데 `status != ok` 또는 `emp_no/name/dept` 중 빈 값 → `await ws.close(code=4401, reason=<status: detail>)` 후 return. accept 전 403 금지(§2.2(a)). 로그는 기존 신원 줄에 `[거절]` 꼬리표.
- `ui` 역할은 게이트를 **받지 않는다** — 페어링 실패가 곧 거절이다.

### 3.4 `PairingRegistry` — `app.state` 소유

```
PairingRegistry
  register(session, emp_no) -> code      # tool 채널 접속 직후. 6자리, TTL 10분, 1회
  claim(code) -> Session | None           # ui hello. 성공 시 code 소각
  unregister(session)                     # tool 채널 종료
  lock: threading.Lock                    # 리포 불변식 — asyncio.Lock 금지
```

- `main.py lifespan`에서 `app.state.pairing = PairingRegistry()` (`ServerLoad`와 같은 자리, 모듈 전역 금지).
- tool 채널: 게이트 통과 → `Session(bridge)` 생성 → `register` → `pair_code{code, ttl}` 전송 → 수신 루프(도구 메시지만).
- ui 채널: hello의 `pair_code`로 `claim` → 실패면 `pair_result{ok:false}` 후 close(4403) · 성공이면 `session.attach_ui(bridge)` → `session_init`(기존 payload + `identity` + `workspace`) → 수신 루프(UI 메시지만).
- **재접속 면제 토큰**: `claim` 성공 시 서버 발급 opaque 토큰(`secrets.token_urlsafe`, sha256만 보관, TTL 12h)을 `pair_result`에 실어 준다. 다음 hello가 `session_token`을 들고 오면 코드 없이 같은 사번의 대기 데몬에 붙인다. 저장은 `app.state.pairing` 안(메모리 — 서버 재시작 시 재페어링, 의도).
- VSIX/legacy: 레지스트리를 **거치지 않는다**(자기 소켓이 양 채널).

### 3.5 끊김 의미론 (ADR-0007 유지)

| 끊긴 쪽 | 동작 |
|---|---|
| tool 채널 | 기존 `finally` 그대로: run_task 취소 → `bridge.close()` → 정산 대기 → `session.release()`. 추가로 UI 채널이 붙어 있으면 `error{code:"daemon_gone"}` 전송 후 `close(4402)`. `unregister`. |
| ui 채널 | run_task 취소(턴 취소, `finish_turn(stopped=True)`는 UI가 없으니 생략) → `session.detach_ui()`. **도구 채널·Session은 유지**하고 레지스트리에 다시 대기 상태로(새 코드 발급 → `pair_code` 재전송). 데몬은 `cancelAll()` 상당을 `tool_cancel`로 받는다(기존 경로). |
| both(legacy) | 종전과 동일 |

### 3.6 테스트·실측

- `tests/test_bridge_roundtrip.py` 확장: `Session(bridge, ui)`에서 `send()`가 ui로, `request()`가 bridge로 가는지. legacy(`ui is bridge`) 케이스.
- `tests/test_pairing_registry.py`(신규): 발급/소각/TTL/사번 교차 불가/토큰 재접속. 순수 계약이라 네트워크 불필요.
- `tests/test_identity_gate.py`(2026-09-28 사번 게이트용으로 이미 있다 — 아래 케이스를 더한다): `read_client_identity` 결과 → 판정 함수(순수 함수로 뽑는다: `identity_gate_verdict(identity) -> (ok, reason)`)의 4케이스(ok · lookup-failed · empno-mismatch · 헤더 없음). **음성 대조**: 게이트 off면 전부 ok.
- hello 파싱: hello 있음/없음/상한 초과 → 역할 판정 순수 함수 `classify_first_frame()`.
- **실측(§7 하네스)**: 구버전 VSIX 1대 + 신버전 VSIX 1대 + 가짜 데몬/가짜 UI 스크립트(Python `websockets`)로 페어링·교차 끊김. 루프 tick 지연 계측.

**완료 기준**: 구버전 VSIX가 무수정으로 붙어 턴이 돈다 · 가짜 데몬+가짜 UI 페어링으로 Edit/Bash 왕복이 완주한다 · 한 쌍을 끊어도 다른 세션의 tick이 흔들리지 않는다(수치) · 게이트 on/off 음성 대조 통과.

## 4. P2 — 클라 core 추출 · 워크폴더 경계

**목표**: 실행기 코드를 VSIX와 데몬이 **같은 패키지**로 import한다. 이 단계 끝에 VSIX 동작은 경계 정책을 빼면 동일해야 한다.

### 4.1 레이아웃 (npm workspaces)

```
client/
  package.json            # workspaces: ["core","web-ui","vscode","daemon"]
  core/     src/executor/{tool-executor,shell-detector,dangerous-commands,text-encoding}.ts
            src/connection/ws-client.ts   src/util/{identity,http-dispatcher,workspace-metadata}.ts
  web-ui/   chat/ settings/ shared/ lib/   (현 deepassist-vscode/webview 그대로 이동)
  vscode/   src/extension.ts providers/ update/ util/{editor-target,credential-store,webview-html,…}
  daemon/   (P3)
```

- **1차 커밋은 순수 이동**(로직 0 변경). `git mv`로 이력 보존. `build_client.sh`·`esbuild.js`·`tsconfig` 경로만 갱신. vsix를 빌드해 **이동 전과 같은 파일 목록·동작**인지 확인(음성 대조: 이동 전 vsix로 같은 시나리오).
- `deepassist-vscode/`는 `client/vscode`로 이름이 바뀐다 → `CLAUDE.md`·`README.md`·`deepassist-vscode/CLAUDE.md` 경로 언급 전부 갱신(확산 표 "클라 배포" 행 포함).

### 4.2 core에서 VSCode를 떼어내기

| 대상 | 방법 |
|---|---|
| `ToolExecutor._writeFileSynced`·`_deleteFileSynced`(열린 버퍼 동기화) | 생성자 옵션 `hooks?: { beforeWrite?(path), afterWrite?(path, content) }`. VSIX 껍데기가 `vscode.workspace.applyEdit` 훅을 주입, 데몬은 훅 없음 |
| `revertFile`/`unrevertFile`의 `_beforeContentCache` | core에 남긴다(데몬도 되돌리기·diff 에디터에 필요). `extension.ts`의 `vscode_diff` 액션만 vscode 껍데기 |
| `GetDiagnostics`·`GetSelection`·`RunInTerminal`·`GetOutline`·`FindSymbol`·`FindReferences`·`GoToDefinition` | **삭제**(서버가 위임하지 않음 — `deepassist/` grep 0건). `execute()`의 case와 구현 제거 |
| `identity.ts`의 `vscode` import | 로거 seam(`{log(msg)}`)으로 치환 — 이미 `logger?.log` 패턴 |
| `ws-client.ts`의 `vscode` import·`EffectiveSettings` | 설정 seam 인터페이스(`get<T>(key, default)`)로 치환. VSIX는 `EffectiveSettings`, 데몬은 설정 파일 |
| `workspace-default.ts` | core에는 `resolveWorkspaceRoot(explicit?: string)`(폴백 `~/gtas_workspace` 생성)만. VSCode 폴더 조회는 vscode 껍데기 |

### 4.3 워크폴더 경계 (ADR §4)

- `core/src/executor/workspace-boundary.ts`(신규): `resolveInsideRoot(root, p) -> {ok, real} | {ok:false, reason}`. `fs.realpath`로 심볼릭 링크·`..`를 접은 뒤 `path.relative(rootReal, real)`이 `..`로 시작하면 거부. **없는 파일**(write 대상)은 존재하는 가장 가까운 부모의 realpath로 판정.
- `ToolExecutor.resolvePath` → 경계 검사 호출. 거부 메시지는 **모델이 다음 행동을 알 수 있게**: `❌ 워크폴더 밖 경로는 다룰 수 없습니다: <p> (워크폴더: <root>). 워크폴더 안의 경로를 쓰거나 사용자에게 폴더를 다시 열어 달라고 하세요.` (`orchestrator._ERROR_HINTS`에 이 문구를 인식하는 힌트 추가 — 순서가 우선순위).
- 적용: `read/write/edit/multiEdit/glob/grep` + `chat-controller.attachPaths`(vscode) + `workspace_open` 검사(daemon).
- Bash: `cwd = root` 고정(현행) · `checkCatastrophic` 유지. **추가 차단 없음**(ADR §L 기각).
- `dangerous-commands.ts` 헤더 주석: "워크스페이스 경계 OK"를 "파일 도구는 경계 강제(ADR-0011 §4), 셸은 재앙만 차단"으로 갱신.
- 테스트: `client/core/test/boundary.test.js`(node --test) — 안/밖/`..`/심볼릭 링크/Windows 드라이브 다름. **음성 대조**: 경계 검사 전 커밋에서 같은 테스트가 "밖 경로 read 성공"으로 실패하는 것을 먼저 본다.

### 4.4 VSIX 껍데기 변경

- `ws-client.ts`: 접속 직후 `channel_hello{role:"both", client:"vsix", version}` 전송. `close` 4401 수신 → 재연결 루프 중단 + 사유를 채팅 오류 카드·상태바에(토스트만 금지 — 확산 표 "오류를 사용자에게 보이는 방식").
- `package.json version` 상향(배포 조건).

**완료 기준**: 이동 전후 vsix 동작 동일(시나리오 3종: Edit 왕복·Bash 타임아웃·web_search) · 경계 테스트 음성 대조 통과 · `npm run check-types`·`lint`·`test` 전부 통과.

## 5. P3 — 컴패니언 데몬

**목표**: VSCode 없이 core만으로 도구 채널이 된다.

| # | 작업 | 상세 |
|---|---|---|
| 3.1 | `client/daemon` 골격 | `src/main.ts`: 설정 로드 → `resolveIdentity` → `WSClient(role:"tool")` 접속(헤더 6종·CA) → `ToolExecutor(root)` → 수신 `tool_request`→`execute`→`tool_result`, `tool_cancel`→`cancel`. 재연결 상태머신은 core 그대로 |
| 3.2 | 서버 주소·디렉토리 URL 주입 | vsix와 같은 esbuild define(`GTAS_SERVER_URL`·`GTAS_DIRECTORY_URL`) — `build_client.sh`가 데몬도 빌드. 하드코딩 금지 |
| 3.3 | 페어링 코드 표시 | `pair_code` 수신 → 콘솔 + `~/.deepassist/pair-code.txt`(권한 600) + 데스크톱 알림(가능한 OS). `deepassist-daemon pair` 서브커맨드가 현재 코드를 출력. 트레이 UI는 후속(유의점 9) |
| 3.4 | 워크폴더 | 기동 시 `~/gtas_workspace` 폴백. `workspace_open{path}` → 존재·디렉토리·권한 검사 → `ToolExecutor.setRoot()` → `workspace_metadata` 재발송 + `workspace_opened{ok, root}`. 최근 폴더 목록을 설정 파일에 |
| 3.5 | 변경 감지 | `fs.watch(root, {recursive})` (Linux는 `recursive` 미지원 버전 대비 `chokidar` 검토) → 300ms 디바운스 → `file_changed{paths[]}`. **자기 write는 제외**(executor가 방금 쓴 경로·mtime 기록) |
| 3.6 | 서비스 설치 | `deepassist-daemon install`: Linux `systemd --user` unit, Windows 작업 스케줄러(로그온 시) 등록. `uninstall`·`status` |
| 3.7 | 패키징 — **Windows·Linux 동시 대응**(결정 2026-09-14) | 사용자 PC에 Node가 없을 수 있다 → OS별 **단일 실행 파일**을 빌드한다. 1순위 Node SEA(`node --experimental-sea-config`, Node 20 LTS+), SEA가 네이티브 의존(예: `chokidar`의 fsevents 없음 — Linux/Windows는 순수 JS)에서 막히면 `pkg`. 산출물·서비스·경로를 OS 매트릭스(§5.1)로 고정하고, **빌드 머신 1대에서 두 OS 산출물을 모두 낸다**(SEA는 크로스 빌드 가능: 대상 OS의 node 바이너리에 blob 주입). 스파이크 1일은 "SEA로 두 OS 산출물이 실제로 기동하는가"만 확인 |
| 3.8 | 자체 업데이트 | `session_init.client_update`와 같은 형태로 `pair_code` 프레임에 `daemon_update` 필드(추가만). 다운로드 → 검증(sha256) → **턴 중이 아닐 때** 교체·재시작. `client_dist.read_manifest`의 시간 상한·예외 격리 규칙 그대로 |
| 3.9 | 로그 | `~/.deepassist/daemon.log` 회전. 신원·페어링·경계 거부·취소는 반드시 남긴다 |

### 5.1 OS 매트릭스 (데몬은 두 OS를 처음부터 같이 설계한다)

| 항목 | Windows | Linux |
|---|---|---|
| 산출물 | `deepassist-daemon.exe` (x64) | `deepassist-daemon` (x64, glibc) |
| 상시 실행 | 작업 스케줄러 "로그온 시" 작업(`schtasks /create /sc onlogon`) — 서비스(`sc`)는 세션 0이라 사용자 키체인·OS 계정명(=사번)을 못 본다 | `systemd --user` unit(`~/.config/systemd/user/`) + `loginctl enable-linger`는 요구하지 않는다(로그인 세션 동안만) |
| 사번 출처 | `os.userInfo().username`(도메인 계정) — 현 `identity.ts` 그대로 | 동일. 헤드리스/SSH 세션은 `whoami` 폴백 |
| 설정·로그 | `%APPDATA%\deepassist\` | `~/.deepassist/`(XDG 우선 `$XDG_CONFIG_HOME`) |
| 페어링 코드 파일 | 위 폴더 `pair-code.txt` (ACL: 사용자만) | 동일(0600) |
| 변경 감지 | `fs.watch(recursive:true)` 네이티브 지원 | `fs.watch recursive`는 Node 20+에서 지원되나 inotify 한도(`fs.inotify.max_user_watches`)에 걸릴 수 있다 → 상한 초과 시 폴링 폴백 또는 `chokidar`(§8-5) |
| 셸 | `shell-detector`가 git-bash/wsl/powershell/cmd 판별(현행) | bash |
| 인코딩 | CP949 디코딩(`text-encoding.ts`, 현행) | UTF-8 |
| 사내 CA | `http-dispatcher.ts` CA 조립(현행) — 두 OS 공통 | 동일 |

- 테스트: `client/daemon/test/*.test.js` — 가짜 서버(Node `ws`)로 hello→gate→pair_code→tool_request 왕복, 4401 시 재연결 중단, `file_changed` 디바운스. **CI에서 Windows·Linux 러너 양쪽**으로 돌린다(현 `tests/`는 macOS 개발 머신에서만 돌고 있다 — 데몬은 그 전제를 깬다).
- **완료 기준**: 가짜 UI 스크립트(P1 하네스) + 실제 데몬으로 Edit·Bash(pytest)·web_search 왕복 완주 · 데몬 kill → 서버가 그 세션만 정리 · 재기동 → 새 코드 발급.

## 6. P4 — 웹 UI

**목표**: 브라우저만 열면 VSIX와 같은 채팅·편집 경험. UI 코드는 VSIX와 **한 벌**.

### 6.1 transport shim

- `web-ui/chat/main.js`의 `vscode.postMessage(...)` 호출(약 15곳)·`window.addEventListener('message')`를 `transport` 객체로 추상화: `transport.post(msg)` / `transport.on(handler)`.
  - `transport-vscode.js`: `acquireVsCodeApi()` 래핑(현 동작).
  - `transport-ws.js`: 브라우저 `WebSocket(wss://…/ws)` + `channel_hello{role:"ui", client:"web", pair_code|session_token}` + 재연결(코드는 core `ws-client`를 그대로 못 쓴다 — Node `ws` 옵션 의존 — 상태머신만 이식).
- `chat-controller.ts`의 책임(첨부 목록·스냅샷 sync·pending 큐·`connection_state`)을 `web-ui/shared/controller.js`로 옮기고 VSIX 껍데기도 그것을 쓴다(중복 제거).
- 서버 `/`: `client/web-ui/dist`를 `StaticFiles`로. CSP는 `loadWebviewHtml`과 같은 수준(nonce, `default-src 'none'`).

### 6.2 페어링·세션

- 첫 화면: 코드 6자리 입력 → hello → `pair_result{ok, session_token, identity, workspace}` → 토큰을 `localStorage`(try/catch)에 → 이후 자동. 실패 사유(코드 만료·데몬 없음)를 화면에.
- 데몬 끊김(4402) → "데몬이 종료됐습니다" 화면 + 재페어링 버튼. ADR-0007대로 진행 중 턴은 마감 처리(UI 카드 마감 로직은 VSIX와 공유).

### 6.3 폴더 열기 · 탐색기 · 첨부

- 폴더 열기: 경로 입력 + 최근 목록(데몬 설정) → `workspace_open` → `workspace_opened`. 디렉토리 브라우징이 필요하면 데몬 `glob`(`*/`)로 한 단계씩.
- 탐색기: `glob("**/*", limit)` 결과를 트리로. 우클릭 "첨부" → `attached_paths`(경계 안만).
- 선택 영역 첨부: Monaco 선택 → `attached_snippets{file,start_line,end_line,text}`.

### 6.4 Monaco 편집기 · diff

- `monaco-editor` 번들(CDN 불가 — 폐쇄망·CSP). esbuild로 워커 포함 빌드. 언어 기본 하이라이트만(LSP는 유의점 6).
- 탭 열기 = **UI 전용 메시지 `file_read{path}`**(UI 채널 → 서버 중계 → 도구 채널; 데몬이 `ToolExecutor.read`를 `max_lines` 무제한·인코딩 판별로 호출). 모델용 `mcp__deepassist__read`의 500줄 상한(ADR-0010)과는 **별개 경로**라 ADR-0010은 선행 조건이 아니다(결정 2026-09-14: 현행 유지). 저장 = `file_write{path, content}` 같은 UI 전용 메시지(경계 검사는 동일하게 적용, 부수효과 diff는 만들지 않는다 — 사람이 한 편집은 에이전트 수정 카드가 아니다). 미저장 변경 보호(탭 닫기·`file_changed` 수신 시 대화).
- diff 에디터: `modified_file_diff`(unified)와 **변경 전 본문**이 필요 → 신규 메시지 `file_snapshot{path, which:"before"|"after"}`(UI→서버→도구 채널; 데몬은 `_beforeContentCache`에서 응답). 되돌리기/재적용 버튼은 기존 `modified_file_action`을 도구 채널로 중계.
- `file_changed` → 열린 탭이면 리로드(미저장이면 대화).

### 6.5 설정 패널

- `web-ui/settings`는 그대로. **API 키는 클라이언트에서 사용자가 입력한다**(결정 2026-09-14 — 현 VSIX 설정 패널과 같은 UX). 저장소만 갈린다: VSIX는 `gtas.providerConfigs`+키체인(ADR-0005), 웹은 브라우저 `localStorage`(프로바이더별 칸 분리는 ADR-0005 그대로, try/catch). 키는 `user_message.api_key`로 서버에 실려 가는 현 경로를 그대로 쓴다. ⚠ 브라우저 저장은 키체인보다 약하다(같은 PC의 다른 사용자·XSS) — ADR 유의점 11로 기록, 완화는 HTTPS 필수 + CSP `default-src 'none'` + 설정 패널의 "이 PC에서 키 지우기" 버튼.

- 테스트: `web-ui/test/*.test.js` — transport 추상화 양쪽, 페어링 상태머신, 미저장 보호. 렌더링은 헤드리스 Chrome 스크린샷(이번 ADR 검증에 쓴 방식) 라이트/다크.
- **완료 기준**: 브라우저+데몬으로 "폴더 열기 → 파일 편집·저장 → 에이전트에 수정 요청 → diff 확인 → pytest 실행 결과 확인" 시나리오 완주 · 같은 시나리오를 VSIX로 돌렸을 때 서버 로그의 메시지 열이 동일.

## 7. 실측 하네스 (P1부터 계속 쓴다)

리포 규칙: 다중 클라 문제는 단일 클라 테스트를 100% 통과한다. 그래서 하네스를 먼저 만든다.

- `tools/harness/fake_daemon.py` · `fake_ui.py`(Python `websockets`): hello·gate·pair·tool 왕복을 스크립트로. 데몬 실물이 나오기 전(P1)에도 서버를 찌를 수 있다.
- `tools/harness/multi.py`: N쌍 동시 접속 + 지정 시점에 한 쪽 kill. 서버 `/api/health`의 `load`(`serverload.py`)로 세션·턴 수를 대조하고, `ws/CLAUDE.md`의 tick 지연 계측을 함께 찍는다.
- 시나리오 표(각 단계 완료 기준이 참조):

| ID | 시나리오 | 기대 |
|---|---|---|
| H1 | 구버전 VSIX(hello 없음) 접속 | legacy=both, 종전 동작 |
| H2 | 데몬 status≠ok 접속(게이트 on) | 4401, 재접속 중단, 로그 `[거절]` |
| H3 | 데몬 캐시-폴백(`from-cache`) 접속 | 허용, 로그에 갈래 표기 |
| H4 | UI 코드 오입력 3회 | 4403, 코드 미소각 |
| H5 | UI 코드로 남의 사번 데몬 시도 | 불가(코드는 데몬별) |
| H6 | 턴 중 데몬 kill | 그 세션만 취소·release, UI 4402, 다른 쌍 무영향 |
| H7 | 턴 중 UI 닫기 | 턴 취소, 데몬은 대기로 복귀·새 코드 |
| H8 | 5쌍 동시 Bash(sleep 30) | tick 지연 < 기준값(현 단일 클라 실측치 대비) |
| H9 | 워크폴더 밖 read/write | 거부 메시지, `_ERROR_HINTS` 안내 |

## 8. 열린 항목 — 2026-09-14 결정 반영

| # | 항목 | 결정 | 계획에 반영된 곳 |
|---|---|---|---|
| 1 | 웹의 BYOK API 키 | **클라이언트에서 사용자가 입력**(VSIX와 같은 UX). 서버측 저장·데몬 경유는 하지 않는다 | §6.5. 브라우저 저장의 약점은 ADR 유의점 11 |
| 2 | 데몬 패키징 | **Windows·Linux 모두 대응하도록 설계** — OS별 단일 실행 파일, 상시 실행·경로·감지·인코딩을 매트릭스로 고정, CI 양쪽 러너 | §5 3.7 · §5.1 |
| 3 | ADR-0010(범위 인자) 선행 | **현행 유지** — 편집기는 모델 도구가 아니라 UI 전용 `file_read`/`file_write`로 전문을 다루므로 선행 불필요 | §6.4 |
| 4 | 페어링 코드 전달 UX · `chokidar` | **향후 논의** — P3 착수 시. 그때까지 기본은 콘솔 + 코드 파일, 감지는 `fs.watch` + 폴링 폴백 | §5 3.3 · §5.1 |

## 9. 롤백 노브 (단계별)

| 단계 | 노브 | 효과 |
|---|---|---|
| P0 | `DEEPASSIST_TLS_CERT` 비움 | `ws://`로 복귀(브라우저는 못 붙지만 VSIX는 붙는다) |
| P1 | `DEEPASSIST_IDENTITY_GATE=0` | 게이트 off(로그만) — 페어링·채널 분리는 유지 |
| P2 | `client/core` 경계 검사 플래그 없음 — **의도적** | 경계는 정책이지 노브가 아니다. 되돌리려면 버전 롤백 |
| P3–P4 | 데몬·웹 미배포 | 서버는 legacy 경로만 쓴다 |

## 10. 문서 확산 (P5)

- `CLAUDE.md` 확산 표: "채널·페어링·워크폴더 경계" 행 신설, "접속 사용자 신원" 행 문구 갱신, "클라 배포" 행에 데몬·web-ui 추가, 경로 `deepassist-vscode/` → `client/vscode`.
- `deepassist/ws/CLAUDE.md`: keepalive 절에 채널 2개의 끊김 표(§3.5).
- `client/vscode/CLAUDE.md`(구 `deepassist-vscode/CLAUDE.md`): 신원 절(캐시 보고·UI 상속), `dangerous-commands.ts` 헤더.
- `docs/design/architecture.md`: §(클라이언트) 채널 모델. `memory/onboarding.html` §11 규칙대로.
- ADR-0008: 데몬 배포본 추가로 갱신. ADR-0011: 상태 `제안됨` → `채택됨`, `index.html` 요약 갱신.
- `memory/trouble_shootings/`: P0 기준선·실측에서 나온 사고 기록.
