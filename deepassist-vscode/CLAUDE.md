# 모듈: vscode-client (`deepassist-vscode/`)

> 여기는 **지켜야 할 규칙**만 적는다. 이유와 설계 결정 번호(D·E·S·V)는 파일 머리말·JSDoc에, 사고 경위는 [`memory/trouble_shootings/vscode-client.md`](../memory/trouble_shootings/vscode-client.md)에,
> 파급 규칙은 루트 [`CLAUDE.md`](../CLAUDE.md) "변경 시 확산" 표에, 전체 지도는 [`docs/module-map.md`](../docs/module-map.md)에 있다.
> **디렉토리 고유 규칙은 그 디렉토리의 `CLAUDE.md`에 있다**(그 폴더의 파일을 읽을 때 로드된다): [`src/session/`](src/session/CLAUDE.md) · [`src/providers/`](src/providers/CLAUDE.md) ·
> [`src/connection/`](src/connection/CLAUDE.md) · [`src/transcript/`](src/transcript/CLAUDE.md) · [`src/executor/`](src/executor/CLAUDE.md) · [`src/skills/`](src/skills/CLAUDE.md) ·
> [`src/update/`](src/update/CLAUDE.md) · [`src/util/`](src/util/CLAUDE.md) · [`webview/chat/`](webview/chat/CLAUDE.md) · [`webview/settings/`](webview/settings/CLAUDE.md) · [`test/`](test/CLAUDE.md).
> 이 파일은 **여러 폴더에 걸친 계약과 색인**이다.
> 아래 색인의 기능을 만지면 **다른 폴더의 파일을 고치더라도** 색인이 가리키는 파일을 먼저 읽는다. 확장의 동작을 바꾸면 `package.json` version을 올린다(E절).

## ⚠ 수정 전 계약 먼저 확인

이 모듈의 존재 이유는 **서버와의 계약**이다. 내부 로직을 바꾸기 전에 서버 `protocol.py` · `CLIENT_TOOL_NAME`과의 호환부터 확인한다.
명령 · 뷰 · 설정 ID는 `gtas.*`로 남아 있고 표시 이름만 DeepAssist다(예외: TLS 설정 `deepassist.tls.*`).

## 책임

- `src/connection/` — `ws-client.ts`(서버 WS) · `auth.ts`. 서버는 `ws://<서버-IP>:8000`이다(localhost 아님).
- `src/executor/` — `tool-executor.ts`(위임 도구를 **자기 OS에서 native 실행**) · `shell-detector.ts` · `dangerous-commands.ts`(위험 명령 차단은 **클라 책임**) · `turn-changes.ts`.
- `src/session/` — 대화 탭마다 `ChatSession` 하나(연결별 배선) · `SessionManager`(상한 · 수명 · 기록 · 재시작).
- `src/providers/` · `webview/` — chat · settings · status UI(`webview/`는 순수 JS + 로컬 lib). **채팅은 대화 세션마다 에디터 탭(`chat-panel.ts`) 하나, 사이드바에는 Settings만 둔다.**
  Settings 뷰의 `retainContextWhenHidden: true`를 지우지 않는다(뷰를 옮길 때 webview가 재생성된다).
- `src/util/editor-target.ts` — **에디터에 파일을 여는 유일한 경로**(`showFile` · `showDiff` · `focusFileColumn`). ⚠ `vscode.window.showTextDocument`를 직접 부르지 않는다(파일이 채팅 탭을 덮는다).
  `fileColumn()`은 채팅 탭이 닫혀 있으면 `undefined`, 모든 그룹에 채팅이 있으면 **새 그룹**이다. 설계: [`docs/design/chat-surface-placement.html`](../docs/design/chat-surface-placement.html).
- `src/util/chat-group-lock.ts` — 우리 코드가 열지 않는 파일이 채팅을 덮지 않게 채팅 그룹을 잠근다(규칙은 `src/providers/CLAUDE.md`).

## 넘으면 안 되는 계약 (서버와의 seam)

- **와이어 필드명**은 서버 `deepassist/protocol.py`의 `MessageType` · payload 필드와 **완전히 일치**한다.
- **도구명**: 서버 `config.CLIENT_TOOL_NAME`이 보내는 `tool_name`(`Bash`/`Read`/…)을 `tool-executor`가 그대로 기대한다.
- 위임 도구 결과 형태(`output` · `success` · `side_effects.{modified_files,diffs,created_files}`)는 서버 `_delegate`가 파싱한다.
- 되돌리기는 `user_reject_change{files, reason}`, 취소는 `user_unreject_change{files}`다. 서버가 연결 단위로 모아 **다음 턴**에 모델에게 전하고 반대 동작과 상쇄한다(`Session.note_change_feedback`).
  ⚠ **둘 다 보낸다**(취소를 빠뜨리면 모델이 사실과 다른 피드백을 받는다, `tests/test_change_feedback.py`).
- ⚠ 되돌리기 · 취소는 **다음 사용자 메시지까지 확장도 들고 있다가** 다시 이어지면 다시 보낸다(`ChatSession.resendFeedback` — 서버 쪽은 끊기면 사라진다). 복원이 끝난 뒤 · 자동 이어가기 **앞**이다.
  같은 파일의 다른 턴이 아직 되돌려져 있으면 취소를 보내지 않는다(서버는 경로로만 센다).

### ⚠ 불변식: 수정 파일 — 자동으로 열지 않고, 턴 단위로 되돌리고, 바뀌었으면 묻는다 (ADR-0019)

경로: `executor/turn-changes.ts`(`TurnChanges`, 세션마다 하나) → `tool-executor.ts`(`revertChange` · `restoreChange`) → `session/chat-session.ts`(`postTurnChanges` · 확인 창 · `resendFeedback`) → `transcript-buffer.ts`(분류표 · `diffWindow`) →
`webview/chat/main.js`(`appendFileCards` · `refreshFileCard` · `markTurnInterrupted`) ↔ 서버 `Session.note_change_feedback`. 와이어 무변경.

- ⚠ **에이전트가 고친 파일을 자동으로 열지 않는다**(사용자의 타이핑이 그 파일에 들어가거나 유실된다). 여는 길은 카드의 "열기" · "VSCode Diff"다. **턴이 끝났다고 `focus()`하지도 않는다**(webview `mayTakeFocus()`).
- ⚠ **`turn_changes{set, files}`는 턴을 닫는 통지(`agent_complete` · 끊김 · 잃은 턴) 앞에 보낸다**(뒤집으면 카드에 `set`이 없어 되돌리기가 비활성이 된다).
- ⚠ **지금 파일이 그 턴 직후와 다르면 묻는다**(`ToolExecutor.revertChange` → `conflict`). 대조 없이 쓰는 경로를 만들지 않는다. 비교는 **바이트**다 — `before`의 `null`(없던 파일)과 빈 바이트(빈 파일)를 섞지 않는다.
- 🔄 · 기록에서 열기는 `clearChanges()`로 묶음을 버린다. 다시 로드한 창에는 묶음이 없다 — `change_sets{alive}`가 리플레이 **앞에** 가고 없는 묶음의 카드는 비활성이다. ⚠ 되돌릴 수 없는 카드는 이유를 카드에 보인다(`.modified-file-note` — 툴팁만으로 두지 않는다).
- 끊긴 턴도 `markTurnInterrupted`가 카드를 그리고 `pendingDiffs` · `pendingChanges`를 비운다. ⚠ 버퍼의 `diffWindow`도 끊김에서 끝난다(한쪽만 바꾸면 다시 연 탭이 갈린다).
- 비교 화면의 내용은 `util/change-docs.ts`의 읽기 전용 문서다(`untitled:`로 만들지 않는다).
- ⚠ `GetDiagnostics`를 모델에 노출하려면 먼저 문서를 열게 한다(언어 서버는 아는 문서의 진단만 읽는다).
- 고정: `test/turn-changes.test.js` · `chat-file-cards.test.js` · `editor-target.test.js`. 실측: `tools/harness/vscode_editing_e2e.py`(실제 VSCode — 타이핑 중 수정 · 턴 종료 · 되돌리기 · 읽는 화면).

## A. 채팅 화면 (`src/session/` · `src/providers/` · `webview/chat/` · `src/skills/`)

### 색인 — 상세는 디렉토리 `CLAUDE.md`

- **채팅 표면은 하나**(세션마다 에디터 탭 하나, 대화의 사본은 버퍼) → [`src/providers/CLAUDE.md`](src/providers/CLAUDE.md): 패널 열기 · 복원 탭 짝짓기 · ready 순서 · `TranscriptBuffer` · 채팅 그룹 잠금.
  ⚠ **채팅으로 가는 메시지 종류를 새로 만들면 `transcript-buffer.ts` 분류표와 `webview/chat/main.js` `dispatch()`에 함께 올린다** — 분류표에 없으면 live로는 보이는데 탭을 닫았다 열면 안 보인다.
- **대화 탭**(탭마다 대화 하나 · WS 연결 하나, ADR-0017) → [`src/session/CLAUDE.md`](src/session/CLAUDE.md): 세션 수명 · 끝내는 절차 · 제어 세션 · 기록 패널 · 재시작(`gtas.chat.openTabs`) · `features.MULTI_TAB_ENABLED` · 다중 탭 하네스.
  ⚠ 실행기 · 실행 표시 · 포인터는 세션 단위다. 제어 세션은 언제나 연결돼 있다. "끝낼 수 있는가"의 판정 계기를 빼지 않는다.
- **읽는 사람의 화면**(스크롤 · `<…>` · 글자 대비 · 포커스) · **실행 중 표시**(`TurnStatus` · `status_update.transient`) · **마크다운 본문은 `md-body`로만 넣는다** · 카드(승인 ack · `request_input`) ·
  입력창의 키 처리(**IME 조합 중 Enter** · **입력 기록 ↑↓** · 스킬 팝업) → [`webview/chat/CLAUDE.md`](webview/chat/CLAUDE.md). 입력 기록의 저장 · 탭 간 전파는 `src/providers/CLAUDE.md`.
- **내 스킬**(PC 폴더 원본 → 서버 세션 사본) → [`src/skills/CLAUDE.md`](src/skills/CLAUDE.md).

### ⚠ 불변식: 오류는 대화에 남긴다 — 토스트만으로 끝내지 말 것 (`session/chat-session.ts` · `webview/chat/`)

- **서버 `error` 프레임은 채팅 타임라인에 렌더한다**: `ChatSession`의 `on('error')`가 로그 + `chatController.postMessage(msg)` → webview `case 'error'` → `appendErrorCard()`.
- **토스트는 조치가 필요한 오류에만 띄운다**(`code === 'busy'`는 채팅 줄로 충분하다). **`code`를 함께 보인다**(서버 로그와 대조할 유일한 키). 본문은 `mdInto()`, 색은 테마 변수만.
- 서버 쪽: [`deepassist/CLAUDE.md`](../deepassist/CLAUDE.md) "오류는 사용자에게 도달해야 한다" · 판정 [`docs/observability/sdk-stream-broken.html`](../docs/observability/sdk-stream-broken.html).

### ⚠ 불변식: 스킬 — `/` 팝업 · 입력창 앞 칩 · 내 스킬 (`webview/chat/` · `src/skills/` · ADR-0014)

턴에 스킬을 고르는 진입점은 채팅 입력창의 `/` **하나**다(만들기 · 관리의 입구는 `src/skills/CLAUDE.md`). 설계: [`docs/design/skills-ui.html`](../docs/design/skills-ui.html) §07 · §10. 팝업 · 칩은 `webview/chat/CLAUDE.md`, 폴더 · 동기화는 `src/skills/CLAUDE.md`.

- ⚠ 팝업은 **서버가 보낸 카탈로그만** 그린다(`session_init.skills`, 내 스킬 동기화 뒤에는 `skills_sync_result.skills`) — `session_init`에 키가 없으면 구 서버다(팝업을 열지 않는다). 내 스킬은 **서버가 광고할 때만** 보낸다(`session_init.config.user_skills`).
- ⚠ **서버와 복제 한 세트**: 스킬 id 형식 `SKILL_ID_RE`(`tests/test_skill_id_pair.py`) · 사용자 스킬 규칙 `src/skills/skill-rules.ts`(`tests/test_skill_rules_pair.py`).
- 확장은 `user_message.skill`을 **있을 때만** 싣고 **원본이 `auto`면 버린다**(자동 이어가기가 스킬을 다시 돌리면 위임 도구 부수효과가 반복된다).
- 설정 패널은 `skills_state`(보기 전용)를 받는다. "서버가 내 스킬을 받지 않는다"를 따로 말하지 않는다(이유는 서버 `/api/health`의 `skills.user_skills_off_reason`).
- 스킬 마켓: `session_init.config.skill_market_url` → `skillMarketUrl()`(http(s)만) → `skills_state.market`. ⚠ 클릭은 주소 없는 `skill_market_open`이고 확장은 **보관한 주소만** 연다(`test/settings-skills.test.js`).

### ⚠ 불변식: 실행 중 추가 지시 — 광고한 연결에서만 입력을 연다 (`webview/chat/` · `providers/` · ADR-0015)

턴 도중 보낸 글은 진행 중 작업에 주는 지시(`user_steer`)다. **전달은 서버 · CLI 큐가 하고** 클라는 보내기 · 칩 상태 · 마감만 한다. 설계: [`docs/design/mid-turn-steering.html`](../docs/design/mid-turn-steering.html) §08 · §09.
컨트롤러 쪽은 `src/providers/CLAUDE.md`, 화면 쪽은 `webview/chat/CLAUDE.md` "추가 지시의 화면".

- ⚠ **광고(`session_init.config.steer === true`)가 있을 때만** `beginTurn`이 입력창을 열어 둔다. 없으면 잠근다 — `busy` 경로를 지우지 않는다. 롤백은 서버 `DEEPASSIST_STEER=0`.
- ⚠ **상태는 앞으로만 간다.** `agent_complete.steers`가 최종이고 늦게 온 `steer_status`는 종결된 칩을 바꾸지 않는다.
- ⚠ 닫힌 창에 온 것(`rejected: turn_ending` · `not_running`)을 **다시 보내는 주체는 확장 하나**이고, 종결된 칩의 처리 결과도 **확장이 기록한다**(`steer_settled{ids, sent, how}`).
- `steer_status` · `steer_settled`는 분류표의 **TIMELINE**이다. `ChatSession`에 `on('steer_status')` 등록이 없으면 webview에 닿지 않는다. 토스트는 띄우지 않는다.
- 고정: `test/chat-steer.test.js` · `chat-controller.test.js` · `transcript-buffer.test.js` · `chat-replay.test.js` · `chat-steer-reopen.test.js`. ⚠ IME · 포커스 · 다중 창은 jsdom이 덮지 않는다 — 켠 인스턴스로 확인한다(설계 §12 · §13).

## B. 연결과 세션 (`src/connection/` · `src/transcript/` · `util/`)

### ⚠ 불변식: 재연결 상태머신 (`ws-client.ts`)

→ [`src/connection/CLAUDE.md`](src/connection/CLAUDE.md). `ws-client.ts`를 만지거나 끊김 · keepalive 증상을 다룰 때 읽는다(소켓 수명 · 재연결 타이머 · 앱 ping/pong `seq` · `turn_running` ·
close 4401/4409 · `tool_result` 재전송). 깨지면 "연결됨인데 쿼리가 안 나가는" 유령 상태가 된다.

### ⚠ 불변식: 끊긴 턴 · 잃은 턴의 마감 — UI가 확정한다 (`webview/chat/main.js` · `providers/chat-controller.ts`)

서버는 끊기면 실행 태스크를 취소하므로 `agent_complete`가 오지 않는다. 재연결의 `session_init`을 기다리는 것으로 대신하지 않는다. 이유는 `chat-controller.ts` · `main.js`의 JSDoc.

- `markTurnInterrupted()`는 도는 도구 카드를 실패로 마감하고 대기 중 승인 카드에 `resolved`를 붙여 **카운트다운 tick까지 멈춘다.**
- ⚠ **`agent_complete` 처리는 단계마다 격리하고(`guarded`) `restoreIdleState()`는 무슨 일이 있어도 부른다** — 건너뛰면 webview만 `turnRunning=true`로 남는다. 예외는 `webview_error`로 올린다.
- ⚠ **잃은 턴은 `ChatController._closeLostTurn`이 닫는다**(순서: `onTurnLost` → 오류 카드 `turn_lost` → 합성 `agent_complete`). 계기는 둘뿐이다: 이 창이 열어 둔 턴 안의 지시에 대한 `not_running` 거절
  (버퍼 `steerInOpenTurn`), 그리고 pong의 `running=false`(`noteServerTurnState` — 그 턴이 지금도 열려 있을 때만). **시간으로 추정하지 않고, 판정을 넓히지 않는다.**
  **우회다 — 완료 통지가 닿지 않은 첫 원인은 미확정**이다(판별 수단: 로그 `완료 통지(agent_complete)를 받지 못한 것이다`).
- ⚠ **원문 프롬프트를 자동 재전송하지 않는다**(위임 도구의 부수효과가 반복된다) — 오류 카드에 원문을 보인다.
- `sendPrompt`가 실패하면 `connected:false`인 `connection_state`를 한 번 보내 열린 턴을 마감시킨다. 상태바 "실행 중"은 실제로 나간 턴에만 켠다.

고정: `test/chat-lost-turn.test.js` · `chat-disconnect.test.js` · `lost-turn-e2e.test.js` ↔ 서버 `tests/test_steer_handler.py`. 실측: `tools/harness/lost_turn_e2e.py`.

### ⚠ 불변식: 세션 기록은 클라가 보존한다 (`src/transcript/`)

→ [`src/transcript/CLAUDE.md`](src/transcript/CLAUDE.md). 저장소 · 복원 · 보존 노브(`gtas.transcript.*`) · 창 간 잠금 · 화면 사본 · 자동 이어가기를 만질 때 읽는다.
설계: [`docs/design/client-owned-transcript.html`](../docs/design/client-owned-transcript.html). 그 디렉토리 **밖**의 배선:

- ⚠ **순서**: `onSessionInit`은 `session_init`을 webview에 보내기 전, `onConnection`은 상태 표시보다 먼저, 기동의 `adopt` → `restoreScreen`은 패널 serializer 등록보다 먼저(`src/session/CLAUDE.md`).
- ⚠ **`session_init` 전(`connection_state.session_ready`) · 복원 중(`restoring`) · 대화 전환 중(`setSwitching`) · 끊긴 동안에는 보내지 않고 입력을 보존한다.** `sessionReady` · `switching`이 바뀌면
  `connection_state`를 다시 보낸다(`test/chat-session-ready.test.js`).
- **복원할 수 없으면 채팅에 남긴다**: 복원 실패(`context_restore_failed`) · 일부 복원(`context_partial_restore`) · 퇴거 · 창 간 잠금 상실은 언제나 카드다(뒤의 둘은 코드가 `context_reset`).
  복원 없이 재접속한 초기화(`context_reset`, `notifyLost`의 `oncePerScreen`)만 카드 한 번 뒤 상태 표시줄.
- ⚠ **자동 이어가기는 열린 webview가 있으면 webview가 판단해 보낸다**(`user_message.auto` — `draft_state` · `external_turn`을 되살리지 않는다). 없으면 확장이 보내고 못 보내면 `retractUser`.
  입력 · 첨부가 남아 있으면 이유를 단 제안만 띄운다(`continue_declined`).
- `transcript-buffer.ts`의 `closed`는 push · filter · reset(새 배열)으로만 바꾼다(`historyRev`의 근거).
- 옛 대화 목록 진입점은 `features.ts` `CONVERSATION_LIST_ENABLED` 하나가 정한다(지금 꺼짐 — 목록은 기록 패널, `test/conversation-list-flag.test.js`).

### ⚠ 불변식: 중단 시 클라 리소스 회수

"종료"는 서버 `tool_cancel {id}` → `ToolExecutor.cancel(id)`, "재연결" · 끊김은 서버가 통지할 소켓이 없으므로 `connected === false`에서 **자기 세션의** `cancelAll()`이다. 취소돼도 `tool_result`는 보낸다.
`ABORTABLE` 등재는 [`src/executor/CLAUDE.md`](src/executor/CLAUDE.md), 서버 쪽은 `deepassist/ws/CLAUDE.md` "사용자의 중단 조작".

### ⚠ 불변식: 신원은 클라가 만들고 서버는 받아 적기만 한다 (`util/identity.ts`)

조회 · 파싱은 전부 클라, 서버는 업그레이드 헤더 6개를 접속 로그에 남긴다. **관측용 라벨이지 인증이 아니다.** 캐시 · IP · curl 폴백 규칙은 [`src/util/CLAUDE.md`](src/util/CLAUDE.md).

- ⚠ **한 세트**: 헤더 이름(`ws-client.ts` `setIdentity` ↔ 서버 `ws/handler.py` `_IDENTITY_HEADERS`) · 길이 상한 120(`MAX_DETAIL_LEN` ↔ `_IDENTITY_DETAIL_MAX_LEN`, `tests/test_client_identity.py`) ·
  인코딩(`encodeURIComponent` ↔ `unquote`) · 거절 close 4401(`tests/test_identity_gate.py`).
- **헤더로 싣는다** — `workspace_metadata` · 쿼리스트링(access log에 PII)으로 옮기지 않는다.
- 순서: 첫 활성화 채팅 열기 → `resolveIdentity`(`activate`에서 한 번, `wsUrl`을 넘긴다) → `connect()`.
- 조회 URL: `gtas.directoryUrl` > 빌드 주입값(`.env` `GTAS_DIRECTORY_URL` → `build_client.sh` → `__DEFAULT_DIRECTORY_URL__`). 비면 사번만 보고한다.

### ⚠ 불변식: egress HTTP는 한 곳에서 만든다 (`util/http-dispatcher.ts`)

사내 CA 조립은 웹 도구(`tool-executor._httpGet`)와 신원 조회가 **공유**하고 복제하지 않는다. ⚠ **프록시는 공유하지 않는다** — 웹 도구는 `getProxyDispatcher(targetUrl)`, 신원 조회는
`getDirectDispatcher()`(사내 직접). 바꾸면 version 상향. 상세: [`src/util/CLAUDE.md`](src/util/CLAUDE.md) · [`docs/design/web-search-tls-ca.html`](../docs/design/web-search-tls-ca.html).

### ⚠ 불변식: 이미지 첨부 — 광고가 있을 때만, 이미지는 파일 경로로 간다 (`webview/chat/` · `providers/chat-controller.ts` · `util/pasted-images.ts`)

입구: "Add to Context" · 붙여넣기(`paste_image`) · Shift+드롭(`drop_uris`) · 📎(`pick_attachment`). 설계 [`docs/design/image-input.html`](../docs/design/image-input.html) · 서버 쪽
`deepassist/tools/CLAUDE.md` "이미지 결과". 필드는 추가만, 바꾸면 version 상향.

- ⚠ **서버가 광고(`session_init.config.image_input` · `vision_models` · `image_limits`)한 연결에서만** 받는다. 광고가 없으면 종전 동작이다.
- ⚠ **한 세트(서버 ↔ 클라)**: 매직 바이트(`_sniff_image` ↔ `sniffImage`) · 모델 판정(`vision_allowed` ↔ `visionAllowed`, `*` = 전체) · 원본 상한(WS 16MiB − 클라 output 4MiB − 여유).
- ⚠ **붙여넣은 이미지는 파일로 저장해 기존 첨부 경로로 올린다.** base64 · data URL을 `user_message` · 버퍼 · 화면 사본 · 입력 기록에 싣지 않는다(미리보기는 webview 메모리, 칩 이름은 `context_update.labels`).
- ⚠ **줄이는 것은 webview다**(`defaultImageEncoder`) — 확장 호스트에서 코덱을 돌리지 않는다. **모델 판정은 확장이 하고**(`paste_image_result`로 이유를 돌려준다) 서버가 한 번 더 한다.
- 텍스트 붙여넣기를 가로채지 않는다. 드롭은 경로(URI 목록)가 있으면 경로로 첨부한다. 안내는 `#attach-hint` 한 줄이다(대화에 남기지 않는다).
- 컨텍스트 바 높이 `min(220px, 35vh)`를 낮추지 않는다(사이드바 폭에서 칩이 스크롤 뒤에 숨는다).

고정: `test/chat-image-attach.test.js` · `pasted-images.test.js` · `read-image.test.js` · `image-sniff.test.js` ↔ 서버 `tests/test_image_result.py`. 실측(jsdom이 못 덮는다): `tools/harness/image_e2e.py` ·
`webview_chromium.py` · `vscode_image_e2e.py`(실제 VSCode — 함정은 하네스 머리말) · Windows는 [`docs/ops/image-input-windows-test.html`](../docs/ops/image-input-windows-test.html).

## C. 도구 실행 (`src/executor/` · `util/`)

→ [`src/executor/CLAUDE.md`](src/executor/CLAUDE.md). `tool-executor.ts` · `shell-detector.ts` · `text-encoding.ts`를 만질 때 읽는다: **⚠ 불변식: 종료 코드 분류**(`exit 1`만 낮춘다) · 출력 문구는 서버의 계약
(`⚠️ 종료 코드` · `read()` 헤더) · **인코딩을 UTF-8로 단정하지 않는다** · Glob/Grep · `ABORTABLE` · 웹 도구.

### ⚠ 불변식: 확장 호스트에서 동기 spawn 금지 (`executor/`)

확장 호스트는 단일 스레드다. `spawnSync` · `execFileSync` · 무거운 동기 IO가 도는 동안 PONG이 못 나가 **서버가 연결을 끊고 실행 중인 턴을 취소한다.** `spawnSync` · `execFileSync`를 쓰지 않는다(예외는 `text-encoding.systemLegacyEncoding()`의 `chcp.com` 하나).
출력을 모아 받는 하위 프로세스는 `shell-detector.spawnCapture()`로 띄운다 — 직접 비동기 호출은 `bash()`의 스트리밍 `cp.spawn`과 `http-dispatcher.loadSystemCAs()`의 `cp.execFile` 둘뿐이다.

### ⚠ 불변식: 도구 결과에는 바이트 상한이 있다 (`util/tool-result-cap.ts`)

줄 · 건수 상한은 한 줄이 몇 MB인 파일에 무력하고, 서버는 `DEEPASSIST_WS_MAX_SIZE`를 넘는 프레임에 연결을 1009로 닫아 그 턴을 취소한다.

- `tool_result`를 보내기 **직전의 한 곳**(`session/chat-session.ts`)이 `capToolResult`를 거친다. 도구마다 따로 자르지 않고, 자르면 그 사실과 다음 수(범위 인자)를 본문에 적는다.
- ⚠ **한 세트**: `TOOL_RESULT_MAX_BYTES`(4MiB) ↔ 서버 `config.WS_MAX_SIZE`(16MiB). 서버 상한을 8MiB 아래로 내리면 이 값도. version 상향.
- 고정: `test/tool-result-cap.test.js`. 실측: `tools/harness/server_stability.py`(`overflow`).

### ⚠ 불변식: 환경은 실측해서 보고한다 (`util/workspace-metadata.ts`)

서버는 사용자 PC를 모른다 — 클라가 실측해 `workspace_metadata`로 알린다. ⚠ 못 잡은 `{}`와 실측 수단이 없는 `null`을 합치지 않는다(서버 `env_notes.interpreter_note`가 갈라 읽는다).
상세: [`src/util/CLAUDE.md`](src/util/CLAUDE.md). `user_message.active_file`은 항상 `null`이다(활성 파일 자동 첨부 폐지).

## D. 설정과 자격증명 (`webview/settings/` · `util/`)

패널 내부 규칙(입력란 형태 · 자동 저장 · 시드)은 [`webview/settings/CLAUDE.md`](webview/settings/CLAUDE.md), 키체인 · 실효값 저장소는 [`src/util/CLAUDE.md`](src/util/CLAUDE.md).

### ⚠ 설정 패널은 프로바이더 이름을 모른다 (ADR-0003)

보일 입력란은 서버의 `session_init.config.providers[].capabilities`가 정한다. `isVllm` / `isOpenAI` 분기 · 하드코딩 기본값을 넣지 않는다(초기값의 출처는 서버 `.env`뿐).
⚠ 설정 패널은 서버 주소를 읽지도 쓰지도 않는다(`test/settings-server-url.test.js`).

### ⚠ LLM 설정은 프로바이더 단위다 (ADR-0005)

**같은 칸을 여러 프로바이더가 공유하게 만들지 않는다.** 바꾸면 version 상향.

- 모델 → `gtas.providerConfigs`(`{ "<providerId>": { "model" } }`) · API Key → 키체인 `deepassist.apiKeys`(`{ "<providerId>": "…" }`). **Base URL은 클라가 갖지 않는다**(출처는 서버 `.env` 하나).
- 모델 칸의 형태(드롭다운 / 텍스트)는 서버의 `providers[].models`가 정하고(ADR-0006) 제어 세션의 `session_init`마다 서버 `default_model`로 되돌아간다(그 밖의 탭은 프로바이더 메타가 달라졌을 때만) — 고른 값이 목록에 있으면 유지한다.
- **문서 RAG용 키만 예외 — 별도 필드 `provider_config.rag_api_key`**(`ws-client.ts` `ragApiKey`: 현재 프로바이더 키, 없으면 저장된 키 중 하나, ADR-0016). ⚠ **`api_key`에 섞지 않는다**
  (vLLM에 OpenAI 키가 나간다). 고정 `test/ws-rag-api-key.test.js` ↔ 서버 `tests/test_knowledge_api_key.py`.

### ⚠ API Key는 `settings.json`에 쓰지 않는다

`util/credential-store.ts`(OS 키체인 = SecretStorage)가 **유일한 보관소**다.

- `gtas.apiKey` · `cfg.update('apiKey', …)`를 되살리지 않는다(Settings Sync로 올라간다). **키는 프로바이더별이다**(하나로 되돌리면 OpenAI 키가 사내 vLLM으로 나간다, ADR-0002).
- ⚠ **설정 실효값은 `util/effective-settings.ts`의 `EffectiveSettings` 하나가 정한다** — `sendPrompt`에서 `getConfiguration('gtas')`를 직접 읽지 않는다.
- ⚠ 자격증명 저장 · 읽기 실패를 삼키지 않는다. "저장됨"은 실제 쓰기 성공(`persist_result`) 뒤에만 띄운다.

## E. 빌드와 배포 (`build_client.sh` · `src/update/`)

### 빌드

```bash
./build_client.sh                # .vsix + dist/client 게시 → 기존 사용자에게 업데이트 알림 (ADR-0008)
./build_client.sh --no-publish   # 게시 없이 vsix만
```

- ⚠ **게시가 기본 동작이다** — 그 서버 사용자 전원에게 알림이 나간다. 테스트 게시: [`docs/ops/client-update-test.html`](../docs/ops/client-update-test.html).
- ⚠ **게시 순서 · 원자성이 계약이다**(`PUBLISH-BEGIN~END`, `tests/test_client_publish.py`). **패키징이 실패하면 멈추고 방금 만든 그 버전만 게시한다**(`PACKAGE-BEGIN~END`, `tests/test_client_package.py`).
- ⚠ **vsix에는 코드 · 아이콘과 확장 루트의 `README.md`만 싣는다**(`test/vsix-contents.test.js`). `.vscodeignore`는 빼는 목록이라 새 파일은 기본으로 실린다 — 실어야 할 새 코드 파일은 그 테스트의
  `ALLOWED`에 올린다. README는 사용자 PC로 가므로 내부 정보를 적지 않는다.

### ⚠ `package.json`의 `version`은 배포 조건이다 (`src/update/`)

서버가 게시한 vsix 버전이 설치본보다 **높을 때만** 알림이 간다(`session_init.client_update`). 올리지 않으면 **아무에게도 전달되지 않는다.** VSCode도 같은 버전 vsix를 업데이트로 보지 않는다.

- **확장의 동작을 바꾸면 version을 올린다**(루트 확산 표 서두의 공통 규칙 ② · `features.ts` 플래그 포함).
- ⚠ **두 version은 한 세트다** — 같은 커밋에서 서버 `deepassist/__init__.py`의 `__version__`도 같은 번호로(`tests/test_version_alignment.py`).
- 알림 · 내려받기 검증 · 설치 경로(내장 → CLI → 수동) · `gtas.autoUpdate` · CLI 설치 대상 → [`src/update/CLAUDE.md`](src/update/CLAUDE.md). 실측 `tools/harness/vscode_upgrade_e2e.py`.

### ⚠ 기본 서버 주소는 빌드 시점에 주입된다 — 소스에 하드코딩하지 말 것

`.env(.sample)`의 `GTAS_SERVER_URL` → `build_client.sh` → esbuild `define` `__DEFAULT_SERVER_URL__` → `extension.ts`(`/ws` 접미사는 여기서 한 번만 정규화).

- 런타임 우선순위: `gtas.serverUrl` > 클라 환경변수 `GTAS_SERVER_URL` > 빌드 주입값. 빌드 때는 **셸의 값이 `.env`보다 우선한다.** `.env.sample`의 값이 현재 배포 서버 주소다.
- ⚠ **값이 비거나 자리표시자(`<...>`)면 게시를 거부한다**(`--no-publish`는 통과, `--allow-no-url`로만 강행). 판정 SSOT `URLGUARD-BEGIN~END`, 자리표시자 판정 `URLPLACEHOLDER-BEGIN~END`는 `esbuild.js`와
  **한 쌍**이다(`tests/test_client_url_guard.py`).
- ⚠ `gtas.serverUrl`에 값이 있으면 재빌드가 무력해진다 — `activate`가 남기는 **실효 주소와 출처**(`serverUrlSource`)를 지우지 않는다.

## 자주 하는 작업

- 확장을 바꾸면 version을 올린다("`version`은 배포 조건"). 설치 뒤 **Reload Window**가 필요할 수 있다(webview 캐시).
- `agent_complete` 뒤 `git.refresh`를 부르지 않는다(git 저장소가 없는 워크스페이스에서 Git 확장이 알림을 띄운다).
- 워크스페이스에 `status_log_*.txt`류 상태 파일을 만들지 않는다. 상태 로그는 OutputChannel에만 쓴다.

## 검증

```bash
npm test                   # 클라 계약 테스트 (node --test + jsdom, 네트워크·VSCode 불필요)
npm run check-types        # tsc --noEmit
```

⚠ 렌더를 바꾸면 **음성 대조**로 판별력을 확인한다([`docs/concepts/webview-render-testing.html`](../docs/concepts/webview-render-testing.html)). 기능별 고정 테스트는 각 절과 자식 `CLAUDE.md` 끝에 있다.
공통 렌더 · 설정 · sanitize 테스트의 대상과 **하네스의 함정**(vscode 스텁 채우는 순서 · `console.log` · jsdom realm · root 실행의 1건 실패 등)은 [`test/CLAUDE.md`](test/CLAUDE.md) — 테스트를 쓰거나 고칠 때 읽는다.
