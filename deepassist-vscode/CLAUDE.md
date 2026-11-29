# 모듈: vscode-client (`deepassist-vscode/`)

> 세션 스코프 컨텍스트다. 전체 지도는 [`docs/module-map.md`](../docs/module-map.md), 파급 규칙은 루트 [`CLAUDE.md`](../CLAUDE.md) "변경 시 확산" 표에 있다.
> 동작 원리와 설계 결정 번호(D·E·S·V)는 파일 머리말·JSDoc에 있고, 여기에는 **지켜야 할 규칙**만 적는다.
> 사고 경위는 [`memory/trouble_shootings/vscode-client.md`](../memory/trouble_shootings/vscode-client.md)에 있다. 규칙 끝의 날짜는 그 사고의 시점이다.

## ⚠ 수정 전 계약 먼저 확인

이 모듈의 존재 이유는 **서버와의 계약**이다. 내부 로직을 바꾸기 전에 서버 `protocol.py`·`CLIENT_TOOL_NAME`과의 호환부터 확인한다.
명령·뷰·설정 ID는 `gtas.*`로 남아 있고 표시 이름만 DeepAssist다.

## 책임

- `src/connection/` — `ws-client.ts`(서버 WS), `auth.ts`. 서버는 `ws://<서버-IP>:8000`이다(localhost 아님).
- `src/executor/` — `tool-executor.ts`(위임 도구를 **자기 OS에서 native 실행**), `shell-detector.ts`, `dangerous-commands.ts`(위험 명령 차단은 **클라 책임**).
- `src/providers/` — chat·settings·status UI. `webview/`는 순수 JS + 로컬 lib다. **채팅은 대화 세션마다 에디터 탭(`chat-panel.ts`) 하나(v1.4.0 — 대화 탭은 최대 10개, `src/session/`), 사이드바에는 Settings만 둔다.**
  Settings 뷰의 `retainContextWhenHidden: true`를 지우지 않는다(뷰를 panel·secondary sidebar로 옮길 때 잠시 hidden을 거쳐 webview가 재생성된다).
- `src/util/editor-target.ts` — **에디터에 파일을 여는 유일한 경로**(`showFile`·`showDiff`·`focusFileColumn`). ⚠ `vscode.window.showTextDocument`를 직접 부르지 않는다(수정 파일이 채팅 탭을 덮는다).
  채팅 탭이 닫혀 있으면 `fileColumn()`이 `undefined`다. 설계: [`docs/design/chat-surface-placement.html`](../docs/design/chat-surface-placement.html).
- `src/util/chat-group-lock.ts` — **우리 코드가 열지 않는 파일**(탐색기·LSP·다른 확장)이 채팅을 덮지 않게 채팅 그룹을 잠그고 푼다.

## 넘으면 안 되는 계약 (서버와의 seam)

- **와이어 필드명**은 서버 `deepassist/protocol.py`의 `MessageType`·payload 필드와 **완전히 일치**한다.
- **도구명**: 서버 `config.CLIENT_TOOL_NAME`이 보내는 `tool_name`(`Bash`/`Read`/…)을 `tool-executor`가 그대로 기대한다.
- 위임 도구 결과 형태(`output`·`success`·`side_effects.{modified_files,diffs,created_files}`)는 서버 `_delegate`가 파싱한다.
- 되돌리기는 `user_reject_change{files, reason}`, 취소는 `user_unreject_change{files}`(v1.2.7~)다. 서버가 연결 단위로 모아 **다음 턴**에 모델에게 전하고(`Session.note_change_feedback` ·
  `prompts.change_feedback_note`) 아직 전하지 않은 반대 동작과는 상쇄한다. ⚠ **둘 다 보낸다.** 취소를 빠뜨리면 모델이 사실과 다른 피드백을 받는다(`tests/test_change_feedback.py`).

- ⚠ 되돌리기 · 취소는 **다음 사용자 메시지까지 확장도 들고 있다가** 다시 이어지면 다시 보낸다(`ChatSession.resendFeedback`, v1.4.1) — 서버는 연결 단위로만 들어 끊기면 사라진다.
  복원이 끝난 뒤 · 자동 이어가기 **앞**이다. 같은 파일의 다른 턴이 아직 되돌려져 있으면 취소를 보내지 않는다(서버는 경로로만 세어 상쇄한다).

### ⚠ 불변식: 수정 파일 — 자동으로 열지 않고, 턴 단위로 되돌리고, 바뀌었으면 묻는다 (ADR-0019 · v1.4.1)

- ⚠ **에이전트가 고친 파일을 자동으로 열지 않는다.** 채팅 탭이 닫혀 있으면 사용자의 타이핑이 **에이전트의 파일에 들어갔고**(3/3회, 112자 전부), 열려 있으면 `preserveFocus`를 줘도
  편집기가 가려지며 유실됐다(4/4회). VSCode에 "뒤에서 열기" 옵션은 없다. 파일을 여는 길은 카드의 "열기" · "VSCode Diff"다.
- ⚠ **턴이 끝났다고 `focus()`하지 않는다** — `mayTakeFocus()`(webview)가 사용자가 이 채팅에 있을 때만 준다. 무조건 주던 종전에는 편집기 · 옆 채팅의 글자가 이 입력창으로 왔다.
- 되돌리기의 단위는 **턴의 묶음**(`executor/turn-changes.ts` `TurnChanges`, 세션마다 하나)이다. 확장이 턴을 닫는 통지(`agent_complete` · 끊김 · 잃은 턴) **앞에** `turn_changes{set, files}`를
  보내고 카드가 `set`으로 되돌린다. ⚠ 순서를 뒤집으면 카드에 `set`이 없어 버튼이 비활성이 된다.
- ⚠ **지금 파일이 그 턴 직후와 다르면 묻는다**(`ToolExecutor.revertChange` → `conflict`). 대조 없이 쓰는 경로를 만들지 말 것 — 앞 턴 · 사용자 · 이전 대화 · 다른 탭의 수정을 지웠다.
  비교는 **바이트**다. `before`의 `null`(파일이 없었다)과 빈 바이트(빈 파일)를 섞으면 빈 파일을 지운다.
- 🔄 · 기록에서 열기는 `clearChanges()`로 묶음을 버린다. 다시 로드한 창에는 묶음이 없다 — `change_sets{alive}`가 리플레이 **앞에** 가고 없는 묶음의 카드는 비활성이다.
- 끊긴 턴도 `markTurnInterrupted`가 카드를 그리고 `pendingDiffs` · `pendingChanges`를 비운다. ⚠ 버퍼의 diff 구간(`diffWindow`)도 끊김에서 끝난다 — 한쪽만 바꾸면 다시 연 탭이 갈린다.
- 비교 화면의 내용은 `util/change-docs.ts`의 읽기 전용 문서다. `untitled:`로 만들지 말 것(저장하지 않은 탭이 남는다).
- `fileColumn()`은 모든 그룹에 채팅이 있으면 **새 그룹**이다(종전의 "둘째 그룹"은 나란히 놓은 채팅을 덮었다).
- ⚠ `GetDiagnostics`를 모델에 노출하려면 먼저 문서를 열게 할 것 — 언어 서버가 아는 문서의 진단만 읽어, 자동 열기가 없는 지금은 방금 고친 파일이 "진단 없음"이 된다.
- 고정 `test/turn-changes.test.js` · `chat-file-cards.test.js` · `editor-target.test.js` · 실측 `tools/harness/vscode_editing_e2e.py`.

## A. 채팅 화면 (`providers/` · `webview/chat/`)

### ⚠ 불변식: 채팅 표면은 세션마다 하나, 대화의 사본은 버퍼 (`providers/`)

채팅은 **대화 세션마다 에디터 탭 하나**(`ChatPanelProvider`, v1.4.0 — ADR-0017이 E1 "표면은 하나"를 대체)다. 한 세션을 두 탭에 띄우지 않으므로
아래 리플레이·ready 규칙은 세션 안에서 그대로다. 탭은 X 한 번에 dispose되므로 대화의 사본은 확장의 `TranscriptBuffer`가 들고, 다시 열린 탭에 `ChatController`가 사본을 보낸 뒤
(`transcript_replay`) 도는 턴은 live로 잇는다.

**열기**
- **채팅을 여는 경로는 `ChatPanelProvider.reveal(session)` 하나다**(호출부는 `SessionManager.reveal()`을 부른다 — 끝내는 중인 세션은 끝나기를 기다린다). 사이드바 시절의 `gtas.chatView.focus`는 뷰가 없으면 조용히 무동작이다(`test/chat-surface.test.js`).
- ⚠ `reveal()`에 컬럼을 넘기지 않는다(이미 열린 패널이 부를 때마다 그 컬럼으로 옮겨진다).
- ⚠ **패널을 만들기 전에 탭 목록을 본다**(`editor-target.chatTabs()`). 복원된 webview 탭은 처음 보일 때까지 provider에 오지 않아 패널이 비어 있고, 그냥 만들면 탭이 둘이 된다(2026-09-27).
  그 탭을 닫고 같은 자리에 만들며, 닫기를 기다린 뒤 패널을 다시 확인한다. 탭이 여럿이면 어느 탭이 어느 세션의 것인지 탭 API로 알 수 없어 규칙을 나눈다
  (`_staleTabsFor` — ① 넘겨받지 못한 탭 하나 · 패널 없는 세션 하나면 종전대로 ② 제목이 같은 탭이 정확히 하나일 때만 ③ 아니면 그냥 만들고 겹친 탭은 복원 때 닫는다).
- ⚠ **복원 탭은 탭 키로 짝짓는다.** webview가 `tab_info.key`를 `vscode.setState`에 넣고 `deserializeWebviewPanel(panel, state)`가 그 키로 세션을 찾는다. 그 세션에 이미 패널이
  있으면 늦게 온 탭을 닫는다. 키 없는 탭(v1.3.x)은 패널 없는 세션이 하나뿐일 때만 붙인다.
- `deserializeWebviewPanel`은 `webview.options`를 다시 설정한다(reload 뒤 복원된 패널은 options가 휘발될 수 있다).

**ready와 리플레이**
- ⚠ **attach ≠ ready.** `_onWebviewReady`는 **스냅샷 → 리플레이 → 포커스 → 등록** 순이고 **사이에 `await`를 넣지 않는다**(live 메시지가 끼면 글자가 겹치거나 빠진다). 연결 상태는 리플레이 **뒤에** 보낸다.
- ⚠ **리플레이는 화면을 비우고 시작한다**(`handleTranscriptReplay`). 같은 webview가 ready를 또 보내면(Reload Webviews·창 옮기기) 대화가 두 번 보이고 같은 `call_id` 카드가 영영 돈다.
- ⚠ **재생은 항목 하나의 실패로 멈추지 않는다**(멈추면 그 뒤가 사라지고 탭을 열 때마다 되풀이된다). 실패 건수는 화면에 알린다.
- ⚠ **live와 리플레이는 같은 `dispatch()`·`beginTurn()`을 돈다.** `replayMode`가 가르는 곳은 설계 §06의 표가 전부다. 분기를 더하면 `test/chat-replay.test.js`의 **분할 동치**가 덮는지 확인한다.
- ⚠ **재생이 끝난 webview는 처음부터 열려 있던 webview와 같은 상태다.** "중간에 합류했다" 플래그를 두지 않는다.
- ⚠ **답을 받지 못한 요청 카드는 재생이 전부 끝난 뒤에 닫는다**(나중에 온 답 항목이 반영되게).

**버퍼**
- ⚠ **기록을 위해 live 메시지를 고치지 않는다.** `postMessage`는 받은 그대로 보낸다(수신 시각을 얹었다가 열어 둔 탭의 카운트다운이 확장 시계를 따랐다).
- ⚠ **채팅으로 가는 메시지 종류를 새로 만들면 `transcript-buffer.ts`의 분류표에 올린다.** 안 올리면 다시 연 탭에서만 안 보인다. 타임라인에 남는지·라이브 패널만 갱신하는지·스냅샷이 보내는지를 정한다.
- ⚠ **버퍼의 병합 규칙은 webview의 렌더 규칙을 따른다**(델타 병합 `block_id` · diff 중복 제거 `pendingDiffs` — 비우는 때는 `agent_complete`와 끊김). 한쪽만 고치면 화면이 갈린다.
- ⚠ **webview로 시각이 아니라 나이(`age`, ms)를 보낸다**(확장 호스트와 webview는 다른 머신일 수 있다: Remote-SSH·WSL). `at`은 시각을 포착하는 곳
  (`ProgressTracker.start`·`onToolCall`·`AgentsTracker.onActivity`·`TurnStatus.start`)에만 넘긴다.
- 버퍼를 디스크에 쓰는 경로는 **`ScreenPersister` 하나**다(`screen.json`=끝난 턴 · `screen-open.json`=열린 턴). 활성 대화는 서버가 동기화를 알릴 때만 생기므로, 동기화가 꺼져 있으면
  **윈도우 리로드에 대화가 사라진다.**
- ⚠ **재기동·복원은 `--extensionTestsPath`로 검증할 수 없다**(상태가 이어지지 않는데 자동 열기로 통과해 보인다). 일반 실행으로 확인한다(설계 §11).

**카드와 입력**
- ⚠ **webview sandbox에는 `window.prompt`가 없다**(즉시 `null`). 카드의 텍스트 입력은 `request_input{kind, requestId}` → 확장 `showInputBox` → `input_result{kind, requestId, cancelled}` 왕복이다.
  응답 전까지 카드 버튼을 잠그고 `cancelled`(ESC)면 버튼만 복원한다.
- ⚠ **승인·질문 카드의 클릭은 pending만 만들고 `approval_ack`/`clarification_ack{ok}`로 확정한다**(미연결에서 `send`가 조용히 실패하면 서버가 120초 뒤 자동 처리했다). `ok=false`면 재시도 가능으로 둔다.
- ⚠ **승인 카드의 문구는 요청의 종류를 따른다**(`approvalWording`, 2026-11-28). `tool_name`이 있으면 도구 승인이다 — 파일 줄은 서버의 `access`(read · write · exec · web)로
  "읽을 파일" · "찾을 위치" · "수정할 파일" · "대상"을 고르고(파일이 없으면 줄을 그리지 않는다), 거부는 "거부 ✋"(그 호출 하나를 거부할 뿐 턴은 이어진다 — "중단"이 아니다), 무응답은 "자동 거부",
  수정 요청은 "다른 지시…"다. `tool_name`이 없는 Plan Mode 카드는 종전 문구 그대로다. 고정 `test/chat-approval-gate.test.js` · 실측 V17.
- 답변 복사(`copyAgentMessage`)는 `ClipboardItem`으로 `text/plain`(마크다운)과 `text/html`(렌더)을 함께 쓰고, 미지원이면 `writeText`로 마크다운만 쓴다.

**채팅 그룹 잠금**(`util/chat-group-lock.ts`, 실측 2026-10-10 VSCode 1.137, 설계 §08) — 되돌리면 안 되는 것:
- `panel.active`를 믿지 않는다(`preserveFocus`로 만든 패널도 직후 true다).
- 비활성 그룹을 파일 URI로 가리키지 않는다(같은 파일이 다른 그룹에도 있으면 그쪽이 풀린다).
- `onDidDispose` 시점의 탭 목록으로 판단하지 않는다(빈 그룹에 focus를 보내면 그룹이 새로 생긴다). 목록이 따라잡기를 기다리고 `closeEmptyGroups`와 그룹 수로 가린다.
- 잠긴 그룹도 `viewColumn`을 명시하면 열리므로 `fileColumn()`의 채팅 컬럼 회피를 지우지 않는다.
- ⚠ **그룹 단위다**(M17, v1.4.0): 같은 그룹은 그 그룹에 채팅 탭이 있는 동안 한 번만 잠그고, 마지막 채팅 탭이 떠날 때 푼다. 패널 하나만 추적하던 종전 구현은 같은 그룹에 채팅 탭이
  남으면 "해제 보류" 뒤 추적을 비워 그룹이 잠긴 채 남았다(§10 #18).
- ⚠ **같은 그룹을 두 번 풀지 않는다**(`released`). VSCode는 탭 목록 변화를 패널 dispose보다 **먼저** 알릴 수 있고, 그러면 목록 관찰과 dispose 처리가 같은 그룹을 각자 풀었다 —
  둘째 해제는 그 사이 사용자가 직접 잠근 그룹을 푼다(2026-11-27 실제 VSCode 1.148에서 발견. 단위 테스트의 가짜 워크벤치는 dispose를 먼저 줬다). 다시 잠글 때 표시를 지운다.
- 고정 `test/chat-group-lock.test.js`. 단위 테스트가 보는 것은 **우리가 무엇을 부르는가**까지다.

**남겨 둔 것**
- `session_init.apps`는 서버가 보내지 않는다(전신 g-tas의 개념). `renderAppSwitcher`는 목록이 비면 영역을 접는다. "앱 정보 없음" 안내를 되살리지 않는다.
- `progress.js`의 `_renderToolTimeline()`은 `render()`에서 부르지 않지만 함수와 `state.toolEntries` 수집을 남긴다(인라인 카드가 깨지면 한 줄로 복구). 되돌릴 일이 없으면 둘을 함께 지운다.

### ⚠ 불변식: 읽는 사람의 화면 — 끌어내리지 않고, 지우지 않고, 묻히지 않게 (v1.4.2)

- ⚠ **`scrollToBottom()`은 사용자가 위로 올려 읽는 중이면 내리지 않는다.** 새 내용이 오면 `#jump-latest`("↓ 새 내용", 응답을 기다리는 카드가 있으면 "↓ 응답을 기다립니다")를 띄운다.
  내가 보낸 메시지 · 추가 지시 · 재생 끝에만 `force`다. ⚠ 판정은 "맨 아래인가"가 아니라 **"우리가 놓은 위치보다 위로 갔는가"**다 — 우리 스크롤의 이벤트는 다음 내용이 붙은 뒤에 온다.
  새 호출부에서 `force`를 주지 말 것(델타마다 끌려 내려간다). 버튼 줄의 높이는 0이다(목록의 크기가 바뀌면 읽던 위치가 흔들린다).
- ⚠ **사용자가 친 글은 `renderUser`로 그린다**(`mdInto(el, text, renderUser)`) — 원시 HTML을 글자로 둔다. `marked.use`로 하지 말 것(전역이라 답변까지 바뀐다).
  답변(`render`)은 **아는 이름만 태그로** 읽는다(`HTML_TAGS`) — 모르는 이름(`vector<int>` · `<T>` · `<branch-name>`)과 대문자로 시작하는 이름(`List<Button>`)은 글자다. `<think>` · `<thinking>`은
  종전대로 태그만 지운다(서버 `reasoning.py` `_OPEN_TAGS`와 같은 이름 — 한쪽에 더하면 다른 쪽도). ⚠ 태그로 읽은 것도 글자로 둔 것도 **마지막은 언제나 DOMPurify**다 — 순서를 바꾸거나
  건너뛰는 길을 만들지 말 것. `HTML_TAGS`에서 위험한 이름(`script` · `iframe` …)을 빼도 글자가 될 뿐이지만, 지금처럼 지우는 편이 읽기 좋다.
- ⚠ **버튼 글자색은 `var(--da-button-fg, var(--vscode-button-foreground…))`, 코드 글자색은 `var(--da-code-fg, …)`** — 테마의 짝이 3:1에 못 미칠 때만 `webview/shared/contrast.js`가 값을 준다.
  모든 테마에 다른 색을 주지 말 것(첫 구현이 Solarized Light의 코드를 6.6 → 3.8로 낮췄다). 두 webview가 모두 싣는다.
- `gtas.switchApp`은 `gtas.appsAvailable`일 때만 명령 팔레트에 있다(`SessionManager.sessionInit`이 `session_init.apps`로 정한다 — DeepAssist는 보내지 않는다).
- 고정 `test/chat-scroll.test.js` · `theme-contrast.test.js` · `markdown-sanitize.test.js` · `screen-persister.test.js` · 실측 `tools/harness/vscode_editing_e2e.py`(T).

### ⚠ 불변식: 대화 탭 — 탭마다 대화 하나 · WS 연결 하나 (`src/session/` · ADR-0017 · v1.4.0)

설계: [`docs/design/multi-session-tabs.html`](../docs/design/multi-session-tabs.html). 롤백은 `features.MULTI_TAB_ENABLED = false`(상한 1 · 버튼 숨김 · 탭 닫기 현행 · 보존 기본값 종전).
- **연결별 배선은 `session/chat-session.ts`(`ChatSession`)에 있다**(v1.3.x의 `extension.ts`에서 옮겼다). 배선 순서 불변식은 그대로다 — `onSessionInit`은 webview 전, `onConnection`은 실행 표시를
  내리기 전이고 **자기 세션의** 실행 여부를 넘긴다(상태바 전체를 넘기면 다른 탭의 실행이 이 탭의 "끊김으로 중단"을 적는다). ⚠ `agent_complete`는 실행 표시를 내리고 `onTurnCompleted`를
  부른 **뒤에** 컨트롤러에 넘긴다(C8 — 컨트롤러가 보류 지시를 새 턴으로 보내면 그 턴이 "끝난 턴"으로 적혔다). 업데이트 알림의 턴 종료 통지는 컨트롤러 뒤다. 고정 `test/chat-session-isolation.test.js`.
- ⚠ **세션 단위로 둔다 — 공유하지 말 것**: `WSClient` · `ChatController`(+버퍼) · `SdkTranscriptSync`(자기 포인터 칸) · `ScreenPersister` · `ToolExecutor`(공유하면 한 탭의 끊김이 다른 탭의 Bash를
  죽이고 되돌리기 기준이 섞인다) · `SkillsState`(서버 사본이 연결마다) · 실행 중 표시(상태바 슬롯) · 이미지 광고. 창이 공유하는 것: 저장소 · 자격증명 · 설정 · 신원(한 번 조회해 모든 소켓에) ·
  로거(탭이 여럿이면 `[탭 n]` 접두) · 상태바 · 업데이트 알림 · 설정 패널 · 입력 기록 · `SkillActions`(폴더 변경 → 모든 세션 동기화 예약).
- **제어 세션**(가장 오래 산 세션)의 연결만 설정 패널(연결 테스트 · 스킬 상태)과 보존 정리 · 모두 삭제가 쓴다. ⚠ 지정한 제어 세션은 **끝날 때까지** 바꾸지 않고(끝내는 중에도 아직 연결돼 있다),
  승계 때는 **끝내는 중이 아닌** 가장 오래된 세션을 고른다(`control` — `sessions[0]`으로 되돌리면 탭을 모두 닫을 때 곧 끝날 세션을 연결한다, 2026-11-27). ⚠ **제어 세션은 언제나 연결돼 있어야 한다** — 탭이 열리면 제어 세션도
  연결하고(`onOpened`), 승계 때 새 제어 세션을 연결한다(`resyncControl` — 휴면이었을 수 있다). 기록 목록 · 판정은 제어 세션이 복원 중이면 다른 세션에게 맡긴다(`librarian`). ⚠ 다른 세션의 `session_init`은 프로바이더 메타가 바뀌었을 때만 설정 패널에
  넘긴다(`_resetModelsToServerDefaults`가 새 탭마다 직접 입력한 모델 칸을 되돌린다). 제어 세션이 끝나면 다음으로 오래된 세션이 물려받고 패널을 다시 맞춘다.
- **상한은 살아 있는 세션 수**(`MAX_CHAT_SESSIONS` 10, 탭이 아니다). 넘으면 열지 않고 `tab_notice`(입력창 위 한 줄, 대화에 남기지 않는다).
- ⚠ **헤더에 버튼을 더하면 사이드바 폭(약 210px)에서 넘치는지 본다.** ＋ 새 탭 · 기록 버튼이 늘어 헤더 한 줄이 220px가 됐고 채팅 화면이 가로로 스크롤됐다(2026-11-27).
  `.header-row` · `.header-actions`는 줄바꿈한다 — `nowrap`으로 되돌리지 않는다(`vscode_image_e2e.py`의 사이드바 폭 시나리오가 잰다).
- **탭을 닫으면 분리다. 끝낼 수 있으면 끝낸다**(`SessionManager.endBlocker`): 탭 없음 · 실행 중 아님 · 복원/전환 중 아님 · 보낸 턴 없음 또는 기록에서 다시 열 수 있음(서버 능력은 제어 세션에게
  묻는다 — 휴면 세션은 모른다) · 세션 둘 이상. ⚠ **전환 표시는 "다음 `session_init`을 기다린다"일 뿐이다** — 스스로 다시 붙지 않는 세션(`wontReconnect` — 재연결 정지 · 거절 4401)에서는 막지 않는다
  (막으면 영영 끝나지 않는다, 2026-11-28 실제 VSCode V9). 🔄의 로컬 단계(`isRefreshing`)는 언제나 막는다. 서버 거절도 판정 계기다(`connectionChanged`).
  ⚠ **끝내는 절차의 순서가 계약이다**: `waitForCommit` → 다시 열 수 있는지 재확인 → `screenPersister.flush` → **탭 · 실행 · 복원 · 새로고침 재확인과 `onRefresh('keep')`(되돌릴 수 없는 단계)를 `await` 없이 붙여서**
  (모든 세션 — 보낸 턴이 없어도, 2026-11-28) → `screenPersister.dispose` + `whenIdle` → `cancelAll` → `WSClient.dispose()`(그 뒤 연결 시도 무시 — 정지 안내의 "재연결"이 끝낸 세션을 되살리지 않게) → 목록 저장 → 승계.
  보관한 뒤(`ending`)에 그 세션의 복원 탭이 오면 붙이지 않고 닫은 뒤 끝나면 그 대화를 다시 연다(`reopenEnding` · `ChatPanelProvider.deserializeWebviewPanel`). VSCode 1.148의 "닫은 편집기 다시 열기"는
  채팅 탭을 되살리지 않아 지금은 그 틈에 오는 탭이 없다(V8 감시 — 되살리기 시작하면 끝난 세션 키도 다뤄야 한다). 판정은 세션마다 한 줄(`evaluations`)이다.
  ⚠ **판정 계기를 빼지 말 것**: 탭 닫힘 · 턴 종료 · **그 턴의 commit 도착**(`commitReceived` — 서버는 턴 종료 통지 뒤에 commit을 보낸다. 턴 종료 때 본 "다시 열 수 있는가"는
  직전 commit의 값이다) · **어느 세션이든 `session_init`**(전환 표시가 풀린다) · 복원 종료 · 재연결 정지 · 세션 수 변화. 계기가 빠지면 그 세션은 다른 계기가 올 때까지 연결과
  상한 한 칸을 쥐고 남는다(2026-11-27).
  ⚠ **끝내는 중인 대화 id는 절차를 시작할 때 쥔다**(`closingIds`) — 절차 중의 `onRefresh('keep')`가 세션의 대화를 비우므로 세션만 보면 잠금을 풀 때까지 그 대화가 "다른 창"으로 보이고 열기가 기다리지 않는다.
  끝내기를 되돌리면 다른 분리 세션을 다시 본다(`evaluateOthers`). 종료가 시작되면 새 연결도 새 끝내기도 시작하지 않는다(`shuttingDown`).
  보지 않고 닫은 복원 탭은 `onClosed`가 오지 않으므로 넘겨받지 못한 채팅 탭이 남지 않았을 때만 분리로 본다(`reconcileOrphans`). ⚠ 만드는 중인 세션(`settingUp`)과 제목이 같은
  넘겨받지 못한 탭이 남은 세션(`mayHaveRestoredTab`)은 건너뛴다. 확장 종료가 시작된 뒤의 탭 닫힘은 수명에 반영하지 않는다(`shuttingDown`).
- **기록 패널 메시지는 대화가 아니다** — `tab_info` · `tab_notice` · `history_list` · `history_result` · `history_changed` · `history_show`는 `sendOutOfBand`로 보내고 버퍼에 남기지 않는다
  (분류표 `OUT_OF_BAND_TYPES`, 기록하면 다시 연 탭이 옛 목록을 재생한다). 같은 창의 다른 탭이 쥔 대화는 "다른 창"이 아니라 "열림"이다(잠금 주인이 인스턴스마다 다르다).
  다시 열기는 기존 경로 — 새 탭은 연결 **전에** `seedCaps` → `switchTo` → `replaceScreen` → 연결, 빈 탭은 목록 전환. 이름 바꾸기 · 보관 설정/해제(`history_keep`)는 그 대화를 쥔 세션의 큐로.
  열린 대화는 지우지 않는다. 보관한 대화도 직접 지울 수 있다(확인 줄이 알린다). 패널은 열 때 옛 목록을 먼저 그리고 새 목록을 요청한다 — 하네스는 기대한 목록이 올 때까지 기다린다(V10).
- **재시작**: `gtas.chat.openTabs`(탭 키 · 대화 · 분리 여부, `open-tabs.ts`). 제어 세션만 곧바로 연결하고 나머지는 탭이 보일 때(M15). 분리 항목은 버리고 대화를 closed/archived로 남긴다.
  ⚠ **항목이 전부 분리였고 세션이 하나도 안 남으면 분리 항목이어도 앞에서부터 대화를 되찾는다** — 탭을 하나만 쓰는 사용자가 탭을 닫아 둔 채 재시작해도 v1.3.x처럼 대화가 돌아온다(전부 버리면 재시작마다
  기록으로 밀려난다, 2026-11-27 회귀). 열린 항목이 하나라도 있으면(빈 탭이어도) 그 탭이 우선이다 — 분리 항목을 되찾으면 복원된 그 탭이 짝을 잃고 닫혔다(2026-11-27).
  옛 키가 첫 항목과 다르면 그 사이 구버전이 쓴 것이다 — 옛 키의 대화를 첫 항목으로 삼는다(`OpenTabs.load`). 키가 있는데 맞는 세션이 없는 복원 탭은 닫는다(키 없는 v1.3.x 탭만 남은 세션 하나에 붙인다).
- 자동 재연결 정지 안내는 관리자가 **장애마다 한 번** 띄운다(`WSClient.onReconnectHalted` — 콜백이 없으면 종전대로 클라가 띄운다). "한 번"은 이미 멈춘 다른 세션이 있는가로
  가른다(토스트가 닫혔는지로 가르면 닫지 않은 토스트가 그 뒤의 안내를 모두 막는다).
- ⚠ **webview 스크립트 토큰(`{{HISTORY_JS}}` 등)을 더하면 치환하는 곳을 전부 고친다**: `chat-panel.ts` `_loadHtml`(설정 패널과 함께 쓰면 `settings-view.ts`도) · 하네스 `tools/harness/lost_turn_e2e_client.js` `buildPage` ·
  `webview_chromium.py` `build_page` · `test/helpers/chat-dom.js`(2026-11-27 — 하네스 하나가 시작도 못 했다).
- 고정 `test/session-manager.test.js`(실물 관리자 · 세션 · 가짜 소켓 — 끝내는 조건 · 기록 · 재시작) · `chat-history-panel.test.js` · `open-tabs.test.js` · `multi-tab-flag.test.js` ·
  `chat-surface.test.js` · `chat-group-lock.test.js`. 실측 `tools/harness/multi_tab_e2e.py`(실제 서버 + 실제 세션 코드) · `multi_tab_ui_e2e.py`(+ 실제 `ChatPanelProvider` ·
  실제 Chromium의 실제 webview, VSCode 워크벤치는 흉내) · `vscode_multi_tab_e2e.py`(실제 VSCode — Linux 1.148 54/54, 2026-11-27. `xvfb-run` · 비root로 띄운다. `--only V8`(닫은 탭 다시 열기 감시) · `--only V9`(하네스가 서버를 내렸다 올린다 — 재연결 정지) · `V10`(기록 한도) · `V11`(Move Editor into Right/Left Group · Group Below/Above ·
2×2 · Split Editor Right) · `V12`(2×3 · 3×2 · 3×3 격자 · Join All · 3×3 재시작) · `V13`(마우스로 탭 끌기 · 새 창으로 떼어내기 — ⚠ 끌기는 `xdotool`의 실제 X 마우스로, Playwright 합성 마우스로는 탭 드래그가 시작되지 않는다)
· `V14`(실제 한글 IME — `tools/harness/run_ime.sh`가 ibus-hangul을 켜고 `xdotool`이 실제 키를 넣는다. Playwright 키 입력은 OS 입력기를 거치지 않는다)
· `V17`(승인 카드 — 하네스가 서버를 `DEEPASSIST_APPROVAL_TOOLS=read,write,bash,edit,web_search,web_fetch`로 띄우고 실제 webview 카드에서 승인 · 거절, 문구(읽을 파일 · 수정할 파일 · bash · 웹은 파일 줄 없음 — 웹은 요약에 검색어 · URL)와 실행 여부(write · bash · edit는 워크스페이스에 남은 흔적 · 웹은 도구 카드 — 이 컨테이너에서는 외부망이 막혀 실패 카드다), 59/59 · 수정 전 서버에서는 카드가 오지 않는다)
· `V16`(같은 작업 공간의 두 창 — "Duplicate As Workspace in New Window", 창마다 확장 호스트 · 같은 기록 저장소: 탭 셋씩 동시 턴 · 다른 창의 대화는 "다른 창에서 쓰는 중" · 닫으면 넘겨받기 · 창을 닫으면 잠금만 풀린다 30/30).
여러 확장 호스트(사용자 N × 탭 M)의 동시 접속은 `tools/harness/multi_tab_concurrency.py`가 잰다(실제 세션 코드 · 실제 서버). ⚠ 구동기가 webview 대신 `user_message`를 넣을 때는 webview의 전송 규칙(마지막 `connection_state`가 연결됨 · `session_ready` · 복원 중 아님)을 지킨다 —
컨트롤러는 막지 않고 webview가 막는다. 안 지키면 기록에서 연 새 탭이 `session_init` 전에 보내 서버가 복원을 `late`로 거절하는 **하네스가 만든** 실패가 난다(2026-11-28). ⚠ 명령은 팔레트에서 **제목이 정확히 같은 행**을 누른다(`runExact`). ⚠ 격자는 윗줄의 열을 먼저 모두 만든 뒤
열마다 아래로 나눈다 — 열이 하나일 때 아래로 나누면 VSCode가 전체 폭의 행을 만든다(2026-11-28).
⚠ 하네스는 시작할 때 **작업 트리 소스로 다시 빌드한다** — 음성 대조는 dist가 아니라 소스를 되돌린 채로 돌린다(2026-11-28, 첫 대조가 수정본으로 돌았다). ⚠ 드라이버는 탭을 **가운데 클릭**으로 닫는다 — 팔레트의 "View: Close Editor"는 채팅 탭을 모두 닫았다. Windows · macOS · Remote-SSH는 재지 않았다). ⚠ 테스트에서 디스크 작업을 이벤트 루프 틱 수로 기다리지 않는다 —
  부하에서 실패한다(2026-11-27, 병렬 6회 중 5회). 프레임 대기(`until`)나 반환 Promise로 기다린다.

### ⚠ 불변식: 실행 중 표시 — "지금 무엇을 하는가"는 `TurnStatus` 하나가 정한다 (`webview/chat/progress.js` · v1.2.6)

사용자는 채팅만 보고 **일하는 중인지, 무엇을 하는지, 어떻게 끝났는지** 알아야 한다(2026-11-05). 표면은 입력창 위 상태 줄(`#turn-status`, 모드 무관), 진행 패널 아바타(에이전트 모드), 턴 끝 줄(`.turn-end`)이다.

- ⚠ **판단은 클라가 실제로 받은 프레임으로만 한다**: 실행 중 도구(`call_id` 짝), 실행 중 서브에이전트, 보이는 `status_update.message`, 마지막 텍스트의 채널. 서버가 보내지 않는 값
  (`activity`·`phase`·`turn`/`max_turns`·"LLM 응답 대기")을 기다리던 패널은 실행 내내 "🤖 대기 중"을 그렸다. 그래서 없앤 도구·LLM 횟수 칸과 턴 링을 되살리지 않는다.
- ⚠ 아바타는 스스로 판단하지 않고 `TurnStatus`의 결과를 `tracker.setActivity()`로 받는다. 두 표면이 다른 말을 하면 안 된다.
- ⚠ **병렬 서브에이전트의 도구는 누가 불렀는지 모른다**(서버 불변식 "멀티 에이전트"). 도구가 둘 이상이거나 서브에이전트가 돌면 이름이 아니라 **개수**로 말한다.
- ⚠ **서브에이전트의 `end`는 개수 말고는 아무것도 바꾸지 않는다.** 버퍼가 끝난 에이전트의 `agent_activity`(panelOnly)를 지우므로 다시 연 탭에서 그 전이가 사라진다(분할 동치가 잡았다).
- ⚠ **`status_update.transient: true`(지금 상태)는 상태 줄에만 보이고 타임라인에 남기지 않는다**(webview `case 'status_update'` · 버퍼 panelOnly, v1.2.10). 남기면 "서브에이전트 N개의 완료를
  기다리는 중"이 최종 답변 **아래**에 끝난 뒤에도 남았다(2026-11-10). `transient`가 없는 안내(재시도 등 일어난 일)는 종전대로 타임라인에 남긴다 — 서브에이전트가 돌면 상태 줄은 개수를
  말하므로 타임라인이 그 안내의 유일한 표면이다. 둘을 하나로 합치지 않는다(`test/turn-status.test.js`).
- `beginTurn`이 `turnStatus.start(at)`(재생 `history`는 건너뛴다), `restoreIdleState`가 `stop()`을 부른다. 숨길 때 문구도 비운다(안 비우면 다시 연 탭과 갈린다).
- 턴 끝 줄은 `handleAgentComplete`(`stopped` → 중지 · 이 턴에 `busy`가 아닌 `error` → 오류 · 그 밖 완료)와 `markTurnInterrupted`(연결 끊김)에서만 그린다. 시작 시각은 `beginTurn`이
  **재생 모드와 무관하게** 잡고 끝 시각은 그 항목의 도착 시각(`replayAt`, live면 지금)이라 재생해도 같은 시간이 적힌다. 새 메시지 종류가 아니므로 버퍼 분류표는 그대로다.
- ⚠ **상태 줄·패널이 나타나면 목록 높이가 준다.** 맨 아래에 붙어 있던 목록은 `pinBottomOnResize`(`ResizeObserver`)가 다시 붙이고, 판정은 **바뀌기 전 높이**로 한다(`scroll` 이벤트로는 놓친다).
  위로 올려 읽던 중이면 건드리지 않는다.
- ⚠ 1초 타이머는 **경과 시간 텍스트만** 고친다(스피너 노드를 다시 만들면 회전이 매초 튄다, 2026-09-01). `prefers-reduced-motion` 가드를 두지 않는다(tool-card와 같은 결정).
- 고정: `test/turn-status.test.js` · `test/chat-replay.test.js`(`look()`이 상태 줄까지 비교) · `test/progress-render.test.js`. 하네스 스텁 모드는 타이머 없는 `StubTurnStatus`다(`test/helpers/chat-dom.js`).

### ⚠ 불변식: 마크다운 본문은 `md-body`로만 넣는다 (`webview/chat/`)

`theme.css`의 전역 리셋이 `ul/ol` 들여쓰기를 지우므로 본문 타이포그래피는 `styles.css`의 **`.md-body` 규칙이 되살린다.** 클래스가 빠지면 마커가 말풍선 밖에 그려진다(`main.js` `mdInto` JSDoc, 2026-08-21).
- 마크다운은 **`mdInto(el, text)`로만** 넣는다. 템플릿 문자열이면 마크업에 `md-body`를 직접 쓴다(승인·질문 카드).
- ⚠ **CSS 선택자를 특정 컨테이너 클래스로 되돌리지 않는다.** 컨테이너는 개편마다 바뀐다(`0.1.36`의 `.message-content` → `.agent-seg`에서 불렛이 튀어나갔다). 클래스는 **렌더 지점에서** 찍는다.
- **좁은 폭 + 공백 없는 긴 토큰이 기본 시나리오다.** 새 표면에는 줄바꿈이나 말줄임을 함께 준다(`.chat-messages`가 `overflow-y: auto`라 넘친 글자는 가로 스크롤해야 보인다).

### ⚠ 불변식: 오류는 대화에 남긴다 — 토스트만으로 끝내지 말 것 (`extension.ts` · `webview/chat/`)

**서버 `error` 프레임은 채팅 타임라인에 렌더한다**(토스트만 띄우던 2026-09-03에는 원인을 받고도 "조용히 멈춤", 이어진 `busy`는 "무응답"으로 보였다).
- 경로는 둘 다 탄다: `extension.ts`가 `logger.log` + `chatController.postMessage(msg)`, webview가 `case 'error'` → `appendErrorCard()`.
- **토스트는 조치가 필요한 오류에만 띄운다.** `code === 'busy'`는 채팅 줄로 충분하다(연타하면 토스트가 쌓인다).
- **`code`를 함께 보인다**(`sdk_stream_broken`·`busy`·`llm_context_length_exceeded`…, 서버 로그와 대조할 유일한 키). 본문은 `mdInto()`로, 색은 **테마 변수만**(`--vscode-inputValidation-error*`).
- 서버측 계약: [`deepassist/CLAUDE.md`](../deepassist/CLAUDE.md) "오류는 사용자에게 도달해야 한다" · 판정: [`docs/observability/sdk-stream-broken.html`](../docs/observability/sdk-stream-broken.html).

### ⚠ 불변식: 스킬 — `/` 팝업 · 입력창 앞 칩 · 내 스킬 (`webview/chat/` · `src/skills/` · ADR-0014)

진입점은 채팅 입력창의 `/` **하나**다(드롭다운 기각). 설계: [`docs/design/skills-ui.html`](../docs/design/skills-ui.html) §07·§10.
- ⚠ **팝업은 서버 카탈로그(`session_init.skills`)만 그린다**(id 접두 `deepassist:`·`mine:`만). 칩 없이 친 `/code-review`는 평문으로 나간다(D14). `skills` 키가 **없으면 구 서버**라 팝업을 열지 않는다.
- ⚠ **키 처리 순서를 바꾸지 않는다**(`handleSkillKey`, 기존 Enter 경로 **앞**): 팝업 열림 + IME 조합 중이면 무동작 → 고를 행이 있으면 ↑↓·Enter·Tab·Esc → 팝업 닫힘 + 커서 맨 앞이면
  Backspace가 칩을 `/이름`으로 되돌린다. **빈 카탈로그는 Enter를 가로채지 않는다**(`test/chat-skill-popup.test.js`).
- ⚠ 칩은 **본문과 같은 규칙**으로 비운다(`submitPrompt`가 `true`일 때만, D5). 쓸 수 없는 칩(`chipAvailability`)으로는 보내지 않는다.
- ⚠ 말풍선 배지는 `.message-content`의 **형제**이고 **id 접두로만** 만든다(카탈로그를 보면 재생과 live가 갈린다).
- ⚠ 칩은 textarea 스크롤을 따라가고(`syncChipScroll`) 높이 재계산은 `resizeInput()` 하나다. 칩 폭은 `text-indent`로 첫 줄만 비운다. 측정 폭이 0이면 글자 수로 어림하는 분기는 jsdom용이라 지우지 않는다.
- placeholder는 `updatePlaceholder()`만 쓴다(첫 `applyMode` 전에는 index.html의 정적 문구). 턴 도중 게이트(`updatePopup` · 칩 Backspace 되돌리기)는 `turnRunning`도 본다.
- 확장은 `user_message.skill`을 **있을 때만** 싣고 **원본이 `auto`면 버린다**(자동 이어가기가 스킬을 다시 돌리면 위임 도구 부수효과가 반복된다). 설정 패널은 `skills_state`(보기 전용)를 받는다.
- 스킬 마켓 링크(v1.2.8): `session_init.config.skill_market_url` → `skillMarketUrl()`(http(s)만) → `skills_state.market` → 패널 `#skills-market`. ⚠ 클릭은 주소 없는 `skill_market_open`이고
  확장은 **보관한 주소만** `openExternal`로 연다(`test/settings-skills.test.js`).
- 설정 패널은 "서버가 내 스킬을 받지 않는다"를 따로 말하지 않는다(2026-11-06 사용자 요청). 꺼 둔 이유는 서버 `/api/health`의 `skills.user_skills_off_reason`에 있다.
- ⚠ 스킬 id 형식(`SKILL_ID_RE`)은 서버와 **복제**다(`tests/test_skill_id_pair.py`).

#### 내 스킬 — PC 폴더 원본 → 서버 세션 사본 (`src/skills/`)

원본은 확장 호스트 머신의 `gtas.skillsDir`(기본 `~/.deepassist/skills`) 아래 `<이름>/SKILL.md`이고, 원격 개발이면 원격 홈 기준이다. 설정은 **`scope: machine`**이다
(리포의 `.vscode/settings.json`이 리포 안 폴더를 가리키면 그 파일이 서버로 가고 삭제가 리포 안에서 돈다).
- ⚠ **원격 창에는 로컬 PC의 `gtas.skillsDir`가 새어 들어온다**(VSCode 1.137). `resolveSkillsDir`는 **이 호스트의 절대 경로가 아닌 값**을 버리고 기본 폴더로 간다(`skillsDirProblem`).
- ⚠ **서버가 광고할 때만 보낸다**(`session_init.config.user_skills === true`, 연결 단위, `SkillsState.onSessionInit`). 끊기면 `onConnection`이 내린다.
- ⚠ **가장 최근 읽기만 보낸다**(`SkillsState.gen`). 늦게 끝난 옛 읽기가 더 큰 seq로 보내면 서버가 옛 집합을 최신으로 받는다(`test/skill-sync.test.js`).
- ⚠ 컨트롤러의 `lastSkillsResult`는 **`session_init`에서 비운다**(안 비우면 재접속 뒤 이전 결과로 `mine:*` 칩이 잘못 살아난다, V18). 다시 연 탭에는 `session_init` **뒤에** 보낸다.
- ⚠ 사용자 스킬 규칙(`skill-rules.ts`)은 서버 `deepassist/skills.py`의 **사본**이다. 바꾸면 서버와 공용 말뭉치(`test/fixtures/skill-rules-corpus.json`)를 같은 커밋에서 고친다
  (`tests/test_skill_rules_pair.py` · `test/skill-rules.test.js`).
- ⚠ 새 스킬·편집은 `editor-target.showFile(uri, { preview: false })`로만 연다. 삭제는 모달 확인과 안전장치(`skill-folder.deleteSkill`)를 전부 통과할 때만 한다.
- 입구 셋은 같은 `SkillActions`를 쓴다: 명령 팔레트(`gtas.newSkill`·`gtas.importSkill`·`gtas.openSkillsFolder`), 설정 패널 버튼, `/` 팝업 바닥의 "＋ 새 스킬 만들기"(`skill_action`).
- 동기화는 와처(`RelativePattern(Uri, '**')`)와 저장 이벤트(`onDidSaveTextDocument`)로 건다. 워크스페이스 밖 와처는 macOS·Linux(Remote-SSH)에서만 발화를 확인했고(2026-10-11) **Windows는 미확인**이라
  저장 이벤트가 보강한다. ⚠ 저장 판정은 `isInsideDir`(`path.relative`)로 한다(문자열 접두 비교는 Windows의 소문자 드라이브 문자에 어긋난다).
- 템플릿의 `argument-hint` 값은 따옴표로 감싼다(맨 `[…]`은 YAML 배열이다).

#### IME 조합 중 Enter — 확정되면 보낸다 (`webview/chat/main.js` 입력창 · `history.js` 이름 편집, 2026-11-28)

조합 중 keydown Enter(`isComposing` 또는 keyCode 229)는 **그 자리에서 보내지도 버리지도 않고** 예약했다가 `compositionend`에서 보낸다(`enterAfterComposition`).
- 플랫폼마다 순서가 다르다: Windows 한국어 IME는 조합 중 Enter(229) → 확정으로 끝나고 Enter가 다시 오지 않는다 · macOS는 그 뒤 일반 Enter가 한 번 더 온다 · Linux ibus는 확정한 뒤 일반 Enter만 온다.
  그 자리에서 보내면 확정이 마지막 글자를 비운 입력창에 다시 넣었고("한글" 전송 + "글" 남음 · macOS는 그 "글"이 한 번 더 나갔다), 버리면 Windows에서 한 번 누른 Enter가 무시됐다(실행 중 추가 지시 · 이름 편집).
- ⚠ 한 번만 간다: macOS의 두 번째 Enter는 이미 빈 입력창을 만나 `send()`의 빈 입력 검사에서 끝난다. ⚠ 다른 키가 먼저 오면(조합이 Enter로 끝나지 않았다) 예약을 버린다 · blur도 버린다.
- `/` 팝업이 열려 있으면 종전대로 팝업이 먼저 받는다(조합 중 Enter 무동작, `handleSkillKey`).
- 고정 `test/chat-steer.test.js`(Windows · macOS 순서 · 실행 중 · 예약 버리기) · `test/chat-history-panel.test.js`(이름 편집). 실측 `tools/harness/vscode_multi_tab_e2e.py --only V15`
  (CDP `Input.imeSetComposition` · `insertText`로 실제 Blink 조합 경로에 두 순서를 넣는다 — 수정 전 13/16 · 수정 뒤 16/16) · `run_ime.sh --only V14`(Linux 실제 ibus-hangul).
  ⚠ Windows · macOS 실기기의 OS 입력기로는 재지 않았다 — 이벤트 순서를 실제 Chromium에 재생한 것이다.

#### 입력 기록 ↑↓ (`providers/prompt-history.ts` · `webview/chat/main.js` 입력 기록 절, v1.2.3~)

보낸 지시를 워크스페이스 단위로 최근 50개(`PROMPT_HISTORY_MAX`, SSOT) 남기고 빈 입력에서 ↑↓로 불러온다. 서버·프로토콜과 무관하다.
- ⚠ **저장은 확장의 `workspaceState`**(`gtas.promptHistory`)다(webview `getState()`는 탭을 닫으면, 대화 기록은 "새 대화"에서 사라진다). 원문이 로컬 상태 DB에 평문으로 남는다.
- ⚠ **기록은 컨트롤러가 수신 시점에 한다.** 자동 이어가기(`auto`)·다시 보내기(`settles`)는 뺀다. `prompt_history`는 대화 메시지가 아니라 **버퍼를 거치지 않고**(`_broadcast`) ready 때 따로 보낸다.
- ⚠ **키 순서는 `handleSkillKey` → `handleHistoryKey` → Enter다.** 여러 줄 편집을 뺏지 않는다: 입력이 비었거나 불러온 항목 그대로일 때, 아니면 커서가 맨 앞(↑)·맨 끝(↓)일 때만 동작하고,
  IME 조합 중·수식키·선택 영역이면 무동작이다.
- 탐색 중에는 입력창 아래 `#history-pos`에 `이전 지시 n/N`을 보인다(**1이 가장 최근**, ↑마다 커진다, v1.2.4). 표시는 `renderHistoryPos()`가 쓰고 `resetHistoryNav()`가 숨긴다.
- ⚠ **한 창의 모든 탭이 같은 목록을 본다**(v1.4.2) — `PromptHistory.onChange` 구독으로 보낸 탭과 무관하게 모두에 보낸다. 구독은 세션을 끝낼 때 푼다(`releasePromptHistory`).
  webview는 **탐색 중에 온 목록을 미뤘다가** 탐색이 끝나면 쓴다(곧바로 바꾸면 보던 위치와 초안을 잃는다). 같은 워크스페이스의 다른 창은 여전히 다시 열어야 보인다.
- 고정: `test/chat-prompt-history.test.js`.

### ⚠ 불변식: 실행 중 추가 지시 — 광고한 연결에서만 입력을 연다 (`webview/chat/` · `providers/` · ADR-0015)

턴이 도는 동안 보낸 글은 **진행 중 작업에 주는 지시**(`user_steer`, v1.2.0)다. 전달은 서버·CLI 큐가 하고 클라는 보내기·칩 상태·마감만 한다.
설계: [`docs/design/mid-turn-steering.html`](../docs/design/mid-turn-steering.html) §08·§09.
- ⚠ **광고(`session_init.config.steer === true`)가 있을 때만** `beginTurn`이 입력창을 열어 둔다. 없으면 종전대로 잠근다(`busy` 경로를 지우지 않는다). 롤백은 서버 `.env`의 `DEEPASSIST_STEER=0`이다.
- ⚠ 추가 지시는 새 말풍선이 아니라 **타임라인의 `.steer-seg`**다(말풍선을 세우면 `agent-current`가 그 위에 남아 이후 답변이 추가 지시보다 위에 쌓인다). 본문은 텍스트로 넣는다(`mdInto` 아님).
- ⚠ 확장의 `_sendSteer`는 `_sendUserPrompt`와 **다른 경로**다(턴 번호·자동 이어가기 횟수·첨부·상태바를 건드리지 않는다). `buffer.recordSteer`는 **열린 턴이 없으면 기록하지 않는다**
  (닫을 `agent_complete`가 없어 다시 연 탭이 영원히 실행 중이 된다). 열린 턴이 없으면 서버에 묻지 않고 `rejected: not_running`이다.
- ⚠ **상태는 앞으로만 간다**(§09). `agent_complete.steers`가 최종이고 늦게 온 `steer_status`는 종결된 칩을 바꾸지 않는다. 답을 못 받은 `sending` 칩은 턴 종료에서는 두고 끊김·새 세션에서는 닫는다(`closeOpenSteers`).
- ⚠ 닫힌 창에 온 것(`rejected: turn_ending`·`not_running`)을 **다시 보내는 주체는 확장 하나**다. 버퍼 `pendingSteers`로 판정해 열린 탭이 있으면 `steer_resend`(webview가 `submitPrompt`),
  없으면 확장이 직접(`direct`) 보낸다. 중지한 턴이면 보내지 않고, 모드는 **그 지시가 들어간 턴의 것**을 쓴다(`currentMode` 아님).
- ⚠ **종결된 칩의 처리 결과는 확장이 기록한다**(`steer_settled{ids, sent, how}`, 버퍼 TIMELINE). webview가 스스로 바꾸면 다시 연 탭에서 "다시 보내기"가 되살아났다(2026-10-12).
  webview는 다시 보내는 메시지에 `settles{ids, how}`를 싣고, 못 보냈으면 `steer_resend_failed`를 보낸다. 중복은 `resendInFlight`가 막는다.
- ⚠ 턴 도중 입력창이 열려 있으므로 `ta.disabled`만 보던 게이트는 `turnRunning`도 본다. `/`로 시작하는 본문은 보내지 않고 안내한다(D8). 칩이 있으면 거부, IME 조합 중 Enter는 **조합이 확정되면** 보낸다(아래 "IME 조합 중 Enter"),
  상한(`steer_limits`)은 보내기 전에 본다. 글은 언제나 입력창에 남는다(D15).
- `steer_status`는 분류표의 **TIMELINE**이다. `extension.ts`에 `on('steer_status')` 등록이 없으면 webview에 닿지 않는다. 토스트는 띄우지 않는다.
- 고정: `test/chat-steer.test.js` · `test/chat-controller.test.js` · `test/transcript-buffer.test.js` · `test/chat-replay.test.js` · `test/chat-steer-reopen.test.js`(실물 컨트롤러 ↔ 실물 webview).
  ⚠ IME·포커스·다중 창은 jsdom이 덮지 않으므로 운영 노브를 켜기 전에 켠 인스턴스로 확인한다(설계 §12).

## B. 연결과 세션 (`src/connection/` · `src/transcript/` · `util/`)

### ⚠ 불변식: 재연결 상태머신 (`ws-client.ts`)

서버 재시작·네트워크 절단은 **정상 시나리오**다. 고칠 때 전부 지킨다. 깨지면 "연결됨인데 쿼리가 안 나가는" 유령 상태가 된다(2026-07-30, [R1]~[R4]).

1. **소켓 콜백은 정체성부터 확인한다.** `onopen/onmessage/onclose/onerror`의 첫 줄은 `if (this.ws !== sock) return;`이다(버려진 소켓이 살아 있는 연결을 `connected=false`로 죽인다).
2. **소켓은 `closeSocket()`으로만 버린다**(방치된 소켓은 서버에 살아 있는 `Session`으로 남는다).
3. **동시 `connect()`를 만들지 않는다.** `connectPromise`로 단일화한다(재연결 타이머와 "재연결" 클릭은 반드시 겹친다). 대체된 시도는 `connectPromise`를 반드시 비운다(남기면 이후 `connect()`가
   모두 무응답). 해제는 자기 시도가 현역일 때만 한다.
4. **타이머 핸들을 덮어쓰지 않는다.** `scheduleReconnect()`는 `clearReconnectTimer()`로 시작한다(덮어쓰면 재연결 체인이 병렬 증식한다).
5. **송신 주기와 생존 판정 주기를 한 상수로 묶지 않는다.** `pingIntervalMs`(15s)·`livenessTickMs`(5s)·`deadAfterMs`(45s)는 별개다. 판정식만 보고 감지 시각을 말하면 틀린다(실측 50초).
6. **소켓은 옵션 없이 열지 않는다**: `handshakeTimeout`(없으면 업그레이드를 삼키는 프록시 뒤에서 영원히 대기), `perMessageDeflate`(`gtas.ws.perMessageDeflate` 노브, 원인 판별용).
7. **자동 재연결은 3회 연속 실패에서 멈춘다**(`maxAutoAttempts` → `autoReconnectHalted`). 다시 시작은 `manualReconnect()`뿐이다. ⚠ 60초 무한 폴링으로 되돌리지 않는다(접속 로그 도배, 2026-09-28).
   카운터는 **성공과 수동 재연결에서만** 0이 된다. **close `IDENTITY_REQUIRED_CLOSE_CODE`=4401(서버의 거절)은 실패가 아니라 답이다.** `rejected`만 세우고 재연결을 예약하지 않는다
   (서버 `ws/handler.py`와 한 세트, `tests/test_identity_gate.py`). 고정 `test/ws-reconnect.test.js`.

heartbeat는 **응답(`lastPongAt`)까지 확인**해야 half-open을 잡는다. 이 앱 ping은 keepalive 세 계층 중 하나다([`docs/concepts/websocket-keepalive-layers.html`](../docs/concepts/websocket-keepalive-layers.html)).

**끊기면 그 턴은 죽고, UI가 그 사실을 확정한다.** 서버는 끊기면 실행 태스크를 취소하므로 `agent_complete`도 `tool_call_update`도 오지 않는다.
- `webview/chat/main.js`의 `markTurnInterrupted()`가 도는 도구 카드를 실패로 마감하고 패널을 닫고 **대기 중 카드에 `resolved`를 붙여 카운트다운 tick까지 멈춘다**(버튼만 잠그면 "N초 뒤 자동 승인"을
  계속 약속한다). 재연결의 `session_init`을 기다리는 것으로 대신하지 않는다.
- `restoreIdleState()`는 `agent_complete` · `session_init` · 새로고침 · `markTurnInterrupted()` 넷에서 불린다.
- ⚠ **`agent_complete` 처리는 단계마다 격리하고 `restoreIdleState()`는 무슨 일이 있어도 부른다**(`handleAgentComplete` · `guarded`). 맨 끝에 한 번 두면 앞 단계의 예외가 상태 해제를 건너뛰어
  확장 버퍼만 턴을 닫고 webview는 `turnRunning=true`로 남는다 — 입력은 추가 지시로 나가 `not_running`으로 거절되고 중지는 서버가 유휴라 무동작인 막다른 길이다(2026-11-27). 예외는 `reportWebviewError`가
  `webview_error`로 확장 출력 채널에 올린다(삼키지 않는다). ⚠ payload가 없는 통지도 같다 — 격리 앞에서 `payload.stopped`를 읽으면 그 자리에서 던진다(2026-11-27 재검증에서 발견). `test/chat-lost-turn.test.js` · 실측 `tools/harness/lost_turn_e2e.py` s3(실제 Chromium · 1.3.0 `main.js` 음성 대조).
- ⚠ **서버가 `not_running`으로 거절했는데 그 지시가 이 창이 열어 둔 턴 안의 것이면 완료 통지를 잃은 것이다**(`ChatController._closeLostTurn`, 버퍼 `steerInOpenTurn`). 오류 카드 `turn_lost` + 합성
  `agent_complete`로 닫고 보류분은 다음 메시지로 보낸다. **우회다 — 첫 원인(완료 통지가 닿지 않은 이유)은 미확정**이라 로그(`완료 통지(agent_complete)를 받지 못한 것이다`)가 판별 수단이다.
  판정을 넓히지 않는다: 닫힌 턴에 대한 늦은 거절이나 확장이 스스로 돌려준 거절(`_sendSteer`)에 걸면 멀쩡한 턴을 닫는다. 합성 완료도 `onTurnLost`로 상태 표시줄·세션 기록 동기화를 정리해야 한다(`extension.ts`의
  `onTurnEnded`가 `agent_complete`와 공유).
- ⚠ **"서버에 실행 중인 턴이 있는가"는 서버에게 묻는다 — 시간으로 추정하지 않는다**(2026-11-27 재발, v1.3.2). 앱 ping은 `seq`를 싣고, 서버 pong은 `seq`를 돌려주며 `turn_running`을 싣는다
  (`handler.pong_payload`). `ws-client`는 ping을 보낼 때 **그때 열려 있던 턴**(`setTurnProbe`)을 기록하고, 짝지어진 pong을 `onServerTurnState({turn, running})`로 올린다. `ChatController.noteServerTurnState`가
  `running=false`이고 **그 턴이 지금도 열려 있을 때만** `_closeLostTurn`으로 닫는다(같은 WS는 순서를 보존하므로 정상이라면 `agent_complete`가 pong보다 먼저 와 턴이 닫혀 있다).
  - ⚠ **`turn_running`이 없는 pong(구 서버) · 번호 없음 · 모르는 번호 · 열린 턴 없이 보낸 ping의 답은 "모름"이다** — 아무것도 하지 않는다(`test/ws-turn-probe.test.js`).
  - ⚠ **"N초간 무응답"으로 닫지 않는다.** 느린 LLM과 구분되지 않는다. 서버가 "실행 중"이라 답하는 턴은 침묵이 길어도 **로그만** 남긴다(120초, 턴당 1회).
  - ⚠ **원문 프롬프트를 자동 재전송하지 않는다**(서버가 처리하고 통지만 잃었다면 위임 도구의 부수효과가 반복된다). 오류 카드에 원문을 보여 사용자가 판단하게 한다.
  - `session/chat-session.ts`의 배선 두 줄(`setTurnProbe` · `onServerTurnState`)과 `setTurnLostHandler(onTurnEnded)`는 `test/lost-turn-e2e.test.js`가 소스로 확인한다(v1.4.0 전에는 `extension.ts`). 고정 `test/ws-turn-probe.test.js` · `test/lost-turn-e2e.test.js`.
    실측 `tools/harness/lost_turn_e2e.py`(실제 서버 · 실제 Chromium webview · 손실 주입 프록시 — 재발 시나리오 · 오탐 스트레스 · 버전 조합).
- `sendPrompt`가 실패하면 컨트롤러는 `noteDisconnected` 뒤 `connected:false`인 `connection_state`를 한 번 보내 열린 턴을 마감시키고, 실제로 연결돼 있었으면 곧바로 실제 상태를 다시 보낸다.
  상태바 "실행 중"은 실제로 나간 턴에만 켠다.
- `send()`가 실패한 **`tool_result`는 버리지 않는다**(보관 후 재전송, 상한 20건 · TTL 120초). ⚠ **완화이지 해결이 아니다**(서버는 새 세션이라 부수효과만 흡수한다, ADR-0007).

### ⚠ 불변식: 세션 기록은 클라가 보존한다 (`src/transcript/`)

서버가 복제해 보내는 SDK 세션 기록(`sdk_transcript_append`·`commit`)을 **확장 전역 저장소**(`globalStorageUri/transcripts/`)에 둔다(워크스페이스에 두면 git 작업 트리를 오염시킨다).
설계: [`docs/design/client-owned-transcript.html`](../docs/design/client-owned-transcript.html)(Phase 1 동기화 · 2 복원 · 3 재시작 후 이어가기 · 4 대화 목록).

**저장(Phase 1)**
- ⚠ **줄은 불투명 문자열이다.** 받은 그대로 개행을 붙여 쓴다(`JSON.parse` 재직렬화는 바이트를 바꿔 복원 때 서버가 거절한다).
- ⚠ **"내 끝"은 파일 크기가 아니라 서버가 준 `next_offset`의 기록이다.** 조각 바이트 수가 오프셋 차이와 다르면 쓰지 않는다(`invalid`). 확인응답 전에 `meta.json`을 원자 교체로 먼저 쓴다.
- ⚠ **저장소 작업은 큐 하나로 한다**(`SdkTranscriptSync.enqueue`). 대화 생성이 큐에 있는 동안 온 턴 확정·commit·닫기·삭제는 **id를 큐 안에서 읽는다**(밖에서 읽으면 첫 턴이 빠지고,
  재접속이 생성보다 빠르면 대화를 통째로 지운다).
- ⚠ **턴 번호(`client_turn`)는 실제로 전송된 메시지에만 확정한다**(`WSClient.sendPrompt`가 성공 여부를 돌려준다). `busy` 거절은 번호를 무효로 한다.
- **보존 정책(D16 → M14, v1.4.0)**: 기본 켬(`gtas.transcript.enabled`) · 마지막 갱신부터 **30일**(`retentionDays`) · 총량 500MB(`maxTotalMb`) 초과 시 오래된 closed부터 · 새로고침한 대화는
  **기본 보관**(기록에서 다시 연다). 둘 다 다중 탭이 켜져 있고 사용자가 값을 정하지 않았을 때의 기본값이다(`extension.ts` `transcriptSetting` — 꺼지면 종전 3일 · 즉시 삭제) · 명령 `gtas.deleteTranscripts`
  (모든 탭의 대화를 지운다 — 다른 세션은 곧바로 `renewLease`로 디스크 연결을 끊는다). 지울 때는 `transcripts/` 바로 아래의 **uuid 이름 디렉토리만** 지운다.
- **기록 개수 한도 · 보관 표시(ADR-0018, 2026-11-28)**: 기록 패널에 오르는 대화(보낸 턴 있음) 가운데 **보관 표시(📌, meta `kept`)가 없는 것**이 `gtas.transcript.maxConversations`(다중 탭 기본 50 ·
  꺼지면 0=없음)를 넘으면 마지막 갱신이 오래된 **닫힌** 대화부터 지운다(`SdkTranscriptStore.pruneByCount`). ⚠ `active` 대화(창을 닫아 잠금이 풀린 열린 탭 · 다른 워크스페이스의 열린 탭)·
  잠금이 살아 있는 대화 · 정리하는 세션의 지금 대화는 **세되 지우지 않는다** — 잠금만 보면 닫혀 있던 워크스페이스의 탭이 빈 대화로 열린다(2026-11-28 독립 검토).
  때: 대화의 첫 턴이 끝날 때(`SessionManager.turnEnded`) · 기동 · 6시간마다. 보관한 대화는 기간 · 총량 정리도 건너뛰고 **총량에도 세지 않는다**(세면 보관분만으로 넘을 때
  보관하지 않은 기록을 전부 지웠다). 재시작의 `adopt`도 보관한 대화는 기간으로 빼지 않는다. ⚠ 보관 표시는 갱신 시각을 바꾸지 않는다(`update(…, { touch: false })`).
  ⚠ **지우기 전에 잠금을 쥐고 다시 센다**(두 창이 같은 순간 정리하면 드물게 하나 적게 남는다). ⚠ meta는 한 번만 읽는다 — 다시 셀 때는 이름 목록만(하나마다 전부 읽으면 300 → 50에 8.7초). ⚠ **`remove`는 디렉토리를 `.del-*`로 옮긴 뒤 지운다** — 제자리 재귀 삭제 중에
  다른 창이 그 안에 잠금 파일을 만들어 `ENOTEMPTY`로 실패했다(2026-11-28 실측). 끊겨 남은 `.del-*`는 `prune`이 치운다. 쥐는 도중 대화가 사라지면 `acquireLease`는 false다(예외가 아니다).

**재접속 복원(Phase 2, v1.0.33)** — 사용자 조작 없이 한다. `session_init.transcript.restore`를 보면 보존한 메인 기록을 `sdk_transcript_restore_*`로 올리고 `connection_state.restoring`으로 전송을 막는다.
- ⚠ `extension.ts`는 **`session_init`을 webview에 보내기 전에** `onSessionInit`을 부른다(뒤집히면 그 사이 메시지가 복원보다 먼저 나가 `late`).
- ⚠ **`onConnection`은 상태 표시줄보다 먼저** 부른다(늦으면 "실행 중에 끊겼다"(D17 ①)를 기록하지 못해 자동 이어가기가 영영 걸리지 않는다).
- ⚠ **연결된 뒤에도 `session_init` 전에는 보내지 않는다**(`connection_state.session_ready`). `ChatController`가 연결마다 `sessionReady`를 내리고 `session_init`에서 세운다.
- ⚠ **끊긴 동안 webview는 전송을 막고 입력을 보존한다**(D15, `send()`의 `serverConnected`). `session_init`도 연결됨으로 본다.
- ⚠ **복원 세대**(`restoreGen`): 뒤에 온 재접속·새로고침이 앞의 복원을 대신하고 대신된 복원은 결과를 버린다. 복원 결과를 기다리던 중 끊기면 대화를 닫지 않는다.
- **close 4409는 퇴거다.** 재연결은 하되 복원하지 않는다(서버 `ws/registry.EVICT_CLOSE_CODE`와 `EVICTED_CLOSE_CODE`가 한 세트).
- **복원할 수 없으면 채팅에 남긴다**(설계 §08). 복원 실패(`context_restore_failed`+사유)·일부 복원(`context_partial_restore`)·퇴거는 **언제나 카드**, 기능 미지원(`context_reset`)만 화면 사본에
  카드 한 번 뒤 상태 표시줄이다(§18 R3). 서버가 `restorable: false`를 알렸거나 메인 기록을 쓰지 못했으면(`client_io_error`) 올리지 않는다.

**중단된 턴의 자동 이어가기**(D14·D17) — ① 끊김으로 중단(**중지한** 턴은 아니다, `noteStopRequested`) ② 10분 이내 ③ 연속 2회 미만 ⑤ `gtas.transcript.autoContinue`·서버 노브 모두 켬이면
`continue_offer{auto}`를 낸다. ④(입력창·첨부)는 받는 쪽이 본다.
- ⚠ **열린 webview가 있으면 webview가 판단해 보낸다**(`user_message.auto`). 입력창은 webview 스레드의 상태라 확장이 판단하면 타이핑과 경합한다(`draft_state`·`external_turn`을 이 이유로 폐기).
  없으면 확장이 보내고 못 보내면 버퍼에서 거둔다(`retractUser`).
- 첨부가 남아 있으면 보내지 않는다. 걸리면 이유를 단 제안만 띄운다(webview가 거절하면 `continue_declined`로 이유를 저장본에 남긴다).
- 횟수는 **실제로 나간 것만** 센다(`noteUserMessage(auto)`). 제안의 저장본은 언제나 `auto: false`다. ⚠ **새 서버 세션마다 떠 있던 제안을 내린다.**

**재시작 후 이어가기(Phase 3, v1.0.34, 설계 §24)** — 활성 대화 id를 `workspaceState`의 **탭별 칸**(`gtas.chat.openTabs` 항목마다 — v1.4.0, 첫 항목은 옛 키 `gtas.transcript.activeConversation`에도 쓴다)에 두고 기동 때 세션마다 `SdkTranscriptSync.adopt()`가 되찾아
`ChatController.restoreScreen()`으로 되살린다.
- ⚠ **채팅 패널 serializer 등록보다 먼저** 되살린다.
- ⚠ **창 간 잠금(`lease.json`)을 쥔 창만** 그 대화를 쓴다(두 창이 되찾으면 서로 4409로 쫓아내는 순환, §18 P10). ⚠ **쥐기는 배타적**(`link`)이다. "쓰고 다시 읽어 확인"으로 되돌리지 않는다
  (300회 중 299회 둘 다 자기 것으로 읽었다). 갱신은 제자리 원자 교체다.
- 묵은 잠금: 10분 무갱신 · 주인 프로세스 없음 · 부팅 시각·시작 표식 불일치. 잠금을 **빼앗기면** 대화를 놓고 재연결한다(`onLeaseLost`). 포인터는 살아 있는 다른 창의 대화를 덮지 않는다.
- ⚠ 재시작으로 끊긴 턴은 **자동으로 이어가지 않는다**(창을 닫은 것은 사용자다, D17 ①).
- ⚠ 화면 사본 저장은 **스로틀**이다(디바운스면 긴 스트리밍 동안 한 번도 쓰지 않는다). 끝난 턴은 판번호가 바뀔 때만, 열린 턴은 **열 때 곧바로**(0.25초, v1.4.2 — 보낸 지 15초 안의 강제 종료에 질문이 사라졌다) 그 뒤 15초마다 쓴다. 쓸 곳이 없으면 직렬화도 하지 않되
  **저장한 것으로 치지 않는다**(dirty 유지, 2026-10-11).
- 끝난 턴의 판번호(`historyRev`)는 `closed` 배열의 정체성·길이·`truncated` 변화로만 오르므로 `closed`는 push·filter·reset(새 배열)으로만 바꾼다.
- v1.0.34 초기 형식(`screen.json`에 `open` 포함)의 읽기 호환(`history.open` 폴백)을 지우지 않는다(그 버전 대화의 열린 턴을 잃는다).
- 화면 사본은 디스크에서 온 데이터라 항목을 검사하고 `activate`에서 감싼다. `deactivate`는 복원 대기를 먼저 끝내고(`stopWaiting`) 마저 쓰고 잠금을 푼다(상한 4초).

**저장된 대화 목록(Phase 4, v1.0.36, 설계 §27)** — 명령 `gtas.showConversations` · 채팅 헤더 🗂. ⚠ **UI 진입점은 지금 꺼져 있다**(2026-10-11). v1.4.0부터 목록 UI는 채팅 webview의 **기록 패널**이 맡는다(위 "대화 탭"). `src/features.ts`의
`CONVERSATION_LIST_ENABLED` 하나가 헤더 버튼(`chat-panel.conversationsButton`)·팔레트 노출(context key `gtas.conversationListEnabled`)·명령 가드를 정한다(`test/conversation-list-flag.test.js`).
- 지금 대화는 지우지 않고 닫아 남긴다. 전환 전에 화면 사본을 `flush`한다(저장이 스로틀이다). 턴·복원 중에는 열지 않는다. 같은 워크스페이스의 대화만 이어간다.
- ⚠ **전환은 재시작 후 이어가기와 같은 길이다**(`switchTo` → `replaceScreen` → 세션 리셋 + 재연결 → Phase 2). 서버 계약을 늘리지 않는다. 되돌리면 안 되는 것(2026-10-11):
  - 전환·보관한 새로고침 뒤 다음 session_init 전에 온 조각·commit은 **이전 대화의 것**이다(`draining`). 전환 전 `waitForCommit`(3초)으로 마지막 commit을 기다린다.
  - **전환 중에는 전송을 막는다**(`ChatController.setSwitching` → 다음 session_init이 푼다). 표시는 **동기로** 세우고(D15), 복원 성공 뒤에는 차단을 **먼저** 풀고 자동 이어가기를 낸다.
  - ⚠ session_init이 바꾼 `sessionReady`·`switching`은 **`connection_state`를 다시 보내야** 열린 탭에 닿는다(v1.0.37, `test/chat-session-ready.test.js`).
  - 보관 정책의 새로고침도 리셋 전에 `waitForCommit`하고, 비우기 직전의 화면을 남긴다(`onBeforeReset` → `archiveScreen`).
  - 복원에 실패해 닫힌 대화는 사유를 본다(`PERMANENT_RESTORE_FAILURES`). `evicted` 대화는 이어갈 수 없다. 포인터는 `claimPointer`로만 바꾼다. 화면 사본은 대화마다 범위가 있다(`screen_from_turn`).
  - 목록 제목은 첫 메시지의 첫 줄이고, 스킬로 시작한 대화는 `/이름 본문`이다(스킬만 보낸 대화도 제목이 비지 않는다).

고정: `test/sdk-transcript-store.test.js` · `test/sdk-transcript-sync.test.js` · `test/transcript-restart.test.js` · `test/screen-persister.test.js` · `test/chat-controller.test.js` ·
`test/chat-disconnect.test.js` · `test/chat-continue.test.js` · `test/ws-reconnect.test.js`. ⚠ 배선 순서 둘(`onSessionInit`·`onConnection`)은 `session/chat-session.ts`에 있고 `test/chat-session-isolation.test.js`가
실물 세션으로 고정한다(v1.4.0 전에는 `extension.ts`에 있어 단위 테스트가 덮지 못했다). 확장 호스트 실측은 여전히 필요하다.

### ⚠ 불변식: 중단 시 클라 리소스 회수

- **"종료"**: 서버가 `tool_cancel {id}` → `ToolExecutor.cancel(id)`. **"재연결"·끊김**: 서버는 통지할 소켓이 없으므로 `wsClient.onConnectionChange`에서 `connected === false`면 `ToolExecutor.cancelAll()`.
- 중단을 실제로 반영하는 도구는 **`ToolExecutor.ABORTABLE`에 등재된 것뿐**이다(Bash=SIGKILL, WebSearch/WebFetch=fetch abort, Glob/Grep=`signal.aborted` 검사 후 부분 결과).
- `cancel()`은 `'aborted' | 'not-abortable' | 'not-found'`를 돌려주고 확장이 그대로 로그에 쓴다(**로그가 사실과 어긋나지 않게**). **취소돼도 `tool_result`는 보낸다**(서버가 부수효과만 흡수한다).
- 새 장시간 도구는 `abort.signal`을 넘기고 **`ABORTABLE`에도 등재한다**(하나만 하면 신호가 무시되거나 로그가 거짓말을 한다).
- 서버 쪽: [`deepassist/ws/CLAUDE.md`](../deepassist/ws/CLAUDE.md) "불변식: 사용자의 중단 조작".

### ⚠ 불변식: 신원은 클라가 만들고 서버는 받아 적기만 한다 (`util/identity.ts`)

사번·이름·부서·내부IP의 **조회·파싱은 전부 클라가** 하고 서버는 업그레이드 헤더 6개를 접속 로그에 남긴다. `ws-client.ts`의 `setIdentity`와 서버 `ws/handler.py`의 `_IDENTITY_HEADERS`는
**한 세트**이고 1글자만 달라도 조용히 미보고가 된다. ⚠ **관측용 라벨이지 인증이 아니다.**
- ⚠ `workspace_metadata`가 아니라 **헤더**인 이유는 `identity.ts` 머리말에 있다(접속 직후 로그 · 1~2초 지연). 쿼리스트링(`?emp=`)에도 싣지 않는다(access log에 PII가 중복 축적된다).
- 값은 `encodeURIComponent`↔`unquote`로 싣는다(헤더는 latin-1). 서버는 제어문자를 지우고 길이를 자른다(개행은 가짜 로그 줄을 만든다).
- ⚠ **실패 사유(`-identity-detail`)를 빼지 않는다.** `status`는 부류, `detail`이 갈래다(`http-401`·`timeout`·`data 키: …`). 사유가 올 자리에 없으면 `사유 미보고`로 찍힌다(2026-09-04).
- ⚠ **길이 상한은 클라 `MAX_DETAIL_LEN`과 서버 `_IDENTITY_DETAIL_MAX_LEN`이 한 세트다**(둘 다 120, 60자 시절 사내 URL이 잘렸다). 자를 때 `…`를 붙인다
  (`tests/test_client_identity.py::test_client_and_server_caps_are_a_pair`).
- ⚠ **신원 구조체에 필드를 더하면 `usableCacheEntry`의 필수 필드 목록에도 더한다**(구버전 캐시가 새 필드만 조용히 미보고로 만든다, 2026-09-04 `detail`). **캐시 키를 v2로 올려 때우지 않는다.**
- ⚠ **성공 12시간 / 실패 10분을 같은 값으로 되돌리지 않는다**(실패를 길게 캐시하면 URL 오타를 고쳐도 조회가 안 나간다). `no-url`은 캐시하지 않고, 실패를 캐시로 답하면 로그에 남긴다.
- `resolveIdentity`는 `activate()`에서 **한 번만** 돈다. 순서는 첫 활성화 채팅 열기 → `resolveIdentity` → `connect()`다(채팅이 먼저: 조회·접속이 초 단위라 화면이 비면 설치 여부를 모른다.
  신원이 `connect()` 앞: 소켓 헤더는 열 때 한 번 정해진다).
- ⚠ **내부 IP는 인터페이스 목록에서 고르지 않는다.** `probeLocalIp`가 서버 호스트로 UDP 소켓을 `connect`해 출발지 주소를 얻으므로 `extension.ts`가 `resolveIdentity`에 **`wsUrl`을 넘긴다**
  (빼면 조용히 폴백). **IP는 캐시하지 않는다**(`test/identity.test.js`). 소켓 peer 주소와는 별개다(서버가 둘 다 찍는다). 인터페이스 폴백의 `family`는 Node 18+에서 숫자 4/6, 그 전엔 문자열이라
  둘 다 받고 APIPA(169.254.x)는 뺀다.
- ⚠ **전송 단계 실패에만 OS `curl`로 한 번 더 시도한다**(`fetchViaCurl`, HTTP 상태·JSON 아닌 본문은 서버가 준 답이다). 폴백도 `--noproxy *`, **`-k`를 넣지 않는다**, 셸을 거치지 않는다(인자 배열).
  ⚠ **우회이므로 성공해도 남긴다**(`status: ok` + `detail: 'via-curl'`, 실패 표식은 `curl:exit-28`처럼 짧게).
- 조회 URL은 VSCode 설정 `gtas.directoryUrl`이 우선하고, 없으면 `GTAS_SERVER_URL`과 같은 경로의 빌드 주입값이다(`.env` → `build_client.sh` → esbuild define `__DEFAULT_DIRECTORY_URL__`, 바꾸면
  재빌드·재배포). 비면 조회를 건너뛰고 사번만 보고한다.

### ⚠ 불변식: egress HTTP는 한 곳에서 만든다 (`util/http-dispatcher.ts`)

사내 CA 조립(`buildConnectOptions`)을 웹 도구(`tool-executor._httpGet`)와 신원 조회(`util/identity.ts`)가 **공유**하고 **복제하지 않는다.** undici는 OS 인증서 저장소도 `NODE_EXTRA_CA_CERTS`도
`HTTP_PROXY`/`NO_PROXY`도 보지 않고, `connect.ca`가 기본 저장소를 **대체**한다.
- ⚠ **프록시는 공유하지 않는다**: 웹 도구는 `getProxyDispatcher()`, 신원 조회는 `getDirectDispatcher()`(사내 직접 고정). 잘못 잡힌 프록시는 거부가 아니라 **조용히 매달린다**(2026-09-04).
  디렉토리가 프록시 뒤에 있는 배포가 생기면 `ECONNREFUSED`로 크게 실패하므로 그때 노브를 넣는다.
- ⚠ **직접 연결에도 사내 CA는 싣는다**(투명 인터셉션은 프록시 설정과 무관하다).
- ⚠ **`undefined`를 돌려주지 않는다**(확장 호스트는 모든 확장이 한 프로세스라 남의 확장이 깐 전역 dispatcher를 탄다).
- ⚠ **프록시 선택은 대상 스킴을 따른다**(`resolveProxy(targetUrl)` SSOT). 스킴을 안 보던 시절 `http://` 사내 주소가 `HTTPS_PROXY`로 나가 매달렸고 `NO_PROXY`는 이것을 가려 주지 않는다.
  대문자 `HTTP_PROXY`는 curl과 달리 **계속 받는다.**
- ⚠ **`NO_PROXY` 판정에는 대상 주소가 필요하다**(`getProxyDispatcher(targetUrl)`에 URL을 넘기지 않으면 우회가 조용히 꺼진다). 판정부는 순수 함수 `bypassesProxy`다(`test/http-dispatcher.test.js`).
  **과잉 우회는 정책이 새는 것**이라 규칙을 넓히지 않는다. CIDR은 지원하지 않는다.
- ⚠ **`resolveProxy`의 `source`를 지우지 않는다**(프록시를 탔는지가 안 남아 같은 증상을 세 번 쫓았다).
- ⚠ **dispatcher 획득을 요청 타임아웃 안에 두지 않는다.** 세션 첫 호출은 OS 인증서 저장소를 훑어(Windows PowerShell 전량 열거, 상한 8초) 패킷 한 장 나가기 전에 `timeout`이 된다
  (2026-09-04 "curl은 되는데 확장만 실패", 신원 조회 예산 3초 < 8초). 타이머는 dispatcher를 받은 **뒤에**, `AbortController`와 `tool_cancel` 배선은 앞에 둔다. 상한을 올리는 것은 완화다.
- `http:`면 CA를 조립하지 않는다. 세션 캐시 `_caBundle`은 **모듈 레벨**이 의도다(인스턴스 필드면 같은 열거가 접속 경로에서 두 번 돈다).

### ⚠ 불변식: 이미지 첨부 — 광고가 있을 때만, 이미지는 파일 경로로 간다 (`webview/chat/` · `providers/chat-controller.ts` · `util/pasted-images.ts` · v1.3.0)

입구는 넷이다: 탐색기·에디터의 "Add to Context"(종전) · 입력창 **붙여넣기** · 입력창 위 **Shift+드롭** · **📎 버튼**(파일 선택 창). 설계: [`docs/design/image-input.html`](../docs/design/image-input.html).
- ⚠ **서버가 광고(`session_init.config.image_input`)한 연결에서만** 이미지를 받는다(`parseImageSupport`, 연결 단위 — 끊기면 내린다). 광고가 없으면 붙여넣은 이미지는 보내지 않고 안내 줄만, `read`는 종전대로 "바이너리"다.
- ⚠ **붙여넣은 이미지는 파일로 저장해 기존 첨부 경로로 올린다**(D9). base64를 `user_message` · 버퍼 · 화면 사본 · 입력 기록에 싣지 않는다. 저장 위치는 `globalStorageUri/pasted-images/<uuid>.<ext>`(워크스페이스에 쓰지 않는다)이고
  보존은 세션 기록과 같다(`gtas.transcript.retentionDays`, activate 때 `prunePastedImages`). 지울 때는 그 폴더 바로 아래의 uuid 이름 파일만 지운다.
- ⚠ **줄이는 것은 webview다**(`defaultImageEncoder`: 긴 변 `max_edge`(2000) · 바이트 상한 → PNG, 넘으면 JPEG 품질을 낮춘다. 상한 안이면 원본 그대로). 확장 호스트에서 코덱을 돌리지 않는다(단일 스레드 — 위 "동기 spawn 금지"와 같은 이유).
  확장은 저장 전에 **바이트로 형식을 다시 본다**(webview가 말한 형식을 믿지 않는다).
- ⚠ **모델 판정은 확장이 한다**(`visionAllowed` — 고른 프로바이더의 모델, 비면 서버의 `default_model`). 목록 밖이면 저장하지 않고 이유를 `paste_image_result`로 돌려준다. 서버도 같은 판정을 한 번 더 한다.
- **텍스트 붙여넣기를 가로채지 않는다.** 이미지와 텍스트가 함께면 텍스트도 살린다. 드롭은 **경로(URI 목록)가 있으면 경로로** 첨부하고(복사본을 만들지 않는다), 없으면 이미지 파일만 붙여넣기 경로로 간다.
- 결과 안내는 입력창 아래 `#attach-hint` 한 줄이다(대화에 남기지 않는다 · 다음 입력에서 지운다). `paste_image_result`는 버퍼 분류표의 ONE_SHOT이다.
- 칩 이름은 `context_update.labels`("붙여넣은 이미지 n", 컨트롤러가 연결 동안만 든다)이고, 미리보기 `<img>`(32px data URL)는 **webview 메모리에만** 둔다 — 화면 사본에 data URL을 넣지 않는다. 칩이 빠지면 미리보기도 지운다.
- ⚠ jsdom은 클립보드 · canvas · `createImageBitmap` · `DataTransfer`를 덮지 않는다. 실제 Chromium으로는 `tools/harness/webview_chromium.py`가(실제 index.html · main.js),
  **실제 VSCode**로는 `tools/harness/vscode_image_e2e.py`가 잰다(macOS 클립보드 → Cmd+V · VSCode 파일 선택 창 · 드롭 · 탭 재열기 · 재연결 · 활성화 정리 · 첨부 칩과 스킬 칩의 배치 — 겹침 · 화면 밖 · ×가 눌리는 자리 · 넓은 창과 사이드바 폭 — Playwright로 VSCode를 띄운다).
  ⚠ 컨텍스트 바의 높이는 `min(220px, 35vh)`이고 넘치면 그 안에서 스크롤된다. 라벨의 개수(`#context-count`, "📎 컨텍스트 · N")가 가려진 칩까지 알린다.
  110px이던 때는 사이드바 폭(약 210px)에서 칩이 한 줄에 하나씩 쌓여 4개째부터 스크롤 뒤에 숨었다(2026-11-17 실제 VSCode 실측 → 개선). 35vh는 낮은 창에서 대화 영역을 지킨다.
  ⚠ VSCode는 드래그 중에 webview iframe에 `pointer-events: none`을 걸고 창이 드래그 종료를 받아야 푼다(1.143 실측). webview 안에서 쏜 합성 드롭은 창에 가지 않아
  그 뒤 마우스 클릭이 webview에 닿지 않는다 — 하네스는 드롭 뒤 창에 드래그 종료를 보낸다. 실제 OS 드래그 · Shift 오버레이 · Remote-SSH · Windows는 재지 않았다(설계 Q7·Q8).
  ⚠ Windows는 하네스가 아니라 점검표로 잰다 — `docs/ops/image-input-windows-test.html`(하네스가 띄우는 서버가 Linux 전용). Windows 경로 문자열은 `image_e2e.py` W · `webview_chromium.py` W9가 덮는다. `vscode_image_e2e.py`는 macOS · Linux(Ctrl+V, `xvfb-run`)에서 돈다(Linux VSCode 1.148 80/80, 2026-11-26 · v1.4.0에서 79/79, 2026-11-27). ⚠ 보존 정리 시나리오가 심는 파일의 나이는 `gtas.transcript.retentionDays` 기본값(v1.4.0부터 30일)과 한 세트다.
  ⚠ 하네스가 Linux 클립보드에 파일을 쓸 때는 `text/uri-list` 한 형식만 — 이어서 다른 형식을 `writeBuffer`하면 클립보드가 빈다(`vscode_image_driver.js` 머리말).
- 고정: `test/chat-image-attach.test.js` · `test/pasted-images.test.js` · `test/read-image.test.js` · `test/image-sniff.test.js`.

## C. 도구 실행 (`src/executor/` · `util/workspace-metadata.ts`)

### ⚠ 불변식: 확장 호스트에서 동기 spawn 금지 (`executor/`)

확장 호스트는 **단일 스레드**다. `spawnSync`가 도는 동안 타이핑·IntelliSense·다른 확장이 전부 멈추고, 감지용 spawn은 기동 시점에 몰린다(PowerShell 콜드 스타트·정지 WSL은 초 단위).
- 하위 프로세스는 `shell-detector.spawnCapture()`(비동기·타임아웃·SIGKILL)로 띄운다. `detectShell()`·`isWslUsable()`·인터프리터 실측은 **셋 다 async**다(프로브 1회 131ms 동기 정체 → ~20ms).
- ⚠ `spawnCapture`는 **종료 코드로 stdout을 버리지 않는다**(판정은 호출부 몫).
- Glob walk 예산(방문 30만 · 총 20초 · 디렉토리당 readdir 4초, 초과 시 부분 결과)은 행 걸린 마운트·죽은 심볼릭을 막고, 루프에 양보해 25초 heartbeat가 실제로 나가게 한다. `SKIP_DIRS`의
  빌드·벤더 항목(out·obj·bin·target·vendor·third_party·CMakeFiles·Debug·Release·`cmake-build-*`)은 SPDK/DPDK/kernel류 트리에서 walk가 폭주해 넣은 것이라 지우지 않는다.
- Glob 패턴 문법은 `**` · `*` · `?` · `{a,b}`(대안, 중첩 가능)다(`globToRegex`). Grep의 `include`도 같은 변환을 쓴다. ⚠ 중괄호를 글자 그대로 매칭하던
  때에는 `**/*.{c,h}`가 0건을 돌려줬고 모델은 "그런 파일이 없다"고 단정했다(2026-11-15). 대안은 정규식 안의 대안 `(?:a|b)`로 바꾼다 — 대안마다 패턴을 펼치면 비용이 대안 수에 비례하고 곱에 상한이 생긴다. 고정: `test/glob-braces.test.js`.
- 예외는 `text-encoding.systemLegacyEncoding()`의 `chcp.com` 하나다(근거는 그 파일 JSDoc). 전제가 깨지면 함께 비동기로 바꾼다.
- ⚠ **어기면 WS 연결이 끊긴다.** 확장 호스트가 막히면 uvicorn 프로토콜 PING에 PONG을 못 보내 서버가 연결을 끊고 **실행 중인 턴을 취소한다**(200ms 작업 동안 루프 tick 0회 → 18회,
  [`docs/concepts/websocket-keepalive-layers.html`](../docs/concepts/websocket-keepalive-layers.html)). 실제 위반: `loadSystemCAs()`의 `execFileSync` 인증서 열거(2026-08-27, 사내망에서만 무거웠다).
  이 코드는 지금 `util/http-dispatcher.ts`에 있다("egress HTTP" 절).

### ⚠ 불변식: 도구 결과에는 바이트 상한이 있다 (`util/tool-result-cap.ts` · v1.2.12)

도구 출력의 상한은 전부 줄·건수 기준이라 한 줄이 몇 MB인 파일에는 무력하다(5MB를 넘는 파일의 `read`는 500줄을 줄 길이와 무관하게 돌려준다).
서버는 16MiB(`DEEPASSIST_WS_MAX_SIZE`)를 넘는 프레임을 받으면 연결을 1009로 닫고 그 턴을 취소한다 — 사용자에게는 작업 도중 서버가 끊기고
복구(재접속 · 기록 복원 · 자동 이어가기)가 도는 것으로 보이고, 이어 받은 턴이 같은 파일을 읽으면 다시 끊긴다(2026-11-17 실서버 재현).

- `extension.ts`의 `tool_request` 처리부가 `tool_result`를 보내기 **직전에** `capToolResult`를 거친다. 도구마다 따로 자르지 않는다.
- 자르면 **잘렸다는 사실과 다음 수(범위 인자)를 본문에 적는다.** 모델이 못 본 것을 모른 채 답하면 더 나쁘다.
- 상한(4MiB)은 서버 `config.WS_MAX_SIZE`(16MiB)와 한 세트다. JSON 이스케이프로 최대 2배가 되므로 서버 상한의 1/4로 둔다.
- 전송 보호일 뿐이다. 컨텍스트를 아끼는 것은 범위 인자의 몫이다.

고정: `test/tool-result-cap.test.js`. 서버 쪽 실측: `tools/harness/server_stability.py`의 `overflow`.

### ⚠ 불변식: 종료 코드 분류 (`executor/tool-executor.ts` `bash()`)

**`exit 1`만** `success: true`로 낮춘다. grep 매치 없음·test 거짓·검증 불일치가 모두 1이라, 실패로 보고하면 서버 WARNING이 도배돼 진짜 회귀가 묻히고 `is_error`로 모델까지 오도한다.
- ⚠ **`2` 이상·`127`·시그널 종료(`code=null`)·타임아웃은 그대로 실패다.** 자격은 "정상 부산물임이 **입증된** 것"에만 준다(넓히면 은폐다). 성공으로 분류해도 **종료 코드는 출력에 남긴다.**
- ⚠ **단 `exit 1`이 전부 정상 부산물은 아니다**(`0.1.29`, `cat`·`cp`·`rm`·`mkdir`·`cd`의 "없는 경로"를 barren 판정이 산출물 활동으로 셌다). `exit 1` **AND** `stdout에 실질 결과가 없음`
  **AND** `stderr에 입증된 실패 시그니처`(`EXIT1_FAILURE_SIGNATURES` → `_stderrLooksRealFailure()`)일 때만 실패다.
  - **stdout 가드를 빼지 않는다**(pytest·npm test·tsc는 결과를 stdout에 쏟고 1로 끝난다).
  - ⚠ 가드는 "비었는가"가 아니라 **"실질이 있는가"**다(`_stdoutHasSubstance`, `0.1.33`. `echo "=== X ==="; <실패 명령>`의 마커 한 줄 때문에 `Traceback`이 무시됐다). 장식 판정은 실측된 형태
    (`===`/`---`/`***`/`~~~`)만 잡는 **보수적** 방향이다.
  - **시그니처는 실측한 것만** 추가하고 매번 **음성 대조**(정상 부산물이 여전히 success인지)를 한다.
  - ⚠ **로케일 의존은 남은 우회다.** 한국어 Windows의 PowerShell 폴백에서는 지역화된 메시지가 매치되지 않는다(미탐 = 종전 동작). 근본 원인은 종료 코드만으로 구분할 수 없다는 것이다.
- ⚠ **출력 문구가 서버의 계약이다.** `⚠️ 종료 코드: ${code}`(null이면 `"null"`)와 `❌ 명령 타임아웃 (…초 초과)`를 서버 `tools/delegated._maybe_bash_hint`가 본다. **바꾸면 같은 커밋에서** 서버도 고친다(`tests/test_bash_hint.py`).
- ⚠ **이미지 `read`는 헤더가 다르다**(`🖼 <경로> (이미지 image/png · 1280×720 · 412KB)`, "줄"이 없어 `_READ_RANGE`에 걸리지 않는다). 판별은 앞부분 바이트(`util/image-sniff.ts`)로 하고, 광고가 없으면 이 분기를 타지 않는다.
- ⚠ **`read()`의 헤더도 같은 계약이다.** `📄 <경로> (줄 1-500/3000)`·`(줄 1-500, 대용량 …`을 서버 `_read_continuation_hint`가 읽는다(`_READ_RANGE`, `tests/test_tool_range_args.py`). 범위 인자 이름은 서버 `tools/registry.py`와 한 세트다.
- **`spawn EPERM`은 OS의 일시 거부다**(`0.1.33`). `attachChild()`가 `SPAWN_RETRYABLE`(`EPERM`/`EBUSY`/`EACCES`)을 2회 재시도한다. Write/Edit의 `_writeFileRobust`와 같은 집합이라 **한쪽만 바꾸지 않는다.**
  ⚠ 재시도는 **타임아웃을 연장하지 않는다.**

### ⚠ 불변식: 인코딩을 UTF-8로 단정하지 않는다 (`executor/`)

`Buffer.toString()`과 `fs.readFile(p, 'utf-8')`은 **UTF-8이라고 단정한 것**이다. 한국어 Windows에서 WSL·Git Bash가 없으면 PowerShell 출력은 **CP949**다. 판별은 `executor/text-encoding.ts` 한 곳에서 한다(2026-08-04).
- **하위 프로세스 출력**: 청크를 `Buffer[]`로 모아 **종료 때 한 번** `decodeProcessOutput`한다(청크마다 디코딩하면 멀티바이트가 경계에서 잘린다).
- **파일 읽기**: `_readTextFile`/`decodeFileBuffer`. `editable=false`(레거시·UTF-16·바이너리)면 **Edit/Write/MultiEdit를 거부한다**(UTF-8로 덮어쓰면 비가역 손상). >5MB의 readline 스트리밍 경로는
  UTF-8 고정이라 앞부분(`_readHead`)으로 먼저 판별하고 UTF-8이 아니면 거절한다(빼면 레거시 파일이 전량 U+FFFD로 조용히 올라간다).
- ⚠ **인코딩을 자동 변환하지 않는다**(사용자의 결정). ⚠ **코드페이지를 949로 박지 않는다.** `chcp`로 실측(1회 캐시)하고 모르면 모른다고 출력에 남긴다.

### ⚠ 불변식: 환경은 실측해서 보고한다 (`util/workspace-metadata.ts`)

서버는 사용자 PC에 무엇이 깔렸는지 알 수 없다. 아는 쪽이 실측해 `workspace_metadata`로 알리는 것이 유일한 경로다([orchestration 트러블슈팅 2026-08-05](../memory/trouble_shootings/orchestration.md)).
- **셸은 `executor/shell-detector.ts`가 SSOT다.** 여기서 다시 감지하지 않는다(보고하는 셸과 Bash 도구의 셸이 갈리면 안내가 사실과 어긋난다).
- **실측은 실행해 보는 것이다.** 경로 존재로 판단하지 않고(Store 스텁 `python.exe`) `--version` 성공만 보고한다.
- **못 찾은 항목은 키를 비운다.** ⚠ **전체가 비어도 `null`이 아니라 `{}`다.** `{}`(셋 다 못 잡음)와 `null`(실측 수단 없음: cmd 폴백 · 프로브 spawn 실패·타임아웃)은 서버
  `env_notes.interpreter_note`가 갈라 읽는다. 합치면 안내가 통째로 사라진다(2026-08-10 exit 127 재발).
- spawn이므로 **세션 1회 캐시** + in-flight 중복 방지 + 타임아웃을 둔다(재연결과 첫 Bash 호출은 반드시 겹친다).
- ⚠ **서버가 이 값을 쓰는 문구는 실측 범위를 함께 밝힌다**("목록에 없으면 없다"만 말하면 모델이 실측한 적 없는 `git`·`npm`까지 회피한다).
- ⚠ `onConnectionChange` 콜백을 async로 만들지 않는다(`WSClient.notifyState`가 반환값을 버려 미처리 rejection이 된다). 메타 빌드는 콜백 안의 비동기 IIFE에서 하고 예외도 안에서 잡으며,
  전송 전 `isConnected`를 다시 본다.
- ⚠ 활성 에디터 파일 자동 첨부는 폐지됐고 `user_message.active_file`은 항상 `null`이다(거대 파일이 활성일 때 매 턴의 재-Read가 확장 호스트를 굶겨 Bash/Read/Glob이 균일 타임아웃 났다).
  첨부는 명시적 경로·스니펫만 한다.

## D. 설정과 자격증명 (`webview/settings/` · `util/`)

### ⚠ 설정 패널은 프로바이더 이름을 모른다 (ADR-0003)

`webview/settings/main.js`는 보일 입력란을 스스로 정하지 않는다. 서버가 `session_init.config.providers[].capabilities`로 내려주는 `needs_api_key`·`exposes_endpoint`가 정한다.
- ⚠ `exposes_endpoint=False`면 서버가 `default_url`을 **빈 값으로 보낸다.** UI에서 숨기는 것으로 바꾸지 않는다(주소가 webview에 도달한다).
- **`isVllm`/`isOpenAI` 분기를 다시 넣지 않는다**(프로바이더를 추가할 때마다 vsix 재배포가 필요해진다).
- **하드코딩 기본값을 넣지 않는다.** 초기값의 유일한 출처는 서버 `.env`이고 비어 있으면 빈칸이 정상이다(`settings-view.ts`의 `_sendInit`도 같다).
- **모든 프로바이더가 같은 값을 갖는 capability를 추가하지 않는다**(`editable_base_url`·`supports_model_listing`이 그래서 폐기됐다).

### ⚠ LLM 설정은 프로바이더 단위다 (ADR-0005)

**같은 칸을 여러 프로바이더가 공유하게 만들지 않는다.** vLLM 값이 OpenAI에 남던 신고의 원인이었고, "프로바이더가 바뀌면 값을 지운다"는 회피였다.
- 모델 → `gtas.providerConfigs` = `{ "<providerId>": { "model": "…" } }` · API Key → 키체인 `deepassist.apiKeys` = `{ "<providerId>": "…" }`.
- **Base URL은 클라가 갖지 않는다**(출처는 서버 `.env` 하나, 서버는 payload의 URL을 읽지 않는다). 입력란·설정 키를 되살리지 않는다.
- **모델 칸의 형태는 서버 데이터가 정한다**(ADR-0006): `providers[].models`가 있으면 드롭다운, 비면 텍스트 입력. **조회하지 않는다.** 목록 밖 저장값은 **첫 항목으로 보정**한다.
- "사용 가능: …" 목록 힌트는 **폐기했다**(v0.1.23, LiteLLM 조회라 연결 테스트와 다른 말을 할 수 있었다). 확장은 `fetch_models`를 **요청하지 않는다**(서버 핸들러는 구버전 vsix용).
- **`session_init`마다 모델 칸은 서버 `default_model`로 되돌아간다**(`setProvidersFromServer`). ⚠ **단, 고른 값이 서버가 방금 내려준 `models`에 있으면 유지한다**(아니면 재연결마다 첫 항목으로 간다).
  **API Key는 되돌리지 않는다.**
- 저장 payload(`collect()`)의 모델은 `providerConfigs` **전체 맵**이다(현재 것만 보내면 전환 직전 값이 `change` 이벤트 순서에 따라 저장되기도 안 되기도 한다). pill 전환은 떠나는 프로바이더의
  입력값을 먼저 거둔다(`captureCurrent`). API Key는 현재 것만 보낸다. `collect()`에 강제 공백 처리를 넣지 않는다.
- **문서 RAG용 키만 예외이고 별도 필드로 싣는다.** `provider_config.rag_api_key`(`ws-client.ts` `ragApiKey`)는 현재 프로바이더 키, 없으면 저장된 키 중 하나(id 정렬순)를 **프로바이더와 무관하게**
  싣는다(임베딩 게이트웨이는 사용자가 저장한 키만 받고 그 키는 프로바이더 선택과 무관하게 유효하다, 서버 ADR-0016). 서버는 이 필드를 rag에만 넘긴다. ⚠ **`api_key`에 섞지 않는다**(연결 테스트·LLM
  실행이 프로바이더 엔드포인트로 보내는 칸이라 vLLM에 OpenAI 키가 실려 나간다). 고정 `test/ws-rag-api-key.test.js` ↔ 서버 `tests/test_knowledge_api_key.py`.
- 기본 프로바이더 시드는 `globalState['deepassist.seededProvider']`로 "사용자가 안 바꿨는가"를 판정한다. `gtas.llmProvider`가 미설정이거나 직전 시드값 그대로일 때만 새 `.env` 기본값으로 덮는다
  (표식을 지우면 재연결마다 사용자 선택을 덮는다).

### ⚠ API Key는 `settings.json`에 쓰지 않는다

`util/credential-store.ts`(OS 키체인 = VSCode SecretStorage)가 **유일한 보관소**다. `gtas.apiKey` 설정은 폐기했다(activate 때 자동 이관 후 삭제).
- `cfg.update('apiKey', …)`를 **되살리지 않는다**(Settings Sync로 클라우드에 올라가고 `byok`에서 실제 과금 자격증명이 된다).
- **키는 프로바이더별이다**(`get(provider)`, 하나로 되돌리면 OpenAI 키가 사내 vLLM으로 나간다, ADR-0002). 다른 칸의 저장 키를 쓰는 곳은 `all()`을 읽는 `ragApiKey` 하나이고 `rag_api_key`로만 싣는다.
- ⚠ **설정 실효값은 `util/effective-settings.ts`의 `EffectiveSettings` 하나가 정한다.** `sendPrompt`에서 `getConfiguration('gtas')`를 직접 읽지 않는다(2026-08-11 `settings.json`의 콤마 하나가
  "프로바이더 선택 소실 → 턴 거부"로 번졌다. 문법 오류 파일에 VSCode는 프로그램적 쓰기를 전부 거부한다). `WSClient`와 `SettingsViewProvider`가 **같은 인스턴스**를 공유하고, 쓰기에 성공하면
  오버레이를 **즉시 버리며**, 쓰기 실패 알림은 그대로 띄운다.
- **저장은 `input` 이벤트 자동 저장이고 저장 버튼을 만들지 않는다**(유실 조건을 "안 눌렀을 때"로 옮길 뿐이다). `input`(디바운스 400ms) + `change`(blur 즉시 확정)이며, 연결 테스트 버튼도 대기 중
  디바운스를 먼저 확정한다.
- ⚠ **"저장됨"을 낙관적으로 띄우지 않는다.** webview는 `persist_result`를 받은 뒤에만 띄우고, `_persistConfig`는 키체인 쓰기 + Global 설정 쓰기의 **실제 성공 여부**를 돌려준다.
- ⚠ **자격증명 저장·읽기 실패를 삼키지 않는다**(`.env`를 비우면 이 경로가 유일한 키 전달 수단이다). `readMap()`은 **실패**와 **정말 비었음**을 구분한다(`ReadResult`, 합치면
  `secrets.onDidChange`가 자기 `store()`에 발화해 방금 저장한 키를 지운다).
- `CredentialStore`는 동기 `get()`을 위해 메모리 캐시를 둔다(`WSClient.sendPrompt()`가 동기 경로다). **`activate`에서 `await credentials.load()`는 webview 등록과 프로바이더 값을 건드리는
  마이그레이션보다 먼저** 한다. 다른 창의 변경은 `secrets.onDidChange`로 반영한다.

## E. 빌드와 배포 (`build_client.sh` · `src/update/`)

### 빌드

```bash
./build_client.sh                # .vsix + dist/client 게시 → 기존 사용자에게 업데이트 알림 (ADR-0008)
./build_client.sh --no-publish   # 게시 없이 vsix만
```

⚠ **게시가 기본 동작이다.** 옵션 없이 빌드만 해도 그 서버 사용자 전원에게 알림이 나가므로 서버 계약 변경과 짝지어 검증한다. 테스트 게시: [`docs/ops/client-update-test.html`](../docs/ops/client-update-test.html).

### ⚠ `package.json`의 `version`은 배포 조건이다 (`src/update/`)

서버가 게시한 vsix 버전이 설치본보다 **높을 때만** 알림이 간다(`session_init.client_update` → `update/update-notice.ts`). version을 올리지 않으면 **아무에게도 전달되지 않는다**
(VSCode도 같은 버전 vsix를 업데이트로 보지 않는다). `build_client.sh`는 기록된 버전 그대로 빌드하므로 version은 직접 올린다.
- ⚠ **두 version은 한 세트다.** 같은 커밋에서 서버 `deepassist/__init__.py`의 `__version__`도 같은 번호로 올린다(서버 값은 증상이 없어 조용히 뒤처진다, 2026-09-03, `tests/test_version_alignment.py`).
- 판정부(`update/version.ts`)에 **`vscode`를 import하지 않는다**(순수해야 `test/update-version.test.js`가 esbuild로 번들해 돌린다).
- **다운로드 호스트는 매니페스트가 정하지 않는다.** 붙어 있는 서버 주소에서만 파생하고 `download_path`의 절대 URL은 무시한다. 리다이렉트는 **같은 호스트로만** 따른다.
- 폴링 타이머를 추가하지 않는다(`session_init`으로 충분, 수동 확인 `gtas.checkForUpdate`).
- 설치(`update/installer.ts`)는 **검증(sha256·크기)을 통과한 것만** 한다(막는 것은 전송 손상이지 서버 신뢰가 아니다).
- ⚠ **기대값은 내려받기 직전에 새로 얻는다**(`update-notice.refreshed` → `manifest_path` 재확인, 응답도 `normalizeUpdateInfo`). 접속 시점의 기대값과 클릭 시점의 바이트 사이에 재게시가 있으면
  "크기 불일치"로 죽고 `notified` 억제로 그 창이 갇혔다(2026-09-04).
  ⚠ **재확인 결과가 설치본보다 높지 않으면 설치하지 않는다**(알림 뒤 롤백이면 동의 없는 다운그레이드다). ⚠ **재확인 구간에도 진행 표시**를 한다(최대 10초 HTTP).
- ⚠ **실패는 단계로 갈라 알린다**(`InstallOutcome.stage`). `download`면 설치는 시도조차 않았고 받아 둔 파일도 없다.
- ⚠ **턴 실행 중에는 리로드를 제안하지 않는다**(리로드가 WS를 끊어 턴이 취소된다, ADR-0007). 미뤄 둔 제안은 **턴 종료와 재접속 양쪽**에서 다시 묻는다.
- ⚠ **`workbench.extensions.installExtension`은 폐쇄망에서 실패한다**(파일 `Uri`를 줘도 갤러리에 붙어 `No Servers`, 2026-08-27). 설치는 **내장 → CLI(`code --install-extension <vsix> --force`) →
  수동** 세 경로이고, 순서와 실패 경로(파일 보존 + `Install from VSIX...` 안내 + 명령 복사)를 지우지 않는다.
- ⚠ **오류 문구로 갈라 태우지 않는다**(`No Servers`는 버전에 따라 바뀐다). 언제나 CLI를 시도하고 실패하면 **양쪽 사유를 합쳐서** 낸다.
- ⚠ **CLI 탐색의 출발점은 `process.execPath`**(지금 도는 VSCode 자신)다(PATH에는 설치 루트만 들어가 `bin/code.cmd`를 못 찾았다, 2026-08-28 Windows). 다음 후보는 레이아웃 실측값이다:
  데스크톱 `appRoot`(`<설치>/resources/app`) → 두 단계 위 `bin/code`, 원격 서버 `<server>/bin/remote-cli/code`. Windows 확장자는 `PATHEXT` 순서다.
- ⚠ CLI 후보는 **절대 경로만** 쓴다(`execPath`가 비면 `dirname('')`이 `.`이 되어 워크스페이스의 `bin/code`를 실행한다, 실측 재현). 수동 설치 명령도 절대 경로로 주고, CLI를 못 찾았으면 명령 복사 버튼을 주지 않는다.
- 하위 프로세스는 **반드시 `shell-detector.spawnCapture()`**로 띄운다(동기 spawn 금지).
- ⚠ **CLI에는 이 창의 확장 폴더 · 사용자 데이터 · 프로필을 넘긴다**(`update/cli-target.ts` — `extensionPath` · `globalStorageUri` · `storage.json`의 `profileAssociations`(워크스페이스 → 프로필 id)와 `userDataProfiles`(id → 이름)).
  ⚠ `globalStorageUri`에는 프로필이 없다(1.148 — 기본이 아닌 프로필의 창도 `User/globalStorage/<확장 id>`). 빼면 CLI가 기본 위치 · 기본 프로필에 깔아
  확장 폴더를 바꿔 쓰거나 기본이 아닌 프로필의 창은 "설치 완료" 뒤에도 구버전이고 알림이 되풀이됐다(2026-11-28 실측). 프로필 이름을 못 찾으면 **깔지 않고** 수동 경로로 간다(기본 프로필에 깔면 거짓 성공).
  원격 · 개발 모드는 종전 인자다. ⚠ 다시 로드한 창의 버전 대조(`update-notice.checkAppliedAfterReload` — 설치를 보고한 버전을 `globalState`에 두고 다음 활성화에서 대조)를 지우지 않는다 — "명령이 0으로 끝났다" ≠ "새 버전이 돈다".
  고정 `test/update-cli-target.test.js` · `update-install-cli.test.js` · `update-notice.test.js`. 실측 `tools/harness/vscode_upgrade_e2e.py`(실제 VSCode · 실제 `build_client.sh` — 구버전 설치 → 알림 → 설치 → 다시 로드 → 같은 SDK 세션으로 이어짐.
  `--layout default|extdir|profile` · `--to-version`으로 작업 트리의 설치 코드를 잰다 — 설치하는 것은 **구버전의** 코드다). 하네스는 HOME만 격리한다(`--extensions-dir`로 격리하면 그것이 extdir 경우가 된다).
- ⚠ **vsix에는 코드 · 아이콘과 확장 루트의 `README.md`만 싣는다 — 그 밖의 문서는 싣지 않는다**(`test/vsix-contents.test.js` — `vsce ls`를 허용 목록과 대조하고 문서 확장자 · README · LICENSE · CHANGELOG를 따로 거른다).
  `.vscodeignore`는 빼는 목록이라 새 파일이 기본으로 실려 `test/**`(2026-11-10) · `CLAUDE.md`(1.2.10~1.4.0)가 사용자 PC로 나갔다. 문서는 `**/*.md` 등으로 빼고 README만 `!README.md`로 남긴다.
  README는 VSCode 확장 뷰의 상세 페이지 원본이다(vsce 2.32는 어차피 제외 규칙과 무관하게 싣는다 — `collectFiles`의 `!README.md`). 사용자 PC로 가는 문서이므로 내부 정보를 적지 않는다.
  실어야 할 새 코드 파일은 그 테스트의 `ALLOWED`에 올린다.
- 동작 노브는 `gtas.autoUpdate` **하나**다(`prompt`/`auto`/`off`, 판정 시점에 읽는다). ⚠ `off`여도 **서버 최소 요구 미달이면 알린다.** `auto`여도 **건너뛴 버전은 설치하지 않는다**(최소 요구
  미달이면 건너뛰기를 무시한다). `auto`의 설치 실패도 알린다(조용히 실패하면 영원히 구버전이다). 수동 확인은 **항상 묻는다.**

### ⚠ 기본 서버 주소는 빌드 시점에 주입된다 — 소스에 하드코딩하지 말 것

값은 리포 루트 `.env(.sample)`의 `GTAS_SERVER_URL` 하나로 관리하고 `build_client.sh`가 esbuild `define`으로 `__DEFAULT_SERVER_URL__`에 굽는다(확장은 서버와 다른 머신이라 `.env`를 런타임에 읽을 수 없다).
- 런타임 우선순위: VSCode 설정 `gtas.serverUrl` > 클라 환경변수 `GTAS_SERVER_URL` > 빌드 주입값. `/ws` 접미사는 `extension.ts`가 한 번만 정규화한다.
- `.env.sample`에는 **현재 배포 서버 주소가 기본값**으로 들어 있다. 배포 서버가 바뀌면 그 값을 고치고 다시 빌드한다.
- 값을 비우면(자리표시자 `<...>`도 같다) **기본값 없이** 빌드되고, 사용자가 `gtas.serverUrl`을 넣어야 한다(미설정이면 `activate`가 설정 열기 버튼과 함께 경고한다).
  - ⚠ 빈 값이면 **게시는 거부한다**(`--no-publish`는 통과, `--allow-no-url`로만 강행). 판정 SSOT는 `build_client.sh`의 `URLGUARD-BEGIN~END`다(`tests/test_client_url_guard.py`).
  - ⚠ **자리표시자도 빈 값이다.** `build_client.sh`의 `URLPLACEHOLDER` 블록이 esbuild.js와 같은 판정(꺾쇠 `<`·`>` 포함)으로 비운 뒤 가드에 넘긴다. 두 판정은 한 쌍이고 같은 테스트가 대조한다
    (2026-11-05까지 셸은 "주소 있음"으로 보아 주소 없는 vsix를 게시했다).
- ⚠ 빌드 때는 **셸의 `GTAS_SERVER_URL`이 `.env`보다 우선한다.** `build_client.sh`가 값과 출처를 찍는다(`unset GTAS_SERVER_URL` 후 재실행하면 `.env`).
- ⚠ **`gtas.serverUrl`에 값이 있으면 재빌드가 무력해진다**(우선순위 1위). 그래서 `activate`가 **실효 주소와 출처**를 출력 채널 첫 줄과 상태바 툴팁에 남긴다(`serverUrlSource`).
- ⚠ **설정 패널은 서버 주소를 읽지도 쓰지도 않는다**(숨긴 빈 `#server-url` input이 저장 왕복에 실려 `gtas.serverUrl`을 `""`로 지웠다, 2026-08-27, `test/settings-server-url.test.js`).

## 자주 하는 작업

- 확장을 바꾸면 version을 올린다("`version`은 배포 조건" 절). 설치 뒤 webview 캐시 때문에 **Reload Window**가 필요할 수 있다.
- `agent_complete` 뒤 `git.refresh`를 부르지 않는다(git 저장소가 없는 워크스페이스에서 Git 확장이 알림을 띄운다. SCM 뷰는 파일시스템 감시로 갱신된다).
- 워크스페이스에 `status_log_*.txt`류 상태 파일을 만들지 않는다. 상태 로그는 OutputChannel에만 쓴다.

## 검증

```bash
npm test                   # 클라 계약 테스트 (node --test + jsdom, 네트워크·VSCode 불필요)
npm run check-types        # tsc --noEmit
```

⚠ 렌더를 바꾸면 **음성 대조**로 판별력을 확인한다(방법론 [`docs/concepts/webview-render-testing.html`](../docs/concepts/webview-render-testing.html)). 기능별 고정 테스트는 각 절 끝에 있다.
- `test/chat-render.test.js` — **실제 `webview/chat/index.html`을 jsdom에 띄우고** `main.js`를 평가한다(손으로 흉내 낸 DOM은 "main.js가 참조하는 id가 index.html에 없다"를 놓친다).
  marked·DOMPurify·progress.js는 스텁이고 대상은 **렌더 배치**다(append 순서 · 델타/완결본 · 도구 카드 전이 · 추론 접힘 · 복사 범위 · 서브에이전트 요약 · 구버전 폴백 · `agent-current` 수명).
- `test/markdown-surface.test.js` — **그 배치에 스타일이 적용되는가**(`theme.css`·`chat/styles.css` 실물 인라인 → `getComputedStyle`): 전 표면 `md-body` · 목록 들여쓰기 · 긴 토큰 줄바꿈 ·
  표 스크롤 · 이름 말줄임. ⚠ **jsdom에는 레이아웃이 없어** 픽셀 좌표·오버플로 폭은 못 재고 원인 조건만 고정한다.
- `test/settings-render.test.js` — **"서버 메타 → 입력란 형태"** 계약(드롭다운 전환 · 선택값이 저장·연결 테스트에 실림 · 프로바이더별 분리 · 목록 밖 값 보정 · 재연결). ⚠ 이름이 아니라 **데이터**로 갈린다(ADR-0003).
- `test/markdown-sanitize.test.js` — **실물 marked + 실물 DOMPurify**. ⚠ **`ALLOWED_ATTR`에 넣는 것만으로는 속성이 살아남지 않는다**(URI-safe로 선언되지 않은 속성 값은 `ALLOWED_URI_REGEXP`로
  검사돼 `type="checkbox"`가 지워졌다). 면제는 `ADD_URI_SAFE_ATTR`로 주되 **`href`는 넣지 않는다.** `input`은 **체크박스 전용**이다(LLM 응답은 신뢰 대상이 아니다).

**하네스의 함정**(실측)
- `loadTs`로 번들을 올리기 **전에** vscode 스텁에 필요한 속성(`ViewColumn` 등)을 채운다(esbuild는 `import * as vscode`를 로드 시점의 복사본으로 만든다). 스텁에 기록장(`state.*`)을 더하면
  `__reset`에서도 비운다(앞 테스트의 흔적이 다음 테스트를 통과시킨다).
- node:test는 자식 프로세스 stdout에 결과 프로토콜을 싣는다. 모듈이 `console.log`를 찍으면(ws-client) 러너가 "Unable to deserialize cloned data"로 간헐적으로 죽는다(6회 중 5회).
  `t.mock.method(console, 'log', () => {})`로 조용히 시킨다.
- identity 테스트는 `tls`·`child_process`·`fs`까지 모킹한다(번들에 함께 든 http-dispatcher가 OS 인증서 저장소를 실제로 읽어 Windows에서 테스트당 최대 8초). CA 조립 여부는 `caProbe.reads`로 센다.
- `posted`의 postMessage 객체는 jsdom realm의 것이라 `assert.deepStrictEqual`로 바깥 리터럴과 비교하면 프로토타입이 달라 실패한다. 원시값만 비교한다. 분할 동치 스냅샷은 숨긴 진행·서브에이전트 패널의
  innerHTML을 비교하지 않는다(`hide()`는 내용을 지우지 않는다).
- jsdom(cssstyle)은 `border: none`을 longhand로 풀어 `r.style.border`가 `'medium'`이다. `borderStyle === 'none'`으로 묻는다.
- `loadChat({ realProgress })`는 실물 progress.js 전에 `setInterval`/`clearInterval`을 무효화한다(1초 interval이 살아 있으면 프로세스가 끝나지 않는다).
- root로 돌리면 `test/sdk-transcript-sync.test.js`의 쓰기 실패 테스트 1건이 실패한다(`chmod 400`이 root에게는 쓰기를 막지 못한다). 코드 회귀가 아니다(트러블슈팅 "`npm test` 1건이 root로 돌리면 실패한다").
