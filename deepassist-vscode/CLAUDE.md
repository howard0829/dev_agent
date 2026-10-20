# 모듈: vscode-client (`deepassist-vscode/`)

> 세션 스코프 컨텍스트. 전체 지도는 [`docs/module-map.md`](../docs/module-map.md), 파급 규칙은
> 루트 [`CLAUDE.md`](../CLAUDE.md) "변경 시 확산" 표.

## ⚠ 수정 전 계약 먼저 확인

명령/뷰/설정 ID는 `gtas.*`로 남아 있고(표시 이름만 DeepAssist), **서버와의 계약이 이 모듈의 존재 이유**다.
확장 내부 로직을 바꾸기 전에 서버 `protocol.py`·`CLIENT_TOOL_NAME`과의 호환을 먼저 확인할 것.

## 책임

- `src/connection/` — `ws-client.ts`(서버 WS), `auth.ts`. 서버는 `ws://<서버-IP>:8000`(localhost 아님).
- `src/executor/` — `tool-executor.ts`(위임 도구를 **자기 OS에서 native 실행**), `shell-detector.ts`,
  `dangerous-commands.ts`(위험 명령 차단은 **클라 책임** — 서버는 POSIX 셸 가정 안 함).
- `src/providers/` — chat/settings/status UI. `webview/` — 프론트(`chat/main.js` 등, 순수 JS + 로컬 lib).
  **채팅은 에디터 탭(`chat-panel.ts`) 하나이고 사이드바에는 Settings만 있다** — 아래
  "채팅 표면은 하나, 대화의 사본은 버퍼" 참조. Settings 뷰 등록의 `retainContextWhenHidden: true`는 지우지 말 것 —
  VSCode는 뷰를 panel·secondary sidebar로 옮길 때 일시적으로 hidden을 거치며, 없으면 그때마다 webview가 재생성돼 상태를 잃는다.
- `src/util/editor-target.ts` — **에디터에 파일을 여는 유일한 경로**. 채팅 webview가 있는 그룹을
  피해 컬럼을 고른다(`showFile`·`showDiff`·`focusFileColumn`). ⚠ `vscode.window.showTextDocument`를
  직접 부르지 말 것 — 수정 파일이 채팅 탭을 덮는다.
  채팅 탭이 닫혀 있으면 `fileColumn()`이 `undefined`를 돌려 **헬퍼 도입 전과 같은 동작**이다.
  설계·미결: [`docs/design/chat-surface-placement.html`](../docs/design/chat-surface-placement.html).
- `src/util/chat-group-lock.ts` — **우리 코드가 열지 않는 파일**(탐색기·LSP·다른 확장)이 채팅을
  덮지 않게 채팅 에디터 그룹을 잠그고 푼다. 아래 "채팅 표면" 불변식의 그룹 잠금 항목 참조.

## ⚠ 불변식: 채팅 표면은 하나, 대화의 사본은 버퍼 (`providers/`)

채팅은 **에디터 탭 하나**다(`ChatPanelProvider`). 에디터 탭은 X 한 번에 dispose되므로,
대화의 사본은 webview가 아니라 확장의 `TranscriptBuffer`가 든다. 탭이 다시 열리면
`ChatController`가 사본을 보내고(`transcript_replay`), 턴이 도는 중이었으면 그때까지의
내용을 재생한 뒤 **그 자리에서 live로 잇는다.**
설계·결정 근거: [`docs/design/chat-surface-placement.html`](../docs/design/chat-surface-placement.html).

- **채팅을 여는 경로는 `ChatPanelProvider.reveal()` 하나다.** 상태바 클릭·단축키·컨텍스트
  첨부·Settings 뷰 타이틀 버튼·첫 활성화·응답 요청이 모두 이것을 부른다. 다른 방법으로 열지
  말 것 — 사이드바 뷰 시절의 `gtas.chatView.focus`는 뷰가 없으면 **조용히 무동작**이라,
  하나만 남아도 "첨부는 됐는데 화면은 안 뜬다"가 된다(`test/chat-surface.test.js`가 고정).
- ⚠ **`reveal()`에 컬럼을 넘기지 말 것.** 이미 열린 패널이 부를 때마다 그 컬럼으로 옮겨진다.
- ⚠ **패널을 만들기 전에 탭 목록을 본다**(`editor-target.chatTabs()`). VSCode는 복원한
  webview 탭을 **처음 보일 때** provider에 넘긴다 — 채팅 탭이 다른 탭 뒤에 있으면 탭은
  있는데 `this.panel`은 비어 있다. 그냥 만들면 채팅 탭이 **둘**이 된다(실제 VSCode에서
  재현, 2026-09-27). 그 탭을 닫고 같은 자리에 만든다. 닫기를 기다린 **뒤에 패널을 다시
  확인**할 것 — 연달아 불린 앞의 호출이 먼저 만들었을 수 있다.
- ⚠ **attach ≠ ready.** webview는 `webview_ready`를 보낸 뒤에만 live 대상이다. 그 전에 온
  메시지는 기록만 되고 ready 시점의 리플레이로 간다. ready 절차(`_onWebviewReady`)는
  **스냅샷 → 리플레이 → 포커스 → 등록** 순이고 **중간에 `await`를 넣으면 안 된다** —
  동기로 끝나야 그 사이에 live 메시지가 끼지 못한다(끼면 글자가 겹치거나 빠진다).
  연결 상태는 리플레이 **뒤에** 보낸다 — 리플레이가 화면을 비우고 시작하기 때문이다.
- ⚠ **리플레이는 화면을 비우고 시작한다**(`handleTranscriptReplay`). webview의 내용만 다시
  로드되면(Reload Webviews · 다른 창으로 옮기기) 같은 webview가 ready를 또 보낸다. 이미
  그려진 것 위에 얹으면 대화가 두 번 보이고, 같은 `call_id`의 도구 카드 하나가 영영 돈다.
- ⚠ **재생은 항목 하나의 실패로 멈추지 않는다.** live는 메시지마다 핸들러가 따로 돌아 하나만
  잃는다. 재생이 멈추면 그 뒤가 전부 사라지고(실행 중 상태·대기 중인 요청 포함) 탭을 열
  때마다 되풀이된다. 실패 건수는 화면에 알린다 — 조용히 넘기지 말 것.
- ⚠ **기록을 위해 live 메시지를 고치지 말 것.** `postMessage`는 받은 그대로 전달한다.
  초안은 승인 요청에 수신 시각을 얹었고, 그 때문에 **탭을 열어 둔 사용자**의 카운트다운이
  확장의 시계를 따르게 됐다.
- ⚠ **live와 리플레이는 같은 `dispatch()`·`beginTurn()`을 돈다.** `webview/chat/main.js`의
  `replayMode`가 가르는 곳은 설계 §06의 표가 전부다. 표 밖에서 갈라지면 다시 연 탭의 화면이
  열려 있던 탭과 달라진다 — 분기를 더할 땐 `test/chat-replay.test.js`의 **분할 동치**
  (메시지 열을 모든 지점에서 잘라 비교)가 그 차이를 덮는지 확인할 것.
- ⚠ **재생이 끝난 webview는 처음부터 열려 있던 webview와 같은 상태다.** "중간에 합류했다"를
  기억하는 플래그를 두지 말 것 — 두는 순간 끊김 처리·턴 종료가 두 갈래가 된다.
- ⚠ **채팅으로 가는 메시지 종류를 새로 만들면 `transcript-buffer.ts`의 분류표에 올린다.**
  안 올리면 live로는 보이는데 **다시 연 탭에서만 안 보인다**(버퍼가 종류마다 한 번
  경고한다). 타임라인에 남는지 · 라이브 패널만 갱신하는지 · 스냅샷이 보내는지를 정해야 한다.
- ⚠ **버퍼의 병합 규칙은 webview의 렌더 규칙을 따른다.** 델타 병합(`block_id`)·diff 중복
  제거(`pendingDiffs`)는 webview가 하는 일을 그대로 옮긴 것이다. 한쪽만 고치면 화면이 갈린다.
- ⚠ **시각을 webview로 보내지 말 것 — 나이(`age`, ms)를 보낸다.** 확장 호스트와 webview는
  다른 머신에서 돌 수 있다(Remote-SSH·WSL·컨테이너). 확장이 찍은 시각을 화면의 시계와
  맞대면 어긋난 만큼 틀어진다(경과 시간 `-2:-30`, 120초짜리 요청에 남은 시간 210초).
  webview는 `Date.now() - age`로 **자기 시계의 시각**을 만든다.
- ⚠ **시각을 포착하는 곳에만 `at`을 넘긴다**(`ProgressTracker.start`·`onToolCall`·
  `AgentsTracker.onActivity`). 표시하는 곳은 실제 시계에서 시작 시각을 뺀다 — 그쪽까지
  기록 시각을 읽게 하면 타이머가 멈춘다.
- ⚠ **답을 받지 못한 요청 카드는 재생이 전부 끝난 뒤에 닫는다.** 끝난 턴의 재생 직후에
  닫으면, 사용자가 그 카드에 나중에 답한 경우(답은 뒤의 항목이다) 반영되지 않는다.
- 버퍼를 디스크에 쓰는 경로는 **하나뿐이다** — 세션 기록 보존(`gtas.transcript.enabled`)이 켜져 있고 활성
  대화가 있을 때 `ScreenPersister`가 그 대화 디렉토리의 `screen.json`(끝난 턴)·`screen-open.json`(열린 턴)에
  쓴다(v1.0.34~, 아래 "세션 기록" 절). 보존 기간·새로고침 삭제·전부 삭제가 대화와 함께 적용된다. ⚠ 다른 곳에
  따로 쓰지 말 것 — 그 정책 밖에 대화 본문이 남는다. 활성 대화는 **서버가 동기화를 알릴 때만**(노브
  `DEEPASSIST_TRANSCRIPT_SYNC`, 2026-10-11부터 기본 켬) 생기므로, 기능을 끄거나 서버가 끄고 있으면 예전처럼 **윈도우를
  리로드하면 대화가 사라진다**.
- ⚠ **재기동·복원은 `--extensionTestsPath`로 검증할 수 없다.** 그 모드에서 VSCode는 상태
  저장소를 메모리에만 둔다 — `globalState`도 탭 복원도 다음 실행에 이어지지 않는데, 자동
  열기가 다시 일어나 "복원됐다"처럼 **통과해 보인다.** 일반 실행으로 띄워 확인할 것
  (실측 방법: 설계 §11).
- ⚠ **채팅 그룹은 잠근다**(`util/chat-group-lock.ts`, v1.0.31). `editor-target.ts`는 우리 코드가
  여는 파일만 막고, 탐색기·LSP·다른 확장이 여는 파일은 **활성 그룹**에 열리므로 그룹 잠금이 맡는다.
  되돌리면 안 되는 것들(전부 실측 2026-10-10, VSCode 1.137 — 설계 §08):
  · **`panel.active`를 믿지 말 것.** `preserveFocus`로 만든 패널도 직후 true다. 인자 없는 잠금은
    활성 그룹에 걸리므로, "활성 그룹의 활성 탭이 채팅인가"를 확인한 순간에만 잠근다.
  · **비활성 그룹은 파일 URI로 가리킨다** — 잠금 명령에 URI를 넘기면 그 파일의 그룹에 작용하고
    포커스를 옮기지 않는다. 같은 파일이 다른 그룹에도 있으면 그쪽이 풀리므로 쓰지 않는다.
  · **`onDidDispose` 시점의 탭 목록으로 판단하지 말 것.** 옛 상태이고, 탭이 먼저 빠지고 그룹
    제거는 나중에 온다. 그 사이의 빈 그룹에 focus를 보내면 VSCode가 그룹을 **새로 만든다**
    (통합 실측에서 빈 그룹이 남는 결함으로 재현). 목록이 따라잡기를 조건으로 기다리고, 빈 그룹은
    `closeEmptyGroups`와 그룹 수로 "곧 닫힐 그룹"인지 가린다.
  · 잠긴 그룹도 `viewColumn`을 명시하면 열린다 — `fileColumn()`의 채팅 컬럼 회피를 지우지 말 것.
  · 같은 그룹은 패널 수명 동안 한 번만 잠근다(사용자가 자물쇠로 푼 것을 존중).
  정책 고정은 `test/chat-group-lock.test.js`. 단위 테스트는 **우리가 무엇을 부르는가**까지다 —
  잠금이 실제로 파일을 다른 그룹으로 보내는지는 실제 VSCode에서만 확인된다(설계 §08 통합 실측).
- ⚠ **webview sandbox에는 `window.prompt`가 없다**(호출 즉시 `null` — "수정 요청"·"되돌리기" 버튼이 무반응으로 보인다).
  카드의 텍스트 입력은 `request_input{kind, requestId}` → 확장 `showInputBox` → `input_result{kind, requestId, cancelled}`
  왕복이며, 응답 전까지 카드 버튼을 잠그고 `cancelled`(ESC)는 버튼 복원만 한다.
- ⚠ **승인·질문 카드의 클릭은 pending만 만들고 `approval_ack`/`clarification_ack{ok}`로 확정한다** — 확장이 `wsClient.send`
  결과를 돌려준다. 미연결에서 `send`가 조용히 실패하면 카드만 잠긴 채 서버는 응답을 못 받아 120초 뒤 자동 처리되는
  회귀가 있었다. `ok=false`면 재시도 가능 상태로 되돌린다.
- 답변 복사(`copyAgentMessage`)는 `ClipboardItem`으로 `text/plain`(마크다운 원본)과 `text/html`(렌더 HTML)을 함께 쓴다 —
  에디터·터미널은 평문, Word·Confluence는 서식. `ClipboardItem`이 없거나 거부되면(구 Electron) `writeText`로 마크다운만.
- `deserializeWebviewPanel`은 `webview.options`를 다시 설정한다 — 윈도우 reload 뒤 복원된 패널에서는 options가 휘발될 수 있다.
- `session_init.apps`는 서버가 보내지 않는다(다중 앱은 전신 g-tas의 개념). `renderAppSwitcher`는 목록이 비면 영역을 접는다 —
  "앱 정보 없음" 안내를 되살리지 말 것(없는 기능의 부재를 헤더에 상시 노출했다).
- `progress.js`의 `_renderToolTimeline()`은 `render()`에서 부르지 않지만 함수와 `state.toolEntries` 수집은 남겨 둔다 —
  인라인 카드에 문제가 생기면 한 줄로 복구하기 위함. 되돌릴 일이 없다고 판단되면 둘을 함께 제거.

## ⚠ 불변식: 스킬 — `/` 팝업 · 입력창 앞 칩 · 내 스킬 (`webview/chat/` · `src/skills/` · ADR-0014)

진입점은 채팅 입력창의 `/` **하나**다(드롭다운 기각). 설계: [`docs/design/skills-ui.html`](../docs/design/skills-ui.html) §07·§10.
- ⚠ **팝업은 서버 카탈로그(`session_init.skills`)만 그린다** — 그리고 id 접두가 `deepassist:`·`mine:`인 것만. CLI 내장 스킬은
  보이지 않고, 칩 없이 친 `/code-review`는 종전대로 평문으로 나간다(D14). `skills` 키가 **없으면 구 서버**다 — 팝업을 열지 않는다.
- ⚠ **키 처리 순서를 바꾸지 말 것**(`handleSkillKey` — 기존 Enter 경로 **앞**): 팝업이 열려 있고 IME 조합 중이면 아무것도 하지
  않는다(전송되지 않게) → 고를 행이 있으면 ↑↓·Enter·Tab·Esc → 팝업이 닫혀 있고 커서 맨 앞이면 Backspace가 칩을 `/이름`으로 되돌린다.
  **빈 카탈로그는 Enter를 가로채지 않는다** — 스킬 0개 서버의 입력 동작·placeholder가 종전과 같아야 한다(`test/chat-skill-popup.test.js`).
- ⚠ 칩은 **본문과 같은 규칙**으로 비운다 — `submitPrompt`가 `true`일 때만(D5). 쓸 수 없는 칩(`chipAvailability`)으로는 보내지 않는다.
- ⚠ 말풍선 배지는 `.message-content`의 **형제**이고 **id 접두로만** 만든다 — 카탈로그를 보면 재생과 live가 갈린다.
- ⚠ 칩은 textarea 스크롤을 따라 움직이고(`syncChipScroll`) 높이 재계산은 `resizeInput()` 하나다 — 고정 칩은 스크롤된 줄을 덮는다.
  칩 폭은 `text-indent`로 첫 줄만 비운다. jsdom은 레이아웃이 없어 측정 폭이 0이면 글자 수로 어림한다 — 테스트용 분기이니 지우지 말 것.
- placeholder는 `updatePlaceholder()`만 쓴다(첫 `applyMode` 전에는 index.html의 정적 문구).
- 확장: `user_message.skill`은 **있을 때만**(`ws-client.sendPrompt`의 마지막 인자) · **원본 `auto`면 버린다**(자동 이어가기가 스킬을
  다시 돌리면 위임 도구 부수효과가 반복된다) · 버퍼 사용자 항목에 `skill?` · 설정 패널은 `skills_state`(보기 전용 — 여기서 고르지 않는다).
- ⚠ 스킬 id 형식(`SKILL_ID_RE`)은 서버와 **복제**다 — `tests/test_skill_id_pair.py`가 대조한다.

### 내 스킬 — PC 폴더 원본 → 서버 세션 사본 (`src/skills/`)

원본은 확장 호스트가 도는 머신의 `gtas.skillsDir`(기본 `~/.deepassist/skills`, **`scope: machine`** — 리포의 `.vscode/settings.json`이
리포 안 폴더를 가리키게 두면 그 파일이 서버로 가고 삭제가 리포 안에서 돈다)의 `<이름>/SKILL.md`다. 원격 개발이면 원격 홈이다.
- ⚠ **원격 창에는 로컬 PC의 `gtas.skillsDir`가 새어 들어온다**(VSCode 1.137 실측 — 로컬 사용자 설정을 원격 확장의 스키마 등록 전에 읽어
  `machine` 범위로 거르지 못한다). 그래서 `resolveSkillsDir`는 **이 호스트의 절대 경로가 아닌 값**을 버리고 기본 폴더로 가며 출력 채널에
  남긴다(`skillsDirProblem`). 같은 계열 OS의 절대 경로는 구분할 수 없다 — 경위: [트러블슈팅](../memory/trouble_shootings/vscode-client.md).
- ⚠ **서버가 광고할 때만 보낸다**(`session_init.config.user_skills === true` — 연결 단위). 끊기면 광고를 내리고 다음 `session_init`까지
  보내지 않는다(`SkillsState.onConnection` — `onConnectionChange`는 콜백이 하나뿐이라 `extension.ts`의 기존 콜백에서 부른다).
- ⚠ **가장 최근 읽기만 보낸다**(`SkillsState.gen`). 먼저 시작해 늦게 끝난 폴더 읽기가 더 큰 seq로 보내면 서버가 옛 집합을 최신으로
  받는다(2026-10-11 구현 중 발견 — `test/skill-sync.test.js`). 결과는 마지막으로 보낸 seq보다 작으면 버린다.
- ⚠ 컨트롤러가 들고 있는 마지막 결과(`lastSkillsResult`)는 **`session_init`에서 비운다** — 안 비우면 탭을 닫은 채 재접속한 뒤 이전
  연결의 결과가 새 탭에 가서 `mine:*` 칩이 잘못 살아난다(V18). 다시 연 탭에는 `session_init` **뒤에** 보낸다.
- ⚠ 사용자 스킬 규칙(`skill-rules.ts`)은 서버 `deepassist/skills.py`의 **사본**이다 — 바꾸면 서버와 공용 말뭉치
  (`test/fixtures/skill-rules-corpus.json`)를 같은 커밋에서(`tests/test_skill_rules_pair.py` · `test/skill-rules.test.js`).
- ⚠ 새 스킬·편집은 `editor-target.showFile(uri, { preview: false })`로만 연다 — `showTextDocument` 직접 호출은 채팅 탭을 덮는다.
  삭제는 모달 확인 + 안전장치(직접 자식 · 이름 규칙 · 링크 아님 · SKILL.md 있음, `skill-folder.deleteSkill`)를 모두 통과할 때만.
- 입구는 셋이다(같은 `SkillActions`): 명령 팔레트(`gtas.newSkill`·`gtas.importSkill`·`gtas.openSkillsFolder`) · 설정 패널 버튼 · `/` 팝업
  바닥의 "＋ 새 스킬 만들기"(서버가 내 스킬을 받을 때만 보인다 — `skill_action`).
- 와처(`RelativePattern(Uri, '**')`) + VSCode 저장 이벤트(`onDidSaveTextDocument`)로 동기화를 건다. 워크스페이스 밖 폴더 와처는 macOS
  데스크톱과 Linux(Remote-SSH 확장 호스트)에서 실제로 발화했다(2026-10-11, 0.75초 안팎) — **Windows는 미확인**이라 저장 이벤트를 보강으로
  둔다. ⚠ 저장 판정은 `isInsideDir`(`path.relative`)로 — 문자열 접두 비교는 Windows에서 `Uri.fsPath`의 소문자 드라이브 문자에 어긋나
  보강이 한 번도 발화하지 않았다. 어느 쪽이든 다음 `session_init`이 전체를 다시 보낸다.
- 템플릿의 `argument-hint` 값은 따옴표로 감싼다 — 맨 `[…]`은 YAML 배열이라 VSCode가 SKILL.md를 오류로 표시한다.

## ⚠ 불변식: 실행 중 추가 지시 — 광고한 연결에서만 입력을 연다 (`webview/chat/` · `providers/` · ADR-0015)

턴이 도는 동안 보낸 글은 새 요청이 아니라 **진행 중 작업에 주는 지시**다(`user_steer`, v1.2.0). 전달은 서버·CLI 큐가 하고
클라는 보내기·칩 상태·마감만 한다. 설계: [`docs/design/mid-turn-steering.html`](../docs/design/mid-turn-steering.html) §08·§09.
- ⚠ **광고(`session_init.config.steer === true`)가 있을 때만** `beginTurn`이 입력창을 열어 둔다(전송 버튼 "추가 지시" · 중지 버튼·
  칩 잠금은 그대로). 없으면(구 서버) 종전대로 잠근다 — `busy` 경로는 지우지 않는다. 롤백은 서버 `.env`의 `DEEPASSIST_STEER=0` 한 줄.
- ⚠ 추가 지시는 새 말풍선이 아니라 **타임라인의 `.steer-seg`**다 — 말풍선을 세우면 `agent-current`가 그 위에 남아 이후 답변이
  추가 지시보다 위에 쌓인다. `.agent-seg`가 아니므로 복사·mdSource·"마지막 세그먼트와 같으면 무시" 판정에서 **구조상** 빠진다.
  본문은 텍스트로 넣는다(`mdInto` 아님).
- ⚠ 확장의 `_sendSteer`는 `_sendUserPrompt`와 **다른 경로**다 — 턴 번호 · 자동 이어가기 횟수 · 첨부 비움 · 상태바 "실행 중"을
  건드리지 않는다. `buffer.recordSteer`는 **열린 턴이 없으면 기록하지 않는다**(`recordUser`처럼 턴을 열면 닫을 `agent_complete`가
  없어 다시 연 탭이 영원히 실행 중이 된다). 열린 턴이 없으면 서버에 묻지 않고 `rejected: not_running`을 돌려준다(서버의 답과 같다).
- ⚠ **상태는 앞으로만 간다**(§09). `agent_complete.steers`가 최종이고, 늦게 온 `steer_status`(중지 경로의 `dropped`는 `agent_complete`
  **뒤**에 온다)는 종결된 칩을 바꾸지 않는다. 서버 답을 못 받은 `sending` 칩은 턴 종료에 **두고**(그 답이 `not_running`으로 와 즉시
  다음 메시지로 나간다), 끊김·새 세션에서는 닫는다(`closeOpenSteers` 하나).
- ⚠ 닫힌 창에 온 것(`rejected: turn_ending`·`not_running`)을 **보내는 주체는 확장 하나**다 — 버퍼 `pendingSteers`(닫힌 턴까지 ·
  처리한 것 제외)로 판정해 `agent_complete` 뒤, 또는 턴이 끝난 뒤 늦게 온 거절이면 곧바로. 열린 탭이 있으면 `steer_resend`로 webview가
  `submitPrompt`를 돌리고(말풍선·잠금은 webview의 일이다), 없으면 확장이 직접(`direct`). `steer_resend`는 기록하지 않는 ONE_SHOT이다.
  중지한 턴이면 보내지 않는다. 모드는 **그 지시가 들어간 턴의 것** — 모드 버튼은 턴 도중 잠기지 않아 `currentMode`를 쓰면 안 된다.
- ⚠ **종결된 칩을 그 뒤에 어떻게 처리했는지(다시 보냄 · 다음 메시지로 보냄 · 보내지 않음 · 보내지 못함)는 확장이 기록한다**
  (`steer_settled{ids, sent, how}` — 버퍼 TIMELINE, live와 재생이 같은 `dispatch`). webview가 스스로 표시를 바꾸지 말 것 — DOM에만
  남으면 탭을 다시 열었을 때 이미 보낸 지시에 "다시 보내기"가 되살아나 **같은 지시를 두 번 보낼 수 있었다**(2026-10-12 실 동작 검증).
  webview는 다시 보내는 메시지에 원래 칩을 `settles{ids, how}`로 싣고(서버로는 나가지 않는다), 자기가 보낼 수 없었으면
  `steer_resend_failed`를 보낸다. 결과를 기다리는 동안의 중복은 `resendInFlight`가 막는다.
- ⚠ 턴 도중 입력창이 열려 있으므로 `ta.disabled`만 보던 게이트는 `turnRunning`도 봐야 한다(`updatePopup` · 칩 Backspace 되돌리기).
  `/`로 시작하는 본문은 보내지 않고 안내한다(CLI가 명령으로 읽어 미룬다, D8) · 칩이 있으면 거부 · IME 조합 중 Enter는 보내지 않는다
  (추가 지시는 철회가 없다) · 상한(`steer_limits`)은 보내기 전에 거른다. 글은 언제나 입력창에 남는다(D15 규칙).
- `steer_status`는 버퍼 분류표의 **TIMELINE**이다(재생이 칩에 다시 적용). `extension.ts`의 `on('steer_status')` 등록이 없으면
  분류표와 무관하게 webview에 닿지 않는다. 토스트는 띄우지 않는다(`busy`와 같은 판단).
- 고정: `test/chat-steer.test.js`(jsdom · 실물 `index.html`) · `test/chat-controller.test.js` · `test/transcript-buffer.test.js` ·
  `test/chat-replay.test.js`(추가 지시가 있는 턴의 분할 동치 — `look()`에 전송 라벨·placeholder) · `test/chat-steer-reopen.test.js`
  (실물 컨트롤러 ↔ 실물 webview **양방향** — 칩 처리 뒤 탭 다시 열기. 버퍼에 손으로 넣은 열만 재생하는 분할 동치는 이 왕복을 못 본다). ⚠ 실제 VSCode(IME · 포커스 ·
  스크롤 · 다중 창)는 jsdom이 덮지 않는다 — 운영 노브를 켜기 전에 노브 켠 인스턴스로 확인할 것(설계 §12 2단계).

## ⚠ 불변식: 세션 기록은 클라가 보존한다 (`src/transcript/`)

서버가 복제해 보내는 SDK 세션 기록(`sdk_transcript_append`·`commit`)을 **확장 전역 저장소**
(`globalStorageUri/transcripts/`)에 둔다 — 워크스페이스에 두면 사용자의 git 작업 트리를 오염시킨다.
설계: [`docs/design/client-owned-transcript.html`](../docs/design/client-owned-transcript.html)(Phase 1 동기화 · Phase 2 복원·자동 이어가기 · Phase 3 재시작 후 이어가기).

- ⚠ **줄은 불투명 문자열이다.** 받은 문자열에 개행을 붙여 그대로 쓴다. `JSON.parse` 후 다시 직렬화하면
  큰 정수·부동소수 표기가 바뀌어 서버 파일과 바이트가 달라진다(복원 시 서버가 거절한다).
- ⚠ **"내 끝"은 파일 크기가 아니라 서버가 준 `next_offset`의 기록이다.** 조각의 바이트 수가 오프셋
  차이와 다르면 쓰지 않는다(`invalid`). 확인응답 전에 `meta.json`을 원자 교체로 먼저 쓴다.
- ⚠ **저장소 작업은 큐 하나로 세운다**(`SdkTranscriptSync.enqueue`) — 대화 생성이 큐에 있는 동안
  온 턴 확정·commit·닫기·삭제는 **id를 큐 안에서 읽는다.** 큐 밖에서 읽으면 첫 턴의 기록이 빠지고,
  재접속이 생성보다 빠르면 대화를 통째로 지운다(두 결함 모두 테스트가 실제로 잡았다).
- ⚠ **턴 번호(`client_turn`)는 실제로 전송된 메시지에만 확정한다** — `WSClient.sendPrompt`가 성공
  여부를 돌려준다. `busy` 거절은 서버가 돌려준 번호를 무효로 한다.
- **보존 정책(D16)**: 기본 켬(`gtas.transcript.enabled`) · 클라가 마지막으로 갱신한 때부터 **3일**
  (`retentionDays`, active·closed 구분 없이) · 총량 500MB 넘으면 오래된 closed부터 · 새로고침한
  대화는 **기본 즉시 삭제**(`onRefresh` 정책 하나로 모았다 — 설정 `gtas.transcript.onRefresh`=`keep`이면 목록에 남긴다,
  Phase 4) · 명령
  `gtas.deleteTranscripts`. 지울 때는 `transcripts/` 바로 아래의 **uuid 이름 디렉토리만**.
- **재접속하면 사용자 조작 없이 복원한다**(v1.0.33). 서버가 `session_init.transcript.restore`를 알리면
  보존한 메인 기록을 `sdk_transcript_restore_*`로 올리고, 그동안 `connection_state.restoring`으로 전송을
  막는다. ⚠ `extension.ts`는 **`session_init`을 webview에 보내기 전에** `onSessionInit`을 부른다 — webview는
  `session_init`을 받는 순간 전송을 허용하므로, 뒤집히면 그 사이 메시지가 복원보다 먼저 나가 `late`로 거절된다.
  ⚠ **`onConnection`은 상태 표시줄보다 먼저** 부른다 — 상태 표시줄이 끊김에서 실행 중을 풀기 때문에,
  늦게 부르면 "실행 중에 끊겼다"(D17 ①)를 기록하지 못해 자동 이어가기가 영영 걸리지 않는다.
- **중단된 턴의 자동 이어가기**(D14·D17) — 복원한 기록이 마지막 commit 뒤를 포함하고 ①끊김으로 중단(사용자가
  **중지한** 턴은 아니다 — `noteStopRequested`) ②10분 이내 ③연속 2회 미만 ⑤클라 설정
  `gtas.transcript.autoContinue`·서버 노브 모두 켬이면 `continue_offer{auto}`를 낸다. ④(입력창·첨부)는 받는 쪽이 본다:
  ⚠ **열린 webview가 있으면 webview가 판단해 보낸다**(`user_message.auto`). 입력창은 webview 스레드의 상태라
  확장이 보고를 받아 판단하면 그 왕복 사이의 타이핑과 경합한다(2026-10-11 — `draft_state`·`external_turn`을
  이 이유로 폐기했다). 열린 webview가 없으면 확장이 보내고, 못 보내면 버퍼에서 거둔다(`retractUser` — 남기면
  다시 연 탭에 보낸 적 없는 말풍선이 뜬다). 첨부가 남아 있으면 어느 쪽이든 보내지 않는다. 걸리면 이유를 단
  제안만 띄운다(webview가 거절하면 `continue_declined`로 이유를 저장본에 남긴다). 횟수는 **실제로 나간 것만**
  센다(`noteUserMessage(auto)`). 제안의 저장본은 언제나 `auto: false`다 — 다시 연 탭이 자동 전송을 반복하면 안 된다.
  ⚠ **새 서버 세션마다 떠 있던 제안을 내린다** — 맥락을 잃은 뒤 누르면 새 대화의 첫 메시지가 "이어서 진행해 줘"가 된다.
- **복원할 수 없으면 채팅에 남긴다**(설계 §08 어긋남 안내 표). 복원 실패(`context_restore_failed`+사유)·일부만
  복원(`context_partial_restore` — 기록 없는 턴 수)·퇴거는 **언제나 카드**다. 기능 미지원(`context_reset`)만 같은
  화면 사본에 카드 한 번, 그 뒤는 상태 표시줄(§18 R3 — 새로고침에서 풀린다). 서버가 `restorable: false`를 알렸거나
  이 PC에 메인 기록을 쓰지 못했으면(`client_io_error`) 올리지 않는다.
- ⚠ **복원 세대**(`restoreGen`) — 뒤에 온 재접속·새로고침이 앞의 복원을 대신한다. 대신된 복원은 결과를 버린다
  (안 그러면 늦게 돈 앞의 복원이 `late`로 실패해 방금 복원한 대화를 닫고, 새로고침한 화면에 옛 실패 카드가 뜬다).
  복원 결과를 기다리던 중 **끊기면 대화를 닫지 않는다** — 다음 재접속이 같은 기록으로 다시 복원한다.
- **close 4409는 퇴거다**(다른 창·PC가 같은 대화를 복원했다). 재연결은 하되 복원하지 않는다 — 되찾으면
  그쪽을 다시 쫓아낸다. 서버 `ws/registry.EVICT_CLOSE_CODE`와 `EVICTED_CLOSE_CODE`가 한 세트.
- ⚠ **연결된 뒤에도 `session_init` 전에는 보내지 않는다**(`connection_state.session_ready`, 2026-10-11). 소켓이 열린
  뒤 `session_init`까지의 틈에 보낸 메시지는 복원보다 먼저 서버에 닿아 복원을 `late`로 지게 했고, 첫 연결이면 대화가
  저장되지 않았다. `ChatController`가 연결마다 `sessionReady`를 내리고 `session_init`에서 세운다.
- ⚠ **끊긴 동안 webview는 전송을 막고 입력을 보존한다**(D15, `main.js` `send()`의 `serverConnected`).
  예전엔 말풍선만 그리고 글을 지운 뒤 확장에서 버려졌다. `session_init`도 연결됨으로 본다 — 서버와
  연결된 뒤에만 오고, 다시 연 탭의 스냅샷에서는 곧바로 실제 `connection_state`가 바로잡는다.
- **VSCode를 다시 열어도 이어간다**(Phase 3, v1.0.34, 설계 §24). 활성 대화 id를 `workspaceState`
  (`gtas.transcript.activeConversation`)에 두고, 기동 때 `SdkTranscriptSync.adopt()`가 되찾아 화면 사본을
  `ChatController.restoreScreen()`으로 되살린다. 맥락은 연결 뒤 Phase 2 복원이 되살린다.
  v1.0.34 초기의 한 파일 형식(`screen.json`에 `open`이 함께 든 것)은 읽기 호환(`history.open` 폴백)으로 남아 있다 —
  지우면 그 버전으로 저장된 대화의 열린 턴을 잃는다.
  ⚠ **채팅 패널 serializer 등록보다 먼저** 되살린다 — 복원된 탭의 ready 리플레이가 빈 버퍼를 받으면 안 된다.
  ⚠ **창 간 잠금(`lease.json`)을 쥔 창만** 그 대화를 쓴다. 같은 워크스페이스를 연 두 창이 같은 대화를
  되찾으면 서로를 4409로 쫓아내는 순환이 된다(§18 P10). ⚠ **쥐기는 배타적이어야 한다** — 내용을 다 쓴
  임시 파일을 `link`로 놓는다. "쓰고 다시 읽어 확인"으로 되돌리지 말 것: 동시에 쓰면 둘 다 자기 것으로
  읽는다(300회 중 299회). 갱신은 제자리 원자 교체(옮겼다 되놓으면 빈 틈에 살아 있는 잠금을 빼앗긴다).
  묵은 잠금 = 10분 무갱신 · 주인 프로세스 없음 · 부팅 시각/시작 표식 다름. 잠금을 **빼앗기면**
  대화를 놓고 서버에 다시 연결한다(`onLeaseLost` — 같은 연결이면 서버가 그 대화를 기억한다). 잠금이 없고
  **대화가 지워졌으면** 카드 없이 디스크 연결만 끊는다. 4409를 당했어도 같은 PC의 살아 있는 창이 잠금을
  쥐고 있으면 그 대화를 닫거나 포인터를 거두지 않는다(이긴 창의 것이다). 포인터는 살아 있는 다른 창의
  대화를 가리키면 덮지 않는다.
  ⚠ 재시작으로 끊긴 턴은 **자동으로 이어가지 않는다** — 창을 닫은 것은 사용자다(D17 ①). 제안만 띄운다.
  ⚠ 화면 사본 저장은 **스로틀**이다(디바운스면 긴 스트리밍 동안 한 번도 쓰지 않는다). 끝난 턴은 판번호가
  바뀔 때만, 열린 턴은 15초마다 — 통째로 자주 쓰면 긴 턴 하나에 수백 MB를 쓴다. 쓸 곳이 없으면 직렬화도
  하지 않는다(기능 꺼짐의 CPU 비용 0) — 단 그때 **저장한 것으로 치지 않는다**(dirty 유지). 대화 생성이 큐에 있는 동안의
  변경을 저장됨으로 치면 끝난 턴 파일이 영영 쓰이지 않았다(2026-10-11). 끝난 턴의 판번호(`historyRev`)는 `closed` 배열의
  정체성·길이·`truncated` 변화로만 올린다 — `closed`는 push·filter·reset(새 배열)로만 바꾸고 제자리 수정은 열린 턴 안에서만. 화면 사본은 디스크에서 온 데이터다 — 되살리기는 항목을 검사하고
  `activate`에서 감싼다(손상된 한 줄이 기동 전체를 죽였다). 기동은 보존 정리를 기다리지 않는다(되찾기가 먼저).
  종료 시 `deactivate`가 **복원 대기를 먼저 끝내고**(`stopWaiting`) 마저 쓰고 잠금을 푼다(상한 4초).
- **저장된 대화 목록**(Phase 4, v1.0.36, 설계 §27) — 명령 `gtas.showConversations` · 채팅 헤더 🗂.
  ⚠ **UI 진입점은 지금 꺼져 있다**(2026-10-11 사용자 요청 · 추후 재사용) — `src/features.ts`의 `CONVERSATION_LIST_ENABLED` 하나가
  헤더 버튼(`index.html` 기본 `hidden` → `chat-panel.conversationsButton`) · 팔레트 노출(context key `gtas.conversationListEnabled`) ·
  명령 가드를 함께 정한다. 기능 코드·저장소·서버 계약은 그대로다 — 다시 켤 때는 이 값과 `test/conversation-list-flag.test.js`의 기대값만. ⚠ **전환은 재시작 후
  이어가기와 같은 길이다**(`switchTo` → `replaceScreen` → 세션 리셋 + 재연결 → Phase 2 복원) — 서버 계약을 늘리지 말 것.
  지금 대화는 지우지 않고 닫아 남긴다. 화면 사본은 전환 전에 `flush`한다(저장이 스로틀이다). 턴·복원 중에는 열지 않는다.
  같은 워크스페이스의 대화만 이어간다(다른 프로젝트의 경로를 가리킨다). 고른 대화의 중단된 턴은 제안만(D17 ①).
  새로고침 버튼의 기본은 **삭제 그대로**(D16) — `gtas.transcript.onRefresh`=`keep`이면 남긴다. 고정: `test/transcript-restart.test.js`.
  ⚠ 되돌리면 안 되는 것(2026-10-11 검증):
  · **전환·보관한 새로고침 뒤 다음 session_init 전에 온 조각·commit은 이전 대화의 것이다**(`draining`) — 서버 세션은
    아직 이전 대화다. 지금 대화로 보내면 이전 대화의 기록이 고른 대화에 섞이고 그 복원이 이전 대화의 맥락을 올렸다.
    전환 전 `waitForCommit`(상한 3초)으로 마지막 commit을 기다린다.
  · **전환 중에는 전송을 막는다**(`ChatController.setSwitching` → 다음 session_init이 푼다). 표시는 큐를 타지 않고 **동기로**
    세운다(큐가 밀려 있어도 전송이 끼지 못하게, D15). 복원 성공 뒤에는 차단을 **먼저** 풀고 자동 이어가기를 낸다.
    ⚠ session_init이 바꾼 `sessionReady`·`switching`은 **`connection_state`를 다시 보내야** 열린 탭에 닿는다 — webview의
    `restoring`·라벨은 그것으로만 바뀐다. 빠뜨리면 "새 대화 시작" 뒤 전송이 막히고 라벨이 "연결 중…"에 머문다(v1.0.37 수정,
    `test/chat-session-ready.test.js` — 실물 컨트롤러와 jsdom webview를 잇는다).
  · **보관 정책의 새로고침도 리셋 전에 `waitForCommit`** — 서버의 리셋은 진행 중인 마지막 동기화를 버린다(`extension.ts`).
  · **복원에 실패해 닫힌 대화는 사유를 본다**(`PERMANENT_RESTORE_FAILURES`) — 같은 사본으로 다시 실패할 사유면 고를 수 없다.
  · **보관 정책의 새로고침은 비우기 직전의 화면을 남긴다**(`onBeforeReset` → `archiveScreen`) — 새로고침은 버퍼를 먼저
    비운다. 안 남기면 빈 화면이나 반쯤인 마지막 턴이 남았다.
  · 전환은 남은 퇴거 표시를 지우고, 포인터는 `claimPointer`로만(살아 있는 창의 포인터를 덮지 않는다). 다른 PC가
    이어받아 닫힌(`evicted`) 대화는 이어갈 수 없다 — 올리면 서로 4409로 쫓아낸다.
  · **화면 사본은 대화마다 범위가 있다**(`screen_from_turn`) — 맥락을 잃은 뒤 시작한 대화의 화면에 이전 대화의 턴이
    섞여, 고르면 모델이 모르는 턴이 보였다.
  · 목록 제목은 첫 메시지의 첫 줄이고, 스킬로 시작한 대화는 `/이름 본문` 형태로 만든다 — 본문 없이 스킬만 보낸 대화도
    제목이 비지 않는다.
- 고정: `test/sdk-transcript-store.test.js` · `test/sdk-transcript-sync.test.js`(복원·안전장치) ·
  `test/transcript-restart.test.js`(재시작 — 두 창 · 잠금 잃음 · 되찾지 않는 경우) · `test/screen-persister.test.js` ·
  `test/chat-controller.test.js`(턴 번호·자동 이어가기) · `test/chat-disconnect.test.js`(전송 차단) ·
  `test/chat-continue.test.js`(복원 중 차단·제안·자동 이어가기 표시) · `test/ws-reconnect.test.js`(4409).
  ⚠ `extension.ts`의 배선 순서 둘(위)은 단위 테스트가 덮지 않는다 — 확장 호스트에서 확인할 것.

## ⚠ 불변식: 중단 시 클라 리소스 회수

사용자가 **"종료"/"재연결"** 을 누르면 사용자 PC에서 돌던 위임 도구도 함께 멈춰야 한다 —
아무도 결과를 읽지 않을 빌드/검색이 계속 도는 것을 막는다. 담당이 갈린다:

- **"종료"** → 서버가 `tool_cancel {id}`을 보낸다 → `ToolExecutor.cancel(id)`.
- **"재연결"/연결 끊김** → **소켓이 없어 서버는 통지할 수 없다.** 클라가 스스로 회수해야 한다:
  `wsClient.onConnectionChange`에서 `connected === false`면 `ToolExecutor.cancelAll()`.

`ToolExecutor._inflight`(id→`{ctrl, tool}`)가 근거다. 중단을 **실제로 반영하는 도구는
`ToolExecutor.ABORTABLE`에 등재된 것뿐**이다 — Bash=SIGKILL, WebSearch/WebFetch=fetch abort,
Glob/Grep=walk·파일 루프에서 `signal.aborted` 검사 후 부분 결과 반환. 나머지(Read/Write/Edit·
VSCode API 계열)는 밀리초 단위로 끝나거나 취소 가능한 API가 없어 제외한다.
`cancel()`은 `'aborted' | 'not-abortable' | 'not-found'`를 돌려주고 확장이 그대로 로그에
쓴다 — **로그가 사실과 어긋나지 않게** 하는 것이 이 반환값의 목적이다.
**취소돼도 `tool_result`는 그대로 보낸다** — 서버가 부수효과(수정 파일·diff)만 흡수하기 때문.
새 장시간 도구를 추가하면 `execute()`에서 `abort.signal`을 넘기고 **`ABORTABLE`에도 등재**할 것
(둘 중 하나만 하면 신호가 무시되거나 로그가 거짓말을 한다).
서버 쪽 전체 규칙: [`deepassist/ws/CLAUDE.md`](../deepassist/ws/CLAUDE.md) "불변식: 사용자의 중단 조작".

## ⚠ 불변식: 환경은 실측해서 보고한다 (`util/workspace-metadata.ts`)

서버는 사용자 PC에 무엇이 깔렸는지 **알 수 없다**. 그래서 모델은 "리눅스니 python3는 있겠지"로
채우고 Bash 도구가 `exit 127`로 실패했다. 아는 쪽이 실측해 `workspace_metadata`로 알려주는 것이
유일한 경로다([트러블슈팅 2026-08-05](../memory/trouble_shootings/orchestration.md)).

- **셸은 `executor/shell-detector.ts`가 SSOT다** — 여기서 다시 감지하지 말 것. 보고하는 셸과
  Bash 도구가 실제로 쓰는 셸이 갈리면 서버 안내가 사실과 어긋난다(WSL 안의 `python3`와
  Windows의 `python`은 서로 다른 것이다).
- **실측은 실행해 보는 것이다** — 경로 존재로 판단하지 말 것. Windows `python.exe`는 Microsoft
  Store 앱 실행 별칭(스텁)일 수 있어 존재 검사는 오탐한다. `--version` 성공만 보고한다.
- **못 찾은 항목은 키를 비운다.** ⚠ **전체가 비어도 `null`이 아니라 `{}`다** — `{}`("프로브는
  돌았고 셋 다 못 잡았다")와 `null`("실측 수단 자체가 없다": cmd 폴백·spawn 실패/타임아웃)은
  **다른 사건**이고 서버 `env_notes.interpreter_note`가 셋을 갈라 읽는다. 둘을 합치면 "못 잡았다"는
  실측 결과가 "메타 없음"으로 붕괴해 **안내가 통째로 사라지고**, 모델의 추측이 아무 제지 없이
  살아남는다(2026-08-10 실측 — exit 127 재발). 그럴듯한 기본값을 채우는 것도 여전히 금지다.
- 프로세스 spawn이므로 **세션 1회 캐시** + **in-flight 중복 방지** + 타임아웃. 재연결과 첫 Bash
  호출은 반드시 겹친다 — 겹칠 때마다 새로 띄우면 정지 상태의 WSL을 여러 번 깨운다.
- ⚠ **서버가 이 값을 쓰는 문구는 실측 범위를 함께 밝혀야 한다**(`env_notes.interpreter_note`).
  "목록에 없으면 없다"만 말하면 모델이 일반화해 `git`·`npm`처럼 **실측한 적도 없는 명령까지
  회피**한다 — 추측을 없애려던 지시가 반대편 과잉을 만든다.
- ⚠ `onConnectionChange` 콜백은 async로 만들지 말 것 — `WSClient.notifyState`가 반환값을 버려 미처리 rejection이 된다.
  메타 빌드는 콜백 안의 비동기 IIFE에서 하고 예외도 안에서 잡는다. 메타가 1~2초 늦어도 무해하다(서버는 `user_message`
  시점에 읽는다). 전송 전 `isConnected`를 다시 본다.
- ⚠ 활성 에디터 파일 자동 첨부는 폐지됐고 `user_message.active_file`은 항상 `null`이다. 되살리지 말 것 — 거대 파일이
  활성일 때 매 턴의 prefetch 재-Read가 확장 호스트를 굶겨 Bash/Read/Glob이 균일 타임아웃 났다. 첨부는 명시적 경로·스니펫만.

## ⚠ 불변식: 오류는 대화에 남긴다 — 토스트만으로 끝내지 말 것 (`extension.ts` · `webview/chat/`)

**서버 `error` 프레임은 채팅 타임라인에 렌더한다.** `vscode.window.showErrorMessage`만으로 끝내면
사용자는 **왜 멈췄는지 알 수 없다** — 토스트는 놓치면 끝이고, 스크롤을 올려도 대화 기록에 남지
않는다.

2026-09-03 실사고: 대규모 코드 리뷰 도중 서버측 SDK↔CLI 스트림이 프레임 상한에 걸려 턴이 통째로
죽었다. 서버는 원인을 담은 `error`와 종료 통지(`agent_complete`)를 모두 보냈지만, 확장이 토스트만
띄우고 webview에는 `case 'error'` 분기 **자체가 없어서** 사용자에게는 *"리뷰가 쓰다 말고 조용히
멈춤"* 으로 보였다. 이어서 보낸 입력은 서버가 `busy`로 거절했는데 그것도 토스트뿐이라
**"무응답"** 이 됐다.

- 경로는 둘 다 탄다: `extension.ts`가 `logger.log` + `chatController.postMessage(msg)`,
  webview가 `case 'error'` → `appendErrorCard()`.
- **토스트는 조치가 필요한 오류만.** `code === 'busy'`는 채팅 줄로 충분하다 — 응답이 없다고
  느낀 사용자가 연타하면 토스트가 쌓여 그 자체가 방해가 된다.
- **`code`를 함께 보여 준다.** 문구는 바뀌어도 코드(`sdk_stream_broken`·`busy`·
  `llm_context_length_exceeded`…)는 남는다 — 사용자가 서버 로그와 대조할 수 있는 유일한 키다.
- 본문은 `mdInto()`로 넣는다(서버 안내 문구가 **강조**를 쓴다 — 평문으로 넣으면 별표가 보인다).
- 색은 **테마 변수만**(`--vscode-inputValidation-error*`) — 고정 색은 라이트 테마에서 읽히지 않는다.
- 서버측 계약(무엇을 분류하고 어떤 문구로 내보내는가)은
  [`deepassist/CLAUDE.md`](../deepassist/CLAUDE.md) "오류는 사용자에게 도달해야 한다" ·
  판정 절차는 [`docs/observability/sdk-stream-broken.html`](../docs/observability/sdk-stream-broken.html).

## ⚠ 불변식: 마크다운 본문은 `md-body`로만 넣는다 (`webview/chat/`)

`theme.css`의 전역 리셋 `* { padding: 0 }`이 `ul/ol` 들여쓰기를 지우므로, 본문 타이포그래피
(목록 들여쓰기·문단 여백·표 테두리·긴 토큰 줄바꿈)는 `styles.css`의 **`.md-body` 규칙이
되살린다**. 클래스가 빠지면 `list-style-position: outside` 마커가 패딩 0인 콘텐츠 박스
**왼쪽 바깥**(= 말풍선 밖, 사이드바 가장자리)에 그려진다.

- 마크다운은 `main.js`의 **`mdInto(el, text)`로만** 넣는다(템플릿 문자열이면 마크업에
  `md-body`를 직접 적는다 — 승인·질문 카드가 그 경우다).
- ⚠ **CSS 선택자를 특정 컨테이너 클래스로 되돌리지 말 것.** 본문이 들어가는 컨테이너는
  개편마다 바뀐다 — 실제로 `0.1.36`에서 `.message-content` → `.agent-seg`로 옮겨가며
  규칙이 따라오지 못해 불렛·번호가 창 가장자리로 튀어나갔다(`0.1.39`에서 수정).
  클래스를 **렌더 지점에서** 찍는 지금 구조라야 새 표면이 생겨도 잊을 수가 없다.
- **좁은 폭 + 공백 없는 긴 토큰이 기본 시나리오다.** 채팅 탭은 옆 그룹에 좁게 놓이고 답변에는
  URL·Windows 경로가 늘 섞인다. 새 표면을 추가하면 줄바꿈(또는 말줄임)을 함께 준다 —
  `.chat-messages`가 `overflow-y: auto`라 `overflow-x`도 auto로 계산돼, 넘친 글자는
  **가로 스크롤해야만** 보인다.

경위·실측: [트러블슈팅 2026-08-21](../memory/trouble_shootings/vscode-client.md).

## ⚠ 불변식: 확장 호스트에서 동기 spawn 금지 (`executor/`)

확장 호스트는 **단일 스레드**다. `spawnSync`가 도는 동안 사용자의 타이핑·IntelliSense·다른 확장이
**전부 멈춘다.** 감지용 spawn은 연결 직후(기동 시점)에 몰려 체감이 특히 크다 — PowerShell 콜드
스타트나 정지 상태 WSL은 초 단위다.

- 하위 프로세스는 `shell-detector.spawnCapture()`(비동기 · 타임아웃 · SIGKILL)를 쓴다.
  `detectShell()`·`isWslUsable()`·인터프리터 실측이 모두 이 경로이며 **셋 다 async**다.
- Glob walk에는 예산이 있다(방문 30만 · 총 20초 · 디렉토리당 readdir 4초, 초과 시 부분 결과) — 행 걸린 마운트·죽은
  심볼릭 방어이고, 주기적으로 이벤트루프에 양보해 25초 heartbeat가 실제로 발송되게 한다(거대 디렉토리의 동기 루프가
  루프를 굶겨 서버 Glob 타임아웃이 난 회귀). `SKIP_DIRS`의 빌드·벤더 항목(out·obj·bin·target·vendor·third_party·
  CMakeFiles·Debug·Release·`cmake-build-*`)은 SPDK/DPDK/kernel류 트리에서 walk가 수십만 파일로 폭주한 원인이라 넣은
  것 — 지우지 말 것.
- 실측: 인터프리터 프로브 1회가 **131ms 동기 정체**(Linux/bash)였고, async 전환 후 **~20ms**
  (= `uv_spawn` 시스템콜 자체)로 줄었다. Windows/WSL은 감소폭이 훨씬 크다.
- ⚠ `spawnCapture`는 **종료 코드로 stdout을 버리지 않는다.** 셸 스크립트는 마지막 명령의 상태를
  물려받아, 앞에서 정상 수집한 출력이 있어도 0이 아닐 수 있다 — 판정은 호출부 몫이다.
- 예외는 `text-encoding.systemLegacyEncoding()`의 `chcp.com` 하나다(동기 디코딩 경로에서 불리고,
  초소형 앱 + 세션 1회 + CP949를 실제로 만났을 때만). 그 파일에 근거를 적어 두었다 — 전제가
  깨지면 함께 비동기로 옮길 것.
- ⚠ **이 불변식을 어기면 WS 연결이 끊긴다.** 확장 호스트가 막히면 `ws`가 서버(uvicorn)의
  프로토콜 PING에 PONG을 못 보내고, uvicorn은 `ws_ping_timeout` 안에 PONG이 없으면 **스스로
  연결을 끊는다** — 그 순간 서버는 실행 중이던 턴을 취소한다. 25초 도구 heartbeat와 앱 ping도
  함께 멈춘다. 즉 "잠깐 버벅인다"가 아니라 **작업이 죽는다**.
  실제 위반: `loadSystemCAs()`가 `execFileSync`로 OS 인증서 저장소를 열거했다
  (Windows는 PowerShell 전량 열거). 사내망에서만 이 경로가 무거워 로컬에서는 드러나지 않았다
  (2026-08-27). `execFile`로 전환 + 동시 진입 dedupe(`_caBundlePending`)로 해소.
  ⚠ 이 코드는 이제 `util/http-dispatcher.ts`에 있고 **캐시가 모듈 레벨**이다 — 웹 도구와
  신원 조회(`util/identity.ts`)가 공유하므로, 인스턴스 필드로 되돌리면 같은 열거가
  **접속 경로에서 두 번** 돈다(= 위 위반의 재발).
  ⚠ **`getProxyDispatcher()`를 요청 타임아웃 안에서 부르지 말 것.** 세션 첫 호출은 위 열거를
  그대로 무는데(자체 상한 8초), 타이머를 먼저 걸면 그 시간이 요청 예산을 먹어 **패킷 한 장
  나가기 전에** abort가 걸리고 사유가 `timeout`으로 기록된다 — *curl은 되는데 확장만 실패*가
  되고 원인은 네트워크 쪽을 가리킨다(2026-09-04 실사고, 신원 조회 예산 3초 < 열거 상한 8초).
  타이머는 dispatcher를 받은 **뒤에** 건다. `AbortController`와 `tool_cancel` 배선은 앞에 두어
  조립 중에도 취소가 먹게 한다. **상한을 올리는 것은 완화다** — 조립은 애초에 요청 시간이 아니다.
  ⚠ **`getProxyDispatcher()`에 요청 주소를 넘길 것.** `NO_PROXY` 판정이 호스트별이라, URL이
  없으면 우회가 조용히 꺼져 사내 전용 호스트가 외부 프록시로 나가고 **거부가 아니라 매달리다
  `timeout`** 이 된다(= 위와 똑같은 증상, 다른 원인). 판정은 순수 함수 `bypassesProxy`가 하고
  `test/http-dispatcher.test.js`가 고정한다 — ⚠ 규칙을 넓히지 말 것: `corp.example`이
  `evilcorp.example`에 걸리면 외부 트래픽이 프록시를 우회해 **정책이 조용히 샌다**.
  실측: 200ms 작업 동안 이벤트 루프 tick **0회 → 18회**.
  → 개념: [`docs/concepts/websocket-keepalive-layers.html`](../docs/concepts/websocket-keepalive-layers.html)

## ⚠ 불변식: 종료 코드 분류 (`executor/tool-executor.ts` `bash()`)

**`exit 1`만** `success: true`로 낮춘다 — grep 매치 없음·test 거짓·검증 불일치가 모두 1이라,
실패로 보고하면 서버 WARNING이 도배돼 **진짜 회귀가 묻히고** `is_error`로 모델까지 오도한다.

- ⚠ **`2` 이상·`127`·시그널 종료(`code=null`)·타임아웃은 그대로 실패**다. 자격은 "정상 동작의
  부산물임이 **입증된** 것"에만 주어진다 — 범위를 넓히면 은폐가 된다.
- 성공으로 분류해도 **종료 코드는 출력에 남긴다**(모델이 매치 없음과 성공을 구분해야 한다).
- ⚠ **출력 문구가 서버의 계약이다.** `⚠️ 종료 코드: ${code}`(null이면 문자열 `"null"`)와
  `❌ 명령 타임아웃 (…초 초과)`를 서버 `tools/delegated._maybe_bash_hint`가 보고 실패 유형별
  안내를 결과 본문에 덧붙인다. **문구를 바꾸면 그쪽 시그니처도 같은 커밋에서** 고칠 것 —
  어긋나면 안내가 조용히 사라진다(`tests/test_bash_hint.py`).
- ⚠ **`read()`의 헤더도 같은 계약이다.** `📄 <경로> (줄 1-500/3000)`과 대용량 파일의
  `(줄 1-500, 대용량 …`을 서버 `tools/delegated._read_continuation_hint`가 읽어, 파일의 일부만
  돌려줬을 때 이어 읽는 법(`start_line=<다음 줄>`)을 결과에 붙인다. **헤더 형식을 바꾸면 그쪽
  `_READ_RANGE`도 같은 커밋에서** 고칠 것(`tests/test_tool_range_args.py`).
  범위 인자(`start_line`·`end_line`·`max_lines`·`include`·`max_matches`·`limit`)는 이제 서버가
  스키마에 선언해 모델이 실제로 보낸다 — 이름을 바꾸면 서버 `tools/registry.py`와 한 세트다.

**`spawn EPERM`은 명령의 실패가 아니라 OS의 일시 거부다**(`0.1.33`). AV/EDR·그룹 정책이 자식
프로세스 생성을 잠깐 막는다 — `bash()`의 `attachChild()`가 `SPAWN_RETRYABLE`
(`EPERM`/`EBUSY`/`EACCES`)를 2회 재시도한다(Write/Edit의 `_writeFileRobust`와 같은 코드 집합이니
**한쪽만 바꾸지 말 것**). ⚠ 재시도는 **타임아웃을 연장하지 않는다**(전체 경과 기준). 재시도
대기 중 취소·타임아웃이 오면 새 프로세스를 띄우지 않고, 상한을 소진하면 그대로 실패를 보고한다.

⚠ **단 `exit 1`이 전부 정상 부산물인 것은 아니다**(`0.1.29` 보강). `cat`·`cp`·`rm`·`mkdir`·`cd`의
"없는 경로"는 exit 1이고(`ls`는 GNU coreutils에서 2라 이미 잡힌다), 이걸 success로 두면 서버
barren 판정이 **실패한 시도를 산출물 활동으로** 센다. 그래서 **세 조건이 모두** 참일 때만 실패로
되돌린다: `exit 1` **AND** `stdout에 실질 결과가 없음` **AND** `stderr에 입증된 실패 시그니처`
(`EXIT1_FAILURE_SIGNATURES` → `_stderrLooksRealFailure()`).

- **stdout 가드를 빼지 말 것.** pytest·npm test·tsc는 결과를 stdout에 쏟고 1로 끝난다 —
  가드가 없으면 이것들이 전부 실패로 뒤집혀 `0.1.26`에서 없앤 WARNING 도배가 재발한다.
- ⚠ **그 가드는 "비었는가"가 아니라 "실질이 있는가"로 묻는다**(`_stdoutHasSubstance`, `0.1.33`).
  모델이 즐겨 쓰는 `echo "=== X ==="; <실패 명령>`에서 마커 한 줄이 "결과가 있다"로 읽혀
  stderr의 `Traceback`이 통째로 무시되고 **진짜 실패가 success로 둔갑**했다. 장식 판정은
  실측된 형태(`===`/`---`/`***`/`~~~`로만 이뤄지거나 그것으로 둘러싸인 라벨)만 잡는
  **보수적** 방향이다 — 넓히면 정상 부산물을 실패로 뒤집어 위 도배가 재발한다.
- **시그니처는 실측한 것만 추가**하고, 추가할 때마다 **음성 대조**(정상 부산물이 여전히 success인지)를
  함께 돌린다. 목록이 커질수록 오탐 확률이 오른다.
- ⚠ **로케일 의존은 남은 우회다** — 한국어 Windows의 PowerShell 폴백에서는 메시지가 지역화돼
  매치되지 않아 그 환경의 실패는 여전히 success로 보고된다(미탐 = 종전 동작, 회귀는 아니다).
  종료 코드만으로 구분할 수 없다는 것이 남은 근본 원인이다.

## ⚠ 불변식: 인코딩을 UTF-8로 단정하지 않는다 (`executor/`)

`Buffer.toString()`(인자 없음)과 `fs.readFile(p, 'utf-8')`은 "인코딩을 안 정한 것"이 아니라
**UTF-8이라고 단정한 것**이다. 멀티 OS 불변식은 경로·셸뿐 아니라 **인코딩**에도 적용된다 —
한국어 Windows에서 WSL·Git Bash가 없으면 셸이 PowerShell로 폴백하고 그 출력은 **CP949**다.
판별은 `executor/text-encoding.ts` 한 곳이 담당한다.

- **하위 프로세스 출력** — 청크를 `Buffer[]`로 모아 **종료 시 한 번** `decodeProcessOutput`.
  청크마다 디코딩하면 멀티바이트 문자가 **청크 경계**에서 잘려 UTF-8 환경에서도 깨진다.
- **파일 읽기** — `_readTextFile`/`decodeFileBuffer`. `editable=false`(레거시·UTF-16·바이너리)면
  **Edit/Write/MultiEdit는 거부**한다. UTF-8로 덮어쓰면 인코딩이 조용히 바뀌고 원문이
  비가역 손상되며 되돌리기로도 복구되지 않는다.
  >5MB의 readline 스트리밍 경로는 디코딩이 UTF-8 고정이다 — 앞부분(`_readHead`, 멀티바이트 꼬리 절단)으로 먼저
  판별하고 UTF-8이 아니면 명시적으로 거절한다. 이 검사를 빼면 레거시 파일이 전량 U+FFFD로 조용히 서버에 올라간다.
- ⚠ **인코딩을 자동 변환하지 말 것** — 사용자의 결정이다. 막고 안내한다.
- ⚠ **코드페이지를 949로 박지 말 것** — `chcp`로 실측(1회 캐시)하고, 모르면 **모른다고 출력에
  남긴다.** 근사 매핑은 "그럴듯하게 깨진" 텍스트를 만들어 원인 추적을 더 어렵게 한다.

경위: [트러블슈팅 2026-08-04](../memory/trouble_shootings/vscode-client.md).

## ⚠ 불변식: 재연결 상태머신 (`ws-client.ts`)

서버 재시작·네트워크 절단은 **정상 시나리오**다. 여기가 깨지면 "상태바는 연결됨인데 쿼리가
안 나가는" 유령 상태가 된다([트러블슈팅 2026-07-30](../memory/trouble_shootings/vscode-client.md)).
이 파일을 고칠 땐 넷을 모두 지킬 것:

1. **소켓 콜백은 정체성부터 확인한다** — `onopen/onmessage/onclose/onerror` 첫 줄은
   `if (this.ws !== sock) return;`. 콜백이 소켓이 아니라 **인스턴스** 상태를 쓰기 때문에,
   버려진 소켓 하나가 살아 있는 연결을 `connected=false`로 죽인다.
2. **소켓은 `closeSocket()`으로만 버린다** — `this.ws`에 새 소켓을 그냥 덮어쓰지 말 것.
   방치된 소켓은 **서버에 살아있는 `Session`으로 남는다**(중복 세션).
3. **동시 `connect()`를 만들지 않는다** — `connectPromise`로 in-flight 시도를 단일화.
   재연결 타이머와 사용자의 "재연결" 클릭은 **반드시 겹친다**. 대체된(갈아치워진) 시도는 `connectPromise`를 반드시
   비운다 — 남겨 두면 그 프라미스가 영원히 살아 이후 `connect()`가 모두 무응답이 된다. 해제는 자기 시도가 아직 현역일 때만.
4. **타이머 핸들을 덮어쓰지 않는다** — `scheduleReconnect()`는 `clearReconnectTimer()`로 시작.
   덮어쓰면 이전 타이머가 취소 불가 상태로 살아남아 재연결 체인이 병렬 증식한다.

5. **송신 주기와 생존 판정 주기를 한 상수로 묶지 않는다** — `pingIntervalMs`(15s, 송신)와
   `livenessTickMs`(5s, 검사)·`deadAfterMs`(45s, 판정)는 별개다. 예전엔 30초 타이머 하나가 둘을
   겸해, 판정식이 65초여도 실제 감지는 tick 30/60/90 중 **90초**에 일어났다. 판정식만 읽고 감지
   시각을 말하면 틀린다 — **검사 주기를 함께 봐야 한다**(현재 실측 50초).
6. **소켓은 옵션 없이 열지 않는다** — `handshakeTimeout`이 없으면 업그레이드를 삼키는 프록시
   뒤에서 영원히 대기하고(재연결 사이클에도 못 들어간다), `perMessageDeflate`는 `ws` 기본이
   on이라 압축 프레임을 잘못 다루는 사내 L7 장비에서 끊김의 원인이 될 수 있다
   (`gtas.ws.perMessageDeflate` 노브 — **원인 판별용**이지 끄는 것이 정답이라는 뜻이 아니다).
7. **자동 재연결은 3회 연속 실패에서 멈춘다**(`maxAutoAttempts`) — 그 뒤엔 타이머를 걸지 않고
   `autoReconnectHalted`로 UI에 알린다. 다시 시작시키는 경로는 `manualReconnect()`뿐(채팅 연결
   상태 클릭 · 알림의 "재연결" 버튼). ⚠ 60초 무한 폴링으로 되돌리지 말 것 — 주소가 틀리거나
   서버가 오래 죽은 클라가 영원히 두드려 서버 접속 로그를 도배했다(2026-09-28). 카운터는
   **성공(`onopen`)과 수동 재연결에서만** 0이 된다 — 다른 곳에서 초기화하면 "연속"이 깨진다.
   **서버의 거절(close `IDENTITY_REQUIRED_CLOSE_CODE`=4401, 사번 없음)은 실패가 아니라 답이다** —
   `onclose`에서 코드를 보고 `rejected`만 세우고 재연결을 예약하지 않는다(시도 횟수도 안 센다).
   코드는 서버 `ws/handler.py`와 한 세트(`tests/test_identity_gate.py`). `test/ws-reconnect.test.js`가 고정한다.

heartbeat는 **응답(`lastPongAt`)까지 확인**해야 half-open을 잡는다 — ping만 보내는 것은 감시가 아니다.
그리고 이 앱 레벨 ping은 **세 keepalive 계층 중 하나일 뿐**이다(uvicorn 프로토콜 PING · 앱 ping ·
도구 heartbeat). 하나만 조여도 증상은 안 사라진다 →
[`docs/concepts/websocket-keepalive-layers.html`](../docs/concepts/websocket-keepalive-layers.html)

**끊기면 그 턴은 죽는다 — UI가 그 사실을 확정해야 한다.** 서버는 WS가 끊기면 `ws/handler.py`의
finally에서 실행 태스크를 취소하므로 `agent_complete`도 `tool_call_update`도 **영원히 오지 않는다**.
- `webview/chat/main.js`의 `markTurnInterrupted()`가 도는 도구 카드를 실패로 마감하고, 진행·
  서브에이전트 패널을 닫고, **대기 중 승인/확인 카드에 `resolved`를 붙여 카운트다운 tick까지
  멈춘다**(버튼만 잠그면 "N초 뒤 자동 승인"이라는 일어나지 않을 일을 계속 약속한다).
- 재연결의 `session_init`을 기다리는 것으로 대신하지 말 것 — 재연결이 몇 분 뒤일 수도, 영영
  아닐 수도 있고 그동안 입력창이 잠긴 채 남는다. `restoreIdleState()`는 `agent_complete` ·
  `session_init` · 새로고침 · `markTurnInterrupted()` 넷에서 불린다.
- `sendPrompt`가 실패하면 컨트롤러는 `noteDisconnected` 뒤 `connected:false`인 `connection_state`를 한 번 보내 webview가
  열린 턴을 마감하게 하고, 실제로는 연결돼 있었으면 곧바로 실제 상태를 다시 보낸다(안 보내면 다음 상태 변화까지
  "끊김"으로 남는다). 상태바 "실행 중"은 실제로 나간 턴에만 켠다 — 못 보낸 턴에 켜면 `agent_complete`가 없어 영영 실행 중이 된다.
- `send()`가 실패한 **`tool_result`는 버리지 않는다** — 보관 후 재연결 시 재전송한다(상한 20건 /
  TTL 120초). ⚠ 이건 **완화이지 해결이 아니다**: 서버는 새 세션이라 부수효과만 흡수하고
  (`session.absorb_late_result`) 중단된 턴은 되살아나지 않는다(ADR-0007).

## ⚠ 설정 패널은 프로바이더 이름을 모른다 (ADR-0003)

`webview/settings/main.js`는 **어떤 입력란을 보일지 스스로 결정하지 않는다.** 서버가
`session_init.config.providers[].capabilities`로 내려주는 플래그가 결정한다 — 지금은
`needs_api_key`(키 입력란) · `exposes_endpoint`(엔드포인트 주소를 클라에 알릴지) 둘이다.
⚠ `exposes_endpoint=False`면 서버가 `default_url`을 **빈 값으로 보낸다** — UI에서 숨기는 것으로
바꾸지 말 것. 숨기기만 하면 주소는 webview에 도달해 개발자 도구에서 그대로 보인다.

- **`isVllm`/`isOpenAI` 같은 분기를 다시 넣지 말 것.** 넣는 순간 프로바이더를 추가할 때마다
  vsix를 다시 배포해야 한다(추가 비용을 서버 코드 한 줄로 만든 것이 이 설계의 목적).
- **하드코딩 기본값도 넣지 말 것.** 초기값의 유일한 출처는 서버 `.env`이고, 비어 있으면
  **빈칸이 정상**이다. `settings-view.ts`의 `_sendInit`도 마찬가지다.
- **모든 프로바이더가 같은 값을 갖는 capability를 추가하지 말 것** — 분기 없는 분기는 UI와
  서버 양쪽에 죽은 갈래를 남긴다(`editable_base_url`·`supports_model_listing`이 그래서 폐기됐다).

## ⚠ LLM 설정은 프로바이더 단위다 (ADR-0005)

**같은 칸을 여러 프로바이더가 공유하게 만들지 말 것.** vLLM에서 입력한 값이 OpenAI에 그대로
남는 사용자 신고의 원인이 그것이었고, 당시 대응이었던 "프로바이더가 바뀌면 값을 지운다"는
**회피**였다(키는 지우지 않아 누출이 남았고, 돌아왔을 때 이전 값도 잃었다).

- 모델 → `gtas.providerConfigs` = `{ "<providerId>": { "model": "…" } }`
- API Key → 키체인 `deepassist.apiKeys` = `{ "<providerId>": "…" }`
- **Base URL은 클라가 갖지 않는다.** 엔드포인트의 출처는 서버 `.env` 하나이고 서버는
  payload의 URL을 읽지 않는다. 입력란·설정 키를 되살리지 말 것 — stale 값이 서버 `.env`를
  이기던 반복 사고의 뿌리가 "클라가 URL을 보낼 수 있다"는 사실 자체였다.
- **모델 칸의 형태는 서버 데이터가 정한다**(ADR-0006, v0.1.40): `providers[].models`가 비어
  있지 않으면 **드롭다운**, 비어 있으면 **텍스트 입력**. 목록의 출처는 서버 `.env` 선언
  하나이고 **조회하지 않는다** — `isVllm`류 이름 분기도, 새 capability 플래그도 만들지 말 것
  ("목록이 있는가"는 이미 데이터에 있다). 목록 밖 저장값은 **첫 항목으로 보정**한다(select가
  표시 못 하는 값을 두면 화면은 빈칸인데 실행은 그 값으로 나간다).
- **폐기된 것은 "사용 가능: …" 목록 힌트**다(v0.1.23) — 되살리지 말 것. 그 힌트는 LiteLLM
  **조회**라 프로바이더 엔드포인트를 찌르는 연결 테스트와 서로 다른 말을 할 수 있었다.
  유효성을 알려주는 경로는 여전히 **"연결 테스트" 하나**이며, 확장은 `fetch_models`를
  **요청하지 않는다**(서버 핸들러·protocol 메시지는 구버전 vsix용으로 남아 있을 뿐).
- **`session_init`마다 모델 칸은 서버 `default_model`로 되돌아간다**(`setProvidersFromServer`).
  ⚠ **단, 고른 값이 서버가 방금 내려준 `models`에 있으면 유지한다** — 되돌리는 근거가
  "서버 구성이 바뀌면 그 이름은 유효하지 않다"인데 서버가 그 이름을 선택지로 보냈다면
  유효하다. 안 그러면 재연결마다 첫 항목으로 돌아가 "골라도 안 먹는다"가 된다.
  **API Key는 되돌리지 않는다** — 사용자 자격증명이라 서버가 대신 정할 값이 아니다.
  초기화를 "값 종류와 무관한 일괄 규칙"으로 만들지 말 것.
- 저장 payload(`collect()`)의 모델은 `providerConfigs` **전체 맵**이다 — 현재 프로바이더 것만 보내면 전환 직전 타이핑한
  값이 `change` 이벤트 순서에 따라 저장되기도 안 되기도 한다. pill 전환은 떠나는 프로바이더의 입력값을 먼저 거둔다
  (`captureCurrent`). API Key는 현재 프로바이더 것만 싣는다. `collect()`에 강제 공백 처리를 넣지 말 것.
- 기본 프로바이더 시드는 `globalState['deepassist.seededProvider']`로 "사용자가 안 바꿨는가"를 판정한다 — `gtas.llmProvider`가
  미설정이거나 직전 시드값 그대로일 때만 새 `.env` 기본값으로 덮는다. 이 표식을 지우면 재연결마다 사용자 선택을 덮는다.

## ⚠ API Key는 `settings.json`에 쓰지 않는다

`util/credential-store.ts`(OS 키체인 = VSCode SecretStorage)가 **유일한 보관소**다.
`gtas.apiKey` 설정은 폐기됐고, 구 값은 activate 시 자동 이관 후 삭제된다.

- `cfg.update('apiKey', …)`를 **되살리지 말 것** — Settings Sync로 클라우드에 올라가고,
  `byok`(Bring Your Own Key — 사용자가 가져온 자기 벤더 키로 실행) 모드에서 이 키는 실제 과금
  자격증명이 된다.
- **키는 프로바이더별로 나뉘어 있다**(`get(provider)`). 인자를 없애 하나로 되돌리면 OpenAI 키가
  사내 vLLM 엔드포인트로 실려 나간다 — ADR-0002가 막으려는 바로 그 누출이다.
- ⚠ **설정 실효값은 `util/effective-settings.ts`의 `EffectiveSettings` 하나가 결정한다.**
  `sendPrompt`에서 `vscode.workspace.getConfiguration('gtas')`를 **직접 읽지 말 것** — 설정 패널은
  webview 메모리 값으로 키를 저장하는데 조회만 `settings.json`을 보면, 그 파일에 쓰지 못하는 순간
  둘이 갈려 **키가 있는데도 다른 칸에서 찾는다**(2026-08-11: 사용자 `settings.json`의 콤마 하나가
  "프로바이더 선택 소실 → 턴 거부"까지 번졌다 — VSCode는 문법 오류가 있는 `settings.json`에
  프로그램적 쓰기를 **전부 거부**한다). `WSClient`와 `SettingsViewProvider`가 **같은 인스턴스**를
  공유해야 하며, 쓰기 성공 시 오버레이는 **즉시 버린다**(남기면 다른 창의 변경이 이 창에서만
  무시된다). 오버레이는 우회가 아니다 — 쓰기 실패 알림은 그대로 띄운다.
- **저장은 `input` 이벤트로 자동 저장한다 — 저장 버튼을 만들지 말 것.** 예전에는 `change`
  (= blur/Enter)에만 걸려 있어, 키를 입력하고 포커스를 빼기 전에 패널을 접으면(뷰 dispose)
  입력값이 **조용히 사라졌다**. 해법은 사용자에게 클릭을 하나 더 시키는 것이 아니다 —
  그건 유실 조건을 "안 눌렀을 때"로 옮길 뿐이다. `input`(디바운스 400ms) + `change`(blur 즉시
  확정)를 함께 걸고, 연결 테스트 버튼도 대기 중인 디바운스를 먼저 확정한다(테스트한 값과
  실행할 값을 같게 만든다).
- ⚠ **"저장됨" 표시를 낙관적으로 띄우지 말 것.** 실제 저장은 확장이 비동기로 하고 실패할 수
  있다(키체인 없는 리눅스·Remote-SSH·컨테이너). webview는 `persist_result`를 받은 뒤에만
  표시하고, `_persistConfig`는 **키체인 쓰기 + Global 설정 쓰기의 실제 성공 여부**를 담아
  돌려준다. UI가 사실과 어긋난 확인을 보이면 "키를 넣었는데 서버는 없다고 한다"가 된다.
- ⚠ **자격증명 저장/읽기 실패를 삼키지 말 것.** 서버 `.env`에 공용 키가 있는 동안에는 이 경로가
  끊겨도 서버가 폴백으로 받아내 아무도 몰랐다(`llm/base.py resolve()` = `클라 입력 or .env`).
  `.env`를 비우면 이 경로가 **유일한** 키 전달 수단이 된다. `readMap()`은 **실패**와 **정말
  비었음**을 구분해야 한다(`ReadResult`) — 합치면 `secrets.onDidChange`가 자기 `store()`에
  발화해 **방금 저장한 키를 스스로 지운다.**
- `CredentialStore`는 **동기 `get()`을 제공하려고 메모리 캐시를 둔다.** `WSClient.sendPrompt()`가
  동기 경로(매 user_message에 provider_config 동봉)라 async API를 직접 쓸 수 없기 때문이다.
  따라서 **`activate`에서 `await credentials.load()`가 webview 등록보다 먼저** 끝나야 한다.
  `load()`는 `gtas.llmProvider`를 근거로 구 단일 키를 귀속시키므로 **프로바이더 값을 건드리는
  마이그레이션보다 먼저** 돌아야 한다.
- 다른 창의 변경은 `secrets.onDidChange`로 캐시에 반영된다.

## ⚠ 불변식: egress HTTP는 한 곳에서 만든다 (`util/http-dispatcher.ts`)

사내 CA 조립(`buildConnectOptions`)을 웹 도구(`tool-executor._httpGet`)와 신원 조회
(`util/identity.ts`)가 **공유**한다. undici는 OS 인증서 저장소도 `NODE_EXTRA_CA_CERTS`도
`HTTP_PROXY`/`NO_PROXY`도 보지 않고 `connect.ca`가 기본 저장소를 **대체**한다 — 그 넷을 이
파일 하나가 해소한다. **복제하지 말 것**: 두 벌이 되면 한쪽만 고쳐도 오류 없이 "조회 실패"
한 줄로만 나타난다.

- ⚠ **프록시는 공유하지 않는다.** 웹 도구는 인터넷으로 나가므로 `getProxyDispatcher()`,
  신원 조회는 사내 인트라넷이라 `getDirectDispatcher()`(프록시 미사용 고정). 잘못 잡힌
  프록시는 거부가 아니라 **조용히 매달린다** — timeout 사고 원인 셋 중 둘이 이 경로에서만
  생길 수 있는 것이었다(2026-09-04). 되돌리지 말 것: 디렉토리가 프록시 뒤에 있는 배포가
  생기면 그때는 `ECONNREFUSED`로 **크게** 실패하므로 그걸 보고 노브를 넣는다.
- ⚠ **프록시를 안 타는 것과 TLS를 대충 하는 것은 다르다** — 직접 연결에도 사내 CA는 싣는다.
  우회할 때도 마찬가지다(투명 인터셉션은 프록시 설정과 무관하다).
- ⚠ **`undefined`를 돌려주지 말 것.** dispatcher가 없으면 undici가 전역 dispatcher를 쓰는데,
  확장 호스트는 **모든 확장이 한 프로세스**라 남의 확장이 깔아 둔 프록시를 우리 사내 조회가
  탄다 — 프록시를 없앤 고정이 뒷문으로 무효가 된다.
- ⚠ **프록시 선택은 대상 스킴을 따른다**(`resolveProxy(targetUrl)`가 SSOT). 스킴을 안 보고
  `HTTPS_PROXY`를 집던 시절 `http://` 사내 주소가 외부 프록시로 나가 매달렸고, **`NO_PROXY`는
  이것을 가려 주지 않는다**(목록에 없는 호스트는 우회 판정 자체가 없다, 2026-09-04).
  대문자 `HTTP_PROXY`는 curl과 달리 **계속 받는다**(떨어뜨리면 웹 도구 egress가 조용히
  직접 접속이 된다 — 정책 누수).
- ⚠ **`NO_PROXY` 판정에는 대상 주소가 필요하다** — `getProxyDispatcher(targetUrl)`에 URL을
  넘기지 않으면 우회가 조용히 꺼진다. 판정부는 순수 함수 `bypassesProxy`이고
  `test/http-dispatcher.test.js`가 고정한다(접미사만 같은 남의 도메인은 안 걸린다 —
  **과잉 우회는 정책이 새는 것**이라 더 위험하다). CIDR은 미지원(curl도 안 한다).
- ⚠ **`resolveProxy`의 `source`를 지우지 말 것.** 프록시를 탔는지가 어디에도 안 남아 서버
  로그의 `timeout` 한 줄로 경로를 못 가린 것이, 이 증상을 **세 번** 쫓게 만든 이유다.
- ⚠ **dispatcher 획득을 요청 타임아웃 안에 두지 말 것.** 세션 첫 호출은 OS 인증서 저장소를
  훑고(Windows는 PowerShell 전량 열거, 자체 상한 8초) 그 시간이 예산을 먹으면 **패킷 한 장
  나가기 전에** abort가 걸려 `timeout`으로 기록된다(= "curl은 되는데 확장만 실패").
  타이머는 dispatcher를 받은 **뒤에** 건다. 상한을 올리는 것은 완화다.
- `http:`면 CA를 조립하지 않는다(TLS가 없어 쓸 데가 없다). 세션 캐시 `_caBundle`이 모듈
  레벨인 것도 의도다 — 인스턴스별이면 인증서 전량 열거가 접속 경로에서 두 번 돈다.

## ⚠ 불변식: 신원은 클라가 만들고 서버는 받아 적기만 한다 (`util/identity.ts`)

사번·이름·부서·내부IP를 **조회·파싱까지 전부 클라가** 하고, 서버는 업그레이드 헤더 6개를
받아 접속 로그에 남긴다. `ws-client.ts`의 `setIdentity`와 서버 `ws/handler.py`의
`_IDENTITY_HEADERS`가 **한 세트이고 1글자만 달라도 조용히 미보고**가 된다.
⚠ **관측용 라벨이지 인증이 아니다** — 인가에 쓰지 말 것(`docs/design/auth-and-analytics.md` §2.2(e)).

- ⚠ `workspace_metadata`가 아니라 **헤더**인 이유: 서버가 `connection open` 직후에 찍어야
  하는데 메타는 셸 감지·인터프리터 실측을 기다려 1~2초 뒤에 온다. 쿼리스트링(`?emp=`)으로도 싣지 않는다 —
  uvicorn/nginx access log에 PII가 중복 축적된다. 값은 `setIdentity`가 percent-encoding한 상태로 헤더에 실린다.
- ⚠ **실패 사유(`-identity-detail`)를 빼지 말 것.** `status`는 부류고 `detail`이 갈래다
  (`http-401`·`timeout`·`data 키: …`). 없으면 서버 로그를 보는 사람이 원인을 못 가려
  사용자에게 클라 출력 채널을 열어 달라 부탁해야 하고, **서버 로그에 남기는 목적 자체가
  없어진다**(2026-09-03). 사유가 올 자리인데 안 오면 빈칸이 아니라 `사유 미보고`로 찍는다 —
  빈칸이면 "사유가 없음"과 "사유를 못 받음"이 갈리지 않는다(2026-09-04).
- ⚠ **길이 상한은 클라 `MAX_DETAIL_LEN`과 서버 `_IDENTITY_DETAIL_MAX_LEN`이 한 세트**(둘 다
  120). 좁은 쪽이 실효 상한이라 클라가 먼저 버린 정보는 서버가 넉넉해도 오지 않는다(60자이던
  시절 실제 사내 URL이 잘렸다). 자를 땐 `…`를 붙여 **잘렸다는 것을 보이게** 한다.
  `tests/test_client_identity.py::test_client_and_server_caps_are_a_pair`가 소스를 읽어 대조.
- ⚠ **신원 구조체에 필드를 더하면 `usableCacheEntry`의 필수 필드 목록에도 넣을 것.** 구버전이
  남긴 캐시 항목에는 그 필드가 없는데 캐시 경로가 그대로 되돌려줘 새 필드만 조용히 미보고가
  된다(2026-09-04에 `detail`이 그랬다). **캐시 키를 v2로 올려 때우지 말 것** — 이번 필드만
  고치고 다음 추가에서 재발한다.
- ⚠ **성공 12시간 / 실패 10분을 같은 값으로 되돌리지 말 것.** 실패를 길게 캐시하면 URL 오타를
  고쳐도 조회가 나가지 않아 설정 단계가 갇힌다. `no-url`은 아예 캐시하지 않는다.
  `resolveIdentity`는 `activate()`에서 **한 번만** 돌아, 오염되면 그 창이 사는 내내 그 헤더다. 실패를 캐시로 답할 때는
  로그에 남긴다 — 없으면 "URL을 고쳤는데 그대로"에서 원인이 URL인지 캐시인지 가릴 수 없다.
  `activate` 순서는 첫 활성화 채팅 열기 → `resolveIdentity` → `connect()`: 채팅을 먼저 여는 것은 신원 조회·접속이 초 단위라
  그동안 화면이 비면 설치 여부를 알 수 없기 때문이고, 신원을 `connect()` 전에 끝내는 것은 소켓 헤더가 열 때 한 번 정해지기 때문이다.
- ⚠ **내부 IP는 인터페이스 목록에서 고르지 않는다.** `probeLocalIp`가 서버 호스트로 UDP 소켓을
  `connect`해(패킷은 나가지 않는다 — 커널 라우팅 조회) "이 서버로 나갈 때 내 출발지 주소"를
  얻는다. 그래서 `extension.ts`가 `resolveIdentity`에 **`wsUrl`을 넘긴다**(빼면 조용히 폴백).
  **IP는 캐시하지 않는다** — Wi-Fi↔유선·VPN으로 접속마다 바뀐다(`test/identity.test.js`가 고정).
  ⚠ 소켓 peer 주소와 **별개다** — 서버가 둘 다 찍는다(같으면 NAT 없음, 다르면 프록시/VPN). 인터페이스 폴백에서
  `family`는 Node 18+에서 숫자 4/6, 그 전엔 문자열이라 둘 다 받고, APIPA(169.254.x)는 주소 획득 실패 상태라 제외한다.
- ⚠ **전송 단계 실패에만 OS `curl`로 한 번 더 시도한다**(`fetchViaCurl`). HTTP 상태·JSON 아닌
  본문은 *서버가 준 답*이라 다시 물어도 같다. 폴백도 `--noproxy *`이고 **`-k`를 넣지 말 것**
  (닿는 방법을 바꾸는 것이지 검증을 포기하는 게 아니다). 셸을 거치지 않는다(인자 배열 —
  문자열 합성은 URL의 `&`가 명령을 쪼개는 주입 경로다).
  ⚠ **우회이므로 성공해도 남긴다**: `status: ok` + `detail: 'via-curl'`. 그래서 서버가 ok에도
  detail이 있으면 찍는다 — 안 그러면 배포가 외부 바이너리에 의존하게 된 사실이 어디에도
  안 남는다. 표식은 **짧게**(`curl:exit-28`) — 길면 detail 120자에서 URL이 먼저 잘린다.
- 값은 `encodeURIComponent`↔`unquote`(한글인데 헤더는 latin-1). 서버는 제어문자를 제거하고
  길이를 자른다 — 클라가 개행을 넣으면 **가짜 로그 줄**을 만들 수 있다.
- URL 노브는 `GTAS_SERVER_URL`과 같은 경로(`.env` → `build_client.sh` → esbuild define
  `__DEFAULT_DIRECTORY_URL__`). ⚠ 빌드 주입이라 **URL을 바꾸면 재빌드·재배포**가 필요하다.

## 넘으면 안 되는 계약 (서버와의 seam)

- **와이어 필드명** — 서버 `deepassist/protocol.py`의 `MessageType`/payload 필드와 **완전 일치**.
  1글자만 달라도 서버가 조용히 무시/오동작.
- **도구명** — 서버 `config.CLIENT_TOOL_NAME`이 보내는 `tool_name`(`Bash`/`Read`/…)을 `tool-executor`가
  그대로 기대. 이름이 어긋나면 도구 실행 실패.
- 위임 도구 결과 형태(`output`·`success`·`side_effects.{modified_files,diffs,created_files}`)는
  서버 `_delegate`가 파싱한다.
- 되돌리기는 서버에 `USER_REJECT_CHANGE`를 보내 다음 턴에 LLM 피드백으로 주입되지만, "되돌리기 취소"는 로컬 전용이다 —
  서버에는 거부가 그대로 남아 모델은 다음 턴까지 '거부됨'으로 인지한다.

## 자주 하는 작업

- 확장을 바꾸면 **`package.json`의 version을 직접 올려야** VSCode가 업데이트로 인식(같은 버전 vsix는
  갱신 안 됨). `build_client.sh`는 기록된 버전 그대로 빌드한다(자동 증가·`NO_BUMP` 없음).
  ⚠ **올렸으면 같은 커밋에서 서버 `deepassist/__init__.py`의 `__version__`도 같은 번호로** —
  아래 "두 version은 한 세트" 참조.
- 설치 후 webview 캐시로 **Reload Window**가 필요할 수 있다.
- `agent_complete` 뒤 `git.refresh`를 부르지 않는다 — git 저장소가 없는 워크스페이스에서 Git 확장이 "There are no available
  repositories" 알림을 띄우고, SCM 뷰는 파일시스템 감시로 갱신된다. 워크스페이스에 `status_log_*.txt`류 상태 파일을
  만들지 않는다 — 상태 로그는 OutputChannel에만.

## 검증

```bash
npm test                   # 채팅 렌더 계약 (node --test + jsdom, 네트워크·VSCode 불필요)
npm run check-types        # tsc --noEmit
```

`test/chat-render.test.js`가 **실제 `webview/chat/index.html`을 jsdom에 띄우고** `main.js`를
평가한다(손으로 흉내 낸 DOM이면 "main.js가 참조하는 id가 index.html에 없다"를 놓친다).
marked·DOMPurify·progress.js는 스텁 — 검증 대상은 **렌더 배치**지 마크다운 파서가 아니다.
고정한 계약: 세그먼트 append 순서 · 델타 누적/완결본 교체 · 도구 카드 pending→완료/실패 ·
추론 펼침→접힘 · 복사 범위(답변만) · 서브에이전트 요약 · **구버전 서버 폴백** ·
`agent-current` id 수명.

`test/markdown-surface.test.js`는 한 겹 더 묻는다 — **그 배치에 스타일이 적용되는가.**
하네스가 `theme.css`·`chat/styles.css`를 실물 그대로 인라인하므로 jsdom 캐스케이드로
`getComputedStyle`을 물을 수 있다. 배치만 보던 테스트가 v0.1.36의 불렛 튀어나감을 놓친
것이 이 파일이 생긴 이유다(본문이 `.message-content` → `.agent-seg`로 옮겨갔는데 CSS
선택자가 따라오지 못했다). 고정한 계약: 마크다운 표면 전부가 `md-body`를 찍는다 ·
목록 들여쓰기가 0이 아니다 · 긴 토큰 줄바꿈 · 표는 자체 스크롤 · 서브에이전트 이름 말줄임.
⚠ **jsdom에는 레이아웃이 없다** — 마커의 픽셀 좌표·실제 오버플로 폭은 여기서 잴 수 없고
원인 조건만 고정한다. 좌표까지 봐야 하면 실제 브라우저 하네스가 필요하다
(경위·측정법: [트러블슈팅](../memory/trouble_shootings/vscode-client.md) 2026-08-21).

`test/settings-render.test.js`는 같은 방식(실물 `webview/settings/index.html` + `main.js`)으로
**설정 패널의 "서버 메타 → 입력란 형태" 계약**을 고정한다: `models` 목록이 오면 드롭다운·
없으면 텍스트 입력 · 선택값이 저장 요청과 연결 테스트에 함께 실리는지 · 프로바이더별 값 분리 ·
목록 밖 값의 보정 · 재연결로 목록이 생기면 형태가 따라 바뀌는지. ⚠ 프로바이더 **이름**이 아니라
**데이터**로 갈린다는 성질을 함께 지킨다(ADR-0003).

`test/markdown-sanitize.test.js`는 위 둘과 달리 **실물 marked + 실물 DOMPurify**로 돈다
(나머지는 렌더 배치를 보려고 이 둘을 스텁으로 바꾸므로 sanitize 회귀가 잡히지 않는다).
⚠ **`ALLOWED_ATTR`에 넣는 것만으로는 속성이 살아남지 않는다** — DOMPurify는 URI-safe로
선언되지 않은 속성의 **값을 `ALLOWED_URI_REGEXP`로 검사**한다. 좁은 정규식을 쓰는 이 코드에서는
URI가 아닌 값(`type="checkbox"`)이 그래서 지워졌다. 면제는 `ADD_URI_SAFE_ATTR`로 주되
**`href`는 절대 넣지 말 것**(링크 주소 검사가 통째로 풀린다). `input`은 **체크박스 전용**이고
훅이 그것을 강제한다 — 답변에 입력칸을 그리지 않는다(LLM 응답은 신뢰 대상이 아니다).

⚠ 렌더를 바꾸면 **음성 대조**로 판별력을 확인할 것 — 되돌린 코드에서 그 테스트가 실패해야 한다.
왜 이렇게 검증하는지·새 계약을 어떻게 추가하는지는 개념 문서
[`docs/concepts/webview-render-testing.html`](../docs/concepts/webview-render-testing.html).

하네스의 함정(실측 — 새 테스트를 쓸 때 확인):
- `loadTs`로 번들을 올리기 **전에** vscode 스텁에 필요한 속성(`ViewColumn` 등)을 채운다 — esbuild는 `import * as vscode`를
  로드 시점의 복사본으로 만들어 뒤에 붙인 속성은 보이지 않는다. 스텁에 기록장(`state.*`)을 추가하면 `__reset`에서도 비운다 —
  앞 테스트의 흔적이 다음 테스트를 통과시켜 결함이 초록으로 보인다.
- node:test는 자식 프로세스 stdout에 결과 프로토콜을 싣는다. 모듈이 시도마다 `console.log`를 찍으면(ws-client) 평문이 끼어
  러너가 "Unable to deserialize cloned data"로 간헐적으로 죽는다(6회 중 5회) — `t.mock.method(console, 'log', () => {})`로 조용히 시킨다.
- identity 테스트는 `tls`·`child_process`·`fs`까지 모킹한다 — 번들에 함께 들어오는 http-dispatcher가 CA 풀 조립으로 OS 인증서
  저장소를 실제로 읽어(Windows는 PowerShell 전량 열거, 테스트당 최대 8초) `npm test`가 OS에 따라 몇 분씩 갈린다. CA 조립이
  실제로 일어났는지는 `caProbe.reads`로 센다.
- `posted`에 기록된 postMessage 객체는 jsdom realm의 것이다 — `assert.deepStrictEqual`로 바깥 realm 리터럴과 비교하면
  프로토타입이 달라 실패하므로 원시값만 꺼내 비교한다. 분할 동치 스냅샷은 숨긴 진행·서브에이전트 패널의 innerHTML을
  비교하지 않는다(패널 `hide()`는 내용을 지우지 않아 live로 끝낸 탭과 재생만 한 탭이 보이지 않는 차이를 갖는다).
- jsdom(cssstyle)은 `border: none`을 longhand로 풀어 두므로 shorthand getter `r.style.border`는 `'medium'`을 돌려준다 —
  테두리 제거는 `borderStyle === 'none'`으로 묻는다. `loadChat({ realProgress })`는 실물 progress.js를 올리기 전에
  `setInterval`/`clearInterval`을 무효화한다 — 트래커의 1초 interval이 살아 있으면 테스트 프로세스가 끝나지 않는다
  (경과 시간은 렌더 시점 계산이라 타이머 없이도 단언할 수 있다).

## 빌드

```bash
./build_client.sh            # .vsix + dist/client 게시 → 기존 사용자에게 업데이트 알림 (ADR-0008)
./build_client.sh --no-publish   # 게시 없이 vsix만
```
⚠ **게시가 기본 동작이다** — 옵션 없이 빌드만 해도 그 서버 사용자 전원에게 알림이 나간다.
서버 계약 변경과 짝지어 검증할 것.

### ⚠ `package.json`의 `version`은 이제 **배포 조건**이다 (`src/update/`)

서버가 게시한 vsix 버전이 설치본보다 **높을 때만** 사용자에게 알림이 간다
(`session_init.client_update` → `update/update-notice.ts`). 확장을 고치고 version을 올리지
않으면 **아무에게도 전달되지 않는다** — VSCode도 같은 버전 vsix를 업데이트로 보지 않는다.

- 판정부(`update/version.ts`)에 **`vscode`를 import하지 말 것.** 순수하기 때문에
  `test/update-version.test.js`가 esbuild로 번들해 그대로 돌린다(확장 호스트 스텁 불필요).
- ⚠ **두 version은 한 세트다 — `package.json`을 올리면 서버 `deepassist/__init__.py`의
  `__version__`도 같은 번호로 올린다.** 서버 값은 `/api/health`의 `version`으로 나가는,
  *붙어 있는 서버가 어느 릴리스인가*를 확인하는 유일한 표면이다. **version을 올릴 계기는 늘
  클라 쪽에 있고**(배포 조건) 서버 값은 아무 증상도 내지 않으므로, 짝지어 올리지 않으면
  서버만 조용히 뒤처진다 — 2026-09-03에 실제로 그랬다(클라 1.0.11·1.0.12 두 번 동안 서버는
  `1.0.10`에 정지. 그중 `1.0.12` 커밋은 `deepassist/ws/session.py`까지 함께 고쳤다).
  `tests/test_version_alignment.py`가 이 일치를 고정한다.
- **다운로드 호스트는 매니페스트가 정하지 않는다** — 지금 붙어 있는 서버 주소에서만 파생하고,
  `download_path`에 절대 URL이 오면 무시한다. 서버 파일 한 줄로 클라를 임의 호스트에 붙일 수
  있는 결합은 만들지 않는다.
- 폴링 타이머를 추가하지 말 것. 접속·재접속마다 `session_init`이 오므로 그것으로 충분하다
  (수동 확인은 명령 `gtas.checkForUpdate`).
- 설치(`update/installer.ts`)는 **검증을 통과한 것만** VSCode에 넘긴다(sha256·크기). 이 검증이
  막는 것은 전송 손상이지 서버 신뢰가 아니다 — 해시도 그 서버가 준 것이다.
- ⚠ **기대값은 내려받기 직전에 새로 얻는다**(`update-notice.refreshed` → `manifest_path` 재확인).
  `session_init`의 size·sha256은 **접속 시점**의 값이고 바이트는 **클릭 시점**의 배포본이라,
  그 사이 재게시가 있으면 아무도 잘못하지 않았는데 "크기 불일치"로 죽는다. 같은 버전으로 다시
  게시하면 `notified` 억제 때문에 새 알림도 안 떠서 그 창은 **다시 로드할 때까지** 갇힌다
  (2026-09-04 실사고). 재확인 응답도 `normalizeUpdateInfo`를 거친다 — 신뢰 경계는 하나다.
  ⚠ **재확인 결과가 설치본보다 높지 않으면 설치하지 않는다.** 재확인은 "지금 것을 받는다"는
  뜻이지 "무엇이든 받는다"가 아니다 — 알림 뒤 서버가 **롤백**하면(사고 대응 때 실제로 한다)
  사용자는 "새 버전이 있습니다"를 보고 눌렀는데 더 낮은 버전이 깔리고, 그 사실은 설치가 끝난
  뒤 문구에서야 드러난다(= 동의한 적 없는 다운그레이드). 재확인을 넣기 전에는 알림 자체가
  `isNewerVersion` 게이트를 통과해야 떠서 구조적으로 불가능했던 경로다.
  ⚠ **재확인 구간에도 진행 표시를 둔다.** 진행률 알림은 내려받기 시작에야 뜨므로, 그 앞의
  HTTP(최대 10초)를 덮지 않으면 버튼을 눌러도 화면이 조용하다 — 이 파일이 이미 경계하는
  "사용자는 버튼이 먹통이라고만 느낀다"와 같은 실패다.
- ⚠ **실패는 단계로 갈라 알린다**(`InstallOutcome.stage`). `download`면 설치는 시도조차 하지
  않았고 받아 둔 파일도 없다 — "내장 명령과 code CLI 양쪽 모두"라고 알리면 신고를 받은 사람이
  설치 경로를 파게 되고, 있지도 않은 파일로 수동 설치하라고 권하게 된다.
- ⚠ **턴 실행 중에는 리로드를 제안하지 않는다** — 리로드가 WS를 끊고, 끊기면 그 턴이 서버에서
  취소된다(ADR-0007). 미뤄 둔 제안은 **턴 종료와 재접속 양쪽**에서 다시 묻는다. 재접속 재시도를
  빼지 말 것 — 턴 도중 끊기면 `agent_complete`가 영영 오지 않아 제안이 영원히 미뤄진다.
- ⚠ **`workbench.extensions.installExtension`은 폐쇄망에서 실패한다.** 파일 `Uri`를 줘도 내부적으로
  확장 갤러리에 붙어 `No Servers`로 거부된다(2026-08-27 실사고). 그래서 설치는 **내장 → CLI
  (`code --install-extension <vsix> --force`) → 수동** 세 경로다. 이 순서와 실패 경로(파일 보존 +
  `Install from VSIX...` 안내 + 명령 복사)를 지우지 말 것.
- ⚠ **오류 문구로 갈라 태우지 말 것.** `No Servers`는 VSCode 버전에 따라 바뀌고 그 명령은 문서화도
  되어 있지 않다. 언제나 CLI를 시도하고, 실패하면 **양쪽 사유를 합쳐서** 낸다(한쪽만 보이면 오진).
- ⚠ **CLI 탐색의 출발점은 `process.execPath`다**(= 지금 도는 VSCode 자신). appRoot 유추는 원격·
  포터블 설치에서 빗나가고, **PATH에는 설치 루트만 들어가 `bin/code.cmd`를 못 찾는다**
  (2026-08-28 Windows 실사고). 이 후보를 지우면 Windows 기본 설치에서 폴백이 통째로 죽는다. `execPath` 다음 후보는 레이아웃
  실측값이다: 데스크톱 `appRoot`(`<설치>/resources/app`) → 두 단계 위 `bin/code`, 원격 서버 `<server>/bin/remote-cli/code`.
  PATH 탐색의 Windows 확장자는 `PATHEXT` 순서를 따른다.
- 사용자에게 주는 **수동 설치 명령은 절대 경로**로 — `code …`는 PATH 미등록 환경에서 또 실패한다.
  CLI를 아예 못 찾았으면 **명령 복사 버튼을 주지 않는다**(실행 가능한 `code`가 없다는 뜻이다).
- ⚠ CLI 후보는 **절대 경로만** 쓴다. `execPath`가 비면 `dirname('')`이 `.`이 되어 상대 경로가
  되고, **확장 호스트 cwd(사용자 워크스페이스)의 `bin/code`를 실행**하게 된다 — 실측 재현했다.
- 하위 프로세스는 **반드시 `shell-detector.spawnCapture()`**(비동기·타임아웃·SIGKILL·stderr). 새로
  spawn 헬퍼를 만들지 말 것 — 동기 spawn 금지 불변식이 여기에도 걸린다.
- 동작 노브는 `gtas.autoUpdate` **하나**다(`prompt`/`auto`/`off`). 새 플래그를 만들지 말 것.
  ⚠ `off`여도 **서버 최소 요구 미달이면 알린다**(그대로 두면 사용자는 왜 안 되는지 모른다),
  `auto`여도 **건너뛴 버전은 설치하지 않는다**(명시적 거절을 자동이 덮으면 안 된다),
  수동 확인은 **모드와 무관하게 항상 묻는다**. 값은 판정 시점에 읽는다(생성자에 캐시 금지). `auto` 모드의 설치 실패도
  사용자에게 알린다 — 조용히 실패하면 사용자는 영원히 구버전에 남는다.
- 리다이렉트는 **같은 호스트로만** 따라간다. 아니면 호스트를 매니페스트가 정하지 못하게 한
  설계가 리다이렉트 한 줄로 무력해진다.

### ⚠ 기본 서버 주소는 빌드 시점에 주입된다 — 소스에 하드코딩하지 말 것

배포 대상 서버 IP를 `extension.ts`에 적으면 **주소가 두 곳으로 갈라진다**(코드와 `.env`).
값은 리포 루트 `.env(.sample)`의 `GTAS_SERVER_URL` 하나로 관리하고, `build_client.sh`가 그 한 줄만
뽑아 `esbuild.js`의 `define`으로 `__DEFAULT_SERVER_URL__`에 굽는다. 확장은 서버와 **다른 머신**에서
돌아 `.env`를 런타임에 읽을 수 없으므로, `.env`가 있는 서버에서 빌드할 때 굽는 것이 유일한 경로다.

- 런타임 우선순위: VSCode 설정 `gtas.serverUrl` > 클라 환경변수 `GTAS_SERVER_URL` > 빌드 주입값.
- `.env.sample`에 **현재 배포 서버 주소가 기본값**으로 들어 있다 — `cp .env.sample .env` 후
  그대로 빌드하면 사용자 설정 없이 접속된다. 배포 서버가 바뀌면 그 값을 고치고 다시 빌드한다.
- 값을 비우면 **기본값 없이** 빌드된다(자리표시자 `<...>`를 넣은 경우도 esbuild가 걸러 같은 결과).
  그 vsix는 사용자가 `gtas.serverUrl`을 넣어야 연결되며, 미설정 시 `activate`가 설정 열기 버튼과
  함께 경고를 띄운다.
- `/ws` 접미사는 `extension.ts`가 한 번만 정규화한다 — 값에 붙여도 빼도 같은 결과.
- ⚠ **설정 패널(`settings-view.ts`·`webview/settings/`)은 서버 주소를 읽지도 쓰지도 않는다.**
  예전엔 "main.js 호환용"으로 숨긴 빈 `#server-url` input이 저장 왕복에 실려 사용자가 손으로 넣은
  `gtas.serverUrl`을 `""`로 지웠다(2026-08-27). 표시용으로도 되살리지 말 것 —
  `test/settings-server-url.test.js`가 고정한다.
- ⚠ **`gtas.serverUrl`에 값이 있으면 재빌드가 무력해진다.** 우선순위 1위라, `.env`를 새 주소로
  고쳐 다시 구워도 그 값으로 계속 접속한다. 그래서 **실효 주소와 그 출처**를 `activate`가 출력
  채널 첫 줄과 상태바 툴팁에 남긴다(`serverUrlSource`) — 없으면 어느 경로가 이겼는지 사후에도
  알 수 없다.
- ⚠ 빌드 시에는 **셸의 `GTAS_SERVER_URL`이 `.env`보다 우선**한다. `build_client.sh`가 값과 함께
  **출처**를 찍으니 그 줄을 확인할 것(`unset GTAS_SERVER_URL` 후 재실행하면 `.env`가 쓰인다).
