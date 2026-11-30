# 채팅 화면 (`webview/chat/`)

> 화면만 제약하는 규칙의 목록이다. **이유는 해당 함수의 JSDoc**(`main.js` · `progress.js` · `history.js` · `webview/shared/markdown.js` · `contrast.js`)과 `memory/trouble_shootings/vscode-client.md`에 있다.
> 기능 계약(수정 파일 · 스킬 · 추가 지시 · 오류 카드 · 이미지 첨부)은 부모 [`CLAUDE.md`](../../CLAUDE.md), 버퍼 · ready 순서는 [`src/providers/CLAUDE.md`](../../src/providers/CLAUDE.md), 테스트 방법은 [`webview-render-testing.html`](../../../docs/concepts/webview-render-testing.html).

## 리플레이와 live

- ⚠ **live와 리플레이는 같은 `dispatch()` · `beginTurn()`을 돈다.** `replayMode`가 가르는 곳은 `chat-surface-placement.html` §06의 표와 `turn_changes`의 `aliveSets`(live에서만 더한다) · `handleSteerResend`의 방어 분기다. 분기를 더하면 `test/chat-replay.test.js`의 **분할 동치**가 덮는지 확인한다.
- ⚠ **리플레이는 화면을 비우고 시작한다**(`handleTranscriptReplay`). **항목 하나의 실패로 멈추지 않는다**(실패 건수를 알린다). 답을 받지 못한 요청 카드는 재생이 **전부 끝난 뒤에** 닫는다.
- 새 메시지 종류를 `dispatch()`에 더하면 `transcript-buffer.ts` 분류표에도 올린다.

## 읽는 사람의 화면 — 끌어내리지 않고, 지우지 않고, 묻히지 않게

- ⚠ **`scrollToBottom()`은 위로 올려 읽는 중이면 내리지 않는다**(새 내용은 `#jump-latest`). `force`는 내가 보낸 메시지 · 추가 지시 · 재생 끝 · `#jump-latest` 클릭에만 — 새 호출부에서 주지 않는다.
  판정은 "맨 아래인가"가 아니라 **"우리가 놓은 위치보다 위로 갔는가"**다. 버튼 줄의 높이는 0으로 둔다.
- ⚠ 상태 줄 · 패널로 목록 높이가 줄면 `pinBottomOnResize`가 다시 붙인다 — 판정은 **바뀌기 전 높이**로 한다.
- ⚠ **사용자가 친 글은 `renderUser`로 그린다**(`mdInto(el, text, renderUser)` — 원시 HTML을 글자로 둔다). `marked.use`로 하지 않는다(전역이라 답변까지 바뀐다).
- ⚠ 답변은 **아는 이름만 태그로** 읽는다(`HTML_TAGS`). `<think>` · `<thinking>`은 서버 `reasoning.py` `_OPEN_TAGS`와 한 쌍이다. **마지막은 언제나 DOMPurify다** — 건너뛰는 길을 만들지 않는다.
- ⚠ 버튼 · 코드 글자색은 `var(--da-button-fg, …)` · `var(--da-code-fg, …)`다. 테마의 짝이 3:1에 못 미칠 때만 `shared/contrast.js`가 값을 준다 — 모든 테마에 다른 색을 주지 않는다. 두 webview가 모두 싣는다.
- ⚠ **턴이 끝났다고 `focus()`하지 않는다** — `mayTakeFocus()`가 사용자가 이 채팅에 있을 때만 준다.
- ⚠ 헤더에 버튼을 더하면 사이드바 폭(약 210px)에서 넘치는지 본다. `.header-row` · `.header-actions`를 `nowrap`으로 되돌리지 않는다.
- 고정: `test/chat-scroll.test.js` · `theme-contrast.test.js` · `markdown-sanitize.test.js` · `screen-persister.test.js`. 실측: `tools/harness/vscode_editing_e2e.py`(T) · `vscode_image_e2e.py`(사이드바 폭).

## 마크다운 본문은 `md-body`로만 넣는다

- 마크다운은 **`mdInto(el, text)`로만** 넣는다. 템플릿 문자열이면 마크업에 `md-body`를 직접 쓴다(빠지면 목록 마커가 말풍선 밖에 그려진다).
- ⚠ CSS 선택자를 특정 컨테이너 클래스로 되돌리지 않는다(컨테이너는 개편마다 바뀐다). 클래스는 **렌더 지점에서** 찍는다.
- 좁은 폭 + 공백 없는 긴 토큰이 기본 시나리오다. 새 표면에는 줄바꿈이나 말줄임을 함께 준다.

## 실행 중 표시 — "지금 무엇을 하는가"는 `TurnStatus` 하나가 정한다 (`progress.js`)

- ⚠ **판단은 실제로 받은 프레임으로만 한다**(`call_id` 짝 · 실행 중 서브에이전트 · 보이는 `status_update.message` · 마지막 텍스트의 채널). 서버가 보내지 않는 값(`activity` · `phase` · `turn`/`max_turns`)을 기다리는 칸(횟수 · 턴 링)을 되살리지 않는다(`phase` 표기 칸 `.av-phase`와 상태바의 `turn/maxTurns`는 수신 전용 잔재로 남아 있다).
- ⚠ 아바타는 스스로 판단하지 않고 `tracker.setActivity()`로 받는다. 도구가 둘 이상이거나 서브에이전트가 돌면 이름이 아니라 **개수**로 말한다(루트 "멀티 에이전트").
- ⚠ 서브에이전트의 `end`는 개수 말고는 아무것도 바꾸지 않는다(버퍼가 끝난 에이전트의 `agent_activity`를 지워 다시 연 탭과 갈린다).
- ⚠ **`status_update.transient: true`는 상태 줄에만 보이고 타임라인에 남기지 않는다**(버퍼 panelOnly). `transient` 없는 안내는 타임라인에 남긴다. 둘을 합치지 않는다.
- `restoreIdleState`가 `stop()`을 부르고 숨길 때 문구도 비운다. 턴 끝 줄(`.turn-end`)은 `handleAgentComplete`와 `markTurnInterrupted`에서만 그리고, 시각은 재생 모드와 무관하게 잡는다(`beginTurn` · `replayAt`).
- ⚠ 1초 타이머는 **경과 시간 텍스트만** 고친다. `prefers-reduced-motion` 가드를 두지 않는다.
- `_renderToolTimeline()`과 `state.toolEntries` 수집은 인라인 카드 복구용으로 남긴다(지울 때는 둘을 함께).
- 고정: `test/turn-status.test.js` · `chat-replay.test.js`(`look()`이 상태 줄까지 비교) · `progress-render.test.js`. 하네스 스텁은 `StubTurnStatus`(`test/helpers/chat-dom.js`).

## 카드

- ⚠ **webview sandbox에는 `window.prompt`가 없다.** 카드의 텍스트 입력은 `request_input{kind, requestId}` → 확장 `showInputBox` → `input_result{kind, requestId, cancelled}` 왕복이다(응답 전까지 버튼 잠금, `cancelled`면 버튼만 복원).
- ⚠ **승인 · 질문 카드의 클릭은 pending만 만들고 `approval_ack`/`clarification_ack{ok}`로 확정한다**(미연결의 `send`는 조용히 실패한다). `ok=false`면 재시도 가능으로 둔다.
- ⚠ 승인 카드 문구는 요청의 종류를 따른다(`approvalWording`): `tool_name`이 있으면 도구 승인 — 파일 줄은 서버의 `access`(read · write · exec · web)로 고르고, 거부는 그 호출 하나의 "거부"(턴은 이어진다), 무응답은 "자동 거부"다.
  `tool_name` 없는 Plan Mode 카드는 종전 문구다. 고정 `test/chat-approval-gate.test.js` · 실측 `vscode_multi_tab_e2e.py --only V17`.
- `session_init.apps`는 서버가 보내지 않는다 — `renderAppSwitcher`의 "앱 정보 없음" 안내를 되살리지 않는다(`gtas.switchApp`은 `gtas.appsAvailable`일 때만 팔레트에).

## 입력창의 키 처리 — `handleSkillKey` → `handleHistoryKey` → Enter (순서가 계약)

- **스킬 팝업 · 칩**(계약은 부모 "스킬"): ⚠ 팝업 열림 + IME 조합 중이면 무동작 → 고를 행이 있으면 ↑↓ · Enter · Tab · Esc → 팝업 닫힘 + 커서 맨 앞이면 Backspace가 칩을 `/이름`으로 되돌린다. **빈 카탈로그는 Enter를 가로채지 않는다.**
  - ⚠ 팝업은 서버가 보낸 카탈로그(`session_init.skills`, 내 스킬 동기화 뒤에는 `skills_sync_result.skills` — id 접두 `deepassist:` · `mine:`)만 그린다. 칩 없이 친 `/code-review`는 평문으로 나간다.
  - ⚠ 칩은 **본문과 같은 규칙**으로 비운다(`submitPrompt`가 `true`일 때만). 쓸 수 없는 칩(`chipAvailability`)으로는 보내지 않는다.
  - ⚠ 말풍선 배지는 `.message-content`의 **형제**이고 **id 접두로만** 만든다(카탈로그를 보면 재생과 live가 갈린다).
  - 칩 높이 재계산은 `resizeInput()` 하나, 스크롤은 `syncChipScroll`, 폭은 `text-indent`. 측정 폭 0일 때의 글자 수 어림 분기는 jsdom용이라 지우지 않는다. placeholder는 `updatePlaceholder()`만 쓴다.
  - 고정: `test/chat-skill-popup.test.js`.
- **입력 기록 ↑↓**(저장 · 전파는 `src/providers/CLAUDE.md`): ⚠ 여러 줄 편집을 뺏지 않는다 — 입력이 비었거나 불러온 항목 그대로일 때, 아니면 커서가 맨 앞(↑) · 맨 끝(↓)일 때만. IME 조합 중 · 수식키 · 선택 영역이면 무동작.
  ⚠ 탐색 중에 온 목록은 미뤘다가 탐색이 끝나면 쓴다. 위치 표시는 `#history-pos`(1이 가장 최근). 고정: `test/chat-prompt-history.test.js`.
- **IME 조합 중 Enter — 확정되면 보낸다**(`main.js` 입력창 · `history.js` 이름 편집): 조합 중 keydown Enter(`isComposing` 또는 keyCode 229)는 그 자리에서 **보내지도 버리지도 않고** 예약했다가 `compositionend`에서 보낸다(`enterAfterComposition` — 플랫폼마다 Enter가 오는 순서가 다르다).
  ⚠ 한 번만 간다. 다른 키가 먼저 오거나 blur면 예약을 버린다. `/` 팝업이 열려 있으면 팝업이 먼저 받는다.
  고정: `test/chat-steer.test.js` · `chat-history-panel.test.js`. 실측: `vscode_multi_tab_e2e.py --only V15`(CDP로 실제 Blink 조합 경로) · `run_ime.sh --only V14`(Linux ibus-hangul). ⚠ Windows · macOS 실기기의 OS 입력기는 미실측이다.

## 추가 지시의 화면 (계약은 부모 "실행 중 추가 지시")

- ⚠ 추가 지시는 새 말풍선이 아니라 **타임라인의 `.steer-seg`**다(말풍선을 세우면 이후 답변이 그 위에 쌓인다). 본문은 텍스트로 넣는다(`mdInto` 아님).
- ⚠ 턴 도중 입력창이 열려 있으므로 `ta.disabled`만 보던 게이트(`updatePopup` · 칩 Backspace 포함)는 `turnRunning`도 본다.
- 보내기 전 검사: `/`로 시작하는 본문은 보내지 않고 안내 · 칩이 있으면 거부 · 상한(`steer_limits`). 글은 언제나 입력창에 남는다.
- ⚠ 답을 못 받은 `sending` 칩은 턴 종료에서는 두고 끊김 · 새 세션에서 닫는다(`closeOpenSteers`).
- ⚠ 다시 보내는 메시지에 `settles{ids, how}`를 싣고, 못 보냈으면 `steer_resend_failed`를 보낸다. 종결된 칩을 스스로 바꾸지 않는다(다시 연 탭에서 "다시 보내기"가 되살아난다).
