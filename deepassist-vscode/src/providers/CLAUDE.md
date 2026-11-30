# 채팅 표면과 버퍼 (`src/providers/`)

> 채팅은 세션마다 에디터 탭 하나이고 탭은 X 한 번에 dispose된다 — 대화의 사본은 `TranscriptBuffer`가 들고, 다시 열린 탭에 `transcript_replay` 뒤 live로 잇는다.
> **이유는 각 파일 머리말**과 설계 [`chat-surface-placement.html`](../../../docs/design/chat-surface-placement.html)에 있다. 부모 [`CLAUDE.md`](../../CLAUDE.md) "채팅 표면은 하나" ·
> 화면 쪽 [`webview/chat/CLAUDE.md`](../../webview/chat/CLAUDE.md) · 탭 수명 [`../session/CLAUDE.md`](../session/CLAUDE.md).

## 열기 (`chat-panel.ts`)

- **여는 경로는 `ChatPanelProvider.reveal(session)` 하나다**(호출부는 `SessionManager.reveal()`과 응답 요청의 `needSurface`). ⚠ 컬럼을 넘기지 않는다(열린 패널이 매번 옮겨진다). 사이드바 채팅 뷰(`gtas.chatView`)는 없다 — 되살리지 않는다(`test/chat-surface.test.js`).
- ⚠ **패널을 만들기 전에 탭 목록을 본다**(`editor-target.chatTabs()` · `_staleTabsFor`) — 복원된 webview 탭은 처음 보일 때까지 provider에 오지 않아 그냥 만들면 탭이 둘이 된다. 닫기를 기다린 뒤 패널을 다시 확인한다.
- ⚠ **복원 탭은 탭 키로 짝짓는다**(webview가 `tab_info.key`를 `vscode.setState`에 → `deserializeWebviewPanel(panel, state)`). 이미 패널이 있으면 늦게 온 탭을 닫는다. 키 없는 탭은 패널 없는 세션이 하나뿐일 때만 붙인다.
- `deserializeWebviewPanel`은 `webview.options`를 다시 설정한다(reload 뒤 휘발).
- ⚠ **webview 스크립트 토큰(`{{HISTORY_JS}}` 등)을 더하면 치환부 전부**: `_loadHtml`(+ `settings-view.ts`) · `tools/harness/lost_turn_e2e_client.js` `buildPage` · `webview_chromium.py` `build_page` · `test/helpers/chat-dom.js`.

## ready와 버퍼 (`chat-controller.ts` · `transcript-buffer.ts`)

- ⚠ **attach ≠ ready.** `_onWebviewReady`는 스냅샷 → 리플레이 → 포커스 → 등록 순이고 **사이에 `await`를 넣지 않는다**. `change_sets{alive}`는 리플레이 앞, 연결 상태는 리플레이 뒤다.
- ⚠ 재생이 끝난 webview는 처음부터 열려 있던 webview와 같은 상태다 — "중간에 합류했다" 플래그를 두지 않는다.
- ⚠ **채팅으로 가는 메시지 종류를 새로 만들면 분류표에 올린다**(`TIMELINE_TYPES` · `PANEL_TYPES` · `SNAPSHOT_TYPES` · 일회성 회신 `ONE_SHOT_TYPES` · `REQUEST_TYPES` · `OUT_OF_BAND_TYPES`). 안 올리면 다시 연 탭에서만 안 보인다.
- ⚠ **기록을 위해 live 메시지를 고치지 않는다** — `postMessage`는 받은 그대로 보낸다.
- ⚠ **병합 규칙은 webview의 렌더 규칙을 따른다**(`block_id` 델타 병합 · `pendingDiffs` · `diffWindow` — 비우는 때는 `agent_complete`와 끊김). 한쪽만 고치면 다시 연 탭이 갈린다.
- ⚠ **webview로 시각이 아니라 나이(`age`, ms)를 보낸다**(다른 머신일 수 있다). `at`은 시각을 포착하는 곳(`ProgressTracker.start` · `onToolCall` · `AgentsTracker.onActivity` · `TurnStatus.start`)에만.
- 디스크에 쓰는 경로는 둘이다(`screen.json` · `screen-open.json`): 주기 저장 `ScreenPersister`(→ `saveScreen`)와 🔄 보관 직전의 `archiveScreen`(`onBeforeReset`). 둘 다 세션 기록 큐를 탄다. 동기화가 꺼져 있으면 윈도우 리로드에 대화가 사라진다.
- ⚠ 재기동 · 복원은 `--extensionTestsPath`로 검증할 수 없다(상태가 이어지지 않는데 통과해 보인다).

## 컨트롤러의 기능별 규칙

- **추가 지시**(계약은 부모 "실행 중 추가 지시"): ⚠ `_sendSteer`는 `_sendUserPrompt`와 **다른 경로**다(턴 번호 · 자동 이어가기 횟수 · 첨부 · 상태바를 건드리지 않는다). 열린 턴이 없으면 서버에 묻지 않고 `rejected: not_running`이고,
  `buffer.recordSteer`도 기록하지 않는다(다시 연 탭이 영원히 실행 중이 된다). 재전송은 `pendingSteers`로 판정한다 — 열린 탭이 있으면 `steer_resend`, 없으면 직접(`direct`). 중지한 턴이면 보내지 않고, 모드는 **그 지시가 들어간 턴의 것**이다. 중복은 `resendInFlight`.
- **입력 기록**(`prompt-history.ts`): ⚠ 저장은 `workspaceState`(`gtas.promptHistory`, `PROMPT_HISTORY_MAX`)다. 기록은 컨트롤러가 **수신 시점에** 하고 `auto` · `settles`는 뺀다. `prompt_history`는 버퍼를 거치지 않고(`_broadcast`) ready 때 따로 보낸다.
  한 창의 모든 탭이 같은 목록을 본다(`PromptHistory.onChange` — 구독은 `releasePromptHistory`가 푼다).
- **스킬**: ⚠ `lastSkillsResult`는 `session_init`에서 비운다(재접속 뒤 `mine:*` 칩이 잘못 살아난다). 다시 연 탭에는 `session_init` **뒤에** 보낸다.

## 채팅 그룹 잠금 (`util/chat-group-lock.ts` — 실측과 정책은 그 머리말)

- 되돌리지 않는다: `panel.active`를 믿지 않는다 · 비활성 그룹을 다른 그룹에도 있는 파일 URI로 가리키지 않는다 · `onDidDispose` 시점의 탭 목록으로 판단하지 않는다(따라잡기를 기다린다) · `fileColumn()`의 채팅 컬럼 회피를 지우지 않는다.
- ⚠ **그룹 단위다** — 채팅 탭이 있는 동안 한 번만 잠그고 마지막 채팅 탭이 떠날 때 푼다. ⚠ **같은 그룹을 두 번 풀지 않는다**(`released` — 둘째 해제는 사용자가 직접 잠근 그룹을 푼다).

고정: `test/chat-surface.test.js` · `chat-controller.test.js` · `transcript-buffer.test.js` · `chat-replay.test.js` · `chat-steer-reopen.test.js` · `chat-prompt-history.test.js` · `chat-group-lock.test.js`(보는 것은 **우리가 무엇을 부르는가**까지 — 실제 이벤트 순서는 `vscode_multi_tab_e2e.py`).
