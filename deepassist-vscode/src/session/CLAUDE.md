# 대화 탭 · 세션 수명 (`src/session/`)

> 탭마다 대화 하나 · WS 연결 하나(ADR-0017, 서버·와이어 무변경). **이유는 각 파일 머리말**(`session-manager.ts` · `chat-session.ts` · `open-tabs.ts`)과
> 설계 [`multi-session-tabs.html`](../../../docs/design/multi-session-tabs.html) §05~§08 · §16에 있다 — 고치기 전에 읽는다. 여기는 되돌리면 안 되는 것의 목록이다.
> 부모 [`CLAUDE.md`](../../CLAUDE.md) "대화 탭" · 패널 짝짓기 [`../providers/CLAUDE.md`](../providers/CLAUDE.md). 롤백은 `features.MULTI_TAB_ENABLED = false`(플래그를 바꾸면 version 상향).

## 배선 (`ChatSession`)

- **순서가 계약이다**: `onSessionInit`은 webview 전, `onConnection`은 실행 표시를 내리기 전이고 **자기 세션의** 실행 여부만 넘긴다(상태바 전체를 넘기면 다른 탭의 실행이 이 탭에 "끊김으로 중단"을 적는다).
- 기동의 `adoptAtStartup`(→ `restoreScreen`)은 패널 serializer 등록보다 **먼저**다(`extension.ts` `activate`: `manager.startup()` → `registerWebviewPanelSerializer`).
- ⚠ `agent_complete`: 실행 표시 내림 → `onTurnCompleted` → 컨트롤러 → 업데이트 알림(컨트롤러가 먼저면 보류 지시로 연 새 턴이 "끝난 턴"으로 적힌다).
  잃은 턴은 순서가 다르다 — `ChatController._closeLostTurn`이 `onTurnLost`를 먼저 부르고 합성 `agent_complete`를 뒤에 보낸다.
- ⚠ **세션 단위 — 공유 금지**: `WSClient` · `ChatController`(+버퍼) · `SdkTranscriptSync`(자기 포인터 칸) · `ScreenPersister` · `ToolExecutor` · `SkillsState` · 상태바 슬롯 · 이미지 광고.
  창 공유: 저장소 · 자격증명 · 설정 · 신원 · 로거 · 상태바 · 업데이트 알림 · 설정 패널 · 입력 기록 · `SkillActions`.

## 제어 세션 (가장 오래 산 세션 — 설정 패널 · 보존 정리 · 모두 삭제가 이 연결을 쓴다)

- ⚠ 끝날 때까지 바꾸지 않는다. 승계는 **끝내는 중이 아닌** 가장 오래된 세션이다(`control` — `sessions[0]`으로 되돌리지 않는다).
- ⚠ **언제나 연결돼 있어야 한다**(`onOpened` · 승계 때 `resyncControl`). 복원 중이면 기록 목록 · 판정은 `librarian`에게.
- ⚠ 다른 세션의 `session_init`은 프로바이더 메타가 바뀌었을 때만 설정 패널에 넘긴다(`_resetModelsToServerDefaults`가 직접 입력한 모델 칸을 되돌린다).

## 탭 닫기와 끝내기 (`SessionManager`)

- 상한은 **살아 있는 세션 수**다(`MAX_CHAT_SESSIONS`, 탭 수 아님). 넘으면 `tab_notice`.
- 탭 닫기는 분리이고, 끝낼 조건은 `endBlocker` 하나가 정한다(서버 능력은 제어 세션에게 묻는다).
- ⚠ 전환 표시는 스스로 다시 붙지 않는 세션(`wontReconnect` — 재연결 정지 · 4401)을 막지 않는다. 🔄의 로컬 단계(`isRefreshing`)는 언제나 막는다.
- ⚠ **끝내는 순서가 계약이다**: `waitForCommit` → 다시 열 수 있는지 재확인 → `screenPersister.flush` → 탭 · 실행 · 복원 · 새로고침 재확인과 `onRefresh('keep')`(되돌릴 수 없음)를 **`await` 없이 붙여서**(보낸 턴이 없는 세션도) →
  `screenPersister.dispose` + `whenIdle` → `cancelAll` → `WSClient.dispose()`(이후 연결 시도 무시) → 목록 저장 → 승계.
- ⚠ **판정 계기를 빼지 않는다**: 탭 닫힘 · 턴 종료 · 그 턴의 commit 도착(`commitReceived`) · 어느 세션이든 `session_init` · 복원 종료 · 재연결 정지 · 서버 거절(`connectionChanged`) · 세션 수 변화. 빠지면 그 세션이 연결과 상한 한 칸을 쥐고 남는다.
- ⚠ 끝내는 대화 id는 절차 **시작 때** 쥔다(`closingIds`). 끝내기를 되돌리면 `evaluateOthers`.
- `ending` 뒤에 온 그 세션의 복원 탭은 닫고 끝나면 다시 연다(`reopenEnding`). VSCode가 닫은 채팅 탭을 되살리기 시작하면 끝난 세션 키도 다뤄야 한다(V8이 감시).
- 보지 않고 닫은 복원 탭은 `onClosed`가 없다 — `reconcileOrphans`가 넘겨받지 못한 채팅 탭이 없을 때만 분리로 본다(`settingUp` · `mayHaveRestoredTab` 세션 제외).
- `shuttingDown` 뒤에는 새 연결 · 새 끝내기를 시작하지 않고 탭 닫힘을 수명에 반영하지 않는다.
- 재연결 정지 안내는 **장애마다 한 번**(`WSClient.onReconnectHalted`) — 이미 멈춘 다른 세션이 있는가로 가른다(토스트가 닫혔는지가 아니다).

## 기록 패널 · 재시작

- ⚠ `tab_info` · `tab_notice` · `history_list` · `history_result` · `history_changed` · `history_show`는 **대화가 아니다** — 버퍼에 남기지 않는다(`OUT_OF_BAND_TYPES`). `sendOutOfBand`로 보내되 `tab_info`는 `setTabInfo`(ready마다 재전송), `history_show`는 `showHistoryPanel`(ready webview가 없으면 예약)이다.
- 같은 창의 다른 탭이 쥔 대화는 "다른 창"이 아니라 "열림"이다. 기록 패널의 개별 삭제는 열린 대화를 지우지 않는다(모두 삭제 `gtas.deleteTranscripts`는 예외 → `../transcript/CLAUDE.md`).
- 다시 열기: 새 탭은 연결 **전에** `seedCaps` → `switchTo` → `replaceScreen` → 연결. 이름 바꾸기 · 보관(`history_keep`)은 그 대화를 쥔 세션의 큐로.
- 재시작(`open-tabs.ts` · `gtas.chat.openTabs`): 제어 세션만 곧바로 연결하고 나머지는 탭이 보일 때. 분리 항목은 버린다(대화는 closed/archived).
  ⚠ 전부 분리여서 세션이 하나도 안 남으면 앞에서부터 대화를 되찾고, 열린 항목이 하나라도 있으면(빈 탭이어도) 그 탭이 우선이다.
- 첫 항목은 옛 키 `gtas.transcript.activeConversation`에도 쓴다. 옛 키의 대화를 어느 항목도 쥐고 있지 않으면 그 대화를 첫 항목으로 삼는다(다른 항목이 쥐고 있으면 그대로, `OpenTabs.load`). 키가 있는데 맞는 세션이 없는 복원 탭은 닫는다.

## 검증

- 고정: `test/session-manager.test.js` · `chat-session-isolation.test.js` · `open-tabs.test.js` · `chat-history-panel.test.js` · `multi-tab-flag.test.js`. ⚠ 디스크 작업을 이벤트 루프 틱 수로 기다리지 않는다(`until`이나 반환 Promise).
- 실측(`tools/harness/`): `multi_tab_e2e.py`(실제 서버 + 세션 코드) · `multi_tab_ui_e2e.py`(+ Chromium webview · 실제 패널 provider) · `multi_tab_phase0.py` · `multi_tab_concurrency.py`(`--stall-trace`) ·
  `vscode_multi_tab_e2e.py`(실제 VSCode — Linux는 `xvfb-run`, root면 `--no-sandbox`로 뜬다, `--only V8` · `V9`(서버를 내려 재연결 정지) · `V16`(같은 작업 공간의 두 창) · `V18`(크래시 뒤 재실행 — 남은 잠금의 pid를 다른 프로세스가 받아도 대화를 되찾는다) 등, 시나리오는 설계 §16). Windows · macOS · Remote-SSH 미실측.
- ⚠ 하네스는 시작할 때 **작업 트리 소스로 다시 빌드한다**(음성 대조는 소스를 되돌린 채로). `user_message`를 직접 넣는 구동기는 webview의 전송 규칙(연결됨 · `session_ready` · 복원 중 아님)을 지킨다.
  실제 입력이 필요한 것(탭 끌기 `xdotool` · IME `run_ime.sh`)을 Playwright 합성 입력으로 바꾸지 않는다.
