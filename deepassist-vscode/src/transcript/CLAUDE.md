# 세션 기록 보존 (`deepassist-vscode/src/transcript/`) — `sdk-transcript-store.ts` · `sdk-transcript-sync.ts` · `screen-persister.ts`

> 서버가 복제해 보내는 SDK 세션 기록(`sdk_transcript_append` · `commit`)을 **확장 전역 저장소**(`globalStorageUri/transcripts/` — 워크스페이스에 두지 않는다)에 두고 재접속 · 재시작 때 되올린다.
> 이 디렉토리 밖의 배선(`session/chat-session.ts` · `ChatController` · webview · `transcript-buffer.ts`)은 부모 [`CLAUDE.md`](../../CLAUDE.md) "세션 기록은 클라가 보존한다" · "대화 탭".
> 설계 [`docs/design/client-owned-transcript.html`](../../../docs/design/client-owned-transcript.html)(Phase 1~4, 결정 번호 D · P · R) · ADR-0013 · ADR-0018 · 서버 짝
> [`deepassist/ws/CLAUDE.md`](../../../deepassist/ws/CLAUDE.md) · 경위 [`memory/trouble_shootings/vscode-client.md`](../../../memory/trouble_shootings/vscode-client.md).

## ⚠ 저장 (Phase 1)

- **줄은 불투명 문자열이다** — 받은 그대로 개행을 붙여 쓴다(재직렬화는 바이트를 바꿔 복원 때 서버가 거절한다).
- **"내 끝"은 파일 크기가 아니라 서버가 준 `next_offset`의 기록이다.** 조각 바이트 수가 오프셋 차이와 다르면 쓰지 않는다(`invalid`). 확인응답 전에 `meta.json`을 원자 교체로 먼저 쓴다.
- **저장소 작업은 큐 하나로 한다**(`SdkTranscriptSync.enqueue`). 대화 생성이 큐에 있는 동안 온 턴 확정 · commit · 닫기 · 삭제는 **id를 큐 안에서 읽는다**(밖에서 읽으면 첫 턴이 빠지거나 대화를 통째로 지운다).
- **턴 번호(`client_turn`)는 실제로 전송된 메시지에만 확정한다**(`WSClient.sendPrompt`의 반환값). `busy` 거절은 번호를 무효로 한다.
- 서버가 `restorable: false`를 알렸거나 메인 기록을 쓰지 못했으면(`client_io_error`) 복원에 올리지 않는다.

## ⚠ 보존 정책 · 정리 (ADR-0018)

- 노브 `gtas.transcript.*`: `enabled` · `retentionDays`(마지막 갱신부터) · `maxTotalMb`(넘으면 오래된 closed부터) · `onRefresh` · `maxConversations` · `autoContinue`.
  **30일 · 새로고침은 보관 · 한도 50은 다중 탭이 켜져 있고 사용자가 값을 정하지 않았을 때만의 기본값이다**(`extension.ts` `transcriptSetting` ↔ `package.json` default가 한 세트,
  `test/multi-tab-flag.test.js`).
- **지울 때는 `transcripts/` 바로 아래의 uuid 이름 디렉토리만 지운다.** `gtas.deleteTranscripts`는 모든 탭의 대화를 지우고 다른 세션은 곧바로 `renewLease`로 디스크 연결을 끊는다.
- **개수 한도**(`pruneByCount`): 기록 패널에 오르는 대화 중 보관 표시(meta `kept`)가 없는 것이 한도를 넘으면 오래된 **닫힌** 대화부터 지운다. ⚠ `active` 대화 · 잠금이 살아 있는 대화 ·
  정리하는 세션의 지금 대화는 **세되 지우지 않는다**(잠금만 보면 닫혀 있던 워크스페이스의 탭이 빈 대화로 열린다). 때: 대화의 첫 턴 종료(`SessionManager.turnEnded`) · 기동 · 6시간마다.
- **보관한 대화(`kept`)는 기간 · 총량 · 개수 정리와 `adopt`의 기간 판정이 건너뛰고 총량에도 세지 않는다.** 보관 표시는 갱신 시각을 바꾸지 않는다(`update(…, { touch: false })`).
- **지우기 전에 잠금을 쥐고 다시 센다**(두 창의 동시 정리). meta는 한 번만 읽고 다시 셀 때는 이름 목록만 본다.
- **`remove`는 디렉토리를 `.del-*`로 옮긴 뒤 지운다**(제자리 삭제 중 다른 창이 잠금 파일을 만들면 `ENOTEMPTY`). 남은 `.del-*`는 `prune`이 치운다. 쥐는 도중 대화가 사라지면 `acquireLease`는 false다.

## ⚠ 재접속 복원 (Phase 2) · 대화 전환 (Phase 4)

- `session_init.transcript.restore`를 본 연결에서만 메인 기록을 `sdk_transcript_restore_*`로 올린다. close 4409(퇴거, `EVICTED_CLOSE_CODE`) 뒤에는 복원하지 않는다.
- **복원 세대**(`restoreGen`): 뒤에 온 재접속 · 새로고침이 앞의 복원을 대신하고 대신된 복원은 결과를 버린다. 결과를 기다리던 중 끊기면 대화를 닫지 않는다.
- 복원에 실패해 닫힌 대화는 사유를 본다(`PERMANENT_RESTORE_FAILURES`). `evicted` 대화는 이어갈 수 없다.
- **전환은 재시작 후 이어가기와 같은 길이다**(`switchTo` → `replaceScreen` → 세션 리셋 + 재연결 → Phase 2). 서버 계약을 늘리지 않는다.
  - 전환 · 보관한 새로고침 뒤 다음 `session_init` 전에 온 조각 · commit은 **이전 대화의 것**이다(`draining`). 전환 · 리셋 전에 `waitForCommit`으로 마지막 commit을 기다리고 화면 사본을 `flush`한다
    (새로고침은 `onBeforeReset` → `archiveScreen`).
  - 지금 대화는 지우지 않고 닫아 남긴다. 턴 · 복원 중에는 열지 않고, 같은 워크스페이스의 대화만 이어간다.
  - 포인터는 `claimPointer`로만 바꾼다. 화면 사본은 대화마다 범위가 있다(`screen_from_turn`).

## ⚠ 중단된 턴의 자동 이어가기 (D14 · D17)

- `continue_offer{auto}`의 조건: **끊김**으로 중단(중지한 턴은 아니다 — `noteStopRequested`) · 10분 이내 · 연속 2회 미만 · `gtas.transcript.autoContinue`와 서버 노브 모두 켬. 입력창 · 첨부는 받는 쪽이 본다(부모).
- 횟수는 **실제로 나간 것만** 센다(`noteUserMessage(auto)`). 제안의 저장본은 언제나 `auto: false`다. 새 서버 세션마다 떠 있던 제안을 내린다.
- 재시작으로 끊긴 턴은 자동으로 이어가지 않는다(창을 닫은 것은 사용자다).

## ⚠ 재시작 후 이어가기 (Phase 3) — 포인터 · 창 간 잠금 · 화면 사본

- 활성 대화 id는 `workspaceState`의 **탭별 칸**(`gtas.chat.openTabs`의 항목마다 — 첫 항목은 옛 키 `gtas.transcript.activeConversation`에도 쓴다)에 두고 기동 때 세션마다 `adopt()`가 되찾는다.
  포인터는 살아 있는 다른 창의 대화를 덮지 않는다.
- **창 간 잠금(`lease.json`)을 쥔 창만 그 대화를 쓴다**(두 창이 되찾으면 서로 4409로 쫓아낸다). **쥐기는 배타적(`link`)이다** — "쓰고 다시 읽어 확인"으로 되돌리지 않는다. 갱신은 제자리 원자 교체.
  **빼앗기면** 대화를 놓고 재연결한다(`onLeaseLost`).
- 묵은 잠금: 10분 무갱신 · 주인 프로세스 없음 · 부팅 시각·시작 표식 불일치 · (시작 표식이 없는 잠금 — Windows · macOS) **생존 표지가 확정적으로 없음**.
- ⚠ **pid는 주인의 정체가 아니다**(2026-12-04). 크래시한 창의 pid를 다른 프로세스가 받으면 시작 표식이 없는 OS에서는 죽은 주인이 살아 보여, 재실행한 창이 대화를 되찾지 못하고 기록에서도
  "다른 창에서 쓰는 중"으로 최대 10분 막혔다. 확장 호스트마다 **생존 표지**(`lease-beacon.ts` — Windows named pipe · 그 밖은 `~/.deepassist/run`의 소켓)를 열고 잠금에
  `beacon` · `host`를 적는다. 판정은 **더하기만** 한다: 표지가 `dead`일 때만 묵은 잠금이고 — ⚠ 죽음의 확정 증거는 Windows는 pipe 없음(ENOENT), Unix는 **파일은 있는데 듣는 쪽 없음**(ECONNREFUSED)뿐이다(Unix의 ENOENT는 "누가 지웠다"일 수 있어 `unknown`, `isDeadCode`) — `unknown`(권한 · 바쁨 · 시간 초과) · 다른 호스트 · 형식 밖 · 구버전 잠금 · 시작 표식이 있는 잠금(Linux)은 종전 판정이다.
  ⚠ 표지는 **듣기 시작한 뒤에만** 잠금에 싣고(`endpoint()`), `activate`에서 `startup` **전에** 열고, `deactivate`에서 잠금을 다 푼 **뒤에** 닫는다(먼저 닫으면 다른 창이 살아 있는 잠금을 빼앗는다).
  소켓 파일이 지워지면 30초 안에 다시 연다(`heal`, 그동안은 `unknown`). 크래시한 창의 0바이트 소켓 파일은 남는다(지우지 않는다 — 지우면 그 이름을 적은 잠금이 ECONNREFUSED에서 ENOENT(모름)로 바뀌어 사고가 되살아나고, bind와 listen 사이의 남의 소켓을 지울 수 있다). 고정 `test/lease-beacon.test.js` ·
  실측 `tools/harness/vscode_multi_tab_e2e.py --only V18`(턴 도중 메인 프로세스 SIGKILL → 남은 잠금을 Windows · macOS 형태 + pid 재사용으로 두고 재실행 — 수정 전 13/16 · 수정 뒤 16/16).
  ⚠ **남의 표지는 `BeaconProber`(창마다 하나)로만 확인한다** — 판정마다 새로 접속하면 멈춘 주인의 대기열이 차 macOS가 `dead`를 낸다.
- **화면 사본 저장은 스로틀이다**(디바운스면 긴 스트리밍 동안 한 번도 쓰지 않는다). 끝난 턴은 판번호가 바뀔 때만, 열린 턴은 **열 때 곧바로**(보낸 직후의 강제 종료에 질문이 사라진다) 그 뒤 주기적으로 쓴다.
  쓸 곳이 없으면 직렬화하지 않되 **저장한 것으로 치지 않는다**(dirty 유지).
- 초기 형식(`screen.json`에 `open` 포함)의 읽기 호환(`history.open` 폴백)을 지우지 않는다. 화면 사본은 디스크에서 온 데이터라 항목을 검사한다.
- `deactivate`는 복원 대기를 먼저 끝내고(`stopWaiting`) 마저 쓰고 잠금을 푼다.
- ⚠ **구버전이 쓴 디스크 형식은 고정 자료로 지킨다**(`test/legacy-transcripts.test.js` — v1.0.34 · v1.3.2를 **그 커밋의 실제 코드로** 만든 `test/fixtures/legacy-transcripts/`).
  저장소 · 화면 버퍼 · 포인터 형식을 바꾸면 이 테스트가 옛 기록을 읽는지 본다. 고정 자료를 다시 만들지 말고(옛 형식을 잃는다) 새 형식이 생기면 생성기에 그 버전을 더한다.

고정: `test/sdk-transcript-store.test.js` · `sdk-transcript-sync.test.js` · `transcript-restart.test.js` · `screen-persister.test.js` · `chat-continue.test.js` · `legacy-transcripts.test.js`. 확장 호스트 실측은 여전히 필요하다.
