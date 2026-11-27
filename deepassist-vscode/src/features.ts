/**
 * 코드로 끄고 켜는 UI 기능 — 설정 노브가 아니다(사용자에게 보이지 않는다).
 * ⚠ 값을 바꾸면 `package.json` version 상향(배포 조건). 꺼도 기능 코드·서버 계약·저장소는 그대로 두므로
 *   다시 켤 때는 이 값만 `true`로 바꾼다.
 * ⚠ vscode를 import하지 않는다(순수 모듈 — node에서 그대로 테스트한다).
 */

/**
 * 저장된 대화 목록(Phase 4, docs/design/client-owned-transcript.html §27)의 **UI 진입점** — 채팅 헤더 🗂 버튼 ·
 * 명령 `gtas.showConversations`(팔레트 노출 = context key `gtas.conversationListEnabled`).
 * 2026-10-11 사용자 요청으로 끈다(추후 재사용 예정). 꺼진 동안에도 대화 보존·재접속 복원·재시작 후 이어가기는 그대로 돈다.
 */
export const CONVERSATION_LIST_ENABLED = false;

/**
 * 다중 대화 탭(docs/design/multi-session-tabs.html M16) — 탭마다 대화 하나 · WS 연결 하나.
 * 끄면 상한 1 · 헤더의 ＋ 새 탭 / 기록 버튼 숨김 · 탭 닫기는 종전(세션 유지)이다. 롤백은 이 값 하나다.
 * 켰다가 끈 버전은 열린 탭 목록(`gtas.chat.openTabs`)의 첫 항목만 되살리고 나머지 대화는 기록에 남긴다(지우지 않는다).
 * ⚠ 끄는 빌드에서는 `package.json`의 `gtas.transcript.retentionDays` · `onRefresh` default도 종전 값(3 · delete)으로 되돌린다 — 실효값은
 *   `extension.ts` `TRANSCRIPT_DEFAULTS`가 플래그로 정하지만 설정 화면은 package.json의 default를 보인다(`test/multi-tab-flag.test.js`).
 */
export const MULTI_TAB_ENABLED = true;

/** 동시에 살아 있는 대화(세션) 수의 상한 — 열린 탭이 아니라 세션으로 센다(M3). 실행 중 턴마다 서버에 CLI가 하나 뜬다. */
export const MAX_CHAT_SESSIONS = 10;

/** 지금 빌드의 상한 — 플래그가 꺼져 있으면 1이다. */
export function chatSessionCap(enabled: boolean = MULTI_TAB_ENABLED): number {
    return enabled ? MAX_CHAT_SESSIONS : 1;
}
