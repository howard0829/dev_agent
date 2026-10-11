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
