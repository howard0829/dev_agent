/*
 * 확장(ChatController) → 열린 webview로 가는 연결 상태 — session_init 뒤의 전송 가능·라벨.
 * (docs/design/client-owned-transcript.html D15 · P4-2)
 *
 * webview의 `restoring`·상태 라벨은 `connection_state`로만 바뀐다. 확장이 session_init에서 sessionReady·switching을
 * 바꾸고도 그것을 다시 보내지 않으면 열린 탭은 직전 값(연결 중·전환 중)에 머문다(2026-10-11 검증 — 목록의 "새 대화
 * 시작" 뒤 전송이 막혔다). 실물 컨트롤러와 실물 webview(jsdom)를 잇는다 — 어느 한쪽만 모형이면 이 틈이 안 보인다.
 *
 * 실행: npm test  (node --test · jsdom)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');
const { loadChat } = require('./helpers/chat-dom');
const { mod, vscode } = loadTs('providers/chat-controller.ts');
vscode.workspace.workspaceFolders = [{ uri: { fsPath: '/test-workspace' } }];

const UP = { connected: true, hasEverConnected: true, reconnectAttempt: 0 };
const DOWN = { connected: false, hasEverConnected: true, reconnectAttempt: 0 };
const INIT = { type: 'session_init', payload: { apps: [], config: {} } };

/** 컨트롤러가 webview에 보내는 메시지를 jsdom webview로 넘긴다(직렬화도 실제처럼). */
async function openTab() {
    const ws = { prompts: [], sendPrompt(...a) { ws.prompts.push(a); return true; }, send() { return true; },
        manualReconnect() {} };
    const ctl = new mod.ChatController(ws, () => {}, () => {}, () => {}, () => {}, () => {});
    const h = loadChat();
    let listener = null;
    const w = {
        postMessage(m) { const c = JSON.parse(JSON.stringify(m)); h.send(c.type, c.payload); return Promise.resolve(true); },
        onDidReceiveMessage(fn) { listener = fn; return { dispose() {} }; },
    };
    ctl.attach(w);
    await listener({ type: 'webview_ready' });
    return { ctl, h };
}
const status = (h) => h.$('#status-text').textContent;

test('열린 탭에서 연결 후 session_init을 받으면 "연결됨"이 된다', async () => {
    const { ctl, h } = await openTab();
    ctl.notifyConnection(UP);                 // 확장 순서: onConnectionChange → session_init
    assert.equal(status(h), '연결 중…');
    ctl.postMessage(INIT);
    assert.equal(status(h), '연결됨');
});

test('목록의 "새 대화 시작" 뒤(복원 없음) 열린 탭에서 보낼 수 있다', async () => {
    const { ctl, h } = await openTab();
    ctl.notifyConnection(UP); ctl.postMessage(INIT);
    // extension.showConversationList의 fresh 경로: setSwitching(true) → replaceScreen(null) → 세션 리셋 + 재연결
    ctl.setSwitching(true);
    ctl.replaceScreen(null, '');
    ctl.notifyConnection(DOWN);
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);                    // 복원할 대화가 없으니 setRestoring은 불리지 않는다
    h.$('#prompt-input').value = '새 대화 첫 메시지';
    h.$('#send-btn').click();
    assert.equal(h.posted.filter((m) => m.type === 'user_message').length, 1, '전송이 막혔다');
    assert.equal(status(h), '연결됨');
});

test('복원 중이면 session_init 뒤에도 "복원 중"이 보이고, 끝나면 "연결됨"', async () => {
    const { ctl, h } = await openTab();
    ctl.notifyConnection(UP);
    ctl.setRestoring(true);                   // 실제 확장 순서: setRestoring → session_init
    ctl.postMessage(INIT);
    assert.match(status(h), /복원 중/);
    ctl.setRestoring(false);
    assert.equal(status(h), '연결됨');
});
