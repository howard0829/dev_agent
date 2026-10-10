/*
 * 채팅 컨트롤러 계약 — webview가 닫혔다 열려도 아무것도 잃지 않는가.
 * 설계: docs/design/chat-surface-placement.html §06
 *
 * 여기서 고정하는 것은 **무엇을 언제 어느 webview에 보내는가**다. 그것을 받은 webview가
 * 어떻게 그리는지는 `chat-replay.test.js`가 맡는다.
 *
 * ⚠ 스텁으로 확인할 수 있는 것은 "우리가 무엇을 부르는가"까지다. 실제 VSCode가 그 메시지를
 *   언제 전달하는지는 확장 호스트에서만 확인된다(설계 §11 수동 검증표).
 *
 * 실행: npm test  (node --test · 확장 호스트 불필요)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');

const { mod, vscode } = loadTs('providers/chat-controller.ts');
const { ChatController } = mod;

// ⚠ `user_message` 처리가 워크스페이스 경로를 구한다. 폴더가 없으면 **홈에 폴백 디렉토리를
//   만들므로**, 테스트가 사용자 홈을 건드리지 않게 여기서 하나 있는 것으로 둔다.
vscode.workspace.workspaceFolders = [{ uri: { fsPath: '/test-workspace' } }];

function fakeWebview() {
    const w = {
        posted: [],
        listener: null,
        postMessage(m) { w.posted.push(JSON.parse(JSON.stringify(m))); return Promise.resolve(true); },
        onDidReceiveMessage(fn) { w.listener = fn; return { dispose() { w.listener = null; } }; },
        /** webview → 확장 */
        async fire(msg) { await w.listener(msg); },
        types() { return w.posted.map((m) => m.type); },
        last(type) { return w.posted.filter((m) => m.type === type).pop(); },
    };
    return w;
}

function setup(opts = {}) {
    const ws = {
        ok: opts.sendOk !== false,
        prompts: [], sent: [],
        sendPrompt(...args) { ws.prompts.push(args); },
        send(type, id, payload) { ws.sent.push({ type, id, payload }); return ws.ok; },
        manualReconnect() {},
    };
    const calls = { needSurface: 0, userMessage: 0, reset: 0 };
    const ctl = new ChatController(
        ws,
        () => { calls.userMessage += 1; },
        () => {},
        () => { calls.reset += 1; },
        () => {},
        () => { calls.needSurface += 1; },
    );
    return { ctl, ws, calls };
}

/** webview 하나를 붙이고 ready까지 보낸다. */
async function openTab(ctl) {
    const w = fakeWebview();
    w.sub = ctl.attach(w);
    await w.fire({ type: 'webview_ready' });
    return w;
}

const INIT = { type: 'session_init', payload: { apps: [], config: {} } };
const UP = { connected: true, hasEverConnected: true, reconnectAttempt: 0 };
const DOWN = { connected: false, hasEverConnected: true, reconnectAttempt: 1 };
const replay = (w) => w.last('transcript_replay').payload;
const kinds = (entries) => entries.map((e) => (e.kind === 'msg' ? e.type : e.kind));

// ── attach ≠ ready ──

test('ready 전의 webview에는 보내지 않는다 — 그 메시지는 리플레이로 간다', async () => {
    const { ctl } = setup();
    const w = fakeWebview();
    ctl.attach(w);                                   // 붙었지만 아직 스크립트가 뜨지 않았다
    ctl.postMessage({ type: 'error', payload: { code: 'connect_failed', message: '접속 실패' } });
    assert.deepStrictEqual(w.posted, [], '스크립트가 뜨기 전에 보내면 운명을 알 수 없다');

    await w.fire({ type: 'webview_ready' });
    assert.deepStrictEqual(kinds(replay(w).history), ['error'],
        '기동 직후의 오류가 사라지면 "오류는 대화에 남긴다"가 깨진다');
});

test('ready 절차는 스냅샷 → 리플레이 → 연결 상태 → 포커스 순이다', async () => {
    const { ctl } = setup();
    ctl.postMessage(INIT);
    ctl.notifyConnection(UP);
    ctl.switchApp('reviewer');

    const tab = await openTab(ctl);
    await tab.fire({ type: 'mode_changed', mode: 'chat' });
    tab.sub.dispose();

    ctl.focusInput();
    const w = await openTab(ctl);
    // 연결 상태가 리플레이 **뒤**다: 리플레이는 화면을 비우고 시작하므로, 연결 상태가 그리는
    // "서버에 연결할 수 없습니다" 안내가 앞에 있으면 함께 지워진다.
    assert.deepStrictEqual(w.types(), [
        'session_init', 'context_update', 'app_switched', 'mode_sync',
        'transcript_replay', 'connection_state', 'focus_input',
    ]);
    assert.strictEqual(w.last('app_switched').payload.app, 'reviewer');
    assert.strictEqual(w.last('mode_sync').payload.mode, 'chat');
});

test('예약된 포커스는 리플레이 뒤에 한 번만 간다', async () => {
    const { ctl } = setup();
    ctl.focusInput();
    const first = await openTab(ctl);
    assert.strictEqual(first.types().pop(), 'focus_input');
    assert.ok(first.types().indexOf('focus_input') > first.types().indexOf('transcript_replay'));

    const second = await openTab(ctl);
    assert.ok(!second.types().includes('focus_input'), '예약이 남아 다음 탭까지 따라가면 안 된다');
});

test('볼 webview가 있으면 포커스는 바로 간다', async () => {
    const { ctl } = setup();
    const w = await openTab(ctl);
    ctl.focusInput();
    assert.strictEqual(w.types().pop(), 'focus_input');
});

test('고른 적 없는 앱과 모드는 보내지 않는다 — 새 webview의 기본값을 덮지 않게', async () => {
    const { ctl } = setup();
    ctl.postMessage(INIT);
    const w = await openTab(ctl);
    assert.ok(!w.types().includes('app_switched'));
    assert.ok(!w.types().includes('mode_sync'));
});

// ── 탭을 닫았다 연다 ──

test('끝난 턴: 탭을 닫았다 열면 대화가 돌아온다', async () => {
    const { ctl, ws, calls } = setup();
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '질문', mode: 'agent' });
    assert.strictEqual(ws.prompts.length, 1, '전제 — 서버로 나갔다');
    assert.strictEqual(calls.userMessage, 1);
    ctl.postMessage({ type: 'agent_text', payload: { text: '답', block_id: 1, delta: false } });
    ctl.postMessage({ type: 'agent_complete', payload: { response: '답' } });
    tab.sub.dispose();

    const w = await openTab(ctl);
    const r = replay(w);
    assert.strictEqual(r.open, null);
    assert.deepStrictEqual(kinds(r.history), ['user', 'agent_text', 'agent_complete']);
    assert.strictEqual(r.history[0].text, '질문');
});

test('탭이 닫힌 동안 온 메시지도 잃지 않는다', async () => {
    // 회귀 고정: 예전 큐(pendingMessages)는 첫 webview_ready에서 한 번만 flush됐다. 그 뒤
    // webview가 없을 때 온 메시지는 쌓이기만 하고 전달되지 않았다.
    const { ctl } = setup();
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '오래 걸리는 작업', mode: 'agent' });
    tab.sub.dispose();                               // 턴 도중에 닫았다

    ctl.postMessage({ type: 'agent_text', payload: { text: '닫힌 동안의 ', block_id: 1, delta: true } });
    ctl.postMessage({ type: 'error', payload: { code: 'sdk_stream_broken', message: '스트림 파손' } });
    ctl.postMessage({ type: 'agent_complete', payload: {} });

    const w = await openTab(ctl);
    assert.deepStrictEqual(kinds(replay(w).history),
        ['user', 'agent_text', 'error', 'agent_complete']);
});

test('턴 도중에 열면 그때까지가 리플레이로, 그 뒤가 live로 간다 — 겹치지도 빠지지도 않는다', async () => {
    const { ctl } = setup();
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '질문', mode: 'agent' });
    ctl.postMessage({ type: 'agent_text', payload: { text: '앞', block_id: 1, delta: true } });
    tab.sub.dispose();
    ctl.postMessage({ type: 'agent_text', payload: { text: '중간', block_id: 1, delta: true } });

    const w = await openTab(ctl);
    ctl.postMessage({ type: 'agent_text', payload: { text: '뒤', block_id: 1, delta: true } });

    const r = replay(w);
    assert.strictEqual(r.open.entries.find((e) => e.type === 'agent_text').payload.text, '앞중간');
    const live = w.posted.slice(w.types().indexOf('transcript_replay') + 1);
    assert.deepStrictEqual(live.map((m) => [m.type, m.payload.text]), [['agent_text', '뒤']]);
});

test('닫은 탭에는 더 보내지 않는다', async () => {
    const { ctl } = setup();
    const tab = await openTab(ctl);
    tab.sub.dispose();
    const before = tab.posted.length;
    ctl.postMessage({ type: 'agent_text', payload: { text: 'x', block_id: 1, delta: false } });
    ctl.notifyConnection(UP);
    assert.strictEqual(tab.posted.length, before);
});

test('끊기면 열린 턴을 닫는다 — 다음에 열린 탭이 "실행 중"으로 되살리지 않게', async () => {
    const { ctl } = setup();
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '빌드', mode: 'agent' });
    ctl.postMessage({ type: 'tool_call_start', payload: { call_id: 'b1', tool_name: 'Bash' } });
    ctl.notifyConnection(DOWN);
    assert.strictEqual(tab.last('connection_state').payload.connected, false,
        '열려 있던 탭은 종전대로 연결 상태를 받아 스스로 마감한다');
    tab.sub.dispose();

    const w = await openTab(ctl);
    const r = replay(w);
    assert.strictEqual(r.open, null);
    assert.deepStrictEqual(kinds(r.history), ['user', 'tool_call_start', 'turn_interrupted']);
});

test('새로고침은 대화 사본도 비운다', async () => {
    const { ctl, calls } = setup();
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '질문', mode: 'agent' });
    ctl.postMessage({ type: 'agent_complete', payload: {} });
    await tab.fire({ type: 'reset_chat' });
    assert.strictEqual(calls.reset, 1);
    tab.sub.dispose();

    const w = await openTab(ctl);
    assert.deepStrictEqual(replay(w), { history: [], open: null, truncated: false });
});

// ── 응답 요청 ──

const REQUEST = { type: 'approval_request', payload: { request_id: 'r1', title: '승인' } };

test('응답 요청이 왔는데 볼 webview가 없으면 채팅을 열어 달라고 한다', async () => {
    const { ctl, calls } = setup();
    ctl.postMessage(REQUEST);
    assert.strictEqual(calls.needSurface, 1);

    const w = await openTab(ctl);
    const r = replay(w);
    assert.strictEqual(r.history[0].type, 'approval_request');
    assert.ok(typeof r.history[0].age === 'number',
        '요청이 온 지 얼마나 됐는지 없으면 열린 탭의 카운트다운이 처음부터 다시 돈다');
});

test('볼 webview가 있으면 열어 달라고 하지 않는다 — 요청은 받은 그대로 간다', async () => {
    const { ctl, calls } = setup();
    const w = await openTab(ctl);
    ctl.postMessage(REQUEST);
    assert.strictEqual(calls.needSurface, 0);
    assert.deepStrictEqual(w.last('approval_request').payload, REQUEST.payload,
        '기록을 위해 메시지를 고치면 열어 둔 탭의 동작이 바뀐다');
});

test('같은 webview가 ready를 또 보내면 다시 맞춰 준다 — live 대상은 하나로 남는다', async () => {
    // webview의 내용만 다시 로드된 경우(Reload Webviews)다. 같은 객체라 dispose는 오지 않는다.
    const { ctl } = setup();
    const w = await openTab(ctl);
    await w.fire({ type: 'user_message', prompt: '질문', mode: 'agent' });
    ctl.postMessage({ type: 'agent_text', payload: { text: '답', block_id: 1, delta: true } });

    const before = w.posted.length;
    await w.fire({ type: 'webview_ready' });
    const again = w.posted.slice(before).map((m) => m.type);
    assert.ok(again.includes('transcript_replay'));
    assert.strictEqual(w.posted.slice(before).find((m) => m.type === 'transcript_replay')
        .payload.open.entries.length, 2);

    const mark = w.posted.length;
    ctl.postMessage({ type: 'agent_text', payload: { text: '더', block_id: 1, delta: true } });
    assert.strictEqual(w.posted.length, mark + 1, 'live 메시지가 두 번 가면 안 된다');
});

test('요청이 아닌 메시지로는 채팅을 열지 않는다', async () => {
    const { ctl, calls } = setup();
    ctl.postMessage({ type: 'agent_text', payload: { text: 'x', block_id: 1, delta: false } });
    ctl.postMessage({ type: 'error', payload: { message: 'x' } });
    ctl.notifyConnection(DOWN);
    assert.strictEqual(calls.needSurface, 0, '탭을 닫은 사용자의 결정을 덮으면 안 된다');
});

test('응답이 서버에 닿았을 때만 답한 것으로 기록한다', async () => {
    const { ctl, ws } = setup({ sendOk: false });
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '질문', mode: 'agent' });
    ctl.postMessage(REQUEST);

    await tab.fire({ type: 'approval_response', payload: { id: 'r1', decision: 'approve' } });
    assert.strictEqual(tab.last('approval_ack').payload.ok, false);
    tab.sub.dispose();
    let r = replay(await openTab(ctl));
    assert.deepStrictEqual(r.open.pending, ['r1'], '전송에 실패했으면 다시 누를 수 있어야 한다');

    ws.ok = true;
    const again = await openTab(ctl);
    await again.fire({ type: 'approval_response', payload: { id: 'r1', decision: 'approve' } });
    again.sub.dispose();
    r = replay(await openTab(ctl));
    assert.deepStrictEqual(r.open.pending, []);
    assert.deepStrictEqual(kinds(r.open.entries), ['user', 'approval_request', 'request_outcome']);
});

// ── 세션 기록 동기화의 턴 번호 (docs/design/client-owned-transcript.html §06 · D15) ──

test('전송에 성공한 메시지에만 턴 번호를 확정하고 user_message에 싣는다', async () => {
    const { ctl, ws } = setup();
    const confirmed = [];
    ctl.setTurnCounter({ nextTurn: () => 7, confirmSent: (t) => confirmed.push(t) });
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '질문', mode: 'agent' });
    assert.strictEqual(ws.prompts[0].at(-1), 7, 'sendPrompt의 마지막 인자가 client_turn이다');
    assert.deepStrictEqual(confirmed, [7]);
});

test('전송이 실패하면 번호를 쓰지 않고, 열린 턴을 끊김으로 닫는다', async () => {
    const { ctl, ws } = setup();
    ws.sendPrompt = (...args) => { ws.prompts.push(args); return false; };
    const confirmed = [];
    ctl.setTurnCounter({ nextTurn: () => 1, confirmSent: (t) => confirmed.push(t) });
    ctl.notifyConnection(UP);
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '질문', mode: 'agent' });
    assert.deepStrictEqual(confirmed, [], '서버가 모르는 메시지에 번호를 쓰면 commit과 영구히 어긋난다');
    assert.strictEqual(tab.last('connection_state').payload.connected, false,
        'webview가 실행 중 화면을 스스로 마감하게 한다');
    const again = await openTab(ctl);
    const snap = replay(again);
    assert.strictEqual(snap.open, null, '다시 연 탭에서 그 턴이 영원히 실행 중으로 남으면 안 된다');
    assert.deepStrictEqual(kinds(snap.history).slice(-2), ['user', 'turn_interrupted']);
});
