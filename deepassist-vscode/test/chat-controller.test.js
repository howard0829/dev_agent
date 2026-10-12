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
    assert.strictEqual(ws.prompts[0][8], 7, 'sendPrompt의 아홉째 인자가 client_turn이다');
    assert.strictEqual(ws.prompts[0][9], false, '사용자가 보낸 메시지는 auto가 아니다');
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
    assert.ok(tab.posted.some((m) => m.type === 'connection_state' && m.payload.connected === false),
        'webview가 실행 중 화면을 스스로 마감하게 한다');
    const again = await openTab(ctl);
    const snap = replay(again);
    assert.strictEqual(snap.open, null, '다시 연 탭에서 그 턴이 영원히 실행 중으로 남으면 안 된다');
    assert.deepStrictEqual(kinds(snap.history).slice(-2), ['user', 'turn_interrupted']);
});

// ── 세션 기록 Phase 2 — 복원 중 표시 · 이어가기 (설계 docs/design/client-owned-transcript.html D14·D15·D17) ──

const OFFER = { active: true, auto: true, prompt: '연결이 끊겨 중단된 작업을 이어서 진행해 줘.', mode: 'chat', reason: '' };

test('보내지 못한 메시지에는 실행 중 표시를 켜지 않는다 — agent_complete가 오지 않아 영영 남는다', async () => {
    const { ctl, ws, calls } = setup();
    ws.sendPrompt = (...args) => { ws.prompts.push(args); return false; };
    ctl.notifyConnection(UP);
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '질문', mode: 'agent' });
    assert.strictEqual(calls.userMessage, 0);
    ws.sendPrompt = (...args) => { ws.prompts.push(args); return true; };
    await tab.fire({ type: 'user_message', prompt: '다시', mode: 'agent' });
    assert.strictEqual(calls.userMessage, 1, '보낸 메시지는 종전대로 실행 중이다');
});

test('복원 중 표시는 connection_state에 실리고, 다시 연 탭에도 간다 — 끊기면 내려간다', async () => {
    const { ctl } = setup();
    ctl.notifyConnection(UP);
    const tab = await openTab(ctl);
    ctl.setRestoring(true);
    assert.strictEqual(tab.last('connection_state').payload.restoring, true);
    const again = await openTab(ctl);
    assert.strictEqual(again.last('connection_state').payload.restoring, true, '다시 연 탭도 전송을 막아야 한다');
    ctl.notifyConnection(DOWN);
    assert.strictEqual(tab.last('connection_state').payload.restoring, false, '끊김이 먼저 보여야 한다');
    ctl.notifyConnection(UP);
    ctl.setRestoring(false);
    assert.strictEqual(tab.last('connection_state').payload.restoring, false);
});

test('자동 이어가기 — 열린 탭이 있으면 webview가 판단하도록 auto 제안을 보낸다(확장은 보내지 않는다)', async () => {
    const { ctl, ws } = setup();
    ctl.notifyConnection(UP);
    const tab = await openTab(ctl);
    ctl.setContinueOffer(OFFER);
    assert.strictEqual(ws.prompts.length, 0, '입력창은 webview만 안다 — 확장이 보내면 타이핑과 경합한다');
    assert.strictEqual(tab.last('continue_offer').payload.auto, true);
    const again = await openTab(ctl);
    assert.strictEqual(again.last('continue_offer').payload.auto, false,
        '다시 연 탭은 제안을 스냅샷으로 받는다 — 자동 전송이 되풀이되면 안 된다');
});

test('webview가 보낸 자동 이어가기는 auto로 나가고 횟수를 0으로 되돌리지 않는다 — 다시 연 탭에 표시가 남는다', async () => {
    const { ctl, ws, calls } = setup();
    const noted = [];
    ctl.setTurnCounter({ nextTurn: () => 3, confirmSent() {}, noteUserMessage: (a, m) => noted.push([a, m]) });
    ctl.notifyConnection(UP);
    const tab = await openTab(ctl);
    ctl.setContinueOffer(OFFER);
    await tab.fire({ type: 'user_message', prompt: OFFER.prompt, mode: 'chat', auto: true });
    assert.strictEqual(ws.prompts[0][9], true, 'user_message.auto');
    assert.strictEqual(ws.prompts[0][4], 'chat');
    assert.deepStrictEqual(noted, [[true, 'chat']]);
    assert.strictEqual(calls.userMessage, 1);
    assert.strictEqual(tab.last('continue_offer').payload.active, false, '보냈으면 제안을 내린다');
    const user = replay(await openTab(ctl)).open.entries.find((e) => e.kind === 'user');
    assert.strictEqual(user.auto, true);
    // 같은 제안에 대한 두 번째 auto(다른 webview · 늦은 응답)는 일반 메시지다 — 두 번 세지 않는다.
    await tab.fire({ type: 'user_message', prompt: OFFER.prompt, mode: 'chat', auto: true });
    assert.strictEqual(ws.prompts[1][9], false);
});

test('webview가 자동 이어가기를 하지 않으면(입력창에 글) 그 이유가 다시 연 탭의 제안에 남는다', async () => {
    const { ctl, ws } = setup();
    ctl.notifyConnection(UP);
    const tab = await openTab(ctl);
    ctl.setContinueOffer(OFFER);
    await tab.fire({ type: 'continue_declined', reason: '입력창에 작성 중인 글이 있습니다' });
    const again = await openTab(ctl);
    assert.match(again.last('continue_offer').payload.reason, /입력창/);
    await tab.fire({ type: 'user_message', prompt: OFFER.prompt, mode: 'chat', auto: true });
    assert.strictEqual(ws.prompts[0][9], false, '거절한 뒤의 auto는 받지 않는다');
});

test('자동 이어가기 — 첨부가 남아 있으면 보내지 않고 이유와 함께 제안만', async () => {
    const { ctl, ws } = setup();
    ctl.notifyConnection(UP);
    const tab = await openTab(ctl);
    ctl.attachSnippet({ file: 'a.ts', start_line: 1, end_line: 2, text: 'x' });
    ctl.setContinueOffer(OFFER);
    const offer = tab.last('continue_offer').payload;
    assert.strictEqual(offer.auto, false);
    assert.match(offer.reason, /첨부/);
    assert.strictEqual(ws.prompts.length, 0);
});

test('탭이 닫혀 있으면 확장이 보낸다 — 못 보내면 버퍼에 흔적을 남기지 않고 제안으로 내린다', async () => {
    const { ctl, ws } = setup();
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);
    ctl.setContinueOffer(OFFER);
    assert.strictEqual(ws.prompts.length, 1);
    assert.strictEqual(ws.prompts[0][9], true);

    const b = setup();
    b.ws.sendPrompt = (...args) => { b.ws.prompts.push(args); return false; };   // 끊김과 경합
    b.ctl.notifyConnection(UP);
    b.ctl.postMessage(INIT);
    b.ctl.setContinueOffer(OFFER);
    const tab = await openTab(b.ctl);
    const snap = replay(tab);
    assert.strictEqual(snap.open, null);
    assert.deepStrictEqual(snap.history, [], '보낸 적 없는 "자동 이어가기" 말풍선·중단 표시가 남으면 안 된다');
    assert.strictEqual(tab.last('continue_offer').payload.auto, false);
});

test('중지를 누르면 동기화에 알린다 — 그 뒤의 끊김은 자동 이어가기 대상이 아니다', async () => {
    const { ctl } = setup();
    let stops = 0;
    ctl.setTurnCounter({ nextTurn: () => 1, confirmSent() {}, noteStopRequested: () => { stops += 1; } });
    const tab = await openTab(ctl);
    await tab.fire({ type: 'stop_request' });
    assert.strictEqual(stops, 1);
});

test('session_init 전에는 세션이 준비되지 않았다고 알린다 — 소켓이 열린 틈에 보낸 메시지가 복원을 앞지른다', async () => {
    const { ctl } = setup();
    const tab = await openTab(ctl);
    ctl.notifyConnection(UP);
    assert.strictEqual(tab.last('connection_state').payload.session_ready, false);
    ctl.postMessage(INIT);
    const again = await openTab(ctl);
    assert.strictEqual(again.last('connection_state').payload.session_ready, true, '다시 연 탭은 준비됨을 받는다');
    ctl.notifyConnection(DOWN);
    ctl.notifyConnection(UP);
    assert.strictEqual(tab.last('connection_state').payload.session_ready, false, '재연결은 새 세션이다');
    assert.strictEqual(ctl.setContinueOffer(OFFER), undefined);
});

test('전송 자체가 실패했는데 실제로는 연결돼 있으면 곧바로 실제 상태로 되돌린다', async () => {
    const { ctl, ws } = setup();
    ws.sendPrompt = (...args) => { ws.prompts.push(args); return false; };
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '질문', mode: 'agent' });
    assert.strictEqual(tab.last('connection_state').payload.connected, true,
        '다음 상태 변화까지 webview가 "끊김"으로 남았다');
});


test('대화 전환 중에는 전송을 막고, 새 session_init이 풀어 준다', async () => {
    const { ctl } = setup();
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);
    const tab = await openTab(ctl);
    ctl.setSwitching(true);
    assert.strictEqual(tab.last('connection_state').payload.restoring, true,
        '그 사이 메시지가 이전 대화의 턴으로 나갔다가 재연결에 죽는다');
    ctl.notifyConnection(DOWN);
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);
    const again = await openTab(ctl);
    assert.strictEqual(again.last('connection_state').payload.restoring, false);
});

// ── 스킬 (docs/design/skills-ui.html §10 · D9 · D13) ──
// 음성 대조(2026-10-11): 구현 전 컨트롤러에서 첫째·셋째·넷째가 실패한다(11번째 인자·사본 필드·계수기 인자가 없다).
// 둘째(auto면 버림)는 구현 전에도 통과한다 — 그때는 스킬을 아예 싣지 않았다. 그래서 판별력은 변이로 봤다:
// `msg.auto !== true` 조건을 지운 버전에서 둘째가 실패한다.

test('스킬 없는 전송은 sendPrompt 인자가 종전 그대로 10개다 — 스킬은 있을 때만 11번째로 붙는다', async () => {
    const { ctl, ws } = setup();
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '질문', mode: 'agent' });
    assert.strictEqual(ws.prompts[0].length, 10, '스킬 없는 호출의 인자 목록이 바뀌었다');
    await tab.fire({ type: 'user_message', prompt: '이 파일', mode: 'agent', skill: 'deepassist:review' });
    assert.strictEqual(ws.prompts[1].length, 11);
    assert.strictEqual(ws.prompts[1][10], 'deepassist:review');
    assert.strictEqual(ws.prompts[1][0], '이 파일', '본문은 그대로 — 슬래시는 서버가 붙인다');
});

test('스킬은 사용자 메시지에만 — 원본 auto면 버린다(늦게 와 일반 메시지로 강등된 auto 포함)', async () => {
    const { ctl, ws } = setup();
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '이어서', mode: 'agent', auto: true, skill: 'deepassist:review' });
    assert.strictEqual(ws.prompts[0].length, 10, '자동 이어가기가 스킬을 다시 돌리면 위임 도구 부수효과가 반복된다');
    await tab.fire({ type: 'user_message', prompt: '', mode: 'agent', skill: 42 });
    assert.strictEqual(ws.prompts[1].length, 10, '문자열이 아닌 값은 싣지 않는다');
});

test('스킬은 사본에 남는다 — 다시 연 탭이 말풍선 배지를 되살린다 · 스킬 없는 항목에는 필드가 없다', async () => {
    const { ctl } = setup();
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '', mode: 'agent', skill: 'deepassist:review' });
    ctl.postMessage({ type: 'agent_complete', payload: { response: '' } });
    await tab.fire({ type: 'user_message', prompt: '일반', mode: 'agent' });
    const users = [...replay(await openTab(ctl)).history, ...(replay(await openTab(ctl)).open?.entries || [])]
        .filter((e) => e.kind === 'user');
    assert.strictEqual(users[0].skill, 'deepassist:review');
    assert.strictEqual(users[0].text, '');
    assert.ok(!('skill' in users[1]), '스킬 없는 항목은 종전 모양 그대로');
});

test('턴 계수기에 스킬을 넘긴다 — 대화 제목이 /이름으로 남는다', async () => {
    const { ctl } = setup();
    const noted = [];
    ctl.setTurnCounter({ nextTurn: () => 1, confirmSent() {}, noteUserMessage: (...a) => noted.push(a) });
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '본문', mode: 'agent', skill: 'deepassist:review' });
    assert.deepStrictEqual(noted[0], [false, 'agent', '본문', 'deepassist:review']);
});

// ── 내 스킬 동기화 결과(skills-ui.html S18 · V18) ──
// 음성 대조(2026-10-11): session_init에서 저장된 결과를 비우지 않는 변이 → 둘째 테스트에서 이전 연결의 결과가 새 탭으로 간다.

test('내 스킬 결과 — 다시 연 탭에 session_init 뒤로 보낸다', async () => {
    const { ctl } = setup();
    ctl.postMessage(INIT);
    const RES = { type: 'skills_sync_result', payload: { seq: 1, ok: true, skills: [{ id: 'mine:pr' }], errors: [] } };
    ctl.postMessage(RES);
    const w = await openTab(ctl);
    const t = w.types();
    assert.ok(t.indexOf('session_init') < t.indexOf('skills_sync_result'), t.join(','));
    assert.deepStrictEqual(w.last('skills_sync_result').payload, RES.payload);
    assert.ok(!kinds(replay(w).history).includes('skills_sync_result'), '타임라인에 남기지 않는다(스냅샷 종류)');
});

test('내 스킬 결과 — 새 session_init 뒤에는 이전 연결의 결과를 보내지 않는다(V18)', async () => {
    const { ctl } = setup();
    ctl.postMessage(INIT);
    ctl.postMessage({ type: 'skills_sync_result', payload: { seq: 1, ok: true, skills: [{ id: 'mine:pr' }], errors: [] } });
    ctl.postMessage(INIT);                                   // 탭이 닫힌 채 재접속했다
    const w = await openTab(ctl);
    assert.ok(!w.types().includes('skills_sync_result'));
});

test('skill_action — 동작 이름을 확장에 넘긴다', async () => {
    const { ctl } = setup();
    const got = [];
    ctl.setSkillAction((a) => got.push(a));
    const w = await openTab(ctl);
    await w.fire({ type: 'skill_action', action: 'new' });
    await w.fire({ type: 'skill_action', action: 5 });
    assert.deepStrictEqual(got, ['new']);
});

// ── 실행 중 추가 지시 (설계 docs/design/mid-turn-steering.html §08) ──

test('user_steer — 열린 턴이면 사본에 steer 항목으로 남기고 user_steer로 보낸다. 새 턴의 부수효과는 없다', async () => {
    const { ctl, ws, calls } = setup();
    const counter = { calls: 0, nextTurn: () => { counter.calls += 1; return 1; }, confirmSent: () => {} };
    ctl.setTurnCounter(counter);
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '리뷰해 줘', mode: 'chat' });
    ctl.attachSnippet({ file: '/a.ts', start_line: 1, end_line: 2, text: 'x' });     // 첨부는 다음 턴용으로 남아야 한다
    const before = { user: calls.userMessage, turns: counter.calls };

    await tab.fire({ type: 'user_steer', id: 'abcdef12', prompt: '보안만 봐 줘' });

    assert.deepStrictEqual(ws.sent.filter((m) => m.type === 'user_steer'),
        [{ type: 'user_steer', id: 'abcdef12', payload: { prompt: '보안만 봐 줘' } }]);
    assert.strictEqual(ws.prompts.length, 1, '새 user_message를 보내면 안 된다');
    assert.strictEqual(calls.userMessage, before.user, '상태바 "실행 중"을 다시 켜지 않는다');
    assert.strictEqual(counter.calls, before.turns, '턴 번호를 쓰지 않는다 — client_turn 계약');
    assert.strictEqual(tab.last('context_update').payload.attached_snippets.length, 1, '첨부를 비우면 안 된다(D8)');

    const again = await openTab(ctl);
    const open = replay(again).open;
    assert.ok(open, '턴은 여전히 열려 있다');
    const entry = open.entries.find((e) => e.kind === 'user' && e.steer);
    assert.deepStrictEqual({ text: entry.text, mode: entry.mode, steer: entry.steer },
        { text: '보안만 봐 줘', mode: 'chat', steer: 'abcdef12' }, '그 턴의 모드를 복제한다');
});

test('user_steer — 열린 턴이 없으면 서버에 묻지 않고 not_running으로 돌려주며, 턴을 열지 않는다', async () => {
    const { ctl, ws } = setup();
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_steer', id: 'abcdef12', prompt: '보안만' });
    assert.strictEqual(ws.sent.filter((m) => m.type === 'user_steer').length, 0);
    assert.deepStrictEqual(tab.last('steer_status').payload, { id: 'abcdef12', state: 'rejected', reason: 'not_running' });
    const again = await openTab(ctl);
    // 음성 대조: recordUser를 썼다면 여기서 open이 생겨 다시 연 탭이 영원히 실행 중이 된다.
    assert.strictEqual(replay(again).open, null, '추가 지시만 든 턴이 생기면 안 된다');
});

test('user_steer — 전송에 실패하면 rejected/disconnected를 같은 steer_status 경로로 기록하고 알린다', async () => {
    const { ctl, ws } = setup({ sendOk: false });
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '리뷰해 줘', mode: 'agent' });
    await tab.fire({ type: 'user_steer', id: 'abcdef12', prompt: '보안만' });
    assert.strictEqual(ws.sent.filter((m) => m.type === 'user_steer').length, 1, '보내려고는 해야 한다');
    assert.deepStrictEqual(tab.last('steer_status').payload, { id: 'abcdef12', state: 'rejected', reason: 'disconnected' });
    const again = await openTab(ctl);
    assert.ok(kinds(replay(again).open.entries).includes('steer_status'), '다시 연 탭도 그 상태를 봐야 한다');
});

test('턴이 끝나면 turn_ending으로 거절된 추가 지시를 열린 탭에 steer_resend로 넘긴다 — 그 턴의 모드로, 확장은 보내지 않는다', async () => {
    const { ctl, ws } = setup();
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '리뷰해 줘', mode: 'chat' });
    await tab.fire({ type: 'mode_changed', mode: 'agent' });                     // 턴 도중 모드를 바꿨다 — 쓰면 안 된다
    await tab.fire({ type: 'user_steer', id: 'aaaaaaaa', prompt: '첫째' });
    await tab.fire({ type: 'user_steer', id: 'bbbbbbbb', prompt: '둘째' });
    await tab.fire({ type: 'user_steer', id: 'cccccccc', prompt: '셋째' });
    ctl.postMessage({ type: 'steer_status', payload: { id: 'aaaaaaaa', state: 'rejected', reason: 'turn_ending' } });
    ctl.postMessage({ type: 'steer_status', payload: { id: 'bbbbbbbb', state: 'completed' } });
    ctl.postMessage({ type: 'steer_status', payload: { id: 'cccccccc', state: 'rejected', reason: 'turn_ending' } });
    ctl.postMessage({ type: 'agent_complete', payload: { response: '끝', steers: [{ id: 'bbbbbbbb', state: 'completed' }] } });

    const types = tab.types();
    assert.ok(types.indexOf('steer_resend') > types.indexOf('agent_complete'), 'agent_complete 뒤에 와야 한다');
    assert.deepStrictEqual(tab.last('steer_resend').payload, { ids: ['aaaaaaaa', 'cccccccc'], prompt: '첫째\n\n셋째', mode: 'chat' });
    assert.strictEqual(ws.prompts.length, 1, '탭이 있으면 확장이 직접 보내지 않는다');
});

test('탭이 없으면 확장이 보류분을 직접 보낸다 — 다시 연 탭은 사본의 사용자 항목으로 새 턴을 본다', async () => {
    const { ctl, ws, calls } = setup();
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '리뷰해 줘', mode: 'chat' });
    await tab.fire({ type: 'user_steer', id: 'aaaaaaaa', prompt: '보안만' });
    tab.sub.dispose();
    ctl.postMessage({ type: 'steer_status', payload: { id: 'aaaaaaaa', state: 'rejected', reason: 'turn_ending' } });
    ctl.postMessage({ type: 'agent_complete', payload: { response: '끝' } });

    assert.strictEqual(ws.prompts.length, 2);
    assert.strictEqual(ws.prompts[1][0], '보안만');
    assert.strictEqual(ws.prompts[1][4], 'chat', '그 턴의 모드로 보낸다');
    assert.strictEqual(calls.userMessage, 2, '실제로 나간 새 턴이니 실행 중 표시를 켠다');
    const again = await openTab(ctl);
    const snap = replay(again);
    assert.ok(snap.open, '새 턴이 열려 있어야 한다');
    assert.deepStrictEqual(snap.open.entries.filter((e) => e.kind === 'user').map((e) => e.text), ['보안만']);
    const settled = [...snap.history, ...snap.open.entries].filter((e) => e.type === 'steer_settled').map((e) => e.payload);
    assert.deepStrictEqual(settled, [{ ids: ['aaaaaaaa'], sent: true, how: 'deferred' }], '처리 결과가 사본에 남아야 다시 연 탭이 같다');
});

test('중지한 턴(stopped)의 보류분은 보내지 않고 "보내지 않음"으로 기록한다 — 사용자가 멈춘 작업을 그 지시로 다시 시작하면 안 된다', async () => {
    const { ctl, ws } = setup();
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '리뷰해 줘', mode: 'agent' });
    await tab.fire({ type: 'user_steer', id: 'aaaaaaaa', prompt: '보안만' });
    ctl.postMessage({ type: 'steer_status', payload: { id: 'aaaaaaaa', state: 'rejected', reason: 'turn_ending' } });
    ctl.postMessage({ type: 'agent_complete', payload: { response: '', stopped: true } });
    assert.ok(!tab.types().includes('steer_resend'));
    assert.strictEqual(ws.prompts.length, 1);
    assert.deepStrictEqual(tab.last('steer_settled').payload, { ids: ['aaaaaaaa'], sent: false, how: 'stopped' });
});

test('보류분 처리 결과 — webview가 보낸 user_message.settles를 실제 전송 결과와 함께 기록하고, settles는 서버로 나가지 않는다', async () => {
    const { ctl, ws } = setup();
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '리뷰해 줘', mode: 'agent' });
    await tab.fire({ type: 'user_steer', id: 'aaaaaaaa', prompt: '보안만' });
    ctl.postMessage({ type: 'steer_status', payload: { id: 'aaaaaaaa', state: 'rejected', reason: 'turn_ending' } });
    ctl.postMessage({ type: 'agent_complete', payload: { response: '끝' } });
    assert.ok(tab.types().includes('steer_resend'));
    // 돌아오기 전에 또 처리 시점이 와도(늦은 거절 등) 두 번 넘기지 않는다
    ctl.postMessage({ type: 'steer_status', payload: { id: 'aaaaaaaa', state: 'rejected', reason: 'turn_ending' } });
    assert.strictEqual(tab.types().filter((t) => t === 'steer_resend').length, 1, '결과를 기다리는 동안 다시 넘겼다');
    await tab.fire({ type: 'user_message', prompt: '보안만', mode: 'agent', settles: { ids: ['aaaaaaaa'], how: 'deferred' } });
    assert.strictEqual(ws.prompts.length, 2);
    assert.ok(!ws.prompts[1].some((a) => a && typeof a === 'object' && 'settles' in a), 'settles가 서버 인자에 섞였다');
    assert.deepStrictEqual(tab.last('steer_settled').payload, { ids: ['aaaaaaaa'], sent: true, how: 'deferred' });
});

test('webview가 보류분을 보낼 수 없었으면(steer_resend_failed) "보내지 못함"으로 기록한다', async () => {
    const { ctl } = setup();
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '리뷰해 줘', mode: 'agent' });
    await tab.fire({ type: 'user_steer', id: 'aaaaaaaa', prompt: '보안만' });
    ctl.postMessage({ type: 'steer_status', payload: { id: 'aaaaaaaa', state: 'rejected', reason: 'turn_ending' } });
    ctl.postMessage({ type: 'agent_complete', payload: { response: '끝' } });
    await tab.fire({ type: 'steer_resend_failed', ids: ['aaaaaaaa'], how: 'deferred' });
    assert.deepStrictEqual(tab.last('steer_settled').payload, { ids: ['aaaaaaaa'], sent: false, how: 'deferred' });
    const again = await openTab(ctl);
    assert.ok(kinds(replay(again).history).includes('steer_settled'));
});

test('"다시 보내기"(user_steer.settles) — 원래 칩의 결과를 전송 결과와 함께 기록한다', async () => {
    const { ctl } = setup();
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '리뷰해 줘', mode: 'agent' });
    await tab.fire({ type: 'user_steer', id: 'bbbbbbbb', prompt: '보안만', settles: { ids: ['aaaaaaaa'], how: 'manual' } });
    assert.deepStrictEqual(tab.last('steer_settled').payload, { ids: ['aaaaaaaa'], sent: true, how: 'manual' });
});

test('steer_resend는 기록하지 않는다 — 재생되면 다시 보낸다', async () => {
    const { ctl } = setup();
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);
    const tab = await openTab(ctl);
    await tab.fire({ type: 'user_message', prompt: '리뷰해 줘', mode: 'agent' });
    await tab.fire({ type: 'user_steer', id: 'aaaaaaaa', prompt: '보안만' });
    ctl.postMessage({ type: 'steer_status', payload: { id: 'aaaaaaaa', state: 'rejected', reason: 'turn_ending' } });
    ctl.postMessage({ type: 'agent_complete', payload: { response: '끝' } });
    assert.ok(tab.types().includes('steer_resend'), '전제');
    const again = await openTab(ctl);
    assert.ok(!kinds(replay(again).history).includes('steer_resend'));
});
