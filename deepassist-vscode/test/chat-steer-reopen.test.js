/*
 * 실행 중 추가 지시 — 탭을 닫았다 열어도 칩이 같은가. 실물 ChatController ↔ 실물 webview(jsdom)를 **양방향**으로 잇는다.
 * 설계: docs/design/mid-turn-steering.html §08 · §15 개정 4
 *
 * 왜 따로 두는가: `chat-replay.test.js`의 분할 동치는 버퍼에 손으로 넣은 메시지 열을 재생한다. 칩이 종결된 **뒤**의 일
 * ("다시 보내기"를 눌렀다 · 닫힌 창에 온 것을 다음 메시지로 보냈다 · 중지돼 보내지 않았다)은 webview가 확장에 보내고 확장이
 * 기록하는 왕복이라, 한쪽만 실물이면 보이지 않는다. 실제로 그 결과가 webview DOM에만 남아, 탭을 다시 열면 이미 보낸 지시에
 * "다시 보내기" 버튼이 되살아났다(2026-10-12 실 동작 검증 — 같은 지시를 두 번 보낼 수 있었다).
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
const INIT = { type: 'session_init', payload: { apps: [], config: { steer: true, steer_limits: { max_chars: 8000, max_per_turn: 10 } } } };

const opened = [];
test.afterEach(() => { while (opened.length) opened.pop().window.close(); });

function rig() {
    const ws = {
        prompts: [], sent: [], ok: true,
        sendPrompt(...a) { ws.prompts.push(a); return ws.ok; },
        send(type, id, payload) { ws.sent.push({ type, id, payload }); return ws.ok; },
        manualReconnect() {},
    };
    const ctl = new mod.ChatController(ws, () => {}, () => {}, () => {}, () => {}, () => {});
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);
    return { ws, ctl };
}

/** 탭을 연다 — 확장 → webview(직렬화)와 webview → 확장을 모두 잇는다. ready 절차(스냅샷 → 리플레이 → 연결 상태)까지. */
async function openTab(ctl) {
    const h = loadChat();
    opened.push(h);
    let listener = null;
    const w = {
        postMessage(m) { const c = JSON.parse(JSON.stringify(m)); h.send(c.type, c.payload); return Promise.resolve(true); },
        onDidReceiveMessage(fn) { listener = fn; return { dispose() { listener = null; } }; },
    };
    const arr = h.posted;
    const pending = [];
    arr.push = function (m) {
        Array.prototype.push.call(arr, m);
        if (listener) pending.push(listener(JSON.parse(JSON.stringify(m))));
        return arr.length;
    };
    h.sub = ctl.attach(w);
    for (const m of arr.slice()) pending.push(listener(m));          // 로드 중에 보낸 webview_ready
    await Promise.all(pending);
    h.flush = async () => { await Promise.all(pending.splice(0)); };
    return h;
}

async function reopen(ctl, h) {
    h.sub.dispose();
    h.window.close();
    return openTab(ctl);
}

function look(h) {
    return {
        chat: h.$('#chat-messages').innerHTML,
        inputLocked: h.$('#prompt-input').disabled,
        sendLabel: h.$('#send-btn').textContent,
        stopActive: h.$('#stop-btn').classList.contains('active'),
    };
}
const chip = (h, id) => {
    const e = h.$(`.steer-seg[data-steer-id="${id}"]`);
    return e && { state: e.dataset.state, label: e.querySelector('.steer-state').textContent, resend: !!e.querySelector('.steer-resend') };
};

async function say(h, text) {
    h.$('#prompt-input').value = text;
    h.$('#send-btn').click();
    await h.flush();
}

/** 턴을 열고(서버 응답 한 조각) 추가 지시를 보낸 뒤 그 id. */
async function turnWithSteer(ctl, ws, h, steer = '보안만 봐 줘') {
    await say(h, '리뷰해 줘');
    ctl.postMessage({ type: 'agent_text', payload: { text: '시작합니다', block_id: 1, delta: false, channel: 'answer', is_final: false } });
    await say(h, steer);
    const st = ws.sent.filter((m) => m.type === 'user_steer');
    return st[st.length - 1].id;
}

test('중지로 유실된 지시를 "다시 보내기"로 보낸 뒤 탭을 다시 열어도 버튼이 되살아나지 않는다', async () => {
    const { ws, ctl } = rig();
    let h = await openTab(ctl);
    const id = await turnWithSteer(ctl, ws, h);
    ctl.postMessage({ type: 'steer_status', payload: { id, state: 'accepted' } });
    ctl.postMessage({ type: 'steer_status', payload: { id, state: 'queued' } });
    ctl.postMessage({ type: 'agent_complete', payload: { response: '', stopped: true, steers: [{ id, state: 'dropped', reason: 'stopped' }] } });
    assert.deepStrictEqual(chip(h, id), { state: 'dropped', label: '반영되지 않음 — 중지됨', resend: true });

    h.$(`.steer-seg[data-steer-id="${id}"] .steer-resend`).click();
    await h.flush();
    assert.strictEqual(ws.prompts.length, 2, '다시 보내기가 새 메시지로 나가야 한다');
    assert.strictEqual(ws.prompts[1][0], '보안만 봐 줘');
    assert.deepStrictEqual(chip(h, id), { state: 'dropped', label: '다시 보냄 ✓', resend: false });

    const before = look(h);
    h = await reopen(ctl, h);
    assert.deepStrictEqual(chip(h, id), { state: 'dropped', label: '다시 보냄 ✓', resend: false }, '다시 연 탭에서 같은 지시를 또 보낼 수 있다');
    assert.deepStrictEqual(look(h), before);
    assert.deepStrictEqual(h.errors, []);
});

test('닫힌 창에 온 지시(turn_ending)를 다음 메시지로 보낸 결과가 다시 연 탭에도 남는다', async () => {
    const { ws, ctl } = rig();
    let h = await openTab(ctl);
    const id = await turnWithSteer(ctl, ws, h);
    ctl.postMessage({ type: 'steer_status', payload: { id, state: 'rejected', reason: 'turn_ending' } });
    assert.deepStrictEqual(chip(h, id), { state: 'rejected', label: '다음 메시지로 보냄', resend: false });
    ctl.postMessage({ type: 'agent_complete', payload: { response: '끝' } });
    await h.flush();
    assert.strictEqual(ws.prompts.length, 2, '다음 메시지로 나가야 한다');
    assert.strictEqual(ws.prompts[1][0], '보안만 봐 줘');
    assert.ok(h.$('#stop-btn').classList.contains('active'), '새 턴이 돌아야 한다');
    assert.deepStrictEqual(chip(h, id), { state: 'rejected', label: '다음 메시지로 보냄 ✓', resend: false });

    const before = look(h);
    h = await reopen(ctl, h);
    assert.deepStrictEqual(look(h), before);
    assert.strictEqual(ws.prompts.length, 2, '재생이 다시 보내면 안 된다');
});

test('중지한 턴의 보류분은 보내지 않고 "보내지 않음 — 중지됨" + 다시 보내기 — 다시 연 탭도 같다', async () => {
    const { ws, ctl } = rig();
    let h = await openTab(ctl);
    const id = await turnWithSteer(ctl, ws, h);
    ctl.postMessage({ type: 'steer_status', payload: { id, state: 'rejected', reason: 'turn_ending' } });
    ctl.postMessage({ type: 'agent_complete', payload: { response: '', stopped: true } });
    await h.flush();
    assert.strictEqual(ws.prompts.length, 1);
    assert.deepStrictEqual(chip(h, id), { state: 'rejected', label: '보내지 않음 — 중지됨', resend: true },
        '보내지 않을 지시에 "다음 메시지로 보냄"이 남으면 거짓 약속이다');
    const before = look(h);
    h = await reopen(ctl, h);
    assert.deepStrictEqual(look(h), before);

    // 그 뒤 다른 턴이 끝나도 이 지시를 자동으로 보내지 않는다 — 사용자가 멈춘 것이다.
    await say(h, '다른 일');
    ctl.postMessage({ type: 'agent_complete', payload: { response: '끝' } });
    await h.flush();
    assert.strictEqual(ws.prompts.length, 2);
    assert.strictEqual(ws.prompts[1][0], '다른 일');
});

test('턴이 끝날 때 탭이 닫혀 있으면 확장이 보내고, 다시 연 탭의 칩도 "다음 메시지로 보냄 ✓"이다', async () => {
    const { ws, ctl } = rig();
    const h = await openTab(ctl);
    const id = await turnWithSteer(ctl, ws, h);
    ctl.postMessage({ type: 'steer_status', payload: { id, state: 'rejected', reason: 'turn_ending' } });
    h.sub.dispose();
    h.window.close();
    ctl.postMessage({ type: 'agent_complete', payload: { response: '끝' } });
    assert.strictEqual(ws.prompts.length, 2);
    const h2 = await openTab(ctl);
    assert.deepStrictEqual(chip(h2, id), { state: 'rejected', label: '다음 메시지로 보냄 ✓', resend: false });
    assert.ok(h2.$('#stop-btn').classList.contains('active'), '확장이 보낸 새 턴이 실행 중으로 보여야 한다');
    assert.deepStrictEqual(h2.errors, []);
});

test('턴이 끝난 뒤 늦게 온 turn_ending도 다음 메시지로 나간다 — 칩이 "다음 메시지로 보냄"에 멈추지 않는다', async () => {
    const { ws, ctl } = rig();
    const h = await openTab(ctl);
    const id = await turnWithSteer(ctl, ws, h);
    ctl.postMessage({ type: 'agent_complete', payload: { response: '끝' } });
    await h.flush();
    assert.strictEqual(ws.prompts.length, 1);
    ctl.postMessage({ type: 'steer_status', payload: { id, state: 'rejected', reason: 'turn_ending' } });   // 서버 순서가 엇갈린 경우
    await h.flush();
    assert.strictEqual(ws.prompts.length, 2, '늦은 거절이 다음 메시지로 나가지 않았다');
    assert.deepStrictEqual(chip(h, id), { state: 'rejected', label: '다음 메시지로 보냄 ✓', resend: false });
});

test('보내지 못했으면(전송 실패) "보내지 못함" + 다시 보내기가 live와 다시 연 탭에 같게 남는다', async () => {
    const { ws, ctl } = rig();
    let h = await openTab(ctl);
    const id = await turnWithSteer(ctl, ws, h);
    ctl.postMessage({ type: 'steer_status', payload: { id, state: 'rejected', reason: 'turn_ending' } });
    ws.ok = false;                                   // 다음 메시지 전송이 확장에서 실패한다
    ctl.postMessage({ type: 'agent_complete', payload: { response: '끝' } });
    await h.flush();
    assert.deepStrictEqual(chip(h, id), { state: 'rejected', label: '보내지 못함', resend: true });
    const before = look(h);
    h = await reopen(ctl, h);
    assert.deepStrictEqual(look(h), before);
});
