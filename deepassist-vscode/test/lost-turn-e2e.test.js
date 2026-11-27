/*
 * 종단 — 실물 WSClient(가짜 소켓) ↔ 실물 ChatController ↔ 실물 webview(jsdom). 재발 시나리오를 그대로 만든다.
 *
 * 2026-11-27 재발: 서버 재시작 직후 "hi"를 보냈는데 서버가 받지 못했다. 서버에는 턴이 없고 화면은 "생각하는 중"이며,
 * 사용자는 아무것도 하지 않았다 — 1.3.1의 `not_running` 거절 기반 복구는 추가 지시가 있어야 발동하므로 풀지 못했다.
 * 지금은 앱 ping(15초)에 서버가 `turn_running`으로 답하고, "실행 중인 턴 없음"이 오면 그 턴을 닫는다.
 *
 * 연결선(`setTurnProbe` · `onServerTurnState`)은 `session/chat-session.ts`의 배선 두 줄과 같다(v1.4.0에 extension.ts에서 옮겼다) — 배선은 단위 테스트로 덮이지 않으므로
 * 이 테스트가 "두 부품이 그 두 줄로 이어지면 동작한다"까지를 고정한다(배선 자체의 존재는 아래 마지막 테스트가 소스로 확인한다).
 *
 * 실행: npm test  (node --test · jsdom)
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const path = require('node:path');
const { loadTs } = require('./helpers/load-ts');
const { loadChat } = require('./helpers/chat-dom');

const flush = () => new Promise((r) => setImmediate(r));
const opened = [];
test.afterEach(() => { while (opened.length) opened.pop().window.close(); });

function openingWs() {
    const socks = [];
    class FakeWS {
        constructor(url) {
            this.url = url;
            this.sent = [];
            socks.push(this);
            setImmediate(() => this.onopen?.());
        }
        send(raw) { this.sent.push(JSON.parse(raw)); }
        close() {}
        terminate() {}
    }
    return { FakeWS, socks };
}

async function stack(t) {
    t.mock.method(console, 'log', () => {});
    t.mock.timers.enable({ apis: ['setTimeout', 'setInterval', 'Date'] });
    const { FakeWS, socks } = openingWs();
    const wsMod = loadTs('connection/ws-client.ts', { ws: FakeWS });
    wsMod.vscode.__reset();
    const client = new wsMod.mod.WSClient('ws://127.0.0.1:1');
    await client.connect();
    await flush();
    const sock = socks[0];

    const ctlMod = loadTs('providers/chat-controller.ts');
    ctlMod.vscode.workspace.workspaceFolders = [{ uri: { fsPath: '/test-workspace' } }];
    const logs = [];
    const ctl = new ctlMod.mod.ChatController(client, () => {}, () => {}, () => {}, () => {}, () => {}, (m) => logs.push(m));
    ctl.setTurnLostHandler(() => {});
    client.setTurnProbe(() => ctl.openTurnId());
    client.onServerTurnState(({ turn, running }) => ctl.noteServerTurnState(turn, running));
    ctl.notifyConnection({ connected: true, hasEverConnected: true, reconnectAttempt: 0 });
    ctl.postMessage({ type: 'session_init', payload: { apps: [], config: { steer: true, steer_limits: { max_chars: 8000, max_per_turn: 10 } } } });
    return { client, sock, ctl, logs };
}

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
    for (const m of arr.slice()) pending.push(listener(m));
    await Promise.all(pending);
    h.flush = async () => { await Promise.all(pending.splice(0)); };
    return h;
}

const look = (h) => ({
    sendLabel: h.$('#send-btn').textContent,
    stopActive: h.$('#stop-btn').classList.contains('active'),
});
const IDLE = { sendLabel: '전송', stopActive: false };
const RUNNING = { sendLabel: '추가 지시', stopActive: true };
const cardCodes = (h) => h.$$('.message.error .error-head').map((e) => e.textContent);

async function say(h, text) {
    h.$('#prompt-input').value = text;
    h.$('#send-btn').click();
    await h.flush();
}

const pingAfter15s = (t, sock) => {
    t.mock.timers.tick(15000);
    const pings = sock.sent.filter((m) => m.type === 'ping');
    return pings[pings.length - 1].payload.seq;
};
const serverSays = (sock, type, payload) => sock.onmessage({ data: JSON.stringify({ type, payload }) });

test('[재발 시나리오] 보낸 메시지가 서버에 닿지 않았다 — 사용자가 아무것도 안 해도 15초 안에 화면이 풀린다', async (t) => {
    const { sock, ctl, logs } = await stack(t);
    const h = await openTab(ctl);
    await say(h, 'hi');
    assert.strictEqual(sock.sent.filter((m) => m.type === 'user_message').length, 1, '메시지는 소켓으로 나갔다(서버가 못 받았을 뿐)');
    assert.deepStrictEqual(look(h), RUNNING, '여기까지가 사용자가 본 "생각하는 중"');

    const seq = pingAfter15s(t, sock);
    serverSays(sock, 'pong', { seq, turn_running: false });
    await h.flush();

    assert.deepStrictEqual(look(h), IDLE, '입력도 중지도 되살아나야 한다');
    assert.ok(cardCodes(h).some((c) => c.includes('turn_lost')));
    assert.ok(h.$('.message.error').textContent.includes('hi'), '사용자가 다시 보낼 수 있게 원문을 보여 준다');
    assert.ok(logs.some((l) => l.includes('pong turn_running=false')));

    await say(h, '다시: hi');
    assert.strictEqual(sock.sent.filter((m) => m.type === 'user_message').length, 2, '풀린 뒤 새 메시지는 정상 전송된다');
    assert.strictEqual(sock.sent.filter((m) => m.type === 'user_steer').length, 0, '추가 지시로 새어 나가면 다시 not_running이다');
});

test('서버가 실행 중이라고 답하면 그대로 둔다', async (t) => {
    const { sock, ctl } = await stack(t);
    const h = await openTab(ctl);
    await say(h, '큰 작업');
    const seq = pingAfter15s(t, sock);
    serverSays(sock, 'pong', { seq, turn_running: true });
    await h.flush();
    assert.deepStrictEqual(look(h), RUNNING);
    assert.deepStrictEqual(cardCodes(h), []);
});

test('구 서버(turn_running 없음)와는 종전대로 동작한다 — 모르면 건드리지 않는다', async (t) => {
    const { sock, ctl } = await stack(t);
    const h = await openTab(ctl);
    await say(h, '큰 작업');
    const seq = pingAfter15s(t, sock);
    serverSays(sock, 'pong', {});
    serverSays(sock, 'pong', { seq });
    await h.flush();
    assert.deepStrictEqual(look(h), RUNNING);
    assert.deepStrictEqual(cardCodes(h), []);
});

test('정상 종료한 턴은 그 뒤 "턴 없음" pong에도 아무 일이 없다(완료 통지가 pong보다 먼저 온다)', async (t) => {
    const { sock, ctl } = await stack(t);
    const h = await openTab(ctl);
    await say(h, 'hi');
    ctl.postMessage({ type: 'agent_complete', payload: { response: '답', modified_files: [], diffs: {}, stopped: false } });
    await h.flush();
    assert.deepStrictEqual(look(h), IDLE);

    const seq = pingAfter15s(t, sock);
    serverSays(sock, 'pong', { seq, turn_running: false });
    await h.flush();

    assert.deepStrictEqual(cardCodes(h), [], '정상 경로에 오류 카드가 서면 안 된다');
    assert.deepStrictEqual(look(h), IDLE);
});

test('배선: 세션(chat-session.ts)이 두 연결선을 실제로 건다(단위 테스트가 덮지 않는 곳을 소스로 고정)', () => {
    const src = fs.readFileSync(path.join(__dirname, '..', 'src', 'session', 'chat-session.ts'), 'utf8');
    assert.ok(/wsClient\.setTurnProbe\(\(\) => chatController\.openTurnId\(\)\)/.test(src), 'setTurnProbe 배선이 없다');
    assert.ok(/wsClient\.onServerTurnState\(.*chatController\.noteServerTurnState\(turn, running\)/.test(src), 'onServerTurnState 배선이 없다');
    assert.ok(/chatController\.setTurnLostHandler\(onTurnEnded\)/.test(src), 'onTurnLost 배선이 없다');
});
