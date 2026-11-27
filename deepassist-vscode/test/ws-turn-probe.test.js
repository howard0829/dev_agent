/*
 * 앱 ping ↔ pong 짝짓기 — "서버에 실행 중인 턴이 있는가"를 서버에게 직접 묻는 길(2026-11-27 재발의 재발 방지).
 *
 * 재발한 사고: 서버 재시작 직후 보낸 첫 메시지가 서버에 닿지 않았다. 서버에는 턴이 없는데 화면은 "생각하는 중"이었고,
 * 사용자는 추가 지시를 보낼 이유가 없어(1.3.1의 `not_running` 거절 기반 복구가 발동하지 않았다) 풀 길이 없었다.
 * 시간(N초 무응답)으로 닫으면 느린 LLM과 구분되지 않아 멀쩡한 턴을 닫는다 — 그래서 서버에게 묻는다.
 *
 * 고정하는 것:
 *   1. ping은 번호(`seq`)를 싣고, **그 ping을 보낸 시점에 열려 있던 턴**을 기록한다.
 *   2. pong의 `seq`·`turn_running`이 모두 있고 그 번호가 기록돼 있을 때만 판정 입력(`{turn, running}`)으로 올린다.
 *      구 서버(`turn_running` 없음) · 열린 턴 없이 보낸 ping · 모르는 번호는 올리지 않는다(= "모름"이지 "없음"이 아니다).
 *   3. 같은 번호의 pong은 한 번만 쓴다 · 재연결하면 기록을 비운다.
 *
 * 실행: npm test  (node --test)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');

function openingWs() {
    const socks = [];
    class FakeWS {
        constructor(url, opts) {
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

const flush = () => new Promise((r) => setImmediate(r));

async function setup(t) {
    t.mock.method(console, 'log', () => {});
    t.mock.timers.enable({ apis: ['setTimeout', 'setInterval', 'Date'] });
    const { FakeWS, socks } = openingWs();
    const { mod, vscode } = loadTs('connection/ws-client.ts', { ws: FakeWS });
    vscode.__reset();
    const client = new mod.WSClient('ws://127.0.0.1:1');
    const seen = [];
    client.onServerTurnState((s) => seen.push({ turn: s.turn, running: s.running }));
    await client.connect();
    await flush();
    return { client, sock: socks[0], seen };
}

const pings = (sock) => sock.sent.filter((m) => m.type === 'ping');
const pong = (sock, payload) => sock.onmessage({ data: JSON.stringify({ type: 'pong', payload }) });
const nextPing = (t) => t.mock.timers.tick(15000);

test('ping은 번호를 싣고, 그 ping을 보낸 시점에 열려 있던 턴과 짝지어진 pong만 판정 입력이 된다', async (t) => {
    const { client, sock, seen } = await setup(t);
    let open = 7;
    client.setTurnProbe(() => open);

    nextPing(t);
    const [first] = pings(sock);
    assert.strictEqual(typeof first.payload.seq, 'number', 'ping이 번호를 싣지 않으면 서버가 돌려줄 것이 없다');

    open = null;
    pong(sock, { seq: first.payload.seq, turn_running: false });
    assert.deepStrictEqual(seen, [{ turn: 7, running: false }],
        'pong이 오기 전에 턴이 닫혔어도 판정에는 "ping을 보낸 시점의 턴"이 실려야 한다(컨트롤러가 번호로 가린다)');

    pong(sock, { seq: first.payload.seq, turn_running: false });
    assert.strictEqual(seen.length, 1, '같은 번호의 pong은 한 번만 쓴다');
});

test('"모름"은 "없음"이 아니다 — 구 서버 · 열린 턴 없이 보낸 ping · 모르는 번호는 올리지 않는다', async (t) => {
    const { client, sock, seen } = await setup(t);
    let open = null;
    client.setTurnProbe(() => open);

    nextPing(t);
    const idle = pings(sock)[0].payload.seq;
    pong(sock, { seq: idle, turn_running: false });
    assert.deepStrictEqual(seen, [], '턴이 없을 때 보낸 ping의 답은 아무것도 말하지 않는다');

    open = 3;
    nextPing(t);
    const withTurn = pings(sock)[1].payload.seq;
    pong(sock, {});
    pong(sock, { seq: withTurn });
    pong(sock, { turn_running: false });
    pong(sock, { seq: 9999, turn_running: false });
    assert.deepStrictEqual(seen, [], '구 서버의 pong(필드 없음) · 번호 없음 · 모르는 번호는 판정 입력이 아니다');

    pong(sock, { seq: withTurn, turn_running: true });
    assert.deepStrictEqual(seen, [{ turn: 3, running: true }], '서버가 실행 중이라고 답한 것은 그대로 올린다');
});

test('재연결하면 짝짓기 기록을 비운다 — 옛 연결의 ping 번호가 새 연결의 pong과 섞이지 않는다', async (t) => {
    const { client, sock, seen } = await setup(t);
    client.setTurnProbe(() => 5);
    nextPing(t);
    const seq = pings(sock)[0].payload.seq;

    sock.onclose({ code: 1006 });
    pong(sock, { seq, turn_running: false });
    assert.deepStrictEqual(seen, [], '끊긴 연결의 기록은 쓰지 않는다');
});

test('열린 턴 조회가 던져도 ping은 나간다(생존 판정이 판별 장치에 막히지 않는다)', async (t) => {
    const { client, sock } = await setup(t);
    t.mock.method(console, 'error', () => {});
    client.setTurnProbe(() => { throw new Error('조회 실패'); });
    nextPing(t);
    assert.strictEqual(pings(sock).length, 1);
});
