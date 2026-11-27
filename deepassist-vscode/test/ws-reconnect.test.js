/*
 * 자동 재연결은 **3회 연속 실패하면 멈춘다** — 회귀 고정.
 *
 * 예전 정책은 10회 백오프 뒤 60초 간격 **무한 폴링**이었다. 서버가 오래 죽어 있거나 주소가
 * 틀린 클라가 영원히 두드려, 서버 로그에 같은 접속 줄이 도배됐다(2026-09-28). 이제 자동
 * 시도는 3회에서 멈추고, 다시 붙는 것은 사용자의 "재연결"(manualReconnect)뿐이다.
 *
 * 고정하는 것 셋:
 *   1. 실패 3회 뒤에는 **타이머가 없다** — 시간이 아무리 지나도 소켓을 새로 열지 않는다.
 *   2. 멈췄다는 사실이 UI에 닿는다(`autoReconnectHalted`) — 도는 척하는 펄스가 남으면 안 된다.
 *   3. `manualReconnect()`가 멈춤을 풀고 카운터를 0으로 되돌린다 — 그 뒤 또 3회 실패하면 또 멈춘다.
 *
 * `ws`는 항상 실패하는 가짜로 갈아끼운다(핸들러가 붙은 **다음** 틱에 error → close).
 * 타이머는 node:test의 mock timers로 돌린다 — 1s·2s·4s를 실제로 기다리지 않는다.
 *
 * 실행: npm test  (node --test)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');

/** 항상 실패하는 WebSocket. 생성 횟수가 곧 "서버를 두드린 횟수"다. */
function failingWs() {
    const made = [];
    class FakeWS {
        constructor(url, opts) {
            made.push({ url, opts });
            setImmediate(() => {
                this.onerror?.({ error: { code: 'ECONNREFUSED', message: 'connect ECONNREFUSED' } });
                this.onclose?.();
            });
        }
        close() {}
        terminate() {}
        send() {}
    }
    return { FakeWS, made };
}

const flush = () => new Promise((r) => setImmediate(r));

async function setup(t, relPath = 'connection/ws-client.ts') {
    t.mock.method(console, 'log', () => {});
    const { FakeWS, made } = failingWs();
    const { mod, vscode } = loadTs(relPath, { ws: FakeWS });
    vscode.__reset();
    const client = new mod.WSClient('ws://127.0.0.1:1');
    const states = [];
    client.onConnectionChange((info) => states.push(info));
    return { client, made, states, vscode };
}

/** 예약된 재연결 타이머를 하나 실행시키고 그 결과(실패)까지 흘려보낸다. */
async function fireNext(t, ms) {
    t.mock.timers.tick(ms);
    await flush(); await flush();
}

test('자동 재연결은 3회 연속 실패하면 멈춘다 — 그 뒤엔 시간이 지나도 소켓을 열지 않는다', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
    const { client, made, states, vscode } = await setup(t);

    await client.connect().catch(() => {});
    await flush();
    assert.equal(made.length, 1, '전제: 첫 접속 1회');

    await fireNext(t, 1000);
    await fireNext(t, 2000);
    await fireNext(t, 4000);
    assert.equal(made.length, 4, '첫 접속 + 자동 3회');

    const last = states[states.length - 1];
    assert.equal(last.autoReconnectHalted, true, '멈췄다는 사실이 UI에 닿아야 한다');
    assert.equal(last.reconnectAttempt, 3);
    assert.equal(last.maxAutoAttempts, 3);

    t.mock.timers.tick(10 * 60 * 1000);
    await flush(); await flush();
    assert.equal(made.length, 4, '멈춘 뒤에는 서버를 두드리지 않아야 한다 — 예전 정책이면 60초 뒤 또 두드렸다');

    const warns = vscode.__state.messages.filter((m) => m.kind === 'warn');
    assert.equal(warns.length, 1, '멈췄다는 알림 한 번');
    assert.ok(warns[0].items.includes('재연결'), '알림에 "재연결" 버튼이 있어야 한다');
});

test('수동 재연결이 멈춤을 풀고 카운터를 0으로 되돌린다 — 다시 3회 실패하면 다시 멈춘다', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
    const { client, made, states, vscode } = await setup(t);

    await client.connect().catch(() => {});
    await flush();
    await fireNext(t, 1000); await fireNext(t, 2000); await fireNext(t, 4000);
    assert.equal(states[states.length - 1].autoReconnectHalted, true, '전제: 멈춘 상태');

    await client.manualReconnect();
    await flush();
    assert.equal(made.length, 5, '수동 재연결이 소켓을 열었다');
    const afterManual = states.find((s, i) => i > 0 && s.autoReconnectHalted === false
        && states[i - 1].autoReconnectHalted === true);
    assert.ok(afterManual, '수동 재연결이 멈춤을 풀어야 한다');

    await fireNext(t, 1000); await fireNext(t, 2000); await fireNext(t, 4000);
    assert.equal(made.length, 8, '카운터가 0이 됐으므로 자동 3회가 다시 돈다');
    assert.equal(states[states.length - 1].autoReconnectHalted, true);
    t.mock.timers.tick(10 * 60 * 1000);
    await flush();
    assert.equal(made.length, 8);
    assert.equal(vscode.__state.messages.filter((m) => m.kind === 'warn').length, 2,
        '두 번째 멈춤도 알린다 — 사용자가 다시 시킨 뒤의 새 실패다');
});

test('멈춤 알림의 "재연결" 버튼이 수동 재연결을 실행한다', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
    const { client, made, vscode } = await setup(t);
    vscode.__state.picks.push('재연결');

    await client.connect().catch(() => {});
    await flush();
    await fireNext(t, 1000); await fireNext(t, 2000); await fireNext(t, 4000);
    await flush(); await flush();
    assert.equal(made.length, 5, '버튼 클릭 = manualReconnect → 소켓 1개 더');
});

// ── 서버의 거절(close 4401) ──────────────────────────────────────────────────
//
// 사번 없는 접속은 서버가 accept 뒤 error(identity_required)+close(4401)로 거절한다(2026-09-28).
// 거절은 실패가 아니라 답이다 — 같은 헤더로 다시 붙어 봐야 같은 답이라 재연결을 예약하지
// 않는다. 다시 붙는 것은 사용자의 "재연결"뿐이다.

/** 열리자마자 4401로 닫히는 WebSocket — 서버 게이트의 거절을 흉내 낸다. */
function rejectingWs(code = 4401) {
    const made = [];
    class FakeWS {
        constructor(url, opts) {
            made.push({ url, opts });
            setImmediate(() => {
                this.onopen?.();
                this.onclose?.({ code, reason: 'identity_required' });
            });
        }
        close() {}
        terminate() {}
        send() {}
    }
    return { FakeWS, made };
}

test('서버가 4401로 거절하면 재연결을 예약하지 않고 rejected를 UI에 알린다', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
    t.mock.method(console, 'log', () => {});
    const { FakeWS, made } = rejectingWs();
    const { mod, vscode } = loadTs('connection/ws-client.ts', { ws: FakeWS });
    vscode.__reset();
    assert.equal(mod.IDENTITY_REQUIRED_CLOSE_CODE, 4401, '서버 handler.py와 한 세트');
    const client = new mod.WSClient('ws://127.0.0.1:1');
    const states = [];
    client.onConnectionChange((info) => states.push(info));

    await client.connect().catch(() => {});
    await flush(); await flush();
    const last = states[states.length - 1];
    assert.equal(last.connected, false);
    assert.equal(last.rejected, true, '거절됐다는 사실이 UI에 닿아야 한다');
    assert.equal(last.reconnectAttempt, 0, '자동 시도를 세지도 않는다 — 실패가 아니다');

    t.mock.timers.tick(10 * 60 * 1000);
    await flush(); await flush();
    assert.equal(made.length, 1, '거절 뒤에는 서버를 다시 두드리지 않아야 한다');

    await client.manualReconnect();
    await flush(); await flush();
    assert.equal(made.length, 2, '수동 재연결만이 다시 시도한다');
    assert.equal(states[states.length - 1].rejected, true, '또 거절되면 또 그렇게 보인다');
});

test('다른 코드로 닫히면 종전대로 자동 재연결한다 — 4401만 거절이다', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
    t.mock.method(console, 'log', () => {});
    const { FakeWS, made } = rejectingWs(1006);
    const { mod, vscode } = loadTs('connection/ws-client.ts', { ws: FakeWS });
    vscode.__reset();
    const client = new mod.WSClient('ws://127.0.0.1:1');
    const states = [];
    client.onConnectionChange((info) => states.push(info));
    await client.connect().catch(() => {});
    await flush(); await flush();
    assert.equal(states[states.length - 1].rejected, false);
    t.mock.timers.tick(1000);
    await flush(); await flush();
    assert.equal(made.length, 2, '1초 뒤 자동 재연결 1회');
});

// ── 퇴거(close 4409) — 세션 기록 복원 ─────────────────────────────────────────
// 다른 창·PC가 같은 대화를 복원하면 서버가 옛 연결을 4409로 닫는다(서버 ws/registry.py와 한 세트).
// 거절이 아니라 재연결은 하되, 그 사실을 다음 접속까지 알려 이 창이 복원으로 되찾지 않게 한다.

test('4409로 닫히면 evicted를 알리고 종전대로 재연결한다 — 다음 접속에서 표시는 내려간다', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
    t.mock.method(console, 'log', () => {});
    let first = true;
    const made = [];
    class FakeWS {
        constructor(url, opts) {
            made.push({ url, opts });
            const evict = first;
            first = false;
            setImmediate(() => {
                this.onopen?.();
                if (evict) this.onclose?.({ code: 4409, reason: 'evicted' });
            });
        }
        close() {}
        terminate() {}
        send() {}
    }
    const { mod, vscode } = loadTs('connection/ws-client.ts', { ws: FakeWS });
    vscode.__reset();
    assert.equal(mod.EVICTED_CLOSE_CODE, 4409, '서버 registry.py EVICT_CLOSE_CODE와 한 세트');
    const client = new mod.WSClient('ws://127.0.0.1:1');
    const states = [];
    client.onConnectionChange((info) => states.push(info));
    await client.connect().catch(() => {});
    await flush(); await flush();
    const down = states[states.length - 1];
    assert.equal(down.connected, false);
    assert.equal(down.evicted, true);
    assert.equal(down.rejected, false, '거절이 아니다');
    t.mock.timers.tick(60 * 1000);
    await flush(); await flush();
    assert.equal(made.length, 2, '재연결은 한다');
    const up = states[states.length - 1];
    assert.equal(up.connected, true);
    assert.equal(up.evicted, false);
});

// ── 다중 대화 탭(multi-session-tabs.html §05 · §08 · §10 #31) ─────────────────────────────────────
// 탭을 닫아 끝낸 세션의 연결은 `dispose()`로 끝낸다 — 그 뒤의 연결 시도는 소켓을 만들지 않는다. 자동 재연결 정지 안내는 관리자가
// 한 번만 띄우므로(서버가 내려가면 탭 수만큼 뜬다) 콜백이 있으면 클라가 직접 띄우지 않는다. 위 재연결 규칙은 그대로다.

test('dispose() 뒤의 connect · manualReconnect는 소켓을 만들지 않는다 — 예약된 재연결도 돌지 않는다', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
    const { client, made } = await setup(t);
    await client.connect().catch(() => {});
    await flush();
    assert.equal(made.length, 1);
    client.dispose();
    await fireNext(t, 1000); await fireNext(t, 2000);
    await client.connect();
    await client.manualReconnect();
    await flush();
    assert.equal(made.length, 1, '끝낸 연결이 서버를 다시 두드렸다');
    assert.equal(client.isDisposed, true);
});

test('정지 안내 콜백이 있으면 클라는 토스트를 띄우지 않고 콜백을 한 번 부른다', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
    const { client, made, states, vscode } = await setup(t);
    let halted = 0;
    client.onReconnectHalted(() => { halted++; });
    await client.connect().catch(() => {});
    await flush();
    await fireNext(t, 1000); await fireNext(t, 2000); await fireNext(t, 4000);
    assert.equal(made.length, 4, '재연결 규칙(3회에서 멈춤)은 그대로다');
    assert.equal(states[states.length - 1].autoReconnectHalted, true);
    assert.equal(halted, 1);
    assert.equal(vscode.__state.messages.filter((m) => m.kind === 'warn').length, 0, '토스트는 관리자가 띄운다');
});
