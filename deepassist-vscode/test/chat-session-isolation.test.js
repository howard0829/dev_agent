/*
 * 대화 세션 격리 — 실물 `ChatSession` 두 벌(컨트롤러 · 세션 기록 동기화 · 실행기 · 상태바 슬롯)을 한 프로세스에 올린다.
 * 설계: docs/design/multi-session-tabs.html §08 · §10 #4·#10·#11 · §11 C6·C8 · §13.
 *
 * 고정하는 것:
 *   1. 한 세션의 끊김은 다른 세션의 실행 중 도구(`cancelAll`) · 실행 표시 · 버퍼의 열린 턴을 건드리지 않는다(C6).
 *   2. `onConnection`은 **자기 세션의** 실행 여부로 "끊김으로 중단"을 적는다 — 다른 탭의 실행이 섞이면 안 된다(D17 ①, §10 #10).
 *   3. 탭 없는 세션의 보류 지시 재전송 뒤에도 실행 표시가 켜져 있고 `completed_turn`이 앞 턴이다(C8 — `agent_complete` 처리 순서).
 * 음성 대조: chat-session.ts의 agent_complete 처리를 종전 순서(`postMessage` → `setIdle` → `onTurnCompleted`)로 되돌리면 3이 실패한다.
 * `onConnection`에 상태바 전체(`isAnyRunning`)를 넘기면 2가 실패한다.
 *
 * 실행: npm test
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { EventEmitter } = require('node:events');
const { loadTs } = require('./helpers/load-ts');

/** 하위 프로세스를 띄우지 않는다 — 접속 직후의 셸·인터프리터 실측이 곧바로 실패하게(그 경로는 로그만 남긴다). */
const childProcess = {
    spawn() {
        const c = new EventEmitter();
        c.stdout = new EventEmitter(); c.stderr = new EventEmitter();
        c.stdin = { write() {}, end() {} };
        c.kill = () => true;
        setImmediate(() => { c.emit('error', new Error('spawn 금지(테스트)')); c.emit('close', 1); });
        return c;
    },
    execFile(_f, _a, _o, cb) { (typeof _o === 'function' ? _o : cb)(new Error('금지')); },
};

/** 서버 흉내 — 소켓마다 보낸 프레임을 모으고 테스트가 프레임을 밀어 넣는다. */
function fakeWs() {
    const socks = [];
    class FakeWS {
        constructor(url, opts) {
            this.url = url; this.opts = opts; this.sent = [];
            socks.push(this);
            setImmediate(() => this.onopen?.());
        }
        send(data) { this.sent.push(JSON.parse(data)); }
        close() {}
        terminate() {}
        push(type, payload = {}) { this.onmessage?.({ data: JSON.stringify({ type, payload }) }); }
        drop(code = 1006) { this.onclose?.({ code }); }
        of(type) { return this.sent.filter((m) => m.type === type); }
    }
    return { FakeWS, socks };
}

const CAPS = { transcript: { sync: 1, restore: 1, auto_continue: true, chunk_bytes: 4096, max_restore_bytes: 1 << 20 } };
const flush = () => new Promise((r) => setImmediate(r));

function setup(t) {
    t.mock.method(console, 'log', () => {});
    const { FakeWS, socks } = fakeWs();
    const { mod, vscode } = loadTs('session/chat-session.ts', { ws: FakeWS, child_process: childProcess });
    vscode.__reset();
    vscode.window.setStatusBarMessage = () => ({ dispose() {} });
    vscode.workspace.workspaceFolders = [{ uri: { fsPath: '/w' } }];
    vscode.workspace.textDocuments = [];
    const { mod: barMod } = loadTs('providers/status-bar.ts');
    const { mod: storeMod } = loadTs('transcript/sdk-transcript-store.ts');
    const { mod: histMod } = loadTs('providers/prompt-history.ts');
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'dp-sess-'));
    const statusBar = new barMod.GtasStatusBar();
    const mem = new Map();
    const kv = { get: (k) => mem.get(k), update: (k, v) => { mem.set(k, v); return Promise.resolve(); }, keys: () => [...mem.keys()] };
    const env = {
        context: {}, wsUrl: 'ws://srv/ws', serverUrl: 'ws://srv', token: '',
        credentials: { get: () => '', all: () => ({}) }, effectiveSettings: { get: (_k, d) => d },
        log: () => {}, store: new storeMod.SdkTranscriptStore(root), promptHistory: new histMod.PromptHistory(kv),
        workspace: '/w', pastedStorage: root, statusBar, clientVersion: '1.4.0',
        refreshPolicy: () => 'keep',
        transcriptSettings: () => ({ enabled: true, retentionDays: 30, maxTotalMb: 500, autoContinue: true }),
        multi: true,
    };
    const calls = [];
    const opened = [];
    t.after(() => { for (const s of opened) s.dispose(); statusBar.dispose(); });
    const events = new Proxy({}, { get: (_o, name) => (...args) => calls.push([name, ...args]) });
    const open = (seq) => {
        const ptr = { v: undefined };
        const s = new mod.ChatSession(env, events, {
            key: `k${seq}`, seq, pointer: { get: () => ptr.v, set: (v) => { ptr.v = v; } },
        });
        s.start();
        opened.push(s);
        return s;
    };
    const connect = async (s) => {
        const before = socks.length;
        await s.connect();
        const sock = socks[before];
        sock.push('session_init', { ...CAPS, config: {} });
        await flush();
        return sock;
    };
    /** 열린 webview 하나(ready까지). */
    const webview = async (s) => {
        const w = { got: [], listener: null, postMessage(m) { w.got.push(m); return Promise.resolve(true); },
            onDidReceiveMessage(fn) { w.listener = fn; return { dispose() {} }; } };
        w.sub = s.chatController.attach(w);
        await w.listener({ type: 'webview_ready' });
        return w;
    };
    const meta = (s) => JSON.parse(fs.readFileSync(path.join(root, s.transcriptSync.activeConversationId(), 'meta.json'), 'utf8'));
    return { open, connect, webview, meta, statusBar, calls, socks };
}

test('한 세션의 끊김은 다른 세션의 도구 회수 · 실행 표시 · 열린 턴을 건드리지 않는다(C6)', async (t) => {
    const h = setup(t);
    const a = h.open(1), b = h.open(2);
    const sa = await h.connect(a), sb = await h.connect(b);
    const wa = await h.webview(a);
    await wa.listener({ type: 'user_message', prompt: 'A의 긴 작업', mode: 'agent' });
    assert.strictEqual(sa.of('user_message').length, 1);
    assert.strictEqual(sb.of('user_message').length, 0, '메시지는 그 탭의 연결로만 나간다');
    assert.strictEqual(a.isRunning(), true);
    assert.strictEqual(b.isRunning(), false);

    const cancels = { a: 0, b: 0 };
    const origA = a.toolExecutor.cancelAll.bind(a.toolExecutor);
    a.toolExecutor.cancelAll = () => { cancels.a++; return origA(); };
    const origB = b.toolExecutor.cancelAll.bind(b.toolExecutor);
    b.toolExecutor.cancelAll = () => { cancels.b++; return origB(); };
    assert.notStrictEqual(a.toolExecutor, b.toolExecutor, '실행기는 세션마다 따로다');

    sb.drop();
    await flush();
    assert.strictEqual(cancels.a, 0, 'B의 끊김이 A의 도구를 회수하면 안 된다');
    assert.ok(cancels.b >= 1, 'B의 끊김은 B의 도구를 회수한다(끊김 통지는 onclose와 재연결 예약에서 두 번 온다 — 종전과 같다)');
    assert.strictEqual(a.isRunning(), true, 'A의 실행 표시는 그대로다');
    assert.notStrictEqual(a.chatController.openTurnId(), null, 'A의 열린 턴은 그대로다');
    assert.strictEqual(h.statusBar.isAnyRunning(), true);
});

test('onConnection은 자기 세션의 실행 여부로 "끊김으로 중단"을 적는다(D17 ① · §10 #10)', async (t) => {
    const h = setup(t);
    const a = h.open(1), b = h.open(2);
    const sa = await h.connect(a), sb = await h.connect(b);
    const wa = await h.webview(a), wb = await h.webview(b);
    await wb.listener({ type: 'user_message', prompt: 'B의 짧은 일', mode: 'agent' });
    sb.push('agent_complete', { response: '끝' });
    await flush();
    await wa.listener({ type: 'user_message', prompt: 'A의 긴 일', mode: 'agent' });
    await a.transcriptSync.whenIdle(); await b.transcriptSync.whenIdle();
    assert.strictEqual(b.isRunning(), false);
    assert.strictEqual(a.isRunning(), true);

    sb.drop();
    await flush();
    await b.transcriptSync.whenIdle();
    assert.strictEqual(h.meta(b).interrupted_by, '', 'B는 유휴였다 — A가 실행 중이어도 B의 대화를 "끊김으로 중단"으로 적으면 안 된다');

    sa.drop();
    await flush();
    await a.transcriptSync.whenIdle();
    assert.strictEqual(h.meta(a).interrupted_by, 'disconnect', 'A는 실행 중에 끊겼다');
});

test('탭 없는 세션의 보류 지시 재전송 뒤에도 실행 표시가 켜져 있고 completed_turn은 앞 턴이다(C8)', async (t) => {
    const h = setup(t);
    const a = h.open(1);
    const sa = await h.connect(a);
    const w = await h.webview(a);
    await w.listener({ type: 'user_message', prompt: '첫 작업', mode: 'agent' });
    await w.listener({ type: 'user_steer', id: 'aaaaaaaa', prompt: '보안만 봐 줘' });
    w.sub.dispose();
    sa.push('steer_status', { id: 'aaaaaaaa', state: 'rejected', reason: 'turn_ending' });
    sa.push('agent_complete', { response: '끝' });
    await flush();
    await a.transcriptSync.whenIdle();
    assert.strictEqual(sa.of('user_message').length, 2, '확장이 보류분을 새 턴으로 보냈다(열린 탭 없음)');
    assert.strictEqual(a.isRunning(), true, '둘째 턴이 도는 동안 실행 표시가 켜져 있다');
    const m = h.meta(a);
    assert.strictEqual(m.turns_sent, 2);
    assert.strictEqual(m.completed_turn, 1, '끝난 턴은 첫째 턴이다 — 둘째 턴을 "끝난 턴"으로 적으면 안 된다');
    assert.ok(h.calls.some((c) => c[0] === 'turnEnded'), '턴 종료는 관리자에게 알린다(업데이트 알림 · 끝낼 수 있는가 판정)');
});

test('dispose한 세션은 연결 통지를 내지 않고 다시 붙지 않는다(§05 절차)', async (t) => {
    const h = setup(t);
    const a = h.open(1);
    const sa = await h.connect(a);
    const before = h.socks.length;
    const notices = h.calls.length;
    a.dispose();
    sa.drop();
    a.manualReconnect();
    await a.connect();
    await flush();
    assert.strictEqual(h.socks.length, before, '끝낸 세션의 소켓을 되살리면 안 된다');
    assert.ok(!h.calls.slice(notices).some((c) => c[0] === 'connectionChanged'), '끝낸 뒤의 연결 통지가 없어야 한다');
});
