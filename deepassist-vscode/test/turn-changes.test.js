/*
 * 수정 파일 카드의 되돌리기 — **그 턴의 변경을, 지금 파일이 그 턴 직후와 같을 때만 묻지 않고** 되돌린다(ADR-0019).
 *
 * 실물 `ChatSession`(실행기 · 컨트롤러 · 버퍼)에 서버 프레임(`tool_request` · `agent_complete`)을 밀어 넣고, webview의 카드 버튼
 * 메시지(`modified_file_action`)를 보낸 뒤 **디스크의 파일**로 판정한다. 확인 창은 `showWarningMessage`의 선택값으로 흉내 낸다.
 *
 * 음성 대조: v1.4.0의 코드에서 1~6 · 8 · 9가 실패한다(세션의 최초 내용 하나만 기억하고 현재 파일과 대조하지 않았다).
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

const childProcess = {
    spawn() {
        const c = new EventEmitter();
        c.stdout = new EventEmitter(); c.stderr = new EventEmitter(); c.stdin = { write() {}, end() {} }; c.kill = () => true;
        setImmediate(() => { c.emit('error', new Error('spawn 금지(테스트)')); c.emit('close', 1); });
        return c;
    },
    execFile(_f, _a, _o, cb) { (typeof _o === 'function' ? _o : cb)(new Error('금지')); },
};

function setup(t) {
    t.mock.method(console, 'log', () => {});
    const socks = [];
    class FakeWS {
        constructor() { this.sent = []; socks.push(this); setImmediate(() => this.onopen?.()); }
        send(d) { this.sent.push(JSON.parse(d)); }
        close() {} terminate() {}
        push(type, payload = {}) { this.onmessage?.({ data: JSON.stringify({ type, payload }) }); }
        drop(code = 1006) { this.onclose?.({ code }); }
        of(type) { return this.sent.filter((m) => m.type === type); }
    }
    const { mod, vscode } = loadTs('session/chat-session.ts', { ws: FakeWS, child_process: childProcess });
    vscode.__reset();
    const ws = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'dp-turn-')));
    const shown = [];
    vscode.window.setStatusBarMessage = () => ({ dispose() {} });
    vscode.window.tabGroups = { all: [], activeTabGroup: undefined, onDidChangeTabs: () => ({ dispose() {} }) };
    vscode.window.showTextDocument = async (u) => { shown.push(u); return {}; };
    vscode.workspace.workspaceFolders = [{ uri: { fsPath: ws } }];
    vscode.workspace.textDocuments = [];
    const { mod: barMod } = loadTs('providers/status-bar.ts');
    const { mod: storeMod } = loadTs('transcript/sdk-transcript-store.ts');
    const { mod: histMod } = loadTs('providers/prompt-history.ts');
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'dp-turn-s-'));
    const statusBar = new barMod.GtasStatusBar();
    const mem = new Map();
    const kv = { get: (k) => mem.get(k), update: (k, v) => { mem.set(k, v); return Promise.resolve(); }, keys: () => [...mem.keys()] };
    const env = {
        context: {}, wsUrl: 'ws://srv/ws', serverUrl: 'ws://srv', token: '', credentials: { get: () => '', all: () => ({}) },
        effectiveSettings: { get: (_k, d) => d }, log: () => {}, store: new storeMod.SdkTranscriptStore(root),
        promptHistory: new histMod.PromptHistory(kv), workspace: ws, pastedStorage: root, statusBar, clientVersion: '1.4.1',
        refreshPolicy: () => 'keep', transcriptSettings: () => ({ enabled: false, retentionDays: 30, maxTotalMb: 500, autoContinue: false }), multi: true,
    };
    const opened = [];
    t.after(() => { for (const s of opened) s.dispose(); statusBar.dispose(); });
    const events = new Proxy({}, { get: () => () => {} });
    const settle = async () => { for (let i = 0; i < 40; i++) await new Promise((r) => setTimeout(r, 2)); };
    let seq = 0;
    /** 세션 하나 — 연결하고 webview 하나를 ready까지. */
    const tab = async () => {
        const s = new mod.ChatSession(env, events, { key: `k${++seq}`, seq, pointer: { get: () => undefined, set() {} } });
        s.start(); opened.push(s);
        const at = socks.length;
        await s.connect();
        const sock = socks[at];
        sock.push('session_init', { config: {} });
        const w = { got: [], postMessage(m) { w.got.push(JSON.parse(JSON.stringify(m))); return Promise.resolve(true); },
            onDidReceiveMessage(fn) { w.listener = fn; return { dispose() {} }; } };
        s.chatController.attach(w);
        await w.listener({ type: 'webview_ready' });
        let id = 0;
        /** 서버가 시킨 도구 하나를 실제로 실행한다. */
        const tool = async (tool_name, args) => {
            const before = sock.of('tool_result').length;
            sock.push('tool_request', { id: `r${++id}`, tool_name, arguments: args });
            for (let i = 0; i < 200 && sock.of('tool_result').length === before; i++) await new Promise((r) => setTimeout(r, 5));
            const r = sock.of('tool_result').pop().payload;
            assert.strictEqual(r.success, true, r.output);
            return r;
        };
        const begin = () => w.listener({ type: 'user_message', prompt: '고쳐', mode: 'agent' });
        const finish = async (files) => { sock.push('agent_complete', { response: '끝', modified_files: files, diffs: {}, stopped: false }); await settle(); };
        /** 한 턴 — 도구들을 실행하고 끝낸다. 그 턴 카드의 변경 묶음 id를 돌려준다. */
        const turn = async (...tools) => {
            await begin();
            for (const [n, a] of tools) await tool(n, a);
            await finish([...new Set(tools.map(([, a]) => a.file_path))]);
            const tc = w.got.filter((m) => m.type === 'turn_changes').pop();
            return tc && tc.payload.set;
        };
        const act = async (action, p, set, picks = []) => {
            vscode.__state.picks = [...picks];
            await w.listener({ type: 'modified_file_action', action, path: p, set });
            await settle();
        };
        /** 다시 붙는다(사용자의 재연결) — 새 소켓에 session_init까지. */
        const reconnect = async () => {
            await settle();
            const n = socks.length;
            s.manualReconnect();
            for (let i = 0; i < 200 && socks.length === n; i++) await new Promise((r) => setTimeout(r, 5));
            await settle();
            const next = socks[socks.length - 1];
            next.push('session_init', { config: {} });
            await settle();
            return next;
        };
        return { s, sock, w, reconnect, tool, begin, finish, turn, act, last: (type) => w.got.filter((m) => m.type === type).pop() };
    };
    const file = (name, text) => { const p = path.join(ws, name); fs.writeFileSync(p, text); return p; };
    const read = (p) => (fs.existsSync(p) ? fs.readFileSync(p, 'utf8') : null);
    return { tab, file, read, ws, vscode, shown, settle, warned: () => vscode.__state.messages.filter((m) => m.kind === 'warn') };
}
const edit = (p, a, b) => ['Edit', { file_path: p, old_string: a, new_string: b }];
const FORCE = '그래도 되돌리기';
const FORCE_UNDO = '그래도 다시 적용';

test('1. 되돌리기는 그 턴의 변경만 되돌린다 — 앞 턴의 수정과 그 사이 사용자가 쓴 줄은 남는다', async (t) => {
    const h = setup(t); const a = await h.tab();
    const p = h.file('a.py', 'x = 0\n');
    await a.turn(edit(p, 'x = 0', 'x = 1'));
    fs.appendFileSync(p, '# 사용자\n');
    const set2 = await a.turn(edit(p, 'x = 1', 'x = 2'));
    await a.act('revert', p, set2);
    assert.strictEqual(h.read(p), 'x = 1\n# 사용자\n');
    assert.strictEqual(h.warned().length, 0, '그 턴 직후와 같으면 묻지 않는다');
    await a.act('unrevert', p, set2);
    assert.strictEqual(h.read(p), 'x = 2\n# 사용자\n');
});

test('2. 그 턴 뒤에 파일이 바뀌었으면 묻는다 — 취소하면 그대로, 강행하면 그 턴 전으로, 취소의 취소로 되찾는다', async (t) => {
    const h = setup(t); const a = await h.tab();
    const p = h.file('a.py', 'x = 0\n');
    const set = await a.turn(edit(p, 'x = 0', 'x = 1'));
    fs.appendFileSync(p, '# 사용자\n');
    await a.act('revert', p, set, []);
    assert.strictEqual(h.read(p), 'x = 1\n# 사용자\n', '묻고 답이 없으면 바꾸지 않는다');
    assert.strictEqual(h.warned().length, 1);
    assert.deepStrictEqual(h.warned()[0].items.slice(1), ['차이 보기', FORCE]);
    assert.strictEqual(a.last('modified_file_reverted'), undefined, '되돌리지 않았으면 카드도 바꾸지 않는다');
    assert.strictEqual(a.sock.of('user_reject_change').length, 0);
    await a.act('revert', p, set, [FORCE]);
    assert.strictEqual(h.read(p), 'x = 0\n');
    await a.act('unrevert', p, set);
    assert.strictEqual(h.read(p), 'x = 1\n# 사용자\n', '강행해도 되돌리기 직전 내용은 되찾을 수 있다');
});

test('3. 되돌린 뒤 사용자가 쓴 내용을 되돌리기 취소가 묻지 않고 덮지 않는다', async (t) => {
    const h = setup(t); const a = await h.tab();
    const p = h.file('a.py', 'x = 0\n');
    const set = await a.turn(edit(p, 'x = 0', 'x = 1'));
    await a.act('revert', p, set);
    fs.appendFileSync(p, '# 되돌린 뒤\n');
    await a.act('unrevert', p, set, []);
    assert.strictEqual(h.read(p), 'x = 0\n# 되돌린 뒤\n');
    await a.act('unrevert', p, set, [FORCE_UNDO]);
    assert.strictEqual(h.read(p), 'x = 1\n');
});

test('4. 다른 탭이 같은 파일을 고쳤으면 묻는다(ADR-0017의 의도)', async (t) => {
    const h = setup(t); const a = await h.tab(), b = await h.tab();
    const p = h.file('a.py', 'x = 0\n');
    const setA = await a.turn(edit(p, 'x = 0', 'x = 1'));
    await b.turn(edit(p, 'x = 1', 'x = 2'));
    await a.act('revert', p, setA, []);
    assert.strictEqual(h.read(p), 'x = 2\n');
    assert.strictEqual(h.warned().length, 1);
});

test('5. 새 대화(🔄)의 되돌리기는 이전 대화의 수정을 지우지 않는다', async (t) => {
    const h = setup(t); const a = await h.tab();
    const p = h.file('a.py', 'x = 0\n');
    await a.turn(edit(p, 'x = 0', 'x = 1'));
    await a.w.listener({ type: 'reset_chat' });
    await h.settle();
    a.sock.push('session_init', { config: {} });
    const set = await a.turn(edit(p, 'x = 1', 'x = 2'));
    await a.act('revert', p, set);
    assert.strictEqual(h.read(p), 'x = 1\n');
});

test('6. 원래 있던 빈 파일은 빈 파일로, 새로 만든 파일은 지워서 되돌린다', async (t) => {
    const h = setup(t); const a = await h.tab();
    const empty = h.file('empty.txt', ''), fresh = path.join(h.ws, 'new.txt');
    const set = await a.turn(['Write', { file_path: empty, content: 'x' }], ['Write', { file_path: fresh, content: 'y' }]);
    await a.act('revert', empty, set);
    await a.act('revert', fresh, set);
    assert.strictEqual(h.read(empty), '');
    assert.strictEqual(h.read(fresh), null);
    await a.act('unrevert', fresh, set);
    assert.strictEqual(h.read(fresh), 'y');
});

test('7. 한 턴에 같은 파일을 여러 번 고치면 카드의 diff는 턴 전체의 차이다', async (t) => {
    const h = setup(t); const a = await h.tab();
    const p = h.file('a.py', 'x = 0\ny = 0\n');
    await a.turn(edit(p, 'x = 0', 'x = 1'), edit(p, 'y = 0', 'y = 1'));
    const f = a.last('turn_changes').payload.files[0];
    assert.match(f.diff, /^-x = 0$/m); assert.match(f.diff, /^\+x = 1$/m);
    assert.match(f.diff, /^-y = 0$/m); assert.match(f.diff, /^\+y = 1$/m);
});

test('8. 턴이 도는 동안 사용자도 그 파일을 고쳤으면 묻는다', async (t) => {
    const h = setup(t); const a = await h.tab();
    const p = h.file('a.py', 'x = 0\ny = 0\n');
    await a.begin();
    await a.tool(...edit(p, 'x = 0', 'x = 1'));
    fs.appendFileSync(p, '# 턴 도중 사용자\n');
    await a.tool(...edit(p, 'y = 0', 'y = 1'));
    await a.finish([p]);
    const set = (a.last('turn_changes') || { payload: {} }).payload.set;
    await a.act('revert', p, set, []);
    assert.strictEqual(h.read(p), 'x = 1\ny = 1\n# 턴 도중 사용자\n');
    assert.strictEqual(h.warned().length, 1);
});

test('9. 저장하지 않은 편집이 있으면 묻는다', async (t) => {
    const h = setup(t); const a = await h.tab();
    const p = h.file('a.py', 'x = 0\n');
    const set = await a.turn(edit(p, 'x = 0', 'x = 1'));
    h.vscode.workspace.textDocuments = [{ uri: { fsPath: p }, isDirty: true, getText: () => 'x = 1\n# 저장 전\n', lineCount: 3 }];
    await a.act('revert', p, set, []);
    assert.strictEqual(h.read(p), 'x = 1\n');
    assert.strictEqual(h.warned().length, 1);
});

test('10. 끊겨서 중단된 턴도 고친 파일을 카드로 보낸다 — 중단 통지보다 먼저', async (t) => {
    const h = setup(t); const a = await h.tab();
    const p = h.file('a.py', 'x = 0\n');
    await a.begin();
    await a.tool(...edit(p, 'x = 0', 'x = 1'));
    a.sock.drop();
    await h.settle();
    const types = a.w.got.map((m) => (m.type === 'connection_state' ? `conn:${m.payload.connected}` : m.type));
    const tc = types.lastIndexOf('turn_changes');
    assert.ok(tc >= 0, '변경 묶음이 오지 않았다');
    assert.ok(tc < types.lastIndexOf('conn:false'));
    const { set, files } = a.last('turn_changes').payload;
    assert.match(files[0].diff, /\+x = 1/);
    await a.act('revert', p, set);
    assert.strictEqual(h.read(p), 'x = 0\n', '중단된 턴도 되돌릴 수 있다');
});

test('11. 고친 파일을 편집기에 자동으로 열지 않는다 — 사용자의 타이핑을 가로챈다', async (t) => {
    const h = setup(t); const a = await h.tab();
    const p = h.file('a.py', 'x = 0\n');
    await a.turn(edit(p, 'x = 0', 'x = 1'));
    assert.deepStrictEqual(h.shown, []);
});

test('12. 서버 피드백 — 같은 파일의 다른 턴이 아직 되돌려져 있으면 취소를 보내지 않는다', async (t) => {
    const h = setup(t); const a = await h.tab();
    const p = h.file('a.py', 'x = 0\n');
    const s1 = await a.turn(edit(p, 'x = 0', 'x = 1'));
    const s2 = await a.turn(edit(p, 'x = 1', 'x = 2'));
    await a.act('revert', p, s2);
    await a.act('revert', p, s1);
    assert.strictEqual(h.read(p), 'x = 0\n');
    assert.strictEqual(h.warned().length, 0, 'v2 → v1 → v0 차례로는 묻지 않는다');
    await a.act('unrevert', p, s1);
    assert.strictEqual(a.sock.of('user_unreject_change').length, 0, 's2는 아직 되돌려져 있다');
    await a.act('unrevert', p, s2);
    assert.strictEqual(a.sock.of('user_unreject_change').length, 1);
    assert.strictEqual(h.read(p), 'x = 2\n');
});

test('13. 다시 연 webview에는 살아 있는 변경 묶음의 목록이 리플레이보다 먼저 간다', async (t) => {
    const h = setup(t); const a = await h.tab();
    const p = h.file('a.py', 'x = 0\n');
    const set = await a.turn(edit(p, 'x = 0', 'x = 1'));
    a.w.got.length = 0;
    await a.w.listener({ type: 'webview_ready' });
    const types = a.w.got.map((m) => m.type);
    assert.ok(types.indexOf('change_sets') >= 0 && types.indexOf('change_sets') < types.indexOf('transcript_replay'));
    assert.deepStrictEqual(a.last('change_sets').payload.alive, [set]);
});

test('14. 끊긴 동안 되돌린 것을 다시 이어지면 서버에 알린다 — 다음 메시지보다 먼저, 한 번만', async (t) => {
    const h = setup(t); const a = await h.tab();
    const p = h.file('a.py', 'x = 0\n');
    await a.begin();
    await a.tool(...edit(p, 'x = 0', 'x = 1'));
    a.sock.drop();
    await h.settle();
    await a.act('revert', p, a.last('turn_changes').payload.set);
    assert.strictEqual(h.read(p), 'x = 0\n');
    const s2 = await a.reconnect();
    assert.deepStrictEqual(s2.of('user_reject_change').map((m) => m.payload.files), [[p]]);
    await a.w.listener({ type: 'user_message', prompt: '다음', mode: 'agent' });
    const order = s2.sent.map((m) => m.type);
    assert.ok(order.indexOf('user_reject_change') < order.indexOf('user_message'));
    s2.push('agent_complete', { response: '끝', modified_files: [], diffs: {} });
    s2.drop();
    const s3 = await a.reconnect();
    assert.strictEqual(s3.of('user_reject_change').length, 0, '모델에게 전한 것은 다시 보내지 않는다');
});

test('15. 보냈지만 다음 턴 전에 끊긴 피드백도 다시 보낸다 · 새 대화에서는 버린다', async (t) => {
    const h = setup(t); const a = await h.tab();
    const p = h.file('a.py', 'x = 0\n');
    const set = await a.turn(edit(p, 'x = 0', 'x = 1'));
    await a.act('revert', p, set);
    assert.strictEqual(a.sock.of('user_reject_change').length, 1);
    a.sock.drop();
    const s2 = await a.reconnect();
    assert.strictEqual(s2.of('user_reject_change').length, 1);
    s2.drop();
    await a.w.listener({ type: 'reset_chat' });
    const s3 = await a.reconnect();
    assert.strictEqual(s3.of('user_reject_change').length, 0);
});
