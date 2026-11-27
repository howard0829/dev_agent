/*
 * 대화 세션 관리자 — 실물 `SessionManager` + 실물 `ChatSession`(가짜 소켓) + 가짜 패널.
 * 설계: docs/design/multi-session-tabs.html §05(탭과 세션의 수명) · §06 · M3 · M10 · M12.
 *
 * 고정하는 것: 상한 10(11번째 거절 + 안내) · 끝내는 조건의 각 항(마지막 세션 · 다시 열 수 없는 대화 · 실행 중 · 보류한 추가 지시 ·
 * 복원 중) · 끝내는 절차의 순서(마지막 commit을 기다린 뒤 보관 · 잠금 해제 · 포인터 칸 비움 · 연결 종료) · 제어 세션 승계 ·
 * 모두 삭제 뒤 다른 세션의 통지(renewLease).
 * 음성 대조: `endBlocker`에서 각 항을 빼면 그 항의 테스트가 실패한다(실행 중 · 마지막 세션 · 다시 열 수 없음을 확인).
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
        c.stdout = new EventEmitter(); c.stderr = new EventEmitter();
        c.stdin = { write() {}, end() {} };
        c.kill = () => true;
        setImmediate(() => { c.emit('error', new Error('spawn 금지(테스트)')); c.emit('close', 1); });
        return c;
    },
    execFile(_f, _a, _o, cb) { (typeof _o === 'function' ? _o : cb)(new Error('금지')); },
};

function fakeWs() {
    const socks = [];
    class FakeWS {
        constructor(url, opts) {
            this.url = url; this.opts = opts; this.sent = []; this.closed = false; this.waiters = [];
            socks.push(this);
            setImmediate(() => this.onopen?.());
        }
        send(data) {
            const m = JSON.parse(data);
            this.sent.push(m);
            for (const w of this.waiters.filter((x) => x.type === m.type)) { this.waiters.splice(this.waiters.indexOf(w), 1); w.resolve(m); }
        }
        /** 그 종류의 프레임이 나갈 때까지 기다린다(이미 나갔으면 곧바로) — 틱 수를 세지 않는다(디스크 작업은 부하에 따라 길어진다). */
        until(type, ms = 20000) {
            const got = this.sent.find((m) => m.type === type);
            if (got) return Promise.resolve(got);
            return new Promise((resolve, reject) => {
                const timer = setTimeout(() => reject(new Error(`${type} 프레임이 ${ms}ms 안에 나가지 않았다`)), ms);
                this.waiters.push({ type, resolve: (m) => { clearTimeout(timer); resolve(m); } });
            });
        }
        close() { this.closed = true; }
        terminate() {}
        push(type, payload = {}) { this.onmessage?.({ data: JSON.stringify({ type, payload }) }); }
        drop(code = 1006) { this.onclose?.({ code }); }
        of(type) { return this.sent.filter((m) => m.type === type); }
    }
    return { FakeWS, socks };
}

const CAPS = { transcript: { sync: 1, restore: 1, auto_continue: true, chunk_bytes: 4096, max_restore_bytes: 1 << 20 } };
const LINE = '{"type":"user","n":1}';
const LB = Buffer.byteLength(LINE + '\n');
const flush = async (n = 3) => { for (let i = 0; i < n; i++) await new Promise((r) => setImmediate(r)); };

/** 패널 흉내 — 세션 키마다 열림/닫힘만 든다. 관리자에게 PanelHost 콜백을 낸다. */
function fakePanels(manager) {
    const open = new Set();
    const p = {
        revealed: [],
        hasPanel: (s) => open.has(s.key),
        isOpening: () => false,
        count: () => open.size,
        refresh() {},
        reveal(s) {
            p.revealed.push(s.key);
            if (!open.has(s.key)) { open.add(s.key); manager.onOpened(s); }
            return Promise.resolve();
        },
        close(s) { open.delete(s.key); },
        userCloses(s) { open.delete(s.key); manager.onClosed(s); },
    };
    return p;
}

function setup(t, opts = {}) {
    t.mock.method(console, 'log', () => {});
    const { FakeWS, socks } = fakeWs();
    const { mod, vscode } = loadTs('session/session-manager.ts', { ws: FakeWS, child_process: childProcess });
    vscode.__reset();
    vscode.window.setStatusBarMessage = () => ({ dispose() {} });
    vscode.window.tabGroups = { all: [], onDidChangeTabs: () => ({ dispose() {} }) };
    vscode.workspace.workspaceFolders = [{ uri: { fsPath: '/w' } }];
    vscode.workspace.textDocuments = [];
    vscode.ThemeIcon = class { constructor(id) { this.id = id; } };
    const { mod: barMod } = loadTs('providers/status-bar.ts');
    const { mod: storeMod } = loadTs('transcript/sdk-transcript-store.ts');
    const { mod: histMod } = loadTs('providers/prompt-history.ts');
    const { mod: tabsMod } = loadTs('session/open-tabs.ts');
    const root = opts.root || fs.mkdtempSync(path.join(os.tmpdir(), 'dp-mgr-'));
    const statusBar = new barMod.GtasStatusBar();
    const mem = opts.mem || new Map();
    const kv = { get: (k) => mem.get(k), update: (k, v) => { if (v === undefined) mem.delete(k); else mem.set(k, v); } };
    const settingsCalls = [];
    const settings = new Proxy({}, { get: (_o, name) => (...a) => settingsCalls.push([name, ...a]) });
    const transcript = { enabled: opts.transcriptEnabled !== false };
    let keyN = 0;
    const logs = [];
    const store = new storeMod.SdkTranscriptStore(root);
    const manager = new mod.SessionManager({
        env: {
            context: {}, wsUrl: 'ws://srv/ws', serverUrl: 'ws://srv', token: '',
            credentials: { get: () => '', all: () => ({}) }, effectiveSettings: { get: (_k, d) => d },
            log: (m) => logs.push(m), store, promptHistory: new histMod.PromptHistory(kv),
            workspace: '/w', pastedStorage: root, statusBar, clientVersion: '1.4.0',
            refreshPolicy: () => 'keep',
            transcriptSettings: () => ({ enabled: transcript.enabled, retentionDays: 30, maxTotalMb: 500, autoContinue: true }),
            multi: opts.multi !== false,
        },
        openTabs: new tabsMod.OpenTabs(kv, () => `t${++keyN}`),
        cap: opts.cap ?? 10,
        multi: opts.multi !== false,
        settings,
        updateNotifier: { handleSessionInit() {}, notifyTurnIdle() {} },
        runSkillAction() {}, showConversations() {}, openSettings() {},
    });
    const panels = fakePanels(manager);
    manager.setPanels(panels);
    t.after(() => { for (const s of manager.list()) s.dispose(); statusBar.dispose(); });
    /** 확장 종료(deactivate) — 모든 세션의 화면 저장 · 잠금 해제. 소켓·타이머도 정리한다(프로세스가 끝나는 것을 흉내). */
    const shutdown = async () => {
        await manager.shutdown();
        for (const s of manager.list()) s.dispose();
    };

    const sockOf = (s) => socks.find((k) => k.session === s);
    const bindSocks = (s, before) => { for (const k of socks.slice(before)) k.session = k.session || s; };
    const serverInit = async (s) => {
        const sock = sockOf(s);
        sock.push('session_init', { ...CAPS, config: {} });
        await flush();
        return sock;
    };
    const boot = async () => {
        await manager.startup();
        const c = manager.control();
        const before = socks.length;
        await manager.allowConnect();
        bindSocks(c, before);
        await serverInit(c);
        await panels.reveal(c);
        return c;
    };
    const newTab = async () => {
        const before = socks.length;
        const s = manager.newTab(manager.active());
        await flush();
        if (s) { bindSocks(s, before); await serverInit(s); }
        return s;
    };
    /** 그 탭에서 한 턴을 끝까지(전송 → 조각 → 완료 → commit). */
    const turn = async (s, prompt = '작업', { complete = true, commit = true } = {}) => {
        const sock = sockOf(s);
        const before = sock.of('user_message').length;
        await panels.reveal(s);
        const w = await webview(s);
        await w.listener({ type: 'user_message', prompt, mode: 'agent' });
        assert.strictEqual(sock.of('user_message').length, before + 1, '전제: 메시지가 나갔다');
        const n = s.transcriptSync.turnsSent();
        await s.transcriptSync.whenIdle();
        const sid = `4eea7587-12ec-4773-b17c-c5abfb1844${String(s.seq).padStart(2, '0')}`;
        sock.push('sdk_transcript_append', { id: `a${s.seq}-${n}`, session_id: sid, offset: (n - 1) * LB, next_offset: n * LB, lines: [LINE] });
        if (complete) sock.push('agent_complete', { response: '끝' });
        if (commit) {
            sock.push('sdk_transcript_commit', { client_turn: n, resume_session_id: sid, restorable: true,
                files: [{ session_id: sid, subpath: '', size: n * LB }] });
        }
        await s.transcriptSync.whenIdle();
        await flush();
        return w;
    };
    const webviews = new Map();
    const webview = async (s) => {
        if (webviews.has(s.key)) return webviews.get(s.key);
        const w = { got: [], listener: null, postMessage(m) { w.got.push(m); return Promise.resolve(true); },
            onDidReceiveMessage(fn) { w.listener = fn; return { dispose() {} }; } };
        w.sub = s.chatController.attach(w);
        await w.listener({ type: 'webview_ready' });
        webviews.set(s.key, w);
        return w;
    };
    const closeTab = async (s) => {
        const w = webviews.get(s.key);
        if (w) { w.sub.dispose(); webviews.delete(s.key); }
        panels.userCloses(s);
        await flush(6);
        await manager.whenClosed(s);
        await flush();
    };
    const meta = (id) => JSON.parse(fs.readFileSync(path.join(root, id, 'meta.json'), 'utf8'));
    return { manager, panels, socks, boot, newTab, turn, closeTab, webview, meta, kv, mem, settingsCalls, transcript, logs, sockOf, root,
        shutdown, bindSocks, serverInit };
}

test('상한 10 — 11번째 새 탭은 열지 않고 그 탭에 안내를 보낸다(대화에 남기지 않는다)', async (t) => {
    const h = setup(t);
    const c = await h.boot();
    const w = await h.webview(c);
    for (let i = 0; i < 9; i++) assert.ok(await h.newTab(), `${i + 2}번째는 열린다`);
    assert.strictEqual(h.manager.count(), 10);
    h.manager.onFocused(c);
    assert.strictEqual(await h.newTab(), undefined, '11번째는 열지 않는다');
    assert.strictEqual(h.manager.count(), 10);
    const notice = w.got.filter((m) => m.type === 'tab_notice');
    assert.strictEqual(notice.length, 1);
    assert.strictEqual(notice[0].payload.kind, 'cap');
    assert.ok(!c.chatController.exportScreen().closed.some((e) => e.type === 'tab_notice'), '버퍼에 남지 않는다');
});

test('보낸 턴이 없는 탭을 닫으면 곧바로 끝낸다 — 연결을 닫고 목록에서 뺀다', async (t) => {
    const h = setup(t);
    await h.boot();
    const b = await h.newTab();
    const sock = h.sockOf(b);
    await h.closeTab(b);
    assert.strictEqual(b.isDisposed(), true);
    assert.strictEqual(h.manager.count(), 1);
    assert.strictEqual(sock.closed, true, '서버 연결을 닫았다(서버는 자기 쪽 기록을 회수한다)');
    assert.deepStrictEqual(h.mem.get('gtas.chat.openTabs').tabs.map((e) => e.key), [h.manager.control().key], '열린 탭 목록에서 뺐다');
});

test('기록에서 다시 열 수 있는 대화는 마지막 commit 뒤 보관하고 끝낸다(절차 순서)', async (t) => {
    const h = setup(t);
    await h.boot();
    const b = await h.newTab();
    await h.turn(b, '로그인 토큰 만료 버그 수정');
    const id = b.transcriptSync.activeConversationId();
    assert.ok(id);
    assert.strictEqual(h.meta(id).state, 'active');
    await h.closeTab(b);
    assert.strictEqual(b.isDisposed(), true, h.logs.filter((l) => /탭|세션 기록/.test(l)).join('\n'));
    const m = h.meta(id);
    assert.strictEqual(m.state, 'closed');
    assert.strictEqual(m.closed_reason, 'archived', '보관한 새로고침과 같은 길(onRefresh keep)');
    assert.strictEqual(m.title, '로그인 토큰 만료 버그 수정');
    assert.ok(!fs.existsSync(path.join(h.root, id, 'lease.json')), '잠금을 풀었다');
    assert.ok(!h.mem.get('gtas.chat.openTabs').tabs.some((e) => e.conversation === id), '포인터 칸을 비웠다');
});

test('마지막 남은 세션은 탭을 닫아도 끝내지 않는다(M4 ①)', async (t) => {
    const h = setup(t);
    const c = await h.boot();
    await h.turn(c);
    await h.closeTab(c);
    assert.strictEqual(c.isDisposed(), false);
    assert.strictEqual(h.manager.count(), 1);
    assert.strictEqual(h.manager.isDetached(c), true, '분리 상태로 산다 — 다시 열면 같은 대화다');
    await h.panels.reveal(c);
    assert.strictEqual(h.manager.isDetached(c), false);
});

test('다시 열 수 없는 대화(기록 보존 꺼짐)는 탭을 닫아도 세션이 남는다(M4 ②)', async (t) => {
    const h = setup(t);
    await h.boot();
    const b = await h.newTab();
    await h.turn(b);
    h.transcript.enabled = false;
    await h.closeTab(b);
    assert.strictEqual(b.isDisposed(), false, '끝내면 영영 잃는다');
    assert.strictEqual(h.manager.count(), 2);
    assert.ok(h.logs.some((l) => /보존이 꺼져/.test(l)));
});

test('실행 중인 탭을 닫으면 턴이 끝난 뒤에 끝낸다', async (t) => {
    const h = setup(t);
    await h.boot();
    const b = await h.newTab();
    await h.turn(b, '긴 작업', { complete: false, commit: false });
    assert.strictEqual(b.isRunning(), true);
    await h.closeTab(b);
    assert.strictEqual(b.isDisposed(), false, '실행 중에는 끝내지 않는다');
    const sock = h.sockOf(b);
    const n = b.transcriptSync.turnsSent();
    const sid = `4eea7587-12ec-4773-b17c-c5abfb1844${String(b.seq).padStart(2, '0')}`;
    sock.push('agent_complete', { response: '끝' });
    sock.push('sdk_transcript_commit', { client_turn: n, resume_session_id: sid, restorable: true,
        files: [{ session_id: sid, subpath: '', size: n * LB }] });
    await flush(6);
    await h.manager.whenClosed(b);
    assert.strictEqual(b.isDisposed(), true, '턴이 끝나면 보관하고 끝낸다');
});

test('탭 없는 세션이 보류한 추가 지시를 새 턴으로 보내면 끝내지 않는다(C8 뒤의 판정)', async (t) => {
    const h = setup(t);
    await h.boot();
    const b = await h.newTab();
    const w = await h.turn(b, '첫 작업', { complete: false, commit: false });
    await w.listener({ type: 'user_steer', id: 'aaaaaaaa', prompt: '보안만 봐 줘' });
    await h.closeTab(b);
    const sock = h.sockOf(b);
    sock.push('steer_status', { id: 'aaaaaaaa', state: 'rejected', reason: 'turn_ending' });
    sock.push('agent_complete', { response: '끝' });
    await flush(6);
    assert.strictEqual(sock.of('user_message').length, 2, '확장이 보류분을 다음 메시지로 보냈다');
    assert.strictEqual(b.isRunning(), true);
    assert.strictEqual(b.isDisposed(), false, '새 턴이 도는 세션을 끝내면 지시를 잃는다');
});

test('제어 세션이 끝나면 다음으로 오래된 세션이 설정 패널을 맡는다', async (t) => {
    const h = setup(t);
    const c = await h.boot();
    const b = await h.newTab();
    assert.strictEqual(h.manager.control(), c);
    h.settingsCalls.length = 0;
    await h.closeTab(c);
    assert.strictEqual(c.isDisposed(), true);
    assert.strictEqual(h.manager.control(), b);
    assert.ok(h.settingsCalls.some(([n, v]) => n === 'setSkillsConnection' && v === true), '새 제어 세션의 연결 상태로 맞췄다');
});

test('제어 세션이 아닌 세션의 session_init은 같은 프로바이더 메타면 설정 패널에 넘기지 않는다(§10 #13)', async (t) => {
    const h = setup(t);
    const c = await h.boot();
    const providers = [{ id: 'vLLM', default_model: 'm' }];
    h.sockOf(c).push('session_init', { ...CAPS, config: { providers, default_provider: 'vLLM' } });
    await flush();
    const b = await h.newTab();
    h.settingsCalls.length = 0;
    h.sockOf(b).push('session_init', { ...CAPS, config: { providers, default_provider: 'vLLM' } });
    await flush();
    assert.ok(!h.settingsCalls.some(([n]) => n === 'setProvidersFromServer'), '새 탭을 열 때마다 모델 칸이 되돌아가면 안 된다');
    h.sockOf(c).push('session_init', { ...CAPS, config: { providers, default_provider: 'vLLM' } });
    await flush();
    assert.ok(h.settingsCalls.some(([n]) => n === 'setProvidersFromServer'), '제어 세션은 종전대로 매번 넘긴다');
});

test('모두 삭제 뒤 다른 세션은 곧바로 잠금을 다시 본다(C5)', async (t) => {
    const h = setup(t);
    await h.boot();
    const b = await h.newTab();
    await h.turn(b);
    assert.ok(b.transcriptSync.activeConversationId());
    await h.manager.deleteAll();
    await b.transcriptSync.whenIdle();
    assert.strictEqual(b.transcriptSync.activeConversationId(), null, '지워진 대화의 디스크 연결을 끊었다(30초를 기다리지 않는다)');
});

test('다중 탭이 꺼져 있으면 탭을 닫아도 세션은 그대로다(종전)', async (t) => {
    const h = setup(t, { multi: false, cap: 1 });
    const c = await h.boot();
    await h.turn(c);
    assert.strictEqual(h.manager.newTab(c), undefined, '꺼져 있으면 새 탭이 없다');
    await h.closeTab(c);
    assert.strictEqual(c.isDisposed(), false);
    assert.strictEqual(h.manager.isDetached(c), false);
});

// ── 기록(§06) ──

test('기록 목록 — 같은 창의 다른 탭이 쥔 대화는 "다른 창"이 아니라 "열림"이다(C3) · 지금 탭은 "이 탭"', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    await h.turn(a, 'A의 일');
    const b = await h.newTab();
    await h.turn(b, 'B의 일');
    const items = await h.manager.historyItems(a);
    const by = Object.fromEntries(items.map((i) => [i.title, i]));
    assert.strictEqual(by['A의 일'].status, 'here');
    assert.strictEqual(by['B의 일'].status, 'open');
    assert.strictEqual(by['A의 일'].deletable, false);
    assert.strictEqual(by['B의 일'].deletable, false);
    assert.ok(by['B의 일'].age >= 0 && by['B의 일'].age < 60000, '시각이 아니라 나이를 보낸다');
});

test('기록에서 열기 — 닫힌 대화를 새 탭에 복원한다(연결 전에 쥐고 첫 session_init이 복원을 올린다)', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    await h.turn(a, 'A의 일');
    const b = await h.newTab();
    await h.turn(b, '보관할 대화');
    const id = b.transcriptSync.activeConversationId();
    await h.closeTab(b);
    assert.strictEqual(b.isDisposed(), true);
    assert.strictEqual((await h.manager.historyItems(a)).find((i) => i.id === id).status, 'stored');

    const before = h.socks.length;
    const err = await h.manager.openConversation(id, a);
    assert.strictEqual(err, '');
    const c = h.manager.list().find((s) => s.transcriptSync.activeConversationId() === id);
    assert.ok(c && c !== a, '새 세션이 그 대화를 쥐었다');
    assert.strictEqual(c.conversationTitle(), '보관할 대화', '탭 제목이 대화 제목이다');
    assert.ok(h.panels.hasPanel(c), '탭을 열었다');
    await flush();
    const sock = h.socks[before];
    sock.session = c;
    sock.push('session_init', { ...CAPS, config: {} });
    await sock.until('sdk_transcript_restore_end');
    const begin = sock.of('sdk_transcript_restore_begin');
    assert.strictEqual(begin.length, 1, '첫 session_init이 복원을 올린다');
    assert.strictEqual(c.transcriptSync.isRestoring(), true, '복원 중에는 전송을 막는다');
    sock.push('sdk_transcript_restore_result', { id: begin[0].payload.id, ok: true });
    await c.transcriptSync.whenIdle();
    assert.strictEqual(c.transcriptSync.isRestoring(), false);
    assert.strictEqual(h.meta(id).state, 'active');
});

test('기록에서 열기 — 이미 열려 있으면 그 탭으로 간다(같은 대화는 한 탭에만, M12)', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    const b = await h.newTab();
    await h.turn(b, 'B의 일');
    const id = b.transcriptSync.activeConversationId();
    const n = h.manager.count();
    h.panels.revealed.length = 0;
    assert.strictEqual(await h.manager.openConversation(id, a), '');
    assert.strictEqual(h.manager.count(), n, '세션을 더 만들지 않는다');
    assert.deepStrictEqual(h.panels.revealed, [b.key]);
});

test('기록에서 열기 — 지금 탭이 빈 새 대화면 그 자리에서 전환한다(세션 리셋 + 재연결)', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    await h.turn(a, 'A의 일');
    const b = await h.newTab();
    await h.turn(b, '보관할 대화');
    const id = b.transcriptSync.activeConversationId();
    await h.closeTab(b);
    const c = await h.newTab();
    await h.webview(c);
    const n = h.manager.count();
    const sock = h.sockOf(c);
    assert.strictEqual(await h.manager.openConversation(id, c), '');
    assert.strictEqual(h.manager.count(), n, '빈 탭을 그대로 쓴다');
    assert.strictEqual(c.transcriptSync.activeConversationId(), id);
    assert.strictEqual(sock.of('session_reset').length, 1, '목록 전환과 같은 길 — 세션 리셋 뒤 재연결');
    assert.strictEqual(c.chatController.isSwitching(), true, '다음 session_init까지 전송을 막는다');
});

test('기록에서 열기 — 상한이면 열지 않고 안내한다 · 다른 창의 대화는 열지 않는다', async (t) => {
    const h = setup(t, { cap: 2 });
    const a = await h.boot();
    await h.turn(a, 'A의 일');
    const b = await h.newTab();
    await h.turn(b, '보관할 대화');
    const id = b.transcriptSync.activeConversationId();
    await h.closeTab(b);
    await h.turn(await h.newTab(), 'C의 일');
    const err = await h.manager.openConversation(id, a);
    assert.match(err, /2개까지/);
    const w = await h.webview(a);
    assert.ok(w.got.some((m) => m.type === 'tab_notice'));
});

test('이름 바꾸기 — 열린 대화는 그 세션의 큐로 쓰고 탭 제목도 바뀐다 · 삭제는 열린 대화를 거절한다', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    const b = await h.newTab();
    await h.turn(b, '옛 제목');
    const id = b.transcriptSync.activeConversationId();
    const wa = await h.webview(a);
    await h.manager.historyRename(a, id, '  새   제목 ');
    assert.strictEqual(h.meta(id).title, '새 제목');
    assert.strictEqual(b.conversationTitle(), '새 제목');
    await h.manager.historyDelete(a, id);
    const res = wa.got.filter((m) => m.type === 'history_result' && m.payload.op === 'delete');
    assert.strictEqual(res.length, 1);
    assert.strictEqual(res[0].payload.ok, false);
    assert.ok(fs.existsSync(path.join(h.root, id, 'meta.json')), '열린 대화를 지우면 그 탭의 저장이 조용히 멈춘다(C5)');
    assert.ok(wa.got.some((m) => m.type === 'history_changed'), '목록이 바뀌었다고 알린다');
});

test('삭제 — 보관된 대화는 지운다', async (t) => {
    const h = setup(t);
    await h.boot();
    const b = await h.newTab();
    await h.turn(b, '지울 대화');
    const id = b.transcriptSync.activeConversationId();
    await h.closeTab(b);
    const a = h.manager.control();
    const w = await h.webview(a);
    await h.manager.historyDelete(a, id);
    assert.ok(!fs.existsSync(path.join(h.root, id)));
    assert.ok(w.got.some((m) => m.type === 'history_result' && m.payload.ok));
});

// ── 재시작(§07) ──
// "재시작"은 deactivate(모든 세션의 화면 저장 · 잠금 해제) 뒤 같은 workspaceState · 같은 저장소 폴더로 관리자를 새로 띄운다.

test('재시작 — 탭마다 자기 대화를 되찾고, 탭을 닫았던(분리) 세션의 대화는 기록에 보관한다', async (t) => {
    const h1 = setup(t);
    const a = await h1.boot();
    await h1.turn(a, '탭 A의 일');
    const b = await h1.newTab();
    await h1.turn(b, '탭 B의 일');
    const c = await h1.newTab();
    await h1.turn(c, '탭 C의 일', { complete: false, commit: false });
    const idA = a.transcriptSync.activeConversationId();
    const idB = b.transcriptSync.activeConversationId();
    const idC = c.transcriptSync.activeConversationId();
    const keyA = a.key, keyB = b.key;
    await h1.closeTab(c);
    assert.strictEqual(c.isDisposed(), false, '전제: 실행 중이라 분리 상태로 살아 있다');
    assert.ok(h1.mem.get('gtas.chat.openTabs').tabs.find((e) => e.key === c.key).detached);
    await h1.shutdown();

    const h2 = setup(t, { mem: h1.mem, root: h1.root });
    await h2.manager.startup();
    const list = h2.manager.list();
    assert.deepStrictEqual(list.map((s) => s.key), [keyA, keyB], '열려 있던 탭만 되살린다(분리 세션은 끝낸다)');
    assert.deepStrictEqual(list.map((s) => s.transcriptSync.activeConversationId()), [idA, idB], '탭마다 자기 대화(M8 — 공유 포인터면 둘째 탭이 빈다)');
    assert.deepStrictEqual(list.map((s) => s.conversationTitle()), ['탭 A의 일', '탭 B의 일']);
    assert.ok(!list[1].chatController.isEmptyScreen(), '화면 사본을 되살렸다');
    const mc = h2.meta(idC);
    assert.strictEqual(mc.state, 'closed', '분리 세션의 대화는 닫힌 대화로 남긴다(active면 총량 정리가 건너뛴다)');
    assert.strictEqual(mc.closed_reason, 'archived');
    assert.strictEqual(mc.interrupted_by, '', '탭을 닫은 채 일하던 턴은 재시작으로 끊겼다 — 자동 이어가기 대상이 아니다(M5)');
    assert.strictEqual(h2.mem.get('gtas.transcript.activeConversation'), idA, '첫 탭의 대화는 옛 키에도 쓴다(구버전 호환)');
});

test('재시작 — 제어 세션만 곧바로 연결하고 나머지는 탭이 처음 보일 때 연결한다(M15)', async (t) => {
    const h1 = setup(t);
    const a = await h1.boot();
    await h1.turn(a, 'A');
    const b = await h1.newTab();
    await h1.turn(b, 'B');
    await h1.shutdown();

    const h2 = setup(t, { mem: h1.mem, root: h1.root });
    await h2.manager.startup();
    const [a2, b2] = h2.manager.list();
    await h2.manager.allowConnect();
    await flush();
    assert.strictEqual(h2.socks.length, 1, '연결은 제어 세션 하나');
    assert.strictEqual(a2.isDormant(), false);
    assert.strictEqual(b2.isDormant(), true, '휴면 — 기동 때 연결 10개 · 복원 10건이 한꺼번에 가지 않게');
    await h2.panels.reveal(b2);
    await flush();
    assert.strictEqual(h2.socks.length, 2, '탭이 보이면 연결한다');
    assert.strictEqual(b2.isDormant(), false);
});

test('이관 — 옛 키(v1.3.x)만 있으면 그 대화를 탭 하나로 되찾는다', async (t) => {
    const h1 = setup(t, { multi: false, cap: 1 });
    const a = await h1.boot();
    await h1.turn(a, '옛 버전의 대화');
    const id = a.transcriptSync.activeConversationId();
    await h1.shutdown();
    h1.mem.delete('gtas.chat.openTabs');
    assert.strictEqual(h1.mem.get('gtas.transcript.activeConversation'), id, '전제: 옛 키만 남았다');

    const h2 = setup(t, { mem: h1.mem, root: h1.root });
    await h2.manager.startup();
    assert.strictEqual(h2.manager.count(), 1);
    assert.strictEqual(h2.manager.control().transcriptSync.activeConversationId(), id);
    assert.strictEqual(h2.mem.get('gtas.chat.openTabs').tabs[0].conversation, id, '새 키로 옮겨 저장했다');
});

test('플래그를 껐다 — 열린 탭 목록의 첫 항목만 되살리고 나머지 대화는 기록에 남긴다(지우지 않는다, M16)', async (t) => {
    const h1 = setup(t);
    const a = await h1.boot();
    await h1.turn(a, 'A');
    const b = await h1.newTab();
    await h1.turn(b, 'B');
    const idA = a.transcriptSync.activeConversationId(), idB = b.transcriptSync.activeConversationId();
    await h1.shutdown();

    const h2 = setup(t, { mem: h1.mem, root: h1.root, multi: false, cap: 1 });
    await h2.manager.startup();
    assert.strictEqual(h2.manager.count(), 1);
    assert.strictEqual(h2.manager.control().transcriptSync.activeConversationId(), idA);
    assert.strictEqual(h2.meta(idB).state, 'closed');
    assert.ok(fs.existsSync(path.join(h2.root, idB, 'meta.json')), '지우지 않는다');
});

test('재시작 — 되찾을 것이 없는 항목은 버리되 세션은 언제나 하나 있다', async (t) => {
    const h = setup(t);
    h.mem.set('gtas.chat.openTabs', { v: 1, tabs: [
        { key: 'gone1', conversation: '99999999-9999-4999-8999-999999999999', detached: false },
        { key: 'gone2', conversation: null, detached: false },
    ] });
    await h.manager.startup();
    assert.strictEqual(h.manager.count(), 1, '연결은 언제나 하나 있다');
    assert.strictEqual(h.manager.control().key, 'gone1', '첫 항목의 키로 만든다(복원된 탭이 그 키로 짝지어진다)');
    assert.deepStrictEqual(h.mem.get('gtas.chat.openTabs').tabs.map((e) => e.key), ['gone1']);
});

test('재시작 — 다른 창이 쥔 대화는 되찾지 않는다(그 창의 것이다)', async (t) => {
    const h1 = setup(t);
    const a = await h1.boot();
    await h1.turn(a, 'A');
    const b = await h1.newTab();
    await h1.turn(b, '다른 창이 이어받은 대화');
    const idB = b.transcriptSync.activeConversationId();
    await h1.shutdown();
    const { mod: storeMod } = loadTs('transcript/sdk-transcript-store.ts');
    assert.ok(await new storeMod.SdkTranscriptStore(h1.root).acquireLease(idB, 'other-window-owner'), '전제: 다른 창이 잠금을 쥐었다');

    const h2 = setup(t, { mem: h1.mem, root: h1.root });
    await h2.manager.startup();
    assert.ok(!h2.manager.list().some((s) => s.transcriptSync.activeConversationId() === idB));
    assert.strictEqual(h2.meta(idB).state, 'active', '남의 대화를 닫지 않는다');
});
