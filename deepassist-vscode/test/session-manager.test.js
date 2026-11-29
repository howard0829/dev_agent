/*
 * 대화 세션 관리자 — 실물 `SessionManager` + 실물 `ChatSession`(가짜 소켓) + 가짜 패널.
 * 설계: docs/design/multi-session-tabs.html §05(탭과 세션의 수명) · §06 · M3 · M10 · M12.
 *
 * 고정하는 것: 상한 10(11번째 거절 + 안내) · 끝내는 조건의 각 항(마지막 세션 · 다시 열 수 없는 대화 · 실행 중 · 보류한 추가 지시 ·
 * 복원 중) · 끝내는 절차의 순서(마지막 commit을 기다린 뒤 보관 · 잠금 해제 · 포인터 칸 비움 · 연결 종료) · 제어 세션 승계 ·
 * 모두 삭제 뒤 다른 세션의 통지(renewLease) · 3차 검토(2026-11-27): 닫는 중 틈(대화를 비운 뒤에도 "닫는 중") · 승계는 끝내는 중이 아닌 세션 · 종료 중 연결 없음 ·
 * 재시작은 열린 탭이 분리 항목보다 우선 · 되돌린 끝내기 뒤 재판정(다섯 모두 수정 전 실패 확인) · 남은 추론 2건(2026-11-28): 🔄 뒤 재연결이 멈춘(· 거절된)
 * 분리 세션을 끝낸다 · 끝내는 절차 중에 다시 붙은 탭을 닫지 않는다 · 보관한 뒤의 복원 탭은 끝난 뒤 그 대화로 다시 연다(수정 전 실패 확인, 경계 둘은 변이로 확인).
 * 가짜 소켓의 `socks.failOpen`(열리지 않음) · `socks.failCode`(4401 거절)는 실제 WSClient의 재연결 백오프(1·2·4초)를 그대로 탄다.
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
            if (socks.failOpen) {
                const code = socks.failCode || 1006;
                setImmediate(() => { if (code === 1006) this.onerror?.(new Error('connect ECONNREFUSED')); this.onclose?.({ code }); });
                return;
            }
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
        mayHaveRestoredTab: () => false,
        reveal(s, opts = {}) {
            p.revealed.push(s.key);
            if (!open.has(s.key)) { open.add(s.key); manager.onOpened(s, !opts.preserveFocus); }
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
    const transcript = { enabled: opts.transcriptEnabled !== false, maxConversations: opts.maxConversations ?? 0 };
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
            transcriptSettings: () => ({ enabled: transcript.enabled, retentionDays: 30, maxTotalMb: 500, autoContinue: true,
                maxConversations: transcript.maxConversations }),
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
        shutdown, bindSocks, serverInit, vscode };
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

// ── 회귀(2026-11-27 검증에서 발견) — 탭을 닫아 둔 채 재시작 ──
// v1.3.x는 탭이 열려 있든 닫혀 있든 재시작 때 대화를 되찾았다(adopt). 탭을 닫으면 그 항목이 `detached`로 저장되는데, 기동이 분리 항목을
// 전부 버리면 탭을 하나만 쓰는 사용자의 대화가 재시작마다 기록으로 밀려난다. 설계 §07 "세션이 하나도 안 남으면 첫 항목으로 하나를 만든다".

test('재시작 — 탭을 닫아 둔 채 재시작해도 마지막 대화는 되찾는다(단일 탭 · v1.3.x와 같다)', async (t) => {
    const h1 = setup(t);
    const a = await h1.boot();
    await h1.turn(a, '닫아 둔 대화');
    const id = a.transcriptSync.activeConversationId();
    await h1.closeTab(a);
    assert.strictEqual(h1.mem.get('gtas.chat.openTabs').tabs[0].detached, true, '전제: 탭을 닫아 분리로 저장됐다');
    await h1.shutdown();

    const h2 = setup(t, { mem: h1.mem, root: h1.root });
    await h2.manager.startup();
    const c = h2.manager.control();
    assert.strictEqual(c.transcriptSync.activeConversationId(), id, '대화를 되찾는다');
    assert.strictEqual(c.conversationTitle(), '닫아 둔 대화');
    assert.ok(!c.chatController.isEmptyScreen(), '화면 사본도 되살린다');
    assert.strictEqual(h2.meta(id).state, 'active', '기록으로 보관하지 않는다');
    await h2.shutdown();

    const h3 = setup(t, { mem: h1.mem, root: h1.root });
    await h3.manager.startup();
    h3.manager.reconcileOrphans();
    await flush(6);
    assert.strictEqual(h3.manager.control().transcriptSync.activeConversationId(), id, '채팅을 열지 않고 다시 재시작해도 그대로다');
    await h3.panels.reveal(h3.manager.control());
    assert.strictEqual(h3.mem.get('gtas.chat.openTabs').tabs[0].detached, false, '탭을 열면 분리 표시가 풀려 저장된다');
});

test('재시작 — 분리 항목이 여럿이면 첫 항목만 되찾고 나머지는 기록에 보관한다', async (t) => {
    const h1 = setup(t);
    const a = await h1.boot();
    await h1.turn(a, 'A 대화', { complete: false, commit: false });
    const b = await h1.newTab();
    await h1.turn(b, 'B 대화', { complete: false, commit: false });
    const idA = a.transcriptSync.activeConversationId(), idB = b.transcriptSync.activeConversationId();
    await h1.closeTab(a);
    await h1.closeTab(b);
    assert.strictEqual(h1.manager.count(), 2, '전제: 둘 다 실행 중이라 분리로 살아 있다');
    await h1.shutdown();

    const h2 = setup(t, { mem: h1.mem, root: h1.root });
    await h2.manager.startup();
    assert.strictEqual(h2.manager.count(), 1);
    assert.strictEqual(h2.manager.control().transcriptSync.activeConversationId(), idA);
    assert.strictEqual(h2.meta(idB).state, 'closed');
    assert.strictEqual(h2.meta(idB).closed_reason, 'archived');
});

test('확장 종료 중에 온 탭 닫힘은 수명에 반영하지 않는다(종료가 탭을 닫은 것으로 읽히면 안 된다)', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    await h.turn(a, 'A');
    const b = await h.newTab();
    await h.turn(b, 'B');
    const idB = b.transcriptSync.activeConversationId();
    const closing = h.manager.shutdown();
    h.panels.userCloses(b);
    await closing;
    await flush(6);
    assert.strictEqual(h.meta(idB).state, 'active', '종료 중의 닫힘으로 대화를 보관하면 안 된다');
    assert.ok(!h.mem.get('gtas.chat.openTabs').tabs.some((e) => e.detached), '분리로 저장하면 다음 기동이 그 탭을 버린다');
});

/** 2026-11-27 UI 종단 실측에서 발견 — 서버는 턴 종료 통지 뒤에 commit을 보낸다. 직전 commit이 복원 불가였던 대화는 턴 종료 때의 판정에서 막히고,
 *  commit이 온 뒤 다시 판정하지 않으면 다른 계기가 올 때까지 남는다. 음성 대조: 관리자의 `commitReceived`가 판정을 부르지 않으면 실패한다. */
test('닫은 탭의 턴이 끝난 뒤 늦게 온 commit이 "다시 열 수 있음"으로 바꾸면 그때 끝낸다', async (t) => {
    const h = setup(t);
    await h.boot();
    const b = await h.newTab();
    const sock = h.sockOf(b);
    const sid = `4eea7587-12ec-4773-b17c-c5abfb1844${String(b.seq).padStart(2, '0')}`;
    await h.turn(b, '중지할 작업', { commit: false });
    sock.push('sdk_transcript_commit', { client_turn: 1, resume_session_id: sid, restorable: false,
        files: [{ session_id: sid, subpath: '', size: LB }] });
    await b.transcriptSync.whenIdle();
    await h.turn(b, '둘째 작업', { complete: false, commit: false });
    await h.closeTab(b);
    assert.strictEqual(b.isDisposed(), false, '전제: 실행 중이라 남는다');
    sock.push('agent_complete', { response: '끝' });
    await flush(8);
    await h.manager.whenClosed(b);
    assert.strictEqual(b.isDisposed(), false, '전제: 직전 commit이 복원 불가라 턴 종료 때의 판정은 막힌다');
    sock.push('sdk_transcript_commit', { client_turn: 2, resume_session_id: sid, restorable: true,
        files: [{ session_id: sid, subpath: '', size: 2 * LB }] });
    await flush(8);
    await h.manager.whenClosed(b);
    assert.strictEqual(b.isDisposed(), true, 'commit이 오면 다시 판정해 기록에 보관하고 끝낸다');
});

// ── 설계 대조 검토(2026-11-27)에서 확정된 결함 — 수정 전 코드에서 모두 실패한다 ──

test('B1 휴면 세션이 제어 세션을 물려받으면 곧바로 연결한다(제어 세션은 언제나 연결돼 있다)', async (t) => {
    const h1 = setup(t);
    const a = await h1.boot();
    await h1.turn(a, 'A');
    const b = await h1.newTab();
    await h1.turn(b, 'B');
    await h1.shutdown();

    const h2 = setup(t, { mem: h1.mem, root: h1.root });
    await h2.manager.startup();
    const [a2, b2] = h2.manager.list();
    const before = h2.socks.length;
    await h2.manager.allowConnect();
    h2.bindSocks(a2, before);
    await h2.panels.reveal(a2);
    const sockA = h2.sockOf(a2);
    sockA.push('session_init', { ...CAPS, config: {} });
    const begin = await sockA.until('sdk_transcript_restore_begin');
    sockA.push('sdk_transcript_restore_result', { id: begin.payload.id, ok: true });
    await a2.transcriptSync.whenIdle();
    assert.strictEqual(b2.isDormant(), true, '전제: B는 탭을 보지 않아 휴면이다');
    await h2.closeTab(a2);
    assert.strictEqual(a2.isDisposed(), true, '전제: A를 끝냈다');
    assert.strictEqual(h2.manager.control(), b2);
    await flush(4);
    assert.strictEqual(b2.isDormant(), false, '새 제어 세션은 연결한다 — 안 하면 설정 패널 · 기록 판정이 죽은 연결을 본다');
    assert.strictEqual(h2.socks.length, before + 2);
});

test('B1 제어 세션도 탭이 열리면 연결한다 · 재연결 버튼으로 붙은 세션은 휴면이 아니다', async (t) => {
    const h = setup(t);
    await h.manager.startup();
    h.manager.connectAllowed = true;
    const c = h.manager.control();
    assert.strictEqual(c.isDormant(), true);
    await h.panels.reveal(c);
    await flush(4);
    assert.strictEqual(c.isDormant(), false);

    const h2 = setup(t);
    await h2.manager.startup();
    const c2 = h2.manager.control();
    c2.manualReconnect();
    await flush(6);
    assert.strictEqual(c2.isConnected(), true);
    assert.strictEqual(c2.isDormant(), false, '연결된 세션을 휴면으로 보면 끝낼 때 마지막 commit을 기다리지 않는다');
});

test('B2 기록에서 새 탭으로 여는 도중 탭 목록이 바뀌어도 그 세션을 분리로 보지 않는다', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    await h.turn(a, 'A');
    const b = await h.newTab();
    await h.turn(b, '다시 열 대화');
    const id = b.transcriptSync.activeConversationId();
    await h.closeTab(b);
    const create = h.manager.create.bind(h.manager);
    h.manager.create = (k) => {
        const s = create(k);
        Promise.resolve().then(() => h.manager.reconcileOrphans());
        setImmediate(() => h.manager.reconcileOrphans());
        return s;
    };
    assert.strictEqual(await h.manager.openConversation(id, a), '');
    await flush(8);
    const c = h.manager.list().find((s) => s.transcriptSync.activeConversationId() === id);
    assert.ok(c && !c.isDisposed(), '그 대화를 쥔 세션이 살아 있다');
    assert.ok(h.panels.hasPanel(c), '탭이 열렸다');
    assert.strictEqual((await h.manager.historyItems(a)).find((i) => i.id === id).status, 'open', '죽은 세션의 잠금으로 "다른 창"이 되면 안 된다');
});

test('B3 전환 중이라 끝내지 못한 빈 세션은 session_init이 전환을 풀면 다시 판정해 끝낸다', async (t) => {
    const h = setup(t);
    await h.boot();
    const b = await h.newTab();
    b.chatController.setSwitching(true);
    await h.closeTab(b);
    assert.strictEqual(b.isDisposed(), false, '전제: 전환 중이라 끝내지 않는다');
    h.sockOf(b).push('session_init', { ...CAPS, config: {} });
    await flush(8);
    await h.manager.whenClosed(b);
    assert.strictEqual(b.isDisposed(), true, '연결 하나와 상한 한 칸을 쥔 채 남으면 안 된다');
});

test('B4 방금 연 빈 탭(session_init 전)에서 기록의 대화를 열 수 있다', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    const b = await h.newTab();
    await h.turn(b, '다시 열 대화');
    const id = b.transcriptSync.activeConversationId();
    await h.closeTab(b);
    const c = h.manager.newTab(a);
    await flush();
    assert.strictEqual(c.transcriptSync.hasServerCaps(), false, '전제: 소켓은 열렸지만 session_init을 받지 못했다');
    assert.strictEqual(await h.manager.openConversation(id, c), '', '서버 능력은 다른 세션이 받은 값으로 채운다');
    assert.strictEqual(c.transcriptSync.activeConversationId(), id);
});

test('B5 탭이 닫혀 있을 때 기록 명령은 탭을 열고 webview가 준비되면 패널을 띄운다', async (t) => {
    const h = setup(t);
    const c = await h.boot();
    await h.closeTab(c);
    await h.manager.showHistory();
    const w = await h.webview(c);
    assert.ok(w.got.some((m) => m.type === 'history_show'), '준비 전에 보낸 통지가 사라지면 명령을 두 번 눌러야 한다');
    const n = w.got.filter((m) => m.type === 'history_show').length;
    await w.listener({ type: 'webview_ready' });
    assert.strictEqual(w.got.filter((m) => m.type === 'history_show').length, n, '한 번만 — 다시 준비돼도 또 띄우지 않는다');
});

test('D4 키가 있는데 맞는 세션이 없는 복원 탭은 닫는다 — 키 없는 탭(v1.3.x)만 남은 세션 하나에 붙인다', async (t) => {
    const h = setup(t);
    await h.manager.startup();
    const c = h.manager.control();
    assert.strictEqual(h.manager.surfaceForRestored('no-such-key', () => false), undefined, '남의 대화가 그 탭 자리에 붙으면 안 된다');
    assert.strictEqual(h.manager.surfaceForRestored(undefined, () => false), c);
    assert.strictEqual(h.manager.surfaceForRestored(c.key, () => true), c);
});

test('D7 포커스 없이 열린 탭(승인 요청)은 활성 세션이 되지 않는다', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    const b = await h.newTab();
    await h.turn(b, 'B', { complete: false, commit: false });
    await h.closeTab(b);
    h.manager.onFocused(a);
    h.manager.needSurface(b);
    await flush(4);
    assert.ok(h.panels.hasPanel(b), '요청을 받은 세션의 탭은 연다');
    assert.strictEqual(h.manager.active(), a, 'gtas.stop · 컨텍스트 첨부가 엉뚱한 대화로 가면 안 된다');
});

test('R2 자동 재연결 정지 안내 — 같은 장애에 한 번, 다음 장애에는 다시 띄운다(앞 토스트가 닫히지 않았어도)', async (t) => {
    const h = setup(t);
    const { vscode } = loadTs('providers/status-bar.ts');
    const a = await h.boot();
    const b = await h.newTab();
    vscode.window.showWarningMessage = (text, ...items) => { vscode.__state.messages.push({ kind: 'warn', text, items }); return new Promise(() => {}); };
    const warns = () => vscode.__state.messages.filter((m) => m.kind === 'warn').length;
    a.isHalted = () => true;
    h.manager.reconnectHalted(a);
    b.isHalted = () => true;
    h.manager.reconnectHalted(b);
    assert.strictEqual(warns(), 1, '서버 하나가 내려갔는데 탭 수만큼 뜨면 안 된다');
    a.isHalted = () => false; b.isHalted = () => false;
    a.isHalted = () => true;
    h.manager.reconnectHalted(a);
    assert.strictEqual(warns(), 2, '새 장애는 다시 알린다');
});

test('R4 끝내는 절차의 마지막 정리에서 예외가 나도 죽은 세션이 목록에 남지 않는다', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    const b = await h.newTab();
    h.panels.close = () => { throw new Error('패널 닫기 실패'); };
    await h.closeTab(b);
    assert.strictEqual(b.isDisposed(), true);
    assert.deepStrictEqual(h.manager.list(), [a], '죽은 세션이 상한 한 칸과 제어 세션 자리를 차지하면 안 된다');
});

// ── 3차 독립 검토(2026-11-27) — 끝내는 절차의 틈 · 제어 세션 승계 · 재시작 우선순위 ──

const until = async (cond, ms = 3000, what = '조건') => {
    const t0 = Date.now();
    while (!cond()) {
        if (Date.now() - t0 > ms) throw new Error(`기다림 초과: ${what}`);
        await new Promise((r) => setTimeout(r, 5));
    }
};

/** §05 절차 1 · §04 "닫는 중 → 끝날 때까지 기다린 뒤 연다". `onRefresh('keep')`가 세션의 대화를 비운 뒤에도 그 대화는 닫는 중이다. */
test('끝내는 절차가 대화를 비운 뒤 · 잠금을 풀기 전에도 그 대화는 "닫는 중"이고, 열기는 끝나기를 기다린다', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    await h.turn(a, 'A 작업');
    const b = await h.newTab();
    await h.turn(b, 'B 작업');
    const id = b.transcriptSync.activeConversationId();
    const store = b.transcriptSync.deps.store;
    const orig = store.releaseLease.bind(store);
    let release, reached;
    const gate = new Promise((r) => { release = r; });
    const hit = new Promise((r) => { reached = r; });
    store.releaseLease = async (...args) => { if (args[0] === id) { reached(); await gate; } return orig(...args); };
    h.panels.userCloses(b);
    await hit;
    assert.strictEqual(b.transcriptSync.activeConversationId(), null, '전제: 대화를 비운 뒤');
    assert.strictEqual(h.manager.isClosing(b), true, '전제: 아직 닫는 중');
    const row = (await h.manager.historyItems(a)).find((x) => x.id === id);
    assert.strictEqual(row.status, 'closing', `"다른 창"이 아니라 닫는 중 — ${row.status} ${row.why}`);
    await h.manager.historyDelete(a, id);
    const del = (await h.webview(a)).got.filter((m) => m.type === 'history_result' && m.payload.op === 'delete').pop();
    assert.match(del.payload.error, /보관하는 중/, '지우기는 끝난 뒤에');
    const opening = h.manager.openConversation(id, a);
    setTimeout(release, 30);
    assert.strictEqual(await opening, '', '끝나기를 기다린 뒤 연다');
    assert.strictEqual(b.isDisposed(), true);
    assert.strictEqual(h.manager.list().length, 2, '기록에서 새 탭으로 다시 열었다');
});

/** §07 "종료 — 복원 대기 중단 → 화면 저장 → 잠금 해제". 종료가 시작된 뒤에는 새 연결을 열지 않는다. */
test('확장 종료가 시작되면 돌던 끝내는 절차가 제어 세션을 물려주더라도 휴면 세션을 연결하지 않는다', async (t) => {
    const h1 = setup(t);
    const a = await h1.boot();
    await h1.turn(a, 'A');
    const b = await h1.newTab();
    await h1.turn(b, 'B');
    await h1.shutdown();
    const h2 = setup(t, { mem: h1.mem, root: h1.root });
    await h2.manager.startup();
    const [a2, b2] = h2.manager.list();
    const before = h2.socks.length;
    await h2.manager.allowConnect();
    h2.bindSocks(a2, before);
    await h2.panels.reveal(a2);
    const sockA = h2.sockOf(a2);
    sockA.push('session_init', { ...CAPS, config: {} });
    const begin = await sockA.until('sdk_transcript_restore_begin');
    sockA.push('sdk_transcript_restore_result', { id: begin.payload.id, ok: true });
    await a2.transcriptSync.whenIdle();
    await h2.turn(a2, 'A2', { complete: true, commit: false });
    assert.strictEqual(b2.isDormant(), true, '전제: B는 휴면');
    h2.panels.userCloses(a2);
    await until(() => h2.manager.isClosing(a2), 2000, 'A가 commit을 기다리는 중');
    const n = h2.socks.length;
    await h2.manager.shutdown();
    await h2.manager.whenClosed(a2);
    await flush(6);
    assert.strictEqual(h2.socks.length, n, '종료가 시작된 뒤 새 연결을 열지 않는다');
    assert.strictEqual(b2.isDormant(), true);
});

/** M10 "가장 오래 살아 있는 세션" — 승계 때 끝내는 중인 세션을 고르지 않는다. 지정한 제어 세션은 끝날 때까지 바꾸지 않는다. */
test('재시작 뒤 탭을 모두 닫으면 — 끝내는 중인 휴면 세션은 제어 세션을 물려받지 않는다(연결은 남는 세션 하나만)', async (t) => {
    const h1 = setup(t);
    const a = await h1.boot();
    await h1.turn(a, 'A');
    const b = await h1.newTab();
    await h1.turn(b, 'B');
    const c = await h1.newTab();
    await h1.turn(c, 'C');
    await h1.shutdown();
    const h2 = setup(t, { mem: h1.mem, root: h1.root });
    await h2.manager.startup();
    const [a2, b2, c2] = h2.manager.list();
    const before = h2.socks.length;
    await h2.manager.allowConnect();
    h2.bindSocks(a2, before);
    await h2.panels.reveal(a2);
    const sockA = h2.sockOf(a2);
    sockA.push('session_init', { ...CAPS, config: {} });
    const begin = await sockA.until('sdk_transcript_restore_begin');
    sockA.push('sdk_transcript_restore_result', { id: begin.payload.id, ok: true });
    await a2.transcriptSync.whenIdle();
    await flush(4);
    assert.ok(b2.isDormant() && c2.isDormant(), '전제: B · C 휴면');
    const idB = b2.transcriptSync.activeConversationId();
    const store = a2.transcriptSync.deps.store;
    const origRead = store.read.bind(store);
    store.read = async (id) => { if (id === idB) await new Promise((r) => setTimeout(r, 150)); return origRead(id); };
    const n0 = h2.socks.length;
    let bConnectedWhileClosing = false;
    let stop = false;
    const watch = (async () => {
        while (!stop) {
            if (h2.manager.isClosing(b2) && !b2.isDormant()) bConnectedWhileClosing = true;
            await new Promise((r) => setTimeout(r, 2));
        }
    })();
    h2.panels.userCloses(a2);
    h2.manager.onClosed(b2);
    h2.manager.onClosed(c2);
    await until(() => a2.isDisposed() && b2.isDisposed(), 5000, 'A · B가 끝난다');
    await flush(6);
    stop = true;
    await watch;
    assert.strictEqual(bConnectedWhileClosing, false, '끝내는 중인 세션을 제어 세션으로 연결하지 않는다');
    assert.strictEqual(c2.isDisposed(), false, '마지막 세션은 남는다');
    assert.strictEqual(h2.manager.control(), c2);
    assert.strictEqual(c2.isDormant(), false, '남은 제어 세션은 연결한다');
    assert.strictEqual(h2.socks.length - n0, 1, '새 연결은 남는 세션 하나');
});

/** §07 "세션이 하나도 안 남으면 첫 항목(없으면 빈 세션)으로" — 열려 있던 탭이 닫아 둔 대화보다 우선이다. */
test('재시작 — 열려 있던 빈 탭이 있으면 닫아 둔(분리) 대화를 되살리지 않는다 · 빈 탭이 그 키로 짝지어진다', async (t) => {
    const h1 = setup(t);
    const a = await h1.boot();
    const b = await h1.newTab();
    await h1.turn(b, 'B 대화', { complete: false, commit: false });
    await h1.closeTab(b);
    assert.strictEqual(h1.manager.isDetached(b), true, '전제: B는 실행 중에 닫혀 분리');
    const keyA = a.key;
    const idB = b.transcriptSync.activeConversationId();
    await h1.shutdown();
    const h2 = setup(t, { mem: h1.mem, root: h1.root });
    await h2.manager.startup();
    assert.deepStrictEqual(h2.manager.list().map((s) => s.key), [keyA], '열려 있던 A만');
    assert.strictEqual(h2.manager.surfaceForRestored(keyA, () => false)?.key, keyA, 'VSCode가 복원한 A 탭이 짝을 찾는다');
    assert.notStrictEqual(h2.manager.list()[0].transcriptSync.activeConversationId(), idB, '닫아 둔 B 대화는 되살리지 않는다');
});

/** 되돌린 끝내기 — 그 세션이 끝나는 중이라 "마지막 남은 대화"로 막혔던 다른 분리 세션을 다시 본다(아니면 다른 계기까지 상한 한 칸을 쥔다). */
test('끝내기를 되돌리면 그동안 "마지막 남은 대화"로 막혔던 다른 분리 세션을 다시 본다', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    await h.turn(a, 'A 작업', { complete: true, commit: false });
    const b = await h.newTab();
    await h.turn(b, 'B 작업');
    h.panels.userCloses(a);
    await until(() => h.manager.isClosing(a), 2000, 'A가 commit을 기다리는 중');
    h.panels.userCloses(b);
    await until(() => h.logs.some((l) => /마지막 남은 대화/.test(l)), 2000, 'B가 막힌다');
    assert.strictEqual(b.isDisposed(), false, '전제: B는 막혔다');
    await h.panels.reveal(a);
    const sid = `4eea7587-12ec-4773-b17c-c5abfb1844${String(a.seq).padStart(2, '0')}`;
    h.sockOf(a).push('sdk_transcript_commit', { client_turn: 1, resume_session_id: sid, restorable: true,
        files: [{ session_id: sid, subpath: '', size: LB }] });
    assert.strictEqual(await h.manager.whenClosed(a), false, '전제: A는 탭이 다시 열려 되돌렸다');
    await until(() => b.isDisposed(), 3000, 'B를 다시 보고 끝낸다');
    assert.deepStrictEqual(h.manager.list(), [a]);
});

// ── 남은 추론 2건(2026-11-28) — 재연결이 멈춘 세션의 전환 표시 · 끝내는 절차 중에 다시 열린 탭 ──

/** 🔄(보관 정책)으로 새 대화를 시작한 뒤 탭을 닫았는데 서버에 다시 붙지 못한다 — 전환 표시는 다음 session_init만 내리므로 영영 남는다. */
async function refreshThenHalt(h, s) {
    const w = await h.webview(s);
    h.socks.failOpen = true;
    await w.listener({ type: 'reset_chat' });
    assert.strictEqual(s.chatController.isSwitching(), true, '전제: 전환 표시가 섰다');
}

test('§05 재연결이 멈춘 분리 세션은 끝낸다 — 🔄 뒤 재연결이 멈춰 전환 표시가 남아도(탭을 먼저 닫은 경우)', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    await h.turn(a, 'A 작업');
    const b = await h.newTab();
    await h.turn(b, 'B 작업');
    await refreshThenHalt(h, b);
    h.panels.userCloses(b);
    await until(() => b.isHalted(), 15000, '자동 재연결 정지');
    assert.strictEqual(b.chatController.isSwitching(), true, '전제: session_init이 오지 않아 전환 표시가 남았다');
    await until(() => b.isDisposed(), 5000, '재연결이 멈춘 분리 세션을 끝낸다');
    assert.deepStrictEqual(h.manager.list(), [a]);
});

test('§05 재연결이 멈춘 분리 세션은 끝낸다 — 재연결이 먼저 멈추고 탭을 나중에 닫은 경우', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    await h.turn(a, 'A 작업');
    const b = await h.newTab();
    await h.turn(b, 'B 작업');
    await refreshThenHalt(h, b);
    await until(() => b.isHalted(), 15000, '자동 재연결 정지');
    await h.closeTab(b);
    assert.strictEqual(b.isDisposed(), true, '닫은 탭의 멈춘 세션을 끝낸다');
});

/** 끝내는 절차를 화면 저장에서 붙잡는다(되돌릴 수 없는 단계 — 대화 보관 — 앞). */
function holdScreenSave(s) {
    let release, reached;
    const gate = new Promise((r) => { release = r; });
    const hit = new Promise((r) => { reached = r; });
    const sp = s.screenPersister;
    for (const m of ['flush', 'dispose']) {
        const orig = sp[m].bind(sp);
        let once = false;
        sp[m] = async (...args) => { if (!once) { once = true; reached(); await gate; } return orig(...args); };
    }
    return { hit, release };
}

test('끝내는 절차 중 VSCode가 그 탭을 다시 열면(닫은 탭 다시 열기) 끝내지 않는다 — 보낸 턴이 없는 세션', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    await h.turn(a, 'A 작업');
    const b = await h.newTab();
    assert.strictEqual(b.transcriptSync.turnsSent(), 0, '전제: 보낸 턴 없음');
    const hold = holdScreenSave(b);
    h.panels.userCloses(b);
    await hold.hit;
    assert.strictEqual(h.manager.isClosing(b), true, '전제: 끝내는 중');
    assert.strictEqual(h.manager.surfaceForRestored(b.key, () => false), b, '되돌릴 수 있는 단계 — 복원 탭을 그 세션에 붙인다');
    await h.panels.reveal(b);
    hold.release();
    assert.strictEqual(await h.manager.whenClosed(b), false, '다시 열린 탭이 있으면 끝내지 않는다');
    assert.strictEqual(b.isDisposed(), false);
    assert.strictEqual(h.panels.hasPanel(b), true, '다시 연 탭을 닫지 않는다');
    assert.strictEqual(h.manager.isDetached(b), false);
});

test('끝내는 절차 중 VSCode가 그 탭을 다시 열면 끝내지 않는다 — 다시 열 수 있는지 확인한 뒤에 열려도', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    await h.turn(a, 'A 작업');
    const b = await h.newTab();
    await h.turn(b, 'B 작업');
    const id = b.transcriptSync.activeConversationId();
    const hold = holdScreenSave(b);
    h.panels.userCloses(b);
    await hold.hit;
    await h.panels.reveal(b);
    hold.release();
    assert.strictEqual(await h.manager.whenClosed(b), false, '되돌린다');
    assert.strictEqual(b.isDisposed(), false);
    assert.strictEqual(b.transcriptSync.activeConversationId(), id, '대화를 보관하지 않았다 — 그대로 이어 쓴다');
    assert.strictEqual(h.panels.hasPanel(b), true);
});

test('대화를 보관한 뒤(되돌릴 수 없는 단계)에 복원된 탭은 죽어 가는 세션에 붙이지 않고, 끝난 뒤 그 대화를 기록에서 다시 연다', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    await h.turn(a, 'A 작업');
    const b = await h.newTab();
    await h.turn(b, 'B 작업');
    const id = b.transcriptSync.activeConversationId();
    const store = b.transcriptSync.deps.store;
    const orig = store.releaseLease.bind(store);
    let release, reached;
    const gate = new Promise((r) => { release = r; });
    const hit = new Promise((r) => { reached = r; });
    store.releaseLease = async (...args) => { if (args[0] === id) { reached(); await gate; } return orig(...args); };
    h.panels.userCloses(b);
    await hit;
    assert.strictEqual(b.transcriptSync.activeConversationId(), null, '전제: 대화를 보관했다');
    assert.strictEqual(h.manager.surfaceForRestored(b.key, () => false), undefined, '끝나는 세션에 붙이지 않는다');
    const reopening = h.manager.reopenEnding(b.key);
    assert.ok(reopening, '그 탭은 끝난 뒤 다시 연다');
    setTimeout(release, 20);
    await reopening;
    assert.strictEqual(b.isDisposed(), true);
    const holder = h.manager.list().find((s) => s.transcriptSync.activeConversationId() === id);
    assert.ok(holder && holder !== a, '그 대화를 새 탭에서 다시 열었다');
    assert.strictEqual(h.panels.hasPanel(holder), true);
});

test('서버가 접속을 거절한(close 4401) 분리 세션도 끝낸다 — 🔄 뒤 전환 표시가 남아도', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    await h.turn(a, 'A 작업');
    const b = await h.newTab();
    await h.turn(b, 'B 작업');
    h.socks.failCode = 4401;
    await refreshThenHalt(h, b);
    h.panels.userCloses(b);
    await until(() => b.wontReconnect(), 5000, '거절');
    assert.strictEqual(b.isHalted(), false, '전제: 재연결 정지가 아니라 거절이다');
    await until(() => b.isDisposed(), 5000, '거절된 분리 세션을 끝낸다');
});

test('경계 — 재연결을 아직 시도하는 중이면 전환 표시가 남은 분리 세션을 끝내지 않는다', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    await h.turn(a, 'A 작업');
    const b = await h.newTab();
    await h.turn(b, 'B 작업');
    await refreshThenHalt(h, b);
    h.panels.userCloses(b);
    await until(() => !b.isRefreshing(), 5000, '로컬 단계 끝');
    h.sockOf(a).push('session_init', { ...CAPS, config: {} });
    await until(() => h.logs.some((l) => /session_init을 기다린다/.test(l)), 5000, '제어 세션의 session_init이 다시 판정하고 전환 표시에 막힌다');
    assert.strictEqual(b.isHalted(), false, '전제: 아직 재연결 중');
    assert.strictEqual(h.manager.isClosing(b) || b.isDisposed(), false, '재연결 중에는 끝내지 않는다');
    h.socks.failOpen = false;
    await until(() => b.isHalted() || b.isConnected(), 15000, '재연결');
});

test('경계 — 🔄의 로컬 단계(마지막 commit 대기 · 보관)가 도는 동안에는 재연결이 멈춘 세션도 끝내지 않는다', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    await h.turn(a, 'A 작업');
    const b = await h.newTab();
    await h.turn(b, 'B 작업', { commit: false });
    h.socks.failOpen = true;
    h.sockOf(b).drop();
    await until(() => b.isHalted(), 15000, '먼저 재연결 정지');
    const w = await h.webview(b);
    await w.listener({ type: 'reset_chat' });
    assert.strictEqual(b.isRefreshing(), true, '전제: commit을 기다리는 로컬 단계');
    h.panels.userCloses(b);
    await until(() => h.manager.isClosing(b) || b.isDisposed() || h.logs.some((l) => /끝내지 않는다 — 복원·전환 중이다$/.test(l)), 3000, '판정');
    assert.strictEqual(b.isRefreshing(), true, '전제: 판정은 로컬 단계 중에 났다');
    assert.strictEqual(h.manager.isClosing(b) || b.isDisposed(), false, '로컬 단계 중에는 끝내지 않는다');
    await until(() => !b.isRefreshing(), 5000, '로컬 단계 끝');
    await until(() => b.isDisposed(), 15000, '다시 멈춘 뒤 끝낸다');
});

// ── 기록 개수 한도 · 보관 표시(ADR-0018) ──

test('기록 한도 — 대화가 기록에 처음 오르면(첫 턴이 끝나면) 보관하지 않은 오래된 닫힌 대화부터 지운다 · 열린 대화는 지우지 않는다', async (t) => {
    const h = setup(t, { maxConversations: 2 });
    const a = await h.boot();
    await h.turn(a, 'A');
    const b = await h.newTab();
    await h.turn(b, 'B');
    const idB = b.transcriptSync.activeConversationId();
    await h.closeTab(b);
    assert.strictEqual(b.isDisposed(), true, '전제: B는 기록에 보관됐다(닫힌 대화)');
    const c = await h.newTab();
    await h.turn(c, 'C');
    await until(() => h.logs.some((l) => /기록 한도\(보관 제외 2개\)를 넘어 오래된 대화 1개 삭제/.test(l)), 3000, '한도를 넘어 정리했다');
    assert.ok(!fs.existsSync(path.join(h.root, idB)), '가장 오래된 닫힌 대화(B)를 지웠다');
    assert.ok(fs.existsSync(path.join(h.root, a.transcriptSync.activeConversationId())), '열린 대화(A)는 더 오래됐어도 지우지 않는다');
    await h.turn(c, 'C 둘째');
    assert.ok(fs.existsSync(path.join(h.root, c.transcriptSync.activeConversationId())), '둘째 턴은 다시 정리하지 않는다(기록에 이미 있다)');
});

test('기록 한도 — 보관 표시한 대화는 한도 밖이다 · 보관은 그 대화를 쥔 세션의 큐로 · 갱신 시각을 바꾸지 않는다 · 목록에 보관 여부와 한도를 싣는다', async (t) => {
    const h = setup(t, { maxConversations: 1 });
    const a = await h.boot();
    await h.turn(a, 'A');
    const b = await h.newTab();
    await h.turn(b, 'B');
    const idB = b.transcriptSync.activeConversationId();
    const wa = await h.webview(a);
    const before = h.meta(idB).updated_at;
    await h.manager.historyKeep(a, idB, true);
    assert.strictEqual(h.meta(idB).kept, true);
    assert.strictEqual(h.meta(idB).updated_at, before, '보관 표시는 기록의 순서 · 나이를 바꾸지 않는다');
    assert.ok(wa.got.some((m) => m.type === 'history_result' && m.payload.op === 'keep' && m.payload.ok));
    await h.closeTab(b);
    const c = await h.newTab();
    await h.turn(c, 'C');
    await h.manager.pruneByCount();
    assert.ok(fs.existsSync(path.join(h.root, idB)), '보관한 대화는 한도를 넘어도 지우지 않는다');
    h.manager.historyRequest(a);
    await until(() => wa.got.some((m) => m.type === 'history_list'), 3000, '목록');
    const list = wa.got.filter((m) => m.type === 'history_list').pop();
    const row = list.payload.items.find((x) => x.id === idB);
    assert.strictEqual(row.kept, true);
    assert.deepStrictEqual(list.payload.limit, { used: 2, max: 1 }, '보관 제외 개수와 한도(열린 A · C는 세되 지우지 않는다)');
    await h.manager.historyKeep(a, idB, false);
    assert.strictEqual(h.meta(idB).kept, false);
    assert.ok(fs.existsSync(path.join(h.root, idB)), '보관을 해제해도 곧바로 지우지 않는다(다음 정리가 본다)');
    await h.manager.pruneByCount();
    assert.ok(!fs.existsSync(path.join(h.root, idB)), '다음 정리에서 한도를 넘은 오래된 닫힌 대화로 지운다');
});

test('기록 한도 0(다중 탭이 꺼진 기본값)이면 정리하지 않는다', async (t) => {
    const h = setup(t, { maxConversations: 0 });
    await h.boot();
    const b = await h.newTab();
    await h.turn(b, 'B');
    const idB = b.transcriptSync.activeConversationId();
    await h.closeTab(b);
    const c = await h.newTab();
    await h.turn(c, 'C');
    await h.manager.pruneByCount();
    assert.ok(fs.existsSync(path.join(h.root, idB)));
});

test('webview의 history_keep은 컨트롤러 → 세션 → 관리자로 간다(와이어로 나가지 않는다 · 버퍼에 남지 않는다)', async (t) => {
    const h = setup(t);
    const a = await h.boot();
    await h.turn(a, 'A');
    const id = a.transcriptSync.activeConversationId();
    const w = await h.webview(a);
    const sock = h.sockOf(a);
    const sent = sock.sent.length;
    await w.listener({ type: 'history_keep', id, kept: true });
    await until(() => h.meta(id).kept === true, 3000, '보관 표시');
    assert.ok(!sock.sent.slice(sent).some((m) => m.type === 'history_keep'), '서버로 보내지 않는다');
    await until(() => w.got.some((m) => m.type === 'history_result' && m.payload.op === 'keep'), 3000, '결과');
    const w2 = { got: [], listener: null, postMessage(m) { w2.got.push(m); return Promise.resolve(true); },
        onDidReceiveMessage(fn) { w2.listener = fn; return { dispose() {} }; } };
    a.chatController.attach(w2);
    await w2.listener({ type: 'webview_ready' });
    assert.ok(!w2.got.some((m) => /^history_/.test(String(m.type))), '다시 연 탭은 기록 패널 메시지를 재생하지 않는다');
});

test('Switch App은 서버가 앱을 보낼 때만 명령 팔레트에 있다', async (t) => {
    const h = setup(t);
    const c = await h.boot();
    const last = () => h.vscode.__state.calls.filter((x) => x.command === 'setContext' && x.args[0] === 'gtas.appsAvailable').pop();
    assert.deepStrictEqual(last() && last().args[1], false, '앱이 없는 서버(DeepAssist)에서는 숨긴다');
    h.sockOf(c).push('session_init', { ...CAPS, config: {}, apps: [{ id: 'a', name: 'A' }] });
    await flush();
    assert.strictEqual(last().args[1], true);
    const pkg = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'package.json'), 'utf8'));
    const item = pkg.contributes.menus.commandPalette.find((x) => x.command === 'gtas.switchApp');
    assert.strictEqual(item && item.when, 'gtas.appsAvailable');
});
