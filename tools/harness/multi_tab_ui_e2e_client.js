/*
 * 다중 대화 탭 UI 종단 실측 — 클라 쪽 구동기(`multi_tab_ui_e2e.py`가 띄운다).
 *
 * 실제인 것: 서버(상대편) · 확장의 `SessionManager` · `ChatSession` · `ChatPanelProvider` · `ChatGroupLock` · `GtasStatusBar` · `ChatController` ·
 *   `SdkTranscriptSync` · `ToolExecutor` · `WSClient`(실제 `ws`) · **실제 Chromium에 올린 실제 webview**(`index.html` · `main.js` · `history.js` ·
 *   `progress.js` — provider가 만든 HTML 그대로, CSP 포함). 조작은 webview 안의 실제 클릭 · 입력이다(＋ 새 탭 · 기록 · 중지 · 연결 상태).
 * 흉내인 것: VSCode 워크벤치(`Workbench` — 탭 그룹 · WebviewPanel · 잠금 명령 · 복원 탭 넘겨주기). `test/chat-group-lock.test.js`가 실측으로 적어 둔
 *   동작만 흉내 낸다(잠금 명령은 활성 그룹 또는 URI의 그룹 · dispose 뒤에 탭 목록이 따라온다 · 복원 탭은 처음 보일 때 넘겨준다).
 *   ⚠ 그래서 이 구동기는 **VSCode 자체를 재지 않는다** — `extension.ts`의 명령 등록 · 실제 탭 API · 실제 창 닫기는 `vscode_multi_tab_e2e.py`의 몫이다.
 * 결과는 한 줄에 하나씩 JSON으로 stdout에 낸다: {check, ok, detail} · {info, …} · {done}.
 */
const fs = require('node:fs');
const path = require('node:path');
const EXT = path.join(__dirname, '..', '..', 'deepassist-vscode');
const { loadTs } = require(path.join(EXT, 'test', 'helpers', 'load-ts'));

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, arr) => {
    if (a.startsWith('--')) acc.push([a.slice(2), arr[i + 1]]);
    return acc;
}, []));
let chromium;
try { ({ chromium } = require('playwright')); } catch (_) { ({ chromium } = require(args.playwright)); }
const URL = args.url;
const HEALTH = args.health;
const WORK = args.work;
const ONLY = new Set((args.only || '').split(',').filter(Boolean));
const want = (k) => ONLY.size === 0 || ONLY.has(k);
const WS_ROOT = path.join(WORK, 'workspace');
const STORE = path.join(WORK, 'transcripts');
const PAGES = path.join(WORK, 'pages');
fs.mkdirSync(path.join(WS_ROOT, 'src'), { recursive: true });
fs.mkdirSync(PAGES, { recursive: true });
for (let i = 0; i < 4; i++) fs.writeFileSync(path.join(WS_ROOT, 'src', `mod_${i}.py`), `# mod ${i}\nprint(${i})\n`);

const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
const check = (name, ok, detail = '') => out({ check: name, ok: !!ok, detail: String(detail).slice(0, 600) });
const info = (name, data) => out({ info: name, ...data });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function until(fn, ms, what) {
    const end = Date.now() + ms;
    let last;
    while (Date.now() < end) {
        try { last = await fn(); if (last) return last; } catch (_) { last = null; }
        await sleep(100);
    }
    throw new Error(`시간 초과(${ms}ms): ${what}`);
}
const health = async () => (await (await fetch(HEALTH)).json()).load || {};

process.env.HOME = WORK;
// ⚠ 스텁에 **새로 더하는** 속성은 번들을 올리기 전에 넣는다 — esbuild의 ESM 래퍼는 올릴 때 있던 키만 비춘다.
const stub = require(path.join(EXT, 'test', 'helpers', 'vscode-stub.js'));
stub.ViewColumn = { Active: -1, Beside: -2, One: 1, Two: 2, Three: 3 };
stub.ThemeIcon = class { constructor(id) { this.id = id; } };
const { mod: mgrMod, vscode } = loadTs('session/session-manager.ts');
const { mod: panelMod } = loadTs('providers/chat-panel.ts');
const { mod: barMod } = loadTs('providers/status-bar.ts');
const { mod: storeMod } = loadTs('transcript/sdk-transcript-store.ts');
const { mod: histMod } = loadTs('providers/prompt-history.ts');
const { mod: tabsMod } = loadTs('session/open-tabs.ts');

vscode.window.setStatusBarMessage = () => ({ dispose() {} });
vscode.workspace.workspaceFolders = [{ uri: { fsPath: WS_ROOT, scheme: 'file' } }];
vscode.workspace.textDocuments = [];
const RealUri = vscode.Uri;
vscode.Uri.file = (p) => Object.assign(new RealUri(p), { toString() { return `file://${p}`; } });
vscode.Uri.joinPath = (base, ...parts) => vscode.Uri.file(path.join(base.fsPath, ...parts));

let browser;
let pageSeq = 0;
const jsErrors = [];
const FOCUS = ['First', 'Second', 'Third', 'Fourth'];

/** VSCode 워크벤치 흉내 — 탭 그룹 · WebviewPanel · 잠금 명령. */
class Workbench {
    constructor() {
        this.groups = [];
        this.active = null;
        this.tabListeners = [];
        this.groupListeners = [];
        this.panels = [];
        this.commands = [];
        const sub = (arr) => (fn) => { arr.push(fn); return { dispose: () => { const i = arr.indexOf(fn); if (i >= 0) arr.splice(i, 1); } }; };
        const wb = this;
        vscode.window.tabGroups = {
            get all() { return wb.groups; },
            get activeTabGroup() { return wb.active; },
            onDidChangeTabs: sub(this.tabListeners),
            onDidChangeTabGroups: sub(this.groupListeners),
            async close(tabs) { await Promise.resolve(); for (const t of tabs) wb.removeTab(t); wb.fire(); return true; },
        };
        vscode.window.createWebviewPanel = (viewType, title, show, options) => this.createPanel(title, show, options);
        vscode.commands.executeCommand = async (command, ...a) => {
            this.commands.push(command.replace('workbench.action.', ''));
            if (command === 'workbench.action.lockEditorGroup') this.groupFor(a[0]).locked = true;
            if (command === 'workbench.action.unlockEditorGroup') this.groupFor(a[0]).locked = false;
            const m = /^workbench\.action\.focus(\w+)EditorGroup$/.exec(command);
            if (m && this.groups[FOCUS.indexOf(m[1])]) this.active = this.groups[FOCUS.indexOf(m[1])];
        };
    }

    groupFor(uri) {
        if (uri) return this.groups.find((g) => g.tabs.some((t) => t.input && t.input.uri && String(t.input.uri) === String(uri))) || this.active;
        return this.active;
    }

    fire() {
        for (const f of [...this.tabListeners]) f({});
        for (const f of [...this.groupListeners]) f({});
    }

    group(n) {
        while (this.groups.length < n) {
            const wb = this;
            const g = { tabs: [], activeTab: undefined, locked: false, get viewColumn() { return wb.groups.indexOf(g) + 1; } };
            this.groups.push(g);
        }
        return this.groups[n - 1];
    }

    addFile(col, name) {
        const g = this.group(col);
        const tab = { label: name, input: { uri: vscode.Uri.file(path.join(WS_ROOT, name)) }, group: g };
        g.tabs.push(tab);
        g.activeTab = tab;
        if (!this.active) this.active = g;
        this.fire();
        return tab;
    }

    removeTab(tab) {
        const g = tab.group;
        if (!g || !g.tabs.includes(tab)) return;
        g.tabs = g.tabs.filter((t) => t !== tab);
        if (g.activeTab === tab) g.activeTab = g.tabs[g.tabs.length - 1];
        if (g.tabs.length === 0 && this.groups.length > 1) {
            this.groups.splice(this.groups.indexOf(g), 1);
            if (this.active === g) this.active = this.groups[0];
        }
    }

    createPanel(title, show, _options, existingTab, state) {
        const wb = this;
        let col = show ? show.viewColumn : 1;
        if (col === vscode.ViewColumn.Beside) col = this.groups.length === 0 ? 1 : Math.min(this.groups.indexOf(this.active) + 2, 4);
        const g = existingTab ? existingTab.group : this.group(col);
        const tab = existingTab || { label: title, input: { viewType: 'mainThreadWebview-gtas.chatPanel' }, group: g };
        if (!existingTab) g.tabs.push(tab);
        const n = ++pageSeq;
        const p = {
            n, tab, state: state || null, disposed: false, active: false, visible: true, page: null, ready: null,
            vs: [], ds: [], listener: null, q: Promise.resolve(), _title: title, _html: '', iconPath: null,
            get title() { return this._title; },
            set title(v) { this._title = v; tab.label = v; },
            get viewColumn() { return wb.groups.includes(tab.group) ? tab.group.viewColumn : undefined; },
            onDidChangeViewState(fn) { p.vs.push(fn); return { dispose() { p.vs = p.vs.filter((x) => x !== fn); } }; },
            onDidDispose(fn) { p.ds.push(fn); return { dispose() {} }; },
            reveal(_c, preserveFocus) { if (!preserveFocus) wb.activate(p); else { tab.group.activeTab = tab; wb.fire(); } },
            dispose() { wb.closePanel(p); },
        };
        p.webview = {
            options: {}, cspSource: 'file:',
            asWebviewUri: (u) => ({ toString: () => `file://${u.fsPath}` }),
            get html() { return p._html; },
            set html(v) { p._html = v; p.ready = wb.loadPage(p, v); },
            postMessage(m) {
                if (p.disposed) return Promise.resolve(false);
                const c = JSON.parse(JSON.stringify(m));
                p.q = p.q.then(async () => { await p.ready; if (!p.disposed) await p.page.evaluate((x) => window.dispatchEvent(new MessageEvent('message', { data: x })), c); })
                    .catch((e) => { if (!p.disposed) jsErrors.push(`post#${n}: ${e.message}`); });
                return Promise.resolve(true);
            },
            onDidReceiveMessage(fn) { p.listener = fn; return { dispose() { if (p.listener === fn) p.listener = null; } }; },
        };
        this.panels.push(p);
        if (!existingTab) {
            if (!show || !show.preserveFocus) { this.active = g; g.activeTab = tab; p.active = true; } else if (!g.activeTab) g.activeTab = tab;
            if (!this.active) this.active = g;
            this.fire();
        }
        return p;
    }

    async loadPage(p, html) {
        const file = path.join(PAGES, `p${p.n}.html`);
        fs.writeFileSync(file, html);
        const page = await browser.newPage({ viewport: { width: 520, height: 820 } });
        p.page = page;
        page.on('pageerror', (e) => jsErrors.push(`page#${p.n}: ${String(e.message || e).slice(0, 300)}`));
        page.on('console', (m) => { if (m.type() === 'error') jsErrors.push(`console#${p.n}: ${m.text().slice(0, 300)}`); });
        await page.exposeFunction('__toExt', (m) => { if (p.listener && !p.disposed) return p.listener(m); });
        await page.exposeFunction('__saveState', (s) => { p.state = s; });
        await page.addInitScript((initial) => {
            let st = initial;
            window.acquireVsCodeApi = () => ({
                postMessage: (m) => window.__toExt(JSON.parse(JSON.stringify(m))),
                getState: () => st,
                setState: (v) => { st = v; window.__saveState(JSON.parse(JSON.stringify(v))); },
            });
        }, p.state);
        await page.goto('file://' + file);
    }

    activate(p) {
        const prev = this.panels.filter((x) => x.active && x !== p && !x.disposed);
        this.active = p.tab.group;
        p.tab.group.activeTab = p.tab;
        for (const x of prev) { x.active = false; for (const f of [...x.vs]) f({ webviewPanel: x }); }
        p.active = true;
        for (const f of [...p.vs]) f({ webviewPanel: p });
        this.fire();
    }

    /** 닫기 — 실측대로 dispose 통지가 먼저 오고 탭 목록은 그 뒤에 따라온다. */
    closePanel(p) {
        if (p.disposed) return;
        p.disposed = true;
        p.active = false;
        for (const f of [...p.ds]) f();
        setTimeout(() => { this.removeTab(p.tab); this.fire(); }, 30);
        if (p.page) p.page.close().catch(() => {});
    }

    live() { return this.panels.filter((p) => !p.disposed); }
    chatTabs() { return this.groups.flatMap((g) => g.tabs.filter((t) => t.input && t.input.viewType).map((t) => ({ label: t.label, col: g.viewColumn }))); }
    /** 재시작 때 VSCode가 되살릴 채팅 탭 — 제목 · 그룹 · webview 상태. */
    snapshot() {
        return this.groups.map((g) => ({ tabs: g.tabs.map((t) => {
            const p = this.live().find((x) => x.tab === t);
            return t.input.viewType ? { chat: true, label: t.label, state: p ? p.state : null, active: g.activeTab === t } : { chat: false, label: t.label };
        }) }));
    }
}

const mem = new Map();
const kv = { get: (k) => mem.get(k), update: (k, v) => { if (v === undefined) mem.delete(k); else mem.set(k, v); } };
const logs = [];

/** 확장 호스트 한 번의 수명 — 관리자 · 패널 provider · 상태바. */
function boot(wb) {
    const statusBar = new barMod.GtasStatusBar();
    const manager = new mgrMod.SessionManager({
        env: {
            context: {}, wsUrl: URL, serverUrl: URL, token: '',
            credentials: { get: () => '', all: () => ({}) }, effectiveSettings: { get: (_k, d) => d },
            log: (m) => logs.push(m), store: new storeMod.SdkTranscriptStore(STORE),
            promptHistory: new histMod.PromptHistory(kv),
            workspace: WS_ROOT, pastedStorage: WORK, statusBar, clientVersion: '1.4.0',
            refreshPolicy: () => 'keep',
            transcriptSettings: () => ({ enabled: true, retentionDays: 30, maxTotalMb: 500, autoContinue: true }),
            multi: true,
        },
        openTabs: new tabsMod.OpenTabs(kv, () => require('crypto').randomUUID()),
        cap: 10, multi: true,
        settings: new Proxy({}, { get: () => () => {} }),
        updateNotifier: { handleSessionInit() {}, notifyTurnIdle() {} },
        runSkillAction() {}, showConversations() {}, openSettings() {},
    });
    const provider = new panelMod.ChatPanelProvider({ extensionUri: vscode.Uri.file(EXT) }, manager, (m) => logs.push(m), true);
    manager.setPanels(provider);
    wb.tabListeners.push(() => manager.reconcileOrphans());
    manager.setIdentity({ employeeNo: 'H7777', userName: 'harness', department: 'qa', status: 'ok' });
    return { manager, provider, statusBar, wb };
}

const SNAP = () => ({
    users: Array.from(document.querySelectorAll('.message.user .message-content')).map((e) => e.textContent.trim()),
    answers: Array.from(document.querySelectorAll('.agent-seg')).map((e) => e.textContent.trim().slice(0, 80)),
    ends: Array.from(document.querySelectorAll('.turn-end')).map((e) => e.textContent.trim()),
    errors: Array.from(document.querySelectorAll('.message.error')).map((e) => e.textContent.trim().slice(0, 300)),
    running: document.getElementById('stop-btn').classList.contains('active'),
    connected: document.getElementById('status-dot').classList.contains('connected'),
    status: document.getElementById('status-text').textContent,
    offer: !document.getElementById('continue-offer').hidden,
    notice: document.getElementById('tab-notice').hidden ? '' : document.getElementById('tab-notice').textContent.trim(),
    buttons: [!document.getElementById('new-tab-btn').hidden, !document.getElementById('history-btn').hidden],
});
const snap = async (p) => { await p.ready; return p.page.evaluate(SNAP); };
const ready = (p, ms = 60000) => until(async () => { const s = await snap(p); return s.connected && s.status === '연결됨'; }, ms, `패널 #${p.n} 연결됨`);
const type = async (p, text) => { await p.page.fill('#prompt-input', text); await p.page.press('#prompt-input', 'Enter'); };
const turnDone = (p, before, ms = 120000) => until(async () => { const s = await snap(p); return s.ends.length > before && !s.running ? s : null; }, ms, `패널 #${p.n} 턴 종료`);
const panelWith = (wb, text, ms = 30000) => until(async () => {
    for (const p of wb.live()) { const s = await snap(p).catch(() => null); if (s && s.users.some((u) => u.includes(text))) return p; }
    return null;
}, ms, `"${text}"가 든 패널`);
const newPanel = (wb, known, ms = 30000) => until(() => wb.live().find((p) => !known.includes(p)) || null, ms, '새 패널');
function metaByTitle(prefix) {
    if (!fs.existsSync(STORE)) return null;
    for (const id of fs.readdirSync(STORE)) {
        try {
            const m = JSON.parse(fs.readFileSync(path.join(STORE, id, 'meta.json'), 'utf8'));
            if (String(m.title || '').startsWith(prefix)) return m;
        } catch (_) { /* uuid 폴더가 아닌 것 */ }
    }
    return null;
}
async function section(name, fn) {
    try { await fn(); } catch (e) { check(`${name} 실행`, false, (e && e.stack) || e); }
}

async function main() {
    browser = await chromium.launch({ args: ['--no-sandbox'] });
    let wb = new Workbench();
    wb.addFile(1, 'src/mod_0.py');
    let h = boot(wb);
    await h.manager.startup();
    let one;
    await section('U0', async () => {
        await h.manager.reveal(undefined, { preserveFocus: true });
        await h.manager.allowConnect();
        one = wb.live()[0];
        await ready(one);
        const s = await snap(one);
        check('U0 채팅이 열리고 연결된다(연결 하나)', (await health()).sessions === 1, JSON.stringify(await health()));
        check('U0 provider가 만든 HTML 그대로(CSP 포함) 스크립트 오류 없이 뜬다', jsErrors.length === 0, jsErrors.join(' | '));
        check('U0 헤더에 ＋ 새 탭 · 기록 버튼이 보인다', s.buttons[0] && s.buttons[1], JSON.stringify(s.buttons));
        check('U0 webview가 탭 키를 상태에 넣는다(재시작 짝짓기용)', !!one.state && one.state.tabKey === h.manager.control().key, JSON.stringify(one.state));
        check('U0 탭 제목은 "새 대화" · 상태바는 종전 문구', one.title === '새 대화' && h.statusBar.item.text === '$(hubot) DeepAssist', `${one.title} / ${h.statusBar.item.text}`);
        check('U0 포커스 없이 연 채팅은 그룹을 잠그지 않는다', !wb.groups.some((g) => g.locked), JSON.stringify(wb.commands));
    });

    if (want('U3')) await section('U3', async () => {
        wb.activate(one);
        await type(one, 'ONE 작업 [[T tools=1 id=ONE]]');
        const s1 = await turnDone(one, 0);
        check('U3 첫 턴 완료(실제 도구 실행 포함)', s1.answers.some((a) => a.includes('완료 ONE')) && s1.errors.length === 0, JSON.stringify(s1.errors));
        check('U3 탭 제목이 대화 제목이 된다(24자)', one.title.startsWith('ONE 작업') && one.title.length <= 24, one.title);
        one.dispose();
        await sleep(1500);
        check('U3 마지막 세션은 탭을 닫아도 연결을 유지한다', (await health()).sessions === 1 && h.manager.count() === 1, JSON.stringify(await health()));
        await h.manager.reveal();
        one = await panelWith(wb, 'ONE 작업');
        const s2 = await snap(one);
        check('U3 다시 열면 같은 대화가 한 번만 그려진다', s2.users.length === 1 && s2.answers.some((a) => a.includes('완료 ONE')) && s2.ends.length === 1, JSON.stringify(s2));
        check('U3 채팅 탭은 하나', wb.chatTabs().length === 1, JSON.stringify(wb.chatTabs()));
    });

    let two, three;
    if (want('U1')) await section('U1', async () => {
        wb.activate(one);
        await sleep(300);
        const locks0 = wb.commands.filter((c) => c === 'lockEditorGroup').length;
        let known = wb.live();
        await one.page.click('#new-tab-btn');
        two = await newPanel(wb, known);
        await ready(two);
        check('U1 ＋ 새 탭 클릭이 새 대화 탭을 연다(연결 둘 · 같은 그룹)', (await health()).sessions === 2 && two.viewColumn === one.viewColumn, `${JSON.stringify(await health())} col ${two.viewColumn}/${one.viewColumn}`);
        await type(two, 'TWO 작업 [[T tools=2 id=TWO chunks=60 delay=0.5]]');
        known = wb.live();
        await two.page.click('#new-tab-btn');
        three = await newPanel(wb, known);
        await ready(three);
        // THREE는 끊기 전에 끝난 턴을 하나 둔다 — 첫 턴 초입에 끊기면 서버에서 받은 기록이 없어 복원이 `empty`로 실패한다(종전 Phase 2 동작).
        await type(three, 'THREE 작업 [[T tools=1 id=THREEA]]');
        await turnDone(three, 0);
        await until(() => { const m = metaByTitle('THREE 작업'); return m && m.committed_turn >= 1; }, 20000, 'THREE 첫 commit');
        await type(three, 'THREE 둘째 [[T tools=2 id=THREE chunks=60 delay=0.5]]');
        wb.activate(one);
        const oneBefore = (await snap(one)).ends.length;
        await type(one, 'ONE 둘째 [[T tools=2 id=ONEB chunks=40 delay=0.5]]');
        await until(async () => (await health()).turns_active === 3, 15000, '세 턴 동시 실행');
        check('U1 상태바 합계 — 실행 중 3 · 탭 3 · 누르면 열린 대화 고르기', h.statusBar.item.text === '$(sync~spin) 실행 중 3 · 탭 3' && h.statusBar.item.command === 'gtas.showOpenChats',
            `${h.statusBar.item.text} / ${h.statusBar.item.command}`);
        check('U1 실행 중인 탭은 아이콘이 바뀐다', String(two.iconPath && two.iconPath.fsPath).endsWith('deepassist-icon-running.svg'), String(two.iconPath && two.iconPath.fsPath));

        wb.activate(two);
        await two.page.click('#stop-btn');
        const sTwo = await turnDone(two, 0, 30000);
        check('U1 중지한 탭은 중지로 끝난다', /중지/.test(sTwo.ends[sTwo.ends.length - 1] || ''), sTwo.ends.join(' / '));
        wb.activate(three);
        const sessThree = h.manager.byKey(three.state && three.state.tabKey);
        sessThree.wsClient.ws.terminate();
        await until(async () => (await snap(three)).ends.some((e) => /중단됨/.test(e)), 15000, 'THREE 끊김 표시');
        await ready(three, 90000);
        const sThree = await snap(three);
        // 끊긴 턴의 기록이 서버에서 오기 전에 끊겼으면 "마지막 턴은 복원되지 않았다" 안내가 뜬다(종전 Phase 2 동작) — 그 밖의 오류 카드는 없어야 한다.
        check('U1 연결이 끊긴 탭은 그 턴이 끊김으로 닫히고 스스로 다시 연결 · 복원된다', sThree.ends.some((e) => /중단됨/.test(e)) && sThree.connected
            && sThree.errors.every((e) => /context_partial_restore/.test(e)), JSON.stringify({ ends: sThree.ends, errors: sThree.errors }));
        const mid = await snap(one);
        check('U1 다른 탭의 중지 · 재연결 중에도 이 탭은 실행 중 · 연결됨', mid.running && mid.connected && mid.errors.length === 0, JSON.stringify({ r: mid.running, c: mid.connected, e: mid.errors }));
        const sOne = await turnDone(one, oneBefore, 120000);
        check('U1 나머지 탭의 답변이 끝까지 온다(중단 · 오류 없음)', sOne.answers.some((a) => a.includes('완료 ONEB')) && sOne.errors.length === 0 && !sOne.ends.slice(oneBefore).some((e) => /중단|중지/.test(e)),
            JSON.stringify({ ends: sOne.ends, errors: sOne.errors }));
        await until(async () => !(await snap(three)).running && (await health()).turns_active === 0, 120000, 'THREE 유휴');
        await sleep(500);
        check('U1 모두 끝나면 상태바는 유휴 — DeepAssist · 탭 3', h.statusBar.item.text === '$(hubot) DeepAssist · 탭 3', h.statusBar.item.text);
        check('U1 탭이 셋이 돼도 그룹을 다시 잠그지 않는다(그룹마다 한 번)', wb.commands.filter((c) => c === 'lockEditorGroup').length === locks0 && one.tab.group.locked, JSON.stringify(wb.commands));
    });

    if (want('U2') && two) await section('U2', async () => {
        wb.activate(two);
        await type(two, 'TWO 둘째 [[T tools=2 id=TWOB chunks=30 delay=0.5]]');
        await until(async () => (await snap(two)).running, 15000, 'TWO 실행 중');
        two.dispose();
        await sleep(1200);
        const h1 = await health();
        check('U2 닫은 탭의 턴은 계속 돈다 — 상태바 실행 중 1 · 탭 3', h.statusBar.item.text === '$(sync~spin) 실행 중 1 · 탭 3' && h1.sessions === 3 && h1.turns_active === 1, `${h.statusBar.item.text} ${JSON.stringify(h1)}`);
        check('U2 채팅 탭 하나를 닫아도 그룹은 잠긴 채다(#18)', one.tab.group.locked && !logs.some((l) => l.includes('해제 보류')), JSON.stringify(wb.commands));
        await until(async () => (await health()).sessions === 2, 90000, '턴이 끝난 뒤 세션 종료');
        const m = metaByTitle('TWO 작업');
        check('U2 턴이 끝나면 대화를 기록에 보관하고 연결을 닫는다', !!m && m.state === 'closed' && m.closed_reason === 'archived' && m.completed_turn === m.turns_sent && m.committed_turn === m.turns_sent,
            JSON.stringify(m && { state: m.state, why: m.closed_reason, turns: m.turns_sent, completed: m.completed_turn, committed: m.committed_turn }));
        const sidBefore = m && m.main_session_id;
        check('U2 상태바 — DeepAssist · 탭 2', h.statusBar.item.text === '$(hubot) DeepAssist · 탭 2', h.statusBar.item.text);

        wb.activate(one);
        await one.page.click('#history-btn');
        const rows = await until(async () => {
            const r = await one.page.evaluate(() => Array.from(document.querySelectorAll('.hist-row')).map((x) => ({
                title: x.querySelector('.hist-title') ? x.querySelector('.hist-title').textContent : '',
                badges: Array.from(x.querySelectorAll('.hist-badge')).map((b) => b.textContent),
            })));
            return r.length >= 3 ? r : null;
        }, 15000, '기록 목록');
        const by = (p) => rows.find((r) => r.title.startsWith(p));
        check('U2 기록 패널 — 이 탭 · 열림 · 보관됨이 갈린다', by('ONE 작업') && by('ONE 작업').badges.includes('이 탭') && by('THREE 작업') && by('THREE 작업').badges.includes('열림')
            && by('TWO 작업') && by('TWO 작업').badges.length === 0, JSON.stringify(rows));
        await one.page.screenshot({ path: path.join(WORK, 'U2-history.png') }).catch(() => {});
        const known = wb.live();
        await one.page.locator('.hist-row', { hasText: 'TWO 작업' }).locator('.hist-main').click();
        const two2 = await newPanel(wb, known);
        await ready(two2, 90000);
        const s = await snap(two2);
        check('U2 기록에서 다시 열면 화면이 돌아온다(두 턴 모두 · 오류 카드 없음)', s.users.some((u) => u.includes('TWO 작업')) && s.users.some((u) => u.includes('TWO 둘째'))
            && s.answers.some((a) => a.includes('완료 TWOB')) && s.errors.length === 0, JSON.stringify({ users: s.users, errors: s.errors }));
        check('U2 다시 연 탭의 제목 · 세션 수 · 같은 그룹', two2.title.startsWith('TWO 작업') && (await health()).sessions === 3 && two2.viewColumn === one.viewColumn, `${two2.title} ${JSON.stringify(await health())}`);
        const b2 = s.ends.length;
        wb.activate(two2);
        await type(two2, 'TWO 셋째 [[T tools=1 id=TWOC]]');
        const s3 = await turnDone(two2, b2);
        const m2 = metaByTitle('TWO 작업');
        check('U2 다시 연 대화의 다음 턴 — 같은 SDK 세션(맥락이 돌아왔다)', s3.answers.some((a) => a.includes('완료 TWOC')) && s3.errors.length === 0 && m2.main_session_id === sidBefore && m2.state === 'active',
            JSON.stringify({ errors: s3.errors, before: sidBefore, after: m2.main_session_id, state: m2.state }));
        await one.page.click('#history-btn');
        const again = await until(async () => {
            const r = await one.page.evaluate(() => Array.from(document.querySelectorAll('.hist-row')).map((x) => `${x.querySelector('.hist-title').textContent.slice(0, 6)}:${Array.from(x.querySelectorAll('.hist-badge')).map((b) => b.textContent).join('+')}`));
            return r.some((x) => x.startsWith('TWO 작업:열림')) ? r : null;
        }, 10000, '기록 갱신').catch(() => null);
        check('U2 다시 연 대화는 기록에서 "열림"으로 바뀐다', !!again, JSON.stringify(again));
        await one.page.click('.hist-close');
        two = two2;
    });

    if (want('U5') && three) await section('U5', async () => {
        const g = one.tab.group;
        wb.addFile(g.viewColumn, 'src/mod_1.py');
        three.dispose();
        await until(async () => (await health()).sessions === 2, 30000, 'THREE 종료');
        await sleep(300);
        check('U5 채팅 탭이 남아 있으면 잠금을 유지한다', g.locked && !wb.commands.includes('unlockEditorGroup'), JSON.stringify(wb.commands));
        two.dispose();
        await until(async () => (await health()).sessions === 1, 30000, 'TWO 종료');
        one.dispose();
        await until(() => !g.locked, 10000, '잠금 해제').catch(() => {});
        check('U5 마지막 채팅 탭이 떠나면 그룹을 푼다(#18) · 해제 보류 없음', !g.locked && wb.commands.includes('unlockEditorGroup') && !logs.some((l) => l.includes('해제 보류')),
            `${JSON.stringify(wb.commands)} ${logs.filter((l) => l.includes('잠금')).join(' / ')}`);
        check('U5 마지막 세션은 남는다(연결 하나)', (await health()).sessions === 1 && h.manager.count() === 1, JSON.stringify(await health()));
        const m3 = metaByTitle('THREE 작업');
        check('U5 닫은 탭의 대화는 기록에 보관됐다', !!m3 && m3.state === 'closed' && m3.closed_reason === 'archived', JSON.stringify(m3 && [m3.state, m3.closed_reason]));
        await h.manager.reveal();
        await sleep(500);
    });

    if (want('U6')) await section('U6', async () => {
        let cur = wb.live()[wb.live().length - 1];
        await ready(cur);
        let guard = 0;
        while ((await health()).sessions < 10 && guard++ < 12) {
            const known = wb.live();
            await cur.page.click('#new-tab-btn');
            cur = await newPanel(wb, known);
            await ready(cur);
        }
        check('U6 대화 탭을 10개까지 연다', (await health()).sessions === 10 && wb.chatTabs().length === 10, JSON.stringify(await health()));
        const before = wb.live().length;
        await cur.page.click('#new-tab-btn');
        await sleep(1500);
        const sN = await snap(cur);
        check('U6 11번째는 열지 않고 그 탭에 안내한다', /10개까지/.test(sN.notice) && wb.live().length === before && (await health()).sessions === 10, sN.notice);
        await cur.page.screenshot({ path: path.join(WORK, 'U6-cap.png') }).catch(() => {});
        await cur.page.click('#tab-notice-x');
        const live = [];
        for (const p of wb.live()) live.push({ p, ends: (await snap(p)).ends.length });
        const t0 = Date.now();
        await Promise.all(live.map(({ p }, i) => type(p, `LOAD${i} 부하 [[T tools=3 id=LOAD${i} chunks=20 delay=0.15]]`)));
        const results = await Promise.all(live.map(({ p, ends }) => turnDone(p, ends, 240000).catch((e) => ({ timeout: String(e) }))));
        const elapsed = Date.now() - t0;
        const bad = results.map((r, i) => ({ i, ok: !r.timeout && r.answers.some((a) => a.includes(`완료 LOAD${i}`)) && r.errors.length === 0 && r.connected, r })).filter((x) => !x.ok);
        check(`U6 탭 ${live.length}개 동시 턴(도구 3회씩)이 모두 끝난다 — 섞임 · 끊김 · 오류 없음`, live.length === 10 && bad.length === 0, `${elapsed}ms · 실패 ${bad.length} ${JSON.stringify(bad.slice(0, 2)).slice(0, 300)}`);
        const hp = await health();
        check('U6 서버가 본 동시 턴 최고치 10', hp.turns_peak >= 10, JSON.stringify(hp));
        info('U6', { elapsed_ms: elapsed, rss_mb: Math.round(process.memoryUsage().rss / 1048576), health: hp });
    });

    if (want('U4')) await section('U4', async () => {
        const visible = wb.live().find((p) => p.tab.group.activeTab === p.tab) || wb.live()[wb.live().length - 1];
        wb.activate(visible);
        const pre = await snap(visible);
        await type(visible, 'LONG 재시작 [[T tools=1 id=LONG chunks=120 delay=1]]');
        await until(async () => (await snap(visible)).answers.length > pre.answers.length, 30000, 'LONG 답변 시작');
        await sleep(1000);
        const before = wb.chatTabs();
        const shot = wb.snapshot();
        const t0 = Date.now();
        await Promise.race([h.manager.shutdown(), sleep(4000)]);
        const ms = Date.now() - t0;
        check('U7 턴 도중 종료 — 화면 저장 · 잠금 해제가 4초 예산 안에 끝난다(세션 10개)', ms < 4000, `${ms}ms`);
        for (const s of h.manager.list()) s.dispose();
        h.statusBar.dispose();
        for (const p of wb.live()) { p.disposed = true; if (p.page) await p.page.close().catch(() => {}); }
        await until(async () => (await health()).sessions === 0, 20000, '서버 연결 0').catch(() => {});

        // 다시 연다 — VSCode는 탭(제목 · webview 상태)을 되살리고, provider에는 보이는 탭만 넘겨준다.
        wb = new Workbench();
        const restored = [];
        shot.forEach((g, gi) => g.tabs.forEach((t) => {
            if (!t.chat) { wb.addFile(gi + 1, t.label); return; }
            const grp = wb.group(gi + 1);
            const tab = { label: t.label, input: { viewType: 'mainThreadWebview-gtas.chatPanel' }, group: grp };
            grp.tabs.push(tab);
            if (t.active) grp.activeTab = tab;
            restored.push({ tab, state: t.state, label: t.label, active: t.active });
        }));
        wb.active = wb.groups[wb.groups.length - 1];
        h = boot(wb);
        await h.manager.startup();
        const give = async (r) => {
            const p = wb.createPanel(r.label, null, null, r.tab, r.state);
            await h.provider.deserializeWebviewPanel(p, r.state);
            return p;
        };
        const vis = restored.find((r) => r.active);
        const pVis = await give(vis);
        await h.manager.allowConnect();
        await sleep(2500);
        check('U4 다시 열어도 채팅 탭 수 · 제목이 그대로다(#20)', JSON.stringify(wb.chatTabs()) === JSON.stringify(before), `전 ${JSON.stringify(before.map((t) => t.label))} / 후 ${JSON.stringify(wb.chatTabs().map((t) => t.label))}`);
        const h0 = await health();
        check('U4 기동 때 전부 연결하지 않는다 — 제어 세션과 보이는 탭만(M15)', h0.sessions >= 1 && h0.sessions <= 2 && h.manager.count() === 10, JSON.stringify(h0));
        await ready(pVis, 90000);
        const sv = await snap(pVis);
        check('U7 다시 열면 닫을 때 돌던 턴의 화면 사본이 있고 중단으로 닫혀 있다', sv.users.some((u) => u.includes('LONG 재시작')) && sv.ends.some((e) => /중단/.test(e)) && !sv.running,
            JSON.stringify({ users: sv.users.slice(-2), ends: sv.ends.slice(-2) }));
        const partial = sv.errors.length === 1 && /context_partial_restore/.test(sv.errors[0]);
        check('U7 재시작으로 끊긴 턴은 자동으로 이어가지 않는다(M5) — 제안 또는 "마지막 턴은 복원되지 않았다" 안내만', !sv.users.some((u) => /이어서 진행/.test(u))
            && (sv.offer ? sv.errors.length === 0 : partial), JSON.stringify({ offer: sv.offer, errors: sv.errors }));

        const hidden = restored.filter((r) => !r.active && /^LOAD\d/.test(r.label)).slice(0, 3);
        const shown = [];
        for (const r of hidden) {
            const p = await give(r);
            wb.activate(p);
            await ready(p, 90000);
            const s = await snap(p);
            const id = r.label.split(' ')[0];
            check(`U4 가려 둔 탭 "${id}"을 누르면 자기 대화가 뜬다(복원 실패 없음)`, s.users.length > 0 && s.users.every((u) => u.startsWith(id)) && s.errors.length === 0, JSON.stringify({ users: s.users, errors: s.errors }));
            shown.push(p);
        }
        check('U4 탭을 눌러도 탭 수가 늘지 않는다', wb.chatTabs().length === before.length, JSON.stringify(wb.chatTabs().map((t) => t.label)));
        const h1 = await health();
        check('U4 누른 탭만 연결된다(나머지는 휴면)', h1.sessions >= 1 + hidden.length && h1.sessions <= 2 + hidden.length, JSON.stringify(h1));
        if (shown.length) {
            const b = (await snap(shown[0])).ends.length;
            await type(shown[0], 'AFTER 재시작 뒤 [[T tools=1 id=AFTER]]');
            const s = await turnDone(shown[0], b);
            check('U4 재시작 뒤 그 탭에서 다음 턴이 돈다', s.answers.some((a) => a.includes('완료 AFTER')) && s.errors.length === 0, JSON.stringify(s.errors));
        }
        // 늦게 온 겹친 탭 — 같은 키의 탭이 하나 더 넘어오면 닫는다.
        const dup = wb.createPanel(vis.label, { viewColumn: pVis.viewColumn, preserveFocus: true });
        dup.state = vis.state;
        await h.provider.deserializeWebviewPanel(dup, vis.state);
        check('U4 같은 대화의 탭이 하나 더 넘어오면 닫는다', dup.disposed && !pVis.disposed, `dup=${dup.disposed} orig=${pVis.disposed}`);
    });

    check('webview 스크립트 오류 없음(전 구간)', jsErrors.length === 0, jsErrors.slice(0, 5).join(' | '));
    const bad = logs.filter((l) => /실패|판정하다|webview 예외|저장소 오류/.test(l) && !/workspace_metadata/.test(l));
    check('확장 로그에 실패 · webview 예외 · 저장소 오류 없음', bad.length === 0, bad.slice(0, 5).join(' | '));
    fs.writeFileSync(path.join(WORK, 'extension.log'), logs.join('\n'));
    try { await h.manager.shutdown(); } catch (_) { }
    for (const s of h.manager.list()) s.dispose();
    h.statusBar.dispose();
    await browser.close().catch(() => {});
    out({ done: true });
}

main().catch(async (e) => {
    check('구동기 예외', false, (e && e.stack) || e);
    try { await browser.close(); } catch (_) { }
    out({ done: true });
}).finally(() => setTimeout(() => process.exit(0), 500));
