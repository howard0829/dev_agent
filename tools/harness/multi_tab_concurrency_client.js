/*
 * 다중 탭 동시 접속 실측 — 클라 쪽 구동기 하나 = 확장 호스트 하나(`multi_tab_concurrency.py`가 여러 개를 동시에 띄운다).
 *
 * 실제 확장 코드(`SessionManager` · `ChatSession` · `ChatController` · `SdkTranscriptSync` · `ToolExecutor` · `WSClient` + 실제 `ws`)를
 * node에 올려 **실제 서버**에 붙인다(`multi_tab_e2e_client.js`와 같은 배선 — 가짜 패널 · `vscode` 스텁).
 *
 * 역할
 *   --role user  사용자 한 명(사번 --emp)의 VSCode 한 창. 탭 --tabs개를 한꺼번에 열고(연결 폭주) 탭마다 --turns턴을 동시에 돌린다.
 *                --fault stop  첫 턴 도중 탭 2를 중지 · --fault close  첫 턴 도중 마지막 탭을 닫는다 · --fault kill  하네스가 이 프로세스를 죽인다.
 *                두 번째 관문(go2) 뒤 재시작 — 모든 탭을 한꺼번에 다시 연다(복원 폭주) → 탭마다 한 턴 더(같은 SDK 세션으로 이어지는가).
 *   --role win   같은 사번 · 같은 워크스페이스의 두 창(--win A|B, 같은 --store · --workspace). 동시 턴 뒤 창 간 잠금을 잰다 — B에서 A의 대화는 "다른 창"이고 열기 · 지우기가
 *                거절된다 · A가 탭을 닫으면 B가 그 대화를 넘겨받아 같은 SDK 세션으로 잇는다. 그 뒤 재시작은 user와 같다.
 *
 * 관문: 하네스가 --sync 디렉토리에 `go1`(동시 턴) · `go2`(재시작)를 만든다. 창 둘은 같은 디렉토리의 파일로 차례를 맞춘다.
 * 출력: 한 줄에 JSON 하나 — {check, ok, detail} · {mark, …} · {done, …}
 */
const fs = require('node:fs');
const path = require('node:path');
const { loadTs } = require(path.join(__dirname, '..', '..', 'deepassist-vscode', 'test', 'helpers', 'load-ts'));

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, arr) => {
    if (a.startsWith('--')) acc.push([a.slice(2), arr[i + 1]]);
    return acc;
}, []));
const URL = args.url;
const WORK = args.work;
const SYNC = args.sync;
const ROLE = args.role;
const EMP = args.emp;
const NAME = args.name;
const TABS = Number(args.tabs || 4);
const TURNS = Number(args.turns || 2);
const FAULT = args.fault || '';
const WIN = args.win || '';
const WS_ROOT = args.workspace || path.join(WORK, 'workspace');
const STORE = args.store || path.join(WORK, 'transcripts');
fs.mkdirSync(path.join(WS_ROOT, 'src'), { recursive: true });
for (let i = 0; i < 4; i++) fs.writeFileSync(path.join(WS_ROOT, 'src', `mod_${i}.py`), `# mod ${i}\nprint(${i})\n`);

const results = [];
function check(name, ok, detail = '') {
    const r = { check: `${NAME} ${name}`, ok: !!ok, detail: String(detail).slice(0, 600) };
    results.push(r);
    process.stdout.write(JSON.stringify(r) + '\n');
}
const mark = (m, data = {}) => process.stdout.write(JSON.stringify({ mark: m, name: NAME, ...data }) + '\n');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function until(fn, ms, what) {
    const end = Date.now() + ms;
    while (Date.now() < end) {
        const v = await fn();
        if (v) return v;
        await sleep(50);
    }
    throw new Error(`시간 초과(${ms}ms): ${what}`);
}
const gate = (f, ms = 600000) => until(() => fs.existsSync(path.join(SYNC, f)), ms, `관문 ${f}`);
const put = (f, obj) => fs.writeFileSync(path.join(SYNC, f), JSON.stringify(obj));
const get = (f) => JSON.parse(fs.readFileSync(path.join(SYNC, f), 'utf8'));

process.env.HOME = WORK;
const { mod, vscode } = loadTs('session/session-manager.ts');
vscode.window.setStatusBarMessage = () => ({ dispose() {} });
vscode.window.tabGroups = { all: [], onDidChangeTabs: () => ({ dispose() {} }) };
vscode.workspace.workspaceFolders = [{ uri: { fsPath: WS_ROOT, scheme: 'file' } }];
vscode.workspace.textDocuments = [];
vscode.ThemeIcon = class { constructor(id) { this.id = id; } };
vscode.Uri.file = (p) => ({ fsPath: p, scheme: 'file', toString: () => `file://${p}` });
const { mod: barMod } = loadTs('providers/status-bar.ts');
const { mod: storeMod } = loadTs('transcript/sdk-transcript-store.ts');
const { mod: histMod } = loadTs('providers/prompt-history.ts');
const { mod: tabsMod } = loadTs('session/open-tabs.ts');
const { mod: beaconMod } = loadTs('transcript/lease-beacon.ts');
/** 창 간 잠금의 생존 표지 — `extension.ts`와 같은 배선(프로세스 하나 = 확장 호스트 하나, 재시작 폭주는 같은 프로세스 안의 재기동이라 표지를 이어 쓴다). */
const beacon = new beaconMod.LeaseBeacon((m) => logs.push(m));
const prober = new beaconMod.BeaconProber();
const liveness = { endpoint: () => beacon.endpoint(), probe: (e) => prober.probe(e), isEndpoint: (v) => beaconMod.isBeaconEndpoint(v) };

const mem = new Map();
const kv = { get: (k) => mem.get(k), update: (k, v) => { if (v === undefined) mem.delete(k); else mem.set(k, v); } };
const logs = [];

/** 관리자 하나(= 확장 호스트 한 번의 수명). 재시작은 이것을 새로 만든다. */
function boot() {
    const statusBar = new barMod.GtasStatusBar();
    const manager = new mod.SessionManager({
        env: {
            context: {}, wsUrl: URL, serverUrl: URL, token: '',
            credentials: { get: () => '', all: () => ({}) }, effectiveSettings: { get: (_k, d) => d },
            log: (m) => logs.push(m), store: new storeMod.SdkTranscriptStore(STORE, Date.now, liveness),
            promptHistory: new histMod.PromptHistory(kv),
            workspace: WS_ROOT, pastedStorage: WORK, statusBar, clientVersion: '1.4.0',
            refreshPolicy: () => 'keep',
            transcriptSettings: () => ({ enabled: true, retentionDays: 30, maxTotalMb: 500, autoContinue: true, maxConversations: 50 }),
            multi: true,
        },
        openTabs: new tabsMod.OpenTabs(kv, () => require('crypto').randomUUID()),
        cap: 10, multi: true,
        settings: new Proxy({}, { get: () => () => {} }),
        updateNotifier: { handleSessionInit() {}, notifyTurnIdle() {} },
        runSkillAction() {}, showConversations() {}, openSettings() {},
    });
    const open = new Map();
    const panels = {
        hasPanel: (s) => open.has(s.key), isOpening: () => false, count: () => open.size, refresh() {},
        async reveal(s) {
            if (open.has(s.key)) return;
            const w = { got: [], at: [], listener: null, postMessage(m) { w.got.push(m); w.at.push(Date.now()); return Promise.resolve(true); },
                onDidReceiveMessage(fn) { w.listener = fn; return { dispose() {} }; } };
            w.sub = s.chatController.attach(w);
            open.set(s.key, w);
            manager.onOpened(s);
            await w.listener({ type: 'webview_ready' });
        },
        close(s) { const w = open.get(s.key); if (w) w.sub.dispose(); open.delete(s.key); },
        userCloses(s) { panels.close(s); manager.onClosed(s); },
        webview: (s) => open.get(s.key),
    };
    manager.setPanels(panels);
    panelsOf = panels;
    manager.setIdentity({ employeeNo: EMP, userName: 'harness', department: 'qa', status: 'ok' });
    return { manager, panels, statusBar };
}

const texts = (w) => w.got.filter((m) => m.type === 'agent_text').map((m) => String(m.payload?.text || m.payload?.delta || '')).join('');
const completes = (w) => w.got.filter((m) => m.type === 'agent_complete').length;
const errorCodes = (w) => w.got.filter((m) => m.type === 'error').map((m) => m.payload?.code || m.payload?.message || '?');
/**
 * 실제 webview가 보내기를 허락하는 상태 — 마지막 `connection_state`가 연결됨 · `session_ready` · 복원 중 아님(`main.js` `send()`의 `serverConnected`·`restoring`).
 * 컨트롤러는 `user_message`를 막지 않고 webview가 막는다 — 이 구동기는 webview 대신 보내므로 같은 규칙을 지켜야 한다(지키지 않으면 새 탭이 `session_init`
 * 전에 보내 서버가 복원을 `late`로 거절한다 — 2026-11-28 첫 54연결 실행에서 하네스가 만든 실패).
 */
function webviewWouldSend(w) {
    const cs = w && w.got.filter((m) => m.type === 'connection_state').pop();
    const p = cs && cs.payload;
    return !!p && !!p.connected && p.session_ready !== false && !p.restoring;
}
let panelsOf = null;
const ready = (s) => s.isConnected() && s.transcriptSync.hasServerCaps() && !s.transcriptSync.isRestoring()
    && (!panelsOf || !panelsOf.webview(s) || webviewWouldSend(panelsOf.webview(s)));
const meta = (id) => JSON.parse(fs.readFileSync(path.join(STORE, id, 'meta.json'), 'utf8'));
const convOf = (s) => s.transcriptSync.activeConversationId();
const sidOf = (s) => { const id = convOf(s); return id ? meta(id).main_session_id : ''; };
const doneIds = (t) => Array.from(t.matchAll(/완료 ((?:u\d+|w[AB])t\d+k\w+)/g)).map((m) => m[1]);

async function send(h, s, prompt) {
    const w = h.panels.webview(s);
    const before = completes(w);
    await w.listener({ type: 'user_message', prompt, mode: 'agent' });
    return before;
}
async function waitTurn(h, s, before, ms = 240000) {
    await until(() => completes(h.panels.webview(s)) > before, ms, `탭 ${s.seq} 턴 완료`);
    await until(async () => {
        const id = convOf(s);
        return id && meta(id).committed_turn >= s.transcriptSync.turnsSent();
    }, 30000, `탭 ${s.seq} commit`);
}

/** 탭 n개를 한꺼번에 연다 — 제어 세션 + 새 탭, 연결은 동시에 일어난다. */
async function openTabs(h, n) {
    const t0 = Date.now();
    const a = h.manager.control();
    const reveals = [h.panels.reveal(a)];
    const all = [a];
    for (let i = 1; i < n; i++) {
        const s = h.manager.newTab(a);
        all.push(s);
        reveals.push(h.panels.reveal(s));
    }
    await Promise.all(reveals);
    await until(() => all.every(ready), 120000, `탭 ${n}개 session_init`);
    return { tabs: all, ms: Date.now() - t0 };
}

/** 탭마다 TURNS턴을 동시에 — 고장 주입은 첫 턴에만. 남은 탭 목록과 탭별 보낸 id를 돌려준다. */
async function concurrentTurns(h, tabs, prefix) {
    const sent = new Map(tabs.map((s) => [s, []]));
    let live = tabs.slice();
    for (let k = 0; k < TURNS; k++) {
        const faultTurn = k === 0 && FAULT;
        const befores = await Promise.all(live.map((s, i) => {
            const id = `${prefix}t${i}k${k}`;
            sent.get(s).push(id);
            const long = faultTurn ? ' chunks=60 delay=0.05' : ' chunks=20 delay=0.02';
            return send(h, s, `[[T tools=2${long} id=${id}]] 파일을 읽고 요약하라 (${id})`);
        }));
        if (k === 0) mark('turns_started');
        const sentAt = Date.now();
        const fromIdx = live.map((s) => h.panels.webview(s).got.length);
        let closed = null;
        let closedId = null;
        if (faultTurn === 'stop') {
            const s = live[1];
            await until(() => s.isRunning(), 30000, '중지할 탭 실행 중');
            await sleep(1500);
            const t0 = Date.now();
            await h.panels.webview(s).listener({ type: 'stop_request' });
            await until(() => completes(h.panels.webview(s)) > befores[1], 30000, '중지한 탭 완료');
            check('중지 — 중지한 탭이 곧 끝난다', Date.now() - t0 < 10000, `${Date.now() - t0}ms`);
        } else if (faultTurn === 'close') {
            closed = live[live.length - 1];
            await until(() => closed.isRunning(), 30000, '닫을 탭 실행 중');
            closedId = await until(() => convOf(closed), 30000, '닫을 탭의 대화 id(첫 기록 조각)');
            await sleep(1000);
            h.panels.userCloses(closed);
        }
        await Promise.all(live.map((s, i) => (s === closed ? Promise.resolve() : waitTurn(h, s, befores[i]))));
        if (k === 0) {
            const firstText = [];
            const done = [];
            live.forEach((s, i) => {
                if (s === closed) return;
                const w = h.panels.webview(s);
                const j = w.got.findIndex((m, x) => x >= fromIdx[i] && m.type === 'agent_text');
                const c = w.got.findIndex((m, x) => x >= fromIdx[i] && m.type === 'agent_complete');
                if (j >= 0) firstText.push(w.at[j] - sentAt);
                if (c >= 0) done.push(w.at[c] - sentAt);
            });
            mark('latency', { firstText, done, fault: FAULT || '' });
        }
        if (closed) {
            const id = closedId;
            await until(() => closed.isDisposed(), 120000, '닫은 탭의 세션 종료');
            const ended = await h.manager.whenClosed(closed);
            const m = id ? meta(id) : {};
            check('닫기 — 실행 중에 닫은 탭은 턴이 끝난 뒤 보관하고 끝낸다', ended && closed.isDisposed() && m.state === 'closed'
                && m.closed_reason === 'archived' && m.committed_turn >= 1, JSON.stringify({ ended, state: m.state, reason: m.closed_reason, committed: m.committed_turn }));
            live = live.filter((s) => s !== closed);
        }
    }
    return { sent, live };
}

function judgeTabs(h, tabs, sent, label) {
    for (const s of tabs) {
        const w = h.panels.webview(s);
        const ids = sent.get(s);
        const got = doneIds(texts(w));
        const own = ids.filter((id) => got.includes(id));
        const foreign = got.filter((id) => !ids.includes(id));
        const stopped = FAULT === 'stop' && s === tabs[1];
        check(`${label} 탭 ${s.seq} 자기 답만 받는다`, foreign.length === 0 && (stopped ? own.length >= ids.length - 1 : own.length === ids.length),
            JSON.stringify({ ids, got }));
        check(`${label} 탭 ${s.seq} agent_complete == 보낸 턴`, completes(w) === ids.length, `${completes(w)}/${ids.length}`);
        check(`${label} 탭 ${s.seq} 오류 카드 없음`, errorCodes(w).length === 0, errorCodes(w).join(','));
    }
    const sids = tabs.map(sidOf);
    check(`${label} 탭 ${tabs.length}개의 SDK 세션이 모두 다르다`, new Set(sids).size === tabs.length && sids.every(Boolean), sids.join(','));
    check(`${label} 실행 표시가 모두 내려갔다`, !h.manager.isAnyRunning());
}

/** 재시작 — 종료 뒤 다시 띄워 모든 탭을 한꺼번에 보이게 한다(복원 폭주). 탭마다 한 턴 더. */
async function restartStorm(h, prefix) {
    const before = h.manager.list().map((s) => ({ key: s.key, conv: convOf(s), sid: sidOf(s) }));
    await h.manager.shutdown();
    for (const s of h.manager.list()) s.dispose();
    h.statusBar.dispose();
    await sleep(300);
    const g = boot();
    await g.manager.startup();
    await g.manager.allowConnect();
    const t0 = Date.now();
    const list = g.manager.list();
    check('재시작 — 탭 · 대화가 그대로', JSON.stringify(list.map((s) => [s.key, convOf(s)])) === JSON.stringify(before.map((b) => [b.key, b.conv])),
        JSON.stringify({ before: before.map((b) => b.conv), after: list.map(convOf) }));
    await Promise.all(list.map((s) => g.panels.reveal(s)));
    await until(() => list.every(ready), 180000, `재시작 뒤 탭 ${list.length}개 복원`);
    const ms = Date.now() - t0;
    mark('restored', { tabs: list.length, ms });
    const befores = await Promise.all(list.map((s, i) => send(g, s, `[[T tools=1 chunks=10 delay=0.02 id=${prefix}t${i}kR]] 이어서 하라`)));
    await Promise.all(list.map((s, i) => waitTurn(g, s, befores[i])));
    for (const [i, s] of list.entries()) {
        const w = g.panels.webview(s);
        const b = before.find((x) => x.key === s.key);
        check(`재시작 탭 ${s.seq} 같은 SDK 세션으로 잇는다`, b && sidOf(s) === b.sid, `${b && b.sid} → ${sidOf(s)}`);
        check(`재시작 탭 ${s.seq} 이어간 턴의 답 · 오류 없음`, doneIds(texts(w)).includes(`${prefix}t${i}kR`) && errorCodes(w).length === 0,
            JSON.stringify({ got: doneIds(texts(w)), errors: errorCodes(w) }));
    }
    return g;
}

async function windowLeases(h, tabs, sent) {
    const mine = tabs.map(convOf);
    put(`win${WIN}.json`, { ids: mine, sids: tabs.map(sidOf) });
    if (WIN === 'A') {
        await gate('B_checked', 300000);
        const target = tabs[tabs.length - 1];
        const id = convOf(target);
        h.panels.userCloses(target);
        await until(() => target.isDisposed(), 120000, '닫은 탭의 세션 종료');
        const ended = await h.manager.whenClosed(target);
        check('창 — 탭을 닫아 대화를 보관했다', ended && meta(id).state === 'closed', meta(id).state);
        put('A_closed', { id, sid: meta(id).main_session_id });
        await gate('B_took', 300000);
        const item = (await h.manager.historyItems(h.manager.control())).find((x) => x.id === id);
        check('창 — B가 넘겨받은 대화는 A에서 "다른 창"', item && item.status === 'other_window', JSON.stringify(item));
        const err = await h.manager.openConversation(id, h.manager.control());
        check('창 — A에서 다시 열기는 거절된다', /다른 창/.test(err), err);
        return tabs.filter((s) => s !== target);
    }
    await until(() => fs.existsSync(path.join(SYNC, 'winA.json')), 300000, 'A의 대화 목록');
    const a = get('winA.json');
    const ctl = h.manager.control();
    const items = await h.manager.historyItems(ctl);
    const st = a.ids.map((id) => (items.find((x) => x.id === id) || {}).status);
    check('창 — A가 쓰는 대화는 B에서 모두 "다른 창"', st.every((x) => x === 'other_window'), st.join(','));
    const err = await h.manager.openConversation(a.ids[0], ctl);
    check('창 — B에서 A의 대화 열기는 거절된다', /다른 창/.test(err), err);
    await h.manager.historyDelete(ctl, a.ids[0]);
    await sleep(300);
    check('창 — B에서 A의 대화 지우기는 거절된다(대화가 남는다)', fs.existsSync(path.join(STORE, a.ids[0], 'meta.json')));
    put('B_checked', {});
    await gate('A_closed', 300000);
    const c = get('A_closed');
    const err2 = await h.manager.openConversation(c.id, ctl);
    check('창 — A가 닫은 대화를 B가 연다', err2 === '', err2);
    const s = h.manager.list().find((x) => convOf(x) === c.id);
    await until(() => s && ready(s), 120000, 'B에서 넘겨받은 대화 복원');
    sent.set(s, []);
    const before = await send(h, s, `[[T tools=1 id=wBt9kX]] 이어서 하라`);
    sent.get(s).push('wBt9kX');
    await waitTurn(h, s, before);
    check('창 — 넘겨받은 대화가 A의 SDK 세션으로 이어진다', sidOf(s) === c.sid, `${c.sid} → ${sidOf(s)}`);
    check('창 — 넘겨받은 대화의 답 · 오류 없음', doneIds(texts(h.panels.webview(s))).includes('wBt9kX') && errorCodes(h.panels.webview(s)).length === 0,
        errorCodes(h.panels.webview(s)).join(','));
    put('B_took', {});
    return [...tabs, s];
}

async function main() {
    await beacon.start();
    let h = boot();
    await h.manager.startup();
    await h.manager.allowConnect();
    const { tabs, ms } = await openTabs(h, TABS);
    mark('ready1', { tabs: tabs.length, ms });
    await gate('go1');
    const prefix = ROLE === 'win' ? `w${WIN}` : `u${args.index}`;
    const { sent, live } = await concurrentTurns(h, tabs, prefix);
    judgeTabs(h, live, sent, '동시 턴');
    mark('turns_done', { sids: live.map(sidOf) });
    let after = live;
    if (ROLE === 'win') after = await windowLeases(h, live, sent);
    check('재시작 전 — 열린 탭 수', h.manager.count() === after.length, `${h.manager.count()}/${after.length}`);
    mark('ready2');
    await gate('go2');
    h = await restartStorm(h, prefix);
    const sids = h.manager.list().map(sidOf);
    await h.manager.shutdown();
    for (const s of h.manager.list()) s.dispose();
    h.statusBar.dispose();
    const beaconUp = !!beacon.endpoint();
    await beacon.dispose();
    process.stdout.write(JSON.stringify({ done: true, name: NAME, sids, beacon: beaconUp, fails: results.filter((r) => !r.ok).length }) + '\n');
}

main().catch((e) => {
    check('구동기 예외', false, e && e.stack || e);
    process.stdout.write(JSON.stringify({ done: true, name: NAME, sids: [], fails: 1, logs: logs.slice(-30) }) + '\n');
}).finally(() => setTimeout(() => process.exit(0), 300));
