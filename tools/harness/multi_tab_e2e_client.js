/*
 * 다중 대화 탭 종단 실측 — 클라 쪽 구동기(`multi_tab_e2e.py`가 띄운다).
 *
 * 실제 확장 코드(`SessionManager` · `ChatSession` · `ChatController` · `SdkTranscriptSync` · `ToolExecutor` · `WSClient` + 실제 `ws`)를
 * node에 올려 **실제 서버**에 붙인다. VSCode 대신 가짜 패널(열림/닫힘 · webview ready)과 `vscode` 스텁을 쓴다 — 확장 호스트와 실제 화면은
 * 이 구동기가 재지 않는다(설계 §13의 실제 VSCode 점검표 몫).
 * 결과는 한 줄에 하나씩 `{"check": …, "ok": …, "detail": …}` JSON으로 stdout에 낸다.
 *
 * 실행: node tools/harness/multi_tab_e2e_client.js --url ws://127.0.0.1:PORT/ws --work /tmp/dir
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
const WS_ROOT = path.join(WORK, 'workspace');
const STORE = path.join(WORK, 'transcripts');
fs.mkdirSync(path.join(WS_ROOT, 'src'), { recursive: true });
for (let i = 0; i < 4; i++) fs.writeFileSync(path.join(WS_ROOT, 'src', `mod_${i}.py`), `# mod ${i}\nprint(${i})\n`);

const results = [];
function check(name, ok, detail = '') {
    const r = { check: name, ok: !!ok, detail: String(detail) };
    results.push(r);
    process.stdout.write(JSON.stringify(r) + '\n');
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function until(fn, ms, what) {
    const end = Date.now() + ms;
    while (Date.now() < end) {
        if (await fn()) return true;
        await sleep(50);
    }
    throw new Error(`시간 초과(${ms}ms): ${what}`);
}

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
    const open = new Map();
    const panels = {
        hasPanel: (s) => open.has(s.key), isOpening: () => false, count: () => open.size, refresh() {},
        async reveal(s) {
            if (open.has(s.key)) return;
            const w = { got: [], listener: null, postMessage(m) { w.got.push(m); return Promise.resolve(true); },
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
    manager.setIdentity({ employeeNo: 'H7777', userName: 'harness', department: 'qa', status: 'ok' });
    return { manager, panels, statusBar };
}

const texts = (w) => w.got.filter((m) => m.type === 'agent_text').map((m) => String(m.payload?.text || m.payload?.delta || '')).join('');
const completes = (w) => w.got.filter((m) => m.type === 'agent_complete').length;
const errorCodes = (w) => w.got.filter((m) => m.type === 'error').map((m) => m.payload?.code || '?');
const ready = (s) => s.isConnected() && s.transcriptSync.hasServerCaps() && !s.transcriptSync.isRestoring();
const meta = (id) => JSON.parse(fs.readFileSync(path.join(STORE, id, 'meta.json'), 'utf8'));
const mainFile = (id) => {
    const m = meta(id);
    const dir = path.join(STORE, id);
    const f = fs.readdirSync(dir, { recursive: true }).map(String).find((n) => n.includes(m.main_session_id) && n.endsWith('.jsonl'));
    return f ? fs.readFileSync(path.join(dir, f), 'utf8') : '';
};

async function send(h, s, prompt) {
    const w = h.panels.webview(s);
    const before = completes(w);
    await w.listener({ type: 'user_message', prompt, mode: 'agent' });
    return before;
}
async function waitTurn(h, s, before, ms = 120000) {
    await until(() => completes(h.panels.webview(s)) > before, ms, `탭 ${s.seq} 턴 완료`);
    await until(async () => {
        const id = s.transcriptSync.activeConversationId();
        return id && meta(id).committed_turn >= s.transcriptSync.turnsSent();
    }, 20000, `탭 ${s.seq} commit`);
}

async function main() {
    let h = boot();
    await h.manager.startup();
    await h.manager.allowConnect();
    const a = h.manager.control();
    await h.panels.reveal(a);
    await until(() => ready(a), 30000, '탭 A session_init');
    const b = h.manager.newTab(a);
    const c = h.manager.newTab(a);
    await until(() => ready(b) && ready(c), 30000, '탭 B·C session_init');

    // E1 — 탭 셋이 동시에 턴(도구 위임 포함)
    const tabs = [[a, 'tabA'], [b, 'tabB'], [c, 'tabC']];
    const befores = await Promise.all(tabs.map(([s, id]) => send(h, s, `[[T tools=2 id=${id}]] 파일을 읽고 요약하라 (${id})`)));
    await Promise.all(tabs.map(([s], i) => waitTurn(h, s, befores[i])));
    for (const [s, id] of tabs) {
        const t = texts(h.panels.webview(s));
        const others = tabs.map(([, o]) => o).filter((o) => o !== id);
        check(`E1 ${id} 자기 답만 받는다`, t.includes(`완료 ${id}`) && !others.some((o) => t.includes(`완료 ${o}`)), t.slice(0, 60));
        check(`E1 ${id} 오류 카드 없음`, errorCodes(h.panels.webview(s)).length === 0, errorCodes(h.panels.webview(s)).join(','));
    }
    check('E1 세션 id 셋이 다르다', new Set(tabs.map(([s]) => meta(s.transcriptSync.activeConversationId()).main_session_id)).size === 3);
    check('E1 실행 표시는 모두 내려갔다', !h.manager.isAnyRunning());

    // E2 — 탭 B를 닫는다 → 보관하고 끝낸다
    const idB = b.transcriptSync.activeConversationId();
    const sidB = meta(idB).main_session_id;
    h.panels.userCloses(b);
    const ended = await h.manager.whenClosed(b);
    check('E2 닫은 탭의 세션을 끝냈다', ended && b.isDisposed(), logs.filter((l) => l.includes('[탭 2]')).slice(-2).join(' / '));
    check('E2 대화는 기록에 보관(closed/archived)', meta(idB).state === 'closed' && meta(idB).closed_reason === 'archived');
    check('E2 세션 둘이 남는다', h.manager.count() === 2);

    // E3 — 기록에서 B를 다시 연다(새 탭) → 실제 서버에 복원 → 다음 턴이 같은 SDK 세션에서 이어진다
    const err = await h.manager.openConversation(idB, a);
    check('E3 기록에서 열기', err === '', err);
    const b2 = h.manager.list().find((s) => s.transcriptSync.activeConversationId() === idB);
    await until(() => b2 && ready(b2), 60000, 'B 복원');
    check('E3 복원 실패 카드 없음', !errorCodes(h.panels.webview(b2)).some((x) => /restore|reset/.test(x)), errorCodes(h.panels.webview(b2)).join(','));
    check('E3 제목이 돌아왔다', b2.conversationTitle().includes('tabB'), b2.conversationTitle());
    const bb = await send(h, b2, '[[T tools=1 id=tabB2]] 이어서 하라');
    await waitTurn(h, b2, bb);
    check('E3 같은 SDK 세션으로 이어진다(resume)', meta(idB).main_session_id === sidB, `${sidB} → ${meta(idB).main_session_id}`);
    check('E3 메인 기록에 첫 턴과 둘째 턴이 함께 있다', mainFile(idB).includes('tabB)') && mainFile(idB).includes('tabB2'));

    // E4 — 재시작: 종료(모든 세션 화면 저장·잠금 해제) 뒤 같은 상태로 다시 띄운다
    const keysBefore = h.manager.list().map((s) => s.key);
    const convBefore = h.manager.list().map((s) => s.transcriptSync.activeConversationId());
    await h.manager.shutdown();
    for (const s of h.manager.list()) s.dispose();
    h.statusBar.dispose();
    await sleep(500);
    h = boot();
    await h.manager.startup();
    check('E4 탭 수·키·대화가 그대로', JSON.stringify(h.manager.list().map((s) => s.key)) === JSON.stringify(keysBefore)
        && JSON.stringify(h.manager.list().map((s) => s.transcriptSync.activeConversationId())) === JSON.stringify(convBefore));
    await h.manager.allowConnect();
    const [r1, ...rest] = h.manager.list();
    await h.panels.reveal(r1);
    await until(() => ready(r1), 60000, '재시작 뒤 제어 세션 복원');
    check('E4 휴면 세션은 아직 연결하지 않았다', rest.every((s) => s.isDormant()));
    const last = rest[rest.length - 1];
    await h.panels.reveal(last);
    await until(() => ready(last), 60000, '재시작 뒤 휴면 탭 복원');
    const lid = last.transcriptSync.activeConversationId();
    const lsid = meta(lid).main_session_id;
    const lb = await send(h, last, '[[T tools=0 id=afterRestart]] 계속');
    await waitTurn(h, last, lb);
    check('E4 재시작 뒤 그 탭의 대화가 같은 SDK 세션으로 이어진다', meta(lid).main_session_id === lsid);
    check('E4 복원 실패 카드 없음', !errorCodes(h.panels.webview(last)).some((x) => /restore|reset/.test(x)));

    await h.manager.shutdown();
    for (const s of h.manager.list()) s.dispose();
    h.statusBar.dispose();
    process.stdout.write(JSON.stringify({ done: true, fails: results.filter((r) => !r.ok).length }) + '\n');
}

main().catch((e) => {
    check('구동기 예외', false, e && e.stack || e);
    process.stdout.write(JSON.stringify({ done: true, fails: 1, logs: logs.slice(-30) }) + '\n');
}).finally(() => setTimeout(() => process.exit(0), 300));
