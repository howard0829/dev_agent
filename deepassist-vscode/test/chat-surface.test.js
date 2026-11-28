/*
 * 채팅 표면 계약 — 채팅은 에디터 패널 하나이고, 여는 경로는 `reveal()` 하나다.
 * 설계: docs/design/chat-surface-placement.html §04
 *
 * 매니페스트(`package.json`)와 소스를 **읽어서** 대조한다. 이 계약이 깨지면 증상이 조용하다:
 *   · 사이드바 뷰의 focus 명령이 하나라도 남으면 — 뷰가 없어 **무동작**이고, "컨텍스트에
 *     추가"를 눌러도 첨부만 되고 화면은 뜨지 않는다.
 *   · 진입 버튼의 `when`이 없는 뷰를 가리키면 — 버튼이 어디에도 나타나지 않는다.
 *
 * ⚠ 여기서 확인하는 것은 **선언**까지다. VSCode가 그 선언대로 그리는지는 확장 호스트에서만
 *   확인된다(설계 §11 수동 검증표).
 *
 * 실행: npm test  (node --test · 확장 호스트 불필요)
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const path = require('node:path');
const { loadTs } = require('./helpers/load-ts');

const ROOT = path.resolve(__dirname, '..');
const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
const read = (rel) => fs.readFileSync(path.join(ROOT, rel), 'utf8');

/** `src/` 아래의 모든 .ts — 새 파일이 생겨도 검사에서 빠지지 않게 훑는다. */
function sources(dir = path.join(ROOT, 'src')) {
    return fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
        const p = path.join(dir, e.name);
        if (e.isDirectory()) return sources(p);
        return e.name.endsWith('.ts') ? [p] : [];
    });
}

// ── 매니페스트 ──

test('사이드바에는 Settings 뷰만 있다', () => {
    const ids = pkg.contributes.views.gtas.map((v) => v.id);
    assert.deepStrictEqual(ids, ['gtas.settingsView']);
});

test('채팅을 여는 버튼은 Settings 뷰 타이틀에 있다', () => {
    const entries = pkg.contributes.menus['view/title']
        .filter((m) => m.command === 'gtas.openChatInEditor');
    assert.strictEqual(entries.length, 1);
    assert.strictEqual(entries[0].when, 'view == gtas.settingsView');
    assert.strictEqual(entries[0].group, 'navigation', 'navigation이 아니면 ⋯ 메뉴 안에 숨는다');
});

test('메뉴의 when 절은 실제로 있는 뷰만 가리킨다', () => {
    const views = new Set(Object.values(pkg.contributes.views).flat().map((v) => v.id));
    for (const [menu, entries] of Object.entries(pkg.contributes.menus)) {
        for (const e of entries) {
            for (const [, id] of String(e.when || '').matchAll(/view\s*==\s*([\w.]+)/g)) {
                assert.ok(views.has(id), `${menu}: when이 없는 뷰 '${id}'를 가리킨다`);
            }
        }
    }
});

test('타이틀에 올린 명령에는 아이콘이 있다 — 없으면 글자로 그려진다', () => {
    const cmd = pkg.contributes.commands.find((c) => c.command === 'gtas.openChatInEditor');
    assert.ok(cmd, '명령 ID를 바꾸면 사용자가 걸어 둔 키 바인딩이 끊긴다');
    assert.match(cmd.icon || '', /^\$\([\w-]+\)$/);
});

// ── 소스 ──

test('사이드바 채팅 뷰의 흔적이 소스에 없다', () => {
    const hits = [];
    for (const file of sources()) {
        const body = fs.readFileSync(file, 'utf8');
        for (const needle of ['gtas.chatView', 'ChatViewProvider', 'revealOrCreate']) {
            if (body.includes(needle)) hits.push(`${path.relative(ROOT, file)}: ${needle}`);
        }
    }
    assert.deepStrictEqual(hits, []);
    assert.ok(!fs.existsSync(path.join(ROOT, 'src', 'providers', 'chat-view.ts')));
});

/** editor-target.ts는 provider를 import하지 않고 문자열로 든다 — 한쪽만 바꾸면 수정된 파일이 다시 채팅을 덮는다. */
test('파일 열기 컬럼 회피가 보는 식별자는 패널의 viewType과 같다', () => {
    const panel = read('src/providers/chat-panel.ts').match(/viewType\s*=\s*'([^']+)'/);
    const target = read('src/util/editor-target.ts').match(/CHAT_VIEW_TYPES\s*=\s*\[([^\]]*)\]/);
    assert.ok(panel && target);
    const ids = target[1].split(',').map((s) => s.trim().replace(/'/g, '')).filter(Boolean);
    assert.deepStrictEqual(ids, [panel[1]]);
});

// ── 패널 ──

/** `createWebviewPanel`·`reveal`·탭 목록을 흉내 내는 최소 환경. */
function loadPanel(opts = {}) {
    const stub = require('./helpers/vscode-stub');
    stub.ViewColumn = { Active: -1, Beside: -2, One: 1, Two: 2 };
    const log = { created: [], revealed: [], closedTabs: [] };
    const groups = [];
    const noEvent = () => ({ dispose() {} });
    stub.window.tabGroups = {
        get all() { return groups; },
        get activeTabGroup() { return groups[0]; },
        onDidChangeTabs: noEvent,
        onDidChangeTabGroups: noEvent,
        async close(tabs) {
            await Promise.resolve();
            for (const t of tabs) {
                log.closedTabs.push(t.label);
                for (const g of groups) g.tabs = g.tabs.filter((x) => x !== t);
            }
            return true;
        },
    };
    stub.window.createWebviewPanel = (viewType, title, showOptions) => {
        const panel = {
            webview: {
                html: '', options: {},
                asWebviewUri: (u) => u, cspSource: 'csp',
                postMessage() {}, onDidReceiveMessage: () => ({ dispose() {} }),
            },
            reveal: (column, preserveFocus) => log.revealed.push({ column, preserveFocus }),
            onDidChangeViewState: () => ({ dispose() {} }),
            onDidDispose: (fn) => {
                (panel.disposeFns = panel.disposeFns || []).push(fn);
                panel.close = () => panel.disposeFns.forEach((f) => f());
                return { dispose() {} };
            },
        };
        log.created.push({ viewType, showOptions });
        return panel;
    };
    const { mod } = loadTs('providers/chat-panel.ts');
    const controller = { attach: () => ({ dispose() {} }) };
    // 세션 하나(다중 탭 꺼짐 = 종전 동작). 패널은 세션 키로 관리된다(multi-session-tabs.html §08).
    const surface = { key: 'k1', chatController: controller, displayTitle: () => '새 대화', isRunning: () => false };
    let real;
    const host = {
        surfaceForRestored: () => surface,
        surfacesWithoutPanel: () => (real.hasPanel(surface) ? [] : [surface]),
    };
    real = new mod.ChatPanelProvider({ extensionUri: stub.Uri.file(ROOT) }, host, undefined, opts.multi === true);
    const provider = {
        reveal: (o) => real.reveal(surface, o),
        get panel() { return real.panelOf(surface); },
    };
    return { provider, log, groups, real, host, surface, mod, stub };
}

const chatTab = () => ({ label: 'DeepAssist Chat', input: { viewType: 'mainThreadWebview-gtas.chatPanel' } });
const fileTab = (label) => ({ label, input: { uri: label } });

test('패널이 없으면 옆 컬럼에 만든다', async () => {
    const { provider, log } = loadPanel();
    await provider.reveal();
    assert.strictEqual(log.created.length, 1);
    assert.deepStrictEqual(log.created[0].showOptions, { viewColumn: -2, preserveFocus: false });
});

test('패널이 있으면 새로 만들지 않고, 위치도 바꾸지 않는다', async () => {
    const { provider, log } = loadPanel();
    await provider.reveal();
    await provider.reveal();
    await provider.reveal();
    assert.strictEqual(log.created.length, 1);
    assert.deepStrictEqual(log.revealed.map((r) => r.column), [undefined, undefined],
        '컬럼을 넘기면 부를 때마다 패널이 그 컬럼으로 옮겨진다');
});

test('시키지 않았는데 열 때는 포커스를 가져가지 않는다', async () => {
    const { provider, log } = loadPanel();
    await provider.reveal({ preserveFocus: true });
    await provider.reveal({ preserveFocus: true });
    assert.strictEqual(log.created[0].showOptions.preserveFocus, true);
    assert.strictEqual(log.revealed[0].preserveFocus, true);
});

test('닫힌 패널은 다시 만든다', async () => {
    const { provider, log } = loadPanel();
    await provider.reveal();
    const first = log.created.length;
    provider.panel.close();
    await provider.reveal();
    assert.strictEqual(log.created.length, first + 1);
});

/** 회귀 고정(실제 VSCode) — 창을 다시 열면 webview 탭은 복원되되 provider에는 처음 보일 때 넘어온다. 채팅 탭이 뒤에 있으면 패널 없이 탭만 있어 그냥 만들면 둘이 된다. */
test('복원됐지만 아직 넘겨받지 못한 탭이 있으면, 그것을 닫고 같은 자리에 만든다', async () => {
    const { provider, log, groups } = loadPanel();
    groups.push({ viewColumn: 1, tabs: [fileTab('a.ts')] });
    groups.push({ viewColumn: 2, tabs: [chatTab(), fileTab('b.ts')] });

    await provider.reveal();

    assert.deepStrictEqual(log.closedTabs, ['DeepAssist Chat']);
    assert.strictEqual(log.created.length, 1);
    assert.strictEqual(log.created[0].showOptions.viewColumn, 2, '있던 자리에 다시 만든다');
    assert.deepStrictEqual(groups.map((g) => g.tabs.map((t) => t.label)), [['a.ts'], ['b.ts']],
        '채팅이 아닌 탭은 건드리지 않는다');
});

test('연달아 불려도 패널은 하나만 만든다', async () => {
    const { provider, log, groups } = loadPanel();
    groups.push({ viewColumn: 1, tabs: [chatTab()] });
    await Promise.all([provider.reveal(), provider.reveal(), provider.reveal()]);
    assert.strictEqual(log.created.length, 1, '첫 호출이 탭을 닫는 동안 들어온 reveal이 탭을 더 만들었다');
    assert.deepStrictEqual(groups.map((g) => g.tabs.length), [0], '복원된 탭이 남으면 안 된다');
});

// ── 대화 탭이 여럿일 때(multi-session-tabs.html §07 · M18) ──

/** 세션 여럿 — 패널 provider는 세션 키로 패널을 든다. */
function loadMulti(n = 2) {
    const base = loadPanel({ multi: true });
    const surfaces = Array.from({ length: n }, (_, i) => ({
        key: `k${i + 1}`, chatController: { attach: () => ({ dispose() {} }) },
        displayTitle: () => `대화 ${i + 1}`, isRunning: () => false,
    }));
    const closed = [];
    base.host.surfaceForRestored = (key, hasPanel) => {
        const byKey = surfaces.find((s) => s.key === key);
        if (byKey) return byKey;
        const free = surfaces.filter((s) => !hasPanel(s));
        return free.length === 1 ? free[0] : undefined;
    };
    base.host.surfacesWithoutPanel = () => surfaces.filter((s) => !base.real.hasPanel(s));
    base.host.onClosed = (s) => closed.push(s.key);
    const restored = (label = 'DeepAssist Chat') => {
        const p = { disposed: false, title: label, webview: { html: '', options: {}, asWebviewUri: (u) => u, cspSource: 'csp',
            postMessage() {}, onDidReceiveMessage: () => ({ dispose() {} }) },
        reveal() {}, onDidChangeViewState: () => ({ dispose() {} }),
        onDidDispose: (fn) => { (p.fns = p.fns || []).push(fn); return { dispose() {} }; },
        dispose() { p.disposed = true; (p.fns || []).forEach((f) => f()); } };
        return p;
    };
    return { ...base, surfaces, closed, restored };
}

test('탭마다 패널이 하나 — 두 세션은 패널을 둘 만들고, 새 탭은 채팅 탭이 있는 그룹에 연다(M18)', async () => {
    const { real, log, groups, surfaces } = loadMulti(2);
    groups.push({ viewColumn: 1, tabs: [fileTab('a.ts')] });
    await real.reveal(surfaces[0]);
    groups.push({ viewColumn: 2, tabs: [chatTab()] });
    await real.reveal(surfaces[1]);
    assert.strictEqual(log.created.length, 2);
    assert.strictEqual(log.created[1].showOptions.viewColumn, 2, '두 번째 탭은 첫 채팅 탭의 그룹에 연다');
    await real.reveal(surfaces[0]);
    assert.strictEqual(log.created.length, 2, '같은 세션은 패널을 다시 만들지 않는다');
});

test('복원된 탭은 탭 키로 세션과 짝짓고, 그 세션에 이미 패널이 있으면 늦게 온 탭을 닫는다', async () => {
    const { real, surfaces, restored } = loadMulti(2);
    const p1 = restored();
    await real.deserializeWebviewPanel(p1, { tabKey: 'k2' });
    assert.strictEqual(real.panelOf(surfaces[1]), p1, '키가 맞는 세션에 붙는다');
    assert.strictEqual(p1.title, '대화 2', '탭 제목은 대화 제목이다');
    const late = restored();
    await real.deserializeWebviewPanel(late, { tabKey: 'k2' });
    assert.strictEqual(late.disposed, true, '겹친 탭은 닫는다');
    assert.strictEqual(real.panelOf(surfaces[1]), p1);
});

test('키 없는 탭(v1.3.x에서 올라온 탭)은 패널 없는 세션이 하나뿐일 때만 붙이고 아니면 닫는다', async () => {
    const two = loadMulti(2);
    const orphan = two.restored();
    await two.real.deserializeWebviewPanel(orphan, {});
    assert.strictEqual(orphan.disposed, true, '패널 없는 세션이 둘이면 어느 것인지 모른다 — 닫는다');
    const one = loadMulti(2);
    await one.real.deserializeWebviewPanel(one.restored(), { tabKey: 'k1' });
    const v13 = one.restored();
    await one.real.deserializeWebviewPanel(v13, { mode: 'agent' });
    assert.strictEqual(one.real.panelOf(one.surfaces[1]), v13, '남은 하나에 붙인다');
});

test('넘겨받지 못한 탭이 여럿이면 제목이 그 세션과 같은 탭 하나만 닫고 그 자리에 만든다(§07 ②)', async () => {
    const { real, log, groups, surfaces } = loadMulti(2);
    groups.push({ viewColumn: 1, tabs: [{ label: '대화 1', input: { viewType: 'mainThreadWebview-gtas.chatPanel' } }] });
    groups.push({ viewColumn: 2, tabs: [{ label: '대화 2', input: { viewType: 'mainThreadWebview-gtas.chatPanel' } }] });
    await real.reveal(surfaces[1]);
    assert.deepStrictEqual(log.closedTabs, ['대화 2']);
    assert.strictEqual(log.created[0].showOptions.viewColumn, 2, '그 탭의 자리에 만든다');
    assert.deepStrictEqual(groups[0].tabs.map((t) => t.label), ['대화 1'], '다른 세션의 탭은 건드리지 않는다');
});

test('사용자가 탭을 닫으면 관리자에게 알린다 — 세션은 관리자가 정한다', async () => {
    const { real, log, surfaces, closed } = loadMulti(2);
    await real.reveal(surfaces[0]);
    const panel = real.panelOf(surfaces[0]);
    panel.close();
    assert.deepStrictEqual(closed, ['k1']);
    assert.strictEqual(real.hasPanel(surfaces[0]), false);
    await real.reveal(surfaces[0]);
    assert.strictEqual(log.created.length, 2, '다시 열면 패널을 새로 만든다(리플레이가 화면을 되살린다)');
});

/** 설계 대조 검토(2026-11-27) — 관리자가 "탭 없는 세션"을 분리로 보기 전에 묻는다. 탭과 세션을 잇는 API가 없어 제목으로 어림한다. */
test('넘겨받지 못한 복원 탭이 남은 세션을 제목으로 가린다 · 포커스 없이 연 탭은 focused=false로 알린다', async () => {
    const { real, groups, surfaces, host } = loadMulti(2);
    const opened = [];
    host.onOpened = (s, focused) => opened.push([s.key, focused]);
    groups.push({ viewColumn: 1, tabs: [
        { label: '대화 1', input: { viewType: 'mainThreadWebview-gtas.chatPanel' } },
        { label: '대화 2', input: { viewType: 'mainThreadWebview-gtas.chatPanel' } },
    ] });
    assert.strictEqual(real.mayHaveRestoredTab(surfaces[1]), true, '제목이 같은 탭이 있고 우리 패널은 없다 — 아직 보지 않은 탭이다');
    await real.reveal(surfaces[1], { preserveFocus: true });
    assert.deepStrictEqual(opened, [['k2', false]]);
    await real.reveal(surfaces[0]);
    assert.deepStrictEqual(opened[1], ['k1', true]);
    groups[0].tabs = [];
    assert.strictEqual(real.mayHaveRestoredTab(surfaces[1]), false, '그 제목의 탭이 우리 패널보다 많지 않다');
});

/** 부작용 재검토(2026-11-27) — 실행 표시는 `status_update`마다 `refresh`를 부른다. `iconPath`는 넣을 때마다 탭 갱신 RPC가 나가므로 그림이 바뀔 때만 넣는다. */
test('refresh는 실행 아이콘이 바뀔 때만 iconPath를 다시 넣는다 — 제목도 같으면 그대로', async () => {
    const { real, surfaces } = loadMulti(1);
    let running = false;
    surfaces[0].isRunning = () => running;
    await real.reveal(surfaces[0]);
    const panel = real.panelOf(surfaces[0]);
    const sets = [];
    let icon = panel.iconPath;
    Object.defineProperty(panel, 'iconPath', { get: () => icon, set: (v) => { sets.push(String(v.fsPath || v.path || v)); icon = v; } });
    for (let i = 0; i < 20; i++) real.refresh(surfaces[0]);
    assert.strictEqual(sets.length, 0, '실행 상태가 그대로면 넣지 않는다');
    running = true;
    for (let i = 0; i < 20; i++) real.refresh(surfaces[0]);
    assert.strictEqual(sets.length, 1, '실행으로 바뀌면 한 번');
    assert.ok(sets[0].endsWith('deepassist-icon-running.svg'));
    running = false;
    real.refresh(surfaces[0]);
    real.refresh(surfaces[0]);
    assert.strictEqual(sets.length, 2, '유휴로 돌아오면 한 번');
    assert.ok(sets[1].endsWith('deepassist-icon.svg'));
});

/** 끝내는 절차가 대화를 보관한 뒤 복원된 탭(닫은 탭 다시 열기) — 죽어 가는 세션에 붙이지 않고 닫는다. 다시 여는 것은 관리자 몫이다. */
test('복원 탭의 세션이 되돌릴 수 없는 끝내기 단계에 있으면 붙이지 않고 닫은 뒤 관리자의 다시 열기를 기다린다', async () => {
    const { real, surfaces, restored, host } = loadMulti(2);
    const asked = [];
    let finish;
    host.reopenEnding = (key) => { asked.push(key); return key === 'k2' ? new Promise((r) => { finish = r; }) : undefined; };
    const p = restored();
    const done = real.deserializeWebviewPanel(p, { tabKey: 'k2' });
    assert.strictEqual(p.disposed, true, '그 탭은 곧바로 닫는다');
    assert.strictEqual(real.hasPanel(surfaces[1]), false, '끝나는 세션에 붙이지 않는다');
    finish();
    await done;
    const q = restored();
    await real.deserializeWebviewPanel(q, { tabKey: 'k1' });
    assert.strictEqual(real.hasPanel(surfaces[0]), true, '다른 탭은 평소처럼 짝짓는다');
    assert.deepStrictEqual(asked, ['k2', 'k1']);
});
