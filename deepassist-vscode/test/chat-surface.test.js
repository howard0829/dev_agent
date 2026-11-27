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
