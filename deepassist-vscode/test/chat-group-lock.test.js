/*
 * 채팅 그룹 잠금 정책 — `src/util/chat-group-lock.ts`.
 * 설계: docs/design/chat-surface-placement.html §08 "그룹 잠금(D7)".
 *
 * 가짜 탭 그룹은 **실측한 VSCode 동작**(2026-10-10, VSCode 1.137)만 흉내 낸다:
 *   · 잠금 명령은 인자가 없으면 활성 그룹, URI가 있으면 그 파일의 그룹에 작용한다
 *   · focus{N}EditorGroup은 활성 그룹을 바꾼다
 *   · dispose 시점의 탭 목록은 옛 상태일 수 있고, 나중에 이벤트와 함께 따라잡는다
 * ⚠ 여기서 고정하는 것은 "우리가 언제 무엇을 부르는가"까지다. VSCode가 그 명령으로 실제로
 *   파일을 다른 그룹에 여는지는 확장 호스트 실측이 확인한다(설계 §11).
 *
 * 실행: npm test
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');

const LOCK = 'workbench.action.lockEditorGroup';
const UNLOCK = 'workbench.action.unlockEditorGroup';
const FOCUS = ['First', 'Second', 'Third', 'Fourth'];

/** 실측한 동작만 가진 탭 그룹 환경. */
function setup() {
    const stub = require('./helpers/vscode-stub');
    const groups = [];
    const listeners = { tabs: [], groups: [] };
    const subscribe = (arr) => (fn) => {
        arr.push(fn);
        return { dispose() { const i = arr.indexOf(fn); if (i >= 0) arr.splice(i, 1); } };
    };
    const env = { active: null, calls: [], logs: [], throwOn: null };

    stub.window.tabGroups = {
        get all() { return groups; },
        get activeTabGroup() { return env.active; },
        onDidChangeTabs: subscribe(listeners.tabs),
        onDidChangeTabGroups: subscribe(listeners.groups),
    };
    stub.commands.executeCommand = async (command, ...args) => {
        env.calls.push({ command, args, activeCol: env.active && env.active.viewColumn });
        if (env.throwOn === command) throw new Error('boom');
        const m = /^workbench\.action\.focus(\w+)EditorGroup$/.exec(command);
        if (m) env.active = groups[FOCUS.indexOf(m[1])];
    };

    const group = (...tabs) => {
        const g = {
            tabs: [],
            activeIndex: tabs.length - 1,
            get viewColumn() { return groups.indexOf(g) + 1; },
            get activeTab() { return g.tabs[g.activeIndex]; },
        };
        for (const t of tabs) { t.group = g; g.tabs.push(t); }
        groups.push(g);
        return g;
    };
    const fire = () => {
        for (const f of [...listeners.tabs]) f({});
        for (const f of [...listeners.groups]) f({});
    };
    const removeTab = (g, t) => { g.tabs = g.tabs.filter((x) => x !== t); g.activeIndex = g.tabs.length - 1; };
    const removeGroup = (g) => { groups.splice(groups.indexOf(g), 1); };

    const panel = () => {
        const p = { active: false, vs: [], ds: [] };
        p.onDidChangeViewState = (fn) => { p.vs.push(fn); return { dispose() { p.vs = p.vs.filter((x) => x !== fn); } }; };
        p.onDidDispose = (fn) => { p.ds.push(fn); return { dispose() {} }; };
        p.becameActive = () => { p.active = true; for (const f of p.vs) f({ webviewPanel: p }); };
        p.disposed = () => { for (const f of p.ds) f(); };
        return p;
    };

    const { mod } = loadTs('util/chat-group-lock.ts');
    const lock = new mod.ChatGroupLock((m) => env.logs.push(m));
    const commands = () => env.calls.map((c) => c.command.replace('workbench.action.', ''));
    return { stub, env, group, fire, removeTab, removeGroup, panel, lock, commands };
}

const chat = () => ({ label: 'CHAT', input: { viewType: 'mainThreadWebview-gtas.chatPanel' } });
const file = (stub, name) => ({ label: name, input: { uri: stub.Uri.file(`/w/${name}`) } });
const webview = () => ({ label: 'OTHER', input: { viewType: 'mainThreadWebview-other.view' } });
const tick = () => new Promise((r) => setImmediate(r));

// ── 잠금 ──

test('채팅이 활성 그룹의 활성 탭이 되면 그 그룹을 인자 없이 잠근다', async () => {
    const { stub, env, group, panel, lock } = setup();
    group(file(stub, 'a.ts'));
    const g2 = group(chat());
    env.active = g2;
    const p = panel();
    lock.attach(p);
    await lock.whenIdle();
    assert.deepStrictEqual(env.calls.map((c) => [c.command, c.args.length, c.activeCol]), [[LOCK, 0, 2]]);
});

/** 실측 — preserveFocus로 만든 패널은 직후 panel.active가 true인데 활성 그룹은 다른 그룹이다. 그것을 믿고 잠그면 사용자가 보던 그룹이 잠긴다. */
test('포커스 없이 연 패널은 잠그지 않는다 — panel.active가 true여도 활성 그룹을 본다', async () => {
    const { stub, env, group, panel, lock, commands } = setup();
    const g1 = group(file(stub, 'a.ts'));
    const g2 = group(chat());
    env.active = g1;
    const p = panel();
    p.active = true;
    lock.attach(p);
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), [], '활성 그룹이 채팅 그룹이 아니면 무동작');

    env.active = g2;
    p.becameActive();
    await lock.whenIdle();
    assert.deepStrictEqual(env.calls.map((c) => [c.command, c.activeCol]), [[LOCK, 2]]);
});

test('탭 목록이 늦게 따라와도 놓치지 않는다 — 목록 변화에서도 확인한다', async () => {
    const { stub, env, group, fire, panel, lock, commands } = setup();
    const g1 = group(file(stub, 'a.ts'));
    env.active = g1;
    const p = panel();
    lock.attach(p);
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), []);
    const g2 = group(chat());
    env.active = g2;
    fire();
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), ['lockEditorGroup']);
});

test('같은 그룹은 패널 수명 동안 한 번만 잠근다 — 사용자가 푼 잠금을 다시 걸지 않는다', async () => {
    const { env, group, fire, panel, lock, commands } = setup();
    const g = group(chat());
    env.active = g;
    const p = panel();
    lock.attach(p);
    for (let i = 0; i < 3; i++) { p.becameActive(); fire(); }
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), ['lockEditorGroup']);
});

// ── 해제 ──

test('닫으면 남은 파일의 URI로 푼다 — 포커스를 옮기지 않는다', async () => {
    const { stub, env, group, removeTab, panel, lock, commands } = setup();
    const g1 = group(file(stub, 'a.ts'));
    const c = chat();
    const g2 = group(file(stub, 'c.ts'), c);
    env.active = g2;
    const p = panel();
    lock.attach(p);
    await lock.whenIdle();
    removeTab(g2, c);
    env.active = g1;
    p.disposed();
    await lock.whenIdle();
    const unlock = env.calls.find((c) => c.command === UNLOCK);
    assert.strictEqual(String(unlock.args[0]), '/w/c.ts');
    assert.ok(!commands().some((c) => c.startsWith('focus')), '포커스 이동이 없어야 한다');
    assert.strictEqual(env.active, g1);
});

/** 실측 — panel.dispose() 직후의 탭 목록에는 채팅 탭이 아직 있다. */
test('dispose 직후 목록이 옛 상태면 따라잡을 때까지 판단을 미룬다', async () => {
    const { stub, env, group, fire, removeTab, panel, lock } = setup();
    const c = chat();
    const g2 = group(file(stub, 'c.ts'), c);
    env.active = g2;
    const p = panel();
    lock.attach(p);
    await lock.whenIdle();
    p.disposed();
    await tick(); await tick();
    assert.ok(!env.calls.some((x) => x.command === UNLOCK), '옛 목록으로 판단하면 안 된다');
    removeTab(g2, c);
    fire();
    await lock.whenIdle();
    assert.strictEqual(String(env.calls.find((x) => x.command === UNLOCK).args[0]), '/w/c.ts');
});

/** 실측 — 그룹째 사라지는데 dispose 시점 목록에는 아직 남아 있다. 그 목록으로 인자 없는 해제나 포커스 우회를 하면 엉뚱한 그룹을 건드린다. */
test('채팅만 있던 그룹은 닫히면 사라진다 — 아무것도 풀지 않는다', async () => {
    const { stub, env, group, fire, removeGroup, panel, lock, commands } = setup();
    const g1 = group(file(stub, 'a.ts'));
    const g2 = group(chat());
    env.active = g2;
    const p = panel();
    lock.attach(p);
    await lock.whenIdle();
    env.active = g1;
    p.disposed();
    await tick();
    removeGroup(g2);
    fire();
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), ['lockEditorGroup']);
});

/** 통합 실측 — 그 사이의 빈 그룹에 focus를 보내면 VSCode가 그 번호의 그룹을 새로 만든다. */
test('탭이 먼저 빠지고 그룹 제거가 나중에 와도 빈 그룹에 포커스를 보내지 않는다', async () => {
    const { stub, env, group, fire, removeTab, removeGroup, panel, lock, commands } = setup();
    const g1 = group(file(stub, 'a.ts'));
    const c = chat();
    const g2 = group(c);
    env.active = g2;
    const p = panel();
    lock.attach(p);
    await lock.whenIdle();
    env.active = g1;
    p.disposed();
    removeTab(g2, c);
    fire();
    await lock.whenIdle();
    removeGroup(g2);
    fire();
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), ['lockEditorGroup']);
});

test('빈 그룹이 닫히지 않는 경우에는 푼다 — 그룹이 하나뿐이거나 빈 그룹 닫기가 꺼졌을 때', async () => {
    for (const [label, closeEmpty, withOther] of [['그룹 하나', true, false], ['닫기 꺼짐', false, true]]) {
        const { stub, env, group, removeTab, panel, lock, commands } = setup();
        stub.__state.config['workbench.editor.closeEmptyGroups'] = closeEmpty;
        if (withOther) group(file(stub, 'a.ts'));
        const c = chat();
        const g = group(c);
        env.active = g;
        const p = panel();
        lock.attach(p);
        await lock.whenIdle();
        removeTab(g, c);
        p.disposed();
        await lock.whenIdle();
        delete stub.__state.config['workbench.editor.closeEmptyGroups'];
        assert.deepStrictEqual(commands(), ['lockEditorGroup', 'unlockEditorGroup'], label);
    }
});

/** URI 해제는 그 파일이 열린 첫 그룹에 작용한다 — 다른 그룹이 풀릴 수 있다. */
test('같은 파일이 다른 그룹에도 열려 있으면 URI를 쓰지 않고 포커스를 잠시 옮겨 푼다', async () => {
    const { stub, env, group, removeTab, panel, lock } = setup();
    const g1 = group(file(stub, 'c.ts'));
    const c = chat();
    const g2 = group(file(stub, 'c.ts'), c);
    env.active = g2;
    const p = panel();
    lock.attach(p);
    await lock.whenIdle();
    removeTab(g2, c);
    env.active = g1;
    p.disposed();
    await lock.whenIdle();
    assert.deepStrictEqual(env.calls.slice(1).map((x) => [x.command, x.args.length, x.activeCol]), [
        ['workbench.action.focusSecondEditorGroup', 0, 1],
        [UNLOCK, 0, 2],                                     // 채팅 그룹이 활성일 때 인자 없이
        ['workbench.action.focusFirstEditorGroup', 0, 2],   // 포커스를 되돌린다
    ]);
    assert.strictEqual(env.active, g1);
});

test('파일이 아닌 탭만 남으면 포커스를 잠시 옮겨 푼다', async () => {
    const { env, group, removeTab, panel, lock, commands } = setup();
    const g1 = group(webview());
    const c = chat();
    const g2 = group(webview(), c);
    env.active = g2;
    const p = panel();
    lock.attach(p);
    await lock.whenIdle();
    removeTab(g2, c);
    env.active = g1;
    p.disposed();
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), [
        'lockEditorGroup', 'focusSecondEditorGroup', 'unlockEditorGroup', 'focusFirstEditorGroup']);
});

test('닫을 때 채팅 그룹이 활성이면 포커스를 옮기지 않고 인자 없이 푼다', async () => {
    const { env, group, removeTab, panel, lock, commands } = setup();
    const c = chat();
    const g = group(webview(), c);
    env.active = g;
    const p = panel();
    lock.attach(p);
    await lock.whenIdle();
    removeTab(g, c);
    p.disposed();
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), ['lockEditorGroup', 'unlockEditorGroup']);
});

test('채팅을 다른 그룹으로 옮기면 옛 그룹을 풀고 새 그룹을 잠근다', async () => {
    const { stub, env, group, removeTab, panel, lock } = setup();
    const a = file(stub, 'a.ts');
    const g1 = group(a);
    const c = chat();
    const g2 = group(file(stub, 'c.ts'), c);
    env.active = g2;
    const p = panel();
    lock.attach(p);
    await lock.whenIdle();
    removeTab(g2, c);
    c.group = g1; g1.tabs.push(c); g1.activeIndex = g1.tabs.length - 1;
    env.active = g1;
    p.becameActive();
    await lock.whenIdle();
    assert.deepStrictEqual(env.calls.map((x) => [x.command, x.args.map(String), x.activeCol]), [
        [LOCK, [], 2],
        [UNLOCK, ['/w/c.ts'], 1],
        [LOCK, [], 1],
    ]);
});

/** 창 복원이 넘긴 패널이 기존 패널을 대체하는 경우(_adopt) — 옛 패널의 dispose를 처리하면 추적이 끊겨 새 패널의 잠금·해제가 멈춘다. */
test('교체된 옛 패널의 dispose는 무시한다 — 새 패널이 그룹을 이어받는다', async () => {
    const { stub, env, group, removeTab, panel, lock, commands } = setup();
    const g1 = group(file(stub, 'a.ts'));
    const c = chat();
    const g2 = group(webview(), c);
    env.active = g2;
    const p1 = panel();
    lock.attach(p1);
    await lock.whenIdle();
    const p2 = panel();
    lock.attach(p2);
    p1.disposed();
    await lock.whenIdle();
    assert.ok(!commands().includes('unlockEditorGroup'), '새 패널이 쓰는 그룹을 풀면 안 된다');

    removeTab(g2, c);
    c.group = g1; g1.tabs.push(c); g1.activeIndex = g1.tabs.length - 1;
    env.active = g1;
    p2.becameActive();
    await lock.whenIdle();
    assert.deepStrictEqual(env.calls.filter((x) => x.command === LOCK).map((x) => x.activeCol), [2, 1],
        '그룹 단위(M17): 채팅 탭이 남아 있는 그룹은 다시 잠그지 않는다 — 추적이 끊겼다면 마지막 1이 없다');
});

// ── 그룹 단위(multi-session-tabs.html M17 · §10 #18) ──
// 음성 대조: 종전 구현(패널 하나 추적)에서는 아래 둘째 테스트가 "해제 보류" 뒤 마지막 탭을 닫아도 풀지 않아 실패한다.

test('같은 그룹에 채팅 탭이 둘이면 하나를 닫아도 그룹은 잠긴 채다', async () => {
    const { stub, env, group, removeTab, panel, lock, commands } = setup();
    const c1 = chat(), c2 = chat();
    const g = group(file(stub, 'c.ts'), c1, c2);
    env.active = g;
    const p1 = panel(), p2 = panel();
    lock.attach(p1); lock.attach(p2);
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), ['lockEditorGroup'], '한 그룹은 한 번만 잠근다');
    removeTab(g, c2);
    p2.disposed();
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), ['lockEditorGroup'], '다른 채팅 탭이 남았으면 풀지 않는다');
    assert.ok(!env.logs.some((m) => m.includes('해제 보류')), '남은 채팅 탭을 "목록이 따라잡지 않음"으로 오판하면 안 된다');
});

test('그룹의 마지막 채팅 탭이 떠나면 푼다 — 앞서 다른 채팅 탭을 닫았어도', async () => {
    const { stub, env, group, removeTab, panel, lock, commands } = setup();
    const c1 = chat(), c2 = chat();
    const g = group(file(stub, 'c.ts'), c1, c2);
    env.active = g;
    const p1 = panel(), p2 = panel();
    lock.attach(p1); lock.attach(p2);
    await lock.whenIdle();
    removeTab(g, c2); p2.disposed();
    await lock.whenIdle();
    removeTab(g, c1); p1.disposed();
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), ['lockEditorGroup', 'unlockEditorGroup']);
    assert.strictEqual(String(env.calls[1].args[0]), '/w/c.ts', '남은 파일의 URI로 푼다(포커스 무변경)');
});

test('채팅 탭 하나를 다른 그룹으로 옮겨도 옛 그룹에 채팅 탭이 남으면 옛 그룹은 잠긴 채다', async () => {
    const { stub, env, group, removeTab, fire, panel, lock, commands } = setup();
    const g1 = group(file(stub, 'a.ts'));
    const c1 = chat(), c2 = chat();
    const g2 = group(file(stub, 'c.ts'), c1, c2);
    env.active = g2;
    const p1 = panel(), p2 = panel();
    lock.attach(p1); lock.attach(p2);
    await lock.whenIdle();
    removeTab(g2, c2);
    c2.group = g1; g1.tabs.push(c2); g1.activeIndex = g1.tabs.length - 1;
    env.active = g1;
    fire();
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), ['lockEditorGroup', 'lockEditorGroup'], '옛 그룹은 풀지 않고 새 그룹을 잠근다');
});

test('명령이 실패해도 예외가 새지 않고 로그에 남는다', async () => {
    const { env, group, panel, lock } = setup();
    const g = group(chat());
    env.active = g;
    env.throwOn = LOCK;
    lock.attach(panel());
    await lock.whenIdle();
    assert.ok(env.logs.some((m) => m.includes('lockEditorGroup') && m.includes('boom')));
});

/** 넘겨받지 못한 복원 탭이 같은 그룹에 남은 경우 등 — 옛 목록으로 포커스를 옮기면 엉뚱한 그룹을 건드리므로 아무것도 하지 않고 로그로 알린다. */
test('목록이 끝내 따라잡지 않으면 풀지 않고 사용자에게 풀 방법을 남긴다', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const { stub, env, group, panel, lock, commands } = setup();
    const g = group(file(stub, 'c.ts'), chat());
    env.active = g;
    const p = panel();
    lock.attach(p);
    await lock.whenIdle();
    p.disposed();
    await tick(); await tick();
    t.mock.timers.tick(2000);
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), ['lockEditorGroup']);
    assert.ok(env.logs.some((m) => m.includes('해제 보류') && m.includes('자물쇠')));
});

/** 2026-11-27 검증에서 발견 — VSCode는 그룹 잠금을 창을 다시 열어도 보존한다. 복원된 채팅 탭이 이번 창에서 활성이 된 적 없이 닫히면 "우리가 잠근 기록"이 없다.
 *  v1.3.x는 잠근 기록과 무관하게 채팅이 살던 그룹을 풀었다. 음성 대조: onDisposed가 `locked`에 있는 그룹만 풀면 실패한다. */
test('이번 창에서 잠근 적 없는 그룹도 마지막 채팅 탭이 떠나면 푼다(이전 창이 잠가 둔 그룹)', async () => {
    const { stub, env, group, removeTab, panel, lock, commands } = setup();
    const g1 = group(file(stub, 'a.ts'));
    const c = chat();
    const g2 = group(file(stub, 'c.ts'), c);
    env.active = g1;
    const p = panel();
    lock.attach(p);
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), [], '활성이 된 적이 없어 잠그지 않았다');
    removeTab(g2, c);
    p.disposed();
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), ['unlockEditorGroup']);
    assert.strictEqual(String(env.calls[0].args[0]), '/w/c.ts');
    void g1;
});

/** 설계 대조 검토(2026-11-27) — 보류한 그룹의 추적을 비우면, 남은(넘겨받지 못한) 채팅 탭이 떠난 뒤에도 풀 주체가 없다. 음성 대조: 보류 때 다시 추적하지 않으면 실패한다. */
test('해제를 보류한 그룹은 계속 추적해, 남은 채팅 탭이 떠나면 푼다', async (t) => {
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const { stub, env, group, fire, removeTab, panel, lock, commands } = setup();
    const c1 = chat(), c2 = chat();
    const g = group(file(stub, 'c.ts'), c1, c2);
    env.active = g;
    const p = panel();
    lock.attach(p);
    await lock.whenIdle();
    removeTab(g, c1);
    p.disposed();
    await tick(); await tick();
    t.mock.timers.tick(2000);
    await lock.whenIdle();
    assert.ok(env.logs.some((m) => m.includes('해제 보류')), '전제: 넘겨받지 못한 채팅 탭이 남아 보류했다');
    removeTab(g, c2);
    fire();
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), ['lockEditorGroup', 'unlockEditorGroup']);
});

/** 실제 VSCode 실측(2026-11-27, 1.148)에서 발견 — 탭 목록 변화가 dispose 통지보다 먼저 처리되면 `observe`가 풀고 `onDisposed`가 또 풀었다
 *  (로그에 "옮겨짐" · "닫음" 해제가 연달아 찍히고 포커스 우회가 두 번 돈다). 음성 대조: `released` 표시를 빼면 해제가 2회다. */
test('탭 목록 변화가 dispose보다 먼저 와도 한 번만 푼다', async () => {
    const { stub, env, group, fire, removeTab, panel, lock, commands } = setup();
    const c = chat();
    const g = group(file(stub, 'c.ts'), c);
    env.active = g;
    const p = panel();
    lock.attach(p);
    await lock.whenIdle();
    removeTab(g, c);
    fire();
    p.disposed();
    await lock.whenIdle();
    assert.deepStrictEqual(commands(), ['lockEditorGroup', 'unlockEditorGroup']);
});
