/*
 * 확장 자동 업데이트 — 알림 판정과 **리로드 제안 시점** 고정.
 *
 * 여기서 막는 것 넷:
 *   ① 같은 버전에 알림이 뜨는 것(눌러도 아무 일이 없는 알림).
 *   ② 건너뛰기가 기억되지 않는 것.
 *   ③ **턴이 도는 동안 리로드를 제안하는 것.** 리로드는 WS를 끊고, 끊기면 그 턴이 서버에서
 *      취소된다(ADR-0007) — 사용자가 시킨 작업이 업데이트 때문에 사라진다.
 *   ④ 미뤄 둔 제안이 **영원히** 미뤄지는 것(턴 종료·재접속 어느 쪽으로든 다시 물어야 한다).
 *
 * 실제 로컬 HTTP 서버로 vsix를 받아 설치까지 태운다. `vscode`만 스텁이다.
 *
 * 실행: npm test  (node --test)
 */
const test = require('node:test');
const assert = require('node:assert');
const http = require('node:http');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const crypto = require('node:crypto');
const { loadTs } = require('./helpers/load-ts');

const { mod, vscode } = loadTs('update/update-notice.ts');
const { UpdateNotifier } = mod;
// ⚠ 턴 상태(`isTurnRunning`)의 실제 소유자는 상태바다. 재접속 재질의를 검증하려면 스텁이
//   아니라 **이것**을 태워야 한다 — 스텁을 손으로 풀면 실제 코드가 하지 않는 일을 대신해
//   주게 되어, 결함이 있어도 통과한다(2026-08-30까지 실제로 그랬다).
const { GtasStatusBar } = loadTs('providers/status-bar.ts').mod;

const BODY = Buffer.from('가짜 vsix'.repeat(32), 'utf8');
const SHA = crypto.createHash('sha256').update(BODY).digest('hex');
const CURRENT = '1.0.2';

async function serve() {
    const server = http.createServer((_req, res) => { res.writeHead(200); res.end(BODY); });
    await new Promise((r) => server.listen(0, '127.0.0.1', r));
    const { port } = server.address();
    return { wsUrl: `ws://127.0.0.1:${port}/ws`, close: () => new Promise((r) => server.close(r)) };
}

/** 알림기 1개 + 조작 가능한 상태. `turnRunning`을 바꾸면 리로드 제안 시점이 갈린다. */
function fixture(wsUrl = 'ws://127.0.0.1:1/ws', isTurnRunning = null) {
    vscode.__reset();
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'deepassist-notice-'));
    const store = new Map();
    const context = {
        extension: { packageJSON: { version: CURRENT } },
        globalState: {
            get: (k, d) => (store.has(k) ? store.get(k) : d),
            update: async (k, v) => { store.set(k, v); },
        },
        globalStorageUri: vscode.Uri.file(dir),
    };
    const box = { turnRunning: false };
    const notifier = new UpdateNotifier(
        context, { log() {} }, wsUrl, isTurnRunning || (() => box.turnRunning));
    return { notifier, box, store, dir };
}

const update = (over = {}) => Object.assign(
    { version: '1.0.3', filename: 'deepassist-1.0.3.vsix', sha256: SHA, size: BODY.length,
      download_path: '/api/client/download' }, over);

const texts = () => vscode.__state.messages.map((m) => m.text);
const reloadCalls = () =>
    vscode.__state.calls.filter((c) => c.command === 'workbench.action.reloadWindow');

test('같은 버전이면 아무것도 알리지 않는다', async () => {
    const { notifier } = fixture();
    await notifier.handleSessionInit({ client_update: update({ version: CURRENT }) });
    assert.deepStrictEqual(vscode.__state.messages, []);
});

test('배포본 필드가 없으면(구버전 서버·미게시) 조용하다', async () => {
    const { notifier } = fixture();
    await notifier.handleSessionInit({ config: {} });
    assert.deepStrictEqual(vscode.__state.messages, []);
});

test('새 버전이면 알리고, 버튼에 지금 업데이트가 있다', async () => {
    const { notifier } = fixture();
    vscode.__state.picks = ['나중에'];
    await notifier.handleSessionInit({ client_update: update({ notes: '끊김 대응' }) });
    assert.strictEqual(vscode.__state.messages.length, 1);
    const m = vscode.__state.messages[0];
    assert.match(m.text, /1\.0\.3/);
    assert.match(m.text, /끊김 대응/);
    assert.ok(m.items.includes('지금 업데이트'));
});

test('재연결마다 같은 알림이 다시 뜨지는 않는다', async () => {
    const { notifier } = fixture();
    vscode.__state.picks = ['나중에'];
    await notifier.handleSessionInit({ client_update: update() });
    await notifier.handleSessionInit({ client_update: update() });
    assert.strictEqual(vscode.__state.messages.length, 1);
});

test('건너뛴 버전은 다음 창에서도 알리지 않는다', async () => {
    const { notifier, store } = fixture();
    vscode.__state.picks = ['이 버전 건너뛰기'];
    await notifier.handleSessionInit({ client_update: update() });
    assert.strictEqual(store.get('deepassist.skippedUpdateVersion'), '1.0.3');

    // 새 창(새 알림기)이라도 조용해야 한다
    vscode.__reset();
    const fresh = new UpdateNotifier(
        { extension: { packageJSON: { version: CURRENT } },
          globalState: { get: (k, d) => (store.has(k) ? store.get(k) : d), update: async () => {} },
          globalStorageUri: vscode.Uri.file(os.tmpdir()) },
        { log() {} }, 'ws://127.0.0.1:1/ws', () => false);
    await fresh.handleSessionInit({ client_update: update() });
    assert.deepStrictEqual(vscode.__state.messages, []);
});

test('서버 최소 요구 버전보다 낮으면 경고로 알리고 건너뛰기를 주지 않는다', async () => {
    const { notifier } = fixture();
    vscode.__state.picks = ['나중에'];
    await notifier.handleSessionInit({ client_update: update({ min_version: '1.0.3' }) });
    const m = vscode.__state.messages[0];
    assert.strictEqual(m.kind, 'warn');
    assert.ok(!m.items.includes('이 버전 건너뛰기'));
});

test('턴이 도는 동안에는 리로드를 제안하지 않고, 끝나면 제안한다', async () => {
    const srv = await serve();
    const { notifier, box } = fixture(srv.wsUrl);
    try {
        box.turnRunning = true;
        vscode.__state.picks = ['지금 업데이트'];
        await notifier.handleSessionInit({ client_update: update() });

        // 설치는 됐지만 리로드 제안은 없어야 한다
        assert.strictEqual(
            vscode.__state.calls.filter((c) => c.command === 'workbench.extensions.installExtension').length,
            1, '설치가 되지 않았다');
        assert.ok(!texts().some((t) => /다시 로드/.test(t)), '턴 실행 중에 리로드를 제안했다');

        box.turnRunning = false;
        vscode.__state.picks = ['지금 다시 로드'];
        await notifier.notifyTurnIdle();
        assert.ok(texts().some((t) => /다시 로드하면 적용/.test(t)), '턴 종료 후에도 묻지 않았다');
        assert.strictEqual(reloadCalls().length, 1);
    } finally { await srv.close(); }
});

/** 턴 도중 끊기면 agent_complete가 영영 오지 않아(ADR-0007) 재접속의 session_init이 미뤄 둔 제안의 재시도 지점이다. 턴 상태를 손으로 풀지 않고 진짜 상태바를 태운다 — 손으로 풀면 setConnected(false)가 플래그를 푸는지 검증하지 못한다(2026-08-30). */
test('턴 도중 끊겨도 재접속(session_init)에서 리로드를 다시 묻는다', async () => {
    const srv = await serve();
    let bar = null;
    const { notifier } = fixture(srv.wsUrl, () => bar.isRunning());
    bar = new GtasStatusBar();
    bar.setConnected(true);
    bar.setRunning('Implementation', 3, 37);
    try {
        vscode.__state.picks = ['지금 업데이트'];
        await notifier.handleSessionInit({ client_update: update() });
        assert.ok(!texts().some((t) => /다시 로드/.test(t)), '턴 실행 중에 리로드를 제안했다');

        bar.setConnected(false);
        bar.setConnected(true);
        vscode.__state.picks = ['나중에'];
        await notifier.handleSessionInit({ client_update: update() });
        assert.ok(texts().some((t) => /다시 로드하면 적용/.test(t)), '재접속에서 다시 묻지 않았다');
    } finally { await srv.close(); }
});

test('gtas.autoUpdate=auto — 묻지 않고 설치하고 리로드만 제안한다', async () => {
    const srv = await serve();
    const { notifier } = fixture(srv.wsUrl);
    try {
        vscode.__state.config['gtas.autoUpdate'] = 'auto';
        vscode.__state.picks = ['나중에'];      // 리로드 제안에 대한 답
        await notifier.handleSessionInit({ client_update: update() });

        assert.ok(!texts().some((t) => /새 버전/.test(t)), 'auto인데 설치를 물었다');
        assert.strictEqual(
            vscode.__state.calls.filter((c) => c.command === 'workbench.extensions.installExtension').length,
            1, 'auto인데 설치하지 않았다');
        assert.ok(texts().some((t) => /다시 로드하면 적용/.test(t)), '리로드 제안이 없다');
    } finally { await srv.close(); }
});

test('gtas.autoUpdate=auto여도 건너뛴 버전은 설치하지 않는다', async () => {
    const srv = await serve();
    const { notifier, store } = fixture(srv.wsUrl);
    try {
        store.set('deepassist.skippedUpdateVersion', '1.0.3');
        vscode.__state.config['gtas.autoUpdate'] = 'auto';
        await notifier.handleSessionInit({ client_update: update() });
        assert.deepStrictEqual(vscode.__state.messages, []);
        assert.deepStrictEqual(vscode.__state.calls, []);
    } finally { await srv.close(); }
});

test('gtas.autoUpdate=off — 알리지도 설치하지도 않는다', async () => {
    const { notifier } = fixture();
    vscode.__state.config['gtas.autoUpdate'] = 'off';
    await notifier.handleSessionInit({ client_update: update() });
    assert.deepStrictEqual(vscode.__state.messages, []);
    assert.deepStrictEqual(vscode.__state.calls, []);
});

/** off는 편의 설정이지 서버와의 계약을 무시하겠다는 뜻이 아니다 — 알리지 않으면 사용자는 왜 안 되는지 알 수 없다. */
test('off여도 서버 최소 요구 미달이면 알린다', async () => {
    const { notifier } = fixture();
    vscode.__state.config['gtas.autoUpdate'] = 'off';
    vscode.__state.picks = ['나중에'];
    await notifier.handleSessionInit({ client_update: update({ min_version: '1.0.3' }) });
    assert.strictEqual(vscode.__state.messages.length, 1);
    assert.strictEqual(vscode.__state.messages[0].kind, 'warn');
});

/** 사용자가 지금 요청한 것이므로 모드를 따르지 않는다. */
test('off여도 수동 확인(checkNow)은 동작한다', async () => {
    const { notifier } = fixture();
    vscode.__state.config['gtas.autoUpdate'] = 'off';
    vscode.__state.picks = ['나중에'];
    await notifier.handleSessionInit({ client_update: update() });
    assert.deepStrictEqual(vscode.__state.messages, []);
    await notifier.checkNow();
    assert.strictEqual(vscode.__state.messages.length, 1);
    assert.ok(vscode.__state.messages[0].items.includes('지금 업데이트'));
});

// ── 서버 payload를 믿지 않는다 (서버가 이미 막지만, 여기가 마지막 방어선이다) ──

/** filename은 그대로 저장 경로가 된다 — 경로 성분이 섞이면 확장 저장소 밖에 파일을 쓴다. */
test('파일명에 경로 성분이 있으면 통째로 무시한다', async () => {
    for (const bad of ['../evil.vsix', 'sub/evil.vsix', '..\\evil.vsix', '.hidden.vsix']) {
        const { notifier } = fixture();
        await notifier.handleSessionInit({ client_update: update({ filename: bad }) });
        assert.deepStrictEqual(vscode.__state.messages, [], `filename=${bad}`);
        assert.deepStrictEqual(vscode.__state.calls, [], `filename=${bad}`);
    }
});

test('해시·크기가 없으면 알리지 않는다 — 검증할 수 없는 설치는 하지 않는다', async () => {
    for (const bad of [{ sha256: '' }, { sha256: 'deadbeef' }, { size: 0 }, { size: -1 }]) {
        const { notifier } = fixture();
        await notifier.handleSessionInit({ client_update: update(bad) });
        assert.deepStrictEqual(vscode.__state.messages, [], JSON.stringify(bad));
    }
});

/** 실행 가능한 code가 없는 환경(PATH 미등록 Windows)이다 — 명령을 복사해 줘도 또 실패하므로 남는 길은 Install from VSIX...뿐이다. */
test('CLI를 못 찾았으면 설치 명령 복사 버튼을 주지 않는다', async () => {
    const srv = await serve();
    const { notifier } = fixture(srv.wsUrl);
    const prevPath = process.env.PATH;
    const prevExec = process.execPath;
    try {
        process.env.PATH = '/nonexistent';
        process.execPath = '/nonexistent/Code.exe';     // 옆에 bin/code가 없다
        vscode.__state.executeThrows = 'No Servers';
        vscode.__state.picks = ['지금 업데이트'];
        await notifier.handleSessionInit({ client_update: update() });

        const err = vscode.__state.messages.find((m) => m.kind === 'error');
        assert.ok(err, '실패를 알리지 않았다');
        assert.ok(err.items.includes('파일 위치 열기'));
        assert.ok(!err.items.includes('설치 명령 복사'),
            '실행할 수 없는 명령을 복사하라고 권하고 있다');
    } finally {
        process.env.PATH = prevPath;
        process.execPath = prevExec;
        await srv.close();
    }
});

/** code …를 복붙하게 하면 PATH 미등록 환경(Windows 기본 설치)에서 또 실패한다 — 자동 설치가 실패한 순간 남는 유일한 길이므로 절대 경로여야 한다. */
test('수동 설치 명령은 찾아낸 CLI의 절대 경로를 쓴다', async () => {
    const srv = await serve();
    const { notifier } = fixture(srv.wsUrl);
    // 지금 도는 VSCode의 CLI를 흉내 내되 실패시켜 수동 경로까지 가게 한다
    const base = fs.mkdtempSync(path.join(os.tmpdir(), 'notice-cli-'));
    const cli = path.join(base, 'VSCode', 'bin', 'code');
    fs.mkdirSync(path.dirname(cli), { recursive: true });
    fs.writeFileSync(cli, '#!/bin/sh\necho "boom" 1>&2\nexit 1\n', { mode: 0o755 });
    const prevExec = process.execPath;
    process.execPath = path.join(base, 'VSCode', 'code');
    try {
        vscode.__state.executeThrows = 'No Servers';
        vscode.__state.picks = ['지금 업데이트', '설치 명령 복사'];
        await notifier.handleSessionInit({ client_update: update() });

        assert.ok(vscode.__state.messages.some((m) => m.kind === 'error'), '실패를 알리지 않았다');
        assert.ok(vscode.__state.clipboard.startsWith(`"${cli}" --install-extension `),
            `절대 경로가 아니다: ${vscode.__state.clipboard}`);
        assert.match(vscode.__state.clipboard, /--force$/);
    } finally {
        process.execPath = prevExec;
        fs.rmSync(base, { recursive: true, force: true });
        await srv.close();
    }
});


test('설치가 실패하면 사유를 드러내고 수동 경로를 준다', async () => {
    const srv = await serve();
    const { notifier } = fixture(srv.wsUrl);
    try {
        vscode.__state.executeThrows = 'installExtension 없음';
        vscode.__state.picks = ['지금 업데이트', '설치 명령 복사'];
        await notifier.handleSessionInit({ client_update: update() });
        const err = vscode.__state.messages.find((m) => m.kind === 'error');
        assert.ok(err, '실패를 알리지 않았다');
        assert.match(err.text, /installExtension 없음/);
        assert.match(vscode.__state.clipboard, /code --install-extension/);
    } finally { await srv.close(); }
});


// ── 기대값의 시점 (2026-09-04 실사고) ────────────────────────────────────────
// 무결성 기대값(size·sha256)은 **접속 시점**의 매니페스트에서 오고, 실제 바이트는 **클릭
// 시점**의 배포본에서 온다. 그 사이에 재게시가 있으면 두 시점이 어긋나 "크기 불일치 — 기대
// 346706, 실제 346735"로 실패한다. 같은 버전으로 다시 게시하면 `notified` 억제 때문에
// 새 알림도 뜨지 않아 그 창은 **영원히** 옛 기대값에 갇힌다.

/** `/api/client/latest`와 `/api/client/download`를 흉내 내는 서버. `gen`을 갈면 재게시다. */
async function servePublisher(initial) {
    const gen = Object.assign({}, initial);
    const server = http.createServer((req, res) => {
        const url = (req.url || '').split('?')[0];
        if (url === '/api/client/latest') {
            if (!gen.body) { res.writeHead(404); res.end('{}'); return; }
            const shown = gen.manifestBody || gen.body;
            res.writeHead(200, { 'content-type': 'application/json' });
            res.end(JSON.stringify({
                version: gen.version,
                filename: `deepassist-${gen.version}.vsix`,
                sha256: crypto.createHash('sha256').update(shown).digest('hex'),
                size: shown.length,
                download_path: '/api/client/download',
                manifest_path: '/api/client/latest',
            }));
            return;
        }
        if (url === '/api/client/download' && gen.body) {
            res.writeHead(200); res.end(gen.body); return;
        }
        res.writeHead(404); res.end('nope');
    });
    await new Promise((r) => server.listen(0, '127.0.0.1', r));
    const { port } = server.address();
    return {
        wsUrl: `ws://127.0.0.1:${port}/ws`, gen,
        close: () => new Promise((r) => server.close(r)),
    };
}

const manifestOf = (body, version = '1.0.3') => ({
    version,
    filename: `deepassist-${version}.vsix`,
    sha256: crypto.createHash('sha256').update(body).digest('hex'),
    size: body.length,
    download_path: '/api/client/download',
    manifest_path: '/api/client/latest',
});

/** 접속 시점(gen1)에 알림을 띄우고 누르기 전에 서버가 gen2로 갈아치운 상황 — 옛 기대값으로 검증하면 크기 불일치로 죽는다. */
test('알림 뒤 같은 버전으로 다시 게시돼도 지금 배포본을 받는다', async () => {
    const OLD = Buffer.from('old body', 'utf8');
    const NEW = Buffer.from('new body, a good deal longer than the old one', 'utf8');
    assert.notStrictEqual(OLD.length, NEW.length);
    const srv = await servePublisher({ version: '1.0.3', body: OLD });
    const { notifier } = fixture(srv.wsUrl);
    try {
        vscode.__state.picks = ['나중에'];
        await notifier.handleSessionInit({ client_update: manifestOf(OLD) });
        assert.strictEqual(vscode.__state.messages.length, 1, '알림이 뜨지 않았다');

        srv.gen.body = NEW;                     // 재게시 — 같은 버전, 다른 바이트

        vscode.__state.picks = ['지금 업데이트', '나중에'];
        await notifier.checkNow();

        const err = vscode.__state.messages.find((m) => m.kind === 'error');
        assert.ok(!err, `설치가 실패했다: ${err && err.text}`);
        assert.strictEqual(
            vscode.__state.calls.filter(
                (c) => c.command === 'workbench.extensions.installExtension').length,
            1, '설치되지 않았다');
    } finally { await srv.close(); }
});

/** 매니페스트와 실물이 어긋난 서버(게시 도중 등) — 설치는 시도조차 하지 않았는데 양쪽 모두 실패라고 알리면 설치 경로를 파게 된다. */
test('다운로드 검증 실패를 "설치 실패"로 보고하지 않는다', async () => {
    const OLD = Buffer.from('old body', 'utf8');
    const NEW = Buffer.from('mismatching body', 'utf8');
    const srv = await servePublisher({ version: '1.0.3', body: NEW, manifestBody: OLD });
    const { notifier } = fixture(srv.wsUrl);
    try {
        vscode.__state.picks = ['지금 업데이트', '나중에'];
        await notifier.handleSessionInit({ client_update: manifestOf(OLD) });

        const err = vscode.__state.messages.find((m) => m.kind === 'error');
        assert.ok(err, '실패를 알리지 않았다');
        assert.ok(!/code CLI|내장 명령/.test(err.text),
            `설치 실패로 오인하게 알린다: ${err.text}`);
        assert.match(err.text, /배포본/);
        assert.deepStrictEqual(
            vscode.__state.calls.filter(
                (c) => c.command === 'workbench.extensions.installExtension'),
            [], '검증에 실패했는데 설치를 시도했다');
    } finally { await srv.close(); }
});


// ── 재확인이 만든 새 경로 (2026-09-04 검증에서 발견) ─────────────────────────
//
// 내려받기 직전에 매니페스트를 다시 읽게 되면서, 알림 당시와 **다른 배포본**을 설치할 수 있게
// 됐다. 그 자체가 목적이지만, 서버가 **롤백**하면 사용자는 "새 버전이 있습니다"를 보고 눌렀는데
// 더 낮은 버전이 깔린다 — 동의한 적 없는 다운그레이드다. 재확인 전에는 알림이 isNewerVersion
// 게이트를 통과해야만 떴으므로 구조적으로 불가능했다.

test('알림 뒤 설치본보다 낮은 버전으로 롤백되면 설치하지 않는다', async () => {
    const OLD = Buffer.from('offered build');
    const ROLLED = Buffer.from('rolled back build');
    const srv = await servePublisher({ version: '1.0.9', body: OLD });
    const { notifier } = fixture(srv.wsUrl);        // 설치본은 CURRENT(1.0.2)
    try {
        vscode.__state.picks = ['나중에'];
        await notifier.handleSessionInit({ client_update: manifestOf(OLD, '1.0.9') });

        // 롤백 — 설치본(1.0.2)보다 낮은 1.0.1을 게시했다
        srv.gen.version = '1.0.1';
        srv.gen.body = ROLLED;

        vscode.__state.picks = ['지금 업데이트', '나중에'];
        await notifier.checkNow();

        assert.deepStrictEqual(
            vscode.__state.calls.filter(
                (c) => c.command === 'workbench.extensions.installExtension'),
            [], '동의한 적 없는 다운그레이드가 설치됐다');
        assert.ok(texts().some((t) => /내려갔습니다/.test(t)),
            `왜 아무 일도 없었는지 알리지 않았다: ${texts().join(' | ')}`);
    } finally { await srv.close(); }
});

/** 알림은 1.0.9였는데 지금은 1.0.5 — 그래도 설치본(1.0.2)보다 높으니 받는 것이 맞다. */
test('롤백이어도 설치본보다 높으면 그대로 설치한다 — 과잉 차단 금지', async () => {
    const OLD = Buffer.from('offered build');
    const MID = Buffer.from('slightly older but still newer');
    const srv = await servePublisher({ version: '1.0.9', body: OLD });
    const { notifier } = fixture(srv.wsUrl);
    try {
        vscode.__state.picks = ['나중에'];
        await notifier.handleSessionInit({ client_update: manifestOf(OLD, '1.0.9') });
        srv.gen.version = '1.0.5';
        srv.gen.body = MID;
        vscode.__state.picks = ['지금 업데이트', '나중에'];
        await notifier.checkNow();
        assert.strictEqual(
            vscode.__state.calls.filter(
                (c) => c.command === 'workbench.extensions.installExtension').length,
            1, '받아도 되는 것을 막았다');
    } finally { await srv.close(); }
});

/** 진행률 알림은 내려받기 시작에야 뜬다 — 그 앞의 재확인 HTTP(최대 10초)를 덮지 않으면 클릭 후 화면이 조용하다("먹통" 신고). */
test('재확인 구간에도 표시가 있다 — 버튼을 눌렀는데 무반응으로 보이지 않게', async () => {
    const BODY = Buffer.from('body');
    const srv = await servePublisher({ version: '1.0.3', body: BODY });
    const { notifier } = fixture(srv.wsUrl);
    try {
        vscode.__state.picks = ['지금 업데이트', '나중에'];
        await notifier.handleSessionInit({ client_update: manifestOf(BODY) });
        const titles = vscode.__state.progressTitles;
        assert.ok(titles.some((t) => /확인 중/.test(t)),
            `재확인 구간이 표시되지 않는다: ${JSON.stringify(titles)}`);
        assert.ok(titles.some((t) => /내려받는 중/.test(t)),
            `내려받기 표시가 사라졌다: ${JSON.stringify(titles)}`);
    } finally { await srv.close(); }
});

/*
 * 다시 로드한 뒤의 적용 확인 — "설치 명령이 0으로 끝났다"는 "새 버전이 돈다"가 아니다.
 * 확장 폴더 · 프로필이 어긋나면 CLI가 성공을 보고하고 창은 구버전으로 떠, 재접속마다 같은 알림이 되풀이됐다(2026-11-28 실제 VSCode 실측).
 */
const PENDING = 'deepassist.pendingUpdate';

test('설치가 끝나면 다음 활성화에서 대조할 기록을 남긴다', async () => {
    const srv = await serve();
    const { notifier, store } = fixture(srv.wsUrl);
    try {
        vscode.__state.picks = ['지금 업데이트', '나중에'];
        await notifier.handleSessionInit({ client_update: update() });
        const p = store.get(PENDING);
        assert.ok(p, '기록이 없다');
        assert.deepStrictEqual([p.version, p.from, p.via], ['1.0.3', CURRENT, 'command']);
        assert.ok(p.path && p.path.endsWith('deepassist-1.0.3.vsix'), p.path);
    } finally { await srv.close(); }
});

test('다시 로드한 창이 그 버전이면 기록만 지우고 아무것도 띄우지 않는다', async () => {
    const { notifier, store } = fixture();
    store.set(PENDING, { version: CURRENT, from: '1.0.1', via: 'cli', path: '/x.vsix' });
    await notifier.checkAppliedAfterReload();
    assert.strictEqual(store.get(PENDING), undefined);
    assert.deepStrictEqual(vscode.__state.messages, []);
});

test('다시 로드한 창이 아직 구버전이면 경고하고 받아 둔 파일로 안내한다 — 같은 알림을 되풀이하지 않는다', async () => {
    const { notifier, store } = fixture();
    store.set(PENDING, { version: '1.0.3', from: CURRENT, via: 'cli', path: '/tmp/deepassist-1.0.3.vsix' });
    vscode.__state.picks = ['파일 위치 열기'];
    await notifier.checkAppliedAfterReload();
    assert.strictEqual(store.get(PENDING), undefined, '다음 활성화에서 또 경고하면 안 된다');
    const warn = vscode.__state.messages.find((m) => /아직 v1\.0\.2/.test(m.text));
    assert.ok(warn, JSON.stringify(vscode.__state.messages));
    assert.match(warn.text, /Install from VSIX/);
    assert.ok(vscode.__state.calls.some((c) => c.command === 'revealFileInOS'), '파일 위치를 열지 않았다');

    vscode.__state.messages = [];
    await notifier.handleSessionInit({ client_update: update() });
    assert.ok(!texts().some((t) => /새 버전 v1\.0\.3/.test(t)), '같은 경로로 다시 깔게 하는 알림이 되풀이됐다');
});

test('기록이 없거나 형식이 깨졌으면 아무것도 하지 않는다', async () => {
    for (const bad of [undefined, null, 'x', { version: '' }, { version: 'abc' }]) {
        const { notifier, store } = fixture();
        if (bad !== undefined) store.set(PENDING, bad);
        await notifier.checkAppliedAfterReload();
        assert.deepStrictEqual(vscode.__state.messages, [], JSON.stringify(bad));
    }
});
