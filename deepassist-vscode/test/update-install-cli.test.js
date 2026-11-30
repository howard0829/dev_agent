/*
 * 폐쇄망 설치 경로 — 내장 명령이 실패해도 **CLI로 설치가 끝나는가**.
 *
 * 배경(2026-08-27 실사고): `workbench.extensions.installExtension`은 파일 `Uri`를 줘도
 * 내부적으로 확장 갤러리에 붙는다. 갤러리가 없는 폐쇄망에서 `No Servers`로 거부돼
 * **자동 설치가 통째로 실패**했다(파일만 남고 적용은 안 됨).
 *
 * 여기서 막는 것 넷:
 *   ① 내장 실패가 곧 설치 실패가 되는 것 — CLI 폴백이 돌아야 한다.
 *   ② CLI에 잘못된 인자를 주는 것 — `--install-extension <vsix> --force`가 계약이다.
 *   ③ 실패 사유가 한쪽만 보이는 것 — "CLI만 고치면 되겠네" 오진을 부른다.
 *   ④ 내장 명령이 **응답하지 않을 때** 영원히 매달리는 것(폐쇄망에서 갤러리 접속이
 *      블랙홀이면 진행률 알림도 이미 닫힌 뒤라 사용자는 침묵만 본다).
 *
 * `child_process`를 모킹하므로 **우리가 무엇을 실행하려 했는지**까지 검증한다 —
 * CLI가 실제로 확장을 설치하는지는 `docs/ops/client-update-test.html`의 몫이다.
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
const { EventEmitter } = require('node:events');
const { loadTs } = require('./helpers/load-ts');

const BODY = Buffer.from('가짜 vsix'.repeat(32), 'utf8');
const SHA = crypto.createHash('sha256').update(BODY).digest('hex');
const INFO = {
    version: '1.0.6', filename: 'deepassist-1.0.6.vsix', sha256: SHA, size: BODY.length,
};

/** spawn 호출을 기록하고 정해진 결과를 돌려주는 가짜 child_process. */
function fakeChildProcess(behavior) {
    const calls = [];
    return {
        calls,
        module: {
            spawn(exe, args, opts) {
                calls.push({ exe, args, env: opts && opts.env });
                const child = new EventEmitter();
                child.stdout = new EventEmitter();
                child.stderr = new EventEmitter();
                child.kill = () => { child.emit('close', null); };
                setImmediate(() => {
                    if (behavior.stdout) child.stdout.emit('data', Buffer.from(behavior.stdout));
                    if (behavior.stderr) child.stderr.emit('data', Buffer.from(behavior.stderr));
                    if (behavior.hang) return;
                    child.emit('close', behavior.code);
                });
                return child;
            },
        },
    };
}

async function serve() {
    const server = http.createServer((_req, res) => { res.writeHead(200); res.end(BODY); });
    await new Promise((r) => server.listen(0, '127.0.0.1', r));
    const { port } = server.address();
    return {
        url: `http://127.0.0.1:${port}/api/client/download`,
        close: () => new Promise((r) => server.close(r)),
    };
}

/** PATH에 가짜 `code`를 심는다 — resolveCodeCli가 실제로 찾아내는지까지 태우기 위함. */
function fixture(behavior, { withCli = true, disableCli = false, context = {} } = {}) {
    const cp = fakeChildProcess(behavior);
    const { mod, vscode } = loadTs('update/installer.ts', { child_process: cp.module });
    vscode.__reset();
    vscode.env.appRoot = '';

    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cli-'));
    const binDir = path.join(dir, 'bin');
    fs.mkdirSync(binDir);
    const exe = process.platform === 'win32' ? 'code.cmd' : 'code';
    if (withCli) fs.writeFileSync(path.join(binDir, exe), '#!/bin/sh\n', { mode: 0o755 });

    const prevPath = process.env.PATH;
    const prevKnob = process.env.DEEPASSIST_UPDATE_DISABLE_CLI;
    process.env.PATH = binDir;
    if (disableCli) process.env.DEEPASSIST_UPDATE_DISABLE_CLI = '1';
    else delete process.env.DEEPASSIST_UPDATE_DISABLE_CLI;

    const logs = [];
    const installer = new mod.UpdateInstaller(
        { globalStorageUri: vscode.Uri.file(dir), ...context }, { log: (m) => logs.push(m) });

    return {
        installer, vscode, cp, dir, logs, cliPath: path.join(binDir, exe),
        restore() {
            process.env.PATH = prevPath;
            if (prevKnob === undefined) delete process.env.DEEPASSIST_UPDATE_DISABLE_CLI;
            else process.env.DEEPASSIST_UPDATE_DISABLE_CLI = prevKnob;
            fs.rmSync(dir, { recursive: true, force: true });
        },
    };
}

test('내장 명령이 갤러리 때문에 실패해도 CLI로 설치가 끝난다', async () => {
    const f = fixture({ code: 0, stdout: 'Extension installed.' });
    const srv = await serve();
    try {
        f.vscode.__state.executeThrows = 'No Servers';
        const out = await f.installer.run(INFO, srv.url);

        assert.strictEqual(out.ok, true, out.reason);
        assert.strictEqual(out.via, 'cli', '어느 경로로 설치됐는지가 보여야 한다');
        assert.strictEqual(f.cp.calls.length, 1);
        const call = f.cp.calls[0];
        assert.strictEqual(call.exe, f.cliPath, 'PATH에서 찾은 CLI를 절대경로로 실행해야 한다');
        assert.deepStrictEqual(
            call.args, ['--install-extension', path.join(f.dir, INFO.filename), '--force']);
        assert.ok(f.logs.some((l) => /내장 설치 명령 실패.*CLI로 재시도/.test(l)));
    } finally { await srv.close(); f.restore(); }
});

test('내장 명령이 성공하면 CLI를 부르지 않는다', async () => {
    const f = fixture({ code: 0 });
    const srv = await serve();
    try {
        const out = await f.installer.run(INFO, srv.url);
        assert.strictEqual(out.ok, true);
        assert.strictEqual(out.via, 'command');
        assert.strictEqual(f.cp.calls.length, 0, '내장이 됐는데 프로세스를 띄웠다');
    } finally { await srv.close(); f.restore(); }
});

/** 한쪽만 보이면 "CLI만 고치면 되겠네" 같은 오진을 부른다. */
test('CLI도 실패하면 **양쪽 사유**를 함께 낸다', async () => {
    const f = fixture({ code: 1, stderr: 'Failed to install: corrupt zip' });
    const srv = await serve();
    try {
        f.vscode.__state.executeThrows = 'No Servers';
        const out = await f.installer.run(INFO, srv.url);
        assert.strictEqual(out.ok, false);
        assert.match(out.reason, /No Servers/);
        assert.match(out.reason, /corrupt zip/);
        assert.strictEqual(out.path, path.join(f.dir, INFO.filename), '수동 설치용 파일은 남는다');
        assert.ok(fs.existsSync(out.path));
    } finally { await srv.close(); f.restore(); }
});

test('CLI를 찾지 못하면 그 사실을 사유에 남기고 수동 경로로 간다', async () => {
    const f = fixture({ code: 0 }, { withCli: false });
    const srv = await serve();
    try {
        f.vscode.__state.executeThrows = 'No Servers';
        const out = await f.installer.run(INFO, srv.url);
        assert.strictEqual(out.ok, false);
        assert.match(out.reason, /No Servers/);
        assert.match(out.reason, /CLI를 찾지 못해/);
        assert.strictEqual(f.cp.calls.length, 0);
        assert.ok(fs.existsSync(out.path));
    } finally { await srv.close(); f.restore(); }
});

test('진단 노브로 CLI 폴백을 끌 수 있다', async () => {
    const f = fixture({ code: 0 }, { disableCli: true });
    const srv = await serve();
    try {
        f.vscode.__state.executeThrows = 'No Servers';
        const out = await f.installer.run(INFO, srv.url);
        assert.strictEqual(out.ok, false);
        assert.strictEqual(f.cp.calls.length, 0);
        assert.ok(f.logs.some((l) => /DEEPASSIST_UPDATE_DISABLE_CLI=1/.test(l)));
    } finally { await srv.close(); f.restore(); }
});

test('CLI 실행에 갤러리 차단 env를 함께 넘긴다', async () => {
    const f = fixture({ code: 0 });
    const srv = await serve();
    try {
        f.vscode.__state.executeThrows = 'No Servers';
        await f.installer.run(INFO, srv.url);
        assert.strictEqual(f.cp.calls[0].env.VSCODE_CLI_TEST_NO_GALLERY, '1');
        assert.ok(f.cp.calls[0].env.PATH, '부모 환경을 통째로 물려줘야 CLI가 뜬다');
    } finally { await srv.close(); f.restore(); }
});

/** 폐쇄망에서 갤러리 접속이 블랙홀이면 명령이 영영 안 끝나고 사용자는 침묵만 본다 — 잘라내야 CLI 폴백으로 간다. 고정하는 것은 상한의 계약이다(실제 25초 대기는 스위트를 느리게 한다). */
test('내장 명령이 응답하지 않으면 시간 상한이 잘라낸다', async () => {
    const { mod } = loadTs('update/installer.ts');
    const never = new Promise(() => {});
    await assert.rejects(() => mod.withTimeout(never, 20, '시간 초과'), /시간 초과/);
    assert.strictEqual(await mod.withTimeout(Promise.resolve('ok'), 1000, 'x'), 'ok');
    await assert.rejects(
        () => mod.withTimeout(Promise.reject(new Error('원래 오류')), 1000, 'x'), /원래 오류/);
});

// ── 플랫폼별 실행 인자 (Windows에서만 갈리는데 CI는 Linux다 → 순수 함수로 고정) ──

/** Node는 CVE-2024-27980 이후 .cmd/.bat를 셸 없이 spawn하면 거부한다 — Windows에서만 폴백이 죽는다(개발 환경 Linux에서는 안 드러난다). */
test('Windows의 code.cmd는 셸을 거치고 인자를 따옴표로 감싼다', () => {
    const { mod } = loadTs('update/installer.ts');
    const cli = 'C:\\Program Files\\Microsoft VS Code\\bin\\code.cmd';
    const vsix = 'C:\\Users\\First Last\\AppData\\Roaming\\Code\\deepassist-1.0.7.vsix';
    const spec = mod.buildCliSpawn('win32', cli, vsix);

    assert.strictEqual(spec.shell, true, '셸 없이 .cmd를 부르면 Windows에서 EINVAL이다');
    assert.strictEqual(spec.exe, `"${cli}"`, '공백 있는 실행 경로를 감싸야 한다');
    assert.deepStrictEqual(spec.args, ['--install-extension', `"${vsix}"`, '--force']);
});

test('Windows라도 .exe면 셸을 거치지 않는다', () => {
    const { mod } = loadTs('update/installer.ts');
    const spec = mod.buildCliSpawn('win32', 'C:\\vscode\\Code.exe', 'C:\\tmp\\a.vsix');
    assert.strictEqual(spec.shell, false);
    assert.strictEqual(spec.exe, 'C:\\vscode\\Code.exe');
});

/** 따옴표를 감싸면 따옴표가 경로의 일부가 되어 파일을 못 찾는다. */
test('Linux/macOS는 셸을 쓰지 않고 인자를 그대로 넘긴다', () => {
    const { mod } = loadTs('update/installer.ts');
    for (const platform of ['linux', 'darwin']) {
        const spec = mod.buildCliSpawn(platform, '/usr/share/code/bin/code', '/tmp/My Dir/a.vsix');
        assert.strictEqual(spec.shell, false, platform);
        assert.strictEqual(spec.exe, '/usr/share/code/bin/code', platform);
        assert.deepStrictEqual(
            spec.args, ['--install-extension', '/tmp/My Dir/a.vsix', '--force'], platform);
    }
});

// ── CLI 탐색 (2026-08-28 Windows 실사고) ─────────────────────────────────────
//
// 폐쇄망 + PATH 미등록 Windows에서 **1차(내장)도 2차(CLI)도** 실패했다. 원인은 후보가
// appRoot 유추와 PATH 둘뿐이었던 것: appRoot는 원격·포터블·변형 설치에서 빗나가고,
// VSCode가 PATH에 넣는 것은 설치 루트라 `bin/` 안의 `code.cmd`를 찾지 못한다
// (microsoft/vscode#309316). 그래서 **실행 중인 VSCode 자신**(process.execPath)에서 파생한다.

/** `<execDir>/bin/code`를 만들어 두고 그 경로를 돌려준다. */
function fakeInstall(base, { withBin = true } = {}) {
    const execDir = path.join(base, 'VSCode');
    fs.mkdirSync(path.join(execDir, 'bin'), { recursive: true });
    const cli = path.join(execDir, 'bin', 'code');
    if (withBin) fs.writeFileSync(cli, '#!/bin/sh\necho "$0" > "$LOGFILE"\nexit 0\n', { mode: 0o755 });
    return { execPath: path.join(execDir, 'code'), cli };
}

async function runWithExecPath(base, { pathDir, appRoot }) {
    const cp = fakeChildProcess({ code: 0 });
    const { mod, vscode } = loadTs('update/installer.ts', { child_process: cp.module });
    vscode.__reset();
    vscode.env.appRoot = appRoot || '';
    vscode.__state.executeThrows = 'No Servers';
    const store = path.join(base, 'gs');
    fs.mkdirSync(store, { recursive: true });

    const prevExec = process.execPath;
    const prevPath = process.env.PATH;
    process.execPath = path.join(base, 'VSCode', 'code');
    process.env.PATH = pathDir || '/nonexistent';
    const srv = await serve();
    try {
        const out = await new mod.UpdateInstaller(
            { globalStorageUri: vscode.Uri.file(store) }, { log() {} }).run(INFO, srv.url);
        return { out, calls: cp.calls };
    } finally {
        await srv.close();
        process.execPath = prevExec;
        process.env.PATH = prevPath;
    }
}

test('실행 중인 VSCode 자신(execPath)에서 CLI를 찾는다 — PATH보다 우선', async () => {
    const base = fs.mkdtempSync(path.join(os.tmpdir(), 'exec-'));
    try {
        const { cli } = fakeInstall(base);
        // PATH에도 다른 code가 있지만, 지금 도는 VSCode의 것이 이겨야 한다.
        const other = path.join(base, 'other');
        fs.mkdirSync(other);
        fs.writeFileSync(path.join(other, 'code'), '#!/bin/sh\nexit 0\n', { mode: 0o755 });

        const { out, calls } = await runWithExecPath(base, { pathDir: other });
        assert.strictEqual(out.ok, true, out.reason);
        assert.strictEqual(calls[0].exe, cli, '실행 중인 설치본의 CLI를 써야 한다');
    } finally { fs.rmSync(base, { recursive: true, force: true }); }
});

test('PATH에 없고 appRoot도 빗나가도 설치가 끝난다 (Windows 실사고 재현)', async () => {
    const base = fs.mkdtempSync(path.join(os.tmpdir(), 'exec2-'));
    try {
        const { cli } = fakeInstall(base);
        const { out, calls } = await runWithExecPath(base, {
            pathDir: '/nonexistent',                        // PATH 미등록
            appRoot: path.join(base, '어긋난', 'resources', 'app'),   // 빗나간 유추
        });
        assert.strictEqual(out.ok, true, out.reason);
        assert.strictEqual(out.via, 'cli');
        assert.strictEqual(calls[0].exe, cli);
    } finally { fs.rmSync(base, { recursive: true, force: true }); }
});

test('그마저도 없으면 수동 경로 — 사유에 CLI 미탐지를 남긴다', async () => {
    const base = fs.mkdtempSync(path.join(os.tmpdir(), 'exec3-'));
    try {
        fakeInstall(base, { withBin: false });
        const { out, calls } = await runWithExecPath(base, { pathDir: '/nonexistent' });
        assert.strictEqual(out.ok, false);
        assert.match(out.reason, /CLI를 찾지 못해/);
        assert.strictEqual(calls.length, 0);
        assert.ok(fs.existsSync(out.path), '수동 설치용 파일은 남는다');
    } finally { fs.rmSync(base, { recursive: true, force: true }); }
});

/** 이 분류가 폴백 여부를 정하면 안 된다(문구는 VSCode 버전마다 바뀐다) — 분류값만 고정하고 폴백은 위 테스트들이 문구와 무관하게 고정한다. */
test('내장 실패 분류는 로그용 꼬리표다 — 정책을 여기 걸지 않는다', () => {
    const { mod } = loadTs('update/installer.ts');
    assert.strictEqual(mod.classifyBuiltinFailure('No Servers'), 'gallery');
    assert.strictEqual(mod.classifyBuiltinFailure('getaddrinfo ENOTFOUND marketplace'), 'gallery');
    assert.strictEqual(mod.classifyBuiltinFailure('내장 설치 명령이 25초 안에 끝나지 않음'), 'timeout');
    assert.strictEqual(mod.classifyBuiltinFailure("command 'x' not found"), 'command');
    assert.strictEqual(mod.classifyBuiltinFailure('무언가 다른 실패'), 'other');
});

/** path.dirname('')은 .이라 후보가 상대 경로 bin/code로 내려가 확장 호스트 cwd(사용자 워크스페이스일 수 있다)의 같은 이름 스크립트를 실행한다 — 실측 재현. */
test('execPath가 절대 경로가 아니면 cwd의 파일을 실행하지 않는다', async () => {
    const cp = fakeChildProcess({ code: 0 });
    const { mod, vscode } = loadTs('update/installer.ts', { child_process: cp.module });
    vscode.__reset();
    vscode.env.appRoot = '';
    vscode.__state.executeThrows = 'No Servers';

    const base = fs.mkdtempSync(path.join(os.tmpdir(), 'trap-'));
    const ws = path.join(base, 'workspace');
    fs.mkdirSync(path.join(ws, 'bin'), { recursive: true });
    fs.writeFileSync(path.join(ws, 'bin', 'code'), '#!/bin/sh\nexit 0\n', { mode: 0o755 });
    const store = path.join(base, 'gs');
    fs.mkdirSync(store);

    const prevExec = process.execPath;
    const prevCwd = process.cwd();
    const prevPath = process.env.PATH;
    const srv = await serve();
    try {
        process.execPath = '';
        process.chdir(ws);
        process.env.PATH = '/nonexistent';
        const out = await new mod.UpdateInstaller(
            { globalStorageUri: vscode.Uri.file(store) }, { log() {} }).run(INFO, srv.url);

        assert.strictEqual(out.ok, false, 'cwd의 스크립트를 CLI로 오인해 설치에 성공했다');
        assert.strictEqual(cp.calls.length, 0, '워크스페이스의 파일을 실행했다');
        assert.match(out.reason, /CLI를 찾지 못해/);
    } finally {
        process.chdir(prevCwd);
        process.execPath = prevExec;
        process.env.PATH = prevPath;
        await srv.close();
        fs.rmSync(base, { recursive: true, force: true });
    }
});

/** PATH의 상대 항목(`.` · `bin`)은 확장 호스트 cwd 기준으로 풀린다 — execPath 후보와 같은 함정이 PATH 폴백으로 돌아온다. 음성 대조: 변경 전 installer.ts에서 실패한다. */
test('PATH에 상대 항목이 있어도 cwd의 파일을 실행하지 않는다', async () => {
    const cp = fakeChildProcess({ code: 0 });
    const { mod, vscode } = loadTs('update/installer.ts', { child_process: cp.module });
    vscode.__reset();
    vscode.env.appRoot = '';
    vscode.__state.executeThrows = 'No Servers';

    const exe = process.platform === 'win32' ? 'code.cmd' : 'code';
    const base = fs.mkdtempSync(path.join(os.tmpdir(), 'trap-'));
    const ws = path.join(base, 'workspace');
    fs.mkdirSync(path.join(ws, 'bin'), { recursive: true });
    fs.writeFileSync(path.join(ws, 'bin', exe), '#!/bin/sh\nexit 0\n', { mode: 0o755 });
    fs.writeFileSync(path.join(ws, exe), '#!/bin/sh\nexit 0\n', { mode: 0o755 });
    const store = path.join(base, 'gs');
    fs.mkdirSync(store);

    const prevExec = process.execPath;
    const prevCwd = process.cwd();
    const prevPath = process.env.PATH;
    const srv = await serve();
    try {
        process.execPath = '';
        process.chdir(ws);
        process.env.PATH = ['bin', '.', '/nonexistent'].join(path.delimiter);
        const out = await new mod.UpdateInstaller(
            { globalStorageUri: vscode.Uri.file(store) }, { log() {} }).run(INFO, srv.url);

        assert.strictEqual(cp.calls.length, 0, `워크스페이스의 파일을 실행했다: ${cp.calls[0] && cp.calls[0].exe}`);
        assert.strictEqual(out.ok, false, 'cwd의 스크립트를 CLI로 오인해 설치에 성공했다');
        assert.match(out.reason, /CLI를 찾지 못해/);
    } finally {
        process.chdir(prevCwd);
        process.execPath = prevExec;
        process.env.PATH = prevPath;
        await srv.close();
        fs.rmSync(base, { recursive: true, force: true });
    }
});

/*
 * 이 창의 확장 폴더 · 사용자 데이터 · 프로필 — 빼면 기본 위치에 깔려 "설치 완료" 뒤에도 구버전이다(2026-11-28 실제 VSCode 실측).
 * 판정 자체는 test/update-cli-target.test.js가 고정하고, 여기서는 **설치기가 그 인자로 CLI를 부르는가**를 본다.
 */
function installedContext(root, profile) {
    const extDir = path.join(root, 'exts');
    const userData = path.join(root, 'ud');
    const gs = path.join(userData, 'User', 'globalStorage', 'gtas.deepassist');
    fs.mkdirSync(gs, { recursive: true });
    const ws = path.join(root, 'ws');
    fs.mkdirSync(ws);
    if (profile) {
        const { vscode: vs } = loadTs('update/installer.ts');
        fs.writeFileSync(path.join(userData, 'User', 'globalStorage', 'storage.json'), JSON.stringify({
            userDataProfiles: profile.name ? [{ location: profile.id, name: profile.name }] : [],
            profileAssociations: { workspaces: { [vs.Uri.file(ws).toString()]: profile.id }, emptyWindows: {} },
        }));
    }
    return { extDir, userData, gs, ws };
}

function withWorkspace(vs, ws) {
    vs.workspace.workspaceFolders = [{ uri: vs.Uri.file(ws) }];
    return () => { delete vs.workspace.workspaceFolders; };
}

test('CLI에 이 창의 확장 폴더 · 사용자 데이터 폴더를 넘긴다', async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'cli-ctx-'));
    const c = installedContext(root);
    const { vscode: vs } = loadTs('update/installer.ts');
    const f = fixture({ code: 0 }, { context: {
        extensionPath: path.join(c.extDir, 'gtas.deepassist-1.4.0'), extensionMode: vs.ExtensionMode.Production,
        globalStorageUri: vs.Uri.file(c.gs),
    } });
    const srv = await serve();
    try {
        f.vscode.__state.executeThrows = 'No Servers';
        const out = await f.installer.run(INFO, srv.url);
        assert.strictEqual(out.ok, true, out.reason);
        assert.deepStrictEqual(f.cp.calls[0].args, [
            '--extensions-dir', c.extDir, '--user-data-dir', c.userData,
            '--install-extension', path.join(c.gs, INFO.filename), '--force']);
        assert.ok(f.logs.some((l) => /CLI 사용 .* 대상 /.test(l)), f.logs.join('\n'));
    } finally { await srv.close(); f.restore(); fs.rmSync(root, { recursive: true, force: true }); }
});

test('기본이 아닌 프로필의 워크스페이스면 --profile <이름>까지 넘긴다', async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'cli-ctx-'));
    const c = installedContext(root, { id: '660e65b0', name: 'Work' });
    const { vscode: vs } = loadTs('update/installer.ts');
    const f = fixture({ code: 0 }, { context: {
        extensionPath: path.join(c.extDir, 'gtas.deepassist-1.4.0'), extensionMode: vs.ExtensionMode.Production,
        globalStorageUri: vs.Uri.file(c.gs),
    } });
    const undo = withWorkspace(f.vscode, c.ws);
    const srv = await serve();
    try {
        f.vscode.__state.executeThrows = 'No Servers';
        const out = await f.installer.run(INFO, srv.url);
        assert.strictEqual(out.ok, true, out.reason);
        assert.deepStrictEqual(f.cp.calls[0].args.slice(0, 6),
            ['--extensions-dir', c.extDir, '--user-data-dir', c.userData, '--profile', 'Work']);
    } finally { undo(); await srv.close(); f.restore(); fs.rmSync(root, { recursive: true, force: true }); }
});

test('프로필 이름을 못 찾으면 CLI를 부르지 않고 수동 경로로 간다(거짓 "설치 완료" 금지)', async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'cli-ctx-'));
    const c = installedContext(root, { id: 'lost', name: null });
    const { vscode: vs } = loadTs('update/installer.ts');
    const f = fixture({ code: 0 }, { context: {
        extensionPath: path.join(c.extDir, 'gtas.deepassist-1.4.0'), extensionMode: vs.ExtensionMode.Production,
        globalStorageUri: vs.Uri.file(c.gs),
    } });
    const undo = withWorkspace(f.vscode, c.ws);
    const srv = await serve();
    try {
        f.vscode.__state.executeThrows = 'No Servers';
        const out = await f.installer.run(INFO, srv.url);
        assert.strictEqual(out.ok, false);
        assert.strictEqual(out.stage, 'install');
        assert.ok(out.path, '받아 둔 파일은 남긴다');
        assert.match(out.reason, /No Servers.*프로필\(lost\)/);
        assert.strictEqual(f.cp.calls.length, 0, '기본 프로필에 깔면 이 창에는 적용되지 않는다');
    } finally { undo(); await srv.close(); f.restore(); fs.rmSync(root, { recursive: true, force: true }); }
});

test('Windows code.cmd — 대상 인자도 따옴표로 감싼다(공백 있는 사용자 폴더 · 프로필 이름)', () => {
    const { mod } = loadTs('update/installer.ts');
    const spec = mod.buildCliSpawn('win32', 'C:\\Program Files\\Code\\bin\\code.cmd', 'C:\\t\\a.vsix',
        ['--extensions-dir', 'C:\\Users\\Kim Lee\\.vscode\\extensions', '--profile', 'My Work']);
    assert.strictEqual(spec.shell, true);
    assert.deepStrictEqual(spec.args, ['--extensions-dir', '"C:\\Users\\Kim Lee\\.vscode\\extensions"',
        '--profile', '"My Work"', '--install-extension', 'C:\\t\\a.vsix', '--force']);
});
