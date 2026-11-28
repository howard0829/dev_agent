/*
 * CLI 설치의 대상 — **이 창이 쓰는** 확장 폴더 · 사용자 데이터 · 프로필을 CLI에 넘기는가.
 *
 * 배경(2026-11-28 실제 VSCode 1.148 실측): `code --install-extension <vsix> --force`만 주면 CLI는 기본 위치 · 기본 프로필에 깐다.
 * `--extensions-dir`로 띄운 창과 기본이 아닌 프로필의 창은 "설치 완료" 뒤에도 구버전이었고 알림이 되풀이됐다
 * (`tools/harness/vscode_upgrade_e2e.py --layout extdir|profile`).
 *
 * 여기서 막는 것:
 *   ① 확장 폴더 · 사용자 데이터 폴더를 빠뜨리는 것(Linux · Windows 경로 둘 다)
 *   ② 기본이 아닌 프로필에서 `--profile <이름>`을 빠뜨리는 것 — 워크스페이스의 프로필 연결(storage.json `profileAssociations`)과
 *      이름(`userDataProfiles`)에서. ⚠ `globalStorageUri`에는 프로필이 없다(1.148 — 처음 가정이 실제 VSCode에서 빗나갔다)
 *   ③ 프로필 이름을 못 찾았는데 기본 프로필에 깔아 거짓 "설치 완료"를 내는 것
 *   ④ 원격 · 개발 모드 · 알 수 없는 위치에서 종전 인자를 바꾸는 것
 *
 * 실행: npm test  (node --test)
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { loadTs } = require('./helpers/load-ts');

const { mod } = loadTs('update/cli-target.ts');
const { resolveCliTarget, readWorkspaceProfile } = mod;

const noProfile = async () => null;
const prof = (id, name) => async () => ({ id, name });
const LINUX = {
    extensionPath: '/home/u/.vscode/extensions/gtas.deepassist-1.4.0',
    globalStoragePath: '/home/u/.config/Code/User/globalStorage/gtas.deepassist',
    workspaceKey: 'file:///home/u/proj',
    production: true, pathApi: path.posix,
};

test('Linux 기본 위치 · 기본 프로필 — 확장 폴더와 사용자 데이터 폴더를 넘긴다', async () => {
    const t = await resolveCliTarget(LINUX, async () => 'default');
    assert.deepStrictEqual(t, {
        ok: true, note: '기본 프로필',
        args: ['--extensions-dir', '/home/u/.vscode/extensions', '--user-data-dir', '/home/u/.config/Code'],
    });
});

test('확장 폴더를 바꿔 띄운 창 — 그 폴더를 넘긴다', async () => {
    const t = await resolveCliTarget({ ...LINUX, extensionPath: '/opt/ext/custom/gtas.deepassist-1.4.0' }, noProfile);
    assert.strictEqual(t.ok, true);
    assert.deepStrictEqual(t.args.slice(0, 2), ['--extensions-dir', '/opt/ext/custom']);
});

test('기본이 아닌 프로필 — 이 워크스페이스의 프로필 연결에서 찾은 이름을 --profile로 넘긴다', async () => {
    const seen = [];
    const t = await resolveCliTarget(LINUX, async (dir, key) => { seen.push([dir, key]); return { id: '660e65b0', name: 'Work' }; });
    assert.deepStrictEqual(seen, [['/home/u/.config/Code', 'file:///home/u/proj']]);
    assert.deepStrictEqual(t.args, [
        '--extensions-dir', '/home/u/.vscode/extensions', '--user-data-dir', '/home/u/.config/Code', '--profile', 'Work']);
});

test('프로필 연결은 있는데 이름을 못 찾으면 깔지 않는다 — 기본 프로필에 깔면 거짓 "설치 완료"다', async () => {
    const t = await resolveCliTarget(LINUX, prof('abc', null));
    assert.strictEqual(t.ok, false);
    assert.match(t.reason, /프로필\(abc\)/);
});

test('연결 기록이 없거나 워크스페이스가 없으면 기본 프로필로 본다(다시 로드 뒤 확인이 남은 경우를 드러낸다)', async () => {
    for (const [over, note] of [[{}, /연결 기록 없음/], [{ workspaceKey: undefined }, /워크스페이스 없음/]]) {
        const t = await resolveCliTarget({ ...LINUX, ...over }, noProfile);
        assert.strictEqual(t.ok, true);
        assert.deepStrictEqual(t.args, ['--extensions-dir', '/home/u/.vscode/extensions', '--user-data-dir', '/home/u/.config/Code']);
        assert.match(t.note, note);
    }
});

test('명령줄로 넘길 수 없는 프로필 이름은 거절한다(Windows 셸의 따옴표 · %)', async () => {
    for (const bad of ['a"b', '100%', 'x\ny']) {
        const t = await resolveCliTarget(LINUX, prof('p1', bad));
        assert.strictEqual(t.ok, false, bad);
    }
    const ok = await resolveCliTarget(LINUX, prof('p1', '내 작업 (A&B)'));
    assert.deepStrictEqual(ok.args.slice(-2), ['--profile', '내 작업 (A&B)'], '공백 · 셸 메타문자는 buildCliSpawn이 따옴표로 감싼다');
});

test('Windows 경로 — 드라이브 문자 · 역슬래시 그대로', async () => {
    const t = await resolveCliTarget({
        extensionPath: 'C:\\Users\\k\\.vscode\\extensions\\gtas.deepassist-1.4.0',
        globalStoragePath: 'C:\\Users\\k\\AppData\\Roaming\\Code\\User\\globalStorage\\gtas.deepassist',
        workspaceKey: 'file:///c%3A/proj',
        production: true, pathApi: path.win32,
    }, async (dir, key) => (dir === 'C:\\Users\\k\\AppData\\Roaming\\Code' && key === 'file:///c%3A/proj' ? { id: '7d1', name: 'Work' } : null));
    assert.deepStrictEqual(t.args, [
        '--extensions-dir', 'C:\\Users\\k\\.vscode\\extensions',
        '--user-data-dir', 'C:\\Users\\k\\AppData\\Roaming\\Code', '--profile', 'Work']);
});

test('원격 · 개발 모드 · 알 수 없는 위치는 종전 인자 그대로', async () => {
    for (const over of [{ remoteName: 'ssh-remote' }, { production: false }, { extensionPath: '/src/deepassist-vscode' },
        { extensionPath: '' }, { extensionPath: 'gtas.deepassist-1.4.0' }]) {
        const t = await resolveCliTarget({ ...LINUX, ...over }, prof('x', 'Work'));
        assert.deepStrictEqual([t.ok, t.args], [true, []], JSON.stringify(over));
    }
});

test('사용자 데이터 위치를 모르면 확장 폴더만 넘긴다', async () => {
    const t = await resolveCliTarget({ ...LINUX, globalStoragePath: '/somewhere/else' }, prof('x', 'Work'));
    assert.deepStrictEqual(t.args, ['--extensions-dir', '/home/u/.vscode/extensions']);
});

test('readWorkspaceProfile — storage.json(VSCode 1.148 실측 형식)의 프로필 연결과 이름', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cli-target-'));
    const file = path.join(dir, 'User', 'globalStorage', 'storage.json');
    try {
        fs.mkdirSync(path.dirname(file), { recursive: true });
        fs.writeFileSync(file, JSON.stringify({
            userDataProfiles: [{ location: '660e65b0', name: 'Work' }],
            profileAssociations: { workspaces: {
                'file:///w/a': '660e65b0', 'file:///w/b': '__default__profile__', 'file:///w/c': 'gone',
            }, emptyWindows: {} },
        }));
        assert.deepStrictEqual(await readWorkspaceProfile(dir, 'file:///w/a'), { id: '660e65b0', name: 'Work' });
        assert.strictEqual(await readWorkspaceProfile(dir, 'file:///w/b'), 'default');
        assert.deepStrictEqual(await readWorkspaceProfile(dir, 'file:///w/c'), { id: 'gone', name: null });
        assert.strictEqual(await readWorkspaceProfile(dir, 'file:///w/none'), null);
        assert.strictEqual(await readWorkspaceProfile(path.join(dir, 'missing'), 'file:///w/a'), null, '파일이 없으면 null(예외 아님)');
        fs.writeFileSync(file, '{깨진');
        assert.strictEqual(await readWorkspaceProfile(dir, 'file:///w/a'), null, '형식이 깨지면 null');
    } finally { fs.rmSync(dir, { recursive: true, force: true }); }
});
