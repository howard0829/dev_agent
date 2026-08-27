/*
 * 확장 자동 업데이트 — 버전 판정과 다운로드 주소 파생 고정.
 *
 * 여기서 막는 것 둘:
 *   ① **같은 버전에 알림이 뜨는 것**. VSCode는 같은 버전 vsix를 업데이트로 보지 않으므로,
 *      판정이 무르면 사용자는 눌러도 아무 일이 없는 알림을 계속 본다.
 *   ② **매니페스트가 다운로드 호스트를 정하는 것**. 주소는 지금 붙어 있는 서버에서만
 *      파생해야 한다 — 서버 파일 한 줄로 클라를 임의 호스트에 붙일 수 없게(ADR-0008).
 *
 * `src/update/version.ts`는 vscode를 import하지 않는 순수 모듈이라 esbuild로 번들해 그대로
 * 돌린다(확장 호스트 스텁 불필요). vscode가 필요한 부분은 update-notice.ts에 따로 있다.
 *
 * 실행: npm test  (node --test)
 */
const test = require('node:test');
const assert = require('node:assert');
const path = require('path');
const esbuild = require('esbuild');

function loadVersionModule() {
    const built = esbuild.buildSync({
        entryPoints: [path.join(__dirname, '..', 'src', 'update', 'version.ts')],
        bundle: true, format: 'cjs', platform: 'node', write: false,
    });
    const mod = { exports: {} };
    new Function('module', 'exports', built.outputFiles[0].text)(mod, mod.exports);
    return mod.exports;
}

const V = loadVersionModule();

test('버전 비교는 숫자로 한다 — 1.0.10이 1.0.9보다 높다', () => {
    // 문자열 비교였다면 "1.0.10" < "1.0.9"로 뒤집힌다. 두 자리 patch에서 바로 터지는 지점.
    assert.strictEqual(V.compareVersions('1.0.10', '1.0.9'), 1);
    assert.strictEqual(V.compareVersions('1.2.0', '1.10.0'), -1);
    assert.strictEqual(V.compareVersions('2.0.0', '1.99.99'), 1);
    assert.strictEqual(V.compareVersions('1.0.2', '1.0.2'), 0);
});

test('같거나 낮은 버전은 새 버전이 아니다', () => {
    assert.strictEqual(V.isNewerVersion('1.0.2', '1.0.2'), false);
    assert.strictEqual(V.isNewerVersion('1.0.1', '1.0.2'), false);
    assert.strictEqual(V.isNewerVersion('1.0.3', '1.0.2'), true);
});

test('형식이 아닌 버전은 판단하지 않는다 — 알림을 띄우지 않는다', () => {
    for (const bad of ['1.0', 'v1.0.2', '1.0.2-rc1', '', null, undefined]) {
        assert.strictEqual(V.isNewerVersion(bad, '1.0.2'), false, `offered=${bad}`);
        assert.strictEqual(V.isNewerVersion('9.9.9', bad), false, `current=${bad}`);
    }
});

test('ws 주소 → http 베이스', () => {
    assert.strictEqual(V.httpBaseFrom('ws://10.0.0.1:8000/ws'), 'http://10.0.0.1:8000');
    assert.strictEqual(V.httpBaseFrom('ws://10.0.0.1:8000'), 'http://10.0.0.1:8000');
    assert.strictEqual(V.httpBaseFrom('wss://gtas.example:8000/ws/'), 'https://gtas.example:8000');
    assert.strictEqual(V.httpBaseFrom('10.0.0.1:8000'), 'http://10.0.0.1:8000');
    assert.strictEqual(V.httpBaseFrom(''), '');
});

test('다운로드 주소는 서버 호스트에서만 파생한다', () => {
    const base = 'ws://10.0.0.1:8000/ws';
    assert.strictEqual(
        V.downloadUrlFrom(base, { version: '1.0.2', filename: 'a.vsix', sha256: '', size: 1 }),
        'http://10.0.0.1:8000/api/client/download');
    // 매니페스트가 절대 URL을 주면 **무시하고** 기본 경로로 되돌린다.
    for (const evil of ['http://evil.example/x.vsix', '//evil.example/x.vsix']) {
        assert.strictEqual(
            V.downloadUrlFrom(base, { download_path: evil }),
            'http://10.0.0.1:8000/api/client/download', `evil=${evil}`);
    }
    // 경로 형태는 그대로 존중한다(엔드포인트를 서버가 옮길 수 있어야 한다).
    assert.strictEqual(
        V.downloadUrlFrom(base, { download_path: 'api/client/download?v=2' }),
        'http://10.0.0.1:8000/api/client/download?v=2');
    assert.strictEqual(V.downloadUrlFrom('', { download_path: '/x' }), '');
});
