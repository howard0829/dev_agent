/*
 * 확장 자동 업데이트 2단계 — 다운로드·검증·설치 경로 고정.
 *
 * 여기서 막는 것 셋:
 *   ① **검증에 실패했는데 설치하는 것.** 손상된 vsix를 설치하면 사용자의 확장이 깨진다.
 *      "검증 코드가 있다" ≠ "설치를 막는다" — 설치 명령 호출 여부로 확인한다.
 *   ② **다른 호스트로의 리다이렉트 추적.** 호스트를 매니페스트가 정하지 못하게 한 설계를
 *      리다이렉트로 우회할 수 있으면 의미가 없다(ADR-0008).
 *   ③ **실패를 조용히 넘기는 것.** 실패 사유가 반환값에 남아야 알림에 실린다.
 *
 * 실제 로컬 HTTP 서버를 띄워 실물 바이트를 받는다. `vscode`만 스텁이다 —
 * 확장 설치 자체는 확장 호스트가 필요해 **여기서 검증되지 않는다**(호출 계약까지만).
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

const { mod, vscode } = loadTs('update/installer.ts');
const { UpdateInstaller } = mod;

const BODY = Buffer.from('가짜 vsix 바이트'.repeat(64), 'utf8');
const SHA = crypto.createHash('sha256').update(BODY).digest('hex');

/** 시나리오별 응답을 주는 일회용 서버. handler(req,res)를 그대로 쓴다. */
async function serve(handler) {
    const server = http.createServer(handler);
    await new Promise((r) => server.listen(0, '127.0.0.1', r));
    const { port } = server.address();
    return {
        url: `http://127.0.0.1:${port}/api/client/download`,
        port,
        close: () => new Promise((r) => server.close(r)),
    };
}

function fixture() {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'deepassist-upd-'));
    vscode.__reset();
    const context = { globalStorageUri: vscode.Uri.file(dir) };
    const logger = { log() {} };
    return { dir, installer: new UpdateInstaller(context, logger) };
}

const info = (over = {}) => Object.assign(
    { version: '1.0.3', filename: 'deepassist-1.0.3.vsix', sha256: SHA, size: BODY.length }, over);

const installCalls = () =>
    vscode.__state.calls.filter((c) => c.command === 'workbench.extensions.installExtension');

test('정상 배포본 — 저장하고 설치 명령을 부른다', async () => {
    const { dir, installer } = fixture();
    const srv = await serve((_req, res) => { res.writeHead(200); res.end(BODY); });
    try {
        const out = await installer.run(info(), srv.url);
        assert.strictEqual(out.ok, true, out.reason);
        const saved = path.join(dir, 'deepassist-1.0.3.vsix');
        assert.ok(fs.existsSync(saved), '파일이 저장되지 않았다');
        assert.deepStrictEqual(fs.readFileSync(saved), BODY);
        assert.strictEqual(installCalls().length, 1);
        assert.strictEqual(installCalls()[0].args[0].fsPath, saved);
    } finally { await srv.close(); }
});

test('sha256이 다르면 설치하지 않는다', async () => {
    const { dir, installer } = fixture();
    const srv = await serve((_req, res) => { res.writeHead(200); res.end(Buffer.concat([BODY, Buffer.from('x')])); });
    try {
        const out = await installer.run(info({ size: BODY.length + 1 }), srv.url);
        assert.strictEqual(out.ok, false);
        assert.match(out.reason, /sha256/);
        assert.strictEqual(installCalls().length, 0, '검증 실패인데 설치를 시도했다');
        assert.strictEqual(fs.readdirSync(dir).length, 0, '검증 실패본을 저장했다');
    } finally { await srv.close(); }
});

test('크기가 다르면(중간 절단) 설치하지 않는다', async () => {
    const { installer } = fixture();
    const srv = await serve((_req, res) => { res.writeHead(200); res.end(BODY.subarray(0, 10)); });
    try {
        const out = await installer.run(info(), srv.url);
        assert.strictEqual(out.ok, false);
        assert.match(out.reason, /크기 불일치/);
        assert.strictEqual(installCalls().length, 0);
    } finally { await srv.close(); }
});

test('404 — 게시 취소를 사유로 알린다', async () => {
    const { installer } = fixture();
    const srv = await serve((_req, res) => { res.writeHead(404); res.end('no'); });
    try {
        const out = await installer.run(info(), srv.url);
        assert.strictEqual(out.ok, false);
        assert.match(out.reason, /404/);
        assert.strictEqual(installCalls().length, 0);
    } finally { await srv.close(); }
});

test('같은 호스트 리다이렉트는 따라간다', async () => {
    const { installer } = fixture();
    const srv = await serve((req, res) => {
        if (req.url === '/api/client/download') {
            res.writeHead(302, { location: '/blob/v1.vsix' }); res.end();
        } else { res.writeHead(200); res.end(BODY); }
    });
    try {
        const out = await installer.run(info(), srv.url);
        assert.strictEqual(out.ok, true, out.reason);
        assert.strictEqual(installCalls().length, 1);
    } finally { await srv.close(); }
});

test('다른 호스트로의 리다이렉트는 거부한다', async () => {
    const { installer } = fixture();
    const srv = await serve((_req, res) => {
        res.writeHead(302, { location: 'http://evil.example/x.vsix' }); res.end();
    });
    try {
        const out = await installer.run(info(), srv.url);
        assert.strictEqual(out.ok, false);
        assert.match(out.reason, /evil\.example/);
        assert.strictEqual(installCalls().length, 0);
    } finally { await srv.close(); }
});

test('설치 명령이 실패하면 받아 둔 파일을 남기고 사유를 돌려준다', async () => {
    const { dir, installer } = fixture();
    vscode.__state.executeThrows = 'command not found';
    const srv = await serve((_req, res) => { res.writeHead(200); res.end(BODY); });
    try {
        const out = await installer.run(info(), srv.url);
        assert.strictEqual(out.ok, false);
        assert.match(out.reason, /command not found/);
        // 수동 설치가 남은 길이다 — 파일을 지우면 그 길이 사라진다.
        assert.strictEqual(out.path, path.join(dir, 'deepassist-1.0.3.vsix'));
        assert.ok(fs.existsSync(out.path));
    } finally { await srv.close(); }
});

test('이전 버전 vsix는 정리한다', async () => {
    const { dir, installer } = fixture();
    fs.writeFileSync(path.join(dir, 'deepassist-1.0.2.vsix'), 'old');
    fs.writeFileSync(path.join(dir, 'keep.txt'), 'not a vsix');
    const srv = await serve((_req, res) => { res.writeHead(200); res.end(BODY); });
    try {
        await installer.run(info(), srv.url);
        const left = fs.readdirSync(dir).sort();
        assert.deepStrictEqual(left, ['deepassist-1.0.3.vsix', 'keep.txt']);
    } finally { await srv.close(); }
});
