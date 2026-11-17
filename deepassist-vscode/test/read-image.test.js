/*
 * 위임 Read의 이미지 분기(src/executor/tool-executor.ts `read` · `_readImage`) — 이미지 입력 1단계.
 *
 * 고정하는 계약
 *   · 서버 광고가 없으면 종전 그대로다 — 이미지 파일은 "바이너리" 거부 문구, `image` 필드 없음.
 *   · 광고가 있으면 `image`{media_type, data(base64), bytes, width, height}를 싣고 `output`은 헤더 한 줄이다(base64를 섞지 않는다).
 *   · 판별은 바이트로 한다(.png 이름의 JPEG → image/jpeg). 광고된 형식 목록 밖이면 종전 경로로 간다.
 *   · 상한을 넘으면 `success: false`와 이유 — 파일 전체를 읽지 않는다.
 *   · 텍스트 파일과 디렉토리는 광고가 있어도 종전 경로 그대로다.
 *   · `capToolResult`는 `image`를 건드리지 않는다(같은 객체가 나간다).
 *
 * 음성 대조: `read()`의 이미지 분기를 지우면 "광고가 있으면 image를 싣는다" 계열이 실패하고 종전 동작 단언은 통과한다.
 *
 * 실행: npm test  (node --test)
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { loadTs } = require('./helpers/load-ts');

const { mod: X } = loadTs('executor/tool-executor.ts');
const { mod: CAP } = loadTs('util/tool-result-cap.ts');
const FIX = path.join(__dirname, 'fixtures', 'image');
const SUPPORT = { maxBytes: 5 * 1024 * 1024, maxEdge: 2000, mediaTypes: ['image/png', 'image/jpeg', 'image/gif', 'image/webp'],
    visionModels: ['*'] };

const made = [];
test.after(() => { for (const d of made) fs.rmSync(d, { recursive: true, force: true }); });

function workspace() {
    const root = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'readimg-')));
    made.push(root);
    for (const name of ['p.png', 'p.jpg', 'p.gif', 'p-lossy.webp', 'jpeg-named.png', 'p.bmp']) {
        fs.copyFileSync(path.join(FIX, name), path.join(root, name));
    }
    fs.writeFileSync(path.join(root, 'a.txt'), 'line1\nline2\n');
    fs.mkdirSync(path.join(root, 'dir'));
    return root;
}

async function read(root, file, support) {
    const ex = new X.ToolExecutor(root);
    if (support !== undefined) ex.setImageSupport(support);
    return ex.execute({ id: 't', tool_name: 'Read', arguments: { file_path: file } });
}

test('광고가 없으면 종전 그대로 — 바이너리 거부, image 없음', async () => {
    const root = workspace();
    for (const support of [undefined, null]) {
        const r = await read(root, 'p.png', support);
        assert.strictEqual(r.success, false);
        assert.match(r.output, /바이너리 파일로 보입니다/);
        assert.strictEqual(r.image, undefined);
    }
});

test('광고가 있으면 image를 싣고 output은 헤더 한 줄', async () => {
    const root = workspace();
    for (const [name, mt] of [['p.png', 'image/png'], ['p.jpg', 'image/jpeg'], ['p.gif', 'image/gif'], ['p-lossy.webp', 'image/webp']]) {
        const r = await read(root, name, SUPPORT);
        const raw = fs.readFileSync(path.join(root, name));
        assert.strictEqual(r.success, true, name);
        assert.strictEqual(r.image.media_type, mt);
        assert.strictEqual(r.image.data, raw.toString('base64'));
        assert.strictEqual(r.image.bytes, raw.length);
        assert.strictEqual(r.image.width, 321);
        assert.strictEqual(r.image.height, 123);
        assert.ok(!r.output.includes('\n'), '헤더는 한 줄');
        assert.ok(!r.output.includes(raw.toString('base64').slice(0, 40)), 'output에 base64를 섞지 않는다');
        assert.match(r.output, new RegExp(`^🖼 .*${name.replace('.', '\\.')} \\(이미지 ${mt} · 321×123 · `));
    }
});

test('판별은 바이트로 — .png 이름의 JPEG는 image/jpeg', async () => {
    const r = await read(workspace(), 'jpeg-named.png', SUPPORT);
    assert.strictEqual(r.image.media_type, 'image/jpeg');
});

test('광고된 형식 목록 밖이면 종전 경로', async () => {
    const r = await read(workspace(), 'p.gif', { ...SUPPORT, mediaTypes: ['image/png'] });
    assert.strictEqual(r.image, undefined);
    assert.strictEqual(r.success, false);
});

test('상한을 넘으면 이유와 함께 실패 — image 없음', async () => {
    const r = await read(workspace(), 'p.jpg', { ...SUPPORT, maxBytes: 100 });
    assert.strictEqual(r.success, false);
    assert.strictEqual(r.image, undefined);
    assert.match(r.output, /이미지가 상한을 넘습니다/);
});

test('텍스트 · BMP · 디렉토리는 광고가 있어도 종전 경로', async () => {
    const root = workspace();
    const text = await read(root, 'a.txt', SUPPORT);
    assert.strictEqual(text.output, (await read(root, 'a.txt', undefined)).output);
    assert.strictEqual(text.success, true);
    assert.strictEqual(text.image, undefined);
    const bmp = await read(root, 'p.bmp', SUPPORT);
    assert.strictEqual(bmp.image, undefined);
    const before = await read(root, 'dir', undefined);
    const after = await read(root, 'dir', SUPPORT);
    assert.strictEqual(after.success, before.success);
    assert.strictEqual(after.output, before.output);
});

test('capToolResult는 image 결과를 그대로 보낸다', async () => {
    const r = await read(workspace(), 'p.png', SUPPORT);
    assert.strictEqual(CAP.capToolResult(r), r);
});
