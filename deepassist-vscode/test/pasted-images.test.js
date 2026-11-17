/*
 * 붙여넣은 이미지의 저장 · 정리(src/util/pasted-images.ts) — 이미지 입력 2단계(설계 D9 · D10).
 *
 * 고정하는 계약
 *   · 저장 위치는 `<저장소>/pasted-images/<uuid>.<확장자>`이고 확장자는 **바이트로 정한다**(webview가 말한 형식을 믿지 않는다).
 *   · 이미지가 아니거나 상한을 넘거나 비었으면 쓰지 않고 이유를 돌려준다. 실패한 쓰기는 `.part`를 남기지 않는다.
 *   · 정리는 보존 기간이 지난 **uuid 이름 파일**(과 한 시간 넘은 `.part`)만 지운다 — 다른 파일 · 하위 폴더는 건드리지 않는다.
 *
 * 실행: npm test  (node --test)
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { loadTs } = require('./helpers/load-ts');

const { mod } = loadTs('util/pasted-images.ts');
const { savePastedImage, prunePastedImages, isPastedImagePath, PASTED_DIR } = mod;
const FIX = path.join(__dirname, 'fixtures', 'image');
const made = [];
test.after(() => { for (const d of made) fs.rmSync(d, { recursive: true, force: true }); });
const store = () => { const d = fs.mkdtempSync(path.join(os.tmpdir(), 'paste-')); made.push(d); return d; };
const b64 = (name) => fs.readFileSync(path.join(FIX, name)).toString('base64');

test('저장 — uuid 이름 · 바이트 그대로 · 확장자는 실제 형식', async () => {
    const dir = store();
    for (const [name, ext, mt] of [['p.png', 'png', 'image/png'], ['p.jpg', 'jpg', 'image/jpeg'],
        ['jpeg-named.png', 'jpg', 'image/jpeg'], ['p.gif', 'gif', 'image/gif'], ['p-lossy.webp', 'webp', 'image/webp']]) {
        const r = await savePastedImage(dir, { media_type: 'image/png', data: b64(name) }, 5 * 1024 * 1024);
        assert.strictEqual(r.ok, true, name);
        assert.match(r.path, new RegExp(`${PASTED_DIR}[/\\\\][0-9a-f-]{36}\\.${ext}$`));
        assert.strictEqual(r.mediaType, mt);
        assert.deepStrictEqual(fs.readFileSync(r.path), fs.readFileSync(path.join(FIX, name)));
        assert.strictEqual(isPastedImagePath(dir, r.path), true);
    }
    assert.deepStrictEqual(fs.readdirSync(path.join(dir, PASTED_DIR)).filter((n) => n.endsWith('.part')), []);
});

test('이미지가 아니거나 · 비었거나 · 상한을 넘으면 쓰지 않는다', async () => {
    const dir = store();
    const cases = [
        [{ media_type: 'image/png', data: Buffer.from('hello').toString('base64') }, /PNG·JPEG·GIF·WebP/],
        [{ media_type: 'image/png', data: b64('p.bmp') }, /PNG·JPEG·GIF·WebP/],
        [{ media_type: 'image/png', data: '' }, /비어/],
        [{ media_type: 'image/png' }, /비어/],
        [{ media_type: 'image/png', data: b64('p.jpg') }, /너무 큽니다/, 100],
    ];
    for (const [img, re, max] of cases) {
        const r = await savePastedImage(dir, img, max || 5 * 1024 * 1024);
        assert.strictEqual(r.ok, false);
        assert.match(r.reason, re);
    }
    assert.strictEqual(fs.existsSync(path.join(dir, PASTED_DIR)) ? fs.readdirSync(path.join(dir, PASTED_DIR)).length : 0, 0);
});

test('정리 — 기간이 지난 uuid 파일과 묵은 .part만 지운다', async () => {
    const dir = store();
    const p = path.join(dir, PASTED_DIR);
    fs.mkdirSync(p, { recursive: true });
    const old = '11111111-2222-3333-4444-555555555555.png';
    const fresh = '66666666-7777-8888-9999-aaaaaaaaaaaa.jpg';
    const oldPart = '.bbbbbbbb-cccc-dddd-eeee-ffffffffffff.part';
    for (const n of [old, fresh, oldPart, 'notes.txt', 'keep.png']) fs.writeFileSync(path.join(p, n), 'x');
    fs.mkdirSync(path.join(p, '00000000-0000-0000-0000-000000000000.png'));
    const now = Date.now();
    const days = (d) => new Date(now - d * 86400000);
    fs.utimesSync(path.join(p, old), days(4), days(4));
    fs.utimesSync(path.join(p, oldPart), days(1), days(1));
    for (const n of ['notes.txt', 'keep.png']) fs.utimesSync(path.join(p, n), days(30), days(30));
    const removed = await prunePastedImages(dir, 3, now);
    assert.strictEqual(removed, 2);
    assert.deepStrictEqual(fs.readdirSync(p).sort(), ['00000000-0000-0000-0000-000000000000.png', fresh, 'keep.png', 'notes.txt'].sort());
    assert.strictEqual(await prunePastedImages(path.join(dir, 'nope'), 3, now), 0, '폴더가 없으면 0');
});
