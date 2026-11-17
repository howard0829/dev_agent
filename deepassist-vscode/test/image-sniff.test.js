/*
 * 이미지 판별 · 광고 해석(src/util/image-sniff.ts) — 이미지 입력 1단계(docs/design/image-input.html D2 · D4).
 *
 * 고정하는 계약
 *   · 판별은 바이트로만 한다 — 확장자는 보지 않는다. PNG · JPEG · GIF · WebP 네 형식만, 해상도는 헤더에서.
 *   · 잘린 헤더 · 모르는 형식(BMP)은 null 또는 해상도 없이 형식만(던지지 않는다).
 *   · 광고는 `image_input === true`와 온전한 `image_limits.max_bytes`가 있을 때만 — 형태가 어긋나면 광고 없음(종전 동작).
 *   · 모델 판정은 서버 `config.vision_allowed`와 같다(`*` = 전체 · 빈 목록 = 거짓).
 *
 * 실제 인코더가 만든 파일(test/fixtures/image/*)로도 확인한다 — 손으로 만든 헤더만 보면 실물의 마커 배치를 놓친다.
 *
 * 실행: npm test  (node --test)
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const path = require('path');
const { loadTs } = require('./helpers/load-ts');

const { mod } = loadTs('util/image-sniff.ts');
const { sniffImage, parseImageSupport, visionAllowed } = mod;
const FIX = path.join(__dirname, 'fixtures', 'image');

test('실제 인코더가 만든 네 형식의 형식과 해상도', () => {
    const want = {
        'p.png': ['image/png', 321, 123], 'p.jpg': ['image/jpeg', 321, 123], 'p-progressive.jpg': ['image/jpeg', 321, 123],
        'p.gif': ['image/gif', 321, 123], 'p-lossy.webp': ['image/webp', 321, 123],
        'p-lossless.webp': ['image/webp', 321, 123], 'p-alpha.webp': ['image/webp', 321, 123],
    };
    for (const [name, [mt, w, h]] of Object.entries(want)) {
        const got = sniffImage(fs.readFileSync(path.join(FIX, name)));
        assert.deepStrictEqual({ ...got }, { mediaType: mt, width: w, height: h }, name);
    }
});

test('확장자가 아니라 바이트로 판별한다 — .png 이름의 JPEG', () => {
    const got = sniffImage(fs.readFileSync(path.join(FIX, 'jpeg-named.png')));
    assert.strictEqual(got.mediaType, 'image/jpeg');
});

test('지원하지 않는 형식 · 텍스트 · 빈 버퍼는 null', () => {
    assert.strictEqual(sniffImage(fs.readFileSync(path.join(FIX, 'p.bmp'))), null);
    assert.strictEqual(sniffImage(Buffer.from('hello world\n')), null);
    assert.strictEqual(sniffImage(Buffer.alloc(0)), null);
    assert.strictEqual(sniffImage(Buffer.from('RIFF\x00\x00\x00\x00WAVE', 'latin1')), null);
});

test('잘린 헤더는 던지지 않고 형식만 돌려준다', () => {
    for (const name of ['p.png', 'p.jpg', 'p.gif', 'p-lossy.webp']) {
        const full = fs.readFileSync(path.join(FIX, name));
        for (const n of [3, 6, 8, 12, 20]) {
            const cut = full.subarray(0, n);
            const got = sniffImage(cut);
            if (got) assert.ok(got.width === undefined || Number.isInteger(got.width), `${name} ${n}바이트`);
        }
    }
});

test('광고 해석 — 있을 때만, 형태가 어긋나면 없음', () => {
    const ok = parseImageSupport({ image_input: true, vision_models: ['*'],
        image_limits: { max_bytes: 5242880, max_edge: 2000, media_types: ['image/png', 'image/jpeg'] } });
    assert.deepStrictEqual({ ...ok, mediaTypes: [...ok.mediaTypes], visionModels: [...ok.visionModels] },
        { maxBytes: 5242880, maxEdge: 2000, mediaTypes: ['image/png', 'image/jpeg'], visionModels: ['*'] });
    for (const cfg of [undefined, null, {}, { image_input: 'true' }, { image_input: true },
        { image_input: true, image_limits: { max_bytes: 0 } }, { image_input: true, image_limits: { max_bytes: 'x' } }]) {
        assert.strictEqual(parseImageSupport(cfg), null, JSON.stringify(cfg));
    }
});

test('모델 판정은 서버 vision_allowed와 같다', () => {
    const sup = (models) => parseImageSupport({ image_input: true, vision_models: models, image_limits: { max_bytes: 1 } });
    assert.strictEqual(visionAllowed(sup(['*']), 'any'), true);
    assert.strictEqual(visionAllowed(sup(['a', 'b']), 'b'), true);
    assert.strictEqual(visionAllowed(sup(['a']), 'b'), false);
    assert.strictEqual(visionAllowed(sup([]), 'b'), false);
    assert.strictEqual(visionAllowed(null, 'b'), false);
});
