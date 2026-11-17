/*
 * 이미지 첨부 2단계 — 채팅 입력창의 붙여넣기 · 📎 파일 추가(webview/chat/main.js · providers/chat-controller.ts).
 *
 * 고정하는 계약 (webview)
 *   · 광고(`session_init.config.image_input`)가 있을 때만 클립보드 이미지를 `paste_image`로 보낸다. 없으면 보내지 않고 안내한다.
 *   · 텍스트만 붙이면 가로채지 않는다(기본 동작 그대로). 이미지와 텍스트가 함께면 텍스트 붙여넣기도 살린다.
 *   · 큰 이미지는 긴 변 `max_edge`로 줄이고, 바이트 상한을 넘으면 JPEG 품질을 낮춘다. 상한 안이면 원본을 그대로 보낸다.
 *   · `paste_image_result`가 실패면 이유를 입력창 아래 안내 줄에 보이고, 다음 입력에서 지운다. 대화에는 남기지 않는다.
 *   · 칩은 `context_update.labels`의 이름("붙여넣은 이미지 n")과 🖼 아이콘으로 보인다. 📎 버튼은 `pick_attachment`를 보낸다.
 * 고정하는 계약 (컨트롤러)
 *   · `paste_image` → 확장의 저장 → 첨부(`attachPaths`) + `labels` · 그 webview에 `paste_image_result`. 실패는 첨부하지 않는다.
 *   · `pick_attachment` · `drop_uris`는 확장이 돌려준 경로만 첨부한다.
 *
 * ⚠ 실제 VSCode의 클립보드 · canvas · createImageBitmap은 jsdom이 덮지 않는다(설계 Q7) — 인코더 분기는 그 API를 스텁으로 갈아
 *   **우리가 무엇을 부르는가**를 고정한다. 실제 확인은 VSCode에서 한다.
 *
 * 음성 대조: `prompt-input`의 paste 처리기를 지우면 "광고가 있으면 paste_image를 보낸다" 계열이 실패한다.
 *
 * 실행: npm test  (node --test)
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { loadChat } = require('./helpers/chat-dom');
const { loadTs } = require('./helpers/load-ts');

const LIMITS = { max_bytes: 5 * 1024 * 1024, max_edge: 2000, media_types: ['image/png', 'image/jpeg', 'image/gif', 'image/webp'] };
const INIT_ON = { apps: [], config: { image_input: true, vision_models: ['*'], image_limits: LIMITS } };
const INIT_OFF = { apps: [], config: {} };
const flush = () => new Promise((r) => setTimeout(r, 20));

function paste(win, items) {
    const ev = new win.Event('paste', { bubbles: true, cancelable: true });
    Object.defineProperty(ev, 'clipboardData', { value: { items } });
    win.document.getElementById('prompt-input').dispatchEvent(ev);
    return ev;
}
const imageItem = (win, type = 'image/png', bytes = 10) => ({
    kind: 'file', type, getAsFile: () => new win.File([new Uint8Array(bytes)], 'clip.png', { type }) });
const textItem = { kind: 'string', type: 'text/plain', getAsString: () => {} };

function chat(encoderStub = true) {
    return loadChat({
        setup: (w) => {
            if (encoderStub) {
                w.deepassistImageEncoder = async (file, limits) => ({ media_type: file.type, data: 'QUJD', width: 4, height: 3,
                    thumb: 'data:image/png;base64,AAAA', limits });
            }
        },
    });
}

test('광고가 있으면 붙여넣은 이미지를 paste_image로 보낸다(기본 붙여넣기는 막는다)', async () => {
    const c = chat();
    c.send('session_init', INIT_ON);
    const ev = paste(c.window, [imageItem(c.window)]);
    await flush();
    const sent = c.posted.filter((m) => m.type === 'paste_image');
    assert.strictEqual(sent.length, 1);
    assert.strictEqual(sent[0].payload.media_type, 'image/png');
    assert.strictEqual(sent[0].payload.data, 'QUJD');
    assert.strictEqual(typeof sent[0].payload.token, 'number');
    assert.strictEqual(ev.defaultPrevented, true);
});

test('광고가 없으면 보내지 않고 안내만 한다', async () => {
    const c = chat();
    c.send('session_init', INIT_OFF);
    paste(c.window, [imageItem(c.window)]);
    await flush();
    assert.strictEqual(c.posted.filter((m) => m.type === 'paste_image').length, 0);
    const hint = c.$('#attach-hint');
    assert.strictEqual(hint.hidden, false);
    assert.match(hint.textContent, /이미지 입력을 지원하지 않아/);
});

test('텍스트만 붙이면 가로채지 않는다 · 이미지+텍스트면 텍스트도 살린다', async () => {
    const c = chat();
    c.send('session_init', INIT_ON);
    const onlyText = paste(c.window, [textItem]);
    assert.strictEqual(onlyText.defaultPrevented, false);
    const both = paste(c.window, [textItem, imageItem(c.window)]);
    await flush();
    assert.strictEqual(both.defaultPrevented, false);
    assert.strictEqual(c.posted.filter((m) => m.type === 'paste_image').length, 1);
});

test('결과 — 실패는 안내 줄에 이유, 다음 입력에서 지운다 · 대화에는 남기지 않는다', async () => {
    const c = chat();
    c.send('session_init', INIT_ON);
    paste(c.window, [imageItem(c.window)]);
    await flush();
    const token = c.posted.find((m) => m.type === 'paste_image').payload.token;
    c.send('paste_image_result', { ok: false, token, reason: '지금 모델은 이미지를 볼 수 없습니다' });
    const hint = c.$('#attach-hint');
    assert.match(hint.textContent, /지금 모델은 이미지를 볼 수 없습니다/);
    const timeline = () => c.$$('#chat-messages .message.status, #chat-messages .message.error').length;
    assert.strictEqual(timeline(), 0, '붙이기 불가 사유는 입력창 아래 안내 줄에만 — 타임라인에 남기지 않는다');
    c.$('#prompt-input').dispatchEvent(new c.window.Event('input'));
    assert.strictEqual(hint.hidden, true);
    c.send('status_update', { message: '양성 대조' });
    assert.strictEqual(timeline(), 1, '선택자가 실제 상태 줄을 잡는다(종전 .status-line · .error-card는 아무것도 잡지 못했다)');
});

test('컨텍스트 라벨에 첨부 · 선택 영역 개수 — 스크롤로 가려진 칩이 있어도 전체를 알린다', () => {
    const c = chat();
    c.send('session_init', INIT_ON);
    c.send('context_update', { attached_paths: ['/w/a.txt', '/w/b.png', '/w/c.txt'], attached_snippets: [
        { file: '/w/d.py', start_line: 1, end_line: 3, preview: 'x' }] });
    assert.strictEqual(c.$('#context-count').textContent, ' · 4');
    c.send('context_update', { attached_paths: ['/w/a.txt'], attached_snippets: [] });
    assert.strictEqual(c.$('#context-count').textContent, ' · 1');
    c.send('context_update', { attached_paths: [], attached_snippets: [] });
    assert.strictEqual(c.$('#context-bar').hidden, true);
});

test('칩은 labels의 이름과 🖼 아이콘 · 📎 버튼은 pick_attachment', async () => {
    const c = chat();
    c.send('session_init', INIT_ON);
    c.send('context_update', { attached_paths: ['/s/pasted-images/a.png', '/w/src/main.py'], attached_snippets: [],
        labels: { '/s/pasted-images/a.png': '붙여넣은 이미지 1' } });
    const chips = c.$$('.ctx-chip[data-role="attached"]');
    assert.strictEqual(chips[0].querySelector('.ctx-name').textContent, '붙여넣은 이미지 1');
    assert.strictEqual(chips[0].querySelector('.ctx-icon').textContent, '🖼');
    assert.strictEqual(chips[1].querySelector('.ctx-name').textContent, 'main.py');
    assert.strictEqual(chips[1].querySelector('.ctx-icon').textContent, '📎');
    c.$('#attach-btn').click();
    assert.ok(c.posted.some((m) => m.type === 'pick_attachment'));
});

test('기본 인코더 — 큰 이미지는 긴 변 max_edge로, 상한을 넘으면 JPEG로 · 작은 이미지는 원본 그대로', async () => {
    const canvases = [];
    const c = loadChat({
        setup: (w) => {
            w.createImageBitmap = async (file) => (file.name === 'big.png' ? { width: 4000, height: 3000 } : { width: 40, height: 30 });
            w.HTMLCanvasElement.prototype.getContext = function () { canvases.push(this); return { drawImage() {} }; };
            w.HTMLCanvasElement.prototype.toDataURL = () => 'data:image/png;base64,AA';
            w.HTMLCanvasElement.prototype.toBlob = function (cb, type) {
                cb(new w.Blob([new Uint8Array(type === 'image/png' ? 6 * 1024 * 1024 : 1000)], { type }));
            };
        },
    });
    c.send('session_init', INIT_ON);
    const big = { kind: 'file', type: 'image/png', getAsFile: () => new c.window.File([new Uint8Array(100)], 'big.png', { type: 'image/png' }) };
    const small = { kind: 'file', type: 'image/png', getAsFile: () => new c.window.File([new Uint8Array([137, 80, 78, 71])], 'small.png', { type: 'image/png' }) };
    paste(c.window, [big]);
    await flush();
    paste(c.window, [small]);
    await flush();
    const sent = c.posted.filter((m) => m.type === 'paste_image');
    assert.strictEqual(sent.length, 2);
    const drawn = canvases.find((cv) => cv.width === 2000);
    assert.ok(drawn, '긴 변 2000으로 줄인 canvas');
    assert.strictEqual(drawn.height, 1500);
    assert.strictEqual(sent[0].payload.media_type, 'image/jpeg', 'PNG가 상한을 넘으면 JPEG');
    assert.strictEqual(sent[1].payload.media_type, 'image/png');
    assert.strictEqual(sent[1].payload.data, Buffer.from([137, 80, 78, 71]).toString('base64'), '작은 이미지는 원본 바이트');
});

// ── 컨트롤러 ──

const { mod: CC, vscode } = loadTs('providers/chat-controller.ts');
vscode.workspace.workspaceFolders = [{ uri: { fsPath: '/test-workspace' } }];

function fakeWebview() {
    const w = { posted: [], listener: null,
        postMessage(m) { w.posted.push(JSON.parse(JSON.stringify(m))); return Promise.resolve(true); },
        onDidReceiveMessage(fn) { w.listener = fn; return { dispose() {} }; },
        async fire(msg) { await w.listener(msg); },
        last(type) { return w.posted.filter((m) => m.type === type).pop(); } };
    return w;
}
async function controller() {
    const ws = { send() { return true; }, sendPrompt() {}, manualReconnect() {} };
    const ctl = new CC.ChatController(ws, () => {}, () => {}, () => {}, () => {}, () => {});
    const w = fakeWebview();
    ctl.attach(w);
    await w.fire({ type: 'webview_ready' });
    return { ctl, w };
}
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'attach-'));
test.after(() => fs.rmSync(tmp, { recursive: true, force: true }));
const fileAt = (name) => { const p = path.join(tmp, name); fs.writeFileSync(p, 'x'); return p; };

test('컨트롤러 — 붙여넣기 성공은 첨부 + 이름, 실패는 첨부하지 않고 이유를 돌려준다', async () => {
    const { ctl, w } = await controller();
    const saved = fileAt('11111111-2222-3333-4444-555555555555.png');
    let calls = 0;
    ctl.setImageAttach({
        paste: async () => (++calls === 1 ? { ok: true, path: saved } : { ok: false, reason: '거절' }),
        pick: async () => [], resolveUris: () => [],
    });
    await w.fire({ type: 'paste_image', payload: { token: 7, media_type: 'image/png', data: 'QUJD' } });
    assert.deepStrictEqual(w.last('paste_image_result').payload, { ok: true, token: 7, path: saved });
    const ctx = w.last('context_update').payload;
    assert.deepStrictEqual(ctx.attached_paths, [saved]);
    assert.strictEqual(ctx.labels[saved], '붙여넣은 이미지 1');
    await w.fire({ type: 'paste_image', payload: { token: 8, media_type: 'image/png', data: 'QUJD' } });
    assert.deepStrictEqual(w.last('paste_image_result').payload, { ok: false, token: 8, reason: '거절' });
    assert.deepStrictEqual(w.last('context_update').payload.attached_paths, [saved]);
});

test('컨트롤러 — 확장이 없으면 붙여넣기는 이유와 함께 거절', async () => {
    const { w } = await controller();
    await w.fire({ type: 'paste_image', payload: { token: 1, data: 'QUJD' } });
    assert.strictEqual(w.last('paste_image_result').payload.ok, false);
});

test('컨트롤러 — 📎 선택과 드롭은 확장이 돌려준 경로만 첨부', async () => {
    const { ctl, w } = await controller();
    const a = fileAt('a.py');
    const b = fileAt('b.png');
    ctl.setImageAttach({ paste: async () => ({ ok: false, reason: '' }), pick: async () => [a],
        resolveUris: (uris) => uris.filter((u) => u.startsWith('file://')).map(() => b) });
    await w.fire({ type: 'pick_attachment' });
    assert.deepStrictEqual(w.last('context_update').payload.attached_paths, [a]);
    await w.fire({ type: 'drop_uris', uris: ['file:///x/b.png', 'https://example.com', 42] });
    assert.deepStrictEqual(w.last('context_update').payload.attached_paths, [a, b]);
});

// ── 3단계: 드래그앤드롭 · 칩 미리보기 ──

function drop(win, { uris = '', files = [] } = {}) {
    const data = { 'text/uri-list': uris };
    const dt = { types: [...(files.length ? ['Files'] : []), ...(uris ? ['text/uri-list'] : [])], files,
        getData: (t) => data[t] || '' };
    const composer = win.document.querySelector('.composer');
    const over = new win.Event('dragover', { bubbles: true, cancelable: true });
    Object.defineProperty(over, 'dataTransfer', { value: dt });
    composer.dispatchEvent(over);
    const ev = new win.Event('drop', { bubbles: true, cancelable: true });
    Object.defineProperty(ev, 'dataTransfer', { value: dt });
    composer.dispatchEvent(ev);
    return { over, ev, composer };
}

test('드롭 — 탐색기 URI는 drop_uris(경로로 첨부) · 주석 줄은 뺀다', async () => {
    const c = chat();
    c.send('session_init', INIT_ON);
    const { over, ev } = drop(c.window, { uris: '# comment\r\nfile:///w/src/main.py\r\nfile:///w/shot.png\r\n' });
    assert.strictEqual(over.defaultPrevented, true, 'dragover를 받아야 drop이 온다');
    assert.strictEqual(ev.defaultPrevented, true);
    const m = c.posted.filter((x) => x.type === 'drop_uris').pop();
    assert.deepStrictEqual([...m.uris], ['file:///w/src/main.py', 'file:///w/shot.png']);
    assert.strictEqual(c.posted.filter((x) => x.type === 'paste_image').length, 0, '경로가 있으면 복사본을 만들지 않는다');
});

test('드롭 — 경로 없는 이미지 파일은 붙여넣기 경로 · 이미지가 아닌 파일은 안내', async () => {
    const c = chat();
    c.send('session_init', INIT_ON);
    const img = new c.window.File([new Uint8Array(8)], 'a.png', { type: 'image/png' });
    const txt = new c.window.File(['x'], 'a.txt', { type: 'text/plain' });
    drop(c.window, { files: [img, txt] });
    await flush();
    assert.strictEqual(c.posted.filter((x) => x.type === 'paste_image').length, 1);
    assert.match(c.$('#attach-hint').textContent, /이미지가 아닌 파일은/);
});

test('드롭 — 관계없는 드래그(텍스트 선택 등)는 가로채지 않는다', () => {
    const c = chat();
    c.send('session_init', INIT_ON);
    const composer = c.document.querySelector('.composer');
    const over = new c.window.Event('dragover', { bubbles: true, cancelable: true });
    Object.defineProperty(over, 'dataTransfer', { value: { types: ['text/plain'], files: [], getData: () => '' } });
    composer.dispatchEvent(over);
    assert.strictEqual(over.defaultPrevented, false);
    assert.strictEqual(composer.classList.contains('drop-target'), false);
});

test('미리보기 — 성공한 붙여넣기 칩에만, 칩을 지우면 메모리에서도 지운다', async () => {
    const c = chat();
    c.send('session_init', INIT_ON);
    paste(c.window, [imageItem(c.window)]);
    paste(c.window, [imageItem(c.window)]);
    await flush();
    const [t1, t2] = c.posted.filter((m) => m.type === 'paste_image').map((m) => m.payload.token);
    const P = '/s/pasted-images/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee.png';
    c.send('paste_image_result', { ok: true, token: t1, path: P });
    c.send('paste_image_result', { ok: false, token: t2, reason: '거절' });
    c.send('context_update', { attached_paths: [P, '/w/a.py'], attached_snippets: [], labels: { [P]: '붙여넣은 이미지 1' } });
    const thumbs = c.$$('.ctx-chip img.ctx-thumb');
    assert.strictEqual(thumbs.length, 1);
    assert.strictEqual(thumbs[0].getAttribute('src'), 'data:image/png;base64,AAAA');
    c.send('context_update', { attached_paths: ['/w/a.py'], attached_snippets: [] });
    c.send('context_update', { attached_paths: [P], attached_snippets: [], labels: { [P]: '붙여넣은 이미지 1' } });
    assert.strictEqual(c.$$('.ctx-chip img.ctx-thumb').length, 0);
});
