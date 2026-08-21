/*
 * 설정 webview를 jsdom에 띄우는 하네스.
 *
 * ⚠ DOM은 **실제 `webview/settings/index.html`을 그대로 읽어** 만든다(chat 하네스와 같은
 *   이유). 손으로 흉내 낸 DOM이면 "main.js가 참조하는 id가 index.html에 없다"를 놓친다 —
 *   드롭다운은 엘리먼트가 하나 늘어난 변경이라 바로 그 종류의 회귀가 가능하다.
 *
 * 여기서 검증하는 것은 **서버 메타(`providers[]`) → 입력란 형태**라는 계약이다.
 * 스타일·확장 호스트는 대상이 아니다.
 */
const fs = require('node:fs');
const path = require('node:path');
const { JSDOM, VirtualConsole } = require('jsdom');

const ROOT = path.resolve(__dirname, '..', '..');
const SETTINGS = path.join(ROOT, 'webview', 'settings');

function loadSettings() {
    const html = fs.readFileSync(path.join(SETTINGS, 'index.html'), 'utf8')
        .replace(/<script src="\{\{[A-Z_]+\}\}"><\/script>/g, '')
        .replace(/<link rel="stylesheet" href="\{\{[A-Z_]+\}\}">/g, '');

    // ⚠ 핸들러 안의 예외를 jsdom이 삼키므로 모아 두고 단언할 수 있게 노출한다.
    const errors = [];
    const virtualConsole = new VirtualConsole();
    virtualConsole.forwardTo(console);
    virtualConsole.on('jsdomError', (e) => errors.push(e));

    const dom = new JSDOM(html, { runScripts: 'outside-only', pretendToBeVisual: true, virtualConsole });
    const { window } = dom;
    window.addEventListener('error', (e) => errors.push(e.error || e.message));

    const posted = [];
    window.acquireVsCodeApi = () => ({
        postMessage: (m) => posted.push(m),
        getState: () => null,
        setState: () => {},
    });

    dom.window.eval(fs.readFileSync(path.join(SETTINGS, 'main.js'), 'utf8'));

    /** 확장 → webview 메시지 1건. */
    function send(type, payload) {
        window.dispatchEvent(new window.MessageEvent('message', { data: { type, payload } }));
    }

    const $ = (id) => window.document.getElementById(id);
    /** 표시 여부 — main.js가 `style.display`로만 감춘다(레이아웃은 jsdom에 없다). */
    const shown = (id) => $(id).style.display !== 'none';
    const options = (id) => Array.from($(id).options).map((o) => o.value);

    /** 사용자가 값을 바꾼 것과 같은 이벤트 순서(`input` → `change`). */
    function setValue(id, value) {
        $(id).value = value;
        $(id).dispatchEvent(new window.Event('input', { bubbles: true }));
        $(id).dispatchEvent(new window.Event('change', { bubbles: true }));
    }

    function clickProvider(id) {
        $('provider-radios').querySelector(`[data-provider="${id}"]`).click();
    }

    return { dom, window, document: window.document, send, posted, errors, $, shown, options, setValue, clickProvider };
}

/** 서버 `ui_meta()` 한 항목의 모양(빠뜨린 필드가 없게 여기서 채운다). */
function providerMeta(id, extra = {}) {
    return Object.assign({
        id,
        label: id,
        visible: true,
        enabled: true,
        default_url: '',
        default_model: '',
        default_api_key: '',
        has_env_api_key: false,
        models: [],
        capabilities: { needs_api_key: false, exposes_endpoint: false },
    }, extra);
}

module.exports = { loadSettings, providerMeta };
