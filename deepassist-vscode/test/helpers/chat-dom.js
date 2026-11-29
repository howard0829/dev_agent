/*
 * 채팅 webview를 jsdom에 띄우는 하네스.
 *
 * ⚠ DOM은 **실제 `webview/chat/index.html`을 그대로 읽어** 만든다. 손으로 흉내 낸 DOM을
 *   쓰면 "main.js가 참조하는 id가 index.html에 없다"는 종류의 회귀를 놓친다.
 *
 * 외부 의존(marked·DOMPurify·progress.js)은 스텁으로 대체한다 — 여기서 검증하려는 것은
 * **main.js의 렌더 계약**(세그먼트 append·도구 카드·추론 접힘·복사 범위)이지 마크다운
 * 파서가 아니다. 스텁은 입력을 그대로 통과시키므로 렌더 결과에서 텍스트를 바로 볼 수 있다.
 */
const fs = require('node:fs');
const path = require('node:path');
const { JSDOM, VirtualConsole } = require('jsdom');

const ROOT = path.resolve(__dirname, '..', '..');
const CHAT = path.join(ROOT, 'webview', 'chat');
const SHARED = path.join(ROOT, 'webview', 'shared');

/**
 * @param opts.realProgress 진행 패널을 스텁 대신 **실물 `progress.js`**로 띄운다. 패널의
 *   상태(경과 시간·호출 수·실행 중 로스터)까지 비교해야 하는 테스트가 쓴다 — 스텁은 호출만
 *   기록하므로 "다시 연 탭의 패널이 처음부터 열려 있던 탭과 같은가"를 물을 수 없다.
 * @param opts.hasFocus 이 webview에 사용자가 있는가(기본 true). jsdom의 `document.hasFocus()`는 늘 거짓이라 명시한다.
 * @param opts.setup `main.js`를 올리기 **전에** 창을 받아 손본다 — jsdom에 없는 브라우저 API(`ResizeObserver` 등)를
 *   가짜로 넣을 때 쓴다. main.js는 그런 API를 모듈 평가 시점에 한 번 확인한다.
 */
function loadChat(opts = {}) {
    const html = fs.readFileSync(path.join(CHAT, 'index.html'), 'utf8')
        .replace(/<script src="\{\{[A-Z_]+\}\}"><\/script>/g, '')
        .replace('<link rel="stylesheet" href="{{THEME_CSS}}">',
            `<style>${fs.readFileSync(path.join(SHARED, 'theme.css'), 'utf8')}</style>`)
        .replace('<link rel="stylesheet" href="{{STYLES_CSS}}">',
            `<style>${fs.readFileSync(path.join(CHAT, 'styles.css'), 'utf8')}</style>`);

    const errors = [];
    const virtualConsole = new VirtualConsole();
    virtualConsole.forwardTo(console);
    virtualConsole.on('jsdomError', (e) => errors.push(e));

    const dom = new JSDOM(html, { runScripts: 'outside-only', pretendToBeVisual: true, virtualConsole });
    const { window } = dom;
    window.addEventListener('error', (e) => errors.push(e.error || e.message));

    window.document.hasFocus = () => opts.hasFocus !== false;

    const posted = [];
    window.acquireVsCodeApi = () => ({
        postMessage: (m) => posted.push(m),
        getState: () => null,
        setState: () => {},
    });

    window.GtasMarkdown = {
        render: (t) => String(t == null ? '' : t),
        renderUser: (t) => String(t == null ? '' : t),
        escapeHtml: (s) => String(s == null ? '' : s)
            .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;').replace(/'/g, '&#039;'),
    };

    const trackerCalls = [];
    class StubTracker {
        constructor() { this.state = { toolEntries: [] }; }
        start() { trackerCalls.push('start'); }
        stop() {}
        hide() { trackerCalls.push('hide'); }
        holdRender() {} releaseRender() {}
        onStatus() {} onPhaseEnter() {} onPhaseExit() {} onProgress() {}
        onToolCall(p) { trackerCalls.push(['onToolCall', p]); }
        onAgentText(p) { trackerCalls.push(['onAgentText', p]); }
        setActivity() {}
    }
    class StubAgents {
        reset() {}
        start() { trackerCalls.push('agents:start'); }
        stop() {}
        hide() { trackerCalls.push('agents:hide'); }
        onActivity(p) { trackerCalls.push(['onActivity', p]); }
        render() {}
    }
    class StubTurnStatus {
        constructor() { this.running = false; }
        start() { this.running = true; }
        stop() { this.running = false; }
        onToolStart() {} onToolEnd() {} onAgentActivity() {} onText() {} onStatus() {}
    }
    if (opts.realProgress) {
        window.setInterval = () => 0;
        window.clearInterval = () => {};
        window.eval(fs.readFileSync(path.join(CHAT, 'progress.js'), 'utf8'));
    } else {
        window.eval(fs.readFileSync(path.join(CHAT, 'progress.js'), 'utf8'));
        window.GtasProgress = {
            ...window.GtasProgress,
            ProgressTracker: StubTracker, AgentsTracker: StubAgents, TurnStatus: StubTurnStatus,
        };
    }
    window.GtasDiff = { render: () => '' };
    window.eval(fs.readFileSync(path.join(CHAT, 'history.js'), 'utf8'));

    if (!window.CSS || typeof window.CSS.escape !== 'function') {
        window.CSS = Object.assign(window.CSS || {}, {
            escape: (v) => String(v).replace(/[^a-zA-Z0-9_-]/g, (c) => '\\' + c),
        });
    }

    if (typeof opts.setup === 'function') opts.setup(window);
    dom.window.eval(fs.readFileSync(path.join(CHAT, 'main.js'), 'utf8'));

    function send(type, payload) {
        const ev = new window.MessageEvent('message', { data: { type, payload } });
        window.dispatchEvent(ev);
    }

    const $ = (sel) => window.document.querySelector(sel);
    const $$ = (sel) => Array.from(window.document.querySelectorAll(sel));

    return { dom, window, document: window.document, send, posted, trackerCalls, errors, $, $$ };
}

module.exports = { loadChat };
