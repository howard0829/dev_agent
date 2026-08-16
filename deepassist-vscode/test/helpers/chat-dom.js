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
const { JSDOM } = require('jsdom');

const ROOT = path.resolve(__dirname, '..', '..');
const CHAT = path.join(ROOT, 'webview', 'chat');

function loadChat() {
    const html = fs.readFileSync(path.join(CHAT, 'index.html'), 'utf8')
        // 템플릿 자리표시자 script는 로드하지 않는다(아래에서 스텁/실물을 직접 주입).
        .replace(/<script src="\{\{[A-Z_]+\}\}"><\/script>/g, '');

    const dom = new JSDOM(html, { runScripts: 'outside-only', pretendToBeVisual: true });
    const { window } = dom;

    const posted = [];
    window.acquireVsCodeApi = () => ({
        postMessage: (m) => posted.push(m),
        getState: () => null,
        setState: () => {},
    });

    // 마크다운 스텁 — 입력을 그대로 돌려준다(파서가 아니라 렌더 배치를 본다).
    window.GtasMarkdown = {
        render: (t) => String(t == null ? '' : t),
        escapeHtml: (s) => String(s == null ? '' : s)
            .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;').replace(/'/g, '&#039;'),
    };

    // 진행 패널 스텁 — 호출만 기록한다(패널 자체는 이 테스트의 대상이 아니다).
    const trackerCalls = [];
    class StubTracker {
        constructor() { this.state = { toolEntries: [] }; }
        start() { trackerCalls.push('start'); }
        stop() {}
        hide() { trackerCalls.push('hide'); }
        onStatus() {} onPhaseEnter() {} onPhaseExit() {} onProgress() {}
        onToolCall(p) { trackerCalls.push(['onToolCall', p]); }
        onAgentText(p) { trackerCalls.push(['onAgentText', p]); }
        incrementLlmCount() {}
    }
    class StubAgents {
        onActivity(p) { trackerCalls.push(['onActivity', p]); }
        hide() {}
    }
    window.GtasProgress = { ProgressTracker: StubTracker, AgentsTracker: StubAgents };
    window.GtasDiff = { render: () => '' };

    // ⚠ jsdom에는 `CSS.escape`가 없다(실제 webview는 Chromium이라 있다). 환경 격차일 뿐
    //   제품 코드의 결함이 아니므로 여기서 메운다 — 없으면 첫 렌더에서 바로 터진다.
    if (!window.CSS || typeof window.CSS.escape !== 'function') {
        window.CSS = Object.assign(window.CSS || {}, {
            escape: (v) => String(v).replace(/[^a-zA-Z0-9_-]/g, (c) => '\\' + c),
        });
    }

    // main.js는 IIFE라 window 컨텍스트에서 평가하면 그대로 배선된다.
    dom.window.eval(fs.readFileSync(path.join(CHAT, 'main.js'), 'utf8'));

    /** 서버 → webview 메시지 1건을 밀어 넣는다(extension이 postMessage 하는 형태). */
    function send(type, payload) {
        const ev = new window.MessageEvent('message', { data: { type, payload } });
        window.dispatchEvent(ev);
    }

    const $ = (sel) => window.document.querySelector(sel);
    const $$ = (sel) => Array.from(window.document.querySelectorAll(sel));

    return { dom, window, document: window.document, send, posted, trackerCalls, $, $$ };
}

module.exports = { loadChat };
