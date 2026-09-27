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
 */
function loadChat(opts = {}) {
    // ⚠ CSS도 **실물을 그대로** 인라인한다. jsdom에는 레이아웃이 없지만 캐스케이드는 있어서
    //   `getComputedStyle`로 "규칙이 이 요소에 실제로 적용되는가"를 물을 수 있다 —
    //   본문 컨테이너가 바뀌었는데 스타일 선택자가 따라오지 못한 회귀(v0.1.36의 불렛
    //   튀어나감)를 잡는 유일한 자동 수단이다.
    const html = fs.readFileSync(path.join(CHAT, 'index.html'), 'utf8')
        // 템플릿 자리표시자 script는 로드하지 않는다(아래에서 스텁/실물을 직접 주입).
        .replace(/<script src="\{\{[A-Z_]+\}\}"><\/script>/g, '')
        .replace('<link rel="stylesheet" href="{{THEME_CSS}}">',
            `<style>${fs.readFileSync(path.join(SHARED, 'theme.css'), 'utf8')}</style>`)
        .replace('<link rel="stylesheet" href="{{STYLES_CSS}}">',
            `<style>${fs.readFileSync(path.join(CHAT, 'styles.css'), 'utf8')}</style>`);

    // ⚠ 이벤트 핸들러 안에서 난 예외는 jsdom이 삼킨다 — 핸들러가 중간에 끊겨도 테스트는
    //   통과한다. 모아 두고 `errors`로 노출해 **단언할 수 있게** 한다(콘솔로도 계속 흘린다).
    const errors = [];
    const virtualConsole = new VirtualConsole();
    virtualConsole.forwardTo(console);          // 콘솔로도 계속 흘린다(삼키지 않는다)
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
        holdRender() {} releaseRender() {}
        onStatus() {} onPhaseEnter() {} onPhaseExit() {} onProgress() {}
        onToolCall(p) { trackerCalls.push(['onToolCall', p]); }
        onAgentText(p) { trackerCalls.push(['onAgentText', p]); }
        incrementLlmCount() {}
    }
    // ⚠ 스텁은 **실물의 공개 메서드를 모두** 갖춰야 한다(`progress.js`의 `AgentsTracker`).
    //   빠진 메서드는 이벤트 핸들러 안에서 TypeError를 내는데, jsdom은 그것을 삼키고
    //   테스트는 그대로 통과한다 — 핸들러가 중간에 끊긴 채로. (`start()`가 실제로 빠져
    //   있었고, 전송 버튼 클릭 경로가 조용히 중단되고 있었다.)
    class StubAgents {
        reset() {}
        start() { trackerCalls.push('agents:start'); }
        stop() {}
        hide() { trackerCalls.push('agents:hide'); }
        onActivity(p) { trackerCalls.push(['onActivity', p]); }
        render() {}
    }
    if (opts.realProgress) {
        // ⚠ 타이머는 돌리지 않는다 — 실물 트래커는 1초 interval을 거는데, 그대로 두면 테스트
        //   프로세스가 끝나지 않는다. 경과 시간은 렌더 시점의 계산이라 타이머 없이도 보인다.
        window.setInterval = () => 0;
        window.clearInterval = () => {};
        window.eval(fs.readFileSync(path.join(CHAT, 'progress.js'), 'utf8'));
    } else {
        window.GtasProgress = { ProgressTracker: StubTracker, AgentsTracker: StubAgents };
    }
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

    return { dom, window, document: window.document, send, posted, trackerCalls, errors, $, $$ };
}

module.exports = { loadChat };
