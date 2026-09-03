/*
 * 진행 표시 애니메이션이 **끊기지 않는가** — 회귀 고정.
 *
 * 배경(2026-09-01): "도구 실행 중인데 스피너가 회전하지 않고 멈춰 있다"는 신고의 원인이
 * 둘이었다.
 *   A. `@media (prefers-reduced-motion: reduce)`가 `.tc-spin`의 animation만 껐다.
 *      .tc-spin은 "위쪽 테두리가 투명한 링"이라 멈추면 **각도가 고정된 반쪽 링**이 남아
 *      고장 난 스피너로 보였다.
 *      ⚠ 2026-09-03에 **가드 자체를 없앴다** — 실행 중 표시는 reduce에서도 회전한다.
 *        (가드가 이 파일의 무한 애니메이션 넷 중 하나에만 있어 도구 카드만 정지 표시가
 *         되는 어중간한 상태였다. 결정 근거는 styles.css의 해당 주석.)
 *        아래 테스트는 **가드가 없음**을 고정하되, 되돌릴 때를 위해 위 반쪽 링 교훈도
 *        함께 고정한다 — 다시 넣는다면 `animation: none`만으로는 안 된다.
 *   B. 진행/서브에이전트 패널이 1초 타이머로 컨테이너 `innerHTML`을 통째로 다시 썼다.
 *      매초 DOM 노드가 새로 생기니 **CSS 애니메이션이 0초부터 다시 시작**했다 —
 *      0.8초짜리 회전이 1초마다 리셋돼 "돌다가 처음으로 튀는" 모습이 된다.
 *
 * ⚠ jsdom은 `prefers-reduced-motion`을 getComputedStyle에 반영하지 않는다(확인함).
 *   그래서 A는 **스타일시트 규칙 자체**를 CSSOM으로 읽어 계약을 고정한다.
 *
 * 실행: npm test  (node --test · jsdom)
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const path = require('node:path');
const { JSDOM } = require('jsdom');

const CHAT = path.join(__dirname, '..', 'webview', 'chat');

/** progress.js를 **실물 그대로** 띄운다(main.js는 필요 없다 — 트래커만 본다). */
function loadProgress() {
    const dom = new JSDOM(
        `<div id="progress-section"><div id="progress-panel"></div></div>
         <div id="agents-section"><span id="agents-count"></span><div id="agents-panel"></div></div>`,
        { runScripts: 'outside-only', pretendToBeVisual: true });
    const { window } = dom;
    window.eval(fs.readFileSync(path.join(CHAT, 'progress.js'), 'utf8'));
    const timers = [];
    window.setInterval = (fn, ms) => { timers.push({ fn, ms }); return timers.length; };
    window.clearInterval = () => {};
    return {
        window,
        timers,
        $: (sel) => window.document.querySelector(sel),
        $$: (sel) => Array.from(window.document.querySelectorAll(sel)),
        ...window.GtasProgress,
    };
}

// ── A. 실행 중 스피너는 reduce 환경에서도 회전한다 ──

test('실행 중 스피너의 회전을 끄는 reduced-motion 가드가 없다', () => {
    const dom = new JSDOM(`<style>${fs.readFileSync(path.join(CHAT, 'styles.css'), 'utf8')}</style>`);
    const sheet = dom.window.document.styleSheets[0];
    const media = Array.from(sheet.cssRules).filter(
        (r) => r.conditionText && r.conditionText.includes('prefers-reduced-motion'));

    const spinRules = media.flatMap((m) => Array.from(m.cssRules))
        .filter((r) => r.selectorText && r.selectorText.includes('.tc-spin'));

    for (const r of spinRules) {
        // 되돌리는 것 자체는 막지 않는다 — 다만 **반쪽 링으로 굳는 방식**만은 막는다.
        // (2026-09-01 신고의 정체. 링을 그대로 두고 회전만 끄면 고장 난 스피너로 보인다.)
        if (r.style.animation !== 'none') continue;
        // ⚠ `border: none`은 cssstyle이 longhand로 풀어 놓아 shorthand getter가 'medium'을
        //   돌려준다 — border-style로 확인한다.
        assert.equal(r.style.borderStyle, 'none',
            'animation만 끄면 각도가 고정된 반쪽 링이 남아 "멈춘 스피너"로 보인다 — '
            + '링을 없애고 정적 표시로 바꿔야 한다');
        assert.ok(r.style.background, '링을 없앴으면 대신 보일 것(채운 점)이 있어야 한다');
        assert.ok(r.selectorText.includes('.running'),
            '완료·실패 카드(✓/✕)까지 건드리면 기호가 사라진다 — .running에만 적용할 것');
    }

    // 현재 정책: 가드 없음 — 실행 중은 언제나 회전한다.
    const stopped = spinRules.filter((r) => r.style.animation === 'none');
    assert.equal(stopped.length, 0,
        '실행 중 스피너의 회전을 끄는 reduced-motion 규칙이 생겼다. '
        + '이 파일의 무한 애니메이션 넷(tc-spin·agSpin·pulseDot·pulseGlow) 중 하나에만 가드를 '
        + '두면 reduce 환경에서 도구 카드만 정지 표시가 된다 — 넣으려면 넷 모두에 넣을 것.');
});

test('무한 애니메이션 넷 중 어느 것도 reduced-motion 가드를 갖지 않는다 (정책 일관성)', () => {
    const css = fs.readFileSync(path.join(CHAT, 'styles.css'), 'utf8');
    const dom = new JSDOM(`<style>${css}</style>`);
    const sheet = dom.window.document.styleSheets[0];

    // 전제 — 넷이 실제로 이 파일에 살아 있는가(이름이 바뀌면 이 테스트가 헛돈다).
    for (const name of ['tc-spin', 'agSpin', 'pulseDot', 'pulseGlow']) {
        assert.ok(css.includes(`@keyframes ${name}`) || css.includes(`animation: ${name}`),
            `전제 실패: ${name} 애니메이션을 찾지 못했다`);
    }

    const guarded = Array.from(sheet.cssRules)
        .filter((r) => r.conditionText && r.conditionText.includes('prefers-reduced-motion'))
        .flatMap((m) => Array.from(m.cssRules))
        .filter((r) => r.style && r.style.animation === 'none')
        .map((r) => r.selectorText);

    assert.deepEqual(guarded, [],
        '동작 줄이기 정책은 넷 전부에 적용하거나 전부 적용하지 않는다 — '
        + `일부에만 걸려 있다: ${guarded.join(', ')}`);
});

// ── B. 1초 갱신이 애니메이션 노드를 다시 만들지 않는다 ──

test('서브에이전트 패널: 갱신해도 스피너 노드가 살아남는다', () => {
    const h = loadProgress();
    const at = new h.AgentsTracker(h.$('#agents-panel'));
    at.onActivity({ event: 'start', agent_id: 'a1', name: 'explorer', tool_count: 1 });

    const spinner = h.$('.ag-spinner');
    assert.ok(spinner, '전제: 실행 중 항목에 스피너가 있다');

    at.render();                       // 1초 타이머가 하는 일
    at.render();
    assert.strictEqual(h.$('.ag-spinner'), spinner,
        '갱신마다 스피너가 새로 만들어지면 회전이 매번 0초부터 다시 시작한다');

    at.onActivity({ event: 'progress', agent_id: 'a1', tool_count: 4 });
    assert.strictEqual(h.$('.ag-spinner'), spinner, '같은 항목의 갱신도 노드를 유지해야 한다');
    assert.equal(h.$('.ag-tools').textContent, '🔧 4', '값은 갱신돼야 한다');
});

test('서브에이전트 패널: 추가·종료가 로스터와 어긋나지 않는다', () => {
    const h = loadProgress();
    const at = new h.AgentsTracker(h.$('#agents-panel'));
    at.onActivity({ event: 'start', agent_id: 'a1', name: 'explorer' });
    const first = h.$('.ag-spinner');

    at.onActivity({ event: 'start', agent_id: 'a2', name: 'reviewer', detail: '리뷰 중' });
    assert.equal(h.$$('.ag-entry').length, 2);
    assert.strictEqual(h.$$('.ag-spinner')[0], first, '새 항목 추가가 기존 스피너를 갈아치우면 안 된다');
    assert.deepEqual(h.$$('.ag-name').map((e) => e.textContent), ['explorer', 'reviewer'],
        '삽입 순서가 보존돼야 한다');
    assert.equal(h.$('#agents-count').textContent, '(2 실행 중)');

    at.onActivity({ event: 'end', agent_id: 'a1' });
    assert.equal(h.$$('.ag-entry').length, 1, '끝난 항목은 즉시 사라진다');
    assert.equal(h.$('.ag-name').textContent, 'reviewer');
    assert.equal(h.$('#agents-count').textContent, '(1 실행 중)');

    at.onActivity({ event: 'end', agent_id: 'a2' });
    assert.equal(h.$$('.ag-entry').length, 0);
    assert.equal(h.$('#agents-count').textContent, '');
});

test('진행 패널: 1초 타이머는 경과 시간만 고쳐 쓴다', () => {
    const h = loadProgress();
    const pt = new h.ProgressTracker(h.$('#progress-panel'));
    pt.start();

    const tick = h.timers.find((t) => t.ms === 1000);
    assert.ok(tick, '1초 갱신 타이머가 없다');

    pt.onStatus({ message: 'LLM 응답 대기', activity: 'thinking' });
    const avatar = h.$('.agent-avatar');          // pulseGlow 2s
    const dot = h.$('.thinking-dots span');       // bounceDot 1.2s
    assert.ok(avatar && dot, '전제: 애니메이션 요소가 그려져 있다');

    pt.state.startTime -= 65_000;                 // 65초 전에 시작한 것으로
    tick.fn();                                    // 타이머 1회 발화

    assert.strictEqual(h.$('.agent-avatar'), avatar,
        '매초 아바타를 다시 만들면 pulseGlow(2s)가 절반만 반복된다');
    assert.strictEqual(h.$('.thinking-dots span'), dot,
        '매초 점을 다시 만들면 bounceDot(1.2s)이 매초 처음으로 튄다');
    assert.equal(h.$('[data-role="elapsed"]').textContent, '1:05', '경과 시간은 갱신돼야 한다');
});

test('진행 패널: 아직 그리기 전에 타이머가 돌아도 깨지지 않는다', () => {
    const h = loadProgress();
    const pt = new h.ProgressTracker(h.$('#progress-panel'));
    pt.tick();                                    // start() 전 — 그려진 것이 없다
    assert.ok(h.$('[data-role="elapsed"]'), '이 경우엔 전체 렌더로 폴백해야 한다');
});
