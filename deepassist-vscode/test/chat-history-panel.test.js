/*
 * 기록 패널(webview/chat/history.js) — 실제 index.html을 jsdom에 띄운다.
 * 설계: docs/design/multi-session-tabs.html §04 B · §06.
 *
 * 고정하는 것: 묶음(오늘 · 어제 · 지난 7일 · 이전 — 나이를 받아 이 화면의 시계로) · 검색 · 필터 · 상태별 삭제 가능 여부 · 확인 줄 ·
 * 이름 편집(Enter / Esc / IME 조합 중 Enter 무시) · history_changed 재요청 · 열 수 없는 행 · 제목은 글자로.
 * 음성 대조: history.js의 Enter 처리에서 `isComposing` 검사를 빼면 IME 테스트가, `deletable` 검사를 빼면 삭제 테스트가 실패한다.
 *
 * 실행: npm test
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadChat } = require('./helpers/chat-dom');

const H = 3600 * 1000;
const D = 24 * H;
const MARKUP_TITLE = '<b class="injected">굵게</b>';
const item = (o) => ({ turns: 3, age: 5 * 60000, status: 'stored', why: '', running: false, deletable: true, ...o });

function open(items) {
    const h = loadChat();
    h.$('#history-btn').hidden = false;
    h.$('#history-btn').click();
    const req = h.posted.filter((m) => m.type === 'history_request');
    assert.strictEqual(req.length, 1, '열면 목록을 요청한다');
    h.send('history_list', { items, open: 2, max: 10 });
    return h;
}
const rows = (h) => h.$$('.hist-row').map((r) => r.querySelector('.hist-title')?.textContent);
const groups = (h) => h.$$('.hist-group').map((g) => g.textContent);
const key = (h, el, k, extra = {}) => el.dispatchEvent(new h.window.KeyboardEvent('keydown', { key: k, bubbles: true, ...extra }));

test('묶음은 나이로 이 화면의 시계에서 낸다 — 오늘 · 어제 · 지난 7일 · 이전', () => {
    const h = loadChat();
    const { groupOf } = h.window.GtasHistory;
    const now = new Date(2026, 10, 27, 15, 0, 0).getTime();
    assert.strictEqual(groupOf(H, now), '오늘');
    assert.strictEqual(groupOf(16 * H, now), '어제');
    assert.strictEqual(groupOf(3 * D, now), '지난 7일');
    assert.strictEqual(groupOf(30 * D, now), '이전');
});

test('목록 · 검색 · 필터 — 제목은 글자로 넣는다', () => {
    const h = open([
        item({ id: 'a', title: '로그인 토큰 만료 버그', status: 'here', deletable: false }),
        item({ id: 'b', title: 'README 정리', status: 'open', running: true, deletable: false }),
        item({ id: 'c', title: MARKUP_TITLE, age: 40 * D }),
    ]);
    assert.deepStrictEqual(rows(h), ['로그인 토큰 만료 버그', 'README 정리', MARKUP_TITLE]);
    assert.strictEqual(h.$$('.history-panel .injected').length, 0, '마크업이 아니라 글자다');
    assert.deepStrictEqual(groups(h), ['오늘', '이전']);
    const badges = h.$$('.hist-row')[1].querySelectorAll('.hist-badge');
    assert.deepStrictEqual(Array.from(badges).map((b) => b.textContent), ['실행 중', '열림']);

    const search = h.$('.hist-search');
    search.value = 'readme';
    search.dispatchEvent(new h.window.Event('input'));
    assert.deepStrictEqual(rows(h), ['README 정리'], '대소문자 무시 검색');
    search.value = '';
    search.dispatchEvent(new h.window.Event('input'));
    h.$('.hist-filter[data-filter="running"]').click();
    assert.deepStrictEqual(rows(h), ['README 정리']);
    h.$('.hist-filter[data-filter="open"]').click();
    assert.deepStrictEqual(rows(h), ['로그인 토큰 만료 버그', 'README 정리']);
    h.$('.hist-filter[data-filter="all"]').click();
    assert.strictEqual(rows(h).length, 3);
});

test('행을 누르면 그 대화를 연다 — 다른 창 · 이어갈 수 없음은 열지 않고 이유를 보인다', () => {
    const h = open([
        item({ id: 'a', title: '보관된 대화' }),
        item({ id: 'b', title: '남의 창', status: 'other_window', why: '다른 창에서 쓰고 있습니다', deletable: false }),
        item({ id: 'c', title: '깨진 대화', status: 'blocked', why: '복원할 수 없습니다 — 손상' }),
    ]);
    h.$$('.hist-main')[1].click();
    h.$$('.hist-main')[2].click();
    assert.strictEqual(h.posted.filter((m) => m.type === 'history_open').length, 0);
    assert.strictEqual(h.$('.hist-note').textContent, '복원할 수 없습니다 — 손상');
    assert.strictEqual(h.$('.hist-why').textContent, '복원할 수 없습니다 — 손상', '이어갈 수 없는 사유가 행에 보인다');
    h.$$('.hist-main')[0].click();
    const opens = h.posted.filter((m) => m.type === 'history_open');
    assert.deepStrictEqual(opens.map((m) => m.id), ['a']);
    assert.strictEqual(h.$('#history-panel').hidden, true, '다른 대화를 열면 패널을 닫는다');
});

test('삭제는 지울 수 있는 행만 · 확인 줄을 거친다(confirm() 없음)', () => {
    const h = open([
        item({ id: 'a', title: '이 탭', status: 'here', deletable: false }),
        item({ id: 'b', title: '보관됨' }),
    ]);
    h.$$('.hist-delete')[0].click();
    assert.strictEqual(h.$$('.hist-confirm').length, 0, '지울 수 없는 행은 확인 줄도 띄우지 않는다');
    assert.strictEqual(h.$('.hist-note').textContent, '탭을 닫은 뒤 지울 수 있습니다');
    h.$$('.hist-delete')[1].click();
    assert.strictEqual(h.$$('.hist-confirm').length, 1);
    h.$('.hist-confirm-no').click();
    assert.strictEqual(h.$$('.hist-confirm').length, 0);
    assert.strictEqual(h.posted.filter((m) => m.type === 'history_delete').length, 0);
    h.$$('.hist-delete')[1].click();
    h.$('.hist-confirm-yes').click();
    assert.deepStrictEqual(h.posted.filter((m) => m.type === 'history_delete').map((m) => m.id), ['b']);
});

test('이름 편집 — Enter로 보내고 Esc로 취소 · IME 조합 중 Enter는 무시한다', () => {
    const h = open([item({ id: 'a', title: '옛 이름' })]);
    h.$('.hist-rename').click();
    let input = h.$('.hist-rename-input');
    assert.ok(input, '행 안에서 편집한다');
    input.value = '새 이름';
    key(h, input, 'Enter', { isComposing: true });
    assert.strictEqual(h.posted.filter((m) => m.type === 'history_rename').length, 0, '조합 중 Enter는 무시');
    key(h, input, 'Enter');
    assert.deepStrictEqual(h.posted.filter((m) => m.type === 'history_rename').map((m) => [m.id, m.title]), [['a', '새 이름']]);
    assert.strictEqual(h.$('.hist-rename-input'), null);

    h.$('.hist-rename').click();
    input = h.$('.hist-rename-input');
    input.value = '버릴 이름';
    key(h, input, 'Escape');
    assert.strictEqual(h.$('.hist-rename-input'), null);
    assert.strictEqual(h.posted.filter((m) => m.type === 'history_rename').length, 1, 'Esc는 보내지 않는다');
});

test('history_changed — 패널이 열려 있을 때만 다시 요청한다 · 실패 결과는 아래 한 줄로', () => {
    const h = open([item({ id: 'a', title: 'x' })]);
    h.send('history_changed', {});
    assert.strictEqual(h.posted.filter((m) => m.type === 'history_request').length, 2);
    h.$('.hist-close').click();
    h.send('history_changed', {});
    assert.strictEqual(h.posted.filter((m) => m.type === 'history_request').length, 2, '닫혀 있으면 요청하지 않는다');
    h.send('history_result', { op: 'open', id: 'a', ok: false, error: '대화 탭은 10개까지 열 수 있습니다' });
    assert.strictEqual(h.$('#history-panel').hidden, false, '실패는 패널을 다시 열어 보인다');
    assert.strictEqual(h.$('.hist-note').textContent, '대화 탭은 10개까지 열 수 있습니다');
});

test('history_show로 연다(명령 gtas.showHistory) · 빈 목록 안내', () => {
    const h = loadChat();
    h.send('history_show', {});
    assert.strictEqual(h.$('#history-panel').hidden, false);
    h.send('history_list', { items: [], open: 1, max: 10 });
    assert.strictEqual(h.$('.hist-empty').textContent, '보관된 대화가 없습니다');
});

test('탭 정보 — 탭 키를 webview 상태에 넣는다(재시작 뒤 짝짓기) · 상한 안내 줄', () => {
    const states = [];
    const h = loadChat({ setup: (w) => {
        const orig = w.acquireVsCodeApi;
        w.acquireVsCodeApi = () => {
            const api = orig();
            let st = { mode: 'agent' };
            api.getState = () => st;
            api.setState = (v) => { st = v; states.push(v); };
            return api;
        };
    } });
    h.send('tab_info', { key: 'tab-1', cap: 10, multi: true });
    assert.strictEqual(states[states.length - 1].tabKey, 'tab-1');
    assert.strictEqual(states[states.length - 1].mode, 'agent', '다른 상태를 지우지 않는다');
    h.send('tab_notice', { kind: 'cap', cap: 10, text: '대화 탭은 10개까지 열 수 있습니다.' });
    assert.strictEqual(h.$('#tab-notice').hidden, false);
    h.$('#tab-notice-open').click();
    assert.ok(h.posted.some((m) => m.type === 'show_open_chats'));
    assert.strictEqual(h.$('#tab-notice').hidden, true);
});

/** 설계 §04 "이 탭" 행 — 누르면 패널만 닫는다(확장에 열기를 보내지 않는다). */
test('"이 탭" 행을 누르면 패널만 닫는다', () => {
    const h = open([item({ id: 'a', title: '지금 대화', status: 'here', deletable: false })]);
    h.$('.hist-main').click();
    assert.strictEqual(h.posted.filter((m) => m.type === 'history_open').length, 0);
    assert.strictEqual(h.$('#history-panel').hidden, true);
});

// ── 보관 표시 · 기록 한도(ADR-0018) ──

test('보관 설정/해제 — 📌을 누르면 반대 값을 보낸다(화면은 다시 받은 목록으로만 바뀐다) · 보관 배지 · 다른 창의 대화는 누를 수 없다', () => {
    const h = open([
        item({ id: 'a', title: '보통' }),
        item({ id: 'b', title: '보관함', kept: true }),
        item({ id: 'c', title: '남의 창', status: 'other_window', why: '다른 창에서 쓰고 있습니다', deletable: false }),
    ]);
    const keeps = h.$$('.hist-keep');
    assert.strictEqual(keeps.length, 3, '모든 행에 보관 버튼이 있다');
    assert.strictEqual(keeps[0].getAttribute('aria-pressed'), 'false');
    assert.strictEqual(keeps[1].getAttribute('aria-pressed'), 'true');
    assert.strictEqual(keeps[1].getAttribute('aria-label'), '보관 해제');
    assert.strictEqual(keeps[2].disabled, true, '다른 창이 쥔 대화는 바꾸지 않는다');
    keeps[0].click();
    keeps[1].click();
    assert.deepStrictEqual(h.posted.filter((m) => m.type === 'history_keep').map((m) => [m.id, m.kept]), [['a', true], ['b', false]]);
    assert.strictEqual(h.$$('.hist-keep')[0].getAttribute('aria-pressed'), 'false', '확장의 답(history_changed → 목록) 전에는 바꾸지 않는다');
    const badges = (i) => Array.from(h.$$('.hist-row')[i].querySelectorAll('.hist-badge')).map((b) => b.textContent);
    assert.ok(badges(1).includes('📌 보관'));
    assert.ok(!badges(0).some((t) => t.includes('보관')));
});

test('보관 필터 · 한도 표시("보관 제외 n/50") · 한도 정보가 없으면(구 확장) 숨긴다', () => {
    const h = open([item({ id: 'a', title: '보통' }), item({ id: 'b', title: '보관함', kept: true })]);
    h.$('.hist-filter[data-filter="kept"]').click();
    assert.deepStrictEqual(rows(h), ['보관함']);
    assert.strictEqual(h.$('.hist-limit').hidden, true, 'limit이 없으면 숨긴다');
    h.send('history_list', { items: [item({ id: 'a', title: '보통' })], open: 1, max: 10, limit: { used: 37, max: 50 } });
    assert.strictEqual(h.$('.hist-limit').hidden, false);
    assert.strictEqual(h.$('.hist-limit').textContent, '보관 제외 37/50');
    h.send('history_list', { items: [], open: 1, max: 10, limit: { used: 0, max: 0 } });
    assert.strictEqual(h.$('.hist-limit').hidden, true, '한도 0(없음)이면 숨긴다');
});

test('보관한 대화도 직접 지울 수 있다 — 확인 줄이 보관한 대화임을 말한다', () => {
    const h = open([item({ id: 'b', title: '보관함', kept: true })]);
    h.$('.hist-delete').click();
    assert.match(h.$('.hist-confirm-text').textContent, /보관한 대화입니다/);
    h.$('.hist-confirm-yes').click();
    assert.deepStrictEqual(h.posted.filter((m) => m.type === 'history_delete').map((m) => m.id), ['b']);
});

/** Windows 한국어 IME 순서(조합 중 Enter → 확정, Enter는 다시 오지 않는다) — 한 번의 Enter로 이름이 바뀐다(2026-11-28 V15). */
test('이름 편집 — Windows IME 순서(조합 중 Enter → 확정): 한 번의 Enter로 반영 · 다른 키가 먼저 오면 반영하지 않는다', async () => {
    const tick = () => new Promise((r) => setTimeout(r, 0));
    const h = open([item({ id: 'a', title: '옛 이름' })]);
    h.$('.hist-rename').click();
    let input = h.$('.hist-rename-input');
    input.value = '기록';
    const down = new h.window.KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true, isComposing: true });
    Object.defineProperty(down, 'keyCode', { value: 229 });
    input.dispatchEvent(down);
    assert.strictEqual(h.posted.filter((m) => m.type === 'history_rename').length, 0, '조합 중에는 반영하지 않는다(마지막 글자가 잘린다)');
    input.dispatchEvent(new h.window.CompositionEvent('compositionend', { data: '록', bubbles: true }));
    await tick();
    assert.deepStrictEqual(h.posted.filter((m) => m.type === 'history_rename').map((m) => [m.id, m.title]), [['a', '기록']]);
    assert.strictEqual(h.$('.hist-rename-input'), null);

    h.$('.hist-rename').click();
    input = h.$('.hist-rename-input');
    input.value = '다른';
    const down2 = new h.window.KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true, isComposing: true });
    Object.defineProperty(down2, 'keyCode', { value: 229 });
    input.dispatchEvent(down2);
    input.dispatchEvent(new h.window.KeyboardEvent('keydown', { key: 'a', bubbles: true }));
    input.dispatchEvent(new h.window.CompositionEvent('compositionend', { data: '른', bubbles: true }));
    await tick();
    assert.strictEqual(h.posted.filter((m) => m.type === 'history_rename').length, 1, '조합이 Enter로 끝나지 않았으면 반영하지 않는다');
});
