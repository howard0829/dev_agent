/*
 * 채팅 webview의 내 스킬 — 동기화 결과 반영 · 칩 재판정(V16) · "동기화 중" 행 · "＋ 새 스킬 만들기"(실물 index.html + main.js, jsdom).
 * 설계: docs/design/skills-ui.html §07(동기화 중 · 바닥 항목 · 빈 카탈로그) · §10(chipAvailability) · V16
 *
 * 고정하는 계약
 *   · skills_sync_result가 오면 카탈로그가 기본 + 내 스킬로 바뀌고, 꽂혀 있던 mine:* 칩이 다시 판정된다:
 *     결과에 있음 → 사용 가능 · errors에 있음 → "거부: 사유" · 둘 다 없음 → "내 스킬 폴더에 없습니다".
 *   · 서버가 내 스킬을 받지 않는 연결에서는 결과를 무시한다(광고 없는 결과로 칩이 살아나지 않게).
 *   · 받는 연결에서 결과 전에는 팝업에 "내 스킬 동기화 중…"(고를 수 없음), 받지 않으면 그 행도 "새 스킬 만들기"도 없다.
 *   · "＋ 새 스킬 만들기"는 클릭(mousedown) · 고를 행이 없을 때의 Tab으로 skill_action{new}를 보낸다. Enter는 가로채지 않는다.
 *
 * 음성 대조(2026-10-11): 2-5 전 main.js(1단계 커밋 5c20bf5)로 돌리면 결과 반영·동기화 중·새 스킬 테스트가 실패한다. 받지 않는
 * 서버의 테스트와 "고를 행이 있으면 Tab은 선택"은 그 전에도
 * 통과한다 — 바뀌면 안 되는 쪽의 고정이다.
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadChat } = require('./helpers/chat-dom');

const REVIEW = { id: 'deepassist:review', name: 'review', description: '변경 파일 점검', argument_hint: '', source: 'default' };
const MINE = { id: 'mine:pr', name: 'pr', description: 'PR 요약', argument_hint: '[범위]', source: 'user' };
const users = (h) => h.posted.filter((m) => m.type === 'user_message');
const actions = (h) => h.posted.filter((m) => m.type === 'skill_action').map((m) => m.action);

function ready(skills, config) {
    const h = loadChat();
    h.send('connection_state', { connected: true });
    h.send('session_init', { apps: [], config, skills });
    return h;
}
function type(h, value) {
    const ta = h.$('#prompt-input');
    ta.value = value;
    ta.setSelectionRange(value.length, value.length);
    ta.dispatchEvent(new h.window.Event('input', { bubbles: true }));
}
function key(h, k) {
    const ev = new h.window.KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true });
    h.$('#prompt-input').dispatchEvent(ev);
    return ev;
}
const result = (skills, errors = []) => ({ seq: 1, ok: true, skills, errors });

test('동기화 결과 — 내 스킬이 팝업에 들어오고 배지가 "내 스킬"', () => {
    const h = ready([REVIEW], { user_skills: true });
    h.send('skills_sync_result', result([REVIEW, MINE]));
    type(h, '/');
    const names = h.$$('#skill-popup .skill-opt:not(.empty)').map((r) => [r.querySelector('.skill-opt-name').textContent,
        r.querySelector('.skill-opt-badge').textContent]);
    assert.deepEqual(names, [['review', '기본'], ['pr', '내 스킬']]);
    assert.ok(!h.$('#skill-popup').textContent.includes('동기화 중'));
});

test('V16 — 꽂혀 있던 내 스킬 칩: 동기화 중 → 사용 가능 · 거부 사유 · 폴더에 없음', () => {
    const h = ready([REVIEW], { user_skills: true });
    h.send('skills_sync_result', result([REVIEW, MINE]));
    type(h, '/pr');
    key(h, 'Enter');
    assert.equal(h.$('#skill-chip-label').textContent, '/pr');
    h.send('session_init', { apps: [], config: { user_skills: true }, skills: [REVIEW] });    // 재접속
    assert.equal(h.$('#skill-chip').title, '동기화 중…');
    h.$('#send-btn').click();
    assert.equal(users(h).length, 0, '동기화 중인 칩으로는 보내지 않는다');
    h.send('skills_sync_result', result([REVIEW, MINE]));
    assert.ok(!h.$('#skill-chip').classList.contains('unavailable'));
    h.send('skills_sync_result', result([REVIEW], [{ name: 'pr', reason: '허용되지 않는 frontmatter 키: model' }]));
    assert.equal(h.$('#skill-chip').title, '거부: 허용되지 않는 frontmatter 키: model');
    h.send('skills_sync_result', result([REVIEW]));
    assert.equal(h.$('#skill-chip').title, '내 스킬 폴더에 없습니다');
    h.$('#skill-chip-x').dispatchEvent(new h.window.MouseEvent('click', { bubbles: true }));
    assert.equal(h.$('#skill-chip').hidden, true, '×로 지울 수 있다');
});

test('받지 않는 연결 — 결과를 무시하고, 동기화 중 행·새 스킬 항목이 없다', () => {
    const h = ready([REVIEW], { user_skills: false });
    h.send('skills_sync_result', result([REVIEW, MINE]));
    type(h, '/');
    const text = h.$('#skill-popup').textContent;
    assert.ok(!text.includes('pr') && !text.includes('동기화 중') && !text.includes('새 스킬'));
});

test('받는 연결 · 결과 전 — 동기화 중 행(고를 수 없음)과 새 스킬 항목', () => {
    const h = ready([], { user_skills: true });
    type(h, '/');
    const text = h.$('#skill-popup').textContent;
    assert.match(text, /내 스킬 동기화 중…/);
    assert.match(text, /＋ 새 스킬 만들기/);
    assert.ok(!text.includes('사용 가능한 스킬이 없습니다'), '동기화 중에는 "없다"고 말하지 않는다');
});

test('새 스킬 만들기 — 클릭과 (고를 행이 없을 때) Tab · Enter는 가로채지 않는다', () => {
    const h = ready([], { user_skills: true });
    h.send('skills_sync_result', result([]));
    type(h, '/');
    h.$('#skill-popup .skill-new').dispatchEvent(new h.window.MouseEvent('mousedown', { bubbles: true, cancelable: true }));
    assert.deepEqual(actions(h), ['new']);
    assert.equal(h.$('#skill-popup').hidden, true);
    type(h, '/');
    assert.equal(key(h, 'Tab').defaultPrevented, true);
    assert.deepEqual(actions(h), ['new', 'new']);
    type(h, '/');
    key(h, 'Enter');
    assert.equal(users(h).length, 1, '빈 카탈로그에서 Enter는 종전대로 전송');
});

test('고를 행이 있으면 Tab은 종전대로 선택이다', () => {
    const h = ready([REVIEW], { user_skills: true });
    h.send('skills_sync_result', result([REVIEW]));
    type(h, '/re');
    key(h, 'Tab');
    assert.equal(h.$('#skill-chip-label').textContent, '/review');
    assert.deepEqual(actions(h), []);
});
