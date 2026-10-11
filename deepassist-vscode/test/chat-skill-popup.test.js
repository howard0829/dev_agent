/*
 * `/` 스킬 팝업 · 입력창 앞 칩 · 말풍선 배지 — 실물 index.html + main.js(jsdom).
 * 설계: docs/design/skills-ui.html §07(팝업 규칙) · §10(칩 · 키 처리 순서 · chipAvailability) · D3·D5·D9·D13·D14.
 *
 * 고정하는 계약
 *   · 구 서버(skills 키 없음)·스킬 0개 서버에서는 입력 동작과 placeholder가 **종전과 같다**(S4·S5·V15).
 *   · 팝업: 첫 토큰이 `/…`이고 커서가 그 안일 때만 · 두 번째 `/`·일치 없음·문장 중간에서는 닫힘 · 내장 스킬 비노출.
 *   · 키: 팝업이 열린 동안 IME 조합 중 Enter는 아무것도 하지 않는다 · Enter/Tab 선택 · Esc 닫고 같은 토큰 억제 ·
 *     빈 카탈로그는 Enter를 가로채지 않는다 · 커서 맨 앞 Backspace는 칩을 `/이름` 텍스트로 되돌린다.
 *   · 전송: 칩이 있으면 user_message.skill · 본문 없이도 보낼 수 있다 · 보낸 뒤 칩·본문이 함께 비워진다 ·
 *     쓸 수 없는 칩은 보내지 않고 사유를 보인다.
 *   · 배지: .message-content의 **형제** · id 접두로만 만든다(재생과 live가 같다).
 *
 * 음성 대조(2026-10-11): 스킬 구현 전 main.js·index.html로 돌리면 15건 중 14건이 실패한다. 통과하는 1건은
 * "구 서버에서는 종전과 같다"이다 — 바뀌면 안 되는 쪽의 고정이라 구현 전에도 통과하는 것이 맞다.
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadChat } = require('./helpers/chat-dom');

const REVIEW = { id: 'deepassist:review', name: 'review', description: '변경 파일 점검', argument_hint: '[파일]', source: 'default' };
const RELEASE = { id: 'deepassist:release-note', name: 'release-note', description: '릴리스 노트 초안 — review 결과를 정리', argument_hint: '', source: 'default' };
const MINE = { id: 'mine:pr', name: 'pr', description: 'PR 요약', argument_hint: '', source: 'user' };
const BUILTIN = { id: 'code-review', name: 'code-review', description: '내장', argument_hint: '', source: 'default' };

const OLD_AGENT = '🤖 에이전트 모드 — 자율 작업 수행 (Enter 전송)';
const users = (h) => h.posted.filter((m) => m.type === 'user_message');

function ready(skills, config = { user_skills: false }) {
    const h = loadChat();
    h.send('connection_state', { connected: true });
    const payload = { apps: [], config };
    if (skills !== undefined) payload.skills = skills;
    h.send('session_init', payload);
    return h;
}

function type(h, value, caret = value.length) {
    const ta = h.$('#prompt-input');
    ta.value = value;
    ta.setSelectionRange(caret, caret);
    ta.dispatchEvent(new h.window.Event('input', { bubbles: true }));
}

function key(h, k, init = {}) {
    const ev = new h.window.KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true, ...init });
    h.$('#prompt-input').dispatchEvent(ev);
    return ev;
}

const popupOpen = (h) => !h.$('#skill-popup').hidden;
const rows = (h) => h.$$('#skill-popup .skill-opt:not(.empty)').map((r) => r.querySelector('.skill-opt-name').textContent);

// ── 종전 동작 고정 ──

test('구 서버(skills 키 없음) — `/`에 팝업이 없고 placeholder·전송이 종전과 같다', () => {
    const h = ready(undefined);
    assert.equal(h.$('#prompt-input').placeholder, OLD_AGENT);
    type(h, '/home/user/a.py 고쳐줘');
    assert.equal(popupOpen(h), false);
    key(h, 'Enter');
    assert.deepEqual(users(h).map((m) => [m.prompt, 'skill' in m]), [['/home/user/a.py 고쳐줘', false]]);
    assert.deepEqual(h.errors, []);
});

test('스킬 0개 서버 — placeholder 종전 그대로 · `/` 한 글자에 빈 안내만 · Enter는 가로채지 않는다', () => {
    const h = ready([]);
    assert.equal(h.$('#prompt-input').placeholder, OLD_AGENT);
    type(h, '/');
    assert.equal(popupOpen(h), true);
    assert.match(h.$('#skill-popup').textContent, /사용 가능한 스킬이 없습니다/);
    type(h, '/h');
    assert.equal(popupOpen(h), false, '다음 글자에서 닫힌다');
    type(h, '/');
    key(h, 'Enter');
    assert.equal(users(h).length, 1, '빈 카탈로그에서는 Enter가 종전대로 전송한다');
    assert.ok(!('skill' in users(h)[0]));
});

// ── 팝업 ──

test('목록 · 설명 · 배지 · 필터 · 내장 스킬 비노출', () => {
    const h = ready([REVIEW, RELEASE, MINE, BUILTIN]);
    assert.match(h.$('#prompt-input').placeholder, /· \/ 스킬\)$/);
    type(h, '/');
    assert.deepEqual(rows(h), ['release-note', 'review', 'pr'], '기본 먼저 이름순 · 내장 code-review는 없다');
    const first = h.$('#skill-opt-0');
    assert.equal(first.getAttribute('role'), 'option');
    assert.match(first.textContent, /기본/);
    assert.equal(h.$('#prompt-input').getAttribute('aria-expanded'), 'true');
    type(h, '/re');
    assert.deepEqual(rows(h), ['release-note', 'review'], '이름 접두 일치');
    type(h, '/view');
    assert.deepEqual(rows(h), ['review', 'release-note'], '이름 부분 일치가 설명 일치보다 먼저');
    type(h, '/zz');
    assert.equal(popupOpen(h), false, '일치 없음 — 평문');
    type(h, '/home/re');
    assert.equal(popupOpen(h), false, '두 번째 / — 경로');
    type(h, '고쳐 /re');
    assert.equal(popupOpen(h), false, '문장 중간의 /');
    type(h, '/re 인자', 5);
    assert.equal(popupOpen(h), false, '커서가 첫 토큰 밖');
});

test('Enter로 고르면 `/토큰`이 칩이 되고 본문은 남는다 · 보내면 skill이 실리고 칩·본문이 비워진다', () => {
    const h = ready([REVIEW]);
    type(h, '/rev 이 파일', 4);
    assert.equal(popupOpen(h), true);
    const ev = key(h, 'Enter');
    assert.equal(ev.defaultPrevented, true);
    assert.equal(users(h).length, 0, '팝업에서 Enter는 전송이 아니라 선택');
    assert.equal(h.$('#skill-chip').hidden, false);
    assert.equal(h.$('#skill-chip-label').textContent, '/review');
    assert.equal(h.$('#prompt-input').value, '이 파일');
    assert.equal(h.$('#skill-desc').textContent, '변경 파일 점검 · [파일]');
    assert.match(h.$('#prompt-input').placeholder, /인자 \[파일\]/);
    key(h, 'Enter');
    assert.deepEqual(users(h).map((m) => [m.prompt, m.skill]), [['이 파일', 'deepassist:review']]);
    assert.equal(h.$('#skill-chip').hidden, true);
    assert.equal(h.$('#prompt-input').value, '');
    const bubble = h.$$('.message.user').pop();
    const badge = bubble.querySelector(':scope > .skill-badge');
    assert.ok(badge, '배지는 .message-content의 형제');
    assert.equal(badge.textContent, '/review기본');
    assert.equal(bubble.querySelector('.message-content').textContent, '이 파일', '본문에 배지 글자가 섞이지 않는다');
    assert.deepEqual(h.errors, []);
});

test('본문 없이 스킬만 보낼 수 있다 — 칩도 본문도 없으면 보내지 않는다', () => {
    const h = ready([REVIEW]);
    h.$('#send-btn').click();
    assert.equal(users(h).length, 0);
    type(h, '/review');
    key(h, 'Tab');
    h.$('#send-btn').click();
    assert.deepEqual(users(h).map((m) => [m.prompt, m.skill]), [['', 'deepassist:review']]);
});

test('IME 조합 중 Enter는 팝업에서 아무것도 하지 않는다(선택도 전송도 아니다)', () => {
    const h = ready([REVIEW]);
    type(h, '/re');
    const ev = key(h, 'Enter', { isComposing: true });
    assert.equal(ev.defaultPrevented, false);
    assert.equal(h.$('#skill-chip').hidden, true);
    assert.equal(users(h).length, 0);
});

test('Esc는 닫고 같은 토큰에서는 다시 열지 않는다 — 토큰이 바뀌면 다시 연다', () => {
    const h = ready([REVIEW]);
    type(h, '/re');
    key(h, 'Escape');
    assert.equal(popupOpen(h), false);
    type(h, '/re');
    assert.equal(popupOpen(h), false);
    type(h, '/rev');
    assert.equal(popupOpen(h), true);
});

test('↑↓로 고르고 마우스로도 고른다', () => {
    const h = ready([REVIEW, RELEASE]);
    type(h, '/');
    key(h, 'ArrowDown');
    assert.equal(h.$('#prompt-input').getAttribute('aria-activedescendant'), 'skill-opt-1');
    key(h, 'Enter');
    assert.equal(h.$('#skill-chip-label').textContent, '/review');
    h.$('#skill-chip-x').click();
    type(h, '/');
    h.$('#skill-opt-0').dispatchEvent(new h.window.MouseEvent('mousedown', { bubbles: true, cancelable: true }));
    assert.equal(h.$('#skill-chip-label').textContent, '/release-note');
});

test('커서 맨 앞 Backspace는 칩을 `/이름` 텍스트로 되돌리고 팝업을 연다 — 조합 중이면 풀지 않는다', () => {
    const h = ready([REVIEW]);
    type(h, '/review');
    key(h, 'Enter');
    type(h, '본문', 0);
    key(h, 'Backspace', { isComposing: true });
    assert.equal(h.$('#skill-chip').hidden, false);
    key(h, 'Backspace');
    assert.equal(h.$('#skill-chip').hidden, true);
    assert.equal(h.$('#prompt-input').value, '/review 본문');
    assert.equal(popupOpen(h), true);
});

// ── 칩 상태 ──

test('재접속 뒤 사라진 기본 스킬 칩은 쓸 수 없고 사유를 보인다 — 다시 생기면 풀린다', () => {
    const h = ready([REVIEW]);
    type(h, '/review');
    key(h, 'Enter');
    h.send('session_init', { apps: [], config: { user_skills: false }, skills: [] });
    assert.ok(h.$('#skill-chip').classList.contains('unavailable'));
    assert.equal(h.$('#skill-desc').textContent, '서버에서 제거된 스킬입니다');
    h.$('#send-btn').click();
    assert.equal(users(h).length, 0, '쓸 수 없는 칩으로는 보내지 않는다');
    h.send('session_init', { apps: [], config: { user_skills: false }, skills: [REVIEW] });
    assert.ok(!h.$('#skill-chip').classList.contains('unavailable'));
    h.$('#send-btn').click();
    assert.equal(users(h).length, 1);
});

test('내 스킬 칩 — 서버가 받지 않으면 "동기화 중"이 아니라 그 사유', () => {
    const h = ready([MINE], { user_skills: true });
    type(h, '/pr');
    key(h, 'Enter');
    h.send('session_init', { apps: [], config: { user_skills: false }, skills: [] });
    assert.equal(h.$('#skill-chip').title, '이 서버는 내 스킬을 받지 않습니다');
    h.send('session_init', { apps: [], config: { user_skills: true }, skills: [] });
    assert.equal(h.$('#skill-chip').title, '동기화 중…');
    h.send('session_init', { apps: [], config: {} });          // 구 서버로 바뀌었다
    assert.equal(h.$('#skill-chip').title, '서버 버전이 스킬을 지원하지 않습니다');
});

test('턴이 도는 동안 칩은 잠기고 팝업은 닫힌다 · 끝나면 풀린다', () => {
    const h = ready([REVIEW]);
    type(h, '/review');
    key(h, 'Enter');
    key(h, 'Enter');                                            // 보냄 → 실행 중
    type(h, '/review');                                         // 다음 메시지를 미리 고른다(입력창은 잠겨 있다)
    assert.equal(popupOpen(h), false, '잠긴 입력창에는 팝업을 열지 않는다');
    h.send('agent_complete', { response: '' });
    assert.ok(!h.$('#skill-chip').classList.contains('locked'));
});

test('자동 이어가기 — 칩만 있고 본문이 비어도 "작성 중"으로 보고 자동 전송하지 않는다', () => {
    const h = ready([REVIEW]);
    type(h, '/review');
    key(h, 'Enter');
    h.send('continue_offer', { active: true, auto: true, prompt: '이어서', mode: 'agent', reason: '' });
    assert.equal(users(h).length, 0);
    assert.ok(h.posted.some((m) => m.type === 'continue_declined'));
});

test('칩은 textarea 스크롤을 따라 움직인다', () => {
    const h = ready([REVIEW]);
    type(h, '/review');
    key(h, 'Enter');
    const ta = h.$('#prompt-input');
    ta.scrollTop = 40;
    ta.dispatchEvent(new h.window.Event('scroll'));
    assert.equal(h.$('#skill-chip').style.transform, 'translateY(-40px)');
});

// ── 재생 ──

test('재생한 말풍선은 live와 같다 — 배지는 id 접두만으로 만든다(카탈로그가 오기 전이어도)', () => {
    const live = ready([REVIEW]);
    type(live, '/review');
    key(live, 'Enter');
    type(live, '이 파일');
    key(live, 'Enter');
    const re = loadChat();
    re.send('transcript_replay', { history: [
        { kind: 'user', text: '이 파일', mode: 'agent', skill: 'deepassist:review', age: 0 },
        { kind: 'user', text: '디스크에서 온 이상한 값', mode: 'agent', skill: { x: 1 }, age: 0 },
    ], open: null });
    const lb = live.$$('.message.user').pop().outerHTML;
    const rb = re.$$('.message.user')[0].outerHTML;
    assert.equal(rb, lb);
    assert.equal(re.$$('.message.user')[1].querySelector('.skill-badge'), null, '문자열이 아닌 skill은 무시');
    assert.deepEqual(re.errors, []);
});
