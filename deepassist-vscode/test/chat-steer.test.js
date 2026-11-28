/*
 * 실행 중 추가 지시(mid-turn steering) — webview 계약.
 * 설계: docs/design/mid-turn-steering.html §08(클라이언트) · §09(상태 기계)
 *
 * 고정하는 것:
 *   · 광고(`session_init.config.steer`)가 있을 때만 턴 도중 입력창이 열린다 — 없으면(구 서버) 종전대로 잠근다.
 *   · 추가 지시는 새 말풍선이 아니라 에이전트 타임라인의 세그먼트(`.steer-seg`)다 — 뒤따르는 답변이 그 아래에 쌓인다.
 *   · 복사 원본(mdSource)·`.agent-seg` 집합에서 빠진다.
 *   · 상태는 앞으로만 간다 · `agent_complete.steers`가 최종 · 미종결은 dropped.
 *   · `/`로 시작하면 보내지 않는다 · 턴 도중 `/` 팝업이 열리지 않는다 · IME 조합 중 Enter는 보내지 않는다 · 상한 사전 검사.
 *   · 끊김·새 세션은 미종결 칩을 닫는다 · 닫힌 창에 온 것(turn_ending · not_running)은 다음 메시지로 나간다.
 *
 * 실행: npm test  (node --test · jsdom)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadChat } = require('./helpers/chat-dom');

const UP = { connected: true, hasEverConnected: true, reconnectAttempt: 0 };
const LIMITS = { max_chars: 40, max_per_turn: 2 };

/** 광고하는 서버에 붙은 탭. `steer: false`면 광고 없는(구) 서버. */
function openTab({ steer = true, limits = LIMITS, skills } = {}) {
    const h = loadChat();
    const config = steer ? { steer: true, steer_limits: limits } : {};
    const init = { apps: [], config };
    if (skills) init.skills = skills;
    h.send('session_init', init);
    h.send('connection_state', UP);
    return h;
}

function say(h, text) {
    h.$('#prompt-input').value = text;
    h.$('#send-btn').click();
}

const answer = (bid, text) => ({ text, block_id: bid, delta: false, channel: 'answer', is_final: false });
const steers = (h) => h.posted.filter((m) => m.type === 'user_steer');
const userMessages = (h) => h.posted.filter((m) => m.type === 'user_message');
const segs = (h) => h.$$('#chat-messages .agent-timeline > *').map((e) => e.className.split(' ')[0]);
const chipText = (h, id) => h.$(`.steer-seg[data-steer-id="${id}"] .steer-state`).textContent;
const chipState = (h, id) => h.$(`.steer-seg[data-steer-id="${id}"]`).dataset.state;
/** jsdom 창에서 만든 객체는 프로토타입이 달라 deepStrictEqual이 거른다 — 내용만 비교한다. */
const plain = (v) => JSON.parse(JSON.stringify(v));
const resendBtn = (h, id) => h.$(`.steer-seg[data-steer-id="${id}"] .steer-resend`);

/** 턴을 열고 추가 지시 하나를 보낸 뒤 그 id를 돌려준다. */
function startAndSteer(h, prompt = '리뷰해 줘', steer = '보안만 봐 줘') {
    say(h, prompt);
    h.send('agent_text', answer(1, '시작합니다'));
    say(h, steer);
    const sent = steers(h);
    assert.strictEqual(sent.length, 1, '추가 지시 1건이 확장으로 가야 한다');
    return sent[0].id;
}

// ── 입력 개방 ──

test('광고가 없으면(구 서버) 턴 도중 입력창이 종전대로 잠긴다', () => {
    const h = openTab({ steer: false });
    say(h, '리뷰해 줘');
    assert.strictEqual(h.$('#prompt-input').disabled, true);
    assert.ok(h.$('#send-btn').classList.contains('hidden'));
    assert.strictEqual(h.$('#send-btn').textContent, '전송');
    assert.deepStrictEqual(h.errors, []);
});

test('광고가 있으면 턴 도중 입력창이 열리고 전송 버튼이 "추가 지시"가 된다 — 중지 버튼·칩 잠금은 그대로', () => {
    const h = openTab();
    say(h, '리뷰해 줘');
    assert.strictEqual(h.$('#prompt-input').disabled, false);
    assert.ok(!h.$('#send-btn').classList.contains('hidden'));
    assert.strictEqual(h.$('#send-btn').textContent, '추가 지시');
    assert.ok(h.$('#stop-btn').classList.contains('active'));
    assert.ok(h.$('#skill-chip').classList.contains('locked'));
    assert.match(h.$('#prompt-input').placeholder, /추가 지시/);

    h.send('agent_complete', { response: '끝' });
    assert.strictEqual(h.$('#send-btn').textContent, '전송');
    assert.doesNotMatch(h.$('#prompt-input').placeholder, /추가 지시/);
    assert.strictEqual(h.$('#prompt-input').disabled, false);
    assert.deepStrictEqual(h.errors, []);
});

// ── 전송·배치 ──

test('실행 중 Enter는 user_steer로 나가고, 세그먼트가 타임라인 끝에 서며 뒤의 답변은 그 아래에 쌓인다', () => {
    const h = openTab();
    const id = startAndSteer(h);
    const sent = steers(h)[0];
    assert.strictEqual(sent.prompt, '보안만 봐 줘');
    assert.match(sent.id, /^[0-9A-Za-z-]{8,64}$/, '서버 _ID_RE와 같은 형식이어야 한다');
    assert.strictEqual(h.$('#prompt-input').value, '', '보냈으면 입력창을 비운다');
    assert.strictEqual(h.$$('.message.user').length, 1, '새 말풍선을 세우지 않는다');
    assert.strictEqual(userMessages(h).length, 1, '새 턴을 보내지 않는다');

    h.send('agent_text', answer(2, '보안 항목만 정리합니다'));
    assert.deepStrictEqual(segs(h), ['agent-seg', 'steer-seg', 'agent-seg'], '추가 지시 뒤의 답변이 그 아래에 와야 한다');
    assert.strictEqual(chipText(h, id), '보내는 중');
    assert.deepStrictEqual(h.errors, []);
});

test('추가 지시 본문은 복사 원본과 .agent-seg 집합에 들어가지 않는다', () => {
    const h = openTab();
    startAndSteer(h);
    h.send('agent_text', answer(2, '정리합니다'));
    h.send('agent_complete', { response: '정리합니다' });
    const bubble = h.$('.message.agent');
    assert.ok(!bubble.dataset.mdSource.includes('보안만 봐 줘'), '복사 원본에 추가 지시가 섞였다');
    assert.deepStrictEqual(h.$$('.agent-seg').map((e) => e.textContent), ['시작합니다', '정리합니다']);
    assert.ok(!h.$('.steer-seg .steer-text').classList.contains('md-body'), '추가 지시는 텍스트다');
});

test('빈 글은 보내지 않는다', () => {
    const h = openTab();
    say(h, '리뷰해 줘');
    say(h, '   ');
    assert.strictEqual(steers(h).length, 0);
});

// ── 상태 기계 ──

test('상태는 앞으로만 간다 — 역행 프레임은 버리고, agent_complete.steers가 최종이다', () => {
    const h = openTab();
    const id = startAndSteer(h);
    h.send('steer_status', { id, state: 'accepted' });
    assert.strictEqual(chipText(h, id), '대기');
    h.send('steer_status', { id, state: 'queued' });
    assert.strictEqual(chipText(h, id), '대기');
    h.send('steer_status', { id, state: 'started' });
    assert.strictEqual(chipText(h, id), '전달됨');
    h.send('steer_status', { id, state: 'queued' });
    assert.strictEqual(chipState(h, id), 'started', '역행 프레임이 상태를 되돌렸다');
    h.send('agent_complete', { response: '끝', steers: [{ id, state: 'completed' }] });
    assert.strictEqual(chipState(h, id), 'completed');
    assert.strictEqual(chipText(h, id), '전달됨');
    assert.strictEqual(resendBtn(h, id), null, '전달된 지시에 다시 보내기를 붙이지 않는다');
    h.send('steer_status', { id, state: 'dropped', reason: 'stopped' });
    assert.strictEqual(chipState(h, id), 'completed', '종결된 칩을 늦은 프레임이 바꿨다');
    assert.deepStrictEqual(h.errors, []);
});

test('steers에 없는 미종결 칩은 턴 종료에서 dropped가 되고 다시 보내기가 붙는다 — 중지면 사유가 중지됨', () => {
    const h = openTab();
    const id = startAndSteer(h);
    h.send('steer_status', { id, state: 'queued' });
    h.send('agent_complete', { response: '', stopped: true });
    assert.strictEqual(chipState(h, id), 'dropped');
    assert.strictEqual(chipText(h, id), '반영되지 않음 — 중지됨');
    assert.ok(resendBtn(h, id), '다시 보내기 버튼이 없다');
    h.send('steer_status', { id, state: 'dropped', reason: 'stopped' });
    assert.strictEqual(chipText(h, id), '반영되지 않음 — 중지됨', '늦게 온 같은 종결은 무해하다');

    resendBtn(h, id).click();
    const um = userMessages(h);
    assert.strictEqual(um.length, 2);
    assert.strictEqual(um[1].prompt, '보안만 봐 줘');
    assert.deepStrictEqual(plain(um[1].settles), { ids: [id], how: 'manual' });
    assert.strictEqual(h.$$('.message.user').length, 2);
    h.send('steer_settled', { ids: [id], sent: true, how: 'manual' });
    assert.strictEqual(chipText(h, id), '다시 보냄 ✓');
    assert.strictEqual(resendBtn(h, id), null);
});

test('아직 답을 못 받은 칩(sending)은 턴 종료에 두고, not_running이 오면 "다음 메시지로 보냄" — 보내는 것은 확장의 steer_resend', () => {
    const h = openTab();
    h.$('.mode-btn[data-mode="chat"]').click();
    const id = startAndSteer(h);
    h.send('agent_complete', { response: '끝' });
    assert.strictEqual(chipState(h, id), 'sending', '서버의 답을 기다리는 칩을 닫았다');
    h.send('steer_status', { id, state: 'rejected', reason: 'not_running' });
    assert.strictEqual(userMessages(h).length, 1, 'webview가 스스로 보내면 그 결과가 이 탭에만 남는다');
    assert.strictEqual(chipText(h, id), '다음 메시지로 보냄');
    h.send('steer_resend', { ids: [id], prompt: '보안만 봐 줘', mode: 'chat' });
    const um = userMessages(h);
    assert.strictEqual(um.length, 2, '다음 메시지로 나가야 한다');
    assert.strictEqual(um[1].prompt, '보안만 봐 줘');
    assert.strictEqual(um[1].mode, 'chat', '그 턴의 모드로 보낸다');
    assert.deepStrictEqual(plain(um[1].settles), { ids: [id], how: 'deferred' });
    assert.strictEqual(h.$('#prompt-input').disabled, false, '새 턴도 추가 지시를 받는다');
    assert.strictEqual(h.$('#send-btn').textContent, '추가 지시');
    assert.deepStrictEqual(h.errors, []);
});

test('닫힌 창에 온 것(turn_ending)은 확장의 steer_resend로 다음 메시지가 된다', () => {
    const h = openTab();
    const id = startAndSteer(h);
    h.send('steer_status', { id, state: 'rejected', reason: 'turn_ending' });
    assert.strictEqual(chipText(h, id), '다음 메시지로 보냄');
    assert.strictEqual(resendBtn(h, id), null, '보류분에는 수동 버튼이 없다 — 확장이 보낸다');
    h.send('agent_complete', { response: '끝' });
    assert.strictEqual(chipState(h, id), 'rejected', '보류분을 dropped로 덮었다');
    assert.strictEqual(userMessages(h).length, 1, 'agent_complete만으로는 보내지 않는다');

    h.send('steer_resend', { ids: [id], prompt: '보안만 봐 줘', mode: 'agent' });
    const um = userMessages(h);
    assert.strictEqual(um.length, 2);
    assert.strictEqual(um[1].prompt, '보안만 봐 줘');
    assert.strictEqual(h.$$('.message.user').length, 2, '새 턴의 말풍선이 서야 한다');
    assert.ok(h.$('#stop-btn').classList.contains('active'), '새 턴이 시작돼야 한다');
    h.send('steer_settled', { ids: [id], sent: true, how: 'deferred' });
    assert.strictEqual(chipText(h, id), '다음 메시지로 보냄 ✓');
});

test('중지한 턴의 보류분 — 확장이 기록한 "보내지 않음 — 중지됨"과 다시 보내기', () => {
    const h = openTab();
    const id = startAndSteer(h);
    h.send('steer_status', { id, state: 'rejected', reason: 'turn_ending' });
    h.send('agent_complete', { response: '', stopped: true });
    h.send('steer_settled', { ids: [id], sent: false, how: 'stopped' });
    assert.strictEqual(chipText(h, id), '보내지 않음 — 중지됨');
    assert.ok(resendBtn(h, id));
});

test('steer_resend인데 보낼 수 없으면(끊김) 보내지 못함 + 다시 보내기로 남긴다', () => {
    const h = openTab();
    const id = startAndSteer(h);
    h.send('steer_status', { id, state: 'rejected', reason: 'turn_ending' });
    h.send('agent_complete', { response: '끝' });
    h.send('connection_state', { connected: false, hasEverConnected: true, reconnectAttempt: 1 });
    h.send('steer_resend', { ids: [id], prompt: '보안만 봐 줘', mode: 'agent' });
    assert.strictEqual(userMessages(h).length, 1);
    assert.deepStrictEqual(plain(h.posted.filter((m) => m.type === 'steer_resend_failed')), [{ type: 'steer_resend_failed', ids: [id], how: 'deferred' }],
        '보내지 못한 사실을 확장에 알려야 다시 연 탭도 같다');
    h.send('steer_settled', { ids: [id], sent: false, how: 'deferred' });
    assert.strictEqual(chipText(h, id), '보내지 못함');
    assert.ok(resendBtn(h, id));
});

test('거절 사유가 보류가 아니면 "보내지 못함 + 사유"와 다시 보내기 — 턴이 돌고 있으면 새 추가 지시로', () => {
    const h = openTab();
    const id = startAndSteer(h);
    h.send('steer_status', { id, state: 'rejected', reason: 'too_many' });
    assert.strictEqual(chipText(h, id), '보내지 못함 — 이 턴의 상한을 넘었습니다');
    assert.ok(resendBtn(h, id));
    resendBtn(h, id).click();
    assert.strictEqual(steers(h).length, 2, '턴이 도는 중이면 새 id의 추가 지시로 다시 보낸다');
    assert.notStrictEqual(steers(h)[1].id, id);
    assert.deepStrictEqual(plain(steers(h)[1].settles), { ids: [id], how: 'manual' });
    assert.strictEqual(h.$$('.steer-seg').length, 2);
});

// ── 입력 규칙 ──

test('턴 도중 `/`로 팝업이 열리지 않고, `/`로 시작하는 추가 지시는 보내지 않고 안내한다 — 글은 남는다', () => {
    const h = openTab({ skills: [{ id: 'deepassist:review', name: 'review', description: '리뷰' }] });
    say(h, '리뷰해 줘');
    const ta = h.$('#prompt-input');
    ta.value = '/rev';
    ta.setSelectionRange(4, 4);
    ta.dispatchEvent(new h.window.Event('input', { bubbles: true }));
    assert.strictEqual(h.$('#skill-popup').hidden, true, '턴 도중 스킬 팝업이 열렸다');

    ta.value = '/src/a.ts도 봐 줘';
    h.$('#send-btn').click();
    assert.strictEqual(steers(h).length, 0);
    assert.strictEqual(ta.value, '/src/a.ts도 봐 줘', '글을 지우면 안 된다');
    assert.strictEqual(h.$('#steer-hint').hidden, false);
    assert.match(h.$('#steer-hint').textContent, /앞에 한 단어/);
    ta.dispatchEvent(new h.window.Event('input', { bubbles: true }));
    assert.strictEqual(h.$('#steer-hint').hidden, true, '다음 입력에서 안내가 사라져야 한다');
});

test('IME 조합 중의 Enter는 추가 지시를 보내지 않는다', () => {
    const h = openTab();
    say(h, '리뷰해 줘');
    const ta = h.$('#prompt-input');
    ta.value = '보안만';
    ta.dispatchEvent(new h.window.KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true, isComposing: true }));
    assert.strictEqual(steers(h).length, 0, '조합 중 Enter가 전송됐다 — 추가 지시는 철회할 수 없다');
    assert.strictEqual(ta.value, '보안만');
    ta.dispatchEvent(new h.window.KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    assert.strictEqual(steers(h).length, 1, '조합이 아닌 Enter는 종전대로 보낸다');
});

test('상한(길이·건수)은 보내기 전에 거른다 — 글은 남고 안내가 뜬다', () => {
    const h = openTab({ limits: { max_chars: 5, max_per_turn: 1 } });
    say(h, '리뷰해 줘');
    say(h, '여섯글자문장');
    assert.strictEqual(steers(h).length, 0);
    assert.match(h.$('#steer-hint').textContent, /최대 5자/);
    assert.strictEqual(h.$('#prompt-input').value, '여섯글자문장');

    say(h, '짧게');
    assert.strictEqual(steers(h).length, 1);
    say(h, '하나더');
    assert.strictEqual(steers(h).length, 1, '턴당 상한을 넘겨 보냈다');
    assert.match(h.$('#steer-hint').textContent, /최대 1건/);
});

test('끊긴 동안·복원 중에는 추가 지시를 보내지 않고 글을 보존한다', () => {
    const h = openTab();
    say(h, '리뷰해 줘');
    h.send('connection_state', { ...UP, restoring: true });
    say(h, '보안만');
    assert.strictEqual(steers(h).length, 0);
    assert.strictEqual(h.$('#prompt-input').value, '보안만');
});

// ── 마감 ──

test('끊기면 미종결 칩(sending 포함)이 dropped — 연결 끊김으로 닫히고 다시 보내기가 붙는다', () => {
    const h = openTab();
    const id = startAndSteer(h);
    h.send('connection_state', { connected: false, hasEverConnected: true, reconnectAttempt: 1 });
    assert.strictEqual(chipState(h, id), 'dropped');
    assert.strictEqual(chipText(h, id), '반영되지 않음 — 연결 끊김');
    assert.ok(resendBtn(h, id));
    assert.strictEqual(h.$('#prompt-input').disabled, false);
});

test('턴 도중 새 session_init이 오면(끊김 통지 없이 재접속) 미종결 칩을 닫는다', () => {
    const h = openTab();
    const id = startAndSteer(h);
    h.send('steer_status', { id, state: 'queued' });
    h.send('session_init', { apps: [], config: { steer: true, steer_limits: LIMITS } });
    assert.strictEqual(chipState(h, id), 'dropped');
    assert.strictEqual(h.$('#send-btn').textContent, '전송');
});

test('광고가 사라지면(재접속한 서버가 구버전) 다음 턴은 종전대로 잠긴다', () => {
    const h = openTab();
    say(h, '리뷰해 줘');
    h.send('agent_complete', { response: '끝' });
    h.send('session_init', { apps: [], config: {} });
    say(h, '다시');
    assert.strictEqual(h.$('#prompt-input').disabled, true);
    assert.ok(h.$('#send-btn').classList.contains('hidden'));
});

test('모르는 id의 steer_status는 무시한다 — 닫힌 턴에 늦게 온 프레임의 재생', () => {
    const h = openTab();
    h.send('steer_status', { id: 'nobody', state: 'dropped', reason: 'stopped' });
    assert.deepStrictEqual(h.errors, []);
    assert.strictEqual(h.$$('.steer-seg').length, 0);
});

/** 2026-10-12 Dark Modern 실측 — button-secondaryBackground가 칩 배경과 거의 같아 버튼이 글자처럼 보였다. .action-btn처럼 투명 배경 + panel-border 테두리로 테마 색에 기대지 않는다. */
test('"다시 보내기" 버튼은 테두리로 구분된다 — 배경색만으로는 다크 테마에서 칩 배경에 묻힌다', () => {
    const h = openTab();
    const id = startAndSteer(h);
    h.send('agent_complete', { response: '', stopped: true, steers: [{ id, state: 'dropped', reason: 'stopped' }] });
    const btn = resendBtn(h, id);
    assert.ok(btn);
    const cs = h.window.getComputedStyle(btn);
    assert.strictEqual(cs.borderTopStyle, 'solid', '테두리가 없으면 배경색에만 기대게 된다');
    assert.notStrictEqual(cs.borderTopWidth, '0px');
});

// ── IME 조합 중 Enter — Windows · macOS의 이벤트 순서(2026-11-28, 실제 VSCode webview 재현 V15) ──
// 입력창에는 조합 중인 글자가 이미 들어 있다("한글" — "글"이 조합 중). Windows 한국어 IME는 Enter를 조합 중 keydown(229)으로만 보내고
// 조합을 확정한다(compositionend). macOS는 그 뒤 일반 Enter를 한 번 더 보낸다. 확정은 조합 중이던 글자를 지금 자리에 넣는다 —
// 입력창이 그사이 비워졌으면 그 글자가 빈 입력창에 다시 들어간다(실제 Chromium의 동작을 흉내 낸다).

const tick = () => new Promise((r) => setTimeout(r, 0));
function composeThenEnter(h, { macSecondEnter = false, secondBeforeTimer = false } = {}) {
    const ta = h.$('#prompt-input');
    ta.value = '한글';
    const KE = h.window.KeyboardEvent;
    const down229 = new KE('keydown', { key: 'Enter', bubbles: true, cancelable: true, isComposing: true });
    Object.defineProperty(down229, 'keyCode', { value: 229 });
    ta.dispatchEvent(down229);
    if (!ta.value.endsWith('글')) ta.value += '글';
    ta.dispatchEvent(new h.window.CompositionEvent('compositionend', { data: '글', bubbles: true }));
    const second = () => ta.dispatchEvent(new KE('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    if (macSecondEnter && secondBeforeTimer) second();
    return tick().then(() => { if (macSecondEnter && !secondBeforeTimer) second(); return tick(); });
}

test('IME — Windows 순서(조합 중 Enter → 확정): 한 번의 Enter로 "한글"이 한 번 가고 입력창이 빈다(유휴)', async () => {
    const h = openTab();
    await composeThenEnter(h);
    assert.deepStrictEqual(userMessages(h).map((m) => m.prompt), ['한글']);
    assert.strictEqual(h.$('#prompt-input').value, '', '확정이 마지막 글자를 빈 입력창에 다시 넣으면 안 된다');
});

test('IME — macOS 순서(조합 중 Enter → 확정 → 일반 Enter): 어느 쪽이 먼저든 한 번만 간다(유휴)', async () => {
    for (const secondBeforeTimer of [false, true]) {
        const h = openTab();
        await composeThenEnter(h, { macSecondEnter: true, secondBeforeTimer });
        assert.deepStrictEqual(userMessages(h).map((m) => m.prompt), ['한글'], `secondBeforeTimer=${secondBeforeTimer}`);
        assert.strictEqual(steers(h).length, 0, '남은 글자가 추가 지시로 가면 안 된다');
        assert.strictEqual(h.$('#prompt-input').value, '');
    }
});

test('IME — 실행 중(추가 지시): Windows · macOS 순서 모두 한 번의 Enter로 "한글"이 한 번 간다', async () => {
    for (const mac of [false, true]) {
        const h = openTab();
        say(h, '리뷰해 줘');
        await composeThenEnter(h, { macSecondEnter: mac });
        assert.deepStrictEqual(steers(h).map((m) => m.prompt), ['한글'], `mac=${mac}`);
        assert.strictEqual(h.$('#prompt-input').value, '');
    }
});

test('IME — 조합 중 Enter 뒤 다른 키가 먼저 오면(조합이 Enter로 끝나지 않았다) 예약을 버린다', async () => {
    const h = openTab();
    const ta = h.$('#prompt-input');
    ta.value = '한글';
    const down = new h.window.KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true, isComposing: true });
    Object.defineProperty(down, 'keyCode', { value: 229 });
    ta.dispatchEvent(down);
    ta.dispatchEvent(new h.window.KeyboardEvent('keydown', { key: 'a', bubbles: true, cancelable: true }));
    ta.dispatchEvent(new h.window.CompositionEvent('compositionend', { data: '글', bubbles: true }));
    await tick();
    assert.strictEqual(userMessages(h).length, 0, '다음 조합이 끝났다고 보내면 안 된다');
    assert.strictEqual(ta.value, '한글');
});
