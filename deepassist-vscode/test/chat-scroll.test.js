/*
 * 읽던 위치 — 답변이 흐르는 동안 위로 올려 읽는 사용자를 맨 아래로 끌어내리지 않는다(2026-11-29 실측: 델타마다 끌려 내려갔다).
 *
 * jsdom에는 레이아웃이 없어 목록의 높이를 흉내 낸다. 판정은 "사용자가 위로 올렸는가"이지 "지금 맨 아래인가"가 아니다 — 새 내용이 붙은 뒤의
 * 맨 아래 여부로 가르면 따라가던 화면이 멈춘다.
 *
 * 실행: npm test
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadChat } = require('./helpers/chat-dom');

const opened = [];
test.afterEach(() => { while (opened.length) opened.pop().window.close(); });

/** 높이 400인 목록. `grow(n)`은 내용을 n만큼 늘린다(브라우저처럼 scrollTop은 그대로). */
function open() {
    const h = loadChat();
    opened.push(h);
    const box = h.$('#chat-messages');
    const st = { height: 1000, top: 0 };
    Object.defineProperty(box, 'clientHeight', { get: () => 400 });
    Object.defineProperty(box, 'scrollHeight', { get: () => st.height });
    Object.defineProperty(box, 'scrollTop', { get: () => st.top, set: (v) => { st.top = Math.max(0, Math.min(v, st.height - 400)); } });
    h.send('connection_state', { connected: true, hasEverConnected: true, reconnectAttempt: 0 });
    return Object.assign(h, {
        st,
        fire: () => box.dispatchEvent(new h.window.Event('scroll')),
        userScroll: (top) => { box.scrollTop = top; box.dispatchEvent(new h.window.Event('scroll')); },
        text: (t, id = 1) => { st.height += 100; h.send('agent_text', { block_id: id, text: t, delta: true }); },
        atBottom: () => st.height - st.top - 400 <= 1,
        jump: () => h.$('#jump-latest'),
    });
}
const say = (h, p) => { h.$('#prompt-input').value = p; h.$('#send-btn').click(); };

test('따라가는 중에는 새 내용을 따라 맨 아래에 붙는다 — 늦게 온 스크롤 이벤트에도', () => {
    const h = open(); say(h, '일');
    for (let i = 0; i < 5; i++) { h.text('a'); h.st.height += 50; h.fire(); h.text('b'); }
    assert.ok(h.atBottom());
    assert.strictEqual(h.jump().hidden, true);
});

test('위로 올려 읽는 동안에는 위치를 지키고, 새 내용이 왔음을 알린다', () => {
    const h = open(); say(h, '일');
    h.text('a'); h.fire();
    h.userScroll(120);
    assert.strictEqual(h.jump().hidden, true, '올리기만 해서는 알리지 않는다');
    h.text('b'); h.text('c');
    h.send('tool_call_start', { call_id: 'c1', tool_name: 'Read', arguments: {} });
    assert.strictEqual(h.st.top, 120);
    assert.strictEqual(h.jump().hidden, false);
});

test('맨 아래로 돌아오면 다시 따라간다', () => {
    const h = open(); say(h, '일');
    h.text('a'); h.fire(); h.userScroll(120); h.text('b');
    h.userScroll(h.st.height - 400);
    assert.strictEqual(h.jump().hidden, true);
    h.text('c');
    assert.ok(h.atBottom());
});

test('"↓ 새 내용"을 누르면 맨 아래로 가서 다시 따라간다', () => {
    const h = open(); say(h, '일');
    h.text('a'); h.fire(); h.userScroll(120); h.text('b');
    h.jump().click();
    assert.ok(h.atBottom());
    assert.strictEqual(h.jump().hidden, true);
    h.text('c');
    assert.ok(h.atBottom());
});

test('내가 새로 보내면 위로 올려 둔 상태여도 맨 아래로 간다', () => {
    const h = open(); say(h, '일');
    h.text('a'); h.fire();
    h.send('agent_complete', { response: 'a', modified_files: [], diffs: {} });
    h.userScroll(50);
    say(h, '다음');
    assert.ok(h.atBottom());
});

test('내용이 줄어 위치가 함께 내려간 것(추론 접힘)은 사용자가 올린 것이 아니다', () => {
    const h = open(); say(h, '일');
    h.text('a'); h.fire();
    h.st.height -= 300; h.st.top = h.st.height - 400; h.fire();
    h.text('b');
    assert.ok(h.atBottom());
});

test('다시 연 탭 · 새 대화는 맨 아래에서 시작한다', () => {
    const h = open(); say(h, '일');
    h.text('a'); h.fire(); h.userScroll(50); h.text('b');
    h.send('transcript_replay', { history: [], open: null, truncated: false });
    assert.ok(h.atBottom());
    assert.strictEqual(h.jump().hidden, true);
});

test('응답을 기다리는 요청이 왔으면 버튼이 그렇게 말한다 — 제한 시간이 있는 카드를 놓치지 않게', () => {
    const h = open(); say(h, '일');
    h.text('a'); h.fire(); h.userScroll(120);
    h.st.height += 200;
    h.send('approval_request', { request_id: 'r1', id: 'r1', title: '승인', summary: '', plan: [], tool_name: 'x__bash', access: 'exec', timeout_seconds: 1 });
    assert.strictEqual(h.st.top, 120);
    assert.strictEqual(h.jump().hidden, false);
    assert.match(h.jump().textContent, /응답을 기다립니다/);
    h.send('approval_resolved', { request_id: 'r1', decision: 'approve' });
    assert.match(h.jump().textContent, /새 내용/, '답한 뒤에는 되돌린다');
});

test('실행 중 추가 지시를 보내면 맨 아래로 간다', () => {
    const h = open();
    h.send('session_init', { apps: [], config: { steer: true } });
    h.send('connection_state', { connected: true, hasEverConnected: true, reconnectAttempt: 0 });
    say(h, '일');
    h.text('a'); h.fire(); h.userScroll(50);
    h.st.height += 60;
    say(h, '추가 지시');
    assert.ok(h.atBottom());
});
