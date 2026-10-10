/*
 * 재접속 뒤 복원·이어가기의 webview 쪽 — 세션 기록 설계 D14 · D15 · D17 ④.
 * (docs/design/client-owned-transcript.html)
 *
 * - 복원 중(`connection_state.restoring`)에는 보내지 않고 입력을 보존한다 — 복원보다 먼저 나간
 *   메시지는 서버가 새 대화로 시작해 복원을 거절한다(late).
 * - 이어가기 제안은 안전장치에 걸렸을 때만 뜨고, 누르면 고정 문구를 **일반 메시지로** 보낸다.
 * - auto 제안은 webview가 판단한다 — 입력창이 비었으면 곧바로 보내고(`send()`와 같은 화면), 아니면
 *   이유를 단 제안으로 내린다. 입력창은 이 스레드의 상태라 여기서 봐야 타이핑과 경합하지 않는다.
 *
 * 실행: npm test  (node --test · jsdom)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadChat } = require('./helpers/chat-dom');

const PROMPT = '연결이 끊겨 중단된 작업을 이어서 진행해 줘.';
const userMessages = (h) => h.posted.filter((m) => m.type === 'user_message');

test('복원 중에는 보내지 않고 입력을 보존한다 — session_init이 뒤따라도 풀리지 않는다', () => {
    const h = loadChat();
    // 확장 순서: 복원을 시작하며 restoring을 세운 뒤에 session_init을 보낸다.
    h.send('connection_state', { connected: true, restoring: true });
    h.send('session_init', { apps: [] });
    assert.match(h.$('#status-text').textContent, /복원 중/);
    h.$('#prompt-input').value = '다음 일';
    h.$('#send-btn').click();
    assert.deepEqual(userMessages(h), [], '복원보다 먼저 나가면 서버가 복원을 거절한다');
    assert.equal(h.$('#prompt-input').value, '다음 일');
    assert.equal(h.$$('.message.user').length, 0);
    assert.match(h.$('#connection-status').getAttribute('data-hint'), /복원/);

    h.send('connection_state', { connected: true, restoring: false });
    h.$('#send-btn').click();
    assert.equal(userMessages(h).length, 1);
    assert.deepEqual(h.errors, []);
});

test('이어가기 제안 — 이유와 함께 뜨고, 누르면 고정 문구를 그 모드의 일반 메시지로 보낸다', () => {
    const h = loadChat();
    h.send('session_init', { apps: [] });
    h.send('connection_state', { connected: true });
    h.send('continue_offer', { active: true, auto: false, prompt: PROMPT, mode: 'chat', reason: '끊긴 지 10분이 지났습니다' });
    assert.equal(h.$('#continue-offer').hidden, false);
    assert.match(h.$('#continue-offer-reason').textContent, /10분/);
    h.$('#continue-offer-btn').click();
    const [m] = userMessages(h);
    assert.deepEqual({ prompt: m.prompt, mode: m.mode }, { prompt: PROMPT, mode: 'chat' });
    assert.equal(m.auto, undefined, '사용자가 고른 것이다 — 자동 이어가기 횟수를 되돌린다');
    assert.equal(h.$('#continue-offer').hidden, true);
    assert.equal(h.$('#prompt-input').disabled, true, '실행 중이 된다');
});

test('제안은 내리라는 통지와 새로고침에 내려간다 · 끊긴 동안 누르면 보내지 않는다', () => {
    const h = loadChat();
    h.send('session_init', { apps: [] });
    h.send('connection_state', { connected: true });
    h.send('continue_offer', { active: true, auto: false, prompt: PROMPT, mode: 'agent', reason: '' });
    assert.equal(h.$('#continue-offer-reason').textContent, '');
    h.send('continue_offer', { active: false });
    assert.equal(h.$('#continue-offer').hidden, true);
    h.send('continue_offer', { active: true, auto: false, prompt: PROMPT, mode: 'agent', reason: '' });
    h.send('connection_state', { connected: false, hasEverConnected: true, reconnectAttempt: 1 });
    h.$('#continue-offer-btn').click();
    assert.deepEqual(userMessages(h), []);
    h.$('#reset-chat-btn').click();
    assert.equal(h.$('#continue-offer').hidden, true);
});

test('auto 제안 — 입력창이 비었으면 webview가 곧바로 보내고 send()와 같은 화면에 표시를 붙인다', () => {
    const h = loadChat();
    h.send('session_init', { apps: [] });
    h.send('connection_state', { connected: true });
    h.send('continue_offer', { active: true, auto: true, prompt: PROMPT, mode: 'chat', reason: '' });
    const [m] = userMessages(h);
    assert.deepEqual({ prompt: m.prompt, mode: m.mode, auto: m.auto }, { prompt: PROMPT, mode: 'chat', auto: true });
    assert.ok(h.posted.some((x) => x.type === 'mode_changed' && x.mode === 'chat'),
        '선택된 모드도 중단된 턴의 모드로 맞춘다 — 화면과 실행이 갈리지 않게');
    assert.ok(h.$('.mode-btn[data-mode="chat"]').classList.contains('active'));
    assert.match(h.$$('.message.user').at(-1).textContent, /자동 이어가기/);
    assert.equal(h.$('#prompt-input').disabled, true);
    assert.ok(h.$('#stop-btn').classList.contains('active'), '사용자는 중지 버튼으로 언제든 멈출 수 있다');
    assert.equal(h.$('#continue-offer').hidden, true);
    h.send('agent_complete', {});
    assert.equal(h.$('#prompt-input').disabled, false);
});

test('auto 제안 — 입력창에 글이 있으면 보내지 않고, 그 이유로 제안을 띄우고 확장에 알린다', () => {
    const h = loadChat();
    h.send('session_init', { apps: [] });
    h.send('connection_state', { connected: true });
    h.$('#prompt-input').value = '쓰던 글';
    h.send('continue_offer', { active: true, auto: true, prompt: PROMPT, mode: 'agent', reason: '' });
    assert.deepEqual(userMessages(h), []);
    assert.equal(h.$('#prompt-input').value, '쓰던 글');
    assert.equal(h.$('#continue-offer').hidden, false);
    assert.match(h.$('#continue-offer-reason').textContent, /입력창/);
    const d = h.posted.find((x) => x.type === 'continue_declined');
    assert.ok(d && /입력창/.test(d.reason));
});

test('다시 연 탭은 자동 이어가기 말풍선을 표시와 함께 재생한다', () => {
    const h = loadChat();
    h.send('transcript_replay', {
        history: [
            { kind: 'user', turn: 1, age: 2000, text: '빌드해 줘', mode: 'agent' },
            { kind: 'user', turn: 2, age: 1000, text: PROMPT, mode: 'agent', auto: true },
        ],
        open: null, truncated: false,
    });
    const bubbles = h.$$('.message.user');
    assert.equal(bubbles.length, 2);
    assert.doesNotMatch(bubbles[0].textContent, /자동 이어가기/);
    assert.match(bubbles[1].textContent, /자동 이어가기/);
});

test('소켓이 열렸어도 세션이 맺어지기 전에는 보내지 않는다 — session_init이 오면 보낸다', () => {
    const h = loadChat();
    h.send('connection_state', { connected: true, session_ready: false });
    assert.match(h.$('#status-text').textContent, /연결 중/);
    h.$('#prompt-input').value = '바로 보낸 글';
    h.$('#send-btn').click();
    assert.deepEqual(userMessages(h), [], '복원 결과보다 먼저 나가면 서버가 복원을 거절하고 대화가 복원 불가가 된다');
    assert.equal(h.$('#prompt-input').value, '바로 보낸 글');
    h.send('session_init', { apps: [] });
    h.$('#send-btn').click();
    assert.equal(userMessages(h).length, 1);
});

test('헤더의 대화 목록 버튼은 확장에 목록을 열어 달라고 한다', () => {
    const h = loadChat();
    h.$('#conversations-btn').click();
    assert.ok(h.posted.some((m) => m.type === 'show_conversations'));
});
