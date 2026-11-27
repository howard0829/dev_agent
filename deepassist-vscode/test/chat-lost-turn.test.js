/*
 * "서버는 끝났는데 화면은 실행 중" — 막다른 길을 푸는 두 장치. 실물 ChatController ↔ 실물 webview(jsdom)를 양방향으로 잇는다.
 * 경위: memory/trouble_shootings/vscode-client.md (2026-11-27 — 메시지를 보내면 "생각하는 중"에서 멈춤)
 *
 * 증상의 모양: 서버는 `not_running`으로 거절하는데(실행 중인 턴이 없다) webview는 `turnRunning=true`다. 이 상태에서는
 * 입력이 계속 추가 지시로 나가 거절되고, 중지는 서버가 유휴라 무동작이며, 거절된 지시를 다음 메시지로 보내라는 `steer_resend`도
 * `turnRunning` 때문에 실패한다. 풀어 주는 프레임(`agent_complete`·`session_init`·끊김)이 없다.
 *
 *   ① webview: `handleAgentComplete`가 중간에서 던져도 `restoreIdleState()`는 부른다(예전에는 맨 끝이라 건너뛰었다).
 *   ② 확장: 서버가 `not_running`으로 거절했고 그 지시가 **이 창이 열어 둔 턴** 안의 것이면 완료 통지를 잃은 것이다 — 오류 카드
 *      (`turn_lost`)를 세우고 완료를 합성해 닫는다. 이미 닫힌 턴의 늦은 거절은 건드리지 않는다.
 *
 * 실행: npm test  (node --test · jsdom)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');
const { loadChat } = require('./helpers/chat-dom');
const { mod, vscode } = loadTs('providers/chat-controller.ts');
vscode.workspace.workspaceFolders = [{ uri: { fsPath: '/test-workspace' } }];

const UP = { connected: true, hasEverConnected: true, reconnectAttempt: 0 };
const INIT = { type: 'session_init', payload: { apps: [], config: { steer: true, steer_limits: { max_chars: 8000, max_per_turn: 10 } } } };

const opened = [];
test.afterEach(() => { while (opened.length) opened.pop().window.close(); });

function rig() {
    const ws = {
        prompts: [], sent: [], ok: true,
        sendPrompt(...a) { ws.prompts.push(a); return ws.ok; },
        send(type, id, payload) { ws.sent.push({ type, id, payload }); return ws.ok; },
        manualReconnect() {},
    };
    const logs = [];
    const lost = { n: 0 };
    const ctl = new mod.ChatController(ws, () => {}, () => {}, () => {}, () => {}, () => {}, (m) => logs.push(m));
    ctl.setTurnLostHandler(() => { lost.n += 1; });
    ctl.notifyConnection(UP);
    ctl.postMessage(INIT);
    return { ws, ctl, logs, lost };
}

async function openTab(ctl) {
    const h = loadChat();
    opened.push(h);
    let listener = null;
    const w = {
        postMessage(m) { const c = JSON.parse(JSON.stringify(m)); h.send(c.type, c.payload); return Promise.resolve(true); },
        onDidReceiveMessage(fn) { listener = fn; return { dispose() { listener = null; } }; },
    };
    const arr = h.posted;
    const pending = [];
    arr.push = function (m) {
        Array.prototype.push.call(arr, m);
        if (listener) pending.push(listener(JSON.parse(JSON.stringify(m))));
        return arr.length;
    };
    h.sub = ctl.attach(w);
    for (const m of arr.slice()) pending.push(listener(m));
    await Promise.all(pending);
    h.flush = async () => { await Promise.all(pending.splice(0)); };
    return h;
}

const look = (h) => ({
    inputLocked: h.$('#prompt-input').disabled,
    sendLabel: h.$('#send-btn').textContent,
    stopActive: h.$('#stop-btn').classList.contains('active'),
});
const IDLE = { inputLocked: false, sendLabel: '전송', stopActive: false };
const RUNNING = { inputLocked: false, sendLabel: '추가 지시', stopActive: true };
const errorCodes = (h) => h.$$('.message.error .error-head').map((e) => e.textContent);
const webviewErrors = (h) => h.posted.filter((m) => m.type === 'webview_error');

async function say(h, text) {
    h.$('#prompt-input').value = text;
    h.$('#send-btn').click();
    await h.flush();
}

async function runningTurn(ctl, h) {
    await say(h, '리뷰해 줘');
    ctl.postMessage({ type: 'agent_text', payload: { text: '시작합니다', block_id: 1, delta: false, channel: 'answer', is_final: false } });
}

function lastSteerId(ws) {
    const st = ws.sent.filter((m) => m.type === 'user_steer');
    return st[st.length - 1].id;
}

test('agent_complete 처리 도중 예외가 나도 실행 중 표시는 풀리고 예외는 확장 로그로 올라간다', async () => {
    const { ctl, logs } = rig();
    const h = await openTab(ctl);
    await runningTurn(ctl, h);
    assert.deepStrictEqual(look(h), RUNNING);

    ctl.postMessage({ type: 'agent_complete', payload: { response: '끝', modified_files: { length: 1 }, diffs: {}, stopped: false } });
    await h.flush();

    assert.deepStrictEqual(look(h), IDLE, '말풍선 마감이 던져도 입력·중지 상태는 풀려야 한다');
    assert.strictEqual(h.$$('.turn-end').length, 1, '턴 끝 줄은 그 앞 단계의 실패와 무관하게 남는다');
    assert.strictEqual(h.$('#agent-current'), null, '말풍선 id가 남으면 다음 턴의 글이 이 말풍선에 붙는다');
    const reported = webviewErrors(h);
    assert.strictEqual(reported.length, 1);
    assert.match(reported[0].where, /답변 말풍선/);
    assert.ok(logs.some((l) => l.includes('webview 예외') && l.includes('답변 말풍선')), '확장 출력 채널에 남아야 한다');
});

test('payload가 없는 agent_complete가 와도 실행 중 표시는 풀린다(격리 밖에서 던지지 않는다)', async () => {
    const { ctl } = rig();
    const h = await openTab(ctl);
    await runningTurn(ctl, h);
    assert.deepStrictEqual(look(h), RUNNING);

    h.send('agent_complete', undefined);
    await h.flush();

    assert.deepStrictEqual(look(h), IDLE, '"끝났다"는 통지는 내용이 비어도 상태를 풀어야 한다');
    assert.deepStrictEqual(h.errors, []);
});

test('서버가 not_running으로 거절했는데 이 창에 턴이 열려 있으면 닫고, 보류한 지시를 다음 메시지로 보낸다', async () => {
    const { ws, ctl, logs, lost } = rig();
    const h = await openTab(ctl);
    await runningTurn(ctl, h);
    await say(h, '보안만 봐 줘');
    const id = lastSteerId(ws);
    assert.strictEqual(ws.prompts.length, 1, '실행 중 입력은 새 메시지가 아니라 추가 지시로 간다');

    ctl.postMessage({ type: 'steer_status', payload: { id, state: 'rejected', reason: 'not_running' } });
    await h.flush();

    const ends = h.$$('.turn-end');
    assert.strictEqual(ends.length, 1, '잃은 턴이 닫혀 턴 끝 줄이 서야 한다');
    assert.strictEqual(ends[0].dataset.outcome, 'error', '정상 완료처럼 보이면 안 된다');
    assert.ok(errorCodes(h).some((t) => t.includes('turn_lost')), '덮지 말고 오류 카드로 드러낸다');
    assert.strictEqual(lost.n, 1, '상태 표시줄 등은 확장이 정리한다');
    assert.ok(logs.some((l) => l.includes('완료 통지(agent_complete)를 받지 못한 것이다')), '진단이 로그에 남아야 한다');
    assert.strictEqual(ws.prompts.length, 2, '보류한 지시가 다음 메시지로 나가야 한다');
    assert.strictEqual(ws.prompts[1][0], '보안만 봐 줘');
    assert.strictEqual(ctl.buffer.hasOpenTurn(), true, '그 다음 메시지가 새 턴을 연다');
    assert.deepStrictEqual(look(h), RUNNING, '다시 보낸 메시지로 새 턴이 정상적으로 돈다');
    assert.deepStrictEqual(webviewErrors(h), []);
    assert.deepStrictEqual(h.errors, []);
});

test('이미 닫힌 턴에 대한 늦은 not_running은 턴을 잃은 것으로 보지 않는다', async () => {
    const { ws, ctl, logs, lost } = rig();
    const h = await openTab(ctl);
    await runningTurn(ctl, h);
    await say(h, '보안만 봐 줘');
    const id = lastSteerId(ws);
    ctl.postMessage({ type: 'agent_complete', payload: { response: '끝', modified_files: [], diffs: {}, stopped: false } });
    await h.flush();

    ctl.postMessage({ type: 'steer_status', payload: { id, state: 'rejected', reason: 'not_running' } });
    await h.flush();

    assert.strictEqual(lost.n, 0);
    assert.ok(!errorCodes(h).some((t) => t.includes('turn_lost')), '정상 경로(완료 뒤의 거절)에 오류 카드를 세우면 안 된다');
    assert.ok(!logs.some((l) => l.includes('완료 통지(agent_complete)를 받지 못한')));
    assert.strictEqual(ws.prompts.length, 2, '종전대로 다음 메시지로 보낸다');
});

test('지난 턴의 추가 지시에 대한 늦은 not_running이 새 턴을 닫지 않는다', async () => {
    const { ws, ctl, lost } = rig();
    const h = await openTab(ctl);
    await runningTurn(ctl, h);
    await say(h, '보안만 봐 줘');
    const id = lastSteerId(ws);
    ctl.postMessage({ type: 'agent_complete', payload: { response: '끝', modified_files: [], diffs: {}, stopped: false } });
    await h.flush();
    await say(h, '다음 질문');
    assert.strictEqual(ws.prompts.length, 2);
    assert.deepStrictEqual(look(h), RUNNING);

    ctl.postMessage({ type: 'steer_status', payload: { id, state: 'rejected', reason: 'not_running' } });
    await h.flush();

    assert.strictEqual(lost.n, 0, '새 턴은 멀쩡히 돌고 있다');
    assert.deepStrictEqual(look(h), RUNNING);
    assert.ok(!errorCodes(h).some((t) => t.includes('turn_lost')));
    assert.strictEqual(ctl.buffer.hasOpenTurn(), true);
});

test('정상 종료 뒤의 입력은 추가 지시가 아니라 새 메시지로 나간다(잃은 턴 판정이 정상 경로를 건드리지 않는다)', async () => {
    const { ws, ctl, lost } = rig();
    const h = await openTab(ctl);
    await runningTurn(ctl, h);
    ctl.postMessage({ type: 'agent_complete', payload: { response: '끝', modified_files: [], diffs: {}, stopped: false } });
    await h.flush();
    assert.deepStrictEqual(look(h), IDLE);

    await say(h, '한 번 더');

    assert.strictEqual(lost.n, 0);
    assert.strictEqual(ws.prompts.length, 2);
    assert.strictEqual(ws.sent.filter((m) => m.type === 'user_steer').length, 0);
    assert.deepStrictEqual(webviewErrors(h), []);
});

test('잃은 턴을 닫은 뒤 탭을 다시 열어도 같은 화면이다(오류 카드 · 턴 끝 줄)', async () => {
    const { ws, ctl } = rig();
    let h = await openTab(ctl);
    await runningTurn(ctl, h);
    await say(h, '보안만 봐 줘');
    const id = lastSteerId(ws);
    ctl.postMessage({ type: 'steer_status', payload: { id, state: 'rejected', reason: 'not_running' } });
    await h.flush();
    const live = { codes: errorCodes(h), ends: h.$$('.turn-end').map((e) => e.dataset.outcome) };
    assert.ok(live.codes.some((t) => t.includes('turn_lost')), '양성 대조: 선택자가 실제로 카드를 찾는다');

    h.sub.dispose();
    h.window.close();
    h = await openTab(ctl);
    await h.flush();

    assert.deepStrictEqual({ codes: errorCodes(h), ends: h.$$('.turn-end').map((e) => e.dataset.outcome) }, live);
});

test('상태 정리 콜백이 던져도 완료 통지는 나간다(다시 막다른 길이 되지 않는다)', async () => {
    const { ws, ctl, logs } = rig();
    ctl.setTurnLostHandler(() => { throw new Error('상태 표시줄 실패'); });
    const h = await openTab(ctl);
    await runningTurn(ctl, h);
    await say(h, '보안만 봐 줘');
    const id = lastSteerId(ws);

    ctl.postMessage({ type: 'steer_status', payload: { id, state: 'rejected', reason: 'not_running' } });
    await h.flush();

    assert.strictEqual(h.$$('.turn-end').length, 1);
    assert.ok(logs.some((l) => l.includes('잃은 턴의 상태 정리 실패')));
});

test('[재발 2026-11-27] 아무 조작 없이도 서버가 "실행 중인 턴 없음"이라 답하면 잃은 턴을 닫고 원문을 보여 준다', async () => {
    const { ws, ctl, logs, lost } = rig();
    const h = await openTab(ctl);
    await say(h, 'hi');
    assert.deepStrictEqual(look(h), RUNNING);
    const turn = ctl.openTurnId();
    assert.strictEqual(typeof turn, 'number');

    ctl.noteServerTurnState(turn, false);
    await h.flush();

    assert.deepStrictEqual(look(h), IDLE, '추가 지시가 없어도 입력창이 되살아나야 한다');
    assert.strictEqual(ctl.openTurnId(), null);
    const cards = h.$$('.message.error');
    assert.strictEqual(cards.length, 1);
    assert.ok(cards[0].textContent.includes('turn_lost') && cards[0].textContent.includes('hi'),
        '처리되지 않았을 수 있는 원문을 카드에 보여 사용자가 다시 보낼 수 있어야 한다');
    assert.strictEqual(ws.prompts.length, 1, '원문을 자동으로 다시 보내면 안 된다(서버가 처리하고 통지만 잃었다면 부수효과가 반복된다)');
    assert.strictEqual(lost.n, 1);
    assert.ok(logs.some((l) => l.includes('pong turn_running=false') && l.includes('완료 통지(agent_complete)를 받지 못한 것이다')));
    assert.deepStrictEqual(webviewErrors(h), []);
});

test('서버가 "실행 중"이라 답하는 턴은 닫지 않는다 — 느린 응답과 구분할 수 없는 침묵은 로그만 남긴다(턴당 1회)', async (t) => {
    t.mock.timers.enable({ apis: ['Date'] });
    const { ctl, logs, lost } = rig();
    const h = await openTab(ctl);
    await say(h, '큰 작업');
    const turn = ctl.openTurnId();

    ctl.noteServerTurnState(turn, true);
    assert.ok(!logs.some((l) => l.includes('아무 항목도 받지 못했다')), '막 시작한 턴에는 말하지 않는다');

    t.mock.timers.tick(130000);
    ctl.noteServerTurnState(turn, true);
    ctl.noteServerTurnState(turn, true);
    await h.flush();

    assert.strictEqual(logs.filter((l) => l.includes('아무 항목도 받지 못했다')).length, 1, '턴당 1회만');
    assert.strictEqual(lost.n, 0);
    assert.deepStrictEqual(look(h), RUNNING, '서버가 일하고 있다고 답하는 턴을 닫으면 안 된다');
    assert.deepStrictEqual(errorCodes(h), []);
});

test('판정은 ping을 보낸 시점의 턴에만 걸린다 — 그 사이 닫히고 새로 열린 턴은 건드리지 않는다', async () => {
    const { ctl, lost } = rig();
    const h = await openTab(ctl);
    await runningTurn(ctl, h);
    const oldTurn = ctl.openTurnId();
    ctl.postMessage({ type: 'agent_complete', payload: { response: '끝', modified_files: [], diffs: {}, stopped: false } });
    await h.flush();
    await say(h, '다음 질문');
    assert.notStrictEqual(ctl.openTurnId(), oldTurn);

    ctl.noteServerTurnState(oldTurn, false);
    await h.flush();

    assert.strictEqual(lost.n, 0);
    assert.deepStrictEqual(look(h), RUNNING);
    assert.deepStrictEqual(errorCodes(h), []);
    ctl.noteServerTurnState(ctl.openTurnId() + 100, false);
    assert.strictEqual(lost.n, 0, '열려 있지 않은 번호도 무시한다');
});

test('카드에 보여 주는 원문은 한 줄로 줄이고 마크다운을 깨는 백틱을 바꾼다', async () => {
    const { ctl } = rig();
    const h = await openTab(ctl);
    await say(h, '첫 줄 `코드`\n둘째 줄  ' + 'x'.repeat(300));
    ctl.noteServerTurnState(ctl.openTurnId(), false);
    await h.flush();
    const text = h.$('.message.error').textContent;
    assert.ok(text.includes("첫 줄 '코드' 둘째 줄"), text);
    assert.ok(!text.includes('x'.repeat(201)), '원문은 200자까지만 보인다');
});
