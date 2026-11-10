/*
 * 실행 중 표시 계약 — **지금 일하는 중인가 · 무엇을 하는가 · 끝났는가(어떻게)** 가 화면에 사실대로 보이는가.
 *
 * 배경(2026-11-05, code-server 4.145 + 확장 v1.2.4 실측): 진행 패널은 서버가 보내지 않는 값(`activity`·`phase`·
 * `turn`/`max_turns`·"LLM 응답 대기" 문구)을 기다려 실행 내내 "🤖 대기 중" · LLM 0 · 0/0을 그렸고, 턴이 끝나면 표시가
 * 사라지기만 했으며, 채팅 모드에는 진행 표시가 아예 없었다. 그래서:
 *   0. 진행 패널 — 아바타는 `TurnStatus`의 판단을 그린다. 도구·LLM 횟수 칸과 턴 진행 링은 없다.
 *   1. 입력창 위 상태 줄(`#turn-status`) — 턴이 도는 동안(모드 무관) 지금 하는 일과 경과 시간.
 *   2. 턴 끝 표시 줄(`.turn-end`) — 완료 · 중지 · 오류 · 연결 끊김과 걸린 시간. 재생해도 같은 줄이 그려진다.
 *
 * 실행: npm test  (node --test · jsdom)
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const path = require('node:path');
const { JSDOM } = require('jsdom');
const { loadChat } = require('./helpers/chat-dom');
const { loadTs } = require('./helpers/load-ts');

const { TranscriptBuffer } = loadTs('providers/transcript-buffer.ts').mod;

const CHAT = path.join(__dirname, '..', 'webview', 'chat');
const T0 = 1_700_000_000_000;
const CONNECTED = { connected: true, hasEverConnected: true, reconnectAttempt: 0 };
const DISCONNECTED = { connected: false, hasEverConnected: true, reconnectAttempt: 1 };

const opened = [];
test.afterEach(() => {
    while (opened.length) opened.pop().window.close();
});

/** 실물 progress.js · 시계를 손으로 돌리는 탭. `clock.t`를 옮기면 Date.now가 따라간다. */
function openTab({ steer = false } = {}) {
    const h = loadChat({ realProgress: true });
    opened.push(h);
    const clock = { t: T0 };
    h.window.Date.now = () => clock.t;
    h.clock = clock;
    h.send('session_init', { apps: [], config: steer ? { steer: true, steer_limits: {} } : {} });
    h.send('connection_state', CONNECTED);
    return h;
}

function say(h, prompt, mode) {
    if (mode) h.$(`.mode-btn[data-mode="${mode}"]`).click();
    h.$('#prompt-input').value = prompt;
    h.$('#send-btn').click();
}

const statusLabel = (h) => h.$('#turn-status .ts-label').textContent;
const statusShown = (h) => !h.$('#turn-status').hidden;
const avatarLabel = (h) => h.$('#progress-panel .av-text').textContent;
/** 칸 사이 간격은 CSS `gap`이라 textContent에는 없다 — 칸을 공백으로 이어 사람이 읽는 문장으로 만든다. */
const turnEnds = (h) => h.$$('.turn-end').map((e) => ({
    outcome: e.dataset.outcome,
    text: Array.from(e.children).map((c) => c.textContent).join(' '),
}));

const start = (id, tool, args) => ['tool_call_start', { call_id: id, tool_name: tool, arguments: args }];
const end = (id, tool, args) => ['tool_call_update',
    { call_id: id, tool_name: tool, arguments: args, ok: true, result_preview: '', duration: 0.4 }];
const answer = (bid, text) => ['agent_text', { text, block_id: bid, delta: false, channel: 'answer', is_final: false }];
const reasoning = (bid, text) => ['agent_text', { text, block_id: bid, delta: false, channel: 'reasoning', is_final: false }];
const COMPLETE = ['agent_complete', { response: '', modified_files: [], diffs: {}, metrics: {}, stopped: false }];

// ── 0. 진행 패널 ──

test('진행 패널: 실행 중에 "대기 중"이라고 말하지 않고, 도구·LLM 횟수와 턴 링이 없다', () => {
    const h = openTab();
    say(h, '고쳐 줘');
    assert.ok(h.$('#progress-section').classList.contains('visible'), '전제 — 에이전트 턴은 패널을 띄운다');
    assert.doesNotMatch(h.$('#progress-panel').textContent, /대기 중/,
        '서버가 보내지 않는 activity를 기다리면 실행 내내 "대기 중"으로 보인다(2026-11-05 실측)');
    assert.strictEqual(avatarLabel(h), '생각하는 중');
    assert.strictEqual(h.$$('#progress-panel .metric-card').length, 0, '도구·LLM 횟수 칸이 남아 있다');
    assert.strictEqual(h.$$('#progress-panel .progress-ring').length, 0, '턴 진행 링이 남아 있다');
    assert.ok(h.$('#progress-panel [data-role="elapsed"]'), '경과 시간은 남는다');
});

test('진행 패널: 아바타는 상태 줄과 같은 판단을 그린다', () => {
    const h = openTab();
    say(h, '고쳐 줘');
    const args = { file_path: 'C:\\work\\proj\\main.py' };
    for (const [type, payload] of [answer(1, '읽어 보겠습니다'), start('c1', 'Read', args)]) h.send(type, payload);
    assert.strictEqual(statusLabel(h), 'Read 실행 중 — main.py');
    assert.strictEqual(avatarLabel(h), statusLabel(h));
    h.send(...end('c1', 'Read', args));
    assert.strictEqual(avatarLabel(h), '생각하는 중');
    assert.strictEqual(avatarLabel(h), statusLabel(h));
});

// ── 1. 상태 줄 ──

test('상태 줄: 유휴에는 숨고, 보내면 나타나고, 끝나면 숨는다', () => {
    const h = openTab();
    assert.strictEqual(statusShown(h), false, '유휴 상태에서 보이면 "실행 중"으로 오해한다');
    say(h, '고쳐 줘');
    assert.strictEqual(statusShown(h), true);
    assert.strictEqual(statusLabel(h), '생각하는 중');
    assert.strictEqual(h.$('#turn-status .ts-elapsed').textContent, '0:00');
    h.send(...COMPLETE);
    assert.strictEqual(statusShown(h), false);
    assert.strictEqual(statusLabel(h), '', '숨긴 줄에 지난 턴의 문구가 남으면 다시 연 탭과 갈린다');
});

test('상태 줄: 채팅 모드에서도 보인다(진행 패널은 없다)', () => {
    const h = openTab();
    say(h, 'GIL이 뭐야?', 'chat');
    assert.strictEqual(h.$('#progress-section').classList.contains('visible'), false, '전제 — 채팅 모드는 패널이 없다');
    assert.strictEqual(statusShown(h), true, '채팅 모드에서 아무 표시도 없으면 끝났는지 알 수 없다');
    h.send(...answer(1, 'GIL은'));
    assert.strictEqual(statusLabel(h), '응답 작성 중');
});

test('상태 줄: 하는 일이 사실대로 바뀐다', () => {
    const h = openTab();
    say(h, '고쳐 줘');
    const a = { file_path: '/home/u/a.py' };
    const b = { command: 'pytest -q' };
    const seq = [
        [reasoning(1, '어디부터 볼까'), '생각하는 중'],
        [answer(2, '먼저 읽습니다'), '응답 작성 중'],
        [start('c1', 'Read', a), 'Read 실행 중 — a.py'],
        [start('c2', 'Bash', b), '도구 2개 실행 중'],
        [end('c1', 'Read', a), 'Bash 실행 중 — pytest -q'],
        [end('c2', 'Bash', b), '생각하는 중'],
        [['status_update', { message: '⏳ LLM 응답 대기 중', ui_visible: false }], '생각하는 중'],
        [['status_update', { message: '서브에이전트 1개의 완료를 기다리는 중입니다…' }],
            '서브에이전트 1개의 완료를 기다리는 중입니다…'],
        [answer(3, '정리합니다'), '응답 작성 중'],
    ];
    for (const [[type, payload], want] of seq) {
        h.send(type, payload);
        assert.strictEqual(statusLabel(h), want, `${type} 뒤`);
    }
});

test('상태 줄: 지금 상태 안내(transient)는 타임라인에 남지 않는다 — 서버가 보내는 실제 순서', () => {
    const h = openTab();
    say(h, '병렬로 조사해 줘');
    const timelineStatus = () => h.$$('#chat-messages .message.status').map((e) => e.textContent);
    h.send('agent_activity', { event: 'start', agent_id: 'a1', name: '조사' });
    h.send(...answer(1, '띄웠습니다. 완료 알림이 오면 정리하겠습니다.'));
    h.send('status_update', { message: '서브에이전트 1개의 완료를 기다리는 중입니다…', transient: true });
    assert.strictEqual(statusLabel(h), '서브에이전트 1개 실행 중',
        '서버는 서브에이전트가 남아 있을 때만 이 안내를 보내므로 상태 줄은 같은 뜻을 개수로 말한다');
    assert.deepStrictEqual(timelineStatus(), [], '실행 중에도 타임라인에는 남기지 않는다');
    h.send('agent_activity', { event: 'end', agent_id: 'a1' });
    h.send('status_update', { message: '수집한 결과를 종합하는 중입니다…', transient: true });
    assert.strictEqual(statusLabel(h), '수집한 결과를 종합하는 중입니다…',
        '서버는 종합 전에 남은 서브에이전트를 닫으므로 상태 줄이 종합 안내를 말한다');
    assert.deepStrictEqual(timelineStatus(), []);
    h.send(...answer(2, '결과를 종합하면 …'));
    h.send(...COMPLETE);
    assert.deepStrictEqual(timelineStatus(), [],
        '"기다리는 중"이 최종 답변 아래에 남으면 끝난 턴이 아직 기다리는 것처럼 읽힌다(2026-11-10 신고)');
    assert.strictEqual(statusShown(h), false);
});

test('상태 줄: 일어난 일을 알리는 안내(transient 없음)는 종전대로 타임라인에 남는다 — 서브에이전트가 돌면 상태 줄은 개수를 말한다', () => {
    const h = openTab();
    say(h, '병렬로 조사해 줘');
    h.send('agent_activity', { event: 'start', agent_id: 'a1', name: '조사' });
    h.send('status_update', { message: 'LLM 요청이 실패해 자동으로 재시도하는 중입니다 (HTTP 529).' });
    assert.strictEqual(statusLabel(h), '서브에이전트 1개 실행 중', '전제 — 재시도 안내는 상태 줄에 보이지 않는다');
    assert.deepStrictEqual(h.$$('#chat-messages .message.status').map((e) => e.textContent),
        ['LLM 요청이 실패해 자동으로 재시도하는 중입니다 (HTTP 529).'], '그래서 타임라인이 유일한 표면이다');
});

test('상태 줄: 병렬 서브에이전트가 있으면 개수로 말한다 — 누가 부른 도구인지 모르기 때문이다', () => {
    const h = openTab();
    say(h, '조사해 줘');
    h.send('agent_activity', { event: 'start', agent_id: 'a1', name: '조사' });
    h.send('agent_activity', { event: 'start', agent_id: 'a2', name: '검증' });
    assert.strictEqual(statusLabel(h), '서브에이전트 2개 실행 중');
    h.send(...start('c1', 'Grep', { pattern: 'TODO' }));
    assert.strictEqual(statusLabel(h), '서브에이전트 2개 실행 중 · 도구 1개',
        '서브에이전트가 부른 도구를 메인의 일처럼 이름으로 말하면 안 된다');
    h.send('agent_activity', { event: 'progress', agent_id: 'a1', tool_count: 3 });
    assert.strictEqual(statusLabel(h), '서브에이전트 2개 실행 중 · 도구 1개', 'progress는 개수를 바꾸지 않는다');
    h.send('agent_activity', { event: 'end', agent_id: 'a1' });
    h.send('agent_activity', { event: 'end', agent_id: 'a2' });
    assert.strictEqual(statusLabel(h), 'Grep 실행 중 — TODO');
});

test('상태 줄: 1초 타이머는 경과 시간 텍스트만 고쳐 쓴다 — 스피너 노드는 그대로다', () => {
    const dom = new JSDOM(fs.readFileSync(path.join(CHAT, 'index.html'), 'utf8')
        .replace(/<script src="\{\{[A-Z_]+\}\}"><\/script>/g, ''), { runScripts: 'outside-only' });
    const { window } = dom;
    const timers = [];
    window.setInterval = (fn, ms) => { timers.push({ fn, ms }); return timers.length; };
    window.clearInterval = () => {};
    let now = T0;
    window.Date.now = () => now;
    window.eval(fs.readFileSync(path.join(CHAT, 'progress.js'), 'utf8'));
    const seen = [];
    const ts = new window.GtasProgress.TurnStatus(window.document.getElementById('turn-status'), (a) => seen.push(a.label));
    ts.start();
    const spin = window.document.querySelector('#turn-status .ts-spin');
    const tick = timers.find((t) => t.ms === 1000);
    assert.ok(tick, '1초 갱신 타이머가 없다');
    now += 65_000;
    tick.fn();
    assert.strictEqual(window.document.querySelector('#turn-status .ts-elapsed').textContent, '1:05');
    assert.strictEqual(window.document.querySelector('#turn-status .ts-spin'), spin,
        '스피너 노드를 다시 만들면 회전이 매초 처음으로 튄다');
    assert.deepStrictEqual(seen, ['생각하는 중'], '시간만 흘렀는데 판단이 바뀌었다고 알리면 패널이 매초 다시 그려진다');
    dom.window.close();
});

// ── 2. 턴 끝 표시 줄 ──

test('턴 끝: 완료는 걸린 시간과 함께 대화에 남는다', () => {
    const h = openTab();
    say(h, '고쳐 줘');
    h.clock.t = T0 + 83_000;
    h.send(...answer(1, '고쳤습니다'));
    h.send(...COMPLETE);
    assert.deepStrictEqual(turnEnds(h), [{ outcome: 'done', text: '✓ 완료 · 1분 23초' }]);
    const last = h.$('#chat-messages').lastElementChild;
    assert.ok(last.classList.contains('turn-end'), '턴 끝 줄은 그 턴의 맨 뒤에 있어야 한다');
});

test('턴 끝: 종합 안내가 마지막 줄로 남아 "아직 일하는 중"처럼 보이지 않는다', () => {
    const h = openTab();
    say(h, '조사해 줘');
    h.send('status_update', { message: '수집한 결과를 종합하는 중입니다…' });
    h.send(...COMPLETE);
    const last = h.$('#chat-messages').lastElementChild;
    assert.ok(last.classList.contains('turn-end'),
        `끝난 뒤 마지막 줄이 "${last.textContent}"이면 아직 진행 중으로 읽힌다(2026-11-05 실측)`);
});

test('턴 끝: 중지 · 오류 · 연결 끊김을 구별한다', () => {
    const h = openTab();
    say(h, '하나');
    h.clock.t = T0 + 40_000;
    h.send('agent_complete', { response: '', modified_files: [], diffs: {}, metrics: {}, stopped: true });

    say(h, '둘');
    h.clock.t = T0 + 52_000;
    h.send('error', { code: 'llm_auth', message: '인증 실패' });
    h.send(...COMPLETE);

    say(h, '셋');
    h.send('error', { code: 'busy', message: '이미 실행 중입니다' });
    h.send(...COMPLETE);

    say(h, '넷');
    h.clock.t = T0 + 70_000;
    h.send('connection_state', DISCONNECTED);

    assert.deepStrictEqual(turnEnds(h), [
        { outcome: 'stopped', text: '⏹ 중지됨 · 40초' },
        { outcome: 'error', text: '⚠ 오류로 종료 · 12초' },
        { outcome: 'done', text: '✓ 완료 · 0초' },
        { outcome: 'interrupted', text: '✕ 중단됨 (연결 끊김) · 18초' },
    ], 'busy는 이 턴의 실패가 아니다 — 턴을 끝내는 오류만 "오류로 종료"다');
});

test('턴 끝: 다시 연 탭에도 같은 줄이 같은 시간으로 그려진다', () => {
    const live = openTab();
    const clock = { t: T0 };
    const buf = new TranscriptBuffer({ now: () => clock.t });
    say(live, '고쳐 줘');
    buf.recordUser('고쳐 줘', 'agent');
    clock.t = live.clock.t = T0 + 65_000;
    for (const [type, payload] of [answer(1, '고쳤습니다'), COMPLETE]) {
        live.send(type, payload);
        buf.record({ type, payload });
    }

    const reopened = openTab();
    reopened.clock.t = T0 + 600_000;
    clock.t = T0 + 600_000;
    reopened.send('transcript_replay', buf.snapshot());
    assert.deepStrictEqual(turnEnds(reopened), turnEnds(live));
    assert.deepStrictEqual(turnEnds(live), [{ outcome: 'done', text: '✓ 완료 · 1분 5초' }],
        '걸린 시간은 다시 연 시각이 아니라 기록된 도착 시각으로 잰다');
    assert.strictEqual(statusShown(reopened), false, '끝난 턴의 재생은 상태 줄을 깨우지 않는다');
});

test('턴 끝: 열린 턴을 재생한 탭은 상태 줄이 실제 시작 시각부터 센다', () => {
    const clock = { t: T0 };
    const buf = new TranscriptBuffer({ now: () => clock.t });
    buf.recordUser('빌드 돌려줘', 'agent');
    buf.record({ type: 'tool_call_start',
        payload: { call_id: 'b1', tool_name: 'Bash', arguments: { command: 'make all' } } });
    clock.t = T0 + 5 * 60_000;

    const h = openTab();
    h.clock.t = T0 + 5 * 60_000;
    h.send('transcript_replay', buf.snapshot());
    assert.strictEqual(statusShown(h), true);
    assert.strictEqual(statusLabel(h), 'Bash 실행 중 — make all');
    assert.strictEqual(h.$('#turn-status .ts-elapsed').textContent, '5:00', '0초부터 다시 세면 안 된다');
});

// ── 부작용: 목록의 높이가 줄어도 맨 아래가 가려지지 않는다 ──

/**
 * 가짜 ResizeObserver를 단 탭. 목록 크기는 jsdom에 레이아웃이 없어 손으로 정한다.
 * 회귀 고정(2026-11-05 code-server 실측): 보낸 직후 진행 패널·상태 줄이 나타나 목록 높이가 줄었는데 scrollTop은
 * 그대로라 맨 아래 154px이 가려지고 방금 보낸 메시지가 136px 잘렸다.
 */
function openTabWithResize() {
    const ro = {};
    const h = loadChat({
        realProgress: true,
        setup: (w) => {
            w.ResizeObserver = class {
                constructor(fn) { ro.fire = fn; }
                observe(el) { ro.target = el; }
            };
        },
    });
    opened.push(h);
    const cm = h.$('#chat-messages');
    const box = { height: 400, content: 1000 };
    Object.defineProperty(cm, 'clientHeight', { get: () => box.height });
    Object.defineProperty(cm, 'scrollHeight', { get: () => box.content });
    const scrollTo = (top) => { cm.scrollTop = top; };
    ro.fire();                                     // observe() 직후의 첫 통지 — 지금 높이를 기억한다
    return { h, ro, cm, box, scrollTo };
}

test('목록: 맨 아래를 보던 중 주변이 나타나 높이가 줄면 맨 아래로 다시 붙는다', () => {
    const { ro, cm, box, scrollTo } = openTabWithResize();
    assert.strictEqual(ro.target, cm, '목록의 크기 변화를 지켜봐야 한다');
    scrollTo(600);                                 // 1000 - 400: 맨 아래
    box.height = 300;
    ro.fire();
    assert.strictEqual(cm.scrollTop, box.content, '맨 아래가 가려진 채 남으면 방금 보낸 메시지가 잘려 보인다');
});

/** beginTurn 순서 그대로 — 내 메시지가 붙고 scrollToBottom → 패널·상태 줄로 높이↓ → 관찰자. 실측(2026-11-05)에서 scroll 이벤트는 높이가 줄어든 뒤에 처리됐다. */
test('목록: 맨 아래로 스크롤한 직후 높이가 줄어도 붙는다 — 스크롤 이벤트가 늦게 처리돼도 판정이 흔들리지 않는다', () => {
    const { h, ro, cm, box } = openTabWithResize();
    box.content = 1048;
    cm.scrollTop = box.content - box.height;
    box.height = 254;
    cm.dispatchEvent(new h.window.Event('scroll'));
    ro.fire();
    assert.strictEqual(cm.scrollTop, box.content);
});

test('목록: 위로 올려 읽는 중이면 높이가 바뀌어도 읽던 자리를 뺏지 않는다', () => {
    const { ro, cm, box, scrollTo } = openTabWithResize();
    scrollTo(120);
    box.height = 300;
    ro.fire();
    assert.strictEqual(cm.scrollTop, 120);
});
