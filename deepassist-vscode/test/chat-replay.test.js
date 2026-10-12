/*
 * Transcript 리플레이 계약 — 다시 연 탭의 화면이 **처음부터 열려 있던 탭과 같은가.**
 * 설계: docs/design/chat-surface-placement.html §06 · §11
 *
 * 두 webview를 띄워 비교한다:
 *   A — 모든 메시지를 live로 받는다(탭을 계속 열어 둔 사용자).
 *   B — 앞부분을 **실물 버퍼를 거친 리플레이**로 받고 나머지를 live로 받는다(도중에 연 사용자).
 *
 * ⚠ 버퍼도 webview도 **실물**을 쓴다. 한쪽을 흉내 내면 "버퍼의 병합 규칙과 webview의 렌더
 *   규칙이 서로 맞는가"를 물을 수 없다 — 이 파일이 고정하려는 것이 바로 그 짝이다.
 * ⚠ 동치 비교는 **둘 다 비어 있어도 통과한다.** 그래서 시나리오마다 기대 요소가 실제로
 *   있는지를 먼저 단언한다(`assertScenarioRendered`).
 *
 * 실행: npm test  (node --test · jsdom)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadChat } = require('./helpers/chat-dom');
const { loadTs } = require('./helpers/load-ts');

const { TranscriptBuffer } = loadTs('providers/transcript-buffer.ts').mod;

const T0 = 1_700_000_000_000;
const CONNECTED = { connected: true, hasEverConnected: true, reconnectAttempt: 0 };
const DISCONNECTED = { connected: false, hasEverConnected: true, reconnectAttempt: 1 };
const LOST = '서버 연결이 끊겼습니다';   // main.js applyConnectionInfo가 쓰는 문구와 같아야 한다

// ⚠ 연 탭은 반드시 닫는다. 살아 있는 승인 카드는 1초마다 카운트다운 tick을 다시 예약하는데,
//   여기서는 시계를 고정하므로 남은 시간이 영영 0이 되지 않는다 — 닫지 않으면 테스트
//   프로세스가 끝나지 않는다.
const opened = [];
test.afterEach(() => {
    while (opened.length) opened.pop().window.close();
});

/** 시계를 고정한 webview. 두 webview가 같은 "지금"을 봐야 경과 시간까지 비교된다. */
function openTab(now = T0, opts = { realProgress: true }) {
    const h = loadChat(opts);
    opened.push(h);
    h.window.Date.now = () => now;
    h.send('session_init', { apps: [] });
    h.send('connection_state', CONNECTED);
    return h;
}

function say(h, prompt) {
    h.$('#prompt-input').value = prompt;
    h.$('#send-btn').click();
}

/**
 * 시계를 손으로 돌리는 버퍼. `buf.at(t)`로 확장 쪽 시각을 옮긴다.
 *
 * 확장과 화면의 시계는 **따로 둔다** — 같은 머신이 아닐 수 있다(Remote-SSH). 기본은 둘 다
 * T0에서 시작하지만, 어긋난 경우를 보는 테스트는 `skew`를 준다.
 */
function makeBuffer(now = T0) {
    const clock = { t: now };
    const buf = new TranscriptBuffer({ now: () => clock.t });
    buf.at = (t) => { clock.t = t; return buf; };
    return buf;
}

/** 비교 대상 — 사용자가 보는 것 전부. 마감 시각처럼 시계에 묶인 속성만 지운다. */
function look(h) {
    const chat = h.$('#chat-messages').innerHTML.replace(/data-deadline="\d+"/g, 'data-deadline=""');
    const progressVisible = h.$('#progress-section').classList.contains('visible');
    const agentsVisible = h.$('#agents-section').classList.contains('visible');
    return {
        chat,
        inputLocked: h.$('#prompt-input').disabled,
        sendHidden: h.$('#send-btn').classList.contains('hidden'),
        // 실행 중 추가 지시(mid-turn-steering.html §08) — 광고한 서버에서는 턴 도중 입력창이 열리고 라벨·placeholder가 바뀐다.
        sendLabel: h.$('#send-btn').textContent,
        placeholder: h.$('#prompt-input').placeholder,
        stopActive: h.$('#stop-btn').classList.contains('active'),
        progressVisible,
        // 숨긴 패널의 내용은 보지 않는다 — 진행 패널은 숨길 때 내용을 지우지 않으므로, 턴을
        // live로 끝낸 탭에는 마지막 렌더가 남고 끝난 턴만 재생한 탭에는 없다. 보이지 않는 차이다.
        progress: progressVisible ? h.$('#progress-panel').innerHTML : null,
        agentsVisible,
        agents: agentsVisible ? h.$('#agents-panel').innerHTML : null,
        agentsCount: agentsVisible ? h.$('#agents-count').textContent : null,
    };
}

const count = (h, sel) => h.$$(sel).length;
const texts = (h, sel) => h.$$(sel).map((e) => e.textContent.replace(/\s+/g, ' ').trim());

// ── 시나리오 ──
// 한 턴 안에서 일어날 수 있는 것을 고루 담는다. 자르는 지점마다 다른 종류의 "이어 붙는
// 자리"가 걸리도록 순서를 섞었다(델타 한가운데 · 도구 실행 중 · 추론 도중 · 서브에이전트 실행 중).
const TURN = [
    ['status_update', { message: '⏳ LLM 응답 대기 중', ui_visible: false }],
    ['agent_text', { text: '어디부터 ', block_id: 1, delta: true, channel: 'reasoning', is_final: false }],
    ['agent_text', { text: '볼지 생각한다', block_id: 1, delta: true, channel: 'reasoning', is_final: false }],
    ['status_update', { message: 'LLM 응답 수신', ui_visible: false }],
    ['agent_text', { text: '먼저 ', block_id: 2, delta: true, channel: 'answer', is_final: false }],
    ['agent_text', { text: '파일을 ', block_id: 2, delta: true, channel: 'answer', is_final: false }],
    ['agent_text', { text: '봅니다', block_id: 2, delta: true, channel: 'answer', is_final: false }],
    ['tool_call_start', { call_id: 'c1', tool_name: 'Read', arguments: { file_path: '/src/a.ts' } }],
    ['tool_call_update', { call_id: 'c1', tool_name: 'Read', arguments: { file_path: '/src/a.ts' },
        ok: true, result_preview: '본문', duration: 1.2 }],
    ['agent_activity', { event: 'start', agent_id: 'a1', name: '조사 에이전트' }],
    ['agent_activity', { event: 'progress', agent_id: 'a1', tool_count: 2, detail: 'grep 중' }],
    ['agent_activity', { event: 'start', agent_id: 'a2', name: '검증 에이전트' }],
    ['agent_activity', { event: 'end', agent_id: 'a1', name: '조사 에이전트', status: 'done',
        tool_count: 3, duration: 4.2 }],
    ['status_update', { message: '✅ 조사 완료', ui_visible: true }],
    ['tool_call_start', { call_id: 'c2', tool_name: 'Edit', arguments: { file_path: '/src/a.ts' } }],
    ['modified_file_diff', { file_path: '/src/a.ts', diff: '-old\n+draft' }],
    ['modified_file_diff', { file_path: '/src/a.ts', diff: '-old\n+new' }],
    ['tool_call_update', { call_id: 'c2', tool_name: 'Edit',
        arguments: { file_path: '/src/a.ts', old_string: 'old', new_string: 'new' },
        ok: true, duration: 0.3 }],
    ['agent_text', { text: '초안', block_id: 3, delta: true, channel: 'answer', is_final: false }],
    ['agent_text', { text: '고쳤습니다', block_id: 3, delta: false, channel: 'answer', is_final: false }],
    // 구 경로 — call_id 없는 도구 결과와 block_id 없는 텍스트(구버전 서버).
    ['tool_call_update', { tool_name: 'Glob', arguments: { pattern: '*.ts' }, ok: true, duration: 0.1 }],
    ['agent_text', { text: '구버전 조각 하나' }],
    ['agent_text', { text: '구버전 조각 둘' }],
    ['error', { code: 'tool_warning', message: '**주의** — 일부 파일을 건너뛰었습니다' }],
    ['agent_activity', { event: 'end', agent_id: 'a2', name: '검증 에이전트', status: 'done',
        tool_count: 1, duration: 2.0 }],
];
const COMPLETE = ['agent_complete', { response: '고쳤습니다', modified_files: ['/src/a.ts'], diffs: {} }];

/** 시나리오가 **실제로 그려졌는가.** 동치 비교가 빈 화면끼리 통과하는 것을 막는다. */
function assertScenarioRendered(h) {
    assert.deepStrictEqual(h.errors, [], '렌더 도중 예외가 났다');
    assert.strictEqual(count(h, '.message.user'), 1);
    assert.strictEqual(count(h, '.reasoning-seg'), 1);
    assert.strictEqual(count(h, '.tool-card'), 2);
    assert.strictEqual(count(h, '.subagent-summary'), 2);
    assert.strictEqual(count(h, '.message.error'), 1);
    assert.strictEqual(count(h, '.modified-file-card'), 1);
    assert.strictEqual(count(h, '.tool-calls-expander'), 1, '구 경로 도구 기록이 빠졌다');
    const segs = texts(h, '.agent-seg');
    assert.ok(segs.includes('먼저 파일을 봅니다'), `델타가 이어지지 않았다: ${segs}`);
    assert.ok(segs.includes('고쳤습니다'));
    assert.ok(!segs.includes('초안'), '완결본이 초안을 교체하지 못했다');
    assert.ok(h.$('.modified-file-card').textContent.includes('+new'), 'diff가 카드에 없다');
}

// ── 끝난 턴 ──

test('끝난 턴: 리플레이한 화면이 live로 받은 화면과 같다', () => {
    const a = openTab();
    say(a, '이 파일 고쳐줘');
    [...TURN, COMPLETE].forEach(([type, payload]) => a.send(type, payload));
    assertScenarioRendered(a);

    const buf = makeBuffer();
    buf.recordUser('이 파일 고쳐줘', 'agent');
    [...TURN, COMPLETE].forEach(([type, payload]) => buf.record({ type, payload }));
    assert.strictEqual(buf.snapshot().open, null, '전제 — 턴이 닫혀 있어야 한다');

    const b = openTab();
    b.send('transcript_replay', buf.snapshot());
    assertScenarioRendered(b);
    assert.deepStrictEqual(look(b), look(a));
});

test('끝난 턴을 재생할 때는 패널을 깨우지 않는다', () => {
    const buf = makeBuffer();
    buf.recordUser('질문', 'agent');
    [...TURN, COMPLETE].forEach(([type, payload]) => buf.record({ type, payload }));

    const b = openTab(T0, {});          // 스텁 트래커 — 호출을 기록한다
    b.trackerCalls.length = 0;
    b.send('transcript_replay', buf.snapshot());

    assert.strictEqual(count(b, '.tool-card'), 2, '전제 — 재생은 됐다');
    const woke = b.trackerCalls.filter((c) => c !== 'hide' && c !== 'agents:hide');
    assert.deepStrictEqual(woke, [], '끝난 턴에 패널을 먹이면 타이머가 돌고 패널이 다시 그려진다');
    assert.strictEqual(b.$('#prompt-input').disabled, false);
});

test('여러 턴: 끊긴 턴 · 되돌린 파일 · 턴 밖의 오류까지 같은 화면이다', () => {
    const a = openTab();
    const buf = makeBuffer();
    const both = (type, payload) => { a.send(type, payload); buf.record({ type, payload }); };
    const ask = (prompt) => { say(a, prompt); buf.recordUser(prompt, 'agent'); };

    // 턴 밖 — 접속 직후의 오류
    both('error', { code: 'llm_auth', message: '키가 없습니다' });

    // 1) 끊긴 턴
    ask('빌드 돌려줘');
    both('agent_text', { text: '빌드를 시작합니다', block_id: 1, delta: false, channel: 'answer' });
    both('tool_call_start', { call_id: 'b1', tool_name: 'Bash', arguments: { command: 'make' } });
    a.send('connection_state', DISCONNECTED);
    buf.noteDisconnected(LOST);
    a.send('connection_state', CONNECTED);
    a.send('session_init', { apps: [] });
    buf.noteSessionInit();

    // 2) 정상 턴 — block_id가 다시 1부터다
    ask('다시 해줘');
    both('agent_text', { text: '다시 시작합니다', block_id: 1, delta: false, channel: 'answer' });
    both('agent_complete', { response: '다시 시작합니다',
        modified_files: ['/src/a.ts'], diffs: { '/src/a.ts': '-x\n+y' } });

    // 3) 끝난 카드를 되돌렸다가 다시 적용
    both('modified_file_reverted', { path: '/src/a.ts' });
    both('modified_file_unreverted', { path: '/src/a.ts' });
    both('modified_file_reverted', { path: '/src/a.ts' });

    // 전제 — live 화면이 기대대로인가
    assert.deepStrictEqual(a.errors, []);
    assert.deepStrictEqual(texts(a, '.agent-seg'), ['빌드를 시작합니다', '다시 시작합니다'],
        '끊긴 턴의 답변이 다음 턴에 덮이면 안 된다');
    assert.strictEqual(count(a, '.tool-card.failed'), 1);
    assert.strictEqual(count(a, '.modified-file-card.reverted'), 1);
    const order = a.$$('#chat-messages > *').map((e) => e.className.split(' ').slice(0, 2).join('.'));
    assert.deepStrictEqual(order, [
        'message.error', 'message.user', 'message.agent', 'message.status',
        'message.user', 'message.agent',
    ]);

    const b = openTab();
    b.send('transcript_replay', buf.snapshot());
    assert.deepStrictEqual(b.errors, []);
    assert.deepStrictEqual(look(b), look(a));
});

test('끊긴 턴 다음의 답변은 새 말풍선에 들어간다', () => {
    // 회귀 고정(2026-09-27): markTurnInterrupted가 `agent-current`를 떼지 않아, 다음 턴의
    // 답변이 끊긴 턴의 말풍선에 들어갔다 — 새 질문보다 위에 그려지고 같은 block_id의 글을 덮었다.
    const a = openTab();
    say(a, '첫 질문');
    a.send('agent_text', { text: '첫 답변 일부', block_id: 1, delta: false, channel: 'answer' });
    a.send('connection_state', DISCONNECTED);
    a.send('connection_state', CONNECTED);
    a.send('session_init', { apps: [] });
    say(a, '둘째 질문');
    a.send('agent_text', { text: '둘째 답변', block_id: 1, delta: false, channel: 'answer' });

    assert.deepStrictEqual(texts(a, '.agent-seg'), ['첫 답변 일부', '둘째 답변']);
    const kinds = a.$$('#chat-messages > .message.user, #chat-messages > .message.agent')
        .map((e) => (e.classList.contains('user') ? 'user' : 'agent'));
    assert.deepStrictEqual(kinds, ['user', 'agent', 'user', 'agent']);
});

test('보관 한도로 앞부분이 잘렸으면 그 사실을 맨 위에 보인다', () => {
    const b = openTab();
    b.send('transcript_replay', {
        history: [{ kind: 'user', turn: 2, at: T0, text: '남은 질문', mode: 'agent' }],
        open: null, truncated: true,
    });
    const first = b.$('#chat-messages').firstElementChild;
    assert.ok(first.classList.contains('status'));
    assert.match(first.textContent, /생략/);
    assert.strictEqual(count(b, '.message.user'), 1);
});

test('빈 리플레이는 빈 화면을 만든다', () => {
    const b = openTab();
    b.send('transcript_replay', { history: [], open: null, truncated: false });
    assert.strictEqual(b.$('#chat-messages').children.length, 0);
    assert.strictEqual(b.$('#prompt-input').disabled, false);
    assert.deepStrictEqual(b.errors, []);
});

test('리플레이는 화면을 비우고 시작한다 — 두 번 받아도, 먼저 그려진 것이 있어도', () => {
    // webview의 내용만 다시 로드되면(Reload Webviews) 같은 webview가 ready를 또 보낸다.
    // 그 사이에 live로 도착한 메시지가 리플레이보다 먼저 그려져 있을 수 있다.
    const buf = makeBuffer();
    buf.recordUser('끝난 질문', 'agent');
    buf.record({ type: 'agent_text', payload: { text: '끝난 답', block_id: 1, delta: false, channel: 'answer' } });
    buf.record({ type: 'finding_added', payload: { message: '발견', severity: 'info' } });
    buf.record({ type: 'agent_complete', payload: { response: '끝난 답' } });
    buf.recordUser('도는 질문', 'agent');
    buf.record({ type: 'tool_call_start',
        payload: { call_id: 'c1', tool_name: 'Bash', arguments: { command: 'make' } } });
    buf.record(approval('r1'));

    const once = openTab();
    once.send('transcript_replay', buf.snapshot());

    const twice = openTab();
    // 리플레이보다 먼저 도착한 live 메시지
    twice.send('tool_call_start', { call_id: 'c1', tool_name: 'Bash', arguments: { command: 'make' } });
    twice.send('approval_request', { request_id: 'r1', title: '구현 진입 승인' });
    twice.send('transcript_replay', buf.snapshot());
    twice.send('transcript_replay', buf.snapshot());

    assert.deepStrictEqual(twice.errors, []);
    assert.strictEqual(count(twice, '.message.user'), 2);
    assert.strictEqual(count(twice, '.tool-card'), 1, '같은 call_id의 카드가 둘이면 하나는 영영 돈다');
    assert.strictEqual(count(twice, '.approval-card'), 1);
    assert.strictEqual(twice.$('#findings-count').textContent.split('건')[0], '1');
    assert.deepStrictEqual(look(twice), look(once));

    // 이어지는 live가 정상으로 닫힌다.
    twice.send('tool_call_update', { call_id: 'c1', tool_name: 'Bash', arguments: {}, ok: true, duration: 1 });
    twice.send('agent_complete', { response: '' });
    assert.strictEqual(count(twice, '.tool-card.running'), 0);
});

test('항목 하나가 복원에 실패해도 나머지는 복원되고, 실패한 사실을 알린다', () => {
    // live에서는 메시지마다 핸들러가 따로 돌아 하나가 터져도 그 하나만 잃는다. 재생이 한 번의
    // 실패로 멈추면 그 뒤가 전부 사라진다 — 실행 중 상태와 대기 중인 요청까지.
    const buf = makeBuffer();
    buf.recordUser('끝난 질문', 'agent');
    buf.record({ type: 'tool_call_start', payload: { call_id: 'c0', tool_name: 'Read', arguments: {} } });
    buf.record({ type: 'tool_call_update',                      // duration이 문자열 — toFixed가 없다
        payload: { call_id: 'c0', tool_name: 'Read', arguments: {}, ok: true, duration: '1.2' } });
    buf.record({ type: 'agent_text', payload: { text: '끝난 답', block_id: 1, delta: false, channel: 'answer' } });
    buf.record({ type: 'agent_complete', payload: { response: '끝난 답' } });
    buf.recordUser('도는 질문', 'agent');
    buf.record({ type: 'agent_text', payload: { text: '도는 답', block_id: 1, delta: true, channel: 'answer' } });
    buf.record(approval('r1'));

    const b = openTab();
    const realError = b.window.console.error;
    b.window.console.error = () => {};                          // 의도한 실패 — 테스트 출력을 더럽히지 않는다
    b.send('transcript_replay', buf.snapshot());
    b.window.console.error = realError;

    assert.deepStrictEqual(texts(b, '.message.user'), ['끝난 질문', '도는 질문']);
    assert.deepStrictEqual(texts(b, '.agent-seg'), ['끝난 답', '도는 답']);
    assert.strictEqual(b.$('#prompt-input').disabled, true, '실행 중 상태가 복원되지 않았다');
    const card = b.$('.approval-card');
    assert.ok(card && !card.classList.contains('resolved'), '대기 중인 요청에 답할 수 없다');
    assert.ok(texts(b, '.message.status').some((t) => /복원하지 못했습니다 \(1건\)/.test(t)),
        '빠진 것이 있다는 사실을 조용히 넘기면 안 된다');

    // 재생이 끝나면 모드가 풀려 있다 — live가 종전대로 돈다.
    b.send('agent_complete', { response: '' });
    assert.strictEqual(b.document.activeElement, b.$('#prompt-input'));
});

// ── 열린 턴 ──

test('열린 턴: 어디서 잘라도 이어 붙인 화면이 live와 같다', () => {
    // k = 탭을 열기 전에 도착한 메시지 수. 0(질문 직후)부터 전부(완료 직전)까지 모두 본다.
    for (let k = 0; k <= TURN.length; k += 1) {
        const where = `k=${k} (${k === 0 ? '질문 직후' : TURN[k - 1][0]} 뒤에서 자름)`;

        const a = openTab();
        say(a, '이 파일 고쳐줘');
        TURN.slice(0, k).forEach(([type, payload]) => a.send(type, payload));

        const buf = makeBuffer();
        buf.recordUser('이 파일 고쳐줘', 'agent');
        TURN.slice(0, k).forEach(([type, payload]) => buf.record({ type, payload }));
        const snap = buf.snapshot();
        assert.ok(snap.open, `${where}: 전제 — 턴이 열려 있어야 한다`);

        const b = openTab();
        b.send('transcript_replay', snap);

        // ① 이어 붙는 자리 — 재생 직후의 B는 그때까지 live로 받은 A와 같아야 한다.
        assert.deepStrictEqual(b.errors, [], `${where}: 재생 도중 예외`);
        assert.deepStrictEqual(look(b), look(a), `${where}: 이어 붙는 자리에서 화면이 다르다`);
        assert.strictEqual(look(b).inputLocked, true, `${where}: 실행 중인데 입력창이 열려 있다`);
        assert.strictEqual(look(b).stopActive, true, `${where}: 중지 버튼이 죽어 있다`);

        // ② 나머지를 live로 — 끝까지 가도 같아야 한다.
        [...TURN.slice(k), COMPLETE].forEach(([type, payload]) => {
            a.send(type, payload);
            b.send(type, payload);
        });
        assertScenarioRendered(b);
        assert.deepStrictEqual(look(b), look(a), `${where}: 턴이 끝난 뒤 화면이 다르다`);
    }
});

/** 5분 전에 시작한 턴의 사본. `skew` = 확장 시계가 화면 시계보다 앞선 정도(ms). */
function fiveMinuteTurn(skew = 0) {
    const buf = makeBuffer(T0 + skew);                // 턴은 (화면 시계로) T0에 시작했다
    buf.recordUser('오래 걸리는 작업', 'agent');
    buf.record({ type: 'agent_activity', payload: { event: 'start', agent_id: 'a1', name: '조사' } });
    buf.record({ type: 'tool_call_update',
        payload: { call_id: 'x', tool_name: 'Bash', arguments: { command: 'make' }, duration: 9 } });
    buf.record(approval('r1', { timeout_seconds: 600 }));
    return buf.at(T0 + skew + 5 * 60 * 1000).snapshot();   // 탭은 5분 뒤에 열린다
}

test('열린 턴: 진행 패널이 실제 시작 시각부터 센다', () => {
    const b = openTab(T0 + 5 * 60 * 1000);
    b.send('transcript_replay', fiveMinuteTurn());

    assert.strictEqual(b.$('#progress-panel [data-role="elapsed"]').textContent, '5:00',
        '0초부터 다시 세면 안 된다');
    assert.strictEqual(b.$('#agents-panel .ag-time').textContent, '5:00');
    assert.strictEqual(b.$('#agents-count').textContent, '(1 실행 중)');
});

for (const [label, skew] of [['90초 빠르다', 90_000], ['150초 느리다', -150_000]]) {
    test(`확장 호스트의 시계가 화면보다 ${label} — 경과 시간과 남은 시간이 그대로다`, () => {
        // Remote-SSH에서는 확장 호스트와 화면이 다른 머신이다. 시각을 그대로 주고받으면
        // 어긋난 만큼 틀어진다(음수 경과 시간 "-2:-30", 120초짜리 요청에 남은 시간 210초).
        const b = openTab(T0 + 5 * 60 * 1000);
        b.send('transcript_replay', fiveMinuteTurn(skew));

        assert.strictEqual(b.$('#progress-panel [data-role="elapsed"]').textContent, '5:00');
        assert.strictEqual(b.$('#agents-panel .ag-time').textContent, '5:00');
        const cd = b.$('.approval-countdown');
        assert.strictEqual(Number(cd.dataset.deadline), T0 + 600 * 1000);
        assert.match(cd.textContent, /300초/, '10분짜리 요청이 5분 전에 왔다 — 남은 것은 5분이다');
    });
}

test('열린 턴: 재생 뒤에 끊기면 live와 똑같이 마감된다 — 중단 안내는 한 줄', () => {
    const buf = makeBuffer();
    buf.recordUser('빌드 돌려줘', 'agent');
    buf.record({ type: 'tool_call_start',
        payload: { call_id: 'b1', tool_name: 'Bash', arguments: { command: 'make' } } });

    const b = openTab();
    b.send('transcript_replay', buf.snapshot());
    assert.strictEqual(count(b, '.tool-card.running'), 1, '전제 — 도구가 도는 중이다');

    b.send('connection_state', DISCONNECTED);
    assert.strictEqual(count(b, '.tool-card.running'), 0);
    assert.strictEqual(count(b, '.tool-card.failed'), 1);
    assert.strictEqual(b.$('#prompt-input').disabled, false);
    const notices = texts(b, '.message.status').filter((t) => /중단되었습니다/.test(t));
    assert.strictEqual(notices.length, 1);
});

test('열린 턴: 채팅 모드로 보낸 턴은 진행 패널을 띄우지 않는다', () => {
    // 기준은 **보낼 때의 모드**다. 다시 연 탭의 현재 모드(기본 agent)를 보면 패널이 뜬다.
    const buf = makeBuffer();
    buf.recordUser('그냥 질문', 'chat');
    buf.record({ type: 'agent_text', payload: { text: '답', block_id: 1, delta: true, channel: 'answer' } });

    const b = openTab();
    b.send('transcript_replay', buf.snapshot());
    assert.strictEqual(b.$('#progress-section').classList.contains('visible'), false);
    assert.strictEqual(b.$('#prompt-input').disabled, true);
});

test('열린 턴: 거절된 둘째 입력은 턴을 다시 시작하지 않는다', () => {
    const buf = makeBuffer(T0);
    buf.recordUser('첫 질문', 'agent');
    buf.record({ type: 'tool_call_update',
        payload: { call_id: 'x', tool_name: 'Read', arguments: {}, duration: 1 } });
    buf.recordUser('성급한 둘째 입력', 'agent');
    buf.record({ type: 'error', payload: { code: 'busy', message: '이미 실행 중입니다' } });

    const b = openTab(T0 + 60 * 1000);
    b.send('transcript_replay', buf.at(T0 + 60 * 1000).snapshot());
    assert.strictEqual(count(b, '.message.user'), 2);
    assert.strictEqual(b.$('#progress-panel [data-role="elapsed"]').textContent, '1:00');
    // 패널을 다시 시작하면 그때까지 센 호출 수가 0으로 돌아간다.
    const metrics = Object.fromEntries(b.$$('#progress-panel .metric-card').map((card) => [
        card.querySelector('.m-label').textContent,
        card.querySelector('.m-value').textContent,
    ]));
    assert.strictEqual(metrics['도구'], '1', '둘째 입력이 패널을 초기화했다');
});

// ── 응답 요청 ──

const approval = (id, extra = {}) => ({
    type: 'approval_request',
    payload: { request_id: id, title: '구현 진입 승인', summary: '계획', timeout_seconds: 120, ...extra },
});

test('끝난 턴의 승인 카드는 닫힌 채로 재생된다', () => {
    const buf = makeBuffer();
    buf.recordUser('질문', 'agent');
    buf.record(approval('r1'));
    buf.resolveRequest('r1', { decision: 'approve', feedback: null });
    buf.record(approval('r2'));                        // 답하지 않은 채 턴이 끝났다
    buf.record({ type: 'agent_complete', payload: {} });

    const b = openTab();
    b.send('transcript_replay', buf.snapshot());

    const cards = b.$$('.approval-card');
    assert.strictEqual(cards.length, 2);
    for (const card of cards) {
        assert.ok(card.classList.contains('resolved'), '카운트다운이 계속 돌면 안 된다');
        const live = Array.from(card.querySelectorAll('button')).filter((btn) => !btn.disabled);
        assert.strictEqual(live.length, 0, '끝난 턴의 버튼이 살아 있다');
    }
    assert.match(cards[0].textContent, /승인/);
    assert.match(cards[1].querySelector('.approval-countdown').textContent, /응답 없이 종료/);
});

test('열린 턴의 대기 중 승인 카드는 살아 있고, 마감은 요청이 온 시각 기준이다', () => {
    const buf = makeBuffer(T0);                       // 요청은 T0에 왔다
    buf.recordUser('질문', 'agent');
    buf.record(approval('r1'));
    buf.resolveRequest('r1', { decision: 'reject', feedback: null });
    buf.record(approval('r2'));                        // 아직 기다리는 중

    const b = openTab(T0 + 50 * 1000);                // 탭은 50초 뒤에 열렸다
    b.send('transcript_replay', buf.at(T0 + 50 * 1000).snapshot());

    const [answered, waiting] = b.$$('.approval-card');
    assert.ok(answered.classList.contains('resolved'));
    assert.ok(!waiting.classList.contains('resolved'), '기다리는 요청을 닫으면 답할 수 없다');
    const live = Array.from(waiting.querySelectorAll('button')).filter((btn) => !btn.disabled);
    assert.strictEqual(live.length, 3);
    assert.strictEqual(
        Number(waiting.querySelector('.approval-countdown').dataset.deadline),
        T0 + 120 * 1000,
        '그리는 시각을 기준으로 잡으면 카운트다운이 처음부터 다시 돈다');
    assert.match(waiting.querySelector('.approval-countdown').textContent, /70초/,
        '첫 문구부터 남은 시간이어야 한다 — 1초 동안 "120초"를 보이면 안 된다');

    // 살아 있는 카드는 실제로 답을 보낸다.
    waiting.querySelector('button[data-decision="approve"]').click();
    const sent = b.posted.filter((m) => m.type === 'approval_response');
    assert.deepStrictEqual(sent.map((m) => m.payload.id), ['r2']);
});

test('live 요청의 마감은 종전대로 이 화면이 받은 시각 기준이다', () => {
    const a = openTab(T0);
    say(a, '질문');
    // 확장이 무엇을 얹어 보내든 live는 화면의 시계만 쓴다(예전 확장이 싣던 received_at 포함).
    a.send('approval_request', { request_id: 'r1', timeout_seconds: 30, received_at: T0 - 999_000 });
    assert.strictEqual(
        Number(a.$('.approval-countdown').dataset.deadline), T0 + 30 * 1000);
    assert.match(a.$('.approval-countdown').textContent, /30초/);
});

test('끝난 턴의 카드에 나중에 답했으면, 재생한 카드도 답한 상태다', () => {
    // 끝난 턴의 재생 직후에 카드를 닫으면, 그 뒤의 항목으로 기록된 답이 반영되지 않는다.
    const a = openTab();
    const buf = makeBuffer();
    say(a, '첫 질문'); buf.recordUser('첫 질문', 'agent');
    a.send('approval_request', approval('r1').payload); buf.record(approval('r1'));
    a.send('agent_complete', { response: '' }); buf.record({ type: 'agent_complete', payload: { response: '' } });
    say(a, '둘째 질문'); buf.recordUser('둘째 질문', 'agent');
    // 사용자가 앞 턴의 카드에 이제야 답한다.
    a.$('.approval-card button[data-decision="approve"]').click();
    a.send('approval_ack', { id: 'r1', ok: true });
    buf.resolveRequest('r1', { decision: 'approve', feedback: null });

    const b = openTab();
    b.send('transcript_replay', buf.snapshot());
    assert.match(b.$('.approval-card').textContent, /✅ 승인/);
    assert.ok(!/응답 없이 종료/.test(b.$('.approval-card').textContent));
    assert.strictEqual(b.$('.approval-card .approval-decision').textContent,
        a.$('.approval-card .approval-decision').textContent);
});

test('끊긴 상태에서 보낸 입력: 다시 연 탭에 없던 중단 안내가 생기지 않는다', () => {
    const a = openTab();
    const buf = makeBuffer();
    a.send('connection_state', DISCONNECTED);
    say(a, '끊긴 채 보낸 질문'); buf.recordUser('끊긴 채 보낸 질문', 'agent');
    // 다음 접속 시도가 바로 성공한다 — 끊김 통지 없이 새 세션이 온다.
    a.send('connection_state', CONNECTED);
    a.send('session_init', { apps: [] }); buf.noteSessionInit();

    const b = openTab();
    b.send('transcript_replay', buf.snapshot());
    assert.deepStrictEqual(texts(b, '.message.status'), texts(a, '.message.status'));
    assert.deepStrictEqual(texts(b, '.message.user'), ['끊긴 채 보낸 질문']);
    assert.strictEqual(b.$('#prompt-input').disabled, false);
});

// ── 재생이 뺏으면 안 되는 것 ──

test('재생은 입력창 포커스를 가져가지 않는다', () => {
    const buf = makeBuffer();
    for (const q of ['하나', '둘', '셋']) {
        buf.recordUser(q, 'agent');
        buf.record({ type: 'agent_complete', payload: { response: '답' } });
    }
    const b = openTab();
    b.send('transcript_replay', buf.snapshot());
    assert.strictEqual(count(b, '.message.user'), 3, '전제 — 재생은 됐다');
    assert.notStrictEqual(b.document.activeElement, b.$('#prompt-input'));
});

test('live에서는 턴이 끝나면 입력창에 포커스가 간다 — 재생 분기가 live를 바꾸지 않았다', () => {
    const a = openTab();
    say(a, '질문');
    a.send('agent_complete', { response: '답' });
    assert.strictEqual(a.document.activeElement, a.$('#prompt-input'));
});

// ── 모드 ──

test('사용자가 모드를 고르면 확장에 알린다', () => {
    const a = openTab();
    a.$('.mode-btn[data-mode="chat"]').click();
    // posted의 객체는 jsdom 쪽 realm에서 만들어졌다 — 값만 꺼내 비교한다.
    assert.deepStrictEqual(
        a.posted.filter((m) => m.type === 'mode_changed').map((m) => m.mode), ['chat']);
});

test('session_init이 모드를 다시 적용해도 확장에 알리지 않는다', () => {
    // 알리면 새로 연 탭의 기본값(agent)이 확장이 기억한 사용자의 선택을 덮는다.
    const a = openTab();
    a.send('session_init', { apps: [] });
    assert.strictEqual(a.posted.filter((m) => m.type === 'mode_changed').length, 0);
});

test('mode_sync를 받으면 그 모드로 바뀐다', () => {
    const b = openTab();
    b.send('mode_sync', { mode: 'chat' });
    assert.ok(b.$('.mode-btn[data-mode="chat"]').classList.contains('active'));
    say(b, '질문');
    assert.strictEqual(b.posted.find((m) => m.type === 'user_message').mode, 'chat');
});

// ── 실행 중 추가 지시 (설계 docs/design/mid-turn-steering.html §08) ──

const STEER_INIT = { apps: [], config: { steer: true, steer_limits: { max_chars: 8000, max_per_turn: 10 } } };

/** 광고하는 서버에 붙은 탭. 입력창이 열려 있으므로 `say`가 턴 도중에는 추가 지시가 된다. */
function openSteerTab(now = T0) {
    const h = loadChat({ realProgress: true });
    opened.push(h);
    h.window.Date.now = () => now;
    h.send('session_init', STEER_INIT);
    h.send('connection_state', CONNECTED);
    return h;
}

/**
 * 한 턴의 메시지 열 — 추가 지시는 webview 조작(`say`)이라 메시지가 아니다. 그래서 열을 함수로 두고, 탭에는 조작으로,
 * 버퍼에는 `recordSteer`로 같은 자리에 넣는다. id는 live 탭이 만든 것을 버퍼에 그대로 쓴다(확장이 그렇게 한다).
 */
function steerScenario() {
    const id = { a: null, b: null };
    return [
        ['msg', 'agent_text', { text: '먼저 전체를 봅니다', block_id: 1, delta: false, channel: 'answer', is_final: false }],
        ['steer', 'a', '보안 이슈만 추려 줘'],
        ['msg', 'steer_status', () => ({ id: id.a, state: 'accepted' })],
        ['msg', 'tool_call_start', { call_id: 'c1', tool_name: 'Read', arguments: { file_path: '/src/a.ts' } }],
        ['msg', 'steer_status', () => ({ id: id.a, state: 'queued' })],
        ['msg', 'tool_call_update', { call_id: 'c1', tool_name: 'Read', arguments: { file_path: '/src/a.ts' }, ok: true, duration: 0.4 }],
        ['msg', 'steer_status', () => ({ id: id.a, state: 'started' })],
        ['msg', 'agent_text', { text: '보안 항목만 정리합니다', block_id: 2, delta: false, channel: 'answer', is_final: false }],
        ['steer', 'b', '그리고 한국어로'],
        ['msg', 'steer_status', () => ({ id: id.b, state: 'rejected', reason: 'turn_ending' })],
        ['msg', 'steer_status', () => ({ id: id.a, state: 'completed' })],
    ].map((row) => ({ row, id }));
}
const STEER_COMPLETE = (id) => ['agent_complete', { response: '보안 항목만 정리합니다', steers: [{ id: id.a, state: 'completed' }] }];

/** 열의 한 줄을 탭(live)과 버퍼에 적용한다. */
function applySteerRow({ row, id }, tab, buf) {
    const [kind, a, b] = row;
    if (kind === 'steer') {
        if (tab) {
            say(tab, b);
            id[a] = tab.posted.filter((m) => m.type === 'user_steer').pop().id;
        }
        if (buf) buf.recordSteer(b, id[a]);
        return;
    }
    const payload = typeof b === 'function' ? b() : b;
    if (tab) tab.send(a, payload);
    if (buf) buf.record({ type: a, payload });
}

function assertSteerRendered(h) {
    assert.deepStrictEqual(h.errors, [], '렌더 도중 예외가 났다');
    assert.strictEqual(count(h, '.message.user'), 1, '추가 지시가 말풍선을 만들면 안 된다');
    assert.strictEqual(count(h, '.steer-seg'), 2);
    assert.deepStrictEqual(texts(h, '.steer-seg .steer-text'), ['보안 이슈만 추려 줘', '그리고 한국어로']);
    assert.deepStrictEqual(texts(h, '.steer-seg .steer-state'), ['전달됨', '다음 메시지로 보냄']);
    assert.deepStrictEqual(
        h.$$('.agent-timeline > *').map((e) => e.className.split(' ')[0]),
        ['agent-seg', 'steer-seg', 'tool-card', 'agent-seg', 'steer-seg'], '타임라인 순서가 다르다');
}

test('추가 지시가 있는 끝난 턴: 리플레이한 화면이 live와 같다', () => {
    const a = openSteerTab();
    say(a, '리뷰해 줘');
    const rows = steerScenario();
    const buf = makeBuffer();
    buf.recordUser('리뷰해 줘', 'agent');
    rows.forEach((r) => applySteerRow(r, a, buf));          // 같은 id로 탭과 버퍼에
    const id = rows[0].id;
    a.send(...STEER_COMPLETE(id));
    buf.record({ type: STEER_COMPLETE(id)[0], payload: STEER_COMPLETE(id)[1] });
    assertSteerRendered(a);
    assert.strictEqual(buf.snapshot().open, null, '전제 — 턴이 닫혀 있어야 한다');

    const b = openSteerTab();
    b.send('transcript_replay', buf.snapshot());
    assertSteerRendered(b);
    assert.deepStrictEqual(look(b), look(a));
});

test('추가 지시가 있는 열린 턴: 어디서 잘라도 이어 붙인 화면이 live와 같다 — 입력창은 열려 있고 라벨은 "추가 지시"', () => {
    const rows = steerScenario();
    for (let k = 0; k <= rows.length; k += 1) {
        const where = `k=${k} (${k === 0 ? '질문 직후' : rows[k - 1].row[1]} 뒤에서 자름)`;
        const a = openSteerTab();
        say(a, '리뷰해 줘');
        const buf = makeBuffer();
        buf.recordUser('리뷰해 줘', 'agent');
        rows.slice(0, k).forEach((r) => applySteerRow(r, a, buf));
        const snap = buf.snapshot();
        assert.ok(snap.open, `${where}: 전제 — 턴이 열려 있어야 한다`);

        const b = openSteerTab();
        b.send('transcript_replay', snap);
        assert.deepStrictEqual(b.errors, [], `${where}: 재생 도중 예외`);
        assert.deepStrictEqual(look(b), look(a), `${where}: 이어 붙는 자리에서 화면이 다르다`);
        assert.strictEqual(look(b).inputLocked, false, `${where}: 광고한 서버인데 입력창이 잠겼다`);
        assert.strictEqual(look(b).sendLabel, '추가 지시', `${where}: 전송 버튼 라벨`);

        const id = rows[0].id;
        rows.slice(k).forEach((r) => {
            // 재생 뒤는 둘 다 live — 추가 지시는 A에서 조작으로 만들고 B에는 같은 id로 같은 조작을 흉내 낸다(확장이 둘에
            // 같은 기록을 보내는 것과 같다). 여기서는 B도 실제 조작으로 보내되 id만 A의 것으로 맞춘다.
            if (r.row[0] === 'steer') {
                say(a, r.row[2]);
                id[r.row[1]] = a.posted.filter((m) => m.type === 'user_steer').pop().id;
                say(b, r.row[2]);
                const segB = b.$$('.steer-seg').pop();
                segB.dataset.steerId = id[r.row[1]];
            } else {
                const payload = typeof r.row[2] === 'function' ? r.row[2]() : r.row[2];
                a.send(r.row[1], payload);
                b.send(r.row[1], payload);
            }
        });
        a.send(...STEER_COMPLETE(id));
        b.send(...STEER_COMPLETE(id));
        assertSteerRendered(a);
        assertSteerRendered(b);
        assert.deepStrictEqual(look(b), look(a), `${where}: 끝까지 간 뒤 화면이 다르다`);
    }
});
