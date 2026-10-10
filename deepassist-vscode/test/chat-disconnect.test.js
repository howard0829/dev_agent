/*
 * 연결이 끊기면 진행 중 UI를 **여기서 확정한다** — 회귀 고정.
 *
 * 배경(2026-08-27, 사내 HCP 환경): 서버는 WS가 끊기면 `handler.py`의 finally에서 실행
 * 태스크를 취소한다. 그 턴의 `agent_complete`·`tool_call_update`는 영원히 오지 않는다.
 * 예전에는 webview가 끊김에 아무 반응도 하지 않아, 사용자 PC에서 이미 끝난 도구의 카드가
 * 계속 돌고 입력창이 잠긴 채 남았다("도구 호출을 완료했는데도 핑이 도는 아이콘").
 *
 * ⚠ 재연결의 `session_init`을 기다리는 것으로 대신하지 말 것 — 재연결은 몇 분 뒤일 수도,
 *   영영 아닐 수도 있다. 그리고 session_init은 도구 카드를 건드리지 않는다.
 *
 * 실행: npm test  (node --test · jsdom)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadChat } = require('./helpers/chat-dom');

/** 프롬프트 전송 → 도구 실행 중 상태까지 만든다. */
function startTurnWithTool(h, callId = 'c1') {
    h.send('session_init', { apps: [] });
    h.$('#prompt-input').value = '빌드 돌려줘';
    h.$('#send-btn').click();
    h.send('tool_call_start', { call_id: callId, tool_name: 'Bash', arguments: { command: 'make' } });
}

const running = (h) => h.$$('.tool-card.running').length;
const statusLines = (h) => h.$$('.message.status').map((e) => e.textContent);

test('실행 중 끊기면 도구 카드·진행 패널·입력창이 모두 마감된다', () => {
    const h = loadChat();
    startTurnWithTool(h);
    assert.equal(running(h), 1, '전제: 도구 카드가 돌고 있어야 한다');

    h.send('connection_state', { connected: false, lastError: 'proxy idle timeout' });

    assert.equal(running(h), 0, '끊긴 뒤에도 도는 도구 카드가 남았다');
    assert.equal(h.$$('.tool-card.failed').length, 1, '중단된 도구는 실패로 확정돼야 한다');
    assert.equal(h.$('#prompt-input').disabled, false, '입력창이 잠긴 채 남으면 복구 수단이 없다');
    assert.equal(h.$('#stop-btn').classList.contains('active'), false);
    assert.ok(h.trackerCalls.includes('hide'), '진행 패널이 계속 표시된다');
    assert.ok(h.trackerCalls.includes('agents:hide'), '서브에이전트 패널이 계속 표시된다');
    assert.ok(statusLines(h).some((t) => t.includes('중단')),
        '무슨 일이 일어났는지 사용자에게 알려야 한다');
    assert.deepEqual(h.errors, [], `webview 예외: ${h.errors.join(' | ')}`);
});

test('유휴 상태의 끊김에는 아무 표시도 하지 않는다', () => {
    const h = loadChat();
    h.send('session_init', { apps: [] });
    const before = statusLines(h).length;

    h.send('connection_state', { connected: false, lastError: '서버 종료' });

    assert.equal(statusLines(h).length, before,
        '돌지도 않은 턴에 대해 "중단됨"을 띄우면 거짓 알림이다');
    assert.equal(h.$('#prompt-input').disabled, false);
});

test('중단 확정은 멱등 — 재연결·지각 agent_complete가 겹쳐도 깨지지 않는다', () => {
    const h = loadChat();
    startTurnWithTool(h);
    h.send('connection_state', { connected: false });
    h.send('connection_state', { connected: false });        // 재연결 시도 중 반복 통지
    const afterRepeat = statusLines(h).length;

    h.send('connection_state', { connected: true });
    h.send('session_init', { apps: [] });
    h.send('agent_complete', {});                            // 서버가 뒤늦게 보낸 경우

    assert.equal(statusLines(h).length, afterRepeat,
        '끊김 통지가 반복될 때마다 배너가 쌓이면 안 된다');
    assert.equal(running(h), 0);
    assert.equal(h.$('#prompt-input').disabled, false);
    assert.deepEqual(h.errors, [], `webview 예외: ${h.errors.join(' | ')}`);
});

test('새로고침(세션 리셋) 직후의 끊김에는 가짜 "중단됨"이 뜨지 않는다', () => {
    // 새로고침은 `clearMessages()` → `restoreIdleState()`로 턴을 이미 끝낸다. 그 뒤 이어지는
    // 재연결 통지에 반응하면, 사용자가 스스로 지운 대화에 대고 중단 배너를 띄우게 된다.
    const h = loadChat();
    startTurnWithTool(h);
    h.$('#reset-chat-btn').click();                 // 새로고침 = 대화 비우기 + 서버 세션 리셋
    h.send('connection_state', { connected: false });   // manualReconnect가 유발하는 끊김 통지

    assert.equal(statusLines(h).length, 0, '새로고침 후에는 어떤 상태 줄도 남으면 안 된다');
    assert.equal(h.$('#prompt-input').disabled, false);
    assert.deepEqual(h.errors, [], `webview 예외: ${h.errors.join(' | ')}`);
});

test('대기 중이던 승인 카드도 함께 잠긴다', () => {
    // 죽은 턴에 대고 "허용"을 누를 수 있으면, 그 응답은 아무 데도 도달하지 않는다 —
    // 도는 스피너와 똑같이 "아직 유효하다"는 거짓 신호다.
    const h = loadChat();
    startTurnWithTool(h);
    h.send('approval_request', {
        request_id: 'a1', title: 'Implementation 진입 승인', summary: '빌드 정리',
        plan: ['clean', 'build'], estimated_files: ['a.ts'],
    });
    const buttons = () => h.$$('.approval-actions button');
    assert.ok(buttons().length > 0, '전제: 승인 카드 버튼이 있어야 한다');
    assert.ok(buttons().some((b) => !b.disabled), '전제: 누를 수 있는 상태여야 한다');

    h.send('connection_state', { connected: false });

    assert.ok(buttons().every((b) => b.disabled), '끊긴 뒤에도 누를 수 있는 승인 버튼이 남았다');
    assert.ok(statusLines(h).some((t) => t.includes('승인')), '무효가 된 사실을 알려야 한다');
    // ⚠ 카운트다운이 계속 돌면 "N초 뒤 자동 승인"이라는 일어나지 않을 일을 약속한다.
    //   (그리고 이 테스트 프로세스도 tick 루프 때문에 끝나지 않는다 — 실제로 겪었다.)
    const card = h.$('.approval-card');
    assert.ok(card.classList.contains('resolved'), '카운트다운 tick이 멈추지 않았다');
    assert.match(h.$('.approval-countdown').textContent, /무효/);
    assert.deepEqual(h.errors, [], `webview 예외: ${h.errors.join(' | ')}`);
});

/*
 * ── 끊김 시점에 **이미 예약돼 있던** 카운트다운 tick ────────────────────────────
 *
 * 위 두 테스트는 끊김 직후를 동기적으로 본다. 그런데 tick은 1초 간격으로 예약돼 있으므로
 * 끊긴 뒤에도 **한 번 더 발화**한다. 그 한 번이 무엇을 쓰는지가 실제 사용자가 보는 화면이다.
 *
 * main.js는 jsdom window 컨텍스트에서 평가되고 `setTimeout`을 호출 시점에 window에서
 * 찾으므로, 카드를 만들기 **전에** 갈아끼우면 예약을 통째로 붙잡아 테스트가 직접 발화시킬 수
 * 있다(실제 1초를 기다리지 않으므로 흔들리지 않고, 발화하지 않은 tick이 프로세스를 붙잡지도
 * 않는다).
 */
function captureTimers(h) {
    const real = h.window.setTimeout;
    const queued = [];
    h.window.setTimeout = (fn) => { queued.push(fn); return queued.length; };
    return {
        /** 지금까지 예약된 콜백을 전부 발화한다(그 안에서 새로 예약된 것은 다음 회차로 남는다). */
        flush() { queued.splice(0).forEach((fn) => fn()); },
        /** 아직 발화하지 않고 남은 예약 수 — 재예약이 멎었는지 보는 데 쓴다. */
        pending() { return queued.length; },
        restore() { h.window.setTimeout = real; },
    };
}

test('끊긴 뒤 발화하는 승인 카운트다운 tick이 "무효"를 덮지 않는다', () => {
    // 덮으면 화면은 "N초 무응답 시 자동 승인"으로 되돌아간다 — 죽은 연결에서 절대 일어나지
    // 않을 일을, 버튼은 비활성인 채로 영구히 약속하게 된다.
    const h = loadChat();
    startTurnWithTool(h);
    const timers = captureTimers(h);
    try {
        h.send('approval_request', {
            request_id: 'a1', title: 'Implementation 진입 승인', summary: '빌드 정리',
            plan: ['clean'], estimated_files: ['a.ts'], timeout_seconds: 120,
        });
        assert.ok(timers.pending() > 0, '전제: 카운트다운 tick이 예약돼 있어야 한다');

        h.send('connection_state', { connected: false });
        assert.match(h.$('.approval-countdown').textContent, /무효/, '전제: 끊김 직후 문구');

        timers.flush();                 // ← 끊김 시점에 이미 예약돼 있던 tick 1회
        assert.match(h.$('.approval-countdown').textContent, /무효/,
            '예약돼 있던 tick이 "무효"를 덮고 자동 승인을 다시 약속했다');
        assert.equal(timers.pending(), 0, '잠긴 카드가 tick을 다시 예약했다');
        assert.deepEqual(h.errors, [], `webview 예외: ${h.errors.join(' | ')}`);
    } finally { timers.restore(); }
});

test('끊긴 뒤 발화하는 질문 카운트다운 tick도 "무효"를 덮지 않는다', () => {
    // 승인 카드와 질문 카드는 tick이 각각 따로 있다 — 한쪽만 고치면 다른 쪽이 그대로 남는다.
    const h = loadChat();
    startTurnWithTool(h);
    const timers = captureTimers(h);
    try {
        h.send('clarification_request', {
            request_id: 'q1', question: '어느 브랜치에 올릴까요?', timeout_seconds: 180,
        });
        assert.ok(timers.pending() > 0, '전제: 카운트다운 tick이 예약돼 있어야 한다');

        h.send('connection_state', { connected: false });
        assert.match(h.$('.clarification-countdown').textContent, /무효/, '전제: 끊김 직후 문구');

        timers.flush();
        assert.match(h.$('.clarification-countdown').textContent, /무효/,
            '예약돼 있던 tick이 "무효"를 덮고 가정 후 진행을 다시 약속했다');
        assert.equal(timers.pending(), 0, '잠긴 카드가 tick을 다시 예약했다');
        assert.deepEqual(h.errors, [], `webview 예외: ${h.errors.join(' | ')}`);
    } finally { timers.restore(); }
});

test('연결이 살아 있으면 카운트다운은 종전대로 갱신되고 계속 예약된다', () => {
    // 반대 방향 오탐 — 종료 조건을 앞으로 옮긴 것이 정상 카운트다운까지 멈추면 안 된다.
    const h = loadChat();
    startTurnWithTool(h);
    const timers = captureTimers(h);
    try {
        h.send('approval_request', {
            request_id: 'a2', title: '승인', summary: '요약',
            plan: ['x'], estimated_files: [], timeout_seconds: 120,
        });
        timers.flush();
        assert.match(h.$('.approval-countdown').textContent, /무응답 시 자동 승인/,
            '살아 있는 카드의 카운트다운이 갱신되지 않았다');
        assert.equal(timers.pending(), 1, '다음 tick이 다시 예약되지 않았다');
        assert.deepEqual(h.errors, [], `webview 예외: ${h.errors.join(' | ')}`);
    } finally { timers.restore(); }
});

// ── 끊긴 동안의 입력 (세션 기록 설계 D15) ──
// 예전엔 끊긴 동안 보낸 메시지가 말풍선만 그리고 입력창을 비운 뒤 확장에서 "연결 안 됨"으로
// 버려졌다 — 화면은 실행 중으로 잠기고 글은 사라졌다. 이어가기 목적에서는 작업 유실이다.
test('끊긴 동안에는 보내지 않고 입력을 보존한다 — 연결되면 그대로 보낸다', () => {
    const h = loadChat();
    h.send('session_init', { apps: [] });
    h.send('connection_state', { connected: false, hasEverConnected: true, reconnectAttempt: 1 });
    h.$('#prompt-input').value = '이어서 해 줘';
    h.$('#send-btn').click();
    assert.ok(!h.posted.some((m) => m.type === 'user_message'), '서버가 모를 메시지를 내보내지 않는다');
    assert.equal(h.$('#prompt-input').value, '이어서 해 줘', '쓴 글을 지우지 않는다');
    assert.equal(h.$$('.message.user').length, 0, '말풍선을 그리지 않는다 — 실행 중으로 잠기지 않는다');
    assert.ok(h.$('#connection-status').classList.contains('nudge'), '왜 안 보내졌는지 연결 표시로 알린다');

    h.send('connection_state', { connected: true });
    h.$('#send-btn').click();
    assert.ok(h.posted.some((m) => m.type === 'user_message' && m.prompt === '이어서 해 줘'));
});
