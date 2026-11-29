/*
 * Transcript 버퍼 계약 — 무엇을 기록하고, 턴을 어디서 끊고, 무엇을 합치는가.
 * 설계: docs/design/chat-surface-placement.html §05
 *
 * 여기서 고정하는 것은 **버퍼 혼자의 규칙**이다. "그 규칙대로 재생한 화면이 live와 같은가"는
 * webview까지 붙여야 보이므로 `chat-replay.test.js`가 맡는다.
 *
 * 실행: npm test  (node --test · 확장 호스트 불필요)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');

const { TranscriptBuffer, requestIdOf } = loadTs('providers/transcript-buffer.ts').mod;

/** 시계를 손으로 돌리는 버퍼. */
function make(opts = {}) {
    const clock = { t: 1000 };
    const logs = [];
    const buf = new TranscriptBuffer({
        now: () => clock.t, log: (m) => logs.push(m), ...opts,
    });
    return { buf, clock, logs };
}

const types = (entries) => entries.map((e) => (e.kind === 'msg' ? e.type : e.kind));
const text = (bid, t, extra = {}) => ({
    type: 'agent_text',
    payload: { text: t, block_id: bid, delta: true, channel: 'answer', is_final: false, ...extra },
});

// ── 턴 경계 ──

test('user_message가 턴을 열고 agent_complete가 닫는다', () => {
    const { buf } = make();
    assert.strictEqual(buf.hasOpenTurn(), false);
    buf.recordUser('질문', 'agent');
    assert.strictEqual(buf.hasOpenTurn(), true);
    buf.record(text(1, '답'));
    buf.record({ type: 'agent_complete', payload: { response: '답' } });
    assert.strictEqual(buf.hasOpenTurn(), false);

    const snap = buf.snapshot();
    assert.strictEqual(snap.open, null);
    assert.deepStrictEqual(types(snap.history), ['user', 'agent_text', 'agent_complete']);
});

test('열린 턴은 history가 아니라 open으로 나간다 — 시작한 지 얼마나 됐는지와 함께', () => {
    const { buf, clock } = make();
    clock.t = 5000;
    buf.recordUser('질문', 'agent');
    clock.t = 6000;
    buf.record(text(1, '답'));
    clock.t = 9000;

    const snap = buf.snapshot();
    assert.deepStrictEqual(snap.history, []);
    assert.strictEqual(snap.open.started_age, 4000);
    assert.deepStrictEqual(types(snap.open.entries), ['user', 'agent_text']);
    assert.strictEqual(snap.open.entries[1].age, 3000, '항목은 받은 지 얼마나 됐는지를 든다');
});

/** 확장 호스트와 webview는 다른 머신일 수 있다(Remote-SSH) — 시각을 보내면 경과 시간이 음수가 되고 카운트다운이 틀어진다. */
test('시각은 밖으로 나가지 않는다 — 나이만 나간다', () => {
    const { buf, clock } = make();
    buf.recordUser('끝난 질문', 'agent');
    buf.record({ type: 'approval_request', payload: { request_id: 'r1' } });
    buf.record({ type: 'agent_complete', payload: {} });
    buf.recordUser('도는 질문', 'agent');
    clock.t += 1234;

    const snap = buf.snapshot();
    const all = [...snap.history, ...snap.open.entries];
    assert.ok(all.length >= 4);
    for (const e of all) {
        assert.strictEqual(e.at, undefined, `${e.kind}: 시각이 나갔다`);
        assert.strictEqual(e.age, 1234);
    }
    assert.ok(!JSON.stringify(snap).includes('received_at'));
    assert.ok(!('started_at' in snap.open));
});

test('시계가 뒤로 가도 나이는 음수가 되지 않는다', () => {
    const { buf, clock } = make();
    clock.t = 5000;
    buf.recordUser('질문', 'agent');
    clock.t = 1000;
    const snap = buf.snapshot();
    assert.strictEqual(snap.open.started_age, 0);
    assert.strictEqual(snap.open.entries[0].age, 0);
});

test('끊기면 turn_interrupted를 남기고 닫는다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record({ type: 'tool_call_start', payload: { call_id: 'c1', tool_name: 'Bash' } });
    buf.noteDisconnected('서버 연결이 끊겼습니다');

    const snap = buf.snapshot();
    assert.strictEqual(snap.open, null);
    assert.deepStrictEqual(types(snap.history), ['user', 'tool_call_start', 'turn_interrupted']);
    assert.strictEqual(snap.history[2].reason, '서버 연결이 끊겼습니다');
});

/** 기동 직후 재연결 시도마다 connected=false가 온다 — 그때마다 표식이 쌓이면 안 된다. */
test('열린 턴이 없을 때의 끊김은 아무것도 남기지 않는다', () => {
    const { buf } = make();
    buf.noteDisconnected('서버 연결이 끊겼습니다');
    buf.noteDisconnected('서버 연결이 끊겼습니다');
    assert.deepStrictEqual(buf.snapshot().history, []);
});

/** 턴이 열린 채 여기까지 오는 것은 끊긴 상태에서 보낸 입력이다(서버로 나간 적 없음) — 표식을 남기면 다시 연 탭에만 중단 안내가 뜬다. */
test('턴이 열린 채 새 세션이 시작되면 그 턴을 닫는다 — 중단 표식 없이', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.noteSessionInit();
    assert.strictEqual(buf.hasOpenTurn(), false);
    assert.deepStrictEqual(types(buf.snapshot().history), ['user']);
});

test('끊긴 뒤의 새 세션은 표식을 하나만 남긴다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.noteDisconnected('서버 연결이 끊겼습니다');
    buf.noteSessionInit();
    assert.deepStrictEqual(types(buf.snapshot().history), ['user', 'turn_interrupted']);
});

test('열린 턴 중의 user_message는 새 턴을 열지 않는다', () => {
    const { buf } = make();
    buf.recordUser('첫 질문', 'agent');
    buf.record(text(1, '답'));
    buf.recordUser('거절될 입력', 'agent');
    buf.record({ type: 'agent_complete', payload: {} });

    const h = buf.snapshot().history;
    assert.deepStrictEqual(types(h), ['user', 'agent_text', 'user', 'agent_complete']);
    assert.strictEqual(new Set(h.map((e) => e.turn)).size, 1, '모두 같은 턴이어야 한다');
});

test('reset_chat은 열린 턴까지 전부 비운다', () => {
    const { buf } = make();
    buf.recordUser('끝난 질문', 'agent');
    buf.record({ type: 'agent_complete', payload: {} });
    buf.recordUser('도는 질문', 'agent');
    buf.record({ type: 'reset_chat', payload: {} });

    const snap = buf.snapshot();
    assert.deepStrictEqual(snap.history, []);
    assert.strictEqual(snap.open, null);
});

test('턴 밖에서 온 오류도 기록한다 — 탭이 닫힌 동안의 접속 실패가 사라지지 않게', () => {
    const { buf } = make();
    buf.record({ type: 'error', payload: { code: 'connect_failed', message: '접속 실패' } });
    assert.deepStrictEqual(types(buf.snapshot().history), ['error']);
});

// ── 분류 ──

test('스냅샷 계열과 일회성 회신은 기록하지 않는다', () => {
    const { buf, logs } = make();
    buf.recordUser('질문', 'agent');
    for (const type of ['session_init', 'connection_state', 'context_update', 'app_switched',
        'mode_sync', 'focus_input', 'input_result', 'approval_ack', 'clarification_ack']) {
        // session_init은 noteSessionInit()으로 따로 알린다
        buf.record({ type, payload: {} });
    }
    assert.deepStrictEqual(types(buf.snapshot().open.entries), ['user']);
    assert.deepStrictEqual(logs, [], '알려진 종류에 경고를 내면 안 된다');
});

/** 다중 대화 탭(multi-session-tabs.html §06) — 기록 패널 목록 · 탭 정보는 대화가 아니다. 기록하면 다시 연 탭이 옛 목록을 재생한다. */
test('대화가 아닌 메시지(입력 기록 · 탭 정보 · 기록 패널)는 기록하지 않고 경고도 내지 않는다', () => {
    const { buf, logs } = make();
    buf.recordUser('질문', 'agent');
    for (const type of ['prompt_history', 'tab_info', 'history_list', 'history_result', 'history_changed']) {
        buf.record({ type, payload: { items: [1] } });
    }
    assert.deepStrictEqual(types(buf.snapshot().open.entries), ['user']);
    buf.record({ type: 'agent_complete', payload: {} });
    assert.deepStrictEqual(types(buf.snapshot().history), ['user', 'agent_complete'], '다시 연 탭에 재생되지 않는다');
    assert.deepStrictEqual(logs, [], '분류표에 올라 있어야 한다');
});

test('분류표에 없는 메시지는 종류마다 한 번 경고하고 기록하지 않는다', () => {
    const { buf, logs } = make();
    buf.recordUser('질문', 'agent');
    buf.record({ type: 'brand_new_card', payload: {} });
    buf.record({ type: 'brand_new_card', payload: {} });
    assert.deepStrictEqual(types(buf.snapshot().open.entries), ['user']);
    assert.strictEqual(logs.length, 1, '같은 종류로 로그를 도배하지 않는다');
    assert.match(logs[0], /brand_new_card/);
});

test('패널 전용 메시지는 열린 턴 동안만 있고 닫히면 사라진다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record({ type: 'status_update', payload: { message: '⏳ LLM 응답 대기', ui_visible: false } });
    buf.record({ type: 'status_update', payload: { message: '✅ 완료', ui_visible: true } });
    buf.record({ type: 'phase_enter', payload: { phase: 'plan' } });
    buf.record({ type: 'agent_activity', payload: { event: 'start', agent_id: 'a1', name: 'x' } });

    const open = buf.snapshot().open.entries;
    assert.deepStrictEqual(types(open),
        ['user', 'status_update', 'status_update', 'phase_enter', 'agent_activity']);
    assert.deepStrictEqual(open.map((e) => !!e.panelOnly), [false, true, false, true, true]);

    buf.record({ type: 'agent_complete', payload: {} });
    assert.deepStrictEqual(types(buf.snapshot().history),
        ['user', 'status_update', 'agent_complete'],
        '화면에 남는 상태 줄만 살아남는다');
});

test('지금 상태를 말하는 status_update(transient)는 열린 턴 동안만 있고 끝난 턴의 기록에 남지 않는다', () => {
    const { buf } = make();
    buf.recordUser('병렬로 조사해 줘', 'agent');
    buf.record({ type: 'status_update', payload: { message: '서브에이전트 2개의 완료를 기다리는 중입니다…', transient: true } });
    buf.record({ type: 'status_update', payload: { message: 'LLM 요청이 실패해 자동으로 재시도하는 중입니다 (HTTP 529).' } });
    assert.deepStrictEqual(buf.snapshot().open.entries.map((e) => !!e.panelOnly), [false, true, false],
        '다시 연 탭의 상태 줄은 열린 턴의 이 항목으로 되살아난다');
    buf.record({ type: 'agent_complete', payload: {} });
    const kept = buf.snapshot().history.filter((e) => e.type === 'status_update').map((e) => e.payload.message);
    assert.deepStrictEqual(kept, ['LLM 요청이 실패해 자동으로 재시도하는 중입니다 (HTTP 529).'],
        '"기다리는 중"이 끝난 턴에 남으면 다시 연 탭에서 최종 답변 아래에 거짓으로 보인다(2026-11-10)');
});

test('숨은 status_update는 합치지 않는다 — 호출 횟수가 LLM 호출 수를 만든다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    for (let i = 0; i < 3; i += 1) {
        buf.record({ type: 'status_update', payload: { message: 'LLM 응답 대기', ui_visible: false } });
    }
    assert.strictEqual(buf.snapshot().open.entries.filter((e) => e.type === 'status_update').length, 3);
});

test('progress_update는 최신 1건만 둔다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record({ type: 'progress_update', payload: { phases: ['a'] } });
    buf.record({ type: 'progress_update', payload: { phases: ['a', 'b'] } });
    const got = buf.snapshot().open.entries.filter((e) => e.type === 'progress_update');
    assert.strictEqual(got.length, 1);
    assert.deepStrictEqual(got[0].payload.phases, ['a', 'b']);
});

/** 크기를 위한 정리다 — 남겨 둬도 재생 화면은 같아(뒤따르는 end가 패널에서 뺀다) chat-replay의 화면 비교로는 잡히지 않고 여기서만 고정된다. */
test('끝난 서브에이전트는 요약만 남는다 — 곧 지워질 항목을 들고 있지 않는다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record({ type: 'agent_activity', payload: { event: 'start', agent_id: 'a1', name: '조사' } });
    buf.record({ type: 'agent_activity', payload: { event: 'start', agent_id: 'a2', name: '검증' } });
    buf.record({ type: 'agent_activity', payload: { event: 'progress', agent_id: 'a1', tool_count: 3 } });
    buf.record({ type: 'agent_activity', payload: { event: 'end', agent_id: 'a1', duration: 4.2 } });

    const acts = buf.snapshot().open.entries.filter((e) => e.type === 'agent_activity');
    assert.deepStrictEqual(acts.map((e) => `${e.payload.agent_id}:${e.payload.event}`),
        ['a2:start', 'a1:end']);
    assert.strictEqual(acts[1].panelOnly, undefined, '종료 요약은 타임라인 항목이다');
});

// ── 델타 병합 ──

test('같은 블록의 델타는 한 항목으로 합친다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record(text(1, '안'));
    buf.record(text(1, '녕하'));
    buf.record(text(1, '세요'));

    const got = buf.snapshot().open.entries.filter((e) => e.type === 'agent_text');
    assert.strictEqual(got.length, 1);
    assert.strictEqual(got[0].payload.text, '안녕하세요');
    assert.strictEqual(got[0].payload.delta, false, '저장본은 언제나 완결 형태다');
});

test('완결본이 오면 누적본을 교체한다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record(text(1, '초안'));
    buf.record(text(1, '최종 답변', { delta: false }));
    const got = buf.snapshot().open.entries.filter((e) => e.type === 'agent_text');
    assert.strictEqual(got.length, 1);
    assert.strictEqual(got[0].payload.text, '최종 답변');
});

test('병합 항목은 첫 자리를 지킨다 — 사이에 도구가 끼어도', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record(text(1, '먼저 '));
    buf.record({ type: 'tool_call_start', payload: { call_id: 'c1', tool_name: 'Read' } });
    buf.record(text(1, '봅니다'));

    const e = buf.snapshot().open.entries;
    assert.deepStrictEqual(types(e), ['user', 'agent_text', 'tool_call_start']);
    assert.strictEqual(e[1].payload.text, '먼저 봅니다');
});

test('채널이 다르면 같은 block_id여도 다른 블록이다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record(text(1, '생각', { channel: 'reasoning' }));
    buf.record(text(1, '답', { channel: 'answer' }));
    assert.strictEqual(buf.snapshot().open.entries.filter((e) => e.type === 'agent_text').length, 2);
});

test('block_id가 없으면 합치지 않는다 — 구버전 서버', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record({ type: 'agent_text', payload: { text: '하나' } });
    buf.record({ type: 'agent_text', payload: { text: '둘', block_id: null } });
    const got = buf.snapshot().open.entries.filter((e) => e.type === 'agent_text');
    assert.deepStrictEqual(got.map((e) => e.payload.text), ['하나', '둘']);
});

/** webview는 빈 본문에 세그먼트를 만들지 않는다 — 버퍼가 자리를 잡으면 뒤에 온 본문이 도구 카드 앞으로 끌려가 live와 순서가 달라진다. */
test('빈 본문은 자리를 선점하지 않는다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record(text(1, ''));
    buf.record({ type: 'tool_call_start', payload: { call_id: 'c1', tool_name: 'Read' } });
    buf.record(text(1, '본문'));

    const e = buf.snapshot().open.entries;
    assert.deepStrictEqual(types(e), ['user', 'agent_text', 'tool_call_start', 'agent_text']);
    assert.strictEqual(e[3].payload.text, '본문');
});

/** 진행 패널은 is_final 메시지의 그 조각을 요약으로 읽는다 — 합치면 패널이 달라진다. */
test('is_final인 델타가 오면 그 블록은 병합을 멈춘다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record(text(1, '앞부분 '));
    buf.record(text(1, '마지막 조각', { is_final: true }));
    const got = buf.snapshot().open.entries.filter((e) => e.type === 'agent_text');
    assert.deepStrictEqual(got.map((e) => [e.payload.text, e.payload.delta]),
        [['앞부분 ', false], ['마지막 조각', true]]);
});

test('병합 범위는 턴이다 — 다음 턴의 같은 block_id는 새 항목이다', () => {
    const { buf } = make();
    buf.recordUser('첫 질문', 'agent');
    buf.record(text(1, '첫 답'));
    buf.record({ type: 'agent_complete', payload: {} });
    buf.recordUser('둘째 질문', 'agent');
    buf.record(text(1, '둘째 답'));

    const snap = buf.snapshot();
    assert.strictEqual(snap.history.find((e) => e.type === 'agent_text').payload.text, '첫 답');
    assert.strictEqual(snap.open.entries.find((e) => e.type === 'agent_text').payload.text, '둘째 답');
});

/** 이 성질이 "리플레이와 live가 겹치지도 빠지지도 않는다"의 근거다. */
test('스냅샷은 복사본이다 — 뒤에 온 델타가 이미 내준 값을 바꾸지 않는다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record(text(1, '여기까지'));
    const snap = buf.snapshot();
    buf.record(text(1, ' 그 뒤'));
    assert.strictEqual(snap.open.entries[1].payload.text, '여기까지');
    assert.strictEqual(buf.snapshot().open.entries[1].payload.text, '여기까지 그 뒤');
});

// ── diff ──

const diff = (file, body) => ({ type: 'modified_file_diff', payload: { file_path: file, diff: body } });

test('같은 파일의 diff는 마지막 하나만 둔다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record(diff('/a.ts', 'v1'));
    buf.record(diff('/b.ts', 'b1'));
    buf.record(diff('/a.ts', 'v2'));
    const got = buf.snapshot().open.entries.filter((e) => e.type === 'modified_file_diff');
    assert.deepStrictEqual(got.map((e) => [e.payload.file_path, e.payload.diff]).sort(),
        [['/a.ts', 'v2'], ['/b.ts', 'b1']]);
});

/** 회귀 고정 — 앞의 항목을 제자리에서 고치면 옛 턴 번호를 단 채 남아 그 턴이 축출될 때 지금 턴의 diff가 함께 버려졌다. */
test('끊긴 턴의 diff를 갱신한 뒤 그 턴이 축출돼도 새 diff는 남는다', () => {
    const { buf } = make({ maxTurns: 2 });
    buf.recordUser('T1 — 끊긴다', 'agent');
    buf.record(diff('/f', 'T1의 diff'));
    buf.noteDisconnected('서버 연결이 끊겼습니다');
    buf.recordUser('T2', 'agent');
    buf.record({ type: 'agent_text', payload: { text: 'x', block_id: 1, delta: false } });
    buf.noteDisconnected('서버 연결이 끊겼습니다');
    buf.recordUser('T3', 'agent');
    buf.record(diff('/f', 'T3의 diff'));
    buf.record({ type: 'agent_complete', payload: { modified_files: ['/f'], diffs: {} } });

    const h = buf.snapshot().history;
    assert.deepStrictEqual(h.filter((e) => e.kind === 'user').map((e) => e.text), ['T2', 'T3'],
        '전제 — T1이 축출됐다');
    const diffs = h.filter((e) => e.type === 'modified_file_diff');
    assert.deepStrictEqual(diffs.map((e) => e.payload.diff), ['T3의 diff']);
});

test('agent_complete가 diffs를 실어 오면 누적 diff를 버린다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record(diff('/a.ts', 'v1'));
    buf.record({ type: 'agent_complete',
        payload: { modified_files: ['/a.ts'], diffs: { '/a.ts': 'v1' } } });
    assert.deepStrictEqual(types(buf.snapshot().history), ['user', 'agent_complete']);
});

/** webview가 그 누적분으로 카드를 그린다 — 버리면 리플레이한 카드에 diff가 없다. */
test('agent_complete의 diffs가 비어 있고 수정 파일이 있으면 누적 diff를 남긴다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record(diff('/a.ts', 'v1'));
    buf.record({ type: 'agent_complete', payload: { modified_files: ['/a.ts'], diffs: {} } });
    assert.deepStrictEqual(types(buf.snapshot().history),
        ['user', 'modified_file_diff', 'agent_complete']);
});

test('수정 파일이 없으면 누적 diff는 쓰이지 않으므로 버린다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record(diff('/a.ts', 'v1'));
    buf.record({ type: 'agent_complete', payload: { modified_files: [] } });
    assert.deepStrictEqual(types(buf.snapshot().history), ['user', 'agent_complete']);
});

test('diff 구간은 끊긴 턴에서 끝난다 — webview가 그 자리에서 카드를 그리고 비운다(v1.4.1)', () => {
    const { buf } = make();
    buf.recordUser('끊길 질문', 'agent');
    buf.record(diff('/a.ts', '끊긴 턴의 diff'));
    buf.noteDisconnected('서버 연결이 끊겼습니다');
    buf.recordUser('다음 질문', 'agent');
    buf.record(diff('/a.ts', '다음 턴의 diff'));
    buf.record({ type: 'agent_complete', payload: { modified_files: ['/a.ts'], diffs: { '/a.ts': 'x' } } });

    const h = buf.snapshot().history;
    assert.deepStrictEqual(types(h),
        ['user', 'modified_file_diff', 'turn_interrupted', 'user', 'agent_complete'],
        '다음 턴의 diff는 agent_complete가 대신하지만 끊긴 턴의 것은 그 턴의 카드 재료로 남는다');
    assert.strictEqual(h[1].payload.diff, '끊긴 턴의 diff');
});

// ── 응답 요청 ──

test('요청은 대기 목록에 오르고, 온 지 얼마나 됐는지가 함께 나간다', () => {
    const { buf, clock } = make();
    buf.recordUser('질문', 'agent');
    clock.t = 7000;
    const msg = { type: 'approval_request', payload: { request_id: 'r1', title: '승인' } };
    buf.record(msg);
    assert.deepStrictEqual(msg.payload, { request_id: 'r1', title: '승인' },
        '받은 메시지를 고치면 열어 둔 탭의 동작이 바뀐다');
    clock.t = 7500;

    const snap = buf.snapshot();
    assert.strictEqual(snap.open.entries[1].age, 500);
    assert.deepStrictEqual(snap.open.pending, ['r1']);
    assert.strictEqual(buf.hasPendingRequest('r1'), true);
});

test('응답을 보내면 대기 목록에서 빠지고 결과가 남는다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record({ type: 'approval_request', payload: { request_id: 'r1' } });
    buf.resolveRequest('r1', { decision: 'approve', feedback: null });

    const snap = buf.snapshot();
    assert.deepStrictEqual(snap.open.pending, []);
    assert.deepStrictEqual(types(snap.open.entries), ['user', 'approval_request', 'request_outcome']);
    assert.strictEqual(snap.open.entries[2].outcome.decision, 'approve');
});

test('서버의 해소 통지도 대기 목록에서 뺀다', () => {
    const { buf } = make();
    buf.recordUser('질문', 'agent');
    buf.record({ type: 'approval_request', payload: { request_id: 'r1' } });
    buf.record({ type: 'approval_resolved', payload: { request_id: 'r1', decision: 'approve', auto: true } });
    assert.deepStrictEqual(buf.snapshot().open.pending, []);
});

test('요청 식별자는 request_id를 먼저, 없으면 브리지의 id를 쓴다', () => {
    assert.strictEqual(requestIdOf({ request_id: 'r1', id: 'x' }), 'r1');
    assert.strictEqual(requestIdOf({ id: 'x' }), 'x');
    assert.strictEqual(requestIdOf({}), '');
    assert.strictEqual(requestIdOf(undefined), '');
});

// ── 상한 ──

/** 본문 크기가 `chars`인 턴 하나를 끝까지 기록한다. */
function turn(buf, label, chars) {
    buf.recordUser(label, 'agent');
    buf.record(text(1, 'x'.repeat(chars), { delta: false }));
    buf.record({ type: 'agent_complete', payload: {} });
}

/** 턴 하나는 본문 600자 + 항목 껍데기 ≈ 850B — 둘은 들어가고 셋은 넘친다. */
test('상한을 넘으면 가장 오래된 턴을 통째로 버리고 표시한다', () => {
    const { buf } = make({ maxBytes: 2000 });
    turn(buf, '하나', 600);
    turn(buf, '둘', 600);
    assert.strictEqual(buf.snapshot().truncated, false);
    turn(buf, '셋', 600);

    const snap = buf.snapshot();
    assert.strictEqual(snap.truncated, true);
    const users = snap.history.filter((e) => e.kind === 'user').map((e) => e.text);
    assert.deepStrictEqual(users, ['둘', '셋']);
    assert.deepStrictEqual(types(snap.history),
        ['user', 'agent_text', 'agent_complete', 'user', 'agent_text', 'agent_complete'],
        '남은 턴은 시작과 끝을 모두 가져야 한다');
});

test('턴 수 상한도 같은 규칙으로 버린다', () => {
    const { buf } = make({ maxTurns: 2 });
    turn(buf, '하나', 10);
    turn(buf, '둘', 10);
    turn(buf, '셋', 10);
    const users = buf.snapshot().history.filter((e) => e.kind === 'user').map((e) => e.text);
    assert.deepStrictEqual(users, ['둘', '셋']);
});

test('가장 최근 턴은 상한을 넘어도 버리지 않고, 넘었다는 사실을 남긴다', () => {
    const { buf, logs } = make({ maxBytes: 500 });
    turn(buf, '작은 턴', 10);
    turn(buf, '큰 턴', 5000);
    const users = buf.snapshot().history.filter((e) => e.kind === 'user').map((e) => e.text);
    assert.deepStrictEqual(users, ['큰 턴'], '방금 받은 답변이 사라지면 안 된다');
    assert.ok(logs.some((m) => /상한을 넘었습니다/.test(m)), '실측 자료가 남아야 한다');
});

test('열린 턴은 상한 밖이다 — 자르면 이어 보기가 깨진다', () => {
    const { buf } = make({ maxBytes: 500 });
    turn(buf, '끝난 턴', 10);
    buf.recordUser('도는 턴', 'agent');
    buf.record(text(1, 'x'.repeat(5000), { delta: false }));

    const snap = buf.snapshot();
    assert.strictEqual(snap.open.entries[1].payload.text.length, 5000);
    assert.strictEqual(snap.history.filter((e) => e.kind === 'user').length, 1,
        '열린 턴 때문에 끝난 턴이 밀려나면 안 된다(검사는 닫힐 때 한다)');
});

test('reset은 생략 표시도 되돌린다', () => {
    const { buf } = make({ maxTurns: 1 });
    turn(buf, '하나', 10);
    turn(buf, '둘', 10);
    assert.strictEqual(buf.snapshot().truncated, true);
    buf.reset();
    assert.strictEqual(buf.snapshot().truncated, false);
});

// ── 화면 사본 저장·복원 (Phase 3, 설계 client-owned-transcript §24) ──

test('내보낸 상태를 새 버퍼가 되살리면 끝난 턴의 화면이 같다 — 턴 번호도 이어진다', () => {
    const a = make();
    a.buf.recordUser('질문', 'agent');
    a.buf.record(text(1, '답'));
    a.buf.record({ type: 'agent_complete', payload: { response: '답' } });
    const state = JSON.parse(JSON.stringify(a.buf.exportState()));
    const b = make();
    b.clock.t = a.clock.t;
    assert.strictEqual(b.buf.importState(state, '재시작'), true);
    assert.deepStrictEqual(b.buf.snapshot(), a.buf.snapshot());
    b.buf.recordUser('다음', 'agent');
    assert.strictEqual(b.buf.snapshot().open.entries[0].turn, 2, '턴 번호가 1부터 다시 시작하면 축출이 엉킨다');
});

test('저장 시점에 열려 있던 턴은 중단된 턴으로 닫힌다 — 패널 전용 항목은 남기지 않는다', () => {
    const a = make();
    a.buf.recordUser('긴 작업', 'agent');
    a.buf.record({ type: 'progress_update', payload: { phase: 'x' } });
    a.buf.record({ type: 'tool_call_start', payload: { call_id: 'c1', tool_name: 'Bash' } });
    const b = make();
    b.buf.importState(a.buf.exportState(), '재시작으로 중단');
    const snap = b.buf.snapshot();
    assert.strictEqual(snap.open, null, '열린 채로 두면 다시 연 탭이 영원히 실행 중으로 남는다');
    assert.deepStrictEqual(types(snap.history), ['user', 'tool_call_start', 'turn_interrupted']);
    assert.strictEqual(snap.history.at(-1).reason, '재시작으로 중단');
});

test('diff 누적 구간을 다시 세운다 — 되살린 뒤 같은 파일의 diff는 앞의 것을 대신한다', () => {
    const a = make();
    a.buf.recordUser('고쳐', 'agent');
    a.buf.record({ type: 'modified_file_diff', payload: { file_path: '/a.ts', diff: 'v1' } });
    a.buf.record({ type: 'agent_complete', payload: { response: '', modified_files: ['/a.ts'] } });
    a.buf.recordUser('또', 'agent');
    a.buf.record({ type: 'modified_file_diff', payload: { file_path: '/a.ts', diff: 'v2' } });
    a.buf.record({ type: 'agent_complete', payload: { response: '', modified_files: ['/a.ts'], diffs: { x: 1 } } });
    a.buf.recordUser('셋째', 'agent');
    a.buf.record({ type: 'modified_file_diff', payload: { file_path: '/b.ts', diff: 'b1' } });
    const b = make();
    b.buf.importState(a.buf.exportState(), 'x');
    b.buf.recordUser('넷째', 'agent');
    b.buf.record({ type: 'modified_file_diff', payload: { file_path: '/b.ts', diff: 'b2' } });
    const diffs = b.buf.snapshot().history.concat(b.buf.snapshot().open.entries)
        .filter((e) => e.type === 'modified_file_diff').map((e) => e.payload.diff);
    assert.deepStrictEqual(diffs, ['v1', 'b1', 'b2'], '저장할 때 열려 있던 턴은 중단으로 닫힌다 — 그 턴의 diff(b1)는 카드 재료로 남고 구간은 거기서 끝난다');
});

test('형식이 맞지 않는 상태는 무시하고 버퍼를 바꾸지 않는다 · 변경마다 알린다', () => {
    let n = 0;
    const { buf } = make({ onChange: () => { n += 1; } });
    buf.recordUser('q', 'agent');
    buf.record(text(1, 'a'));
    assert.strictEqual(n, 2);
    assert.strictEqual(buf.importState({ version: 9 }, 'x'), false);
    assert.strictEqual(buf.importState(null, 'x'), false);
    assert.strictEqual(buf.hasOpenTurn(), true);
    buf.reset();
    assert.strictEqual(n, 3);
});


test('reset_chat 기록은 한 번만 알린다', () => {
    let n = 0;
    const { buf } = make({ onChange: () => { n += 1; } });
    buf.record({ type: 'reset_chat', payload: {} });
    assert.strictEqual(n, 1);
});

// ── 실행 중 추가 지시 (설계 docs/design/mid-turn-steering.html §08) ──

test('steer_status는 타임라인 항목이다 — 다시 연 탭이 칩 상태를 되살린다', () => {
    const { buf, logs } = make();
    buf.recordUser('리뷰', 'agent');
    buf.record({ type: 'steer_status', payload: { id: 's1', state: 'queued' } });
    assert.deepStrictEqual(types(buf.snapshot().open.entries), ['user', 'steer_status']);
    assert.deepStrictEqual(logs, [], '분류표에 올라 있어야 한다');
});

test('recordSteer — 열린 턴이 있을 때만 기록하고, 그 턴의 모드를 복제하며, 턴을 열지 않는다', () => {
    const { buf } = make();
    assert.strictEqual(buf.recordSteer('보안만', 's1'), false);
    assert.strictEqual(buf.snapshot().open, null, '추가 지시가 턴을 열면 닫을 agent_complete가 없다');
    buf.recordUser('리뷰', 'chat');
    assert.strictEqual(buf.recordSteer('보안만', 's1'), true);
    const e = buf.snapshot().open.entries[1];
    assert.deepStrictEqual({ kind: e.kind, text: e.text, mode: e.mode, steer: e.steer },
        { kind: 'user', text: '보안만', mode: 'chat', steer: 's1' });
    assert.strictEqual(buf.openTurnMode(), 'chat');
    assert.strictEqual(buf.lastUserMode(), 'chat');
});

test('pendingSteers — 같은 id의 마지막 상태가 rejected/turn_ending(또는 not_running)이고 처리(steer_settled)되지 않은 것만, 순서대로', () => {
    const { buf } = make();
    buf.recordUser('리뷰', 'agent');
    buf.recordSteer('첫째', 's1');
    buf.recordSteer('둘째', 's2');
    buf.recordSteer('셋째', 's3');
    buf.recordSteer('넷째', 's4');
    buf.record({ type: 'steer_status', payload: { id: 's1', state: 'rejected', reason: 'turn_ending' } });
    buf.record({ type: 'steer_status', payload: { id: 's2', state: 'queued' } });
    buf.record({ type: 'steer_status', payload: { id: 's2', state: 'completed' } });
    buf.record({ type: 'steer_status', payload: { id: 's3', state: 'rejected', reason: 'too_long' } });
    buf.record({ type: 'steer_status', payload: { id: 's4', state: 'rejected', reason: 'not_running' } });
    assert.deepStrictEqual(buf.pendingSteers(), [{ id: 's1', text: '첫째', mode: 'agent' }, { id: 's4', text: '넷째', mode: 'agent' }]);
    buf.record({ type: 'agent_complete', payload: {} });
    assert.deepStrictEqual(buf.pendingSteers().map((i) => i.id), ['s1', 's4'], '턴이 닫혀도 남는다 — 거절이 agent_complete보다 늦게 와도 처리한다(개정 4)');
    buf.record({ type: 'steer_settled', payload: { ids: ['s1'], sent: true, how: 'deferred' } });
    assert.deepStrictEqual(buf.pendingSteers().map((i) => i.id), ['s4'], '처리한 것은 다시 나가면 안 된다');
    buf.record({ type: 'steer_settled', payload: { ids: ['s4'], sent: false, how: 'stopped' } });
    assert.deepStrictEqual(buf.pendingSteers(), [], '보내지 않기로 한 것도 처리한 것이다');
});

test('steer 항목은 디스크 사본을 거쳐도 남는다 — 구버전 isEntry(text·mode)와 호환', () => {
    const { buf } = make();
    buf.recordUser('리뷰', 'agent');
    buf.recordSteer('보안만', 's1');
    const other = make().buf;
    assert.strictEqual(other.importState(buf.exportState(), '중단'), true);
    const e = other.snapshot().history.find((x) => x.kind === 'user' && x.steer);
    assert.strictEqual(e && e.text, '보안만');
});
