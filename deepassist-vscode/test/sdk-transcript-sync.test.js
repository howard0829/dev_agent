/*
 * 세션 기록 동기화의 클라 쪽 — `src/transcript/sdk-transcript-sync.ts`.
 * 설계: docs/design/client-owned-transcript.html §06(client_turn) · §08(생애주기 · 어긋남 안내) · D16.
 *
 * 실물 저장소를 임시 디렉토리에 붙여 돈다. WS·채팅은 기록장으로 바꾼다.
 *
 * 실행: npm test
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { loadTs } = require('./helpers/load-ts');

const { mod: storeMod } = loadTs('transcript/sdk-transcript-store.ts');
const { mod } = loadTs('transcript/sdk-transcript-sync.ts');
const SID = '4eea7587-12ec-4773-b17c-c5abfb1844a1';
const LINE = '{"type":"user","n":1.0e5}';

function setup({ enabled = true } = {}) {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'dp-sync-'));
    const acks = [];
    const chat = [];
    const settings = { enabled, retentionDays: 3, maxTotalMb: 500 };
    const sync = new mod.SdkTranscriptSync({
        store: new storeMod.SdkTranscriptStore(root),
        sendAck: (id, ack) => acks.push({ id, ...ack }),
        postToChat: (m) => chat.push(m),
        log: () => {},
        settings: () => settings,
        serverUrl: 'ws://srv/ws',
        workspace: () => '/w',
        clientVersion: '1.0.32',
    });
    const conversations = () => fs.readdirSync(root).filter((n) => storeMod.UUID_RE.test(n));
    const meta = (id) => JSON.parse(fs.readFileSync(path.join(root, id, 'meta.json'), 'utf8'));
    return { root, sync, acks, chat, settings, conversations, meta };
}

const appendPayload = (offset = 0) => ({
    id: `ts-x-${offset}`, session_id: SID, offset,
    next_offset: offset + Buffer.byteLength(LINE + '\n'), lines: [LINE],
});

// ── 턴 번호 ──

test('턴 번호는 실제로 전송된 메시지에만 확정된다', () => {
    const { sync } = setup();
    assert.strictEqual(sync.nextTurn(), 1);
    assert.strictEqual(sync.nextTurn(), 1, '전송 실패(confirm 없음)는 번호를 쓰지 않는다');
    sync.confirmSent(1);
    assert.strictEqual(sync.nextTurn(), 2);
});

test('busy 거절은 그 턴 번호를 되돌린다 — 다른 번호는 무시', () => {
    const { sync } = setup();
    sync.nextTurn(); sync.confirmSent(1);
    sync.nextTurn(); sync.confirmSent(2);
    sync.onError({ code: 'busy', client_turn: 1 });
    assert.strictEqual(sync.nextTurn(), 3, '마지막이 아닌 번호는 되돌리지 않는다');
    sync.onError({ code: 'busy', client_turn: 2 });
    assert.strictEqual(sync.nextTurn(), 2);
    sync.onError({ code: 'other', client_turn: 1 });
    assert.strictEqual(sync.nextTurn(), 2);
});

// ── 저장 · 확인응답 ──

test('서버가 지원을 알리면 대화를 만들고 조각을 저장해 확인응답한다', async () => {
    const { sync, acks, conversations, meta, root } = setup();
    sync.onSessionInit({ transcript: { sync: 1 } });
    const t = sync.nextTurn();
    sync.confirmSent(t);
    sync.onAppend(appendPayload(0));
    sync.onCommit({ client_turn: 1, resume_session_id: SID, restorable: true,
        files: [{ session_id: SID, subpath: '', size: Buffer.byteLength(LINE + '\n') }] });
    await sync.whenIdle();
    assert.deepStrictEqual(acks, [{ id: 'ts-x-0', ok: true, synced_offset: Buffer.byteLength(LINE + '\n'), reason: '' }]);
    const [id] = conversations();
    assert.strictEqual(fs.readFileSync(path.join(root, id, `${SID}.jsonl`), 'utf8'), LINE + '\n');
    const m = meta(id);
    assert.strictEqual(m.turns_sent, 1, '대화 생성이 큐에 있는 동안 확정된 첫 턴도 기록된다');
    assert.strictEqual(m.committed_turn, 1);
    assert.strictEqual(m.server_url, 'ws://srv/ws');
});

test('서버가 지원을 알리지 않으면 저장하지 않고 disabled로 답한다', async () => {
    const { sync, acks, conversations } = setup();
    sync.onSessionInit({});                       // 구버전 서버 · 노브 꺼짐
    sync.confirmSent(sync.nextTurn());
    sync.onAppend(appendPayload(0));
    await sync.whenIdle();
    assert.deepStrictEqual(conversations(), []);
    assert.strictEqual(acks[0].reason, 'disabled');
});

test('사용자가 끄면 광고하지 않고 저장하지 않는다', async () => {
    const { sync, acks, conversations } = setup({ enabled: false });
    assert.strictEqual(sync.metadataFields(), undefined);
    sync.onSessionInit({ transcript: { sync: 1 } });
    sync.confirmSent(sync.nextTurn());
    sync.onAppend(appendPayload(0));
    await sync.whenIdle();
    assert.deepStrictEqual(conversations(), []);
    assert.strictEqual(acks[0].reason, 'disabled');
});

test('켜져 있으면 workspace_metadata에 sync 버전을 싣는다', () => {
    assert.deepStrictEqual(setup().sync.metadataFields(), { sync: 1 });
});

// ── 재접속 — 맥락 초기화 안내 ──

test('보낸 턴이 있던 대화가 재접속으로 끊기면 채팅에 한 번 알리고 대화를 닫는다', async () => {
    const { sync, chat, conversations, meta } = setup();
    sync.onSessionInit({ transcript: { sync: 1 } });
    sync.confirmSent(sync.nextTurn());
    sync.onSessionInit({ transcript: { sync: 1 } });          // 재접속
    sync.onSessionInit({ transcript: { sync: 1 } });          // 또 재접속 — 새 턴 없음
    await sync.whenIdle();
    assert.strictEqual(chat.length, 1, '같은 대화에 대해 한 번만');
    assert.strictEqual(chat[0].type, 'error');
    assert.strictEqual(chat[0].payload.code, mod.CONTEXT_RESET_CODE);
    const [id] = conversations();
    assert.strictEqual(meta(id).state, 'closed', '지우지 않고 닫는다 — 보존 기간에 맡긴다');
    assert.strictEqual(sync.nextTurn(), 1, '다음 메시지는 새 대화의 첫 턴');
});

test('기능이 꺼져 있어도(구버전 서버) 맥락 초기화는 알린다 — 지금도 일어나는 일이다', () => {
    const { sync, chat } = setup();
    sync.onSessionInit({});
    sync.confirmSent(sync.nextTurn());
    sync.onSessionInit({});
    assert.strictEqual(chat.length, 1);
});

test('보낸 턴이 없으면 알리지 않는다', () => {
    const { sync, chat } = setup();
    sync.onSessionInit({ transcript: { sync: 1 } });
    sync.nextTurn();                                         // 전송 실패
    sync.onSessionInit({ transcript: { sync: 1 } });
    assert.deepStrictEqual(chat, []);
});

// ── 새로고침 · 보존 정책 ──

test('새로고침한 대화는 즉시 지우고, 그 뒤 재접속에서 알리지 않는다', async () => {
    const { sync, chat, conversations } = setup();
    sync.onSessionInit({ transcript: { sync: 1 } });
    sync.confirmSent(sync.nextTurn());
    sync.onAppend(appendPayload(0));
    await sync.whenIdle();
    assert.strictEqual(conversations().length, 1);
    sync.onRefresh();
    sync.onSessionInit({ transcript: { sync: 1 } });
    await sync.whenIdle();
    assert.deepStrictEqual(conversations(), []);
    assert.deepStrictEqual(chat, []);
});

test('보존 정책이 지금 쓰는 대화를 지웠으면 이후 조각은 disabled로 답한다', async () => {
    const { sync, acks, settings } = setup();
    sync.onSessionInit({ transcript: { sync: 1 } });
    sync.confirmSent(sync.nextTurn());
    await sync.whenIdle();
    settings.retentionDays = 1e-9;                            // ≈ 0.09ms — 즉시 만료
    await new Promise((r) => setTimeout(r, 5));
    await sync.prune();
    sync.onAppend(appendPayload(0));
    await sync.whenIdle();
    assert.strictEqual(acks[0].reason, 'disabled');
});

test('전부 삭제 명령', async () => {
    const { sync, conversations } = setup();
    sync.onSessionInit({ transcript: { sync: 1 } });
    sync.confirmSent(sync.nextTurn());
    await sync.whenIdle();
    assert.strictEqual(await sync.deleteAll(), 1);
    assert.deepStrictEqual(conversations(), []);
});

// ── 리뷰 결함 3 — 맥락 초기화 카드는 화면 사본당 한 번(설계 §18 R3) ──

test('같은 화면 사본에서 두 번째 맥락 초기화는 카드가 아니라 상태 표시줄로 알린다', () => {
    const statuses = [];
    const { sync, chat } = setupP2({ status: (t) => statuses.push(t) });
    const caps = { transcript: { sync: 1 } };            // 복원 없는 서버
    sync.onSessionInit(caps);
    sync.confirmSent(sync.nextTurn());
    sync.onSessionInit(caps);                            // 첫 끊김 — 카드
    sync.confirmSent(sync.nextTurn());
    sync.onSessionInit(caps);                            // 같은 화면의 둘째 대화가 또 끊김 — 상태 표시줄
    assert.strictEqual(chat.length, 1, '끊김이 잦은 망에서 카드가 쌓이지 않는다');
    assert.strictEqual(statuses.length, 1);
    sync.onRefresh();                                    // 화면을 비웠다 — 다음 끊김은 다시 카드로
    sync.confirmSent(sync.nextTurn());
    sync.onSessionInit(caps);
    assert.strictEqual(chat.length, 2);
});

// ── Phase 2 — 복원 · 자동 이어가기 (D14 · D15 · D17) ──

const LINE_BYTES = Buffer.byteLength(LINE + '\n');
const RESTORE_CAPS = (auto = true) => ({ transcript: { sync: 1, restore: 1, auto_continue: auto, chunk_bytes: 1024, max_restore_bytes: 1 << 20 } });

/**
 * 복원까지 붙인 구성. `answer`는 서버의 복원 결과를 정한다 — null이면 답하지 않는다.
 */
function setupP2({ answer = () => ({ ok: true }), now, status, sendOk = true, waitMs = 50 } = {}) {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'dp-sync2-'));
    const store = new storeMod.SdkTranscriptStore(root);
    const r = { root, store, sent: [], chat: [], restoring: [], offers: [], statuses: [], acks: [] };
    r.settings = { enabled: true, retentionDays: 3, maxTotalMb: 500, autoContinue: true };
    r.sync = new mod.SdkTranscriptSync({
        store,
        sendAck: (id, ack) => r.acks.push({ id, ...ack }),
        send: (type, id, payload) => {
            if (!sendOk) return false;
            r.sent.push({ type, id, payload });
            if (type === 'sdk_transcript_restore_end') {
                const a = answer(payload);
                if (a) setImmediate(() => r.sync.onRestoreResult({ id, ...a }));
            }
            return true;
        },
        postToChat: (m) => r.chat.push(m),
        setRestoring: (on) => r.restoring.push(on),
        offerContinue: (o) => { r.offers.push(o); },
        status: status || ((t) => r.statuses.push(t)),
        log: () => {},
        settings: () => r.settings,
        serverUrl: 'ws://srv/ws',
        workspace: () => '/w',
        clientVersion: '1.0.33',
        now,
        restoreWaitMs: waitMs,
    });
    r.conversations = () => fs.readdirSync(root).filter((n) => storeMod.UUID_RE.test(n));
    r.meta = () => JSON.parse(fs.readFileSync(path.join(root, r.conversations()[0], 'meta.json'), 'utf8'));
    return r;
}

/** 턴 하나를 보내고 기록 한 줄을 받는다. `commit`이면 턴이 끝났다(중단된 턴이 아니다). */
async function oneTurn(r, { commit, runningAtDisconnect = !commit } = {}) {
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    r.sync.confirmSent(r.sync.nextTurn());
    r.sync.noteUserMessage(false, 'chat');
    r.sync.onAppend(appendPayload(0));
    if (commit) {
        r.sync.onCommit({ client_turn: 1, resume_session_id: SID, restorable: true,
            files: [{ session_id: SID, subpath: '', size: LINE_BYTES }] });
        r.sync.onTurnCompleted();
    }
    r.sync.onConnection({ connected: false }, runningAtDisconnect);
    await r.sync.whenIdle();
}

const offersOnly = (r) => r.offers.filter(Boolean);

test('workspace_metadata에 복원 지원을 함께 광고한다', () => {
    assert.deepStrictEqual(setupP2().sync.metadataFields(), { sync: 1, restore: 1 });
});

test('재접속하면 보존한 메인 기록을 올려 복원하고 같은 대화를 이어간다 — 전송은 그동안 막는다', async () => {
    const r = setupP2();
    await oneTurn(r, { commit: true });
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    assert.deepStrictEqual(r.restoring, [true], '막는 표시는 session_init 처리 안에서 동기로 선다');
    await r.sync.whenIdle();
    assert.deepStrictEqual(r.sent.map((m) => m.type), [
        'sdk_transcript_restore_begin', 'sdk_transcript_restore_chunk', 'sdk_transcript_restore_end']);
    assert.deepStrictEqual(r.sent[0].payload, { session_id: SID, total_bytes: LINE_BYTES, total_lines: 1, partial: false });
    assert.deepStrictEqual(r.sent[1].payload, { seq: 0, lines: [LINE] });
    assert.deepStrictEqual(r.sent[2].payload, { chunks: 1 });
    assert.strictEqual(new Set(r.sent.map((m) => m.id)).size, 1, '세 메시지가 같은 복원 id를 쓴다');
    assert.deepStrictEqual(r.restoring, [true, false]);
    assert.deepStrictEqual(r.chat, [], '복원했으면 맥락 초기화 카드를 띄우지 않는다');
    assert.deepStrictEqual(offersOnly(r), [], '끝난 턴이면 이어갈 것이 없다');
    assert.strictEqual(r.meta().state, 'active');
    assert.strictEqual(r.sync.nextTurn(), 2, '턴 번호가 이어진다');
});

test('중단된 턴을 끊김 직후 복원하면 자동 이어가기를 보내고 횟수를 센다', async () => {
    const r = setupP2();
    await oneTurn(r, { commit: false });
    assert.strictEqual(r.meta().interrupted_by, 'disconnect', '실행 중 끊김은 기록에 남는다(D17 ①)');
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    await r.sync.whenIdle();
    assert.strictEqual(r.sent[0].payload.partial, true);
    const [offer] = offersOnly(r);
    assert.deepStrictEqual(offer, { active: true, auto: true, prompt: mod.CONTINUE_PROMPT, mode: 'chat', reason: '' });
    assert.strictEqual(r.restoring.at(-1), false, '자동 이어가기 전에 전송 차단을 푼다');
    assert.strictEqual(r.meta().auto_continue_count, 0, '제안만으로는 세지 않는다');
    r.sync.noteUserMessage(true, 'chat');                // 받는 쪽이 실제로 보냈다
    await r.sync.whenIdle();
    assert.strictEqual(r.meta().auto_continue_count, 1);
});

test('자동 이어가기 안전장치 — 하나라도 걸리면 이유와 함께 제안만', async () => {
    const T0 = 1_000_000;
    const cases = [
        ['유휴 중 끊김(사용자 중지·오류 종료 포함)', { runningAtDisconnect: false }, {}, /끊김/],
        ['10분 경과', {}, { now: (() => { let n = 0; return () => (n++ === 0 ? T0 : T0 + 11 * 60_000); })() }, /10분/],
        ['클라 설정 꺼짐', {}, { off: 'client' }, /설정/],
        ['서버 노브 꺼짐', {}, { off: 'server' }, /서버/],
    ];
    for (const [name, turnOpts, o, re] of cases) {
        const r = setupP2({ now: o.now });
        await oneTurn(r, { commit: false, ...turnOpts });
        if (o.off === 'client') r.settings.autoContinue = false;
        r.sync.onConnection({ connected: true }, false);
        r.sync.onSessionInit(RESTORE_CAPS(o.off !== 'server'));
        await r.sync.whenIdle();
        const [offer] = offersOnly(r);
        assert.ok(offer, name);
        assert.strictEqual(offer.auto, false, name);
        assert.match(offer.reason, re, name);
        assert.strictEqual(r.meta().auto_continue_count, 0, `${name} — 보내지 않았으면 세지 않는다`);
    }
});

test('자동 이어가기는 연속 2회까지 — 사용자가 직접 보내면 다시 0부터', async () => {
    const r = setupP2();
    await oneTurn(r, { commit: false });
    const reconnect = async () => {
        r.sync.onConnection({ connected: true }, false);
        r.sync.onSessionInit(RESTORE_CAPS());
        await r.sync.whenIdle();
        return offersOnly(r).at(-1);
    };
    const again = async () => {                           // 자동 이어가기 턴이 또 끊긴다
        r.sync.noteUserMessage(true, 'chat');
        r.sync.onConnection({ connected: false }, true);
        await r.sync.whenIdle();
    };
    assert.strictEqual((await reconnect()).auto, true);
    await again();
    assert.strictEqual((await reconnect()).auto, true);
    await again();
    const third = await reconnect();
    assert.strictEqual(third.auto, false, '끊김이 반복되는 망에서 같은 작업을 끝없이 다시 시작하지 않는다');
    assert.match(third.reason, /2번/);
    r.sync.noteUserMessage(false, 'chat');               // 사용자가 직접 보냈다
    r.sync.onConnection({ connected: false }, true);
    await r.sync.whenIdle();
    assert.strictEqual((await reconnect()).auto, true);
});

test('받는 쪽이 자동 전송을 하지 않으면(입력창에 글) 횟수를 세지 않는다', async () => {
    const r = setupP2();
    await oneTurn(r, { commit: false });
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    await r.sync.whenIdle();
    assert.strictEqual(offersOnly(r)[0].auto, true);
    assert.strictEqual(r.meta().auto_continue_count, 0);
});

test('끊김 없이 끝난 턴은 중단 표시를 지운다', async () => {
    const r = setupP2();
    await oneTurn(r, { commit: false });
    r.sync.onTurnCompleted();
    await r.sync.whenIdle();
    assert.strictEqual(r.meta().interrupted_by, '');
});

test('복원 실패는 대화를 닫고 사유와 함께 채팅에 남긴다 — 전송 차단은 풀린다', async () => {
    for (const [reason, opts] of [
        ['exists', { answer: () => ({ ok: false, reason: 'exists' }) }],
        ['timeout', { answer: () => null }],
        ['not_sent', { sendOk: false }],
    ]) {
        const r = setupP2(opts);
        await oneTurn(r, { commit: true });
        r.sync.onConnection({ connected: true }, false);
        r.sync.onSessionInit(RESTORE_CAPS());
        await r.sync.whenIdle();
        assert.strictEqual(r.chat.length, 1, reason);
        assert.strictEqual(r.chat[0].payload.code, mod.RESTORE_FAILED_CODE, reason);
        assert.deepStrictEqual(r.restoring, [true, false], reason);
        assert.strictEqual(r.meta().state, 'closed', reason);
        assert.strictEqual(r.meta().closed_reason, `restore_failed:${reason}`, reason);
        assert.deepStrictEqual(offersOnly(r), [], `${reason} — 모델이 무엇을 했는지 모르므로 이어가지 않는다(D17 ⑥)`);
        assert.strictEqual(r.sync.nextTurn(), 1, `${reason} — 다음 메시지는 새 대화`);
    }
});

test('복원을 기다리는 중에 끊기면 대화를 닫지 않고 다음 재접속에서 다시 복원한다', async () => {
    const r = setupP2({ answer: () => null, waitMs: 60_000 });   // 시간 초과로는 풀리지 않는다
    await oneTurn(r, { commit: true });
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    while (!r.sent.length) await new Promise((res) => setImmediate(res));
    r.sync.onConnection({ connected: false }, false);
    const settled = await Promise.race([
        r.sync.whenIdle().then(() => true),
        new Promise((res) => setTimeout(() => res(false), 500)),
    ]);
    assert.ok(settled, '결과가 영영 오지 않는 연결을 1분 동안 기다리며 전송을 막으면 안 된다');
    assert.deepStrictEqual(r.restoring, [true, false]);
    assert.deepStrictEqual(r.chat, [], '끊김은 실패가 아니다 — 보존한 기록은 그대로다');
    assert.strictEqual(r.meta().state, 'active');
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    while (r.sent.filter((m) => m.type === 'sdk_transcript_restore_end').length < 2) {
        await new Promise((res) => setImmediate(res));
    }
    r.sync.onRestoreResult({ id: r.sent.at(-1).id, ok: true });
    await r.sync.whenIdle();
    assert.deepStrictEqual(r.chat, []);
    assert.strictEqual(r.sync.nextTurn(), 2, '같은 대화를 이어간다');
});

test('다른 연결이 이어받았으면(4409) 복원하지 않는다 — 되찾으면 그쪽을 다시 쫓아낸다', async () => {
    const r = setupP2();
    await oneTurn(r, { commit: true });
    r.sync.onConnection({ connected: false, evicted: true }, false);
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    await r.sync.whenIdle();
    assert.deepStrictEqual(r.sent, []);
    assert.deepStrictEqual(r.restoring, []);
    assert.strictEqual(r.chat[0].payload.message, mod.EVICTED_MESSAGE);
    assert.strictEqual(r.meta().closed_reason, 'evicted');
});

test('복원 지원이 없는 서버면 Phase 1처럼 맥락 초기화를 알린다', async () => {
    const r = setupP2();
    await oneTurn(r, { commit: true });
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit({ transcript: { sync: 1 } });
    await r.sync.whenIdle();
    assert.deepStrictEqual(r.sent, []);
    assert.strictEqual(r.chat[0].payload.code, mod.CONTEXT_RESET_CODE);
});


// ── 2단계 사후 검증이 찾은 결함 ──

test('복원 중에 새로고침하면 비운 화면에 옛 대화의 실패 카드를 넣지 않는다', async () => {
    const r = setupP2({ answer: () => null, waitMs: 60_000 });
    await oneTurn(r, { commit: true });
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    while (r.sent.length < 3) await new Promise((res) => setImmediate(res));
    r.sync.onRefresh();                                   // 새로고침 — 그 뒤에 거절 결과가 도착한다
    r.sync.onRestoreResult({ id: r.sent[0].id, ok: false, reason: 'exists' });
    await r.sync.whenIdle();
    assert.deepStrictEqual(r.chat, []);
    assert.strictEqual(r.restoring.at(-1), false);
});

test('맥락을 잃으면 떠 있던 이어가기 제안을 내린다 — 새 대화의 첫 메시지로 나가면 안 된다', async () => {
    for (const [name, lose] of [
        ['복원 실패', (r) => { r.answerReason = 'exists'; r.sync.onConnection({ connected: false }, false); }],
        ['퇴거(4409)', (r) => r.sync.onConnection({ connected: false, evicted: true }, false)],
    ]) {
        const r = setupP2({ answer: () => (r.answerReason ? { ok: false, reason: r.answerReason } : { ok: true }) });
        r.settings.autoContinue = false;                  // 제안으로 뜬다
        await oneTurn(r, { commit: false });
        r.sync.onConnection({ connected: true }, false);
        r.sync.onSessionInit(RESTORE_CAPS());
        await r.sync.whenIdle();
        assert.ok(r.offers.at(-1) && r.offers.at(-1).active, `${name} — 전제: 제안이 떠 있다`);
        lose(r);
        r.sync.onConnection({ connected: true }, false);
        r.sync.onSessionInit(RESTORE_CAPS());
        await r.sync.whenIdle();
        assert.strictEqual(r.offers.at(-1), null, `${name} — 마지막 제안 상태는 "없음"이다`);
    }
});

test('복원 실패는 같은 화면에서도 매번 카드다 — 사유가 다르다', async () => {
    const r = setupP2({ answer: () => ({ ok: false, reason: 'busy' }) });
    for (let i = 0; i < 2; i++) {
        await oneTurn(r, { commit: true });
        r.sync.onConnection({ connected: true }, false);
        r.sync.onSessionInit(RESTORE_CAPS());
        await r.sync.whenIdle();
    }
    const cards = r.chat.filter((m) => m.payload.code === mod.RESTORE_FAILED_CODE);
    assert.strictEqual(cards.length, 2);
    assert.match(cards[1].payload.message, /정리가/);
});

test('기록이 없는 턴이 있으면 "일부만 복원" 카드를 넣고 자동으로 이어가지 않는다', async () => {
    const r = setupP2();
    await oneTurn(r, { commit: true });                    // 1턴: 끝남
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    await r.sync.whenIdle();
    r.sync.confirmSent(r.sync.nextTurn());                 // 2턴: 보냈는데 동기화 전에 끊김
    r.sync.onConnection({ connected: false }, true);
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    await r.sync.whenIdle();
    const card = r.chat.find((m) => m.payload.code === mod.PARTIAL_RESTORE_CODE);
    assert.ok(card, '모델이 그 턴을 모른다는 사실이 채팅에 남아야 한다');
    assert.match(card.payload.message, /마지막 1개 턴/);
    assert.deepStrictEqual(offersOnly(r), [], '기록에 없는 턴은 이어갈 수 없다(D17 ⑥)');
});

test('뒤에 온 재접속이 앞의 복원을 대신한다 — 늦게 돈 앞의 복원이 새 대화를 닫지 않는다', async () => {
    const r = setupP2();
    await oneTurn(r, { commit: true });
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());                  // 큐에 들어간 첫 복원
    r.sync.onSessionInit(RESTORE_CAPS());                  // 그것이 돌기 전에 또 재접속
    await r.sync.whenIdle();
    assert.strictEqual(r.sent.filter((m) => m.type === 'sdk_transcript_restore_begin').length, 1);
    assert.deepStrictEqual(r.chat, []);
    assert.strictEqual(r.meta().state, 'active');
    assert.deepStrictEqual(r.restoring, [true, false]);
});

test('서버가 복원할 수 없다고 알린 대화(restorable: false)는 올리지 않는다', async () => {
    const r = setupP2();
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    r.sync.confirmSent(r.sync.nextTurn());
    r.sync.onAppend(appendPayload(0));
    r.sync.onCommit({ client_turn: 1, resume_session_id: SID, restorable: false, reason: 'line_too_large',
        files: [{ session_id: SID, subpath: '', size: LINE_BYTES }] });
    r.sync.onConnection({ connected: false }, false);
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    await r.sync.whenIdle();
    assert.deepStrictEqual(r.sent, [], '앞부분만 올리면 이후 턴이 조용히 빠진 채 "복원됨"이 된다');
    assert.strictEqual(r.chat[0].payload.code, mod.RESTORE_FAILED_CODE);
});

test('이 PC에 메인 기록을 쓰지 못했으면 다음 commit 전이라도 복원 불가로 적힌다', async () => {
    const r = setupP2();
    await oneTurn(r, { commit: true });                    // 복원 가능한 대화
    assert.strictEqual(r.meta().restorable, true, '전제');
    const file = path.join(r.root, r.conversations()[0], `${SID}.jsonl`);
    fs.chmodSync(file, 0o400);                             // 쓰기 실패
    r.sync.onAppend(appendPayload(LINE_BYTES));
    await r.sync.whenIdle();
    fs.chmodSync(file, 0o600);
    assert.strictEqual(r.acks.at(-1).reason, 'io_error');
    assert.strictEqual(r.meta().restorable, false);
    assert.strictEqual(r.meta().reason, 'client_io_error');
});

test('사용자가 중지한 턴이 끝나기 전에 끊겨도 "끊김으로 중단"이 아니다(D17 ①)', async () => {
    const r = setupP2();
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    r.sync.confirmSent(r.sync.nextTurn());
    r.sync.noteStopRequested();
    r.sync.onConnection({ connected: false }, true);
    await r.sync.whenIdle();
    assert.strictEqual(r.meta().interrupted_by, '');
});

test('저장소 오류로 복원이 던지면 대화를 닫고 사유를 남긴다 — 조용히 활성으로 남지 않는다', async () => {
    const r = setupP2();
    await oneTurn(r, { commit: true });
    r.store.restoreSource = async () => { throw new Error('EIO'); };
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    await r.sync.whenIdle();
    assert.strictEqual(r.chat[0].payload.code, mod.RESTORE_FAILED_CODE);
    assert.strictEqual(r.meta().closed_reason, 'restore_failed:client_error');
    assert.deepStrictEqual(r.restoring, [true, false]);
});

test('서버가 복원 상한을 알리지 않으면 기본 상한을 쓴다 — 0으로 두면 모든 복원이 too_large', async () => {
    const r = setupP2();
    await oneTurn(r, { commit: true });
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit({ transcript: { sync: 1, restore: 1, auto_continue: true } });
    await r.sync.whenIdle();
    assert.strictEqual(r.sent.length, 3);
    assert.deepStrictEqual(r.chat, []);
});

// ── 전체 검증(2026-10-11)이 찾은 결함 ──

const appendAt = (n) => ({
    id: `ts-x-${n}`, session_id: SID, offset: n * LINE_BYTES, next_offset: (n + 1) * LINE_BYTES, lines: [LINE],
});
const reconnect = async (r) => {
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    await r.sync.whenIdle();
};

test('복원 뒤 두 번째 끊김에 "기록 없는 턴" 카드를 거짓으로 띄우지 않는다 — 끊길 때마다 늘지도 않는다', async () => {
    const r = setupP2();
    await oneTurn(r, { commit: true });                     // 1턴 끝남
    await reconnect(r);
    for (let n = 1; n <= 3; n++) {                           // 이어간 턴이 조금 동기화되고 또 끊긴다
        r.sync.confirmSent(r.sync.nextTurn());
        r.sync.noteUserMessage(n > 1, 'chat');
        r.sync.onAppend(appendAt(n));
        r.sync.onConnection({ connected: false }, true);
        await r.sync.whenIdle();
        await reconnect(r);
    }
    assert.deepStrictEqual(r.chat.filter((m) => m.payload.code === mod.PARTIAL_RESTORE_CODE), [],
        '복원이 덮은 턴을 다음 복원이 다시 빠진 턴으로 셌다');
});

test('끝난 턴인데 마지막 확정(commit)이 끊김에 묻혔으면 "중단된 턴"으로 올리지 않는다', async () => {
    const r = setupP2();
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    r.sync.confirmSent(r.sync.nextTurn());
    r.sync.noteUserMessage(false, 'chat');
    r.sync.onAppend(appendPayload(0));
    r.sync.onTurnCompleted();                                // agent_complete — commit은 아직
    r.sync.onConnection({ connected: false }, false);
    await r.sync.whenIdle();
    await reconnect(r);
    const begin = r.sent.find((m) => m.type === 'sdk_transcript_restore_begin');
    assert.strictEqual(begin.payload.partial, false, '서버가 모델에게 "직전 턴은 중단됐다"고 거짓 안내를 붙인다');
    assert.deepStrictEqual(offersOnly(r), []);
});

test('복원을 준비하는 동안 끊겨 보내지 못했으면 대화를 지킨다 — 다음 재접속이 다시 복원한다', async () => {
    const r = setupP2({ sendOk: false });
    await oneTurn(r, { commit: true });
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    r.sync.onConnection({ connected: false }, false);        // 준비(파일 읽기) 중 끊김
    await r.sync.whenIdle();
    assert.deepStrictEqual(r.chat, []);
    assert.strictEqual(r.meta().state, 'active');
});

test('복원 실패 카드는 클라의 사정을 서버 탓으로 읽지 않고, 모르는 코드는 그렇다고 말한다', async () => {
    for (const [reason, re] of [['client_io_error', /이 PC/], ['line_too_large', /큰 줄/], ['line_invalid', /형식/],
        ['ack_timeout', /확인응답/], ['weird_code', /알 수 없는 사유: weird_code/]]) {
        const r = setupP2();
        await oneTurn(r, { commit: true });
        r.sync.onCommit({ client_turn: 1, resume_session_id: SID, restorable: false, reason,
            files: [{ session_id: SID, subpath: '', size: LINE_BYTES }] });
        await reconnect(r);
        assert.match(r.chat[0].payload.message, re, reason);
    }
});

test('결과를 기다리다 포기하면 서버에 알린다(abort) — 서버가 뒤늦게 복원을 마쳐도 되돌리게', async () => {
    const r = setupP2({ answer: () => null, waitMs: 30 });
    await oneTurn(r, { commit: true });
    await reconnect(r);
    const abort = r.sent.find((m) => m.type === 'sdk_transcript_restore_abort');
    assert.ok(abort, '포기를 알리지 않으면 "새 대화" 뒤의 메시지가 버린 맥락을 이어간다');
    assert.strictEqual(abort.id, r.sent[0].id);
});

test('"모두 삭제"는 복원 대기 뒤에 줄 서지 않는다', async () => {
    const r = setupP2({ answer: () => null, waitMs: 60_000 });
    await oneTurn(r, { commit: true });
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit(RESTORE_CAPS());
    while (!r.sent.length) await new Promise((res) => setImmediate(res));
    const t0 = Date.now();
    await r.sync.deleteAll();
    assert.ok(Date.now() - t0 < 500, `${Date.now() - t0}ms`);
});

test('디스크 대화가 없으면(생성 전·지워짐) 화면 사본을 쓸 곳이 없다', async () => {
    const r = setupP2();
    r.sync.onConnection({ connected: true }, false);
    r.sync.onSessionInit({});                                // 서버가 동기화를 알리지 않는다 — 메모리 대화
    r.sync.nextTurn();
    assert.strictEqual(r.sync.canSaveScreen(), false, '쓸 곳도 없는데 버퍼를 깊은 복사했다');
});
