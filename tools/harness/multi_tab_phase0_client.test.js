/*
 * 다중 대화 탭 0단계 실측(클라) — 실물 저장소 · 세션 기록 동기화 · 도구 실행기를 한 프로세스(= VSCode 창 하나)에 여러 벌 올린다.
 *
 * 설계 docs/design/multi-session-tabs.html §10 · §11. 지금 코드를 고치지 않고 "탭마다 한 벌"이 성립하는지, 공유하면 무엇이
 * 깨지는지를 잰다(C1 · C6 · C7은 공유했을 때의 결함을, C8은 지금의 `agent_complete` 처리 순서가 가진 결함을 재현하는 음성 대조다). `npm test`의 대상이 아니다(test/ 밖).
 *
 * 실행: cd deepassist-vscode && node --test ../tools/harness/multi_tab_phase0_client.test.js
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { loadTs } = require(path.join(__dirname, '..', '..', 'deepassist-vscode', 'test', 'helpers', 'load-ts'));

const { mod: storeMod } = loadTs('transcript/sdk-transcript-store.ts');
const { mod: syncMod } = loadTs('transcript/sdk-transcript-sync.ts');
const { mod: execMod, vscode } = loadTs('executor/tool-executor.ts');
vscode.Uri.file = (p) => ({ fsPath: p, scheme: 'file', toString: () => `file://${p}` });
vscode.workspace.textDocuments = [];

const LINE = '{"type":"user","n":1}';
const LB = Buffer.byteLength(LINE + '\n');
const CAPS = { transcript: { sync: 1, restore: 1, auto_continue: true, chunk_bytes: 4096, max_restore_bytes: 1 << 20 } };
const sid = (n) => `4eea7587-12ec-4773-b17c-c5abfb18440${n}`;

/**
 * 탭 하나의 세션 기록 동기화. `sharedPointer`면 지금 배선처럼 창 전체가 포인터 하나를 쓰고, 아니면 탭 전용 칸을 쓴다.
 * `turn`은 한 턴을 끝까지 돈다(전송 → 조각 → 완료 → commit).
 */
function openTab(pc, opts = {}) {
    const sent = [], acks = [], chat = [], logs = [];
    const slot = { v: opts.adoptId };
    const sync = new syncMod.SdkTranscriptSync({
        store: new storeMod.SdkTranscriptStore(pc.root),
        sendAck: (id, ack) => acks.push({ id, ack }),
        send: (type, id, payload) => {
            sent.push({ type, id, payload });
            if (type === 'sdk_transcript_restore_end') setImmediate(() => sync.onRestoreResult({ id, ok: true }));
            return true;
        },
        postToChat: (m) => chat.push(m),
        setRestoring: () => {}, offerContinue: () => {},
        log: (m) => logs.push(m),
        settings: () => ({ enabled: true, retentionDays: 30, maxTotalMb: 500, autoContinue: true }),
        serverUrl: 'ws://srv/ws', workspace: () => '/w', clientVersion: '1.4.0',
        pointer: opts.sharedPointer ? { get: () => pc.ptr, set: (v) => { pc.ptr = v; } }
            : { get: () => slot.v, set: (v) => { slot.v = v; } },
        restoreWaitMs: 500, screenTurn: () => 0,
    });
    const connect = () => { sync.onConnection({ connected: true }, false); sync.onSessionInit(CAPS); };
    const turn = async (n, sessionId, prompt) => {
        const t = sync.nextTurn();
        sync.confirmSent(t);
        sync.noteUserMessage(false, 'agent', prompt);
        sync.onAppend({ id: `a${n}-${t}`, session_id: sessionId, offset: (t - 1) * LB, next_offset: t * LB, lines: [LINE] });
        sync.onTurnCompleted();
        sync.onCommit({ client_turn: t, resume_session_id: sessionId, restorable: true,
            files: [{ session_id: sessionId, subpath: '', size: t * LB }] });
        await sync.whenIdle();
    };
    return { sync, sent, acks, chat, logs, slot, connect, turn };
}
const pcDir = () => ({ root: fs.mkdtempSync(path.join(os.tmpdir(), 'dp-tabs-')), ptr: undefined });

test('C1 공유 포인터(지금의 배선)로는 둘째 탭의 대화가 재시작 때 돌아오지 않는다', async () => {
    const pc = pcDir();
    const a = openTab(pc, { sharedPointer: true }), b = openTab(pc, { sharedPointer: true });
    a.connect(); b.connect();
    await a.turn(1, sid(1), '탭 A의 일');
    await b.turn(2, sid(2), '탭 B의 일');
    const idA = a.sync.activeConversationId(), idB = b.sync.activeConversationId();
    assert.ok(idA && idB && idA !== idB, '탭마다 대화가 따로 생긴다');
    assert.strictEqual(pc.ptr, idA, '포인터는 먼저 쥔 탭의 것으로 남는다(claimPointer가 살아 있는 남의 대화를 덮지 않는다)');
    await a.sync.dispose(); await b.sync.dispose();
    const a2 = openTab(pc, { sharedPointer: true }), b2 = openTab(pc, { sharedPointer: true });
    assert.ok(await a2.sync.adopt(), '첫 탭은 되찾는다');
    assert.strictEqual(await b2.sync.adopt(), null, '둘째 탭은 되찾을 것이 없다 — B의 대화는 기록에만 남는다');
});

test('C2 탭마다 포인터 칸을 주면 SdkTranscriptSync를 고치지 않고도 둘 다 되찾는다', async () => {
    const pc = pcDir();
    const a = openTab(pc), b = openTab(pc);
    a.connect(); b.connect();
    await a.turn(1, sid(1), '탭 A의 일');
    await b.turn(2, sid(2), '탭 B의 일');
    const idA = a.sync.activeConversationId(), idB = b.sync.activeConversationId();
    assert.strictEqual(a.slot.v, idA);
    assert.strictEqual(b.slot.v, idB);
    const leaseA = JSON.parse(fs.readFileSync(path.join(pc.root, idA, 'lease.json'), 'utf8'));
    const leaseB = JSON.parse(fs.readFileSync(path.join(pc.root, idB, 'lease.json'), 'utf8'));
    assert.strictEqual(leaseA.pid, leaseB.pid, '같은 프로세스(같은 창)');
    assert.notStrictEqual(leaseA.owner, leaseB.owner, '잠금 주인은 동기화 인스턴스마다 다르다 — 같은 창의 탭끼리도 배타');
    await a.sync.dispose(); await b.sync.dispose();
    const a2 = openTab(pc, { adoptId: idA }), b2 = openTab(pc, { adoptId: idB });
    assert.ok(await a2.sync.adopt());
    assert.ok(await b2.sync.adopt());
    assert.strictEqual(a2.sync.activeConversationId(), idA);
    assert.strictEqual(b2.sync.activeConversationId(), idB);
    a2.connect(); b2.connect();
    await a2.sync.whenIdle(); await b2.sync.whenIdle();
    assert.strictEqual(a2.sent.find((m) => m.type === 'sdk_transcript_restore_begin').payload.session_id, sid(1));
    assert.strictEqual(b2.sent.find((m) => m.type === 'sdk_transcript_restore_begin').payload.session_id, sid(2));
});

test('C3 열려 있는 대화는 같은 창의 다른 탭이 열지도 지우지도 못한다 — 문구는 "다른 창"이라 UI가 바꿔야 한다', async () => {
    const pc = pcDir();
    const a = openTab(pc), b = openTab(pc);
    a.connect(); b.connect();
    await a.turn(1, sid(1), '탭 A의 일');
    const idA = a.sync.activeConversationId();
    const sw = await b.sync.switchTo(idA);
    assert.deepStrictEqual(sw, { error: '다른 창에서 쓰고 있습니다' });
    assert.deepStrictEqual(await b.sync.deleteConversation(idA), { error: '다른 창에서 쓰고 있습니다' });
    const item = (await b.sync.listConversations()).find((i) => i.id === idA);
    assert.strictEqual(item.heldByOther, true);
    assert.strictEqual(item.resumable, false);
    assert.strictEqual(item.why, '다른 창에서 쓰고 있습니다');
    assert.ok(fs.existsSync(path.join(pc.root, idA)), '지워지지 않았다');
});

test('C4 탭 닫기 = 보관 → 기록에서 다시 열기. 새 탭은 session_init 전에는 열 수 없다(순서가 계약)', async () => {
    const pc = pcDir();
    const a = openTab(pc);
    a.connect();
    await a.turn(1, sid(1), '로그인 버그 수정');
    const idA = a.sync.activeConversationId();
    await a.sync.waitForCommit(3000);
    a.sync.onRefresh('keep');
    await a.sync.whenIdle();
    const meta = JSON.parse(fs.readFileSync(path.join(pc.root, idA, 'meta.json'), 'utf8'));
    assert.strictEqual(meta.state, 'closed');
    assert.strictEqual(meta.closed_reason, 'archived');
    assert.strictEqual(meta.title, '로그인 버그 수정');
    assert.ok(!fs.existsSync(path.join(pc.root, idA, 'lease.json')), '잠금을 풀었다');
    assert.strictEqual(a.slot.v, undefined, '탭의 포인터 칸을 비웠다');

    const c = openTab(pc);
    const early = await c.sync.switchTo(idA);
    assert.deepStrictEqual(early, { error: '서버가 복원을 지원하지 않습니다' }, '첫 session_init 전에는 서버 능력을 모른다');
    c.connect();
    const item = (await c.sync.listConversations()).find((i) => i.id === idA);
    assert.strictEqual(item.resumable, true);
    const ok = await c.sync.switchTo(idA);
    assert.ok('screen' in ok, JSON.stringify(ok));
    assert.strictEqual(c.slot.v, idA, '탭의 포인터 칸이 그 대화를 가리킨다');
    c.connect();
    await c.sync.whenIdle();
    const begin = c.sent.find((m) => m.type === 'sdk_transcript_restore_begin');
    assert.ok(begin && begin.payload.session_id === sid(1), '재연결의 session_init이 Phase 2 복원을 올린다');
    assert.strictEqual(c.sync.nextTurn(), 2, '턴 번호가 이어진다');
    assert.deepStrictEqual(await c.sync.deleteConversation(idA), { error: '지금 대화는 새로고침으로 지웁니다' });
});

test('C5 한 탭의 "모두 삭제"·보존 정리는 다른 탭의 대화 폴더도 지운다 — 그 탭은 잠금 갱신(30초) 때에야 안다', async () => {
    const pc = pcDir();
    const a = openTab(pc), b = openTab(pc);
    a.connect(); b.connect();
    await a.turn(1, sid(1), '탭 A의 일');
    await b.turn(2, sid(2), '탭 B의 일');
    const idA = a.sync.activeConversationId();
    assert.strictEqual(await b.sync.deleteAll(), 2);
    assert.ok(!fs.existsSync(path.join(pc.root, idA)), 'A의 대화 폴더가 지워졌다');
    assert.strictEqual(a.sync.activeConversationId(), idA, 'A는 아직 모른다');
    a.sync.onAppend({ id: 'late', session_id: sid(1), offset: LB, next_offset: 2 * LB, lines: [LINE] });
    await a.sync.whenIdle();
    const ack = a.acks.find((x) => x.id === 'late').ack;
    console.log('    [정보] 지워진 대화에 온 조각의 확인응답:', JSON.stringify(ack));
    assert.strictEqual(ack.ok, false);
    await a.sync.renewLease();
    assert.strictEqual(a.sync.activeConversationId(), null, '잠금 갱신에서 디스크 연결을 끊는다');
    assert.strictEqual(a.chat.length, 0, '카드는 없다(서버 세션은 그대로 기억한다)');
});

test('C6 도구 실행기를 탭끼리 공유하면 한 탭의 끊김이 다른 탭의 Bash를 죽인다 — 탭마다 두면 그렇지 않다', async () => {
    const ws = fs.mkdtempSync(path.join(os.tmpdir(), 'dp-tabs-ws-'));
    const shared = new execMod.ToolExecutor(ws);
    const run = shared.execute({ id: 'tabA-1', tool_name: 'Bash', arguments: { command: 'sleep 3; echo done-A' } });
    await new Promise((r) => setTimeout(r, 400));
    const t0 = Date.now();
    assert.strictEqual(shared.cancelAll(), 1, '탭 B가 끊기며 부른 cancelAll이 탭 A의 실행을 센다');
    const res = await run;
    assert.ok(Date.now() - t0 < 1500 && /중단했습니다/.test(res.output), `공유: 탭 A의 Bash가 중단돼야 재현이다 — ${JSON.stringify(res.output).slice(0, 80)}`);
    console.log('    [정보] 공유 실행기 — 탭 A가 받은 결과:', JSON.stringify(res.output).slice(0, 70));

    const exA = new execMod.ToolExecutor(ws), exB = new execMod.ToolExecutor(ws);
    const runA = exA.execute({ id: 'tabA-2', tool_name: 'Bash', arguments: { command: 'sleep 1; echo done-A' } });
    await new Promise((r) => setTimeout(r, 300));
    assert.strictEqual(exB.cancelAll(), 0);
    const resA = await runA;
    assert.ok(resA.success && !/중단했습니다/.test(resA.output), `분리: 탭 A의 Bash는 끝까지 돈다 — ${JSON.stringify(resA.output).slice(0, 80)}`);
});

test('C7 도구 실행기를 공유하면 턴의 묶음이 섞인다 — 탭 B의 카드에 탭 A의 수정이 실린다(분리하면 섞이지 않는다, ADR-0019)', async () => {
    const ws = fs.mkdtempSync(path.join(os.tmpdir(), 'dp-tabs-ws-'));
    const f = path.join(ws, 'a.txt');
    const write = (ex, id, content) => ex.execute({ id, tool_name: 'Write', arguments: { file_path: f, content } });

    fs.writeFileSync(f, 'v0\n');
    const shared = new execMod.ToolExecutor(ws);
    assert.ok((await write(shared, 'A', 'v1 (탭 A)\n')).success);
    assert.ok((await write(shared, 'B', 'v2 (탭 B)\n')).success);
    const mixed = shared.takeTurnChanges(false);
    assert.deepStrictEqual(await shared.revertChange(mixed.set, f), { ok: true });
    assert.strictEqual(fs.readFileSync(f, 'utf8'), 'v0\n', '공유: B만 되돌렸는데 A의 수정도 사라졌다');

    fs.writeFileSync(f, 'v0\n');
    const exA = new execMod.ToolExecutor(ws), exB = new execMod.ToolExecutor(ws);
    assert.ok((await write(exA, 'A', 'v1 (탭 A)\n')).success);
    assert.ok((await write(exB, 'B', 'v2 (탭 B)\n')).success);
    const a = exA.takeTurnChanges(false), b = exB.takeTurnChanges(false);
    assert.deepStrictEqual(await exA.revertChange(a.set, f), { ok: false, conflict: 'changed' }, '반대 순서(A를 먼저)는 B의 수정을 묻지 않고 덮지 않는다');
    assert.deepStrictEqual(await exB.revertChange(b.set, f), { ok: true });
    assert.strictEqual(fs.readFileSync(f, 'utf8'), 'v1 (탭 A)\n', '분리: B를 되돌려도 A의 수정은 남는다');
    assert.deepStrictEqual(await exA.revertChange(a.set, f), { ok: true });
    assert.strictEqual(fs.readFileSync(f, 'utf8'), 'v0\n');
});

/**
 * 탭 없는 세션 하나를 `extension.ts`의 `agent_complete` 처리 순서로 엮는다. `fixed`면 설계의 순서(표시를 내리고 턴 완료를
 * 적은 뒤 컨트롤러에 넘긴다)다.
 */
function openSession(pc, fixed) {
    const { mod: ctlMod, vscode: v } = loadTs('providers/chat-controller.ts');
    v.workspace.workspaceFolders = [{ uri: { fsPath: '/w' } }];
    const st = { running: false };
    const ws = { prompts: [], sendPrompt(...a) { ws.prompts.push(a); return true; }, send() { return true; }, manualReconnect() {} };
    let sync;
    const ctl = new ctlMod.ChatController(ws, () => { st.running = true; }, () => {}, () => sync.onRefresh(), () => {}, () => {}, () => {});
    sync = new syncMod.SdkTranscriptSync({
        store: new storeMod.SdkTranscriptStore(pc.root), sendAck: () => {}, send: () => true,
        postToChat: (m) => ctl.postMessage(m), setRestoring: () => {}, offerContinue: () => {}, log: () => {},
        settings: () => ({ enabled: true, retentionDays: 30, maxTotalMb: 500, autoContinue: true }),
        serverUrl: 'ws://srv/ws', workspace: () => '/w', clientVersion: '1.4.0',
        pointer: { get: () => pc.ptr, set: (x) => { pc.ptr = x; } }, screenTurn: () => ctl.currentTurnId(),
    });
    ctl.setTurnCounter(sync);
    const onAgentComplete = (msg) => {
        if (fixed) {
            st.running = false;
            sync.onTurnCompleted();
            ctl.postMessage(msg);
        } else {
            ctl.postMessage(msg);
            st.running = false;
            sync.onTurnCompleted();
        }
    };
    const tab = async () => {
        const w = { listener: null, postMessage() { return Promise.resolve(true); },
            onDidReceiveMessage(fn) { w.listener = fn; return { dispose() {} }; } };
        w.sub = ctl.attach(w);
        await w.listener({ type: 'webview_ready' });
        return w;
    };
    const connect = () => {
        sync.onConnection({ connected: true }, false);
        ctl.notifyConnection({ connected: true, hasEverConnected: true, reconnectAttempt: 0 });
        sync.onSessionInit(CAPS);
        ctl.postMessage({ type: 'session_init', payload: { transcript: CAPS.transcript } });
    };
    return { ctl, sync, ws, st, tab, connect, onAgentComplete };
}

async function deferredSteerAfterTabClosed(fixed) {
    const pc = pcDir();
    const s = openSession(pc, fixed);
    s.connect();
    const t = await s.tab();
    await t.listener({ type: 'user_message', prompt: '첫 작업', mode: 'agent' });
    await t.listener({ type: 'user_steer', id: 'aaaaaaaa', prompt: '보안만 봐 줘' });
    t.sub.dispose();
    s.ctl.postMessage({ type: 'steer_status', payload: { id: 'aaaaaaaa', state: 'rejected', reason: 'turn_ending' } });
    s.onAgentComplete({ type: 'agent_complete', payload: { response: '끝' } });
    await s.sync.whenIdle();
    const meta = JSON.parse(fs.readFileSync(path.join(pc.root, s.sync.activeConversationId(), 'meta.json'), 'utf8'));
    return { prompts: s.ws.prompts.length, running: s.st.running, turnsSent: meta.turns_sent, completedTurn: meta.completed_turn };
}

test('C8 탭을 닫은 세션에서 보류한 추가 지시를 확장이 새 턴으로 보내면 — 지금 순서로는 실행 표시가 내려가고 그 턴이 끝난 것으로 적힌다', async () => {
    const now = await deferredSteerAfterTabClosed(false);
    assert.strictEqual(now.prompts, 2, '확장이 보류분을 새 턴으로 보냈다(열린 탭 없음)');
    assert.strictEqual(now.turnsSent, 2);
    assert.strictEqual(now.running, false, '지금 순서: 둘째 턴이 도는데 실행 표시는 내려가 있다');
    assert.strictEqual(now.completedTurn, 2, '지금 순서: 아직 끝나지 않은 둘째 턴이 "끝난 턴"으로 적힌다');

    const fix = await deferredSteerAfterTabClosed(true);
    assert.strictEqual(fix.prompts, 2);
    assert.strictEqual(fix.running, true, '설계의 순서: 둘째 턴이 도는 동안 실행 표시가 켜져 있다');
    assert.strictEqual(fix.completedTurn, 1, '설계의 순서: 끝난 턴은 첫째 턴이다');
});
