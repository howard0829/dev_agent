/*
 * VSCode를 다시 열어도 이어가기 — Phase 3 (설계 docs/design/client-owned-transcript.html §24).
 *
 * 실물 저장소 · 동기화 · 채팅 컨트롤러 · 화면 사본 저장을 엮어 "창 하나가 일하다 닫히고, 새 창이 같은
 * 워크스페이스를 연다"를 흉내 낸다. 워크스페이스 포인터(`workspaceState`)는 두 창이 공유하는 객체로 둔다.
 *
 * ⚠ 실제 VSCode 재기동은 여기서 확인할 수 없다(--extensionTestsPath는 상태를 메모리에만 둔다 —
 *   deepassist-vscode/CLAUDE.md). 이 테스트가 고정하는 것은 우리 코드의 절차까지다.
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
const { mod: syncMod } = loadTs('transcript/sdk-transcript-sync.ts');
const { mod: persistMod } = loadTs('transcript/screen-persister.ts');
const { mod: ctlMod, vscode } = loadTs('providers/chat-controller.ts');
vscode.workspace.workspaceFolders = [{ uri: { fsPath: '/test-workspace' } }];

const SID = '4eea7587-12ec-4773-b17c-c5abfb1844a1';
const LINE = '{"type":"user","n":1}';
const LB = Buffer.byteLength(LINE + '\n');
const CAPS = { transcript: { sync: 1, restore: 1, auto_continue: true, chunk_bytes: 4096, max_restore_bytes: 1 << 20 } };
const UP = { connected: true, hasEverConnected: true, reconnectAttempt: 0 };

function fakeWebview() {
    const w = {
        posted: [], listener: null,
        postMessage(m) { w.posted.push(JSON.parse(JSON.stringify(m))); return Promise.resolve(true); },
        onDidReceiveMessage(fn) { w.listener = fn; return { dispose() {} }; },
        async fire(msg) { await w.listener(msg); },
        last(type) { return w.posted.filter((m) => m.type === type).pop(); },
    };
    return w;
}

/** 확장 호스트 하나(= 창 하나). `shared`는 같은 워크스페이스의 workspaceState와 PC의 저장소 경로다. */
function openWindow(shared, opts = {}) {
    const sent = [], offers = [], chat = [];
    const lost = { n: 0 };
    const ws = { prompts: [], sendPrompt(...a) { ws.prompts.push(a); return true; }, send() { return true; },
        manualReconnect() {} };
    let sync;
    const ctl = new ctlMod.ChatController(ws, () => {}, () => {}, () => sync.onRefresh(), () => {}, () => {}, () => {});
    sync = new syncMod.SdkTranscriptSync({
        store: new storeMod.SdkTranscriptStore(shared.root),
        sendAck: () => {},
        send: (type, id, payload) => {
            sent.push({ type, id, payload });
            if (type === 'sdk_transcript_restore_end' && !opts.noAnswer) setImmediate(() => sync.onRestoreResult({ id, ok: true }));
            return true;
        },
        postToChat: (m) => { chat.push(m); ctl.postMessage(m); },
        setRestoring: (on) => ctl.setRestoring(on),
        offerContinue: (o) => { offers.push(o); ctl.setContinueOffer(o); },
        log: () => {},
        settings: () => ({ enabled: true, retentionDays: 3, maxTotalMb: 500, autoContinue: true }),
        serverUrl: opts.serverUrl || 'ws://srv/ws', workspace: () => opts.workspace || '/w', clientVersion: '1.0.36',
        pointer: { get: () => shared.ptr, set: (v) => { shared.ptr = v; } },
        restoreWaitMs: opts.restoreWaitMs ?? 500,
        onLeaseLost: () => { lost.n += 1; },
        refreshPolicy: opts.refreshPolicy,
        screenTurn: () => ctl.currentTurnId(),
    });
    ctl.setTurnCounter(sync);
    ctl.onBeforeReset((screen) => { if (opts.refreshPolicy && opts.refreshPolicy() === 'keep') sync.archiveScreen(screen()); });
    const persister = new persistMod.ScreenPersister({
        source: ctl.screenSource(), canSave: () => sync.canSaveScreen(), save: (s) => sync.saveScreen(s),
        log: () => {}, historyDelayMs: 5, openDelayMs: 5,
    });
    ctl.onTranscriptChange(() => persister.schedule());
    const tab = async () => {
        const w = fakeWebview();
        ctl.attach(w);
        await w.fire({ type: 'webview_ready' });
        return w;
    };
    const connect = () => {
        sync.onConnection({ connected: true }, false);
        ctl.notifyConnection(UP);
        sync.onSessionInit(CAPS);
        ctl.postMessage({ type: 'session_init', payload: { transcript: CAPS.transcript } });
    };
    const shutdown = async () => { sync.stopWaiting(); await persister.dispose(); await sync.dispose(); };
    return { ctl, sync, persister, sent, offers, chat, tab, connect, shutdown, lost };
}

function sharedPc() {
    return { root: fs.mkdtempSync(path.join(os.tmpdir(), 'dp-restart-')), ptr: undefined };
}

/** 첫 창 — 한 턴을 끝내고, 둘째 턴 도중에 VSCode가 닫힌다. */
async function workThenClose(shared) {
    const w1 = openWindow(shared);
    w1.connect();
    const t = await w1.tab();
    await t.fire({ type: 'user_message', prompt: '첫 질문', mode: 'agent' });
    w1.sync.onAppend({ id: 'a1', session_id: SID, offset: 0, next_offset: LB, lines: [LINE] });
    w1.ctl.postMessage({ type: 'agent_text', payload: { text: '첫 답', block_id: 1, channel: 'answer' } });
    w1.ctl.postMessage({ type: 'agent_complete', payload: { response: '첫 답' } });
    w1.sync.onCommit({ client_turn: 1, resume_session_id: SID, restorable: true,
        files: [{ session_id: SID, subpath: '', size: LB }] });
    await t.fire({ type: 'user_message', prompt: '둘째 작업', mode: 'agent' });
    w1.sync.onAppend({ id: 'a2', session_id: SID, offset: LB, next_offset: 2 * LB, lines: [LINE] });
    await w1.sync.whenIdle();
    await w1.shutdown();
    return w1;
}

test('VSCode를 닫았다 열면 화면과 맥락이 함께 돌아온다 — 재시작으로 끊긴 턴은 제안만', async () => {
    const shared = sharedPc();
    const w1 = await workThenClose(shared);
    const id = shared.ptr;
    assert.ok(id, '활성 대화를 워크스페이스 포인터에 남긴다');
    assert.ok(fs.existsSync(path.join(shared.root, id, 'screen.json')), '종료 때 화면 사본을 쓴다');
    assert.ok(!fs.existsSync(path.join(shared.root, id, 'lease.json')), '종료 때 잠금을 푼다');

    const w2 = openWindow(shared);
    const adopted = await w2.sync.adopt();
    assert.ok(adopted && adopted.screen, '대화를 되찾고 화면 사본을 읽는다');
    assert.strictEqual(w2.ctl.restoreScreen(adopted.screen, syncMod.RESTART_INTERRUPTED_REASON), true);
    const t2 = await w2.tab();
    const hist = t2.last('transcript_replay').payload.history;
    assert.deepStrictEqual(hist.filter((e) => e.kind === 'user').map((e) => e.text), ['첫 질문', '둘째 작업']);
    assert.strictEqual(hist.at(-1).kind, 'turn_interrupted');
    assert.strictEqual(hist.at(-1).reason, syncMod.RESTART_INTERRUPTED_REASON);

    w2.connect();
    await w2.sync.whenIdle();
    const begin = w2.sent.find((m) => m.type === 'sdk_transcript_restore_begin');
    assert.ok(begin, '연결되면 Phase 2 복원으로 맥락을 되살린다');
    assert.strictEqual(begin.payload.partial, true);
    assert.strictEqual(begin.payload.total_bytes, 2 * LB);
    const offer = w2.offers.filter(Boolean).at(-1);
    assert.strictEqual(offer.auto, false, '창을 닫은 것은 사용자다 — 자동으로 다시 시작하지 않는다(D17 ①)');
    assert.match(offer.reason, /다시 시작/);
    assert.strictEqual(offer.prompt, syncMod.RESUME_PROMPT, '끊김이 아닌데 "연결이 끊겨"라고 모델에게 말한다');
    assert.strictEqual(w2.sync.nextTurn(), 3, '턴 번호가 이어진다');
    assert.strictEqual(w1.chat.length + w2.chat.length, 0, '맥락을 잃지 않았으므로 어긋남 카드가 없다');
    await w2.shutdown();
});

test('같은 워크스페이스를 연 두 번째 창은 쥐어진 대화를 되찾지 않는다 — 서로를 4409로 쫓아내는 순환 방지', async () => {
    const shared = sharedPc();
    await workThenClose(shared);
    const w2 = openWindow(shared);
    assert.ok(await w2.sync.adopt());
    const w3 = openWindow(shared);
    assert.strictEqual(await w3.sync.adopt(), null);
    assert.strictEqual(w3.sync.activeConversationId(), null);
    assert.ok(shared.ptr, '그 포인터는 살아 있는 창의 것이다 — 지우지 않는다');
    await w2.shutdown();
    assert.ok(await openWindow(shared).sync.adopt(), '쥔 창이 닫히면 다음 창이 되찾는다');
});

test('잠금을 잃은 창은 그 대화를 놓고 채팅에 알린다', async () => {
    const shared = sharedPc();
    await workThenClose(shared);
    const w2 = openWindow(shared);
    await w2.sync.adopt();
    const id = shared.ptr;
    fs.writeFileSync(path.join(shared.root, id, 'lease.json'),
        JSON.stringify({ owner: 'other-window', pid: process.pid, renewed_at: Date.now() }));
    await w2.sync.renewLease();
    assert.strictEqual(w2.sync.activeConversationId(), null);
    assert.strictEqual(w2.chat.at(-1).payload.message, syncMod.LEASE_LOST_MESSAGE);
    assert.strictEqual(w2.lost.n, 1, '서버 세션을 새로 시작해야 "새 대화로 처리합니다"가 사실이 된다');
    assert.strictEqual(JSON.parse(fs.readFileSync(path.join(shared.root, id, 'meta.json'))).state, 'active',
        '닫지 않는다 — 다른 창이 쓰고 있다');
});

test('새로고침·닫힌 대화·서버 변경이면 되찾지 않는다', async () => {
    const a = sharedPc();
    await workThenClose(a);
    const w = openWindow(a);
    await w.sync.adopt();
    w.sync.onRefresh();
    await w.sync.whenIdle();
    assert.strictEqual(a.ptr, undefined, '새로고침한 대화는 지웠다 — 포인터도 거둔다');

    const b = sharedPc();
    await workThenClose(b);
    const id = b.ptr;
    const meta = path.join(b.root, id, 'meta.json');
    const m = JSON.parse(fs.readFileSync(meta));
    fs.writeFileSync(meta, JSON.stringify({ ...m, server_url: 'ws://other/ws' }));
    assert.strictEqual(await openWindow(b).sync.adopt(), null);
    assert.strictEqual(b.ptr, undefined);
    assert.strictEqual(JSON.parse(fs.readFileSync(meta)).state, 'closed', '서버 주소가 바뀌면 그 대화를 닫는다');
});

test('열린 채팅이 이미 있으면 화면 사본을 덮지 않는다 — 리플레이는 ready 때 한 번이다', async () => {
    const shared = sharedPc();
    await workThenClose(shared);
    const w2 = openWindow(shared);
    const adopted = await w2.sync.adopt();
    await w2.tab();
    assert.strictEqual(w2.ctl.restoreScreen(adopted.screen, 'x'), false);
});


// ── 3단계 사후 검증이 찾은 결함 ──

test('다른 창이 대화를 지웠으면(모두 삭제·보존 정리) "이어받았다" 카드를 띄우지 않는다 — 디스크 연결만 끊는다', async () => {
    const shared = sharedPc();
    await workThenClose(shared);
    const w2 = openWindow(shared);
    await w2.sync.adopt();
    const id = shared.ptr;
    fs.rmSync(path.join(shared.root, id), { recursive: true });
    await w2.sync.renewLease();
    assert.deepStrictEqual(w2.chat, []);
    assert.strictEqual(w2.lost.n, 0, '빼앗긴 것이 아니다 — 서버 세션을 끊을 이유가 없다');
    assert.strictEqual(w2.sync.activeConversationId(), null);
    assert.strictEqual(shared.ptr, undefined);
});

test('같은 PC의 다른 창이 이어받아 퇴거(4409)됐으면 그 창의 대화를 닫거나 포인터를 거두지 않는다', async () => {
    const shared = sharedPc();
    await workThenClose(shared);
    const a = openWindow(shared);
    await a.sync.adopt();
    a.connect();
    await a.sync.whenIdle();
    const id = shared.ptr;
    fs.writeFileSync(path.join(shared.root, id, 'lease.json'),
        JSON.stringify({ owner: 'x', pid: process.pid, renewed_at: 0 }));
    const b = openWindow(shared);
    assert.ok(await b.sync.adopt());
    a.sync.onConnection({ connected: false, evicted: true }, false);
    a.sync.onConnection({ connected: true }, false);
    a.sync.onSessionInit(CAPS);
    await a.sync.whenIdle();
    const meta = JSON.parse(fs.readFileSync(path.join(shared.root, id, 'meta.json')));
    assert.strictEqual(meta.state, 'active', '이긴 창이 재시작 뒤 이어가지 못하게 된다');
    assert.strictEqual(shared.ptr, id);
    await b.shutdown();
    assert.ok(await openWindow(shared).sync.adopt(), '이긴 창이 닫힌 뒤에도 되찾을 수 있다');
});

test('기동은 정리(prune)를 기다리지 않는다 — 되찾을 것이 없으면 곧바로 끝나고, 보존 기간은 되찾기가 본다', async () => {
    const shared = sharedPc();
    const w = openWindow(shared);
    const store = w.sync['deps'].store;
    store.prune = () => new Promise((r) => setTimeout(() => r([]), 400));
    void w.sync.prune();
    const t0 = Date.now();
    assert.strictEqual(await w.sync.adopt(), null);
    assert.ok(Date.now() - t0 < 100, `${Date.now() - t0}ms`);

    const old = sharedPc();
    await workThenClose(old);
    const meta = path.join(old.root, old.ptr, 'meta.json');
    const m = JSON.parse(fs.readFileSync(meta));
    fs.writeFileSync(meta, JSON.stringify({ ...m, updated_at: Date.now() - 4 * 86_400_000 }));
    assert.strictEqual(await openWindow(old).sync.adopt(), null, '보존 기간이 지난 대화는 되찾지 않는다');
});

test('종료는 복원 결과를 기다리지 않는다 — 대화는 남아 다음 기동이 이어간다', async () => {
    const shared = sharedPc();
    await workThenClose(shared);
    const w = openWindow(shared, { noAnswer: true, restoreWaitMs: 60_000 });
    await w.sync.adopt();
    w.connect();
    while (!w.sent.some((m) => m.type === 'sdk_transcript_restore_end')) await new Promise((r) => setImmediate(r));
    const t0 = Date.now();
    await w.shutdown();
    assert.ok(Date.now() - t0 < 500, `${Date.now() - t0}ms`);
    assert.ok(await openWindow(shared).sync.adopt(), '끊김으로 끝냈으므로 대화는 닫히지 않았다');
});

test('두 번째 창의 새 대화가 살아 있는 첫 창의 포인터를 덮지 않는다 — 첫 창이 닫히면 넘겨받는다', async () => {
    const shared = sharedPc();
    await workThenClose(shared);
    const a = openWindow(shared);
    await a.sync.adopt();
    const aId = shared.ptr;
    const b = openWindow(shared);
    assert.strictEqual(await b.sync.adopt(), null);
    b.connect();
    const t = await b.tab();
    await t.fire({ type: 'user_message', prompt: 'B의 일', mode: 'agent' });
    await b.sync.whenIdle();
    assert.strictEqual(shared.ptr, aId, '살아 있는 창의 대화를 재시작 뒤 잃는다');
    await a.shutdown();
    await b.sync.renewLease();
    assert.strictEqual(shared.ptr, b.sync.activeConversationId(), '마지막까지 살아 있는 창이 넘겨받는다');
});

test('"모두 삭제"가 큐에 남은 대화 생성과 겹쳐도 지운 대화를 가리키지 않는다', async () => {
    const shared = sharedPc();
    const w = openWindow(shared);
    w.connect();
    const t = await w.tab();
    await t.fire({ type: 'user_message', prompt: 'q', mode: 'agent' });   // 생성이 큐에 있다
    await w.sync.deleteAll();
    assert.strictEqual(shared.ptr, undefined);
    assert.strictEqual(w.sync.activeConversationId(), null);
});

test('손상된 화면 사본은 던지지 않는다 — 맞는 항목만 되살리고 모드도 맞춘다', async () => {
    const shared = sharedPc();
    const w = openWindow(shared);
    const ok = w.ctl.restoreScreen({ version: 1, turn_seq: 1, truncated: false,
        closed: [{ kind: 'user', turn: 1, at: 1, text: '대화', mode: 'chat' }, null, { kind: 'msg' }],
        open: { id: 2, entries: [null, 7, { kind: 'user', turn: 2, at: 2, text: '열린', mode: 'chat' }] } }, 'x');
    assert.strictEqual(ok, true);
    const tab = await w.tab();
    const hist = tab.last('transcript_replay').payload.history;
    assert.deepStrictEqual(hist.filter((e) => e.kind === 'user').map((e) => e.text), ['대화', '열린']);
    assert.strictEqual(tab.last('mode_sync').payload.mode, 'chat', '되살린 화면의 모드로 맞춘다');
});

test('잠금을 잃은 창은 재접속해도 복원하지 않는다 — 올리면 새 주인 창을 4409로 쫓아낸다', async () => {
    const shared = sharedPc();
    await workThenClose(shared);
    const a = openWindow(shared);
    await a.sync.adopt();
    const id = shared.ptr;
    // A가 잠든 사이 잠금이 묵어 B가 가져갔다 — A의 재접속이 갱신 타이머보다 빠르다
    fs.writeFileSync(path.join(shared.root, id, 'lease.json'),
        JSON.stringify({ owner: 'x', pid: process.pid, renewed_at: 0 }));
    const b = openWindow(shared);
    assert.ok(await b.sync.adopt());
    a.connect();
    await a.sync.whenIdle();
    assert.deepStrictEqual(a.sent.filter((m) => m.type.startsWith('sdk_transcript_restore')), []);
    assert.strictEqual(a.chat.at(-1).payload.message, syncMod.LEASE_TAKEN_MESSAGE);
    assert.strictEqual(JSON.parse(fs.readFileSync(path.join(shared.root, id, 'meta.json'))).state, 'active');
});

test('다른 창이 쥔 대화에는 meta도 화면 사본도 쓰지 않는다(퇴거된 창의 늦은 쓰기)', async () => {
    const shared = sharedPc();
    await workThenClose(shared);
    const a = openWindow(shared);
    await a.sync.adopt();
    const id = shared.ptr;
    const screen = path.join(shared.root, id, 'screen.json');
    const before = fs.readFileSync(screen, 'utf8');
    fs.writeFileSync(path.join(shared.root, id, 'lease.json'),
        JSON.stringify({ owner: 'B', pid: process.pid, renewed_at: Date.now() }));
    a.sync.onConnection({ connected: true }, false);
    a.sync.onConnection({ connected: false }, true);         // 퇴거 — 실행 중이었다
    await a.sync.saveScreen({ history: { version: 1, closed: [], turn_seq: 9, truncated: false } });
    await a.sync.whenIdle();
    const meta = JSON.parse(fs.readFileSync(path.join(shared.root, id, 'meta.json')));
    assert.strictEqual(meta.interrupted_by, '', 'B의 대화에 A의 "끊김으로 중단"이 적혔다');
    assert.strictEqual(fs.readFileSync(screen, 'utf8'), before, 'B의 화면 사본을 덮었다');
});


// ── Phase 4 — 대화 목록 (설계 §27) ──

/** 지금 창에서 턴 하나를 끝낸다(제목·commit 포함). */
async function finishTurn(w, prompt, offset) {
    const t = await w.tab();
    await t.fire({ type: 'user_message', prompt, mode: 'agent' });
    w.sync.onAppend({ id: `a${offset}`, session_id: SID, offset: offset * LB, next_offset: (offset + 1) * LB, lines: [LINE] });
    w.ctl.postMessage({ type: 'agent_text', payload: { text: `${prompt}의 답`, block_id: offset, channel: 'answer' } });
    w.ctl.postMessage({ type: 'agent_complete', payload: { response: '' } });
    w.sync.onTurnCompleted();
    w.sync.onCommit({ client_turn: 1, resume_session_id: SID, restorable: true,
        files: [{ session_id: SID, subpath: '', size: (offset + 1) * LB }] });
    await w.sync.whenIdle();
    await w.persister.flush();
}

test('목록 — 첫 메시지가 제목이고, "새 대화"는 지금 대화를 남기며, 고르면 그 대화의 화면과 맥락이 돌아온다', async () => {
    const shared = sharedPc();
    const w = openWindow(shared);
    w.connect();
    await finishTurn(w, '첫 대화의 질문\n둘째 줄', 0);
    const firstId = w.sync.activeConversationId();

    // 새 대화 시작 — 확장 명령과 같은 순서
    w.sync.onRefresh('keep');
    w.ctl.replaceScreen(null, '');
    w.connect();
    await finishTurn(w, '두 번째 대화', 0);
    let list = await w.sync.listConversations();
    assert.deepStrictEqual(list.map((i) => i.title), ['두 번째 대화', '첫 대화의 질문'], '최근 순 · 첫 줄만');
    const [cur, old] = list;
    assert.strictEqual(cur.current, true);
    assert.strictEqual(old.resumable, true, old.why);

    const tab = await w.tab();
    const r = await w.sync.switchTo(firstId);
    assert.ok(!('error' in r), r.error);
    w.ctl.replaceScreen(r.screen, syncMod.SWITCHED_INTERRUPTED_REASON);
    const replay = tab.last('transcript_replay').payload.history;
    assert.deepStrictEqual(replay.filter((e) => e.kind === 'user').map((e) => e.text), ['첫 대화의 질문\n둘째 줄'],
        '열린 탭이 고른 대화의 화면을 다시 받는다');
    assert.strictEqual(shared.ptr, firstId, '이 워크스페이스의 활성 대화가 바뀐다');
    list = await w.sync.listConversations();
    const second = list.find((i) => i.title === '두 번째 대화');
    assert.strictEqual(second.state, 'closed', '지금 대화는 지우지 않고 닫아 남긴다');
    assert.strictEqual(second.resumable, true, '남긴 대화는 다시 고를 수 있다');

    w.connect();
    await w.sync.whenIdle();
    const begin = w.sent.filter((m) => m.type === 'sdk_transcript_restore_begin').at(-1);
    assert.ok(begin, '고른 대화의 맥락을 Phase 2 복원으로 되살린다');
    assert.strictEqual(begin.payload.total_bytes, LB);
});

test('목록 — 이어갈 수 없는 대화는 이유를 단다(다른 창 · 다른 서버 · 다른 워크스페이스 · 복원 불가)', async () => {
    const shared = sharedPc();
    await workThenClose(shared);                              // 대화 X (화면·턴 있음)
    const held = openWindow(shared);
    await held.sync.adopt();                                   // 다른 창이 X를 쥐고 있다
    const other = sharedPc();
    other.root = shared.root;                                  // 같은 PC 저장소, 다른 워크스페이스 포인터
    const w = openWindow(other, { workspace: '/w' });
    w.connect();
    let it = (await w.sync.listConversations())[0];
    assert.match(it.why, /다른 창/);
    assert.ok(!('screen' in await w.sync.switchTo(it.id)));
    await held.shutdown();
    const ws2 = openWindow(other, { workspace: '/other' });
    ws2.connect();
    assert.match((await ws2.sync.listConversations())[0].why, /다른 워크스페이스/);
    const sv2 = openWindow(other, { serverUrl: 'ws://elsewhere/ws' });
    sv2.connect();
    assert.match((await sv2.sync.listConversations())[0].why, /다른 서버/);
    const id = (await w.sync.listConversations())[0].id;
    const meta = path.join(shared.root, id, 'meta.json');
    const m = JSON.parse(fs.readFileSync(meta));
    fs.writeFileSync(meta, JSON.stringify({ ...m, restorable: false, reason: 'too_large' }));
    it = (await w.sync.listConversations())[0];
    assert.match(it.why, /복원할 수 없습니다 — 기록이 복원 상한보다 큽니다/);
});

test('목록 — 지울 수 있는 것만 지운다(지금 대화 · 다른 창의 대화는 안 된다)', async () => {
    const shared = sharedPc();
    await workThenClose(shared);
    const w = openWindow(shared);
    await w.sync.adopt();
    const id = shared.ptr;
    assert.match((await w.sync.deleteConversation(id)).error, /지금 대화/);
    w.sync.onRefresh('keep');
    await w.sync.whenIdle();
    const h = openWindow(shared);
    h.connect();
    const r = await h.sync.switchTo(id);
    assert.ok(!('error' in r), r.error);
    assert.match((await w.sync.deleteConversation(id)).error, /다른 창/);
    await h.shutdown();
    assert.deepStrictEqual(await w.sync.deleteConversation(id), {});
    assert.ok(!fs.existsSync(path.join(shared.root, id)));
    assert.strictEqual(shared.ptr, undefined, '지운 대화를 가리키는 포인터를 거둔다');
});

test('새로고침 정책 — 기본은 지우고(D16), 설정이 keep이면 목록에 남긴다', async () => {
    for (const [policy, kept] of [[undefined, false], [() => 'keep', true]]) {
        const shared = sharedPc();
        const w = openWindow(shared, { refreshPolicy: policy });
        w.connect();
        await finishTurn(w, 'q', 0);
        const id = w.sync.activeConversationId();
        w.sync.onRefresh();
        await w.sync.whenIdle();
        assert.strictEqual(fs.existsSync(path.join(shared.root, id)), kept);
    }
});

test('목록에서 고른 대화의 중단된 턴은 자동으로 이어가지 않는다 — 고른 것은 사용자다(D17 ①)', async () => {
    const shared = sharedPc();
    await workThenClose(shared);                              // 둘째 턴 도중에 닫혔다
    const w = openWindow(shared);
    w.connect();
    const id = (await w.sync.listConversations())[0].id;
    const r = await w.sync.switchTo(id);
    assert.ok(!('error' in r), r.error);
    w.ctl.replaceScreen(r.screen, syncMod.SWITCHED_INTERRUPTED_REASON);
    w.connect();
    await w.sync.whenIdle();
    const offer = w.offers.filter(Boolean).at(-1);
    assert.strictEqual(offer.auto, false);
    assert.match(offer.reason, /목록에서 고른/);
    assert.strictEqual(offer.prompt, syncMod.RESUME_PROMPT);
});


// ── 4단계 사후 검증(2026-10-11)이 찾은 결함 ──

const SID_B = '0b0b0b0b-0000-4000-8000-000000000000';

test('전환 뒤 늦게 온 이전 대화의 조각·commit은 이전 대화로 간다 — 고른 대화에 섞이지 않는다', async () => {
    const shared = sharedPc();
    const w = openWindow(shared);
    w.connect();
    await finishTurn(w, 'A의 질문', 0);
    const aId = w.sync.activeConversationId();
    w.sync.onRefresh('keep');
    w.ctl.replaceScreen(null, '');
    w.connect();
    // B 대화 — 다른 SDK 세션
    const t = await w.tab();
    await t.fire({ type: 'user_message', prompt: 'B의 질문', mode: 'agent' });
    const bLine = '{"type":"user","conv":"B"}';
    const bLB = Buffer.byteLength(bLine + '\n');
    w.sync.onAppend({ id: 'b0', session_id: SID_B, offset: 0, next_offset: bLB, lines: [bLine] });
    w.sync.onCommit({ client_turn: 1, resume_session_id: SID_B, restorable: true, files: [{ session_id: SID_B, subpath: '', size: bLB }] });
    w.sync.onTurnCompleted();
    await w.sync.whenIdle();
    // A로 전환 — 소켓은 아직 B의 서버 세션이다. B의 마지막 조각이 늦게 온다.
    const r = await w.sync.switchTo(aId);
    assert.ok(!('error' in r), r.error);
    // 서버는 gap 응답을 받으면 처음부터 다시 보내고(재전송), 이어 commit을 보낸다 — 모두 B의 것이다.
    const late = '{"type":"assistant","conv":"B"}';
    const all = [bLine, late];
    const allLB = Buffer.byteLength(all.map((l) => l + '\n').join(''));
    w.sync.onAppend({ id: 'b1', session_id: SID_B, offset: 0, next_offset: allLB, lines: all });
    w.sync.onCommit({ client_turn: 1, resume_session_id: SID_B, restorable: true, files: [{ session_id: SID_B, subpath: '', size: allLB }] });
    await w.sync.whenIdle();
    const metaA = JSON.parse(fs.readFileSync(path.join(shared.root, aId, 'meta.json')));
    assert.strictEqual(metaA.main_session_id, SID, '늦은 조각이 고른 대화의 복원 대상을 바꿨다');
    assert.ok(!fs.existsSync(path.join(shared.root, aId, `${SID_B}.jsonl`)), '이전 대화의 기록이 고른 대화에 섞였다');
    w.connect();
    await w.sync.whenIdle();
    const begin = w.sent.filter((m) => m.type === 'sdk_transcript_restore_begin').at(-1);
    assert.strictEqual(begin.payload.session_id, SID, '고른 대화의 맥락을 올린다');
});

test('보관 정책의 새로고침은 비우기 직전의 화면을 남긴다 — 다시 고르면 끝난 턴이 그대로 보인다', async () => {
    const shared = sharedPc();
    const w = openWindow(shared, { refreshPolicy: () => 'keep' });
    w.connect();
    const t = await w.tab();
    await t.fire({ type: 'user_message', prompt: '하나뿐인 질문', mode: 'agent' });
    w.sync.onAppend({ id: 'a0', session_id: SID, offset: 0, next_offset: LB, lines: [LINE] });
    w.ctl.postMessage({ type: 'agent_text', payload: { text: '답', block_id: 1, channel: 'answer' } });
    w.ctl.postMessage({ type: 'agent_complete', payload: { response: '답' } });
    w.sync.onCommit({ client_turn: 1, resume_session_id: SID, restorable: true, files: [{ session_id: SID, subpath: '', size: LB }] });
    const id = w.sync.activeConversationId() || (await w.sync.whenIdle(), w.sync.activeConversationId());
    await t.fire({ type: 'reset_chat' });                    // 답 직후 새로고침 — 화면 저장(스로틀)이 아직이다
    await w.sync.whenIdle();
    const w2 = openWindow(shared, { refreshPolicy: () => 'keep' });
    w2.connect();
    const r = await w2.sync.switchTo(id);
    assert.ok(!('error' in r), r.error);
    w2.ctl.replaceScreen(r.screen, syncMod.SWITCHED_INTERRUPTED_REASON);
    const tab2 = await w2.tab();
    const kinds = tab2.last('transcript_replay').payload.history.map((e) => (e.kind === 'msg' ? e.type : e.kind));
    assert.deepStrictEqual(kinds, ['user', 'agent_text', 'agent_complete'], '빈 화면이거나 끝난 턴이 "중단"으로 보였다');
});

test('다른 PC가 이어받아 닫힌 대화는 목록에서 이어갈 수 없다 — 올리면 서로 4409로 쫓아낸다', async () => {
    const shared = sharedPc();
    await workThenClose(shared);
    const id = shared.ptr;
    const meta = path.join(shared.root, id, 'meta.json');
    fs.writeFileSync(meta, JSON.stringify({ ...JSON.parse(fs.readFileSync(meta)), state: 'closed', closed_reason: 'evicted' }));
    const w = openWindow(shared);
    w.connect();
    const it = (await w.sync.listConversations()).find((i) => i.id === id);
    assert.strictEqual(it.resumable, false);
    assert.match(it.why, /다른 PC/);
});

test('퇴거(4409) 직후 다른 대화를 골라도 그 대화를 닫지 않는다 — 남은 퇴거 표시를 지운다', async () => {
    const shared = sharedPc();
    await workThenClose(shared);
    const target = shared.ptr;
    const w = openWindow(shared);
    w.connect();
    await finishTurn(w, '지금 대화', 0);
    w.sync.onConnection({ connected: false, evicted: true }, false);    // 4409
    const r = await w.sync.switchTo(target);
    assert.ok(!('error' in r), r.error);
    w.connect();
    await w.sync.whenIdle();
    assert.ok(w.sent.some((m) => m.type === 'sdk_transcript_restore_begin'), '고른 대화를 퇴거로 닫았다');
    assert.strictEqual(w.sync.activeConversationId(), target);
});

test('목록 전환은 살아 있는 다른 창의 포인터를 덮지 않는다', async () => {
    const shared = sharedPc();
    await workThenClose(shared);
    const z = shared.ptr;
    const a = openWindow(shared);
    a.connect();
    await finishTurn(a, 'X', 0);                             // a가 X를 쥐고 포인터를 쥔다
    const x = shared.ptr;
    assert.notStrictEqual(x, z);
    const b = openWindow(shared);
    b.connect();
    const r = await b.sync.switchTo(z);
    assert.ok(!('error' in r), r.error);
    assert.strictEqual(shared.ptr, x, '살아 있는 창의 대화를 재시작 뒤 잃는다');
});

test('디스크에 남은 빈 대화(보낸 메시지 없음)는 목록에 싣지 않는다', async () => {
    const shared = sharedPc();
    await new storeMod.SdkTranscriptStore(shared.root).create('ws://srv/ws', '/w', '1.0.35');   // 이전 버전이 남긴 빈 대화
    const w = openWindow(shared);
    w.connect();
    assert.deepStrictEqual(await w.sync.listConversations(), []);
});

test('보낸 메시지가 없는 대화는 보관하지도 목록에 싣지도 않는다', async () => {
    const shared = sharedPc();
    const w = openWindow(shared);
    w.connect();
    w.sync.nextTurn();                                       // 대화는 만들어졌지만 보내지 못했다
    await w.sync.whenIdle();
    const id = w.sync.activeConversationId();
    w.sync.onRefresh('keep');
    await w.sync.whenIdle();
    assert.ok(!fs.existsSync(path.join(shared.root, id)));
    assert.deepStrictEqual(await w.sync.listConversations(), []);
});

test('맥락을 잃은 뒤 시작한 대화의 화면 사본에는 이전 대화의 턴이 들어가지 않는다', async () => {
    const shared = sharedPc();
    const w = openWindow(shared);
    w.connect();
    await finishTurn(w, '잃어버린 대화', 0);
    // 맥락을 잃었다(복원 불가 서버로 재접속) — 화면에는 이전 턴과 카드가 남는다
    w.sync.onConnection({ connected: false }, false);
    w.sync.onConnection({ connected: true }, false);
    w.sync.onSessionInit({ transcript: { sync: 1 } });
    w.ctl.postMessage({ type: 'session_init', payload: { transcript: { sync: 1 } } });
    await w.sync.whenIdle();
    await finishTurn(w, '새로 시작한 대화', 0);
    const id = w.sync.activeConversationId();
    const screen = await (new storeMod.SdkTranscriptStore(shared.root)).readScreen(id);
    const w2 = openWindow(shared);
    w2.connect();
    const meta = JSON.parse(fs.readFileSync(path.join(shared.root, id, 'meta.json')));
    assert.ok(meta.screen_from_turn > 1);
    // 목록에서 고르면 그 대화의 몫만 보인다
    w.sync.onRefresh('keep');
    await w.sync.whenIdle();
    const r = await w2.sync.switchTo(id);
    assert.ok(!('error' in r), r.error);
    w2.ctl.replaceScreen(r.screen, syncMod.SWITCHED_INTERRUPTED_REASON);
    const users = (await w2.tab()).last('transcript_replay').payload.history.filter((e) => e.kind === 'user').map((e) => e.text);
    assert.deepStrictEqual(users, ['새로 시작한 대화'], '모델이 모르는 턴이 보였다');
    assert.ok(screen, 'sanity');
});

test('전환 전 마지막 commit을 기다린다 — 오면 곧바로, 안 오면 상한까지만', async () => {
    const shared = sharedPc();
    const w = openWindow(shared);
    w.connect();
    const t = await w.tab();
    await t.fire({ type: 'user_message', prompt: 'q', mode: 'agent' });
    await w.sync.whenIdle();
    let t0 = Date.now();
    await w.sync.waitForCommit(300);
    assert.ok(Date.now() - t0 >= 250, '아직 commit 전인데 기다리지 않았다');
    w.sync.onCommit({ client_turn: 1, resume_session_id: SID, restorable: true, files: [] });
    await w.sync.whenIdle();
    t0 = Date.now();
    await w.sync.waitForCommit(3000);
    assert.ok(Date.now() - t0 < 300);
});

// ── 복원에 실패해 닫힌 대화(P4-3 "복원 가능") — commit의 restorable은 복원 실패를 반영하지 않는다 ──

/** 한 턴을 동기화한 대화를 재접속 복원에서 `reason`으로 실패시키고, 새 대화에서 한 턴을 돈다. 실패한 대화 id. */
async function failRestoreThenMoveOn(w, t, reason) {
    await t.fire({ type: 'user_message', prompt: '큰 작업', mode: 'agent' });
    w.sync.onAppend({ id: 'a1', session_id: SID, offset: 0, next_offset: LB, lines: [LINE] });
    w.ctl.postMessage({ type: 'agent_complete', payload: { response: 'ok' } });
    w.sync.onCommit({ client_turn: 1, resume_session_id: SID, restorable: true, files: [{ session_id: SID, subpath: '', size: LB }] });
    await w.sync.whenIdle();
    const failedId = w.sync.activeConversationId();
    w.sync.onConnection({ connected: false }, false); w.ctl.notifyConnection({ connected: false });
    w.connect();
    await new Promise((r) => setTimeout(r, 30));
    const begin = w.sent.find((m) => m.type === 'sdk_transcript_restore_begin');
    w.sync.onRestoreResult({ id: begin.id, ok: false, reason });
    await w.sync.whenIdle();
    await t.fire({ type: 'user_message', prompt: '새 작업', mode: 'agent' });
    w.sync.onAppend({ id: 'a2', session_id: 'aaaaaaaa-12ec-4773-b17c-c5abfb1844a1', offset: 0, next_offset: LB, lines: [LINE] });
    w.ctl.postMessage({ type: 'agent_complete', payload: { response: 'ok' } });
    await w.sync.whenIdle();
    return failedId;
}

test('Phase 4 — 같은 사본으로는 다시 실패할 사유(too_large)로 닫힌 대화는 목록에서 고를 수 없다', async () => {
    const shared = sharedPc();
    const w = openWindow(shared, { noAnswer: true });
    w.connect();
    const failedId = await failRestoreThenMoveOn(w, await w.tab(), 'too_large');
    const it = (await w.sync.listConversations()).find((i) => i.id === failedId);
    assert.strictEqual(it.resumable, false);
    assert.match(it.why, /복원 상한/);
    const r = await w.sync.switchTo(failedId);
    assert.ok('error' in r, '고를 수 없는 대화로 전환됐다');
    await w.shutdown();
});

test('Phase 4 — 일시적 사유(timeout)로 복원에 실패한 대화는 다시 고를 수 있다', async () => {
    const shared = sharedPc();
    const w = openWindow(shared, { noAnswer: true });
    w.connect();
    const failedId = await failRestoreThenMoveOn(w, await w.tab(), 'timeout');
    const it = (await w.sync.listConversations()).find((i) => i.id === failedId);
    assert.strictEqual(it.resumable, true, it.why);
    await w.shutdown();
});

// ── 스킬로 시작한 대화의 제목 (docs/design/skills-ui.html §10) ──
// 음성 대조(2026-10-11): 구현 전 sdk-transcript-sync로 돌리면 본문 없는 스킬 대화가 "(제목 없음)", 본문 있는
// 스킬 대화가 본문만 제목이 되어 실패한다.

async function finishSkillTurn(w, prompt, skill) {
    const t = await w.tab();
    await t.fire({ type: 'user_message', prompt, mode: 'agent', skill });
    w.sync.onAppend({ id: 'a0', session_id: SID, offset: 0, next_offset: LB, lines: [LINE] });
    w.ctl.postMessage({ type: 'agent_complete', payload: { response: '' } });
    w.sync.onTurnCompleted();
    w.sync.onCommit({ client_turn: 1, resume_session_id: SID, restorable: true,
        files: [{ session_id: SID, subpath: '', size: LB }] });
    await w.sync.whenIdle();
    await w.persister.flush();
}

test('스킬로 시작한 대화의 제목은 /이름 본문 — 본문이 없어도 비지 않는다', async () => {
    const shared = sharedPc();
    const w = openWindow(shared);
    w.connect();
    await finishSkillTurn(w, '', 'deepassist:review');
    w.sync.onRefresh('keep');
    w.ctl.replaceScreen(null, '');
    w.connect();
    await finishSkillTurn(w, '이 파일 점검\n둘째 줄', 'deepassist:review');
    const titles = (await w.sync.listConversations()).map((i) => i.title);
    assert.deepStrictEqual(titles, ['/review 이 파일 점검', '/review']);
});

/** ADR-0018 — 보관 표시한 대화는 자동 정리가 지우지 않으므로, 재시작 때도 보존 기간을 이유로 탭에서 빼지 않는다. */
test('재시작 — 보존 기간이 지났어도 보관 표시한 대화는 되찾는다', async () => {
    const old = sharedPc();
    await workThenClose(old);
    const meta = path.join(old.root, old.ptr, 'meta.json');
    const m = JSON.parse(fs.readFileSync(meta));
    fs.writeFileSync(meta, JSON.stringify({ ...m, kept: true, updated_at: Date.now() - 40 * 86_400_000 }));
    assert.notStrictEqual(await openWindow(old).sync.adopt(), null, '보관한 대화는 기간이 지나도 되찾는다');
});
