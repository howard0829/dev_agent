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
    const ctl = new ctlMod.ChatController(ws, () => {}, () => {}, () => {}, () => {}, () => {}, () => {});
    const sync = new syncMod.SdkTranscriptSync({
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
        serverUrl: 'ws://srv/ws', workspace: () => '/w', clientVersion: '1.0.34',
        pointer: { get: () => shared.ptr, set: (v) => { shared.ptr = v; } },
        restoreWaitMs: opts.restoreWaitMs ?? 500,
        onLeaseLost: () => { lost.n += 1; },
    });
    ctl.setTurnCounter(sync);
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
    // extension.ts의 shutdownTranscript와 같은 순서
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
    fs.rmSync(path.join(shared.root, id), { recursive: true });       // 다른 창의 "저장된 대화 기록 모두 삭제"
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
    // A가 잠들어 잠금이 묵었다 → B가 가져갔다
    fs.writeFileSync(path.join(shared.root, id, 'lease.json'),
        JSON.stringify({ owner: 'x', pid: process.pid, renewed_at: 0 }));
    const b = openWindow(shared);
    assert.ok(await b.sync.adopt());
    // B의 복원이 A를 4409로 닫는다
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
