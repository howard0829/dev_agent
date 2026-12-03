/*
 * 구버전이 남긴 세션 기록을 현재 코드가 읽는가 — 고정 자료는 **그 버전의 실제 코드가 쓴 파일**이다
 * (`fixtures/legacy-transcripts/generate.js`가 git의 그 커밋에서 저장소 · 화면 버퍼를 꺼내 돌려 만든다).
 *
 *   v1.0.34 — 화면 사본 첫 형식: `screen.json` 하나에 열린 턴까지(`open`). 제목(`title`) 필드가 아직 없다.
 *   v1.3.2  — 끝난 턴(`screen.json`)과 열린 턴(`screen-open.json`)을 따로. 다중 탭 직전의 마지막 형식.
 *
 * 업데이트한 창의 기동 경로를 그대로 탄다: 옛 포인터 키(`gtas.transcript.activeConversation`) → `OpenTabs` 이관 → 그 칸을 포인터로
 * `SdkTranscriptSync.adopt()` → `ChatController.restoreScreen()` → 연결 시 Phase 2 복원 업로드. 그리고 기록 패널 목록 · 보존 정리.
 * 실제 VSCode의 구버전 vsix → 새 버전 업데이트는 `tools/harness/vscode_upgrade_e2e.py --scenario legacy`가 잰다.
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { loadTs } = require('./helpers/load-ts');

const { mod: storeMod } = loadTs('transcript/sdk-transcript-store.ts');
const { mod: syncMod } = loadTs('transcript/sdk-transcript-sync.ts');
const { mod: tabsMod } = loadTs('session/open-tabs.ts');
const { mod: ctlMod } = loadTs('providers/chat-controller.ts');

const FIXTURES = path.join(__dirname, 'fixtures', 'legacy-transcripts');
const VERSIONS = fs.readdirSync(FIXTURES).filter((n) => n.startsWith('v')).sort();
const DAY = 86_400_000;
const CAPS = { transcript: { sync: 1, restore: 1, auto_continue: true, chunk_bytes: 4096, max_restore_bytes: 1 << 20 } };

/** 고정 자료를 임시 디렉토리에 복사한다(잠금 · meta 갱신이 고정 자료를 바꾸지 않게). */
function copyFixture(version) {
    const src = path.join(FIXTURES, version);
    const expect = JSON.parse(fs.readFileSync(path.join(src, 'expect.json'), 'utf8'));
    const root = fs.mkdtempSync(path.join(os.tmpdir(), `dp-legacy-${version}-`));
    fs.cpSync(path.join(src, expect.conversation_id), path.join(root, expect.conversation_id), { recursive: true });
    const meta = JSON.parse(fs.readFileSync(path.join(root, expect.conversation_id, 'meta.json'), 'utf8'));
    return { root, expect, meta };
}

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

/** 업데이트한 창 하나 — workspaceState에는 구버전이 쓴 옛 포인터 키만 있다. */
function upgradedWindow({ root, expect, meta }, days = 1) {
    const kv = new Map([[tabsMod.LEGACY_POINTER_KEY, expect.conversation_id]]);
    const tabs = new tabsMod.OpenTabs({ get: (k) => kv.get(k), update: (k, v) => { kv.set(k, v); } }, () => 'tab-1');
    const entries = tabs.load();
    const sent = [], chat = [];
    const ws = { sendPrompt() { return true; }, send() { return true; }, manualReconnect() {} };
    let sync;
    const ctl = new ctlMod.ChatController(ws, () => {}, () => {}, () => sync.onRefresh(), () => {}, () => {}, () => {});
    sync = new syncMod.SdkTranscriptSync({
        store: new storeMod.SdkTranscriptStore(root, () => meta.updated_at + days * DAY),
        now: () => meta.updated_at + days * DAY,
        sendAck: () => {},
        send: (type, id, payload) => {
            sent.push({ type, id, payload });
            if (type === 'sdk_transcript_restore_end') setImmediate(() => sync.onRestoreResult({ id, ok: true }));
            return true;
        },
        postToChat: (m) => { chat.push(m); ctl.postMessage(m); },
        setRestoring: (on) => ctl.setRestoring(on),
        offerContinue: (o) => ctl.setContinueOffer(o),
        log: () => {},
        settings: () => ({ enabled: true, retentionDays: 30, maxTotalMb: 500, maxConversations: 50, autoContinue: true }),
        serverUrl: expect.server_url, workspace: () => expect.workspace, clientVersion: '1.4.0',
        pointer: tabs.pointer(entries[0] ? entries[0].key : 'none'),
        restoreWaitMs: 500,
        screenTurn: () => ctl.currentTurnId(),
    });
    ctl.setTurnCounter(sync);
    return { kv, entries, ctl, sync, sent, chat };
}

for (const version of VERSIONS) {
    test(`${version} — 저장소가 meta · 화면 사본(열린 턴 포함) · 메인 기록을 그대로 읽는다`, async () => {
        const { root, expect } = copyFixture(version);
        const store = new storeMod.SdkTranscriptStore(root);
        const all = await store.listAll();
        assert.deepStrictEqual(all.map((m) => m.conversation_id), [expect.conversation_id]);
        assert.strictEqual(all[0].client_version, expect.version);
        assert.strictEqual(all[0].kept, undefined, '구버전 meta에는 보관 표시가 없다 — 보관하지 않은 대화로 본다');

        const screen = await store.readScreen(expect.conversation_id);
        assert.ok(screen && Array.isArray(screen.closed) && screen.closed.length > 0);
        assert.ok(screen.open && screen.open.id === 2,
            `열린 턴을 읽는다(${version === 'v1.0.34' ? 'screen.json 안의 open — 초기 형식 폴백' : 'screen-open.json'})`);

        const src = await store.restoreSource(expect.conversation_id, 4096, 1 << 20);
        assert.strictEqual(src.sessionId, expect.session_id);
        assert.strictEqual(src.totalBytes, expect.main_bytes);
        const disk = fs.readFileSync(path.join(root, expect.conversation_id, `${expect.session_id}.jsonl`), 'utf8');
        assert.strictEqual(src.chunks.flat().map((l) => `${l}\n`).join(''), disk, '복원에 올릴 줄이 디스크의 바이트 그대로다(D3)');
        assert.match(disk, /12345678901234567890/);
        assert.match(disk, /1\.0e-7/);
    });

    test(`${version} — 업데이트한 창이 옛 포인터로 그 대화를 되찾아 화면을 되살리고, 연결되면 구버전의 기록으로 복원한다`, async () => {
        const fx = copyFixture(version);
        const w = upgradedWindow(fx);
        assert.deepStrictEqual(w.entries.map((e) => e.conversation), [fx.expect.conversation_id], '옛 키를 탭 항목 하나로 옮긴다');

        const adopted = await w.sync.adopt();
        assert.ok(adopted && adopted.screen, '대화를 되찾고 화면 사본을 읽는다');
        assert.strictEqual(w.ctl.restoreScreen(adopted.screen, syncMod.RESTART_INTERRUPTED_REASON), true, '현재 버퍼가 구버전 화면 사본을 받아들인다');
        const tab = fakeWebview();
        w.ctl.attach(tab);
        await tab.fire({ type: 'webview_ready' });
        const hist = tab.last('transcript_replay').payload.history;
        assert.deepStrictEqual(hist.filter((e) => e.kind === 'user').map((e) => e.text), fx.expect.prompts);
        assert.ok(hist.some((e) => e.kind === 'msg' && e.type === 'agent_text' && /답 1/.test(e.payload.text)));
        assert.ok(hist.some((e) => e.kind === 'msg' && e.type === 'tool_call_update' && e.payload.call_id === 'c1'));
        assert.strictEqual(hist.at(-1).kind, 'turn_interrupted', '저장 때 열려 있던 둘째 턴은 중단된 턴으로 닫는다');

        w.sync.onConnection({ connected: true }, false);
        w.sync.onSessionInit(CAPS);
        await w.sync.whenIdle();
        const begin = w.sent.find((m) => m.type === 'sdk_transcript_restore_begin');
        assert.ok(begin, '연결되면 구버전이 쓴 메인 기록을 서버에 올린다');
        assert.strictEqual(begin.payload.total_bytes, fx.expect.main_bytes);
        const lines = w.sent.filter((m) => m.type === 'sdk_transcript_restore_chunk').flatMap((m) => m.payload.lines);
        const disk = fs.readFileSync(path.join(fx.root, fx.expect.conversation_id, `${fx.expect.session_id}.jsonl`), 'utf8');
        assert.strictEqual(lines.map((l) => `${l}\n`).join(''), disk);
        assert.strictEqual(w.sync.nextTurn(), 3, '턴 번호가 구버전의 것에서 이어진다');
        assert.strictEqual(begin.payload.partial, true, '둘째 턴은 commit 전의 바이트를 담은 중단된 턴이다');
        assert.deepStrictEqual(w.chat.filter((m) => m.type === 'error'), [], '복원 실패 · 일부 복원 · 맥락 초기화 카드가 없다');
        w.sync.stopWaiting();
        await w.sync.dispose();
    });

    test(`${version} — 기록 패널 목록에 오르고 첫 기동 정리(30일 · 총량 · 개수 한도)가 지우지 않는다`, async () => {
        const fx = copyFixture(version);
        const store = new storeMod.SdkTranscriptStore(fx.root, () => fx.meta.updated_at + 29 * DAY);
        assert.deepStrictEqual(await store.prune(30, 500), [], '갱신 뒤 29일 — 새 기본 보존 기간(30일) 안이다');
        assert.deepStrictEqual(await store.pruneByCount(50, 'me', null), []);
        const w = upgradedWindow(fx);
        const items = await w.sync.listConversations();
        assert.strictEqual(items.length, 1);
        assert.strictEqual(items[0].id, fx.expect.conversation_id);
        assert.strictEqual(items[0].title, fx.expect.title || '(제목 없음)', '제목 필드가 없던 버전은 "(제목 없음)"');
        assert.strictEqual(items[0].turns, 2);
        await w.sync.dispose();
        const late = new storeMod.SdkTranscriptStore(fx.root, () => fx.meta.updated_at + 31 * DAY);
        assert.deepStrictEqual(await late.prune(30, 500), [fx.expect.conversation_id], '보존 기간이 지나면 지운다(보관 표시가 없다)');
    });
}

test('고정 자료가 두 형식을 모두 담고 있다 — 생성기가 형식을 잃으면 위 테스트가 판별력을 잃는다', () => {
    assert.deepStrictEqual(VERSIONS, ['v1.0.34', 'v1.3.2']);
    for (const v of VERSIONS) {
        const { expect } = JSON.parse(JSON.stringify({ expect: JSON.parse(fs.readFileSync(path.join(FIXTURES, v, 'expect.json'), 'utf8')) }));
        const dir = path.join(FIXTURES, v, expect.conversation_id);
        const screen = JSON.parse(fs.readFileSync(path.join(dir, 'screen.json'), 'utf8'));
        if (v === 'v1.0.34') {
            assert.ok(screen.open && screen.open.id === 2, 'v1.0.34는 열린 턴을 screen.json 안에 둔다');
            assert.ok(!fs.existsSync(path.join(dir, 'screen-open.json')));
            assert.strictEqual(JSON.parse(fs.readFileSync(path.join(dir, 'meta.json'), 'utf8')).title, undefined, 'v1.0.34 meta에는 제목이 없다');
        } else {
            assert.strictEqual(screen.open, undefined, 'v1.0.35 이후는 열린 턴을 따로 쓴다');
            assert.ok(fs.existsSync(path.join(dir, 'screen-open.json')));
        }
    }
});
