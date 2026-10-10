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
