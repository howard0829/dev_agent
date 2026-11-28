/*
 * 세션 기록 디스크 저장소 — `src/transcript/sdk-transcript-store.ts`.
 * 설계: docs/design/client-owned-transcript.html §06(오프셋 규칙) · §08 · §15 · D16(보존 정책).
 *
 * 판정의 핵심은 **디스크의 바이트 == 서버가 보낸 줄 + 개행**이다. 줄은 불투명 문자열이라
 * JSON으로 다시 직렬화하면 안 된다(숫자 표기가 바뀐다).
 *
 * 실행: npm test
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { loadTs } = require('./helpers/load-ts');

const { mod } = loadTs('transcript/sdk-transcript-store.ts');
const SID = '4eea7587-12ec-4773-b17c-c5abfb1844a1';
const DAY = 86_400_000;

function fresh(now = () => Date.now()) {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'dp-store-'));
    return { root, store: new mod.SdkTranscriptStore(root, now) };
}

const L = (i) => `{"type":"user","i":${i},"big":12345678901234567890,"f":1.0e5,"s":"한글"}`;
const bytesOf = (lines) => Buffer.from(lines.map((l) => l + '\n').join(''), 'utf8');

function append(store, id, offset, lines, extra = {}) {
    const body = bytesOf(lines);
    return store.append(id, { id: 'ts-1', session_id: SID, offset, next_offset: offset + body.length, lines, ...extra });
}

test('오프셋 규칙 네 경우 — 덧붙임 · 이미 받음 · 빈틈 · replace', async () => {
    const { store } = fresh();
    const meta = await store.create('ws://s', '/w', '1.0.32');
    const id = meta.conversation_id;
    const a1 = await append(store, id, 0, [L(1), L(2)]);
    assert.deepStrictEqual(a1, { ok: true, synced_offset: bytesOf([L(1), L(2)]).length, reason: '' });
    const end = a1.synced_offset;

    const dup = await append(store, id, 0, [L(1)]);
    assert.deepStrictEqual(dup, { ok: true, synced_offset: end, reason: '' }, '쓰지 않고 내 끝을 알린다');

    const gap = await append(store, id, end + 10, [L(3)]);
    assert.deepStrictEqual(gap, { ok: false, synced_offset: end, reason: 'gap' });

    const rep = await append(store, id, 0, [L(9)], { replace: true });
    assert.ok(rep.ok, 'replace는 끝을 0으로 되돌리고 받는다');
});

test('디스크 바이트는 서버 줄 + 개행과 같다 — 재직렬화하지 않는다', async () => {
    const { root, store } = fresh();
    const { conversation_id: id } = await store.create('ws://s', '/w', 'v');
    await append(store, id, 0, [L(1)]);
    await append(store, id, bytesOf([L(1)]).length, [L(2), L(3)]);
    const disk = fs.readFileSync(path.join(root, id, `${SID}.jsonl`));
    assert.ok(disk.equals(bytesOf([L(1), L(2), L(3)])));
    assert.ok(disk.toString().includes('12345678901234567890') && disk.toString().includes('1.0e5'),
        'JSON.parse → stringify를 거치면 이 표기가 바뀐다');
});

test('replace는 파일을 비우고 처음부터 쓴다', async () => {
    const { root, store } = fresh();
    const { conversation_id: id } = await store.create('ws://s', '/w', 'v');
    await append(store, id, 0, [L(1), L(2)]);
    const r = await append(store, id, 0, [L(9)], { replace: true });
    assert.ok(r.ok);
    assert.ok(fs.readFileSync(path.join(root, id, `${SID}.jsonl`)).equals(bytesOf([L(9)])));
});

test('바이트 수가 오프셋 차이와 다르면 쓰지 않는다', async () => {
    const { store } = fresh();
    const { conversation_id: id } = await store.create('ws://s', '/w', 'v');
    const r = await store.append(id, { session_id: SID, offset: 0, next_offset: 5, lines: [L(1)] });
    assert.deepStrictEqual(r, { ok: false, synced_offset: 0, reason: 'invalid' });
});

test('경로 성분을 검사한다 — 세션 id 형식 · .. · 깊이', async () => {
    const { store } = fresh();
    const { conversation_id: id } = await store.create('ws://s', '/w', 'v');
    const bad = [
        { session_id: '../x', subpath: undefined },
        { session_id: SID, subpath: '../../evil' },
        { session_id: SID, subpath: 'a/b/c/d/e' },
        { session_id: SID, subpath: 'sub agents/x' },
    ];
    for (const b of bad) {
        const r = await store.append(id, { ...b, offset: 0, next_offset: 0, lines: [] });
        assert.strictEqual(r.reason, 'invalid', JSON.stringify(b));
    }
    const ok = await store.append(id, { session_id: SID, subpath: 'subagents/agent-a1', offset: 0,
        next_offset: bytesOf([L(1)]).length, lines: [L(1)] });
    assert.ok(ok.ok);
});

test('개행이 든 줄은 받지 않는다 — 줄 경계가 깨진다', async () => {
    const { store } = fresh();
    const { conversation_id: id } = await store.create('ws://s', '/w', 'v');
    const r = await store.append(id, { session_id: SID, offset: 0, next_offset: 4, lines: ['a\nb'] });
    assert.strictEqual(r.reason, 'invalid');
});

test('확인응답 전에 meta가 디스크에 있다 · meta 교체는 원자적이다', async () => {
    const { root, store } = fresh();
    const { conversation_id: id } = await store.create('ws://s', '/w', 'v');
    const r = await append(store, id, 0, [L(1)]);
    const meta = JSON.parse(fs.readFileSync(path.join(root, id, 'meta.json'), 'utf8'));
    assert.strictEqual(meta.files[SID].synced_offset, r.synced_offset);
    assert.deepStrictEqual(fs.readdirSync(path.join(root, id)).filter((n) => n.endsWith('.tmp')), [],
        '임시 파일이 남으면 안 된다');
});

test('크래시로 파일이 기록보다 길면 확인 안 된 꼬리를 잘라낸다', async () => {
    const { root, store } = fresh();
    const { conversation_id: id } = await store.create('ws://s', '/w', 'v');
    const r = await append(store, id, 0, [L(1)]);
    fs.appendFileSync(path.join(root, id, `${SID}.jsonl`), 'half-written');   // append 뒤 meta 갱신 전 크래시
    const r2 = await append(store, id, r.synced_offset, [L(2)]);
    assert.ok(r2.ok);
    assert.ok(fs.readFileSync(path.join(root, id, `${SID}.jsonl`)).equals(bytesOf([L(1), L(2)])));
});

test('파일이 기록보다 짧으면 실제 끝을 빈틈으로 알린다', async () => {
    const { root, store } = fresh();
    const { conversation_id: id } = await store.create('ws://s', '/w', 'v');
    const r = await append(store, id, 0, [L(1), L(2)]);
    fs.truncateSync(path.join(root, id, `${SID}.jsonl`), bytesOf([L(1)]).length);
    const r2 = await append(store, id, r.synced_offset, [L(3)]);
    assert.deepStrictEqual(r2, { ok: false, synced_offset: bytesOf([L(1)]).length, reason: 'gap' });
});

test('commit은 확인한 크기까지만 committed로 올린다', async () => {
    const { store } = fresh();
    const { conversation_id: id } = await store.create('ws://s', '/w', 'v');
    const r = await append(store, id, 0, [L(1)]);
    const m = await store.commit(id, { client_turn: 3, resume_session_id: SID, restorable: true,
        files: [{ session_id: SID, subpath: '', size: r.synced_offset + 999 }] });
    assert.strictEqual(m.committed_turn, 3);
    assert.strictEqual(m.files[SID].committed_offset, r.synced_offset);
    assert.strictEqual(m.resume_session_id, SID);
});

test('없는 대화로 온 조각은 disabled', async () => {
    const { store } = fresh();
    const r = await store.append('11111111-1111-4111-8111-111111111111',
        { session_id: SID, offset: 0, next_offset: 0, lines: [] });
    assert.strictEqual(r.reason, 'disabled');
});

// ── 보존 정책 (D16) ──

test('마지막 갱신 후 3일이 지나면 active도 지운다 · 3일 안이면 남긴다', async () => {
    let now = 1_000 * DAY;
    const { root, store } = fresh(() => now);
    const old = await store.create('ws://s', '/w', 'v');
    now += 2 * DAY;
    const recent = await store.create('ws://s', '/w', 'v');
    now += 1.5 * DAY;                                                   // old: 3.5일 · recent: 1.5일
    const removed = await store.prune(3, 500);
    assert.deepStrictEqual(removed, [old.conversation_id]);
    assert.ok(!fs.existsSync(path.join(root, old.conversation_id)));
    assert.ok(fs.existsSync(path.join(root, recent.conversation_id)));
});

test('갱신하면 보존 기간이 다시 시작된다', async () => {
    let now = 1_000 * DAY;
    const { store } = fresh(() => now);
    const c = await store.create('ws://s', '/w', 'v');
    now += 2.5 * DAY;
    await store.update(c.conversation_id, { turns_sent: 2 });
    now += 2.5 * DAY;                                                   // 생성 후 5일, 갱신 후 2.5일
    assert.deepStrictEqual(await store.prune(3, 500), []);
});

test('총량을 넘으면 오래된 closed부터 지운다 — active는 총량 때문에 지우지 않는다', async () => {
    let now = 1_000 * DAY;
    const { store } = fresh(() => now);
    const big = 'x'.repeat(400 * 1024);
    const mk = async (state) => {
        const c = await store.create('ws://s', '/w', 'v');
        await append(store, c.conversation_id, 0, [big]);
        if (state === 'closed') await store.update(c.conversation_id, { state: 'closed' });
        now += 1000;
        return c.conversation_id;
    };
    const activeOld = await mk('active');
    const closedOld = await mk('closed');
    const closedNew = await mk('closed');
    const removed = await store.prune(3, 1);                            // 1MB 상한, 각 ~0.4MB
    assert.deepStrictEqual(removed, [closedOld]);
    assert.ok(!removed.includes(activeOld) && !removed.includes(closedNew));
});

test('전부 삭제는 uuid 이름 디렉토리만 지운다', async () => {
    const { root, store } = fresh();
    await store.create('ws://s', '/w', 'v');
    fs.mkdirSync(path.join(root, 'not-a-conversation'));
    assert.strictEqual(await store.removeAll(), 1);
    assert.deepStrictEqual(fs.readdirSync(root), ['not-a-conversation']);
});

// ── 화면 사본 · 창 간 잠금 (Phase 3) ──

const { spawnSync } = require('node:child_process');
function deadPid() {
    const r = spawnSync(process.execPath, ['-e', 'process.stdout.write(String(process.pid))']);
    return Number(r.stdout.toString());
}

test('화면 사본은 대화 디렉토리에 원자적으로 쓰고, 대화가 지워졌으면 쓰지 않는다', async () => {
    const { store } = fresh();
    const m = await store.create('ws://s', '/w', '1');
    assert.strictEqual(await store.writeScreen(m.conversation_id, { version: 1, a: [1] }), true);
    assert.deepStrictEqual(await store.readScreen(m.conversation_id), { version: 1, a: [1], open: null });
    await store.remove(m.conversation_id);
    assert.strictEqual(await store.writeScreen(m.conversation_id, { version: 1 }), false,
        '새로고침으로 지운 대화를 화면 사본이 되살리면 안 된다');
});

test('잠금 — 살아 있는 다른 주인이면 못 쥔다 · 주인이 죽었거나 오래 갱신이 없으면 쥔다 · 남의 잠금은 풀지 않는다', async () => {
    const clock = { t: 1_000_000 };
    const { store, root } = fresh(() => clock.t);
    const { conversation_id: id } = await store.create('ws://s', '/w', '1');
    assert.strictEqual(await store.acquireLease(id, 'A'), true);
    assert.strictEqual(await store.acquireLease(id, 'B'), false, '같은 PC의 살아 있는 창(이 프로세스)이 쥐고 있다');
    await store.releaseLease(id, 'B');
    assert.strictEqual((await store.readLease(id)).owner, 'A', '남의 잠금을 풀면 안 된다');
    assert.strictEqual(await store.renewLease(id, 'A'), true);

    const file = path.join(root, id, 'lease.json');
    fs.writeFileSync(file, JSON.stringify({ owner: 'A', pid: deadPid(), renewed_at: clock.t }));
    assert.strictEqual(await store.acquireLease(id, 'B'), true, '주인 프로세스가 없으면 묵은 잠금이다');
    assert.strictEqual(await store.renewLease(id, 'A'), false, '잃은 쪽은 갱신에서 안다');

    clock.t += mod.LEASE_STALE_MS + 1;
    assert.strictEqual(await store.acquireLease(id, 'C'), true, '오래 갱신이 없으면 묵은 잠금이다(pid 재사용 대비)');
    await store.releaseLease(id, 'C');
    assert.strictEqual(await store.readLease(id), null);
});


// ── 3단계 사후 검증이 찾은 결함 ──

test('잠금은 배타적이다 — 두 창이 동시에 쥐어도 하나만 이긴다(빈 잠금 · 묵은 잠금)', async () => {
    const clock = { t: 1_000_000 };
    const { store, root } = fresh(() => clock.t);
    let doubles = 0;
    for (let i = 0; i < 100; i++) {
        const { conversation_id: id } = await store.create('ws://s', '/w', '1');
        if (i % 2) fs.writeFileSync(path.join(root, id, 'lease.json'),
            JSON.stringify({ owner: 'dead', pid: deadPid(), renewed_at: clock.t }));
        const r = await Promise.all([store.acquireLease(id, 'A'), store.acquireLease(id, 'B')]);
        if (r[0] && r[1]) doubles++;
        assert.ok(r[0] || r[1], '하나는 쥔다');
        const l = await store.readLease(id);
        assert.strictEqual(l.owner, r[0] ? 'A' : 'B', '이긴 쪽이 파일의 주인이다');
    }
    assert.strictEqual(doubles, 0, '둘 다 쥐면 서로를 4409로 쫓아내는 순환이 된다');
});

test('갱신 결과를 가른다 — 남이 쥠(taken) · 잠금이나 대화 없음(gone)', async () => {
    const { store, root } = fresh();
    const { conversation_id: id } = await store.create('ws://s', '/w', '1');
    await store.acquireLease(id, 'A');
    assert.strictEqual(await store.renewLeaseState(id, 'A'), 'ok');
    assert.strictEqual(await store.renewLeaseState(id, 'B'), 'taken');
    fs.rmSync(path.join(root, id, 'lease.json'));
    assert.strictEqual(await store.renewLeaseState(id, 'A'), 'gone');
    await store.remove(id);
    assert.strictEqual(await store.renewLeaseState(id, 'A'), 'gone');
});

test('재부팅했거나 다른 프로세스가 같은 pid를 받았으면 묵은 잠금이다', async () => {
    const { store, root } = fresh();
    const { conversation_id: id } = await store.create('ws://s', '/w', '1');
    const file = path.join(root, id, 'lease.json');
    const base = { owner: 'X', pid: process.pid, renewed_at: Date.now() };
    fs.writeFileSync(file, JSON.stringify({ ...base, boot_at: mod.bootAt() - 3_600_000 }));
    assert.strictEqual(await store.acquireLease(id, 'B'), true, '부팅 시각이 다르면 그 pid의 주인은 이미 없다');
    if (process.platform === 'linux') {
        fs.writeFileSync(file, JSON.stringify({ ...base, boot_at: mod.bootAt(), proc_start: '1' }));
        assert.strictEqual(await store.acquireLease(id, 'C'), true, '시작 표식이 다르면 다른 프로세스다');
    }
    fs.writeFileSync(file, JSON.stringify({ ...base, boot_at: mod.bootAt(), proc_start: mod.procStart(process.pid) }));
    assert.strictEqual(await store.acquireLease(id, 'D'), false, '같은 부팅·같은 프로세스면 살아 있는 주인이다');
});

test('열린 턴 파일이 이미 끝난 턴이면 버린다 — 두 파일 쓰기 사이에서 끊겨도 같은 턴이 두 번 보이지 않는다', async () => {
    const { store } = fresh();
    const { conversation_id: id } = await store.create('ws://s', '/w', '1');
    await store.writeScreen(id, { version: 1, turn_seq: 2, truncated: false, closed: [{ kind: 'user', turn: 2, at: 1, text: 'q', mode: 'agent' }] });
    await store.writeScreenOpen(id, { id: 2, started_at: 1, entries: [] });
    assert.strictEqual((await store.readScreen(id)).open, null);
    await store.writeScreenOpen(id, { id: 3, started_at: 1, entries: [] });
    assert.strictEqual((await store.readScreen(id)).open.id, 3);
    await store.writeScreenOpen(id, null);
    assert.strictEqual((await store.readScreen(id)).open, null);
});

test('묵은 잠금을 옮겨 냈는데 그사이 남이 새로 쥔 것이면 되돌리고 진다', async () => {
    const { store, root } = fresh();
    const { conversation_id: id } = await store.create('ws://s', '/w', '1');
    const stale = { owner: 'dead', pid: deadPid(), renewed_at: Date.now() };
    fs.writeFileSync(path.join(root, id, 'lease.json'), JSON.stringify(stale));
    assert.strictEqual(await store.acquireLease(id, 'A'), true);
    // B는 A가 가져가기 전의 묵은 잠금을 읽었다
    const real = store.readLease.bind(store);
    let first = true;
    store.readLease = async (x) => { if (first) { first = false; return stale; } return real(x); };
    assert.strictEqual(await store.acquireLease(id, 'B'), false);
    store.readLease = real;
    assert.strictEqual((await store.readLease(id)).owner, 'A', '남의 새 잠금을 지우면 둘 다 쥔 것이 된다');
});

// ── 기록 개수 한도 · 보관 표시(ADR-0018) ──

/** 보낸 턴이 있는 대화 n개 — 오래된 것부터 만들고 갱신 시각을 1초씩 띄운다. */
async function convs(store, clock, n, patch = {}) {
    const ids = [];
    for (let i = 0; i < n; i++) {
        const { conversation_id: id } = await store.create('ws://s', '/w', '1');
        await store.update(id, { turns_sent: 1, state: 'closed', ...patch });
        clock.t += 1000;
        ids.push(id);
    }
    return ids;
}

test('개수 한도 — 보관 표시가 없는 기록이 한도를 넘으면 마지막 갱신이 오래된 것부터 지운다 · 보관한 것은 세지도 지우지도 않는다', async () => {
    const clock = { t: 1_000 * DAY };
    const { store } = fresh(() => clock.t);
    const kept = await convs(store, clock, 3, { kept: true });
    const plain = await convs(store, clock, 6);
    const empty = await store.create('ws://s', '/w', '1');
    const removed = await store.pruneByCount(4, 'P');
    assert.deepStrictEqual(removed, plain.slice(0, 2), '가장 오래된 둘(보관 표시 없는 것)');
    const left = (await store.listAll()).map((m) => m.conversation_id);
    for (const id of kept) assert.ok(left.includes(id), '보관한 대화는 한도 밖이다(가장 오래됐어도)');
    assert.ok(left.includes(empty.conversation_id), '보낸 턴이 없는 대화는 기록 목록에 없으므로 세지 않는다');
    assert.strictEqual((await store.listAll()).filter((m) => m.turns_sent > 0 && !m.kept).length, 4);
    assert.deepStrictEqual(await store.pruneByCount(4, 'P'), [], '한도 안이면 지우지 않는다');
    assert.deepStrictEqual(await store.pruneByCount(0, 'P'), [], '0은 한도 없음');
});

test('개수 한도 — 다른 곳이 쥔 대화(이 창의 다른 탭 · 다른 창)와 부르는 세션의 지금 대화는 지우지 않고 다음으로 오래된 것을 지운다', async () => {
    const clock = { t: 1_000 * DAY };
    const { store } = fresh(() => clock.t);
    const ids = await convs(store, clock, 5);
    assert.strictEqual(await store.acquireLease(ids[0], 'other-tab'), true);
    assert.strictEqual(await store.acquireLease(ids[1], 'P'), true);
    const removed = await store.pruneByCount(2, 'P', ids[1]);
    assert.deepStrictEqual(removed, [ids[2], ids[3], ids[4]], '쥔 것 둘을 건너뛰고(세기는 한다) 그다음 오래된 것부터');
    assert.strictEqual((await store.readLease(ids[0])).owner, 'other-tab', '남의 잠금은 그대로');
    assert.ok(await store.read(ids[1]), '지금 대화는 그대로');
    assert.deepStrictEqual(await store.pruneByCount(1, 'P', ids[1]), [], '지울 수 있는 것이 없으면 한도를 넘은 채로 멈춘다(무한 반복 없음)');
    assert.strictEqual((await store.listAll()).length, 2);
});

test('개수 한도 — 두 창이 동시에 정리해도 한도보다 많이 지우지 않는다', async () => {
    const clock = { t: 1_000 * DAY };
    for (let round = 0; round < 20; round++) {
        const { store } = fresh(() => clock.t);
        await convs(store, clock, 8);
        const [a, b] = await Promise.all([store.pruneByCount(5, 'A'), store.pruneByCount(5, 'B')]);
        const left = (await store.listAll()).filter((m) => m.turns_sent > 0).length;
        assert.ok(left >= 5, `round ${round}: 한도 아래로 지웠다(남은 ${left} · A ${a.length} · B ${b.length})`);
        assert.strictEqual(new Set([...a, ...b]).size, a.length + b.length, '같은 대화를 둘이 지웠다고 하지 않는다');
    }
});

test('보관 표시 — 기간 정리와 총량 정리도 지우지 않는다', async () => {
    let now = 1_000 * DAY;
    const { store } = fresh(() => now);
    const keptOld = await store.create('ws://s', '/w', 'v');
    await store.update(keptOld.conversation_id, { kept: true, state: 'closed' });
    const plainOld = await store.create('ws://s', '/w', 'v');
    now += 10 * DAY;
    assert.deepStrictEqual(await store.prune(3, 500), [plainOld.conversation_id], '기간 — 보관한 것은 남는다');
    const big = 'x'.repeat(400 * 1024);
    const mk = async (patch) => {
        const c = await store.create('ws://s', '/w', 'v');
        await append(store, c.conversation_id, 0, [big]);
        await store.update(c.conversation_id, { state: 'closed', ...patch });
        now += 1000;
        return c.conversation_id;
    };
    const keptBig = await mk({ kept: true });
    const plainBig1 = await mk({});
    const plainBig2 = await mk({});
    const plainBig3 = await mk({});
    const removed = await store.prune(30, 1);
    assert.ok(!removed.includes(keptBig), '총량 — 보관한 것은 가장 오래됐어도 남는다');
    assert.deepStrictEqual(removed, [plainBig1], '보관하지 않은 것(1.2MB)만으로 넘으면 그 가운데 오래된 닫힌 대화');
    assert.ok(await store.read(plainBig2) && await store.read(plainBig3));
});

test('update(touch: false)는 갱신 시각을 바꾸지 않는다 — 보관 표시가 기록의 순서 · 나이를 바꾸지 않게', async () => {
    let now = 1_000 * DAY;
    const { store } = fresh(() => now);
    const c = await store.create('ws://s', '/w', 'v');
    const at = c.updated_at;
    now += 5 * DAY;
    const m = await store.update(c.conversation_id, { kept: true }, { touch: false });
    assert.strictEqual(m.kept, true);
    assert.strictEqual((await store.read(c.conversation_id)).updated_at, at);
    await store.update(c.conversation_id, { title: 'x' });
    assert.strictEqual((await store.read(c.conversation_id)).updated_at, now, '종전 호출은 그대로 올린다');
});

// ── 독립 검토(2026-11-28)가 찾은 결함 — 재현 ──

test('총량 — 보관한 대화만으로 상한을 넘어도 보관하지 않은 기록을 지우지 않는다(총량은 보관하지 않은 것으로 센다)', async () => {
    let now = 1_000 * DAY;
    const { store } = fresh(() => now);
    const big = 'x'.repeat(700 * 1024);
    const keptA = await store.create('ws://s', '/w', 'v');
    await append(store, keptA.conversation_id, 0, [big]);
    await append(store, keptA.conversation_id, Buffer.byteLength(big + '\n'), [big]);
    await store.update(keptA.conversation_id, { kept: true, state: 'closed' });
    now += 1000;
    const plain = [];
    for (let i = 0; i < 5; i++) {
        const c = await store.create('ws://s', '/w', 'v');
        await append(store, c.conversation_id, 0, ['small']);
        await store.update(c.conversation_id, { state: 'closed', turns_sent: 1 });
        now += 1000;
        plain.push(c.conversation_id);
    }
    assert.deepStrictEqual(await store.prune(30, 1), [], '보관분(1.4MB)이 상한(1MB)을 넘겨도 보관하지 않은 작은 기록 다섯은 그대로');
    const plainBig = await store.create('ws://s', '/w', 'v');
    await append(store, plainBig.conversation_id, 0, [big]);
    await append(store, plainBig.conversation_id, Buffer.byteLength(big + '\n'), [big]);
    await store.update(plainBig.conversation_id, { state: 'closed' });
    now += 1000;
    const removed = await store.prune(30, 1);
    assert.ok(removed.length >= 1 && !removed.includes(keptA.conversation_id), '보관하지 않은 것만으로 넘으면 그것들 가운데 오래된 것부터');
    assert.ok(removed.every((id) => plain.includes(id) || id === plainBig.conversation_id));
});

test('개수 한도 — 잠금이 없어도 active 대화(닫힌 창 · 다른 워크스페이스의 열린 탭)는 세되 지우지 않는다', async () => {
    const clock = { t: 1_000 * DAY };
    const { store } = fresh(() => clock.t);
    const activeOld = [];
    for (let i = 0; i < 3; i++) {
        const { conversation_id: id } = await store.create('ws://s', '/other-ws', '1');
        await store.update(id, { turns_sent: 2 });
        clock.t += 1000;
        activeOld.push(id);
    }
    const closed = await convs(store, clock, 3);
    const removed = await store.pruneByCount(2, 'P');
    assert.deepStrictEqual(removed, closed, '닫힌 것만 지운다(active 셋은 더 오래됐어도 남는다)');
    for (const id of activeOld) assert.ok(await store.read(id), '다음 기동 때 그 탭이 되찾을 대화다');
});

test('개수 한도 — 크게 넘어도 meta를 한 번씩만 읽는다(하나 지울 때마다 전체를 다시 읽지 않는다)', async () => {
    const clock = { t: 1_000 * DAY };
    const { store } = fresh(() => clock.t);
    await convs(store, clock, 60);
    let reads = 0;
    const orig = store.read.bind(store);
    store.read = async (id) => { reads++; return orig(id); };
    const removed = await store.pruneByCount(10, 'P');
    assert.strictEqual(removed.length, 50);
    assert.ok(reads <= 60 + 2 * 50, `meta 읽기 ${reads}회 — 대화 수 × 지운 수에 비례하면 안 된다`);
});
