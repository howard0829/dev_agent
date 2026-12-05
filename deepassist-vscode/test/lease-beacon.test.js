/*
 * 창 간 잠금의 생존 표지 — `src/transcript/lease-beacon.ts` · `sdk-transcript-store.ts`의 묵은 잠금 판정.
 *
 * 사고(2026-12-04): VSCode가 비정상 종료한 뒤 다시 열면 그 창이 쓰던 대화가 "다른 창에서 쓰는 중"으로 열리지 않았다.
 * 잠금의 주인을 pid로만 보면, 죽은 확장 호스트의 pid를 다른 프로세스가 받은 순간 주인이 살아 있는 것으로 보인다.
 * Linux는 시작 표식(`proc_start`)이 가려 주지만 Windows · macOS에는 그것이 없다. 아래 "크래시 뒤" 테스트는 그 잠금을
 * 그대로 만든다 — pid는 살아 있는 남의 프로세스 · 시작 표식 없음 · 표지는 이미 닫힘.
 *
 * 실행: npm test
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawn } = require('node:child_process');
const { loadTs } = require('./helpers/load-ts');

const { mod: B } = loadTs('transcript/lease-beacon.ts');
const { mod: S } = loadTs('transcript/sdk-transcript-store.ts');

/** Unix는 짧은 `/tmp` 아래에 — macOS `$TMPDIR`(`/var/folders/…/T/`)는 소켓 경로 상한(100바이트)을 넘겨 표지 없이 돈다(독립 리뷰). */
const TMP_BASE = process.platform === 'win32' ? os.tmpdir() : '/tmp';
const tmp = (p) => fs.mkdtempSync(path.join(TMP_BASE, p));
const liveness = (beacon) => ({
    endpoint: () => beacon ? beacon.endpoint() : undefined,
    probe: (e) => B.probeBeacon(e),
    isEndpoint: (v) => B.isBeaconEndpoint(v),
});

/** 살아 있는 남의 프로세스 — 죽은 확장 호스트의 pid를 받은 프로세스 자리. */
function otherProcess(t) {
    const c = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 60000)'], { stdio: 'ignore' });
    t.after(() => { try { c.kill('SIGKILL'); } catch (_) { } });
    return c;
}

/** 크래시한 창이 잠금에 남긴 표지 이름 — 다른 프로세스가 듣다가 SIGKILL로 죽는다(Unix는 소켓 파일이 남는다). */
async function closedBeacon() {
    const home = tmp('dp-beacon-');
    const e = B.beaconEndpoint([...Array(16)].map(() => '0123456789abcdef'[Math.floor(Math.random() * 16)]).join(''), process.platform, home);
    if (process.platform !== 'win32') fs.mkdirSync(path.dirname(e), { recursive: true });
    const c = spawn(process.execPath, ['-e', `require('net').createServer().listen(${JSON.stringify(e)}, () => console.log('up'))`], { stdio: ['ignore', 'pipe', 'ignore'] });
    await new Promise((r) => c.stdout.once('data', r));
    c.kill('SIGKILL');
    await new Promise((r) => c.once('exit', r));
    return e;
}

async function storeWithLease(t, lease, lv) {
    const root = tmp('dp-lease-');
    const store = new S.SdkTranscriptStore(root, Date.now, lv);
    const { conversation_id: id } = await store.create('ws://s', '/w', '1');
    fs.writeFileSync(path.join(root, id, 'lease.json'), JSON.stringify(lease));
    return { store, id, root };
}

// ── 이름 형식 ──

test('표지 이름 — Windows는 named pipe · 그 밖은 ~/.deepassist/run의 소켓 · 너무 긴 경로는 표지 없이', () => {
    assert.strictEqual(B.beaconEndpoint('0123456789abcdef', 'win32'), '\\\\.\\pipe\\deepassist-lease-0123456789abcdef');
    assert.strictEqual(B.beaconEndpoint('0123456789abcdef', 'darwin', '/Users/kim'), '/Users/kim/.deepassist/run/lease-0123456789abcdef.sock');
    assert.strictEqual(B.beaconEndpoint('0123456789abcdef', 'linux', '/' + 'x'.repeat(80)), undefined, 'macOS sun_path 104바이트를 넘으면 쓰지 않는다');
    assert.strictEqual(B.beaconEndpoint('0123456789abcdef', 'linux', ''), undefined);
});

test('디스크에서 읽은 표지 이름은 형식을 본다 — 아무 경로 · 다른 OS의 이름에 접속하지 않는다', () => {
    assert.ok(B.isBeaconEndpoint('\\\\.\\pipe\\deepassist-lease-0123456789abcdef', 'win32'));
    assert.ok(!B.isBeaconEndpoint('\\\\.\\pipe\\other', 'win32'));
    assert.ok(!B.isBeaconEndpoint('/home/u/.deepassist/run/lease-0123456789abcdef.sock', 'win32'));
    assert.ok(B.isBeaconEndpoint('/home/u/.deepassist/run/lease-0123456789abcdef.sock', 'linux'));
    assert.ok(!B.isBeaconEndpoint('/var/run/docker.sock', 'linux'));
    assert.ok(!B.isBeaconEndpoint('relative/run/lease-0123456789abcdef.sock', 'linux'));
    assert.ok(!B.isBeaconEndpoint('\\\\.\\pipe\\deepassist-lease-0123456789abcdef', 'linux'));
    assert.ok(!B.isBeaconEndpoint(undefined) && !B.isBeaconEndpoint(42));
});

// ── 표지 수명 ──

test('표지 — 듣는 동안 alive · 닫힌 뒤에는 이름을 내주지 않는다', async () => {
    const b = new B.LeaseBeacon(() => {}, { home: tmp('dp-beacon-') });
    assert.strictEqual(b.endpoint(), undefined, '듣기 전에는 이름을 내주지 않는다(잠금에 적으면 다른 창이 dead로 읽는다)');
    await b.start();
    const e = b.endpoint();
    assert.ok(e && B.isBeaconEndpoint(e), e);
    assert.strictEqual(await B.probeBeacon(e), 'alive');
    assert.strictEqual(await B.probeBeacon(e), 'alive', '접속을 받아도 표지는 계속 듣는다');
    await b.dispose();
    assert.strictEqual(b.endpoint(), undefined);
    assert.strictEqual(await B.probeBeacon(e), process.platform === 'win32' ? 'dead' : 'unknown',
        'Unix에서 정상 종료는 파일을 지운다(ENOENT) — 죽음의 증거가 아니다(정상 종료는 잠금을 먼저 푼다)');
});

test('죽음의 확정 증거는 OS마다 다르다 — Windows는 pipe 없음(ENOENT) · Unix는 듣는 쪽 없음(ECONNREFUSED)뿐', () => {
    assert.ok(B.isDeadCode('ENOENT', 'win32'));
    assert.ok(!B.isDeadCode('ENOENT', 'linux') && !B.isDeadCode('ENOENT', 'darwin'), 'Unix의 파일 없음은 "누가 지웠다"일 수 있다');
    assert.ok(B.isDeadCode('ECONNREFUSED', 'linux') && B.isDeadCode('ECONNREFUSED', 'darwin'));
    for (const c of ['EACCES', 'EBUSY', 'EAGAIN', 'ETIMEDOUT', undefined]) {
        assert.ok(!B.isDeadCode(c, 'win32') && !B.isDeadCode(c, 'linux'), String(c));
    }
});

test('크래시로 남은 소켓 파일은 dead다(ECONNREFUSED) — 프로세스가 죽으면 듣는 쪽이 없다', { skip: process.platform === 'win32' }, async () => {
    const home = tmp('dp-beacon-');
    const e = B.beaconEndpoint('fedcba9876543210', process.platform, home);
    fs.mkdirSync(path.dirname(e), { recursive: true });
    const c = spawn(process.execPath, ['-e', `require('net').createServer().listen(${JSON.stringify(e)}, () => console.log('up'))`], { stdio: ['ignore', 'pipe', 'ignore'] });
    await new Promise((r) => c.stdout.once('data', r));
    assert.strictEqual(await B.probeBeacon(e), 'alive');
    c.kill('SIGKILL');
    await new Promise((r) => c.once('exit', r));
    assert.ok(fs.existsSync(e), '전제: 크래시는 소켓 파일을 지우지 않는다');
    assert.strictEqual(await B.probeBeacon(e), 'dead');
});

test('표지 소켓 파일이 지워지면 다시 연다(heal) — 그동안에도 dead로 읽지 않는다', { skip: process.platform === 'win32' }, async (t) => {
    const logs = [];
    const b = new B.LeaseBeacon((m) => logs.push(m), { home: tmp('dp-beacon-') });
    t.after(() => b.dispose());
    await b.start();
    const e = b.endpoint();
    fs.rmSync(e);
    assert.strictEqual(await B.probeBeacon(e), 'unknown', '파일이 없으면 모름 — 주인은 살아 있다');
    await b.heal();
    assert.strictEqual(b.endpoint(), e, '같은 이름으로 다시 연다(이미 적힌 잠금이 그대로 맞다)');
    assert.strictEqual(await B.probeBeacon(e), 'alive');
    assert.ok(logs.some((m) => /다시 연다/.test(m)), logs.join(' / '));
    await b.heal();
    assert.strictEqual(await B.probeBeacon(e), 'alive', '파일이 있으면 건드리지 않는다');
});

test('표지를 열지 못하면 던지지 않고 표지 없이 간다', { skip: process.platform === 'win32' }, async () => {
    const home = tmp('dp-beacon-');
    fs.writeFileSync(path.join(home, '.deepassist'), 'not a dir');
    const logs = [];
    const b = new B.LeaseBeacon((m) => logs.push(m), { home });
    await b.start();
    assert.strictEqual(b.endpoint(), undefined);
    assert.ok(logs.some((m) => /열지 못했다/.test(m)), logs.join(' / '));
    await b.heal();
    assert.strictEqual(logs.filter((m) => /열지 못했다/.test(m)).length, 1, '열지 못한 표지는 다시 시도하지 않는다(로그 도배 없음)');
    await b.dispose();
});

// ── 잠금 판정 ──

test('잠금에 표지와 호스트를 적는다 — 표지가 없으면 종전 형식', async () => {
    const b = new B.LeaseBeacon(() => {}, { home: tmp('dp-beacon-') });
    await b.start();
    try {
        const root = tmp('dp-lease-');
        const store = new S.SdkTranscriptStore(root, Date.now, liveness(b));
        const { conversation_id: id } = await store.create('ws://s', '/w', '1');
        assert.ok(await store.acquireLease(id, 'A'));
        let l = await store.readLease(id);
        assert.strictEqual(l.beacon, b.endpoint());
        assert.strictEqual(l.host, os.hostname());
        assert.ok(await store.renewLease(id, 'A'));
        l = await store.readLease(id);
        assert.strictEqual(l.beacon, b.endpoint(), '갱신도 싣는다');

        const plain = new S.SdkTranscriptStore(root);
        await store.releaseLease(id, 'A');
        assert.ok(await plain.acquireLease(id, 'B'));
        l = await plain.readLease(id);
        assert.ok(!('beacon' in l) && !('host' in l), JSON.stringify(l));
        const closed = new S.SdkTranscriptStore(root, Date.now, liveness(null));
        await plain.releaseLease(id, 'B');
        assert.ok(await closed.acquireLease(id, 'C'));
        assert.ok(!('beacon' in (await closed.readLease(id))), '표지가 듣고 있지 않으면 싣지 않는다');
    } finally {
        await b.dispose();
    }
});

test('크래시 뒤 — pid를 다른 프로세스가 받았고 시작 표식이 없는 잠금(Windows · macOS)은 표지가 없으면 묵은 잠금이다', async (t) => {
    const other = otherProcess(t);
    const lease = { owner: 'crashed', pid: other.pid, renewed_at: Date.now(), boot_at: S.bootAt(), beacon: await closedBeacon(), host: os.hostname() };

    const before = await storeWithLease(t, lease);
    assert.strictEqual(await before.store.leaseHeldByOther(before.id, 'B'), true, '전제(종전 판정): pid만 보면 살아 있는 것으로 읽는다 — 사고의 원인');
    assert.strictEqual(await before.store.acquireLease(before.id, 'B'), false);

    const { store, id } = await storeWithLease(t, lease, liveness(null));
    assert.strictEqual(await store.leaseHeldByOther(id, 'B'), false, '기록 패널이 "다른 창에서 쓰는 중"으로 막지 않는다');
    assert.strictEqual(await store.acquireLease(id, 'B'), true, '재시작한 창이 되찾는다');
    assert.strictEqual((await store.readLease(id)).owner, 'B');
});

test('살아 있는 주인의 잠금은 빼앗지 않는다 — 표지가 살아 있음 · 판정 불가 · 다른 호스트 · 형식 밖 · 구버전 잠금', async (t) => {
    const other = otherProcess(t);
    const alive = new B.LeaseBeacon(() => {}, { home: tmp('dp-beacon-') });
    await alive.start();
    t.after(() => alive.dispose());
    const dead = await closedBeacon();
    const base = { owner: 'X', pid: other.pid, renewed_at: Date.now(), boot_at: S.bootAt() };
    const cases = [
        ['표지가 살아 있다(다른 창)', { ...base, beacon: alive.endpoint(), host: os.hostname() }, liveness(null)],
        ['판정 불가(권한 · 바쁨 · 시간 초과)', { ...base, beacon: dead, host: os.hostname() }, { ...liveness(null), probe: async () => 'unknown' }],
        ['다른 호스트가 적은 표지(공유 홈)', { ...base, beacon: dead, host: os.hostname() + '-other' }, liveness(null)],
        ['호스트 없음', { ...base, beacon: dead }, liveness(null)],
        ['형식 밖의 이름', { ...base, beacon: '/var/run/docker.sock', host: os.hostname() }, liveness(null)],
        ['구버전 잠금(표지 없음)', { ...base }, liveness(null)],
    ];
    for (const [name, lease, lv] of cases) {
        const { store, id } = await storeWithLease(t, lease, lv);
        assert.strictEqual(await store.leaseHeldByOther(id, 'B'), true, name);
        assert.strictEqual(await store.acquireLease(id, 'B'), false, name);
    }
});

test('살아 있는 창의 표지 파일이 지워져도 그 잠금을 빼앗지 않는다(heal 전의 틈)', { skip: process.platform === 'win32' }, async (t) => {
    const other = otherProcess(t);
    const b = new B.LeaseBeacon(() => {}, { home: tmp('dp-beacon-') });
    t.after(() => b.dispose());
    await b.start();
    const e = b.endpoint();
    fs.rmSync(e);
    const lease = { owner: 'A', pid: other.pid, renewed_at: Date.now(), boot_at: S.bootAt(), beacon: e, host: os.hostname() };
    const { store, id } = await storeWithLease(t, lease, liveness(null));
    assert.strictEqual(await store.leaseHeldByOther(id, 'B'), true, '기록 패널은 여전히 "다른 창에서 쓰는 중"');
    assert.strictEqual(await store.acquireLease(id, 'B'), false, '다른 창이 되찾지 않는다(살아 있는 창의 맥락을 잃게 하지 않는다)');
});

test('시작 표식이 있는 잠금(Linux)은 종전 판정 그대로 — 표지를 보지 않는다', { skip: process.platform !== 'linux' }, async (t) => {
    const other = otherProcess(t);
    let probes = 0;
    const lv = { ...liveness(null), probe: async () => { probes++; return 'dead'; } };
    const lease = { owner: 'X', pid: other.pid, renewed_at: Date.now(), boot_at: S.bootAt(), proc_start: S.procStart(other.pid), beacon: await closedBeacon(), host: os.hostname() };
    const { store, id } = await storeWithLease(t, lease, lv);
    assert.strictEqual(await store.acquireLease(id, 'B'), false, '같은 프로세스가 살아 있으면 그 주인이다');
    assert.strictEqual(probes, 0);
    const reused = await storeWithLease(t, { ...lease, proc_start: '1' }, lv);
    assert.strictEqual(await reused.store.acquireLease(reused.id, 'B'), true, '시작 표식이 다르면 종전대로 묵은 잠금');
});

test('이 창이 연 표지는 접속해 보지 않는다 — 같은 창의 다른 탭이 쥔 잠금', async (t) => {
    let probes = 0;
    const own = '\\\\.\\pipe\\deepassist-lease-0123456789abcdef';
    const lv = { endpoint: () => own, probe: async () => { probes++; return 'dead'; }, isEndpoint: () => true };
    const lease = { owner: 'A', pid: process.pid, renewed_at: Date.now(), boot_at: S.bootAt(), beacon: own, host: os.hostname() };
    const { store, id } = await storeWithLease(t, lease, lv);
    assert.strictEqual(await store.acquireLease(id, 'B'), false);
    assert.strictEqual(probes, 0);
});

/**
 * 주인 창의 이벤트 루프가 멈춘 동안 — 접속은 커널의 대기열에 쌓이고 주인이 받아 가지 못한다. macOS는 대기열(`kern.ipc.somaxconn`, 128)이
 * 차면 ECONNREFUSED를 돌려준다(Linux는 대기 → 시간 초과 → unknown). 판정마다 · 대화마다 새로 접속하면 살아 있는 잠금이 `dead`가 됐다
 * (2026-12-05 실측: 300회 중 129번째부터 dead). 같은 표지의 확인은 묶는다 — 진행 중인 확인을 나누고 `alive`는 잠시 다시 쓴다(`BeaconProber`).
 */
test('주인 루프가 멈춘 동안 여러 대화를 거듭 판정해도 살아 있는 잠금을 빼앗지 않는다(접속 대기열)', { skip: process.platform === 'win32' }, async (t) => {
    const home = tmp('dp-beacon-');
    const e = B.beaconEndpoint('feedfacefeedface', process.platform, home);
    fs.mkdirSync(path.dirname(e), { recursive: true });
    const owner = spawn(process.execPath, ['-e',
        `require('net').createServer((s) => s.destroy()).listen(${JSON.stringify(e)}, () => { console.log('up'); setTimeout(() => { const end = Date.now() + 8000; while (Date.now() < end) {} }, 50); })`],
    { stdio: ['ignore', 'pipe', 'ignore'] });
    t.after(() => { try { owner.kill('SIGKILL'); } catch (_) { } });
    await new Promise((r) => owner.stdout.once('data', r));
    await new Promise((r) => setTimeout(r, 300));

    const prober = new B.BeaconProber();
    const lv = { endpoint: () => undefined, probe: (x) => prober.probe(x), isEndpoint: (v) => B.isBeaconEndpoint(v) };
    const lease = { owner: 'A', pid: owner.pid, renewed_at: Date.now(), boot_at: S.bootAt(), beacon: e, host: os.hostname() };
    const convs = [];
    for (let i = 0; i < 10; i++) convs.push(await storeWithLease(t, lease, lv));
    const verdicts = [];
    for (let round = 0; round < 20; round++) {
        verdicts.push(...await Promise.all(convs.map(({ store, id }) => store.leaseHeldByOther(id, 'B'))));
    }
    assert.strictEqual(verdicts.length, 200);
    assert.ok(verdicts.every(Boolean), `살아 있는 잠금을 빼앗았다: ${verdicts.filter((v) => !v).length}/200`);
});

test('BeaconProber — 진행 중인 확인을 나누고 alive만 잠시 다시 쓴다(dead · unknown은 다시 묻는다)', async () => {
    let calls = 0;
    let answer = 'alive';
    let clock = 0;
    const p = new B.BeaconProber(async () => { calls += 1; await new Promise((r) => setTimeout(r, 5)); return answer; }, () => clock);
    assert.deepStrictEqual(await Promise.all([p.probe('a'), p.probe('a'), p.probe('a')]), ['alive', 'alive', 'alive']);
    assert.strictEqual(calls, 1, '동시에 온 확인이 하나로 묶이지 않았다');
    assert.strictEqual(await p.probe('a'), 'alive');
    assert.strictEqual(calls, 1, 'alive를 다시 쓰지 않았다');
    clock = B.ALIVE_REUSE_MS + 1;
    answer = 'dead';
    assert.strictEqual(await p.probe('a'), 'dead', '재사용 기간이 지나면 다시 묻는다');
    assert.strictEqual(await p.probe('a'), 'dead');
    assert.strictEqual(calls, 3, 'dead를 다시 썼다 — 죽음은 매번 확인한다');
    answer = 'unknown';
    assert.strictEqual(await p.probe('b'), 'unknown');
    assert.strictEqual(await p.probe('b'), 'unknown');
    assert.strictEqual(calls, 5, 'unknown을 다시 썼다');
    assert.ok(p.size() <= 1, `기억이 쌓인다: ${p.size()}`);
});
