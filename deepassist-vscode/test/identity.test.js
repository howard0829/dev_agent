/*
 * 접속 사용자 신원 해석 — 사번 추출과 디렉토리 응답 파싱 고정.
 *
 * 여기서 막는 것 넷:
 *   ① **사번 추출이 도메인 접두사를 못 떼는 것.** `whoami`/`os.userInfo()`는 환경에 따라
 *      `DOMAIN\12345`·`DOMAIN/12345`·`12345`로 다르게 나온다 — 하나만 맞추면 다른 환경에서
 *      조회가 통째로 404가 되고, 증상은 로그의 "조회 실패" 한 줄뿐이다.
 *   ② **응답 스키마를 잘못 읽는 것.** 값은 `data` 아래 한 겹 들어 있다(`{data:{NAME_KOR,…}}`).
 *      최상위에서 찾으면 항상 `fields-missing`이 된다.
 *   ③ **로그인 페이지를 신원으로 착각하는 것.** 사내 포털은 미인증 시 HTML을 200으로 준다 —
 *      그때 상태가 `not-json`으로 갈려야 원인이 한 줄로 드러난다.
 *   ④ **남의 신원을 로그에 찍는 것.** 응답의 `EMP_NO`가 조회한 사번과 다르면 경고 상태다.
 *
 * `undici`를 모킹해 네트워크 없이 돈다. `vscode`는 스텁이다.
 *
 * 실행: npm test  (node --test)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');

/** undici 모킹 — fetch는 시나리오별로 갈아끼우고, Agent 계열은 형태만 채운다. */
function makeUndici() {
    const state = { urls: [], respond: null, dispatchers: [] };
    return {
        state,
        mod: {
            fetch: async (url, init) => {
                // ⚠ **`signal`을 존중해야 한다.** 무시하면 이미 abort된 요청도 성공으로 답해
                //   타임아웃 계약 테스트가 **무조건 통과**한다(가짜 통과). 실제 undici는
                //   aborted 신호를 받으면 즉시 AbortError로 거절한다 — 그 계약만 흉내 낸다.
                if (init?.signal?.aborted) {
                    const err = new Error('This operation was aborted');
                    err.name = 'AbortError';
                    throw err;
                }
                state.urls.push(String(url));
                // 어떤 dispatcher로 나갔는가(없으면 undefined) — 프록시 미사용 고정을 여기서 본다.
                state.dispatchers.push(init?.dispatcher);
                return state.respond();
            },
            // http-dispatcher가 `new Agent({connect})`를 부른다 — 던지지만 않으면 된다.
            Agent: class { },
            ProxyAgent: class { },
        },
    };
}

/**
 * `child_process.spawn` 최소 대역 — curl 폴백용. 실제 프로세스는 뜨지 않는다.
 *
 * `scenario`가 `'missing'`이면 spawn이 `error`를 낸다(= curl 미설치). 그 밖엔
 * `{ stdout, stderr, code }`를 그대로 흘려보낸다. `calls`에 인자를 남겨 **무엇으로 불렀는지**
 * 까지 검사한다 — 폴백이 프록시를 몰래 타거나 `-k`로 검증을 끄면 여기서 걸린다.
 */
function fakeSpawn(scenario = { stdout: '', code: 0 }) {
    const { EventEmitter } = require('node:events');
    const calls = [];
    const spawn = (exe, args) => {
        calls.push({ exe, args });
        const child = new EventEmitter();
        child.stdout = new EventEmitter();
        child.stderr = new EventEmitter();
        child.kill = () => { };
        if (scenario === 'missing') {
            setImmediate(() => child.emit('error', new Error('ENOENT')));
            return child;
        }
        setImmediate(() => {
            if (scenario.stdout) child.stdout.emit('data', Buffer.from(scenario.stdout, 'utf8'));
            if (scenario.stderr) child.stderr.emit('data', Buffer.from(scenario.stderr, 'utf8'));
            child.emit('close', scenario.code ?? 0);
        });
        return child;
    };
    return { calls, spawn };
}

/** 응답 헬퍼 — undici Response의 우리가 쓰는 부분만. */
const reply = (body, { ok = true, status = 200 } = {}) => () => ({
    ok, status,
    arrayBuffer: async () => Buffer.from(body, 'utf8'),
});

/**
 * `dgram` 최소 대역 — **UDP 패킷은 나가지 않는다**(실제 코드도 그렇다: connect는 커널
 * 라우팅 조회일 뿐이다). 여기서 고정하려는 것은 "어디로 조회했고 무엇을 답으로 썼는가"다.
 */
function fakeDgram({ localAddress = '', fail = false } = {}) {
    const state = { connects: [] };
    return {
        state,
        mod: {
            createSocket: (type) => {
                const handlers = {};
                return {
                    on: (ev, cb) => { handlers[ev] = cb; },
                    connect: (port, host, cb) => {
                        state.connects.push({ type, port, host });
                        setImmediate(() => {
                            if (fail || !localAddress) {
                                handlers.error?.(new Error('ENETUNREACH'));
                                return;
                            }
                            cb();
                        });
                    },
                    address: () => ({ address: localAddress }),
                    close: () => { },
                };
            },
        },
    };
}

function load({ username = 'CORP\\12345', nets = {}, dgram = fakeDgram(), curl = fakeSpawn() } = {}) {
    const undici = makeUndici();
    // CA 풀 조립이 **실제로 일어났는지**를 센다. 실기기에서 이 접근은 OS 인증서 저장소
    // 전량 열거(Windows PowerShell, 최대 8초)라, 쓰지도 않을 때 도는지가 곧 접속 지연이다.
    const caProbe = { reads: 0 };
    // ⚠ `tls`·`child_process`·`fs`도 모킹한다. 번들에 함께 들어오는 `http-dispatcher`가 CA 풀을
    //   조립하려고 **OS 인증서 저장소를 실제로 읽기** 때문이다 — Windows에서는 PowerShell로
    //   전량 열거해(테스트당 최대 8초) `npm test`가 OS에 따라 몇 분씩 갈린다. 여기서 검증할
    //   대상은 사번 추출과 응답 파싱이고, CA 조립은 그 대상이 아니다.
    const { mod, vscode } = loadTs('util/identity.ts', {
        undici: undici.mod,
        os: { userInfo: () => ({ username }), networkInterfaces: () => nets },
        dgram: dgram.mod,
        tls: { get rootCertificates() { caProbe.reads += 1; return []; } },
        child_process: { execFile: (_c, _a, _o, cb) => cb(new Error('mocked')), spawn: curl.spawn },
        fs: { readFileSync: () => { throw new Error('mocked'); } },
    });
    vscode.__reset();
    return { ...mod, undici, vscode, dgram, caProbe, curl };
}

const DIR_URL = 'https://hr.corp.example/api/emp';

const okBody = (over = {}) => JSON.stringify({
    data: Object.assign(
        { EMP_NO: '12345', NAME_KOR: '홍길동', DEPT_NAME_KOR: '개발1팀', ETC: 'x' }, over),
});

// ── ① 사번 추출 ────────────────────────────────────────────────────────────

test('사번: Windows 도메인 접두사를 떼어낸다', async () => {
    const { resolveEmployeeNo } = load({ username: 'CORP\\12345' });
    assert.strictEqual(await resolveEmployeeNo(), '12345');
});

test('사번: 슬래시 구분자도 같은 결과다', async () => {
    const { resolveEmployeeNo } = load({ username: 'CORP/12345' });
    assert.strictEqual(await resolveEmployeeNo(), '12345');
});

test('사번: 접두사가 없으면 그대로 쓴다', async () => {
    const { resolveEmployeeNo } = load({ username: '12345' });
    assert.strictEqual(await resolveEmployeeNo(), '12345');
});

// ── URL 조립 ───────────────────────────────────────────────────────────────

test('조회 URL은 `<base>/<사번>`이고 끝 슬래시를 중복시키지 않는다', async () => {
    const { lookupDirectory, undici } = load();
    undici.state.respond = reply(okBody());
    await lookupDirectory(`${DIR_URL}/`, '12345');
    assert.deepStrictEqual(undici.state.urls, [`${DIR_URL}/12345`]);
});

test('사번은 URL 인코딩된다 — 경로를 벗어날 수 없다', async () => {
    const { lookupDirectory, undici } = load();
    undici.state.respond = reply(okBody());
    await lookupDirectory(DIR_URL, '../admin');
    assert.strictEqual(undici.state.urls[0], `${DIR_URL}/..%2Fadmin`);
});

// ── ② 응답 파싱 ────────────────────────────────────────────────────────────

test('data 아래 한 겹에서 이름·부서를 읽는다', async () => {
    const { lookupDirectory, undici } = load();
    undici.state.respond = reply(okBody());
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.deepStrictEqual(got, { userName: '홍길동', department: '개발1팀', status: 'ok', detail: '' });
});

// ── 실패 사유가 서버까지 갈 수 있는가 ──────────────────────────────────────
//
// status는 부류(`lookup-failed`)이고 detail은 그 안의 갈래다. detail이 비면 서버 로그를 보는
// 사람은 401인지 타임아웃인지 URL 오타인지 알 수 없어 사용자에게 출력 채널을 물어봐야 한다 —
// 실제로 그렇게 막혔다. 그래서 **실패 경로마다 detail이 비지 않는지**를 고정한다.

test('HTTP 상태가 detail에 담긴다', async () => {
    const { lookupDirectory, undici } = load();
    undici.state.respond = reply('nope', { ok: false, status: 401 });
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.match(got.detail, /http-401/);
});

test('조립된 URL이 detail에 담긴다 — URL 자체가 틀린 경우가 갈리게', async () => {
    const { lookupDirectory, undici } = load();
    undici.state.respond = reply('nope', { ok: false, status: 404 });
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.match(got.detail, /12345/);
});

test('네트워크 예외는 원문을 detail에 남긴다 — 부류로 뭉개지 않는다', async () => {
    const { lookupDirectory, undici } = load();
    undici.state.respond = () => { throw new Error('Failed to parse URL'); };
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.match(got.detail, /Failed to parse URL/);
});

test('필드 누락은 실제 키 목록을 detail에 담는다', async () => {
    const { lookupDirectory, undici } = load();
    undici.state.respond = reply(JSON.stringify({ data: { EMP_NO: '12345', NAME_ENG: 'Hong' } }));
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.match(got.detail, /NAME_ENG/);
});

test('모든 실패 경로가 비어 있지 않은 detail을 준다', async () => {
    const cases = [
        ['http', reply('x', { ok: false, status: 500 })],
        ['throw', () => { throw new Error('ENOTFOUND'); }],
        ['not-json', reply('<html>login</html>')],
        ['fields', reply(JSON.stringify({ data: { X: 1 } }))],
        ['mismatch', reply(okBody({ EMP_NO: '99999' }))],
    ];
    for (const [label, respond] of cases) {
        const { lookupDirectory, undici } = load();
        undici.state.respond = respond;
        const got = await lookupDirectory(DIR_URL, '12345');
        assert.notStrictEqual(got.status, 'ok', `${label}: 성공으로 분류됐다`);
        assert.ok(got.detail, `${label}: detail이 비었다 — 서버 로그에서 원인을 알 수 없다`);
    }
});

test('최상위에만 필드가 있으면 fields-missing이다 — 스키마를 추측하지 않는다', async () => {
    const { lookupDirectory, undici } = load();
    undici.state.respond = reply(JSON.stringify({ NAME_KOR: '홍길동', DEPT_NAME_KOR: '개발1팀' }));
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.strictEqual(got.status, 'fields-missing');
    assert.strictEqual(got.userName, '');
});

test('필드 누락은 data의 실제 키를 로그에 남긴다 — 진단이 한 줄로 끝나게', async () => {
    const { lookupDirectory, undici } = load();
    undici.state.respond = reply(JSON.stringify({ data: { EMP_NO: '12345', NAME_ENG: 'Hong' } }));
    const lines = [];
    await lookupDirectory(DIR_URL, '12345', { log: (l) => lines.push(l) });
    assert.ok(lines.some((l) => l.includes('NAME_ENG')), `키 목록이 없다: ${lines.join(' | ')}`);
});

// ── ③ JSON이 아닌 응답 ─────────────────────────────────────────────────────

test('로그인 페이지 HTML을 200으로 받으면 not-json이다', async () => {
    const { lookupDirectory, undici } = load();
    undici.state.respond = reply('<html><body>사내 로그인이 필요합니다</body></html>');
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.strictEqual(got.status, 'not-json');
});

test('not-json이면 본문 앞부분을 로그에 남긴다 — 로그인/차단/빈 응답이 갈리게', async () => {
    const { lookupDirectory, undici } = load();
    undici.state.respond = reply('<html><body>사내 로그인이 필요합니다</body></html>');
    const lines = [];
    await lookupDirectory(DIR_URL, '12345', { log: (l) => lines.push(l) });
    assert.ok(lines.some((l) => l.includes('로그인')), `본문 단서가 없다: ${lines.join(' | ')}`);
});

test('HTTP 오류는 lookup-failed다', async () => {
    const { lookupDirectory, undici } = load();
    undici.state.respond = reply('not found', { ok: false, status: 404 });
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.strictEqual(got.status, 'lookup-failed');
});

test('네트워크 예외도 lookup-failed로 흡수한다 — 접속을 막지 않는다', async () => {
    const { lookupDirectory, undici } = load();
    undici.state.respond = () => { throw new Error('ECONNREFUSED'); };
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.strictEqual(got.status, 'lookup-failed');
});

// ── ④ 사번 대조 ────────────────────────────────────────────────────────────

test('응답 EMP_NO가 조회한 사번과 다르면 empno-mismatch다', async () => {
    const { lookupDirectory, undici } = load();
    undici.state.respond = reply(okBody({ EMP_NO: '99999', NAME_KOR: '김철수' }));
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.strictEqual(got.status, 'empno-mismatch');
    assert.strictEqual(got.userName, '김철수');   // 값은 살려 보낸다(로그에 드러나야 한다)
});

test('EMP_NO가 응답에 없으면 대조하지 않는다 — 없는 것과 다른 것은 다르다', async () => {
    const { lookupDirectory, undici } = load();
    const body = JSON.stringify({ data: { NAME_KOR: '홍길동', DEPT_NAME_KOR: '개발1팀' } });
    undici.state.respond = reply(body);
    assert.strictEqual((await lookupDirectory(DIR_URL, '12345')).status, 'ok');
});

// ── URL 노브 ───────────────────────────────────────────────────────────────

test('설정 gtas.directoryUrl이 빌드 주입값보다 우선한다', () => {
    const { resolveDirectoryUrl, vscode } = load();
    vscode.__state.config['gtas.directoryUrl'] = 'https://custom.example/api';
    const got = resolveDirectoryUrl();
    assert.strictEqual(got.url, 'https://custom.example/api');
    assert.match(got.source, /gtas\.directoryUrl/);
});

test('설정도 빌드 주입값도 없으면 빈 URL이다 — 조회를 건너뛴다', () => {
    const { resolveDirectoryUrl } = load();
    assert.strictEqual(resolveDirectoryUrl().url, '');
});

// ── 캐시 ───────────────────────────────────────────────────────────────────
//
// 캐시의 목적은 폴링 억제다 — 재연결이 실패하면 60초 간격 무한 폴링으로 들어가는데, 캐시가
// 없으면 그 주기마다 사내 디렉토리를 두드린다. 그런데 **성공과 실패에 같은 수명을 주면**
// URL 설정을 고치는 동안 갇힌다(오타 → 실패 캐시 → 고쳐도 12시간 동안 조회가 안 나감).
// 아래 넷이 그 균형을 고정한다.

/** globalState 최소 대역 — 실제 저장/조회 semantics만. */
function fakeContext() {
    const store = new Map();
    return { globalState: { get: (k) => store.get(k), update: async (k, v) => void store.set(k, v) } };
}

const CACHE_KEY = 'deepassist.identity.v1';

/** URL이 설정된 상태로 로드한다 — 캐시 테스트는 전부 조회가 도는 상태를 전제한다. */
function loadWithUrl(opts = {}) {
    const loaded = load(opts);
    loaded.vscode.__state.config['gtas.directoryUrl'] = DIR_URL;
    return loaded;
}

test('성공은 캐시로 답한다 — 재연결 폴링마다 조회하지 않는다', async () => {
    const { resolveIdentity, undici } = loadWithUrl();
    undici.state.respond = reply(okBody());
    const ctx = fakeContext();
    assert.strictEqual((await resolveIdentity(ctx)).userName, '홍길동');
    assert.strictEqual((await resolveIdentity(ctx)).userName, '홍길동');
    assert.strictEqual(undici.state.urls.length, 1, '두 번째 호출이 네트워크를 다시 탔다');
});

test('실패는 10분 뒤 다시 조회한다 — 12시간 갇히지 않는다', async () => {
    const { resolveIdentity, undici } = loadWithUrl();
    undici.state.respond = reply('nope', { ok: false, status: 404 });
    const ctx = fakeContext();
    await resolveIdentity(ctx);
    // 11분 전에 실패한 것으로 시계를 되돌린다(성공 TTL 12시간이면 여기서 재조회가 없어야 한다).
    const entry = ctx.globalState.get(CACHE_KEY);
    await ctx.globalState.update(CACHE_KEY, { ...entry, at: Date.now() - 11 * 60 * 1000 });
    undici.state.respond = reply(okBody());
    assert.strictEqual((await resolveIdentity(ctx)).userName, '홍길동');
    assert.strictEqual(undici.state.urls.length, 2, '실패 캐시가 만료되지 않았다');
});

test('실패 캐시가 아직 유효하면 사유를 로그에 남긴다 — 캐시인지 URL인지 갈리게', async () => {
    const { resolveIdentity, undici } = loadWithUrl();
    undici.state.respond = reply('nope', { ok: false, status: 404 });
    const ctx = fakeContext();
    await resolveIdentity(ctx);
    const lines = [];
    await resolveIdentity(ctx, { log: (l) => lines.push(l) });
    assert.ok(lines.some((l) => l.includes('캐시된 실패')), `단서가 없다: ${lines.join(' | ')}`);
});

test('URL이 바뀌면 캐시는 무효다 — 옛 URL의 결과를 계속 쓰지 않는다', async () => {
    const { resolveIdentity, undici, vscode } = loadWithUrl();
    undici.state.respond = reply(okBody());
    const ctx = fakeContext();
    await resolveIdentity(ctx);
    vscode.__state.config['gtas.directoryUrl'] = 'https://other.example/api';
    await resolveIdentity(ctx);
    assert.strictEqual(undici.state.urls.length, 2, 'URL을 바꿨는데 옛 캐시가 답했다');
    assert.strictEqual(undici.state.urls[1], 'https://other.example/api/12345');
});

test('URL이 없으면 캐시를 쓰지도 남기지도 않는다 — 설정 즉시 반영되게', async () => {
    const { resolveIdentity, undici } = load();     // ⚠ URL 미설정 상태 그대로
    const ctx = fakeContext();
    const got = await resolveIdentity(ctx);
    assert.strictEqual(got.status, 'no-url');
    assert.strictEqual(got.employeeNo, '12345');
    assert.strictEqual(ctx.globalState.get(CACHE_KEY), undefined, 'no-url을 캐시했다');
    assert.strictEqual(undici.state.urls.length, 0);
});


// ── 내부(사설) IP ───────────────────────────────────────────────────────────
//
// 서버 로그의 peer 주소는 NAT·프록시·VPN을 지나면 게이트웨이 주소라 "어느 자리에서 붙었나"를
// 잃는다. 그래서 클라가 자기 내부 IP를 함께 보고한다. 여기서 막는 것 셋:
//   ① **추측으로 고르는 것.** 인터페이스가 여럿인 PC(WSL·Docker·VPN)에서 어느 것이 실제
//      경로인지는 목록만 봐서는 알 수 없다 — 서버로 나가는 경로를 커널에 직접 묻는다.
//   ② **폴백이 가상 어댑터를 고르는 것.** 라우팅 조회가 안 될 때 `172.17.0.1`(도커)이
//      "이 사람의 자리"로 로그에 남으면 조용히 틀린 단서가 된다.
//   ③ **IP가 캐시에 굳는 것.** 사번·이름·부서와 달리 접속마다 바뀌는 값이다.

const DOCKER_NETS = {
    'docker0': [{ address: '172.17.0.1', family: 'IPv4', internal: false }],
    '이더넷': [{ address: '10.20.30.40', family: 'IPv4', internal: false }],
    'lo': [{ address: '127.0.0.1', family: 'IPv4', internal: true }],
};

test('내부 IP는 서버로 나가는 경로를 커널에 물어 정한다 — 목록에서 추측하지 않는다', async () => {
    const { resolveIdentity, dgram } = load({
        nets: DOCKER_NETS,                                   // ⚠ 목록에는 도커가 먼저 있다
        dgram: fakeDgram({ localAddress: '10.20.30.40' }),
    });
    const got = await resolveIdentity(fakeContext(), null, 'ws://192.0.2.10:8000/ws');
    assert.strictEqual(got.localIp, '10.20.30.40');
    assert.deepStrictEqual(
        dgram.state.connects.map((c) => c.host), ['192.0.2.10'],
        '서버 호스트가 아닌 곳으로 라우팅을 물었다');
});

test('라우팅 조회가 실패하면 인터페이스 목록으로 폴백한다 — 가상 어댑터는 후순위', async () => {
    const { resolveIdentity } = load({ nets: DOCKER_NETS, dgram: fakeDgram({ fail: true }) });
    const got = await resolveIdentity(fakeContext(), null, 'ws://192.0.2.10:8000/ws');
    assert.strictEqual(got.localIp, '10.20.30.40', '도커 브리지를 사람의 자리로 골랐다');
});

test('링크로컬(169.254)과 루프백은 후보가 아니다 — 주소를 못 받은 상태다', async () => {
    const { resolveIdentity } = load({
        nets: {
            'Wi-Fi': [{ address: '169.254.10.1', family: 'IPv4', internal: false }],
            'lo': [{ address: '127.0.0.1', family: 'IPv4', internal: true }],
        },
        dgram: fakeDgram({ fail: true }),
    });
    const got = await resolveIdentity(fakeContext(), null, 'ws://192.0.2.10:8000/ws');
    assert.strictEqual(got.localIp, '', 'APIPA/루프백을 내부 IP로 보고했다');
});

test('⚠ 내부 IP는 캐시되지 않는다 — 어제 자리의 주소가 오늘 로그에 찍히면 안 된다', async () => {
    const first = loadWithUrl();
    first.undici.state.respond = reply(okBody());
    const ctx = fakeContext();
    // 1) 라우팅 조회가 안 되는 상태로 한 번 — 캐시가 만들어진다.
    const a = await first.resolveIdentity(ctx, null, 'ws://192.0.2.10:8000/ws');
    assert.strictEqual(a.localIp, '');

    // 2) 자리를 옮겼다(IP가 생겼다). 이름·부서는 캐시가 답하지만 IP는 새 값이어야 한다.
    const moved = load({ dgram: fakeDgram({ localAddress: '10.99.99.99' }) });
    moved.vscode.__state.config['gtas.directoryUrl'] = DIR_URL;
    moved.undici.state.respond = reply(okBody());
    const b = await moved.resolveIdentity(ctx, null, 'ws://192.0.2.10:8000/ws');
    assert.strictEqual(b.userName, '홍길동');
    assert.strictEqual(b.localIp, '10.99.99.99', '캐시된(빈) IP가 새 주소를 덮었다');
    assert.strictEqual(
        ctx.globalState.get(CACHE_KEY).identity.localIp, '',
        'IP가 globalState에 굳었다 — 다음 접속이 옛 주소를 들고 나간다');
});

test('사번을 못 얻어도 내부 IP는 보고한다 — 한 조각이라도 자리를 짚게', async () => {
    const { resolveIdentity } = load({
        username: '', dgram: fakeDgram({ localAddress: '10.20.30.40' }),
    });
    const got = await resolveIdentity(fakeContext(), null, 'ws://192.0.2.10:8000/ws');
    assert.strictEqual(got.status, 'no-account');
    assert.strictEqual(got.localIp, '10.20.30.40');
});

test('서버 URL 파싱 — 스킴·포트·경로를 떼고 호스트만 남긴다', () => {
    const { hostOfUrl } = load();
    assert.strictEqual(hostOfUrl('ws://10.1.2.3:8000/ws'), '10.1.2.3');
    assert.strictEqual(hostOfUrl('https://gtas.corp.example/ws'), 'gtas.corp.example');
    assert.strictEqual(hostOfUrl('10.1.2.3:8000'), '10.1.2.3');
    assert.strictEqual(hostOfUrl(''), '');
});


// ── 저장된 캐시의 **모양** (2026-09-04 실사고) ───────────────────────────────
//
// `detail`을 추가했을 때 캐시 키를 그대로 뒀더니, `detail`이 없던 구버전(1.0.15)이 남긴 항목이
// 새 코드에서 되살아나 `detail: undefined`인 신원이 됐다 → 헤더가 통째로 빠지고 서버 로그에는
// `[lookup-failed]`만 남는다(사유를 서버에서 보겠다는 이 기능의 목적이 사라진다).
// ⚠ `resolveIdentity`는 activate에서 **한 번만** 돈다 — 한 번 오염되면 캐시 수명(10분)이 아니라
//   **그 창이 살아 있는 내내** detail 없이 접속한다.

test('구버전이 남긴 캐시(필드 누락)는 쓰지 않고 다시 조회한다', async () => {
    const { resolveIdentity, undici } = loadWithUrl();
    undici.state.respond = reply('nope', { ok: false, status: 401 });
    const ctx = fakeContext();

    const first = await resolveIdentity(ctx);
    assert.ok(first.detail, '최초 조회부터 detail이 비었다');

    // 구버전이 남긴 모양 — `detail` 키 자체가 없다.
    const entry = ctx.globalState.get(CACHE_KEY);
    const legacy = { ...entry, identity: { ...entry.identity } };
    delete legacy.identity.detail;
    await ctx.globalState.update(CACHE_KEY, legacy);

    const again = await resolveIdentity(ctx);
    assert.ok(again.detail, '구버전 캐시가 그대로 되살아나 detail이 사라졌다');
    assert.strictEqual(undici.state.urls.length, 2, '모양이 다른 캐시를 그대로 썼다');
});

test('모양이 다른 캐시를 버릴 때는 근거를 남긴다 — 재조회 이유를 알 수 있게', async () => {
    const { resolveIdentity, undici } = loadWithUrl();
    undici.state.respond = reply(okBody());
    const ctx = fakeContext();
    await resolveIdentity(ctx);
    const entry = ctx.globalState.get(CACHE_KEY);
    const legacy = { ...entry, identity: { ...entry.identity } };
    delete legacy.identity.detail;
    await ctx.globalState.update(CACHE_KEY, legacy);

    const lines = [];
    await resolveIdentity(ctx, { log: (l) => lines.push(l) });
    assert.ok(lines.some((l) => l.includes('지금 형식과 달라')),
        `버린 근거가 없다: ${lines.join(' | ')}`);
});

test('망가진 캐시가 접속을 막지 않는다 — 없는 것으로 치고 조회한다', async () => {
    // globalState는 밖에서도 망가질 수 있다(다른 확장·수동 편집·중단된 쓰기).
    const { resolveIdentity, undici } = loadWithUrl();
    undici.state.respond = reply(okBody());
    for (const junk of [null, 42, 'string', {}, { at: 'x', url: DIR_URL, identity: {} },
                        { at: Date.now(), url: DIR_URL, identity: null }]) {
        const ctx = fakeContext();
        await ctx.globalState.update(CACHE_KEY, junk);
        const got = await resolveIdentity(ctx);
        assert.strictEqual(got.userName, '홍길동', `망가진 캐시에 걸렸다: ${JSON.stringify(junk)}`);
    }
    assert.ok(undici.state.urls.length >= 6);
});

// ── 신원 → 헤더 (아무도 덮지 않던 구간) ──────────────────────────────────────
//
// `lookupDirectory`가 detail을 만드는 것과 서버가 detail을 읽는 것은 각각 고정돼 있었는데,
// **그 사이**(resolveIdentity → setIdentity → 실제 헤더)는 비어 있었다. 2026-09-04 사고는
// 정확히 그 틈에서 났다 — 양쪽 끝이 다 통과하는데 값이 중간에서 사라졌다.

/** `WSClient`의 setIdentity만 태워 실제로 만들어지는 헤더를 본다(소켓은 열지 않는다). */
function headersFor(identity) {
    const { WSClient } = loadTs('connection/ws-client.ts').mod;
    const c = Object.create(WSClient.prototype);
    c.identityHeaders = {};
    WSClient.prototype.setIdentity.call(c, identity);
    return c.identityHeaders;
}

test('실패한 신원은 detail 헤더를 싣고 나간다 — 캐시 경로에서도', async () => {
    const { resolveIdentity, undici } = loadWithUrl();
    undici.state.respond = reply('nope', { ok: false, status: 401 });
    const ctx = fakeContext();

    for (const label of ['최초', '캐시']) {
        const identity = await resolveIdentity(ctx);
        const h = headersFor(identity);
        assert.ok(h['x-gtas-identity-detail'], `${label}: detail 헤더가 없다`);
        assert.match(decodeURIComponent(h['x-gtas-identity-detail']), /http-401/, label);
        assert.strictEqual(h['x-gtas-identity-status'], 'lookup-failed', label);
    }
});

test('성공한 신원에는 detail 헤더가 붙지 않는다 — 빈 값을 보내지 않는다', async () => {
    const { resolveIdentity, undici } = loadWithUrl();
    undici.state.respond = reply(okBody());
    const h = headersFor(await resolveIdentity(fakeContext()));
    assert.strictEqual(h['x-gtas-identity-detail'], undefined);
    assert.strictEqual(decodeURIComponent(h['x-gtas-user-name']), '홍길동');
});


// ── 사유 길이 (2026-09-04) ──────────────────────────────────────────────────
//
// URL을 사유에 붙이는 목적은 "URL 자체가 틀렸는가"를 서버 로그에서 즉시 가리는 것이다.
// 상한이 60자이던 시절에는 실제 사내 URL이 딱 그 경계에 걸려
// (`http-401 @https://gtas.company.co.kr/api/v1/directory/emp/12`) 목적이 그대로 무너졌다.
// 게다가 말없이 잘려서, 보는 사람은 그것이 원래 주소인 줄 안다.

/** 실제 사내 주소 길이의 URL — 60자 상한에서는 반드시 잘리던 모양. */
const LONG_URL = 'https://gtas.company.co.kr/api/v1/directory/employee';

test('긴 사내 URL이 사유에 통째로 담긴다 — 잘리면 URL 오타를 못 가린다', async () => {
    const { resolveIdentity, undici, vscode } = load();
    vscode.__state.config['gtas.directoryUrl'] = LONG_URL;
    undici.state.respond = reply('nope', { ok: false, status: 401 });

    const got = await resolveIdentity(fakeContext());
    assert.ok(got.detail.includes(`${LONG_URL}/12345`),
        `URL이 잘렸다 — 오타를 판별할 수 없다: ${got.detail}`);
    assert.ok(!got.detail.includes('…'), `잘리지 않아야 하는데 잘렸다: ${got.detail}`);
});

test('그래도 상한을 넘으면 잘렸다는 것이 보인다 — 말없이 자르지 않는다', async () => {
    const { resolveIdentity, undici, vscode } = load();
    // 상한(120)을 확실히 넘기는 주소.
    vscode.__state.config['gtas.directoryUrl'] = `https://hr.example/${'seg/'.repeat(40)}api`;
    undici.state.respond = reply('nope', { ok: false, status: 401 });

    const got = await resolveIdentity(fakeContext());
    assert.ok(got.detail.endsWith('…'), `잘렸는데 표시가 없다: ${got.detail}`);
    assert.ok(got.detail.length <= 120, `상한을 넘었다: ${got.detail.length}자`);
});

test('긴 URL이 헤더까지 살아서 간다 — 클라 상한이 서버 상한보다 좁으면 안 된다', async () => {
    // ⚠ 클라가 먼저 버리면 서버가 아무리 넉넉해도 그 정보는 영영 오지 않는다.
    //   두 상한은 한 세트다(서버 `_IDENTITY_DETAIL_MAX_LEN` = 120).
    const { resolveIdentity, undici, vscode } = load();
    vscode.__state.config['gtas.directoryUrl'] = LONG_URL;
    undici.state.respond = reply('nope', { ok: false, status: 401 });

    const h = headersFor(await resolveIdentity(fakeContext()));
    const sent = decodeURIComponent(h['x-gtas-identity-detail']);
    assert.ok(sent.includes(`${LONG_URL}/12345`), `헤더에서 URL이 잘렸다: ${sent}`);
});


// ── CA 조립은 요청 예산 밖 (2026-09-04 실사고) ───────────────────────────────
//
// `getProxyDispatcher()`는 세션 첫 호출에서 OS 인증서 저장소를 훑는다(Windows는 PowerShell
// 전량 열거 — 자체 상한만 8초로, 조회 예산 3초보다 크다). 이걸 예산 **안**에 두면 소켓 하나
// 열리기 전에 abort가 걸리고 사유가 `timeout`으로 기록돼, **curl은 되는데 확장만 실패**하는
// 모양이 된다. 신고된 증상이 정확히 그것이었다.
//
// ⚠ 첫 테스트는 실제로 3초 넘게 기다린다. 예산(LOOKUP_TIMEOUT_MS)이 코드 상수라 그보다 긴
//   조립을 흉내 내야 판별이 되기 때문이다 — 짧게 줄이면 수정 전 코드에서도 통과한다.

/** dispatcher 조립만 느린 환경. 조회 자체는 즉시 응답한다(예산의 시작 시점만 본다). */
function loadWithSlowCa(delayMs) {
    const undici = makeUndici();
    const { mod, vscode } = loadTs('util/identity.ts', {
        undici: undici.mod,
        os: { userInfo: () => ({ username: 'CORP\\12345' }), networkInterfaces: () => ({}) },
        dgram: fakeDgram().mod,
        // 실제 CA 조립 대신 지연만 흉내 낸다 — 재는 것은 "예산이 언제 시작되는가"다.
        './http-dispatcher': {
            // ⚠ 신원 조회는 **프록시를 타지 않는다** — `getDirectDispatcher`를 쓴다.
            getDirectDispatcher: async () => {
                await new Promise((r) => setTimeout(r, delayMs));
                return undefined;
            },
            // ⚠ 모듈 목은 실제 export를 다 덮어야 한다 — 빠지면 조회 자체가 죽는다.
            resolveProxy: () => ({ proxy: '', source: '없음(직접 접속)', bypassed: false }),
        },
    });
    vscode.__reset();
    vscode.__state.config['gtas.directoryUrl'] = DIR_URL;
    return { ...mod, undici, vscode };
}

test('느린 CA 조립이 조회 예산을 먹지 않는다 — 요청은 그 뒤에 시작된다', async () => {
    const { resolveIdentity, undici } = loadWithSlowCa(3200);   // 예산(3초)보다 길게
    undici.state.respond = reply(okBody());

    const got = await resolveIdentity(fakeContext());
    assert.strictEqual(got.status, 'ok',
        `CA 조립 시간이 예산을 먹어 조회가 죽었다: [${got.status}] ${got.detail}`);
    assert.strictEqual(got.userName, '홍길동');
    assert.strictEqual(undici.state.urls.length, 1, '요청이 나가지 않았다');
});

test('CA 조립이 오래 걸리면 그 사실을 로그에 남긴다 — 접속 지연 원인이 보이게', async () => {
    const { resolveIdentity, undici } = loadWithSlowCa(2100);   // CA_SLOW_WARN_MS 초과
    undici.state.respond = reply(okBody());
    const lines = [];
    await resolveIdentity(fakeContext(), { log: (l) => lines.push(l) });
    assert.ok(lines.some((l) => /CA 번들 조립에 \d+ms/.test(l)),
        `느린 조립이 로그에 없다: ${lines.join(' | ')}`);
});

// ── 실패 사유의 **경로 표식** (2026-09-04, 세 번째 timeout 원인) ─────────────
//
// `timeout` 한 줄로는 프록시를 탔는지 직접 나갔는지 가릴 수 없었다 — 같은 증상을 세 번 쫓은
// 이유가 그것이다. 이제 사유에 `via-proxy`/`direct`가 실려 **서버 로그까지** 간다.
// ⚠ 여기서 고정하는 것은 값이 아니라 **관측 가능성**이다. 표식이 사라지면 다음 신고에서
//   또 코드를 읽어 추론해야 한다.

/** 프록시 환경변수를 비운 상태에서 `overrides`만 켠다(주변 환경에 흔들리지 않게). */
async function withProxyEnv(overrides, fn) {
    const names = ['HTTPS_PROXY', 'https_proxy', 'HTTP_PROXY', 'http_proxy',
        'ALL_PROXY', 'all_proxy', 'NO_PROXY', 'no_proxy'];
    const prev = {};
    for (const n of names) { prev[n] = process.env[n]; delete process.env[n]; }
    Object.assign(process.env, overrides);
    try { return await fn(); } finally {
        for (const n of names) {
            if (prev[n] === undefined) delete process.env[n]; else process.env[n] = prev[n];
        }
    }
}

test('직접 나간 조회는 실패 사유에 direct가 실린다', async () => {
    await withProxyEnv({}, async () => {
        const { lookupDirectory, undici } = load();
        undici.state.respond = () => { throw new Error('ENOTFOUND'); };
        const got = await lookupDirectory(DIR_URL, '12345');
        assert.match(got.detail, /direct/, `경로 표식이 없다: ${got.detail}`);
    });
});

test('프록시가 잡혀 있어도 신원 조회는 프록시로 나가지 않는다 — 사내 호스트라 고정', async () => {
    // ⚠ 계약이 뒤집힌 자리다. 예전에는 여기서 ProxyAgent가 나왔고, 잘못 잡힌 프록시가 사내
    //   요청을 삼켜 조용히 매달리다 `timeout`이 됐다(원인 셋 중 둘이 이 경로였다).
    await withProxyEnv({ HTTPS_PROXY: 'http://proxy.corp.example:3128' }, async () => {
        const { lookupDirectory, undici } = load();
        undici.state.respond = reply(okBody());
        const got = await lookupDirectory(DIR_URL, '12345');
        assert.strictEqual(got.status, 'ok');
        const d = undici.state.dispatchers[0];
        assert.notStrictEqual(d?.constructor?.name, 'ProxyAgent',
            '프록시로 나갔다 — 사내 조회에 프록시가 다시 끼어들었다');
    });
});

test('프록시가 설정돼 있었다는 사실은 사유에 남는다 — direct(proxy-off)', async () => {
    // 프록시를 안 타는 것과, 프록시가 아예 없는 환경인 것은 다르다. 다음 진단의 배경이 된다.
    await withProxyEnv({ HTTPS_PROXY: 'http://proxy.corp.example:3128' }, async () => {
        const { lookupDirectory, undici } = load();
        undici.state.respond = () => { throw new Error('ENOTFOUND'); };
        const got = await lookupDirectory(DIR_URL, '12345');
        assert.match(got.detail, /direct\(proxy-off\)/, `프록시 환경이 사유에 없다: ${got.detail}`);
    });
});

test('표식은 URL보다 앞이라 detail이 잘려도 살아남는다', async () => {
    // ⚠ detail은 120자에서 **뒤부터** 잘린다. 표식을 URL 뒤에 두면 정작 원인을 가르는 그
    //   한 단어가 먼저 사라진다 — 긴 사내 URL에서 실제로 그렇게 된다.
    const longUrl = `https://very-long-internal-directory-host.corp.example/api/v2/employee/lookup/${'x'.repeat(80)}`;
    await withProxyEnv({ HTTPS_PROXY: 'http://proxy.corp.example:3128' }, async () => {
        const { lookupDirectory, undici } = load();
        undici.state.respond = () => {
            const err = new Error('This operation was aborted');
            err.name = 'AbortError';
            throw err;
        };
        const got = await lookupDirectory(longUrl, '12345');
        assert.ok(got.detail.length <= 120, `상한을 넘었다(${got.detail.length}자)`);
        // 사유·경로 표식이 모두 URL 앞에 있어야 한다 — 잘리는 쪽은 언제나 뒤(URL)다.
        assert.ok(got.detail.startsWith('timeout '), `원래 사유가 밀려났다: ${got.detail}`);
        assert.match(got.detail, /direct\(proxy-off\).*@/, `경로 표식이 희생됐다: ${got.detail}`);
        assert.match(got.detail, /…$/, '잘렸는데 표식(…)이 없다');
    });
});

// ── `http:`면 dispatcher 자체가 필요 없다 ────────────────────────────────────
//
// CA 번들 조립은 실기기에서 OS 인증서 저장소 전량 열거다(Windows PowerShell, 자체 상한 8초).
// 예전에는 스킴과 무관하게 무조건 조립해, 평문 http 디렉토리에서도 `activate()`가 **쓰지도
// 않을** 인증서를 훑느라 접속이 늦어졌다. TLS가 없으면 CA도 dispatcher도 만들지 않는다.

test('http:// 디렉토리면 CA를 조립하지 않는다 — 쓰지도 않을 인증서 전량 열거를 물지 않게', async () => {
    const { lookupDirectory, undici, caProbe } = load();
    undici.state.respond = reply(okBody());
    const got = await lookupDirectory('http://hr.corp.example/api/emp', '12345');
    assert.strictEqual(got.status, 'ok');
    assert.strictEqual(caProbe.reads, 0, 'TLS가 없는데 OS 인증서 저장소를 훑었다');
    // ⚠ CA를 안 싣는 것과 dispatcher를 안 주는 것은 다르다. 안 주면 undici가 **전역
    //   dispatcher**를 쓰고, 확장 호스트는 모든 확장이 한 프로세스라 남이 깔아 둔 프록시를
    //   타게 된다 — 방금 없앤 경로가 뒷문으로 돌아온다.
    assert.ok(undici.state.dispatchers[0], 'dispatcher가 없다 — 전역 dispatcher를 타게 된다');
});

test('https:// 디렉토리면 CA는 계속 싣는다 — 프록시 미사용과 TLS 대충은 다르다', async () => {
    // ⚠ 사내 https 호스트는 사내 CA로 서명돼 있고 undici는 OS 저장소를 보지 않는다.
    //   프록시를 끊었다고 CA까지 빠지면 `unable to verify the first certificate`로 되돌아간다.
    const { lookupDirectory, undici, caProbe } = load();
    undici.state.respond = reply(okBody());
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.strictEqual(got.status, 'ok');
    assert.ok(caProbe.reads > 0, '사내 CA 없이 나갔다 — 사내 인증서 검증이 깨진다');
    assert.ok(undici.state.dispatchers[0], 'https인데 dispatcher가 없다');
});

// ── curl 폴백 (사용자 요청, 2026-09-04) ──────────────────────────────────────
//
// `fetch`(undici)와 curl은 **다른 스택**이다 — curl은 OS 인증서 저장소와 OS 네트워크 설정을
// 그대로 쓴다. "cmd에서 curl은 즉시 되는데 확장만 timeout"이 여러 번 신고됐으므로, 정상
// 경로가 **전송 단계에서** 실패하면 curl로 한 번 더 시도한다.
// ⚠ 이것은 우회다 — 성공해도 그 사실을 남긴다(`detail: 'via-curl'`). 조용히 성공시키면
//   배포가 외부 바이너리에 의존하게 된 사실이 아무 데도 보이지 않는다.

/** 전송 단계에서 죽는 fetch(= 폴백이 도는 조건). */
const abortingFetch = () => {
    const err = new Error('This operation was aborted');
    err.name = 'AbortError';
    throw err;
};

test('fetch가 전송 단계에서 죽으면 curl 폴백이 답을 가져온다', async () => {
    const { lookupDirectory, undici } = load({ curl: fakeSpawn({ stdout: `${okBody()}\n200`, code: 0 }) });
    undici.state.respond = abortingFetch;
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.strictEqual(got.status, 'ok', `폴백이 안 돌았다: ${got.detail}`);
    assert.strictEqual(got.userName, '홍길동');
    assert.strictEqual(got.department, '개발1팀');
});

test('폴백으로 성공한 사실은 detail에 남는다 — 서버 로그에서 보이게', async () => {
    // ⚠ 정상 경로가 막혀 있다는 뜻이다. 조용히 넘기면 그 의존이 아무 데도 보이지 않는다.
    const { lookupDirectory, undici } = load({ curl: fakeSpawn({ stdout: `${okBody()}\n200`, code: 0 }) });
    undici.state.respond = abortingFetch;
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.strictEqual(got.detail, 'via-curl');
});

test('정상 경로로 성공하면 아무것도 붙지 않는다 — 조용함이 기본', async () => {
    const { lookupDirectory, undici, curl } = load();
    undici.state.respond = reply(okBody());
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.strictEqual(got.detail, '');
    assert.strictEqual(curl.calls.length, 0, '성공했는데 curl을 불렀다');
});

test('폴백은 프록시를 타지 않고 검증도 끄지 않는다 — 인자로 고정', async () => {
    // ⚠ 폴백이 몰래 다른 정책으로 돌면 두 경로가 갈린다. `-k`는 **닿는 방법**이 아니라
    //   검증 포기라 절대 들어가면 안 된다.
    const { lookupDirectory, undici, curl } = load({ curl: fakeSpawn({ stdout: `${okBody()}\n200`, code: 0 }) });
    undici.state.respond = abortingFetch;
    await lookupDirectory(DIR_URL, '12345');
    assert.strictEqual(curl.calls.length, 1);
    const { exe, args } = curl.calls[0];
    assert.strictEqual(exe, 'curl');
    assert.ok(args.includes('--noproxy') && args[args.indexOf('--noproxy') + 1] === '*',
        `프록시 우회가 빠졌다: ${args.join(' ')}`);
    assert.ok(!args.includes('-k') && !args.includes('--insecure'), '인증서 검증을 껐다');
    assert.strictEqual(args[args.length - 1], `${DIR_URL}/12345`, 'URL이 마지막 인자가 아니다');
});

test('HTTP 상태 실패에는 폴백하지 않는다 — 서버가 준 답이다', async () => {
    // curl로 다시 물어도 같은 401이 온다. 3초를 더 쓰고 같은 결과를 얻을 뿐이다.
    const { lookupDirectory, undici, curl } = load({ curl: fakeSpawn({ stdout: `${okBody()}\n200`, code: 0 }) });
    undici.state.respond = reply('nope', { ok: false, status: 401 });
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.match(got.detail, /http-401/);
    assert.strictEqual(curl.calls.length, 0, '서버 응답에까지 폴백했다');
});

test('JSON이 아닌 본문에도 폴백하지 않는다 — 로그인 페이지도 서버가 준 답이다', async () => {
    const { lookupDirectory, undici, curl } = load({ curl: fakeSpawn({ stdout: `${okBody()}\n200`, code: 0 }) });
    undici.state.respond = reply('<html>login</html>');
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.strictEqual(got.status, 'not-json');
    assert.strictEqual(curl.calls.length, 0);
});

test('둘 다 실패하면 사유를 둘 다 남긴다 — 어느 스택이 어디서 막혔는지', async () => {
    const { lookupDirectory, undici } = load({ curl: fakeSpawn({ stdout: '\n000', stderr: 'timed out', code: 28 }) });
    undici.state.respond = abortingFetch;
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.match(got.detail, /timeout/, `원래 사유가 사라졌다: ${got.detail}`);
    assert.match(got.detail, /curl:exit-28/, `폴백 사유가 없다: ${got.detail}`);
});

test('curl이 없으면 단정하지 않고 구분 못 한다고 적는다', async () => {
    // ⚠ spawnCapture의 null은 "미설치"와 "상한초과"를 구분하지 못한다. 하나로 단정하면
    //   다음 사람이 없는 curl을 찾아 헤매거나, 있는 curl을 없다고 믿는다.
    const { lookupDirectory, undici } = load({ curl: fakeSpawn('missing') });
    undici.state.respond = abortingFetch;
    const got = await lookupDirectory(DIR_URL, '12345');
    assert.match(got.detail, /curl:no-exec\?/, `폴백 실패 사유가 없다: ${got.detail}`);
});

// ── 폴백으로 얻은 값이 **끝까지 적용되는가** ────────────────────────────────
//
// `lookupDirectory`가 값을 만드는 것과 서버가 헤더를 읽는 것은 각각 고정돼 있어도, 그 사이
// (resolveIdentity → 캐시 → setIdentity → 실제 헤더)에서 값이 사라진 전례가 있다(2026-09-04).
// 폴백 경로는 그 구간을 새로 지나므로 여기서 끝단까지 고정한다.

test('폴백으로 얻은 이름·부서가 헤더까지 그대로 나간다', async () => {
    const { resolveIdentity, undici } = loadWithUrl({
        curl: fakeSpawn({ stdout: `${okBody()}\n200`, code: 0 }),
    });
    undici.state.respond = abortingFetch;
    const identity = await resolveIdentity(fakeContext());
    assert.strictEqual(identity.userName, '홍길동', '폴백 값이 resolveIdentity에서 사라졌다');
    assert.strictEqual(identity.department, '개발1팀');

    const h = headersFor(identity);
    assert.strictEqual(decodeURIComponent(h['x-gtas-user-name'] || ''), '홍길동',
        '헤더 구간에서 이름이 사라졌다 — 서버 로그에는 사번만 남는다');
    assert.strictEqual(decodeURIComponent(h['x-gtas-department'] || ''), '개발1팀');
    assert.strictEqual(h['x-gtas-identity-status'], 'ok');
    assert.strictEqual(decodeURIComponent(h['x-gtas-identity-detail'] || ''), 'via-curl',
        '폴백이었다는 사실이 헤더에서 사라졌다 — 서버 로그에 안 남는다');
});

test('폴백 성공도 캐시된다 — 재연결 폴링마다 curl을 띄우지 않는다', async () => {
    // ⚠ 폴백은 프로세스를 띄운다. 성공을 캐시하지 않으면 60초 재연결 폴링마다 curl이 뜬다.
    const { resolveIdentity, undici, curl } = loadWithUrl({
        curl: fakeSpawn({ stdout: `${okBody()}\n200`, code: 0 }),
    });
    undici.state.respond = abortingFetch;
    const ctx = fakeContext();
    assert.strictEqual((await resolveIdentity(ctx)).userName, '홍길동');
    assert.strictEqual((await resolveIdentity(ctx)).userName, '홍길동', '두 번째가 캐시로 안 답했다');
    assert.strictEqual(curl.calls.length, 1, `curl이 ${curl.calls.length}번 떴다 — 캐시가 안 먹었다`);
});
