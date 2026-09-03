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
    const state = { urls: [], respond: null };
    return {
        state,
        mod: {
            fetch: async (url) => {
                state.urls.push(String(url));
                return state.respond();
            },
            // http-dispatcher가 `new Agent({connect})`를 부른다 — 던지지만 않으면 된다.
            Agent: class { },
            ProxyAgent: class { },
        },
    };
}

/** 응답 헬퍼 — undici Response의 우리가 쓰는 부분만. */
const reply = (body, { ok = true, status = 200 } = {}) => () => ({
    ok, status,
    arrayBuffer: async () => Buffer.from(body, 'utf8'),
});

function load({ username = 'CORP\\12345' } = {}) {
    const undici = makeUndici();
    // ⚠ `tls`·`child_process`·`fs`도 모킹한다. 번들에 함께 들어오는 `http-dispatcher`가 CA 풀을
    //   조립하려고 **OS 인증서 저장소를 실제로 읽기** 때문이다 — Windows에서는 PowerShell로
    //   전량 열거해(테스트당 최대 8초) `npm test`가 OS에 따라 몇 분씩 갈린다. 여기서 검증할
    //   대상은 사번 추출과 응답 파싱이고, CA 조립은 그 대상이 아니다.
    const { mod, vscode } = loadTs('util/identity.ts', {
        undici: undici.mod,
        os: { userInfo: () => ({ username }) },
        tls: { rootCertificates: [] },
        child_process: { execFile: (_c, _a, _o, cb) => cb(new Error('mocked')) },
        fs: { readFileSync: () => { throw new Error('mocked'); } },
    });
    vscode.__reset();
    return { ...mod, undici, vscode };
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
    assert.deepStrictEqual(got, { userName: '홍길동', department: '개발1팀', status: 'ok' });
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
