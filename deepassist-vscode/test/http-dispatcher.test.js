/*
 * 사내망 egress dispatcher — **NO_PROXY 우회 판정** 고정.
 *
 * 여기서 막는 것 셋:
 *   ① **사내 전용 호스트를 외부 프록시로 보내는 것.** 그런 요청은 거부(RST)가 아니라 조용히
 *      매달리다 타임아웃으로 끝나, 로그에는 `timeout`만 남고 원인이 네트워크 쪽을 가리킨다.
 *      curl은 `NO_PROXY`를 존중하므로 증상이 **"curl은 되는데 확장만 실패"** 로 나타난다.
 *   ② **반대로 과하게 우회하는 것.** 규칙이 넓게 걸리면 외부 주소가 프록시를 안 타고 나가
 *      사내 정책을 우회한다 — 이쪽 실수는 조용하고 더 위험하다.
 *   ③ 주소를 못 읽었을 때 **우회로 기울어지는 것**(판단 불가 → 종전대로 프록시를 탄다).
 *
 * `vscode`만 스텁이다. 판정부가 순수 함수라 확장 호스트 없이 그대로 돈다.
 *
 * 실행: npm test  (node --test)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');

const { mod } = loadTs('util/http-dispatcher.ts');
const { bypassesProxy } = mod;

const URL_HTTPS = 'https://hr.corp.example/api/emp/12345';

test('빈 NO_PROXY는 아무것도 우회하지 않는다', () => {
    for (const v of ['', '   ', ',', undefined, null]) {
        assert.strictEqual(bypassesProxy(URL_HTTPS, v), false, JSON.stringify(v));
    }
});

test('`*` 하나면 전부 우회한다', () => {
    assert.strictEqual(bypassesProxy(URL_HTTPS, '*'), true);
    assert.strictEqual(bypassesProxy('http://example.org/', ' * '), true);
});

test('호스트가 정확히 같으면 우회한다', () => {
    assert.strictEqual(bypassesProxy(URL_HTTPS, 'hr.corp.example'), true);
});

test('하위 도메인에도 걸린다 — 앞의 점은 같은 뜻이다', () => {
    for (const rule of ['corp.example', '.corp.example', '  .corp.example  ']) {
        assert.strictEqual(bypassesProxy(URL_HTTPS, rule), true, rule);
    }
});

/** corp.example 규칙이 evilcorp.example에 걸리면 외부 주소가 프록시를 안 타고 나간다. */
test('⚠ 접미사만 같은 남의 도메인은 우회하지 않는다 — 과잉 우회는 정책이 새는 것이다', () => {
    assert.strictEqual(bypassesProxy('https://evilcorp.example/x', 'corp.example'), false);
    assert.strictEqual(bypassesProxy('https://notcorp.example/x', '.corp.example'), false);
});

test('쉼표·공백으로 여러 개를 나열할 수 있고 대소문자를 가리지 않는다', () => {
    const list = 'localhost, .CORP.example ,10.0.0.5';
    assert.strictEqual(bypassesProxy('https://HR.Corp.Example/a', list), true);
    assert.strictEqual(bypassesProxy('http://localhost:9000/a', list), true);
    assert.strictEqual(bypassesProxy('http://10.0.0.5/a', list), true);
    assert.strictEqual(bypassesProxy('https://outside.example/a', list), false);
});

test('포트를 붙인 규칙은 그 포트에만 걸린다 — 기본 포트는 스킴에서 유추한다', () => {
    assert.strictEqual(bypassesProxy('http://svc.corp.example:8080/a', 'svc.corp.example:8080'), true);
    assert.strictEqual(bypassesProxy('http://svc.corp.example:9090/a', 'svc.corp.example:8080'), false);
    assert.strictEqual(bypassesProxy('https://svc.corp.example/a', 'svc.corp.example:443'), true, '기본 포트 443은 스킴에서 유추한다');
    assert.strictEqual(bypassesProxy('https://svc.corp.example/a', 'svc.corp.example:80'), false);
    assert.strictEqual(bypassesProxy('http://svc.corp.example:9090/a', 'svc.corp.example'), true, '포트 없는 규칙은 포트를 따지지 않는다');
});

test('IP는 문자열 그대로 비교한다 — 접두가 같은 다른 IP에 걸리지 않는다', () => {
    assert.strictEqual(bypassesProxy('http://10.0.0.5/a', '10.0.0.5'), true);
    assert.strictEqual(bypassesProxy('http://210.0.0.5/a', '10.0.0.5'), false);
    assert.strictEqual(bypassesProxy('http://10.0.0.50/a', '10.0.0.5'), false);
});

/** curl도 CIDR을 지원하지 않는다 — 대역 우회는 호스트를 나열해야 한다. */
test('⚠ CIDR은 지원하지 않는다 — 되는 것처럼 보이면 더 위험하다', () => {
    assert.strictEqual(bypassesProxy('http://10.1.2.3/a', '10.0.0.0/8'), false);
});

test('IPv6 리터럴도 대괄호를 벗겨 비교한다', () => {
    assert.strictEqual(bypassesProxy('http://[::1]:8080/a', '[::1]'), true);
    assert.strictEqual(bypassesProxy('http://[::1]:8080/a', '::1'), true);
    assert.strictEqual(bypassesProxy('http://[::1]:8080/a', '[::1]:9090'), false);
});

/** 판단 불가를 우회로 바꾸면 프록시 정책이 조용히 샌다 — 모르면 종전대로 프록시를 탄다. */
test('주소를 못 읽으면 우회하지 않는다 — 판단 불가를 우회로 바꾸지 않는다', () => {
    for (const bad of ['', 'not a url', 'hr.corp.example/api']) {
        assert.strictEqual(bypassesProxy(bad, 'corp.example'), false, JSON.stringify(bad));
    }
    assert.strictEqual(bypassesProxy('not a url', '*'), true, "'*'는 주소와 무관하게 전부 우회다");
});


// ── 판정이 dispatcher 선택에 **실제로 반영되는가** ──────────────────────────
//
// 위 테스트는 `bypassesProxy`(판정)만 본다. 판정이 맞아도 `getProxyDispatcher`가 그것을 쓰지
// 않으면 아무 일도 일어나지 않는다 — 실제로 그 한 줄이 빠져 있던 것이 이 결함이었다.
// 그래서 **선택 결과**(ProxyAgent인가 Agent인가)까지 여기서 고정한다.

const PROXY = 'http://proxy.corp.example:3128';

/** undici를 목으로 바꿔 어떤 dispatcher가 만들어졌는지 본다(네트워크·OS 저장소 접근 없음). */
function loadWithFakeUndici(undiciOverrides = {}) {
    const { mod, vscode } = loadTs('util/http-dispatcher.ts', {
        undici: {
            Agent: class { constructor(o) { this.kind = 'Agent'; this.o = o; } },
            ProxyAgent: class { constructor(o) { this.kind = 'ProxyAgent'; this.o = o; } },
            ...undiciOverrides,
        },
        tls: { rootCertificates: ['-----BEGIN CERTIFICATE-----\nR\n-----END CERTIFICATE-----'] },
        child_process: { execFile: (_c, _a, _o, cb) => cb(new Error('mocked')) },
        fs: { readFileSync: () => { throw new Error('mocked'); } },
    });
    vscode.__reset();
    return { mod, vscode };
}

/** 주변 NO_PROXY를 비우고 돈다 — 개발자 PC의 `NO_PROXY=*`가 결과를 바꾼다. */
test('프록시가 있고 NO_PROXY에 안 걸리면 ProxyAgent를 쓴다', async () => {
    await withProxyEnv({}, async () => {
        const { mod, vscode } = loadWithFakeUndici();
        vscode.__state.config['http.proxy'] = PROXY;
        const d = await mod.getProxyDispatcher('https://hr.corp.example/api/1');
        assert.strictEqual(d.kind, 'ProxyAgent');
        assert.strictEqual(d.o.uri, PROXY);
    });
});

/** 우회는 프록시를 안 타는 것이지 TLS를 느슨히 하는 것이 아니다 — 투명 인터셉션 때문에 직접 연결에도 사내 CA가 필요하다. */
test('NO_PROXY에 걸리면 프록시를 건너뛴다 — 그래도 CA는 계속 싣는다', async () => {
    const { mod, vscode } = loadWithFakeUndici();
    vscode.__state.config['http.proxy'] = PROXY;
    vscode.__state.config['http.noProxy'] = ['.corp.example'];
    const d = await mod.getProxyDispatcher('https://hr.corp.example/api/1');
    assert.strictEqual(d.kind, 'Agent', 'NO_PROXY가 무시돼 프록시로 나간다');
    assert.ok((d.o.connect.ca || []).length > 0, '우회하면서 CA를 잃었다');
});

test('같은 설정에서 외부 주소는 여전히 프록시를 탄다 — 정책이 새지 않게', async () => {
    const { mod, vscode } = loadWithFakeUndici();
    vscode.__state.config['http.proxy'] = PROXY;
    vscode.__state.config['http.noProxy'] = ['.corp.example'];
    const d = await mod.getProxyDispatcher('https://outside.example/x');
    assert.strictEqual(d.kind, 'ProxyAgent');
});

test('설정이 비면 환경변수 NO_PROXY를 본다', async () => {
    const { mod, vscode } = loadWithFakeUndici();
    vscode.__state.config['http.proxy'] = PROXY;
    const prev = process.env.NO_PROXY;
    process.env.NO_PROXY = 'corp.example';
    try {
        const d = await mod.getProxyDispatcher('https://hr.corp.example/api/1');
        assert.strictEqual(d.kind, 'Agent');
    } finally {
        if (prev === undefined) delete process.env.NO_PROXY; else process.env.NO_PROXY = prev;
    }
});

/** 안전한 기본값이 아니다 — 호출부가 URL을 빠뜨리면 우회가 조용히 꺼진다는 계약을 고정한다. */
test('주소를 넘기지 않으면 종전대로 프록시를 탄다 — 하위 호환', async () => {
    const { mod, vscode } = loadWithFakeUndici();
    vscode.__state.config['http.proxy'] = PROXY;
    vscode.__state.config['http.noProxy'] = ['*'];
    const d = await mod.getProxyDispatcher();
    assert.strictEqual(d.kind, 'ProxyAgent');
});

/** 프록시 env를 비우고 돈다 — 사내 PC의 HTTPS_PROXY가 결과를 바꾼다(실측). */
test('프록시가 없으면 NO_PROXY와 무관하게 직접 연결 + CA', async () => {
    await withProxyEnv({}, async () => {
        const { mod } = loadWithFakeUndici();
        const d = await mod.getProxyDispatcher('https://hr.corp.example/api/1');
        assert.strictEqual(d.kind, 'Agent');
        assert.ok((d.o.connect.ca || []).length > 0);
    });
});


// ── 조용한 미탐 (검증에서 발견) ─────────────────────────────────────────────
//
// 둘 다 "규칙을 적었는데 안 걸린다"는 형태다. 걸리지 않으면 사내 호스트가 프록시로 나가
// **매달리다 timeout**으로 끝나고, 사용자는 설정을 넣었는데 왜 안 되는지 알 수 없다.
// (미탐 방향이라 정책 누수 위험은 없다 — 반대 방향인 과잉 우회가 더 위험하다.)

/** `hr.corp.example.`은 같은 호스트의 FQDN 표기다 — 브라우저·curl도 같게 본다. */
test('끝의 점은 표기 차이다 — FQDN 형태도 같은 호스트로 본다', () => {
    assert.strictEqual(bypassesProxy('https://hr.corp.example./a', 'corp.example'), true);
    assert.strictEqual(bypassesProxy('https://hr.corp.example/a', 'corp.example.'), true);
    assert.strictEqual(bypassesProxy('https://hr.corp.example./a', '.corp.example.'), true);
    assert.strictEqual(bypassesProxy('https://evilcorp.example./a', 'corp.example'), false, '과잉 우회 방지는 그대로다');
});

/** 스키마는 배열이지만 문자열 설정은 흔한 오타다 — 배열만 받으면 설정이 조용히 사라져 원인 없는 timeout이 된다. */
test('`http.noProxy`를 문자열로 적어도 받는다 — 조용히 무시하지 않는다', async () => {
    const { mod, vscode } = loadWithFakeUndici();
    vscode.__state.config['http.proxy'] = PROXY;
    vscode.__state.config['http.noProxy'] = 'corp.example';
    const d = await mod.getProxyDispatcher('https://hr.corp.example/api/1');
    assert.strictEqual(d.kind, 'Agent', '문자열 설정이 무시돼 프록시로 나간다');
});

test('설정이 이상한 값이어도 죽지 않고 환경변수로 넘어간다', async () => {
    const { mod, vscode } = loadWithFakeUndici();
    vscode.__state.config['http.proxy'] = PROXY;
    vscode.__state.config['http.noProxy'] = 42;
    const prev = process.env.NO_PROXY;
    process.env.NO_PROXY = 'corp.example';
    try {
        const d = await mod.getProxyDispatcher('https://hr.corp.example/api/1');
        assert.strictEqual(d.kind, 'Agent');
    } finally {
        if (prev === undefined) delete process.env.NO_PROXY; else process.env.NO_PROXY = prev;
    }
});

// ── 프록시 **선택이 대상 스킴을 따르는가** ────────────────────────────────
//
// "curl은 되는데 확장만 timeout"의 세 번째 정체. 예전 코드는 스킴과 무관하게 `HTTPS_PROXY`를
// 최우선으로 집었다 — `http://` 사내 주소가 HTTPS용 외부 프록시로 나가 조용히 매달렸고, 같은
// 주소를 curl은 (`http_proxy`가 없으므로) 직접 보내 즉시 성공했다. `NO_PROXY`는 이 결함을
// 가려 주지 않는다 — 그 호스트가 목록에 없으면 우회 판정은 할 일이 없다.
//
// ⚠ 음성 대조: 아래 첫 테스트는 수정 전 코드에서 ProxyAgent가 나와 **실패한다**.

/** 프록시 관련 환경변수를 비운 상태에서 `overrides`만 켜고 fn을 돈다(테스트 간 누수 차단). */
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

test('http:// 대상에 HTTPS_PROXY만 있으면 직접 나간다 — curl과 같은 규칙', async () => {
    const { mod } = loadWithFakeUndici();
    await withProxyEnv({ HTTPS_PROXY: PROXY }, async () => {
        const d = await mod.getProxyDispatcher('http://hr.corp.example/api/emp/12345');
        assert.strictEqual(d.kind, 'Agent',
            'http:// 요청이 HTTPS용 프록시로 나갔다 — 사내 주소면 매달리다 timeout이 된다');
    });
});

test('https:// 대상은 HTTPS_PROXY를 그대로 탄다 — 외부 egress 정책이 새지 않게', async () => {
    const { mod } = loadWithFakeUndici();
    await withProxyEnv({ HTTPS_PROXY: PROXY }, async () => {
        const d = await mod.getProxyDispatcher('https://outside.example/x');
        assert.strictEqual(d.kind, 'ProxyAgent');
        assert.strictEqual(d.o.uri, PROXY);
    });
});

test('http:// 대상은 http_proxy를 탄다 — 스킴이 맞으면 종전대로', async () => {
    const { mod } = loadWithFakeUndici();
    await withProxyEnv({ http_proxy: PROXY }, async () => {
        const d = await mod.getProxyDispatcher('http://outside.example/x');
        assert.strictEqual(d.kind, 'ProxyAgent');
    });
});

test('대문자 HTTP_PROXY도 계속 받는다 — 떨어뜨리면 외부 egress가 조용히 직접 접속이 된다', async () => {
    const { mod } = loadWithFakeUndici();
    await withProxyEnv({ HTTP_PROXY: PROXY }, async () => {
        const d = await mod.getProxyDispatcher('http://outside.example/x');
        assert.strictEqual(d.kind, 'ProxyAgent');
    });
});

/** 이 문자열은 로그와 서버 detail에 실린다 — 값이 아니라 관측 가능성이 계약이다. */
test('resolveProxy는 어디서 집었는지를 보고한다 — timeout의 원인을 가르는 단서', async () => {
    const { mod } = loadWithFakeUndici();
    await withProxyEnv({ HTTPS_PROXY: PROXY }, async () => {
        const direct = mod.resolveProxy('http://hr.corp.example/api/1');
        assert.strictEqual(direct.proxy, '');
        assert.match(direct.source, /없음/);

        const viaProxy = mod.resolveProxy('https://outside.example/x');
        assert.strictEqual(viaProxy.proxy, PROXY);
        assert.match(viaProxy.source, /HTTPS_PROXY/);
    });
    await withProxyEnv({ HTTPS_PROXY: PROXY, NO_PROXY: 'outside.example' }, async () => {
        const bypassed = mod.resolveProxy('https://outside.example/x');
        assert.strictEqual(bypassed.proxy, '');
        assert.strictEqual(bypassed.bypassed, true);
        assert.match(bypassed.source, /NO_PROXY/);
    });
});

/** curl은 ALL_PROXY를 보지만 여기서는 읽지 않는다 — 새로 읽으면 직접 나가던 요청이 프록시를 타 같은 증상(매달리다 timeout)이 돌아온다. 실측 뒤 되돌린 결정을 고정한다. */
test('ALL_PROXY는 보지 않는다 — 새로 읽으면 직접 나가던 트래픽이 프록시를 탄다', async () => {
    const { mod } = loadWithFakeUndici();
    await withProxyEnv({ ALL_PROXY: PROXY }, async () => {
        const d = await mod.getProxyDispatcher('https://outside.example/x');
        assert.strictEqual(d.kind, 'Agent', 'ALL_PROXY를 읽기 시작했다 — 범위 밖 동작 변경');
    });
});

/** 의도한 동작 변경 — 교차 폴백이 결함의 정체였다. 대가로 HTTP_PROXY만 있는 환경은 https egress가 직접 나간다(curl과 같다 — https_proxy를 함께 설정). */
test('스킴별 교차 폴백은 사라졌다 — https 대상은 HTTP_PROXY를 타지 않는다', async () => {
    const { mod } = loadWithFakeUndici();
    await withProxyEnv({ HTTP_PROXY: PROXY }, async () => {
        const d = await mod.getProxyDispatcher('https://outside.example/x');
        assert.strictEqual(d.kind, 'Agent');
    });
});

test('주소를 안 넘기면 스킴을 모르므로 종전 순서를 쓴다 — 하위 호환', async () => {
    const { mod } = loadWithFakeUndici();
    await withProxyEnv({ HTTPS_PROXY: PROXY }, async () => {
        const d = await mod.getProxyDispatcher();
        assert.strictEqual(d.kind, 'ProxyAgent', '주소 없는 호출의 종전 동작이 바뀌었다');
    });
});

/** 신원 조회용 — 프록시 판정을 아예 태우지 않는 것이 계약이다. 잘못 잡힌 프록시가 사내 요청을 삼켜 매달리던 경로를 없앤다. */
test('getDirectDispatcher는 프록시가 있어도 직접 연결 + CA를 준다', async () => {
    const { mod, vscode } = loadWithFakeUndici();
    vscode.__state.config['http.proxy'] = PROXY;
    await withProxyEnv({ HTTPS_PROXY: PROXY }, async () => {
        const d = await mod.getDirectDispatcher();
        assert.strictEqual(d.kind, 'Agent', '사내 조회가 프록시를 탔다');
        assert.ok((d.o.connect.ca || []).length > 0, '직접 연결이라고 CA까지 잃었다');
    });
});

test('getDirectDispatcher는 http:// 대상에 CA를 조립하지 않는다 — 쓸 데가 없다', async () => {
    const { mod } = loadWithFakeUndici();
    const d = await mod.getDirectDispatcher('http://hr.corp.example/api/1');
    assert.strictEqual(d.kind, 'Agent');
    assert.strictEqual(d.o?.connect, undefined, 'TLS가 없는데 CA를 조립했다');
});

/** undici는 dispatcher가 없으면 전역 dispatcher를 쓴다 — 확장 호스트는 한 프로세스라 남의 확장이 깔아 둔 사내 프록시를 탄다. 명시적으로 줄 때만 고정이 실효한다. */
test('getDirectDispatcher는 절대 undefined를 주지 않는다 — 전역 dispatcher로 새지 않게', async () => {
    const { mod } = loadWithFakeUndici();
    for (const u of ['http://hr.corp.example/a', 'https://hr.corp.example/a', undefined]) {
        assert.ok(await mod.getDirectDispatcher(u), `dispatcher가 없다: ${u}`);
    }
});


// ── dispatcher를 못 만들면 **던진다** ────────────────────────────────────────
//
// 예전에는 생성이 던지면 `undefined`를 돌려줬다. 호출부는 dispatcher 없이 요청을 보내고, undici는
// 전역 dispatcher로 나간다 — 프록시를 타야 할 외부 요청이 직접(사내 CA도 없이) 나가고, 증상은
// 원인 없는 `timeout`이나 TLS 실패다. 실제 undici는 스킴 없는 주소(`proxy.corp:8080`)와
// `socks5://`에 던진다(둘 다 흔한 설정이다).
//
// ⚠ 음성 대조: 아래 테스트들은 변경 전 코드에서 `undefined`가 돌아와 **실패한다**.

/** 실제 undici `ProxyAgent`의 거절을 흉내 낸다 — http(s)가 아닌 주소에 던진다. */
class PickyProxyAgent {
    constructor(o) {
        if (!/^https?:\/\//.test(o.uri)) {
            throw new Error('Invalid URL protocol: the URL must start with `http:` or `https:`.');
        }
        this.kind = 'ProxyAgent';
        this.o = o;
    }
}

test('쓸 수 없는 프록시 주소면 던진다 — 조용히 직접 접속으로 바꾸지 않는다', async () => {
    const { mod } = loadWithFakeUndici({ ProxyAgent: PickyProxyAgent });
    await withProxyEnv({ HTTPS_PROXY: 'proxy.corp.example:3128' }, async () => {
        await assert.rejects(
            mod.getProxyDispatcher('https://outside.example/x'),
            (e) => {
                assert.match(e.message, /프록시 주소/);
                assert.match(e.message, /env HTTPS_PROXY/, '어느 설정이 틀렸는지 알려 줘야 고칠 수 있다');
                return true;
            });
    });
});

/** 이 메시지는 도구 결과로 모델과 서버 로그에 간다 — 프록시 주소에 실린 자격증명이 따라가면 안 된다. */
test('프록시 오류 메시지에 주소 원문(자격증명)을 싣지 않는다', async () => {
    const { mod } = loadWithFakeUndici({ ProxyAgent: PickyProxyAgent });
    await withProxyEnv({ HTTPS_PROXY: 'socks5://alice:s3cret@proxy.corp.example:1080' }, async () => {
        await assert.rejects(
            mod.getProxyDispatcher('https://outside.example/x'),
            (e) => {
                assert.doesNotMatch(e.message, /s3cret|alice/);
                return true;
            });
    });
});

test('쓸 수 있는 프록시 주소는 종전대로 ProxyAgent다', async () => {
    const { mod } = loadWithFakeUndici({ ProxyAgent: PickyProxyAgent });
    await withProxyEnv({ HTTPS_PROXY: PROXY }, async () => {
        const d = await mod.getProxyDispatcher('https://outside.example/x');
        assert.strictEqual(d.kind, 'ProxyAgent');
    });
});

test('Agent 생성이 던지면 두 함수 모두 던진다 — undefined로 낮추지 않는다', async () => {
    const Broken = class { constructor() { throw new Error('boom'); } };
    const { mod } = loadWithFakeUndici({ Agent: Broken });
    await withProxyEnv({}, async () => {
        await assert.rejects(mod.getDirectDispatcher('https://hr.corp.example/a'), /boom/);
        await assert.rejects(mod.getDirectDispatcher('http://hr.corp.example/a'), /boom/);
        await assert.rejects(mod.getProxyDispatcher('https://outside.example/x'), /boom/);
    });
});
