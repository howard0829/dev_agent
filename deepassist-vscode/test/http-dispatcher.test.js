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

test('⚠ 접미사만 같은 남의 도메인은 우회하지 않는다 — 과잉 우회는 정책이 새는 것이다', () => {
    // `corp.example` 규칙이 `evilcorp.example`에 걸리면 외부 주소가 프록시를 안 타고 나간다.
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
    // https 기본 포트 443이 규칙과 맞는다.
    assert.strictEqual(bypassesProxy('https://svc.corp.example/a', 'svc.corp.example:443'), true);
    assert.strictEqual(bypassesProxy('https://svc.corp.example/a', 'svc.corp.example:80'), false);
    // 포트 없는 규칙은 포트를 따지지 않는다.
    assert.strictEqual(bypassesProxy('http://svc.corp.example:9090/a', 'svc.corp.example'), true);
});

test('IP는 문자열 그대로 비교한다 — 접두가 같은 다른 IP에 걸리지 않는다', () => {
    assert.strictEqual(bypassesProxy('http://10.0.0.5/a', '10.0.0.5'), true);
    assert.strictEqual(bypassesProxy('http://210.0.0.5/a', '10.0.0.5'), false);
    assert.strictEqual(bypassesProxy('http://10.0.0.50/a', '10.0.0.5'), false);
});

test('⚠ CIDR은 지원하지 않는다 — 되는 것처럼 보이면 더 위험하다', () => {
    // curl도 지원하지 않는다. 대역 우회가 필요하면 호스트를 나열해야 한다는 사실을 고정한다.
    assert.strictEqual(bypassesProxy('http://10.1.2.3/a', '10.0.0.0/8'), false);
});

test('IPv6 리터럴도 대괄호를 벗겨 비교한다', () => {
    assert.strictEqual(bypassesProxy('http://[::1]:8080/a', '[::1]'), true);
    assert.strictEqual(bypassesProxy('http://[::1]:8080/a', '::1'), true);
    assert.strictEqual(bypassesProxy('http://[::1]:8080/a', '[::1]:9090'), false);
});

test('주소를 못 읽으면 우회하지 않는다 — 판단 불가를 우회로 바꾸지 않는다', () => {
    // 우회로 기울면 프록시 정책이 조용히 샌다. 모르면 종전대로 프록시를 탄다.
    for (const bad of ['', 'not a url', 'hr.corp.example/api']) {
        assert.strictEqual(bypassesProxy(bad, 'corp.example'), false, JSON.stringify(bad));
    }
    // 단 `*`는 주소와 무관하게 전부 우회다(주소를 볼 필요가 없다).
    assert.strictEqual(bypassesProxy('not a url', '*'), true);
});


// ── 판정이 dispatcher 선택에 **실제로 반영되는가** ──────────────────────────
//
// 위 테스트는 `bypassesProxy`(판정)만 본다. 판정이 맞아도 `getProxyDispatcher`가 그것을 쓰지
// 않으면 아무 일도 일어나지 않는다 — 실제로 그 한 줄이 빠져 있던 것이 이 결함이었다.
// 그래서 **선택 결과**(ProxyAgent인가 Agent인가)까지 여기서 고정한다.

const PROXY = 'http://proxy.corp.example:3128';

/** undici를 목으로 바꿔 어떤 dispatcher가 만들어졌는지 본다(네트워크·OS 저장소 접근 없음). */
function loadWithFakeUndici() {
    const { mod, vscode } = loadTs('util/http-dispatcher.ts', {
        undici: {
            Agent: class { constructor(o) { this.kind = 'Agent'; this.o = o; } },
            ProxyAgent: class { constructor(o) { this.kind = 'ProxyAgent'; this.o = o; } },
        },
        tls: { rootCertificates: ['-----BEGIN CERTIFICATE-----\nR\n-----END CERTIFICATE-----'] },
        child_process: { execFile: (_c, _a, _o, cb) => cb(new Error('mocked')) },
        fs: { readFileSync: () => { throw new Error('mocked'); } },
    });
    vscode.__reset();
    return { mod, vscode };
}

test('프록시가 있고 NO_PROXY에 안 걸리면 ProxyAgent를 쓴다', async () => {
    const { mod, vscode } = loadWithFakeUndici();
    vscode.__state.config['http.proxy'] = PROXY;
    const d = await mod.getProxyDispatcher('https://hr.corp.example/api/1');
    assert.strictEqual(d.kind, 'ProxyAgent');
    assert.strictEqual(d.o.uri, PROXY);
});

test('NO_PROXY에 걸리면 프록시를 건너뛴다 — 그래도 CA는 계속 싣는다', async () => {
    // ⚠ 우회는 "프록시를 안 탄다"이지 "TLS를 대충 한다"가 아니다. 투명 인터셉션은 프록시
    //   설정과 무관하므로, 직접 연결에도 사내 CA가 실려 있어야 검증이 통과한다.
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

test('주소를 넘기지 않으면 종전대로 프록시를 탄다 — 하위 호환', async () => {
    // ⚠ 이것이 "안전한 기본값"은 아니다. 호출부가 URL을 빠뜨리면 우회가 조용히 꺼진다는
    //   사실을 고정해 둔다 — 새 호출부를 추가할 때 이 테스트가 그 계약을 상기시킨다.
    const { mod, vscode } = loadWithFakeUndici();
    vscode.__state.config['http.proxy'] = PROXY;
    vscode.__state.config['http.noProxy'] = ['*'];
    const d = await mod.getProxyDispatcher();
    assert.strictEqual(d.kind, 'ProxyAgent');
});

test('프록시가 없으면 NO_PROXY와 무관하게 직접 연결 + CA', async () => {
    const { mod } = loadWithFakeUndici();
    const d = await mod.getProxyDispatcher('https://hr.corp.example/api/1');
    assert.strictEqual(d.kind, 'Agent');
    assert.ok((d.o.connect.ca || []).length > 0);
});


// ── 조용한 미탐 (검증에서 발견) ─────────────────────────────────────────────
//
// 둘 다 "규칙을 적었는데 안 걸린다"는 형태다. 걸리지 않으면 사내 호스트가 프록시로 나가
// **매달리다 timeout**으로 끝나고, 사용자는 설정을 넣었는데 왜 안 되는지 알 수 없다.
// (미탐 방향이라 정책 누수 위험은 없다 — 반대 방향인 과잉 우회가 더 위험하다.)

test('끝의 점은 표기 차이다 — FQDN 형태도 같은 호스트로 본다', () => {
    // `https://hr.corp.example./a`는 같은 호스트의 FQDN 표기다. 브라우저·curl도 같게 본다.
    assert.strictEqual(bypassesProxy('https://hr.corp.example./a', 'corp.example'), true);
    assert.strictEqual(bypassesProxy('https://hr.corp.example/a', 'corp.example.'), true);
    assert.strictEqual(bypassesProxy('https://hr.corp.example./a', '.corp.example.'), true);
    // 그래도 남의 도메인에는 여전히 안 걸린다(과잉 우회 방지는 그대로).
    assert.strictEqual(bypassesProxy('https://evilcorp.example./a', 'corp.example'), false);
});

test('`http.noProxy`를 문자열로 적어도 받는다 — 조용히 무시하지 않는다', async () => {
    // 스키마는 배열이지만 `"http.noProxy": "corp.example"`은 흔한 오타다. 배열만 받으면
    // 그 설정이 아무 말 없이 사라져 원인 없는 timeout이 된다.
    const { mod, vscode } = loadWithFakeUndici();
    vscode.__state.config['http.proxy'] = PROXY;
    vscode.__state.config['http.noProxy'] = 'corp.example';
    const d = await mod.getProxyDispatcher('https://hr.corp.example/api/1');
    assert.strictEqual(d.kind, 'Agent', '문자열 설정이 무시돼 프록시로 나간다');
});

test('설정이 이상한 값이어도 죽지 않고 환경변수로 넘어간다', async () => {
    const { mod, vscode } = loadWithFakeUndici();
    vscode.__state.config['http.proxy'] = PROXY;
    vscode.__state.config['http.noProxy'] = 42;          // 배열도 문자열도 아님
    const prev = process.env.NO_PROXY;
    process.env.NO_PROXY = 'corp.example';
    try {
        const d = await mod.getProxyDispatcher('https://hr.corp.example/api/1');
        assert.strictEqual(d.kind, 'Agent');
    } finally {
        if (prev === undefined) delete process.env.NO_PROXY; else process.env.NO_PROXY = prev;
    }
});
