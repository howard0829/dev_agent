/**
 * 사내망 HTTPS를 통과하는 undici dispatcher — **클라이언트의 모든 egress가 공유하는 SSOT**.
 *
 * 원래 `executor/tool-executor.ts`의 private 메서드였다. 웹 도구(WebSearch/WebFetch) 말고도
 * 사용자 신원 조회(`util/identity.ts`)가 같은 사내망을 지나야 해서 모듈로 끌어올렸다.
 * **복제하지 말 것** — CA 조립이 두 벌이 되면 한쪽만 고쳤을 때 다른 쪽이 조용히 죽고,
 * 증상이 예외가 아니라 "조회 실패"라는 한 줄로만 나타나 원인을 짚을 수 없다.
 *
 * undici(fetch)가 사내망에서 그냥 실패하는 이유가 넷이다:
 *   1. OS 시스템 인증서 저장소를 보지 않는다(내장 Mozilla 번들만 신뢰)
 *   2. `NODE_EXTRA_CA_CERTS`를 무시한다
 *   3. `HTTP_PROXY`·`NO_PROXY`를 자동으로 타지 않는다(VSCode `http.proxy`도 마찬가지)
 *   4. `connect.ca`는 기본 저장소를 **대체**한다
 * 이 파일이 그 넷을 한꺼번에 해소한다.
 */

import * as vscode from 'vscode';
import { readFileSync } from 'fs';
import * as cp from 'child_process';
import * as tls from 'tls';
import { ProxyAgent, Agent, type Dispatcher } from 'undici';

// 세션 캐시 — 시스템 CA 추출은 프로세스 spawn이라 매 요청 재실행 금지(한 번만).
// ⚠ 모듈 레벨인 것이 의도다. 예전 인스턴스 필드였을 때는 이 코드를 쓰는 주체가 하나뿐이었지만,
//   이제 도구 실행기와 신원 조회가 함께 쓴다 — 인스턴스별로 두면 Windows에서 PowerShell
//   인증서 전량 열거가 **접속 경로에서 두 번** 돈다(아래 _loadSystemCAs의 2026-08-27 사고).
let _caBundle: string[] | null = null;
/** 진행 중인 CA 조립(동시 진입 시 공유) — 무거운 시스템 저장소 조회를 1회로 묶는다. */
let _caBundlePending: Promise<string[]> | null = null;

/**
 * 신뢰할 CA 풀 구성(세션 1회 캐시). undici(fetch)는 OS 시스템 인증서 저장소를 보지 않고 내장
 * Mozilla 번들만 신뢰한다 → 사내 SSL 인터셉션 프록시가 재서명한 인증서의 사내 CA를 모른다.
 * [기본 공인 루트 + OS 시스템 저장소 + NODE_EXTRA_CA_CERTS + 확장 설정]을 병합해 Agent에 주입한다.
 * ⚠ connect.ca는 기본 저장소를 '대체'하므로 tls.rootCertificates를 반드시 포함한다(누락 시 프록시
 * 미경유 사이트의 공인 CA 신뢰가 깨짐). NODE_EXTRA_CA_CERTS는 undici가 무시하므로 직접 읽어 합친다.
 */
async function buildCaBundle(): Promise<string[]> {
    if (_caBundle) return _caBundle;
    // 비동기가 되면서 **동시 진입**이 가능해졌다 — 웹 도구 두 건이 겹치면 PowerShell을
    // 두 번 띄운다. 진행 중인 조립을 공유해 실제 실행은 세션당 1회로 유지한다.
    if (_caBundlePending) return _caBundlePending;
    _caBundlePending = collectCaBundle().finally(() => { _caBundlePending = null; });
    return _caBundlePending;
}

async function collectCaBundle(): Promise<string[]> {
    const pems: string[] = [];
    try { pems.push(...tls.rootCertificates); } catch { /* 공인 루트 — 대체 방지용 */ }
    try { pems.push(...await loadSystemCAs()); } catch { /* 시스템 저장소 실패 무시 */ }
    const extra = (process.env.NODE_EXTRA_CA_CERTS || '').trim();
    if (extra) { try { pems.push(readFileSync(extra, 'utf8')); } catch { /* 경로 오류 무시 */ } }
    // 확장 설정 — 자동 인식이 막히는 정책 환경의 확실한 명시 지정.
    const cfg = vscode.workspace.getConfiguration('deepassist.tls');
    const caPem = (cfg.get<string>('caPem') || '').trim();
    if (caPem) pems.push(caPem);
    const caFile = (cfg.get<string>('caFile') || '').trim();
    if (caFile) { try { pems.push(readFileSync(caFile, 'utf8')); } catch { /* 경로 오류 무시 */ } }
    _caBundle = [...new Set(pems.map((s) => s.trim()).filter(Boolean))];
    return _caBundle;
}

/**
 * OS 시스템 신뢰 저장소 → PEM 배열(best-effort, 실패 시 빈 배열). 멀티 OS: Windows(PowerShell)·
 * macOS(security)·Linux(배포판 통합 번들 — 사내 CA는 update-ca-certificates로 병합됨).
 * curl/bash 합성 없이 execFile 직접 호출(멀티 OS 불변식 안전).
 *
 * ⚠ **동기 spawn 금지**(`shell-detector.ts`와 같은 이유). 확장 호스트는 단일 스레드라
 *   `execFileSync`가 도는 동안 이벤트 루프가 통째로 멈춘다 — 그 사이 WS의 프로토콜 PONG이
 *   나가지 못해 **서버(uvicorn)가 연결을 끊고**, 25초 도구 heartbeat와 앱 ping도 함께
 *   멈춘다. 사내망에서는 이 경로가 실제로 무겁다(Windows는 PowerShell로 인증서 저장소를
 *   전량 열거 — 콜드 스타트만 수 초). 로컬에서 드러나지 않던 끊김의 원인이었다(2026-08-27).
 */
async function loadSystemCAs(): Promise<string[]> {
    const run = (cmd: string, args: string[]) => new Promise<string>((resolve, reject) => {
        cp.execFile(cmd, args, { encoding: 'utf8', timeout: 8000, maxBuffer: 32 * 1024 * 1024, windowsHide: true },
            (err, stdout) => (err ? reject(err) : resolve(stdout)));
    });
    if (process.platform === 'win32') {
        // LocalMachine/CurrentUser의 Root·CA 저장소를 PEM(줄바꿈 포함 base64)으로 내보냄.
        const ps = "$o=@();foreach($s in 'Root','CA'){foreach($sc in 'LocalMachine','CurrentUser'){"
            + "try{Get-ChildItem \"Cert:\\$sc\\$s\"|%{$b=[Convert]::ToBase64String($_.RawData,'InsertLineBreaks');"
            + "$o+=\"-----BEGIN CERTIFICATE-----`n$b`n-----END CERTIFICATE-----\"}}catch{}}};$o -join \"`n\"";
        return splitPems(await run('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', ps]));
    }
    if (process.platform === 'darwin') {
        const sys = await run('/usr/bin/security', ['find-certificate', '-a', '-p', '/System/Library/Keychains/SystemRootCertificates.keychain']);
        let admin = '';
        try { admin = await run('/usr/bin/security', ['find-certificate', '-a', '-p', '/Library/Keychains/System.keychain']); } catch { /* 관리자 키체인 없음 */ }
        return splitPems(sys + '\n' + admin);
    }
    for (const p of ['/etc/ssl/certs/ca-certificates.crt', '/etc/pki/tls/certs/ca-bundle.crt', '/etc/ssl/ca-bundle.pem']) {
        try { return splitPems(readFileSync(p, 'utf8')); } catch { /* 다음 후보 */ }
    }
    return [];
}

function splitPems(s: string): string[] {
    return (s || '').match(/-----BEGIN CERTIFICATE-----[\s\S]*?-----END CERTIFICATE-----/g) || [];
}

/**
 * `NO_PROXY` 규칙에 따라 이 주소가 **프록시를 우회해야 하는가**.
 *
 * ⚠ **이 판정이 없으면 사내 전용 호스트를 외부 프록시로 보낸다.** 그런 요청은 대개 거부(RST)가
 *   아니라 **조용히 매달리다** 타임아웃으로 끝나, 로그에는 `timeout`만 남고 원인이 네트워크
 *   쪽을 가리킨다 — curl은 `NO_PROXY`를 존중하므로 "curl은 되는데 확장만 실패"가 된다.
 *
 * 사실상의 표준(curl·Go·Python)을 따른다:
 *   - 쉼표/공백으로 구분, 대소문자 무시
 *   - `*` 하나면 **전부 우회**
 *   - `example.com`은 `example.com`과 그 하위 도메인(`a.example.com`)에 걸린다.
 *     앞의 점(`.example.com`)은 같은 뜻으로 취급한다
 *   - `example.com:8080`처럼 포트를 붙이면 **그 포트일 때만** 걸린다(기본 포트는 스킴에서 유추)
 *   - IP는 문자열로 그대로 비교한다. ⚠ **CIDR(`10.0.0.0/8`)은 지원하지 않는다** — curl도 안 한다.
 *     대역으로 우회해야 하면 호스트를 나열하거나 `http.proxy`를 비울 것.
 *
 * `export`인 이유: 이 판정이 곧 계약이고 vscode에 의존하지 않는 순수 함수라, 확장 호스트 없이
 * 테스트로 고정한다(`test/http-dispatcher.test.js`). 판정을 dispatcher 조립 안에 묻어 두면
 * "왜 프록시를 탔는가"를 실행해 보지 않고는 알 수 없다.
 */
export function bypassesProxy(targetUrl: string, noProxy: string): boolean {
    const rules = (noProxy || '').split(/[,\s]+/).map((s) => s.trim().toLowerCase()).filter(Boolean);
    if (!rules.length) return false;
    if (rules.includes('*')) return true;

    let host = '';
    let port = '';
    try {
        const u = new URL(targetUrl);
        // IPv6는 `[::1]` 형태로 오므로 대괄호를 벗긴다.
        // ⚠ 끝의 점도 벗긴다 — `hr.corp.example.`은 FQDN 표기일 뿐 **같은 호스트**다.
        //   안 벗기면 규칙에 안 걸려 사내 호스트가 프록시로 나가고, 증상은 또 `timeout`이다.
        host = u.hostname.toLowerCase().replace(/^\[|\]$/g, '').replace(/\.+$/, '');
        port = u.port || (u.protocol === 'https:' ? '443' : u.protocol === 'http:' ? '80' : '');
    } catch {
        // 주소를 못 읽으면 **우회하지 않는다** — 판단 불가를 우회로 바꾸면 프록시 정책이 조용히 샌다.
        return false;
    }
    if (!host) return false;

    for (const rule of rules) {
        // 규칙 파싱은 셋으로 갈린다 — 포트가 붙은 규칙만 포트를 따진다.
        //   `[::1]` / `[::1]:8080` — 대괄호 IPv6
        //   `::1`                  — 대괄호 없는 IPv6(콜론이 둘 이상이면 포트가 아니라 주소다)
        //   `host` / `host:8080`   — 그 밖
        let ruleHost = '';
        let rulePort = '';
        if (rule.startsWith('[')) {
            const m = /^\[([^\]]+)\](?::(\d+))?$/.exec(rule);
            if (!m) continue;
            [ruleHost, rulePort] = [m[1], m[2] || ''];
        } else if ((rule.match(/:/g) || []).length >= 2) {
            ruleHost = rule;
        } else {
            const m = /^([^:]+)(?::(\d+))?$/.exec(rule);
            if (!m) continue;
            [ruleHost, rulePort] = [m[1], m[2] || ''];
        }
        if (rulePort && rulePort !== port) continue;
        // 앞뒤의 점은 표기 차이일 뿐이다(`.corp.example` · `corp.example.` 모두 같은 뜻).
        ruleHost = ruleHost.replace(/^\.+/, '').replace(/\.+$/, '');
        if (!ruleHost) continue;
        if (host === ruleHost || host.endsWith(`.${ruleHost}`)) return true;
    }
    return false;
}

/**
 * `NO_PROXY` 실효값 — VSCode `http.noProxy`(배열) 우선, 없으면 환경변수. `http.proxy`와 같은 규칙.
 *
 * ⚠ **문자열로 적힌 설정도 받는다.** 스키마는 배열이지만 `"http.noProxy": "corp.example"`은
 *   흔한 오타이고, 배열만 받으면 그 설정이 **조용히 무시돼** 사내 호스트가 프록시로 나간다 —
 *   증상은 원인 없는 `timeout`이라 사용자는 설정을 넣었는데 왜 안 되는지 알 수 없다.
 *   받아 주는 쪽이 미탐을 줄이고, 과잉 우회는 사용자가 적은 것 이상으로 넓어지지 않는다.
 */
function resolveNoProxy(): string {
    try {
        const raw = vscode.workspace.getConfiguration('http').get<string[] | string>('noProxy');
        if (typeof raw === 'string' && raw.trim()) return raw;
        if (Array.isArray(raw) && raw.length) return raw.join(',');
    } catch { /* 설정 접근 실패 시 환경변수로 폴백 */ }
    return (process.env.NO_PROXY || process.env.no_proxy || '').trim();
}

/** 프록시 결정 — 무엇을 어디서 집었고 우회했는가. `source`는 로그·서버 detail용이다. */
export interface ProxyDecision {
    /** 실제로 쓸 프록시. 빈 문자열이면 직접 접속. */
    proxy: string;
    /** 어디서 왔는가(`설정 http.proxy` · `env HTTPS_PROXY` · `없음`). */
    source: string;
    /** 프록시를 찾았지만 `NO_PROXY`로 우회했는가. */
    bypassed: boolean;
}

function schemeOf(targetUrl?: string): string {
    try { return targetUrl ? new URL(targetUrl).protocol : ''; } catch { return ''; }
}

/**
 * 이 요청이 **프록시를 타는가, 직접 나가는가**를 정하는 한 곳.
 *
 * ⚠ **대상 스킴에 맞는 환경변수부터 본다(curl과 같은 순서).** 예전에는 스킴과 무관하게
 *   `HTTPS_PROXY`를 최우선으로 집었다 — 그래서 `http://` 사내 주소가 **HTTPS용 외부 프록시로**
 *   나갔다. curl은 `http://`에 `http_proxy`만 쓰므로 같은 주소가 직접 나가 즉시 성공한다:
 *   사내 PC에 `HTTPS_PROXY`만 설정된 흔한 구성에서 이것이 **"curl은 되는데 확장만 timeout"**
 *   의 정체였다(사내 전용 호스트로 가는 프록시 요청은 거부가 아니라 조용히 매달린다).
 *   ⚠ `NO_PROXY`가 이 결함을 가려 주지 않는다 — 그 호스트가 목록에 없으면 우회 판정은 할 일이
 *   없다. 스킴을 맞추는 것이 근본이고 `NO_PROXY`는 그 위의 정책이다.
 *
 * ⚠ 대문자 `HTTP_PROXY`도 계속 받는다. curl은 CGI 오염 때문에 무시하지만 확장 호스트는 CGI가
 *   아니고, 여기서 떨어뜨리면 그 변수로 외부 egress를 내보내던 웹 도구가 조용히 직접 접속으로
 *   바뀐다(정책 누수).
 *
 * ⚠ **`ALL_PROXY`는 일부러 보지 않는다.** curl은 보지만, 여기서 새로 읽기 시작하면 **예전에
 *   직접 나가던 트래픽이 프록시를 타게 된다** — 사내 호스트가 `NO_PROXY`에 없으면 그게 곧
 *   방금 닫은 그 증상(조용히 매달리다 `timeout`)이다. 실측으로 확인했다: `ALL_PROXY`만 설정한
 *   환경에서 기존 테스트의 판정이 뒤집힌다. 이 수정에 필요하지도 않아 범위 밖으로 둔다.
 *   필요해지면 그때 `NO_PROXY` 안내와 함께 넣을 것.
 *
 * ⚠ **의도한 동작 변경(우회 아님, 명시해 둔다)**: 스킴별로 **교차 폴백이 사라진다.**
 *   `HTTPS_PROXY`만 설정된 환경에서 `http://` **외부** 주소는 이제 프록시를 타지 않는다
 *   (`WebFetch`가 폐쇄망에서 그 주소를 못 가져올 수 있다 — curl도 같으므로 해법도 같다:
 *   `http_proxy`를 함께 설정한다). 반대 방향도 같다. 이 폴백이 곧 결함의 정체였으므로
 *   남겨 둘 수 없다 — 대신 사라졌다는 사실을 여기에 적어 둔다.
 *
 * `export`인 이유: **결정을 보이게 하기 위해서다.** 호출부(`util/identity.ts`)가 같은 함수로
 * 경로를 로그·서버 detail에 남긴다. 프록시를 탔는지 아닌지가 안 남으면 `timeout` 한 줄에서
 * 원인을 영영 못 가른다 — 이 증상이 세 번 재발한 이유가 그것이었다.
 */
export function resolveProxy(targetUrl?: string): ProxyDecision {
    let proxy = '';
    let source = '';
    try {
        const cfg = (vscode.workspace.getConfiguration('http').get<string>('proxy') || '').trim();
        if (cfg) { proxy = cfg; source = '설정 http.proxy'; }
    } catch { /* 설정 접근 실패 시 환경변수로 폴백 */ }
    if (!proxy) {
        const scheme = schemeOf(targetUrl);
        // 스킴을 모를 때(호출부가 주소를 안 넘긴 경우)만 종전 순서를 쓴다.
        const names = scheme === 'http:'
            ? ['http_proxy', 'HTTP_PROXY']
            : scheme === 'https:'
                ? ['HTTPS_PROXY', 'https_proxy']
                : ['HTTPS_PROXY', 'https_proxy', 'HTTP_PROXY', 'http_proxy'];
        for (const name of names) {
            const v = (process.env[name] || '').trim();
            if (v) { proxy = v; source = `env ${name}`; break; }
        }
    }
    if (!proxy) return { proxy: '', source: '없음(직접 접속)', bypassed: false };
    // ⚠ 프록시를 **찾은 뒤에** 우회 여부를 본다 — 사내 전용 호스트를 외부 프록시로 보내면
    //   거부가 아니라 조용히 매달려 `timeout`으로 끝나고, 원인은 네트워크 쪽을 가리킨다.
    if (targetUrl && bypassesProxy(targetUrl, resolveNoProxy())) {
        return { proxy: '', source: `${source} → NO_PROXY 우회`, bypassed: true };
    }
    return { proxy, source, bypassed: false };
}

/**
 * undici dispatcher — 신뢰 CA 풀(buildCaBundle)을 connect.ca로 주입한다. 프록시가 없어도 CA를
 * 실어야 하므로 항상 Agent를 반환(직접 접속). VSCode `http.proxy`/`http.noProxy`/
 * `http.proxyStrictSSL`·프록시 환경변수·확장 `deepassist.tls.rejectUnauthorized`를 존중.
 * 사내 SSL 인터셉션 TLS 검증 실패를 근본 해결하는 지점(undici가 시스템 CA를 안 봐서 나던
 * unable to verify the first certificate).
 *
 * @param targetUrl 요청 대상. `NO_PROXY` 판정에 쓴다. ⚠ **주지 않으면 우회 판정을 못 한다** —
 *   호출부는 요청 주소를 넘길 것(생략 시 종전대로 프록시를 그대로 탄다).
 *
 * ⚠ **남은 한계(우회임을 명시): dispatcher는 요청당 한 번 고른다.** 호출부가 `redirect: 'follow'`
 *   이므로, 리다이렉트가 **다른 호스트**로 가면 그 홉도 처음 결정을 그대로 쓴다 — curl은 홉마다
 *   `NO_PROXY`를 다시 본다. 사내→외부 리다이렉트면 외부 요청이 프록시를 우회하고(정책 누수),
 *   외부→사내면 사내 요청이 프록시로 나가 매달린다. undici가 홉별 dispatcher 교체를 주지 않아
 *   지금은 닫지 못한다. 닫으려면 리다이렉트를 직접 따라가며(`redirect: 'manual'`) 홉마다
 *   dispatcher를 다시 고르는 수밖에 없다 — 그 비용이 정당해지면 그때 한다.
 */
async function buildConnectOptions(): Promise<any> {
    const ca = await buildCaBundle();
    const cfgBool = (section: string, key: string, dflt: boolean) => {
        try { return vscode.workspace.getConfiguration(section).get<boolean>(key, dflt); }
        catch { return dflt; }
    };
    // 기본 검증 유지. 확장 설정 또는 VSCode http.proxyStrictSSL 중 하나라도 false면 검증 생략.
    const strict = cfgBool('deepassist.tls', 'rejectUnauthorized', true)
        && cfgBool('http', 'proxyStrictSSL', true);
    const connect: any = { ca };
    if (!strict) connect.rejectUnauthorized = false;
    return connect;
}

/**
 * **프록시를 타지 않는** dispatcher — 사내 인트라넷 호스트로 가는 호출용.
 *
 * 프록시는 *밖으로 나갈 때* 쓰는 것이고 사내 주소에는 볼일이 없다 — 그런데도 프록시 판정을
 * 태우면 잘못 잡힌 프록시가 사내 요청을 삼켜 **거부가 아니라 조용히 매달리다 `timeout`** 이
 * 된다. 신원 조회 timeout 사고 원인 셋 중 둘이 정확히 그 경로에서 나왔다(2026-09-04).
 *
 * ⚠ `https:`면 CA를 싣는다 — 프록시를 안 타는 것과 TLS를 대충 하는 것은 다르다.
 *   사내 https 호스트는 사내 CA로 서명돼 있고 undici는 OS 저장소를 보지 않는다.
 * ⚠ `http:`면 CA를 **조립하지 않는다.** TLS가 없어 쓸 데가 없는데, 실기기에서 이 조립은
 *   OS 인증서 저장소 전량 열거다(Windows PowerShell, 자체 상한 8초).
 *
 * ⚠ **그래도 `undefined`를 돌려주지 않는다 — 반드시 Agent를 준다.** dispatcher를 안 주면
 *   undici는 **전역 dispatcher**를 쓰는데, 그 자리는
 *   `globalThis[Symbol.for('undici.globalDispatcher.1')]`이다. VSCode 확장 호스트는 **모든
 *   확장이 한 프로세스를 공유**하므로 남의 확장이 `setGlobalDispatcher`로 사내 프록시를
 *   깔아 두면 우리 사내 조회가 **그 프록시를 탄다** — 방금 없앤 경로가 뒷문으로 돌아오고,
 *   증상은 또 원인 없는 `timeout`이다. 명시적으로 주는 것이 곧 이 고정의 실효다.
 */
export async function getDirectDispatcher(targetUrl?: string): Promise<Dispatcher | undefined> {
    const plainHttp = schemeOf(targetUrl) === 'http:';
    try {
        return new Agent(plainHttp ? {} : { connect: await buildConnectOptions() });
    } catch { return undefined; }
}

export async function getProxyDispatcher(targetUrl?: string): Promise<Dispatcher | undefined> {
    const connect = await buildConnectOptions();
    const { proxy } = resolveProxy(targetUrl);
    try {
        // 프록시가 있으면 ProxyAgent(단일 옵션 객체) — requestTls는 터널 통과 후 origin TLS,
        // proxyTls는 프록시 자신과의 TLS. 둘 다 같은 CA 풀을 실어 인터셉션 인증서를 검증한다.
        // 프록시가 없으면(투명 인터셉션 포함) Agent에 connect.ca로 직접 주입.
        return proxy
            ? new ProxyAgent({ uri: proxy, requestTls: connect, proxyTls: connect })
            : new Agent({ connect });
    } catch { return undefined; }   // 잘못된 프록시 URL 등이면 undefined(undici 기본 Agent)
}
