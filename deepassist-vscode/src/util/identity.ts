/**
 * 접속 사용자 신원 해석 — 사번 → 사내 디렉토리 조회 → 이름·부서.
 *
 * 서버 로그의 `connection open` 줄 옆에 "누가 붙어 있나"를 남기기 위한 **관측용** 값이다.
 * 결과는 WS 업그레이드 헤더로 실려 나간다(`connection/ws-client.ts`).
 *
 * ⚠ **이것은 신원(authn)이 아니라 라벨이다.** 클라가 만들어 보내는 값이므로 인가 판단에
 *   쓰면 안 된다 — `docs/design/auth-and-analytics.md` §2.2(e). 진짜 신원은 토큰이 생긴
 *   뒤의 이야기이고, 이 모듈은 그 설계의 **선행 관측 단계**다.
 *
 * ⚠ **접속을 막지 않는다.** 조회가 실패하든 URL이 없든 확장은 그대로 붙는다. 대신 실패
 *   **사유를 status로 그대로 보고**한다 — "안 왔다"와 "조회가 실패했다"가 로그에서 갈려야
 *   원인을 짚을 수 있다(`util/workspace-metadata.ts`의 `null` vs `{}` 구분과 같은 이유).
 */

import * as dgram from 'dgram';
import * as os from 'os';
import * as vscode from 'vscode';
import { fetch as undiciFetch } from 'undici';
import { spawnCapture } from '../executor/shell-detector';
import { decodeProcessOutput } from '../executor/text-encoding';
import { getDirectDispatcher, resolveProxy, type ProxyDecision } from './http-dispatcher';

/** 빌드 시점에 리포 루트 `.env`의 `GTAS_DIRECTORY_URL`이 구워진다(esbuild define). */
declare const __DEFAULT_DIRECTORY_URL__: string;

/**
 * 신원 해석 결과. 세 값 모두 비어 있을 수 있고, 그때 `status`가 이유를 말한다.
 *
 * `status` 값:
 *   - `ok`             — 사번·이름·부서 전부 확보
 *   - `no-url`         — 디렉토리 URL 미설정(기능 off). 사번만 보고한다
 *   - `no-account`     — OS 계정명을 못 알아냈다(사번 없음)
 *   - `lookup-failed`  — 조회가 실패(네트워크·타임아웃·HTTP 오류)
 *   - `not-json`       — 200을 받았지만 JSON이 아니다(로그인 페이지 등)
 *   - `fields-missing` — JSON은 맞지만 `data.NAME_KOR`/`DEPT_NAME_KOR`가 없다
 *   - `empno-mismatch` — 응답의 `data.EMP_NO`가 조회한 사번과 다르다
 */
export interface ClientIdentity {
    employeeNo: string;
    userName: string;
    department: string;
    status: string;
    /**
     * 실패의 **구체적 사유**(성공이면 빈 문자열). `status`가 부류라면 이쪽은 그 안의 갈래다:
     * `http-401` · `timeout` · `Failed to parse URL` · `data 키: EMP_NO,NAME_ENG` 등.
     *
     * ⚠ **이 필드가 있는 이유가 이 기능의 목적이다.** 서버 로그로 "누가 붙었나"를 보는 사람이
     *   `lookup-failed`만 받으면 401인지 타임아웃인지 URL 오타인지 알 수 없고, 결국 사용자에게
     *   "출력 채널을 열어 읽어 달라"고 부탁해야 한다 — 그러면 서버 로그에 남기는 의미가 없다.
     *   클라에만 남기고 끝내지 말 것.
     */
    detail: string;
    /**
     * 이 PC의 **내부(사설) IP**. 서버가 소켓에서 보는 주소(peer)와 다를 수 있어 따로 보고한다 —
     * NAT·프록시·VPN을 지나면 peer는 게이트웨이 주소가 되어 "어느 자리에서 붙었나"를 잃는다.
     *
     * ⚠ 값은 **캐시하지 않는다**(사번·이름·부서와 다른 점). Wi-Fi↔유선 전환·VPN 접속으로
     *   접속마다 바뀌는 살아 있는 사실이라, 12시간 전 주소를 로그에 찍으면 오히려 틀린 단서가
     *   된다. I/O도 사실상 없으므로 매번 다시 구한다 — `resolveIdentity`가 캐시 위에 덮어쓴다.
     */
    localIp: string;
}

/**
 * 조립된 URL을 사유에 붙인다 — 서버 로그에서 "URL 자체가 틀렸다"가 즉시 갈린다.
 *
 * ⚠ **서버 상한(`_IDENTITY_DETAIL_MAX_LEN`, 120)과 같은 값으로 둔다.** 여기서 더 조이면
 *   서버가 받아들일 수 있는 정보를 클라가 **미리 버린다.** 60자이던 시절에는 사내 URL이
 *   딱 그 경계에 걸려(`http-401 @https://gtas.company.co.kr/api/v1/directory/emp/12`)
 *   URL을 붙인 목적 — "URL 자체가 틀렸는지"를 가리는 것 — 이 그대로 무너졌다(2026-09-04).
 */
const MAX_DETAIL_LEN = 120;

/**
 * 상한을 넘으면 **잘렸다는 것이 보이게** 자른다.
 *
 * ⚠ 말없는 `slice()`를 쓰지 말 것. `…/emp/12`로 끝나는 사유를 보고 그게 원래 URL인지 잘린
 *   것인지 로그만으로 갈리지 않으면, 보는 사람은 "URL이 저렇게 생겼구나"로 읽고 엉뚱한 곳을
 *   판다. 정보를 조용히 잃는 것이 이 기능에서 반복된 실패 방식이다.
 */
function capped(text: string, max: number): string {
    return text.length <= max ? text : `${text.slice(0, max - 1)}…`;
}

/**
 * 실패 사유에 **경로 표식**을 붙인다(`timeout via-proxy`).
 *
 * ⚠ URL보다 **앞**에 둔다 — detail은 120자에서 잘리고 잘리는 쪽은 언제나 뒤(URL)다.
 *   뒤에 붙이면 정작 원인을 가르는 이 한 단어가 먼저 사라진다.
 * ⚠ 서버 로그에 남기는 것이 목적이다. 클라 출력 채널에만 있으면 사용자에게 채널을 열어
 *   읽어 달라고 부탁해야 하고, 그러면 신원 로그 기능의 목적 자체가 없어진다.
 */
function routed(reason: string, via?: { proxy: string }): string {
    // ⚠ 판정 전에 실패했으면 `route?` — `direct`로 찍으면 없는 사실을 만들어 낸다.
    if (!via) return `${reason} route?`;
    // 신원 조회는 **언제나 직접 접속**이다(위 고정). 그래도 "프록시가 잡혀 있었다"는 사실은
    // 갈라 적는다 — 프록시 환경이라는 것 자체가 다음 진단의 배경이 된다.
    return `${reason} ${via.proxy ? 'direct(proxy-off)' : 'direct'}`;
}


function detailOf(reason: string, url?: string): string {
    const where = url ? ` @${url}` : '';
    return capped(`${reason}${where}`, MAX_DETAIL_LEN);
}

const WHOAMI_TIMEOUT_MS = 3000;
/**
 * 조회 예산. ⚠ **실제 HTTP 요청에만 쓴다** — dispatcher(사내 CA 번들) 조립은 이 밖이다.
 * 조립을 안에 두면 그 시간이 예산을 먹어 요청이 나가기도 전에 `timeout`이 된다.
 */
const LOOKUP_TIMEOUT_MS = 3000;
/** CA 조립이 이보다 오래 걸리면 로그로 남긴다 — 접속 지연의 원인이 보이게. */
const CA_SLOW_WARN_MS = 2000;
/**
 * 응답 본문에서 **보관·파싱할** 상한.
 *
 * ⚠ 정직하게 적어 둔다: 이것은 다운로드 상한이 아니다. `arrayBuffer()`가 본문을 끝까지 받은
 *   뒤 앞부분만 잘라 쓰므로, 디렉토리가 거대한 페이지를 돌려주면 그 메모리는 한 번 쓰인다.
 *   대상이 사번 하나를 돌려주는 사내 JSON 엔드포인트라 이 정도로 둔다 — 스트리밍 상한이
 *   필요해지면 `tool-executor`의 `_readCappedBytes`를 함께 끌어올릴 것.
 */
const LOOKUP_MAX_BYTES = 256 * 1024;
/**
 * 성공 결과의 캐시 수명. 사번→이름/부서는 잘 안 바뀌고, 재연결 폴링(60초 간격 무한)마다
 * 사내 디렉토리를 두드려서는 안 된다.
 */
const CACHE_TTL_MS = 12 * 60 * 60 * 1000;
/**
 * **실패 결과의 캐시 수명 — 성공보다 훨씬 짧다.**
 *
 * ⚠ 둘을 같은 값으로 되돌리지 말 것. 실패를 12시간 캐시하면 URL 설정을 고치는 동안 갇힌다:
 *   오타 있는 URL로 한 번 실패 → 오타를 고치고 리로드 → **조회가 아예 나가지 않고** 캐시된
 *   실패가 답한다 → 로그만 보면 URL이 틀린 것인지 캐시인지 구분되지 않는다.
 *   캐시의 목적은 폴링 억제이고 그건 이 길이로도 충분히 달성된다.
 */
const CACHE_FAIL_TTL_MS = 10 * 60 * 1000;
const CACHE_KEY = 'deepassist.identity.v1';

/**
 * ⚠ `url`을 함께 저장한다 — 유효성 판정에 URL이 빠지면 **URL을 바꿔도 옛 URL로 얻은 결과가
 *   계속 유효**로 남는다(캐시 키가 사번뿐이던 시절의 결함). 구버전 항목은 `url`이 없어
 *   자동으로 무효가 되므로 키를 올릴 필요가 없다.
 */
interface CacheEntry { at: number; url: string; identity: ClientIdentity; }

/**
 * 저장된 항목이 **지금 코드가 기대하는 모양**인가. 아니면 캐시가 없는 것으로 친다.
 *
 * ⚠ **이것이 없어서 실제로 데였다(2026-09-04).** `detail`을 추가했을 때 캐시 키를 그대로 뒀고,
 *   `detail`이 없던 구버전(1.0.15)이 남긴 항목이 새 코드에서 그대로 되살아났다. 결과는
 *   `{...cached.identity}`에 `detail`이 `undefined`인 신원 — 헤더가 통째로 빠져 서버 로그에는
 *   `[lookup-failed]`만 남았다. 사유를 서버 로그로 보겠다는 이 기능의 목적이 그대로 사라진다.
 *   게다가 `resolveIdentity`는 activate에서 **한 번만** 돌기 때문에, 한 번 오염되면 그 창이
 *   살아 있는 내내 detail 없는 헤더로 접속한다(캐시 수명 10분보다 훨씬 길다).
 *
 * ⚠ **키를 올리는 것(v1→v2)으로 때우지 않는다.** 그건 이번 필드 하나만 고치고 다음 필드
 *   추가에서 똑같이 재발한다 — 위 `url` 주석의 "키를 올릴 필요가 없다"는 판단이 정확히 그렇게
 *   다음 변경에 상속됐다. 모양을 확인하면 **그 부류가 닫힌다**: 새 필드를 넣는 순간 옛 항목은
 *   자동으로 무효가 되고, 다음 사람이 캐시 키를 기억할 필요가 없어진다.
 *
 * `localIp`는 요구하지 않는다 — 저장할 때 일부러 비우고 읽는 쪽이 매번 덮어쓴다.
 */
function usableCacheEntry(raw: unknown, logger?: Logger): CacheEntry | null {
    const e = raw as CacheEntry | undefined;
    if (!e || typeof e !== 'object') return null;
    if (typeof e.at !== 'number' || typeof e.url !== 'string') return null;
    const id = e.identity as ClientIdentity | undefined;
    if (!id || typeof id !== 'object') return null;
    // 헤더로 나가는 필드 전부 — 하나라도 빠지면 그 필드가 조용히 미보고된다.
    const missing = (['employeeNo', 'userName', 'department', 'status', 'detail'] as const)
        .filter((k) => typeof id[k] !== 'string');
    if (missing.length) {
        // 조용히 버리지 않는다 — "왜 갑자기 다시 조회하지?"의 답이 로그에 있어야 한다.
        logger?.log(`신원: 저장된 캐시가 지금 형식과 달라 무시합니다(누락: ${missing.join(',')})`
            + ' — 구버전 확장이 남긴 항목입니다. 다시 조회합니다');
        return null;
    }
    return e;
}

/** 이 결과를 얼마나 믿을 것인가 — 성공만 길게 잡는다. */
function cacheTtl(status: string): number {
    return status === 'ok' ? CACHE_TTL_MS : CACHE_FAIL_TTL_MS;
}

type Logger = { log(message: string): void };

/**
 * 디렉토리 조회 URL의 실효값과 출처.
 *
 * ⚠ 확장은 서버와 **다른 머신**에서 돌아 `.env`를 런타임에 읽을 수 없다 — 그래서 빌드 시점
 *   주입이다(`GTAS_SERVER_URL`과 같은 구조). URL을 바꾸면 **재빌드·재배포**가 필요하다.
 */
export function resolveDirectoryUrl(): { url: string; source: string } {
    try {
        const cfg = (vscode.workspace.getConfiguration('gtas').get<string>('directoryUrl') || '').trim();
        if (cfg) return { url: cfg, source: '설정 gtas.directoryUrl' };
    } catch { /* 설정 접근 실패 시 빌드 주입값으로 */ }
    const baked = (typeof __DEFAULT_DIRECTORY_URL__ === 'string' ? __DEFAULT_DIRECTORY_URL__ : '').trim();
    if (baked) return { url: baked, source: '빌드 주입값(.env GTAS_DIRECTORY_URL)' };
    return { url: '', source: '(없음)' };
}

/**
 * OS 로그인 계정에서 사번을 뽑는다.
 *
 * 1순위는 `os.userInfo()`다 — **프로세스를 띄우지 않는** 시스템 콜이고, Windows에서
 * `whoami`가 주는 `DOMAIN\사번` 중 우리가 버릴 도메인 부분이 애초에 없다. `process.env.USERNAME`은
 * 덮어써질 수 있어 쓰지 않는다.
 *
 * 폴백만 `whoami`다. ⚠ 그때도 **`spawnCapture`(비동기)와 `decodeProcessOutput`을 쓴다** —
 * 동기 spawn은 확장 호스트를 멈춰 WS를 끊고(2026-08-27), 한국어 Windows의 출력은 CP949라
 * `toString()`으로 읽으면 깨진다.
 */
export async function resolveEmployeeNo(logger?: Logger): Promise<string> {
    try {
        const name = (os.userInfo().username || '').trim();
        const tail = lastSegment(name);
        if (tail) return tail;
    } catch { /* 계정 정보를 못 읽는 환경 — whoami로 */ }

    // ⚠ 여기까지 왔다는 사실 자체가 정보다 — 사번이 예상과 다를 때 어느 경로가 답했는지가
    //   로그에 없으면 원인을 os.userInfo()와 whoami 중 어디로도 좁힐 수 없다.
    logger?.log('신원: os.userInfo()가 계정명을 주지 않아 whoami로 폴백합니다');
    const res = await spawnCapture('whoami', [], WHOAMI_TIMEOUT_MS);
    if (!res) return '';
    // ⚠ 종료 코드로 stdout을 버리지 않는다(spawnCapture 계약) — 판정은 출력으로 한다.
    return lastSegment(decodeProcessOutput([res.stdout]).text.trim());
}

/** `DOMAIN\12345` · `DOMAIN/12345` · `12345` 모두에서 마지막 성분을 취한다. */
function lastSegment(raw: string): string {
    const s = (raw || '').trim();
    if (!s) return '';
    const parts = s.split(/[\\/]/);
    return (parts[parts.length - 1] || '').trim();
}

/** curl 자신의 상한(초). fetch 예산(3초)보다 넉넉하다 — 폴백은 마지막 수단이라 서두를 이유가 없다. */
const CURL_MAX_TIME_S = 5;
/**
 * curl 프로세스 자체의 상한. **`--max-time`보다 길어야 한다** — 짧으면 curl이 자기 사유를
 * 남기기 전에 우리가 죽여, 진단이 `exit-28`(타임아웃)에서 `실행불가`로 뭉개진다.
 */
const CURL_SPAWN_TIMEOUT_MS = 8000;

/**
 * **폴백 — OS의 `curl`로 한 번 더 조회한다.**
 *
 * 왜 있나: `fetch`(undici)와 curl은 **다른 스택**이다. curl은 OS 인증서 저장소(Windows는
 * Schannel)와 OS 네트워크 설정을 그대로 쓰므로, 우리 클라이언트가 못 넘는 사내망 특성을
 * 넘는 경우가 있다. 실제로 "cmd에서 curl은 즉시 되는데 확장만 `timeout`"이 여러 번 신고됐다.
 *
 * ⚠ **이것은 우회다.** 폴백이 성공한다는 것은 정상 경로에 아직 원인이 남아 있다는 뜻이고,
 *   그래서 성공해도 `detail: 'via-curl'`로 **서버 로그에 남긴다**. 조용히 성공시키면
 *   배포가 외부 바이너리에 의존하게 된 사실이 아무 데도 보이지 않는다.
 * ⚠ 실패 사유도 원본 사유와 **함께** 싣는다(`timeout curl:exit-28`) — 어느 스택이 어디서
 *   막혔는지가 갈려야 다음 진단이 추론이 아니다.
 * ⚠ 프록시는 여기서도 쓰지 않는다(`--noproxy *`) — 사내 조회는 직접 접속이라는 고정을
 *   폴백이 몰래 뒤집으면, 두 경로가 서로 다른 정책으로 도는 셈이 된다.
 * ⚠ `-k`(인증서 검증 생략)를 넣지 말 것 — 폴백은 **닿는 방법**을 바꾸는 것이지 검증을
 *   포기하는 것이 아니다. 사내 CA는 curl이 OS 저장소에서 알아서 찾는다.
 */
async function fetchViaCurl(
    url: string, logger?: Logger,
): Promise<{ ok: boolean; body: string; reason: string }> {
    logger?.log(`신원: 조회가 실패해 OS curl로 한 번 더 시도합니다 — ${url}`);
    const args = [
        '-sS',                                      // 진행률은 끄고 오류는 stderr로
        '-L',                                       // 리다이렉트 추종 — fetch와 같은 조건
        '--noproxy', '*',                           // 사내 조회는 직접 접속(위 고정과 같게)
        '--max-time', String(CURL_MAX_TIME_S),
        '-H', 'Accept: application/json, */*;q=0.8',
        '-w', '\n%{http_code}',                     // 본문 뒤에 상태코드를 한 줄 덧붙인다
        url,
    ];
    // ⚠ **셸을 거치지 않는다** — `spawnCapture`는 인자 배열을 그대로 spawn한다. 셸 문자열로
    //   합성하면 URL의 `&`·`|`가 명령을 쪼개는 주입 경로가 된다. 동기 spawn 금지 규칙도
    //   그대로 적용된다(확장 호스트는 단일 스레드 — 막으면 WS PONG이 멈춘다).
    const res = await spawnCapture('curl', args, CURL_SPAWN_TIMEOUT_MS);
    if (!res) {
        // ⚠ `null`은 "curl이 없다"와 "상한 안에 못 끝냈다"를 **구분하지 못한다**(spawnCapture의
        //   계약). 둘 중 하나로 단정하지 말고 구분 못 한다는 사실을 그대로 적는다.
        // ⚠ 사유 표식은 **짧게** 둔다 — detail은 120자에서 잘리고 길어질수록 URL이 먼저
        //   희생된다. 사람이 읽을 설명은 바로 위 로그 줄이 진다.
        logger?.log('⚠️ 신원: curl 폴백 실행 실패 — curl이 없거나(미설치) 상한을 넘겼습니다'
            + '(spawn 결과로는 둘을 구분할 수 없습니다)');
        return { ok: false, body: '', reason: 'no-exec?' };
    }
    // ⚠ 청크를 모아 **한 번** 디코딩한다(한글이 청크 경계에 걸리면 깨진다). UTF-8을 먼저
    //   시도하므로 서버가 주는 UTF-8 JSON은 그대로, 한국어 Windows의 CP949 오류문도 산다.
    const out = decodeProcessOutput([res.stdout]).text;
    const nl = out.lastIndexOf('\n');
    const httpCode = (nl >= 0 ? out.slice(nl + 1) : out).trim();
    const body = (nl >= 0 ? out.slice(0, nl) : '').slice(0, LOOKUP_MAX_BYTES);
    if (res.code !== 0) {
        // curl 종료 코드는 그 자체로 진단이다(6 DNS · 7 연결 · 28 타임아웃 · 60 CA).
        const err = decodeProcessOutput([res.stderr]).text.replace(/\s+/g, ' ').trim();
        logger?.log(`⚠️ 신원: curl 폴백 실패(exit ${res.code}) — ${err.slice(0, 200)}`);
        return { ok: false, body: '', reason: `exit-${res.code}` };
    }
    if (!/^2\d\d$/.test(httpCode)) {
        logger?.log(`⚠️ 신원: curl 폴백 HTTP ${httpCode || '(코드 없음)'}`);
        return { ok: false, body: '', reason: `http-${httpCode || '?'}` };
    }
    logger?.log(`신원: curl 폴백이 응답을 받았습니다(HTTP ${httpCode}) — 정상 경로는 여전히 막혀 있습니다`);
    return { ok: true, body, reason: '' };
}

/**
 * `(URL)/(사번)`을 조회해 이름·부서를 얻는다. 응답 형태:
 *   `{ "data": { …, "EMP_NO": …, "NAME_KOR": …, "DEPT_NAME_KOR": …, … } }`
 *
 * ⚠ **Content-Type으로 게이트하지 않는다.** 사내 포털은 미인증 시 로그인 페이지 HTML을 200으로
 *   돌려주는 일이 흔하다 — 그 경우 `JSON.parse`가 던지고 상태는 `not-json`이 되며, 본문 앞부분을
 *   로그에 남겨 "로그인 페이지인가 / 차단 페이지인가 / 빈 응답인가"가 한 줄로 갈린다.
 */
export async function lookupDirectory(
    baseUrl: string, employeeNo: string, logger?: Logger,
): Promise<{ userName: string; department: string; status: string; detail: string }> {
    const empty = { userName: '', department: '' };
    const url = `${baseUrl.replace(/\/+$/, '')}/${encodeURIComponent(employeeNo)}`;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    let body = '';
    /**
     * 이 조회가 실제로 나간 경로 — 실패 사유에 함께 실어 서버 로그에서 갈리게 한다.
     * ⚠ **`undefined`(아직 안 정함)를 `direct`로 뭉개지 않는다.** 판정 전에 던지면 "직접
     *   나갔다"가 아니라 "경로를 모른다"가 사실이고, 둘을 같은 글자로 찍으면 이 계측을
     *   넣은 이유(경로를 가린다)가 그대로 사라진다.
     */
    let via: ProxyDecision | undefined;
    /** fetch가 **전송 단계에서** 실패한 사유. `null`이면 응답을 받았다는 뜻. */
    let failure: string | null = null;
    /** 본문을 curl 폴백으로 얻었는가 — 성공해도 이 사실은 남긴다(아래 detail). */
    let usedCurl = false;
    try {
        // ⚠ **신원 조회는 프록시를 타지 않는다(고정).**
        //   사내 디렉토리는 인트라넷 호스트다. 프록시는 밖으로 나갈 때 쓰는 것이라 여기엔
        //   볼일이 없는데, 웹 도구(폐쇄망 → 인터넷)용 `getProxyDispatcher`를 그대로 재사용한
        //   탓에 판정이 딸려 들어왔다. 그 결과 잘못 잡힌 프록시가 사내 요청을 삼켜 **거부가
        //   아니라 조용히 매달리다 `timeout`** 이 됐다 — timeout 사고 원인 셋 중 **둘**이
        //   이 경로에서만 생길 수 있는 것이었다(2026-09-04). 경로를 없애 원인을 없앤다.
        //   ⚠ 되돌리지 말 것. 디렉토리가 프록시 뒤에 있는 배포가 생기면 그때는 조용히
        //     매달리는 대신 `ECONNREFUSED`로 **크게** 실패하므로, 그걸 보고 노브를 넣는다.
        //
        // ⚠ **설정된 프록시가 있으면 그 사실은 남긴다.** "프록시가 있는데 우리가 안 탔다"가
        //   다음 진단의 출발점이다 — 안 남기면 이 고정 자체가 보이지 않는 전제가 된다.
        via = resolveProxy(url);
        if (via.proxy) {
            logger?.log(`신원: 프록시 ${via.proxy}가 설정돼 있으나 사내 조회라 직접 접속합니다`
                + ` (출처: ${via.source})`);
        }
        // ⚠ **CA 조립은 요청 예산 밖이다 — 타이머는 그 뒤에 건다.**
        //   dispatcher 조립은 세션 첫 호출에서 OS 인증서 저장소를 훑는다(Windows는
        //   PowerShell 전량 열거, 자체 상한만 8초 — 바깥 예산 3초보다 크다). 타이머를 먼저
        //   걸면 소켓 하나 열리기 전에 abort가 걸리고 사유가 `timeout`으로 기록돼, **curl은
        //   되는데 확장만 실패**하는 모양이 된다(2026-09-04 실사고).
        //   ⚠ 상한을 올리는 것은 완화다 — 조립 시간은 애초에 요청 시간이 아니다.
        //   ⚠ 이 조회는 `activate()`에서 도는 **세션 최초 호출자**라 언제나 가장 차갑다
        //     (웹 도구는 한참 뒤에 돌아 데워진 캐시를 쓴다).
        //   ⚠ **`http:`면 CA를 조립하지 않는다**(dispatcher는 그래도 만든다 — 안 주면 남의
        //     확장이 깔아 둔 전역 dispatcher를 타게 된다. `getDirectDispatcher` 주석 참조).
        //     TLS가 없으니 CA가 쓰일 데가 없는데 예전에는 무조건 조립해 `activate()`에서
        //     쓰지도 않을 인증서 전량 열거를 물고 있었다. 스킴을 못 읽으면 **싣는 쪽**이다.
        const caStarted = Date.now();
        const dispatcher = await getDirectDispatcher(url);
        const caMs = Date.now() - caStarted;
        if (caMs >= CA_SLOW_WARN_MS) {
            // 느린 CA 저장소는 접속 지연의 원인이 된다 — 보이지 않으면 또 네트워크를 의심한다.
            logger?.log(`신원: 사내 CA 번들 조립에 ${caMs}ms 걸렸습니다(세션 1회) — 조회 예산과는 별개`);
        }
        timer = setTimeout(() => controller.abort(), LOOKUP_TIMEOUT_MS);
        const init: Parameters<typeof undiciFetch>[1] = {
            method: 'GET',
            redirect: 'follow',
            signal: controller.signal,
            headers: { 'Accept': 'application/json, */*;q=0.8' },
        };
        if (dispatcher) (init as any).dispatcher = dispatcher;
        const res = await undiciFetch(url, init);
        const buf = Buffer.from(await res.arrayBuffer()).subarray(0, LOOKUP_MAX_BYTES);
        body = buf.toString('utf8');
        if (!res.ok) {
            logger?.log(`⚠️ 신원 조회 HTTP ${res.status} — ${url}`);
            return { ...empty, status: 'lookup-failed', detail: detailOf(routed(`http-${res.status}`, via), url) };
        }
    } catch (e: any) {
        // ⚠ 사유를 **분류하지 않고 원문을 남긴다.** `Failed to parse URL`(스킴 누락)·
        //   `unable to verify the first certificate`(사내 CA)·`ENOTFOUND`(DNS)가 전부 여기로
        //   오는데, 이들을 하나로 뭉치면 서버 로그에서 갈리지 않는다.
        failure = e?.name === 'AbortError' ? 'timeout' : String(e?.message || e);
        logger?.log(`⚠️ 신원 조회 실패(${failure}) — ${url} [경로: ${via ? (via.proxy || '직접') : '판정 전'}]`);
    } finally {
        // ⚠ 폴백(curl)을 부르기 **전에** 끈다. 안 끄면 이미 끝난 요청의 타이머가 폴백이 도는
        //   동안 뒤늦게 `abort()`를 때린다 — 지금은 무해하지만 남겨 둘 이유가 없다.
        if (timer) clearTimeout(timer);
    }

    if (failure !== null) {
        // ⚠ **전송 실패에만 폴백한다.** HTTP 상태나 JSON이 아닌 본문은 *서버가 준 답*이라
        //   curl로 다시 물어도 같은 답이 온다 — 3초를 더 쓰고 같은 결과를 얻을 뿐이다.
        //   여기로 오는 것은 DNS·TLS·연결·타임아웃처럼 **우리 스택이 못 넘은** 경우뿐이고,
        //   curl은 OS 인증서 저장소(Windows는 Schannel)와 OS 네트워크 설정을 그대로 쓰는
        //   **다른 스택**이라 넘는 경우가 있다.
        const fb = await fetchViaCurl(url, logger);
        if (!fb.ok) {
            return { ...empty, status: 'lookup-failed',
                detail: detailOf(routed(`${failure} curl:${fb.reason}`, via), url) };
        }
        body = fb.body;
        usedCurl = true;
    }

    let parsed: any;
    try {
        parsed = JSON.parse(body);
    } catch {
        // 본문 앞부분을 남긴다 — 로그인 리다이렉트·차단 페이지가 가장 흔한 실패 형태다.
        const head = body.slice(0, 200).replace(/\s+/g, ' ').trim();
        logger?.log(`⚠️ 신원 조회 응답이 JSON이 아님 — 앞 200자: ${head}`);
        // 서버 로그에는 본문 앞부분을 짧게라도 보낸다 — 로그인 페이지인지 빈 응답인지 갈린다.
        return { ...empty, status: 'not-json', detail: detailOf(head || '(빈 응답)') };
    }

    const d = parsed?.data;
    const userName = String(d?.NAME_KOR ?? '').trim();
    const department = String(d?.DEPT_NAME_KOR ?? '').trim();
    if (!userName && !department) {
        // 스키마가 바뀌었을 때 진단이 한 줄로 끝나야 한다 — 실제 키 목록을 남긴다.
        const keys = d && typeof d === 'object' ? Object.keys(d).join(',') : `(data 없음: ${typeof parsed})`;
        logger?.log(`⚠️ 신원 조회 응답에 NAME_KOR/DEPT_NAME_KOR 없음 — data 키: ${keys}`);
        return { ...empty, status: 'fields-missing', detail: detailOf(keys) };
    }

    // 되돌아온 EMP_NO를 조회에 쓴 사번과 대조한다 — 공짜로 얻는 sanity check이고, 리다이렉트나
    // 잘못된 항목 때문에 **남의 신원을 로그에 찍는** 사고를 막는다.
    const echo = String(d?.EMP_NO ?? '').trim();
    if (echo && echo !== employeeNo) {
        logger?.log(`⚠️ 신원 조회 사번 불일치 — 요청 ${employeeNo} / 응답 ${echo}`);
        return { userName, department, status: 'empno-mismatch', detail: detailOf(`응답 EMP_NO=${echo}`) };
    }
    // ⚠ **폴백으로 성공했다는 사실은 남긴다.** 정상 경로로는 못 닿고 외부 바이너리로만
    //   닿는다는 것은 배포의 상태이지 사소한 잡음이 아니다 — 안 남기면 그 의존이 아무 데도
    //   보이지 않는다. 반대로 정상 성공에는 아무것도 붙이지 않는다(줄이 시끄러워진다).
    return { userName, department, status: 'ok', detail: usedCurl ? 'via-curl' : '' };
}

// ── 내부(사설) IP ───────────────────────────────────────────────────────────

/**
 * 라우팅 조회 상한. UDP `connect()`는 **패킷을 보내지 않고** 커널 라우팅 테이블만 참조하므로
 * 호스트가 IP 리터럴이면 즉시 끝난다. 상한이 필요한 경우는 호스트가 이름이라 DNS를 타는 때뿐.
 */
const LOCAL_IP_PROBE_TIMEOUT_MS = 1000;

/**
 * 가상 어댑터 이름 패턴. **폴백 경로에서만** 쓰는 후순위 힌트다 — WSL·Docker·VirtualBox가
 * 깔린 개발 PC는 사설 대역 주소를 여러 개 갖고 있어, 이름을 안 보면 `172.17.0.1`(도커 브리지)
 * 같은 값이 "이 사람의 자리"로 로그에 남는다. ⚠ 배제가 아니라 정렬이다 — 이 패턴만 남는
 * 환경도 있고, 그때는 그 값이라도 있는 편이 낫다.
 */
const VIRTUAL_ADAPTER_RE = /vEthernet|Virtual|VMware|VMnet|Docker|WSL|Hyper-?V|Loopback|utun|^tun\d|^tap\d|^br-|^veth|^docker/i;

/** RFC1918 사설 대역인가. 로그의 이름표가 `내부IP`라서, 이 판정이 정렬 1순위다. */
export function isPrivateIPv4(ip: string): boolean {
    const p = (ip || '').split('.');
    if (p.length !== 4) return false;
    if (!p.every((x) => /^\d{1,3}$/.test(x))) return false;
    const n = p.map(Number);
    if (n.some((x) => x > 255)) return false;
    if (n[0] === 10) return true;
    if (n[0] === 172 && n[1] >= 16 && n[1] <= 31) return true;
    if (n[0] === 192 && n[1] === 168) return true;
    return false;
}

/** `ws://10.1.2.3:8000/ws` → `10.1.2.3`. 파싱 실패는 빈 문자열(폴백으로 넘어간다). */
export function hostOfUrl(raw: string): string {
    const s = (raw || '').trim();
    if (!s) return '';
    try {
        return new URL(s).hostname.replace(/^\[|\]$/g, '');
    } catch { /* 스킴 없는 값 등 — 정규식으로 한 번 더 */ }
    const m = s.match(/^(?:[a-z][a-z0-9+.-]*:\/\/)?(\[[^\]]+\]|[^/:?#]+)/i);
    return m ? (m[1] || '').replace(/^\[|\]$/g, '') : '';
}

/**
 * **서버로 나갈 때 커널이 고르는 출발지 주소**를 그대로 얻는다.
 *
 * UDP 소켓을 서버 호스트로 `connect()`하면 커널이 라우팅 테이블을 조회해 출발지 주소를
 * 확정하지만 **패킷은 한 바이트도 나가지 않는다**(연결 없는 프로토콜이다). 즉 네트워크에
 * 아무 흔적 없이 "이 서버에 붙을 때 내 주소는 무엇인가"의 정답을 얻는다.
 *
 * ⚠ **이 경로가 1순위인 이유는 추측이 없기 때문이다.** 인터페이스 목록에서 고르는 방식은
 *   Wi-Fi·유선·VPN·도커 브리지가 함께 있는 PC에서 어느 것이 실제 경로인지 알 수 없고,
 *   어댑터 이름 패턴 같은 휴리스틱으로 메우게 된다(그건 폴백 `pickInterfaceIp`의 일이다).
 *
 * ⚠ **미확인 항목(정직하게 남긴다):** `connect()`는 소켓을 임의 포트에 암시적으로 bind한다.
 *   사내 Windows에서 방화벽/EDR이 그 bind에 반응할 가능성은 실기로 확인하지 못했다 — 만약
 *   막히면 `error`로 떨어져 폴백이 답하므로 **기능이 죽지는 않는다**. 배포 후 클라 출력
 *   채널에 "인터페이스 목록에서 선택"이 광범위하게 찍히면 이 전제부터 의심할 것.
 */
export async function probeLocalIp(serverUrl: string, logger?: Logger): Promise<string> {
    const host = hostOfUrl(serverUrl);
    if (!host) return '';
    return await new Promise<string>((resolve) => {
        let sock: dgram.Socket | undefined;
        let settled = false;
        const finish = (value: string) => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            try { sock?.close(); } catch { /* 이미 닫힘 */ }
            resolve(value);
        };
        const timer = setTimeout(() => finish(''), LOCAL_IP_PROBE_TIMEOUT_MS);
        try {
            sock = dgram.createSocket(host.includes(':') ? 'udp6' : 'udp4');
            // ⚠ 에러를 삼키지 않고 폴백으로 넘긴다 — DNS 실패·경로 없음이 전부 여기로 온다.
            sock.on('error', (e: any) => {
                logger?.log(`신원: 라우팅 기반 내부 IP 조회 실패(${e?.message || e}) — 인터페이스 목록으로 폴백합니다`);
                finish('');
            });
            // 포트 53은 임의값이다. 연결하지 않으므로 무엇이 떠 있든 상관없다.
            sock.connect(53, host, () => {
                try { finish(String(sock!.address().address || '')); } catch { finish(''); }
            });
        } catch (e: any) {
            logger?.log(`신원: 라우팅 기반 내부 IP 조회 불가(${e?.message || e}) — 인터페이스 목록으로 폴백합니다`);
            finish('');
        }
    });
}

/**
 * 폴백 — 인터페이스 목록에서 고른다. **라우팅 조회가 실패했을 때만** 쓴다.
 *
 * 순서는 ① 사설 대역 ② 가상 어댑터가 아닌 것. 링크로컬(169.254.x)은 "주소를 못 받았다"는
 * 뜻이라 제외한다. 후보를 함께 돌려주는 것은 **로그에 전부 남기기 위해서다** — 고른 값이
 * 엉뚱할 때 무엇을 두고 골랐는지가 없으면 원인을 짚을 수 없다.
 */
export function pickInterfaceIp(): { ip: string; candidates: string[] } {
    const found: { name: string; ip: string }[] = [];
    let nets: ReturnType<typeof os.networkInterfaces> = {};
    try { nets = os.networkInterfaces(); } catch { return { ip: '', candidates: [] }; }
    for (const [name, addrs] of Object.entries(nets || {})) {
        for (const a of addrs || []) {
            // Node 18+는 family가 숫자 4/6일 수 있다(그 전엔 문자열) — 둘 다 받는다.
            const fam = typeof (a as any).family === 'string' ? (a as any).family : ((a as any).family === 4 ? 'IPv4' : 'IPv6');
            if (fam !== 'IPv4' || a.internal) continue;
            if (a.address.startsWith('169.254.')) continue;   // APIPA — 주소 획득 실패 상태다
            found.push({ name, ip: a.address });
        }
    }
    const rank = (c: { name: string; ip: string }) =>
        (isPrivateIPv4(c.ip) ? 0 : 2) + (VIRTUAL_ADAPTER_RE.test(c.name) ? 1 : 0);
    found.sort((a, b) => rank(a) - rank(b));
    return { ip: found[0]?.ip || '', candidates: found.map((c) => `${c.name}=${c.ip}`) };
}

/**
 * 이 PC의 내부 IP. 라우팅 조회를 먼저 하고, 안 되면 인터페이스 목록에서 고른다.
 *
 * ⚠ **어느 경로가 답했는지 로그에 남긴다.** `os.userInfo()` vs `whoami`와 같은 이유 —
 *   나중에 "IP가 이상하다"는 신고가 왔을 때 정답(라우팅)인지 추측(휴리스틱)인지가 갈려야 한다.
 */
export async function resolveLocalIp(serverUrl: string, logger?: Logger): Promise<string> {
    const routed = await probeLocalIp(serverUrl, logger);
    if (routed) return routed;
    const { ip, candidates } = pickInterfaceIp();
    if (!ip) {
        logger?.log('⚠️ 내부 IP를 확인하지 못했습니다 — IP 미보고로 접속합니다');
        return '';
    }
    logger?.log(`신원: 내부 IP ${ip}(인터페이스 목록에서 선택) — 후보: ${candidates.join(', ') || '(없음)'}`);
    return ip;
}


/**
 * 신원을 해석한다(캐시 우선). 성공하면 12시간, 실패하면 10분간 캐시가 답한다.
 *
 * 캐시 유효성은 **사번 + URL + 상태별 수명** 셋으로 판정한다 — 계정이 바뀌거나 URL이 바뀌거나
 * 실패가 오래되면 다시 조회한다.
 *
 * ⚠ URL 해석을 캐시 조회보다 **먼저** 한다(순서가 의미 있다): URL이 유효성 판정에 들어가므로
 *   그것 없이는 캐시를 볼 수 없고, URL이 아예 없으면 캐시를 읽을 이유도 쓸 이유도 없다.
 */
export async function resolveIdentity(
    context: vscode.ExtensionContext, logger?: Logger, serverUrl: string = '',
): Promise<ClientIdentity> {
    // ⚠ **캐시보다 먼저, 그리고 캐시와 무관하게 구한다.** 내부 IP는 접속 순간의 사실이고
    //   사번·이름·부서와 수명이 다르다 — 캐시에서 꺼내 쓰면 어제 자리의 주소가 오늘 로그에
    //   찍힌다. 모든 return 경로가 이 값을 실어야 하므로 위치도 여기다.
    const localIp = await resolveLocalIp(serverUrl, logger);

    const employeeNo = await resolveEmployeeNo(logger);
    if (!employeeNo) {
        logger?.log('⚠️ OS 계정명을 확인하지 못했습니다 — 신원 미보고로 접속합니다');
        return { employeeNo: '', userName: '', department: '', status: 'no-account', detail: '', localIp };
    }

    const { url, source } = resolveDirectoryUrl();
    if (!url) {
        // 기능 off — 사번만 보고한다. 경고가 아니다(URL을 안 넣은 배포가 정상 상태다).
        // ⚠ 캐시하지 않는다. 설정을 넣는 순간 다음 리로드부터 바로 조회가 나가야 한다.
        logger?.log(`신원: 사번 ${employeeNo} · 내부 IP ${localIp || '미확인'}`
            + ` · 디렉토리 URL 미설정 — 이름/부서는 보고하지 않습니다`);
        return { employeeNo, userName: '', department: '', status: 'no-url', detail: '', localIp };
    }

    const cached = usableCacheEntry(context.globalState.get<CacheEntry>(CACHE_KEY), logger);
    if (cached && cached.url === url && cached.identity.employeeNo === employeeNo) {
        const age = Date.now() - cached.at;
        if (age < cacheTtl(cached.identity.status)) {
            // ⚠ **실패를 캐시로 답할 때는 그 사실을 남긴다.** 안 남기면 "URL을 고쳤는데 왜
            //   그대로냐"에서 원인이 URL인지 캐시인지 로그로 구분할 수 없다.
            if (cached.identity.status !== 'ok') {
                const left = Math.ceil((cacheTtl(cached.identity.status) - age) / 60000);
                logger?.log(`신원: 캐시된 실패를 사용 [${cached.identity.status}]`
                    + ` — ${left}분 뒤 재시도합니다(즉시 다시 시도하려면 창을 리로드하지 말고`
                    + ` URL을 바꾸세요 — URL이 바뀌면 캐시가 무효가 됩니다)`);
            }
            // ⚠ 캐시된 IP를 쓰지 않는다 — 지금 구한 값으로 덮는다(위 주석 참조).
            return { ...cached.identity, localIp };
        }
    }

    const found = await lookupDirectory(url, employeeNo, logger);
    const identity: ClientIdentity = { employeeNo, ...found, localIp };
    // 실패도 캐시한다 — 안 하면 60초 재연결 폴링마다 사내 URL을 두드린다. 다만 수명이 짧다.
    // ⚠ IP는 **빈 값으로** 저장한다. 캐시에 굳으면 다음 접속이 옛 주소를 들고 나갈 위험이
    //   있고(읽는 쪽에서 덮어쓰지만, 저장부터 안 하는 편이 계약이 분명하다), 이 값은 캐시의
    //   목적(사내 디렉토리 폴링 억제)과 아무 관계가 없다.
    await context.globalState.update(
        CACHE_KEY, { at: Date.now(), url, identity: { ...identity, localIp: '' } } satisfies CacheEntry);
    logger?.log(`신원: 사번 ${employeeNo} · ${found.userName || '이름?'} · ${found.department || '부서?'}`
        + ` · 내부 IP ${localIp || '미확인'} [${found.status}] (URL 출처: ${source})`);
    return identity;
}
