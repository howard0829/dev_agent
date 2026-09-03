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

import * as os from 'os';
import * as vscode from 'vscode';
import { fetch as undiciFetch } from 'undici';
import { spawnCapture } from '../executor/shell-detector';
import { decodeProcessOutput } from '../executor/text-encoding';
import { getProxyDispatcher } from './http-dispatcher';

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
}

const WHOAMI_TIMEOUT_MS = 3000;
const LOOKUP_TIMEOUT_MS = 3000;
/**
 * 응답 본문에서 **보관·파싱할** 상한.
 *
 * ⚠ 정직하게 적어 둔다: 이것은 다운로드 상한이 아니다. `arrayBuffer()`가 본문을 끝까지 받은
 *   뒤 앞부분만 잘라 쓰므로, 디렉토리가 거대한 페이지를 돌려주면 그 메모리는 한 번 쓰인다.
 *   대상이 사번 하나를 돌려주는 사내 JSON 엔드포인트라 이 정도로 둔다 — 스트리밍 상한이
 *   필요해지면 `tool-executor`의 `_readCappedBytes`를 함께 끌어올릴 것.
 */
const LOOKUP_MAX_BYTES = 256 * 1024;
/** 캐시 수명. 사번→이름/부서는 잘 안 바뀌고, 재연결 폴링(60초 간격 무한)마다 조회하면 안 된다. */
const CACHE_TTL_MS = 12 * 60 * 60 * 1000;
const CACHE_KEY = 'deepassist.identity.v1';

interface CacheEntry { at: number; identity: ClientIdentity; }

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
): Promise<{ userName: string; department: string; status: string }> {
    const empty = { userName: '', department: '' };
    const url = `${baseUrl.replace(/\/+$/, '')}/${encodeURIComponent(employeeNo)}`;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), LOOKUP_TIMEOUT_MS);
    let body = '';
    try {
        const dispatcher = await getProxyDispatcher();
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
            return { ...empty, status: 'lookup-failed' };
        }
    } catch (e: any) {
        logger?.log(`⚠️ 신원 조회 실패(${e?.name === 'AbortError' ? '타임아웃' : e?.message || e}) — ${url}`);
        return { ...empty, status: 'lookup-failed' };
    } finally {
        clearTimeout(timer);
    }

    let parsed: any;
    try {
        parsed = JSON.parse(body);
    } catch {
        // 본문 앞부분을 남긴다 — 로그인 리다이렉트·차단 페이지가 가장 흔한 실패 형태다.
        logger?.log(`⚠️ 신원 조회 응답이 JSON이 아님 — 앞 200자: ${body.slice(0, 200).replace(/\s+/g, ' ')}`);
        return { ...empty, status: 'not-json' };
    }

    const d = parsed?.data;
    const userName = String(d?.NAME_KOR ?? '').trim();
    const department = String(d?.DEPT_NAME_KOR ?? '').trim();
    if (!userName && !department) {
        // 스키마가 바뀌었을 때 진단이 한 줄로 끝나야 한다 — 실제 키 목록을 남긴다.
        const keys = d && typeof d === 'object' ? Object.keys(d).join(',') : `(data 없음: ${typeof parsed})`;
        logger?.log(`⚠️ 신원 조회 응답에 NAME_KOR/DEPT_NAME_KOR 없음 — data 키: ${keys}`);
        return { ...empty, status: 'fields-missing' };
    }

    // 되돌아온 EMP_NO를 조회에 쓴 사번과 대조한다 — 공짜로 얻는 sanity check이고, 리다이렉트나
    // 잘못된 항목 때문에 **남의 신원을 로그에 찍는** 사고를 막는다.
    const echo = String(d?.EMP_NO ?? '').trim();
    if (echo && echo !== employeeNo) {
        logger?.log(`⚠️ 신원 조회 사번 불일치 — 요청 ${employeeNo} / 응답 ${echo}`);
        return { userName, department, status: 'empno-mismatch' };
    }
    return { userName, department, status: 'ok' };
}

/**
 * 신원을 해석한다(캐시 우선). 최초 1회만 조회 왕복이 있고 이후 12시간은 캐시가 답한다.
 *
 * 캐시 키에 사번을 넣는다 — 같은 PC에서 다른 계정으로 로그인하면 다시 조회해야 한다.
 */
export async function resolveIdentity(
    context: vscode.ExtensionContext, logger?: Logger,
): Promise<ClientIdentity> {
    const employeeNo = await resolveEmployeeNo(logger);
    if (!employeeNo) {
        logger?.log('⚠️ OS 계정명을 확인하지 못했습니다 — 신원 미보고로 접속합니다');
        return { employeeNo: '', userName: '', department: '', status: 'no-account' };
    }

    const cached = context.globalState.get<CacheEntry>(CACHE_KEY);
    if (cached && cached.identity?.employeeNo === employeeNo
        && Date.now() - cached.at < CACHE_TTL_MS) {
        return cached.identity;
    }

    const { url, source } = resolveDirectoryUrl();
    if (!url) {
        // 기능 off — 사번만 보고한다. 경고가 아니다(URL을 안 넣은 배포가 정상 상태다).
        logger?.log(`신원: 사번 ${employeeNo} · 디렉토리 URL 미설정 — 이름/부서는 보고하지 않습니다`);
        return { employeeNo, userName: '', department: '', status: 'no-url' };
    }

    const found = await lookupDirectory(url, employeeNo, logger);
    const identity: ClientIdentity = { employeeNo, ...found };
    // 실패도 캐시한다 — 안 하면 60초 재연결 폴링마다 사내 URL을 두드린다. 12시간 뒤 다시 시도한다.
    await context.globalState.update(CACHE_KEY, { at: Date.now(), identity } satisfies CacheEntry);
    logger?.log(`신원: 사번 ${employeeNo} · ${found.userName || '이름?'} · ${found.department || '부서?'}`
        + ` [${found.status}] (URL 출처: ${source})`);
    return identity;
}
