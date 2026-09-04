/**
 * 확장 자동 업데이트 — **vscode에 의존하지 않는** 순수 판정부.
 *
 * 여기에 vscode를 import하지 말 것. 이 파일이 순수하기 때문에 `test/update-version.test.js`가
 * esbuild로 번들해 그대로 돌릴 수 있다(확장 호스트 스텁 없이). 알림·설치 등 vscode가 필요한
 * 부분은 `update-notice.ts`에 둔다.
 *
 * 설계: docs/adr/0008-server-hosted-client-update.html
 */

/** 서버가 `session_init.client_update`로 내려주는 배포본 정보. 서버 `client_dist.py`와 짝. */
export interface ClientUpdateInfo {
    version: string;
    filename: string;
    sha256: string;
    size: number;
    /** vsix를 받아 갈 **경로**. 호스트는 내가 붙어 있는 서버에서 파생한다(임의 호스트 금지). */
    download_path?: string;
    /**
     * 매니페스트를 **다시** 읽어 갈 경로. 내려받기 직전에 기대값을 새로 얻기 위한 것이다
     * (아래 `latestUrlFrom` 참조). 구버전 서버는 안 보내므로 기본값으로 떨어진다.
     */
    manifest_path?: string;
    notes?: string;
    /** 권고값 — 이보다 낮으면 서버가 기대하는 계약과 어긋날 수 있다. 차단은 하지 않는다. */
    min_version?: string;
}

/** `1.2.3` 형태만 받는다. vsix 버전은 언제나 세 자리 숫자다. */
const VERSION_RE = /^\d+\.\d+\.\d+$/;

export function isValidVersion(v: unknown): v is string {
    return typeof v === 'string' && VERSION_RE.test(v.trim());
}

/**
 * semver 비교(숫자 세 자리 한정). a>b면 1, a<b면 -1, 같으면 0.
 * 형식이 아닌 값은 **비교하지 않는다** — 판단할 수 없으면 0을 돌려 "새 버전 아님"으로 둔다.
 * (판단 불가를 "업데이트 있음"으로 처리하면 사용자가 영원히 알림을 본다.)
 */
export function compareVersions(a: string, b: string): number {
    if (!isValidVersion(a) || !isValidVersion(b)) return 0;
    const pa = a.trim().split('.').map(Number);
    const pb = b.trim().split('.').map(Number);
    for (let i = 0; i < 3; i++) {
        if (pa[i] > pb[i]) return 1;
        if (pa[i] < pb[i]) return -1;
    }
    return 0;
}

/** 서버가 알려온 버전이 지금 설치본보다 **높은가**. 같거나 낮으면 false. */
export function isNewerVersion(offered: string, current: string): boolean {
    return compareVersions(offered, current) > 0;
}

/**
 * WS 주소 → HTTP 베이스. `ws://h:8000/ws` → `http://h:8000`, `wss://` → `https://`.
 *
 * ⚠ 다운로드 호스트는 **지금 붙어 있는 서버**에서만 파생한다. 매니페스트가 준 URL을 따라가면
 *   서버 파일 한 줄로 클라를 임의 호스트에 붙일 수 있다(폐쇄망이라도 두지 않을 결합이다).
 */
export function httpBaseFrom(serverUrl: string): string {
    const raw = (serverUrl || '').trim();
    if (!raw) return '';
    const base = raw
        .replace(/^ws:\/\//i, 'http://')
        .replace(/^wss:\/\//i, 'https://')
        .replace(/\/+$/, '')
        .replace(/\/ws$/i, '')
        .replace(/\/+$/, '');
    return /^https?:\/\//i.test(base) ? base : `http://${base}`;
}

/**
 * `base` + 서버가 준 경로. **경로 형태**일 때만 받아들이고, 아니면 `fallback`으로 되돌린다.
 * 절대 URL(스킴·`//host`)을 거부하는 이유는 위 `httpBaseFrom`의 ⚠와 같다.
 */
function joinPath(base: string, raw: string | undefined, fallback: string): string {
    const v = (raw || fallback).trim();
    const path = /^[a-z][a-z0-9+.-]*:/i.test(v) || v.startsWith('//')
        ? fallback
        : v.startsWith('/') ? v : `/${v}`;
    return `${base}${path}`;
}

/** 다운로드 절대 URL. 경로는 서버가 준 값을 쓰되 **경로 형태**일 때만 받아들인다. */
export function downloadUrlFrom(serverUrl: string, info: ClientUpdateInfo): string {
    const base = httpBaseFrom(serverUrl);
    if (!base) return '';
    return joinPath(base, info.download_path, '/api/client/download');
}

/**
 * 매니페스트를 **다시 읽을** 절대 URL.
 *
 * ⚠ 이것이 필요한 이유: `session_init`으로 받은 size·sha256은 **접속 시점**의 값인데,
 *   사용자가 알림을 누르는 것은 몇 시간 뒤일 수 있다. 그 사이 재게시가 있으면 옛 기대값과
 *   새 바이트가 만나 "크기 불일치"로 죽는다(2026-09-04 실사고). 기대값과 바이트를 **같은
 *   세대**에서 얻으려면 내려받기 직전에 한 번 더 읽어야 한다.
 */
export function latestUrlFrom(serverUrl: string, info: ClientUpdateInfo): string {
    const base = httpBaseFrom(serverUrl);
    if (!base) return '';
    return joinPath(base, info.manifest_path, '/api/client/latest');
}

/**
 * 서버 payload를 신뢰하지 않고 형태를 확인한다 — 하나라도 어긋나면 통째로 무시(`null`).
 *
 * `session_init`으로 오든 `/api/client/latest`를 다시 읽어서 오든 **같은 검사**를 거친다.
 * (vscode에 의존하지 않으므로 여기 둔다 — 알림기가 아니라 계약의 일부다.)
 */
export function normalizeUpdateInfo(raw: any): ClientUpdateInfo | null {
    if (!raw || typeof raw !== 'object') return null;
    const version = String(raw.version || '').trim();
    const filename = String(raw.filename || '').trim();
    const sha256 = String(raw.sha256 || '').trim().toLowerCase();
    const size = Number(raw.size) || 0;
    if (!isValidVersion(version) || !filename.endsWith('.vsix')) return null;
    // ⚠ 파일명은 그대로 저장 경로가 된다(`Uri.joinPath`) — 경로 성분이 섞이면 확장
    //   저장소 **밖**에 파일을 쓴다. 서버가 이미 같은 검사를 하지만, 여기서도 막는다:
    //   이 함수의 존재 이유가 "서버 payload를 신뢰하지 않는 것"이다.
    if (/[\\/]/.test(filename) || filename.includes('..') || filename.startsWith('.')) return null;
    // ⚠ 해시·크기가 없으면 **검증할 수 없는 설치**가 된다. 없느니만 못하므로 통째로 무시한다
    //   (서버는 언제나 채워 보낸다 — 못 채우는 서버라면 그 배포본을 믿을 이유도 없다).
    if (!/^[0-9a-f]{64}$/.test(sha256) || size <= 0) return null;
    const info: ClientUpdateInfo = { version, filename, sha256, size };
    if (typeof raw.download_path === 'string') info.download_path = raw.download_path;
    if (typeof raw.manifest_path === 'string') info.manifest_path = raw.manifest_path;
    if (typeof raw.notes === 'string' && raw.notes.trim()) info.notes = raw.notes.trim();
    if (isValidVersion(raw.min_version)) info.min_version = String(raw.min_version).trim();
    return info;
}
