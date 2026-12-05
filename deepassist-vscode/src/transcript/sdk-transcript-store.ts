/**
 * 세션 기록(트랜스크립트) 디스크 저장소 — 서버가 복제해 보낸 SDK 세션 기록의 **보존본**.
 *
 * 설계: docs/design/client-owned-transcript.html §08 (D3·D4·D11·D16).
 *
 * 레이아웃: `<root>/<conversation_id>/meta.json` · `<session_id>.jsonl` ·
 *           `<session_id>/<subpath>.jsonl`(서브에이전트 기록) ·
 *           `screen.json`(화면 사본의 끝난 턴) · `screen-open.json`(열린 턴) · `lease.json`(창 간 잠금) — Phase 3
 * 화면 사본과 잠금은 대화 디렉토리 안에 둔다 — 보존 기간·새로고침 삭제·전부 삭제가 그대로 적용된다.
 *
 * ⚠ `vscode`를 import하지 않는다 — 확장 호스트 없이 테스트한다(`transcript-buffer.ts`와 같은 이유).
 * ⚠ 줄은 **불투명 문자열**이다(D3). 받은 문자열에 개행을 붙여 그대로 쓴다 — `JSON.parse` 후 다시
 *   직렬화하면 큰 정수·부동소수 표기가 바뀌어 서버 파일과 바이트가 달라진다.
 * ⚠ "내 끝"은 파일 크기가 아니라 **서버가 알려준 `next_offset`을 기록한 값**이다(설계 §06).
 * ⚠ `meta.json`은 확인응답을 보내기 **전에** 갱신한다 — 확인응답이 나간 오프셋은 디스크에 있어야 한다.
 * ⚠ 동기 fs를 쓰지 않는다 — 확장 호스트가 막히면 앱 ping이 멈춰 연결이 끊긴다.
 * ⚠ 호출자가 한 줄로 세워 부른다(`sdk-transcript-sync.ts`의 큐). 이 클래스는 동시 호출을 막지 않는다.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { randomUUID } from 'crypto';

const SCREEN = 'screen.json';
const SCREEN_OPEN = 'screen-open.json';
const LEASE = 'lease.json';
/** 잠금 갱신 주기와 묵은 잠금 판정(설계 §24). 갱신은 잠든 PC에서 멈출 수 있어 판정은 넉넉하게 둔다. */
export const LEASE_RENEW_MS = 30_000;
export const LEASE_STALE_MS = 10 * 60_000;

/**
 * 창 간 잠금(Phase 3) — 같은 대화를 두 창이 쥐면 서로를 4409로 퇴거하는 순환이 된다(§18 P10).
 * `boot_at`·`proc_start`는 pid 재사용을 가린다 — 재부팅 뒤나(모든 OS) 다른 프로세스가 같은 pid를 받았으면
 * (Linux `/proc`) 그 잠금의 주인은 이미 없다.
 * `beacon`·`host`(v1.4.4~)는 시작 표식이 없는 OS(Windows · macOS)의 pid 재사용을 가린다 — 주인 확장 호스트가 살아 있는 동안만 있는
 * 생존 표지(`lease-beacon.ts`)와 그것을 연 호스트 이름이다. 구버전 잠금에는 없다(종전 판정).
 */
export interface Lease {
    owner: string; pid: number; renewed_at: number; boot_at?: number; proc_start?: string;
    beacon?: string; host?: string;
}

/** 잠금 판정에 쓰는 생존 표지 — 이 프로세스의 표지 이름과 남의 표지 확인(`LeaseBeacon` · `BeaconProber` — 같은 표지의 확인을 묶는다). */
export interface LeaseLiveness {
    endpoint(): string | undefined;
    probe(endpoint: string): Promise<'alive' | 'dead' | 'unknown'>;
    isEndpoint(v: unknown): v is string;
}

/** 그 pid의 프로세스가 살아 있는가. 판정할 수 없으면 살아 있다고 본다(남의 잠금을 빼앗지 않는 쪽). */
export function pidAlive(pid: number): boolean {
    if (!Number.isInteger(pid) || pid <= 0) return false;
    try {
        process.kill(pid, 0);
        return true;
    } catch (e: any) {
        return e?.code === 'EPERM';
    }
}

/** 이 PC가 부팅한 시각(ms). 분 단위로 내린다 — uptime 계산의 오차가 판정을 흔들지 않게. */
export function bootAt(): number {
    return Math.floor((Date.now() - os.uptime() * 1000) / 60_000) * 60_000;
}

/** 프로세스 시작 표식(Linux `/proc/<pid>/stat`의 starttime). 다른 OS·읽기 실패는 ''(판정에 쓰지 않는다). */
export function procStart(pid: number): string {
    try {
        const stat = fs.readFileSync(`/proc/${pid}/stat`, 'utf8');
        const rest = stat.slice(stat.lastIndexOf(')') + 2).split(' ');
        return rest[19] || '';
    } catch {
        return '';
    }
}

export const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const SUBPATH_PART = /^[A-Za-z0-9._-]+$/;
const SUBPATH_MAX_DEPTH = 4;
const DAY_MS = 86_400_000;
const META = 'meta.json';
/** 지우는 중인 대화 디렉토리의 이름 앞부분 — uuid가 아니므로 목록에 오르지 않는다(`remove`). */
const TOMB_PREFIX = '.del-';

export interface FileState { synced_offset: number; committed_offset: number }

export interface ConversationMeta {
    conversation_id: string;
    server_url: string;
    workspace: string;
    client_version: string;
    created_at: number;
    updated_at: number;
    state: 'active' | 'closed';
    closed_reason: string;
    turns_sent: number;
    committed_turn: number;
    resume_session_id: string;
    /** 메인 기록의 세션 id — 첫 메인 조각에서 정하고 commit의 `resume_session_id`가 덮는다(복원 대상, D8). */
    main_session_id: string;
    restorable: boolean;
    reason: string;
    /** 진행 중이던 턴이 어떻게 끝났나(D17 ①). 'disconnect'만 자동 이어가기 대상이다. */
    interrupted_by: '' | 'disconnect';
    interrupted_at: number;
    /** 같은 원래 요청에 대한 연속 자동 이어가기 횟수(D17 ③). */
    auto_continue_count: number;
    last_mode: string;
    /** 끊김 없이 끝난(`agent_complete`) 마지막 턴 번호. 그 턴의 commit이 끊김에 묻혀도 "중단된 턴"이 아니다. */
    completed_turn?: number;
    /** 직전 복원이 덮은 턴 수와 바이트 — 그 뒤의 복원은 여기부터 빠진 턴을 센다(기록 없는 턴을 두 번 세지 않게). */
    covered_turn?: number;
    covered_offset?: number;
    /** 첫 사용자 메시지에서 딴 제목(목록 UI, Phase 4). */
    title?: string;
    /** 보관 표시(기록 패널) — 자동 정리(기간 · 총량 · 개수 한도)가 지우지 않는다. 직접 지우기만 지운다. */
    kept?: boolean;
    /** 이 대화의 화면 사본이 시작하는 턴 — 그 앞은 이전 대화(맥락을 잃기 전)의 화면이다(Phase 4). */
    screen_from_turn?: number;
    files: Record<string, FileState>;
}

/** 복원에 올릴 메인 기록(설계 §08 복원 판단). */
export interface RestoreSource {
    sessionId: string;
    totalBytes: number;
    totalLines: number;
    /** 마지막 commit 뒤의 바이트가 있고 그 턴이 끝나지 않았다 = 중단된 턴의 일부를 포함한다(D14). */
    partial: boolean;
    /** 보낸 턴인데 이 기록에 바이트가 없는 턴 수(설계 §08 "일부만 복원"). */
    missingTurns: number;
    chunks: string[][];
}

export interface AppendPayload {
    id?: string;
    session_id: string;
    subpath?: string;
    offset: number;
    next_offset: number;
    replace?: boolean;
    lines: string[];
}

export interface CommitPayload {
    client_turn?: number | null;
    resume_session_id?: string;
    complete?: boolean;
    restorable?: boolean;
    reason?: string;
    files?: { session_id: string; subpath?: string; size: number }[];
}

export type AckReason = '' | 'gap' | 'io_error' | 'invalid' | 'disabled';
export interface AckPayload { ok: boolean; synced_offset: number; reason: AckReason }

const isOffset = (v: unknown): v is number => Number.isInteger(v) && (v as number) >= 0;

/** 서버가 준 경로 성분을 검사한다(설계 §08·§10). 맞지 않으면 null. */
export function fileKey(sessionId: unknown, subpath: unknown): string | null {
    if (typeof sessionId !== 'string' || !UUID_RE.test(sessionId)) return null;
    if (subpath === undefined || subpath === null || subpath === '') return sessionId;
    if (typeof subpath !== 'string') return null;
    const parts = subpath.split('/');
    if (parts.length > SUBPATH_MAX_DEPTH) return null;
    if (parts.some((p) => p === '.' || p === '..' || !SUBPATH_PART.test(p))) return null;
    return `${sessionId}/${subpath}`;
}

export class SdkTranscriptStore {
    constructor(
        private readonly root: string,
        private readonly now: () => number = Date.now,
        private readonly liveness?: LeaseLiveness,
    ) {}

    // ── 경로 ──
    private convDir(id: string): string {
        if (!UUID_RE.test(id)) throw new Error(`대화 id 형식이 아님: ${id}`);
        return path.join(this.root, id);
    }

    private filePath(id: string, key: string): string {
        const [sid, ...rest] = key.split('/');
        return rest.length
            ? path.join(this.convDir(id), sid, ...rest) + '.jsonl'
            : path.join(this.convDir(id), `${sid}.jsonl`);
    }

    // ── 대화 ──
    async create(serverUrl: string, workspace: string, clientVersion: string): Promise<ConversationMeta> {
        const id = randomUUID();
        await fs.promises.mkdir(this.root, { recursive: true, mode: 0o700 });
        await fs.promises.mkdir(this.convDir(id), { recursive: true, mode: 0o700 });
        const t = this.now();
        const meta: ConversationMeta = {
            conversation_id: id, server_url: serverUrl, workspace, client_version: clientVersion,
            created_at: t, updated_at: t, state: 'active', closed_reason: '',
            turns_sent: 0, committed_turn: 0, resume_session_id: '', main_session_id: '',
            restorable: false, reason: '', interrupted_by: '', interrupted_at: 0,
            auto_continue_count: 0, last_mode: 'agent', files: {},
        };
        await this.writeMeta(meta);
        return meta;
    }

    async read(id: string): Promise<ConversationMeta | null> {
        try {
            const raw = await fs.promises.readFile(path.join(this.convDir(id), META), 'utf8');
            const m = JSON.parse(raw);
            return m && typeof m === 'object' && m.conversation_id === id ? m as ConversationMeta : null;
        } catch {
            return null;
        }
    }

    /**
     * meta의 일부를 고친다(updated_at 갱신 포함). 대화가 없으면 null.
     * `touch: false`면 갱신 시각을 그대로 둔다 — 보관 표시처럼 대화 내용과 무관한 표시는 기록의 순서와 나이(정리 순서)를 바꾸지 않는다.
     */
    async update(id: string, patch: Partial<ConversationMeta>, opts: { touch?: boolean } = {}): Promise<ConversationMeta | null> {
        const meta = await this.read(id);
        if (!meta) return null;
        Object.assign(meta, patch, opts.touch === false ? {} : { updated_at: this.now() });
        await this.writeMeta(meta);
        return meta;
    }

    /**
     * 대화 디렉토리를 지운다. **먼저 숨은 이름(`.del-*`)으로 옮기고** 지운다 — 제자리에서 재귀 삭제하면 그동안 다른 창이 그 디렉토리에
     * 잠금 파일을 만들 수 있고(meta가 아직 있다) 삭제가 `ENOTEMPTY`로 실패했다(두 창이 같은 정리를 동시에 돌린 실측, 2026-11-28).
     * 옮기기는 원자적이라 그 뒤로는 아무도 그 대화를 쥐지 못한다. 옮기지 못하면(이미 없다 · 플랫폼이 거부) 종전대로 제자리에서 지운다.
     * 지우다 끊긴 `.del-*`는 다음 정리(`prune`)가 치운다 — uuid 이름이 아니라 목록 · 전부 삭제의 대상이 아니다.
     */
    async remove(id: string): Promise<void> {
        const tomb = path.join(this.root, `${TOMB_PREFIX}${id}.${process.pid}.${Math.random().toString(36).slice(2)}`);
        try {
            await fs.promises.rename(this.convDir(id), tomb);
        } catch (e: any) {
            if (e?.code === 'ENOENT') return;
            await fs.promises.rm(this.convDir(id), { recursive: true, force: true });
            return;
        }
        await fs.promises.rm(tomb, { recursive: true, force: true });
    }

    /** 지우다 끊긴 대화 디렉토리(`.del-*`)를 치운다. */
    private async sweepTombs(): Promise<void> {
        let names: string[];
        try {
            names = await fs.promises.readdir(this.root);
        } catch {
            return;
        }
        for (const n of names) {
            if (!n.startsWith(TOMB_PREFIX)) continue;
            await fs.promises.rm(path.join(this.root, n), { recursive: true, force: true }).catch(() => undefined);
        }
    }

    /** 저장된 대화 전부의 meta — 최근 갱신 순(목록 UI, Phase 4). 읽을 수 없는 디렉토리는 뺀다. */
    async listAll(): Promise<ConversationMeta[]> {
        const out: ConversationMeta[] = [];
        for (const id of await this.listIds()) {
            const m = await this.read(id);
            if (m) out.push(m);
        }
        return out.sort((a, b) => b.updated_at - a.updated_at);
    }

    /** `transcripts/` 바로 아래의 **uuid 이름 디렉토리만** 지운다. 지운 수를 돌려준다. */
    async removeAll(): Promise<number> {
        let n = 0;
        for (const id of await this.listIds()) {
            await this.remove(id);
            n++;
        }
        return n;
    }

    // ── 화면 사본 (Phase 3) ──
    /** 원자 교체로 쓴다. 대화 디렉토리가 없으면(지워졌다) 쓰지 않는다. */
    async writeScreen(id: string, state: unknown): Promise<boolean> {
        const dir = this.convDir(id);
        try {
            await fs.promises.access(path.join(dir, META));
        } catch {
            return false;
        }
        await this.writeAtomic(dir, SCREEN, JSON.stringify(state));
        return true;
    }

    /** 열린 턴. null이면 파일을 지운다(턴이 닫혔다). */
    async writeScreenOpen(id: string, open: unknown | null): Promise<boolean> {
        const dir = this.convDir(id);
        try {
            await fs.promises.access(path.join(dir, META));
        } catch {
            return false;
        }
        if (open === null) await fs.promises.rm(path.join(dir, SCREEN_OPEN), { force: true });
        else await this.writeAtomic(dir, SCREEN_OPEN, JSON.stringify(open));
        return true;
    }

    /**
     * 끝난 턴과 열린 턴을 합쳐 돌려준다. 열린 턴 파일이 이미 끝난 턴에 들어간 턴이면(두 파일 쓰기 사이에서
     * 끊겼다) 버린다 — 같은 턴이 두 번 보이지 않게. 읽을 수 없으면 null.
     */
    async readScreen(id: string): Promise<unknown | null> {
        const read = async (name: string) => {
            try {
                return JSON.parse(await fs.promises.readFile(path.join(this.convDir(id), name), 'utf8'));
            } catch {
                return null;
            }
        };
        const history = await read(SCREEN);
        let open = await read(SCREEN_OPEN);
        if (!history || typeof history !== 'object') return null;
        if (open === null && history.open !== undefined) open = history.open;
        const closed: any[] = Array.isArray(history.closed) ? history.closed : [];
        const maxTurn = closed.reduce((m, e) => (Number.isInteger(e?.turn) && e.turn > m ? e.turn : m), 0);
        if (open && (!Number.isInteger(open.id) || open.id <= maxTurn)) open = null;
        return { ...history, open: open || null };
    }

    // ── 창 간 잠금 (Phase 3, 설계 §24) ──
    /**
     * 잠금을 쥔다 — **배타적으로**. 내용을 임시 파일에 다 쓴 뒤 `link`로 제자리에 놓는다(대상이 있으면
     * 실패한다). "쓰고 다시 읽어 확인"은 배타가 아니다 — 두 창이 동시에 쓰면 둘 다 자기 것으로 읽었다
     * (2026-10-11 검증, 300회 중 299회).
     * 묵은 잠금은 고유 이름으로 **옮겨 낸 뒤**(rename은 한 쪽만 성공한다) 다시 만든다. 옮겨 낸 것이 방금 본
     * 묵은 잠금이 아니면(그사이 다른 창이 새로 쥐었다) 제자리에 되돌리고 진다.
     * 쥐는 도중 대화가 지워지면(`remove`가 디렉토리를 옮겼다) 못 쥔 것이다(false) — 예외가 아니다(2026-11-28 동시 정리 실측).
     */
    async acquireLease(id: string, owner: string): Promise<boolean> {
        const dir = this.convDir(id);
        try {
            await fs.promises.access(path.join(dir, META));
        } catch {
            return false;
        }
        try {
            for (let attempt = 0; attempt < 3; attempt++) {
                if (await this.placeLease(dir, owner)) return true;
                const cur = await this.readLease(id);
                if (!cur) continue;
                if (cur.owner === owner) return this.renewLease(id, owner);
                if (!await this.leaseStale(cur)) return false;
                const taken = await this.takeLease(dir);
                if (!taken) continue;
                if (taken.owner !== cur.owner || taken.renewed_at !== cur.renewed_at) {
                    await this.putBackLease(dir, taken.tomb);
                    return false;
                }
                await fs.promises.rm(taken.tomb, { force: true });
            }
        } catch (e: any) {
            if (e?.code === 'ENOENT') return false;
            throw e;
        }
        return false;
    }

    /**
     * 갱신. `'ok'` 내 잠금을 갱신했다 · `'taken'` 다른 주인이 쥐고 있다 · `'gone'` 잠금이나 대화가 없다.
     * 제자리에서 원자 교체한다 — 옮겨 냈다 되놓으면 그 사이 빈자리에 다른 창이 새 잠금을 놓아 **살아 있는**
     * 잠금을 빼앗길 수 있다. 남는 겹침은 하나뿐이다: 10분 넘게 잠들어 묵은 이 잠금을 다른 창이 가져가는
     * 바로 그 순간에 이 창이 깨어나 갱신하는 경우(설계 §25).
     */
    async renewLeaseState(id: string, owner: string): Promise<'ok' | 'taken' | 'gone'> {
        const cur = await this.readLease(id);
        if (!cur) return 'gone';
        if (cur.owner !== owner) return 'taken';
        await this.writeAtomic(this.convDir(id), LEASE, JSON.stringify(this.leaseBody(owner)));
        return 'ok';
    }

    async renewLease(id: string, owner: string): Promise<boolean> {
        return (await this.renewLeaseState(id, owner)) === 'ok';
    }

    /** 내 잠금이면 푼다. 남의 것은 건드리지 않는다(옮겨 내 확인하고, 남의 것이면 되돌린다). */
    async releaseLease(id: string, owner: string): Promise<void> {
        const dir = this.convDir(id);
        const taken = await this.takeLease(dir);
        if (!taken) return;
        if (taken.owner !== owner) await this.putBackLease(dir, taken.tomb);
        else await fs.promises.rm(taken.tomb, { force: true });
    }

    async readLease(id: string): Promise<Lease | null> {
        return readLeaseFile(path.join(this.convDir(id), LEASE));
    }

    /** 다른 주인이 **살아서** 쥐고 있는가(포인터를 넘겨받을지 판단할 때). */
    async leaseHeldByOther(id: string, owner: string): Promise<boolean> {
        const cur = await this.readLease(id);
        return !!cur && cur.owner !== owner && !await this.leaseStale(cur);
    }

    /**
     * 묵은 잠금인가. 종전 판정(10분 무갱신 · 주인 pid 없음 · 부팅 시각 · 시작 표식) **그대로에** 하나를 더한다:
     * 시작 표식이 없는 잠금(Windows · macOS)은 pid가 살아 있어도 **생존 표지가 확정적으로 없으면** 묵은 것이다 — 그 pid는 다른 프로세스가
     * 받은 것이다(2026-12-04 크래시 뒤 "다른 창에서 쓰는 중"). 표지는 같은 호스트가 적은 것만 보고, 판정 불가(`unknown`)는 종전대로 둔다.
     */
    private async leaseStale(l: Lease): Promise<boolean> {
        if (this.now() - (l.renewed_at || 0) > LEASE_STALE_MS) return true;
        if (!pidAlive(l.pid)) return true;
        if (l.boot_at && Math.abs(l.boot_at - bootAt()) > 2 * 60_000) return true;
        if (l.proc_start) {
            const now = procStart(l.pid);
            if (now && now !== l.proc_start) return true;
            return false;
        }
        return this.beaconGone(l);
    }

    private async beaconGone(l: Lease): Promise<boolean> {
        const lv = this.liveness;
        if (!lv || !lv.isEndpoint(l.beacon) || !l.host || l.host !== os.hostname()) return false;
        if (l.beacon === lv.endpoint()) return false;
        return (await lv.probe(l.beacon)) === 'dead';
    }

    /** 잠금 내용 — 표지가 열려 있을 때만 `beacon`·`host`를 싣는다(없으면 종전 형식). */
    private leaseBody(owner: string): Lease {
        const lease: Lease = {
            owner, pid: process.pid, renewed_at: this.now(), boot_at: bootAt(), proc_start: procStart(process.pid),
        };
        const beacon = this.liveness?.endpoint();
        if (beacon) {
            lease.beacon = beacon;
            lease.host = os.hostname();
        }
        return lease;
    }

    /** 내용을 다 쓴 임시 파일을 `link`로 놓는다 — 이미 있으면 false. */
    private async placeLease(dir: string, owner: string): Promise<boolean> {
        const tmp = path.join(dir, `${LEASE}.${randomUUID()}.tmp`);
        await fs.promises.writeFile(tmp, JSON.stringify(this.leaseBody(owner)), { mode: 0o600 });
        try {
            await fs.promises.link(tmp, path.join(dir, LEASE));
            return true;
        } catch (e: any) {
            if (e?.code === 'EEXIST') return false;
            throw e;
        } finally {
            await fs.promises.rm(tmp, { force: true });
        }
    }

    /** 지금의 잠금을 고유 이름으로 옮겨 낸다 — 한 쪽만 성공한다. 없으면 null. */
    private async takeLease(dir: string): Promise<(Lease & { tomb: string }) | null> {
        const tomb = path.join(dir, `${LEASE}.${randomUUID()}.taken`);
        try {
            await fs.promises.rename(path.join(dir, LEASE), tomb);
        } catch (e: any) {
            if (e?.code === 'ENOENT') return null;
            throw e;
        }
        const l = await readLeaseFile(tomb);
        return l ? { ...l, tomb } : { owner: '', pid: 0, renewed_at: 0, tomb };
    }

    /** 옮겨 낸 남의 잠금을 되돌린다 — 그사이 누가 새로 놓았으면 그쪽이 이긴다. */
    private async putBackLease(dir: string, tomb: string): Promise<void> {
        try {
            await fs.promises.link(tomb, path.join(dir, LEASE));
        } catch { }
        await fs.promises.rm(tomb, { force: true });
    }

    // ── 동기화 ──
    /** 설계 §06 오프셋 규칙. 확인응답을 돌려주기 전에 meta를 디스크에 쓴다. */
    async append(id: string, p: AppendPayload): Promise<AckPayload> {
        const meta = await this.read(id);
        if (!meta) return { ok: false, synced_offset: 0, reason: 'disabled' };
        const key = fileKey(p?.session_id, p?.subpath);
        if (!key || !isOffset(p.offset) || !isOffset(p.next_offset) || !Array.isArray(p.lines)
                || p.lines.some((l) => typeof l !== 'string' || l.includes('\n'))) {
            return { ok: false, synced_offset: 0, reason: 'invalid' };
        }
        const st: FileState = meta.files[key] || { synced_offset: 0, committed_offset: 0 };
        let end = st.synced_offset;
        const file = this.filePath(id, key);
        try {
            await fs.promises.mkdir(path.dirname(file), { recursive: true, mode: 0o700 });
            if (p.replace) {
                await fs.promises.writeFile(file, '', { mode: 0o600 });
                end = 0;
                st.committed_offset = 0;
            }
            if (p.offset < end) return { ok: true, synced_offset: end, reason: '' };
            if (p.offset > end) return { ok: false, synced_offset: end, reason: 'gap' };
            const body = Buffer.from(p.lines.map((l) => l + '\n').join(''), 'utf8');
            if (body.length !== p.next_offset - p.offset) {
                return { ok: false, synced_offset: end, reason: 'invalid' };
            }
            const size = await fileSize(file);
            if (size > end) {
                await fs.promises.truncate(file, end);
            } else if (size < end) {
                st.synced_offset = size;
                st.committed_offset = Math.min(st.committed_offset, size);
                meta.files[key] = st;
                await this.writeMeta(meta);
                return { ok: false, synced_offset: st.synced_offset, reason: 'gap' };
            }
            await fs.promises.appendFile(file, body, { mode: 0o600 });
            st.synced_offset = p.next_offset;
            meta.files[key] = st;
            if (!meta.main_session_id && key === p.session_id) meta.main_session_id = p.session_id;
            meta.updated_at = this.now();
            await this.writeMeta(meta);
            return { ok: true, synced_offset: p.next_offset, reason: '' };
        } catch {
            if (key === (meta.main_session_id || p.session_id)) {
                try {
                    meta.restorable = false;
                    meta.reason = 'client_io_error';
                    await this.writeMeta(meta);
                } catch { }
            }
            return { ok: false, synced_offset: end, reason: 'io_error' };
        }
    }

    /** 턴 경계. 확인한 크기까지만 committed로 올린다. */
    async commit(id: string, p: CommitPayload): Promise<ConversationMeta | null> {
        const meta = await this.read(id);
        if (!meta) return null;
        if (Number.isInteger(p.client_turn)) meta.committed_turn = p.client_turn as number;
        meta.resume_session_id = String(p.resume_session_id || '');
        if (meta.resume_session_id) meta.main_session_id = meta.resume_session_id;
        meta.restorable = !!p.restorable;
        meta.reason = String(p.reason || '');
        for (const f of p.files || []) {
            const key = fileKey(f?.session_id, f?.subpath);
            const st = key ? meta.files[key] : undefined;
            if (st && isOffset(f.size)) st.committed_offset = Math.min(f.size, st.synced_offset);
        }
        meta.updated_at = this.now();
        await this.writeMeta(meta);
        return meta;
    }

    // ── 복원 ──
    /**
     * 복원에 올릴 메인 기록을 준비한다. 정합 검사(설계 §18 P2): 파일이 기록된 끝보다 길면 확인응답을
     * 보내지 않은 꼬리이므로 잘라내고, 짧으면 기록을 잃은 것이라 복원하지 않는다.
     * @returns 올릴 것이 없거나 복원할 수 없으면 `{ reason }`.
     */
    async restoreSource(id: string, chunkBytes: number, maxBytes: number):
            Promise<RestoreSource | { reason: string }> {
        const meta = await this.read(id);
        if (!meta) return { reason: 'missing' };
        const sid = meta.main_session_id;
        const st = sid ? meta.files[sid] : undefined;
        if (!sid || !st || st.synced_offset <= 0) return { reason: 'empty' };
        if (st.synced_offset > maxBytes) return { reason: 'too_large' };
        const file = this.filePath(id, sid);
        const size = await fileSize(file);
        if (size < st.synced_offset) return { reason: 'damaged' };
        if (size > st.synced_offset) await fs.promises.truncate(file, st.synced_offset);
        const text = await fs.promises.readFile(file, 'utf8');
        if (!text.endsWith('\n')) return { reason: 'damaged' };
        const lines = text.slice(0, -1).split('\n');
        const chunks: string[][] = [];
        let cur: string[] = [];
        let curBytes = 0;
        for (const line of lines) {
            const n = Buffer.byteLength(line, 'utf8') + 1;
            if (cur.length && curBytes + n > chunkBytes) {
                chunks.push(cur);
                cur = [];
                curBytes = 0;
            }
            cur.push(line);
            curBytes += n;
        }
        if (cur.length) chunks.push(cur);
        const unfinished = (meta.completed_turn || 0) < meta.turns_sent;
        const coveredTurn = meta.covered_turn || 0;
        const fromCommit = meta.committed_turn >= coveredTurn;
        const baseTurn = fromCommit ? meta.committed_turn : coveredTurn;
        const baseOff = fromCommit ? st.committed_offset : (meta.covered_offset || 0);
        const tail = st.synced_offset > baseOff ? 1 : 0;
        return {
            sessionId: sid, totalBytes: st.synced_offset, totalLines: lines.length,
            partial: st.synced_offset > st.committed_offset && unfinished, chunks,
            missingTurns: Math.max(0, meta.turns_sent - baseTurn - tail),
        };
    }

    // ── 보존 정책 (D16 · 보관 표시는 ADR-0018) ──
    /**
     * 마지막 갱신(`updated_at`)으로부터 `retentionDays`가 지난 대화를 지운다 — active·closed 구분 없이.
     * 그다음 총량이 `maxTotalMb`를 넘으면 오래된 closed부터 지운다(active는 총량 때문에 지우지 않는다).
     * 보관 표시(`kept`)한 대화는 둘 다 지우지 않고 **총량에도 세지 않는다** — 세면 보관한 것만으로 상한을 넘을 때 보관하지 않은 닫힌 대화를
     * 전부 지웠다(2026-11-28 독립 검토). 상한은 "보관하지 않은 기록의 총량"이다.
     * @returns 지운 대화 id
     */
    async prune(retentionDays: number, maxTotalMb: number): Promise<string[]> {
        await this.sweepTombs();
        const removed: string[] = [];
        const now = this.now();
        const alive: { id: string; meta: ConversationMeta | null; size: number; at: number }[] = [];
        for (const id of await this.listIds()) {
            const meta = await this.read(id);
            const at = meta ? meta.updated_at : await mtime(this.convDir(id));
            if (retentionDays > 0 && now - at > retentionDays * DAY_MS && !meta?.kept) {
                await this.remove(id);
                removed.push(id);
                continue;
            }
            alive.push({ id, meta, size: await dirSize(this.convDir(id)), at });
        }
        let total = alive.filter((c) => !c.meta?.kept).reduce((s, c) => s + c.size, 0);
        const cap = maxTotalMb * 1024 * 1024;
        if (maxTotalMb > 0 && total > cap) {
            const closed = alive.filter((c) => (!c.meta || c.meta.state === 'closed') && !c.meta?.kept)
                .sort((a, b) => a.at - b.at);
            for (const c of closed) {
                if (total <= cap) break;
                await this.remove(c.id);
                removed.push(c.id);
                total -= c.size;
            }
        }
        return removed;
    }

    /**
     * 개수 한도(ADR-0018) — 기록 목록에 오르는 대화(보낸 턴이 있는 것) 가운데 **보관 표시가 없는 것**이 `maxCount`를 넘으면
     * 마지막 갱신이 오래된 **닫힌** 대화부터 지운다. 0이면 한도 없음.
     * - 세되 지우지 않는 것: `active` 대화(이 창 · 다른 창의 열린 탭 — 창을 닫아 잠금이 풀렸어도 다음 기동에 그 탭이 되찾는다, 다른 워크스페이스도)
     *   · 잠금이 살아 있는 대화 · `exclude`(부르는 세션의 지금 대화). 지울 수 있는 것이 없으면 넘은 채로 둔다.
     *   (active를 지우면 닫혀 있던 워크스페이스를 다시 열 때 그 탭이 빈 대화로 열렸다 — 2026-11-28 독립 검토.)
     * - 지우기 전에 **잠금을 쥐고 다시 센다**(배타적 — 기록에서 다시 여는 쪽도 잠금을 쥔다). 두 창이 같은 순간 정리하면 드물게 하나 적게 남을 수 있다.
     * - meta는 처음 한 번만 읽는다. 다시 셀 때는 이름 목록만 다시 본다(새로 생긴 것만 읽는다) — 하나마다 전부 다시 읽으면 수백 개에서 수 초간
     *   저장 큐를 막았다(300 → 50에 8.7초, 2026-11-28 독립 검토).
     * @returns 지운 대화 id
     */
    async pruneByCount(maxCount: number, owner: string, exclude?: string | null): Promise<string[]> {
        const removed: string[] = [];
        if (!(maxCount > 0)) return removed;
        const metas = new Map((await this.listAll()).map((m) => [m.conversation_id, m]));
        const counts = (m: ConversationMeta) => m.turns_sent > 0 && !m.kept;
        const countNow = async (): Promise<number> => {
            let n = 0;
            for (const id of await this.listIdNames()) {
                let m = metas.get(id);
                if (!m) {
                    const r = await this.read(id);
                    if (!r) continue;
                    metas.set(id, r);
                    m = r;
                }
                if (counts(m)) n++;
            }
            return n;
        };
        const candidates = [...metas.values()]
            .filter((m) => counts(m) && m.state === 'closed' && m.conversation_id !== exclude)
            .sort((a, b) => a.updated_at - b.updated_at);
        for (const c of candidates) {
            const id = c.conversation_id;
            if (await countNow() <= maxCount) break;
            if (!await this.acquireLease(id, owner)) continue;
            const again = await this.read(id);
            if (!again || !counts(again) || again.state !== 'closed' || await countNow() <= maxCount) {
                if (again) metas.set(id, again);
                await this.releaseLease(id, owner);
                continue;
            }
            await this.remove(id);
            metas.delete(id);
            removed.push(id);
        }
        return removed;
    }

    // ── 내부 ──
    /** 대화 디렉토리 이름(uuid) — 개수만 다시 셀 때(`pruneByCount`). 디렉토리 검사를 하지 않는 가벼운 목록이다. */
    private async listIdNames(): Promise<string[]> {
        try {
            return (await fs.promises.readdir(this.root)).filter((n) => UUID_RE.test(n));
        } catch {
            return [];
        }
    }

    private async listIds(): Promise<string[]> {
        let names: string[];
        try {
            names = await fs.promises.readdir(this.root);
        } catch {
            return [];
        }
        const out: string[] = [];
        for (const n of names) {
            if (!UUID_RE.test(n)) continue;
            try {
                const st = await fs.promises.lstat(path.join(this.root, n));
                if (st.isDirectory() && !st.isSymbolicLink()) out.push(n);
            } catch { }
        }
        return out;
    }

    /** 임시 파일에 쓰고 이름을 바꿔 교체한다 — 반쯤 쓰인 meta가 남지 않게. */
    private async writeMeta(meta: ConversationMeta): Promise<void> {
        await this.writeAtomic(this.convDir(meta.conversation_id), META, JSON.stringify(meta));
    }

    private async writeAtomic(dir: string, name: string, body: string): Promise<void> {
        const tmp = path.join(dir, `${name}.${process.pid}.${Math.random().toString(36).slice(2)}.tmp`);
        await fs.promises.writeFile(tmp, body, { mode: 0o600 });
        await fs.promises.rename(tmp, path.join(dir, name));
    }
}

async function readLeaseFile(p: string): Promise<Lease | null> {
    try {
        const v = JSON.parse(await fs.promises.readFile(p, 'utf8'));
        return v && typeof v.owner === 'string' ? v as Lease : null;
    } catch {
        return null;
    }
}

async function fileSize(p: string): Promise<number> {
    try {
        return (await fs.promises.stat(p)).size;
    } catch {
        return 0;
    }
}

async function mtime(p: string): Promise<number> {
    try {
        return (await fs.promises.stat(p)).mtimeMs;
    } catch {
        return 0;
    }
}

async function dirSize(dir: string): Promise<number> {
    let total = 0;
    let entries: fs.Dirent[];
    try {
        entries = await fs.promises.readdir(dir, { withFileTypes: true });
    } catch {
        return 0;
    }
    for (const e of entries) {
        const p = path.join(dir, e.name);
        if (e.isDirectory()) total += await dirSize(p);
        else if (e.isFile()) total += await fileSize(p);
    }
    return total;
}
