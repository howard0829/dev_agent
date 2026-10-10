/**
 * 세션 기록(트랜스크립트) 디스크 저장소 — 서버가 복제해 보낸 SDK 세션 기록의 **보존본**.
 *
 * 설계: docs/design/client-owned-transcript.html §08 (D3·D4·D11·D16).
 *
 * 레이아웃: `<root>/<conversation_id>/meta.json` · `<session_id>.jsonl` ·
 *           `<session_id>/<subpath>.jsonl`(서브에이전트 기록) ·
 *           `screen.json`(화면 사본, Phase 3) · `lease.json`(창 간 잠금, Phase 3)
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
import * as path from 'path';
import { randomUUID } from 'crypto';

const SCREEN = 'screen.json';
const LEASE = 'lease.json';
/** 잠금 갱신 주기와 묵은 잠금 판정(설계 §24). 갱신은 잠든 PC에서 멈출 수 있어 판정은 넉넉하게 둔다. */
export const LEASE_RENEW_MS = 30_000;
export const LEASE_STALE_MS = 10 * 60_000;

/** 창 간 잠금(Phase 3) — 같은 대화를 두 창이 쥐면 서로를 4409로 퇴거하는 순환이 된다(§18 P10). */
export interface Lease { owner: string; pid: number; renewed_at: number }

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

export const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const SUBPATH_PART = /^[A-Za-z0-9._-]+$/;
const SUBPATH_MAX_DEPTH = 4;
const DAY_MS = 86_400_000;
const META = 'meta.json';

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
    files: Record<string, FileState>;
}

/** 복원에 올릴 메인 기록(설계 §08 복원 판단). */
export interface RestoreSource {
    sessionId: string;
    totalBytes: number;
    totalLines: number;
    /** 마지막 commit 뒤의 바이트가 있다 = 중단된 턴의 일부를 포함한다(D14). */
    partial: boolean;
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

    /** meta의 일부를 고친다(updated_at 갱신 포함). 대화가 없으면 null. */
    async update(id: string, patch: Partial<ConversationMeta>): Promise<ConversationMeta | null> {
        const meta = await this.read(id);
        if (!meta) return null;
        Object.assign(meta, patch, { updated_at: this.now() });
        await this.writeMeta(meta);
        return meta;
    }

    async remove(id: string): Promise<void> {
        await fs.promises.rm(this.convDir(id), { recursive: true, force: true });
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

    async readScreen(id: string): Promise<unknown | null> {
        try {
            return JSON.parse(await fs.promises.readFile(path.join(this.convDir(id), SCREEN), 'utf8'));
        } catch {
            return null;
        }
    }

    // ── 창 간 잠금 (Phase 3, 설계 §24) ──
    /**
     * 잠금을 쥔다. 없거나 묵었거나(주인 프로세스 없음 · `LEASE_STALE_MS` 넘게 갱신 없음) 이미 내 것이면 쥔다.
     * 쓴 뒤 다시 읽어 확인한다 — 두 창이 동시에 묵은 잠금을 빼앗으면 나중에 쓴 쪽만 남는다.
     */
    async acquireLease(id: string, owner: string): Promise<boolean> {
        const dir = this.convDir(id);
        try {
            await fs.promises.access(path.join(dir, META));
        } catch {
            return false;
        }
        const cur = await this.readLease(id);
        if (cur && cur.owner !== owner && !this.leaseStale(cur)) return false;
        await this.writeAtomic(dir, LEASE, JSON.stringify({ owner, pid: process.pid, renewed_at: this.now() }));
        const after = await this.readLease(id);
        return !!after && after.owner === owner;
    }

    /** 갱신. 내 것이 아니게 됐으면(다른 창이 묵은 잠금을 가져갔다) false. 대화가 없어도 false. */
    async renewLease(id: string, owner: string): Promise<boolean> {
        const cur = await this.readLease(id);
        if (!cur || cur.owner !== owner) return false;
        await this.writeAtomic(this.convDir(id), LEASE, JSON.stringify({ ...cur, renewed_at: this.now() }));
        return true;
    }

    /** 내 잠금이면 푼다. 남의 것은 건드리지 않는다. */
    async releaseLease(id: string, owner: string): Promise<void> {
        const cur = await this.readLease(id);
        if (!cur || cur.owner !== owner) return;
        await fs.promises.rm(path.join(this.convDir(id), LEASE), { force: true });
    }

    async readLease(id: string): Promise<Lease | null> {
        try {
            const v = JSON.parse(await fs.promises.readFile(path.join(this.convDir(id), LEASE), 'utf8'));
            return v && typeof v.owner === 'string' ? v as Lease : null;
        } catch {
            return null;
        }
    }

    private leaseStale(l: Lease): boolean {
        return !pidAlive(l.pid) || this.now() - (l.renewed_at || 0) > LEASE_STALE_MS;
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
            // 크래시로 append 뒤 meta가 갱신되지 못했으면 파일이 기록보다 길다 — 확인응답을 보내지
            // 않은 바이트이므로 잘라낸다. 짧으면 기록을 잃은 것이다 — 실제 끝을 알려 그 지점부터 받는다.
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
            // 서버는 메인 기록을 먼저 보낸다 — 대화의 첫 메인 조각이 곧 복원 대상이다(commit이 덮는다).
            if (!meta.main_session_id && key === p.session_id) meta.main_session_id = p.session_id;
            meta.updated_at = this.now();
            await this.writeMeta(meta);
            return { ok: true, synced_offset: p.next_offset, reason: '' };
        } catch {
            // 메인 기록에 쓰지 못했다 — 서버는 그 파일의 동기화를 멈춘다. 이 대화는 복원할 수 없다(설계 §09).
            // 서버 commit도 restorable: false로 오지만, 첫 commit 전에 끊기면 그것을 받지 못한다.
            if (key === (meta.main_session_id || p.session_id)) {
                try {
                    meta.restorable = false;
                    meta.reason = 'client_io_error';
                    await this.writeMeta(meta);
                } catch { /* 같은 디스크 문제 — 서버 commit의 restorable이 남는 근거다 */ }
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
        return {
            sessionId: sid, totalBytes: st.synced_offset, totalLines: lines.length,
            partial: st.synced_offset > st.committed_offset, chunks,
        };
    }

    // ── 보존 정책 (D16) ──
    /**
     * 마지막 갱신(`updated_at`)으로부터 `retentionDays`가 지난 대화를 지운다 — active·closed 구분 없이.
     * 그다음 총량이 `maxTotalMb`를 넘으면 오래된 closed부터 지운다(active는 총량 때문에 지우지 않는다).
     * @returns 지운 대화 id
     */
    async prune(retentionDays: number, maxTotalMb: number): Promise<string[]> {
        const removed: string[] = [];
        const now = this.now();
        const alive: { id: string; meta: ConversationMeta | null; size: number; at: number }[] = [];
        for (const id of await this.listIds()) {
            const meta = await this.read(id);
            const at = meta ? meta.updated_at : await mtime(this.convDir(id));
            if (retentionDays > 0 && now - at > retentionDays * DAY_MS) {
                await this.remove(id);
                removed.push(id);
                continue;
            }
            alive.push({ id, meta, size: await dirSize(this.convDir(id)), at });
        }
        let total = alive.reduce((s, c) => s + c.size, 0);
        const cap = maxTotalMb * 1024 * 1024;
        if (maxTotalMb > 0 && total > cap) {
            const closed = alive.filter((c) => !c.meta || c.meta.state === 'closed')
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

    // ── 내부 ──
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
            } catch { /* 사라졌으면 건너뛴다 */ }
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
