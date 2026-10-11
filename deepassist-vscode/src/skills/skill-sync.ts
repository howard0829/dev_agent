/**
 * 내 스킬 동기화 상태 — PC 폴더 → `skills_sync` → 서버 결과(docs/design/skills-ui.html §04 · §08 · §10).
 *
 * 이 객체 하나가 "서버가 내 스킬을 받는가(연결 단위) · 마지막으로 보낸 seq · 이 연결의 마지막 결과 · 항목별 상태"를
 * 소유하고, 바뀔 때마다 구독자(설정 패널)에 알린다. 채팅 webview는 서버의 `skills_sync_result`를 그대로 받는다.
 *
 * ⚠ **연결 단위 광고.** `session_init.config.user_skills === true`일 때만 보낸다 — 구 서버는 모르는 타입을 조용히
 *   버리므로 보내도 해는 없지만, 광고 없이 보내면 "보냈는데 결과가 안 온다"가 정상 상태가 된다. 끊기면 광고를 내리고
 *   다음 `session_init`까지 보내지 않는다(연결 직후·session_init 전의 와처 발화가 이전 연결의 광고로 보내지 않게).
 * ⚠ **결과는 이 연결의 것만.** `session_init`마다 비운다 — 이전 연결의 결과로 판정하면 재접속 직후 칩이 잘못 살아난다
 *   (S18 · V18). 마지막으로 보낸 seq보다 작은 결과는 버린다(늦게 도착한 이전 요청의 결과).
 * ⚠ vscode를 import하지 않는다 — 폴더 읽기·전송·타이머는 주입받는다(node에서 테스트한다).
 */
import { DEFAULT_LIMITS, SkillLimits, describe, limitsFrom, utf8Bytes, validateUserSkill } from './skill-rules';
import { LocalSkill, readSkills } from './skill-folder';

export interface SkillsSender {
    /** 보냈으면 true(연결 없음 = false). */
    sendSkillsSync(seq: number, skills: { name: string; content: string }[]): boolean;
}

export type SkillItemStatus = 'synced' | 'rejected' | 'pending' | 'invalid' | 'local';

export interface SkillItemView {
    name: string;
    description: string;
    status: SkillItemStatus;
    reason?: string;
}

export interface UserSkillsView {
    dir: string;
    connected: boolean;
    /** unknown = 아직 session_init 없음 · unsupported = skills 키 없는 구 서버 · ok */
    server: 'unknown' | 'unsupported' | 'ok';
    /** 이 연결의 서버가 내 스킬을 받는가. */
    accepted: boolean;
    /** 결과를 기다리는 동기화가 있다. */
    syncing: boolean;
    items: SkillItemView[];
    limits: SkillLimits;
}

interface SyncResult { seq?: unknown; ok?: unknown; skills?: unknown; errors?: unknown }

export class SkillsState {
    private connected = false;
    private server: UserSkillsView['server'] = 'unknown';
    private accepted = false;
    private limits: SkillLimits = DEFAULT_LIMITS;
    /**
     * 읽기 세대 — `syncNow`마다 올린다. 폴더 읽기가 끝났을 때 더 새 읽기가 시작돼 있으면 이 읽기는 보내지 않는다:
     * 먼저 시작한 읽기(옛 내용)가 나중에 끝나 더 큰 seq로 보내면 서버가 옛 집합을 최신으로 받는다. 끊김·session_init도
     * 세대를 올린다(이전 연결에서 시작한 읽기가 새 연결로 보내지 않게).
     */
    private gen = 0;
    private seq = 0;
    private lastSentSeq = -1;
    private result: SyncResult | null = null;
    private local: LocalSkill[] = [];
    /** 미리 검사에서 걸러 보내지 않은 항목 — 이름 → 사유. */
    private localErrors = new Map<string, string>();
    private timer: ReturnType<typeof setTimeout> | null = null;
    private listeners: ((v: UserSkillsView) => void)[] = [];

    constructor(
        private sender: SkillsSender,
        private dir: () => string,
        private log: (m: string) => void = () => {},
        private readFolder: (dir: string, limits: SkillLimits) => Promise<LocalSkill[]> = readSkills,
        private debounceMs = 500,
    ) {}

    onChange(cb: (v: UserSkillsView) => void): void {
        this.listeners.push(cb);
    }

    /** 새 연결의 `session_init`. 광고를 세우고, 받으면 곧바로 전체 집합을 보낸다. */
    onSessionInit(payload: { skills?: unknown; config?: { user_skills?: unknown; user_skill_limits?: unknown } }): void {
        this.gen += 1;
        this.connected = true;
        this.server = Array.isArray(payload?.skills) ? 'ok' : 'unsupported';
        this.accepted = payload?.config?.user_skills === true;
        this.limits = limitsFrom(payload?.config?.user_skill_limits);
        this.result = null;
        this._emit();
        void this.syncNow();
    }

    /** 연결 상태 변화(확장의 단일 onConnectionChange 콜백에서 부른다). 끊기면 광고를 내린다. */
    onConnection(connected: boolean): void {
        if (connected === this.connected && connected) return;
        this.connected = connected;
        if (!connected) {
            this.gen += 1;
            this.accepted = false;
            this.result = null;
        }
        this._emit();
    }

    /** 서버 결과. 받아들였으면 true(채팅 webview에 전달한다), 오래된 결과면 false. */
    onSyncResult(payload: SyncResult): boolean {
        if (!this.accepted) return false;
        const seq = payload?.seq;
        if (typeof seq !== 'number' || seq < this.lastSentSeq) return false;
        this.result = payload;
        this._emit();
        return true;
    }

    /** 폴더가 바뀌었다(와처·패널 동작) — 디바운스해 다시 보낸다. */
    scheduleSync(): void {
        if (this.timer) clearTimeout(this.timer);
        this.timer = setTimeout(() => { this.timer = null; void this.syncNow(); }, this.debounceMs);
    }

    dispose(): void {
        if (this.timer) clearTimeout(this.timer);
        this.timer = null;
        this.listeners = [];
    }

    /** 폴더를 다시 읽고, 서버가 받으면 전체 집합을 보낸다. 받지 않아도 패널 목록은 갱신한다. */
    async syncNow(): Promise<void> {
        const gen = ++this.gen;
        let local: LocalSkill[];
        try {
            local = await this.readFolder(this.dir(), this.limits);
        } catch (e) {
            this.log(`내 스킬 폴더를 읽지 못했습니다: ${e instanceof Error ? e.message : String(e)}`);
            local = [];
        }
        if (gen !== this.gen) return;                  // 더 새 읽기가 있거나 연결이 바뀌었다 — 그쪽이 보낸다
        this.local = local;
        const send: { name: string; content: string }[] = [];
        this.localErrors = new Map();
        for (const s of local) {
            const reason = s.error ?? validateUserSkill(s.name, s.content, this.limits);
            if (reason) {
                this.localErrors.set(s.name, reason);
            } else if (send.length >= this.limits.maxCount) {
                this.localErrors.set(s.name, `내 스킬은 ${this.limits.maxCount}개까지입니다.`);
            } else {
                send.push({ name: s.name, content: s.content as string });
            }
        }
        if (this.connected && this.accepted) {
            // 프레임 상한 — 규칙상 넘을 수 없지만(개수 × 크기 × 2) 보내기 전에 한 번 더 본다(S24).
            const bytes = utf8Bytes(JSON.stringify(send));
            const cap = this.limits.maxCount * this.limits.maxBytes * 2 + 64 * 1024;
            if (bytes > cap) {
                this.log(`내 스킬 동기화가 프레임 상한을 넘어 보내지 않았습니다(${bytes}B > ${cap}B)`);
            } else {
                this.seq += 1;
                if (this.sender.sendSkillsSync(this.seq, send)) this.lastSentSeq = this.seq;
            }
        }
        this._emit();
    }

    view(): UserSkillsView {
        const res = this.result;
        const errors = new Map<string, string>();
        if (res && Array.isArray(res.errors)) {
            for (const e of res.errors as { name?: unknown; reason?: unknown }[]) {
                if (e && typeof e.name === 'string') errors.set(e.name, String(e.reason ?? ''));
            }
        }
        const synced = new Set<string>();
        if (res && Array.isArray(res.skills)) {
            for (const s of res.skills as { id?: unknown }[]) {
                if (s && typeof s.id === 'string' && s.id.startsWith('mine:')) synced.add(s.id.slice(5));
            }
        }
        const items: SkillItemView[] = this.local.map((s) => {
            const description = s.content ? describe(s.content).description : '';
            const localReason = this.localErrors.get(s.name);
            if (localReason) return { name: s.name, description, status: 'invalid', reason: localReason };
            if (!this.accepted) return { name: s.name, description, status: 'local' };
            if (errors.has(s.name)) return { name: s.name, description, status: 'rejected', reason: errors.get(s.name) };
            if (synced.has(s.name)) return { name: s.name, description, status: 'synced' };
            return { name: s.name, description, status: 'pending' };
        });
        return {
            dir: this.dir(), connected: this.connected, server: this.server, accepted: this.accepted,
            syncing: this.accepted && this.lastSentSeq > -1 && (!res || (typeof res.seq === 'number' && res.seq < this.lastSentSeq)),
            items, limits: this.limits,
        };
    }

    /** 이름 목록(새 스킬 이름 중복 검사용). */
    localNames(): string[] {
        return this.local.map((s) => s.name);
    }

    currentLimits(): SkillLimits {
        return this.limits;
    }

    private _emit(): void {
        const v = this.view();
        for (const cb of this.listeners) {
            try { cb(v); } catch (e) { this.log(`내 스킬 상태 알림 실패: ${e instanceof Error ? e.message : String(e)}`); }
        }
    }
}
