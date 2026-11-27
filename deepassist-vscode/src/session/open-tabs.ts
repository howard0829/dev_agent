/**
 * 열린 대화 탭 목록 — 재시작 뒤 탭을 되살리는 데 쓴다(docs/design/multi-session-tabs.html §07).
 *
 * ```
 * workspaceState["gtas.chat.openTabs"] = { v: 1, tabs: [ { key: "<탭 uuid>", conversation: "<대화 id>" | null, detached: false }, … ] }
 * ```
 * - 탭 키는 세션을 만들 때 정한다. webview가 `tab_info`로 받아 자기 상태에 넣으면 VSCode가 복원한 탭을 넘겨줄 때 그 키가 돌아온다.
 * - 포인터 칸: 세션마다 자기 항목의 `conversation`을 `SdkTranscriptSync`의 `pointer`로 쓴다(M8 — 그 클래스는 고치지 않는다).
 * - 이관: 새 키가 없고 옛 키(`gtas.transcript.activeConversation`)가 있으면 항목 하나로 옮긴다. **첫 항목의 대화는 옛 키에도 계속 쓴다**
 *   (구버전 vsix로 되돌려도 그 대화는 이어진다).
 * - 되돌렸다가 다시 올린 경우: 저장할 때마다 옛 키를 첫 항목에 맞추므로, 읽을 때 옛 키가 첫 항목과 다르면 그 사이 구버전이 쓴 것이다.
 *   그 대화를 첫 항목으로 삼는다(아니면 구버전에서 이어 쓰던 대화 대신 그 전의 대화를 되찾고, 저장이 옛 키마저 덮는다). 다른 항목이 이미
 *   그 대화를 쥐고 있으면 건드리지 않는다(한 대화를 두 탭이 되찾게 하지 않는다).
 * - 손상된 값은 빈 목록이다(기동을 막지 않는다).
 *
 * ⚠ `vscode`를 import하지 않는다 — node에서 그대로 테스트한다(`test/open-tabs.test.js`).
 */

export const OPEN_TABS_KEY = 'gtas.chat.openTabs';
export const LEGACY_POINTER_KEY = 'gtas.transcript.activeConversation';

export interface OpenTabEntry {
    key: string;
    conversation: string | null;
    /** 탭을 닫았지만 세션이 살아 있다(분리). 재시작은 이런 세션을 모두 끝낸다. */
    detached: boolean;
}

/** `workspaceState`의 면(`vscode.Memento`의 부분집합). */
export interface KeyValue {
    get<T>(key: string): T | undefined;
    update(key: string, value: unknown): unknown;
}

const KEY_RE = /^[A-Za-z0-9_-]{1,64}$/;
const MAX_ENTRIES = 32;

/** 저장된 값을 검사한다 — 형식이 어긋나면 빈 목록(손상된 값으로 기동이 막히지 않게). 키 중복은 앞의 것만 남긴다. */
export function parseOpenTabs(raw: unknown): OpenTabEntry[] {
    if (!raw || typeof raw !== 'object') return [];
    const r = raw as { v?: unknown; tabs?: unknown };
    if (r.v !== 1 || !Array.isArray(r.tabs)) return [];
    const out: OpenTabEntry[] = [];
    const seen = new Set<string>();
    for (const t of r.tabs.slice(0, MAX_ENTRIES)) {
        if (!t || typeof t !== 'object') continue;
        const e = t as { key?: unknown; conversation?: unknown; detached?: unknown };
        if (typeof e.key !== 'string' || !KEY_RE.test(e.key) || seen.has(e.key)) continue;
        seen.add(e.key);
        out.push({
            key: e.key,
            conversation: typeof e.conversation === 'string' && e.conversation ? e.conversation : null,
            detached: e.detached === true,
        });
    }
    return out;
}

export class OpenTabs {
    private entries: OpenTabEntry[] = [];

    constructor(private readonly kv: KeyValue, private readonly newKey: () => string) {}

    /**
     * 저장된 목록을 읽는다(기동 때 한 번). 새 키가 없으면 옛 포인터를 항목 하나로 옮긴다. 이관한 결과는 바로 저장한다.
     * @returns 읽은 항목의 복사본
     */
    load(): OpenTabEntry[] {
        const raw = this.kv.get<unknown>(OPEN_TABS_KEY);
        if (raw === undefined) {
            const legacy = this.kv.get<string>(LEGACY_POINTER_KEY);
            this.entries = legacy ? [{ key: this.newKey(), conversation: legacy, detached: false }] : [];
            if (legacy) this.save();
        } else {
            this.entries = parseOpenTabs(raw);
            const legacy = this.kv.get<string>(LEGACY_POINTER_KEY);
            if (legacy && !this.entries.some((e) => e.conversation === legacy)) {
                if (this.entries.length) this.entries[0] = { ...this.entries[0], conversation: legacy, detached: false };
                else this.entries = [{ key: this.newKey(), conversation: legacy, detached: false }];
                this.save();
            }
        }
        return this.list();
    }

    list(): OpenTabEntry[] {
        return this.entries.map((e) => ({ ...e }));
    }

    has(key: string): boolean {
        return this.entries.some((e) => e.key === key);
    }

    /** 항목을 더한다(이미 있으면 그대로). */
    add(key: string, conversation: string | null = null): void {
        if (!this.has(key)) this.entries.push({ key, conversation, detached: false });
        this.save();
    }

    remove(key: string): void {
        const before = this.entries.length;
        this.entries = this.entries.filter((e) => e.key !== key);
        if (this.entries.length !== before) this.save();
    }

    /** 목록을 이 키들만 남긴다(순서도 이대로) — 기동 때 되찾지 못한 항목을 버린다. */
    retain(keys: string[]): void {
        const by = new Map(this.entries.map((e) => [e.key, e]));
        this.entries = keys.map((k) => by.get(k) || { key: k, conversation: null, detached: false });
        this.save();
    }

    setDetached(key: string, detached: boolean): void {
        const e = this.entries.find((x) => x.key === key);
        if (!e || e.detached === detached) return;
        e.detached = detached;
        this.save();
    }

    /** 이 탭의 포인터 칸(`SdkTranscriptSync.deps.pointer`). */
    pointer(key: string): { get(): string | undefined; set(id: string | undefined): void } {
        return {
            get: () => this.entries.find((e) => e.key === key)?.conversation || undefined,
            set: (id) => {
                const e = this.entries.find((x) => x.key === key);
                if (!e) return;
                const next = id || null;
                if (e.conversation === next) return;
                e.conversation = next;
                this.save();
            },
        };
    }

    /** 저장 — 첫 항목의 대화를 옛 키에도 쓴다(구버전 vsix 호환). */
    private save(): void {
        void this.kv.update(OPEN_TABS_KEY, { v: 1, tabs: this.list() });
        const first = this.entries[0]?.conversation || undefined;
        if (this.kv.get<string>(LEGACY_POINTER_KEY) !== first) void this.kv.update(LEGACY_POINTER_KEY, first);
    }
}
