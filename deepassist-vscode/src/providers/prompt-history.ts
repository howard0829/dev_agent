/**
 * 입력창 이전 지시 기록(↑↓ 불러오기).
 *
 * 사용자가 보낸 지시를 워크스페이스 단위로 최근 `PROMPT_HISTORY_MAX`개까지 남긴다. 저장소는 확장의
 * `workspaceState`다 — webview의 `getState()`는 채팅 탭을 닫으면 사라지고, 대화 기록에서 뽑으면 "새 대화" 뒤에
 * 사라진다. Claude Code의 프로젝트별 입력 기록과 같은 수명을 갖게 하려고 확장이 소유한다.
 *
 * 기록 규칙: 앞뒤 공백을 걷은 본문이 비고 스킬도 없으면 남기지 않는다 · 직전 항목과 같으면 남기지 않는다 ·
 * 상한을 넘으면 오래된 것부터 버린다. 무엇을 기록하는지(자동 이어가기·다시 보내기 제외)는 호출자
 * (`ChatController`)가 정한다. 탐색 키 규칙은 webview(`webview/chat/main.js` 입력 기록 절)가 갖는다.
 *
 * ⚠ 원문이 VSCode 로컬 상태 DB에 평문으로 남는다 — 사용자 PC 밖으로는 나가지 않는다.
 */

/** 항목 수 상한. webview는 받은 목록을 그대로 쓰므로 이 값 하나가 SSOT다. */
export const PROMPT_HISTORY_MAX = 50;

/** `workspaceState` 키. */
export const PROMPT_HISTORY_KEY = 'gtas.promptHistory';

export interface PromptHistoryEntry {
    text: string;
    skill?: string;
}

/** `vscode.Memento`의 쓰는 부분만 — 테스트가 객체 하나로 대신한다. */
export interface PromptHistoryStore {
    get<T>(key: string): T | undefined;
    update(key: string, value: unknown): Thenable<void> | Promise<void> | void;
}

function isEntry(v: any): v is PromptHistoryEntry {
    return !!v && typeof v === 'object' && typeof v.text === 'string'
        && (v.skill === undefined || typeof v.skill === 'string');
}

export class PromptHistory {
    private listeners: Set<() => void> = new Set();

    constructor(private store: PromptHistoryStore) {}

    /** 목록이 바뀔 때마다 — 창의 모든 대화 탭이 같은 목록을 본다(한 탭에서 보낸 지시가 다른 열린 탭의 ↑에도 나온다). @returns 해제 */
    onChange(fn: () => void): () => void {
        this.listeners.add(fn);
        return () => { this.listeners.delete(fn); };
    }

    /** 오래된 것 → 최근 순. 저장값이 깨져 있으면 형식에 맞는 항목만 상한까지. */
    list(): PromptHistoryEntry[] {
        const raw = this.store.get<unknown>(PROMPT_HISTORY_KEY);
        if (!Array.isArray(raw)) return [];
        return raw.filter(isEntry).slice(-PROMPT_HISTORY_MAX)
            .map((e) => (e.skill ? { text: e.text, skill: e.skill } : { text: e.text }));
    }

    /** @returns 목록이 바뀌었는가 */
    add(text: string, skill?: string): boolean {
        const t = String(text || '').trim();
        const s = typeof skill === 'string' && skill ? skill : undefined;
        if (!t && !s) return false;
        const items = this.list();
        const last = items[items.length - 1];
        if (last && last.text === t && last.skill === s) return false;
        items.push(s ? { text: t, skill: s } : { text: t });
        void this.store.update(PROMPT_HISTORY_KEY, items.slice(-PROMPT_HISTORY_MAX));
        for (const fn of Array.from(this.listeners)) fn();
        return true;
    }
}
