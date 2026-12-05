/**
 * 턴마다 에이전트가 고친 파일의 "고치기 전"과 "고친 후" — 수정 파일 카드의 되돌리기가 쓴다(ADR-0019).
 *
 * **규칙은 하나다.** 지금 파일이 그 턴의 "고친 후"와 같으면 바로 되돌리고, 다르면 확장이 묻는다(`chat-session.ts`). v1.4.0까지는 파일마다
 * **세션에서 처음 본 내용 하나**만 기억하고 현재 파일과 대조하지 않아, 카드 하나의 되돌리기가 앞 턴의 수정 · 사용자가 쓴 줄 · 이전 대화 ·
 * 다른 탭의 수정까지 지웠다(2026-11-29 실제 VSCode 실측).
 *
 * - **묶음(set)** = 턴 하나가 고친 파일들. 턴이 끝날 때 `take()`가 id를 매겨 내보내고 카드가 그 id를 든다. id는 이 확장 호스트에서만 유효하다 —
 *   창을 다시 로드하면 사라지고 카드의 버튼은 비활성이 된다(원본을 디스크에 남기지 않는다).
 * - 같은 턴이 같은 파일을 여러 번 고치면 `before`는 처음 것, `after`는 마지막 것이다. 그 사이 파일이 우리 모르게 바뀌었으면 `mixed`로 적고
 *   되돌릴 때 언제나 묻는다.
 * - `before`: 바이트 · `null`(파일이 없었다 — 되돌리면 지운다) · `undefined`(읽지 못했다 — 되돌릴 수 없다). 빈 파일은 빈 바이트이지 `null`이 아니다.
 * - 메모리 상한(탭마다 256MB)을 넘으면 오래된 묶음부터 버리고 `onEvict`로 알린다(카드가 비활성이 되고 이유를 보인다). 마지막 묶음은 버리지 않는다.
 *
 * ⚠ `vscode`를 import하지 말 것 — 순수 모듈이다. 파일 쓰기와 확인은 호출자 몫이다.
 * ⚠ 서브에이전트의 병렬 수정도 같은 턴의 묶음에 들어간다 — 호출자를 구분하지 않는다(서버 불변식 "멀티 에이전트").
 */

import { randomUUID } from 'crypto';

export interface FileChange {
    before: Buffer | null | undefined;
    after: Buffer;
    /** 이 턴에 이 파일을 고친 횟수. 둘 이상이면 카드의 diff를 여기서 만든다(서버는 마지막 수정의 diff만 안다). */
    edits: number;
    mixed: boolean;
    reverted: boolean;
    /** 되돌린 직후의 디스크 내용 — 되돌리기 취소가 그 뒤의 변경을 알아보는 기준. */
    revertedTo?: Buffer | null;
    /** 되돌리기 직전의 내용 — 되돌리기 취소가 되살린다. */
    undo?: Buffer | null;
}

export interface TurnChangeSet {
    set: string;
    files: Map<string, FileChange>;
}

const DEFAULT_MAX_BYTES = 256 * 1024 * 1024;

function sizeOf(c: FileChange): number {
    return (c.before?.length || 0) + c.after.length + (c.undo?.length || 0);
}

export class TurnChanges {
    private current: Map<string, FileChange> = new Map();
    private sets: Map<string, Map<string, FileChange>> = new Map();
    private readonly nonce = randomUUID().slice(0, 8);
    private seq = 0;

    constructor(private readonly onEvict: () => void = () => {}, private readonly maxBytes = DEFAULT_MAX_BYTES) {}

    /** 도구가 파일을 고쳤다(쓰기에 성공한 뒤). */
    note(path: string, before: Buffer | null | undefined, after: Buffer): void {
        const prev = this.current.get(path);
        if (!prev) {
            this.current.set(path, { before, after, edits: 1, mixed: false, reverted: false });
            return;
        }
        if (!before || !before.equals(prev.after)) prev.mixed = true;
        prev.after = after;
        prev.edits += 1;
    }

    /** 이 턴의 묶음을 닫는다. 고친 파일이 없으면 null. */
    take(): TurnChangeSet | null {
        if (this.current.size === 0) return null;
        const set = `${this.nonce}-${++this.seq}`;
        const files = this.current;
        this.current = new Map();
        this.sets.set(set, files);
        this.evict();
        return { set, files };
    }

    get(set: string, path: string): FileChange | undefined {
        return this.sets.get(set)?.get(path);
    }

    /** 다른 묶음에서 되돌린 채로 남아 있는가. */
    revertedElsewhere(set: string, path: string): boolean {
        for (const [id, files] of this.sets) {
            if (id !== set && files.get(path)?.reverted) return true;
        }
        return false;
    }

    alive(): string[] {
        return Array.from(this.sets.keys());
    }

    /** 새 대화 · 대화 전환 — 화면에서 카드가 사라지므로 함께 버린다. */
    clear(): void {
        this.current = new Map();
        this.sets.clear();
    }

    private evict(): void {
        let total = 0;
        for (const files of this.sets.values()) for (const c of files.values()) total += sizeOf(c);
        let dropped = false;
        for (const [id, files] of this.sets) {
            if (total <= this.maxBytes || this.sets.size <= 1) break;
            for (const c of files.values()) total -= sizeOf(c);
            this.sets.delete(id);
            dropped = true;
        }
        if (dropped) this.onEvict();
    }
}
