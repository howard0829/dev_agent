/**
 * 화면 사본(`TranscriptBuffer`)을 디스크에 남긴다 — VSCode를 다시 열어도 대화가 화면에 돌아오게(Phase 3).
 *
 * 설계: docs/design/client-owned-transcript.html §24 · §25.
 *
 * - **끝난 턴과 열린 턴을 따로 쓴다.** 끝난 턴(최대 수 MB)은 바뀔 때만 — 턴이 닫히거나 축출될 때 — 쓰고,
 *   열린 턴만 턴 도중에 주기적으로 쓴다. 통째로 3초마다 다시 쓰면 긴 턴 하나에 수백 MB를 썼다(2026-10-11 검증).
 * - **디바운스가 아니라 스로틀**이다. 첫 변경에서 저장을 예약하고 그 사이의 변경은 표시만 한다 — 디바운스면
 *   스트리밍이 이어지는 동안 한 번도 쓰지 않는다. 끝난 턴이 바뀌면 짧게(`historyDelayMs`), 열린 턴만 바뀌면
 *   길게(`openDelayMs`) 기다린다.
 * - **턴을 열면 곧바로 쓴다**(`turnOpenDelayMs`). 주기만 기다리면 보낸 지 15초 안의 강제 종료에 방금 보낸 질문이 화면에서 사라졌다
 *   (2026-11-29 실측). 그 턴의 그 뒤 변화는 주기대로다. 쓸 곳이 아직 없었으면(첫 턴 — 활성 대화는 서버가 알릴 때 생긴다) 생긴 뒤 첫 변화에 쓴다.
 * - **쓸 곳이 없으면 직렬화하지 않는다**(`canSave`) — 기능이 꺼져 있거나 활성 대화가 없으면 CPU 비용도 0이다.
 * - 저장은 받은 함수(`save`)가 한다 — 세션 기록 큐에 넣어 새로고침의 삭제와 순서를 지킨다.
 *
 * ⚠ `vscode`를 import하지 않는다 — 확장 호스트 없이 테스트한다.
 */
export interface ScreenSource {
    revisions(): { history: number; open: number };
    /** 열린 턴의 번호(없으면 0). 없으면 턴을 연 순간의 저장을 하지 않는다. */
    openTurnId?(): number;
    exportHistory(): unknown;
    exportOpen(): unknown | null;
}

export interface ScreenPersisterDeps {
    source: ScreenSource;
    canSave(): boolean;
    save(part: { history?: unknown; open?: unknown | null }): Promise<unknown>;
    log(message: string): void;
    historyDelayMs?: number;
    openDelayMs?: number;
    turnOpenDelayMs?: number;
}

export class ScreenPersister {
    private timer: ReturnType<typeof setTimeout> | null = null;
    private dueAt = 0;
    private saved = { history: 0, open: 0 };
    private saving: Promise<void> = Promise.resolve();
    private disposed = false;
    /** 마지막으로 저장한 열린 턴 — 다르면 방금 연 턴이다. */
    private savedTurn = 0;

    constructor(private readonly deps: ScreenPersisterDeps) {}

    /** 버퍼가 바뀌었다. */
    schedule(): void {
        if (this.disposed) return;
        const rev = this.deps.source.revisions();
        const turn = this.deps.source.openTurnId?.() || 0;
        const opened = turn !== 0 && turn !== this.savedTurn;
        const delay = opened ? this.deps.turnOpenDelayMs ?? 250
            : rev.history !== this.saved.history
            ? this.deps.historyDelayMs ?? 2000
            : this.deps.openDelayMs ?? 15000;
        const due = Date.now() + delay;
        if (this.timer && due >= this.dueAt) return;
        if (this.timer) clearTimeout(this.timer);
        this.dueAt = due;
        this.timer = setTimeout(() => {
            this.timer = null;
            void this.flush();
        }, delay);
    }

    /** 바뀐 것이 있으면 지금 저장한다. 앞의 저장이 끝난 뒤에 돈다. */
    flush(): Promise<void> {
        if (this.timer) {
            clearTimeout(this.timer);
            this.timer = null;
        }
        this.saving = this.saving.then(async () => {
            const rev = this.deps.source.revisions();
            const part: { history?: unknown; open?: unknown | null } = {};
            const historyDirty = rev.history !== this.saved.history;
            const openDirty = rev.open !== this.saved.open;
            if (!historyDirty && !openDirty) return;
            if (!this.deps.canSave()) return;
            this.saved = { ...rev };
            this.savedTurn = this.deps.source.openTurnId?.() || 0;
            if (historyDirty) part.history = this.deps.source.exportHistory();
            if (openDirty || historyDirty) part.open = this.deps.source.exportOpen();
            try {
                await this.deps.save(part);
            } catch (e: any) {
                this.deps.log(`화면 사본 저장 실패: ${e?.message || e}`);
            }
        });
        return this.saving;
    }

    /** 종료 — 남은 것을 저장하고 더 받지 않는다. */
    async dispose(): Promise<void> {
        await this.flush();
        this.disposed = true;
    }
}
