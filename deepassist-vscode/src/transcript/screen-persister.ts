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
 * - **쓸 곳이 없으면 직렬화하지 않는다**(`canSave`) — 기능이 꺼져 있거나 활성 대화가 없으면 CPU 비용도 0이다.
 * - 저장은 받은 함수(`save`)가 한다 — 세션 기록 큐에 넣어 새로고침의 삭제와 순서를 지킨다.
 *
 * ⚠ `vscode`를 import하지 않는다 — 확장 호스트 없이 테스트한다.
 */
export interface ScreenSource {
    revisions(): { history: number; open: number };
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
}

export class ScreenPersister {
    private timer: ReturnType<typeof setTimeout> | null = null;
    private dueAt = 0;
    private saved = { history: 0, open: 0 };
    private saving: Promise<void> = Promise.resolve();
    private disposed = false;

    constructor(private readonly deps: ScreenPersisterDeps) {}

    /** 버퍼가 바뀌었다. */
    schedule(): void {
        if (this.disposed) return;
        const rev = this.deps.source.revisions();
        const delay = rev.history !== this.saved.history
            ? this.deps.historyDelayMs ?? 2000
            : this.deps.openDelayMs ?? 15000;
        const due = Date.now() + delay;
        if (this.timer && due >= this.dueAt) return;          // 이미 그보다 이르게 잡혀 있다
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
            // 쓸 곳이 없으면 직렬화도 하지 않는다 — 단 **저장한 것으로 치지 않는다**. 대화 생성이 큐에 있는 동안의
            // 변경을 저장한 것으로 치면 끝난 턴 파일이 영영 쓰이지 않았다(2026-10-11, 재시작 테스트가 잡았다).
            if (!this.deps.canSave()) return;
            this.saved = { ...rev };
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
