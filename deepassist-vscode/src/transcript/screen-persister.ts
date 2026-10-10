/**
 * 화면 사본(`TranscriptBuffer`)을 디스크에 남긴다 — VSCode를 다시 열어도 대화가 화면에 돌아오게(Phase 3).
 *
 * 설계: docs/design/client-owned-transcript.html §24.
 *
 * - **디바운스가 아니라 스로틀**이다. 첫 변경에서 `delayMs` 뒤 저장을 예약하고, 그 사이의 변경은 표시만 한다.
 *   디바운스(변경마다 타이머 재설정)면 스트리밍이 이어지는 긴 답변 동안 한 번도 저장하지 않는다.
 * - 저장은 받은 함수(`save`)가 한다 — 세션 기록 큐에 넣어 새로고침의 삭제와 순서를 지킨다.
 * - `flush()`는 예약을 당겨 지금 저장한다(확장 종료 시).
 *
 * ⚠ `vscode`를 import하지 않는다 — 확장 호스트 없이 테스트한다.
 */
export interface ScreenPersisterDeps {
    exportState(): unknown;
    save(state: unknown): Promise<unknown>;
    log(message: string): void;
    delayMs?: number;
}

export class ScreenPersister {
    private timer: ReturnType<typeof setTimeout> | null = null;
    private dirty = false;
    private saving: Promise<void> = Promise.resolve();
    private disposed = false;

    constructor(private readonly deps: ScreenPersisterDeps) {}

    /** 버퍼가 바뀌었다. */
    schedule(): void {
        if (this.disposed) return;
        this.dirty = true;
        if (this.timer) return;
        this.timer = setTimeout(() => {
            this.timer = null;
            void this.flush();
        }, this.deps.delayMs ?? 3000);
    }

    /** 바뀐 것이 있으면 지금 저장한다. 앞의 저장이 끝난 뒤에 돈다. */
    flush(): Promise<void> {
        if (this.timer) {
            clearTimeout(this.timer);
            this.timer = null;
        }
        this.saving = this.saving.then(async () => {
            if (!this.dirty) return;
            this.dirty = false;
            try {
                await this.deps.save(this.deps.exportState());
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
