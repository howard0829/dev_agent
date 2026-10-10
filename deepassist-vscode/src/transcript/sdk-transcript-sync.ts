/**
 * 세션 기록 동기화의 클라 쪽 — 대화의 생애주기·확인응답·맥락 초기화 안내.
 *
 * 설계: docs/design/client-owned-transcript.html §08 (Phase 1: 동기화. 복원은 Phase 2).
 *
 * - 서버가 보낸 `sdk_transcript_append`를 저장소에 쓰고 확인응답을 돌려준다.
 * - `user_message`에 실을 턴 번호(`client_turn`)를 매긴다 — **실제로 전송된 메시지에만**.
 *   `busy`로 거절되면 서버가 번호를 되돌려 주고, 그 번호를 무효로 한다(설계 §18 L2).
 * - 재접속(`session_init`)은 새 서버 세션이다. 복원이 없는 지금은 모델이 이전 대화를 모른다 —
 *   보낸 턴이 있던 대화였으면 **채팅에 그 사실을 남긴다**(설계 §08 어긋남 안내 셋째 경우). 대화당
 *   한 번이다: 그 대화를 닫으므로 다음 재접속에서는 다시 띄우지 않는다.
 * - 새로고침한 대화는 즉시 지운다(D16, `onRefresh` 정책 하나로 모았다 — 목록 UI가 생기면 바꾼다).
 *
 * ⚠ `vscode`를 import하지 않는다 — 의존을 주입받아 확장 호스트 없이 테스트한다.
 * ⚠ 저장소 작업은 **큐 하나로 세운다.** 확인응답 순서·대화 생성·정리가 서로 앞지르지 않게.
 */
import { AckPayload, AppendPayload, CommitPayload, SdkTranscriptStore } from './sdk-transcript-store';

export const TRANSCRIPT_PROTOCOL_VERSION = 1;
export const CONTEXT_RESET_CODE = 'context_reset';
export const CONTEXT_RESET_MESSAGE =
    '연결이 새로 맺어져 이전 대화의 맥락이 초기화됐습니다. 모델은 이 메시지부터 새 대화로 처리합니다 — '
    + '이어서 하려면 필요한 내용을 다시 알려 주세요.';

/** 새로고침한 대화를 어떻게 할 것인가(D16). 목록 UI(Phase 4)가 생기면 'keep'을 연다. */
export type RefreshPolicy = 'delete' | 'keep';

export interface TranscriptSettings {
    enabled: boolean;
    retentionDays: number;
    maxTotalMb: number;
}

export interface TranscriptSyncDeps {
    store: SdkTranscriptStore;
    /** `sdk_transcript_ack` 전송. 실패해도 예외를 내지 않는다(서버가 시간 초과로 다시 보낸다). */
    sendAck(id: string, ack: AckPayload): void;
    /** 채팅(버퍼 + webview)에 메시지를 넣는다 — 어긋남 안내용. */
    postToChat(msg: { type: string; payload: Record<string, unknown> }): void;
    log(message: string): void;
    settings(): TranscriptSettings;
    serverUrl: string;
    workspace(): string;
    clientVersion: string;
    onRefresh?: RefreshPolicy;
}

interface Conversation {
    /** 디스크 대화 id. null이면 메모리에서만 센다(기능 꺼짐·서버 미지원) — 안내 판단에는 쓴다. */
    id: string | null;
    turnsSent: number;
}

export class SdkTranscriptSync {
    private conv: Conversation | null = null;
    private serverSync = false;
    private queue: Promise<unknown> = Promise.resolve();

    constructor(private readonly deps: TranscriptSyncDeps) {}

    /** `workspace_metadata.transcript` — 사용자가 껐으면 키를 넣지 않는다(서버는 광고를 본 뒤에만 보낸다). */
    metadataFields(): { sync: number } | undefined {
        return this.deps.settings().enabled ? { sync: TRANSCRIPT_PROTOCOL_VERSION } : undefined;
    }

    /** 대기 중인 저장소 작업이 모두 끝날 때까지(테스트·종료용). */
    whenIdle(): Promise<unknown> {
        return this.queue;
    }

    // ── 핸드셰이크 · 재접속 ──
    onSessionInit(payload: any): void {
        const caps = payload && payload.transcript;
        this.serverSync = !!caps && Number.isInteger(caps.sync) && caps.sync >= TRANSCRIPT_PROTOCOL_VERSION;
        const prev = this.conv;
        if (!prev) return;
        // 새 서버 세션은 이전 대화를 모른다(Phase 1 — 복원 없음). 그 대화는 여기서 닫는다.
        this.conv = null;
        this.closeOnDisk(prev, 'reconnected');
        if (prev.turnsSent > 0) {
            this.deps.postToChat({
                type: 'error',
                payload: { code: CONTEXT_RESET_CODE, message: CONTEXT_RESET_MESSAGE },
            });
            this.deps.log(`세션 기록 — 재접속으로 이전 대화(${prev.turnsSent}턴)의 맥락이 초기화됨`);
        }
    }

    // ── 턴 번호 ──
    /** 이번 메시지에 실을 턴 번호. 대화가 없으면 만든다. 전송에 성공했을 때만 `confirmSent`로 확정. */
    nextTurn(): number {
        if (!this.conv) this.conv = this.startConversation();
        return this.conv.turnsSent + 1;
    }

    confirmSent(turn: number): void {
        const c = this.conv;
        if (!c || turn !== c.turnsSent + 1) return;
        c.turnsSent = turn;
        this.persist(c, { turns_sent: turn });
    }

    /** 서버 `error`. `busy` 거절은 그 턴 번호를 되돌린다(설계 §18 L2). */
    onError(payload: any): void {
        const c = this.conv;
        if (!c || !payload || payload.code !== 'busy') return;
        if (payload.client_turn === c.turnsSent && c.turnsSent > 0) {
            c.turnsSent -= 1;
            this.persist(c, { turns_sent: c.turnsSent });
        }
    }

    // ── 서버 → 클라 ──
    onAppend(payload: AppendPayload): void {
        const id = String((payload && payload.id) || '');
        const c = this.conv;
        this.enqueue(async () => {
            let ack: AckPayload;
            if (!c || !c.id || !this.deps.settings().enabled) {
                ack = { ok: false, synced_offset: 0, reason: 'disabled' };
            } else {
                ack = await this.deps.store.append(c.id, payload);
                if (!ack.ok && ack.reason !== 'gap') {
                    this.deps.log(`세션 기록 — 저장 거절(${ack.reason}) 세션 ${payload?.session_id || '-'}`);
                }
            }
            this.deps.sendAck(id, ack);
        });
    }

    onCommit(payload: CommitPayload): void {
        const c = this.conv;
        if (!c) return;
        // id는 큐 안에서 읽는다 — 대화 생성이 아직 큐에 있을 수 있다.
        this.enqueue(async () => { if (c.id) await this.deps.store.commit(c.id, payload); });
    }

    // ── 사용자 조작 · 정리 ──
    /** 새로고침 — 대화를 비웠다. 기본 정책은 즉시 삭제(D16). */
    onRefresh(): void {
        const c = this.conv;
        this.conv = null;
        if (!c) return;
        const policy = this.deps.onRefresh || 'delete';
        // id는 큐 안에서 읽는다 — 대화 생성이 아직 큐에 있을 수 있다.
        this.enqueue(async () => {
            if (!c.id) return;
            if (policy === 'delete') await this.deps.store.remove(c.id);
            else await this.deps.store.update(c.id, { state: 'closed', closed_reason: 'refreshed' });
        });
    }

    /** 보존 정책 실행(확장 기동 시와 주기적으로). 지금 쓰는 대화가 지워졌으면 메모리만 남긴다. */
    prune(): Promise<unknown> {
        return this.enqueue(async () => {
            const s = this.deps.settings();
            const removed = await this.deps.store.prune(s.retentionDays, s.maxTotalMb);
            if (removed.length) {
                this.deps.log(`세션 기록 — 보존 기간·총량 정리로 대화 ${removed.length}개 삭제`);
                if (this.conv?.id && removed.includes(this.conv.id)) this.conv.id = null;
            }
        });
    }

    /** "저장된 대화 기록 모두 삭제" 명령. */
    deleteAll(): Promise<number> {
        const p = this.enqueue(() => this.deps.store.removeAll());
        if (this.conv) this.conv.id = null;
        return p as Promise<number>;
    }

    // ── 내부 ──
    private startConversation(): Conversation {
        const conv: Conversation = { id: null, turnsSent: 0 };
        if (this.deps.settings().enabled && this.serverSync) {
            // 생성은 큐에 넣는다 — 서버의 첫 append는 이 뒤에 처리된다(같은 큐).
            this.enqueue(async () => {
                const meta = await this.deps.store.create(
                    this.deps.serverUrl, this.deps.workspace(), this.deps.clientVersion);
                // 그사이 닫혔어도 id는 붙인다 — 뒤따라 큐에 들어간 닫기·삭제가 이 id로 처리한다.
                conv.id = meta.conversation_id;
            });
        }
        return conv;
    }

    /** meta 갱신. 대화 생성이 큐에 남아 있을 수 있으므로 id를 큐 안에서 읽는다. */
    private persist(c: Conversation, patch: Record<string, unknown>): void {
        this.enqueue(async () => { if (c.id) await this.deps.store.update(c.id, patch as any); });
    }

    private closeOnDisk(c: Conversation, reason: string): void {
        // id는 큐 안에서 정해질 수 있으므로 큐 안에서 읽는다.
        this.enqueue(async () => {
            if (c.id) await this.deps.store.update(c.id, { state: 'closed', closed_reason: reason });
        });
    }

    private enqueue<T>(fn: () => Promise<T>): Promise<T | undefined> {
        const next = this.queue.then(fn).catch((e) => {
            this.deps.log(`세션 기록 저장소 오류: ${e?.message || e}`);
            return undefined;
        });
        this.queue = next;
        return next;
    }
}
