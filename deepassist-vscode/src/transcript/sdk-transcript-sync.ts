/**
 * 세션 기록의 클라 쪽 — 대화의 생애주기 · 확인응답 · 복원 · 자동 이어가기 · 어긋남 안내.
 *
 * 설계: docs/design/client-owned-transcript.html §08 (Phase 1 동기화 · Phase 2 복원 · D14·D15·D16·D17).
 *
 * - 서버가 보낸 `sdk_transcript_append`를 저장소에 쓰고 확인응답을 돌려준다.
 * - `user_message`에 실을 턴 번호(`client_turn`)를 매긴다 — **실제로 전송된 메시지에만**.
 *   `busy`로 거절되면 서버가 번호를 되돌려 주고, 그 번호를 무효로 한다(설계 §18 L2).
 * - **재접속하면 사용자 조작 없이 복원한다**(G2). 복원하는 동안 webview는 전송을 막는다(D15).
 *   복원한 기록이 중단된 턴을 포함하고 안전장치(D17)를 모두 통과하면 이어가기 메시지를 **자동으로**
 *   보낸다(D14). 하나라도 걸리면 이유와 함께 제안만 띄운다.
 * - 복원할 수 없으면 이전 대화를 닫고 **채팅에 그 사실을 남긴다**(설계 §08 어긋남 안내). 복원 실패·일부만
 *   복원·퇴거는 언제나 카드다. 기능 미지원(구버전 서버·꺼짐)만 같은 화면 사본에 카드 한 번, 그 뒤는 상태
 *   표시줄로 낮춘다(§18 R3 — 지금도 일어나는 일이라 끊김이 잦은 망에서 쌓인다).
 * - 복원 결과를 기다리는 중에 끊기면 대화를 닫지 않는다 — 다음 재접속이 같은 기록으로 다시 복원한다.
 * - 다른 연결이 이 대화를 이어받으면(close 4409) 복원하지 않고 닫는다.
 * - 새로고침한 대화는 즉시 지운다(D16, `onRefresh` 정책 하나로 모았다 — 설정으로 보관할 수 있다, Phase 4).
 * - **저장된 대화 목록에서 골라 이어간다**(Phase 4, 설계 §27). 전환은 재시작 후 이어가기와 같은 길이다 — 고른 대화를
 *   활성 대화로 쥐고(잠금·포인터) 화면 사본을 바꾼 뒤, 서버 세션을 새로 맺어 Phase 2 복원으로 맥락을 되살린다.
 * - **VSCode를 다시 열어도 이어간다**(Phase 3, 설계 §24). 활성 대화를 워크스페이스 포인터로 기억하고 기동 때
 *   되찾는다(`adopt`) — 화면 사본도 함께. 같은 대화를 두 창이 쥐지 않게 창 간 잠금(lease)을 쥐고 갱신한다.
 *   재시작으로 끊긴 턴은 자동으로 이어가지 않는다(사용자가 창을 닫은 것이다 — D17 ①).
 *
 * ⚠ `vscode`를 import하지 않는다 — 의존을 주입받아 확장 호스트 없이 테스트한다.
 * ⚠ 저장소 작업은 **큐 하나로 세운다.** 확인응답 순서·대화 생성·복원·정리가 서로 앞지르지 않게.
 */
import { randomUUID } from 'crypto';
import {
    AckPayload, AppendPayload, CommitPayload, ConversationMeta, SdkTranscriptStore, UUID_RE,
} from './sdk-transcript-store';

export const TRANSCRIPT_PROTOCOL_VERSION = 1;
export const CONTEXT_RESET_CODE = 'context_reset';
export const RESTORE_FAILED_CODE = 'context_restore_failed';
export const PARTIAL_RESTORE_CODE = 'context_partial_restore';
export const CONTEXT_RESET_MESSAGE =
    '연결이 새로 맺어져 이전 대화의 맥락이 초기화됐습니다. 모델은 이 메시지부터 새 대화로 처리합니다 — '
    + '이어서 하려면 필요한 내용을 다시 알려 주세요.';
export const EVICTED_MESSAGE =
    '다른 창 또는 PC가 이 대화를 이어받았습니다. 이 창에서는 이 메시지부터 새 대화로 처리합니다.';
export const LEASE_TAKEN_MESSAGE =
    '다른 창이 이 대화를 이어받아, 이 창에서는 이 메시지부터 새 대화로 처리합니다.';
export const LEASE_LOST_MESSAGE =
    '다른 창이 이 대화를 이어받았습니다. 이 창은 서버에 다시 연결해 이 메시지부터 새 대화로 처리합니다.';
const DAY_MS = 86_400_000;
export const RESTART_INTERRUPTED_REASON = 'VSCode를 다시 열어 이 턴은 중단되었습니다';
/** 고른 대화에 끝나지 않은 턴이 남아 있었다 — 그 대화가 마지막으로 쓰일 때 끊긴 턴이다(이번 전환 때문이 아니다). */
export const SWITCHED_INTERRUPTED_REASON = '이전에 끝나지 않은 턴입니다';
const RESUMED_RESTART = 'VSCode를 다시 시작했습니다';
const RESUMED_SWITCH = '목록에서 고른 대화입니다';
const TITLE_MAX = 80;

/**
 * 대화 제목 — 첫 사용자 메시지의 첫 줄. 스킬로 시작하면 `/이름 본문`(스킬만 보낸 대화도 제목이 비지 않는다).
 * 목록(meta.title)과 대화 탭 제목(multi-session-tabs.html §08)이 같은 규칙을 쓴다. 80자(`TITLE_MAX`)에서 자른다.
 */
export function conversationTitle(prompt: string, skill = ''): string {
    const lead = skill ? `/${skill.slice(skill.indexOf(':') + 1)}` : '';
    const first = [lead, String(prompt || '').trim().split(/\r?\n/)[0]].filter(Boolean).join(' ');
    return first.length > TITLE_MAX ? first.slice(0, TITLE_MAX - 1) + '…' : first;
}

/** 이름 바꾸기의 입력 정리 — 줄바꿈·연속 공백을 한 칸으로, 80자 상한. 비면 ''. */
export function normalizeTitle(title: unknown): string {
    const t = String(title ?? '').replace(/\s+/g, ' ').trim();
    return t.length > TITLE_MAX ? t.slice(0, TITLE_MAX - 1) + '…' : t;
}

/** 목록 UI의 항목(Phase 4). `resumable`이 거짓이면 `why`가 이유다. */
export interface ConversationItem {
    id: string;
    title: string;
    updatedAt: number;
    turns: number;
    state: 'active' | 'closed';
    current: boolean;
    heldByOther: boolean;
    resumable: boolean;
    why: string;
    /** 보관 표시 — 자동 정리가 지우지 않는다(ADR-0018). */
    kept: boolean;
}
export const CONTINUE_PROMPT = '연결이 끊겨 중단된 작업을 이어서 진행해 줘.';
/**
 * 원인이 연결 끊김이 아닌 이어가기(재시작·목록 전환·원인 미기록)의 문구 — 모델에게 가는 말이므로 원인을 지어내지 않는다.
 * 자동 이어가기는 언제나 끊김이라 CONTINUE_PROMPT 그대로다(실측 S13이 그 문구로 쟀다).
 */
export const RESUME_PROMPT = '중단된 작업을 이어서 진행해 줘.';
/** 자동 이어가기 안전장치(D17 ②·③, 결정 O7·O8). */
export const AUTO_CONTINUE_MAX_GAP_MS = 10 * 60 * 1000;
export const AUTO_CONTINUE_MAX = 2;
/** 복원 결과 대기. 서버가 옛 연결 정리를 최대 `TRANSCRIPT_EVICT_TIMEOUT`(25s) 기다린 뒤 파일을 쓴다. */
const RESTORE_WAIT_MS = 60_000;

const RESTORE_REASON: Record<string, string> = {
    disabled: '서버에서 복원이 꺼져 있습니다',
    late: '이 연결에서 이미 새 대화가 시작됐습니다',
    invalid: '기록 형식이 맞지 않습니다',
    too_large: '기록이 복원 상한보다 큽니다',
    busy: '이전 연결의 정리가 제한 시간 안에 끝나지 않았습니다',
    exists: '서버에 같은 대화의 기록이 남아 있어 주인을 확인할 수 없습니다',
    interrupted: '복원 도중 새 메시지가 보내졌습니다',
    io_error: '서버에서 기록을 쓰지 못했습니다',
    foreign: '다른 사용자의 연결이 이 대화를 쥐고 있습니다',
    timeout: '서버가 제한 시간 안에 응답하지 않았습니다',
    not_sent: '복원 요청을 보내지 못했습니다',
    damaged: '이 PC에 저장된 기록이 손상됐습니다',
    missing: '이 PC에 저장된 기록이 없습니다',
    empty: '서버에서 받아 둔 기록이 아직 없습니다',
    server_changed: '다른 서버에 접속했습니다',
    not_restorable: '서버가 이 대화를 복원할 수 없다고 알렸습니다',
    client_io_error: '이 PC에 기록을 쓰지 못한 적이 있습니다',
    client_error: '이 PC에서 기록을 읽지 못했습니다',
    server_error: '서버에서 복원을 처리하다 오류가 났습니다',
    // 동기화가 멈춘 사유(commit `reason`) — 서버가 그 파일을 더 보내지 않았다.
    line_too_large: '기록에 상한보다 큰 줄이 있어 동기화가 멈췄습니다',
    line_invalid: '기록에 형식이 맞지 않는 줄이 있어 동기화가 멈췄습니다',
    read_error: '서버가 기록을 읽지 못해 동기화가 멈췄습니다',
    client_invalid: '이 PC가 받은 기록 조각을 거절한 적이 있습니다',
    ack_timeout: '확인응답이 늦어 기록 일부가 빠졌습니다',
    gap: '기록이 중간에 끊겼습니다',
    no_file: '서버에서 이 대화의 기록 파일을 찾지 못했습니다',
};
const reasonText = (code: string) => RESTORE_REASON[code] || `알 수 없는 사유: ${code}`;
/**
 * 같은 사본으로 다시 올려도 같은 결과가 나는 복원 실패 사유 — 목록에서 고를 수 없다(P4-3 "복원 가능").
 * 나머지(timeout·busy·io_error·server_error·foreign 등)는 서버·연결 상태에 달린 일시적 실패라 다시 시도하게 둔다.
 * commit의 `restorable`은 서버가 그 시점에 본 값이라 복원 실패를 반영하지 않는다 — 그래서 닫힌 사유를 따로 본다.
 */
const PERMANENT_RESTORE_FAILURES = new Set([
    'invalid', 'too_large', 'damaged', 'missing', 'empty', 'not_restorable', 'client_io_error', 'client_error',
]);
/** 서버가 알려 주지 않았을 때의 복원 상한 — 서버 `TRANSCRIPT_RESTORE_MAX_BYTES` 기본값과 같다. */
const DEFAULT_MAX_RESTORE_BYTES = 32 * 1024 * 1024;

/** 새로고침한 대화를 어떻게 할 것인가(D16). 목록 UI(Phase 4)가 생기면 'keep'을 연다. */
export type RefreshPolicy = 'delete' | 'keep';

export interface TranscriptSettings {
    enabled: boolean;
    retentionDays: number;
    maxTotalMb: number;
    /** 기록 개수 한도 — 보관 표시가 없는 대화 수(ADR-0018). 0이거나 없으면 한도 없음. */
    maxConversations?: number;
    /** 복원 직후 중단된 작업의 자동 이어가기(D17 ⑤). 없으면 켬. */
    autoContinue?: boolean;
}

/** 이어가기 제안(D14). `auto`면 webview가 입력창이 비었을 때 곧바로 보낸다(D17 ④). */
export interface ContinueOffer {
    active: true;
    auto: boolean;
    prompt: string;
    mode: string;
    reason: string;
}

export interface TranscriptSyncDeps {
    store: SdkTranscriptStore;
    /** `sdk_transcript_ack` 전송. 실패해도 예외를 내지 않는다(서버가 시간 초과로 다시 보낸다). */
    sendAck(id: string, ack: AckPayload): void;
    /** 복원 메시지 전송(`sdk_transcript_restore_*`). 실제로 썼으면 true. 없으면 복원하지 않는다. */
    send?(type: string, id: string, payload: Record<string, unknown>): boolean;
    /** 채팅(버퍼 + webview)에 메시지를 넣는다 — 어긋남 안내용. */
    postToChat(msg: { type: string; payload: Record<string, unknown> }): void;
    /** 복원 중 표시 — webview가 전송을 막는다(D15). */
    setRestoring?(on: boolean): void;
    /** 이어가기 제안. null이면 내린다. 자동 이어가기의 실제 전송 여부는 `noteUserMessage(auto)`로 돌아온다. */
    offerContinue?(offer: ContinueOffer | null): void;
    /** 잠깐 보이는 상태 문구(상태 표시줄). */
    status?(text: string): void;
    log(message: string): void;
    settings(): TranscriptSettings;
    serverUrl: string;
    workspace(): string;
    clientVersion: string;
    onRefresh?: RefreshPolicy;
    /** 새로고침 정책을 그때그때 읽는다(설정 `gtas.transcript.onRefresh`). 있으면 `onRefresh`보다 먼저다. */
    refreshPolicy?: () => RefreshPolicy;
    now?: () => number;
    restoreWaitMs?: number;
    /** 이 워크스페이스의 활성 대화 id(`workspaceState`). 없으면 재시작 후 이어가기를 하지 않는다. */
    pointer?: { get(): string | undefined; set(id: string | undefined): void };
    /** 창 간 잠금의 주인 id. 확장 호스트 기동마다 새로 만든다. */
    leaseOwner?: string;
    /**
     * 지금 화면 사본의 열린 턴 번호 — 새 대화가 시작될 때 그 대화의 화면이 어디서부터인지 남긴다(Phase 4). 맥락을
     * 잃은 뒤 새로 시작한 대화의 화면 사본에는 이전 대화의 턴이 함께 들어 있어, 목록에서 고르면 모델이 모르는 턴이
     * 보였다(2026-10-11 검증).
     */
    screenTurn?: () => number;
    /**
     * 잠금을 다른 창에 빼앗겼다 — 이 창의 서버 세션을 새로 시작한다(재연결). 그래야 "새 대화로 처리합니다"가
     * 사실이 된다(같은 연결이면 서버 세션은 그 대화를 계속 기억한다). 없으면 카드만 띄운다.
     */
    onLeaseLost?(): void;
}

interface Conversation {
    /** 디스크 대화 id. null이면 메모리에서만 센다(기능 꺼짐·서버 미지원) — 안내 판단에는 쓴다. */
    id: string | null;
    turnsSent: number;
    /** 같은 원래 요청에 대한 연속 자동 이어가기 횟수(D17 ③). 복원 때 meta에서 읽는다. */
    autoCount: number;
    /**
     * 디스크에서 되찾은 대화 — 재시작(설계 §24)·목록 전환(§27). 첫 복원에서 자동 이어가기를 하지 않고 이 사유로
     * 제안만 띄운다. 사용자가 창을 닫거나 다른 대화를 고른 것이지 연결이 끊긴 것이 아니다(D17 ①).
     */
    resumedReason?: string;
}

interface ServerCaps {
    sync: boolean;
    restore: boolean;
    autoContinue: boolean;
    chunkBytes: number;
    maxRestoreBytes: number;
}

const NO_CAPS: ServerCaps = { sync: false, restore: false, autoContinue: false, chunkBytes: 0, maxRestoreBytes: 0 };

/** 서버가 광고한 세션 기록 능력(`session_init.transcript`). 다른 세션에 넘길 때 쓰는 복사본의 형식(`seedCaps`). */
export type TranscriptServerCaps = Readonly<ServerCaps>;

export class SdkTranscriptSync {
    private conv: Conversation | null = null;
    private caps: ServerCaps = NO_CAPS;
    /** 서버 능력을 아는가 — `session_init`을 받았거나 다른 세션이 받은 값을 넣었다(`seedCaps`). */
    private capsKnown = false;
    private queue: Promise<unknown> = Promise.resolve();
    private wasConnected = false;
    private evicted = false;
    /** 지금 화면 사본에 맥락 초기화 카드를 이미 넣었는가 — 새로고침에서 풀린다(§18 R3). */
    private resetCardShown = false;
    private pendingRestore: { rid: string; resolve: (p: any) => void } | null = null;
    private restoringShown = false;
    /** 복원 세대 — 뒤에 온 재접속이 앞의 복원을 대신한다(앞의 것이 늦게 돌아 새 대화를 닫지 않게). */
    private restoreGen = 0;
    /** 지금 턴을 사용자가 중지했다 — 그 뒤의 끊김은 "끊김으로 중단"이 아니다(D17 ①). */
    private stopRequested = false;

    private readonly leaseOwner: string;
    /**
     * 화면·활성 대화를 바꿨지만 서버 세션은 아직 이전 대화의 것이다(전환·보관한 새로고침 뒤, 다음 session_init 전).
     * 그 사이 도착한 조각·commit은 이전 대화의 것이다 — 새 대화로 보내면 이전 대화의 기록이 새 대화에 섞이고
     * 새 대화의 복원이 이전 대화의 맥락을 올렸다(2026-10-11 검증).
     */
    private draining: Conversation | null = null;

    constructor(private readonly deps: TranscriptSyncDeps) {
        this.leaseOwner = deps.leaseOwner || randomUUID();
    }

    /** 지금 이 창이 쥔 대화의 디스크 id(없으면 null). */
    activeConversationId(): string | null {
        return this.conv?.id || null;
    }

    /** 지금 대화에서 실제로 보낸 턴 수(대화가 없으면 0) — 탭을 닫을 때 "보낸 턴이 없다"를 판정한다(multi-session-tabs §05). */
    turnsSent(): number {
        return this.conv?.turnsSent || 0;
    }

    /** 창 간 잠금의 주인 id — 같은 창의 다른 탭이 쥔 대화를 "다른 창"이 아니라 "열림"으로 가르는 데 쓴다(§10 #7). */
    leaseOwnerId(): string {
        return this.leaseOwner;
    }

    /** 서버 능력을 아는가. 휴면 세션은 한 번도 연결하지 않아 스스로는 모른다(§05). */
    hasServerCaps(): boolean {
        return this.capsKnown;
    }

    /** 이 세션이 받은 서버 능력의 복사본. */
    serverCaps(): TranscriptServerCaps {
        return { ...this.caps };
    }

    /**
     * 다른 세션이 받은 서버 능력을 넣는다 — 기록에서 새 탭으로 열 때 연결하기 전에 `switchTo`가 거절하지 않게(§06 · C4).
     * 첫 `session_init`이 실제 값으로 덮는다. 이미 아는 세션에는 넣지 않는다.
     */
    seedCaps(caps: TranscriptServerCaps): void {
        if (this.capsKnown) return;
        this.caps = { ...caps };
        this.capsKnown = true;
    }

    // ── 재시작 후 이어가기 (Phase 3, 설계 §24) ──
    /**
     * 기동 직후 — 이 워크스페이스의 활성 대화를 되찾는다. 되찾았으면 화면 사본을 돌려준다(없을 수 있다).
     *
     * 되찾는 조건: 기능 켬 · 포인터가 가리키는 대화가 `active` · 같은 서버 · 보낸 턴이 있다 · **잠금을 쥔다**.
     * 다른 창이 살아서 쥐고 있으면 되찾지 않는다(그 창의 포인터이기도 하다 — 건드리지 않는다).
     * 서버 주소가 바뀌었으면 그 대화를 닫는다(설계 §08 "서버 주소 변경").
     */
    adopt(): Promise<{ screen: unknown | null; title?: string } | null> {
        const ptr0 = this.deps.pointer;
        if (!ptr0 || !ptr0.get() || this.conv || !this.deps.settings().enabled) return Promise.resolve(null);
        return this.enqueue(async () => {
            const ptr = this.deps.pointer;
            const id = ptr?.get();
            if (!ptr || !id || this.conv || !this.deps.settings().enabled) return null;
            const drop = (why: string) => {
                this.deps.log(`세션 기록 — 이전 창의 대화를 이어가지 않음(${why})`);
                ptr.set(undefined);
                return null;
            };
            if (!UUID_RE.test(id)) return drop('형식');
            const meta = await this.deps.store.read(id);
            if (!meta) return drop('기록 없음');
            if (meta.state !== 'active') return drop(`닫힌 대화: ${meta.closed_reason || '-'}`);
            const days = this.deps.settings().retentionDays;
            if (days > 0 && !meta.kept && this.now() - meta.updated_at > days * DAY_MS) return drop('보존 기간 지남');
            if (meta.turns_sent <= 0) return drop('보낸 턴 없음');
            if (meta.server_url !== this.deps.serverUrl) {
                await this.deps.store.update(id, { state: 'closed', closed_reason: 'server_changed' });
                return drop('서버 주소 변경');
            }
            if (!await this.deps.store.acquireLease(id, this.leaseOwner)) {
                this.deps.log('세션 기록 — 다른 창이 이 워크스페이스의 대화를 쥐고 있어 새 대화로 시작한다');
                return null;
            }
            this.conv = {
                id, turnsSent: meta.turns_sent, autoCount: meta.auto_continue_count || 0, resumedReason: RESUMED_RESTART,
            };
            this.deps.log(`세션 기록 — 이전 창의 대화를 되찾음(${meta.turns_sent}턴) — 연결되면 복원한다`);
            return { screen: scopeScreen(await this.deps.store.readScreen(id), meta.screen_from_turn), title: meta.title || '' };
        }).then((r) => r || null);
    }

    /** 화면 사본을 쓸 곳이 있는가 — 없으면 저장 쪽이 버퍼를 직렬화하지도 않는다(기능 꺼짐의 CPU 비용 0). */
    canSaveScreen(): boolean {
        return !!this.conv?.id && this.deps.settings().enabled;
    }

    /** 화면 사본 저장 — 큐에 넣는다(새로고침의 삭제와 앞서거니 뒤서거니 하지 않게). 끝난 턴과 열린 턴을 따로 쓴다. */
    saveScreen(part: { history?: unknown; open?: unknown | null }): Promise<unknown> {
        const c = this.conv;
        if (!c || !this.deps.settings().enabled) return Promise.resolve();
        return this.enqueue(async () => {
            if (!c.id || this.conv !== c) return;
            if (await this.deps.store.leaseHeldByOther(c.id, this.leaseOwner)) return;
            if (part.history !== undefined) await this.deps.store.writeScreen(c.id, part.history);
            if (part.open !== undefined) await this.deps.store.writeScreenOpen(c.id, part.open);
        });
    }

    /**
     * 잠금 갱신(주기 타이머).
     * - `taken` — 다른 창이 묵은 잠금을 가져갔다. 이 창은 그 대화를 놓고(닫지 않는다 — 그 창의 것이다) 서버
     *   세션을 새로 시작한다(`onLeaseLost`). 같은 연결로 계속하면 서버는 그 대화를 기억해 카드가 거짓이 된다.
     * - `gone` — 잠금이 없다. 대화 자체가 지워졌으면(다른 창의 "모두 삭제"·보존 정리) 디스크 연결만 끊는다 —
     *   보존 정리가 지금 쓰는 대화를 지운 경우와 같다(서버 세션은 그대로 기억한다, 카드 없음). 대화가 있으면 다시 쥔다.
     * - `ok` — 포인터가 살아 있는 창의 것이 아니면 이 창의 대화로 넘겨받는다(마지막까지 살아 있는 창이 이어간다).
     */
    renewLease(): Promise<unknown> {
        const c = this.conv;
        if (!c) return Promise.resolve();
        return this.enqueue(async () => {
            if (!c.id || this.conv !== c) return;
            const id = c.id;
            let state = await this.deps.store.renewLeaseState(id, this.leaseOwner);
            if (state === 'gone') {
                if (!await this.deps.store.read(id)) {
                    this.deps.log('세션 기록 — 이 창의 대화 기록이 지워졌다(다른 창의 삭제 또는 보존 정리) — 디스크 연결만 끊는다');
                    this.forget(id);
                    c.id = null;
                    return;
                }
                state = await this.deps.store.acquireLease(id, this.leaseOwner) ? 'ok' : 'taken';
            }
            if (state === 'ok') {
                await this.claimPointer(id);
                return;
            }
            if (this.conv !== c) return;
            this.conv = null;
            this.deps.offerContinue?.(null);
            this.deps.log('세션 기록 — 창 간 잠금을 다른 창이 가져갔다 — 이 창은 서버 세션을 새로 시작한다');
            this.notifyLost(c, LEASE_LOST_MESSAGE, CONTEXT_RESET_CODE, false);
            this.deps.onLeaseLost?.();
        });
    }

    /**
     * 워크스페이스 포인터를 이 창의 대화로 — 단 **살아 있는 다른 창**이 쥔 대화를 가리키고 있으면 두지 않는다.
     * 같은 워크스페이스를 연 두 창에서 나중 창의 새 대화가 앞 창의 포인터를 덮으면, 재시작 때 앞 창의 대화를
     * 잃는다(2026-10-11 검증).
     */
    private async claimPointer(id: string): Promise<void> {
        const ptr = this.deps.pointer;
        if (!ptr) return;
        const cur = ptr.get();
        if (cur === id) return;
        if (cur && UUID_RE.test(cur) && await this.deps.store.leaseHeldByOther(cur, this.leaseOwner)) return;
        ptr.set(id);
    }

    /** 확장 종료 — 대기 중인 저장을 마치고 잠금을 푼다. 포인터는 남긴다(다음 기동이 되찾는다). */
    /**
     * 종료의 첫 단계 — 복원 결과를 기다리는 중이면 끊김으로 끝낸다(대화는 남아 다음 기동이 이어간다).
     * ⚠ 화면 사본 저장보다 **먼저** 부른다. 저장도 이 큐를 타므로, 늦게 부르면 종료가 복원 대기(최대 60초)에 막힌다.
     */
    stopWaiting(): void {
        this.settleRestore({ ok: false, reason: 'disconnected' });
    }

    async dispose(): Promise<void> {
        this.stopWaiting();
        await this.whenIdle();
        const c = this.conv;
        if (c?.id) {
            try { await this.deps.store.releaseLease(c.id, this.leaseOwner); } catch { }
        }
    }

    private now(): number { return (this.deps.now || Date.now)(); }

    /** `workspace_metadata.transcript` — 사용자가 껐으면 키를 넣지 않는다(서버는 광고를 본 뒤에만 보낸다). */
    metadataFields(): { sync: number; restore?: number } | undefined {
        if (!this.deps.settings().enabled) return undefined;
        return this.deps.send
            ? { sync: TRANSCRIPT_PROTOCOL_VERSION, restore: TRANSCRIPT_PROTOCOL_VERSION }
            : { sync: TRANSCRIPT_PROTOCOL_VERSION };
    }

    /** 대기 중인 저장소 작업이 모두 끝날 때까지(테스트·종료용). 작업 안에서 이어 넣은 것까지 기다린다. */
    async whenIdle(): Promise<void> {
        let q: Promise<unknown>;
        do {
            q = this.queue;
            await q;
        } while (q !== this.queue);
    }

    // ── 연결 ──
    /**
     * 연결 상태 변화. 턴이 도는 중에 끊기면 그 턴을 "끊김으로 중단됨"으로 적는다(D17 ①) —
     * 서버는 끊기면 턴을 취소하므로 그 턴의 `agent_complete`는 오지 않는다.
     */
    onConnection(info: { connected: boolean; evicted?: boolean }, turnRunning: boolean): void {
        if (!info.connected) {
            if (info.evicted) this.evicted = true;
            const c = this.conv;
            if (this.wasConnected && c && turnRunning && !this.stopRequested) {
                this.persist(c, { interrupted_by: 'disconnect', interrupted_at: this.now() });
            }
            this.stopRequested = false;
            this.settleRestore({ ok: false, reason: 'disconnected' });
        }
        this.wasConnected = info.connected;
    }

    // ── 핸드셰이크 · 재접속 ──
    onSessionInit(payload: any): void {
        const t = payload && payload.transcript;
        const ver = (v: unknown) => Number.isInteger(v) && (v as number) >= TRANSCRIPT_PROTOCOL_VERSION;
        const sync = !!t && ver(t.sync);
        this.capsKnown = true;
        this.caps = {
            sync,
            restore: sync && ver(t.restore),
            autoContinue: sync && t.auto_continue === true,
            chunkBytes: (sync && Number.isInteger(t.chunk_bytes) && t.chunk_bytes > 0) ? t.chunk_bytes : 512 * 1024,
            maxRestoreBytes: (sync && Number.isInteger(t.max_restore_bytes) && t.max_restore_bytes > 0)
                ? t.max_restore_bytes : DEFAULT_MAX_RESTORE_BYTES,
        };
        this.draining = null;
        const prev = this.conv;
        const evicted = this.evicted;
        this.evicted = false;
        if (!prev) return;
        this.deps.offerContinue?.(null);
        if (evicted) {
            this.conv = null;
            this.enqueue(async () => {
                if (prev.id && await this.deps.store.leaseHeldByOther(prev.id, this.leaseOwner)) {
                    this.deps.log('세션 기록 — 같은 PC의 다른 창이 이 대화를 이어받았다 — 그 창의 것으로 둔다');
                    return;
                }
                this.closeOnDisk(prev, 'evicted');
            });
            this.notifyLost(prev, EVICTED_MESSAGE, CONTEXT_RESET_CODE, false);
            return;
        }
        if (prev.turnsSent > 0 && this.caps.restore && this.deps.settings().enabled && this.deps.send) {
            this.startRestore(prev);
            return;
        }
        this.conv = null;
        this.closeOnDisk(prev, 'reconnected');
        if (prev.turnsSent > 0) this.notifyLost(prev, CONTEXT_RESET_MESSAGE, CONTEXT_RESET_CODE, true);
    }

    /** 서버 `sdk_transcript_restore_result`. */
    onRestoreResult(payload: any): void {
        const p = this.pendingRestore;
        if (p && payload && payload.id === p.rid) this.settleRestore(payload);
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

    /**
     * 실제로 전송된 메시지. 제안은 내리고, 사용자가 직접 보냈으면 자동 이어가기 횟수를 0으로(D17 ③) —
     * 횟수는 "같은 원래 요청"에 대한 연속 자동 이어가기다. 새 턴이 시작됐으니 중단 표시도 지운다.
     */
    noteUserMessage(auto: boolean, mode: string, prompt = '', skill = ''): void {
        this.deps.offerContinue?.(null);
        this.stopRequested = false;
        const c = this.conv;
        if (!c) return;
        c.autoCount = auto ? c.autoCount + 1 : 0;
        const patch: Partial<ConversationMeta> = {
            last_mode: mode, interrupted_by: '', interrupted_at: 0, auto_continue_count: c.autoCount,
        };
        const title = conversationTitle(prompt, skill);
        if (c.turnsSent === 1 && !auto && title) patch.title = title;
        this.persist(c, patch);
    }

    /** 사용자가 중지를 눌렀다 — 그 턴이 끝나기 전에 끊겨도 자동 이어가기 대상이 아니다(D17 ①). */
    noteStopRequested(): void {
        this.stopRequested = true;
    }

    /** 턴이 끊김 없이 끝났다(`agent_complete`) — 중단 표시와 자동 이어가기 횟수를 지운다. */
    onTurnCompleted(): void {
        this.stopRequested = false;
        const c = this.conv;
        if (!c) return;
        c.autoCount = 0;
        this.persist(c, { interrupted_by: '', interrupted_at: 0, auto_continue_count: 0, completed_turn: c.turnsSent });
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
        const c = this.draining || this.conv;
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
        const c = this.draining || this.conv;
        if (!c) return;
        this.enqueue(async () => { if (c.id) await this.deps.store.commit(c.id, payload); });
    }

    // ── 사용자 조작 · 정리 ──
    /** 새로고침 — 대화와 화면을 비웠다. 기본 정책은 즉시 삭제(D16). */
    onRefresh(override?: RefreshPolicy): void {
        const c = this.conv;
        this.conv = null;
        this.resetCardShown = false;
        this.deps.offerContinue?.(null);
        if (!c) return;
        const policy = c.turnsSent <= 0 ? 'delete'
            : override || this.deps.refreshPolicy?.() || this.deps.onRefresh || 'delete';
        const reason = override === 'keep' ? 'archived' : 'refreshed';
        if (policy === 'keep') this.draining = c;
        this.enqueue(async () => {
            if (!c.id) return;
            this.forget(c.id);
            if (policy === 'delete') {
                await this.deps.store.remove(c.id);
            } else {
                await this.deps.store.update(c.id, { state: 'closed', closed_reason: reason });
                await this.deps.store.releaseLease(c.id, this.leaseOwner);
            }
        });
    }

    // ── 대화 목록 (Phase 4, 설계 §27) ──
    /** 복원 중인가 — 목록 전환은 복원이 끝난 뒤에만 한다(두 복원이 겹치면 세대가 하나를 버린다). */
    isRestoring(): boolean {
        return this.restoringShown;
    }

    /**
     * 새로고침 직전의 화면 사본을 지금 대화에 남긴다(보관 정책일 때 — 새로고침은 버퍼를 먼저 비운다). 화면 저장은
     * 스로틀이라, 남기지 않으면 마지막 턴이 반쯤이거나 화면 사본이 아예 없었다(2026-10-11 검증).
     */
    archiveScreen(part: { history?: unknown; open?: unknown | null }): void {
        const c = this.conv;
        if (!c || !this.deps.settings().enabled) return;
        this.enqueue(async () => {
            if (!c.id || await this.deps.store.leaseHeldByOther(c.id, this.leaseOwner)) return;
            if (part.history !== undefined) await this.deps.store.writeScreen(c.id, part.history);
            if (part.open !== undefined) await this.deps.store.writeScreenOpen(c.id, part.open);
        });
    }

    /**
     * 전환 직전 — 지금 대화의 마지막 commit을 잠깐 기다린다. 서버는 턴 종료 통지 **뒤에** 마지막 조각과 commit을
     * 보내는데, 전환은 곧이어 세션을 리셋해 그 정리를 끊는다. 끝까지 오지 않을 수도 있다(끊긴 턴) — 상한까지만.
     */
    async waitForCommit(timeoutMs: number): Promise<void> {
        const c = this.conv;
        if (!c?.id) return;
        const end = this.now() + timeoutMs;
        while (this.now() < end && this.conv === c && c.id) {
            const meta = await this.deps.store.read(c.id);
            if (!meta || meta.committed_turn >= c.turnsSent) return;
            await new Promise((r) => setTimeout(r, 100));
        }
    }

    /** 저장된 대화와 각 항목을 이어갈 수 있는지(아니면 그 이유). */
    listConversations(): Promise<ConversationItem[]> {
        return this.enqueue(async () => {
            const metas = await this.deps.store.listAll();
            const ws = this.deps.workspace();
            const items: ConversationItem[] = [];
            for (const m of metas) {
                if (m.turns_sent <= 0) continue;
                const current = !!this.conv?.id && this.conv.id === m.conversation_id;
                const heldByOther = !current && await this.deps.store.leaseHeldByOther(m.conversation_id, this.leaseOwner);
                const why = current ? '지금 대화입니다'
                    : heldByOther ? '다른 창에서 쓰고 있습니다'
                    : this.blockedReason(m, ws);
                items.push({
                    id: m.conversation_id, title: m.title || '(제목 없음)', updatedAt: m.updated_at,
                    turns: m.turns_sent, state: m.state, current, heldByOther, resumable: !why, why, kept: !!m.kept,
                });
            }
            return items;
        }).then((r) => r || []);
    }

    /** 목록에서 이어갈 수 없는 이유(없으면 ''). 잠금·지금 대화 여부는 호출자가 본다. */
    private blockedReason(m: ConversationMeta, workspace: string): string {
        if (m.server_url !== this.deps.serverUrl) return '다른 서버의 대화입니다';
        if (m.state === 'closed' && m.closed_reason === 'evicted') return '다른 PC가 이어받은 대화입니다';
        if (m.workspace !== workspace) return '다른 워크스페이스의 대화입니다';
        const failed = m.state === 'closed' && (m.closed_reason || '').startsWith('restore_failed:')
            ? m.closed_reason.slice('restore_failed:'.length) : '';
        if (PERMANENT_RESTORE_FAILURES.has(failed)) return `복원할 수 없습니다 — ${reasonText(failed)}`;
        if (m.turns_sent <= 0) return '보낸 메시지가 없습니다';
        if (!m.restorable && (m.committed_turn > 0 || m.reason)) {
            return `복원할 수 없습니다 — ${reasonText(m.reason || 'not_restorable')}`;
        }
        if (!this.caps.restore) return '서버가 복원을 지원하지 않습니다';
        if (!this.deps.settings().enabled) return '세션 기록 보존이 꺼져 있습니다';
        return '';
    }

    /**
     * 목록에서 고른 대화로 전환한다 — 고른 대화를 활성 대화로 쥐고(잠금·포인터) 화면 사본을 돌려준다. 지금 대화는
     * 지우지 않고 닫아 목록에 남긴다. 호출자는 화면을 바꾸고 **서버 세션을 새로 맺는다**(재연결) — 새 session_init이
     * 고른 대화를 Phase 2 복원으로 되살린다. 턴이 도는 중·복원 중에는 부르지 않는다(호출자가 막는다).
     */
    switchTo(id: string): Promise<{ screen: unknown | null; title?: string } | { error: string }> {
        return this.enqueue(async (): Promise<{ screen: unknown | null; title?: string } | { error: string }> => {
            if (!UUID_RE.test(id)) return { error: '대화 id 형식이 아닙니다' };
            if (this.conv?.id === id) return { error: '지금 대화입니다' };
            const meta = await this.deps.store.read(id);
            if (!meta) return { error: '기록이 없습니다' };
            const why = this.blockedReason(meta, this.deps.workspace());
            if (why) return { error: why };
            if (!await this.deps.store.acquireLease(id, this.leaseOwner)) return { error: '다른 창에서 쓰고 있습니다' };
            let screen: unknown | null;
            try {
                screen = scopeScreen(await this.deps.store.readScreen(id), meta.screen_from_turn);
                const prev = this.conv;
                if (prev?.id) {
                    if (!await this.deps.store.leaseHeldByOther(prev.id, this.leaseOwner)) {
                        await this.deps.store.update(prev.id, { state: 'closed', closed_reason: 'switched' });
                    }
                    await this.deps.store.releaseLease(prev.id, this.leaseOwner);
                }
                await this.deps.store.update(id, { state: 'active', closed_reason: '' });
                this.draining = prev?.id ? prev : null;
            } catch (e) {
                await this.deps.store.releaseLease(id, this.leaseOwner).catch(() => undefined);
                throw e;
            }
            this.conv = {
                id, turnsSent: meta.turns_sent, autoCount: meta.auto_continue_count || 0, resumedReason: RESUMED_SWITCH,
            };
            this.evicted = false;
            this.resetCardShown = false;
            this.deps.offerContinue?.(null);
            await this.claimPointer(id);
            this.deps.log(`세션 기록 — 목록에서 대화를 골랐다(${meta.turns_sent}턴) — 재연결 뒤 복원한다`);
            return { screen, title: meta.title || '' };
        }).then((r) => r || { error: '저장소 오류' });
    }

    /**
     * 이 대화를 기록에서 다시 열 수 없는 이유(없으면 '') — 탭을 닫을 때 세션을 끝내도 되는지(§05 "끝낼 수 있는가")와 끝내기 직전의
     * 재확인(§05 절차 2)이 쓴다. 목록의 "이어갈 수 있음"과 같은 식(`blockedReason`)에 **메인 기록이 한 바이트라도 있는가**를 더한다 —
     * 없으면 다시 열어도 복원이 `empty`로 실패한다. 큐 안에서 읽는다(대기 중인 저장 뒤의 meta를 본다).
     */
    reopenBlockedReason(id: string): Promise<string> {
        return this.enqueue(async () => {
            if (!UUID_RE.test(id)) return '대화 id 형식이 아닙니다';
            const meta = await this.deps.store.read(id);
            if (!meta) return '기록이 없습니다';
            const why = this.blockedReason(meta, this.deps.workspace());
            if (why) return why;
            const st = meta.main_session_id ? meta.files[meta.main_session_id] : undefined;
            if (!st || st.synced_offset <= 0) return `복원할 수 없습니다 — ${reasonText('empty')}`;
            return '';
        }).then((r) => (r === undefined ? '저장소 오류' : r));
    }

    /**
     * 대화 이름을 바꾼다(기록 패널, §06). 열린 대화는 **그 세션의 인스턴스로** 부른다 — 이 큐가 그 대화의 meta 갱신과
     * 겹치지 않게 한다. 다른 창이 쥔 대화는 바꾸지 않는다. 갱신 시각이 오르므로 보존 기간도 다시 센다.
     */
    renameConversation(id: string, title: string): Promise<{ title?: string; error?: string }> {
        const t = normalizeTitle(title);
        return this.enqueue(async (): Promise<{ title?: string; error?: string }> => {
            if (!UUID_RE.test(id)) return { error: '대화 id 형식이 아닙니다' };
            if (!t) return { error: '이름이 비어 있습니다' };
            if (!await this.deps.store.read(id)) return { error: '기록이 없습니다' };
            if (await this.deps.store.leaseHeldByOther(id, this.leaseOwner)) return { error: '다른 창에서 쓰고 있습니다' };
            await this.deps.store.update(id, { title: t });
            return { title: t };
        }).then((r) => r || { error: '저장소 오류' });
    }

    /**
     * 보관 표시를 켜고 끈다(기록 패널, ADR-0018). 이름 바꾸기와 같은 길 — 열린 대화는 **그 세션의 인스턴스로** 부르고, 다른 창이 쥔 대화는
     * 바꾸지 않는다. ⚠ 갱신 시각을 올리지 않는다(`touch: false`) — 표시를 바꿨다고 기록의 순서 · 나이(정리 순서)가 바뀌면 안 된다.
     * 끄더라도 곧바로 지우지 않는다 — 다음 정리(기동 · 6시간마다 · 새 대화가 기록에 오를 때)가 한도를 본다.
     */
    setKept(id: string, kept: boolean): Promise<{ kept?: boolean; error?: string }> {
        return this.enqueue(async (): Promise<{ kept?: boolean; error?: string }> => {
            if (!UUID_RE.test(id)) return { error: '대화 id 형식이 아닙니다' };
            if (!await this.deps.store.read(id)) return { error: '기록이 없습니다' };
            if (await this.deps.store.leaseHeldByOther(id, this.leaseOwner)) return { error: '다른 창에서 쓰고 있습니다' };
            await this.deps.store.update(id, { kept: !!kept }, { touch: false });
            return { kept: !!kept };
        }).then((r) => r || { error: '저장소 오류' });
    }

    /**
     * 쥐지 않은 대화를 닫힌 대화(`archived`)로 적는다 — 재시작 때 버리는 "탭을 닫았지만 살아 있던" 세션의 대화(§07).
     * `active`로 남겨 두면 총량 정리가 건너뛴다. 다른 창이 쥐고 있으면 그 창의 것이므로 건드리지 않는다.
     */
    archiveConversation(id: string): Promise<boolean> {
        return this.enqueue(async () => {
            if (!UUID_RE.test(id) || this.conv?.id === id) return false;
            const meta = await this.deps.store.read(id);
            if (!meta || meta.state !== 'active') return false;
            if (await this.deps.store.leaseHeldByOther(id, this.leaseOwner)) return false;
            await this.deps.store.update(id, { state: 'closed', closed_reason: 'archived' });
            return true;
        }).then((r) => !!r);
    }

    /** 목록에서 대화 하나를 지운다. 지금 대화·다른 창이 쓰는 대화는 지우지 않는다. */
    deleteConversation(id: string): Promise<{ error?: string }> {
        return this.enqueue(async (): Promise<{ error?: string }> => {
            if (!UUID_RE.test(id)) return { error: '대화 id 형식이 아닙니다' };
            if (this.conv?.id === id) return { error: '지금 대화는 새로고침으로 지웁니다' };
            if (await this.deps.store.leaseHeldByOther(id, this.leaseOwner)) return { error: '다른 창에서 쓰고 있습니다' };
            await this.deps.store.remove(id);
            this.forget(id);
            return {};
        }).then((r) => r || { error: '저장소 오류' });
    }

    /**
     * 보존 정책 실행(확장 기동 시와 주기적으로) — 기간 · 총량, 그다음 개수 한도(보관 표시 제외, ADR-0018). 지금 쓰는 대화가 지워졌으면 메모리만 남긴다
     * (기간 정리는 지금 대화도 지운다 — 종전 동작. 개수 한도는 지금 대화와 다른 곳이 쥔 대화를 지우지 않는다).
     */
    prune(): Promise<unknown> {
        return this.enqueue(async () => {
            const s = this.deps.settings();
            const removed = await this.deps.store.prune(s.retentionDays, s.maxTotalMb);
            if (removed.length) {
                this.deps.log(`세션 기록 — 보존 기간·총량 정리로 대화 ${removed.length}개 삭제`);
                if (this.conv?.id && removed.includes(this.conv.id)) {
                    this.forget(this.conv.id);
                    this.conv.id = null;
                }
            }
            await this.pruneCountNow(s);
        });
    }

    /** 개수 한도만(ADR-0018) — 새 대화가 기록에 처음 오를 때 관리자가 부른다(기간 · 총량은 다시 보지 않는다). */
    pruneByCount(): Promise<unknown> {
        return this.enqueue(() => this.pruneCountNow(this.deps.settings()));
    }

    private async pruneCountNow(s: TranscriptSettings): Promise<void> {
        const max = Math.max(0, Number(s.maxConversations) || 0);
        if (!max) return;
        const removed = await this.deps.store.pruneByCount(max, this.leaseOwner, this.conv?.id || null);
        if (!removed.length) return;
        for (const id of removed) this.forget(id);
        this.deps.log(`세션 기록 — 기록 한도(보관 제외 ${max}개)를 넘어 오래된 대화 ${removed.length}개 삭제`);
    }

    /** "저장된 대화 기록 모두 삭제" 명령. */
    deleteAll(): Promise<number> {
        this.settleRestore({ ok: false, reason: 'disconnected' });
        return this.enqueue(async () => {
            const n = await this.deps.store.removeAll();
            if (this.conv) this.conv.id = null;
            this.deps.pointer?.set(undefined);
            return n;
        }) as Promise<number>;
    }

    // ── 복원 (Phase 2) ──
    private setRestoring(on: boolean): void {
        if (this.restoringShown === on) return;
        this.restoringShown = on;
        this.deps.setRestoring?.(on);
    }

    private startRestore(conv: Conversation): void {
        const gen = ++this.restoreGen;
        this.setRestoring(true);
        this.deps.status?.('DeepAssist: 이전 대화 복원 중…');
        this.enqueue(async () => {
            try {
                if (this.superseded(conv, gen)) return;
                await this.restore(conv, gen);
            } catch (e: any) {
                this.deps.log(`세션 기록 — 복원 중 오류: ${e?.message || e}`);
                this.failRestore(conv, gen, 'client_error');
            } finally {
                if (gen === this.restoreGen) this.setRestoring(false);
            }
        });
    }

    /** 이 복원이 더는 유효하지 않은가 — 뒤에 온 재접속이 대신하거나 새로고침으로 대화가 비었다. */
    private superseded(conv: Conversation, gen: number): boolean {
        return gen !== this.restoreGen || this.conv !== conv;
    }

    private failRestore(conv: Conversation, gen: number, reason: string): void {
        if (this.superseded(conv, gen)) {
            this.deps.log(`세션 기록 — 복원 결과(${reason}) 무시: 새로고침 또는 다음 재접속이 대신한다`);
            return;
        }
        if (reason === 'not_sent' && !this.wasConnected) reason = 'disconnected';
        if (reason === 'disconnected') {
            this.deps.log('세션 기록 — 복원 대기 중 연결 끊김. 다음 재접속에서 다시 복원한다');
            return;
        }
        this.conv = null;
        this.closeOnDisk(conv, `restore_failed:${reason}`);
        const why = reasonText(reason);
        this.deps.log(`세션 기록 — 복원 실패(${reason})`);
        this.notifyLost(conv,
            `이전 대화의 맥락을 복원하지 못했습니다(${why}). 모델은 이 메시지부터 새 대화로 처리합니다 — `
            + '이어서 하려면 필요한 내용을 다시 알려 주세요.', RESTORE_FAILED_CODE, false);
    }

    private async restore(conv: Conversation, gen: number): Promise<void> {
        const fail = (reason: string) => this.failRestore(conv, gen, reason);
        if (!conv.id) return fail('missing');
        const meta = await this.deps.store.read(conv.id);
        if (!meta) return fail('missing');
        if (meta.server_url !== this.deps.serverUrl) return fail('server_changed');
        let lease = await this.deps.store.renewLeaseState(conv.id, this.leaseOwner);
        if (lease === 'gone') lease = await this.deps.store.acquireLease(conv.id, this.leaseOwner) ? 'ok' : 'taken';
        if (lease === 'taken') {
            if (this.superseded(conv, gen)) return;
            this.conv = null;
            this.deps.log('세션 기록 — 다른 창이 이 대화를 쥐고 있어 복원하지 않는다');
            this.notifyLost(conv, LEASE_TAKEN_MESSAGE, CONTEXT_RESET_CODE, false);
            return;
        }
        if (!meta.restorable && (meta.committed_turn > 0 || meta.reason)) {
            return fail(meta.reason || 'not_restorable');
        }
        const src = await this.deps.store.restoreSource(conv.id, this.caps.chunkBytes, this.caps.maxRestoreBytes);
        if ('reason' in src) return fail(src.reason);
        if (this.superseded(conv, gen)) return;

        const rid = `rs-${randomUUID()}`;
        const result = new Promise<any>((resolve) => {
            const timer = setTimeout(() => this.settleRestore({ ok: false, reason: 'timeout' }),
                this.deps.restoreWaitMs ?? RESTORE_WAIT_MS);
            this.pendingRestore = { rid, resolve: (p) => { clearTimeout(timer); resolve(p); } };
        });
        const send = this.deps.send as NonNullable<TranscriptSyncDeps['send']>;
        let sent = send('sdk_transcript_restore_begin', rid, {
            session_id: src.sessionId, total_bytes: src.totalBytes, total_lines: src.totalLines,
            partial: src.partial,
        });
        for (let seq = 0; sent && seq < src.chunks.length; seq++) {
            sent = send('sdk_transcript_restore_chunk', rid, { seq, lines: src.chunks[seq] });
        }
        sent = sent && send('sdk_transcript_restore_end', rid, { chunks: src.chunks.length });
        if (!sent) {
            this.settleRestore(null);
            return fail('not_sent');
        }
        const r = await result;
        if (r && r.reason === 'timeout') {
            send('sdk_transcript_restore_abort', rid, {});
        }
        if (!r || !r.ok) return fail(String((r && r.reason) || 'invalid'));
        if (this.superseded(conv, gen)) return;

        const updated = await this.deps.store.update(conv.id, {
            state: 'active', closed_reason: '', covered_turn: meta.turns_sent, covered_offset: src.totalBytes,
        }) || meta;
        const resumedReason = conv.resumedReason || '';
        conv.resumedReason = '';
        conv.autoCount = updated.auto_continue_count || 0;
        const missing = src.missingTurns;
        this.deps.log(`세션 기록 — 이전 대화 복원됨(${updated.turns_sent}턴`
            + `${src.partial ? ', 중단된 턴 포함' : ''}${missing ? `, 기록 없는 턴 ${missing}개` : ''})`);
        this.setRestoring(false);
        if (missing > 0) {
            this.deps.postToChat({ type: 'error', payload: {
                code: PARTIAL_RESTORE_CODE,
                message: `이전 대화를 복원했지만 마지막 ${missing}개 턴은 복원되지 않았습니다. `
                    + '그 턴에서 한 작업은 모델이 기억하지 못합니다.',
            } });
        }
        if (!src.partial) {
            this.deps.status?.(`DeepAssist: 이전 대화 ${missing ? '일부 ' : ''}복원됨 · ${updated.turns_sent}턴`);
            return;
        }
        this.offerContinuation(conv, updated, resumedReason);
    }

    /** 기다리는 복원 결과를 끝낸다(결과 도착 · 시간 초과 · 끊김 · 전송 실패). */
    private settleRestore(payload: any): void {
        const p = this.pendingRestore;
        if (!p) return;
        this.pendingRestore = null;
        p.resolve(payload);
    }

    /** 중단된 턴을 포함한 복원 — 안전장치(D17)를 확인해 자동 이어가기 또는 제안. */
    private offerContinuation(conv: Conversation, meta: ConversationMeta, resumedReason = ''): void {
        const reasons: string[] = [];
        if (meta.interrupted_by !== 'disconnect') reasons.push('중단 원인이 연결 끊김으로 기록되지 않았습니다');
        else if (this.now() - (meta.interrupted_at || 0) > AUTO_CONTINUE_MAX_GAP_MS) {
            reasons.push('끊긴 지 10분이 지났습니다');
        }
        if (conv.autoCount >= AUTO_CONTINUE_MAX) {
            reasons.push(`자동 이어가기를 이미 연속 ${AUTO_CONTINUE_MAX}번 했습니다`);
        }
        if (resumedReason) reasons.push(resumedReason);
        if (this.deps.settings().autoContinue === false) reasons.push('자동 이어가기 설정이 꺼져 있습니다');
        if (!this.caps.autoContinue) reasons.push('서버에서 자동 이어가기가 꺼져 있습니다');
        const eligible = reasons.length === 0;
        this.deps.offerContinue?.({
            active: true, auto: eligible,
            prompt: meta.interrupted_by === 'disconnect' && !resumedReason ? CONTINUE_PROMPT : RESUME_PROMPT,
            mode: meta.last_mode || '',
            reason: reasons.join(' · '),
        });
        this.deps.log(`세션 기록 — 중단된 턴 ${eligible ? '자동 이어가기 요청' : `이어가기 제안(${reasons.join(' · ')})`}`);
        this.deps.status?.(eligible ? 'DeepAssist: 이전 대화 복원됨 · 중단된 작업을 이어갑니다'
            : 'DeepAssist: 이전 대화 복원됨 · 중단된 턴이 있습니다');
    }

    /**
     * 이전 대화를 잃었다 — 채팅에 카드를 넣는다. `oncePerScreen`(기능 미지원)만 같은 화면 사본에 카드
     * 한 번, 그 뒤는 상태 표시줄(§18 R3). 복원 실패·퇴거는 사유가 매번 다르므로 언제나 카드다.
     */
    private notifyLost(c: Conversation, message: string, code: string, oncePerScreen: boolean): void {
        this.deps.log(`세션 기록 — 이전 대화(${c.turnsSent}턴)의 맥락이 초기화됨 (${code})`);
        if (c.turnsSent <= 0) return;
        if (!oncePerScreen) {
            this.deps.postToChat({ type: 'error', payload: { code, message } });
        } else if (!this.resetCardShown) {
            this.resetCardShown = true;
            this.deps.postToChat({ type: 'error', payload: { code, message } });
        } else {
            this.deps.status?.('DeepAssist: 재접속으로 이전 대화의 맥락이 초기화됐습니다');
        }
    }

    // ── 내부 ──
    private startConversation(): Conversation {
        const conv: Conversation = { id: null, turnsSent: 0, autoCount: 0 };
        const from = this.deps.screenTurn?.() || 0;
        if (this.deps.settings().enabled && this.caps.sync) {
            this.enqueue(async () => {
                const meta = await this.deps.store.create(
                    this.deps.serverUrl, this.deps.workspace(), this.deps.clientVersion);
                if (from > 0) await this.deps.store.update(meta.conversation_id, { screen_from_turn: from });
                conv.id = meta.conversation_id;
                if (this.conv === conv) {
                    await this.deps.store.acquireLease(conv.id, this.leaseOwner);
                    await this.claimPointer(conv.id);
                }
            });
        }
        return conv;
    }

    /** meta 갱신. 대화 생성이 큐에 남아 있을 수 있으므로 id를 큐 안에서 읽는다. */
    private persist(c: Conversation, patch: Partial<ConversationMeta>): void {
        this.enqueue(async () => {
            if (!c.id) return;
            if (await this.deps.store.leaseHeldByOther(c.id, this.leaseOwner)) return;
            await this.deps.store.update(c.id, patch);
        });
    }

    private closeOnDisk(c: Conversation, reason: string): void {
        this.persist(c, { state: 'closed', closed_reason: reason });
        this.enqueue(async () => {
            if (!c.id) return;
            this.forget(c.id);
            await this.deps.store.releaseLease(c.id, this.leaseOwner);
        });
    }

    /** 포인터가 이 대화를 가리키면 거둔다. */
    private forget(id: string): void {
        const ptr = this.deps.pointer;
        if (ptr && ptr.get() === id) ptr.set(undefined);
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


/**
 * 화면 사본에서 이 대화의 몫만 남긴다 — `fromTurn` 앞의 턴은 이전 대화(맥락을 잃기 전)의 것이다. 모델이 모르는 턴을
 * 보이면 사용자는 모델이 그것을 기억한다고 여긴다.
 */
function scopeScreen(screen: unknown, fromTurn: number | undefined): unknown {
    if (!fromTurn || !screen || typeof screen !== 'object') return screen;
    const st = screen as { closed?: any[]; open?: { id?: number } | null };
    const closed = Array.isArray(st.closed) ? st.closed.filter((e) => !(Number.isInteger(e?.turn) && e.turn < fromTurn)) : st.closed;
    const open = st.open && Number.isInteger(st.open.id) && (st.open.id as number) < fromTurn ? null : st.open;
    return { ...st, closed, open };
}
