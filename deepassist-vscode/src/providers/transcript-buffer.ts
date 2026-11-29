/**
 * 채팅 transcript의 사본 — 탭을 닫았다 열어도 대화가 남고, 진행 중인 턴을 이어 보이기 위한 것.
 *
 * **왜 필요한가.** 대화 본문은 webview DOM이 유일한 사본이었다. 사이드바 뷰는 닫을 수 없는
 * 표면이라 그 사실이 드러나지 않았지만, 에디터 탭은 X 한 번에 dispose된다. 여기가 사본을 들고
 * 새로 열린 webview에 다시 보낸다(`ChatController`의 ready 절차).
 *
 * **무엇을 하는가.** 채팅 화면을 만드는 메시지를 도착 순서대로 기록한다. 턴 경계를 알고
 * (`user_message`로 열리고 `agent_complete`·끊김으로 닫힌다), 끝난 턴(`history`)과 열린
 * 턴(`open`)을 갈라서 내준다 — webview가 둘을 다르게 재생하기 때문이다.
 *
 * ⚠ **`vscode`를 import하지 말 것.** 순수 모듈이라 `test/helpers/load-ts.js`로 확장 호스트
 *   없이 그대로 돈다(`update/version.ts`와 같은 이유).
 * ⚠ **기록만 한다 — 턴을 제어하지 않는다.** 턴이 언제 시작하고 끝나는지는 서버가 정하고,
 *   여기는 그 사건을 받아 적을 뿐이다. 상태바의 실행 표시(`statusBar.isRunning()`)를 읽지도
 *   쓰지도 않는다 — 표시용 값이 기록 경계를 흔들면 안 된다.
 * ⚠ **병합 규칙은 webview가 화면을 만드는 규칙을 그대로 따른다.** 규칙을 바꾸면 live로 받은
 *   화면과 리플레이로 받은 화면이 갈린다 — `test/chat-replay.test.js`의 동치 테스트가 고정한다.
 *
 * 설계: `docs/design/chat-surface-placement.html` §05.
 */

/**
 * 기록 항목. `at`은 확장이 그 메시지를 받은 시각(epoch ms, **확장 호스트의 시계**)이다.
 *
 * ⚠ `at`을 webview로 보내지 말 것. Remote-SSH·WSL·컨테이너에서는 확장 호스트와 webview가
 *   **다른 머신**에서 돌아 시계가 어긋난다. 밖으로는 `snapshot()`이 계산한 나이(`age`)만
 *   나간다 — 나이는 한 시계 안에서 뺀 값이라 어긋남을 타지 않는다.
 */
export type BufferEntry =
    | {
        kind: 'user'; turn: number; at: number; text: string; mode: string; auto?: true; skill?: string;
        /** 실행 중 추가 지시(mid-turn-steering.html §08) — 그 id. 있으면 턴을 여는 말풍선이 아니라 타임라인의 세그먼트다. */
        steer?: string;
    }
    | {
        kind: 'msg'; turn: number; at: number; type: string; payload: Record<string, any>;
        /** 라이브 패널만 갱신하는 메시지. 열린 턴 동안만 보관하고 닫힐 때 버린다. */
        panelOnly?: boolean;
    }
    | { kind: 'turn_interrupted'; turn: number; at: number; reason: string }
    | { kind: 'request_outcome'; turn: number; at: number; id: string; outcome: Record<string, any> };

type MsgEntry = Extract<BufferEntry, { kind: 'msg' }>;
type UserEntry = Extract<BufferEntry, { kind: 'user' }>;

/** webview로 나가는 항목 — `at` 대신 **스냅샷 시점 기준의 나이**(ms)를 싣는다. */
export type ReplayEntry = Omit<BufferEntry, 'at'> & { age: number };

/** webview로 보내는 묶음. `postMessage`가 부르는 순간의 내용을 복사하므로 그 뒤의 변화는 live다. */
export interface ReplaySnapshot {
    /** 끝난 턴 + 턴에 속하지 않는 항목. 화면에 남는 것만 들어 있다. */
    history: ReplayEntry[];
    /** 열린 턴. 없으면 null. `started_age`는 턴이 시작한 지 얼마나 됐는가(ms),
     *  `pending`은 아직 응답하지 않은 요청의 id. */
    open: { started_age: number; entries: ReplayEntry[]; pending: string[] } | null;
    /** 상한을 넘어 앞부분을 버렸는가. */
    truncated: boolean;
}

/**
 * 디스크에 남기는 화면 사본(설계 client-owned-transcript §24, Phase 3). `at`은 확장 호스트 시계의
 * 절대 시각 그대로다 — 같은 PC의 다음 기동에서 읽으므로 나이로 바꾸지 않는다(밖으로는 여전히
 * `snapshot()`의 나이만 나간다).
 */
export interface BufferState {
    version: 1;
    saved_at: number;
    turn_seq: number;
    truncated: boolean;
    closed: BufferEntry[];
    /** 저장 시점에 열려 있던 턴 — 다음 기동에서는 중단된 턴으로 닫힌다. */
    open: { id: number; started_at: number; entries: BufferEntry[] } | null;
}

export interface TranscriptBufferOptions {
    /** 닫힌 항목의 직렬화 길이 합계 상한. 초안값 — 실측 후 확정한다(설계 §12). */
    maxBytes?: number;
    /** 보관하는 턴 수 상한. */
    maxTurns?: number;
    /** 시계. 테스트가 갈아끼운다. */
    now?: () => number;
    log?: (message: string) => void;
    /** 기록이 바뀔 때마다 — 화면 사본 저장(Phase 3)이 디바운스해 디스크에 쓴다. 동기로 부르므로 가볍게. */
    onChange?: () => void;
}

/** 스냅샷이 현재 값을 보내는 메시지 — 기록하면 옛 값이 재생된다. */
const SNAPSHOT_TYPES = new Set([
    'session_init', 'connection_state', 'context_update', 'app_switched', 'mode_sync',
    'continue_offer',   // 이어가기 제안(D14) — ChatController가 들고 ready 때 보낸다
    'skills_sync_result',   // 내 스킬 동기화 결과 — 이 연결의 마지막 것을 ChatController가 들고 ready 때 보낸다
]);
/** 특정 webview에 대한 일회성 회신. */
const ONE_SHOT_TYPES = new Set([
    'focus_input', 'input_result', 'approval_ack', 'clarification_ack', 'transcript_replay',
    'steer_resend',     // 닫힌 창에 온 추가 지시를 다음 메시지로 보내라는 지시 — 재생되면 다시 보낸다
    'paste_image_result',   // 이미지 붙여넣기의 저장 결과 — 그 webview의 안내 줄에만 쓴다(이미지 입력 2단계)
]);
/**
 * 대화가 아닌 메시지 — 컨트롤러가 webview에 직접 보내고(`_broadcast` · `sendOutOfBand`) 여기에 기록하지 않는다. 기록하면 다시 연
 * 탭이 옛 목록을 재생한다(multi-session-tabs.html §06). 실수로 `record()`에 들어와도 경고 없이 버린다.
 */
const OUT_OF_BAND_TYPES = new Set([
    'prompt_history',   // 입력창 ↑↓ 기록 — ready 때 따로 보낸다
    'tab_info',         // 탭 키 · 상한 안내
    'tab_notice',       // 상한에 걸려 새 탭을 열지 않았다는 안내(입력창 위 한 줄, 대화에 남기지 않는다)
    'history_list', 'history_result', 'history_changed', 'history_show',   // 기록 패널
    'change_sets',      // 되돌릴 수 있는 변경 묶음의 목록 — 지금 값을 ready 때마다 보낸다(ADR-0019)
]);
/** 타임라인에 남는 렌더를 만드는 메시지. */
const TIMELINE_TYPES = new Set([
    'agent_text', 'tool_call_start', 'tool_call_update', 'finding_added', 'error',
    'agent_complete', 'modified_file_diff', 'modified_file_reverted', 'modified_file_unreverted',
    'turn_changes',     // 그 턴이 고친 파일의 묶음 — 턴을 닫는 통지 앞에 온다. 카드가 이 id로 되돌린다(ADR-0019)
    'steer_status',     // 추가 지시 칩의 상태 — 재생이 칩에 다시 적용한다(mid-turn-steering.html §08)
    'steer_settled',    // 종결된 칩을 그 뒤에 어떻게 처리했나(다시 보냄 · 다음 메시지로 보냄 · 보내지 않음) — §15 개정 4
]);
/** 추가 지시 거절 사유 가운데 "다음 메시지로 보낸다"로 처리하는 것(§09). */
const STEER_DEFER_REASONS = new Set(['turn_ending', 'not_running']);
/** 라이브 패널 전용. */
const PANEL_TYPES = new Set(['progress_update', 'phase_enter', 'phase_exit']);
/** 사용자 응답을 기다리는 요청과 그 해소 통지. */
const REQUEST_TYPES = new Set(['approval_request', 'clarification_request']);

const DEFAULT_MAX_BYTES = 2 * 1024 * 1024;
const DEFAULT_MAX_TURNS = 100;

interface OpenTurn {
    id: number;
    startedAt: number;
    entries: BufferEntry[];
    /** 병합 중인 텍스트 블록. 키는 `채널:block_id`. */
    blocks: Map<string, MsgEntry>;
    /** 병합을 멈춘 블록 — 아래 `recordAgentText` 주석 참조. */
    frozenBlocks: Set<string>;
    progress: MsgEntry | null;
    pending: Set<string>;
}

function hasItems(v: unknown): boolean {
    return Array.isArray(v) && v.length > 0;
}

function hasKeys(v: unknown): boolean {
    return !!v && typeof v === 'object' && Object.keys(v as object).length > 0;
}

/** 요청의 식별자. webview 카드는 `request_id`로 찾고, 서버 브리지는 `id`를 싣는다. */
export function requestIdOf(payload: Record<string, any> | undefined): string {
    const p = payload || {};
    return String(p.request_id || p.id || '');
}

export class TranscriptBuffer {
    private closed: BufferEntry[] = [];
    private open: OpenTurn | null = null;
    private turnSeq = 0;
    private truncated = false;
    /**
     * 직전 `agent_complete` · 끊김(또는 reset) 이후의 `modified_file_diff` 항목. 키는 파일 경로.
     *
     * ⚠ webview가 `pendingDiffs`를 비우는 때와 같아야 한다 — `agent_complete`와 끊김(`markTurnInterrupted`, v1.4.1 — 끊긴 턴도
     *   그 자리에서 수정 파일 카드를 그린다). 새 세션(`session_init`)이 표식 없이 닫은 턴에서는 webview도 비우지 않는다.
     */
    private diffWindow = new Map<string, MsgEntry>();
    /** 분류표에 없어 기록하지 못한 메시지 종류 — 종류마다 한 번만 알린다. */
    private unknownTypes = new Set<string>();

    private readonly maxBytes: number;
    private readonly maxTurns: number;
    private readonly now: () => number;
    private readonly log: (message: string) => void;
    private readonly onChange: () => void;
    private historyRev = 0;
    private openRev = 0;
    private seenClosed: BufferEntry[] | null = null;
    private seenLen = 0;
    private seenTrunc = false;

    constructor(opts: TranscriptBufferOptions = {}) {
        this.maxBytes = opts.maxBytes ?? DEFAULT_MAX_BYTES;
        this.maxTurns = opts.maxTurns ?? DEFAULT_MAX_TURNS;
        this.now = opts.now ?? (() => Date.now());
        this.log = opts.log ?? (() => { });
        const cb = opts.onChange;
        this.onChange = () => {
            if (this.closed !== this.seenClosed || this.closed.length !== this.seenLen
                    || this.truncated !== this.seenTrunc) {
                this.seenClosed = this.closed;
                this.seenLen = this.closed.length;
                this.seenTrunc = this.truncated;
                this.historyRev += 1;
            }
            this.openRev += 1;
            if (!cb) return;
            try { cb(); } catch (e: any) { this.log(`transcript 버퍼: 변경 통지 실패 — ${e?.message || e}`); }
        };
    }

    /** 변경 판번호 — 저장 쪽이 무엇을 다시 쓸지 고른다(끝난 턴은 바뀔 때만, 열린 턴은 주기마다). */
    revisions(): { history: number; open: number } {
        return { history: this.historyRev, open: this.openRev };
    }

    /** 끝난 턴(디스크 `screen.json`). */
    exportHistory(): Omit<BufferState, 'open'> {
        return {
            version: 1,
            saved_at: this.now(),
            turn_seq: this.turnSeq,
            truncated: this.truncated,
            closed: JSON.parse(JSON.stringify(this.closed)),
        };
    }

    /** 열린 턴(디스크 `screen-open.json`). 패널 전용 항목은 뺀다. 없으면 null. */
    exportOpen(): BufferState['open'] {
        return this.open ? {
            id: this.open.id,
            started_at: this.open.startedAt,
            entries: JSON.parse(JSON.stringify(this.open.entries.filter((e) => !(e.kind === 'msg' && e.panelOnly)))),
        } : null;
    }

    /** 디스크에 남길 상태(Phase 3). 패널 전용 항목은 빼고 깊은 복사로 내준다. */
    exportState(): BufferState {
        return { ...this.exportHistory(), open: this.exportOpen() };
    }

    /**
     * 디스크의 화면 사본을 되살린다 — 확장 기동 직후, 어떤 webview도 붙기 전에만 부른다.
     *
     * 저장 시점에 열려 있던 턴은 **중단된 턴으로 닫는다**. 그 턴을 돌리던 서버 세션은 VSCode와
     * 함께 끝났다 — 열린 채로 두면 다시 연 탭이 영원히 실행 중으로 남는다(live의 끊김과 같은 처리).
     * diff 누적 구간은 마지막 `agent_complete` · 끊김 뒤의 diff로 다시 세운다 — webview가 재생하며
     * `pendingDiffs`를 세우는 규칙과 같아야 다음 턴의 수정 파일 카드가 갈리지 않는다.
     * @returns 되살렸는가(형식이 맞지 않으면 아무것도 바꾸지 않는다)
     */
    importState(state: BufferState | null | undefined, interruptedReason: string): boolean {
        if (!state || state.version !== 1 || !Array.isArray(state.closed)) return false;
        const closed = state.closed.filter(isEntry);
        let turnSeq = Number.isInteger(state.turn_seq) ? state.turn_seq : 0;
        const open = state.open;
        if (open && typeof open === 'object' && Array.isArray(open.entries)) {
            const id = Number.isInteger(open.id) ? open.id : turnSeq;
            closed.push(...open.entries.filter(isEntry),
                { kind: 'turn_interrupted', turn: id, at: this.now(), reason: interruptedReason });
            turnSeq = Math.max(turnSeq, id);
        }
        const diffs = new Map<string, MsgEntry>();
        for (const e of closed) {
            if (e.kind === 'turn_interrupted') diffs.clear();
            if (e.kind !== 'msg') continue;
            if (e.type === 'agent_complete') diffs.clear();
            else if (e.type === 'modified_file_diff' && e.payload?.file_path) diffs.set(String(e.payload.file_path), e);
        }
        this.closed = closed;
        this.open = null;
        this.truncated = !!state.truncated;
        this.turnSeq = turnSeq;
        this.diffWindow = diffs;
        this.evict();
        this.onChange();
        return true;
    }

    hasOpenTurn(): boolean {
        return this.open !== null;
    }

    /**
     * 이 추가 지시가 **지금 열린 턴** 안에서 보낸 것인가. 서버가 `not_running`으로 거절했을 때 "이 창이 아직 열어 둔 바로 그 턴"의
     * 지시인지 가린다 — 이미 닫힌 턴의 늦은 거절이나 확장이 스스로 돌려준 거절(기록하지 않았다)은 아니다.
     */
    steerInOpenTurn(id: string): boolean {
        return !!this.open && !!id && this.open.entries.some((e) => e.kind === 'user' && e.steer === id);
    }

    /**
     * 열린 턴의 진단 요약 — 턴을 잃었다고 판단할 때 로그에 남긴다(원인 판별 수단). 열린 턴이 없으면 null.
     * `last`는 마지막으로 받은 항목의 종류(메시지면 그 type)다 — 어디서 소식이 끊겼는지의 단서.
     */
    openTurnInfo(): { turn: number; age_ms: number; idle_ms: number; entries: number; last: string } | null {
        if (!this.open) return null;
        const now = this.now();
        const tail = this.open.entries[this.open.entries.length - 1];
        const last = !tail ? '-' : tail.kind === 'msg' ? tail.type : tail.kind;
        const lastAt = tail ? tail.at : this.open.startedAt;
        return {
            turn: this.open.id, age_ms: Math.max(0, now - this.open.startedAt), idle_ms: Math.max(0, now - lastAt),
            entries: this.open.entries.length, last,
        };
    }

    /** 열린 턴을 연 사용자 메시지의 본문(추가 지시 제외). 없으면 ''. 잃은 턴을 닫을 때 "이 메시지를 다시 보내라"고 보여 주려는 것이다. */
    openTurnPrompt(): string {
        const first = this.open ? this.open.entries.find((e) => e.kind === 'user' && !e.steer) : undefined;
        return first && first.kind === 'user' ? first.text : '';
    }

    /** 아직 응답하지 않은 요청이 있는가(열린 턴 안에서만 의미가 있다). */
    hasPendingRequest(id: string): boolean {
        return !!this.open && this.open.pending.has(id);
    }

    /**
     * 사용자가 보낸 프롬프트. 열린 턴이 없으면 **턴을 연다.**
     *
     * 이미 열려 있으면 그 턴 안의 항목으로만 남긴다 — 서버가 `busy`로 거절할 입력이고,
     * 새 턴으로 세면 진행 중인 턴의 나머지가 남의 턴에 붙는다.
     */
    recordUser(text: string, mode: string, auto = false, skill?: string): void {
        this.recordUserInner(text, mode, auto, skill);
        this.onChange();
    }

    private recordUserInner(text: string, mode: string, auto: boolean, skill?: string): void {
        const at = this.now();
        if (!this.open) {
            this.turnSeq += 1;
            this.open = {
                id: this.turnSeq, startedAt: at, entries: [],
                blocks: new Map(), frozenBlocks: new Set(), progress: null, pending: new Set(),
            };
        }
        const entry: UserEntry = auto
            ? { kind: 'user', turn: this.open.id, at, text, mode, auto: true }
            : { kind: 'user', turn: this.open.id, at, text, mode };
        if (skill) entry.skill = skill;
        this.open.entries.push(entry);
    }

    /**
     * 실행 중 추가 지시(mid-turn-steering.html §08). **열린 턴이 없으면 기록하지 않는다** — `recordUser`처럼 턴을
     * 열면 `agent_complete`와 교차했을 때 추가 지시만 든 턴이 생기고, 그것을 닫을 `agent_complete`가 없어 다시 연
     * 탭이 영원히 실행 중이 된다. 모드는 그 턴의 것이다(보류분을 다음 메시지로 보낼 때 쓴다 — 모드 버튼은
     * 턴 도중 잠기지 않아 "지금 고른 모드"는 쓸 수 없다).
     * @returns 기록했는가
     */
    recordSteer(text: string, id: string): boolean {
        if (!this.open) return false;
        const mode = this.openTurnMode() ?? '';
        this.open.entries.push({ kind: 'user', turn: this.open.id, at: this.now(), text, mode, steer: id });
        this.onChange();
        return true;
    }

    /** 열린 턴을 연 사용자 메시지의 모드. 열린 턴이 없거나 사용자 항목이 없으면 null. */
    openTurnMode(): string | null {
        if (!this.open) return null;
        const first = this.open.entries.find((e) => e.kind === 'user' && !e.steer);
        return first && first.kind === 'user' ? first.mode : null;
    }

    /**
     * 서버가 `rejected: turn_ending`(또는 `not_running`)으로 돌려보냈고 **아직 처리하지 않은** 추가 지시 — 다음 메시지로 보낼
     * 것들(§08 경우 C). 같은 id의 마지막 `steer_status`로 판정하고, `steer_settled`에 오른 id는 뺀다.
     *
     * ⚠ 열린 턴만 보지 않는다 — 거절이 `agent_complete`보다 **늦게** 오면(서버의 run 태스크가 끝나기 직전) 그 지시와 상태는
     *   닫힌 쪽에 있다. 열린 턴만 보면 그 칩은 "다음 메시지로 보냄"에 영영 멈춘다(2026-10-12 실 동작 검증에서 확인한 틈).
     *   처리한 것은 `steer_settled`로 빠지므로 끝난 턴의 보류분이 나중에 다시 나가지 않는다.
     */
    pendingSteers(): { id: string; text: string; mode: string }[] {
        const all = this.open ? this.closed.concat(this.open.entries) : this.closed;
        const last = new Map<string, Record<string, any>>();
        const settled = new Set<string>();
        for (const e of all) {
            if (e.kind !== 'msg' || !e.payload) continue;
            if (e.type === 'steer_status' && e.payload.id) last.set(String(e.payload.id), e.payload);
            else if (e.type === 'steer_settled' && Array.isArray(e.payload.ids)) e.payload.ids.forEach((i: any) => settled.add(String(i)));
        }
        const out: { id: string; text: string; mode: string }[] = [];
        for (const e of all) {
            if (e.kind !== 'user' || !e.steer || settled.has(e.steer)) continue;
            const st = last.get(e.steer);
            if (st && st.state === 'rejected' && STEER_DEFER_REASONS.has(String(st.reason))) {
                out.push({ id: e.steer, text: e.text, mode: e.mode });
            }
        }
        return out;
    }

    /**
     * 방금 연 턴을 거둔다 — 확장이 스스로 보내려다 못 보낸 메시지(자동 이어가기). 그 턴에 사용자 항목
     * 하나뿐일 때만 거둔다(이미 다른 것이 붙었으면 그 턴은 실제로 일어난 일이다).
     */
    retractUser(): boolean {
        const t = this.open;
        if (!t || t.entries.length !== 1 || t.entries[0].kind !== 'user') return false;
        this.open = null;
        this.turnSeq -= 1;
        this.onChange();
        return true;
    }

    /**
     * 서버(또는 확장)가 채팅으로 보내는 메시지 1건을 기록한다.
     *
     * ⚠ **메시지를 고치지 않는다.** live로 나가는 것은 받은 그대로여야 한다 — 기록을 위해
     *   무언가를 얹으면 탭을 열어 둔 사용자의 동작이 바뀐다.
     */
    record(msg: { type: string; payload?: Record<string, any> }): void {
        this.recordInner(msg);
        this.onChange();
    }

    private recordInner(msg: { type: string; payload?: Record<string, any> }): void {
        const type = String(msg.type);
        const payload = msg.payload || {};

        if (type === 'reset_chat') {
            this.clear();
            return;
        }
        if (SNAPSHOT_TYPES.has(type) || ONE_SHOT_TYPES.has(type) || OUT_OF_BAND_TYPES.has(type)) return;

        if (type === 'agent_text') {
            this.recordAgentText(payload);
            return;
        }
        if (type === 'modified_file_diff') {
            this.recordDiff(payload);
            return;
        }
        if (type === 'agent_complete') {
            this.recordAgentComplete(payload);
            return;
        }
        if (type === 'status_update') {
            this.push(type, payload, payload.ui_visible === false || payload.transient === true);
            return;
        }
        if (type === 'agent_activity') {
            this.recordAgentActivity(payload);
            return;
        }
        if (type === 'progress_update') {
            this.recordProgress(payload);
            return;
        }
        if (PANEL_TYPES.has(type)) {
            this.push(type, payload, true);
            return;
        }
        if (REQUEST_TYPES.has(type)) {
            this.push(type, payload, false);
            const id = requestIdOf(payload);
            if (id && this.open) this.open.pending.add(id);
            return;
        }
        if (type === 'approval_resolved') {
            this.push(type, payload, false);
            const id = requestIdOf(payload);
            if (id && this.open) this.open.pending.delete(id);
            return;
        }
        if (TIMELINE_TYPES.has(type)) {
            this.push(type, payload, false);
            return;
        }

        if (!this.unknownTypes.has(type)) {
            this.unknownTypes.add(type);
            this.log(`⚠ transcript 버퍼: 분류표에 없는 메시지 '${type}' — 기록하지 않습니다`
                + ' (탭을 다시 열면 이 메시지는 재생되지 않습니다)');
        }
    }

    /** 사용자가 응답했고 서버로 **보내는 데 성공했다.** */
    resolveRequest(id: string, outcome: Record<string, any>): void {
        if (!id) return;
        const turn = this.open ? this.open.id : this.turnSeq;
        const entry: BufferEntry = { kind: 'request_outcome', turn, at: this.now(), id, outcome };
        if (this.open) {
            this.open.pending.delete(id);
            this.open.entries.push(entry);
        } else {
            this.closed.push(entry);
        }
        this.onChange();
    }

    /** 연결이 끊겼다 — 열린 턴이 있으면 회수 불가가 확정이다(서버가 그 턴을 취소한다). */
    noteDisconnected(reason: string): void {
        this.interrupt(reason);
        this.onChange();
    }

    /**
     * 새 세션이 시작됐다 — 이전 세션의 턴은 끝나지 않는다. 열려 있으면 닫는다.
     *
     * ⚠ **표식 없이** 닫는다. 끊기면 언제나 끊김 통지가 먼저 오고(`noteDisconnected`가
     *   표식을 남긴다), 여기까지 턴이 열린 채 오는 것은 **끊긴 상태에서 보낸 입력**뿐이다 —
     *   서버로 나간 적이 없는 턴이다. 열려 있던 탭은 이때 입력창만 풀고 아무 안내도 하지
     *   않으므로(`handleSessionInit`), 표식을 남기면 다시 연 탭에만 중단 안내가 뜬다.
     */
    noteSessionInit(): void {
        this.closeTurn();
        this.onChange();
    }

    reset(): void {
        this.clear();
        this.onChange();
    }

    private clear(): void {
        this.closed = [];
        this.open = null;
        this.truncated = false;
        this.diffWindow.clear();
    }

    /** 지금 열린 턴의 번호(없으면 0) — 새 대화가 시작될 때 그 대화의 화면이 어디서부터인지(Phase 4). */
    openTurnId(): number {
        return this.open ? this.open.id : 0;
    }

    /** 마지막 사용자 메시지의 모드 — 되살린 화면의 모드를 맞출 때. 없으면 null. 추가 지시는 그 턴의 모드를 복제하므로 같다. */
    lastUserMode(): string | null {
        const all = this.open ? this.closed.concat(this.open.entries) : this.closed;
        for (let i = all.length - 1; i >= 0; i--) {
            const e = all[i];
            if (e.kind === 'user') return e.mode;
        }
        return null;
    }

    /** 지금 시점의 복사본. 돌려준 뒤에 버퍼가 바뀌어도 이 값은 바뀌지 않는다. */
    snapshot(): ReplaySnapshot {
        const now = this.now();
        const age = (at: number) => Math.max(0, now - at);
        const copy = (entries: BufferEntry[]): ReplayEntry[] => entries.map((e) => {
            const { at, ...rest } = JSON.parse(JSON.stringify(e));
            return { ...rest, age: age(at) };
        });
        return {
            history: copy(this.closed),
            open: this.open
                ? {
                    started_age: age(this.open.startedAt),
                    entries: copy(this.open.entries),
                    pending: Array.from(this.open.pending),
                }
                : null,
            truncated: this.truncated,
        };
    }

    // ── 내부 ──

    private push(type: string, payload: Record<string, any>, panelOnly: boolean): MsgEntry | null {
        if (panelOnly && !this.open) return null;
        const turn = this.open ? this.open.id : this.turnSeq;
        const entry: MsgEntry = { kind: 'msg', turn, at: this.now(), type, payload };
        if (panelOnly) entry.panelOnly = true;
        (this.open ? this.open.entries : this.closed).push(entry);
        return entry;
    }

    /**
     * 스트리밍 델타를 블록당 한 항목으로 병합한다.
     *
     * webview는 같은 `block_id`의 델타를 세그먼트 하나에 누적하고 완결본이 오면 교체한다.
     * 같은 규칙으로 병합하면 결과 화면이 같고, 버퍼는 "토큰 수"가 아니라 "세그먼트 수"만큼만
     * 자란다. 첫 메시지가 만든 항목이 **그 자리를 지킨다** — 사이에 도구 카드가 끼어도
     * 뒤따르는 델타는 앞의 항목을 갱신한다(webview가 세그먼트를 제자리에서 고치는 것과 같다).
     */
    private recordAgentText(payload: Record<string, any>): void {
        const bid = payload.block_id;
        const text = payload.text || '';
        if (!this.open || bid === undefined || bid === null || !text) {
            this.push('agent_text', payload, false);
            return;
        }
        const key = `${payload.channel === 'reasoning' ? 'r' : 'a'}:${String(bid)}`;
        if (this.open.frozenBlocks.has(key)) {
            this.push('agent_text', payload, false);
            return;
        }
        if (payload.is_final && payload.delta) {
            this.open.frozenBlocks.add(key);
            this.push('agent_text', payload, false);
            return;
        }
        const prev = this.open.blocks.get(key);
        if (!prev) {
            const entry = this.push('agent_text', { ...payload, delta: false }, false);
            if (entry) this.open.blocks.set(key, entry);
            return;
        }
        const merged = payload.delta ? (prev.payload.text || '') + text : text;
        prev.payload = { ...payload, text: merged, delta: false };
    }

    /**
     * 같은 파일의 diff는 마지막 하나만 쓴다 — webview의 `pendingDiffs`가 그렇게 든다.
     *
     * ⚠ 앞의 항목을 **제자리에서 고치지 말 것.** 그 항목이 끊긴 턴의 것이면 옛 턴 번호를
     *   단 채 남아, 그 턴이 축출될 때 **지금 턴의 diff가 함께 버려진다.** 앞의 것을 빼고
     *   지금 자리에 새로 넣는다(위치는 화면에 영향이 없다 — webview는 파일별 최신만 든다).
     */
    private recordDiff(payload: Record<string, any>): void {
        const key = String(payload.file_path || '');
        const prev = key ? this.diffWindow.get(key) : undefined;
        if (prev) this.remove(new Set<BufferEntry>([prev]));
        const entry = this.push('modified_file_diff', payload, false);
        if (entry && key) this.diffWindow.set(key, entry);
    }

    private remove(dead: Set<BufferEntry>): void {
        if (dead.size === 0) return;
        this.closed = this.closed.filter((e) => !dead.has(e));
        if (this.open) this.open.entries = this.open.entries.filter((e) => !dead.has(e));
    }

    private recordAgentComplete(payload: Record<string, any>): void {
        const usesWindow = hasItems(payload.modified_files) && !hasKeys(payload.diffs);
        if (!usesWindow) this.remove(new Set<BufferEntry>(this.diffWindow.values()));
        this.diffWindow.clear();
        this.push('agent_complete', payload, false);
        this.closeTurn();
    }

    private recordAgentActivity(payload: Record<string, any>): void {
        if (payload.event !== 'end') {
            this.push('agent_activity', payload, true);
            return;
        }
        const id = payload.agent_id;
        if (this.open && id) {
            this.open.entries = this.open.entries.filter((e) => !(
                e.kind === 'msg' && e.panelOnly && e.type === 'agent_activity'
                && e.payload.agent_id === id));
        }
        this.push('agent_activity', payload, false);
    }

    /** `onProgress()`는 상태를 통째로 덮어쓴다 — 최신 1건이면 충분하다. */
    private recordProgress(payload: Record<string, any>): void {
        if (!this.open) return;
        if (this.open.progress) {
            this.open.progress.payload = payload;
            this.open.progress.at = this.now();
            return;
        }
        this.open.progress = this.push('progress_update', payload, true);
    }

    private interrupt(reason: string): void {
        if (!this.open) return;
        this.open.entries.push({
            kind: 'turn_interrupted', turn: this.open.id, at: this.now(), reason,
        });
        this.diffWindow.clear();
        this.closeTurn();
    }

    private closeTurn(): void {
        const turn = this.open;
        if (!turn) return;
        this.open = null;
        const kept = turn.entries.filter((e) => !(e.kind === 'msg' && e.panelOnly));
        const bytes = sizeOf(kept);
        if (bytes > this.maxBytes) {
            this.log(`transcript 버퍼: 턴 하나가 보관 상한을 넘었습니다`
                + ` (${bytes}B > ${this.maxBytes}B, 항목 ${kept.length}건)`);
        }
        this.closed.push(...kept);
        this.evict();
    }

    /**
     * 상한을 넘으면 가장 오래된 턴을 **통째로** 버린다.
     *
     * ⚠ 메시지 단위로 자르지 말 것 — `tool_call_start` 없는 `tool_call_update`처럼 턴이
     *   중간에 끊긴다. 가장 최근 턴은 버리지 않는다(방금 받은 답변이 사라지면 안 된다).
     */
    private evict(): void {
        const sizes = new Map<number, number>();
        for (const e of this.closed) {
            sizes.set(e.turn, (sizes.get(e.turn) || 0) + sizeOf([e]));
        }
        const turns = Array.from(sizes.keys()).sort((a, b) => a - b);
        let total = 0;
        for (const n of sizes.values()) total += n;

        const drop = new Set<number>();
        while (turns.length - drop.size > 1
                && (total > this.maxBytes || turns.length - drop.size > this.maxTurns)) {
            const oldest = turns[drop.size];
            drop.add(oldest);
            total -= sizes.get(oldest) || 0;
        }
        if (drop.size === 0) return;

        this.closed = this.closed.filter((e) => !drop.has(e.turn));
        this.truncated = true;
        for (const [key, entry] of Array.from(this.diffWindow.entries())) {
            if (drop.has(entry.turn)) this.diffWindow.delete(key);
        }
    }
}

const ENTRY_KINDS = new Set(['user', 'msg', 'turn_interrupted', 'request_outcome']);

/** 디스크에서 읽은 항목이 버퍼 항목의 형식인가(되살리기 전용). */
function isEntry(e: any): e is BufferEntry {
    if (!e || typeof e !== 'object' || !ENTRY_KINDS.has(e.kind)) return false;
    if (!Number.isInteger(e.turn) || typeof e.at !== 'number') return false;
    switch (e.kind) {
        case 'user': return typeof e.text === 'string' && typeof e.mode === 'string';
        case 'msg': return typeof e.type === 'string' && !!e.payload && typeof e.payload === 'object';
        case 'turn_interrupted': return typeof e.reason === 'string';
        default: return typeof e.id === 'string' && !!e.outcome && typeof e.outcome === 'object';
    }
}

function sizeOf(entries: BufferEntry[]): number {
    let n = 0;
    for (const e of entries) n += JSON.stringify(e).length;
    return n;
}
