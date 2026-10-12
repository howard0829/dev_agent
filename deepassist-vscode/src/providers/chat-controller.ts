/**
 * DeepAssist 채팅 컨트롤러.
 *
 * 채팅 상태(apps, 첨부, 연결 정보, 대화 사본)와 webview ↔ ws-client 메시지 라우팅을
 * 한 인스턴스에 둔다. **webview는 닫혔다 열릴 수 있고 이 인스턴스는 그 사이에도 산다** —
 * 그래서 대화의 사본을 여기(`TranscriptBuffer`)가 들고, 새로 열린 webview에 다시 보낸다.
 *
 * - attach(webview): webview의 메시지를 받기 시작한다. 반환된 Disposable로 분리.
 * - postMessage(msg): **기록하고**, ready인 webview에 전달한다.
 * - webview_ready 수신 시: 스냅샷 → 대화 리플레이 → 예약된 포커스 순으로 보낸 뒤 그 webview를
 *   live 대상으로 등록한다(`_onWebviewReady`).
 *
 * ⚠ **attach ≠ ready.** webview는 `webview_ready`를 보낸 뒤에만 live 대상이다. 그 전에 온
 *   메시지는 기록만 되고 ready 시점의 리플레이로 전달된다. 경계를 ready 하나로 두어야
 *   "스크립트가 뜨기 전에 간 메시지"가 유실되지도 두 번 그려지지도 않는다.
 *
 * 설계: `docs/design/chat-surface-placement.html` §05 · §06.
 */

import * as vscode from 'vscode';
import * as fs from 'fs';
import { WSClient, WSMessage, ConnectionInfo } from '../connection/ws-client';
import { resolveWorkspace } from '../util/workspace-default';
import { BufferState, TranscriptBuffer, requestIdOf } from './transcript-buffer';
import type { ContinueOffer } from '../transcript/sdk-transcript-sync';

/** 세션 기록 동기화가 보는 턴 경계(`SdkTranscriptSync`). 테스트 스텁은 일부만 구현해도 된다. */
export interface TurnCounter {
    nextTurn(): number;
    confirmSent(turn: number): void;
    noteUserMessage?(auto: boolean, mode: string, prompt?: string, skill?: string): void;
    noteStopRequested?(): void;
}

/** webview의 `applyConnectionInfo`가 끊김을 알릴 때 쓰는 문구와 같아야 한다 — 같은 끊김이
 *  열려 있던 탭과 다시 연 탭에서 다르게 읽히면 안 된다(`test/chat-replay.test.js`가 고정). */
const DISCONNECT_REASON = '서버 연결이 끊겼습니다';

/** 사용자 응답을 기다리는 요청. 아무 webview도 없을 때 오면 채팅을 열어야 한다. */
const REQUEST_TYPES = new Set(['approval_request', 'clarification_request']);

/** 추가 지시 거절 사유 가운데 "다음 메시지로 보낸다"로 처리하는 것(mid-turn-steering.html §09). 버퍼와 같은 집합. */
const DEFER_REASONS = new Set(['turn_ending', 'not_running']);

/** webview가 "다시 보내기"·보류분 전송에 실어 보내는 원래 칩 — 확장이 전송 결과와 함께 `steer_settled`로 기록한다. */
interface Settles { ids: string[]; how: string }

function parseSettles(v: any): Settles | null {
    if (!v || typeof v !== 'object' || !Array.isArray(v.ids)) return null;
    const ids = v.ids.filter((i: any) => typeof i === 'string' && i).map(String);
    if (ids.length === 0) return null;
    return { ids, how: typeof v.how === 'string' ? v.how : 'manual' };
}

/** editor에서 선택한 코드 영역. user_message.attached_snippets로 서버 전달. */
export interface SnippetAttachment {
    file: string;        // 절대 경로
    start_line: number;  // 1-based
    end_line: number;    // 1-based, inclusive
    text: string;        // 선택 영역 본문 (서버가 prompt에 직접 임베드)
}

export class ChatController {
    /** live 대상 — `webview_ready`를 보낸 webview만 든다. */
    private ready: Set<vscode.Webview> = new Set();
    private buffer: TranscriptBuffer;
    /** ready webview가 없을 때 받은 포커스 요청. 다음 ready에서 보낸다. */
    private pendingFocus = false;

    private apps: any[] = [];
    private currentApp: string = 'deep_assist';
    /** 사용자가 앱을 **고른 적이 있는가.** 없으면 새 webview가 스스로 기본값을 정하게 둔다. */
    private appChosen = false;
    /** 사용자가 고른 모드. 모르면 null — 새 webview의 기본값을 덮지 않는다. */
    private currentMode: 'agent' | 'chat' | null = null;
    private attachedPaths: string[] = [];
    private attachedSnippets: SnippetAttachment[] = [];
    private lastConnectionInfo: ConnectionInfo | null = null;
    /** 세션 기록 동기화의 턴 번호(설계 §06). 확장이 `setTurnCounter`로 넣는다 — 없으면 번호를 싣지 않는다. */
    private turnCounter?: TurnCounter;
    /** 이전 대화 복원 중(D15) — `connection_state.restoring`으로 webview의 전송을 막는다. */
    private restoring = false;
    /**
     * 지금 연결에서 `session_init`을 받았는가. 소켓이 열린 뒤 `session_init`까지의 틈에 보낸 메시지는 복원보다 먼저
     * 서버에 닿아 복원을 `late`로 지게 하고, 첫 연결이면 대화가 아예 저장되지 않았다(2026-10-11 검증). webview는
     * `connection_state.session_ready`가 참일 때만 보낸다.
     */
    private sessionReady = false;
    /**
     * 대화 전환 중(Phase 4) — 고르고 나서 새 session_init까지 전송을 막는다(`restoring`과 같은 표시로 실린다). 그 사이에
     * 보낸 메시지는 이전 대화의 턴으로 나갔다가 재연결에 죽고, 끊김 표시가 새 대화의 meta에 적혔다(2026-10-11 검증).
     */
    private switching = false;
    private beforeReset?: (screen: () => { history: unknown; open: unknown }) => void;
    /** 떠 있는 이어가기 제안(D14). 다시 연 탭에도 보낸다 — 언제나 `auto: false`로 저장한다. */
    private continueOffer: ContinueOffer | null = null;
    /** webview가 판단할 자동 이어가기 — 입력창은 webview만 안다(D17 ④). 그 응답 1건만 auto로 받는다. */
    private pendingAuto: ContinueOffer | null = null;
    private log?: (message: string) => void;
    private transcriptListener?: () => void;
    private showConversations?: () => void;
    private lastSessionInit: WSMessage | null = null;
    /**
     * 이 연결의 마지막 내 스킬 동기화 결과 — 다시 연 탭에 session_init 뒤로 보낸다. ⚠ session_init마다 비운다: 안 비우면
     * 탭을 닫은 채 재접속한 뒤 탭을 열 때 새 session_init 다음에 이전 연결의 결과가 가서 `mine:*` 칩이 잘못 살아난다
     * (webview는 보낸 seq를 모른다 — skills-ui.html S18 · V18).
     */
    private lastSkillsResult: WSMessage | null = null;
    /** `/` 팝업 바닥의 "＋ 새 스킬 만들기" 같은 내 스킬 동작 — 확장이 `setSkillAction`으로 넣는다. */
    private skillAction?: (action: string) => void;
    /** webview에 `steer_resend`로 넘겼고 결과(`settles` · `steer_resend_failed`)를 아직 받지 못한 추가 지시 id. */
    private resendInFlight: Set<string> = new Set();

    constructor(
        private wsClient: WSClient,
        private onUserMessageHandler?: () => void,
        private onModifiedFileAction?: (action: string, path: string, extra?: { reason?: string | null }) => void,
        private onResetChat?: () => void,
        private onOpenSettings?: () => void,
        /**
         * 채팅을 **열어 달라.** 사용자 응답이 필요한 요청이 왔는데 볼 수 있는 webview가 없을
         * 때 부른다 — 탭이 닫혀 있으면 요청이 아무에게도 보이지 않은 채 서버 타임아웃까지
         * 매달린다. 패널 provider가 이 컨트롤러보다 나중에 만들어지므로 콜백으로 받는다.
         */
        private onNeedSurface?: () => void,
        log?: (message: string) => void,
    ) {
        this.log = log;
        this.buffer = new TranscriptBuffer({ log, onChange: () => this.transcriptListener?.() });
    }

    /**
     * webview의 메시지를 받기 시작한다. 호출자가 자체 dispose 훅에서 반환 Disposable을
     * dispose해야 함. ⚠ 여기서는 live 대상으로 등록하지 **않는다** — `webview_ready`가 한다.
     */
    attach(webview: vscode.Webview): vscode.Disposable {
        const sub = webview.onDidReceiveMessage(async (msg) => {
            await this._handleWebviewMessage(msg, webview);
        });
        return new vscode.Disposable(() => {
            this.ready.delete(webview);
            sub.dispose();
        });
    }

    /** Extension → webview. **기록하고**, ready인 webview에 전달한다. */
    postMessage(msg: WSMessage): void {
        if (msg.type === 'session_init') {
            this.lastSessionInit = msg;
            this.lastSkillsResult = null;           // 이전 연결의 동기화 결과를 재생하지 않는다(S18)
            this.sessionReady = true;
            this.switching = false;                 // 새 세션 — 전환이 끝났다
            // 새 세션이면 이전 세션의 턴은 끝나지 않는다 — 열려 있으면 여기서 닫는다.
            this.buffer.noteSessionInit();
        }
        if (msg.type === 'skills_sync_result') this.lastSkillsResult = msg;
        this.buffer.record(msg);
        if (this.ready.size === 0 && REQUEST_TYPES.has(String(msg.type))) {
            this.onNeedSurface?.();
        }
        // ⚠ 받은 그대로 보낸다 — 기록을 위해 메시지를 고치면 열어 둔 탭의 동작이 바뀐다.
        this._broadcast(msg);
        // session_init이 바꾼 sessionReady·switching을 열린 탭에 알린다. webview의 `restoring`과 상태 라벨은
        // connection_state로만 바뀌므로, 보내지 않으면 직전 값(연결 중·전환 중)이 남아 전송이 막힌다.
        if (msg.type === 'session_init' && this.lastConnectionInfo) {
            this._broadcast({ type: 'connection_state' as any, payload: this._connectionPayload() });
        }
        // 닫힌 창에 온 추가 지시(§08 경우 C)의 처리 시점 — 턴이 끝났을 때, 또는 턴이 이미 끝난 뒤 거절이 늦게 왔을 때.
        if (msg.type === 'agent_complete') {
            this._settleDeferredSteers(!!(msg.payload && msg.payload.stopped));
        } else if (msg.type === 'steer_status' && msg.payload && msg.payload.state === 'rejected'
                && DEFER_REASONS.has(String(msg.payload.reason)) && !this.buffer.hasOpenTurn()) {
            this._settleDeferredSteers(false);
        }
    }

    /**
     * 보류한 추가 지시를 처리한다 — 중지한 턴이면 보내지 않고(사용자가 멈춘 작업을 그 지시로 다시 시작하면 안 된다), 아니면
     * **한 번에** 새 메시지로 보낸다(여러 건이면 빈 줄로 이어 붙인다 · 모드는 그 지시가 들어간 턴의 것).
     *
     * ⚠ 처리 결과는 언제나 `steer_settled`로 **기록하고** 보낸다(`_settle`). webview에만 남기면 탭을 다시 열었을 때 이미 보낸
     *   지시에 "다시 보내기"가 되살아나고, 보류분이 다음 턴 끝에 또 나간다(2026-10-12 실 동작 검증 — 개정 4).
     *
     * 열린 webview가 있으면 webview가 보낸다(`steer_resend` → `submitPrompt`) — 말풍선을 세우고 입력을 잠그는 것은 webview의
     * 일이고, 확장이 직접 보내면 열린 탭은 새 턴이 시작된 줄 모른다. 그 결과는 `user_message.settles`(보냈다) 또는
     * `steer_resend_failed`(webview가 보낼 수 없었다)로 돌아온다. 없으면 자동 이어가기(D14)와 같이 확장이 직접 보낸다.
     * `steer_resend`는 기록하지 않는다(재생되면 다시 보낸다). 돌아오기 전의 중복 처리는 `resendInFlight`가 막는다.
     */
    private _settleDeferredSteers(stopped: boolean): void {
        const items = this.buffer.pendingSteers().filter((i) => !this.resendInFlight.has(i.id));
        if (items.length === 0) return;
        const ids = items.map((i) => i.id);
        if (stopped) {
            this._settle(ids, false, 'stopped');
            return;
        }
        const prompt = items.map((i) => i.text).join('\n\n');
        const mode = items[0].mode;
        const m: 'agent' | 'chat' = mode === 'chat' ? 'chat' : mode === 'agent' ? 'agent' : (this.currentMode || 'agent');
        ids.forEach((i) => this.resendInFlight.add(i));
        const first = this.ready.values().next().value as vscode.Webview | undefined;
        if (first) {
            first.postMessage({ type: 'steer_resend', payload: { ids, prompt, mode: m } });
            return;
        }
        const sent = this._sendUserPrompt(prompt, m, this.currentApp, { direct: true });
        this.log?.(`추가 지시 ${items.length}건을 다음 메시지로 ${sent ? '보냈다' : '보내지 못했다'}(열린 탭 없음)`);
        this._settle(ids, sent, 'deferred');
    }

    /** 종결된 칩의 처리 결과를 기록하고 보낸다 — live와 재생이 같은 `dispatch('steer_settled')`를 돈다. */
    private _settle(ids: string[], sent: boolean, how: string): void {
        if (ids.length === 0) return;
        ids.forEach((i) => this.resendInFlight.delete(i));
        this.postMessage({ type: 'steer_settled' as any, payload: { ids, sent, how } });
    }

    /**
     * 실행 중 추가 지시(mid-turn-steering.html §08). `_sendUserPrompt`와 **다른 경로**다 — 그쪽의 부수효과(모드 갱신 ·
     * 턴 번호 · 자동 이어가기 횟수 · 첨부 비움 · 상태바 "실행 중")는 전부 새 턴 전제라 하나도 맞지 않는다.
     * 첨부는 다음 턴용으로 남긴다(D8). 열린 턴이 없으면 서버에 묻지 않고 `not_running`으로 돌려준다 — 서버의 답과
     * 같고, 버퍼가 턴을 열지 않게 한다(그 거절이 곧바로 다음 메시지 경로를 탄다). 전송 실패도 같은 `steer_status`
     * 경로로 기록+전달한다. `settles`는 "다시 보내기"로 보낸 경우 원래 칩의 id다.
     */
    private _sendSteer(id: string, text: string, settles: Settles | null): void {
        if (!id || !text) return;
        const reject = (reason: string) =>
            this.postMessage({ type: 'steer_status', payload: { id, state: 'rejected', reason } });
        if (!this.buffer.recordSteer(text, id)) {
            this.log?.(`추가 지시 — 열린 턴이 없어 다음 메시지로 돌린다(id=${id})`);
            // 원래 칩은 이 새 지시가 대신 나간다(곧 다음 메시지 경로를 탄다) — 먼저 정리해 두 칩이 함께 남지 않게 한다.
            if (settles) this._settle(settles.ids, true, settles.how);
            reject('not_running');
            return;
        }
        const ok = this.wsClient.send('user_steer', id, { prompt: text });
        if (settles) this._settle(settles.ids, ok, settles.how);
        if (!ok) reject('disconnected');
    }

    /** 연결 상태 변경 — ConnectionInfo 전체를 전달 (단, session_init과 분리) */
    notifyConnection(info: ConnectionInfo): void {
        // 끊겼거나 새로 붙었다 — 이 연결의 session_init을 아직 받지 못했다.
        if (!info.connected || !this.lastConnectionInfo?.connected) this.sessionReady = false;
        this.lastConnectionInfo = info;
        // 끊기면 서버가 그 턴을 취소한다 — `agent_complete`는 오지 않는다. 열려 있던 webview는
        // 이 메시지를 받고 스스로 마감하고, 버퍼는 **다음에 열릴 탭**을 위해 표식을 남긴다.
        if (!info.connected) this.buffer.noteDisconnected(DISCONNECT_REASON);
        this._broadcast({ type: 'connection_state' as any, payload: this._connectionPayload() });
    }

    /** 연결 상태 + 복원 중 표시. 끊긴 동안에는 복원 중이 아니다(끊김이 먼저 보여야 한다). */
    private _connectionPayload(): any {
        const info = this.lastConnectionInfo;
        return {
            ...(info || {}),
            restoring: !!info?.connected && (this.restoring || this.switching),
            session_ready: !!info?.connected && this.sessionReady,
        };
    }

    /** 이전 대화 복원 중 표시(D15) — 켜져 있는 동안 webview는 전송을 막고 입력을 보존한다. */
    setRestoring(on: boolean): void {
        if (this.restoring === on) return;
        this.restoring = on;
        if (this.lastConnectionInfo) {
            this._broadcast({ type: 'connection_state' as any, payload: this._connectionPayload() });
        }
    }

    /**
     * 이어가기 제안(D14).
     *
     * `auto`(D17 ①②③⑤⑥⑦ 통과)이면 남은 ④ — 입력창·첨부 — 를 본 뒤 보낸다.
     * - **열린 webview가 있으면 webview가 판단해 보낸다.** 입력창은 webview 스레드의 상태라, 확장이
     *   보고를 받아 판단하면 그 왕복 사이의 타이핑과 경합한다(2026-10-10 검증). webview는 비었으면
     *   `user_message{auto}`로 보내고, 아니면 이유를 단 제안으로 내린다.
     * - **열린 webview가 없으면 확장이 보낸다** — 쓰던 글도 없다(탭이 닫히면 입력창도 사라진다).
     * 첨부가 남아 있으면 어느 쪽이든 제안만 띄운다 — 자동 메시지가 그 첨부를 싣고 나가면 안 된다.
     */
    setContinueOffer(offer: ContinueOffer | null): void {
        this.pendingAuto = null;
        if (!offer) {
            if (!this.continueOffer) return;
            this.continueOffer = null;
            this._broadcast({ type: 'continue_offer' as any, payload: { active: false } });
            return;
        }
        if (offer.auto) {
            const attached = this.attachedPaths.length > 0 || this.attachedSnippets.length > 0;
            if (attached) {
                offer = { ...offer, auto: false, reason: '첨부한 파일이 있습니다' };
            } else if (this.ready.size > 0) {
                this.pendingAuto = offer;
                // 저장본은 제안이다 — 다시 연 탭이 자동 전송을 되풀이하면 안 된다. 이유는 webview가
                // 거절하면 `continue_declined`로 채운다.
                this.continueOffer = { ...offer, auto: false, reason: '' };
                this._broadcast({ type: 'continue_offer' as any, payload: offer as any });
                return;
            } else if (this._startAutoTurn(offer)) {
                return;
            } else {
                offer = { ...offer, auto: false, reason: '자동 이어가기 메시지를 보내지 못했습니다' };
            }
        }
        this.continueOffer = offer;
        this._broadcast({ type: 'continue_offer' as any, payload: offer as any });
    }

    /** 열린 webview가 없을 때 — 확장이 보낸다. 다시 열린 탭은 버퍼의 사용자 항목(auto)으로 그린다. */
    private _startAutoTurn(offer: ContinueOffer): boolean {
        if (!this.lastConnectionInfo?.connected || !this.sessionReady || this.restoring) return false;
        const mode = offer.mode === 'chat' || offer.mode === 'agent' ? offer.mode : (this.currentMode || 'agent');
        return this._sendUserPrompt(offer.prompt, mode, this.currentApp, { auto: true, direct: true });
    }

    private _broadcast(msg: WSMessage): void {
        for (const w of this.ready) w.postMessage(msg);
    }

    /** 대화 전환 중 표시(Phase 4) — 켜면 webview가 전송을 막는다. 다음 session_init이 끈다. */
    setSwitching(on: boolean): void {
        if (this.switching === on) return;
        this.switching = on;
        if (this.lastConnectionInfo) {
            this._broadcast({ type: 'connection_state' as any, payload: this._connectionPayload() });
        }
    }

    /** 새로고침이 화면 사본을 비우기 **직전**(Phase 4 — 보관 정책이면 그 화면을 대화에 남긴다). 화면은 부를 때 만든다. */
    onBeforeReset(handler: (screen: () => { history: unknown; open: unknown }) => void): void {
        this.beforeReset = handler;
    }

    /** 지금 화면 사본의 열린 턴 번호(세션 기록이 새 대화의 화면 시작점을 남긴다). */
    currentTurnId(): number {
        return this.buffer.openTurnId();
    }

    /** 채팅 헤더의 "대화 목록" 버튼(Phase 4). */
    onShowConversations(handler: () => void): void {
        this.showConversations = handler;
    }

    /**
     * 화면 사본을 통째로 바꾼다 — 목록에서 다른 대화를 골랐거나 새 대화를 시작했다(Phase 4). `state`가 null이면 비운다.
     * 열린 탭에는 ready 절차를 다시 돌려 바뀐 사본을 리플레이한다(리플레이는 화면을 비우고 시작한다 — 같은 webview가
     * ready를 다시 보내는 경우와 같은 길이다). 떠 있던 제안은 내린다.
     */
    replaceScreen(state: unknown | null, interruptedReason: string): void {
        // 다른 대화다 — 이전 대화를 위해 붙여 둔 첨부가 따라가지 않게 비운다(새로고침과 같다).
        this.attachedPaths = [];
        this.attachedSnippets = [];
        this._broadcastContextUpdate();
        if (state) {
            if (!this.buffer.importState(state as BufferState, interruptedReason)) this.buffer.reset();
        } else {
            this.buffer.reset();
        }
        const mode = this.buffer.lastUserMode();
        if (mode === 'agent' || mode === 'chat') this.currentMode = mode;
        this.setContinueOffer(null);
        for (const w of Array.from(this.ready)) this._onWebviewReady(w);
    }

    /** 화면 사본이 바뀔 때마다(Phase 3 저장). */
    onTranscriptChange(listener: () => void): void {
        this.transcriptListener = listener;
    }

    /** 화면 사본 저장 쪽이 읽는 면(판번호 · 끝난 턴 · 열린 턴). */
    screenSource(): { revisions(): { history: number; open: number }; exportHistory(): unknown; exportOpen(): unknown } {
        return {
            revisions: () => this.buffer.revisions(),
            exportHistory: () => this.buffer.exportHistory(),
            exportOpen: () => this.buffer.exportOpen(),
        };
    }

    exportScreen(): BufferState {
        return this.buffer.exportState();
    }

    /**
     * 디스크의 화면 사본을 되살린다(Phase 3). ⚠ 확장 기동 직후, **webview가 붙기 전에만** — 붙은 뒤에
     * 버퍼를 바꾸면 열려 있는 탭은 그것을 모른다(리플레이는 ready 때 한 번이다).
     */
    restoreScreen(state: unknown, interruptedReason: string): boolean {
        if (this.ready.size > 0) {
            this.log?.('화면 사본 복원 생략 — 이미 열린 채팅이 있다');
            return false;
        }
        const ok = this.buffer.importState(state as BufferState, interruptedReason);
        // 모드도 되살린 화면에 맞춘다 — 다시 연 탭은 `mode_sync`로 받는다(마지막으로 보낸 메시지의 모드).
        const mode = ok ? this.buffer.lastUserMode() : null;
        if (mode === 'agent' || mode === 'chat') this.currentMode = mode;
        return ok;
    }

    setTurnCounter(counter: TurnCounter): void {
        this.turnCounter = counter;
    }

    setSkillAction(fn: (action: string) => void): void {
        this.skillAction = fn;
    }

    getApps(): any[] { return this.apps; }
    getCurrentApp(): any { return this.apps.find((a) => a.id === this.currentApp); }
    setApps(apps: any[]): void { this.apps = apps; }

    switchApp(appId: string): void {
        this.currentApp = appId;
        this.appChosen = true;
        this.postMessage({
            type: 'app_switched' as any,
            payload: { app: appId },
        });
    }

    /**
     * 입력창에 포커스. 채팅을 여는 것은 호출자 몫이다(`ChatPanelProvider.reveal()`).
     *
     * 방금 만든 패널은 아직 스크립트가 뜨지 않았다 — 그때는 **예약**해 두고 ready 절차가
     * 보낸다. 예약하지 않으면 "단축키로 열었는데 커서가 안 간다"가 된다.
     */
    focusInput(): void {
        if (this.ready.size === 0) {
            this.pendingFocus = true;
            return;
        }
        this._broadcast({ type: 'focus_input' as any, payload: {} });
    }

    /**
     * 외부(우클릭 명령 등)에서 파일/폴더를 컨텍스트에 첨부. 중복 제거.
     *
     * ⚠ **존재하지 않는 경로는 첨부하지 않는다.** 첨부 경로는 서버 프롬프트에 "이 파일을 보라"는
     * 사실로 실려 나가고(orchestrator._augment_prompt), 서버는 클라 파일시스템을 볼 수 없어
     * 검증할 방법이 없다. 실측(2026-08-07)에서 사용자 PC에 없는 경로를 모델이 사실로 믿고
     * read→bash를 4회 반복하며 턴 하나를 통째로 태웠다 — 존재 여부를 아는 쪽은 여기뿐이다.
     */
    attachPaths(paths: string[]): void {
        const set = new Set(this.attachedPaths);
        const missing: string[] = [];
        for (const p of paths) {
            // 동기 검사지만 stat 1회(로컬 경로)라 확장 호스트 정체는 무시할 수준이고,
            // 우클릭 첨부는 사용자 조작 시점의 1회성 호출이다.
            let exists = false;
            try { exists = fs.existsSync(p); } catch (_) { exists = false; }
            if (exists) set.add(p);
            else missing.push(p);
        }
        this.attachedPaths = Array.from(set);
        if (missing.length > 0) {
            const head = missing.slice(0, 3).join(', ');
            const more = missing.length > 3 ? ` 외 ${missing.length - 3}건` : '';
            vscode.window.showWarningMessage(
                `첨부하지 않았습니다 — 경로를 찾을 수 없습니다: ${head}${more}`);
        }
        this._broadcastContextUpdate();
    }

    /** editor에서 선택한 코드 영역을 스니펫으로 첨부. 같은 (file, range) 중복은 무시. */
    attachSnippet(snippet: SnippetAttachment): void {
        const dup = this.attachedSnippets.find(
            (s) => s.file === snippet.file
                && s.start_line === snippet.start_line
                && s.end_line === snippet.end_line,
        );
        if (dup) return;
        this.attachedSnippets.push(snippet);
        this._broadcastContextUpdate();
    }

    private _broadcastContextUpdate(): void {
        this.postMessage({
            type: 'context_update' as any,
            payload: this._buildContextPayload(),
        });
    }

    private _buildContextPayload(): Record<string, any> {
        return {
            attached_paths: this.attachedPaths,
            // 스니펫은 본문(text) 제외하고 메타만 전송 — webview 표시에는 라벨만
            // 필요하고 body는 전송 시 사용. 본문이 길면 webview 메모리 낭비.
            attached_snippets: this.attachedSnippets.map((s) => ({
                file: s.file,
                start_line: s.start_line,
                end_line: s.end_line,
                preview: s.text.slice(0, 80).replace(/\n/g, ' '),
            })),
        };
    }

    /**
     * **지금 값**을 그 webview에만 보낸다 — apps(session_init) · 컨텍스트 · 사용자가 고른
     * 앱과 모드. 대화 본문은 여기가 아니라 리플레이가, 연결 상태는 리플레이 **뒤에** 보낸다.
     */
    private _syncSnapshotTo(webview: vscode.Webview): void {
        if (this.lastSessionInit) {
            webview.postMessage(this.lastSessionInit);
        }
        // 내 스킬 동기화 결과는 session_init **뒤에** — webview의 session_init 처리가 결과를 비운다.
        if (this.lastSkillsResult) {
            webview.postMessage(this.lastSkillsResult);
        }
        webview.postMessage({
            type: 'context_update' as any,
            payload: this._buildContextPayload(),
        });
        // 앱·모드는 webview의 로컬 상태라 탭과 함께 사라진다. 사용자가 **고른 적이 있을 때만**
        // 되돌린다 — 모르는 값을 보내면 새 webview가 스스로 정한 기본값을 덮는다.
        if (this.appChosen) {
            webview.postMessage({ type: 'app_switched', payload: { app: this.currentApp } });
        }
        if (this.currentMode) {
            webview.postMessage({ type: 'mode_sync', payload: { mode: this.currentMode } });
        }
    }

    /**
     * 새로 뜬 webview를 현재 상태로 맞추고 live 대상으로 등록한다.
     *
     * ⚠ **순서가 계약이다.** 스냅샷의 `session_init`은 입력창을 풀고, 리플레이는 턴이 열려
     *   있으면 다시 잠근다 — 뒤집으면 실행 중인데 입력창이 열린다.
     * ⚠ **연결 상태는 리플레이 뒤에 보낸다.** 리플레이는 화면을 비우고 시작한다(같은
     *   webview가 ready를 두 번 보내도 대화가 두 번 그려지지 않게). 연결 상태가 그리는
     *   "서버에 연결할 수 없습니다" 안내가 그 앞에 있으면 함께 지워진다.
     * ⚠ **중간에 `await`를 넣지 말 것.** 이 함수가 동기로 끝나기 때문에 그 사이에 live
     *   메시지가 끼지 못한다. `postMessage`는 부르는 순간의 내용을 복사해 보내므로, 그
     *   순간까지가 리플레이이고 등록 뒤가 live다 — 경계가 하나라 겹침도 빠짐도 없다.
     */
    private _onWebviewReady(webview: vscode.Webview): void {
        // 내용만 다시 로드된 webview는 같은 객체로 ready를 또 보낸다 — 준비가 끝날 때까지
        // live 대상에서 뺀다(아래는 동기로 끝나므로 그 사이에 빠지는 메시지는 없다).
        this.ready.delete(webview);
        this._syncSnapshotTo(webview);
        webview.postMessage({ type: 'transcript_replay', payload: this.buffer.snapshot() });
        if (this.lastConnectionInfo) {
            webview.postMessage({
                type: 'connection_state' as any,
                payload: this._connectionPayload(),
            });
        }
        if (this.continueOffer) {
            webview.postMessage({ type: 'continue_offer' as any, payload: this.continueOffer as any });
        }
        if (this.pendingFocus) {
            this.pendingFocus = false;
            webview.postMessage({ type: 'focus_input', payload: {} });
        }
        this.ready.add(webview);
    }

    /**
     * 사용자 메시지 전송 — webview의 `user_message`와 자동 이어가기(`auto`)가 같은 경로를 탄다.
     * @returns 실제로 전송됐는가
     */
    private _sendUserPrompt(prompt: string, mode: 'agent' | 'chat', app: string,
                            opts: { auto?: boolean; direct?: boolean; skill?: string } = {}): boolean {
        const { auto = false, direct = false, skill } = opts;
        // 워크스페이스 폴더 없으면 ~/gtas_workspace 폴백 (자동 생성)
        const workspace = resolveWorkspace();
        const os = process.platform === 'win32' ? 'windows'
            : process.platform === 'darwin' ? 'macos' : 'linux';
        this.currentMode = mode;
        // 보내기 **전에** 기록한다 — 서버의 첫 응답이 턴보다 먼저 버퍼에 닿으면 그
        // 응답은 턴 밖의 항목이 된다.
        this.buffer.recordUser(prompt, mode, auto, skill);
        // 세션 기록 동기화의 턴 번호 — **실제로 전송된 메시지에만** 확정한다(설계 §06).
        const turn = this.turnCounter?.nextTurn();
        // 활성 파일 자동 첨부 폐지 — active_file은 항상 null(명시 직접 추가만 유지).
        const sent = this.wsClient.sendPrompt(
            prompt,
            app,
            workspace,
            os,
            mode,
            [...this.attachedPaths],
            null,
            this.attachedSnippets.map((s) => ({ ...s })),
            turn,
            auto,
            // 스킬은 있을 때만 인자로 붙인다 — 스킬 없는 전송의 호출은 인자 목록까지 종전과 같다.
            ...(skill ? [skill] : []),
        ) !== false;                       // 반환값이 없던 구현(테스트 스텁)은 성공으로 본다
        if (sent) {
            if (turn !== undefined) this.turnCounter?.confirmSent(turn);
            this.turnCounter?.noteUserMessage?.(auto, mode, prompt, skill);
            this.setContinueOffer(null);
        } else if (direct && this.buffer.retractUser()) {
            // 확장이 스스로 보내려다 못 보냈다 — 아무 화면에도 그리지 않은 항목이다. 남기면 나중에 연
            // 탭에 보낸 적 없는 "자동 이어가기" 말풍선과 중단 표시가 뜬다(2026-10-10 검증).
            return false;
        } else {
            // webview는 연결이 끊긴 동안 전송을 막는다(D15). 여기는 그 사이의 경합이다 —
            // 서버는 이 메시지를 모르므로 열린 턴을 끊김으로 닫는다(agent_complete가 오지 않는다).
            this.buffer.noteDisconnected(DISCONNECT_REASON);
            this._broadcast({ type: 'connection_state' as any,
                payload: { ...this._connectionPayload(), connected: false, restoring: false } });
            // 실제로는 연결돼 있었다면(전송 자체의 예외) 곧바로 실제 상태로 되돌린다 — 그대로 두면 다음 상태 변화까지
            // webview가 "끊김"으로 남는다. 앞의 거짓 끊김은 webview가 열린 턴을 마감하게 하는 용도다.
            if (this.lastConnectionInfo?.connected) {
                this._broadcast({ type: 'connection_state' as any, payload: this._connectionPayload() });
            }
        }
        // 전송 후 명시 첨부·스니펫 비움 — 다음 턴에 의도치 않게 따라가지 않도록.
        this.attachedPaths = [];
        this.attachedSnippets = [];
        this._broadcastContextUpdate();
        // 실행 중 표시는 **보낸 턴에만** — 못 보냈는데 켜면 agent_complete가 오지 않아 영영
        // 실행 중으로 남는다(리로드 제안·상태바가 그것을 믿는다).
        if (sent) this.onUserMessageHandler?.();
        return sent;
    }

    private async _handleWebviewMessage(msg: any, source: vscode.Webview): Promise<void> {
        switch (msg.type) {
            case 'webview_ready':
                this._onWebviewReady(source);
                break;

            case 'mode_changed':
                this.currentMode = msg.mode === 'chat' ? 'chat' : 'agent';
                break;

            case 'manual_reconnect':
                this.wsClient.manualReconnect();
                break;

            case 'user_message': {
                const mode = msg.mode === 'chat' ? 'chat' : 'agent';
                // auto는 **이 확장이 요청한 자동 이어가기의 응답 1건만** 받는다. 그 밖의 auto(늦은 응답 ·
                // 다른 webview)는 일반 메시지로 보낸다 — 이미 화면에 말풍선을 그렸으므로 버리지 않는다.
                const auto = msg.auto === true && this.pendingAuto !== null;
                if (msg.auto === true && !auto) this.log?.('자동 이어가기 응답이 늦게 왔다 — 일반 메시지로 보낸다');
                // 스킬은 사용자가 보낸 메시지에만 싣는다 — **원본** auto면 버린다(늦게 와 일반 메시지로 강등된 auto
                // 포함, skills-ui.html D13). 자동 이어가기가 스킬을 다시 돌리면 위임 도구의 부수효과가 반복된다.
                const skill = msg.auto !== true && typeof msg.skill === 'string' && msg.skill ? msg.skill : undefined;
                const sent = this._sendUserPrompt(String(msg.prompt || ''), mode, msg.app || this.currentApp, { auto, skill });
                // "다시 보내기"·보류분 전송이면 원래 칩의 처리 결과를 기록한다(실제로 나갔는가 그대로).
                const settles = parseSettles(msg.settles);
                if (settles) this._settle(settles.ids, sent, settles.how);
                break;
            }

            case 'user_steer':
                // 실행 중 추가 지시 — 새 턴이 아니다(위 `_sendSteer`). id는 webview가 만들고 서버는 CLI uuid로 그대로 쓴다.
                this._sendSteer(String(msg.id || ''), String(msg.prompt || ''), parseSettles(msg.settles));
                break;

            case 'steer_resend_failed': {
                // webview가 보류분을 보낼 수 없었다(끊김 · 복원 중 · 이미 다른 턴이 도는 중) — "보내지 못함"으로 기록한다.
                const settles = parseSettles(msg);
                if (settles) this._settle(settles.ids, false, settles.how);
                break;
            }

            case 'remove_attached_path':
                this.attachedPaths = this.attachedPaths.filter((p) => p !== msg.path);
                this._broadcastContextUpdate();
                break;

            case 'clear_attached_paths':
                this.attachedPaths = [];
                this.attachedSnippets = [];
                this._broadcastContextUpdate();
                break;

            case 'remove_attached_snippet':
                this.attachedSnippets = this.attachedSnippets.filter(
                    (s) => !(s.file === msg.file && s.start_line === msg.start_line && s.end_line === msg.end_line),
                );
                this._broadcastContextUpdate();
                break;

            case 'continue_declined':
                // webview가 자동 이어가기를 하지 않았다(입력창에 글 등) — 저장한 제안에 그 이유를 남긴다.
                if (this.pendingAuto && this.continueOffer) {
                    this.pendingAuto = null;
                    this.continueOffer = { ...this.continueOffer, reason: String(msg.reason || '') };
                    this.log?.(`자동 이어가기 보류 — ${this.continueOffer.reason}`);
                }
                break;

            case 'stop_request':
                this.turnCounter?.noteStopRequested?.();     // 그 뒤의 끊김은 "끊김으로 중단"이 아니다(D17 ①)
                this.wsClient.send('stop_request', '', {});
                break;

            case 'switch_app':
                this.currentApp = msg.app;
                this.appChosen = true;
                break;

            case 'modified_file_action':
                this.onModifiedFileAction?.(msg.action, msg.path, { reason: msg.reason });
                break;

            case 'request_input': {
                // VSCode webview sandbox는 window.prompt를 지원하지 않아 호출 즉시 null이
                // 돌아온다 → "수정 요청"/"되돌리기" 버튼이 무반응으로 보이는 회귀의 원인.
                // host의 vscode.window.showInputBox로 대체하고, payload.kind와 동봉된
                // 컨텍스트(requestId, path 등)를 그대로 echo하여 webview가 라우팅하도록.
                const inp = msg.payload || {};
                const value = await vscode.window.showInputBox({
                    prompt: inp.prompt || '',
                    placeHolder: inp.placeHolder || '',
                    value: inp.value || '',
                    ignoreFocusOut: true,
                });
                const cancelled = value === undefined;
                source.postMessage({
                    type: 'input_result',
                    payload: {
                        kind: inp.kind,
                        requestId: inp.requestId,
                        path: inp.path,
                        value: cancelled ? null : value,
                        cancelled,
                    },
                });
                break;
            }

            case 'approval_response': {
                // Plan Mode 사용자 결정 → 서버 bridge.deliver_response가 매칭 unblock.
                // 미연결 상태에서 send가 silent return되면 카드 시각만 잠긴 채 서버는 응답을
                // 받지 못해 120s 후 자동 승인되던 회귀 차단. send 결과를 받아
                // 송신 webview에 ack를 회신 — webview는 ack 도착 전까지 pending 표시.
                const ap = msg.payload || {};
                const requestId = ap.id || '';
                const ok = this.wsClient.send('approval_response', requestId, {
                    decision: ap.decision || 'approve',
                    feedback: ap.feedback ?? null,
                });
                // 서버에 **닿았을 때만** 답한 것으로 기록한다. 실패했으면 사용자가 다시
                // 누를 수 있어야 하므로 대기 목록에 남긴다.
                if (ok) {
                    this.buffer.resolveRequest(requestIdOf({ id: requestId }), {
                        decision: ap.decision || 'approve',
                        feedback: ap.feedback ?? null,
                    });
                }
                source.postMessage({
                    type: 'approval_ack',
                    payload: {
                        id: requestId,
                        ok,
                        reason: ok ? null : '서버에 연결되지 않아 응답을 전송하지 못했습니다. 연결 복구 후 다시 눌러주세요.',
                    },
                });
                break;
            }

            case 'clarification_response': {
                // AskUser 질문에 대한 사용자 답변 → 서버 bridge.deliver_response가 매칭 unblock.
                // approval_response와 동일 패턴 — 미연결 시 ack ok=false로 webview에 재시도 유도.
                const cl = msg.payload || {};
                const requestId = cl.id || '';
                const ok = this.wsClient.send('clarification_response', requestId, {
                    answer: cl.answer ?? null,
                });
                if (ok) {
                    this.buffer.resolveRequest(requestIdOf({ id: requestId }), {
                        answer: cl.answer ?? null,
                    });
                }
                source.postMessage({
                    type: 'clarification_ack',
                    payload: {
                        id: requestId,
                        ok,
                        reason: ok ? null : '서버에 연결되지 않아 답변을 전송하지 못했습니다. 연결 복구 후 다시 눌러주세요.',
                    },
                });
                break;
            }

            case 'reset_chat':
                // 새로고침 = 처음부터 모두 새로 시작. 첨부 path/스니펫 모두 비우고
                // 대화 사본도 비운다(postMessage가 `reset_chat`을 보고 버퍼를 비운다).
                this.attachedPaths = [];
                this.attachedSnippets = [];
                this._broadcastContextUpdate();
                // 비우기 전에 — 보관 정책이면 이 화면을 대화에 남긴다(화면 저장은 스로틀이라 아직 디스크에 없을 수 있다).
                this.beforeReset?.(() => ({ history: this.buffer.exportHistory(), open: this.buffer.exportOpen() }));
                this.postMessage({ type: 'reset_chat' as any, payload: {} });
                this.onResetChat?.();
                break;

            case 'open_settings':
                this.onOpenSettings?.();
                break;

            case 'show_conversations':
                this.showConversations?.();
                break;

            case 'skill_action':
                // webview `/` 팝업의 "＋ 새 스킬 만들기"(skills-ui.html §06). 동작 이름만 받는다 — 해석은 확장이 한다.
                if (typeof msg.action === 'string') this.skillAction?.(msg.action);
                break;
        }
    }
}
