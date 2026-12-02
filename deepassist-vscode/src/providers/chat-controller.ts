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
import { PromptHistory } from './prompt-history';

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

/** 서버가 "실행 중"이라 답하는데 이만큼 아무 항목도 못 받으면 진단 로그를 남긴다(상태는 바꾸지 않는다). */
const SERVER_IDLE_NOTE_MS = 120_000;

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

/** 이미지 첨부 동작 — 세션마다 `session/chat-session.ts`의 `setupImageAttach`가 만든다. `paste`는 webview가 줄여 보낸 이미지를 저장하고 경로를 돌려준다. */
export interface ImageAttach {
    paste(image: { media_type?: unknown; data?: unknown }): Promise<{ ok: true; path: string } | { ok: false; reason: string }>;
    /** 파일 선택 창 — 고른 파일의 절대 경로들(취소면 빈 배열). */
    pick(): Promise<string[]>;
    /** 드롭된 URI(`file:` · `vscode-remote:` 등) → 이 확장 호스트의 파일 경로. 바꿀 수 없는 것은 뺀다. */
    resolveUris(uris: string[]): string[];
}

/**
 * 대화 탭·기록 패널 요청을 받을 곳(docs/design/multi-session-tabs.html §06 "webview ↔ 확장 메시지") — 세션 관리자가 넣는다.
 * ⚠ 이 메시지들은 대화의 일부가 아니다 — 버퍼에 기록하지 않는다(기록하면 다시 연 탭이 옛 목록을 재생한다).
 */
export interface TabHost {
    newTab(): void;
    showOpenChats(): void;
    historyRequest(): void;
    historyOpen(id: string): void;
    historyRename(id: string, title: string): void;
    historyDelete(id: string): void;
    historyKeep(id: string, kept: boolean): void;
}

/** 대화 탭 메시지 가운데 webview가 보내는 것 — 와이어가 아니다(서버로 가지 않는다). */
const TAB_REQUEST_TYPES = new Set(['new_tab', 'show_open_chats', 'history_request', 'history_open', 'history_rename', 'history_delete', 'history_keep']);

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
    /**
     * 서버는 실행 중인 턴이 없다는데 이 창이 턴을 열어 둔 것을 확인해 화면에서 닫을 때 부른다(`_closeLostTurn`) —
     * 상태 표시줄·세션 기록 동기화처럼 `agent_complete`를 받았을 때 하는 일을 확장이 대신 해 준다.
     */
    private onTurnLost?: () => void;
    /** 서버가 실행 중이라는데 아무 항목도 없다는 진단 로그를 이미 남긴 턴 번호 — 턴당 1회. */
    private idleNotedTurn = -1;
    /** webview에 `steer_resend`로 넘겼고 결과(`settles` · `steer_resend_failed`)를 아직 받지 못한 추가 지시 id. */
    private resendInFlight: Set<string> = new Set();
    /** 입력창 ↑↓ 기록(`prompt-history.ts`). 확장이 `setPromptHistory`로 넣는다 — 없으면 기록·전달하지 않는다. */
    private promptHistory?: PromptHistory;
    private promptHistoryOff?: () => void;
    /**
     * 이미지 첨부(붙여넣기 · 📎 파일 추가 · 드롭) — 확장이 `setImageAttach`로 넣는다(`docs/design/image-input.html` 2·3단계).
     * 없으면 붙여넣기를 이유와 함께 거절한다. 저장 위치·상한·모델 판정은 확장이 정하고 컨트롤러는 결과를 첨부로 올리기만 한다.
     */
    private imageAttach?: ImageAttach;
    /** 붙여넣은 이미지의 칩 이름(경로 → "붙여넣은 이미지 n"). 파일 이름이 uuid라 사람에게는 뜻이 없다. 이 연결 동안만 산다. */
    private pastedLabels: Map<string, string> = new Map();
    private pastedSeq = 0;
    private changeSets?: () => string[];
    /** 대화 탭·기록 패널 요청을 받을 곳(세션 관리자). 없으면 그 요청을 무시한다. */
    private tabHost?: TabHost;
    /** ready webview가 없을 때 받은 "기록 패널을 열어라" — 다음 ready에서 한 번 보낸다(`pendingFocus`와 같은 예약). */
    private pendingHistory = false;
    /** 이 세션의 탭 정보(`tab_info{key, cap, multi}`) — ready 때마다 보낸다. 버퍼 밖. */
    private tabInfo: Record<string, unknown> | null = null;

    constructor(
        private wsClient: WSClient,
        private onUserMessageHandler?: () => void,
        private onModifiedFileAction?: (action: string, path: string, extra?: { set?: string | null; reason?: string | null }) => void,
        private onResetChat?: () => void,
        private onOpenSettings?: () => void,
        /** 채팅을 열어 달라 — 응답이 필요한 요청이 왔는데 보이는 webview가 없을 때. 패널 provider가 나중에 만들어지므로 콜백으로 받는다. */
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
            this.lastSkillsResult = null;
            this.sessionReady = true;
            this.switching = false;
            this.buffer.noteSessionInit();
        }
        if (msg.type === 'skills_sync_result') this.lastSkillsResult = msg;
        this.buffer.record(msg);
        if (this.ready.size === 0 && REQUEST_TYPES.has(String(msg.type))) {
            this.onNeedSurface?.();
        }
        this._broadcast(msg);
        if (msg.type === 'session_init' && this.lastConnectionInfo) {
            this._broadcast({ type: 'connection_state' as any, payload: this._connectionPayload() });
        }
        if (msg.type === 'agent_complete') {
            this._settleDeferredSteers(!!(msg.payload && msg.payload.stopped));
        } else if (this._isLostTurnSignal(msg)) {
            this._closeLostTurn({ kind: 'steer', id: String(msg.payload.id) });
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

    /**
     * 서버가 `not_running`으로 거절했고 그 추가 지시가 **이 창이 지금 열어 둔 턴** 안의 것인가.
     *
     * 서버는 턴이 끝나면 `agent_complete`를 먼저 보내고(`finish_turn`) 그 뒤에야 실행 태스크가 끝나므로, 정상이라면 `not_running`이
     * 도착했을 때 이 창의 턴은 이미 닫혀 있다. 열려 있다면 `agent_complete`가 이 창에 닿지 않았거나 서버가 그 턴을 실행하지
     * 않은 것이다 — 어느 쪽이든 서버를 더 기다려도 이 턴은 끝나지 않는다. 이미 닫힌 턴의 늦은 거절과 확장이 스스로 돌려준
     * 거절(`_sendSteer`, 기록하지 않았다)은 `steerInOpenTurn`이 걸러 낸다.
     */
    private _isLostTurnSignal(msg: WSMessage): boolean {
        const p = msg.payload;
        return msg.type === 'steer_status' && !!p && p.state === 'rejected' && p.reason === 'not_running'
            && this.buffer.steerInOpenTurn(String(p.id || ''));
    }

    /** 지금 열려 있는 턴의 번호. 없으면 null — ws-client가 앱 ping을 보낼 때 "그때 열려 있던 턴"을 기록하는 데 쓴다. */
    openTurnId(): number | null {
        const info = this.buffer.openTurnInfo();
        return info ? info.turn : null;
    }

    /**
     * 서버가 pong으로 알려 온 "그 턴이 실행 중인가"(ws-client가 ping을 보낸 시점에 열려 있던 턴 `turn`과 짝지어 부른다).
     *
     * - `running=false`이고 **그 턴이 지금도 열려 있으면** 완료 통지를 잃은 것이다 — 같은 WS에서 서버는 `user_message`를 ping보다 먼저
     *   처리하고 턴이 끝났다면 `agent_complete`를 pong보다 먼저 보내므로, 이 pong이 도착했을 때 정상이라면 그 턴은 이미 닫혀 있다.
     *   그 사이에 닫히고 새 턴이 열렸다면 번호가 달라 건드리지 않는다.
     * - `running=true`인데 서버로부터 오랫동안 아무 항목도 없으면 **로그만** 남긴다(턴당 1회). 느린 LLM과 멈춘 LLM을 클라가 가를 수
     *   없으므로 상태를 바꾸지 않는다 — 서버가 일하고 있다고 답하는 턴을 닫으면 안 된다.
     */
    noteServerTurnState(turn: number, running: boolean): void {
        const info = this.buffer.openTurnInfo();
        if (!info || info.turn !== turn) return;
        if (!running) {
            this._closeLostTurn({ kind: 'pong' });
            return;
        }
        if (info.idle_ms >= SERVER_IDLE_NOTE_MS && this.idleNotedTurn !== info.turn) {
            this.idleNotedTurn = info.turn;
            this.log?.(`서버는 턴 ${info.turn}이 실행 중이라고 답하지만 ${Math.round(info.idle_ms / 1000)}초째 서버로부터 아무 항목도 받지 못했다 `
                + `(마지막으로 받은 항목: ${info.last}). 상태는 바꾸지 않는다 — 느린 응답인지 멈춘 것인지 클라는 가를 수 없다`);
        }
    }

    /**
     * 잃어버린 턴을 닫는다 — **우회다.** 근본 원인은 `agent_complete`가 이 창에 닿지 않은 이유(또는 서버가 턴을 실행하지 않은
     * 이유)이고 아직 확정하지 못했다. 이것은 그 증상의 막다른 길(턴이 열린 채 입력도 중지도 효과가 없는 상태)만 푼다.
     * 그래서 **덮지 않고 드러낸다**: 로그에 근거와 진단을 남기고, 채팅에 오류 카드(`turn_lost`)를 세운 뒤 완료 통지를 합성한다.
     * 합성한 `agent_complete`는 보통의 경로를 그대로 탄다 — webview가 입력을 되살리고, 보류된 추가 지시는
     * `_settleDeferredSteers`가 다음 메시지로 보낸다. 상태 표시줄 등은 `onTurnLost`가 먼저 정리한다(직접 전송이 "실행 중"을
     * 다시 켠 뒤에 idle로 덮지 않게).
     *
     * 근거는 둘이다 — `steer`: 서버가 이 턴 안의 추가 지시를 `not_running`으로 거절했다 · `pong`: 서버가 앱 ping에 "실행 중인 턴이
     * 없다"고 답했다. 후자는 **사용자가 아무것도 하지 않아도** 잡는다(2026-11-27 재발: 서버 재시작 직후 보낸 첫 메시지가 서버에
     * 닿지 않았고 사용자는 추가 지시를 보낼 이유가 없었다).
     * ⚠ **원문 프롬프트를 자동으로 다시 보내지 않는다.** 서버가 처리하고도 완료 통지만 잃은 것일 수 있어, 다시 보내면 위임 도구의
     * 부수효과가 반복된다(ADR-0007과 같은 이유). 대신 오류 카드에 원문을 보여 사용자가 판단하게 한다.
     * 판별 수단: 이 로그 줄과 서버의 `not_running` WARNING · `연결 종료` 접속 로그(`받은 턴` 수 · 종료 통지 전송 여부)를 같은 시각에 대조한다.
     * 경위: memory/trouble_shootings/vscode-client.md.
     */
    private _closeLostTurn(cause: { kind: 'steer'; id: string } | { kind: 'pong' }): void {
        const info = this.buffer.openTurnInfo();
        const prompt = this.buffer.openTurnPrompt();
        const evidence = cause.kind === 'steer'
            ? `서버가 실행 중인 턴이 없다고 답했는데(추가 지시 id=${cause.id} → not_running)`
            : '서버가 실행 중인 턴이 없다고 답했는데(앱 ping의 pong turn_running=false)';
        this.log?.(`⚠ ${evidence} 이 창에는 턴 ${info ? info.turn : '?'}이 `
            + `${info ? Math.round(info.age_ms / 1000) : '?'}초째 열려 있다 — 완료 통지(agent_complete)를 받지 못한 것이다. `
            + `마지막으로 받은 항목: ${info ? info.last : '-'} · 항목 ${info ? info.entries : '?'}개. 화면에서 이 턴을 닫는다`);
        try {
            this.onTurnLost?.();
        } catch (e) {
            this.log?.(`잃은 턴의 상태 정리 실패 — 완료 통지는 계속 진행한다: ${e instanceof Error ? e.message : String(e)}`);
        }
        const quoted = prompt ? prompt.replace(/\s+/g, ' ').replace(/`/g, "'").slice(0, 200) : '';
        this.postMessage({ type: 'error' as any, payload: {
            code: 'turn_lost',
            message: '서버에는 실행 중인 작업이 없는데 이 화면에는 턴이 열려 있어 화면에서 닫았습니다. '
                + '서버가 방금 다시 시작됐거나 연결이 불안정해 메시지가 서버에 닿지 않았을 수 있습니다.'
                + (quoted ? ` 이 메시지가 처리되지 않았다면 다시 보내 주세요: \`${quoted}\`` : '')
                + (cause.kind === 'steer' ? ' 보낸 추가 지시는 다음 메시지로 보냅니다.' : '')
                + ' 같은 일이 반복되면 확장 출력 채널과 서버 로그의 같은 시각을 함께 알려 주세요.',
        } });
        this.postMessage({ type: 'agent_complete', payload: {
            response: '', modified_files: [], diffs: {}, metrics: {}, stopped: false, orphaned: true,
        } });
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
        if (!info.connected || !this.lastConnectionInfo?.connected) this.sessionReady = false;
        this.lastConnectionInfo = info;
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
    screenSource(): { revisions(): { history: number; open: number }; openTurnId(): number; exportHistory(): unknown; exportOpen(): unknown } {
        return {
            openTurnId: () => this.buffer.openTurnId(),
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
        const mode = ok ? this.buffer.lastUserMode() : null;
        if (mode === 'agent' || mode === 'chat') this.currentMode = mode;
        return ok;
    }

    setTurnCounter(counter: TurnCounter): void {
        this.turnCounter = counter;
    }

    setTurnLostHandler(fn: () => void): void {
        this.onTurnLost = fn;
    }

    setPromptHistory(history: PromptHistory): void {
        this.promptHistory = history;
        this.promptHistoryOff?.();
        this.promptHistoryOff = history.onChange(() => {
            this._broadcast({ type: 'prompt_history' as any, payload: { items: history.list() } });
        });
    }

    /** 세션을 끝낼 때 — 창이 공유하는 기록의 구독을 푼다. */
    releasePromptHistory(): void {
        this.promptHistoryOff?.();
        this.promptHistoryOff = undefined;
    }

    /**
     * 사용자가 입력창에서 직접 보낸 글만 기록한다 — 자동 이어가기·"다시 보내기"(`settles`)는 사용자가 친 글이 아니다.
     * 목록은 대화 메시지가 아니므로 버퍼에 남기지 않는다 — 바뀌면 구독(`setPromptHistory`)이 이 창의 모든 탭에, ready 때 따로 보낸다.
     */
    private _notePromptHistory(text: string, skill?: string): void {
        this.promptHistory?.add(text, skill);
    }

    /** 아직 되돌릴 수 있는 변경 묶음의 목록 — ready 때마다 리플레이 **앞에** 보낸다(카드를 그릴 때 본다). */
    setChangeSets(alive: () => string[]): void {
        this.changeSets = alive;
    }

    setSkillAction(fn: (action: string) => void): void {
        this.skillAction = fn;
    }

    setTabHost(host: TabHost): void {
        this.tabHost = host;
    }

    /**
     * 대화가 아닌 메시지를 ready인 webview에 보낸다 — **기록하지 않는다**(`prompt_history`와 같은 길). 기록 패널 목록
     * (`history_list` · `history_result` · `history_changed`)과 탭 정보가 이 길이다(분류표 `OUT_OF_BAND_TYPES`).
     */
    sendOutOfBand(msg: WSMessage): void {
        this._broadcast(msg);
    }

    /**
     * 기록 패널을 연다(`gtas.showHistory`). 방금 만든 패널은 아직 스크립트가 뜨지 않았다 — 그때는 예약해 두고 ready 절차가 보낸다.
     * 예약하지 않으면 탭이 닫힌 상태에서 부른 명령이 탭만 열고 패널은 띄우지 못한다.
     */
    showHistoryPanel(): void {
        if (this.ready.size === 0) {
            this.pendingHistory = true;
            return;
        }
        this._broadcast({ type: 'history_show' as any, payload: {} });
    }

    /** 탭 정보 — 탭 키(webview가 `vscode.setState`에 넣어 재시작 뒤 짝짓는다, §07) · 상한 안내. ready마다 다시 보낸다. */
    setTabInfo(info: Record<string, unknown>): void {
        this.tabInfo = { ...info };
        this._broadcast({ type: 'tab_info' as any, payload: { ...this.tabInfo } });
    }

    /** 대화 전환 중인가(전환 · 보관한 새로고침 · 기록에서 열기 — 다음 session_init이 푼다). */
    isSwitching(): boolean {
        return this.switching;
    }

    /** 열린 webview가 있는가(ready 기준). */
    hasReadyWebview(): boolean {
        return this.ready.size > 0;
    }

    /** 화면이 비었는가 — 기록에서 연 대화를 이 탭에 그대로 쓸지 판단한다(빈 새 대화, §06). 첨부가 있어도 비지 않은 것으로 본다. */
    isEmptyScreen(): boolean {
        if (this.attachedPaths.length > 0 || this.attachedSnippets.length > 0) return false;
        const snap = this.buffer.snapshot();
        return snap.history.length === 0 && !snap.open;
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

    setImageAttach(handler: ImageAttach): void {
        this.imageAttach = handler;
    }

    private _buildContextPayload(): Record<string, any> {
        const labels: Record<string, string> = {};
        for (const p of this.attachedPaths) {
            const label = this.pastedLabels.get(p);
            if (label) labels[p] = label;
        }
        return {
            ...(Object.keys(labels).length ? { labels } : {}),
            attached_paths: this.attachedPaths,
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
        if (this.lastSkillsResult) {
            webview.postMessage(this.lastSkillsResult);
        }
        webview.postMessage({
            type: 'context_update' as any,
            payload: this._buildContextPayload(),
        });
        if (this.changeSets) {
            webview.postMessage({ type: 'change_sets', payload: { alive: this.changeSets() } });
        }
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
        if (this.promptHistory) {
            webview.postMessage({ type: 'prompt_history' as any, payload: { items: this.promptHistory.list() } });
        }
        if (this.tabInfo) {
            webview.postMessage({ type: 'tab_info' as any, payload: { ...this.tabInfo } });
        }
        if (this.pendingFocus) {
            this.pendingFocus = false;
            webview.postMessage({ type: 'focus_input', payload: {} });
        }
        if (this.pendingHistory) {
            this.pendingHistory = false;
            webview.postMessage({ type: 'history_show', payload: {} });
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
        const workspace = resolveWorkspace();
        const os = process.platform === 'win32' ? 'windows'
            : process.platform === 'darwin' ? 'macos' : 'linux';
        this.currentMode = mode;
        this.buffer.recordUser(prompt, mode, auto, skill);
        const turn = this.turnCounter?.nextTurn();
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
            ...(skill ? [skill] : []),
        ) !== false;
        if (sent) {
            if (turn !== undefined) this.turnCounter?.confirmSent(turn);
            this.turnCounter?.noteUserMessage?.(auto, mode, prompt, skill);
            this.setContinueOffer(null);
        } else if (direct && this.buffer.retractUser()) {
            return false;
        } else {
            this.buffer.noteDisconnected(DISCONNECT_REASON);
            this._broadcast({ type: 'connection_state' as any,
                payload: { ...this._connectionPayload(), connected: false, restoring: false } });
            if (this.lastConnectionInfo?.connected) {
                this._broadcast({ type: 'connection_state' as any, payload: this._connectionPayload() });
            }
        }
        this.attachedPaths = [];
        this.attachedSnippets = [];
        this._broadcastContextUpdate();
        if (sent) this.onUserMessageHandler?.();
        return sent;
    }

    /** 대화 탭·기록 패널 요청 — 관리자에게 넘긴다. 형식이 맞지 않으면 버린다. */
    private _handleTabRequest(msg: any): void {
        const host = this.tabHost;
        if (!host) return;
        const id = typeof msg.id === 'string' ? msg.id : '';
        switch (msg.type) {
            case 'new_tab': host.newTab(); break;
            case 'show_open_chats': host.showOpenChats(); break;
            case 'history_request': host.historyRequest(); break;
            case 'history_open': if (id) host.historyOpen(id); break;
            case 'history_rename': if (id) host.historyRename(id, typeof msg.title === 'string' ? msg.title : ''); break;
            case 'history_delete': if (id) host.historyDelete(id); break;
            case 'history_keep': if (id) host.historyKeep(id, msg.kept === true); break;
        }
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
                const auto = msg.auto === true && this.pendingAuto !== null;
                if (msg.auto === true && !auto) this.log?.('자동 이어가기 응답이 늦게 왔다 — 일반 메시지로 보낸다');
                const skill = msg.auto !== true && typeof msg.skill === 'string' && msg.skill ? msg.skill : undefined;
                const sent = this._sendUserPrompt(String(msg.prompt || ''), mode, msg.app || this.currentApp, { auto, skill });
                const settles = parseSettles(msg.settles);
                if (settles) this._settle(settles.ids, sent, settles.how);
                if (msg.auto !== true && !settles) this._notePromptHistory(String(msg.prompt || ''), skill);
                break;
            }

            case 'user_steer': {
                const settles = parseSettles(msg.settles);
                this._sendSteer(String(msg.id || ''), String(msg.prompt || ''), settles);
                if (!settles) this._notePromptHistory(String(msg.prompt || ''));
                break;
            }

            case 'webview_error': {
                this.log?.(`webview 예외 — ${String(msg.where || '?')}: ${String(msg.message || '').slice(0, 300)}`
                    + `${msg.stack ? `\n${String(msg.stack).slice(0, 800)}` : ''}`);
                break;
            }

            case 'steer_resend_failed': {
                const settles = parseSettles(msg);
                if (settles) this._settle(settles.ids, false, settles.how);
                break;
            }

            case 'remove_attached_path':
                this.attachedPaths = this.attachedPaths.filter((p) => p !== msg.path);
                this._broadcastContextUpdate();
                break;

            case 'paste_image': {
                const payload = msg.payload || {};
                let res: { ok: true; path: string } | { ok: false; reason: string };
                try {
                    res = this.imageAttach
                        ? await this.imageAttach.paste(payload)
                        : { ok: false, reason: '이 확장에서는 이미지를 붙일 수 없습니다' };
                } catch (e) {
                    res = { ok: false, reason: `이미지를 저장하지 못했습니다: ${e instanceof Error ? e.message : String(e)}` };
                }
                if (res.ok) {
                    this.pastedLabels.set(res.path, `붙여넣은 이미지 ${++this.pastedSeq}`);
                    this.attachPaths([res.path]);
                    this.log?.(`이미지 붙여넣기 → ${res.path}`);
                } else {
                    this.log?.(`이미지 붙여넣기 거절 — ${res.reason}`);
                }
                source.postMessage({
                    type: 'paste_image_result',
                    payload: res.ok
                        ? { ok: true, token: payload.token, path: res.path }
                        : { ok: false, token: payload.token, reason: res.reason },
                });
                break;
            }

            case 'pick_attachment': {
                const paths = this.imageAttach ? await this.imageAttach.pick() : [];
                if (paths.length > 0) this.attachPaths(paths);
                break;
            }

            case 'drop_uris': {
                const uris = Array.isArray(msg.uris) ? msg.uris.filter((u: unknown) => typeof u === 'string') : [];
                const paths = this.imageAttach ? this.imageAttach.resolveUris(uris) : [];
                if (paths.length > 0) this.attachPaths(paths);
                else if (uris.length > 0) this.log?.(`드롭한 항목을 첨부하지 못했습니다 — 파일 경로가 아닙니다: ${uris.slice(0, 3).join(', ')}`);
                break;
            }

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
                if (this.pendingAuto && this.continueOffer) {
                    this.pendingAuto = null;
                    this.continueOffer = { ...this.continueOffer, reason: String(msg.reason || '') };
                    this.log?.(`자동 이어가기 보류 — ${this.continueOffer.reason}`);
                }
                break;

            case 'stop_request':
                this.turnCounter?.noteStopRequested?.();
                this.wsClient.send('stop_request', '', {});
                break;

            case 'switch_app':
                this.currentApp = msg.app;
                this.appChosen = true;
                break;

            case 'modified_file_action':
                this.onModifiedFileAction?.(msg.action, msg.path, { set: typeof msg.set === 'string' ? msg.set : null, reason: msg.reason });
                break;

            case 'request_input': {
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
                const ap = msg.payload || {};
                const requestId = ap.id || '';
                const ok = this.wsClient.send('approval_response', requestId, {
                    decision: ap.decision || 'approve',
                    feedback: ap.feedback ?? null,
                });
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
                this.attachedPaths = [];
                this.attachedSnippets = [];
                this._broadcastContextUpdate();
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
                if (typeof msg.action === 'string') this.skillAction?.(msg.action);
                break;

            default:
                if (TAB_REQUEST_TYPES.has(String(msg.type))) this._handleTabRequest(msg);
                break;
        }
    }
}
