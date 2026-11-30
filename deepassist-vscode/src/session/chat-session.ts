/**
 * 대화 세션 하나 — **WS 연결 하나와 거기 딸린 것 전부**(docs/design/multi-session-tabs.html §08 "세션 단위와 공유").
 *
 * 세션마다 한 벌: `WSClient` · `ChatController`(+ `TranscriptBuffer`) · `SdkTranscriptSync`(자기 포인터 칸) · `ScreenPersister` ·
 * `ToolExecutor` · `SkillsState` · 실행 중 표시(상태바 슬롯) · 이미지 광고 · 프로바이더 메타 · 잠금 갱신 타이머.
 * 창 전체가 공유하는 것(저장소 · 자격증명 · 설정 · 신원 · 로거 · 상태바 · 업데이트 알림 · 설정 패널 · 입력 기록)은 `SessionEnv`로 받는다.
 * 탭(패널)은 세션의 표면이고 세션당 많아야 하나다 — 이 클래스는 패널을 모른다(`ChatPanelProvider`가 붙인다).
 *
 * 이 파일의 배선은 v1.3.x까지 `extension.ts`에 있던 것을 옮긴 것이다. **배선 순서 불변식**은 그대로다:
 * - ⚠ `transcriptSync.onSessionInit`은 `session_init`을 webview에 보내기 **전에** 부른다(뒤집히면 그 사이 메시지가 복원보다 먼저 나가 `late`).
 * - ⚠ `transcriptSync.onConnection(info, running)`은 실행 표시를 내리기 **전에** 부른다(늦으면 "실행 중에 끊겼다"를 적지 못한다, D17 ①).
 *   실행 여부는 **이 세션의 것**이다 — 다른 탭의 실행이 이 탭의 "끊김으로 중단"을 잘못 적으면 안 된다(§10 #10).
 * 하나는 바꿨다(§05 · §11 C8):
 * - ⚠ `agent_complete`는 실행 표시를 내리고 `onTurnCompleted`를 부른 **뒤에** 컨트롤러에 넘긴다. 컨트롤러는 보류한 추가 지시를 새 턴으로
 *   곧바로 보낼 수 있는데(`_settleDeferredSteers` — 열린 탭이 없으면 확장이 보낸다), 종전 순서(넘김 → 표시 내림 → onTurnCompleted)로는
 *   그 새 턴이 도는데 표시가 내려가고 끝나지 않은 턴이 "끝난 턴"(`completed_turn`)으로 적혔다. 업데이트 알림의 턴 종료 통지는
 *   컨트롤러 뒤에 둔다 — 그 새 턴이 실행 표시를 다시 켠 뒤에 "리로드해도 되는가"를 묻게.
 */

import * as vscode from 'vscode';
import * as fs from 'fs';
import * as path from 'path';
import { WSClient, ConnectionInfo } from '../connection/ws-client';
import { ChatController, TurnCounter } from '../providers/chat-controller';
import { PromptHistory } from '../providers/prompt-history';
import { GtasStatusBar, StatusBarSlot } from '../providers/status-bar';
import { ToolExecutor, type ChangeConflict } from '../executor/tool-executor';
import { SkillsState, UserSkillsView } from '../skills/skill-sync';
import { skillsDir } from '../skills/skill-commands';
import { EffectiveSettings } from '../util/effective-settings';
import { CredentialStore } from '../util/credential-store';
import { capToolResult, TOOL_RESULT_MAX_BYTES } from '../util/tool-result-cap';
import { parseImageSupport, visionAllowed, type ImageSupport } from '../util/image-sniff';
import { savePastedImage } from '../util/pasted-images';
import { buildWorkspaceMetadata } from '../util/workspace-metadata';
import { showFile, showDiff, focusFileColumn } from '../util/editor-target';
import { changeDocUri } from '../util/change-docs';
import { LEASE_RENEW_MS, SdkTranscriptStore } from '../transcript/sdk-transcript-store';
import {
    RESTART_INTERRUPTED_REASON, RefreshPolicy, SdkTranscriptSync, TranscriptSettings, conversationTitle,
} from '../transcript/sdk-transcript-sync';
import { ScreenPersister } from '../transcript/screen-persister';

/** 창 전체가 공유하는 것 — 확장이 한 번 만들어 모든 세션에 넘긴다. */
export interface SessionEnv {
    context: vscode.ExtensionContext;
    wsUrl: string;
    serverUrl: string;
    token: string;
    credentials: CredentialStore;
    effectiveSettings: EffectiveSettings;
    /** 출력 채널. 세션 번호는 세션이 줄 앞에 붙인다(탭이 여럿일 때만). */
    log(message: string): void;
    store: SdkTranscriptStore;
    promptHistory: PromptHistory;
    workspace: string;
    /** 붙여넣은 이미지 폴더(공유 — 파일 이름이 uuid다). */
    pastedStorage: string;
    statusBar: GtasStatusBar;
    clientVersion: string;
    refreshPolicy(): RefreshPolicy;
    transcriptSettings(): TranscriptSettings;
    /** 다중 탭 기능이 켜져 있는가(로그 접두 · 탭 제목). */
    multi: boolean;
}

/** 세션이 관리자에게 올리는 사건. */
export interface SessionEvents {
    connectionChanged(s: ChatSession, info: ConnectionInfo): void;
    sessionInit(s: ChatSession, payload: any): void;
    /**
     * 턴이 끝났다(정상 종료 · 잃은 턴을 닫음). 정상 종료에서는 컨트롤러에 `agent_complete`를 넘긴 뒤이고, 잃은 턴에서는 합성
     * `agent_complete`보다 **먼저**다(`ChatController._closeLostTurn` — 상태 정리가 완료 통지보다 앞선다).
     */
    turnEnded(s: ChatSession): void;
    /** 실행 중 표시가 바뀌었다. */
    runningChanged(s: ChatSession): void;
    /** 응답이 필요한 요청이 왔는데 이 세션의 탭이 없다 — 포커스 없이 연다(현행 `onNeedSurface`). */
    needSurface(s: ChatSession): void;
    /** 자동 재연결이 상한에 닿아 멈췄다 — 안내는 관리자가 한 번 띄운다. */
    reconnectHalted(s: ChatSession): void;
    skillsView(s: ChatSession, view: UserSkillsView): void;
    testResult(payload: any): void;
    openSettings(): void;
    showConversations(): void;
    skillAction(action: string): void;
    /** 탭 제목이 바뀌었다(첫 메시지 · 새 대화 · 복원 · 이름 바꾸기). */
    titleChanged(s: ChatSession): void;
    /**
     * 서버가 턴의 commit을 보냈다(저장은 세션 기록 큐에 들어갔다). 서버는 턴 종료 통지 **뒤에** commit을 보내므로, `turnEnded`에서 본
     * "기록에서 다시 열 수 있는가"는 직전 commit의 값이다 — commit이 오면 다시 본다(§05).
     */
    commitReceived(s: ChatSession): void;
    /** 복원 중 표시가 바뀌었다 — 끝나면 "끝낼 수 있는가"를 다시 본다(§05). */
    restoringChanged(s: ChatSession, on: boolean): void;
}

/** webview 기록 패널·탭 버튼이 보내는 것 — 관리자가 받는다(대화 메시지가 아니다, §06). */
export interface TabRequests {
    newTab(from: ChatSession): void;
    showOpenChats(from: ChatSession): void;
    historyRequest(from: ChatSession): void;
    historyOpen(from: ChatSession, id: string): void;
    historyRename(from: ChatSession, id: string, title: string): void;
    historyDelete(from: ChatSession, id: string): void;
    historyKeep(from: ChatSession, id: string, kept: boolean): void;
}

export interface SessionOptions {
    /** 탭 키 — 세션을 만들 때 정하고 webview 상태에 넣어 재시작 뒤 복원된 탭과 짝짓는다(§07). */
    key: string;
    /** 세션 번호(로그 접두). */
    seq: number;
    /** 이 세션의 워크스페이스 포인터 칸(M8). */
    pointer: { get(): string | undefined; set(id: string | undefined): void };
}

/** 위임 도구 가운데 장시간 실행이라 heartbeat를 보내는 것. */
const HEARTBEAT_TOOLS = new Set([
    'Bash', 'RunInTerminal',
    'GetDiagnostics', 'Glob', 'Grep', 'GetOutline', 'FindReferences',
]);

export class ChatSession {
    readonly key: string;
    readonly seq: number;
    readonly wsClient: WSClient;
    readonly chatController: ChatController;
    readonly transcriptSync: SdkTranscriptSync;
    readonly screenPersister: ScreenPersister;
    readonly toolExecutor: ToolExecutor;
    readonly skillsState: SkillsState;
    private readonly slot: StatusBarSlot;
    /** 서버의 이미지 입력 광고(연결 단위) · 서버가 내려준 프로바이더 메타 — session_init에서 세우고 끊기면 내린다. */
    private currentImageSupport: ImageSupport | null = null;
    private serverProviders: any[] = [];
    private leaseTimer?: ReturnType<typeof setInterval>;
    private connectRequested = false;
    private disposed = false;
    /** 탭 제목 — 대화의 제목(meta.title)과 같은 규칙. 비면 "새 대화". */
    private title = '';
    /** 마지막으로 본 연결 상태. */
    private lastInfo: ConnectionInfo | null = null;
    /** 새로고침(🔄)의 로컬 단계(마지막 commit 대기 → 대화 보관 → 리셋 · 재연결 요청)가 도는 중인가. */
    private refreshing = false;
    /** 기록 패널·탭 버튼 요청을 받을 곳(관리자). */
    private tabRequests?: TabRequests;

    constructor(private readonly env: SessionEnv, private readonly events: SessionEvents, opts: SessionOptions) {
        this.key = opts.key;
        this.seq = opts.seq;
        const log = (m: string) => this.log(m);
        const wsClient = new WSClient(env.wsUrl, env.token, env.credentials, env.effectiveSettings);
        this.wsClient = wsClient;
        wsClient.setLogger({ log });
        wsClient.onReconnectHalted(() => this.events.reconnectHalted(this));
        this.slot = env.statusBar.slot(this.key);
        const workspace = env.workspace;
        this.toolExecutor = new ToolExecutor(workspace, () => this.sendChangeSets());

        const transcriptSync = new SdkTranscriptSync({
            store: env.store,
            sendAck: (id, ack) => { wsClient.send('sdk_transcript_ack', id, ack as any); },
            send: (type, id, payload) => wsClient.send(type as any, id, payload),
            postToChat: (m) => this.chatController.postMessage(m as any),
            setRestoring: (on) => {
                this.chatController.setRestoring(on);
                if (!on) this.resendFeedback();
                this.events.restoringChanged(this, on);
            },
            offerContinue: (offer) => this.chatController.setContinueOffer(offer),
            status: (text) => { vscode.window.setStatusBarMessage(this.statusPrefix() + text, 8000); },
            log,
            settings: () => env.transcriptSettings(),
            serverUrl: env.wsUrl || env.serverUrl,
            workspace: () => workspace,
            clientVersion: env.clientVersion,
            pointer: opts.pointer,
            onLeaseLost: () => { wsClient.manualReconnect(); },
            refreshPolicy: () => env.refreshPolicy(),
            screenTurn: () => this.chatController.currentTurnId(),
        });
        this.transcriptSync = transcriptSync;
        wsClient.on('sdk_transcript_append', (msg) => transcriptSync.onAppend(msg.payload as any));
        wsClient.on('sdk_transcript_commit', (msg) => {
            transcriptSync.onCommit(msg.payload as any);
            this.events.commitReceived(this);
        });
        wsClient.on('sdk_transcript_restore_result', (msg) => transcriptSync.onRestoreResult(msg.payload));

        const chatController = new ChatController(
            wsClient,
            () => { this.feedback = []; this.setRunning('실행 중'); },
            (action, filepath, extra) => this.modifiedFileAction(action, filepath, extra),
            () => this.refresh(),
            () => this.events.openSettings(),
            () => this.events.needSurface(this),
            log,
        );
        this.chatController = chatController;

        const counter: TurnCounter = {
            nextTurn: () => transcriptSync.nextTurn(),
            confirmSent: (turn) => transcriptSync.confirmSent(turn),
            noteUserMessage: (auto, mode, prompt, skill) => {
                transcriptSync.noteUserMessage(auto, mode, prompt, skill);
                if (!auto && !this.title) this.setTitle(conversationTitle(prompt || '', skill || ''));
            },
            noteStopRequested: () => transcriptSync.noteStopRequested(),
        };
        chatController.setTurnCounter(counter);
        chatController.setPromptHistory(env.promptHistory);
        chatController.setChangeSets(() => this.toolExecutor.changes.alive());
        this.setupImageAttach();
        chatController.onShowConversations(() => this.events.showConversations());
        chatController.onBeforeReset((screen) => {
            if (env.refreshPolicy() === 'keep') transcriptSync.archiveScreen(screen());
        });
        chatController.setTabHost({
            newTab: () => this.tabRequests?.newTab(this),
            showOpenChats: () => this.tabRequests?.showOpenChats(this),
            historyRequest: () => this.tabRequests?.historyRequest(this),
            historyOpen: (id) => this.tabRequests?.historyOpen(this, id),
            historyRename: (id, t) => this.tabRequests?.historyRename(this, id, t),
            historyDelete: (id) => this.tabRequests?.historyDelete(this, id),
            historyKeep: (id, kept) => this.tabRequests?.historyKeep(this, id, kept),
        });

        this.screenPersister = new ScreenPersister({
            source: chatController.screenSource(),
            canSave: () => transcriptSync.canSaveScreen(),
            save: (part) => transcriptSync.saveScreen(part),
            log,
        });
        chatController.onTranscriptChange(() => this.screenPersister.schedule());

        this.skillsState = new SkillsState(wsClient, skillsDir, log);
        this.skillsState.onChange((v) => this.events.skillsView(this, v));
        chatController.setSkillAction((a) => { if (a === 'new') this.events.skillAction('new'); });

        this.wireServerMessages();
    }

    // ── 정체 · 표시 ──

    /**
     * 로그 줄 앞의 세션 번호 — **세션이 둘 이상일 때만** 붙인다(하나면 v1.3.x 로그와 줄 머리까지 같다). 플래그가 아니라 세션 수로 가른다 —
     * 탭을 하나만 쓰는 사용자의 로그에 `[탭 2]` 같은 번호가 붙으면(기동 때 되찾기에 실패한 세션이 번호를 쓴다) 읽는 사람이 탭이 둘인 줄 안다.
     */
    private log(message: string): void {
        this.env.log(this.statusPrefixEnabled ? `[탭 ${this.seq}] ${message}` : message);
    }

    /** 관리자가 이 세션에 대해 남기는 로그 — 같은 접두 규칙을 쓴다. */
    note(message: string): void {
        this.log(message);
    }

    /** 세션이 둘 이상인가 — 로그에는 세션 번호를, 상태 문구·토스트에는 대화 제목을 앞에 붙인다(§08 표시 규칙). 관리자가 켠다. */
    statusPrefixEnabled = false;

    private statusPrefix(): string {
        return this.statusPrefixEnabled ? `[${this.displayTitle(24)}] ` : '';
    }

    /** 대화 제목(비면 ''). */
    conversationTitle(): string {
        return this.title;
    }

    /** 보이는 제목 — 비면 "새 대화", `max`자에서 자른다. */
    displayTitle(max = 24): string {
        const t = this.title || '새 대화';
        return t.length > max ? t.slice(0, max - 1) + '…' : t;
    }

    setTitle(title: string): void {
        const t = String(title || '');
        if (t === this.title) return;
        this.title = t;
        this.events.titleChanged(this);
    }

    setTabRequests(r: TabRequests): void {
        this.tabRequests = r;
    }

    isRunning(): boolean {
        return this.slot.isRunning();
    }

    isConnected(): boolean {
        return this.wsClient.isConnected;
    }

    /** 자동 재연결이 상한에 닿아 멈췄는가. */
    isHalted(): boolean {
        return !!this.lastInfo && !this.lastInfo.connected && !!this.lastInfo.autoReconnectHalted;
    }

    /**
     * 스스로는 다시 붙지 않는가 — 자동 재연결이 멈췄거나 서버가 접속을 거절했다(close 4401). 사용자가 "재연결"을 누르기 전에는
     * `session_init`이 오지 않는다(그것만 내리는 전환 표시도 남는다).
     */
    wontReconnect(): boolean {
        return !!this.lastInfo && !this.lastInfo.connected && (!!this.lastInfo.autoReconnectHalted || !!this.lastInfo.rejected);
    }

    /** 새로고침(🔄)의 로컬 단계가 도는 중인가 — 이 동안 끝내면 두 경로가 같은 대화를 보관한다. */
    isRefreshing(): boolean {
        return this.refreshing;
    }

    /**
     * 연결을 한 번이라도 시도했거나 붙었는가 — 아니면 휴면(재시작으로 되찾았지만 탭이 아직 보이지 않았다, M15). webview의 "재연결"은
     * `WSClient.manualReconnect()`를 직접 부르므로 붙은 사실로도 센다(안 세면 끝낼 때 마지막 commit을 기다리지 않는다).
     */
    isDormant(): boolean {
        return !this.connectRequested;
    }

    isDisposed(): boolean {
        return this.disposed;
    }

    /** 서버가 내려준 프로바이더 메타(제어 세션이 아닌 세션의 session_init을 거를 때 쓴다). */
    providers(): any[] {
        return this.serverProviders;
    }

    private setRunning(phase?: string, turn?: number, maxTurns?: number): void {
        this.slot.setRunning(phase, turn, maxTurns);
        this.events.runningChanged(this);
    }

    private setIdle(): void {
        this.slot.setIdle();
        this.events.runningChanged(this);
    }

    private safeTranscript(what: string, fn: () => void): void {
        try {
            fn();
        } catch (e: any) {
            this.log(`세션 기록 — ${what} 실패(기존 동작은 계속): ${e?.stack || e}`);
        }
    }

    // ── 수명 ──

    /**
     * 재시작 뒤 이 세션의 대화를 되찾는다(Phase 3). ⚠ 채팅 패널 serializer 등록보다 먼저, webview가 붙기 전에 부른다.
     * 되찾았으면 화면 사본을 되살린다. 그 뒤에 연결 상태 구독을 건다(구독은 등록 즉시 지금 상태를 한 번 알린다 — 종전 순서).
     */
    async adoptAtStartup(): Promise<boolean> {
        const adopted = await this.transcriptSync.adopt();
        if (adopted?.title) this.setTitle(adopted.title);
        if (adopted?.screen) {
            try {
                this.chatController.restoreScreen(adopted.screen, RESTART_INTERRUPTED_REASON);
                const savedAt = Number((adopted.screen as any)?.saved_at) || 0;
                if (savedAt) this.log(`세션 기록 — 화면 사본 복원(${Math.round((Date.now() - savedAt) / 60000)}분 전 저장)`);
            } catch (e: any) {
                this.log(`세션 기록 — 화면 사본을 되살리지 못했다(새 화면으로 시작): ${e?.message || e}`);
            }
        }
        return !!adopted;
    }

    /** 잠금 갱신 타이머와 연결 상태 구독을 건다. 되찾기(`adoptAtStartup`) 뒤에 한 번 부른다. */
    start(): void {
        this.leaseTimer = setInterval(() => { void this.transcriptSync.renewLease(); }, LEASE_RENEW_MS);
        this.wireConnection();
    }

    setIdentity(identity: Parameters<WSClient['setIdentity']>[0]): void {
        this.wsClient.setIdentity(identity);
    }

    /** 서버에 붙는다(한 번만 — 그 뒤는 재연결 상태머신이 맡는다). 실패는 던진다(호출자가 안내를 정한다). */
    async connect(): Promise<void> {
        if (this.disposed || this.connectRequested) return;
        this.connectRequested = true;
        await this.wsClient.connect();
    }

    /** 중지(`gtas.stop`) — 이 세션의 턴을 멈춘다. 그 턴이 끝나기 전에 끊겨도 자동 이어가기 대상이 아니다(D17 ①). */
    stop(): void {
        this.safeTranscript('noteStopRequested', () => this.transcriptSync.noteStopRequested());
        this.wsClient.send('stop_request', '', {});
    }

    /** 확장 종료의 마지막 정리 — 잠금 갱신 타이머와 내 스킬 동기화 타이머만 멈춘다(연결은 프로세스와 함께 끝난다, 종전과 같다). */
    releaseTimers(): void {
        if (this.leaseTimer) clearInterval(this.leaseTimer);
        this.leaseTimer = undefined;
        try { this.skillsState.dispose(); } catch { }
    }

    /** 사용자의 "재연결" — 자동 재연결이 멈춘 상태를 푸는 유일한 경로다. */
    manualReconnect(): void {
        void this.wsClient.manualReconnect();
    }

    /** 새로고침(채팅 헤더 🔄 · "새 대화") — UI는 컨트롤러가 비웠다. 서버 세션을 리셋하고 재연결한다. */
    private refresh(): void {
        this.log('새로고침 — UI 초기화 + 서버 세션 리셋 + 재연결');
        this.setTitle('');
        this.clearChanges();
        this.refreshing = true;
        void (async () => {
            try {
                if (this.env.refreshPolicy() === 'keep' && !this.isRunning()) {
                    this.chatController.setSwitching(true);
                    await this.transcriptSync.waitForCommit(3000);
                }
                this.transcriptSync.onRefresh();
                this.wsClient.sendSessionReset();
                this.wsClient.manualReconnect();
            } finally {
                this.refreshing = false;
            }
        })();
    }

    /** 화면이 다른 대화로 바뀐다(새 대화 · 기록에서 열기) — 앞 대화의 변경 묶음을 버린다. 되돌릴 카드가 화면에 없다. */
    clearChanges(): void {
        this.toolExecutor.changes.clear();
        this.feedback = [];
        this.sendChangeSets();
    }

    private sendChangeSets(): void {
        this.chatController.sendOutOfBand({ type: 'change_sets' as any, payload: { alive: this.toolExecutor.changes.alive() } });
    }

    /**
     * 열린 턴이 고친 파일의 묶음을 채팅에 보낸다(`turn_changes`) — 카드가 이 id로 되돌린다. ⚠ 턴을 닫는 통지(`agent_complete` · 끊김 · 잃은 턴)
     * **앞에** 보낸다(webview가 카드를 그릴 때 쥐고 있어야 하고, 버퍼가 그 턴의 항목으로 적어야 다시 연 탭도 같다). 열린 턴이 없으면 닫지 않고
     * 둔다 — 턴이 끝난 뒤 늦게 끝난 쓰기는 다음 턴의 카드에 실린다(서버의 지각 결과 흡수와 같다).
     * `withDiffs` — 서버가 diff를 보내지 못하는 끝(끊김 · 잃은 턴)에서는 전부 싣는다.
     */
    private postTurnChanges(withDiffs: boolean): void {
        if (this.chatController.openTurnId() === null) return;
        try {
            const changes = this.toolExecutor.takeTurnChanges(withDiffs);
            if (changes) this.chatController.postMessage({ type: 'turn_changes' as any, payload: changes });
        } catch (e: any) {
            this.log(`수정 파일 묶음을 만들지 못했다(턴 종료는 계속): ${e?.stack || e}`);
        }
    }

    /** 확장 종료 — 복원 대기 중단 → 화면 저장 → 잠금 해제(Phase 3). 관리자가 모든 세션을 병렬로 부른다. */
    async shutdown(): Promise<void> {
        if (this.leaseTimer) clearInterval(this.leaseTimer);
        this.leaseTimer = undefined;
        this.transcriptSync.stopWaiting();
        await this.screenPersister.dispose();
        await this.transcriptSync.dispose();
    }

    /**
     * 세션을 끝낸다 — 도구 회수 → 연결 종료(그 뒤의 연결 시도도 무시) → 타이머·스킬 동기화 정리 · 상태바 슬롯 제거.
     * 대화의 보관(`onRefresh('keep')`)과 화면 저장은 관리자의 끝내는 절차가 먼저 한다(§05 — 순서가 계약이다).
     */
    dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        if (this.leaseTimer) clearInterval(this.leaseTimer);
        this.leaseTimer = undefined;
        const n = this.toolExecutor.cancelAll();
        if (n > 0) this.log(`대화를 끝냄 — 실행 중이던 위임 도구 ${n}건 중단`);
        this.wsClient.dispose();
        this.chatController.releasePromptHistory();
        try { this.skillsState.dispose(); } catch { }
        this.slot.dispose();
    }

    /** 확인 창이 떠 있는 되돌리기 — 같은 카드를 두 번 눌러 창이 겹치지 않게. */
    private readonly pendingReverts: Set<string> = new Set();

    /**
     * 수정 파일 카드의 버튼. `open` 파일 열기 · `vscode_diff` 그 턴의 변경 전과 지금 파일의 비교 · `revert`/`unrevert` 되돌리기와 그 취소(ADR-0019).
     *
     * 되돌리기는 **그 턴의 변경**이 대상이다. 지금 파일이 그 턴 직후와 다르면 실행기가 `conflict`를 돌려주고 여기서 묻는다(차이 보기 · 강행 · 취소).
     * 서버에는 되돌리기 · 취소를 **둘 다** 알린다(연결 단위로 모아 다음 턴에 모델에게 전한다) — 취소를 빠뜨리면 모델이 사실과 다른 피드백을 받는다
     * (v1.2.6까지 그랬다). 다만 같은 파일의 다른 턴이 아직 되돌려져 있으면 취소를 보내지 않는다 — 서버는 경로로만 세어 둘을 상쇄한다.
     */
    private async modifiedFileAction(action: string, filepath: string, extra?: { set?: string | null; reason?: string | null }): Promise<void> {
        const absPath = path.resolve(this.env.workspace, filepath);
        const set = extra?.set || '';
        try {
            if (action === 'revert' || action === 'unrevert') {
                const key = `${set}|${absPath}`;
                if (this.pendingReverts.has(key)) return;
                this.pendingReverts.add(key);
                try {
                    await this.revertOrRestore(action === 'unrevert', set, absPath, extra?.reason ?? null);
                } finally {
                    this.pendingReverts.delete(key);
                }
                return;
            }
            const change = this.toolExecutor.changes.get(set, absPath);
            if (action === 'vscode_diff' && change) {
                const before = changeDocUri(absPath, this.toolExecutor._textOf(change.before));
                const exists = fs.existsSync(absPath);
                const now = exists ? vscode.Uri.file(absPath) : changeDocUri(absPath, '');
                await showDiff(before, now, `${path.basename(absPath)} (이 턴 전 ↔ ${exists ? '지금' : '지금 — 파일 없음'})`);
                return;
            }
            if (action === 'diff') {
                try {
                    await focusFileColumn();
                    await vscode.commands.executeCommand('git.openChange', vscode.Uri.file(absPath));
                    return;
                } catch (_) {
                }
            }
            await showFile(vscode.Uri.file(absPath), { preview: false });
        } catch (e: any) {
            vscode.window.showErrorMessage(`파일 열기 실패: ${e.message}`);
        }
    }

    /**
     * 서버에 알린 되돌리기 · 취소 가운데 **아직 모델에게 전해지지 않은 것**(마지막 사용자 메시지 뒤의 것). 서버는 연결 단위로 들고 있다가
     * 다음 턴에 전하므로, 그 전에 끊기면 사라진다 — 끊긴 동안 되돌린 것도 마찬가지다. 다시 이어지면 순서대로 다시 보낸다.
     */
    private feedback: { type: 'user_reject_change' | 'user_unreject_change'; payload: Record<string, any> }[] = [];

    private sendFeedback(type: 'user_reject_change' | 'user_unreject_change', payload: Record<string, any>): void {
        this.feedback.push({ type, payload });
        this.wsClient.send(type, '', payload);
    }

    /** 새 연결이 대화를 이어받았다 — ⚠ 복원이 끝난 뒤, 자동 이어가기보다 먼저 부른다. */
    private resendFeedback(): void {
        for (const f of this.feedback) this.wsClient.send(f.type, '', f.payload);
    }

    private async revertOrRestore(undoing: boolean, set: string, absPath: string, reason: string | null): Promise<void> {
        const name = path.basename(absPath);
        const label = undoing ? '되돌리기 취소' : '되돌리기';
        const run = (force: boolean) => undoing
            ? this.toolExecutor.restoreChange(set, absPath, force) : this.toolExecutor.revertChange(set, absPath, force);
        let res = await run(false);
        if (res.conflict) {
            const force = undoing ? '그래도 다시 적용' : '그래도 되돌리기';
            const choice = await vscode.window.showWarningMessage(
                conflictText(name, res.conflict, undoing), { modal: true }, '차이 보기', force);
            if (choice === '차이 보기') {
                const change = this.toolExecutor.changes.get(set, absPath);
                const target = undoing ? change?.undo : change?.before;
                const now = fs.existsSync(absPath) ? vscode.Uri.file(absPath) : changeDocUri(absPath, '');
                await showDiff(now, changeDocUri(absPath, this.toolExecutor._textOf(target)),
                    `${name} (지금 ↔ ${undoing ? '다시 적용한 뒤' : '되돌린 뒤'})`);
                return;
            }
            if (choice !== force) return;
            res = await run(true);
        }
        if (!res.ok) {
            vscode.window.showErrorMessage(`${label} 실패: ${res.error || '원인 불명'}`);
            return;
        }
        if (!undoing) {
            this.sendFeedback('user_reject_change', { files: [absPath], reason, timestamp: Date.now() / 1000 });
        } else if (!this.toolExecutor.changes.revertedElsewhere(set, absPath)) {
            this.sendFeedback('user_unreject_change', { files: [absPath], timestamp: Date.now() / 1000 });
        }
        this.chatController.postMessage({
            type: (undoing ? 'modified_file_unreverted' : 'modified_file_reverted') as any,
            payload: { path: absPath, set },
        });
    }

    // ── 이미지 첨부(붙여넣기 · 📎 · 드롭) — docs/design/image-input.html 2·3단계 ──
    // 광고(`currentImageSupport`)와 모델 판정은 연결 단위다. 지금 모델은 서버 실행과 같은 규칙으로 정한다:
    // 사용자가 고른 프로바이더의 모델 → 비면 서버가 내려준 그 프로바이더의 기본 모델(`default_model`).
    private setupImageAttach(): void {
        const settings = this.env.effectiveSettings;
        const currentModel = (): string => {
            const provider = settings.get<string>('llmProvider', '') || '';
            const per = settings.get<Record<string, { model?: string }>>('providerConfigs', {}) || {};
            const chosen = (per[provider] || {}).model || '';
            if (chosen) return chosen;
            const meta = this.serverProviders.find((p: any) => p && p.id === provider) as any;
            return String((meta && meta.default_model) || '');
        };
        this.chatController.setImageAttach({
            paste: async (image) => {
                const support = this.currentImageSupport;
                if (!support) return { ok: false, reason: '연결된 서버가 이미지 입력을 켜지 않았습니다' };
                if (!visionAllowed(support, currentModel())) {
                    return { ok: false, reason: `지금 모델(${currentModel() || '기본값'})은 이미지를 볼 수 없습니다 — 설정에서 이미지를 볼 수 있는 모델을 고르세요` };
                }
                return savePastedImage(this.env.pastedStorage, image, support.maxBytes);
            },
            pick: async () => {
                const folder = vscode.workspace.workspaceFolders?.[0]?.uri;
                const picked = await vscode.window.showOpenDialog({
                    canSelectMany: true, canSelectFiles: true, canSelectFolders: true, openLabel: '첨부', defaultUri: folder,
                });
                return (picked || []).filter((u) => u.scheme === 'file' || u.scheme === 'vscode-remote').map((u) => u.fsPath);
            },
            resolveUris: (uris) => {
                const out: string[] = [];
                for (const raw of uris) {
                    try {
                        const u = vscode.Uri.parse(raw.trim(), true);
                        if (u.scheme === 'file' || u.scheme === 'vscode-remote') out.push(u.fsPath);
                    } catch { /* 경로가 아닌 항목(텍스트 등)은 버린다 */ }
                }
                return out;
            },
        });
    }

    // ── 서버 메시지 배선 ──

    private wireServerMessages(): void {
        const wsClient = this.wsClient;
        const chatController = this.chatController;
        const transcriptSync = this.transcriptSync;
        const toolExecutor = this.toolExecutor;
        const skillsState = this.skillsState;
        const workspace = this.env.workspace;

        wsClient.on('skills_sync_result', (msg) => {
            if (skillsState.onSyncResult(msg.payload || {})) chatController.postMessage(msg);
        });

        wsClient.on('tool_request', async (msg) => {
            const requestId: string = msg.payload.id;
            const toolName: string = msg.payload.tool_name || '';
            let heartbeatTimer: NodeJS.Timeout | undefined;
            const heartbeatStart = Date.now();
            if (HEARTBEAT_TOOLS.has(toolName)) {
                heartbeatTimer = setInterval(() => {
                    const elapsed = (Date.now() - heartbeatStart) / 1000;
                    wsClient.sendToolProgress(requestId, elapsed);
                }, 25_000);
            }
            let result;
            try {
                result = await toolExecutor.execute(msg.payload as any);
            } finally {
                if (heartbeatTimer) clearInterval(heartbeatTimer);
            }
            const capped = capToolResult(result);
            if (capped !== result) {
                this.log(`⚠️ 도구 결과가 너무 커서 잘라 보냈다 — ${toolName} · `
                    + `${Buffer.byteLength(String((result as any)?.output ?? ''), 'utf-8')}바이트 → ${TOOL_RESULT_MAX_BYTES}바이트`);
            }
            wsClient.send('tool_result', requestId, capped);
        });

        wsClient.on('tool_cancel', (msg) => {
            const id: string = msg.payload?.id || '';
            const outcome = toolExecutor.cancel(id);
            const label = {
                'aborted': '실행 중단',
                'not-abortable': '중단 불가 도구 — 곧 끝남(즉답 계열)',
                'not-found': '해당 실행 없음(이미 완료)',
            }[outcome];
            this.log(`서버 취소 통지: id=${id} reason=${msg.payload?.reason || '-'} → ${label}`);
        });

        wsClient.on('status_update', (msg) => {
            this.log(msg.payload.message || '');
            chatController.postMessage(msg);
            if (msg.payload.phase) {
                this.setRunning(msg.payload.phase, msg.payload.turn, msg.payload.max_turns);
            }
        });

        wsClient.on('agent_text', (msg) => chatController.postMessage(msg));
        wsClient.on('progress_update', (msg) => chatController.postMessage(msg));
        wsClient.on('tool_call_start' as any, (msg) => chatController.postMessage(msg));
        wsClient.on('tool_call_update', (msg) => chatController.postMessage(msg));
        wsClient.on('agent_activity' as any, (msg) => chatController.postMessage(msg));
        wsClient.on('finding_added', (msg) => chatController.postMessage(msg));
        wsClient.on('phase_enter' as any, (msg) => chatController.postMessage(msg));
        wsClient.on('phase_exit' as any, (msg) => chatController.postMessage(msg));
        wsClient.on('modified_file_diff' as any, (msg) => chatController.postMessage(msg));
        wsClient.on('approval_request' as any, (msg) => chatController.postMessage(msg));
        wsClient.on('approval_resolved' as any, (msg) => chatController.postMessage(msg));
        wsClient.on('clarification_request' as any, (msg) => chatController.postMessage(msg));
        wsClient.on('steer_status', (msg) => {
            const p = msg.payload || {};
            if (p.state === 'rejected' || p.state === 'dropped') {
                this.log(`추가 지시 ${p.state}: id=${p.id || '-'} reason=${p.reason || '-'}`);
            }
            chatController.postMessage(msg);
        });

        const endTurnState = (): void => {
            this.setIdle();
            this.safeTranscript('onTurnCompleted', () => transcriptSync.onTurnCompleted());
        };
        const onTurnEnded = (): void => {
            this.postTurnChanges(true);
            endTurnState();
            this.events.turnEnded(this);
        };
        chatController.setTurnLostHandler(onTurnEnded);
        wsClient.setTurnProbe(() => chatController.openTurnId());
        wsClient.onServerTurnState(({ turn, running }) => chatController.noteServerTurnState(turn, running));
        wsClient.on('agent_complete', (msg) => {
            this.postTurnChanges(false);
            endTurnState();
            chatController.postMessage(msg);
            this.events.turnEnded(this);
        });

        wsClient.on('session_init', (msg) => {
            chatController.setApps(msg.payload.apps || []);
            this.safeTranscript('onSessionInit', () => transcriptSync.onSessionInit(msg.payload));
            if (!transcriptSync.isRestoring()) this.resendFeedback();
            chatController.postMessage(msg);
            const cfg = msg.payload.config || {};
            const imageSupport = parseImageSupport(cfg);
            this.currentImageSupport = imageSupport;
            this.serverProviders = Array.isArray(cfg.providers) ? cfg.providers : [];
            toolExecutor.setImageSupport(imageSupport);
            try { this.events.sessionInit(this, msg.payload); }
            catch (e) { this.log(`session_init 처리 실패(기존 동작은 계속): ${e instanceof Error ? e.message : String(e)}`); }
            try { skillsState.onSessionInit(msg.payload || {}); }
            catch (e) { this.log(`내 스킬 동기화 시작 실패: ${e instanceof Error ? e.message : String(e)}`); }
            this.log(imageSupport
                ? `이미지 입력: 켜짐 — 모델 ${imageSupport.visionModels.join(', ')} · 최대 ${imageSupport.maxBytes}바이트`
                : '이미지 입력: 서버가 광고하지 않음(이미지 파일은 종전대로 바이너리로 다룬다)');
        });

        wsClient.on('test_llm_connection_result' as any, (msg) => this.events.testResult(msg.payload || {}));

        wsClient.on('error', (msg) => {
            const p = msg.payload || {};
            const m = p.message || '알 수 없는 에러';
            this.log(`❌ ${m}${p.code ? ` (code=${p.code})` : ''}`);
            chatController.postMessage(msg);
            this.safeTranscript('onError', () => transcriptSync.onError(p));
            if (p.code !== 'busy') vscode.window.showErrorMessage(`DeepAssist: ${this.statusPrefix()}${m}`);
        });
    }

    private wireConnection(): void {
        const wsClient = this.wsClient;
        wsClient.onConnectionChange((info) => {
            if (this.disposed) return;
            this.lastInfo = info;
            if (info.connected) this.connectRequested = true;
            this.safeTranscript('onConnection', () => this.transcriptSync.onConnection(info, this.isRunning()));
            this.slot.setConnected(info.connected);
            if (!info.connected) this.postTurnChanges(true);
            this.chatController.notifyConnection(info);
            this.events.connectionChanged(this, info);
            this.skillsState.onConnection(info.connected);
            if (!info.connected) {
                this.toolExecutor.setImageSupport(null);
                this.currentImageSupport = null;
                const n = this.toolExecutor.cancelAll();
                if (n > 0) this.log(`연결 끊김 — 실행 중이던 위임 도구 ${n}건 중단`);
            }
            this.events.runningChanged(this);
            if (info.connected) {
                void (async () => {
                    try {
                        const meta = await buildWorkspaceMetadata();
                        meta.client_version = this.env.clientVersion;
                        meta.transcript = this.transcriptSync.metadataFields();
                        if (!wsClient.isConnected) return;
                        wsClient.sendWorkspaceMetadata(meta);
                        this.log(`✓ workspace_metadata 전송 [os=${meta.client_os} shell=${meta.shell}`
                            + ` runtimes=${Object.keys(meta.interpreters || {}).join(',') || '-'}]`);
                    } catch (e: any) {
                        this.log(`⚠️ workspace_metadata 빌드 실패: ${e?.message || e}`);
                    }
                })();
            }
        });
    }
}

/** 되돌리기 · 되돌리기 취소를 그대로 하면 무엇을 잃는가 — 확인 창의 문구. */
function conflictText(name: string, conflict: ChangeConflict, undoing: boolean): string {
    const what = undoing ? '다시 적용하면' : '되돌리면';
    switch (conflict) {
        case 'dirty': return `"${name}"에 저장하지 않은 편집이 있습니다. ${what} 그 편집도 덮습니다.`;
        case 'missing': return `"${name}" 파일이 지워져 있습니다. ${what} 다시 만듭니다.`;
        case 'mixed': return `"${name}"은(는) 이 턴이 도는 동안 에이전트가 아닌 쪽에서도 바뀌었습니다. ${what} 그 변경도 함께 사라집니다.`;
        default: return undoing
            ? `"${name}"은(는) 되돌린 뒤 내용이 바뀌었습니다. 다시 적용하면 그 변경이 사라집니다.`
            : `"${name}"은(는) 이 턴 뒤에 내용이 바뀌었습니다. 되돌리면 그 뒤의 변경(직접 고친 것 · 다른 턴 · 다른 탭)도 함께 사라집니다.`;
    }
}
