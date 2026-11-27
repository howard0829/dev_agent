/**
 * 대화 세션 관리자 — 세션 생성·종료 · 상한 · 활성 세션 · 제어 세션 · 기록 목록 · 기동 복원 · 종료
 * (docs/design/multi-session-tabs.html §05~§08).
 *
 * - **활성 세션**: 마지막으로 포커스된 탭의 세션. 명령(`gtas.stop` · `gtas.attachToContext` · `gtas.sendPrompt` · …)은 여기로 간다.
 * - **제어 세션**(M10): 가장 오래 살아 있는 세션. 설정 패널(연결 테스트 · 프로바이더 목록 · 스킬 상태) · 보존 정리 · 모두 삭제가 이
 *   세션의 연결과 저장소 인스턴스를 쓴다. 설정 패널은 `session_init`마다 직접 입력한 모델 칸을 서버 기본값으로 되돌리므로, 다른 세션의
 *   `session_init`은 프로바이더 메타가 마지막으로 적용한 것과 다를 때만 넘긴다(§10 #13). 업데이트 알림은 어느 세션의 것이든 받는다.
 * - 자동 재연결 정지 안내는 관리자가 **한 번** 띄우고 "재연결"은 멈춘 세션 전부에 건다(§10 #31).
 */

import * as vscode from 'vscode';
import { randomUUID } from 'crypto';
import { ConnectionInfo } from '../connection/ws-client';
import { UserSkillsView } from '../skills/skill-sync';
import { ChatPanelProvider, ChatSurface, PanelHost } from '../providers/chat-panel';
import { ChatSession, SessionEnv, SessionEvents, TabRequests } from './chat-session';
import { OpenTabs } from './open-tabs';

/** 설정 패널의 면(`SettingsViewProvider`) — 제어 세션의 것만 넘긴다. */
export interface SettingsSink {
    setProvidersFromServer(providers: any[], defaultProvider?: string): void;
    setSkillsFromServer(payload: any): void;
    setSkillsConnection(connected: boolean): void;
    setUserSkills(view: UserSkillsView): void;
    handleTestResult(id: string, ok: boolean, message: string): void;
}

export interface ManagerDeps {
    env: SessionEnv;
    openTabs: OpenTabs;
    /** 동시 세션 상한(`features.chatSessionCap()`). */
    cap: number;
    multi: boolean;
    settings: SettingsSink;
    updateNotifier: { handleSessionInit(payload: any): Promise<void> | void; notifyTurnIdle(): Promise<void> | void };
    runSkillAction(action: string): void;
    showConversations(): void;
    openSettings(): void;
    newKey?: () => string;
}

export class SessionManager implements SessionEvents, TabRequests, PanelHost {
    /** 살아 있는 세션 — 만든 순서(가장 오래된 것이 제어 세션). */
    private sessions: ChatSession[] = [];
    /** 포커스 순서(최근이 뒤) — 활성 세션과, 활성 세션이 끝났을 때 물려받을 세션. */
    private focusOrder: string[] = [];
    private seq = 0;
    private panels?: ChatPanelProvider;
    private identity: Parameters<ChatSession['setIdentity']>[0] | null = null;
    /** 설정 패널에 마지막으로 적용한 프로바이더 메타(직렬화) — 다른 세션의 같은 메타는 다시 넘기지 않는다. */
    private lastProvidersKey = '';
    /** 세션마다 마지막 session_init — 제어 세션이 바뀌면 설정 패널을 새 제어 세션의 것으로 다시 맞춘다. */
    private lastInit: Map<string, any> = new Map();
    private haltNoticeOpen = false;
    /** 연결해도 되는가 — 신원을 정한 뒤에 연다(소켓 헤더는 열 때 한 번 정해진다). 그 전에 열린 탭은 이때 붙인다. */
    private connectAllowed = false;

    constructor(private readonly deps: ManagerDeps) {}

    setPanels(panels: ChatPanelProvider): void {
        this.panels = panels;
    }

    // ── 조회 ──

    list(): ChatSession[] {
        return [...this.sessions];
    }

    count(): number {
        return this.sessions.length;
    }

    cap(): number {
        return this.deps.cap;
    }

    byKey(key: string | undefined): ChatSession | undefined {
        return key ? this.sessions.find((s) => s.key === key) : undefined;
    }

    /** 제어 세션 — 가장 오래 살아 있는 세션. 세션이 하나도 없을 때는 없다(기동 중 잠깐). */
    control(): ChatSession | undefined {
        return this.sessions[0];
    }

    /** 활성 세션 — 마지막으로 포커스된 탭의 세션. 없으면 제어 세션. */
    active(): ChatSession | undefined {
        for (let i = this.focusOrder.length - 1; i >= 0; i--) {
            const s = this.byKey(this.focusOrder[i]);
            if (s) return s;
        }
        return this.control();
    }

    isAnyRunning(): boolean {
        return this.sessions.some((s) => s.isRunning());
    }

    // ── 생성 · 기동 ──

    /** 세션을 만든다(연결하지 않는다). 상한 확인은 호출자 몫이다. */
    create(key?: string): ChatSession {
        const k = key || (this.deps.newKey || randomUUID)();
        const s = new ChatSession(this.deps.env, this, {
            key: k, seq: ++this.seq, pointer: this.deps.openTabs.pointer(k),
        });
        this.deps.openTabs.add(k);
        s.setTabRequests(this);
        if (this.identity) s.setIdentity(this.identity);
        this.sessions.push(s);
        this.pushTabInfo(s);
        this.updatePrefixes();
        return s;
    }

    /**
     * 기동 — 열린 탭 목록의 항목마다 세션을 만들고 대화를 되찾는다(§07). ⚠ 채팅 패널 serializer 등록보다 먼저 부른다.
     * 되찾지 못한 항목·분리된 항목·상한 밖의 항목은 버린다(분리된 항목의 대화는 기록에 닫힌 대화로 남긴다). 세션이 하나도 안 남으면
     * 빈 세션 하나를 만든다 — 연결은 언제나 하나 있다.
     */
    async startup(): Promise<void> {
        const entries = this.deps.openTabs.load();
        const dropped: string[] = [];
        for (const e of entries) {
            if (e.detached || this.sessions.length >= this.deps.cap) {
                if (e.conversation) dropped.push(e.conversation);
                continue;
            }
            const s = this.create(e.key);
            if (await s.adoptAtStartup()) continue;
            this.sessions = this.sessions.filter((x) => x !== s);
            s.dispose();
        }
        if (this.sessions.length === 0) this.create(entries[0]?.key);
        this.deps.openTabs.retain(this.sessions.map((s) => s.key));
        for (const s of this.sessions) s.start();
        const control = this.control();
        for (const id of dropped) {
            if (control && await control.transcriptSync.archiveConversation(id)) {
                this.deps.env.log(`세션 기록 — 재시작으로 끝낸 탭의 대화를 기록에 보관했다(${id.slice(0, 8)})`);
            }
        }
        this.updatePrefixes();
    }

    /** 신원(한 번 조회해 모든 소켓에 싣는다, §08). 그 뒤에 만드는 세션에도 싣는다. */
    setIdentity(identity: Parameters<ChatSession['setIdentity']>[0]): void {
        this.identity = identity;
        for (const s of this.sessions) s.setIdentity(identity);
    }

    /**
     * 연결을 허락한다(신원을 정한 뒤 — `activate`의 순서: 첫 활성화 채팅 열기 → 신원 → 연결). 제어 세션은 곧바로 붙고, 나머지는
     * 휴면이다 — 탭이 처음 보일 때 붙는다(M15). 이미 탭이 열려 있는 세션은 지금 붙인다.
     * @returns 제어 세션의 첫 연결(실패는 던진다 — 안내는 호출자가 정한다)
     */
    allowConnect(): Promise<void> {
        this.connectAllowed = true;
        for (const s of this.sessions) {
            if (s !== this.control() && this.panels?.hasPanel(s)) this.connectSession(s);
        }
        const c = this.control();
        return c ? c.connect() : Promise.resolve();
    }

    /** 휴면 세션을 붙인다(허락된 뒤에만). 실패는 로그만 — 그 뒤는 재연결 상태머신이 맡는다. */
    private connectSession(s: ChatSession): void {
        if (!this.connectAllowed || !s.isDormant() || s.isDisposed()) return;
        s.connect().catch((e: any) => this.deps.env.log(`대화 탭 연결 실패: ${e?.message || e}`));
    }

    /** 확장 종료 — 모든 세션을 병렬로(복원 대기 중단 → 화면 저장 → 잠금 해제). 예산은 호출자(`deactivate`)가 합쳐서 정한다. */
    async shutdown(): Promise<void> {
        await Promise.all(this.sessions.map((s) => s.shutdown().catch(() => undefined)));
    }

    // ── 보존 정리 · 모두 삭제(제어 세션, §06) ──

    /** 보존 정리 — 제어 세션이 한 번 돌리고, 나머지 세션은 잠금을 곧바로 다시 본다(지워진 대화의 디스크 연결을 끊는다, C5). */
    async prune(): Promise<void> {
        const c = this.control();
        if (!c) return;
        await c.transcriptSync.prune();
        this.renewOthers(c);
    }

    /** "저장된 대화 기록 모두 삭제" — 열린 대화의 디스크 기록도 지우고 세션은 메모리로 계속한다(현행). */
    async deleteAll(): Promise<number> {
        const c = this.control();
        if (!c) return 0;
        const n = await c.transcriptSync.deleteAll();
        this.renewOthers(c);
        return n ?? 0;
    }

    private renewOthers(except: ChatSession): void {
        for (const s of this.sessions) if (s !== except) void s.transcriptSync.renewLease();
    }

    // ── 세션 사건 ──

    connectionChanged(s: ChatSession, info: ConnectionInfo): void {
        if (s === this.control()) this.deps.settings.setSkillsConnection(info.connected);
    }

    sessionInit(s: ChatSession, payload: any): void {
        this.lastInit.set(s.key, payload);
        void this.deps.updateNotifier.handleSessionInit(payload);
        if (s === this.control()) {
            try { this.deps.settings.setSkillsFromServer(payload || {}); }
            catch (e) { this.deps.env.log(`설정 패널 스킬 반영 실패: ${e instanceof Error ? e.message : String(e)}`); }
            this.applyProviders(payload, true);
        } else {
            this.applyProviders(payload, false);
        }
    }

    /** 프로바이더 메타를 설정 패널에 — 제어 세션은 매번(현행), 그 밖은 마지막으로 적용한 것과 다를 때만(§10 #13). */
    private applyProviders(payload: any, always: boolean): void {
        const cfg = (payload && payload.config) || {};
        const providers = cfg.providers || cfg.LLM_PROVIDERS;
        if (!providers) return;
        const key = JSON.stringify([providers, cfg.default_provider ?? null]);
        if (!always && key === this.lastProvidersKey) return;
        this.lastProvidersKey = key;
        this.deps.settings.setProvidersFromServer(providers, cfg.default_provider);
    }

    turnEnded(_s: ChatSession): void {
        void this.deps.updateNotifier.notifyTurnIdle();
    }

    runningChanged(s: ChatSession): void {
        this.panels?.refresh(s);
    }

    needSurface(s: ChatSession): void {
        void this.panels?.reveal(s, { preserveFocus: true });
    }

    reconnectHalted(_s: ChatSession): void {
        if (this.haltNoticeOpen) return;
        this.haltNoticeOpen = true;
        void vscode.window.showWarningMessage(
            'DeepAssist 서버에 3회 연속 연결하지 못해 자동 재연결을 멈췄습니다. '
            + '서버 주소를 확인한 뒤 재연결하세요.',
            '재연결',
        ).then((choice) => {
            this.haltNoticeOpen = false;
            if (choice !== '재연결') return;
            for (const x of this.sessions) if (x.isHalted()) x.manualReconnect();
        });
    }

    skillsView(s: ChatSession, view: UserSkillsView): void {
        if (s === this.control()) this.deps.settings.setUserSkills(view);
    }

    testResult(payload: any): void {
        this.deps.settings.handleTestResult(String(payload.id || ''), !!payload.ok, String(payload.message || ''));
    }

    openSettings(): void { this.deps.openSettings(); }

    showConversations(): void { this.deps.showConversations(); }

    skillAction(action: string): void { this.deps.runSkillAction(action); }

    titleChanged(s: ChatSession): void {
        this.panels?.refresh(s);
    }

    // ── 탭 요청(기록 패널 · ＋ 새 탭) — 다음 단계에서 채운다 ──

    newTab(_from: ChatSession): void { }

    historyRequest(_from: ChatSession): void { }

    historyOpen(_from: ChatSession, _id: string): void { }

    historyRename(_from: ChatSession, _id: string, _title: string): void { }

    historyDelete(_from: ChatSession, _id: string): void { }

    // ── 패널 ──

    /** 이 세션의 채팅을 연다. 세션을 고르지 않으면 활성 세션. */
    reveal(s?: ChatSession, opts: { preserveFocus?: boolean } = {}): Promise<void> {
        const target = s || this.active();
        if (!target || !this.panels) return Promise.resolve();
        return this.panels.reveal(target, opts);
    }

    surfaceForRestored(key: string | undefined, hasPanel: (s: ChatSurface) => boolean): ChatSurface | undefined {
        if (!this.deps.multi) return this.control();
        const byKey = this.byKey(key);
        if (byKey) return byKey;
        const free = this.sessions.filter((s) => !hasPanel(s));
        return free.length === 1 ? free[0] : undefined;
    }

    surfacesWithoutPanel(): ChatSurface[] {
        return this.sessions.filter((s) => !this.panels?.hasPanel(s));
    }

    onFocused(surface: ChatSurface): void {
        this.focusOrder = this.focusOrder.filter((k) => k !== surface.key);
        this.focusOrder.push(surface.key);
    }

    onOpened(surface: ChatSurface): void {
        this.onFocused(surface);
        const s = this.byKey(surface.key);
        if (s && s !== this.control()) this.connectSession(s);
    }

    onClosed(_surface: ChatSurface): void { }

    // ── 내부 ──

    /** 탭 정보를 그 세션의 webview에 — 탭 키(재시작 짝짓기) · 상한 · 기능 켬. */
    private pushTabInfo(s: ChatSession): void {
        s.chatController.setTabInfo({ key: s.key, cap: this.deps.cap, multi: this.deps.multi });
    }

    /** 세션이 둘 이상이면 상태 문구·토스트 앞에 대화 제목을 붙인다(§08 표시 규칙). */
    private updatePrefixes(): void {
        const on = this.deps.multi && this.sessions.length > 1;
        for (const s of this.sessions) s.statusPrefixEnabled = on;
    }
}
