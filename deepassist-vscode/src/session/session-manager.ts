/**
 * 대화 세션 관리자 — 세션 생성·종료 · 상한 · 활성 세션 · 제어 세션 · 기록 목록 · 기동 복원 · 종료
 * (docs/design/multi-session-tabs.html §05~§08).
 *
 * - **활성 세션**: 마지막으로 포커스된 탭의 세션. 명령(`gtas.stop` · `gtas.attachToContext` · `gtas.sendPrompt` · …)은 여기로 간다.
 * - **제어 세션**(M10): 가장 오래 살아 있는 세션. 설정 패널(연결 테스트 · 프로바이더 목록 · 스킬 상태) · 보존 정리 · 모두 삭제가 이
 *   세션의 연결과 저장소 인스턴스를 쓴다. 설정 패널은 `session_init`마다 직접 입력한 모델 칸을 서버 기본값으로 되돌리므로, 다른 세션의
 *   `session_init`은 프로바이더 메타가 마지막으로 적용한 것과 다를 때만 넘긴다(§10 #13). 업데이트 알림은 어느 세션의 것이든 받는다.
 * - 자동 재연결 정지 안내는 관리자가 **장애마다 한 번** 띄우고 "재연결"은 멈춘 세션 전부에 건다(§10 #31). "한 번"은 이미 멈춘 다른 세션이
 *   있는가로 가른다 — 토스트가 닫혔는지로 가르면, 닫지 않은 토스트(알림 센터로 접힌 것)가 그 뒤의 모든 안내를 막는다.
 *
 * **탭과 세션의 수명(§05).** 휴면 → 열림 → 분리(탭을 닫았다, 세션은 산다) → 닫는 중 → 끝(기록에만 남는다).
 * 분리된 세션은 아래가 모두 참일 때만 끝낸다(`endBlocker`) — 판정 시점은 탭 닫힘 · 턴 종료(컨트롤러가 `agent_complete`를 처리한 뒤) ·
 * **그 턴의 commit 도착** · 복원 종료 · 자동 재연결 정지 · 세션 수 변화 · 제어 세션의 서버 능력 확인이다.
 * ⚠ commit 도착을 빼지 말 것 — 서버는 턴 종료 통지 뒤에 commit을 보내므로 턴 종료 때의 "다시 열 수 있는가"는 직전 commit의 값이다.
 *   직전 commit이 복원 불가(예: 중지한 턴)였으면 그 판정에서 막힌 채, 다른 계기가 올 때까지 연결과 상한 한 자리를 쥐고 남았다
 *   (2026-11-27 UI 종단 실측에서 발견 — 중지했던 대화의 탭을 실행 중에 닫으면 턴이 끝나도 기록으로 가지 않았다).
 *   ① 탭이 없다 ② 실행 중이 아니다 ③ 복원·전환 중이 아니다 ④ 보낸 턴이 없거나 기록에서 다시 열 수 있다(서버 능력은 제어 세션에게
 *   묻는다 — 휴면 세션은 스스로는 모른다. 모르면 판정을 미룬다) ⑤ 살아 있는 세션이 둘 이상이다(마지막 세션은 남긴다, M4 ①).
 * 끝내는 절차의 **순서가 계약이다**: 닫는 중 표시 → `waitForCommit`(마지막 commit) → 다시 열 수 있는지 재확인(아니면 분리로 되돌린다) →
 * 화면 사본 마저 쓰기 → `onRefresh('keep')` + `whenIdle`(closed/archived · 잠금 해제 · 포인터 칸 비움) → 도구 회수 · 연결 종료 →
 * 관리자에서 빼고 목록 저장 → 제어 세션 승계.
 *
 * **기록(§06).** 목록은 제어 세션의 저장소 인스턴스로 읽고, 같은 창의 다른 탭이 쥔 대화는 "다른 창"이 아니라 "열림"으로 바꿔 보인다
 * (잠금 주인이 동기화 인스턴스마다 달라 탭끼리도 배타다, C3). 다시 열기는 기존 경로를 그대로 쓴다(M11) — 새 탭이면 연결하기 **전에**
 * 대화를 쥐고(`seedCaps` → `switchTo` → `replaceScreen` → 연결, 첫 session_init이 복원), 이미 연결된 빈 탭이면 목록 전환
 * (`setSwitching` → 화면 저장 → `waitForCommit` → `switchTo` → `replaceScreen` → 세션 리셋 + 재연결). 같은 대화는 한 탭에만 연다(M12).
 * 이름 바꾸기는 열린 대화면 **그 세션의** 저장 큐로 한다. 열린 대화 · 닫는 중 · 다른 창의 대화는 지우지 않는다.
 */

/** 기록 패널의 행(`history_list.items`). `status`는 here | open | closing | other_window | stored | blocked. */
export interface HistoryItem {
    id: string;
    title: string;
    turns: number;
    /** 마지막 갱신으로부터 지난 시간(ms) — webview가 자기 시계로 날짜를 낸다(확장 호스트와 다른 머신일 수 있다). */
    age: number;
    status: 'here' | 'open' | 'closing' | 'other_window' | 'stored' | 'blocked';
    why: string;
    running: boolean;
    deletable: boolean;
    /** 보관 표시 — 기록 한도와 자동 정리가 지우지 않는다(ADR-0018). */
    kept: boolean;
}

import * as vscode from 'vscode';
import { randomUUID } from 'crypto';
import { ConnectionInfo } from '../connection/ws-client';
import { UserSkillsView } from '../skills/skill-sync';
import { ChatPanelProvider, ChatSurface, PanelHost } from '../providers/chat-panel';
import { ChatSession, SessionEnv, SessionEvents, TabRequests } from './chat-session';
import { OpenTabs } from './open-tabs';
import { SWITCHED_INTERRUPTED_REASON } from '../transcript/sdk-transcript-sync';
import { chatTabs } from '../util/editor-target';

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
    /** 탭을 닫았지만 살아 있는 세션(분리). */
    private detached: Set<string> = new Set();
    /** 끝내는 절차를 도는 세션 — 그 대화를 여는 요청은 끝나기를 기다린다. */
    private closing: Map<string, Promise<boolean>> = new Map();
    /**
     * 끝내는 중인 세션의 대화 id — 절차를 시작할 때 쥔다. 절차 중의 `onRefresh('keep')`가 세션의 대화를 비우므로, 그 뒤 잠금을 풀 때까지
     * 세션만 보아서는 그 대화가 "닫는 중"도 "이 창의 것"도 아니게 보인다(기록 행이 "다른 창"이 되고 열기가 기다리지 않고 실패했다, 2026-11-27).
     */
    private closingIds: Map<string, string> = new Map();
    /**
     * 끝내는 절차가 되돌릴 수 없는 단계(대화 보관 `onRefresh('keep')`)를 넘은 세션. 그 뒤 VSCode가 복원한 그 탭(닫은 탭 다시 열기)은
     * 이 세션에 붙이지 않는다 — 붙이면 곧 패널째 닫힌다. 끝난 뒤 그 대화를 기록에서 다시 연다(`reopenEnding`).
     */
    private ending: Set<string> = new Set();
    /** 지정한 제어 세션 — 그 세션이 끝날 때까지 바꾸지 않는다(끝내는 중에도 연결돼 있으므로 설정 패널을 계속 맡는다). */
    private controlKey?: string;
    /** 진행 중인 "끝낼 수 있는가" 판정 — 세션마다 한 줄로 세운다(겹친 계기가 판정을 둘로 가르지 않게). */
    private evaluations: Map<string, Promise<void>> = new Map();
    /** 분리 세션을 끝내지 않은 마지막 이유 — 같은 이유를 판정 때마다 다시 적지 않는다(턴 종료 · session_init마다 판정한다). */
    private lastBlocker: Map<string, string> = new Map();
    /** 연결해도 되는가 — 신원을 정한 뒤에 연다(소켓 헤더는 열 때 한 번 정해진다). 그 전에 열린 탭은 이때 붙인다. */
    private connectAllowed = false;
    /** 확장 종료가 시작됐다 — 그 뒤의 탭 닫힘은 무시한다. */
    private shuttingDown = false;
    /** 만들었지만 아직 탭을 열지 않은 세션(기록에서 새 탭으로 여는 중) — 그 틈의 탭 목록 변화가 이 세션을 "탭이 닫힌 세션"으로 읽으면 안 된다. */
    private settingUp: Set<string> = new Set();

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

    /**
     * 제어 세션(M10) — 지정한 세션이 살아 있으면 그 세션이고(끝내는 중이어도 — 아직 연결돼 있다), 끝났으면 **끝내는 중이 아닌** 세션 가운데
     * 가장 오래된 세션이다. 세션이 하나도 없을 때는 없다(기동 중 잠깐). 승계 때 끝내는 중인 세션을 고르면 곧 끝날 연결을 새로 열고 설정 패널이
     * 죽어 가는 세션을 본다(탭을 모두 닫을 때, 2026-11-27). 끝내는 절차는 살아 있는 세션을 하나 이상 남기므로(`end`의 동기 확인) 보통은 하나가 있다.
     */
    control(): ChatSession | undefined {
        const held = this.byKey(this.controlKey);
        if (held && !held.isDisposed()) return held;
        return this.sessions.find((x) => !this.closing.has(x.key)) || this.sessions[0];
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
     * 되찾지 못한 항목·분리된 항목·상한 밖의 항목은 버린다(분리된 항목의 대화는 기록에 닫힌 대화로 남긴다).
     *
     * ⚠ **항목이 전부 분리였고 세션이 하나도 안 남으면 버린 항목을 앞에서부터 다시 본다** — 분리 항목이어도 대화를 되찾는다(연결은 언제나 하나 있다).
     *   탭을 하나만 쓰는 사용자가 채팅 탭을 닫아 둔 채 재시작하면 그 항목은 분리로 저장돼 있다. 분리 항목을 전부 버리면 그 대화가
     *   재시작마다 기록으로 밀려난다 — v1.3.x는 탭이 열려 있든 닫혀 있든 되찾았다(2026-11-27 검증에서 발견한 회귀, M4 ①).
     *   ⚠ 열려 있던 항목이 하나라도 있으면(되찾을 대화가 없는 빈 탭이어도) 그 탭이 우선이다 — 분리 항목을 되찾으면 VSCode가 복원한 그 탭은
     *   짝이 없어 닫히고 사용자가 닫았던 대화가 대신 살아난다(2026-11-27 재검토에서 발견).
     *   되찾을 것이 끝내 없으면 첫 열린 항목(없으면 첫 항목)의 키로 빈 세션을 만든다(복원된 탭이 그 키로 짝지어진다).
     * 남긴 항목의 분리 표시는 지운다 — 이 창에서는 탭이 닫히는 것을 다시 본다.
     */
    async startup(): Promise<void> {
        const entries = this.deps.openTabs.load();
        const skipped: typeof entries = [];
        const adopt = async (key: string): Promise<boolean> => {
            const s = this.create(key);
            if (await s.adoptAtStartup()) return true;
            this.sessions = this.sessions.filter((x) => x !== s);
            s.dispose();
            return false;
        };
        for (const e of entries) {
            if (e.detached || this.sessions.length >= this.deps.cap) skipped.push(e);
            else await adopt(e.key);
        }
        if (this.sessions.length === 0 && entries.every((e) => e.detached)) {
            for (const e of skipped) {
                if (!await adopt(e.key)) continue;
                skipped.splice(skipped.indexOf(e), 1);
                break;
            }
        }
        if (this.sessions.length === 0) this.create((entries.find((e) => !e.detached) || entries[0])?.key);
        const dropped = skipped.map((e) => e.conversation).filter((id): id is string => !!id
            && !this.sessions.some((s) => s.transcriptSync.activeConversationId() === id));
        this.deps.openTabs.retain(this.sessions.map((s) => s.key));
        for (const s of this.sessions) {
            this.deps.openTabs.setDetached(s.key, false);
            s.start();
        }
        const control = this.control();
        this.controlKey = control?.key;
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
        if (!this.connectAllowed || this.shuttingDown || !s.isDormant() || s.isDisposed()) return;
        s.connect().catch((e: any) => this.deps.env.log(`대화 탭 연결 실패: ${e?.message || e}`));
    }

    /**
     * 확장 종료 — 모든 세션을 병렬로(복원 대기 중단 → 화면 저장 → 잠금 해제). 예산은 호출자(`deactivate`)가 합쳐서 정한다.
     * 종료가 시작되면 새 연결도 새 끝내는 절차도 시작하지 않는다(`connectSession` · `evaluateNow`) — 이미 돌던 끝내는 절차가 제어 세션을 물려주며
     * 휴면 세션을 연결했다(그 세션의 기록 동기화는 이미 종료됐다, 2026-11-27).
     * ⚠ 종료가 시작된 뒤에 오는 탭 닫힘은 수명에 반영하지 않는다(`shuttingDown`) — 창이 닫히며 패널이 dispose되는 것을 "사용자가 탭을 닫았다"로
     *   읽으면 그 탭이 분리로 저장돼 다음 기동이 버린다. VSCode가 종료 때 dispose를 확장에 전달하는지는 실측하지 못했다(실제 VSCode 점검 항목).
     */
    async shutdown(): Promise<void> {
        this.shuttingDown = true;
        await Promise.all(this.sessions.map((s) => s.shutdown().catch(() => undefined)));
    }

    // ── 보존 정리 · 모두 삭제(제어 세션, §06) ──

    /** 보존 정리 — 제어 세션이 한 번 돌리고, 나머지 세션은 잠금을 곧바로 다시 본다(지워진 대화의 디스크 연결을 끊는다, C5). */
    async prune(): Promise<void> {
        const c = this.control();
        if (!c) return;
        await c.transcriptSync.prune();
        this.renewOthers(c);
        this.historyChanged();
    }

    /** "저장된 대화 기록 모두 삭제" — 열린 대화의 디스크 기록도 지우고 세션은 메모리로 계속한다(현행). */
    async deleteAll(): Promise<number> {
        const c = this.control();
        if (!c) return 0;
        const n = await c.transcriptSync.deleteAll();
        this.renewOthers(c);
        this.historyChanged();
        return n ?? 0;
    }

    private renewOthers(except: ChatSession): void {
        for (const s of this.sessions) if (s !== except) void s.transcriptSync.renewLease();
    }

    // ── 세션 사건 ──

    connectionChanged(s: ChatSession, info: ConnectionInfo): void {
        if (s === this.control()) this.deps.settings.setSkillsConnection(info.connected);
        if (info.rejected) void this.evaluate(s);
    }

    sessionInit(s: ChatSession, payload: any): void {
        this.lastInit.set(s.key, payload);
        const apps = payload && payload.apps;
        void vscode.commands.executeCommand('setContext', 'gtas.appsAvailable', Array.isArray(apps) && apps.length > 0);
        void this.evaluate(s);
        void this.deps.updateNotifier.handleSessionInit(payload);
        if (s === this.control()) {
            try { this.deps.settings.setSkillsFromServer(payload || {}); }
            catch (e) { this.deps.env.log(`설정 패널 스킬 반영 실패: ${e instanceof Error ? e.message : String(e)}`); }
            this.applyProviders(payload, true);
            this.evaluateAll();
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

    turnEnded(s: ChatSession): void {
        void this.deps.updateNotifier.notifyTurnIdle();
        void this.evaluate(s);
        if (s.transcriptSync.turnsSent() === 1) void this.pruneByCount();
    }

    /**
     * 기록 개수 한도(ADR-0018) — 대화가 기록에 처음 오를 때(그 대화의 첫 턴이 끝났을 때) 본다. 기간 · 총량 정리는 기동 때와 6시간마다다.
     * 기록 판정을 맡은 세션의 큐로 돌린다(지금 대화 · 다른 탭이 쥔 대화는 지우지 않는다).
     */
    async pruneByCount(): Promise<void> {
        const c = this.librarian();
        if (!c) return;
        await c.transcriptSync.pruneByCount();
        this.historyChanged();
    }

    commitReceived(s: ChatSession): void {
        void this.evaluate(s);
    }

    restoringChanged(s: ChatSession, on: boolean): void {
        if (!on) void this.evaluate(s);
    }

    runningChanged(s: ChatSession): void {
        this.panels?.refresh(s);
    }

    needSurface(s: ChatSession): void {
        void this.panels?.reveal(s, { preserveFocus: true });
    }

    reconnectHalted(s: ChatSession): void {
        void this.evaluate(s);
        if (this.sessions.some((x) => x !== s && x.isHalted())) return;
        void vscode.window.showWarningMessage(
            'DeepAssist 서버에 3회 연속 연결하지 못해 자동 재연결을 멈췄습니다. '
            + '서버 주소를 확인한 뒤 재연결하세요.',
            '재연결',
        ).then((choice) => {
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
        this.historyChanged();
    }

    // ── 탭 요청(기록 패널 · ＋ 새 탭) ──

    /** ＋ 새 탭 — 상한을 넘으면 열지 않고 안내한다(§04 C). 빈 대화로 연결해 연다. */
    newTab(from?: ChatSession): ChatSession | undefined {
        if (!this.deps.multi) return undefined;
        if (!this.hasRoom()) {
            this.notifyCap(from);
            return undefined;
        }
        const s = this.create();
        s.start();
        this.connectSession(s);
        void this.reveal(s);
        this.evaluateAll();
        return s;
    }

    /** 새 세션을 만들 자리가 있는가 — 상한은 열린 탭이 아니라 살아 있는 세션 수다(M3). */
    hasRoom(): boolean {
        return this.sessions.length < this.deps.cap;
    }

    /** 상한 안내 — 그 탭의 입력창 위에 한 줄(대화에 남기지 않는다). 탭이 없으면 알림으로. */
    notifyCap(from?: ChatSession): void {
        const target = from && this.panels?.hasPanel(from) ? from : this.active();
        const text = `대화 탭은 ${this.deps.cap}개까지 열 수 있습니다.`;
        if (target && this.panels?.hasPanel(target) && target.chatController.hasReadyWebview()) {
            target.chatController.sendOutOfBand({ type: 'tab_notice' as any, payload: { kind: 'cap', cap: this.deps.cap, text } });
            void this.reveal(target);
            return;
        }
        void vscode.window.showInformationMessage(`DeepAssist: ${text} 쓰지 않는 탭을 닫으면 새 탭을 열 수 있습니다.`, '열린 대화 보기')
            .then((c) => { if (c) void this.showOpenChats(); });
    }

    /**
     * 열린 대화 고르기(§04 D) — 탭을 닫았지만 아직 일하는 대화도 보이고, 고르면 탭이 다시 열린다. 다시 열 수 없어 남은 분리 세션은
     * "끝내기"로 확인을 거쳐 버릴 수 있다.
     */
    async showOpenChats(_from?: ChatSession): Promise<void> {
        type Pick = vscode.QuickPickItem & { session?: ChatSession; fresh?: boolean };
        const endBtn = { iconPath: new vscode.ThemeIcon('close'), tooltip: '이 대화 끝내기' };
        const build = (): Pick[] => [
            ...this.sessions.map((s): Pick => {
                const tabOpen = !!this.panels?.hasPanel(s);
                const unseen = !tabOpen && !this.detached.has(s.key);
                const state = this.closing.has(s.key) ? '닫는 중'
                    : s.isRunning() ? (tabOpen ? '실행 중' : '탭 닫힘 · 실행 중')
                    : unseen ? '아직 열지 않은 탭'
                    : !tabOpen ? '탭 닫힘'
                    : s.transcriptSync.turnsSent() === 0 && s.chatController.isEmptyScreen() ? '비어 있음' : '';
                return {
                    label: `${s.isRunning() ? '$(sync~spin) ' : ''}${s.displayTitle(60)}`,
                    description: state,
                    buttons: this.detached.has(s.key) && !tabOpen && !s.isRunning() && !this.closing.has(s.key) && this.sessions.length > 1 ? [endBtn] : [],
                    session: s,
                };
            }),
            ...(this.hasRoom() ? [{ label: '$(add) 새 탭', fresh: true } as Pick] : []),
        ];
        const qp = vscode.window.createQuickPick<Pick>();
        qp.title = `열린 DeepAssist 대화 — ${this.sessions.length}/${this.deps.cap}`;
        qp.placeholder = '대화를 고르면 그 탭으로 갑니다';
        qp.items = build();
        qp.onDidTriggerItemButton(async (e) => {
            const s = e.item.session;
            if (!s) return;
            const ok = await vscode.window.showWarningMessage(
                `"${s.displayTitle(60)}" 대화를 끝낼까요? 이 대화는 기록에서 다시 열 수 없습니다 — 맥락을 잃습니다.`, { modal: true }, '끝내기');
            if (ok !== '끝내기') return;
            await this.end(s, { force: true });
            qp.items = build();
        });
        const picked = await new Promise<Pick | undefined>((resolve) => {
            qp.onDidAccept(() => resolve(qp.selectedItems[0]));
            qp.onDidHide(() => resolve(undefined));
            qp.show();
        });
        qp.dispose();
        if (!picked) return;
        if (picked.fresh) { this.newTab(this.active()); return; }
        if (picked.session && !picked.session.isDisposed()) void this.reveal(picked.session);
    }

    historyRequest(from: ChatSession): void {
        void this.historyItems(from).then((items) => {
            const max = Math.max(0, Number(this.deps.env.transcriptSettings().maxConversations) || 0);
            from.chatController.sendOutOfBand({ type: 'history_list' as any, payload: {
                items, open: this.sessions.length, max: this.deps.cap,
                limit: { used: items.filter((x) => !x.kept).length, max },
            } });
        }).catch((e) => this.deps.env.log(`기록 목록을 만들지 못했다: ${e?.message || e}`));
    }

    /** 기록 패널을 연다(`gtas.showHistory`) — 활성 탭을 열고 그 webview에 패널을 띄운다. */
    async showHistory(): Promise<void> {
        const s = this.active();
        if (!s) return;
        await this.reveal(s);
        s.chatController.showHistoryPanel();
    }

    historyOpen(from: ChatSession, id: string): Promise<void> {
        return this.openConversation(id, from).then((error) => {
            this.historyResult(from, 'open', id, error);
            this.historyChanged();
        });
    }

    /**
     * 기록에서 대화를 연다(§06 "다시 열기").
     * @returns 실패 사유(성공이면 '')
     */
    async openConversation(id: string, from?: ChatSession): Promise<string> {
        if (!this.deps.multi) return '대화 탭 기능이 꺼져 있습니다';
        const closingS = this.closingHolder(id);
        if (closingS && await this.whenClosed(closingS)) return this.openConversation(id, from);
        const held = this.holderOf(id);
        if (held) {
            await this.reveal(held);
            return '';
        }
        const item = (await this.historyItems(from)).find((x) => x.id === id);
        if (!item) return '기록이 없습니다';
        if (item.status === 'other_window') return '다른 창에서 쓰고 있는 대화입니다';
        if (item.status === 'blocked') return `이 대화는 이어갈 수 없습니다 — ${item.why}`;
        const caps = this.sessions.find((s) => s.isConnected() && s.transcriptSync.hasServerCaps());
        if (!caps) return '서버에 연결된 뒤에 열 수 있습니다';
        const reuse = from && this.isPristine(from) ? from : undefined;
        if (!reuse && !this.hasRoom()) {
            this.notifyCap(from);
            return `대화 탭은 ${this.deps.cap}개까지 열 수 있습니다`;
        }
        return reuse ? this.switchInPlace(reuse, id) : this.openInNewTab(id, caps);
    }

    /** 이 탭이 빈 새 대화인가(보낸 턴 0 · 화면 비어 있음 · 실행·복원·전환 중 아님) — 기록에서 연 대화를 이 자리에 쓴다. */
    private isPristine(s: ChatSession): boolean {
        return !s.isDisposed() && !this.closing.has(s.key) && s.transcriptSync.turnsSent() === 0 && !s.isRunning()
            && !s.transcriptSync.isRestoring() && !s.chatController.isSwitching() && s.chatController.isEmptyScreen()
            && !s.transcriptSync.activeConversationId();
    }

    /** 새 탭 — 연결하기 **전에** 대화를 쥔다(재시작 후 이어가기와 같은 길). 첫 session_init이 복원을 올린다. */
    private async openInNewTab(id: string, capsFrom: ChatSession): Promise<string> {
        const s = this.create();
        this.settingUp.add(s.key);
        try {
            s.transcriptSync.seedCaps(capsFrom.transcriptSync.serverCaps());
            let r: Awaited<ReturnType<ChatSession['transcriptSync']['switchTo']>>;
            try {
                r = await s.transcriptSync.switchTo(id);
            } catch (e: any) {
                r = { error: e?.message || String(e) };
            }
            if ('error' in r) {
                this.discard(s);
                return `대화를 열지 못했습니다 — ${r.error}`;
            }
            this.loadScreen(s, r.screen, r.title);
            s.start();
            this.connectSession(s);
            await this.reveal(s);
        } finally {
            this.settingUp.delete(s.key);
        }
        this.evaluateAll();
        return '';
    }

    /** 이미 연결된 빈 탭 — 기존 목록 전환 그대로(Phase 4). 다음 session_init이 차단을 풀고 복원을 올린다. */
    private async switchInPlace(s: ChatSession, id: string): Promise<string> {
        const fresh = s.isDormant();
        s.chatController.setSwitching(true);
        await s.screenPersister.flush();
        await s.transcriptSync.waitForCommit(3000);
        if (!s.transcriptSync.hasServerCaps()) {
            const c = this.sessions.find((x) => x.transcriptSync.hasServerCaps());
            if (c) s.transcriptSync.seedCaps(c.transcriptSync.serverCaps());
        }
        const r = await s.transcriptSync.switchTo(id);
        if ('error' in r) {
            s.chatController.setSwitching(false);
            return `대화를 열지 못했습니다 — ${r.error}`;
        }
        this.loadScreen(s, r.screen, r.title);
        await this.reveal(s);
        if (fresh) {
            this.connectSession(s);
        } else {
            s.wsClient.sendSessionReset();
            s.wsClient.manualReconnect();
        }
        return '';
    }

    private loadScreen(s: ChatSession, screen: unknown, title?: string): void {
        s.clearChanges();
        try {
            s.chatController.replaceScreen(screen, SWITCHED_INTERRUPTED_REASON);
        } catch (e: any) {
            s.note(`기록 — 화면 사본을 되살리지 못했다(빈 화면으로): ${e?.message || e}`);
            s.chatController.replaceScreen(null, '');
        }
        s.setTitle(title || '');
    }

    /** 연결하지 않은 채 만든 세션을 버린다(기록에서 열기 실패). */
    private discard(s: ChatSession): void {
        s.dispose();
        this.sessions = this.sessions.filter((x) => x !== s);
        this.deps.openTabs.remove(s.key);
        this.updatePrefixes();
        this.syncControl();
    }

    historyRename(from: ChatSession, id: string, title: string): Promise<void> {
        return (async () => {
            const closingS = this.closingHolder(id);
            if (closingS) await this.whenClosed(closingS);
            const owner = this.holderOf(id) || this.control();
            if (!owner) return;
            const r = await owner.transcriptSync.renameConversation(id, title);
            if (r.title && this.holderOf(id) === owner) owner.setTitle(r.title);
            this.historyResult(from, 'rename', id, r.error || '');
            this.historyChanged();
        })();
    }

    /** 보관 표시를 켜고 끈다(ADR-0018) — 이름 바꾸기와 같은 길(그 대화를 쥔 세션의 큐 · 끝내는 중이면 끝난 뒤). */
    historyKeep(from: ChatSession, id: string, kept: boolean): Promise<void> {
        return (async () => {
            const closingS = this.closingHolder(id);
            if (closingS) await this.whenClosed(closingS);
            const owner = this.holderOf(id) || this.control();
            if (!owner) return;
            const r = await owner.transcriptSync.setKept(id, kept);
            this.historyResult(from, 'keep', id, r.error || '');
            this.historyChanged();
        })();
    }

    historyDelete(from: ChatSession, id: string): Promise<void> {
        return (async () => {
            const holder = this.holderOf(id);
            const error = holder && holder === from ? '탭을 닫은 뒤 지울 수 있습니다'
                : this.closingHolder(id) ? '기록에 보관하는 중입니다 — 끝난 뒤 지울 수 있습니다'
                : holder ? '열려 있는 대화는 지울 수 없습니다 — 그 탭을 닫은 뒤 지울 수 있습니다'
                : (await this.librarian()?.transcriptSync.deleteConversation(id))?.error || '';
            this.historyResult(from, 'delete', id, error);
            this.historyChanged();
        })();
    }

    // ── 패널 ──

    /** 이 세션의 채팅을 연다. 세션을 고르지 않으면 활성 세션. 끝내는 중인 세션은 끝나기를 기다린다(끝났으면 열지 않는다). */
    async reveal(s?: ChatSession, opts: { preserveFocus?: boolean } = {}): Promise<void> {
        const target = s || this.active();
        if (!target || !this.panels) return;
        const closing = this.closing.get(target.key);
        if (closing) await closing;
        if (target.isDisposed()) {
            const next = this.active();
            if (!s && next && next !== target && !next.isDisposed()) return this.reveal(next, opts);
            return;
        }
        return this.panels.reveal(target, opts);
    }

    surfaceForRestored(key: string | undefined, hasPanel: (s: ChatSurface) => boolean): ChatSurface | undefined {
        if (!this.deps.multi) return this.control();
        const byKey = this.byKey(key);
        if (byKey) return this.ending.has(byKey.key) ? undefined : byKey;
        if (key) return undefined;
        const free = this.sessions.filter((s) => !hasPanel(s));
        return free.length === 1 ? free[0] : undefined;
    }

    /**
     * 끝내는 절차가 대화를 보관한 뒤에 VSCode가 그 탭을 복원했다(닫은 탭 다시 열기) — 끝나기를 기다려 그 대화를 기록에서 새 탭으로 다시 연다
     * (보낸 턴이 없던 세션이면 빈 새 탭). 그 세션이 그런 단계에 있지 않으면 undefined(평소처럼 짝짓는다).
     */
    reopenEnding(key: string | undefined): Promise<void> | undefined {
        if (!key || !this.ending.has(key)) return undefined;
        const id = this.closingIds.get(key);
        const done = this.closing.get(key) || Promise.resolve(true);
        return (async () => {
            const ended = await done.catch(() => true);
            const alive = this.byKey(key);
            if (!ended && alive) {
                await this.reveal(alive);
                return;
            }
            const error = id ? await this.openConversation(id) : (this.newTab(this.active()) ? '' : '새 탭을 열 자리가 없다');
            if (error) this.active()?.note(`닫은 탭을 다시 열지 못했다 — ${error}`);
        })();
    }

    surfacesWithoutPanel(): ChatSurface[] {
        return this.sessions.filter((s) => !this.panels?.hasPanel(s));
    }

    onFocused(surface: ChatSurface): void {
        this.focusOrder = this.focusOrder.filter((k) => k !== surface.key);
        this.focusOrder.push(surface.key);
    }

    onOpened(surface: ChatSurface, focused = true): void {
        if (focused) this.onFocused(surface);
        const s = this.byKey(surface.key);
        if (!s) return;
        this.detached.delete(s.key);
        this.lastBlocker.delete(s.key);
        this.deps.openTabs.setDetached(s.key, false);
        this.connectSession(s);
    }

    /** 탭을 닫았다 — 분리. 곧바로 "끝낼 수 있는가"를 본다. 다중 탭이 꺼져 있으면 종전대로(세션 유지). */
    onClosed(surface: ChatSurface): void {
        if (!this.deps.multi || this.shuttingDown) return;
        const s = this.byKey(surface.key);
        if (!s || s.isDisposed()) return;
        this.detached.add(s.key);
        this.deps.openTabs.setDetached(s.key, true);
        this.focusOrder = this.focusOrder.filter((k) => k !== s.key);
        void this.evaluate(s);
    }

    /**
     * 탭이 없는 세션을 분리로 본다 — 복원된 탭은 처음 보일 때만 패널로 넘어오므로, 보지 않고 닫은 탭의 세션은 `onClosed`를 받지 못한다.
     * 넘겨받지 못한 채팅 탭이 하나도 남지 않았을 때만 판단한다(남아 있으면 어느 세션의 탭인지 모른다). 탭 목록이 바뀔 때와 기동 직후에 부른다.
     */
    reconcileOrphans(): void {
        if (!this.deps.multi || !this.panels) return;
        if (chatTabs().length > this.panels.count()) return;
        for (const s of this.sessions) {
            if (this.panels.hasPanel(s) || this.panels.isOpening(s) || this.settingUp.has(s.key)) continue;
            if (this.detached.has(s.key) || this.closing.has(s.key) || this.panels.mayHaveRestoredTab(s)) continue;
            this.onClosed(s);
        }
    }

    // ── 끝내기(§05) ──

    isDetached(s: ChatSession): boolean {
        return this.detached.has(s.key);
    }

    isClosing(s: ChatSession): boolean {
        return this.closing.has(s.key);
    }

    /** 끝내는 중인 대화 — 그 대화 id(기록 패널이 "닫는 중"으로 보인다). */
    closingConversations(): Set<string> {
        const ids = new Set<string>();
        for (const k of this.closing.keys()) {
            const id = this.closingIds.get(k) || this.byKey(k)?.transcriptSync.activeConversationId();
            if (id) ids.add(id);
        }
        return ids;
    }

    /** 이 대화를 끝내는 중인 세션(없으면 undefined). */
    private closingHolder(id: string): ChatSession | undefined {
        for (const k of this.closing.keys()) {
            const s = this.byKey(k);
            if (s && (this.closingIds.get(k) === id || s.transcriptSync.activeConversationId() === id)) return s;
        }
        return undefined;
    }

    /** 진행 중인 판정과 끝내는 절차가 끝나기를 기다린다. 끝났으면 true. */
    async whenClosed(s: ChatSession): Promise<boolean> {
        await this.evaluations.get(s.key);
        const p = this.closing.get(s.key);
        return p ? p : s.isDisposed();
    }

    /** 분리된 세션 모두를 다시 본다(세션 수 변화 · 제어 세션의 서버 능력 확인). */
    private evaluateAll(): void {
        for (const s of this.sessions) if (this.detached.has(s.key)) void this.evaluate(s);
    }

    /** 분리된 세션을 끝낼 수 있으면 끝낸다. 판정은 세션마다 한 줄이다. */
    private evaluate(s: ChatSession): Promise<void> {
        if (!this.deps.multi || !this.detached.has(s.key)) return Promise.resolve();
        const prev = this.evaluations.get(s.key) || Promise.resolve();
        const p: Promise<void> = prev.then(() => this.evaluateNow(s)).catch((e) => {
            s.note(`대화를 끝낼 수 있는지 판정하다 실패 — 분리 상태로 둔다: ${e?.stack || e}`);
        }).finally(() => { if (this.evaluations.get(s.key) === p) this.evaluations.delete(s.key); });
        this.evaluations.set(s.key, p);
        return p;
    }

    private async evaluateNow(s: ChatSession): Promise<void> {
        if (!this.deps.multi || this.shuttingDown || !this.detached.has(s.key) || this.closing.has(s.key) || s.isDisposed()) return;
        const why = await this.endBlocker(s);
        if (why) {
            if (this.lastBlocker.get(s.key) !== why) s.note(`탭을 닫았지만 대화를 끝내지 않는다 — ${why}`);
            this.lastBlocker.set(s.key, why);
            return;
        }
        this.lastBlocker.delete(s.key);
        await this.end(s);
    }

    /** 끝낼 수 없는 이유(없으면 ''). */
    private async endBlocker(s: ChatSession): Promise<string> {
        if (this.panels?.hasPanel(s)) return '탭이 열려 있다';
        if (s.isRunning()) return '실행 중이다(끝나면 다시 본다)';
        if (s.transcriptSync.isRestoring() || s.isRefreshing()) return '복원·전환 중이다';
        if (s.chatController.isSwitching() && !s.wontReconnect()) return '복원·전환 중이다(새 대화의 session_init을 기다린다)';
        if (this.aliveCount() < 2) return '마지막 남은 대화다(설정 패널·업데이트 알림이 연결 하나를 쓴다)';
        if (s.transcriptSync.turnsSent() === 0) return '';
        return this.reopenBlocked(s);
    }

    /** 기록에서 다시 열 수 없는 이유(없으면 '') — 서버 능력은 그 세션이 모르면 제어 세션의 것을 본다. */
    private async reopenBlocked(s: ChatSession): Promise<string> {
        if (!this.deps.env.transcriptSettings().enabled) return '세션 기록 보존이 꺼져 있어 다시 열 수 없다';
        const c = this.librarian();
        const judge = s.transcriptSync.hasServerCaps() ? s : c && c.transcriptSync.hasServerCaps() ? c : undefined;
        if (!judge) return '서버 능력을 아직 모른다(제어 세션의 session_init 뒤에 다시 본다)';
        await s.transcriptSync.whenIdle();
        const id = s.transcriptSync.activeConversationId();
        if (!id) return '이 PC에 저장된 대화가 없어 다시 열 수 없다';
        const why = await judge.transcriptSync.reopenBlockedReason(id);
        return why ? `다시 열 수 없다 — ${why}` : '';
    }

    /** 끝내는 중이 아닌 살아 있는 세션 수. */
    private aliveCount(): number {
        return this.sessions.filter((x) => !this.closing.has(x.key) && !x.isDisposed()).length;
    }

    /**
     * 끝내는 절차(§05). `force`는 열린 대화 고르기의 "끝내기"(사용자가 확인했다) — 다시 열 수 있는지 · 탭이 다시 열렸는지 보지 않는다.
     * ⚠ 탭 · 실행 · 복원 · 새로고침 재확인과 대화 보관(`onRefresh('keep')`, 되돌릴 수 없다) 사이에 `await`를 두지 않는다 — 그 틈에 VSCode가 넘겨준 탭을
     *   패널째 닫았다(보낸 턴이 없는 세션은 재확인도 없었다, 2026-11-28). 보관한 뒤의 복원 탭은 `reopenEnding`이 맡는다.
     * @returns 끝냈으면 true(분리로 되돌렸으면 false)
     */
    end(s: ChatSession, opts: { force?: boolean } = {}): Promise<boolean> {
        const pending = this.closing.get(s.key);
        if (pending) return pending;
        if (s.isDisposed()) return Promise.resolve(true);
        if (this.aliveCount() < 2) return Promise.resolve(false);
        const id = s.transcriptSync.activeConversationId();
        if (id) this.closingIds.set(s.key, id);
        const p = this.runEnd(s, !!opts.force).then((ended) => {
            this.closing.delete(s.key);
            this.closingIds.delete(s.key);
            this.ending.delete(s.key);
            if (!ended) this.evaluateOthers(s);
            return ended;
        }, (e) => {
            this.closing.delete(s.key);
            this.closingIds.delete(s.key);
            this.ending.delete(s.key);
            throw e;
        });
        this.closing.set(s.key, p);
        return p;
    }

    /** 끝내기를 되돌렸다 — 그 세션이 끝나는 중이라 "마지막 남은 대화"로 막혔던 다른 분리 세션을 다시 본다. */
    private evaluateOthers(s: ChatSession): void {
        for (const x of this.sessions) if (x !== s && this.detached.has(x.key)) void this.evaluate(x);
    }

    private async runEnd(s: ChatSession, force: boolean): Promise<boolean> {
        const log = (m: string) => s.note(m);
        this.historyChanged();
        if (!s.isDormant()) await s.transcriptSync.waitForCommit(3000);
        if (!force && s.transcriptSync.turnsSent() > 0) {
            const why = await this.reopenBlocked(s);
            if (why || this.panels?.hasPanel(s) || s.isRunning()) {
                log(`대화를 끝내지 않고 분리 상태로 둔다 — ${why || '그 사이 탭이 열렸거나 턴이 시작됐다'}`);
                this.historyChanged();
                return false;
            }
        }
        await s.screenPersister.flush();
        if (!force && (this.panels?.hasPanel(s) || s.isRunning() || s.transcriptSync.isRestoring() || s.isRefreshing())) {
            log('대화를 끝내지 않고 둔다 — 그 사이 탭이 다시 열렸거나 턴 · 복원 · 새로고침이 시작됐다');
            this.historyChanged();
            return false;
        }
        const archived = s.transcriptSync.turnsSent() > 0 && !!s.transcriptSync.activeConversationId();
        this.ending.add(s.key);
        s.transcriptSync.onRefresh('keep');
        await s.screenPersister.dispose();
        await s.transcriptSync.whenIdle();
        try {
            s.dispose();
            this.panels?.close(s);
        } catch (e: any) {
            log(`대화를 끝내는 마지막 정리에서 오류 — 목록에서는 뺀다: ${e?.stack || e}`);
        }
        this.sessions = this.sessions.filter((x) => x !== s);
        this.detached.delete(s.key);
        this.focusOrder = this.focusOrder.filter((k) => k !== s.key);
        this.lastInit.delete(s.key);
        this.deps.openTabs.remove(s.key);
        this.updatePrefixes();
        log(`대화를 끝냈다${archived ? ' — 기록에 보관' : ''}`);
        if (archived) vscode.window.setStatusBarMessage('DeepAssist: 대화를 기록에 보관했습니다 — 기록에서 다시 열 수 있습니다', 5000);
        this.syncControl();
        this.historyChanged();
        return true;
    }

    /**
     * 제어 세션이 바뀌었다 — 새 제어 세션을 **연결하고**(휴면이었을 수 있다, M15) 설정 패널을 그 세션의 연결·스킬 상태로 다시 맞춘다.
     * 제어 세션은 언제나 연결돼 있어야 한다: 설정 패널의 연결 테스트 · 기록의 "이어갈 수 있음" 판정(서버 능력)이 이 세션을 본다.
     */
    private resyncControl(): void {
        const c = this.control();
        this.controlKey = c?.key;
        if (!c) return;
        this.connectSession(c);
        this.deps.settings.setSkillsConnection(c.isConnected());
        try { this.deps.settings.setUserSkills(c.skillsState.view()); } catch { }
        const init = this.lastInit.get(c.key);
        if (init) {
            try { this.deps.settings.setSkillsFromServer(init || {}); } catch { }
            this.applyProviders(init, false);
        }
    }

    /** 제어 세션이 바뀌었으면(지정한 세션이 끝났다) 새 제어 세션을 지정하고 다시 맞춘다. */
    private syncControl(): void {
        if (this.control()?.key !== this.controlKey) this.resyncControl();
    }

    /** 기록 패널에 "목록이 바뀌었다"를 알린다 — 패널이 열려 있으면 webview가 다시 요청한다. 대화가 아니다(버퍼 밖). */
    historyChanged(): void {
        for (const s of this.sessions) {
            if (s.chatController.hasReadyWebview()) s.chatController.sendOutOfBand({ type: 'history_changed' as any, payload: {} });
        }
    }

    /**
     * 기록 목록 · 삭제 · "다시 열 수 있는가" 판정을 맡길 세션 — 제어 세션이 기본이다(§08). 다만 그 세션이 복원 결과를 기다리는 중이면
     * 저장 큐가 그 뒤에 서므로(최대 60초), 서버 능력을 알고 복원 중이 아닌 다른 세션에게 맡긴다. 그런 세션이 없으면 제어 세션.
     */
    private librarian(): ChatSession | undefined {
        const c = this.control();
        const free = (x: ChatSession) => x.transcriptSync.hasServerCaps() && !x.transcriptSync.isRestoring();
        if (c && free(c)) return c;
        return this.sessions.find(free) || c;
    }

    /** 대화를 쥐고 있는 세션(없으면 undefined). */
    private holderOf(id: string): ChatSession | undefined {
        return this.sessions.find((s) => s.transcriptSync.activeConversationId() === id);
    }

    /** 기록 목록을 조립한다 — `from` 탭이 보는 관점(지금 탭의 대화는 "이 탭"). */
    async historyItems(from?: ChatSession): Promise<HistoryItem[]> {
        const c = this.librarian();
        if (!c) return [];
        const list = await c.transcriptSync.listConversations();
        const closing = this.closingConversations();
        const now = Date.now();
        return list.map((it): HistoryItem => {
            const holder = this.holderOf(it.id);
            const status: HistoryItem['status'] = closing.has(it.id) ? 'closing'
                : holder && holder === from ? 'here'
                : holder ? 'open'
                : it.heldByOther ? 'other_window'
                : it.resumable ? 'stored' : 'blocked';
            const why = status === 'here' ? '이 탭의 대화입니다'
                : status === 'open' ? '이 창의 다른 탭에서 열려 있습니다'
                : status === 'closing' ? '기록에 보관하는 중입니다'
                : status === 'other_window' ? '다른 창에서 쓰고 있습니다'
                : status === 'blocked' ? it.why : '';
            return {
                id: it.id, title: holder && holder.conversationTitle() ? holder.conversationTitle() : it.title,
                turns: it.turns, age: Math.max(0, now - it.updatedAt), status, why,
                running: !!holder && holder.isRunning(),
                deletable: status === 'stored' || status === 'blocked',
                kept: !!it.kept,
            };
        });
    }

    private historyResult(to: ChatSession | undefined, op: string, id: string, error = ''): void {
        to?.chatController.sendOutOfBand({ type: 'history_result' as any, payload: { op, id, ok: !error, error } });
    }

    // ── 내부 ──

    /** 탭 정보를 그 세션의 webview에 — 탭 키(재시작 짝짓기) · 상한 · 기능 켬. */
    private pushTabInfo(s: ChatSession): void {
        s.chatController.setTabInfo({
            key: s.key, cap: this.deps.cap, multi: this.deps.multi, keep_on_refresh: this.deps.env.refreshPolicy() === 'keep',
        });
    }

    /** 새로고침 정책 설정이 바뀌었다 — 헤더 버튼의 설명을 다시 맞춘다. */
    refreshTabInfo(): void {
        for (const s of this.sessions) this.pushTabInfo(s);
    }

    /** 세션이 둘 이상이면 상태 문구·토스트 앞에 대화 제목을 붙인다(§08 표시 규칙). */
    private updatePrefixes(): void {
        const on = this.deps.multi && this.sessions.length > 1;
        for (const s of this.sessions) s.statusPrefixEnabled = on;
    }
}
