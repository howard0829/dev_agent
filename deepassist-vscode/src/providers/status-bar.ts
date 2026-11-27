/**
 * DeepAssist 상태바.
 * - 평상시: $(hubot) DeepAssist
 * - 실행 중: $(sync~spin) Phase Name 3/37
 * - 끊김: $(hubot) DeepAssist ⚠
 *
 * **대화 탭이 여럿이면**(docs/design/multi-session-tabs.html §08 "표시 규칙") 세션마다 슬롯(`slot(key)`)이 하나다.
 * - 슬롯이 하나: 지금과 **같은 문구·같은 클릭 동작**이다 — 그 슬롯이 계산한 문구를 그대로 그린다.
 * - 둘 이상: 유휴 `DeepAssist · 탭 N`, 실행 중 `⟳ 실행 중 K · 탭 N`, 클릭하면 열린 대화 고르기(`gtas.showOpenChats`).
 *   ⚠는 연결된 세션이 하나도 없을 때만.
 * 실행 중 여부(`isRunning`)는 **슬롯마다** 따로 센다 — 한 탭의 실행이 다른 탭의 "끊김으로 중단" 판정에 섞이면 안 된다(§10 #10).
 * 키 없이 부르는 메서드(`setConnected` 등)는 기본 슬롯(`''`)을 다룬다(단일 세션 · 테스트 호환).
 */

import * as vscode from 'vscode';

/** 슬롯 하나의 상태 — 종전 상태바의 필드 그대로다. 문구는 종전 규칙으로 슬롯이 계산해 둔다. */
class StatusSlot {
    connected = false;
    running = false;
    text = '$(hubot) DeepAssist';
    baseTip = 'DeepAssist Agent Platform';

    constructor(private readonly onChange: () => void) {}

    setConnected(connected: boolean): void {
        this.connected = connected;
        if (!connected) this.running = false;
        this.renderIdle();
        this.onChange();
    }

    setRunning(phase?: string, turn?: number, maxTurns?: number): void {
        this.running = !!phase;
        if (phase) {
            const turnStr = turn && maxTurns ? ` ${turn}/${maxTurns}` : '';
            this.text = `$(sync~spin) ${phase}${turnStr}`;
            this.baseTip = `DeepAssist — ${phase} 진행 중`;
        } else {
            this.renderIdle();
        }
        this.onChange();
    }

    setIdle(): void {
        this.running = false;
        this.renderIdle();
        this.onChange();
    }

    isRunning(): boolean {
        return this.running;
    }

    private renderIdle(): void {
        if (!this.connected) {
            this.text = '$(hubot) DeepAssist ⚠';
            this.baseTip = 'DeepAssist — 연결 끊김';
        } else {
            this.text = '$(hubot) DeepAssist';
            this.baseTip = 'DeepAssist — 연결됨';
        }
    }
}

/** 세션이 쥐는 상태바 슬롯의 면. */
export interface StatusBarSlot {
    setConnected(connected: boolean): void;
    setRunning(phase?: string, turn?: number, maxTurns?: number): void;
    setIdle(): void;
    isRunning(): boolean;
    /** 세션을 끝냈다 — 슬롯을 뺀다. */
    dispose(): void;
}

export class GtasStatusBar {
    private item: vscode.StatusBarItem;
    private slots: Map<string, StatusSlot> = new Map();
    /** 실효 서버 주소 + 그 출처. activate가 한 번 채운다(미설정이면 빈 문자열). */
    private serverInfo = '';

    constructor() {
        this.item = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left);
        this.item.text = '$(hubot) DeepAssist';
        this.item.tooltip = 'DeepAssist Agent Platform';
        this.item.command = 'gtas.sendPrompt';
        this.item.show();
    }

    /**
     * 실효 서버 주소와 출처를 툴팁에 함께 노출한다.
     *
     * 툴팁은 그릴 때마다 새로 쓰므로, 여기서 값만 보관하고 조립은 `_render()` 한 곳에서 한다 — 한쪽에만 붙이면
     * 실행 중에는 주소가 사라진다.
     */
    setServerInfo(url: string, source: string): void {
        this.serverInfo = url ? `${url} (출처: ${source})` : '서버 주소 미설정';
        this._render();
    }

    /** 세션 하나의 슬롯. 같은 키면 같은 슬롯을 돌려준다. */
    slot(key: string): StatusBarSlot {
        let s = this.slots.get(key);
        if (!s) {
            s = new StatusSlot(() => this._render());
            this.slots.set(key, s);
        }
        const slot = s;
        return {
            setConnected: (c) => slot.setConnected(c),
            setRunning: (p, t, m) => slot.setRunning(p, t, m),
            setIdle: () => slot.setIdle(),
            isRunning: () => slot.isRunning(),
            dispose: () => {
                if (this.slots.get(key) === slot) this.slots.delete(key);
                this._render();
            },
        };
    }

    setConnected(connected: boolean): void { this.slot('').setConnected(connected); }

    setRunning(phase?: string, turn?: number, maxTurns?: number): void { this.slot('').setRunning(phase, turn, maxTurns); }

    setIdle(): void { this.slot('').setIdle(); }

    /**
     * 기본 슬롯의 턴이 도는가. 풀리는 경로는 둘이다: `agent_complete`(정상 종료) · `setConnected(false)`(끊김 = 턴 소멸).
     * 둘 다 있어야 한다 — 끊기면 `agent_complete`가 오지 않고, 끊기지 않으면 정상 종료뿐이다.
     */
    isRunning(): boolean {
        return this.slots.get('')?.isRunning() ?? false;
    }

    /**
     * 어느 세션이든 턴이 도는가. 자동 업데이트가 **리로드를 제안해도 되는 시점**을 가리는 데 쓴다(리로드는 모든 WS를
     * 끊고, 끊기면 그 턴이 서버에서 취소된다 — ADR-0007). 호출부는 `agent_complete` · 재접속 `session_init`에 재질의한다.
     */
    isAnyRunning(): boolean {
        for (const s of this.slots.values()) if (s.isRunning()) return true;
        return false;
    }

    private _render(): void {
        const slots = Array.from(this.slots.values());
        let text: string;
        let tip: string;
        if (slots.length <= 1) {
            const s = slots[0];
            text = s ? s.text : '$(hubot) DeepAssist';
            tip = s ? s.baseTip : 'DeepAssist Agent Platform';
            this.item.command = 'gtas.sendPrompt';
        } else {
            const n = slots.length;
            const running = slots.filter((s) => s.isRunning()).length;
            const anyConnected = slots.some((s) => s.connected);
            text = running > 0 ? `$(sync~spin) 실행 중 ${running} · 탭 ${n}`
                : `$(hubot) DeepAssist · 탭 ${n}${anyConnected ? '' : ' ⚠'}`;
            tip = `DeepAssist — 대화 ${n}개 · 실행 중 ${running}개${anyConnected ? '' : ' · 연결 끊김'}\n누르면 열린 대화를 고릅니다`;
            this.item.command = 'gtas.showOpenChats';
        }
        this.item.text = text;
        this.item.tooltip = this.serverInfo ? `${tip}\n${this.serverInfo}` : tip;
    }

    dispose(): void {
        this.item.dispose();
    }
}
