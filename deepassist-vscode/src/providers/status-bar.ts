/**
 * DeepAssist 상태바.
 * - 평상시: $(hubot) DeepAssist
 * - 실행 중: $(sync~spin) Phase Name 3/37
 * - 끊김: $(hubot) DeepAssist ⚠
 */

import * as vscode from 'vscode';

export class GtasStatusBar {
    private item: vscode.StatusBarItem;
    private connected = false;
    private running = false;
    /** 실효 서버 주소 + 그 출처. activate가 한 번 채운다(미설정이면 빈 문자열). */
    private serverInfo = '';
    /** 현재 상태 문구. 서버 정보와 합쳐 툴팁이 된다. */
    private baseTip = 'DeepAssist Agent Platform';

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
     * 툴팁은 `_render()`/`setRunning()`이 매번 새로 쓰므로, 여기서 값만 보관하고 조립은
     * `_tip()` 한 곳에서 한다 — 한쪽에만 붙이면 실행 중에는 주소가 사라진다.
     */
    setServerInfo(url: string, source: string): void {
        this.serverInfo = url ? `${url} (출처: ${source})` : '서버 주소 미설정';
        this._applyTip();   // ⚠ _render()를 부르지 말 것 — 연결 전에 텍스트가 ⚠로 바뀐다
    }

    /** 상태 문구 + 서버 정보를 합쳐 툴팁을 다시 쓴다. */
    private _applyTip(base?: string): void {
        if (base !== undefined) this.baseTip = base;
        this.item.tooltip = this.serverInfo
            ? `${this.baseTip}\n${this.serverInfo}` : this.baseTip;
    }

    setConnected(connected: boolean): void {
        this.connected = connected;
        // 끊김은 **턴의 죽음**이다 — 서버는 WS가 끊기면 그 턴의 실행 태스크를 취소하고
        // `agent_complete`는 영영 오지 않는다(ADR-0007). 그래서 `running`을 여기서 푼다.
        // ⚠ 호출부에 흩지 말 것. "끊김 ⇒ 실행 중 아님"은 이 클래스가 지켜야 할 불변식이고,
        //   풀어 주는 책임을 밖에 두면 다음 호출부에서 또 빠진다(실제로 그랬다 —
        //   미뤄 둔 리로드 제안이 재접속에서도 영영 발동하지 않았다).
        if (!connected) this.running = false;
        this._render();
    }

    setRunning(phase?: string, turn?: number, maxTurns?: number): void {
        this.running = !!phase;
        if (phase) {
            const turnStr = turn && maxTurns ? ` ${turn}/${maxTurns}` : '';
            this.item.text = `$(sync~spin) ${phase}${turnStr}`;
            this._applyTip(`DeepAssist — ${phase} 진행 중`);
        } else {
            this._render();
        }
    }

    setIdle(): void {
        this.running = false;
        this._render();
    }

    /**
     * 지금 턴이 도는가. 자동 업데이트가 **리로드를 제안해도 되는 시점**을 가리는 데 쓴다
     * (리로드는 WS를 끊고, 끊기면 그 턴이 서버에서 취소된다 — ADR-0007).
     *
     * 풀리는 경로는 둘이다: `agent_complete`(정상 종료) · `setConnected(false)`(끊김 = 턴 소멸).
     * 둘 다 있어야 한다 — 끊기면 `agent_complete`가 오지 않고, 끊기지 않으면 정상 종료뿐이다.
     * 호출부는 그 두 시점에 각각 재질의한다(`agent_complete` · 재접속 `session_init`).
     */
    isRunning(): boolean {
        return this.running;
    }

    private _render(): void {
        if (!this.connected) {
            this.item.text = '$(hubot) DeepAssist ⚠';
            this._applyTip('DeepAssist — 연결 끊김');
        } else {
            this.item.text = '$(hubot) DeepAssist';
            this._applyTip('DeepAssist — 연결됨');
        }
    }

    dispose(): void {
        this.item.dispose();
    }
}
