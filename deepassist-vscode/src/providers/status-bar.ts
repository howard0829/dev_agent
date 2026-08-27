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
     * ⚠ 끊김만으로는 이 값이 풀리지 않는다(`onConnectionChange`는 `setIdle`을 부르지 않는다).
     *   그래서 호출부는 `session_init`에서도 한 번 더 재시도한다 — 재연결 = 이전 턴 소멸 확정.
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
