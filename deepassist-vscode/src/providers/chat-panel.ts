/**
 * DeepAssist 채팅 패널 — 에디터 영역의 WebviewPanel 싱글턴. **채팅 표면은 이것 하나다.**
 *
 * 사이드바에는 Settings만 있다. 채팅을 여는 경로는 전부 `reveal()`로 모인다(상태바 클릭 ·
 * 단축키 · 컨텍스트 첨부 · Settings 뷰 타이틀 버튼 · 첫 활성화) — 호출부마다 따로 열면
 * 하나가 빠졌을 때 "첨부는 됐는데 화면은 안 뜬다"가 된다.
 *
 * - reveal(): 패널이 있으면 **그 자리에서** 앞으로 가져오고, 없으면 만든다.
 * - retainContextWhenHidden:true — 다른 탭 뒤로 가도 webview JS 상태(대화·진행 패널) 유지.
 * - WebviewPanelSerializer 구현 — 윈도우 reload 후 패널 자동 복원.
 * - 채팅 그룹 잠금(`util/chat-group-lock.ts`) — 탐색기·LSP 등 우리 코드가 열지 않는 파일이
 *   채팅 탭을 덮지 않게, 채팅이 활성화되면 그 에디터 그룹을 잠그고 닫히면 푼다.
 *
 * ⚠ 탭을 X로 닫으면 webview는 dispose된다. 대화는 `ChatController`의 버퍼가 들고 있다가
 *   다시 열린 webview에 돌려준다 — 이 클래스는 대화를 모른다.
 *
 * 설계: `docs/design/chat-surface-placement.html` §04.
 */

import * as vscode from 'vscode';
import { ChatController } from './chat-controller';
import { loadWebviewHtml } from '../util/webview-html';
import { chatTabs } from '../util/editor-target';
import { ChatGroupLock } from '../util/chat-group-lock';
import { CONVERSATION_LIST_ENABLED } from '../features';

export class ChatPanelProvider implements vscode.WebviewPanelSerializer {
    public static readonly viewType = 'gtas.chatPanel';

    private panel?: vscode.WebviewPanel;
    private attachSub?: vscode.Disposable;
    /** 패널이 바뀌어도 하나다 — 옛 패널의 그룹을 풀고 새 패널의 그룹을 잠그는 순서를 한 줄로 세운다. */
    private readonly groupLock: ChatGroupLock;

    constructor(
        private context: vscode.ExtensionContext,
        private controller: ChatController,
        log?: (message: string) => void,
    ) {
        this.groupLock = new ChatGroupLock(log);
    }

    /**
     * 채팅을 연다.
     *
     * ⚠ 패널이 이미 있으면 **위치를 바꾸지 않는다**(`reveal()`에 컬럼을 넘기지 않는다).
     *   예전엔 부를 때마다 옆 컬럼으로 옮겼다. 이제 상태바 클릭·단축키·첨부가 모두 이
     *   경로라, 옮기면 채팅을 쓸 때마다 화면 배치가 요동친다.
     *
     * @param opts.preserveFocus 포커스를 가져가지 않는다 — 사용자가 시키지 않았는데 여는
     *   경우(첫 활성화 · 응답 요청 도착)에 쓴다.
     */
    reveal(opts: { preserveFocus?: boolean } = {}): Promise<void> {
        const preserveFocus = !!opts.preserveFocus;
        if (this.panel) {
            this.panel.reveal(undefined, preserveFocus);
            return Promise.resolve();
        }
        return this._open(preserveFocus);
    }

    /**
     * 패널을 만든다.
     *
     * ⚠ **복원된 탭이 남아 있으면 그것부터 닫는다.** VSCode는 창을 다시 열 때 webview 탭을
     *   복원하지만 provider에는 **처음 보일 때** 넘긴다(`deserializeWebviewPanel`). 채팅 탭이
     *   다른 탭 뒤에 있으면 탭은 있는데 `this.panel`은 비어 있어, 그냥 만들면 채팅 탭이
     *   둘이 된다(실제 VSCode에서 재현). 그 탭을 앞으로 가져올 공개 API가 없으므로 닫고
     *   **같은 자리에** 새로 만든다 — 대화는 컨트롤러의 버퍼에 있어 잃는 것이 없다.
     */
    private async _open(preserveFocus: boolean): Promise<void> {
        let viewColumn: vscode.ViewColumn = vscode.ViewColumn.Beside;
        const stale = chatTabs();
        if (stale.length > 0) {
            viewColumn = stale[0].column;
            await vscode.window.tabGroups.close(stale.map((s) => s.tab), true);
            // ⚠ 기다리는 사이에 패널이 생겼을 수 있다 — 상태바 클릭과 컨텍스트 첨부처럼
            //   **연달아** 불리면 앞의 호출이 먼저 만든다(복원이 끝나 넘겨받은 경우도 같다).
            //   여기서 다시 보지 않으면 채팅 탭이 둘이 된다.
            if (this.panel) {
                this.panel.reveal(undefined, preserveFocus);
                return;
            }
        }
        const panel = vscode.window.createWebviewPanel(
            ChatPanelProvider.viewType,
            'DeepAssist Chat',
            { viewColumn, preserveFocus },
            this._panelOptions(),
        );
        this._adopt(panel);
    }

    /** WebviewPanelSerializer — 윈도우 reload 시 호출. 기존 panel 인스턴스를 인계받음. */
    async deserializeWebviewPanel(panel: vscode.WebviewPanel, _state: unknown): Promise<void> {
        // reload 후에는 webview.options가 휘발될 수 있으므로 다시 설정
        panel.webview.options = this._webviewOptions();
        this._adopt(panel);
    }

    private _adopt(panel: vscode.WebviewPanel): void {
        // 이전 panel이 살아 있으면 분리 (싱글턴 보장)
        if (this.panel && this.panel !== panel) {
            this.attachSub?.dispose();
            this.panel.dispose();
        }
        this.panel = panel;
        panel.iconPath = vscode.Uri.joinPath(
            this.context.extensionUri, 'media', 'deepassist-icon.svg',
        );
        panel.webview.html = this._getHtml(panel.webview);
        this.attachSub = this.controller.attach(panel.webview);
        this.groupLock.attach(panel);
        panel.onDidDispose(() => {
            this.attachSub?.dispose();
            this.attachSub = undefined;
            this.panel = undefined;
        });
    }

    private _webviewOptions(): vscode.WebviewOptions {
        return {
            enableScripts: true,
            localResourceRoots: [
                vscode.Uri.joinPath(this.context.extensionUri, 'webview'),
            ],
        };
    }

    private _panelOptions(): vscode.WebviewPanelOptions & vscode.WebviewOptions {
        return {
            ...this._webviewOptions(),
            retainContextWhenHidden: true,
        };
    }

    private _getHtml(webview: vscode.Webview): string {
        return conversationsButton(this._loadHtml(webview), CONVERSATION_LIST_ENABLED);
    }

    private _loadHtml(webview: vscode.Webview): string {
        const extUri = this.context.extensionUri;
        return loadWebviewHtml({
            htmlPath: vscode.Uri.joinPath(extUri, 'webview', 'chat', 'index.html'),
            webview,
            extensionUri: extUri,
            resources: {
                THEME_CSS:        ['webview', 'shared', 'theme.css'],
                STYLES_CSS:       ['webview', 'chat', 'styles.css'],
                LIB_MARKED:       ['webview', 'lib', 'marked.min.js'],
                LIB_PURIFY:       ['webview', 'lib', 'purify.min.js'],
                SHARED_MARKDOWN:  ['webview', 'shared', 'markdown.js'],
                PROGRESS_JS:      ['webview', 'chat', 'progress.js'],
                DIFF_RENDERER_JS: ['webview', 'chat', 'diff-renderer.js'],
                MAIN_JS:          ['webview', 'chat', 'main.js'],
            },
        });
    }
}

/** 대화 목록 버튼은 index.html에서 기본 숨김이다 — 기능이 켜져 있을 때만 드러낸다(features.CONVERSATION_LIST_ENABLED). */
export function conversationsButton(html: string, enabled: boolean): string {
    return enabled ? html.replace(/(id="conversations-btn")\s+hidden/, '$1') : html;
}
