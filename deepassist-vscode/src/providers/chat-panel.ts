/**
 * DeepAssist 채팅 패널 — 에디터 영역의 WebviewPanel. **채팅 표면은 세션마다 하나다**(docs/design/multi-session-tabs.html M2 —
 * `chat-surface-placement.html` E1 "채팅 표면은 하나"를 대체). 한 세션을 두 탭에 띄우지 않으므로 리플레이·분할 동치 등
 * 컨트롤러와 webview의 불변식은 세션 안에서 그대로다.
 *
 * 채팅을 여는 경로는 전부 `reveal(surface)`로 모인다(상태바 클릭 · 단축키 · 컨텍스트 첨부 · Settings 뷰 타이틀 버튼 · 첫 활성화 ·
 * ＋ 새 탭 · 기록에서 열기) — 호출부마다 따로 열면 하나가 빠졌을 때 "첨부는 됐는데 화면은 안 뜬다"가 된다.
 *
 * - reveal(): 그 세션의 패널이 있으면 **그 자리에서** 앞으로 가져오고, 없으면 만든다.
 * - retainContextWhenHidden:true — 다른 탭 뒤로 가도 webview JS 상태(대화·진행 패널) 유지.
 * - WebviewPanelSerializer 구현 — 윈도우 reload 후 패널 자동 복원. webview 상태의 탭 키(`tabKey`)로 세션과 짝짓는다(§07).
 * - 채팅 그룹 잠금(`util/chat-group-lock.ts`) — 탐색기·LSP 등 우리 코드가 열지 않는 파일이 채팅 탭을 덮지 않게 한다(그룹 단위, M17).
 *
 * ⚠ 탭을 X로 닫으면 webview는 dispose된다. 대화는 세션의 `ChatController` 버퍼가 들고 있다가 다시 열린 webview에 돌려준다 —
 *   이 클래스는 대화를 모른다.
 *
 * 설계: `docs/design/chat-surface-placement.html` §04 · `multi-session-tabs.html` §07.
 */

import * as vscode from 'vscode';
import { loadWebviewHtml } from '../util/webview-html';
import { chatTabs } from '../util/editor-target';
import { ChatGroupLock } from '../util/chat-group-lock';
import { CONVERSATION_LIST_ENABLED, MULTI_TAB_ENABLED } from '../features';

/** 패널이 붙는 세션의 면. */
export interface ChatSurface {
    readonly key: string;
    readonly chatController: { attach(webview: vscode.Webview): vscode.Disposable };
    /** 탭 제목(다중 탭일 때). */
    displayTitle(max?: number): string;
    isRunning(): boolean;
}

/** 세션 관리자의 면 — 복원된 탭을 어느 세션에 붙일지 정하고, 포커스·닫힘을 받는다. */
export interface PanelHost {
    /** 복원된 탭의 상태(`tabKey`)로 붙일 세션을 정한다. undefined면 그 탭을 닫는다. */
    surfaceForRestored(key: string | undefined, hasPanel: (s: ChatSurface) => boolean): ChatSurface | undefined;
    /** 패널이 없는 세션들 — 넘겨받지 못한 채팅 탭을 그 자리에 다시 만들지 정한다(§07). */
    surfacesWithoutPanel(): ChatSurface[];
    onFocused?(s: ChatSurface): void;
    onClosed?(s: ChatSurface): void;
    /** 패널이 생겼다(새로 만듦 · 복원 탭을 넘겨받음). `focused` — 사용자가 보게 된 탭인가(포커스 없이 연 탭은 활성 세션이 되지 않는다). */
    onOpened?(s: ChatSurface, focused: boolean): void;
    /**
     * 복원된 탭의 세션이 끝내는 절차의 되돌릴 수 없는 단계에 있다(닫은 탭 다시 열기가 그 틈에 왔다) — 그 탭은 닫고, 관리자가 끝난 뒤 그 대화를
     * 다시 연다. 그런 세션이 아니면 undefined.
     */
    reopenEnding?(key: string | undefined): Promise<void> | undefined;
}

/** 다중 탭이 꺼져 있을 때의 탭 제목(종전 상수) — E18의 "제목이 같은 탭"은 이 값을 본다. */
const SINGLE_TITLE = 'DeepAssist Chat';

interface PanelEntry {
    panel: vscode.WebviewPanel;
    surface: ChatSurface;
    attachSub?: vscode.Disposable;
    /** 지금 넣어 둔 아이콘 파일 — 바뀔 때만 `iconPath`를 다시 넣는다(넣을 때마다 탭 갱신 RPC가 나간다). */
    icon?: string;
}

export class ChatPanelProvider implements vscode.WebviewPanelSerializer {
    public static readonly viewType = 'gtas.chatPanel';

    private panels: Map<string, PanelEntry> = new Map();
    /** 만들고 있는 패널 — 연달아 불려도 한 세션에 패널은 하나만 만든다. */
    private opening: Map<string, Promise<void>> = new Map();
    /** 그룹 단위다(M17) — 패널이 여럿이어도 하나다. */
    private readonly groupLock: ChatGroupLock;

    constructor(
        private context: vscode.ExtensionContext,
        private host: PanelHost,
        private log?: (message: string) => void,
        private readonly multi: boolean = MULTI_TAB_ENABLED,
    ) {
        this.groupLock = new ChatGroupLock(log);
    }

    /** 이 세션의 패널(없으면 undefined). */
    panelOf(surface: ChatSurface): vscode.WebviewPanel | undefined {
        return this.panels.get(surface.key)?.panel;
    }

    hasPanel(surface: ChatSurface): boolean {
        return this.panels.has(surface.key);
    }

    /** 이 세션의 패널을 만들고 있는가(넘겨받지 못한 탭을 닫는 중 등). */
    isOpening(surface: ChatSurface): boolean {
        return this.opening.has(surface.key);
    }

    /** 패널 수. */
    count(): number {
        return this.panels.size;
    }

    /**
     * 채팅을 연다.
     *
     * ⚠ 패널이 이미 있으면 **위치를 바꾸지 않는다**(`reveal()`에 컬럼을 넘기지 않는다). 예전엔 부를 때마다 옆 컬럼으로 옮겼다.
     *   상태바 클릭·단축키·첨부가 모두 이 경로라, 옮기면 채팅을 쓸 때마다 화면 배치가 요동친다.
     *
     * @param opts.preserveFocus 포커스를 가져가지 않는다 — 사용자가 시키지 않았는데 여는 경우(첫 활성화 · 응답 요청 도착)에 쓴다.
     */
    reveal(surface: ChatSurface, opts: { preserveFocus?: boolean } = {}): Promise<void> {
        const preserveFocus = !!opts.preserveFocus;
        const entry = this.panels.get(surface.key);
        if (entry) {
            entry.panel.reveal(undefined, preserveFocus);
            return Promise.resolve();
        }
        const pending = this.opening.get(surface.key);
        if (pending) return pending;
        const p = this._open(surface, preserveFocus).finally(() => {
            if (this.opening.get(surface.key) === p) this.opening.delete(surface.key);
        });
        this.opening.set(surface.key, p);
        return p;
    }

    /**
     * 패널을 만든다.
     *
     * ⚠ **넘겨받지 못한 복원 탭이 남아 있으면 그것부터 닫는다.** VSCode는 창을 다시 열 때 webview 탭을 복원하지만 provider에는
     *   **처음 보일 때** 넘긴다(`deserializeWebviewPanel`). 채팅 탭이 다른 탭 뒤에 있으면 탭은 있는데 패널은 비어 있어, 그냥 만들면
     *   채팅 탭이 둘이 된다(실제 VSCode에서 재현). 그 탭을 앞으로 가져올 공개 API가 없으므로 닫고 **같은 자리에** 새로 만든다 —
     *   대화는 컨트롤러의 버퍼에 있어 잃는 것이 없다.
     * 탭이 여럿이면(§07) 어느 탭이 어느 세션의 것인지 탭 API로 알 수 없으므로 규칙을 나눈다:
     *   ① 넘겨받지 못한 채팅 탭이 하나이고 패널 없는 세션도 하나면 지금처럼 닫고 그 자리에 만든다(탭을 하나만 쓰면 언제나 이 경우다).
     *   ② 그 밖에는 제목이 그 세션과 같은 탭이 정확히 하나일 때만 닫고 그 자리에 만든다.
     *   ③ 아니면 그냥 만든다 — 겹친 탭은 나중에 복원될 때 `deserializeWebviewPanel`이 닫는다.
     * 새 탭은 지금 채팅 탭이 있는 그룹에 연다(M18) — 그룹 잠금과 `fileColumn()`의 채팅 컬럼 회피가 지금 규칙대로 돈다.
     */
    private async _open(surface: ChatSurface, preserveFocus: boolean): Promise<void> {
        const all = chatTabs();
        let viewColumn: vscode.ViewColumn = all.length > 0 ? all[0].column : vscode.ViewColumn.Beside;
        const stale = this._staleTabsFor(surface, all);
        if (stale.length > 0) {
            viewColumn = stale[0].column;
            await vscode.window.tabGroups.close(stale.map((s) => s.tab), true);
            const entry = this.panels.get(surface.key);
            if (entry) {
                entry.panel.reveal(undefined, preserveFocus);
                return;
            }
        }
        const panel = vscode.window.createWebviewPanel(
            ChatPanelProvider.viewType,
            this._title(surface),
            { viewColumn, preserveFocus },
            this._panelOptions(),
        );
        this._adopt(panel, surface, !preserveFocus);
    }

    /** 이 세션의 자리를 차지한 넘겨받지 못한 채팅 탭(닫을 것). */
    private _staleTabsFor(surface: ChatSurface, all: { tab: vscode.Tab; column: vscode.ViewColumn }[]):
            { tab: vscode.Tab; column: vscode.ViewColumn }[] {
        if (all.length === 0) return [];
        if (!this.multi) return all;
        const unadopted = all.length - this.panels.size;
        if (unadopted <= 0) return [];
        const orphans = this.host.surfacesWithoutPanel();
        if (this.panels.size === 0 && all.length === 1 && orphans.length <= 1) return all;
        const title = this._title(surface);
        const sameTitle = all.filter((t) => t.tab.label === title);
        const oursWithTitle = Array.from(this.panels.values()).filter((e) => e.panel.title === title).length;
        if (sameTitle.length === 1 && oursWithTitle === 0) return sameTitle;
        return [];
    }

    /** WebviewPanelSerializer — 윈도우 reload 시 호출. 탭 키로 세션을 찾아 넘겨받고, 붙일 세션이 없으면 그 탭을 닫는다. */
    async deserializeWebviewPanel(panel: vscode.WebviewPanel, state: unknown): Promise<void> {
        const key = state && typeof state === 'object' && typeof (state as any).tabKey === 'string'
            ? (state as any).tabKey as string : undefined;
        const reopening = this.host.reopenEnding?.(key);
        if (reopening) {
            this.log?.('채팅 탭 복원 — 그 대화를 끝내는 중이라 탭을 닫고, 끝난 뒤 기록에서 다시 연다');
            panel.dispose();
            await reopening;
            return;
        }
        const surface = this.host.surfaceForRestored(key, (s) => this.hasPanel(s));
        if (!surface) {
            this.log?.(`채팅 탭 복원 — 붙일 대화가 없어 탭을 닫는다(키 ${key || '없음'})`);
            panel.dispose();
            return;
        }
        if (this.multi && this.panels.has(surface.key)) {
            this.log?.('채팅 탭 복원 — 그 대화의 탭이 이미 있어 늦게 온 탭을 닫는다');
            panel.dispose();
            return;
        }
        panel.webview.options = this._webviewOptions();
        this._adopt(panel, surface, !!panel.active);
    }

    private _adopt(panel: vscode.WebviewPanel, surface: ChatSurface, focused: boolean): void {
        const old = this.panels.get(surface.key);
        if (old && old.panel !== panel) {
            old.attachSub?.dispose();
            this.panels.delete(surface.key);
            old.panel.dispose();
        }
        const entry: PanelEntry = { panel, surface };
        this.panels.set(surface.key, entry);
        panel.title = this._title(surface);
        entry.icon = this._iconFile(surface);
        panel.iconPath = this._iconUri(entry.icon);
        panel.webview.html = this._getHtml(panel.webview);
        entry.attachSub = surface.chatController.attach(panel.webview);
        this.groupLock.attach(panel);
        panel.onDidChangeViewState?.((e: any) => {
            if ((e?.webviewPanel ?? panel).active && this.panels.get(surface.key)?.panel === panel) this.host.onFocused?.(surface);
        });
        panel.onDidDispose(() => {
            entry.attachSub?.dispose();
            entry.attachSub = undefined;
            if (this.panels.get(surface.key) === entry) {
                this.panels.delete(surface.key);
                this.host.onClosed?.(surface);
            }
        });
        this.host.onOpened?.(surface, focused);
    }

    /**
     * 이 세션의 것으로 보이는 **넘겨받지 못한 복원 탭**이 남아 있는가 — 제목이 같은 채팅 탭이 우리 패널보다 많다. 탭과 세션을 잇는 API가 없어
     * 제목으로 어림한다(§07 ②와 같은 근거). 관리자가 "탭 없는 세션"을 분리로 보기 전에 묻는다: 개수 비교만으로는 방금 만든 패널의 탭이
     * 확장 쪽 탭 목록에 오르기 전의 틈에 휴면 세션(탭은 있지만 아직 보지 않았다)을 탭이 닫힌 것으로 오판할 수 있다.
     */
    mayHaveRestoredTab(surface: ChatSurface): boolean {
        const title = this._title(surface);
        const tabs = chatTabs().filter((t) => t.tab.label === title).length;
        const ours = Array.from(this.panels.values()).filter((e) => e.panel.title === title).length;
        return tabs > ours;
    }

    /** 제목·실행 아이콘을 다시 그린다(제목 변경 · 실행 상태 변화). */
    refresh(surface: ChatSurface): void {
        const e = this.panels.get(surface.key);
        if (!e) return;
        const title = this._title(surface);
        if (e.panel.title !== title) e.panel.title = title;
        const icon = this._iconFile(surface);
        if (e.icon === icon) return;
        e.icon = icon;
        e.panel.iconPath = this._iconUri(icon);
    }

    /** 그 세션의 패널을 닫는다(세션을 끝낼 때 — 보통은 이미 닫혀 있다). */
    close(surface: ChatSurface): void {
        const e = this.panels.get(surface.key);
        if (!e) return;
        this.panels.delete(surface.key);
        e.attachSub?.dispose();
        e.panel.dispose();
    }

    private _title(surface: ChatSurface): string {
        return this.multi ? surface.displayTitle(24) : SINGLE_TITLE;
    }

    private _iconFile(surface: ChatSurface): string {
        return this.multi && surface.isRunning() ? 'deepassist-icon-running.svg' : 'deepassist-icon.svg';
    }

    private _iconUri(file: string): vscode.Uri {
        return vscode.Uri.joinPath(this.context.extensionUri, 'media', file);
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
        return tabButtons(conversationsButton(this._loadHtml(webview), CONVERSATION_LIST_ENABLED), this.multi);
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
                CONTRAST_JS:      ['webview', 'shared', 'contrast.js'],
                SHARED_MARKDOWN:  ['webview', 'shared', 'markdown.js'],
                PROGRESS_JS:      ['webview', 'chat', 'progress.js'],
                DIFF_RENDERER_JS: ['webview', 'chat', 'diff-renderer.js'],
                HISTORY_JS:       ['webview', 'chat', 'history.js'],
                MAIN_JS:          ['webview', 'chat', 'main.js'],
            },
        });
    }
}

/** 대화 목록 버튼은 index.html에서 기본 숨김이다 — 기능이 켜져 있을 때만 드러낸다(features.CONVERSATION_LIST_ENABLED). */
export function conversationsButton(html: string, enabled: boolean): string {
    return enabled ? html.replace(/(id="conversations-btn")\s+hidden/, '$1') : html;
}

/** ＋ 새 탭 · 기록 버튼은 index.html에서 기본 숨김이다 — 다중 탭이 켜져 있을 때만 드러낸다(features.MULTI_TAB_ENABLED, M16). */
export function tabButtons(html: string, enabled: boolean): string {
    return enabled ? html.replace(/(id="new-tab-btn")\s+hidden/, '$1').replace(/(id="history-btn")\s+hidden/, '$1') : html;
}
