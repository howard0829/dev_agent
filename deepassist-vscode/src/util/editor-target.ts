/**
 * 파일을 열 에디터 컬럼 산정 — 채팅 webview가 있는 그룹을 피한다.
 *
 * **문제.** 위임 도구가 파일을 고친 뒤 `showTextDocument`를 컬럼 지정 없이 부르면 VSCode는
 * **활성 에디터 그룹**에 연다. 채팅이 에디터 영역에 있으면 같은 그룹의 탭이 되어 채팅을 덮는다.
 *
 * **판정을 provider가 아니라 `tabGroups`로 하는 이유.** 이 모듈이 자기완결이 되어 호출부에
 * provider를 꿰지 않아도 된다. 그리고 윈도우 리로드로 **복원되는 탭**은 provider가 넘겨받기
 * (`deserializeWebviewPanel`) 전에도 탭 목록에 있다 — provider에게 물으면 "없다"고 답하는
 * 구간이 생긴다(`hasChatTab` 참조).
 *
 * ⚠ **채팅 탭이 없으면 `undefined`를 돌려준다** — 호출부는 옵션을 얹지 않아, 채팅을 닫아 둔
 * 사용자의 동작이 이 모듈 도입 전과 완전히 같다. 회귀 표면을 여기서 닫는다.
 */

import * as vscode from 'vscode';

/** 채팅 webview의 식별자. 탭의 viewType에 이 문자열이 포함되면 채팅으로 본다.
 *  (`ChatPanelProvider.viewType`과 같은 값이다 — 여기서 import하지 않는 이유는 위 주석.) */
const CHAT_VIEW_TYPES = ['gtas.chatPanel'];

/** 컬럼 인자를 받지 못하는 명령(git.openChange 등)을 위해 활성 그룹을 옮길 때 쓴다. */
const FOCUS_COMMANDS = [
    'workbench.action.focusFirstEditorGroup',
    'workbench.action.focusSecondEditorGroup',
    'workbench.action.focusThirdEditorGroup',
    'workbench.action.focusFourthEditorGroup',
];

/**
 * 탭 목록에 있는 채팅 탭들 — **아직 복원 중인 것도** 포함한다.
 *
 * TabInputWebview.viewType은 `mainThreadWebview-gtas.chatPanel`처럼 접두사가 붙어 온다
 * (실제 VSCode 1.122에서 확인). 그래서 완전일치가 아니라 부분일치로 본다. as로 모양만
 * 알려주고 실제 값은 typeof로 다시 확인한다(단언만 믿지 않는다).
 */
export function chatTabs(): { tab: vscode.Tab; column: vscode.ViewColumn }[] {
    const found: { tab: vscode.Tab; column: vscode.ViewColumn }[] = [];
    for (const group of vscode.window.tabGroups.all) {
        for (const tab of group.tabs) {
            if (isChatTab(tab)) found.push({ tab, column: group.viewColumn });
        }
    }
    return found;
}

/** 이 탭이 채팅 탭인가. 판정 규칙은 `chatTabs()`와 같다(viewType 부분일치). */
export function isChatTab(tab: vscode.Tab | undefined): boolean {
    const input = tab?.input as { viewType?: string } | undefined;
    const viewType = input?.viewType;
    return typeof viewType === 'string'
        && CHAT_VIEW_TYPES.some((id) => viewType.includes(id));
}

/** 채팅 webview가 떠 있는 컬럼들. 채팅 탭이 없으면 빈 배열. */
function chatColumns(): vscode.ViewColumn[] {
    return Array.from(new Set(chatTabs().map((t) => t.column)));
}

/**
 * 채팅 탭이 **탭 목록에** 있는가 — 아직 복원 중이어도 true다.
 *
 * 첫 활성화 자동 열기가 쓴다. provider에게 물으면 복원이 끝나기 전에는 "없다"고 답한다 —
 * VSCode는 복원된 webview 탭을 **처음 보일 때** provider에 넘기므로, 다른 탭 뒤에 있는
 * 채팅 탭은 창이 뜬 뒤에도 계속 그 상태다.
 */
export function hasChatTab(): boolean {
    return chatColumns().length > 0;
}

/**
 * 파일을 열 컬럼.
 * `undefined` = 채팅 탭이 없다 → 호출부는 옵션을 얹지 않는다(= 종전 동작).
 */
export function fileColumn(): vscode.ViewColumn | undefined {
    const chat = chatColumns();
    if (chat.length === 0) return undefined;

    // 활성 그룹이 채팅 그룹이 아니면 **그대로 쓴다** — 가릴 일이 없으므로 배치를 바꾸지 않는다.
    // (이게 없으면 3분할에서 사용자가 보던 그룹이 아니라 늘 첫 그룹으로 파일이 튄다.)
    const active = vscode.window.tabGroups.activeTabGroup;
    if (active && !chat.includes(active.viewColumn)) return active.viewColumn;

    // 채팅이 없는 기존 그룹을 우선 재사용한다 — 새 그룹을 남발하지 않는다.
    const free = vscode.window.tabGroups.all
        .map((group) => group.viewColumn)
        .find((col) => !chat.includes(col));
    if (free !== undefined) return free;

    // 채팅이 유일한 그룹 → 옆에 새 그룹을 만든다.
    return chat.includes(vscode.ViewColumn.One)
        ? vscode.ViewColumn.Two
        : vscode.ViewColumn.One;
}

/**
 * `showTextDocument` 래퍼. 채팅 탭이 없으면 `opts`를 **그대로** 넘겨 동작이 바뀌지 않는다.
 * 반환값(`TextEditor`)이 필요한 호출부가 있어(임시 diff 문서 채우기) 그대로 돌려준다.
 */
export async function showFile(
    target: vscode.Uri | vscode.TextDocument,
    opts: vscode.TextDocumentShowOptions,
): Promise<vscode.TextEditor> {
    const viewColumn = fileColumn();
    const o = viewColumn === undefined ? opts : { ...opts, viewColumn };
    if (target instanceof vscode.Uri) {
        return vscode.window.showTextDocument(target, o);
    }
    return vscode.window.showTextDocument(target, o);
}

/**
 * 위임 도구(Write/Edit)가 고친 파일의 **자동 열기** 전용 진입점.
 *
 * ⚠ `preserveFocus`를 **채팅 탭이 열려 있을 때만** 건다. 자동 열기가 포커스를 뺏지 않아야 하는
 * 이유는 “파일이 채팅 옆 다른 그룹에 열리는데 커서까지 끌려간다”이므로, 채팅을 닫아 둔
 * 경우에는 해당하지 않는다. 무조건 걸면 **요청 범위 밖의 동작까지 바뀐다**(초판 구현이 실제로
 * 그랬다) — 채팅 탭이 없을 때는 옵션 객체까지 수정 전과 동일하게 유지한다.
 */
export async function openEditedFile(uri: vscode.Uri): Promise<vscode.TextEditor> {
    const viewColumn = fileColumn();
    if (viewColumn === undefined) {
        return vscode.window.showTextDocument(uri, { preview: true });
    }
    return vscode.window.showTextDocument(uri, { preview: true, preserveFocus: true, viewColumn });
}

/** `vscode.diff`는 4번째 인자로 `TextDocumentShowOptions`를 받는다 — 같은 규칙을 태운다. */
export async function showDiff(
    left: vscode.Uri,
    right: vscode.Uri,
    title: string,
    opts: vscode.TextDocumentShowOptions = {},
): Promise<void> {
    const viewColumn = fileColumn();
    // 채팅 탭이 없으면 종전처럼 **옵션 인자 없이** 부른다(빈 객체를 새로 넘기지 않는다).
    const o = viewColumn === undefined
        ? (Object.keys(opts).length > 0 ? opts : undefined)
        : { ...opts, viewColumn };
    await vscode.commands.executeCommand('vscode.diff', left, right, title, o);
}

/**
 * 컬럼 인자를 받지 않는 명령(`git.openChange`)을 위한 사전 조치 — 그런 명령은 **활성 그룹**에
 * 열므로, 부르기 전에 활성 그룹을 목표 컬럼으로 옮긴다.
 *
 * 아직 없는 그룹으로 focus하면 VSCode가 그룹을 **새로 만든다**(실측 2026-10-10, VSCode 1.137 —
 * 그룹 하나에서 `focusSecondEditorGroup` → 그룹 둘). 그래서 채팅이 유일한 그룹이어도 이 경로는
 * 채팅을 덮지 않는다. 우리 코드가 열지 않는 파일은 그룹 잠금이 맡는다(`chat-group-lock.ts`).
 *
 * @returns 포커스를 옮겼으면 true. 채팅 탭이 없거나 대상 명령이 없으면 false(무동작).
 */
export async function focusFileColumn(): Promise<boolean> {
    const col = fileColumn();
    if (col === undefined) return false;
    return focusColumn(col);
}

/**
 * 해당 컬럼의 그룹을 활성 그룹으로 만든다. 1~4번 컬럼만 가능하다(VSCode가 명령을 그만큼만 둔다).
 * @returns 명령을 실행했으면 true.
 */
export async function focusColumn(col: vscode.ViewColumn): Promise<boolean> {
    const cmd = FOCUS_COMMANDS[col - 1];   // ViewColumn.One === 1
    if (!cmd) return false;
    await vscode.commands.executeCommand(cmd);
    return true;
}
