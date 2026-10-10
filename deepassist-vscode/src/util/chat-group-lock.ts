/**
 * 채팅 에디터 그룹 잠금 — **우리 코드가 열지 않는 파일**이 채팅 탭을 덮지 않게 한다.
 *
 * **문제.** 채팅은 에디터 탭이다. 탐색기 클릭 · Go to Definition · Ctrl+클릭 · 다른 확장이 여는
 * 파일은 컬럼을 지정하지 않으므로 VSCode가 **활성 그룹**에 연다. 사용자가 채팅에 입력하던 중이면
 * 활성 그룹이 곧 채팅 그룹이라 파일이 채팅을 덮는다. 우리 코드가 여는 파일은 `editor-target.ts`가
 * 채팅 컬럼을 피해 주지만, 이 경로는 우리 손을 거치지 않는다. 그래서 채팅 그룹을 잠근다 —
 * 잠긴 그룹에는 컬럼을 지정하지 않은 편집기가 들어오지 않고 VSCode가 다른 그룹에 연다.
 * ⚠ 컬럼을 **명시**하면 잠긴 그룹에도 열린다 — `fileColumn()`이 채팅 컬럼을 고르지 않는 규칙은
 *   여전히 필요하다.
 *
 * **실측(2026-10-10, VSCode 1.137, 격리 user-data-dir) — 이 모듈의 모든 분기가 여기에 기댄다.**
 * - 잠금 명령은 인자가 없으면 **활성 그룹**에 작용한다. 파일 URI를 넘기면 그 파일이 열린 그룹에
 *   작용하고 **포커스를 옮기지 않는다**(VSCode `resolveCommandsContext`가 URI로 편집기를 찾는다).
 * - `preserveFocus`로 연 패널은 만들어진 직후 `panel.active`가 true로 보이지만 활성 그룹은 다른
 *   그룹이다 — **`panel.active`를 믿지 않고** 활성 그룹의 활성 탭이 채팅인지를 본다. 사용자가 채팅을
 *   누르면 `active: true` 이벤트가 오고, 그 시점의 활성 그룹은 채팅 그룹이다.
 * - 채팅을 닫아도 그룹이 남으면 **잠금도 남는다**(그 그룹에 다시 파일이 열리지 않는다).
 * - 채팅만 있던 그룹은 채팅을 닫으면 그룹째 사라진다. 그런데 `onDidDispose` 시점의 확장 쪽 탭
 *   목록은 **아직 옛 상태**다(닫힌 그룹이 남아 있다). 그 목록으로 바로 판단하면 사라질 그룹을
 *   풀려다 엉뚱한 그룹을 건드린다 — 그래서 목록이 따라잡을 때까지 기다린 뒤 판단한다(`settle`).
 * - 목록은 **탭이 먼저 빠지고 그룹 제거는 나중에** 온다. 그 사이의 빈 그룹에 포커스를 보내면
 *   VSCode가 같은 번호의 그룹을 **새로 만든다**(빈 그룹이 하나 남는다 — 통합 실측에서 재현).
 *   그래서 빈 그룹은 "곧 닫힐 그룹"인지를 먼저 가린다(`willClose`).
 *
 * **정책.**
 * - 잠금: 채팅 탭이 활성 그룹의 활성 탭이 된 순간에만, 인자 없이 건다. 처음 연 패널이 포커스를
 *   가져가지 않았다면 잠그지 않는다 — 그 그룹이 활성이 아닌 동안에는 덮일 일도 없다.
 * - 한 패널 수명 동안 같은 그룹은 **한 번만** 잠근다. 사용자가 자물쇠 아이콘으로 풀었으면 존중한다.
 * - 해제: 패널을 닫을 때 · 패널이 다른 그룹으로 옮겨졌을 때 옛 그룹을. 남은 탭 중 **다른 그룹에
 *   없는 파일**의 URI로 푼다(포커스 무변경). 그런 탭이 없을 때만 포커스를 잠시 옮겨 푼다.
 *
 * ⚠ 남은 한계: 잠금 명령은 확장 호스트→본체 왕복 사이에 사용자가 다른 그룹으로 포커스를 옮기면
 *   그 그룹에 걸린다(ms 단위 창). 그룹 id가 확장 API에 없어 명시적으로 가리킬 방법이 없다.
 *
 * 설계: `docs/design/chat-surface-placement.html` §08 "그룹 잠금(D7)".
 */

import * as vscode from 'vscode';
import { focusColumn, isChatTab } from './editor-target';

const LOCK = 'workbench.action.lockEditorGroup';
const UNLOCK = 'workbench.action.unlockEditorGroup';

/**
 * 해제 판단 전에 확장 쪽 탭 목록이 실제 화면을 따라잡기를 기다리는 **안전 상한**(ms).
 * 판단은 "채팅 탭이 목록에서 빠졌는가"라는 조건으로 하고, 이 값은 그 조건이 끝내 오지 않는
 * 경우(같은 그룹에 넘겨받지 못한 복원 탭이 남은 경우 등)에 매달리지 않기 위한 것이다.
 * 상한에 걸리면 목록을 믿을 수 없으므로 포커스 우회는 하지 않는다.
 */
const SETTLE_LIMIT_MS = 2000;

type Log = (message: string) => void;

export class ChatGroupLock {
    /** 지금 추적 중인 패널. 교체된 옛 패널의 이벤트는 무시한다. */
    private current?: vscode.WebviewPanel;
    /** 채팅이 사는 그룹 — 닫거나 옮길 때 풀 대상. */
    private home?: vscode.TabGroup;
    /** 이 패널 수명 동안 잠근 그룹 — 같은 그룹을 다시 잠그지 않는다. */
    private locked?: vscode.TabGroup;
    private subs: vscode.Disposable[] = [];
    /** 잠금·해제는 순서가 의미를 가진다(옮김 = 옛 그룹 해제 → 새 그룹 잠금) — 한 줄로 세운다. */
    private queue: Promise<void> = Promise.resolve();

    constructor(private readonly log: Log = () => {}) {}

    /** 패널을 넘겨받는다(새로 만든 패널 · 창 복원으로 넘겨받은 패널 모두). */
    attach(panel: vscode.WebviewPanel): void {
        this.disposeSubs();
        this.current = panel;
        this.locked = undefined;
        const tabs = vscode.window.tabGroups;
        const check = () => this.run(() => this.observe(panel));
        this.subs = [
            panel.onDidChangeViewState(check),
            // 탭 목록이 늦게 따라오는 경우(생성 직후)에도 놓치지 않도록 목록 변화에서도 본다.
            tabs.onDidChangeTabs(check),
            tabs.onDidChangeTabGroups(check),
            panel.onDidDispose(() => this.run(() => this.onDisposed(panel))),
        ];
        check();
    }

    /** 대기 중인 잠금·해제가 모두 끝날 때까지 기다린다(테스트·종료 경로용). */
    whenIdle(): Promise<void> {
        return this.queue;
    }

    private run(fn: () => Promise<void>): void {
        this.queue = this.queue.then(fn).catch((e) => this.log(`채팅 그룹 잠금 처리 실패: ${e}`));
    }

    /** 채팅의 현재 그룹을 확인하고, 활성이면 잠근다. */
    private async observe(panel: vscode.WebviewPanel): Promise<void> {
        if (panel !== this.current) return;
        const group = chatGroup();
        if (group && group !== this.home) {
            const old = this.home;
            this.home = group;
            this.locked = undefined;
            if (old) await this.unlock(old, '채팅이 다른 그룹으로 옮겨짐');
        }
        const active = vscode.window.tabGroups.activeTabGroup;
        if (!active || !isChatTab(active.activeTab)) return;   // panel.active는 믿지 않는다(위 실측)
        if (this.locked === active) return;
        this.home = active;
        this.locked = active;
        // 인자 없음 = 활성 그룹. 바로 위에서 활성 그룹의 활성 탭이 채팅임을 확인했다.
        await this.exec(LOCK);
        this.log(`채팅 그룹 잠금 — 컬럼 ${active.viewColumn}`);
    }

    private async onDisposed(panel: vscode.WebviewPanel): Promise<void> {
        if (panel !== this.current) return;   // 교체된 옛 패널 — 새 패널이 이어받는다
        this.disposeSubs();
        this.current = undefined;
        this.locked = undefined;
        const group = this.home;
        this.home = undefined;
        if (group) await this.unlock(group, '채팅을 닫음');
    }

    /** 그룹의 잠금을 푼다. 그룹이 사라졌으면 잠금도 함께 사라졌으므로 할 일이 없다. */
    private async unlock(group: vscode.TabGroup, why: string): Promise<void> {
        if (!(await settle(group))) {
            this.log(`채팅 그룹 잠금 해제 보류(${why}) — 탭 목록이 갱신되지 않았다. ` +
                     '그룹이 잠긴 채 남았다면 탭 줄의 자물쇠 아이콘으로 풀 수 있다');
            return;
        }
        if (!vscode.window.tabGroups.all.includes(group)) return;
        if (willClose(group)) return;              // 빈 그룹 — 곧 사라지고 잠금도 함께 사라진다
        const uri = uniqueUri(group);
        if (uri) {
            await this.exec(UNLOCK, uri);           // 그 파일이 열린 그룹을 가리킨다 — 포커스 무변경
            this.log(`채팅 그룹 잠금 해제(${why}) — 컬럼 ${group.viewColumn}`);
            return;
        }
        // 다른 그룹에 없는 파일 탭이 없다(다른 webview·터미널만 남음, 또는 빈 그룹) — 포커스 우회.
        const prev = vscode.window.tabGroups.activeTabGroup;
        if (prev !== group && !(await focusColumn(group.viewColumn))) {
            this.log(`채팅 그룹 잠금 해제 불가(${why}) — 컬럼 ${group.viewColumn}로 포커스를 옮길 ` +
                     '명령이 없다. 탭 줄의 자물쇠 아이콘으로 풀 수 있다');
            return;
        }
        await this.exec(UNLOCK);
        if (prev && prev !== group && vscode.window.tabGroups.all.includes(prev)) {
            await focusColumn(prev.viewColumn);
        }
        this.log(`채팅 그룹 잠금 해제(${why}, 포커스 우회) — 컬럼 ${group.viewColumn}`);
    }

    private async exec(command: string, ...args: unknown[]): Promise<void> {
        try {
            await vscode.commands.executeCommand(command, ...args);
        } catch (e) {
            this.log(`${command} 실패: ${e}`);
        }
    }

    private disposeSubs(): void {
        for (const s of this.subs) s.dispose();
        this.subs = [];
    }
}

/** 채팅 탭이 있는 그룹(탭 목록 기준). 없으면 undefined. */
function chatGroup(): vscode.TabGroup | undefined {
    return vscode.window.tabGroups.all.find((g) => g.tabs.some(isChatTab));
}

/**
 * 확장 쪽 탭 목록에서 이 그룹의 채팅 탭이 빠지거나 그룹이 사라질 때까지 기다린다.
 * @returns 조건이 충족됐으면 true, 상한에 걸렸으면 false.
 */
function settle(group: vscode.TabGroup): Promise<boolean> {
    const tabs = vscode.window.tabGroups;
    const done = () => !tabs.all.includes(group) || !group.tabs.some(isChatTab);
    if (done()) return Promise.resolve(true);
    return new Promise((resolve) => {
        const finish = (ok: boolean) => {
            clearTimeout(timer);
            for (const s of subs) s.dispose();
            resolve(ok);
        };
        const check = () => { if (done()) finish(true); };
        const subs = [tabs.onDidChangeTabs(check), tabs.onDidChangeTabGroups(check)];
        const timer = setTimeout(() => finish(false), SETTLE_LIMIT_MS);
    });
}

/**
 * 채팅이 빠진 뒤 비어 있고 VSCode가 곧 닫을 그룹인가. 빈 그룹은 `workbench.editor.closeEmptyGroups`
 * (기본 true)가 켜져 있고 다른 그룹이 있을 때 닫힌다 — 그룹이 하나뿐이면 닫을 수 없어 잠긴 채 남는다.
 * 남는 빈 그룹은 계속 존재하므로 포커스를 보내도 새 그룹이 생기지 않는다.
 */
function willClose(group: vscode.TabGroup): boolean {
    if (group.tabs.some((t) => !isChatTab(t))) return false;
    const closeEmpty = vscode.workspace.getConfiguration('workbench.editor')
        .get<boolean>('closeEmptyGroups', true);
    return closeEmpty && vscode.window.tabGroups.all.length > 1;
}

/** 탭이 가리키는 리소스들(diff는 양쪽). 비교용 문자열. */
function resourcesOf(tab: vscode.Tab): string[] {
    const input = tab.input as { uri?: unknown; original?: unknown; modified?: unknown } | undefined;
    return [input?.uri, input?.original, input?.modified]
        .filter((u): u is vscode.Uri => !!u && typeof (u as { toString?: unknown }).toString === 'function')
        .map((u) => u.toString());
}

/**
 * 이 그룹에만 열려 있는 파일 탭의 URI. 잠금 명령은 URI로 편집기를 찾아 **첫 번째 그룹**에
 * 작용하므로, 같은 파일이 다른 그룹에도 열려 있으면 엉뚱한 그룹이 풀릴 수 있다 — 그런 탭은 쓰지 않는다.
 */
function uniqueUri(group: vscode.TabGroup): vscode.Uri | undefined {
    const elsewhere = new Set(vscode.window.tabGroups.all
        .filter((g) => g !== group)
        .flatMap((g) => g.tabs.flatMap(resourcesOf)));
    for (const tab of group.tabs) {
        if (isChatTab(tab)) continue;
        const uri = (tab.input as { uri?: vscode.Uri } | undefined)?.uri;
        if (uri && typeof uri.toString === 'function' && !elsewhere.has(uri.toString())) return uri;
    }
    return undefined;
}
