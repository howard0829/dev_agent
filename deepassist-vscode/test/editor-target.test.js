/*
 * 파일을 열 컬럼(`util/editor-target.ts`) — 채팅 탭이 있는 그룹을 피한다.
 *
 * 다중 탭(v1.4.0)에서 채팅을 좌우로 나란히 두면 **모든 그룹에 채팅이 있다**. 그때 종전 계산은 둘째 그룹을 골라 그 채팅을 덮었다
 * (2026-11-29 실제 VSCode 실측). 새 그룹을 만든다.
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');

const chat = { label: 'c', input: { viewType: 'mainThreadWebview-gtas.chatPanel' } };
const doc = { label: 'a.py', input: { uri: {} } };
function at(groups, active) {
    const { mod, vscode } = loadTs('util/editor-target.ts');
    vscode.ViewColumn = { One: 1, Two: 2, Nine: 9 };
    const all = groups.map((tabs, i) => ({ viewColumn: i + 1, tabs }));
    vscode.window.tabGroups = { all, activeTabGroup: all[active - 1] };
    return mod.fileColumn();
}

test('채팅 탭이 없으면 관여하지 않는다', () => assert.strictEqual(at([[doc]], 1), undefined));
test('활성 그룹에 채팅이 없으면 그 그룹', () => assert.strictEqual(at([[chat], [doc]], 2), 2));
test('활성 그룹이 채팅이면 채팅 없는 다른 그룹', () => assert.strictEqual(at([[chat], [chat], [doc]], 1), 3));
test('그룹 하나뿐이고 채팅이면 새 둘째 그룹', () => assert.strictEqual(at([[chat]], 1), 2));
test('모든 그룹에 채팅이 있으면 새 그룹 — 어느 채팅도 덮지 않는다', () => {
    assert.strictEqual(at([[chat], [chat]], 1), 3);
    assert.strictEqual(at([[chat], [doc, chat], [chat]], 2), 4);
});
