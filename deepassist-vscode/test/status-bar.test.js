/*
 * 상태바가 들고 있는 **턴 상태 플래그**의 수명 — 회귀 고정.
 *
 * 이 플래그(`isRunning()`)는 표시용이 아니다. 자동 업데이트가 **리로드를 제안해도 되는
 * 시점**을 이것으로 가린다(리로드는 WS를 끊고, 끊기면 그 턴이 서버에서 취소된다 —
 * ADR-0007). 그래서 "턴이 죽었는데 플래그가 남아 있는" 상태는 화면이 아니라 **기능**을
 * 망가뜨린다: 미뤄 둔 리로드 제안이 영영 발동하지 않는다(2026-08-30 실사고).
 *
 * ⚠ 끊김은 턴의 죽음이다. 서버는 WS가 끊기면 실행 태스크를 취소하므로 `agent_complete`가
 *   오지 않고, `setIdle()`만으로는 플래그가 영원히 풀리지 않는다.
 *
 * 실행: npm test  (node --test)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');

const { mod, vscode } = loadTs('providers/status-bar.ts');
const { GtasStatusBar } = mod;

function bar() {
    vscode.__reset();
    const b = new GtasStatusBar();
    b.setConnected(true);
    return b;
}

test('턴이 정상 종료하면(agent_complete → setIdle) 실행 중 표시가 풀린다', () => {
    const b = bar();
    b.setRunning('Implementation', 3, 37);
    assert.equal(b.isRunning(), true, '전제: 턴이 도는 것으로 보여야 한다');
    b.setIdle();
    assert.equal(b.isRunning(), false);
});

/** 풀리지 않으면 재접속 뒤에도 isRunning()이 true라 미뤄 둔 리로드 제안(update-notice.ts promptReload)이 영영 통과하지 못한다. */
test('턴 도중 끊기면 실행 중 표시가 풀린다 — agent_complete는 영영 오지 않는다', () => {
    const b = bar();
    b.setRunning('Implementation', 3, 37);
    b.setConnected(false);
    assert.equal(b.isRunning(), false,
        '끊겨서 죽은 턴이 여전히 "실행 중"으로 남았다');
});

/** 반대 방향 오탐 — 끊김에서 푼 것을 재연결이 되살리면 안 된다. */
test('재연결만으로 실행 중이 되지는 않는다', () => {
    const b = bar();
    b.setRunning('Implementation');
    b.setConnected(false);
    b.setConnected(true);
    assert.equal(b.isRunning(), false);
});

/** 반대 방향 오탐 — 끊김에만 반응해야 한다. 연결 통지가 반복돼도 턴은 계속 돈다. */
test('연결된 상태에서 setConnected(true)는 도는 턴을 끄지 않는다', () => {
    const b = bar();
    b.setRunning('Implementation');
    b.setConnected(true);
    assert.equal(b.isRunning(), true, '연결 통지가 도는 턴을 껐다');
});

// ── 대화 탭이 여럿일 때(multi-session-tabs.html §08 표시 규칙) ──

test('슬롯이 하나면 문구·클릭 동작이 종전과 같다', () => {
    vscode.__reset();
    const b = new GtasStatusBar();
    const item = b.item;
    const s = b.slot('k1');
    s.setConnected(true);
    assert.equal(item.text, '$(hubot) DeepAssist');
    assert.equal(item.command, 'gtas.sendPrompt');
    s.setRunning('실행 중');
    assert.equal(item.text, '$(sync~spin) 실행 중');
    s.setConnected(false);
    assert.equal(item.text, '$(hubot) DeepAssist ⚠');
    assert.equal(s.isRunning(), false);
});

test('슬롯이 둘 이상이면 합계를 그리고 실행 여부는 슬롯마다 따로다', () => {
    vscode.__reset();
    const b = new GtasStatusBar();
    const item = b.item;
    const a = b.slot('a'), c = b.slot('c');
    a.setConnected(true); c.setConnected(true);
    assert.equal(item.text, '$(hubot) DeepAssist · 탭 2');
    assert.equal(item.command, 'gtas.showOpenChats', '누르면 열린 대화를 고른다');
    a.setRunning('실행 중');
    assert.equal(item.text, '$(sync~spin) 실행 중 1 · 탭 2');
    assert.equal(a.isRunning(), true);
    assert.equal(c.isRunning(), false, '다른 탭의 실행이 이 탭에 섞이면 안 된다(§10 #10)');
    assert.equal(b.isAnyRunning(), true, '리로드 제안은 어느 세션이든 실행 중이면 미룬다');
    c.setConnected(false);
    assert.equal(item.text, '$(sync~spin) 실행 중 1 · 탭 2');
    a.setConnected(false);
    assert.equal(item.text, '$(hubot) DeepAssist · 탭 2 ⚠', '⚠는 연결된 세션이 하나도 없을 때');
    a.dispose();
    assert.equal(item.text, '$(hubot) DeepAssist ⚠', '하나 남으면 종전 문구로 돌아간다');
    assert.equal(item.command, 'gtas.sendPrompt');
});
