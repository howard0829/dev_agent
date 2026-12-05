/*
 * 수정 파일 카드와 턴 끝의 커서 — webview 쪽 계약(ADR-0019).
 *
 * 음성 대조(v1.4.0의 main.js): 커서 테스트 셋 · 카드 테스트 전부가 실패한다.
 *
 * 실행: npm test
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadChat } = require('./helpers/chat-dom');
const { loadTs } = require('./helpers/load-ts');
const { TranscriptBuffer } = loadTs('providers/transcript-buffer.ts').mod;

const opened = [];
test.afterEach(() => { while (opened.length) opened.pop().window.close(); });
function open() {
    const h = loadChat({ realProgress: true });
    opened.push(h);
    h.window.Date.now = () => 1_700_000_000_000;
    h.send('session_init', { apps: [] });
    h.send('connection_state', { connected: true, hasEverConnected: true, reconnectAttempt: 0 });
    return h;
}
const say = (h, p) => { h.$('#prompt-input').value = p; h.$('#send-btn').click(); };
const DONE = { response: '끝', modified_files: ['/w/src/a.ts'], diffs: { '/w/src/a.ts': '-y\n+z' }, stopped: false };
const CHANGES = { set: 's-1', files: [{ path: '/w/src/a.ts', revertable: true, diff: '-x\n+z' }] };
const card = (h) => h.$$('.modified-file-card').pop();
const btn = (c, sel) => c.querySelector(sel);

// ── 커서 ──
function endTurnWhile(h, { hasFocus, active }) {
    say(h, '일');
    h.window.document.hasFocus = () => hasFocus;
    let n = 0;
    const input = h.$('#prompt-input');
    input.blur();
    if (active) active.focus();
    input.focus = () => { n += 1; };
    h.send('agent_complete', { response: '끝', modified_files: [], diffs: {} });
    return n;
}
test('다른 곳(편집기 · 터미널 · 옆 채팅)에 있으면 턴이 끝나도 커서를 빼앗지 않는다', () => {
    assert.strictEqual(endTurnWhile(open(), { hasFocus: false }), 0);
});
test('이 채팅에 있으면 종전처럼 입력창으로', () => {
    assert.strictEqual(endTurnWhile(open(), { hasFocus: true }), 1);
});
test('이 채팅의 다른 입력란(기록 검색 · 이름 편집)을 쓰고 있으면 빼앗지 않는다', () => {
    const h = open();
    const other = h.window.document.createElement('input');
    h.window.document.body.appendChild(other);
    assert.strictEqual(endTurnWhile(h, { hasFocus: true, active: other }), 0);
});

// ── 카드 ──
test('카드는 턴 전체의 diff를 보이고 그 턴의 묶음 id로 되돌린다', () => {
    const h = open(); say(h, '일');
    h.send('turn_changes', CHANGES); h.send('agent_complete', DONE);
    const c = card(h);
    assert.ok(c.textContent.includes('-x'), '턴 전체의 diff(서버의 마지막 diff가 아니다)');
    assert.strictEqual(btn(c, '.btn-revert').disabled, false);
    btn(c, '.btn-revert').click();
    const m = h.posted.filter((x) => x.type === 'modified_file_action').pop();
    assert.deepStrictEqual([m.action, m.path, m.set], ['revert', '/w/src/a.ts', 's-1']);
});
test('파일 이름이 따로 있다 — 좁아도 이름이 남는다(Windows 경로도)', () => {
    const h = open(); say(h, '일');
    h.send('agent_text', { block_id: 1, text: '답' });
    h.send('agent_complete', { ...DONE, modified_files: ['C:\\w\\src\\b.ts'], diffs: {} });
    assert.strictEqual(card(h).querySelector('.path-name').textContent, 'b.ts');
    assert.strictEqual(card(h).querySelector('.path').title, 'C:\\w\\src\\b.ts');
});
test('같은 파일이어도 되돌린 그 턴의 카드만 바뀐다', () => {
    const h = open();
    say(h, '1'); h.send('turn_changes', CHANGES); h.send('agent_complete', DONE);
    say(h, '2'); h.send('turn_changes', { ...CHANGES, set: 's-2' }); h.send('agent_complete', DONE);
    h.send('modified_file_reverted', { path: '/w/src/a.ts', set: 's-2' });
    const [c1, c2] = h.$$('.modified-file-card');
    assert.strictEqual(c1.classList.contains('reverted'), false);
    assert.strictEqual(c2.classList.contains('reverted'), true);
    assert.strictEqual(btn(c2, '.btn-revert').dataset.action, 'unrevert');
    h.send('modified_file_unreverted', { path: '/w/src/a.ts', set: 's-2' });
    assert.strictEqual(btn(c2, '.btn-revert').textContent, '되돌리기');
});
test('기억이 없는 카드(다시 로드한 창)의 되돌리기 · Diff는 비활성이고 이유를 말한다', () => {
    const h = open(); say(h, '일');
    h.send('turn_changes', CHANGES); h.send('agent_complete', DONE);
    h.send('change_sets', { alive: [] });
    const c = card(h);
    assert.strictEqual(btn(c, '.btn-revert').disabled, true);
    assert.match(btn(c, '.btn-revert').title, /다시 열었거나/);
    assert.strictEqual(btn(c, '[data-action="vscode_diff"]').disabled, true);
    assert.strictEqual(btn(c, '[data-action="open"]').disabled, false);
    const note = c.querySelector('.modified-file-note');
    assert.strictEqual(note.hidden, false, '이유가 카드에 보이지 않는다(툴팁뿐)');
    assert.match(note.textContent, /git 등으로 되돌리세요/);
});

test('오래된 턴의 원본이 버려지면 그 턴의 카드만 비활성 · 안내 — 최근 턴의 카드는 그대로', () => {
    const h = open();
    say(h, '일1'); h.send('turn_changes', CHANGES); h.send('agent_complete', DONE);
    say(h, '일2'); h.send('turn_changes', { set: 's-2', files: [{ path: '/w/src/b.ts', revertable: true, diff: '-p\n+q' }] });
    h.send('agent_complete', { ...DONE, modified_files: ['/w/src/b.ts'], diffs: { '/w/src/b.ts': '-p\n+q' } });
    const [old, cur] = h.$$('.modified-file-card');
    assert.strictEqual(old.querySelector('.modified-file-note').hidden, true, '살아 있는 카드에 안내가 보인다');
    h.send('change_sets', { alive: ['s-2'] });
    assert.strictEqual(btn(old, '.btn-revert').disabled, true);
    assert.strictEqual(btn(old, '[data-action="vscode_diff"]').disabled, true);
    assert.strictEqual(btn(old, '[data-action="open"]').disabled, false);
    assert.strictEqual(old.querySelector('.modified-file-note').hidden, false);
    assert.strictEqual(btn(cur, '.btn-revert').disabled, false, '최근 턴의 되돌리기까지 꺼졌다');
    assert.strictEqual(btn(cur, '[data-action="vscode_diff"]').disabled, false);
    assert.strictEqual(cur.querySelector('.modified-file-note').hidden, true);
    const color = (el) => h.window.getComputedStyle(el).color;
    assert.notStrictEqual(color(btn(old, '.btn-revert')), color(btn(cur, '.btn-revert')),
        '꺼진 되돌리기가 켜진 것과 같은 경고색이다 — 눌리는 버튼처럼 보인다');
});
test('변경 전을 읽지 못한 파일은 되돌릴 수 없다고 말한다', () => {
    const h = open(); say(h, '일');
    h.send('turn_changes', { set: 's-1', files: [{ path: '/w/src/a.ts', revertable: false }] }); h.send('agent_complete', DONE);
    assert.strictEqual(btn(card(h), '.btn-revert').disabled, true);
    assert.match(btn(card(h), '.btn-revert').title, /읽지 못한/);
    assert.strictEqual(btn(card(h), '[data-action="vscode_diff"]').disabled, true, '변경 전을 모르는데 Diff가 열린다');
    const note = card(h).querySelector('.modified-file-note');
    assert.strictEqual(note.hidden, false);
    assert.match(note.textContent, /읽지 못한.*git 등으로 되돌리세요/);
});
test('끊겨서 중단된 턴도 수정 파일 카드를 보이고, 다음 턴의 카드에 섞이지 않는다', () => {
    const h = open(); say(h, '일');
    h.send('tool_call_start', { call_id: 'c1', tool_name: 'Edit', arguments: { file_path: 'src/a.ts' } });
    h.send('turn_changes', CHANGES);
    h.send('connection_state', { connected: false, hasEverConnected: true, reconnectAttempt: 1 });
    assert.strictEqual(h.$$('.modified-file-card').length, 1);
    assert.strictEqual(btn(card(h), '.btn-revert').disabled, false);
    h.send('connection_state', { connected: true, hasEverConnected: true, reconnectAttempt: 0 });
    h.send('session_init', { apps: [] });
    say(h, '다음'); h.send('agent_complete', { response: '끝', modified_files: [], diffs: {} });
    assert.strictEqual(h.$$('.modified-file-card').length, 1);
});
test('수정이 없는 끊긴 턴은 카드를 만들지 않는다', () => {
    const h = open(); say(h, '일');
    h.send('connection_state', { connected: false, hasEverConnected: true, reconnectAttempt: 1 });
    assert.strictEqual(h.$$('.modified-file-card').length, 0);
});

// ── 리플레이 동치: 처음부터 열려 있던 탭과 다시 연 탭의 카드가 같다 ──
test('다시 연 탭의 카드 · 버튼 상태가 열려 있던 탭과 같다(완료 · 끊김 · 되돌림)', () => {
    const a = open();
    const buf = new TranscriptBuffer({ now: () => 1_700_000_000_000 });
    const both = (type, payload) => { a.send(type, payload); buf.record({ type, payload }); };
    const user = (t) => { say(a, t); buf.recordUser(t, 'agent'); };
    user('1'); both('turn_changes', CHANGES); both('agent_complete', DONE);
    user('2');
    both('tool_call_start', { call_id: 'c1', tool_name: 'Edit', arguments: { file_path: 'src/a.ts' } });
    both('modified_file_diff', { file_path: '/w/src/a.ts', diff: '-q\n+r' });
    both('turn_changes', { set: 's-2', files: [{ path: '/w/src/a.ts', revertable: true, diff: '-q\n+r' }] });
    a.send('connection_state', { connected: false, hasEverConnected: true, reconnectAttempt: 1 });
    buf.noteDisconnected('서버 연결이 끊겼습니다');
    both('modified_file_reverted', { path: '/w/src/a.ts', set: 's-1' });
    a.send('connection_state', { connected: true, hasEverConnected: true, reconnectAttempt: 0 });

    const b = open();
    b.send('change_sets', { alive: ['s-1', 's-2'] });
    b.send('transcript_replay', buf.snapshot());
    assert.strictEqual(a.$$('.modified-file-card').length, 2);
    assert.strictEqual(b.$('#chat-messages').innerHTML, a.$('#chat-messages').innerHTML);
});
