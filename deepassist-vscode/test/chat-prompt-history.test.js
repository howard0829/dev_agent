/*
 * 입력창 ↑↓ 이전 지시 불러오기 — 실물 index.html + main.js(jsdom) · 실물 컨트롤러 + `prompt-history.ts`.
 *
 * 고정하는 계약
 *   · 확장: 직접 보낸 지시(user_message · user_steer)만 기록한다 — 자동 이어가기·다시 보내기(`settles`)는 빼고,
 *     빈 글·직전과 같은 글은 남기지 않고, 상한 50개를 넘으면 오래된 것부터. ready 때 목록을 보내고 바뀌면 다시 보낸다.
 *   · webview: 빈 입력에서 ↑는 최근부터 · ↓는 더 최근으로 · 끝을 넘으면 탐색 전 초안 복원.
 *     여러 줄 중간·IME 조합 중·Shift 조합·선택 영역이 있으면 커서 이동을 뺏지 않는다. 팝업이 열려 있으면 팝업이 먼저.
 *     스킬 항목은 카탈로그에 있으면 칩으로, 없으면 `/이름 본문`으로. 보내면 탐색 상태를 비운다.
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadChat } = require('./helpers/chat-dom');
const { loadTs } = require('./helpers/load-ts');

const { mod: ctlMod, vscode } = loadTs('providers/chat-controller.ts');
const { mod: histMod } = loadTs('providers/prompt-history.ts');
const { ChatController } = ctlMod;
const { PromptHistory, PROMPT_HISTORY_MAX, PROMPT_HISTORY_KEY } = histMod;

vscode.workspace.workspaceFolders = [{ uri: { fsPath: '/test-workspace' } }];

function memento(init) {
    const data = new Map(init ? [[PROMPT_HISTORY_KEY, init]] : []);
    return { data, get: (k) => data.get(k), update: (k, v) => { data.set(k, v); return Promise.resolve(); } };
}

// ── 확장: 기록 규칙 ──

test('PromptHistory — 공백만인 글·직전과 같은 글은 남기지 않고 상한을 넘으면 오래된 것부터 버린다', () => {
    const h = new PromptHistory(memento());
    assert.equal(h.add('  '), false);
    assert.equal(h.add(' 첫 지시 '), true);
    assert.equal(h.add('첫 지시'), false);
    assert.equal(h.add('', 'deepassist:review'), true);
    for (let i = 0; i < PROMPT_HISTORY_MAX + 5; i += 1) h.add(`지시 ${i}`);
    const items = h.list();
    assert.equal(items.length, PROMPT_HISTORY_MAX);
    assert.equal(items[0].text, '지시 5');
    assert.equal(items[items.length - 1].text, `지시 ${PROMPT_HISTORY_MAX + 4}`);
    assert.equal(PROMPT_HISTORY_MAX, 50);
});

test('PromptHistory — 깨진 저장값은 형식에 맞는 항목만 읽는다', () => {
    const h = new PromptHistory(memento([{ text: 'a' }, 3, null, { text: 1 }, { text: 'b', skill: 'mine:x' }]));
    assert.deepStrictEqual(h.list(), [{ text: 'a' }, { text: 'b', skill: 'mine:x' }]);
    assert.deepStrictEqual(new PromptHistory(memento('x')).list(), []);
});

function fakeWebview() {
    const w = {
        posted: [],
        listener: null,
        postMessage(m) { w.posted.push(JSON.parse(JSON.stringify(m))); return Promise.resolve(true); },
        onDidReceiveMessage(fn) { w.listener = fn; return { dispose() { w.listener = null; } }; },
        async fire(msg) { await w.listener(msg); },
        last(type) { return w.posted.filter((m) => m.type === type).pop(); },
    };
    return w;
}

async function controller(store) {
    const ws = { prompts: [], sendPrompt(...a) { ws.prompts.push(a); }, send() { return true; }, manualReconnect() {} };
    const ctl = new ChatController(ws, () => {}, () => {}, () => {}, () => {}, () => {});
    ctl.setPromptHistory(new PromptHistory(store));
    const w = fakeWebview();
    ctl.attach(w);
    await w.fire({ type: 'webview_ready' });
    return { ctl, w };
}

test('컨트롤러 — ready 때 저장된 목록을 보낸다', async () => {
    const { w } = await controller(memento([{ text: '어제 지시' }]));
    assert.deepStrictEqual(w.last('prompt_history').payload.items, [{ text: '어제 지시' }]);
});

test('컨트롤러 — 직접 보낸 지시·추가 지시만 기록하고 자동 이어가기·다시 보내기는 뺀다', async () => {
    const store = memento();
    const { w } = await controller(store);
    await w.fire({ type: 'user_message', prompt: '고쳐줘', mode: 'agent' });
    await w.fire({ type: 'user_message', prompt: '/r 본문', mode: 'agent', skill: 'deepassist:review' });
    await w.fire({ type: 'user_message', prompt: '이어서', mode: 'agent', auto: true });
    await w.fire({ type: 'user_message', prompt: '다시', mode: 'agent', settles: { ids: ['s1'], how: 'manual' } });
    await w.fire({ type: 'user_steer', id: 's2', prompt: '테스트도 돌려' });
    await w.fire({ type: 'user_steer', id: 's3', prompt: '재전송', settles: { ids: ['s1'], how: 'manual' } });
    const texts = store.data.get(PROMPT_HISTORY_KEY).map((e) => e.text);
    assert.deepStrictEqual(texts, ['고쳐줘', '/r 본문', '테스트도 돌려']);
    assert.equal(store.data.get(PROMPT_HISTORY_KEY)[1].skill, 'deepassist:review');
    assert.equal(w.last('prompt_history').payload.items.length, 3);
});

test('컨트롤러 — 기록 저장소가 없으면 목록을 보내지 않는다(종전 동작)', async () => {
    const ws = { sendPrompt() {}, send() { return true; }, manualReconnect() {} };
    const ctl = new ChatController(ws, () => {}, () => {}, () => {}, () => {}, () => {});
    const w = fakeWebview();
    ctl.attach(w);
    await w.fire({ type: 'webview_ready' });
    await w.fire({ type: 'user_message', prompt: 'x', mode: 'agent' });
    assert.equal(w.last('prompt_history'), undefined);
});

// ── webview: 키 규칙 ──

const REVIEW = { id: 'deepassist:review', name: 'review', description: '', argument_hint: '', source: 'default' };

function chat(items, skills = [REVIEW]) {
    const h = loadChat();
    h.send('connection_state', { connected: true });
    h.send('session_init', { apps: [], config: { user_skills: false }, skills });
    h.send('prompt_history', { items });
    return h;
}

function type(h, value, caret = value.length) {
    const ta = h.$('#prompt-input');
    ta.value = value;
    ta.setSelectionRange(caret, caret);
    ta.dispatchEvent(new h.window.Event('input', { bubbles: true }));
}

function key(h, k, init = {}) {
    const ev = new h.window.KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true, ...init });
    h.$('#prompt-input').dispatchEvent(ev);
    return ev;
}

const val = (h) => h.$('#prompt-input').value;
const ITEMS = [{ text: '하나' }, { text: '둘' }, { text: '셋' }];

test('빈 입력에서 ↑는 최근부터, ↓는 더 최근으로, 끝을 넘으면 빈 입력으로', () => {
    const h = chat(ITEMS);
    assert.equal(key(h, 'ArrowUp').defaultPrevented, true);
    assert.equal(val(h), '셋');
    key(h, 'ArrowUp');
    key(h, 'ArrowUp');
    assert.equal(val(h), '하나');
    key(h, 'ArrowUp');
    assert.equal(val(h), '하나');
    key(h, 'ArrowDown');
    assert.equal(val(h), '둘');
    key(h, 'ArrowDown');
    key(h, 'ArrowDown');
    assert.equal(val(h), '');
    assert.equal(key(h, 'ArrowDown').defaultPrevented, false);
});

test('쓰던 글은 탐색 뒤에 되돌아온다(커서 맨 앞에서 ↑)', () => {
    const h = chat(ITEMS);
    type(h, '작성 중', 0);
    key(h, 'ArrowUp');
    assert.equal(val(h), '셋');
    key(h, 'ArrowDown');
    assert.equal(val(h), '작성 중');
});

test('여러 줄 중간·커서가 맨 앞이 아닌 글에서는 ↑↓가 커서 이동으로 남는다', () => {
    const h = chat(ITEMS);
    type(h, '첫 줄\n둘째 줄');
    assert.equal(key(h, 'ArrowUp').defaultPrevented, false);
    assert.equal(val(h), '첫 줄\n둘째 줄');
    type(h, '');
    key(h, 'ArrowUp');
    type(h, '셋 고침', 2);
    assert.equal(key(h, 'ArrowUp').defaultPrevented, false);
    assert.equal(key(h, 'ArrowDown').defaultPrevented, false);
});

test('IME 조합 중·Shift 조합·선택 영역이 있으면 가로채지 않는다', () => {
    const h = chat(ITEMS);
    assert.equal(key(h, 'ArrowUp', { isComposing: true }).defaultPrevented, false);
    assert.equal(key(h, 'ArrowUp', { keyCode: 229 }).defaultPrevented, false);
    assert.equal(key(h, 'ArrowUp', { shiftKey: true }).defaultPrevented, false);
    type(h, 'abc');
    h.$('#prompt-input').setSelectionRange(0, 3);
    assert.equal(key(h, 'ArrowUp').defaultPrevented, false);
    assert.equal(val(h), 'abc');
});

test('기록이 없으면 ↑는 아무것도 하지 않는다', () => {
    const h = chat([]);
    assert.equal(key(h, 'ArrowUp').defaultPrevented, false);
    assert.equal(val(h), '');
});

test('스킬 항목 — 카탈로그에 있으면 칩으로, 없으면 `/이름 본문` 텍스트로', () => {
    const h = chat([{ text: '없는 스킬', skill: 'mine:gone' }, { text: 'a.ts', skill: 'deepassist:review' }]);
    key(h, 'ArrowUp');
    assert.equal(h.$('#skill-chip').hidden, false);
    assert.equal(h.$('#skill-chip-label').textContent, '/review');
    assert.equal(val(h), 'a.ts');
    key(h, 'ArrowUp');
    assert.equal(h.$('#skill-chip').hidden, true);
    assert.equal(val(h), '/gone 없는 스킬');
    key(h, 'ArrowDown');
    key(h, 'ArrowDown');
    assert.equal(h.$('#skill-chip').hidden, true);
    assert.equal(val(h), '');
});

test('`/` 팝업이 열려 있으면 ↑↓는 팝업이 먼저 쓴다', () => {
    const h = chat(ITEMS);
    type(h, '/re');
    assert.equal(h.$('#skill-popup').hidden, false);
    key(h, 'ArrowUp');
    assert.equal(val(h), '/re');
});

test('불러온 항목을 보내면 탐색이 끝나 다음 ↑는 다시 최근부터', () => {
    const h = chat(ITEMS);
    key(h, 'ArrowUp');
    key(h, 'ArrowUp');
    assert.equal(val(h), '둘');
    key(h, 'Enter');
    const sent = h.posted.filter((m) => m.type === 'user_message').map((m) => m.prompt);
    assert.deepStrictEqual(sent, ['둘']);
    assert.equal(val(h), '');
    h.send('agent_complete', { response: '' });
    h.send('prompt_history', { items: [...ITEMS, { text: '둘' }] });
    key(h, 'ArrowUp');
    assert.equal(val(h), '둘');
    key(h, 'ArrowUp');
    assert.equal(val(h), '셋');
});

test('탐색 위치 — 1이 가장 최근이고 ↑마다 커지며, 가장 오래된 지시를 알리고, 탐색이 끝나면 숨는다', () => {
    const h = chat(ITEMS);
    const pos = () => h.$('#history-pos');
    assert.equal(pos().hidden, true);
    key(h, 'ArrowUp');
    assert.equal(pos().hidden, false);
    assert.match(pos().textContent, /^이전 지시 1\/3 · /);
    key(h, 'ArrowUp');
    assert.match(pos().textContent, /^이전 지시 2\/3 · /);
    key(h, 'ArrowUp');
    assert.equal(pos().textContent, '이전 지시 3/3 · 가장 오래된 지시');
    key(h, 'ArrowUp');
    assert.equal(pos().textContent, '이전 지시 3/3 · 가장 오래된 지시');
    key(h, 'ArrowDown');
    assert.match(pos().textContent, /^이전 지시 2\/3 · /);
    key(h, 'ArrowDown');
    key(h, 'ArrowDown');
    assert.equal(val(h), '');
    assert.equal(pos().hidden, true);
    assert.equal(pos().textContent, '');
});

test('탐색 위치 — 불러온 지시를 보내면 숨는다', () => {
    const h = chat(ITEMS);
    key(h, 'ArrowUp');
    assert.equal(h.$('#history-pos').hidden, false);
    key(h, 'Enter');
    assert.equal(h.$('#history-pos').hidden, true);
});
