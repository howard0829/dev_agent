/*
 * 설정 패널 Skills 섹션 — 기본 스킬 목록(읽기 전용)과 상태 문구(docs/design/skills-ui.html §06 · D3 · D14).
 *
 * 고정하는 계약
 *   · 패널이 session_init보다 늦게 열려도 목록이 보인다(`_sendInit`에 실린다).
 *   · 상태 문구를 갈라 쓴다: 연결 전 · 불러오는 중 · 구 서버(skills 키 없음) · 목록 없음 · 끊김(마지막 목록 유지).
 *   · CLI 내장 스킬은 보이지 않는다 · 이름·설명은 textContent(운영자 파일에서 온다).
 *   · 여기서 스킬을 고르지 않는다 — 버튼·선택 동작이 없다(진입점은 채팅의 / 하나).
 *
 * 음성 대조(2026-10-11): 구현 전 settings webview·settings-view.ts로 돌리면 모든 테스트가 실패한다(섹션·메서드가
 * 없다).
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadSettings } = require('./helpers/settings-dom');
const { loadTs } = require('./helpers/load-ts');

const REVIEW = { id: 'deepassist:review', name: 'review', description: '변경 파일 <b>점검</b>', argument_hint: '[파일]' };

function provider() {
    const { mod, vscode } = loadTs('providers/settings-view.ts');
    vscode.workspace.getConfiguration = () => ({ inspect: () => undefined, get: (_k, d) => d });
    const p = new mod.SettingsViewProvider(
        { globalState: { get() {}, update() {} } }, {}, { all: () => ({}) }, { get: (_k, d) => d });
    const posted = [];
    p.view = { webview: { postMessage: (m) => { posted.push(JSON.parse(JSON.stringify(m))); return Promise.resolve(true); } } };
    return { p, posted };
}

test('확장 — session_init의 목록을 보관해 늦게 연 패널의 init에도 싣는다 · 내장 스킬은 거른다', () => {
    const { p, posted } = provider();
    p.setSkillsFromServer({ skills: [REVIEW, { id: 'code-review', name: 'code-review' }], config: { user_skills: false } });
    assert.deepStrictEqual(posted.pop().payload.skills.map((s) => s.id), ['deepassist:review']);
    p._sendInit();
    const init = posted.pop();
    assert.strictEqual(init.type, 'init');
    assert.deepStrictEqual(init.payload.skills, { status: 'ok', connected: true, userSkills: false,
        skills: [{ id: 'deepassist:review', name: 'review', description: '변경 파일 <b>점검</b>', argument_hint: '[파일]' }] });
});

test('확장 — 구 서버(skills 키 없음)는 unsupported · 끊김은 connected=false로 알린다(목록은 둔다)', () => {
    const { p, posted } = provider();
    p.setSkillsFromServer({ config: {} });
    assert.strictEqual(posted.pop().payload.status, 'unsupported');
    p.setSkillsFromServer({ skills: [REVIEW] });
    p.setSkillsConnection(false);
    const st = posted.pop().payload;
    assert.strictEqual(st.connected, false);
    assert.strictEqual(st.skills.length, 1);
    const before = posted.length;
    p.setSkillsConnection(false);
    assert.strictEqual(posted.length, before, '같은 상태는 다시 보내지 않는다');
});

test('패널 — 목록은 이름·배지·인자 힌트·설명, 마크업은 글자로 · 고르는 버튼은 없다', () => {
    const h = loadSettings();
    h.send('skills_state', { status: 'ok', connected: true, userSkills: false, skills: [REVIEW] });
    assert.strictEqual(h.$('skills-default-group').hidden, false);
    const item = h.document.querySelector('#skills-default .skills-item');
    assert.match(item.textContent, /\/review기본\[파일\]/);
    assert.strictEqual(item.querySelector('b'), null, '설명의 마크업을 그리지 않는다');
    assert.strictEqual(item.querySelectorAll('button').length, 0);
    assert.strictEqual(h.$('skills-status').hidden, true);
    assert.deepStrictEqual(h.errors, []);
});

test('패널 — 상태 문구는 사유별로 다르다', () => {
    const h = loadSettings();
    const text = (st) => { h.send('skills_state', st); return h.$('skills-status').hidden ? '' : h.$('skills-status').textContent; };
    assert.match(text({ status: 'unknown', connected: false, skills: [] }), /연결되면/);
    assert.match(text({ status: 'unknown', connected: true, skills: [] }), /불러오는 중/);
    assert.match(text({ status: 'unsupported', connected: true, skills: [] }), /지원하지 않습니다/);
    assert.match(text({ status: 'ok', connected: true, skills: [] }), /기본 스킬이 없습니다/);
    assert.match(text({ status: 'ok', connected: false, skills: [REVIEW] }), /마지막으로 받은 목록/);
    assert.strictEqual(h.$('skills-default-group').hidden, false, '끊겨도 마지막 목록은 보인다');
});

test('패널 — init에 실린 스킬 상태로도 그린다(패널을 session_init 뒤에 연 경우)', () => {
    const h = loadSettings();
    h.send('init', { config: {}, providers: [], skills: { status: 'ok', connected: true, skills: [REVIEW] } });
    assert.strictEqual(h.document.querySelectorAll('#skills-default .skills-item').length, 1);
});
