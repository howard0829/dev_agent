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

// ── 내 스킬 영역(2단계 — skills-ui.html §06 · D8) ──
// 음성 대조(2026-10-11): 2-6 전 settings webview·settings-view.ts(1단계 커밋 5c20bf5)로 돌리면 아래 테스트가 모두 실패한다
// (영역·setUserSkills·동작 메시지가 없다).

const MINE_VIEW = (over = {}) => ({
    dir: '/home/u/.deepassist/skills', connected: true, server: 'ok', accepted: true, syncing: false,
    limits: { maxBytes: 65536, maxCount: 50 },
    items: [
        { name: 'pr', description: 'PR <i>요약</i>', status: 'synced' },
        { name: 'fast', description: '', status: 'rejected', reason: '허용되지 않는 frontmatter 키: model' },
        { name: 'wip', description: '', status: 'pending' },
    ],
    ...over,
});

test('패널 — 내 스킬: 항목별 상태 · 거부 사유 · 마크업은 글자로 · 편집/삭제 · 만들기 버튼', () => {
    const h = loadSettings();
    h.send('skills_state', { status: 'ok', connected: true, userSkills: true, skills: [], mine: MINE_VIEW() });
    assert.strictEqual(h.$('skills-mine-group').hidden, false);
    assert.strictEqual(h.$('skills-mine-dir').textContent, '/home/u/.deepassist/skills');
    const items = [...h.document.querySelectorAll('#skills-mine .skills-item')];
    assert.deepStrictEqual(items.map((li) => li.querySelector('.skills-tag').textContent), ['✓ 동기화됨', '거부', '동기화 대기']);
    assert.strictEqual(items[1].querySelector('.skills-item-reason').textContent, '허용되지 않는 frontmatter 키: model');
    assert.strictEqual(items[0].querySelector('i'), null);
    items[1].querySelectorAll('.link-btn')[1].click();
    items[0].querySelectorAll('.link-btn')[0].click();
    h.$('skill-new-btn').click();
    h.$('skill-import-btn').click();
    h.$('skills-folder-btn').click();
    assert.deepStrictEqual(JSON.parse(JSON.stringify(h.posted.filter((m) => /^skill/.test(m.type)))),
        [{ type: 'skill_delete', name: 'fast' }, { type: 'skill_edit', name: 'pr' }, { type: 'skill_new' },
         { type: 'skill_import' }, { type: 'skills_open_folder' }]);
    assert.deepStrictEqual(h.errors, []);
});

test('패널 — 내 스킬 상태 문구: 연결 전 · 동기화 중 · 비어 있음 · 받지 않는 서버와 구 서버는 따로 말하지 않는다', () => {
    const h = loadSettings();
    const text = (mine, status = 'ok') => {
        h.send('skills_state', { status, connected: mine.connected, skills: [], mine });
        return h.$('skills-mine-status').hidden ? '' : h.$('skills-mine-status').textContent;
    };
    assert.match(text(MINE_VIEW({ connected: false, accepted: false })), /연결되면 동기화합니다/);
    assert.strictEqual(text(MINE_VIEW({ accepted: false })), '',
        '"이 서버는 사용자 스킬을 받지 않습니다"는 혼란을 줘 지웠다(2026-11-06)');
    assert.match(text(MINE_VIEW({ syncing: true })), /동기화 중/);
    assert.match(text(MINE_VIEW({ items: [] })), /내 스킬이 없습니다/);
    assert.strictEqual(text(MINE_VIEW({ server: 'unsupported', accepted: false }), 'unsupported'), '');
    assert.strictEqual(h.$('skill-new-btn').disabled, false, '연결과 무관하게 만들 수 있다(D8)');
});

test('확장 — 내 스킬 상태를 보관해 session_init 뒤에도 유지하고, 동작은 이름 형식을 본 뒤 넘긴다', async () => {
    const { p, posted } = provider();
    p.setUserSkills(MINE_VIEW());
    assert.strictEqual(posted.pop().payload.mine.items.length, 3);
    p.setSkillsFromServer({ skills: [REVIEW], config: { user_skills: true } });
    assert.strictEqual(posted.pop().payload.mine.dir, '/home/u/.deepassist/skills', 'session_init이 내 스킬 상태를 지우지 않는다');
    const got = [];
    p.setSkillAction((a, n) => got.push([a, n]));
    let handler;
    const view = { webview: { options: {}, html: '', asWebviewUri: (u) => u, cspSource: '',
        onDidReceiveMessage: (fn) => { handler = fn; }, postMessage: () => Promise.resolve(true) } };
    p._getHtml = () => '';
    p.context.extensionUri = { fsPath: '/ext' };
    p.resolveWebviewView(view);
    for (const m of [{ type: 'skill_new' }, { type: 'skill_import' }, { type: 'skills_open_folder' },
                     { type: 'skill_edit', name: 'pr' }, { type: 'skill_delete', name: '../etc' }, { type: 'skill_delete', name: 3 }]) {
        await handler(m);
    }
    assert.deepStrictEqual(got, [['new', undefined], ['import', undefined], ['open_folder', undefined], ['edit', 'pr']]);
});

// ── 스킬 마켓 링크(서버 .env DEEPASSIST_SKILL_MARKET_URL → session_init.config.skill_market_url, 2026-11-06) ──
// 음성 대조: 이 기능 전 settings webview·settings-view.ts로 돌리면 아래 셋이 모두 실패한다(#skills-market · market 필드 ·
// skill_market_open 처리가 없다).

const MARKET = 'https://skills.example.corp/market?team=ai';

test('확장 — session_init의 skill_market_url을 http(s)일 때만 보관하고, 열기는 webview가 아니라 보관한 주소로', async () => {
    const { p, posted } = provider();
    const market = (url) => { p.setSkillsFromServer({ skills: [], config: { skill_market_url: url } }); return posted.pop().payload.market; };
    assert.strictEqual(market(MARKET), MARKET);
    for (const bad of ['javascript:alert(1)', 'file:///etc/passwd', 'command:workbench.action.reloadWindow', 'https://', 'http://a b', 42, '']) {
        assert.strictEqual(market(bad), undefined, String(bad));
    }
    assert.strictEqual(market(undefined), undefined, '구 서버(필드 없음)는 링크 없음');
    p.setSkillsFromServer({ skills: [], config: { skill_market_url: MARKET } });
    p._sendInit();
    assert.strictEqual(posted.pop().payload.skills.market, MARKET, '늦게 연 패널의 init에도 실린다');

    let handler;
    const view = { webview: { options: {}, html: '', asWebviewUri: (u) => u, cspSource: '',
        onDidReceiveMessage: (fn) => { handler = fn; }, postMessage: () => Promise.resolve(true) } };
    p._getHtml = () => '';
    p.context.extensionUri = { fsPath: '/ext' };
    p.resolveWebviewView(view);
    const stub = require('./helpers/vscode-stub');
    stub.__reset();
    await handler({ type: 'skill_market_open', url: 'javascript:alert(1)' });
    assert.deepStrictEqual(stub.__state.opened, [MARKET], 'webview가 실은 url은 무시하고 서버가 준 주소만 연다');
    p.setSkillsFromServer({ skills: [], config: {} });
    await handler({ type: 'skill_market_open' });
    assert.deepStrictEqual(stub.__state.opened, [MARKET], '주소가 없어지면 열지 않는다');
});

test('패널 — 마켓 주소가 있으면 Skills 제목 바로 아래에 "Skill market: <링크>" · 클릭은 확장에 맡긴다', () => {
    const h = loadSettings();
    h.send('skills_state', { status: 'ok', connected: true, userSkills: true, skills: [REVIEW], market: MARKET });
    const box = h.$('skills-market');
    assert.strictEqual(box.hidden, false);
    assert.strictEqual(box.textContent.trim(), 'Skill market: ' + MARKET);
    assert.strictEqual(box.previousElementSibling.tagName, 'H3', '제목 바로 아래');
    const link = h.$('skills-market-link');
    const ev = new h.window.MouseEvent('click', { bubbles: true, cancelable: true });
    link.dispatchEvent(ev);
    assert.strictEqual(ev.defaultPrevented, true, 'webview 안에서 이동하지 않는다');
    assert.deepStrictEqual(h.posted.filter((m) => m.type === 'skill_market_open').map((m) => Object.keys(m).join(',')), ['type'],
        '주소를 싣지 않는다 — 확장이 보관한 주소를 연다');
    assert.deepStrictEqual(h.errors, []);
});

test('패널 — 마켓 주소가 없거나 http(s)가 아니면 줄을 그리지 않는다(구 서버 포함)', () => {
    const h = loadSettings();
    for (const market of [undefined, '', 'javascript:alert(1)', 'https://x y']) {
        h.send('skills_state', { status: 'ok', connected: true, skills: [], market });
        assert.strictEqual(h.$('skills-market').hidden, true, String(market));
        assert.strictEqual(h.$('skills-market-link').textContent, '');
    }
    h.send('skills_state', { status: 'ok', connected: true, skills: [], market: MARKET });
    h.send('skills_state', { status: 'ok', connected: true, skills: [] });
    assert.strictEqual(h.$('skills-market').hidden, true, '다음 상태에서 빠지면 지운다');
});
