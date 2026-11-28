/*
 * 다중 대화 탭 플래그(`features.MULTI_TAB_ENABLED`, multi-session-tabs.html M16) — 롤백은 값 하나다.
 * 꺼지면: 상한 1 · ＋ 새 탭 / 기록 버튼 숨김 · 탭 닫기 현행(세션 유지 — test/session-manager.test.js 마지막 항목) ·
 * 새 명령은 팔레트에 보이지 않는다(context key `gtas.multiTabEnabled`). 단축키는 기여하지 않는다(M7).
 *
 * 실행: npm test
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const path = require('path');
const { loadTs } = require('./helpers/load-ts');

const ROOT = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(ROOT, 'webview', 'chat', 'index.html'), 'utf8');

test('꺼지면 상한은 1, 켜면 10이다', () => {
    const { mod } = loadTs('features.ts');
    assert.strictEqual(mod.chatSessionCap(false), 1);
    assert.strictEqual(mod.chatSessionCap(true), 10);
    assert.strictEqual(mod.MAX_CHAT_SESSIONS, 10);
});

test('＋ 새 탭 · 기록 버튼은 기본 숨김이고 켜졌을 때만 드러난다', () => {
    const { mod } = loadTs('providers/chat-panel.ts');
    assert.match(html, /id="new-tab-btn"[^>]*\shidden/);
    assert.match(html, /id="history-btn"[^>]*\shidden/);
    const off = mod.tabButtons(html, false);
    assert.match(off, /id="new-tab-btn"\s+hidden/);
    const on = mod.tabButtons(html, true);
    assert.doesNotMatch(on, /id="new-tab-btn"\s+hidden/);
    assert.doesNotMatch(on, /id="history-btn"\s+hidden/);
});

test('새 명령은 팔레트에만 — context key로 갈리고 단축키가 없다(M7)', () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
    for (const cmd of ['gtas.newChatTab', 'gtas.showOpenChats', 'gtas.showHistory']) {
        assert.ok(pkg.contributes.commands.some((c) => c.command === cmd), `${cmd} 등록`);
        const entry = pkg.contributes.menus.commandPalette.find((m) => m.command === cmd);
        assert.strictEqual(entry && entry.when, 'gtas.multiTabEnabled', `${cmd} 팔레트 노출은 플래그를 따른다`);
        assert.ok(!(pkg.contributes.keybindings || []).some((k) => k.command === cmd), `${cmd}에 단축키를 두지 않는다`);
    }
    const ext = fs.readFileSync(path.join(ROOT, 'src', 'extension.ts'), 'utf8');
    assert.match(ext, /setContext', 'gtas\.multiTabEnabled', MULTI_TAB_ENABLED\)/);
});

/** M14 · M16 · ADR-0018 — 보존 기본값 세 건은 플래그를 따른다. 설정 화면이 보이는 default(package.json)와 실효값(extension.ts)이 어긋나면
 *  사용자는 화면의 값과 다른 동작을 겪는다. 플래그를 끄는 빌드는 package.json의 두 default도 함께 되돌린다. */
test('보존 기본값 — package.json의 default는 지금 플래그의 실효값과 같다', () => {
    const { mod } = loadTs('features.ts');
    const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
    const props = pkg.contributes.configuration.properties;
    const ext = fs.readFileSync(path.join(ROOT, 'src', 'extension.ts'), 'utf8');
    const days = ext.match(/retentionDays: \{ multi: (\d+), single: (\d+) \}/);
    const refresh = ext.match(/onRefresh: \{ multi: '(\w+)', single: '(\w+)' \}/);
    const count = ext.match(/maxConversations: \{ multi: (\d+), single: (\d+) \}/);
    assert.ok(days && refresh && count, 'TRANSCRIPT_DEFAULTS를 찾지 못했다');
    const on = mod.MULTI_TAB_ENABLED;
    assert.strictEqual(props['gtas.transcript.retentionDays'].default, Number(on ? days[1] : days[2]));
    assert.strictEqual(props['gtas.transcript.onRefresh'].default, on ? refresh[1] : refresh[2]);
    assert.strictEqual(props['gtas.transcript.maxConversations'].default, Number(on ? count[1] : count[2]));
});
