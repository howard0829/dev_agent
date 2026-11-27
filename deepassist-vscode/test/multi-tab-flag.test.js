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
