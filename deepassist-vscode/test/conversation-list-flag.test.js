/*
 * 대화 목록 UI 진입점 끄기(src/features.ts `CONVERSATION_LIST_ENABLED`) — 2026-10-11 사용자 요청, 추후 재사용 예정.
 *
 * 고정하는 계약
 *   · 꺼져 있으면 채팅 헤더 🗂 버튼이 보이지 않고(index.html 기본 `hidden` — `.icon-btn`은 display를 정하지 않아 기본 규칙이 이긴다),
 *     켜면 확장이 `hidden`을 뺀다. ⚠ `.icon-btn`에 display를 주게 되면 `.icon-btn[hidden]` 규칙이 필요하다 — jsdom의 캐스케이드는
 *     그 덮어쓰기를 재현하지 못해 여기서 잡히지 않는다(실제 VSCode 화면으로 확인, 2026-10-11).
 *   · 명령 팔레트 노출은 context key 하나로 갈린다 — package.json `when`과 extension.ts의 `setContext`가 같은 키다.
 *   · 명령이 다른 경로(채팅 메시지 · 키 바인딩)로 불려도 꺼져 있으면 목록을 열지 않는다.
 *   · 버튼의 배선(클릭 → show_conversations)은 지우지 않는다 — 다시 켤 때 그대로 쓴다(chat-continue.test.js).
 * ⚠ 다시 켤 때는 첫 테스트의 기대값을 함께 바꾼다.
 *
 * 음성 대조(2026-10-11): 버튼의 `hidden`을 뺀 사본에서 둘째 테스트가, 팔레트 `when`을 지운
 * 사본에서 셋째 테스트가, 가드를 지운 extension.ts에서 넷째 테스트가 실패한다.
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const path = require('path');
const { loadTs } = require('./helpers/load-ts');
const { loadChat } = require('./helpers/chat-dom');

const ROOT = path.join(__dirname, '..');
const { mod: features } = loadTs('features.ts');
const { mod: panel } = loadTs('providers/chat-panel.ts');

test('지금은 꺼져 있다', () => {
    assert.strictEqual(features.CONVERSATION_LIST_ENABLED, false);
});

test('꺼져 있으면 헤더 버튼이 보이지 않고, 켜면 드러난다', () => {
    const h = loadChat();
    const btn = h.$('#conversations-btn');
    assert.ok(btn.hidden);
    assert.strictEqual(h.window.getComputedStyle(btn).display, 'none');
    assert.notStrictEqual(h.window.getComputedStyle(h.$('#reset-chat-btn')).display, 'none', '다른 헤더 버튼은 그대로여야 한다');

    const html = fs.readFileSync(path.join(ROOT, 'webview', 'chat', 'index.html'), 'utf8');
    assert.strictEqual(panel.conversationsButton(html, false), html);
    const on = panel.conversationsButton(html, true);
    assert.match(on, /id="conversations-btn" title=/);
    assert.doesNotMatch(on, /id="conversations-btn"\s+hidden/);
});

test('명령 팔레트 노출은 context key 하나로 갈린다', () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
    const entry = (pkg.contributes.menus.commandPalette || []).find((m) => m.command === 'gtas.showConversations');
    assert.ok(entry, 'commandPalette 항목 없음');
    assert.strictEqual(entry.when, 'gtas.conversationListEnabled');
    const ext = fs.readFileSync(path.join(ROOT, 'src', 'extension.ts'), 'utf8');
    assert.match(ext, /setContext', 'gtas\.conversationListEnabled', CONVERSATION_LIST_ENABLED\)/);
});

test('다른 경로로 불려도 꺼져 있으면 목록을 열지 않는다', () => {
    const ext = fs.readFileSync(path.join(ROOT, 'src', 'extension.ts'), 'utf8');
    const body = ext.slice(ext.indexOf('async function showConversationList'));
    assert.match(body.split('\n')[1], /if \(!CONVERSATION_LIST_ENABLED\) return;/);
});
