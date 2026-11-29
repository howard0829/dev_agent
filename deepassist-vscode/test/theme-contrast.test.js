/*
 * 테마 대비 — 글자가 보이지 않는 테마가 없게(2026-11-29 실측: 고대비 라이트의 코드 1.12:1 · Solarized Light의 전송 버튼 2.72:1).
 *
 * ⚠ 값은 VSCode 1.143 내장 테마의 것이다. 실제 테마에서의 대비는 `tools/harness/vscode_editing_e2e.py`(T)가 잰다.
 *
 * 실행: npm test
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const path = require('node:path');
const { JSDOM } = require('jsdom');

const ROOT = path.resolve(__dirname, '..');
const read = (p) => fs.readFileSync(path.join(ROOT, p), 'utf8');
function page(vars) {
    const dom = new JSDOM('<body></body>', { runScripts: 'outside-only', pretendToBeVisual: true });
    const set = (v) => Object.entries(v).forEach(([k, x]) => dom.window.document.documentElement.style.setProperty(k, x));
    set(vars);
    dom.window.eval(read('webview/shared/contrast.js'));
    return { dom, set, fg: () => dom.window.document.documentElement.style.getPropertyValue('--da-button-fg') };
}

test('대비가 3:1에 못 미치는 테마(Solarized Light)에서는 버튼 글자를 잘 보이는 쪽으로 바꾼다', () => {
    assert.strictEqual(page({ '--vscode-button-foreground': '#ffffff', '--vscode-button-background': '#ac9d57' }).fg(), '#000000');
});
test('충분한 테마에서는 테마의 색을 건드리지 않는다', () => {
    assert.strictEqual(page({ '--vscode-button-foreground': '#ffffff', '--vscode-button-background': '#0078d4' }).fg(), '');
    assert.strictEqual(page({ '--vscode-button-foreground': 'rgb(255, 255, 255)', '--vscode-button-background': 'rgb(0, 120, 212)' }).fg(), '');
});
test('읽을 수 없는 색(투명 · 빈 값 · 모르는 형식)이면 관여하지 않는다', () => {
    for (const bg of ['', 'transparent', 'rgba(0,0,0,0.2)', 'color(srgb 1 0 0)']) {
        assert.strictEqual(page({ '--vscode-button-foreground': '#fff', '--vscode-button-background': bg }).fg(), '', bg);
    }
});
test('테마가 바뀌면 다시 본다', async () => {
    const p = page({ '--vscode-button-foreground': '#ffffff', '--vscode-button-background': '#ac9d57' });
    p.set({ '--vscode-button-background': '#0078d4' });
    p.dom.window.document.body.className = 'vscode-dark';
    await new Promise((r) => setTimeout(r, 20));
    assert.strictEqual(p.fg(), '');
});
test('버튼 글자색은 어디서나 이 값을 거친다', () => {
    for (const f of ['webview/chat/styles.css', 'webview/settings/styles.css']) {
        const bare = read(f).split('\n').filter((l) => /color:\s*var\(--vscode-button-foreground/.test(l));
        assert.deepStrictEqual(bare, [], f);
    }
});
test('두 webview가 모두 contrast.js를 싣는다', () => {
    for (const f of ['webview/chat/index.html', 'webview/settings/index.html']) assert.match(read(f), /\{\{CONTRAST_JS\}\}/, f);
    for (const f of ['src/providers/chat-panel.ts', 'src/providers/settings-view.ts']) assert.match(read(f), /CONTRAST_JS:\s*\['webview', 'shared', 'contrast\.js'\]/, f);
});
const codeFg = (vars) => page(vars).dom.window.document.documentElement.style.getPropertyValue('--da-code-fg');
test('코드 글자가 배경에 묻히는 테마(고대비 라이트)에서만 편집기 글자색으로 바꾼다', () => {
    assert.strictEqual(codeFg({ '--vscode-textPreformat-foreground': '#FFFFFF', '--vscode-textCodeBlock-background': '#F2F2F2',
        '--vscode-editor-background': '#ffffff', '--vscode-editor-foreground': '#292929' }), '#292929');
});
test('읽을 만한 테마의 코드 색은 건드리지 않는다 — 편집기 글자색으로 일괄 바꾸면 대비가 나빠진다(Solarized Light 6.6 → 3.8)', () => {
    assert.strictEqual(codeFg({ '--vscode-textPreformat-foreground': '#A31515', '--vscode-textCodeBlock-background': 'rgba(220, 220, 220, 0.4)',
        '--vscode-editor-background': '#FDF6E3', '--vscode-editor-foreground': '#657B83' }), '');
});
test('반투명한 코드 배경은 편집기 배경 위에 겹쳐 잰다', () => {
    assert.strictEqual(codeFg({ '--vscode-textPreformat-foreground': '#ffffff', '--vscode-textCodeBlock-background': 'rgba(0, 0, 0, 0.04)',
        '--vscode-editor-background': '#ffffff', '--vscode-editor-foreground': '#000000' }), '#000000');
});
test('코드의 글자색은 이 값을 거친다', () => {
    const css = read('webview/shared/theme.css');
    const rule = css.slice(css.indexOf('\ncode {'), css.indexOf('}', css.indexOf('\ncode {')));
    assert.match(rule, /color:\s*var\(--da-code-fg, var\(--vscode-textPreformat-foreground/);
});
