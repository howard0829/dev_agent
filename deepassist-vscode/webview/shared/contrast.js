/*
 * 글자가 배경에 묻히는 테마를 구한다 — 테마가 정한 짝의 대비가 3:1에 못 미칠 때**만** 잘 보이는 색을 준다. 충분한 테마의 색은 건드리지 않는다.
 *
 * - `--da-button-fg` — 버튼 글자(button-foreground / button-background). Solarized Light는 2.72:1 → 검정·흰색 가운데 나은 쪽.
 * - `--da-code-fg` — 코드 글자. VSCode가 `code`에 주는 색(textPreformat-foreground)은 textPreformat-background의 짝인데 우리 배경은
 *   textCodeBlock-background다. 고대비 라이트에서 흰 바탕의 흰 글자(1.12:1)였다 → 편집기 글자색.
 *   ⚠ 모든 테마에 편집기 글자색을 주지 말 것 — 대비가 나빠진다(Solarized Light 6.6 → 3.8 · Abyss 10.6 → 5.6, 2026-11-29 실측).
 *
 * 스타일은 `var(--da-…, var(--vscode-…))`로 쓴다. 읽을 수 없는 색(모르는 형식 · 투명한 버튼)이면 관여하지 않는다.
 * VSCode는 테마를 바꿀 때 `<html>`의 변수를 먼저, `<body>`의 클래스를 나중에 바꾼다 — body를 본다(html을 보면 자기가 쓴 값에 다시 불린다).
 */
(function () {
    'use strict';

    const MIN_RATIO = 3;

    /** 색 문자열 → [r, g, b, a]. 모르는 형식이면 null. */
    function parse(text) {
        const s = String(text || '').trim();
        let m = /^#([0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})$/i.exec(s);
        if (m) {
            const h = m[1].length <= 4 ? m[1].replace(/./g, '$&$&') : m[1];
            return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)).concat(h.length === 8 ? parseInt(h.slice(6), 16) / 255 : 1);
        }
        m = /^rgba?\(\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)\s*(?:[,/]\s*([\d.]+)\s*)?\)$/i.exec(s);
        return m ? [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])] : null;
    }

    const opaque = (c) => (c && c[3] === 1 ? c : null);
    const over = (top, base) => [0, 1, 2].map((i) => top[i] * top[3] + base[i] * (1 - top[3])).concat(1);

    function luminance(rgb) {
        return rgb.slice(0, 3).map((v) => v / 255)
            .map((v) => (v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4)))
            .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
    }

    function ratio(a, b) {
        const x = luminance(a), y = luminance(b);
        return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05);
    }

    function buttonFg(color) {
        const fg = opaque(color('button-foreground')), bg = opaque(color('button-background'));
        if (!fg || !bg || ratio(fg, bg) >= MIN_RATIO) return '';
        return ratio([0, 0, 0], bg) >= ratio([255, 255, 255], bg) ? '#000000' : '#ffffff';
    }

    function codeFg(color, raw) {
        const base = opaque(color('editor-background')), editorFg = opaque(color('editor-foreground'));
        const fg = color('textPreformat-foreground'), code = color('textCodeBlock-background');
        if (!base || !editorFg || !fg || !code) return '';
        const bg = over(code, base);
        const now = ratio(over(fg, bg), bg);
        return now < MIN_RATIO && ratio(editorFg, bg) > now ? raw('editor-foreground') : '';
    }

    function apply() {
        const root = document.documentElement;
        const css = getComputedStyle(root);
        const raw = (name) => css.getPropertyValue('--vscode-' + name).trim();
        const color = (name) => parse(raw(name));
        const set = (name, value) => { if (value) root.style.setProperty(name, value); else root.style.removeProperty(name); };
        set('--da-button-fg', buttonFg(color));
        set('--da-code-fg', codeFg(color, raw));
    }

    apply();
    new MutationObserver(apply).observe(document.body, { attributes: true, attributeFilter: ['class', 'data-vscode-theme-id'] });
})();
