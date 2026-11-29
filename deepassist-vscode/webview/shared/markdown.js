/*
 * 마크다운 → HTML 변환 래퍼.
 * marked로 파싱 후 DOMPurify로 sanitize. LLM 응답의 prompt-injection 방어.
 */

(function () {
    'use strict';

    /**
     * 답변에서 **HTML로 읽는** 태그 이름. 여기 없는 이름(`vector<int>` · `<T>` · `<branch-name>`)은 태그가 아니라 글자다.
     *
     * 예전에는 모든 `<이름>`을 태그로 읽고 sanitize가 지워, 백틱 없는 제네릭 · 템플릿 · 자리표시자가 답변에서 사라졌다(`vector<int>` → `vector`,
     * 2026-11-29). 글자로 두는 것은 이스케이프되므로 안전하고, 태그로 읽은 것은 종전대로 DOMPurify가 거른다.
     * - 추론 태그(`think` · `thinking`)는 종전대로 태그만 지우고 내용은 남긴다. 채널 분리는 서버 몫이다(`deepassist/reasoning.py` `_OPEN_TAGS`와 같은 이름).
     * - 코드와 이름이 겹치고 답변이 HTML로 쓸 일이 없는 요소(`map` · `object` · `data` …)는 **속성이 없으면** 글자다(`#include <map>`).
     */
    const HTML_TAGS = new Set((
        'p br strong em del ul ol li blockquote code pre a h1 h2 h3 h4 h5 h6 table thead tbody tr th td hr span div input '
        + 'b i u s small big sub sup kbd mark samp cite abbr acronym ins q dfn font center tt strike wbr address bdi bdo ruby rt rp '
        + 'details summary img picture figure figcaption section article header footer nav main aside dl dt dd caption colgroup col tfoot '
        + 'html head body title meta link style script noscript template iframe frame frameset embed applet form fieldset legend label '
        + 'button select option optgroup textarea datalist meter progress dialog canvas audio video svg math marquee blink '
        + 'think thinking').split(' '));
    const CODE_LIKE_TAGS = new Set('map object data time var param output base area track source slot menu search'.split(' '));

    /** 이 자리의 `<이름`이 태그가 아니라 글자인가. 대문자로 시작하는 이름(`<T>` · `List<Button>`)은 코드다 — 전부 대문자인 HTML(`<BR>`)만 예외. */
    function isPlainText(src) {
        const m = /^<\/?([A-Za-z][\w:.-]*)([^>]?)/.exec(src);
        if (!m) return false;
        const name = m[1], lower = name.toLowerCase();
        if (CODE_LIKE_TAGS.has(lower)) return m[2] === '';
        if (!HTML_TAGS.has(lower)) return true;
        return name !== lower && !(name.length > 1 && name === name.toUpperCase());
    }

    function configure() {
        if (typeof marked !== 'undefined' && marked.use) {
            marked.use({
                gfm: true,
                breaks: true,
                async: false,
                tokenizer: {
                    html(src) { return isPlainText(src.trimStart()) ? undefined : false; },
                    tag(src) { return isPlainText(src) ? undefined : false; },
                },
            });
        }
        if (typeof DOMPurify !== 'undefined' && DOMPurify.addHook) {
            DOMPurify.addHook('uponSanitizeElement', (node, data) => {
                if (data.tagName !== 'input') return;
                const type = (node.getAttribute && node.getAttribute('type') || '').trim().toLowerCase();
                if (type !== 'checkbox') {
                    node.remove();
                    return;
                }
                node.setAttribute('disabled', '');
            });
        }
    }
    configure();

    /**
     * 사용자가 친 글 전용 파서 — 원시 HTML을 태그로 읽지 않고 **글자로 둔다**(블록 `html` · 인라인 `tag` 토큰을 만들지 않는다).
     * `<stdio.h>` · `vector<int>` · `<div>`가 말풍선에서 사라졌다(서버에는 원문이 갔다, 2026-11-29). 나머지 마크다운과 sanitize는 답변과 같다.
     * 인스턴스를 따로 두는 이유: `marked.use`는 전역이라 답변의 렌더까지 바뀐다.
     */
    const userMarked = typeof marked !== 'undefined' && marked.Marked
        ? new marked.Marked({ gfm: true, breaks: true, async: false, tokenizer: { html() { return undefined; }, tag() { return undefined; } } })
        : null;

    function renderUser(text) {
        if (!userMarked) return render(escapeHtml(text || ''));
        return render(text, userMarked);
    }

    /**
     * 마크다운 텍스트를 안전한 HTML로 변환.
     * @param {string} text
     * @returns {string} sanitized HTML
     */
    function render(text, parser) {
        if (!text) return '';
        let html;
        try {
            const p = parser || (typeof marked !== 'undefined' ? marked : null);
            html = (p && p.parse)
                ? p.parse(String(text))
                : escapeHtml(String(text));
        } catch (e) {
            html = escapeHtml(String(text));
        }
        if (typeof DOMPurify !== 'undefined') {
            return DOMPurify.sanitize(html, {
                ALLOWED_TAGS: [
                    'p', 'br', 'strong', 'em', 'del', 'ul', 'ol', 'li',
                    'blockquote', 'code', 'pre', 'a', 'h1', 'h2', 'h3',
                    'h4', 'h5', 'h6', 'table', 'thead', 'tbody', 'tr',
                    'th', 'td', 'hr', 'span', 'div', 'input',
                ],
                ALLOWED_ATTR: ['href', 'title', 'class', 'type', 'checked', 'disabled'],
                ALLOWED_URI_REGEXP: /^(?:https?:|mailto:|tel:|#)/i,
                ADD_URI_SAFE_ATTR: ['type', 'checked', 'disabled'],
            });
        }
        return html;
    }

    function escapeHtml(s) {
        return String(s)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }

    window.GtasMarkdown = { render, renderUser, escapeHtml };
})();
