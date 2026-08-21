/*
 * 마크다운 → HTML 변환 래퍼.
 * marked로 파싱 후 DOMPurify로 sanitize. LLM 응답의 prompt-injection 방어.
 */

(function () {
    'use strict';

    function configure() {
        if (typeof marked !== 'undefined' && marked.use) {
            marked.use({
                gfm: true,
                breaks: true,
                async: false,
            });
        }
        // `input`을 허용하는 이유는 **체크박스 목록 하나뿐**이다 — marked가 `- [x]`를
        // `<input type="checkbox" disabled>`로 낸다. 그 밖의 입력칸은 답변에 있을 이유가
        // 없고, 있으면 "여기에 키를 입력하라"는 식의 미끼가 된다(LLM 응답은 신뢰 대상이
        // 아니다 — 이 파일의 존재 이유). 태그 허용 목록만으로는 종류를 가릴 수 없어
        // 여기서 못 박는다: 체크박스가 아니면 제거하고, 체크박스는 항상 disabled.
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
     * 마크다운 텍스트를 안전한 HTML로 변환.
     * @param {string} text
     * @returns {string} sanitized HTML
     */
    function render(text) {
        if (!text) return '';
        let html;
        try {
            html = (typeof marked !== 'undefined' && marked.parse)
                ? marked.parse(String(text))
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
                // ⚠ `ALLOWED_ATTR`에 넣는 것만으로는 부족하다. DOMPurify는 **URI-safe로
                // 선언되지 않은 속성의 값을 `ALLOWED_URI_REGEXP`로 검사**하므로, 위 정규식을
                // 좁히는 순간 URI가 아닌 값도 함께 걸린다 — `type="checkbox"`가 그렇게 지워져
                // 체크박스 목록(`- [x]`)이 **텍스트 입력칸**으로 그려지고 있었다.
                // (`class`·`title`은 DOMPurify 기본 URI-safe 목록에 있어 살아남았고,
                //  `checked=""`·`disabled=""`는 값이 비어 검사를 건너뛰어 살아남았다 —
                //  그래서 증상이 `type` 하나로만 나타났다.)
                // 여기 적는 것은 "이 속성은 URI가 아니다"라는 선언이다. 링크 주소(`href`)는
                // 여전히 위 정규식으로 검사된다 — 넣지 말 것.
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

    window.GtasMarkdown = { render, escapeHtml };
})();
