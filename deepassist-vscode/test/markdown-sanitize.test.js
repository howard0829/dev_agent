/*
 * 마크다운 sanitize 계약 — `webview/shared/markdown.js`.
 *
 * 여기서 도는 것은 **실물 marked + 실물 DOMPurify + 실물 markdown.js**다(다른 테스트는
 * 렌더 배치를 보려고 이 셋을 스텁으로 바꾼다 — 그래서 sanitize 회귀는 그쪽에서 잡히지 않는다).
 *
 * 경위: `ALLOWED_ATTR`에 `type`이 있는데도 체크박스 목록(`- [x]`)이 **넓은 텍스트 입력칸**으로
 * 그려졌다. DOMPurify는 URI-safe로 선언되지 않은 속성의 **값을 `ALLOWED_URI_REGEXP`로 검사**해,
 * 정규식을 좁힌 순간 `type="checkbox"`가 URI가 아니라는 이유로 지워졌기 때문이다.
 *
 * ⚠ 이 파일의 절반은 **보안 단언**이다. `ADD_URI_SAFE_ATTR`은 검사를 **면제**하는 노브라,
 *   되돌리기 어려운 방향으로 넓히기 쉽다. 목록을 늘릴 때는 아래 단언이 모두 살아 있는지
 *   확인할 것 — 특히 `href`는 절대 면제 목록에 넣지 말 것(링크 주소 검사가 통째로 풀린다).
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const path = require('node:path');
const { JSDOM } = require('jsdom');

const ROOT = path.resolve(__dirname, '..');
const dom = new JSDOM('<div></div>', { runScripts: 'outside-only' });
for (const f of ['webview/lib/marked.min.js', 'webview/lib/purify.min.js', 'webview/shared/markdown.js']) {
    dom.window.eval(fs.readFileSync(path.join(ROOT, f), 'utf8'));
}
const render = (md) => dom.window.GtasMarkdown.render(md).replace(/\n/g, '');

test('체크박스 목록은 체크박스로 남는다 (type이 지워지지 않는다)', () => {
    const html = render('- [x] 완료\n- [ ] 미완');
    assert.match(html, /<input[^>]*type="checkbox"/,
        `type이 지워지면 넓은 텍스트 입력칸으로 그려진다 — 실제 출력: ${html}`);
    assert.strictEqual((html.match(/type="checkbox"/g) || []).length, 2);
    assert.match(html, /checked=""/, '체크 상태가 사라지면 [x]와 [ ]를 구분할 수 없다');
});

test('체크박스는 언제나 비활성이다 (사용자가 답변을 조작하지 않는다)', () => {
    const html = render('<input type="checkbox">');
    assert.match(html, /disabled=""/, 'disabled가 강제되지 않았다');
});

/** LLM 응답은 신뢰 대상이 아니다 — "여기에 키를 입력하라"는 미끼를 그리지 않는다. */
test('체크박스가 아닌 입력칸은 통째로 제거된다', () => {
    for (const src of [
        '<input type="password" name="p">',
        '<input type="text" value="API Key">',
        '<form action="https://evil.example"><input type="submit"></form>',
    ]) {
        assert.strictEqual(render(src), '', `입력칸이 남았다: ${src} → ${render(src)}`);
    }
});

test('링크 주소 검사는 그대로다 (URI 면제가 href로 번지지 않았다)', () => {
    const html = render('[a](https://ok.example) [b](javascript:alert(1))');
    assert.match(html, /href="https:\/\/ok\.example"/, '정상 링크가 사라졌다');
    assert.doesNotMatch(html, /javascript:/, 'javascript: 링크가 살아남았다');
});

test('스크립트·이벤트 핸들러는 계속 제거된다', () => {
    assert.strictEqual(render('<script>alert(1)</script>'), '');
    assert.strictEqual(render('<img src=x onerror=alert(1)>'), '');
    assert.doesNotMatch(render('<input type="checkbox" onclick="alert(1)">'), /onclick/);
    assert.doesNotMatch(render('<a href="#x" onmouseover="alert(1)">t</a>'), /onmouseover/);
});
