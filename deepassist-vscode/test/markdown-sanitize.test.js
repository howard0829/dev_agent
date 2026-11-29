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

// ── 사용자가 보낸 글(renderUser) — 친 글이 화면에서 사라지지 않는다(2026-11-29) ──
const renderUser = (md) => dom.window.GtasMarkdown.renderUser(md);
const shown = (md) => { const d = dom.window.document.createElement('div'); d.innerHTML = renderUser(md); return d; };

test('사용자 글의 꺾쇠는 태그가 아니라 글자다 — C/C++ · 제네릭 · HTML 조각 · 주석', () => {
    for (const src of ['#include <stdio.h>', 'vector<int> v;', 'Map<String, List<int>> m', '<div class="a">hello</div>',
        '고쳐줘:\n<div>\n  <p>x</p>\n</div>\n끝', '<!-- 주석 -->', 'a < b && c > d', '<script>alert(1)</script>', '<img src=x onerror=alert(1)>']) {
        const d = shown(src);
        const want = src.replace(/\s+/g, '');
        assert.strictEqual(d.textContent.replace(/\s+/g, ''), want, `사라졌다: ${src} → ${d.innerHTML}`);
    }
});
test('사용자 글의 HTML은 요소가 되지 않는다(내부 클래스 · 스크립트 · 이미지)', () => {
    const d = shown('<div class="steer-seg">x</div> <script>1</script> <img src=x onerror=1> <input type="password"> <span class="approval-card">y</span>');
    assert.strictEqual(d.querySelector('.steer-seg, script, img, input, .approval-card, span, div'), null, d.innerHTML);
});
test('사용자 글의 마크다운 서식은 그대로다 — 코드 블록 안의 꺾쇠도 한 번만 이스케이프한다', () => {
    const d = shown('**굵게** `a<b>`\n\n```c\n#include <stdio.h>\n```\n\n- 하나\n- 둘\n\nhttps://example.com/a');
    assert.strictEqual(d.querySelector('strong').textContent, '굵게');
    assert.strictEqual(d.querySelector('p code').textContent, 'a<b>');
    assert.strictEqual(d.querySelector('pre code').textContent.trim(), '#include <stdio.h>');
    assert.strictEqual(d.querySelectorAll('li').length, 2);
    assert.strictEqual(d.querySelector('a').getAttribute('href'), 'https://example.com/a');
    assert.strictEqual(shown('[x](javascript:alert(1))').querySelector('a[href]'), null);
});
test('답변의 렌더는 바뀌지 않는다 — renderUser의 설정이 새어 나오지 않는다', () => {
    renderUser('<b>x</b>');
    assert.match(render('a<br>b'), /<br>/);
    assert.doesNotMatch(render('<script>1</script>ok'), /script/);
});

// ── 답변(render) — 모르는 태그는 글자다(v1.4.2). 아는 태그 · 추론 태그의 처리는 종전과 같다 ──
const text = (md) => { const d = dom.window.document.createElement('div'); d.innerHTML = dom.window.GtasMarkdown.render(md); return d; };
const squash = (s) => s.replace(/\s+/g, '');

test('답변의 제네릭 · 템플릿 · 헤더 · 자리표시자가 백틱 없이도 사라지지 않는다', () => {
    for (const src of ['반환형은 vector<int> 입니다', 'Map<String, List<Foo>> 를 쓰세요', 'std::map<std::string, std::vector<double>> m',
        '<T> 는 제네릭이고 </T> 는 아니다', 'template<typename T> struct S', '#include <map>\n#include <set>\n#include <vector>',
        'Dictionary<string, object> d', 'List<Button> 과 Optional<Data>', '경로는 <워크스페이스>/src 또는 <workspace>/src', 'git checkout <branch-name>',
        'Promise<void> 를 돌려준다', '<T>\n\n다음 문단', 'ws://<서버-IP>:8000', 'a < b, c > d, x << 2']) {
        assert.strictEqual(squash(text(src).textContent), squash(src), `사라졌다: ${src} → ${text(src).innerHTML}`);
    }
});
test('추론 태그는 종전대로 태그만 지우고 내용은 남긴다', () => {
    for (const src of ['<think>속으로</think>\n\n답', '앞 <think>속으로</think> 뒤', '<thinking>속으로</thinking>', '<THINK>속으로</THINK>']) {
        const t = text(src).textContent;
        assert.match(t, /속으로/); assert.doesNotMatch(t, /think/i, src);
    }
});
test('답변이 쓰는 HTML은 종전대로 그려지거나 태그만 지워진다', () => {
    assert.strictEqual(text('a<br>b').querySelectorAll('br').length, 1);
    assert.strictEqual(text('a<BR>b').querySelectorAll('br').length, 1);
    assert.strictEqual(text('| a |\n|---|\n| x<br>y |').querySelectorAll('td br').length, 1);
    assert.strictEqual(squash(text('<details><summary>제목</summary>본문</details>').textContent), '제목본문');
    assert.strictEqual(squash(text('H<sub>2</sub>O · x<sup>2</sup> · <b>굵게</b> · <kbd>Ctrl</kbd>').textContent), 'H2O·x2·굵게·Ctrl');
    assert.strictEqual(text('<!-- 주석 -->보임').textContent.trim(), '보임');
    assert.strictEqual(text('<https://example.com>').querySelector('a').getAttribute('href'), 'https://example.com');
    assert.strictEqual(text('<a@b.com>').querySelector('a').getAttribute('href'), 'mailto:a@b.com');
});
test('위험한 요소는 어떤 대소문자로도 요소가 되지 않는다 — 글자가 되거나 지워진다', () => {
    for (const src of ['<script>alert(1)</script>', '<ScRiPt>alert(1)</ScRiPt>', '<SCRIPT SRC=//x></SCRIPT>', '<img src=x onerror=alert(1)>', '<IMG SRC=x ONERROR=alert(1)>',
        '<iframe src="//x"></iframe>', '<svg onload=alert(1)><path d="M0 0"/></svg>', '<object data="x"></object>', '<map name="m"><area href="javascript:1"></map>',
        '<form action="//x"><input type="password"><button>확인</button></form>', '<style>*{display:none}</style>', '<base href="//x">', '<x onclick=alert(1)>y</x>',
        '<a href="javascript:alert(1)">z</a>', '<math><mtext><img src=x onerror=1></mtext></math>', '<T onmouseover=alert(1)>', '<int><script>alert(1)</script></int>',
        '<foo\n<script>alert(1)</script>', '<T>\n<script>alert(1)</script>\n</T>', '`<x>` <T> <img src=x onerror=alert(1)>']) {
        const d = text(src);
        assert.strictEqual(d.querySelector('script, img, iframe, svg, object, embed, map, area, form, input, button, style, base, math, link, meta, x, t, int, foo'), null, `${src} → ${d.innerHTML}`);
        for (const el of d.querySelectorAll('*')) {
            for (const a of el.attributes) assert.ok(!/^on/i.test(a.name) && !/^\s*javascript:/i.test(a.value), `${src} → ${d.innerHTML}`);
        }
    }
});
test('글자로 둔 태그는 이스케이프된다 — 다시 읽어도 요소가 되지 않는다', () => {
    const html = dom.window.GtasMarkdown.render('vector<int> 와 <T onclick="x">');
    assert.match(html, /vector&lt;int&gt;/);
    assert.match(html, /&lt;T onclick=/);
});
test('코드 블록 · 인라인 코드 안의 태그는 한 번만 이스케이프한다', () => {
    const d = text('`vector<int>`\n\n```cpp\nstd::map<K, V> m; // <br>\n```');
    assert.strictEqual(d.querySelector('p code').textContent, 'vector<int>');
    assert.strictEqual(d.querySelector('pre code').textContent.trim(), 'std::map<K, V> m; // <br>');
});
