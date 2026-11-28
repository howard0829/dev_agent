/*
 * vsix에 실리는 파일 — **허용 목록만** 실린다. 코드(번들 · webview 스크립트 · 마크업 · 스타일)와 아이콘, 그리고 확장 루트의 README.md
 * (VSCode 확장 뷰의 상세 페이지 원본) 외의 문서는 싣지 않는다(2026-11-28 사용자 요구).
 *
 * 배경: `.vscodeignore`는 빼는 목록이라 새 파일은 기본으로 실린다. 그래서 두 번 새어 나갔다 —
 * 클라 테스트 46개(`test/**`, 2026-11-10 `2b35b28`)와 내부 개발 문서 `CLAUDE.md`(1.2.10 ~ 1.4.0, 2026-11-28 게시 준비에서 발견).
 * 아이콘 원본(`media/*-source.svg`)도 리브랜드 때 이름이 바뀌어 빼는 줄이 옛 이름을 가리키고 있었다.
 * 같은 일이 되풀이되므로 실제 패키저(`vsce ls` — `vsce package`와 같은 규칙)의 목록을 허용 목록과 대조한다.
 *
 * 새 파일을 실어야 하면 아래 ALLOWED에 더한다(무엇을 사용자 PC에 보내는지 리뷰에서 보이게).
 *
 * 실행: npm test  (node --test)
 */
const test = require('node:test');
const assert = require('node:assert');
const path = require('node:path');
const fs = require('node:fs');
const { execFileSync } = require('node:child_process');

const EXT = path.join(__dirname, '..');
const ALLOWED = [
    /^package\.json$/,
    /^README\.md$/,
    /^dist\/extension\.js$/,
    /^media\/deepassist-icon(-running)?\.(svg|png)$/,
    /^webview\/(chat|settings|shared|lib)\/[\w.-]+\.(js|html|css)$/,
];
const REQUIRED = ['package.json', 'dist/extension.js', 'webview/chat/index.html', 'webview/chat/main.js', 'webview/chat/history.js', 'media/deepassist-icon.png'];

test('vsce가 싣는 파일은 허용 목록 안에 있다', () => {
    const bin = path.join(EXT, 'node_modules', '.bin', process.platform === 'win32' ? 'vsce.cmd' : 'vsce');
    const out = execFileSync(bin, ['ls'], { cwd: EXT, encoding: 'utf8', shell: process.platform === 'win32' });
    const files = out.split(/\r?\n/).map((l) => l.trim()).filter(Boolean).map((f) => f.replace(/\\/g, '/'));
    const stray = files.filter((f) => !ALLOWED.some((re) => re.test(f)));
    assert.deepStrictEqual(stray, [], `허용 목록 밖의 파일이 vsix에 실린다 — .vscodeignore에 더하거나 ALLOWED에 올릴 것`);
    const docs = files.filter((f) => f !== 'README.md'
        && (/\.(md|markdown|txt|rst|pdf|docx?)$/i.test(f) || /(^|\/)(LICENSE|CHANGELOG|README)[^/]*$/i.test(f)));
    assert.deepStrictEqual(docs, [], '코드 외 문서가 vsix에 실린다');
    for (const f of REQUIRED.filter((r) => fs.existsSync(path.join(EXT, r)))) {
        assert.ok(files.includes(f), `${f}가 빠졌다`);
    }
});
