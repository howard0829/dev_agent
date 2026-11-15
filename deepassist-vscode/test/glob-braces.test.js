/*
 * 위임 도구 Glob · Grep(include)의 패턴 매칭(src/executor/tool-executor.ts `globToRegex`) — 중괄호 대안 `{a,b}`.
 *
 * 고정하는 계약
 *   · `doublestar/*.{c,h}`(doublestar = 별 둘)는 .c와 .h를 모두 찾는다. 중첩(`{a,{b,c}}`)과 여러 묶음(`{x,y}/*.{c,h}`)도 펼친다.
 *   · 쉼표 없는 중괄호(`{a}`)와 짝 없는 중괄호는 글자 그대로 매칭한다(종전 동작).
 *   · 중괄호 없는 패턴의 결과는 종전과 같다(`**`, `*`, `?`, 파일명만 준 패턴의 자동 확장).
 *   · Grep의 include도 같은 변환을 쓴다.
 *   · 대안의 곱이 상한(64)을 넘으면 펼치지 않는다 — 정규식이 부풀지 않는다.
 *
 * 왜: 모델은 확장자 여러 개를 한 번에 찾을 때 중괄호를 흔히 쓴다. 글자 그대로 매칭하던 때에는 0건이 돌아갔고,
 *   모델은 "그런 파일이 없다"고 단정했다(2026-11-15 실측: 프로젝트 파악 3회 모두 lib/의 .c · .h가 없다고 답했다).
 *
 * 음성 대조(2026-11-15): 수정 전 `globToRegex`로 돌리면 중괄호 단언 4건이 0건으로 실패하고, 종전 동작 단언은 통과한다.
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { loadTs } = require('./helpers/load-ts');

const { mod: X } = loadTs('executor/tool-executor.ts');

const made = [];
test.after(() => { for (const d of made) fs.rmSync(d, { recursive: true, force: true }); });

function workspace() {
    const root = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'glob-')));
    made.push(root);
    const files = {
        'main.asc': 'test A {}\n', 'lib/dcm_ctrl.c': 'int dcm;\n', 'lib/dcm_ctrl.h': 'int dcm;\n', 'lib/io.o': 'ELF',
        'config/pinmap.cfg': 'VDD = DPS1\n', 'x/a.c': 'int x;\n', 'y/b.h': 'int y;\n', 'z/c.c': 'int z;\n',
        'odd/{a}.txt': 'brace\n', 'odd/a.txt': 'plain\n', 'Makefile': 'all:\n',
    };
    for (const [rel, body] of Object.entries(files)) {
        fs.mkdirSync(path.dirname(path.join(root, rel)), { recursive: true });
        fs.writeFileSync(path.join(root, rel), body);
    }
    return root;
}

async function glob(root, pattern) {
    const r = await new X.ToolExecutor(root).execute({ id: 't', tool_name: 'Glob', arguments: { pattern, limit: 1000 } });
    return r.output.split('\n').filter((l) => l.startsWith(root)).map((l) => path.relative(root, l).split(path.sep).join('/')).sort();
}

test('중괄호 대안 — 확장자 여러 개', async () => {
    const root = workspace();
    assert.deepStrictEqual(await glob(root, '**/*.{c,h}'), ['lib/dcm_ctrl.c', 'lib/dcm_ctrl.h', 'x/a.c', 'y/b.h', 'z/c.c']);
    assert.deepStrictEqual(await glob(root, '*.{c,h,cfg}'), ['config/pinmap.cfg', 'lib/dcm_ctrl.c', 'lib/dcm_ctrl.h', 'x/a.c', 'y/b.h', 'z/c.c'],
                           '파일명만 준 패턴은 대안마다 자동 확장된다');
});

test('중괄호 대안 — 여러 묶음 · 중첩', async () => {
    const root = workspace();
    assert.deepStrictEqual(await glob(root, '{x,y}/*.{c,h}'), ['x/a.c', 'y/b.h']);
    assert.deepStrictEqual(await glob(root, '{x,{y,z}}/*'), ['x/a.c', 'y/b.h', 'z/c.c']);
});

test('쉼표 없는 중괄호 · 짝 없는 중괄호는 글자 그대로', async () => {
    const root = workspace();
    assert.deepStrictEqual(await glob(root, 'odd/{a}.txt'), ['odd/{a}.txt']);
    assert.deepStrictEqual(await glob(root, 'odd/{a.txt'), []);
    assert.deepStrictEqual(await glob(root, 'odd/a}.txt'), []);
});

test('중괄호 없는 패턴은 종전과 같다', async () => {
    const root = workspace();
    assert.deepStrictEqual(await glob(root, '**/*.asc'), ['main.asc']);
    assert.deepStrictEqual(await glob(root, '*.c'), ['lib/dcm_ctrl.c', 'x/a.c', 'z/c.c']);
    assert.deepStrictEqual(await glob(root, 'lib/dcm_ctrl.?'), ['lib/dcm_ctrl.c', 'lib/dcm_ctrl.h']);
    assert.deepStrictEqual(await glob(root, '**/Makefile'), ['Makefile']);
    const none = await new X.ToolExecutor(root).execute({ id: 't', tool_name: 'Glob', arguments: { pattern: '**/*.zzz' } });
    assert.match(none.output, /일치하는 파일이 없습니다/);
});

test('Grep의 include도 중괄호를 펼친다', async () => {
    const root = workspace();
    const r = await new X.ToolExecutor(root).execute({ id: 't', tool_name: 'Grep', arguments: { pattern: 'int', include: '**/*.{c,h}' } });
    for (const f of ['dcm_ctrl.c', 'dcm_ctrl.h', 'a.c', 'b.h', 'c.c']) assert.ok(r.output.includes(f), `${f}: ${r.output}`);
});

test('대안의 곱이 상한을 넘으면 펼치지 않는다', async () => {
    const root = workspace();
    const many = Array.from({ length: 9 }, (_, i) => `{a${i},b${i},c${i}}`).join('');
    assert.deepStrictEqual(await glob(root, `x/${many}`), [], '3^9개로 펼치지 않고 글자 그대로 매칭해 0건');
    const ex = new X.ToolExecutor(root);
    assert.strictEqual(ex.expandBraces(many).length, 1);
    assert.strictEqual(ex.expandBraces('{a,b}{c,d}{e,f}').length, 8);
});
