/*
 * 내 스킬 폴더(src/skills/skill-folder.ts) — 읽기 · 템플릿 · 가져오기 미리 검사 · 삭제 안전장치.
 * 설계: docs/design/skills-ui.html §06 · D7 · D8
 *
 * 고정하는 계약
 *   · 폴더 해석: 비면 ~/.deepassist/skills, ~는 홈 기준.
 *   · 읽기: 이름순, 점 폴더·파일·심볼릭 링크는 건너뛴다, SKILL.md가 없거나 상한을 넘으면 읽지 않고 사유만 남긴다.
 *   · 템플릿은 그대로 저장해도 규칙을 통과한다(새 스킬이 곧바로 거부되지 않는다).
 *   · 가져오기: 폴더면 SKILL.md 하나만, 규칙에 어긋나면 사유를 돌려 복사하지 않게 한다.
 *   · 삭제: 직접 자식 · 이름 규칙 · 링크 아님 · SKILL.md 있음 — 하나라도 어긋나면 지우지 않는다.
 *
 * 음성 대조(2026-10-11): 안전장치 하나씩 뺀 변이(직접 자식 검사 · 링크 검사 · SKILL.md 검사)에서 해당 단언이 실패한다.
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { loadTs } = require('./helpers/load-ts');

const { mod: F } = loadTs('skills/skill-folder.ts');
const { mod: R } = loadTs('skills/skill-rules.ts');
const LIM = { maxBytes: 4096, maxCount: 50 };

const made = [];
function tmp() { const d = fs.mkdtempSync(path.join(os.tmpdir(), 'skills-')); made.push(d); return d; }
test.after(() => { for (const d of made) fs.rmSync(d, { recursive: true, force: true }); });
function put(dir, name, content) {
    fs.mkdirSync(path.join(dir, name), { recursive: true });
    fs.writeFileSync(path.join(dir, name, 'SKILL.md'), content);
}

test('폴더 해석', () => {
    assert.strictEqual(F.resolveSkillsDir('', '/home/u'), path.join('/home/u', '.deepassist', 'skills'));
    assert.strictEqual(F.resolveSkillsDir('  ', '/home/u'), path.join('/home/u', '.deepassist', 'skills'));
    assert.strictEqual(F.resolveSkillsDir('~/s', '/home/u'), path.join('/home/u', 's'));
    assert.strictEqual(F.resolveSkillsDir('/abs/s', '/home/u'), path.resolve('/abs/s'));
});

test('읽기 — 이름순 · 건너뛰기 · 사유', async () => {
    const d = tmp();
    put(d, 'b', '---\nname: b\n---\n');
    put(d, 'a', '---\nname: a\n---\n');
    put(d, 'huge', 'x'.repeat(5000));
    fs.mkdirSync(path.join(d, 'empty'));
    fs.mkdirSync(path.join(d, '.hidden'));
    fs.writeFileSync(path.join(d, 'loose.md'), 'x');
    fs.symlinkSync(path.join(d, 'a'), path.join(d, 'link'));
    const got = await F.readSkills(d, LIM);
    assert.deepStrictEqual(got.map((s) => s.name), ['a', 'b', 'empty', 'huge']);
    assert.match(got.find((s) => s.name === 'empty').error, /SKILL.md가 없습니다/);
    assert.match(got.find((s) => s.name === 'huge').error, /너무 큽니다/);
    assert.strictEqual(got.find((s) => s.name === 'huge').content, undefined);
    assert.deepStrictEqual(await F.readSkills(path.join(d, 'missing'), LIM), []);
});

test('새 스킬 — 템플릿이 규칙을 통과하고, 같은 이름은 덮어쓰지 않는다', async () => {
    const d = path.join(tmp(), 'not-yet');
    const file = await F.createSkill(d, 'pr-summary', '현재 브랜치 요약\n두 줄');
    const content = fs.readFileSync(file, 'utf8');
    assert.strictEqual(R.validateUserSkill('pr-summary', content, R.DEFAULT_LIMITS), null);
    assert.strictEqual(R.describe(content).description, '현재 브랜치 요약 두 줄');
    await assert.rejects(F.createSkill(d, 'pr-summary', ''));
    await assert.rejects(F.createSkill(d, '../x', ''));
});

test('가져오기 미리 검사 — 폴더 · 파일 · 거부 사유', async () => {
    const src = tmp();
    put(src, 'from-dir', '---\nname: from-dir\ndescription: d\n---\n');
    let c = await F.inspectImport(path.join(src, 'from-dir'), LIM);
    assert.deepStrictEqual([c.name, c.reason], ['from-dir', null]);
    fs.writeFileSync(path.join(src, 'note.md'), '---\nname: by-fm\n---\n');
    c = await F.inspectImport(path.join(src, 'note.md'), LIM);
    assert.deepStrictEqual([c.name, c.reason], ['by-fm', null]);
    put(src, 'bad', '---\nname: bad\nmodel: x\n---\n');
    c = await F.inspectImport(path.join(src, 'bad'), LIM);
    assert.strictEqual(c.reason, '허용되지 않는 frontmatter 키: model');
    fs.mkdirSync(path.join(src, 'nofile'));
    assert.match((await F.inspectImport(path.join(src, 'nofile'), LIM)).reason, /SKILL.md가 없습니다/);
    const dest = tmp();
    await F.writeSkill(dest, 'from-dir', 'x');
    assert.strictEqual(fs.readFileSync(path.join(dest, 'from-dir', 'SKILL.md'), 'utf8'), 'x');
});

test('삭제 안전장치 — 애매하면 지우지 않는다', async () => {
    const d = tmp();
    put(d, 'ok', 'x');
    fs.mkdirSync(path.join(d, 'nofile'));
    const outside = tmp();
    put(outside, 'victim', 'x');
    fs.symlinkSync(path.join(outside, 'victim'), path.join(d, 'linked'));
    assert.match(await F.deleteSkill(d, '../victim'), /형식/);
    assert.match(await F.deleteSkill(d, 'linked'), /링크/);
    assert.ok(fs.existsSync(path.join(outside, 'victim', 'SKILL.md')));
    assert.match(await F.deleteSkill(d, 'nofile'), /SKILL.md가 없어/);
    assert.match(await F.deleteSkill(d, 'gone'), /이미 없습니다/);
    assert.strictEqual(await F.deleteSkill(d, 'ok'), null);
    assert.ok(!fs.existsSync(path.join(d, 'ok')));
});

test('폴더 안 판정 — Windows 드라이브 문자 대소문자 · 형제 접두 · 상위 이동', () => {
    const w = path.win32;
    // VSCode Uri.fsPath는 드라이브 문자를 소문자로 준다(vscode-uri 실측: file:///C:/… → c:\…). 홈은 대문자.
    assert.strictEqual(F.isInsideDir('C:\\Users\\kim\\.deepassist\\skills', 'c:\\Users\\kim\\.deepassist\\skills\\pr\\SKILL.md', w), true);
    assert.strictEqual(F.isInsideDir('C:\\Users\\Kim\\.deepassist\\skills', 'c:\\users\\kim\\.deepassist\\skills\\pr\\SKILL.md', w), true);
    assert.strictEqual(F.isInsideDir('C:\\s', 'C:\\s-other\\pr\\SKILL.md', w), false);
    assert.strictEqual(F.isInsideDir('C:\\s', 'D:\\s\\pr\\SKILL.md', w), false);
    assert.strictEqual(F.isInsideDir('C:\\s', 'C:\\s', w), false);
    const p = path.posix;
    assert.strictEqual(F.isInsideDir('/home/u/s', '/home/u/s/pr/SKILL.md', p), true);
    assert.strictEqual(F.isInsideDir('/home/u/s', '/home/u/s-x/pr/SKILL.md', p), false);
    assert.strictEqual(F.isInsideDir('/home/u/s', '/home/u/s/../x/SKILL.md', p), false);
    assert.strictEqual(F.isInsideDir('/home/u/s', '/home/u/s/..x/SKILL.md', p), true);   // '..x'는 상위가 아니다
});

test('템플릿의 argument-hint는 YAML 문자열이다 — 맨 […]은 배열이라 VSCode가 오류로 표시한다', () => {
    const t = F.template('pr', '설명');
    assert.match(t, /^argument-hint: "[^"]*"$/m);
    assert.strictEqual(R.describe(t).argumentHint, '[인자 설명]');   // 따옴표 한 겹을 벗겨 보인다
    assert.strictEqual(R.validateUserSkill('pr', t, R.DEFAULT_LIMITS), null);
});

test('폴더 해석 — 이 호스트의 절대 경로가 아니면 기본 폴더(원격 창에 새어 든 로컬 값 · 상대 경로)', () => {
    const p = path.posix;
    // Windows 클라의 값이 Linux 원격 확장 호스트에 들어왔다 — 상대 경로로 해석해 cwd 아래에 폴더를 만들면 안 된다
    assert.strictEqual(F.resolveSkillsDir('C:\\Users\\kim\\skills', '/home/u', p), '/home/u/.deepassist/skills');
    assert.strictEqual(F.resolveSkillsDir('skills', '/home/u', p), '/home/u/.deepassist/skills');
    assert.match(F.skillsDirProblem('C:\\Users\\kim\\skills', p), /절대 경로가 아니라/);
    assert.strictEqual(F.skillsDirProblem('/srv/s', p), null);
    assert.strictEqual(F.skillsDirProblem('~/s', p), null);
    assert.strictEqual(F.skillsDirProblem('', p), null);
    const w = path.win32;
    assert.strictEqual(F.resolveSkillsDir('C:\\Users\\kim\\skills', 'C:\\Users\\kim', w), 'C:\\Users\\kim\\skills');
    assert.strictEqual(F.resolveSkillsDir('~\\s', 'C:\\Users\\kim', w), 'C:\\Users\\kim\\s');
    assert.strictEqual(F.skillsDirProblem('C:\\Users\\kim\\skills', w), null);
});
