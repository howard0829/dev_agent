/*
 * 내 스킬 명령(src/skills/skill-commands.ts) — 새 스킬 · 가져오기 · 삭제 · 폴더 열기가 무엇을 부르고 파일에 무엇을 남기는가.
 * 설계: docs/design/skills-ui.html §06 · D8 · S17
 *
 * ⚠ 스텁 테스트다 — 입력 상자·파일 대화상자·에디터가 실제 VSCode에서 어떻게 보이는지는 여기서 확인되지 않는다
 *   (vscode-stub.js 머리말). 고정하는 것은 "우리가 무엇을 부르는가"와 디스크 결과다.
 *   · 새 스킬: 이름 검사(형식·중복) → 템플릿 파일 → **editor-target.showFile(preview:false)**로 연다(채팅 탭을 덮지 않게) → 동기화 예약.
 *   · 가져오기: 미리 검사에 걸리면 복사하지 않는다 · 같은 이름이면 모달 확인을 받은 뒤에만 덮어쓴다.
 *   · 삭제: 모달 확인을 받은 뒤에만 지운다.
 *   · 폴더 열기: 로컬이면 revealFileInOS, 원격 개발이면 그 폴더를 새 창으로.
 *
 * 음성 대조(2026-10-11): 모듈이 없던 시점에는 번들부터 실패한다. 변이 — 새 스킬을 showTextDocument로 직접 여는 사본에서
 * 첫 테스트가, 덮어쓰기 확인을 건너뛰는 사본에서 가져오기 테스트가 실패한다.
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { loadTs } = require('./helpers/load-ts');

// ⚠ 번들은 로드 시점의 `vscode` 키만 본다(esbuild 네임스페이스 복사) — 스텁에 없는 생성자는 **로드 전에** 붙인다.
require('./helpers/vscode-stub').RelativePattern = class { constructor(base, pattern) { this.base = base; this.pattern = pattern; } };
const { mod, vscode } = loadTs('skills/skill-commands.ts');

const made = [];
test.after(() => { for (const d of made) fs.rmSync(d, { recursive: true, force: true }); });

function setup() {
    vscode.__reset();
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'skcmd-'));
    made.push(dir);
    vscode.__state.config['gtas.skillsDir'] = dir;
    const rec = { inputs: [], shown: [], opened: [], dialogs: [] };
    const inputs = [];
    vscode.window.showInputBox = async (o) => { rec.inputs.push(o); return inputs.shift(); };
    vscode.window.showOpenDialog = async (o) => { rec.dialogs.push(o); return rec.pick; };
    vscode.window.showTextDocument = async (uri, opts) => { rec.shown.push([uri.fsPath, opts]); return {}; };
    vscode.window.tabGroups = { all: [] };
    vscode.workspace.fs.stat = async (uri) => {
        const st = await fs.promises.stat(uri.fsPath);
        return { type: st.isDirectory() ? vscode.FileType.Directory : vscode.FileType.File };
    };
    vscode.workspace.createFileSystemWatcher = () => {
        const none = () => ({ dispose() {} });
        return { onDidCreate: none, onDidChange: none, onDidDelete: none, dispose() {} };
    };
    let syncs = 0;
    const state = { scheduleSync() { syncs += 1; }, currentLimits: () => ({ maxBytes: 4096, maxCount: 50 }) };
    const a = new mod.SkillActions(state, () => {});
    return { a, dir, rec, inputs, syncs: () => syncs };
}

test('새 스킬 — 이름 검사 · 템플릿 · showFile(preview:false)로 연다 · 동기화 예약', async () => {
    const { a, dir, rec, inputs, syncs } = setup();
    fs.mkdirSync(path.join(dir, 'taken'));
    fs.writeFileSync(path.join(dir, 'taken', 'SKILL.md'), '---\n---\n');
    inputs.push('pr-summary', 'PR 요약');
    await a.newSkill();
    assert.match(rec.inputs[0].validateInput('taken'), /이미 있습니다/);
    assert.match(rec.inputs[0].validateInput('Bad'), /소문자/);
    assert.strictEqual(rec.inputs[0].validateInput('ok-name'), null);
    const file = path.join(dir, 'pr-summary', 'SKILL.md');
    assert.match(fs.readFileSync(file, 'utf8'), /description: PR 요약/);
    assert.deepStrictEqual(rec.shown, [[file, { preview: false }]]);
    assert.strictEqual(syncs(), 1);
});

test('새 스킬 — 이름 입력을 취소하면 아무것도 만들지 않는다', async () => {
    const { a, dir, rec, inputs } = setup();
    inputs.push(undefined);
    await a.newSkill();
    assert.deepStrictEqual(fs.readdirSync(dir), []);
    assert.deepStrictEqual(rec.shown, []);
});

test('가져오기 — 규칙 위반은 복사하지 않고, 같은 이름은 확인을 받은 뒤에만 덮어쓴다', async () => {
    const { a, dir, rec } = setup();
    const src = fs.mkdtempSync(path.join(os.tmpdir(), 'src-'));
    made.push(src);
    fs.mkdirSync(path.join(src, 'bad'));
    fs.writeFileSync(path.join(src, 'bad', 'SKILL.md'), '---\nname: bad\nmodel: x\n---\n');
    rec.pick = [vscode.Uri.file(path.join(src, 'bad'))];
    await a.importSkill();
    assert.ok(!fs.existsSync(path.join(dir, 'bad')));
    assert.match(vscode.__state.messages.pop().text, /허용되지 않는 frontmatter 키: model/);

    fs.mkdirSync(path.join(src, 'pr'));
    fs.writeFileSync(path.join(src, 'pr', 'SKILL.md'), '---\nname: pr\n---\n새 내용\n');
    fs.mkdirSync(path.join(dir, 'pr'));
    fs.writeFileSync(path.join(dir, 'pr', 'SKILL.md'), '---\nname: pr\n---\n옛 내용\n');
    rec.pick = [vscode.Uri.file(path.join(src, 'pr'))];
    vscode.__state.picks.push(undefined);                          // 확인 창을 닫았다
    await a.importSkill();
    assert.match(fs.readFileSync(path.join(dir, 'pr', 'SKILL.md'), 'utf8'), /옛 내용/);
    vscode.__state.picks.push('덮어쓰기');
    await a.importSkill();
    assert.match(fs.readFileSync(path.join(dir, 'pr', 'SKILL.md'), 'utf8'), /새 내용/);
    const confirm = vscode.__state.messages.find((m) => m.text.includes('덮어쓸까요'));
    assert.deepStrictEqual(confirm.items[0], { modal: true });
});

test('삭제 — 모달 확인을 받은 뒤에만 지운다', async () => {
    const { a, dir, syncs } = setup();
    fs.mkdirSync(path.join(dir, 'pr'));
    fs.writeFileSync(path.join(dir, 'pr', 'SKILL.md'), 'x');
    vscode.__state.picks.push(undefined);
    await a.removeSkill('pr');
    assert.ok(fs.existsSync(path.join(dir, 'pr')));
    vscode.__state.picks.push('삭제');
    await a.removeSkill('pr');
    assert.ok(!fs.existsSync(path.join(dir, 'pr')));
    assert.strictEqual(syncs(), 1);
});

test('폴더 열기 — 로컬은 revealFileInOS, 원격 개발은 새 창', async () => {
    const { a, dir } = setup();
    vscode.env.remoteName = undefined;
    await a.openFolder();
    assert.deepStrictEqual(vscode.__state.calls.map((c) => [c.command, c.args[0].fsPath]), [['revealFileInOS', dir]]);
    vscode.__state.calls = [];
    vscode.env.remoteName = 'ssh-remote';
    await a.openFolder();
    assert.deepStrictEqual(vscode.__state.calls.map((c) => [c.command, c.args[1]]), [['vscode.openFolder', { forceNewWindow: true }]]);
    vscode.env.remoteName = undefined;
});

test('저장 보강 — 스킬 폴더 안 file 문서만 동기화를 예약한다', () => {
    const { a, dir, syncs } = setup();
    const doc = (fsPath, scheme = 'file') => ({ uri: { scheme, fsPath } });
    a.onSaved(doc(path.join(dir, 'pr', 'SKILL.md')));
    a.onSaved(doc(path.join(dir + '-other', 'pr', 'SKILL.md')));
    a.onSaved(doc(path.join(dir, 'pr', 'SKILL.md'), 'untitled'));
    assert.strictEqual(syncs(), 1);
});
