/**
 * 내 스킬 폴더(사용자 PC의 원본) — 읽기 · 템플릿 생성 · 가져오기 · 삭제(docs/design/skills-ui.html §06 · D7 · D8).
 *
 * 폴더는 `gtas.skillsDir`(기본 `~/.deepassist/skills`)의 `<이름>/SKILL.md`다. 원격 개발(Remote-SSH·WSL·컨테이너)에서는
 * 확장 호스트가 원격이라 이 폴더도 원격 홈에 있다(§10 — "사용자 PC"는 확장 호스트가 도는 머신).
 * ⚠ `fs.promises`로만 읽고 쓴다 — 확장 호스트를 막지 않는다. vscode를 import하지 않는다(node에서 테스트한다).
 * ⚠ 삭제는 안전장치를 모두 통과할 때만: 대상이 폴더의 **직접 자식**이고 이름 규칙을 따르며 심볼릭 링크가 아니고 안에
 *   SKILL.md가 있을 것. 애매하면 지우지 않는다.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { NAME_RE, SkillLimits, parseFrontmatter, validateUserSkill } from './skill-rules';

/** 폴더를 훑을 때의 상한 — 개수 상한보다 넉넉하게(넘는 것은 "개수 상한"으로 보인다). */
const SCAN_MAX = 200;

/**
 * 설정값 → 실제 폴더. 비면 `~/.deepassist/skills`, `~`로 시작하면 홈 기준.
 * ⚠ 이 호스트의 절대 경로가 아니면 기본 폴더를 쓴다(`skillsDirProblem`이 이유를 돌려준다) — 상대 경로는 확장 호스트의
 *   cwd에 묶여 뜻이 없고, 원격 창에서는 **로컬 PC의 값이 새어 들어온다**: VSCode(1.137 실측)는 원격 창을 열 때 로컬 사용자
 *   설정을 원격 확장의 스키마가 등록되기 전에 읽어 `machine` 범위로 거르지 못하고, 설정 파일이 다시 바뀌기 전까지 그 값을 준다.
 *   Windows 클라의 `C:\…`가 Linux 원격에서 상대 경로로 해석돼 cwd 아래에 엉뚱한 폴더가 생기는 것을 여기서 막는다.
 */
export function resolveSkillsDir(setting: unknown, home: string = os.homedir(), p: path.PlatformPath = path): string {
    const s = typeof setting === 'string' ? setting.trim() : '';
    const fallback = p.join(home, '.deepassist', 'skills');
    if (!s) return fallback;
    if (s === '~') return home;
    if (s.startsWith('~/') || s.startsWith('~\\')) return p.join(home, s.slice(2));
    return p.isAbsolute(s) ? p.resolve(s) : fallback;
}

/** 설정값을 쓰지 않고 기본 폴더로 간 이유(로그용). 쓰면 null. */
export function skillsDirProblem(setting: unknown, p: path.PlatformPath = path): string | null {
    const s = typeof setting === 'string' ? setting.trim() : '';
    if (!s || s === '~' || s.startsWith('~/') || s.startsWith('~\\') || p.isAbsolute(s)) return null;
    return `gtas.skillsDir(${s})가 이 호스트의 절대 경로가 아니라 기본 폴더(~/.deepassist/skills)를 씁니다`
        + ' — 원격 창이면 로컬 PC의 값이 들어온 것일 수 있습니다(원격 설정에 따로 지정하십시오).';
}

export interface LocalSkill {
    name: string;
    /** SKILL.md 경로. */
    file: string;
    /** 읽은 내용 — 읽지 못했으면 없고 `error`가 있다. */
    content?: string;
    error?: string;
}

/** 폴더의 스킬을 이름순으로 읽는다. 폴더가 없으면 빈 목록. 크기 상한을 넘는 파일은 읽지 않고 사유만 남긴다. */
export async function readSkills(dir: string, limits: SkillLimits): Promise<LocalSkill[]> {
    let entries: fs.Dirent[];
    try {
        entries = await fs.promises.readdir(dir, { withFileTypes: true });
    } catch (e: any) {
        if (e && e.code === 'ENOENT') return [];
        throw e;
    }
    const out: LocalSkill[] = [];
    for (const e of entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))) {
        if (out.length >= SCAN_MAX) break;
        if (e.name.startsWith('.') || !e.isDirectory()) continue;      // 심볼릭 링크는 isDirectory()가 거짓이다
        const file = path.join(dir, e.name, 'SKILL.md');
        let st: fs.Stats;
        try {
            st = await fs.promises.stat(file);
        } catch {
            out.push({ name: e.name, file, error: 'SKILL.md가 없습니다.' });
            continue;
        }
        if (st.size > limits.maxBytes) {
            out.push({ name: e.name, file,
                       error: `SKILL.md가 너무 큽니다(${st.size.toLocaleString('en-US')}B > ${limits.maxBytes.toLocaleString('en-US')}B).` });
            continue;
        }
        try {
            out.push({ name: e.name, file, content: await fs.promises.readFile(file, 'utf8') });
        } catch (err: any) {
            out.push({ name: e.name, file, error: `SKILL.md를 읽지 못했습니다(${err?.code || err}).` });
        }
    }
    return out;
}

/**
 * 새 스킬 템플릿(§06). 허용 키만 쓴다 — 그대로 저장해도 서버 검사를 통과한다.
 * ⚠ `argument-hint` 값은 따옴표로 감싼다 — 맨 `[…]`은 YAML 배열이라 VSCode(1.137 실측)의 SKILL.md 검증이
 *   "must be a string" 오류를 띄운다. 우리 파서는 따옴표 한 겹을 벗기므로 표시는 같다.
 */
export function template(name: string, description: string): string {
    const desc = description.replace(/[\r\n]+/g, ' ').trim() || '이 스킬이 하는 일을 한 줄로 — / 목록에 보인다';
    return [
        '---',
        `name: ${name}`,
        `description: ${desc}`,
        'argument-hint: "[인자 설명]"',
        'disable-model-invocation: true',
        '---',
        '# 이 스킬이 할 일을 적는다. 칩 뒤에 입력한 내용은 $ARGUMENTS 로 들어온다.',
        '# 허용 키: name · description · argument-hint · disable-model-invocation · user-invocable',
        '# 도구는 위임 도구 이름으로 지시한다(mcp__deepassist__read · grep · glob · bash …). 같은 폴더의 다른 파일은',
        '# 서버에 가지 않는다 — 필요한 내용은 이 파일에 직접 넣는다.',
        '',
        '$ARGUMENTS',
        '',
    ].join('\n');
}

/** `<dir>/<name>/SKILL.md`를 템플릿으로 만든다. 폴더가 없으면 만든다. 이미 있으면 던진다. 반환: 파일 경로. */
export async function createSkill(dir: string, name: string, description: string): Promise<string> {
    if (!NAME_RE.test(name)) throw new Error('스킬 이름 형식이 맞지 않습니다');
    const sdir = path.join(dir, name);
    await fs.promises.mkdir(dir, { recursive: true });
    await fs.promises.mkdir(sdir);                                     // 이미 있으면 EEXIST
    const file = path.join(sdir, 'SKILL.md');
    await fs.promises.writeFile(file, template(name, description), { encoding: 'utf8', flag: 'wx' });
    return file;
}

export interface ImportCandidate {
    name: string;
    content: string;
    /** 가져오면 안 되는 사유(서버와 같은 규칙) — 있으면 복사하지 않는다. */
    reason: string | null;
}

/**
 * 가져올 대상(SKILL.md 파일 또는 그것을 담은 폴더)을 미리 검사한다. 이름은 폴더 이름(파일이면 frontmatter name,
 * 없으면 상위 폴더 이름). 폴더째 고르더라도 SKILL.md 한 파일만 가져온다(서버가 받는 것도 그 하나다).
 */
export async function inspectImport(src: string, limits: SkillLimits): Promise<ImportCandidate> {
    const st = await fs.promises.stat(src);
    const file = st.isDirectory() ? path.join(src, 'SKILL.md') : src;
    let content: string;
    try {
        const fst = await fs.promises.stat(file);
        if (fst.size > limits.maxBytes * 4) {
            return { name: '', content: '', reason: `파일이 너무 큽니다(${fst.size.toLocaleString('en-US')}B).` };
        }
        content = await fs.promises.readFile(file, 'utf8');
    } catch {
        return { name: '', content: '', reason: st.isDirectory() ? '그 폴더에 SKILL.md가 없습니다.' : '파일을 읽지 못했습니다.' };
    }
    const fmName = (parseFrontmatter(content)?.fm.name || '').trim();
    const name = st.isDirectory() ? path.basename(path.resolve(src)) : (fmName || path.basename(path.dirname(path.resolve(src))));
    return { name, content, reason: validateUserSkill(name, content, limits) };
}

/** 검사를 통과한 내용을 `<dir>/<name>/SKILL.md`로 쓴다(있으면 덮어쓴다 — 확인은 호출자가 받는다). */
export async function writeSkill(dir: string, name: string, content: string): Promise<string> {
    if (!NAME_RE.test(name)) throw new Error('스킬 이름 형식이 맞지 않습니다');
    const sdir = path.join(dir, name);
    await fs.promises.mkdir(sdir, { recursive: true });
    const file = path.join(sdir, 'SKILL.md');
    await fs.promises.writeFile(file, content, 'utf8');
    return file;
}

/** `<dir>/<name>`를 지운다. 안전장치를 하나라도 못 넘으면 지우지 않고 사유를 돌려준다. 지웠으면 null. */
/**
 * `file`이 `dir` 아래에 있는가. ⚠ 문자열 접두 비교를 쓰지 말 것 — Windows에서 VSCode `Uri.fsPath`는 드라이브 문자를
 * 소문자(`c:\…`)로 주고 `os.homedir()`는 대문자(`C:\…`)로 준다. `path.win32.relative`는 대소문자를 무시해 비교한다.
 */
export function isInsideDir(dir: string, file: string, p: path.PlatformPath = path): boolean {
    const rel = p.relative(p.resolve(dir), p.resolve(file));
    return !!rel && rel !== '..' && !rel.startsWith('..' + p.sep) && !p.isAbsolute(rel);
}

export async function deleteSkill(dir: string, name: string): Promise<string | null> {
    if (typeof name !== 'string' || !NAME_RE.test(name)) return '스킬 이름 형식이 아니라 지우지 않았습니다.';
    const base = path.resolve(dir);
    const target = path.resolve(base, name);
    if (path.dirname(target) !== base) return '스킬 폴더의 직접 자식이 아니라 지우지 않았습니다.';
    let st: fs.Stats;
    try {
        st = await fs.promises.lstat(target);
    } catch {
        return '이미 없습니다.';
    }
    if (st.isSymbolicLink() || !st.isDirectory()) return '폴더가 아니거나 링크라 지우지 않았습니다.';
    try {
        await fs.promises.access(path.join(target, 'SKILL.md'));
    } catch {
        return '안에 SKILL.md가 없어 지우지 않았습니다.';
    }
    await fs.promises.rm(target, { recursive: true });
    return null;
}
