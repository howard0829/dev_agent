/**
 * 내 스킬 명령 · 와처 — 새 스킬 · 가져오기 · 폴더 열기 · 편집 · 삭제(docs/design/skills-ui.html §06 · D8).
 *
 * 같은 동작의 입구가 셋이다: 명령 팔레트(`gtas.newSkill` · `gtas.importSkill` · `gtas.openSkillsFolder`) · 설정 패널의
 * 버튼 · 채팅 `/` 팝업 바닥의 "＋ 새 스킬 만들기". 모두 이 모듈의 함수를 부른다.
 * ⚠ 파일은 `editor-target.showFile(uri, { preview: false })`로만 연다 — `showTextDocument`를 직접 부르면 채팅 탭을 덮는다.
 * ⚠ 서버 연결 없이도 동작한다(D8) — 연결되면 다음 동기화가 보낸다.
 */
import * as path from 'path';
import * as vscode from 'vscode';
import { showFile } from '../util/editor-target';
import { createSkill, deleteSkill, inspectImport, isInsideDir, readSkills, resolveSkillsDir, writeSkill } from './skill-folder';
import { newNameProblem } from './skill-rules';
import { SkillsState } from './skill-sync';

export function skillsDir(): string {
    return resolveSkillsDir(vscode.workspace.getConfiguration('gtas').get<string>('skillsDir', ''));
}

/**
 * 동기화 대상 — 서버 사본이 연결마다라 **모든 세션**의 동기화를 예약한다(multi-session-tabs.html §10 #23). 상한은 제어 세션의 것을 쓴다.
 * `SkillsState` 하나를 그대로 넘겨도 된다(종전).
 */
export type SkillSyncTarget = Pick<SkillsState, 'scheduleSync' | 'currentLimits'>;

export class SkillActions {
    private watcher?: vscode.Disposable;
    private watchedDir = '';

    constructor(private state: SkillSyncTarget, private log: (m: string) => void) {}

    /** 폴더 와처를 (다시) 건다. 폴더가 없으면 걸지 않는다 — 만들 때(새 스킬·가져오기) 다시 부른다. */
    async watch(): Promise<void> {
        const dir = skillsDir();
        if (this.watcher && this.watchedDir === dir) return;
        this.watcher?.dispose();
        this.watcher = undefined;
        this.watchedDir = '';
        try {
            const st = await vscode.workspace.fs.stat(vscode.Uri.file(dir));
            if (!(st.type & vscode.FileType.Directory)) return;
        } catch {
            return;
        }
        const w = vscode.workspace.createFileSystemWatcher(new vscode.RelativePattern(vscode.Uri.file(dir), '**'));
        const kick = () => this.state.scheduleSync();
        const subs = [w, w.onDidCreate(kick), w.onDidChange(kick), w.onDidDelete(kick)];
        this.watcher = new vscode.Disposable(() => subs.forEach((s) => s.dispose()));
        this.watchedDir = dir;
    }

    /** VSCode에서 저장한 파일이 스킬 폴더 안이면 동기화한다(와처가 워크스페이스 밖을 놓치는 환경의 보강 — V11). */
    onSaved(doc: vscode.TextDocument): void {
        if (doc.uri.scheme === 'file' && isInsideDir(skillsDir(), doc.uri.fsPath)) this.state.scheduleSync();
    }

    async newSkill(): Promise<void> {
        const dir = skillsDir();
        const limits = this.state.currentLimits();
        const existing = (await readSkills(dir, limits)).map((s) => s.name);
        const name = await vscode.window.showInputBox({
            title: '새 스킬 (1/2) — 이름',
            prompt: `내 스킬 폴더: ${dir}`,
            placeHolder: '예: pr-summary',
            validateInput: (v) => newNameProblem(v.trim(), existing, limits),
        });
        if (!name) return;
        const description = await vscode.window.showInputBox({
            title: '새 스킬 (2/2) — 한 줄 설명(선택)',
            prompt: '/ 목록에 이름 옆에 보인다',
        });
        if (description === undefined) return;
        let file: string;
        try {
            file = await createSkill(dir, name.trim(), description);
        } catch (e) {
            void vscode.window.showErrorMessage(`DeepAssist: 스킬을 만들지 못했습니다 — ${e instanceof Error ? e.message : String(e)}`);
            return;
        }
        this.log(`새 스킬 ${name} — ${file}`);
        await this.watch();
        this.state.scheduleSync();
        await showFile(vscode.Uri.file(file), { preview: false });
    }

    async importSkill(): Promise<void> {
        const picked = await vscode.window.showOpenDialog({
            canSelectFiles: true, canSelectFolders: true, canSelectMany: false,
            openLabel: '가져오기', title: 'SKILL.md 또는 그것이 든 폴더',
        });
        if (!picked || !picked.length) return;
        const limits = this.state.currentLimits();
        let cand;
        try {
            cand = await inspectImport(picked[0].fsPath, limits);
        } catch (e) {
            void vscode.window.showWarningMessage(`DeepAssist: 가져오지 못했습니다 — ${e instanceof Error ? e.message : String(e)}`);
            return;
        }
        if (cand.reason) {
            void vscode.window.showWarningMessage(`DeepAssist: 가져오지 않았습니다 — ${cand.reason}`);
            return;
        }
        const dir = skillsDir();
        const existing = (await readSkills(dir, limits)).map((s) => s.name);
        if (existing.includes(cand.name)) {
            const ok = await vscode.window.showWarningMessage(
                `내 스킬에 '${cand.name}'이(가) 이미 있습니다. 덮어쓸까요?`, { modal: true }, '덮어쓰기');
            if (ok !== '덮어쓰기') return;
        } else if (existing.length >= limits.maxCount) {
            void vscode.window.showWarningMessage(`DeepAssist: 내 스킬은 ${limits.maxCount}개까지입니다.`);
            return;
        }
        await writeSkill(dir, cand.name, cand.content);
        this.log(`스킬 가져오기 ${cand.name} ← ${picked[0].fsPath}`);
        await this.watch();
        this.state.scheduleSync();
        void vscode.window.showInformationMessage(`DeepAssist: 내 스킬 '${cand.name}'을(를) 가져왔습니다.`);
    }

    async openFolder(): Promise<void> {
        const dir = skillsDir();
        await vscode.workspace.fs.createDirectory(vscode.Uri.file(dir));
        await this.watch();
        if (vscode.env.remoteName) {
            await vscode.commands.executeCommand('vscode.openFolder', vscode.Uri.file(dir), { forceNewWindow: true });
        } else {
            await vscode.commands.executeCommand('revealFileInOS', vscode.Uri.file(dir));
        }
    }

    async editSkill(name: string): Promise<void> {
        await showFile(vscode.Uri.file(path.join(skillsDir(), name, 'SKILL.md')), { preview: false });
    }

    async removeSkill(name: string): Promise<void> {
        const ok = await vscode.window.showWarningMessage(
            `내 스킬 '${name}' 폴더를 지울까요? 되돌릴 수 없습니다.`, { modal: true }, '삭제');
        if (ok !== '삭제') return;
        const reason = await deleteSkill(skillsDir(), name);
        if (reason) {
            void vscode.window.showWarningMessage(`DeepAssist: ${reason}`);
            return;
        }
        this.log(`스킬 삭제 ${name}`);
        this.state.scheduleSync();
    }

    dispose(): void {
        this.watcher?.dispose();
        this.watcher = undefined;
    }
}
