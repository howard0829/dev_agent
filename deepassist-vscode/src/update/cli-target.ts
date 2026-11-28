/**
 * CLI 설치의 대상 — **지금 이 창이 쓰는** 확장 폴더 · 사용자 데이터 폴더 · 프로필.
 *
 * `code --install-extension <vsix> --force`만 주면 CLI는 기본 위치(`~/.vscode/extensions` · 기본 프로필)에 깐다.
 * 확장 호스트가 띄운 CLI는 지금 도는 창의 `--extensions-dir` · `--user-data-dir` · `--profile`을 물려받지 않는다.
 * 그래서 확장 폴더를 바꿔 쓰는 창과 기본이 아닌 프로필의 창은 "설치 완료" 뒤에도 구버전이었고, 재접속마다 같은 알림이
 * 되풀이됐다(2026-11-28 실제 VSCode 1.148 실측 — `tools/harness/vscode_upgrade_e2e.py --layout extdir|profile`).
 * 경위: `memory/trouble_shootings/vscode-client.md`.
 *
 * 값은 VSCode가 이 확장에 준 경로와 VSCode의 저장소에서 얻는다:
 *   · 확장 폴더 — `context.extensionPath`의 부모(`<확장 폴더>/gtas.deepassist-<버전>`)
 *   · 사용자 데이터 폴더 — `context.globalStorageUri`(`<사용자 데이터>/User/globalStorage/<확장 id>`).
 *     ⚠ 이 경로에는 프로필이 없다 — 1.148에서 기본이 아닌 프로필의 창도 같은 경로를 받았다(2026-11-28 실측. 처음에는
 *     `User/profiles/<id>/globalStorage`를 가정했다가 실제 VSCode에서 빗나갔다).
 *   · 프로필 — VSCode가 워크스페이스마다 기록한 프로필 연결 `<사용자 데이터>/User/globalStorage/storage.json`의
 *     `profileAssociations.workspaces[<워크스페이스 URI>]`(값은 프로필 id, 기본 프로필은 `__default__profile__`)와
 *     id → 이름의 짝 `userDataProfiles`(`[{location: id, name}]`). CLI의 `--profile`은 이름을 받는다.
 *     ⚠ 검증: VSCode 1.148(Linux)에서 실측한 내부 형식이다 — 공개 API가 아니다. 연결이 있는데 이름을 찾지 못하면 기본 프로필에
 *     깔지 않고 설치 실패로 돌려 수동 경로로 보낸다(거짓 "설치 완료"보다 낫다). 연결이 없으면(빈 창 · 기록 전) 기본 프로필로 본다 —
 *     틀렸다면 다시 로드한 뒤의 확인이 드러낸다.
 *
 * ⚠ 원격(Remote-SSH · WSL · 컨테이너)과 개발 모드는 종전대로 인자를 넣지 않는다 — 원격의 `remote-cli`가 이 인자를 받는지 재지 않았고,
 *   개발 모드의 `extensionPath`는 소스 폴더다. 그 경우가 남기는 거짓 "설치 완료"는 다시 로드한 뒤의 확인(`update-notice.ts`
 *   `checkAppliedAfterReload`)이 드러낸다.
 *
 * `vscode`를 import하지 않는다 — 판정은 순수 함수이고 `test/update-cli-target.test.js`가 플랫폼별 경로로 고정한다.
 */

import * as fsp from 'fs/promises';
import * as path from 'path';

export interface CliTargetInput {
    /** `context.extensionPath`. 비면 판정하지 않는다(종전 동작). */
    extensionPath?: string;
    /** `context.globalStorageUri.fsPath`. */
    globalStoragePath?: string;
    /** 이 창의 워크스페이스 URI(`workspace.workspaceFile` 또는 첫 폴더의 `Uri.toString()`) — 프로필 연결의 키. */
    workspaceKey?: string;
    /** `context.extensionMode === Production`. */
    production: boolean;
    /** `vscode.env.remoteName`. 있으면 원격 창이다. */
    remoteName?: string;
    /** 경로 규칙 — 테스트가 다른 플랫폼의 경로를 넣을 수 있게 받는다. */
    pathApi?: path.PlatformPath;
}

export type CliTarget =
    /** `args`가 비면 종전 인자 그대로다. `note`는 로그용. */
    | { ok: true; args: string[]; note: string }
    /** CLI로 깔면 이 창에 적용되지 않는다 — 깔지 말고 수동 경로로. */
    | { ok: false; reason: string };

const EXT_FOLDER_RE = /^gtas\.deepassist-\d+\.\d+\.\d+/i;
const STORAGE_RE = /^(.*)[\\/]User[\\/]globalStorage[\\/][^\\/]+[\\/]?$/;
const UNSAFE_PROFILE_NAME = /["%\r\n\0]/;
const DEFAULT_PROFILE = '__default__profile__';

/** 이 워크스페이스의 프로필 — 기본(`default`) · 기본이 아닌 프로필(`{id, name}` — 이름을 못 찾으면 `name: null`) · 연결 기록 없음(`null`). */
export type WorkspaceProfile = 'default' | { id: string; name: string | null } | null;
export type WorkspaceProfileReader = (userDataDir: string, workspaceKey: string) => Promise<WorkspaceProfile>;

export const readWorkspaceProfile: WorkspaceProfileReader = async (userDataDir, workspaceKey) => {
    let data: any;
    try {
        data = JSON.parse(await fsp.readFile(path.join(userDataDir, 'User', 'globalStorage', 'storage.json'), 'utf8'));
    } catch {
        return null;
    }
    const id = data?.profileAssociations?.workspaces?.[workspaceKey];
    if (typeof id !== 'string' || !id) return null;
    if (id === DEFAULT_PROFILE) return 'default';
    const list = Array.isArray(data?.userDataProfiles) ? data.userDataProfiles : [];
    const hit = list.find((p: any) => p && p.location === id && typeof p.name === 'string');
    return { id, name: hit ? hit.name : null };
};

/** 이 창에 맞는 CLI 인자를 정한다. */
export async function resolveCliTarget(
    input: CliTargetInput, readProfile: WorkspaceProfileReader = readWorkspaceProfile,
): Promise<CliTarget> {
    const p = input.pathApi || path;
    if (input.remoteName) return { ok: true, args: [], note: `원격 창(${input.remoteName}) — 기본 인자` };
    if (!input.production) return { ok: true, args: [], note: '개발 모드 — 기본 인자' };
    const extPath = input.extensionPath || '';
    if (!extPath || !p.isAbsolute(extPath) || !EXT_FOLDER_RE.test(p.basename(extPath))) {
        return { ok: true, args: [], note: `확장 위치를 알 수 없음(${extPath || '없음'}) — 기본 인자` };
    }
    const args = ['--extensions-dir', p.dirname(extPath)];
    const m = STORAGE_RE.exec(input.globalStoragePath || '');
    if (!m || !p.isAbsolute(m[1])) {
        return { ok: true, args, note: `사용자 데이터 위치를 알 수 없음(${input.globalStoragePath || '없음'}) — 확장 폴더만` };
    }
    const userDataDir = m[1];
    args.push('--user-data-dir', userDataDir);
    if (!input.workspaceKey) return { ok: true, args, note: '워크스페이스 없음 — 기본 프로필로 본다' };
    const prof = await readProfile(userDataDir, input.workspaceKey);
    if (prof === null) return { ok: true, args, note: '프로필 연결 기록 없음 — 기본 프로필로 본다' };
    if (prof === 'default') return { ok: true, args, note: '기본 프로필' };
    if (!prof.name) {
        return { ok: false, reason: `기본이 아닌 프로필(${prof.id})의 이름을 찾지 못해 CLI로 이 프로필에 설치할 수 없습니다` };
    }
    if (UNSAFE_PROFILE_NAME.test(prof.name)) {
        return { ok: false, reason: `프로필 이름(${JSON.stringify(prof.name)})에 명령줄로 넘길 수 없는 글자가 있습니다` };
    }
    args.push('--profile', prof.name);
    return { ok: true, args, note: `프로필 "${prof.name}"` };
}
