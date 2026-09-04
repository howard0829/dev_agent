/**
 * 확장 자동 업데이트 — 2단계(다운로드·검증·설치).
 *
 * 흐름: HTTP GET → sha256·크기 검증 → globalStorage에 저장 →
 * `workbench.extensions.installExtension`(파일 `Uri`) → 리로드 제안(호출부 판단).
 *
 * ⚠ **실패를 삼키지 않는다.** 어느 단계에서 왜 실패했는지 출력 채널과 에러 알림에 그대로
 *   내고, 내려받은 파일은 **지우지 않는다** — 수동 설치(Install from VSIX...)가 남은 경로다.
 *
 * ⚠ **내장 명령은 폐쇄망에서 실패한다 — 실측(2026-08-27).**
 *   `workbench.extensions.installExtension`은 공식 API 문서에 없는 내장 명령이고, 파일 `Uri`를
 *   줘도 **내부적으로 확장 갤러리(`extensionsGallery.serviceUrl`)에 붙는다.** 갤러리가 없는
 *   폐쇄망에서는 `No Servers`로 거부돼 설치가 통째로 실패했다(사용자 신고).
 *   → 그래서 **CLI 폴백**을 둔다: `code --install-extension <vsix> --force`는 vsix를 직접 풀어
 *     설치하므로 갤러리가 필요 없다. 둘 다 실패할 때만 수동 경로를 연다.
 *   경위·교훈: `memory/trouble_shootings/vscode-client.md`
 *
 * 설계: docs/adr/0008-server-hosted-client-update.html
 */

import * as vscode from 'vscode';
import * as crypto from 'crypto';
import * as http from 'http';
import * as https from 'https';
import { URL } from 'url';
import * as fsp from 'fs/promises';
import * as path from 'path';
import { OutputChannelLogger } from '../providers/output-channel';
import { spawnCapture } from '../executor/shell-detector';
import { ClientUpdateInfo } from './version';

/** 응답이 시작되지 않거나 중간에 멎었을 때 포기하는 시간. */
const IDLE_TIMEOUT_MS = 30_000;
/** 리다이렉트 추적 상한. **같은 호스트로만** 따라간다(아래 참조). */
const MAX_REDIRECTS = 3;
/**
 * 내장 설치 명령을 기다리는 상한. 갤러리에 붙으러 갔다가 **응답이 없으면** 사용자는 아무
 * 표시도 없는 침묵을 본다(진행률 알림은 이미 닫힌 뒤다). 넘으면 CLI로 넘어간다.
 */
const BUILTIN_INSTALL_TIMEOUT_MS = 25_000;
/** CLI 설치 상한. Windows의 콜드 스타트를 감안한 값. */
const CLI_INSTALL_TIMEOUT_MS = 30_000;
/** CLI 폴백을 끄는 진단용 노브(값이 `1`이면 끈다). 수동 경로를 확인할 때 쓴다. */
const DISABLE_CLI_ENV = 'DEEPASSIST_UPDATE_DISABLE_CLI';

export type InstallOutcome =
    /** `via` — 어느 경로로 설치됐는가. 폐쇄망 진단에서 이 값이 첫 단서다. */
    | { ok: true; path: string; via: 'command' | 'cli' }
    /**
     * `cliPath` — 찾아낸 `code` CLI의 절대 경로. 수동 설치 안내에 **그대로** 넣기 위한 것이다:
     * PATH에 등록되지 않은 환경(Windows 기본 설치가 그렇다)에서 `code …`를 복붙하면 또 실패한다.
     *
     * `stage` — **어디서** 실패했는가. `download`면 설치는 시도조차 하지 않았다.
     * ⚠ 이 구분이 없으면 호출부가 모든 실패를 "내장 명령과 code CLI 양쪽 모두"로 알리게 되어,
     *   받다가 실패한 것을 보고도 설치 경로를 파게 된다(2026-09-04 실사고).
     */
    | { ok: false; stage: 'download' | 'install'; reason: string;
        path?: string; cliPath?: string; cancelled?: boolean };

export class UpdateInstaller {
    constructor(
        private readonly context: vscode.ExtensionContext,
        private readonly logger: OutputChannelLogger,
    ) {}

    /**
     * 내려받아 검증하고 설치까지 시도한다. 성공하면 창 리로드가 필요한 상태가 된다.
     * 실패해도 파일은 남긴다(`path`) — 사용자가 수동 설치할 수 있어야 한다.
     */
    async run(info: ClientUpdateInfo, url: string): Promise<InstallOutcome> {
        let saved: vscode.Uri;
        try {
            saved = await this.downloadAndVerify(info, url);
        } catch (err: any) {
            if (err?.__cancelled) {
                this.logger.log('업데이트: 사용자가 다운로드를 취소했습니다');
                return { ok: false, stage: 'download', reason: '취소됨', cancelled: true };
            }
            const reason = String(err?.message || err);
            this.logger.log(`⚠️ 업데이트: 다운로드/검증 실패 — ${reason}`);
            return { ok: false, stage: 'download', reason };
        }

        // ① 내장 명령 — 되는 환경에서는 이쪽이 매끄럽다(프로세스를 띄우지 않는다).
        //    VSCode가 확장 폴더에 풀고 "다시 로드하면 교체" 상태로 표시하므로, 지금 실행 중인
        //    확장을 덮어쓰지 않고 이 세션은 그대로 계속 돈다.
        let builtinReason = '';
        try {
            await withTimeout(
                vscode.commands.executeCommand('workbench.extensions.installExtension', saved),
                BUILTIN_INSTALL_TIMEOUT_MS,
                `내장 설치 명령이 ${BUILTIN_INSTALL_TIMEOUT_MS / 1000}초 안에 끝나지 않음`);
            this.logger.log(`업데이트: v${info.version} 설치 완료 — 창을 다시 로드하면 적용됩니다`);
            return { ok: true, path: saved.fsPath, via: 'command' };
        } catch (err: any) {
            builtinReason = String(err?.message || err);
            // 분류는 **로그용 꼬리표**다(위 함수 주석 참조) — 분기는 하지 않는다.
            const kind = classifyBuiltinFailure(builtinReason);
            this.logger.log(
                `업데이트: 내장 설치 명령 실패[${kind}] — ${builtinReason} → CLI로 재시도`);
        }

        // ② CLI 폴백 — 갤러리가 없는 폐쇄망의 정상 경로다.
        //
        // ⚠ **오류 문구로 갈라 태우지 않는다.** 폐쇄망 실패는 `No Servers`로 왔지만, 문구는
        //   VSCode 버전에 따라 바뀌고 이 명령은 문서화되어 있지도 않다. 문자열 매칭은 조용히
        //   낡는다 — 대신 **언제나 CLI를 시도**하고, CLI가 실패하면 **양쪽 사유를 함께** 낸다
        //   (한쪽만 보이면 "CLI만 고치면 되겠네" 같은 오진을 부른다).
        const cli = await this.resolveCodeCli();
        if (!cli) {
            const reason = `${builtinReason} · code CLI를 찾지 못해 폴백 불가`;
            this.logger.log(`⚠️ 업데이트: ${reason}`);
            return { ok: false, stage: 'install', reason, path: saved.fsPath };
        }
        this.logger.log(`업데이트: CLI 사용 — ${cli}`);
        const viaCli = await this.installViaCli(cli, saved.fsPath);
        if (viaCli.ok) {
            this.logger.log(
                `업데이트: v${info.version} CLI 설치 완료 — 창을 다시 로드하면 적용됩니다`);
            return { ok: true, path: saved.fsPath, via: 'cli' };
        }
        const reason = `내장 명령: ${builtinReason} / CLI(${cli}): ${viaCli.reason}`;
        this.logger.log(`⚠️ 업데이트: 설치 실패 — ${reason}`);
        return { ok: false, stage: 'install', reason, path: saved.fsPath, cliPath: cli };
    }

    /**
     * `code --install-extension <vsix> --force` — CLI는 vsix를 **직접 풀어** 설치하므로
     * 갤러리가 필요 없다. 폐쇄망에서 이 경로가 사실상의 정상 경로다.
     *
     * `--force`를 주는 이유: 같은 버전을 다시 깔거나(재시도) 확인된 배포본으로 되돌릴 때
     * 프롬프트 없이 덮어쓰게 하기 위함이다.
     */
    private async installViaCli(cli: string, vsixPath: string): Promise<{ ok: boolean; reason: string }> {
        const spec = buildCliSpawn(process.platform, cli, vsixPath);
        // ⚠ 동기 spawn 금지(확장 호스트 단일 스레드) — 공용 비동기 헬퍼를 쓴다.
        //   타임아웃·SIGKILL·stderr 수집이 그 안에 있다.
        const res = await spawnCapture(
            spec.exe, spec.args, CLI_INSTALL_TIMEOUT_MS,
            // ⚠ 미검증 노브 — 있으면 갤러리 기웃거림을 줄이고, 없어도 동작에 영향이 없어야 한다.
            //   여기에 기대지 말 것(판정은 종료 코드로 한다).
            { env: { ...process.env, VSCODE_CLI_TEST_NO_GALLERY: '1' }, shell: spec.shell });

        if (!res) {
            return { ok: false, reason: `실행 실패 또는 ${CLI_INSTALL_TIMEOUT_MS / 1000}초 초과` };
        }
        const out = `${res.stdout.toString('utf8')}\n${res.stderr.toString('utf8')}`;
        if (res.code === 0) return { ok: true, reason: '' };
        const lastLine = out.split(/\r?\n/).map((l) => l.trim()).filter(Boolean).pop() || '';
        return { ok: false, reason: `exit ${res.code}${lastLine ? ` — ${lastLine}` : ''}` };
    }

    /**
     * `code` CLI의 절대 경로. 못 찾으면 `null`(그러면 수동 경로로 간다).
     *
     * 실행 중인 VSCode 자신의 CLI를 **먼저** 찾는다 — PATH의 `code`는 다른 설치본일 수 있고,
     * 원격(Remote-SSH/WSL)에서는 확장 호스트가 도는 그쪽 CLI라야 한다.
     */
    private async resolveCodeCli(): Promise<string | null> {
        if ((process.env[DISABLE_CLI_ENV] || '').trim() === '1') {
            this.logger.log(`업데이트: ${DISABLE_CLI_ENV}=1 — CLI 폴백을 건너뜁니다`);
            return null;
        }
        const win = process.platform === 'win32';
        const exe = win ? 'code.cmd' : 'code';
        const appRoot = vscode.env.appRoot || '';
        const candidates: string[] = [];
        // ⓪ **지금 실행 중인 VSCode 자신의 위치**에서 파생 — 가장 확실한 출발점이다.
        //    `process.execPath`는 확장 호스트를 띄운 실행 파일(Windows는 `<설치>\Code.exe`,
        //    Linux는 `<설치>/code`)이고, CLI는 그 옆 `bin/`에 있다.
        //    ⚠ 이 후보가 없으면 **Windows 기본 설치에서 폴백이 통째로 죽는다**(2026-08-28 실사고):
        //      appRoot 유추는 원격·포터블·변형 설치에서 빗나가고, VSCode가 PATH에 넣는 것은
        //      설치 루트라 `bin/` 안의 `code.cmd`를 `whichOnPath`가 잡지 못한다
        //      (microsoft/vscode#309316). 두 경로가 함께 빗나가면 남는 길이 없었다.
        //    ⚠ **절대 경로일 때만** 쓴다. `execPath`가 비면 `path.dirname('')`은 `.`이 되고,
        //      후보가 상대 경로(`bin/code`)로 내려가 **확장 호스트의 cwd**(사용자 워크스페이스일
        //      수 있다)에 있는 같은 이름의 스크립트를 실행하게 된다 — 실측으로 재현했다.
        const execPath = process.execPath || '';
        const execDir = path.isAbsolute(execPath) ? path.dirname(execPath) : '';
        if (execDir) {
            candidates.push(path.join(execDir, 'bin', exe));
            candidates.push(path.join(execDir, 'bin', 'remote-cli', exe));
        }
        if (appRoot) {
            // 데스크톱: <설치경로>/resources/app → 두 단계 위의 bin/code
            candidates.push(path.join(appRoot, '..', '..', 'bin', exe));
            // 원격 서버(vscode-server): <server>/bin/remote-cli/code
            candidates.push(path.join(appRoot, 'bin', 'remote-cli', exe));
            candidates.push(path.join(appRoot, 'bin', exe));
        }
        for (const c of candidates) {
            // ⚠ 상대 경로는 여기서 한 번 더 막는다 — 후보를 만드는 쪽이 늘어나도(appRoot 등)
            //   "cwd에 있는 같은 이름의 파일을 실행"이 되살아나지 않게.
            if (path.isAbsolute(c) && await isExecutable(c)) return path.normalize(c);
        }
        const onPath = await whichOnPath(exe);
        if (onPath) return onPath;
        // Windows는 확장자가 여러 개다 — PATHEXT 순서를 존중한다.
        if (win) {
            for (const ext of (process.env.PATHEXT || '.COM;.EXE;.BAT;.CMD').split(';')) {
                const found = await whichOnPath(`code${ext.toLowerCase()}`);
                if (found) return found;
            }
        }
        return null;
    }

    /** 진행률을 보여주며 받아서 무결성을 확인하고 저장한다. 실패하면 던진다. */
    private async downloadAndVerify(info: ClientUpdateInfo, url: string): Promise<vscode.Uri> {
        const dir = this.context.globalStorageUri;
        await vscode.workspace.fs.createDirectory(dir);
        const dest = vscode.Uri.joinPath(dir, info.filename);

        const bytes = await vscode.window.withProgress({
            location: vscode.ProgressLocation.Notification,
            title: `DeepAssist v${info.version} 내려받는 중`,
            cancellable: true,
        }, (progress, token) => fetchBinary(url, info.size, token, (pct, received) => {
            progress.report({
                increment: undefined,
                message: pct >= 0 ? `${pct}%` : `${Math.round(received / 1024)} KB`,
            });
        }));

        // ⚠ 이 검증이 막는 것은 **전송 손상·중간 절단**이지 "서버를 믿어도 되는가"가 아니다.
        //   해시는 그 서버가 준 매니페스트에서 왔다. 신뢰의 근거는 주소가 사용자가 이미 붙어
        //   있는 서버라는 것 하나뿐이고, 그래서 호스트를 매니페스트가 정하지 못하게 했다.
        if (info.size && bytes.length !== info.size) {
            throw new Error(`크기 불일치 — 기대 ${info.size}, 실제 ${bytes.length} bytes`);
        }
        if (info.sha256) {
            const digest = crypto.createHash('sha256').update(bytes).digest('hex');
            if (digest !== info.sha256.toLowerCase()) {
                throw new Error(
                    `sha256 불일치 — 기대 ${info.sha256.slice(0, 12)}…, 실제 ${digest.slice(0, 12)}…`);
            }
        }

        await vscode.workspace.fs.writeFile(dest, bytes);
        this.logger.log(`업데이트: 검증 통과 — ${dest.fsPath} (${bytes.length} bytes)`);
        await this.pruneOldVsix(dir, info.filename);
        return dest;
    }

    /** 예전 버전 vsix를 지운다 — 저장소에 세대별로 쌓이면 어느 것이 최신인지 알 수 없다. */
    private async pruneOldVsix(dir: vscode.Uri, keep: string): Promise<void> {
        try {
            for (const [name, type] of await vscode.workspace.fs.readDirectory(dir)) {
                if (type !== vscode.FileType.File || !name.endsWith('.vsix') || name === keep) continue;
                await vscode.workspace.fs.delete(vscode.Uri.joinPath(dir, name));
                this.logger.log(`업데이트: 이전 파일 정리 ${name}`);
            }
        } catch (err: any) {
            // 정리 실패가 설치를 막을 이유는 없다. 다만 조용히 넘기지는 않는다.
            this.logger.log(`업데이트: 이전 파일 정리 실패(무시) — ${err?.message || err}`);
        }
    }
}

/**
 * 내장 설치 명령이 **왜** 실패했는가 — **로그에만** 쓴다.
 *
 * ⚠ **분기 판정에 쓰지 말 것.** `No Servers` 같은 문구는 VSCode 버전에 따라 바뀌고 이 명령은
 *   문서화되어 있지도 않다. 정책(폴백 여부)을 문구에 걸면 조용히 낡는다 — 폴백은 언제나
 *   시도하고, 이 분류는 "신고 로그만 보고 원인을 좁히기 위한" 꼬리표다.
 */
export function classifyBuiltinFailure(message: string): 'gallery' | 'timeout' | 'command' | 'other' {
    const m = (message || '').toLowerCase();
    if (/no servers|gallery|marketplace|econnrefused|enotfound|getaddrinfo/.test(m)) return 'gallery';
    if (/끝나지 않음|timed? ?out/.test(m)) return 'timeout';
    if (/command .*not found|no such command|unknown command/.test(m)) return 'command';
    return 'other';
}

/** 셸을 거칠 때만 필요한 최소 따옴표. 공백·셸 메타문자가 있으면 감싼다. */
function shellQuote(s: string): string {
    return /[\s&()[\]{}^=;!'+,`~]/.test(s) ? `"${s}"` : s;
}

/**
 * 플랫폼별 CLI 실행 인자.
 *
 * ⚠ **Windows의 `code.cmd`는 셸 없이 spawn할 수 없다.** Node는 보안 변경(CVE-2024-27980,
 *   18.20.2 / 20.12.2+)부터 `.cmd`·`.bat`를 `shell` 없이 실행하면 거부한다 — 최신 VSCode가
 *   그 이상의 Node를 싣고 있으므로, 셸 없이 부르면 **Windows에서만** 폴백이 통째로 죽는다.
 * ⚠ 셸을 쓰면 Node가 인자를 그대로 이어 붙인다 — 그래서 여기서 따옴표를 감싼다. 반대로
 *   셸을 쓰지 않는 경로(Linux/macOS)에서는 **감싸면 안 된다**(따옴표가 경로의 일부가 된다).
 *
 * `export`인 이유: 이 판정은 Windows에서만 갈리는데 개발·CI 환경이 Linux라 실행으로 확인할
 * 수 없다. 플랫폼을 인자로 받는 순수 함수로 떼어 **양쪽을 테스트로 고정**한다.
 */
export function buildCliSpawn(
    platform: NodeJS.Platform, cli: string, vsixPath: string,
): { exe: string; args: string[]; shell: boolean } {
    const args = ['--install-extension', vsixPath, '--force'];
    const isBatch = platform === 'win32' && /\.(cmd|bat)$/i.test(cli);
    if (!isBatch) return { exe: cli, args, shell: false };
    return { exe: shellQuote(cli), args: args.map(shellQuote), shell: true };
}

/**
 * 약속에 시간 상한을 씌운다. 넘으면 `message`로 거절한다(원래 작업은 계속 돌 수 있다).
 *
 * `export`인 이유는 테스트가 이 계약을 직접 고정하기 위해서다 — 실제 상한값
 * (`BUILTIN_INSTALL_TIMEOUT_MS`, 25초)으로 기다리는 테스트는 스위트를 25초 느리게 만든다.
 */
export function withTimeout<T>(p: Thenable<T>, ms: number, message: string): Promise<T> {
    return new Promise<T>((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error(message)), ms);
        Promise.resolve(p).then(
            (v) => { clearTimeout(timer); resolve(v); },
            (e) => { clearTimeout(timer); reject(e); });
    });
}

/** 실행 가능한 파일인가. 없거나 접근 불가면 false(예외를 밖으로 내지 않는다). */
async function isExecutable(p: string): Promise<boolean> {
    try {
        const st = await fsp.stat(p);
        return st.isFile();
    } catch (_) {
        return false;
    }
}

/** PATH에서 실행 파일을 찾는다. ⚠ 동기 fs를 쓰지 않는다(확장 호스트 단일 스레드). */
async function whichOnPath(exe: string): Promise<string | null> {
    const sep = process.platform === 'win32' ? ';' : ':';
    for (const dir of (process.env.PATH || '').split(sep)) {
        if (!dir) continue;
        const full = path.join(dir, exe);
        if (await isExecutable(full)) return full;
    }
    return null;
}

/**
 * 매니페스트를 **다시** 읽는다(`/api/client/latest`). 실패하면 던진다.
 *
 * 내려받기 직전에 부르는 것이 요점이다 — 기대값(size·sha256)과 실제 바이트가 **같은 세대**에서
 * 와야 한다. 접속 시점 값을 그대로 쓰면 그 사이 재게시에 걸려 무결성 검증이 실패한다
 * (2026-09-04 실사고). 프록시를 타지 않는 이유는 아래 `fetchBinary`와 같다.
 *
 * ⚠ 응답 크기에 상한을 둔다 — 이 주소가 vsix를 돌려주는 서버로 잘못 향해도 메모리를 채우지
 *   않게. 매니페스트는 수백 바이트다.
 */
const MANIFEST_MAX_BYTES = 64 * 1024;
const MANIFEST_TIMEOUT_MS = 10_000;

export function fetchManifestJson(url: string): Promise<any> {
    return new Promise((resolve, reject) => {
        let target: URL;
        try {
            target = new URL(url);
        } catch {
            reject(new Error(`잘못된 매니페스트 주소: ${url}`));
            return;
        }
        const client = target.protocol === 'https:' ? https : http;
        const req = client.get(target, (res) => {
            const status = res.statusCode || 0;
            if (status !== 200) {
                res.resume();
                reject(new Error(status === 404
                    ? '서버에 배포본이 없습니다 (404)'
                    : `서버 응답 ${status}`));
                return;
            }
            const chunks: Buffer[] = [];
            let received = 0;
            res.on('data', (c: Buffer) => {
                received += c.length;
                if (received > MANIFEST_MAX_BYTES) {
                    req.destroy(new Error('매니페스트 응답이 비정상적으로 큽니다'));
                    return;
                }
                chunks.push(c);
            });
            res.on('end', () => {
                try {
                    resolve(JSON.parse(Buffer.concat(chunks).toString('utf8')));
                } catch (err: any) {
                    reject(new Error(`매니페스트를 해석할 수 없습니다: ${err?.message || err}`));
                }
            });
            res.on('error', reject);
        });
        req.setTimeout(MANIFEST_TIMEOUT_MS, () => {
            req.destroy(new Error(`매니페스트 응답이 ${MANIFEST_TIMEOUT_MS / 1000}초 동안 없습니다`));
        });
        req.on('error', reject);
    });
}

/**
 * stdlib http/https로 받는다.
 *
 * ⚠ 프록시를 타지 않는 것이 **의도**다. 대상은 사용자가 이미 WS로 붙어 있는 사내 서버이고,
 *   웹 도구(egress)와 달리 프록시를 거치면 인터스티셜에 걸려 vsix 대신 HTML을 받는다.
 */
function fetchBinary(
    url: string,
    expectedSize: number,
    token: vscode.CancellationToken,
    onProgress: (pct: number, received: number) => void,
    redirectsLeft = MAX_REDIRECTS,
): Promise<Buffer> {
    return new Promise<Buffer>((resolve, reject) => {
        let target: URL;
        try {
            target = new URL(url);
        } catch {
            reject(new Error(`잘못된 다운로드 주소: ${url}`));
            return;
        }
        const client = target.protocol === 'https:' ? https : http;
        const req = client.get(target, (res) => {
            const status = res.statusCode || 0;

            if (status >= 300 && status < 400 && res.headers.location) {
                res.resume();
                if (redirectsLeft <= 0) {
                    reject(new Error('리다이렉트가 너무 많습니다'));
                    return;
                }
                const next = new URL(res.headers.location, target);
                // ⚠ **다른 호스트로는 따라가지 않는다.** 호스트를 서버가 정하지 못하게 한
                //   설계(ADR-0008)를 리다이렉트로 우회할 수 있으면 의미가 없다.
                if (next.host !== target.host) {
                    reject(new Error(`다른 호스트로의 리다이렉트를 거부했습니다: ${next.host}`));
                    return;
                }
                fetchBinary(next.toString(), expectedSize, token, onProgress, redirectsLeft - 1)
                    .then(resolve, reject);
                return;
            }
            if (status !== 200) {
                res.resume();
                reject(new Error(status === 404
                    ? '서버에 배포본이 없습니다 (404) — 게시가 취소됐거나 아직 올라가지 않았습니다'
                    : `서버 응답 ${status}`));
                return;
            }

            const declared = Number(res.headers['content-length']) || expectedSize || 0;
            const chunks: Buffer[] = [];
            let received = 0;
            let lastPct = -1;

            res.on('data', (chunk: Buffer) => {
                chunks.push(chunk);
                received += chunk.length;
                const pct = declared > 0 ? Math.floor((received / declared) * 100) : -1;
                if (pct !== lastPct) {           // 알림 갱신은 1%마다 — 매 청크마다 하면 과하다
                    lastPct = pct;
                    onProgress(pct, received);
                }
            });
            res.on('end', () => resolve(Buffer.concat(chunks)));
            res.on('error', (err) => reject(err));
        });

        req.setTimeout(IDLE_TIMEOUT_MS, () => {
            req.destroy(new Error(`응답이 ${IDLE_TIMEOUT_MS / 1000}초 동안 없어 중단했습니다`));
        });
        req.on('error', (err: any) => {
            if (token.isCancellationRequested) {
                const e: any = new Error('취소됨');
                e.__cancelled = true;
                reject(e);
                return;
            }
            reject(err);
        });
        token.onCancellationRequested(() => req.destroy());
    });
}
