/**
 * OS별 셸 자동 감지.
 *
 * Linux/macOS: /bin/bash 고정.
 * Windows 우선순위: WSL → Git Bash → PowerShell (Win10+ 기본 포함).
 *
 * `workspace_metadata`에서 보고하는 `shell` 필드도 같은 우선순위로
 * `util/workspace-metadata.ts:detectShell()`이 결정. 이 모듈은 실행 시점에
 * spawn 인자를 만드는 책임. 두 모듈은 같은 우선순위를 따라 일관성 유지.
 */

import * as fs from 'fs';
import * as os from 'os';
import * as cp from 'child_process';

export type ShellKind = 'bash' | 'git-bash' | 'wsl-bash' | 'powershell' | 'cmd';

export interface ShellSpec {
    kind: ShellKind;
    executable: string;
    /** 셸이 명령을 실행하기 위해 받는 prefix args. 마지막 자리에 명령 문자열이 추가됨. */
    argsPrefix: string[];
    label: string;
}

const GIT_BASH_CANDIDATES = [
    'C:\\Program Files\\Git\\bin\\bash.exe',
    'C:\\Program Files (x86)\\Git\\bin\\bash.exe',
];

function safeExists(p: string): boolean {
    try { return fs.existsSync(p); } catch (_) { return false; }
}

const WSL_PATH = 'C:\\Windows\\System32\\wsl.exe';

export interface CaptureResult {
    /** 종료 코드. 시그널 종료면 null. */
    code: number | null;
    stdout: Buffer;
    /** stderr. **실패 사유가 여기로만 오는 프로그램이 있다**(예: VSCode CLI). */
    stderr: Buffer;
}

/** `spawnCapture` 선택 인자. 없으면 부모 환경을 그대로 물려받는다. */
export interface CaptureOptions {
    env?: NodeJS.ProcessEnv;
    /**
     * 셸을 거쳐 실행한다. **Windows의 `.cmd`/`.bat`에만 쓴다** — Node는 보안 변경(CVE-2024-27980)
     * 이후 배치 파일을 셸 없이 spawn하면 거부한다.
     * ⚠ 셸을 쓰면 Node가 인자를 **그대로 이어 붙이므로**, 공백이 든 경로는 **호출부가 따옴표로
     *   감싸서** 넘겨야 한다(`installer.buildCliSpawn` 참조).
     */
    shell?: boolean;
}

/**
 * 하위 프로세스를 띄워 stdout을 모은다. spawn 실패·타임아웃이면 null.
 *
 * ⚠ **`spawnSync`를 쓰지 말 것.** 확장 호스트는 단일 스레드라 동기 spawn이 도는 동안
 *   사용자의 타이핑·IntelliSense·다른 확장이 **전부 멈춘다**. 감지용 spawn은 연결 직후에
 *   몰려서(기동 시점) 체감이 특히 크다 — PowerShell 콜드 스타트나 정지 상태의 WSL은
 *   초 단위다. 이 헬퍼가 존재하는 이유가 그것이다.
 * `stderr`도 함께 모은다 — 실패 사유를 stderr로만 내보내는 프로그램이 있다.
 * ⚠ **종료 코드로 stdout을 버리지 않는다.** 판정은 호출부 몫이다 — 셸 스크립트는 마지막
 *   명령의 상태를 그대로 물려받아, 앞에서 정상 수집한 출력이 있어도 0이 아닐 수 있다.
 */
export function spawnCapture(
    exe: string, args: string[], timeoutMs: number, opts?: CaptureOptions,
): Promise<CaptureResult | null> {
    return new Promise((resolve) => {
        let settled = false;
        let timer: ReturnType<typeof setTimeout> | undefined;
        const finish = (v: CaptureResult | null) => {
            if (settled) return;
            settled = true;
            if (timer) clearTimeout(timer);
            resolve(v);
        };
        let child: cp.ChildProcess;
        try {
            child = cp.spawn(exe, args, {
                windowsHide: true, env: opts?.env, shell: opts?.shell,
            });
        } catch (_) {
            finish(null);
            return;
        }
        timer = setTimeout(() => {
            try { child.kill('SIGKILL'); } catch (_) { /* 무시 */ }
            finish(null);
        }, timeoutMs);
        const chunks: Buffer[] = [];
        const errChunks: Buffer[] = [];
        child.stdout?.on('data', (d: Buffer) => { chunks.push(d); });
        child.stderr?.on('data', (d: Buffer) => { errChunks.push(d); });
        child.on('error', () => finish(null));
        child.on('close', (code) => finish({
            code, stdout: Buffer.concat(chunks), stderr: Buffer.concat(errChunks),
        }));
    });
}

let _wslUsableCache: boolean | undefined;
let _wslProbe: Promise<boolean> | null = null;

/**
 * wsl.exe 존재만으론 WSL bash를 쓸 수 없다 — Win10 2004+/11은 배포판 없이도 wsl.exe
 * 스텁을 기본 포함하므로 존재 검사는 오탐한다(배포판 없으면 `wsl bash -c`가 행/실패 → 타임아웃).
 * `wsl -l -q`가 실제 배포판을 반환할 때만 true. 출력은 UTF-16LE + NUL 패딩. 짧은 타임아웃으로
 * 행 방지, 결과 1회 캐시(매 Bash 호출마다 spawn하지 않도록).
 *
 * ⚠ 진행 중인 프로브는 **하나만** 둔다(`_wslProbe`) — 연결·재연결과 첫 Bash 호출은 반드시
 *   겹치고, 겹칠 때마다 `wsl.exe`를 새로 띄우면 정지 상태의 배포판을 여러 번 깨운다
 *   (`ws-client`의 `connectPromise`와 같은 이유).
 */
export function isWslUsable(): Promise<boolean> {
    if (_wslUsableCache !== undefined) return Promise.resolve(_wslUsableCache);
    if (!_wslProbe) {
        _wslProbe = _probeWsl().then((v) => {
            _wslUsableCache = v;
            _wslProbe = null;
            return v;
        });
    }
    return _wslProbe;
}

async function _probeWsl(): Promise<boolean> {
    if (os.platform() !== 'win32' || !safeExists(WSL_PATH)) return false;
    const r = await spawnCapture(WSL_PATH, ['-l', '-q'], 2500);
    if (!r || r.code !== 0) return false;
    // 배포판 이름이 하나라도 있으면 사용 가능. ⚠ 이 출력은 UTF-16LE다(UTF-8 아님).
    return r.stdout.toString('utf16le').replace(/\0/g, '').trim().length > 0;
}

export async function detectShell(): Promise<ShellSpec> {
    if (os.platform() !== 'win32') {
        return { kind: 'bash', executable: '/bin/bash', argsPrefix: ['-c'], label: '/bin/bash' };
    }
    // WSL — wsl.exe 존재만으론 부족(Win10+ 기본 스텁). 설치된 배포판이 있을 때만.
    if (await isWslUsable()) {
        return { kind: 'wsl-bash', executable: WSL_PATH, argsPrefix: ['bash', '-c'], label: 'WSL bash' };
    }
    // Git Bash
    for (const p of GIT_BASH_CANDIDATES) {
        if (safeExists(p)) {
            return { kind: 'git-bash', executable: p, argsPrefix: ['-c'], label: `Git Bash (${p})` };
        }
    }
    // PowerShell (Win10+ 기본 포함, 별도 검증 없이 가정)
    return {
        kind: 'powershell',
        executable: 'powershell.exe',
        argsPrefix: ['-NoProfile', '-NonInteractive', '-Command'],
        label: 'PowerShell',
    };
}
