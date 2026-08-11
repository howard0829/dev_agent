/**
 * 클라이언트 환경 메타데이터 빌더.
 *
 * 워크스페이스 라벨, 클라이언트 OS, 셸, DeepAssist.md 본문, 테스트 러너 hint를
 * 한 번에 묶어 서버에 전달할 페이로드로 만든다.
 *
 * 호출 시점: WS 연결 성공 직후 (extension.ts의 onConnectionChange(connected=true))
 *
 * 셸 자동 감지 우선순위:
 *   - Linux/macOS: /bin/bash 고정
 *   - Windows: WSL → Git Bash → PowerShell. 모두 부재면 cmd
 *
 * 서버는 이 메타를 시스템 프롬프트(클라이언트 OS·셸 안내)와 DeepAssist.md
 * 로드, test_loop 자동 감지에 활용. 서버는 클라이언트 워크스페이스를
 * 직접 만지지 않으므로 이 메시지가 유일한 메타 채널.
 */

import * as fs from 'fs';
import * as path from 'path';
import { InterpreterPaths, WorkspaceMetadata } from '../connection/ws-client';
import { resolveWorkspace } from './workspace-default';
import { detectShell, spawnCapture, type ShellSpec } from '../executor/shell-detector';
import { decodeProcessOutput } from '../executor/text-encoding';

type ClientOS = 'windows' | 'linux' | 'macos';

function detectClientOS(): ClientOS {
    if (process.platform === 'win32') return 'windows';
    if (process.platform === 'darwin') return 'macos';
    return 'linux';
}

/** 워크스페이스 루트의 DeepAssist.md 본문을 읽음. 없거나 실패하면 null. */
function readDeepAssistMd(workspaceLabel: string): string | null {
    if (!workspaceLabel) return null;
    try {
        const mdPath = path.join(workspaceLabel, 'DeepAssist.md');
        if (!fs.existsSync(mdPath)) return null;
        const content = fs.readFileSync(mdPath, 'utf-8');
        // 너무 큰 파일은 자름 — 시스템 프롬프트 폭증 방지
        return content.length > 20000 ? content.slice(0, 20000) + '\n\n... (DeepAssist.md가 20000자에서 잘렸습니다)' : content;
    } catch (_) {
        return null;
    }
}

/** 마커 파일로 테스트 러너 자동 감지. 없으면 null. */
function detectTestRunnerHint(workspaceLabel: string): string | null {
    if (!workspaceLabel) return null;
    const checks: { file: string; hint: string }[] = [
        { file: 'pytest.ini', hint: 'pytest' },
        { file: 'pyproject.toml', hint: 'pytest' },  // [tool.pytest] 가능. coarse hint
        { file: 'package.json', hint: 'jest' },       // 정확도는 떨어지지만 hint 용도
        { file: 'Cargo.toml', hint: 'cargo' },
        { file: 'go.mod', hint: 'go-test' },
    ];
    for (const c of checks) {
        try {
            if (fs.existsSync(path.join(workspaceLabel, c.file))) return c.hint;
        } catch (_) { /* 무시 */ }
    }
    return null;
}

/** 실측 대상 인터프리터. 늘릴 때는 `--version`으로 검증 가능한 것만 넣을 것. */
const INTERPRETERS = ['python3', 'python', 'node'] as const;

/** 실측 타임아웃. 넘으면 프로세스를 죽이고 "모른다"(null)로 끝낸다. */
const PROBE_TIMEOUT_MS = 6000;

/** 세션 1회 캐시. undefined=미조회. 재연결마다 프로세스를 다시 띄우지 않기 위함. */
let _interpreterCache: InterpreterPaths | null | undefined;
/** 진행 중인 프로브(중복 방지). 재연결이 겹쳐도 프로세스는 하나만 뜬다. */
let _interpreterProbe: Promise<InterpreterPaths | null> | null = null;

/**
 * 사용자 PC 셸에서 사용 가능한 인터프리터를 **실측**한다.
 *
 * 반환값이 **세 가지**임에 주의(서버 `orchestrator._interpreter_note`가 셋을 갈라 읽는다):
 *   - `{python3: '/usr/bin/python3', …}` — 실측된 것들
 *   - `{}`  — **프로브는 돌았는데 하나도 못 잡았다**(= "모른다"를 서버가 모델에게 말해야 함)
 *   - `null` — **실측 수단 자체가 없다**(cmd 폴백) 또는 프로브 spawn 실패/타임아웃
 *
 * ⚠ `{}`와 `null`을 합치지 말 것. 2026-08-10 실측에서 Linux 클라가 셋 다 못 잡은 세션이
 *   `null`로 보고돼 서버가 "메타 없음"으로 붕괴했고, **아무 안내도 붙지 않아** 모델의
 *   "리눅스니 python3는 있겠지"가 그대로 살아 `exit 127`이 됐다. "없었다"는 것도 실측 결과다.
 *
 * **왜 필요한가.** Bash 도구는 **비대화형** 셸(`bash -c`, `shell:false`)로 돈다. pyenv·conda·
 * `~/.local/bin`처럼 init 스크립트(`.bashrc` 등)로만 PATH에 들어가는 인터프리터는 잡히지
 * 않는다. 그런데 모델은 "리눅스니 python3는 있겠지"로 추측해 명령을 짰고, 클라에서
 * **exit 127**로 실패했다. 추측을 없애려면 서버가 **실측값**을 알아야 한다.
 *
 * ⚠ 판정은 **Bash 도구가 실제로 쓰는 그 셸**에서 한다(`shell`을 인자로 받는 이유). 보고부와
 *   실행부가 다른 셸을 가리키면 "있다고 했는데 없다"가 된다 — WSL 안의 python3와 Windows의
 *   python은 서로 다른 것이다.
 * ⚠ 경로 존재만으로 "있다"고 하지 않는다 — `--version`이 성공한 것만 보고한다. Windows의
 *   `python.exe`는 Microsoft Store 앱 실행 별칭(스텁)인 경우가 있어 존재 검사는 오탐한다.
 * ⚠ **동기 spawn 금지.** 이 함수는 연결 직후(기동 시점)에 불리므로 `spawnSync`를 쓰면 그동안
 *   확장 호스트가 통째로 멈춘다 — PowerShell 콜드 스타트·정지 상태 WSL은 초 단위다.
 */
function detectInterpreters(shell: ShellSpec): Promise<InterpreterPaths | null> {
    if (_interpreterCache !== undefined) return Promise.resolve(_interpreterCache);
    if (!_interpreterProbe) {
        _interpreterProbe = _probeInterpreters(shell).then((v) => {
            _interpreterCache = v;
            _interpreterProbe = null;
            return v;
        });
    }
    return _interpreterProbe;
}

async function _probeInterpreters(shell: ShellSpec): Promise<InterpreterPaths | null> {
    let script: string;
    if (shell.kind === 'powershell') {
        // -CommandType Application — PowerShell 별칭·함수가 아니라 실행 파일만.
        script = `foreach($c in ${INTERPRETERS.map((n) => `'${n}'`).join(',')}){`
            + `$g=Get-Command $c -CommandType Application -ErrorAction SilentlyContinue|Select-Object -First 1;`
            + `if(-not $g){continue};`
            + `try{& $g.Source --version *> $null;if($LASTEXITCODE -eq 0){Write-Output ("{0}={1}" -f $c,$g.Source)}}catch{}}`;
    } else if (shell.kind === 'cmd') {
        return null;   // 실측 **수단**이 없다(`{}`와 다르다) — 추측하느니 보고하지 않는다
    } else {
        // POSIX(bash / git-bash / WSL bash). `which`보다 이식성 좋은 `command -v`.
        script = `for c in ${INTERPRETERS.join(' ')}; do p=$(command -v "$c" 2>/dev/null) || continue; `
            + `"$c" --version >/dev/null 2>&1 && printf '%s=%s\\n' "$c" "$p"; done`;
    }

    // ⚠ 종료 코드로 판정하지 않는다 — 루프는 마지막 `--version`의 상태를 물려받으므로,
    //   앞에서 찾은 인터프리터가 있어도 0이 아닐 수 있다. 판정 근거는 **출력 줄**이다.
    const res = await spawnCapture(shell.executable, [...shell.argsPrefix, script], PROBE_TIMEOUT_MS);
    if (!res) return null;   // spawn 실패·타임아웃 = 실측하지 **못했다**(못 찾은 것과 다르다)
    // 경로에 한글이 섞일 수 있다(C:\Users\<한글>\...) — 인코딩을 단정하지 않는다.
    const text = decodeProcessOutput([res.stdout]).text;
    const found: InterpreterPaths = {};
    for (const line of text.split(/\r?\n/)) {
        const m = /^(python3|python|node)=(.+)$/.exec(line.trim());
        if (m && m[2].trim()) found[m[1] as keyof InterpreterPaths] = m[2].trim();
    }
    // ⚠ 하나도 못 찾아도 `{}`를 돌려준다(null 아님). 프로브가 **실제로 돌았다**는 사실이
    //   서버에는 정보다 — 서버는 이걸 "셋 다 없다(모른다)"는 명시적 안내로 바꾼다.
    return found;
}

/**
 * ⚠ **async다.** 안에서 프로세스를 띄우므로(셸 감지 + 인터프리터 실측) 동기로 만들면
 *   연결 직후에 확장 호스트가 멈춘다. 호출부는 결과를 기다렸다가 보내면 되고, 메타가
 *   1~2초 늦게 도착해도 무해하다 — 서버는 `user_message` 시점에 이 값을 읽는다.
 */
export async function buildWorkspaceMetadata(): Promise<WorkspaceMetadata> {
    const clientOS = detectClientOS();
    const workspaceLabel = resolveWorkspace();
    // ⚠ 셸은 `shell-detector`가 SSOT다 — 여기서 다시 감지하지 말 것. 보고하는 셸과 Bash
    //   도구가 실제로 쓰는 셸이 갈리면 서버 안내가 사실과 어긋난다. 한 번 구해 실측에도 넘긴다.
    const shell = await detectShell();
    return {
        workspace_label: workspaceLabel,
        client_os: clientOS,
        shell: shell.kind,
        deepassist_md: readDeepAssistMd(workspaceLabel),
        test_runner_hint: detectTestRunnerHint(workspaceLabel),
        interpreters: await detectInterpreters(shell),
        protocol_version: 1,
    };
}
