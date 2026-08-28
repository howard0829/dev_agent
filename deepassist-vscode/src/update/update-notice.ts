/**
 * 확장 자동 업데이트 — 알림과 설치 트리거.
 *
 * 서버가 `session_init.client_update`로 최신 배포본을 알려주면, 지금 설치본과 비교해
 * **새 버전일 때만** 알린다. 사용자가 수락하면 `UpdateInstaller`가 내려받아 검증하고
 * 설치까지 하고, 이 클래스는 **리로드를 언제 제안할지**를 판단한다.
 *
 * 설계 원칙 넷:
 *   · 폴링하지 않는다 — 이미 있는 핸드셰이크에 얹으므로 접속·재접속 때 자연히 확인된다.
 *   · 다운로드 호스트는 **내가 붙어 있는 서버**에서만 파생한다(`version.ts` 참조).
 *   · **턴이 도는 동안에는 리로드를 제안하지 않는다** — 리로드는 WS를 끊고, 끊기면 그 턴이
 *     서버에서 취소된다(ADR-0007). 설치는 이미 끝났으므로 급할 이유가 없다.
 *   · 결정은 전부 출력 채널에 남긴다. "알림이 안 뜬다"의 원인이 버전인지 건너뛰기인지
 *     서버 미게시인지 로그만 보고 갈릴 수 있어야 한다.
 */

import * as vscode from 'vscode';
import { OutputChannelLogger } from '../providers/output-channel';
import { UpdateInstaller } from './installer';
import {
    ClientUpdateInfo, downloadUrlFrom, isNewerVersion, isValidVersion,
} from './version';

/** "이 버전은 건너뛴다"를 기억하는 globalState 키. 값은 건너뛴 버전 문자열. */
const SKIP_KEY = 'deepassist.skippedUpdateVersion';

/** `gtas.autoUpdate` — 새 버전이 게시됐을 때 무엇을 할 것인가. */
export type UpdateMode = 'prompt' | 'auto' | 'off';

/**
 * 설정값을 **판정 시점에** 읽는다(생성자에 캐시하지 않는다) — 사용자가 설정을 바꾸면
 * 창을 다시 열지 않아도 다음 접속부터 그대로 적용돼야 한다.
 */
function readMode(): UpdateMode {
    const raw = String(vscode.workspace.getConfiguration('gtas').get('autoUpdate', 'prompt'));
    return raw === 'auto' || raw === 'off' ? raw : 'prompt';
}

export class UpdateNotifier {
    private latest: ClientUpdateInfo | null = null;
    /** 이 창에서 이미 알린 버전 — 재연결마다 같은 알림이 다시 뜨는 것을 막는다. */
    private notified = '';
    /** 설치는 끝났고 리로드만 남은 상태. 턴이 끝나면 그때 제안한다. */
    private pendingReload = '';
    private readonly installer: UpdateInstaller;

    /**
     * @param isTurnRunning 지금 에이전트 턴이 도는가. 리로드 제안 시점을 가른다.
     */
    constructor(
        private readonly context: vscode.ExtensionContext,
        private readonly logger: OutputChannelLogger,
        private readonly serverUrl: string,
        private readonly isTurnRunning: () => boolean,
    ) {
        this.installer = new UpdateInstaller(context, logger);
    }

    /** 지금 설치된 확장 버전. package.json의 version 그대로. */
    private get current(): string {
        return String(this.context.extension?.packageJSON?.version || '0.0.0');
    }

    /**
     * `session_init` 수신 훅. 배포본이 없으면 필드 자체가 없다(= 구버전 서버 · 미게시).
     *
     * ⚠ 호출부는 동기 콜백이므로 `void`로 부른다. Promise를 돌려주는 것은 **테스트가 알림
     *   왕복이 끝난 시점을 알 수 있게** 하기 위한 것이다(타이머로 기다리면 흔들린다).
     */
    async handleSessionInit(payload: any): Promise<void> {
        const info = normalize(payload?.client_update);
        if (!info) {
            // 서버가 안 알려준 것과 "최신"은 다르다. 조용히 지나가되 근거는 남긴다.
            this.logger.log('업데이트: 서버가 배포본을 알리지 않음 (미게시 또는 구버전 서버)');
            return;
        }
        this.latest = info;
        // 새 session_init = 이전 턴 소멸 확정(ADR-0007) — 미뤄 둔 리로드 제안을 여기서 재시도한다.
        // ⚠ 이 재시도가 없으면, 턴 도중 끊겨 `agent_complete`가 영영 오지 않는 경우
        //   설치는 끝났는데 제안이 영원히 미뤄진다.
        await this.notifyTurnIdle();
        await this.maybeNotify(false);
    }

    /** `DeepAssist: Check for Update` 명령 — 건너뛰기·중복 억제를 무시하고 다시 판정한다. */
    async checkNow(): Promise<void> {
        if (!this.latest) {
            void vscode.window.showInformationMessage(
                'DeepAssist: 서버가 배포본 정보를 알려주지 않았습니다. '
                + '서버에 아직 게시되지 않았거나(build_client.sh --publish) 구버전 서버입니다.');
            return;
        }
        await this.maybeNotify(true);
    }

    private async maybeNotify(manual: boolean): Promise<void> {
        const info = this.latest;
        if (!info) return;
        const current = this.current;

        if (!isNewerVersion(info.version, current)) {
            this.logger.log(`업데이트: 최신 (설치 v${current} · 서버 v${info.version})`);
            if (manual) {
                void vscode.window.showInformationMessage(
                    `DeepAssist: 최신 버전입니다 (v${current}).`);
            }
            return;
        }

        // 서버가 요구하는 최소 버전보다 낮으면 "선택"이 아니라 "필요"다 — 문구를 달리한다.
        const stale = isValidVersion(info.min_version)
            && isNewerVersion(info.min_version as string, current);
        // 수동 확인은 사용자가 지금 요청한 것이므로 모드를 따르지 않고 **항상 묻는다**.
        const mode: UpdateMode = manual ? 'prompt' : readMode();

        if (!manual) {
            if (this.notified === info.version) return;   // 재연결마다 뜨지 않게
            const skipped = this.context.globalState.get<string>(SKIP_KEY, '');
            // ⚠ `auto`에서도 건너뛰기를 존중한다. 사용자가 명시적으로 거른 버전을 자동으로
            //   깔아 버리면 "설정을 무시당했다"가 된다.
            if (skipped === info.version && !stale) {
                this.logger.log(
                    `업데이트: v${info.version} — 사용자가 건너뛰기로 지정함 (mode=${mode})`);
                return;
            }
            // `off`여도 **서버 최소 요구 미달이면 알린다** — 그대로 두면 사용자는 왜 안 되는지
            // 알 방법이 없다. 그 밖에는 조용히 지나가되 근거는 남긴다.
            if (mode === 'off' && !stale) {
                this.logger.log(
                    `업데이트: v${info.version} 사용 가능하지만 gtas.autoUpdate=off — 알리지 않음`);
                return;
            }
            this.notified = info.version;
        }

        this.logger.log(
            `업데이트: 새 버전 v${info.version} 사용 가능 (설치 v${current} · mode=${mode}`
            + `${stale ? ' · 서버 최소 요구 v' + info.min_version : ''})`);

        // auto — 묻지 않고 바로 설치한다. 리로드는 여전히 **제안만** 한다(턴 게이트 동일).
        // ⚠ 실패는 auto에서도 알린다. 조용히 실패하면 사용자는 영원히 구버전으로 남는다.
        if (mode === 'auto') {
            this.logger.log(`업데이트: gtas.autoUpdate=auto — 확인 없이 설치를 시작합니다`);
            await this.update(info);
            return;
        }

        const detail = info.notes ? ` — ${info.notes}` : '';
        const message = stale
            ? `DeepAssist v${info.version}로 업데이트가 필요합니다 (설치 v${current}, `
              + `서버 최소 요구 v${info.min_version})${detail}`
            : `DeepAssist 새 버전 v${info.version}이 있습니다 (설치 v${current})${detail}`;

        const SKIP = '이 버전 건너뛰기';
        const GO = '지금 업데이트';
        const buttons = stale ? [GO, '나중에'] : [GO, '나중에', SKIP];
        const pick = stale
            ? await vscode.window.showWarningMessage(message, ...buttons)
            : await vscode.window.showInformationMessage(message, ...buttons);

        if (pick === GO) {
            await this.update(info);
        } else if (pick === SKIP) {
            await this.context.globalState.update(SKIP_KEY, info.version);
            this.logger.log(`업데이트: v${info.version} 건너뛰기로 기록 (다음 버전에는 다시 알림)`);
        }
    }

    /** 턴이 끝났을 때 호출 — 미뤄 둔 리로드 제안이 있으면 지금 한다. */
    async notifyTurnIdle(): Promise<void> {
        if (this.pendingReload) await this.promptReload();
    }

    /** 내려받아 검증·설치하고, 되면 리로드를 제안한다. 실패는 드러내고 수동 경로를 준다. */
    private async update(info: ClientUpdateInfo): Promise<void> {
        const url = downloadUrlFrom(this.serverUrl, info);
        if (!url) {
            // 주소를 못 만들면 원인을 그대로 노출한다. 조용히 넘어가면 사용자는 버튼이
            // 먹통이라고만 느낀다.
            const m = '다운로드 주소를 만들 수 없습니다 — 서버 URL이 비어 있습니다';
            this.logger.log(`⚠️ 업데이트: ${m}`);
            void vscode.window.showErrorMessage(`DeepAssist: ${m}`);
            return;
        }
        this.logger.log(`업데이트: v${info.version} 설치 시작 — ${url}`);
        const outcome = await this.installer.run(info, url);

        if (outcome.ok) {
            this.pendingReload = info.version;
            await this.promptReload();
            return;
        }
        if (outcome.cancelled) return;      // 사용자가 취소한 것은 실패가 아니다

        // ── 실패 — 원인을 그대로 보여주고 수동 경로를 연다 ──
        // ⚠ 내려받은 파일은 지우지 않는다. `installExtension`은 문서가 얕은 내장 명령이라
        //   여기로 떨어질 수 있고, 그때 남은 길이 "받아 둔 vsix를 손으로 설치"다.
        const REVEAL = '파일 위치 열기';
        const COPY = '설치 명령 복사';
        const MANUAL = '브라우저로 다시 받기';
        // ⚠ CLI를 못 찾은 경우에는 **복사 버튼을 주지 않는다.** 그 환경에는 실행 가능한
        //   `code`가 없다는 뜻이라(PATH 미등록 Windows가 그렇다) 명령을 복사해 줘 봐야
        //   붙여넣고 또 실패한다 — 그때 남는 길은 확장 뷰의 `Install from VSIX...`뿐이다.
        const buttons = outcome.path
            ? (outcome.cliPath ? [REVEAL, COPY] : [REVEAL])
            : [MANUAL];
        const pick = await vscode.window.showErrorMessage(
            `DeepAssist 자동 업데이트 실패 — 내장 명령과 code CLI 양쪽 모두 (${outcome.reason}). `
            + (outcome.path
                ? '받아 둔 파일로 수동 설치하세요 — 확장 뷰 ··· → "Install from VSIX...".'
                : '브라우저로 내려받아 수동 설치하세요.'),
            ...buttons);

        if (pick === REVEAL && outcome.path) {
            await vscode.commands.executeCommand(
                'revealFileInOS', vscode.Uri.file(outcome.path));
        } else if (pick === COPY && outcome.path) {
            // ⚠ `code`를 그대로 넣지 않는다 — PATH에 등록되지 않은 환경(Windows 기본 설치가
            //   그렇다)에서는 복붙해도 또 실패한다. 찾아낸 CLI의 **절대 경로**를 준다.
            const cli = outcome.cliPath ? `"${outcome.cliPath}"` : 'code';
            await vscode.env.clipboard.writeText(
                `${cli} --install-extension "${outcome.path}" --force`);
        } else if (pick === MANUAL) {
            await vscode.env.openExternal(vscode.Uri.parse(url));
        }
    }

    /**
     * 리로드 제안. **턴이 도는 동안에는 하지 않는다** — 리로드가 WS를 끊고, 끊기면 그 턴이
     * 서버에서 취소되기 때문이다(ADR-0007). 설치는 이미 끝났으므로 미뤄도 잃는 것이 없다.
     */
    private async promptReload(): Promise<void> {
        const version = this.pendingReload;
        if (!version) return;
        if (this.isTurnRunning()) {
            this.logger.log(
                `업데이트: v${version} 설치 완료 — 턴 실행 중이라 리로드 제안을 미룹니다`);
            return;
        }
        this.pendingReload = '';    // 한 번만 묻는다. 거절해도 다음 창 시작 때 적용된다.
        const RELOAD = '지금 다시 로드';
        const pick = await vscode.window.showInformationMessage(
            `DeepAssist v${version} 설치 완료. 창을 다시 로드하면 적용됩니다 `
            + '(나중에 로드해도 다음 VSCode 실행 때 적용됩니다).',
            RELOAD, '나중에');
        if (pick === RELOAD) {
            this.logger.log(`업데이트: v${version} 적용을 위해 창을 다시 로드합니다`);
            await vscode.commands.executeCommand('workbench.action.reloadWindow');
        }
    }
}

/** 서버 payload를 신뢰하지 않고 형태를 확인한다 — 하나라도 어긋나면 통째로 무시. */
function normalize(raw: any): ClientUpdateInfo | null {
    if (!raw || typeof raw !== 'object') return null;
    const version = String(raw.version || '').trim();
    const filename = String(raw.filename || '').trim();
    const sha256 = String(raw.sha256 || '').trim().toLowerCase();
    const size = Number(raw.size) || 0;
    if (!isValidVersion(version) || !filename.endsWith('.vsix')) return null;
    // ⚠ 파일명은 그대로 저장 경로가 된다(`Uri.joinPath`) — 경로 성분이 섞이면 확장
    //   저장소 **밖**에 파일을 쓴다. 서버가 이미 같은 검사를 하지만, 여기서도 막는다:
    //   이 함수의 존재 이유가 "서버 payload를 신뢰하지 않는 것"이다.
    if (/[\\/]/.test(filename) || filename.includes('..') || filename.startsWith('.')) return null;
    // ⚠ 해시·크기가 없으면 **검증할 수 없는 설치**가 된다. 없느니만 못하므로 통째로 무시한다
    //   (서버는 언제나 채워 보낸다 — 못 채우는 서버라면 그 배포본을 믿을 이유도 없다).
    if (!/^[0-9a-f]{64}$/.test(sha256) || size <= 0) return null;
    const info: ClientUpdateInfo = { version, filename, sha256, size };
    if (typeof raw.download_path === 'string') info.download_path = raw.download_path;
    if (typeof raw.notes === 'string' && raw.notes.trim()) info.notes = raw.notes.trim();
    if (isValidVersion(raw.min_version)) info.min_version = String(raw.min_version).trim();
    return info;
}
