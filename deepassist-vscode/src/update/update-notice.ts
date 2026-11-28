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
import { UpdateInstaller, fetchManifestJson } from './installer';
import {
    ClientUpdateInfo, downloadUrlFrom, isNewerVersion, isValidVersion, latestUrlFrom,
    normalizeUpdateInfo,
} from './version';

/** "이 버전은 건너뛴다"를 기억하는 globalState 키. 값은 건너뛴 버전 문자열. */
const SKIP_KEY = 'deepassist.skippedUpdateVersion';
/**
 * 설치를 마쳤다고 보고한 업데이트 — `{version, from, via, path}`. 다음 활성화(다시 로드 · 다음 실행)에서 설치본과 대조하고 지운다.
 * ⚠ "설치 명령이 0으로 끝났다"는 "새 버전이 돈다"가 아니다 — 확장 폴더 · 프로필이 어긋나면 CLI는 성공을 보고하고 이 창은 구버전으로
 *   뜬다(2026-11-28 실측). 그때 알림이 재접속마다 되풀이됐다. 대조가 그 거짓 성공을 사용자에게 보인다.
 */
const PENDING_KEY = 'deepassist.pendingUpdate';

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
        const info = normalizeUpdateInfo(payload?.client_update);
        if (!info) {
            this.logger.log('업데이트: 서버가 배포본을 알리지 않음 (미게시 또는 구버전 서버)');
            return;
        }
        this.latest = info;
        await this.notifyTurnIdle();
        await this.maybeNotify(false);
    }

    /**
     * 활성화 직후 한 번 — 지난번에 설치를 마쳤다고 보고한 버전이 실제로 돌고 있는가.
     *
     * 돌고 있으면 기록만 지운다. 아니면 경고하고 받아 둔 파일로 수동 설치를 안내하며, 이 창에서는 같은 버전의 알림을
     * 다시 띄우지 않는다(같은 경로로 다시 깔아도 같은 곳에 깔린다).
     */
    async checkAppliedAfterReload(): Promise<void> {
        const pending = this.context.globalState.get<any>(PENDING_KEY);
        if (!pending || !isValidVersion(pending.version)) return;
        await this.context.globalState.update(PENDING_KEY, undefined);
        const current = this.current;
        if (!isNewerVersion(pending.version, current)) {
            this.logger.log(`업데이트: v${pending.version} 적용 확인 (설치 v${current})`);
            return;
        }
        this.notified = pending.version;
        const via = pending.via === 'cli' ? 'code CLI' : '내장 명령';
        this.logger.log(
            `⚠️ 업데이트: v${pending.version} 설치를 마쳤다고 보고했지만(${via}) 이 창은 아직 v${current}입니다`
            + ` — 이 창이 쓰는 확장 폴더나 프로필에 설치되지 않았습니다`);
        const saved = typeof pending.path === 'string' ? pending.path : '';
        const REVEAL = '파일 위치 열기';
        const pick = await vscode.window.showWarningMessage(
            `DeepAssist v${pending.version} 설치를 마쳤다고 보고했지만 이 창은 아직 v${current}입니다. `
            + '이 창이 쓰는 확장 폴더나 프로필이 기본값이 아니면 그렇게 됩니다 — '
            + '확장 뷰 ··· → "Install from VSIX..."로 받아 둔 파일을 설치하세요.',
            ...(saved ? [REVEAL] : []));
        if (pick === REVEAL && saved) {
            await vscode.commands.executeCommand('revealFileInOS', vscode.Uri.file(saved));
        }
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

        const stale = isValidVersion(info.min_version)
            && isNewerVersion(info.min_version as string, current);
        const mode: UpdateMode = manual ? 'prompt' : readMode();

        if (!manual) {
            if (this.notified === info.version) return;
            const skipped = this.context.globalState.get<string>(SKIP_KEY, '');
            if (skipped === info.version && !stale) {
                this.logger.log(
                    `업데이트: v${info.version} — 사용자가 건너뛰기로 지정함 (mode=${mode})`);
                return;
            }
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

    /**
     * 내려받기 **직전에** 매니페스트를 다시 읽어 기대값을 새로 얻는다.
     *
     * ⚠ 이것이 없으면 무결성 기대값(size·sha256)은 **접속 시점**의 것이고 바이트는 **클릭
     *   시점**의 것이라, 그 사이 재게시가 있으면 "크기 불일치 — 기대 346706, 실제 346735"로
     *   죽는다(2026-09-04 실사고). 같은 버전으로 다시 게시하면 `notified` 억제 때문에 새
     *   알림도 뜨지 않아 그 창은 **영원히** 옛 기대값에 갇힌다.
     * ⚠ 재시도로 가리는 것이 아니다 — 기대값의 **출처를 바꾸는** 것이다. 실패하면 여기서
     *   멈추지 않고 원래 값으로 진행한다(그 경우의 검증 실패는 종전과 같이 드러난다).
     *
     * ⚠ **지금 배포본이 설치본보다 높지 않으면 `null`을 돌려 중단한다.** 재확인은 "지금 것을
     *   받는다"는 뜻이지 "무엇이든 받는다"가 아니다 — 알림 뒤 서버가 롤백하면(사고 대응 때
     *   실제로 한다) 사용자는 "새 버전이 있습니다"를 보고 눌렀는데 **더 낮은 버전이 깔린다.**
     *   설치가 끝난 뒤 문구에서야 드러나므로 동의한 적 없는 다운그레이드가 된다.
     */
    private async refreshed(info: ClientUpdateInfo): Promise<ClientUpdateInfo | null> {
        const url = latestUrlFrom(this.serverUrl, info);
        if (!url) return info;
        let fresh: ClientUpdateInfo | null = null;
        try {
            fresh = await vscode.window.withProgress({
                location: vscode.ProgressLocation.Notification,
                title: 'DeepAssist 최신 배포본 확인 중',
            }, async () => normalizeUpdateInfo(await fetchManifestJson(url)));
        } catch (err: any) {
            this.logger.log(
                `업데이트: 매니페스트 재확인 실패(옛 값으로 진행) — ${err?.message || err}`);
            return info;
        }
        if (!fresh) {
            this.logger.log('업데이트: 매니페스트 재확인 결과가 형태에 맞지 않음 — 옛 값으로 진행');
            return info;
        }
        if (fresh.version !== info.version || fresh.sha256 !== info.sha256
                || fresh.size !== info.size) {
            this.logger.log(
                `업데이트: 배포본이 그새 바뀌었습니다 — 알림 당시 v${info.version}`
                + `(${info.size}B · ${info.sha256.slice(0, 12)}…) → 지금 v${fresh.version}`
                + `(${fresh.size}B · ${fresh.sha256.slice(0, 12)}…)`);
            this.latest = fresh;
        }
        if (!isNewerVersion(fresh.version, this.current)) {
            const m = `서버의 배포본이 v${fresh.version}으로 내려갔습니다`
                + ` (설치본 v${this.current}) — 업데이트할 것이 없습니다`;
            this.logger.log(`업데이트: ${m}`);
            void vscode.window.showInformationMessage(`DeepAssist: ${m}`);
            return null;
        }
        return fresh;
    }

    /** 내려받아 검증·설치하고, 되면 리로드를 제안한다. 실패는 드러내고 수동 경로를 준다. */
    private async update(offered: ClientUpdateInfo): Promise<void> {
        const info = await this.refreshed(offered);
        if (!info) return;
        const url = downloadUrlFrom(this.serverUrl, info);
        if (!url) {
            const m = '다운로드 주소를 만들 수 없습니다 — 서버 URL이 비어 있습니다';
            this.logger.log(`⚠️ 업데이트: ${m}`);
            void vscode.window.showErrorMessage(`DeepAssist: ${m}`);
            return;
        }
        this.logger.log(`업데이트: v${info.version} 설치 시작 — ${url}`);
        const outcome = await this.installer.run(info, url);

        if (outcome.ok) {
            await this.context.globalState.update(PENDING_KEY, {
                version: info.version, from: this.current, via: outcome.via, path: outcome.path,
            });
            this.pendingReload = info.version;
            await this.promptReload();
            return;
        }
        if (outcome.cancelled) return;

        if (outcome.stage === 'download') {
            const RETRY = '다시 시도';
            const pickDl = await vscode.window.showErrorMessage(
                `DeepAssist 업데이트 내려받기 실패 — ${outcome.reason}. `
                + '서버의 배포본이 교체됐거나 연결이 끊겼을 수 있습니다.',
                RETRY, '브라우저로 열기');
            if (pickDl === RETRY) {
                await this.update(info);
            } else if (pickDl === '브라우저로 열기') {
                await vscode.env.openExternal(vscode.Uri.parse(url));
            }
            return;
        }

        const REVEAL = '파일 위치 열기';
        const COPY = '설치 명령 복사';
        const saved = outcome.path as string;
        const buttons = outcome.cliPath ? [REVEAL, COPY] : [REVEAL];
        const pick = await vscode.window.showErrorMessage(
            `DeepAssist 자동 업데이트 실패 — 내장 명령과 code CLI 양쪽 모두 (${outcome.reason}). `
            + '받아 둔 파일로 수동 설치하세요 — 확장 뷰 ··· → "Install from VSIX...".',
            ...buttons);

        if (pick === REVEAL) {
            await vscode.commands.executeCommand('revealFileInOS', vscode.Uri.file(saved));
        } else if (pick === COPY) {
            const cli = outcome.cliPath ? `"${outcome.cliPath}"` : 'code';
            const target = (outcome.cliArgs || []).map((x) => (x.startsWith('--') ? x : `"${x}"`)).join(' ');
            await vscode.env.clipboard.writeText(
                `${cli} ${target ? `${target} ` : ''}--install-extension "${saved}" --force`);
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
        this.pendingReload = '';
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

// ⚠ payload 형태 검사(`normalizeUpdateInfo`)는 `version.ts`에 있다 — vscode에 의존하지 않는
//   계약의 일부이고, `session_init`으로 오는 것과 `/api/client/latest`를 다시 읽어 오는 것이
//   **같은 검사**를 거쳐야 하기 때문이다.
