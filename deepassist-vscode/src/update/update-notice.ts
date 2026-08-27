/**
 * 확장 자동 업데이트 — 1단계(알림).
 *
 * 서버가 `session_init.client_update`로 최신 배포본을 알려주면, 지금 설치본과 비교해
 * **새 버전일 때만** 알림을 띄우고 브라우저로 vsix를 내려받게 한다. 자동 설치(다운로드·
 * 무결성 검증·`workbench.extensions.installExtension`)는 2단계다 — ADR-0008 §단계.
 *
 * 설계 원칙 셋:
 *   · 폴링하지 않는다 — 이미 있는 핸드셰이크에 얹으므로 접속·재접속 때 자연히 확인된다.
 *   · 다운로드 호스트는 **내가 붙어 있는 서버**에서만 파생한다(`version.ts` 참조).
 *   · 결정은 전부 출력 채널에 남긴다. "알림이 안 뜬다"의 원인이 버전인지 건너뛰기인지
 *     서버 미게시인지 로그만 보고 갈릴 수 있어야 한다.
 */

import * as vscode from 'vscode';
import { OutputChannelLogger } from '../providers/output-channel';
import {
    ClientUpdateInfo, downloadUrlFrom, isNewerVersion, isValidVersion,
} from './version';

/** "이 버전은 건너뛴다"를 기억하는 globalState 키. 값은 건너뛴 버전 문자열. */
const SKIP_KEY = 'deepassist.skippedUpdateVersion';

export class UpdateNotifier {
    private latest: ClientUpdateInfo | null = null;
    /** 이 창에서 이미 알린 버전 — 재연결마다 같은 알림이 다시 뜨는 것을 막는다. */
    private notified = '';

    constructor(
        private readonly context: vscode.ExtensionContext,
        private readonly logger: OutputChannelLogger,
        private readonly serverUrl: string,
    ) {}

    /** 지금 설치된 확장 버전. package.json의 version 그대로. */
    private get current(): string {
        return String(this.context.extension?.packageJSON?.version || '0.0.0');
    }

    /** `session_init` 수신 훅. 배포본이 없으면 필드 자체가 없다(= 구버전 서버 · 미게시). */
    handleSessionInit(payload: any): void {
        const info = normalize(payload?.client_update);
        if (!info) {
            // 서버가 안 알려준 것과 "최신"은 다르다. 조용히 지나가되 근거는 남긴다.
            this.logger.log('업데이트: 서버가 배포본을 알리지 않음 (미게시 또는 구버전 서버)');
            return;
        }
        this.latest = info;
        void this.maybeNotify(false);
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

        if (!manual) {
            if (this.notified === info.version) return;   // 재연결마다 뜨지 않게
            const skipped = this.context.globalState.get<string>(SKIP_KEY, '');
            if (skipped === info.version && !stale) {
                this.logger.log(`업데이트: v${info.version} — 사용자가 건너뛰기로 지정함`);
                return;
            }
            this.notified = info.version;
        }

        this.logger.log(
            `업데이트: 새 버전 v${info.version} 사용 가능 (설치 v${current}`
            + `${stale ? ' · 서버 최소 요구 v' + info.min_version : ''})`);

        const detail = info.notes ? ` — ${info.notes}` : '';
        const message = stale
            ? `DeepAssist v${info.version}로 업데이트가 필요합니다 (설치 v${current}, `
              + `서버 최소 요구 v${info.min_version})${detail}`
            : `DeepAssist 새 버전 v${info.version}이 있습니다 (설치 v${current})${detail}`;

        const SKIP = '이 버전 건너뛰기';
        const buttons = stale ? ['다운로드', '나중에'] : ['다운로드', '나중에', SKIP];
        const pick = stale
            ? await vscode.window.showWarningMessage(message, ...buttons)
            : await vscode.window.showInformationMessage(message, ...buttons);

        if (pick === '다운로드') {
            await this.download(info);
        } else if (pick === SKIP) {
            await this.context.globalState.update(SKIP_KEY, info.version);
            this.logger.log(`업데이트: v${info.version} 건너뛰기로 기록 (다음 버전에는 다시 알림)`);
        }
    }

    private async download(info: ClientUpdateInfo): Promise<void> {
        const url = downloadUrlFrom(this.serverUrl, info);
        if (!url) {
            // 주소를 못 만들면 원인을 그대로 노출한다. 조용히 넘어가면 사용자는 버튼이
            // 먹통이라고만 느낀다.
            const m = `업데이트: 다운로드 주소를 만들 수 없음 — 서버 URL이 비어 있습니다`;
            this.logger.log(`⚠️ ${m}`);
            void vscode.window.showErrorMessage(`DeepAssist: ${m}`);
            return;
        }
        this.logger.log(`업데이트: 다운로드 열기 ${url}`);
        await vscode.env.openExternal(vscode.Uri.parse(url));

        const COPY = '설치 명령 복사';
        const pick = await vscode.window.showInformationMessage(
            `DeepAssist ${info.filename} 다운로드를 시작했습니다. 받은 파일을 `
            + `확장 뷰의 ··· → "Install from VSIX..."로 설치하거나 아래 명령을 실행하세요. `
            + `설치 후 창을 다시 로드하면 적용됩니다.`,
            COPY);
        if (pick === COPY) {
            await vscode.env.clipboard.writeText(
                `code --install-extension <다운로드 폴더>/${info.filename}`);
        }
    }
}

/** 서버 payload를 신뢰하지 않고 형태를 확인한다 — 하나라도 어긋나면 통째로 무시. */
function normalize(raw: any): ClientUpdateInfo | null {
    if (!raw || typeof raw !== 'object') return null;
    const version = String(raw.version || '').trim();
    const filename = String(raw.filename || '').trim();
    if (!isValidVersion(version) || !filename.endsWith('.vsix')) return null;
    const info: ClientUpdateInfo = {
        version,
        filename,
        sha256: String(raw.sha256 || '').trim(),
        size: Number(raw.size) || 0,
    };
    if (typeof raw.download_path === 'string') info.download_path = raw.download_path;
    if (typeof raw.notes === 'string' && raw.notes.trim()) info.notes = raw.notes.trim();
    if (isValidVersion(raw.min_version)) info.min_version = String(raw.min_version).trim();
    return info;
}
