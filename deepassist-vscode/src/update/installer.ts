/**
 * 확장 자동 업데이트 — 2단계(다운로드·검증·설치).
 *
 * 흐름: HTTP GET → sha256·크기 검증 → globalStorage에 저장 →
 * `workbench.extensions.installExtension`(파일 `Uri`) → 리로드 제안(호출부 판단).
 *
 * ⚠ **실패를 삼키지 않는다.** 어느 단계에서 왜 실패했는지 출력 채널과 에러 알림에 그대로
 *   내고, 내려받은 파일은 **지우지 않는다** — 수동 설치(Install from VSIX...)가 남은 경로다.
 *
 * ⚠ **런타임 미검증** — `workbench.extensions.installExtension`은 공식 API 문서에 없는 내장
 *   명령이다(파일 `Uri`를 받는 동작에 의존한다). 배포판·버전에 따라 실패할 수 있으므로
 *   실패 경로를 반드시 함께 노출한다. 여기를 고칠 때 그 경로를 지우지 말 것.
 *
 * 설계: docs/adr/0008-server-hosted-client-update.html
 */

import * as vscode from 'vscode';
import * as crypto from 'crypto';
import * as http from 'http';
import * as https from 'https';
import { URL } from 'url';
import { OutputChannelLogger } from '../providers/output-channel';
import { ClientUpdateInfo } from './version';

/** 응답이 시작되지 않거나 중간에 멎었을 때 포기하는 시간. */
const IDLE_TIMEOUT_MS = 30_000;
/** 리다이렉트 추적 상한. **같은 호스트로만** 따라간다(아래 참조). */
const MAX_REDIRECTS = 3;

export type InstallOutcome =
    | { ok: true; path: string }
    | { ok: false; reason: string; path?: string; cancelled?: boolean };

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
                return { ok: false, reason: '취소됨', cancelled: true };
            }
            const reason = String(err?.message || err);
            this.logger.log(`⚠️ 업데이트: 다운로드/검증 실패 — ${reason}`);
            return { ok: false, reason };
        }

        try {
            // VSCode가 확장 폴더에 풀고 "다시 로드하면 교체" 상태로 표시한다. 지금 실행 중인
            // 확장을 덮어쓰지 않으므로 이 세션은 그대로 계속 돈다.
            await vscode.commands.executeCommand(
                'workbench.extensions.installExtension', saved);
        } catch (err: any) {
            const reason = String(err?.message || err);
            this.logger.log(`⚠️ 업데이트: 설치 명령 실패 — ${reason}`);
            return { ok: false, reason, path: saved.fsPath };
        }

        this.logger.log(`업데이트: v${info.version} 설치 완료 — 창을 다시 로드하면 적용됩니다`);
        return { ok: true, path: saved.fsPath };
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
