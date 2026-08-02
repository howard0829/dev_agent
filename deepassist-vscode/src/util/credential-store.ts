/**
 * API Key 보관소 — VSCode SecretStorage(OS 키체인) 래퍼.
 *
 * **왜 필요한가.** 예전에는 키를 `gtas.apiKey`로 `settings.json`에 **평문 저장**했다.
 * Settings Sync를 켜면 클라우드로 동기화되고, 설정 파일을 공유하면 그대로 새어 나간다.
 * 인증 모드가 `byok`(Bring Your Own Key — 사용자가 가져온 자기 벤더 키로 실행)가 되면
 * 이 키는 실제 과금 자격증명이 되므로 노출 = 금전 피해다.
 *
 * **왜 캐시를 두는가.** `SecretStorage`는 async인데 `WSClient.sendPrompt()`는 동기 경로다
 * (매 user_message에 provider_config를 동봉한다). sendPrompt를 async로 바꾸면 채팅 전송
 * 경로 전체가 파급되므로, 대신 **activate에서 1회 로드해 메모리에 캐시**하고 동기 `get()`을
 * 제공한다. 쓰기는 항상 async(`set()`)이며 캐시와 키체인을 함께 갱신한다.
 *
 * ⚠ 캐시는 이 확장 인스턴스의 것이다. 다른 창에서 값이 바뀌면 `onDidChange`로 동기화한다.
 */

import * as vscode from 'vscode';

const SECRET_KEY = 'deepassist.apiKey';
const LEGACY_SETTING = 'apiKey';

export class CredentialStore implements vscode.Disposable {
    private cached = '';
    private subscription: vscode.Disposable | null = null;

    constructor(private context: vscode.ExtensionContext) {}

    /**
     * activate에서 **1회** 호출. 키체인에서 읽고, 없으면 구 `settings.json` 값을 이관한다.
     *
     * 이관 후에는 원본을 **모든 스코프에서 삭제**한다 — 남겨두면 평문 사본이 계속 존재하고,
     * `gtas.apiKey`가 package.json에서 빠졌으므로 VSCode가 "Unknown Configuration Setting"
     * 경고까지 띄운다.
     */
    async load(logger?: { log: (m: string) => void }): Promise<void> {
        let value = '';
        try {
            value = (await this.context.secrets.get(SECRET_KEY)) || '';
        } catch (e: any) {
            // 키체인 접근 실패(원격/컨테이너 등)는 치명적이지 않다 — 키 없이 동작하고
            // 사용자가 패널에 다시 입력하면 된다. 조용히 삼키지 않고 알린다.
            logger?.log(`⚠ SecretStorage 읽기 실패: ${e?.message ?? e}`);
        }

        const legacy = this.readLegacySetting();
        if (legacy) {
            if (!value) {
                value = legacy;
                try {
                    await this.context.secrets.store(SECRET_KEY, value);
                    logger?.log('🔐 API Key를 settings.json → OS 키체인으로 이관했습니다.');
                } catch (e: any) {
                    logger?.log(`⚠ SecretStorage 저장 실패: ${e?.message ?? e}`);
                }
            }
            await this.clearLegacySetting();
        }

        this.cached = value;
        // 다른 창에서 바뀐 값을 따라간다(캐시가 낡아 인증이 실패하는 것을 막는다).
        this.subscription = this.context.secrets.onDidChange(async (e) => {
            if (e.key !== SECRET_KEY) return;
            try {
                this.cached = (await this.context.secrets.get(SECRET_KEY)) || '';
            } catch (_) { /* 무시 — 다음 set()에서 복구된다 */ }
        });
    }

    /** 동기 조회 — sendPrompt처럼 async가 될 수 없는 경로용. */
    get(): string {
        return this.cached;
    }

    /** 저장. 빈 값이면 키체인에서 삭제한다(빈 문자열을 남겨두지 않는다). */
    async set(value: string): Promise<void> {
        this.cached = (value || '').trim();
        try {
            if (this.cached) await this.context.secrets.store(SECRET_KEY, this.cached);
            else await this.context.secrets.delete(SECRET_KEY);
        } catch (_) {
            // 저장 실패해도 이번 세션은 캐시로 동작한다. 다음 기동에 다시 입력받는다.
        }
    }

    /** `settings.json`에 남은 구 평문 키를 모든 스코프에서 읽어본다. */
    private readLegacySetting(): string {
        const cfg = vscode.workspace.getConfiguration('gtas');
        const inspected = cfg.inspect<string>(LEGACY_SETTING);
        const candidates = [
            inspected?.workspaceFolderValue,
            inspected?.workspaceValue,
            inspected?.globalValue,
            cfg.get<string>(LEGACY_SETTING),
        ];
        for (const candidate of candidates) {
            if (typeof candidate === 'string' && candidate.trim()) return candidate.trim();
        }
        return '';
    }

    private async clearLegacySetting(): Promise<void> {
        const cfg = vscode.workspace.getConfiguration('gtas');
        for (const scope of [
            vscode.ConfigurationTarget.Global,
            vscode.ConfigurationTarget.Workspace,
            vscode.ConfigurationTarget.WorkspaceFolder,
        ]) {
            try {
                await cfg.update(LEGACY_SETTING, undefined, scope);
            } catch (_) {
                // 워크스페이스 미오픈 등 — 무시
            }
        }
    }

    dispose(): void {
        this.subscription?.dispose();
        this.subscription = null;
        this.cached = '';
    }
}
