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
 *
 * **왜 프로바이더별인가.** 예전에는 키가 하나(`deepassist.apiKey`)라 프로바이더를 바꿔도
 * 같은 키가 따라갔다. URL·모델도 같은 문제였고, 실제로 OpenAI에 넣은 주소로 vLLM 연결
 * 테스트가 나가 401이 났다(2026-08-03). 프로바이더마다 자격증명이 다른 것이 정상이므로
 * 슬롯을 나눈다 — `deepassist.apiKey.<providerId>`.
 */

import * as vscode from 'vscode';

/** 프로바이더별 시크릿 키. 구 단일 키(SECRET_KEY_LEGACY)는 load에서 이관한다. */
const secretKeyOf = (provider: string) => `deepassist.apiKey.${provider}`;
const SECRET_KEY_LEGACY = 'deepassist.apiKey';
const LEGACY_SETTING = 'apiKey';

export class CredentialStore implements vscode.Disposable {
    /** providerId → key. SecretStorage는 열거 API가 없어 **읽은 것만** 채워진다. */
    private cached = new Map<string, string>();
    private subscription: vscode.Disposable | null = null;

    constructor(private context: vscode.ExtensionContext) {}

    /**
     * activate에서 **1회** 호출. 키체인에서 읽고, 없으면 구 `settings.json` 값을 이관한다.
     *
     * 이관 후에는 원본을 **모든 스코프에서 삭제**한다 — 남겨두면 평문 사본이 계속 존재하고,
     * `gtas.apiKey`가 package.json에서 빠졌으므로 VSCode가 "Unknown Configuration Setting"
     * 경고까지 띄운다.
     */
    async load(activeProvider: string, logger?: { log: (m: string) => void }): Promise<void> {
        await this.ensureLoaded(activeProvider, logger);

        // ── 구 단일 키 → 활성 프로바이더 슬롯으로 이관 ──
        // 키가 하나뿐이던 시절의 값이다. 어느 프로바이더 것인지 기록이 없으므로 **지금 선택된
        // 프로바이더**의 것으로 본다(키가 필요한 프로바이더는 실질적으로 하나였다).
        let legacySecret = '';
        try {
            legacySecret = (await this.context.secrets.get(SECRET_KEY_LEGACY)) || '';
        } catch (_) { /* 아래 settings.json 이관 경로가 남아 있다 */ }
        const legacy = legacySecret || this.readLegacySetting();
        if (legacy) {
            if (activeProvider && !this.cached.get(activeProvider)) {
                await this.set(activeProvider, legacy);
                logger?.log(`🔐 API Key를 ${activeProvider} 슬롯으로 이관했습니다.`);
            }
            if (legacySecret) {
                try {
                    await this.context.secrets.delete(SECRET_KEY_LEGACY);
                } catch (_) { /* 남아도 읽히지 않는다 — 다음 기동에 재시도 */ }
            }
            await this.clearLegacySetting();
        }

        // 다른 창에서 바뀐 값을 따라간다(캐시가 낡아 인증이 실패하는 것을 막는다).
        this.subscription = this.context.secrets.onDidChange(async (e) => {
            for (const provider of this.cached.keys()) {
                if (e.key !== secretKeyOf(provider)) continue;
                try {
                    this.cached.set(provider,
                        (await this.context.secrets.get(e.key)) || '');
                } catch (_) { /* 무시 — 다음 set()에서 복구된다 */ }
                return;
            }
        });
    }

    /**
     * 해당 프로바이더의 키를 캐시에 적재한다(이미 있으면 no-op).
     *
     * SecretStorage는 열거 API가 없어 "모두 미리 로드"가 불가능하다. 그래서 **쓰기 직전·
     * 표시 직전에** 이 함수로 데워 두고, 동기 `get()`은 데워진 캐시만 본다.
     */
    async ensureLoaded(provider: string, logger?: { log: (m: string) => void }): Promise<void> {
        if (!provider || this.cached.has(provider)) return;
        try {
            this.cached.set(provider, (await this.context.secrets.get(secretKeyOf(provider))) || '');
        } catch (e: any) {
            // 키체인 접근 실패(원격/컨테이너 등)는 치명적이지 않다 — 키 없이 동작하고
            // 사용자가 패널에 다시 입력하면 된다. 조용히 삼키지 않고 알린다.
            this.cached.set(provider, '');
            logger?.log(`⚠ SecretStorage 읽기 실패(${provider}): ${e?.message ?? e}`);
        }
    }

    /**
     * 동기 조회 — sendPrompt처럼 async가 될 수 없는 경로용.
     *
     * ⚠ `ensureLoaded()`로 데워지지 않은 프로바이더는 빈 문자열이 나온다(키체인이 동기
     *   조회를 지원하지 않는다). 그 경우 서버가 `.env` 키로 폴백하므로 "남의 키가 나가는"
     *   사고는 없다. 활성 프로바이더는 activate와 프로바이더 전환 시점에 데워 둔다.
     */
    get(provider: string): string {
        return this.cached.get(provider) || '';
    }

    /** 저장. 빈 값이면 키체인에서 삭제한다(빈 문자열을 남겨두지 않는다). */
    async set(provider: string, value: string): Promise<void> {
        if (!provider) return;
        const trimmed = (value || '').trim();
        this.cached.set(provider, trimmed);
        try {
            if (trimmed) await this.context.secrets.store(secretKeyOf(provider), trimmed);
            else await this.context.secrets.delete(secretKeyOf(provider));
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
        this.cached.clear();
    }
}
