/**
 * API Key 보관소 — VSCode SecretStorage(OS 키체인) 래퍼. **프로바이더별로 분리 보관**한다.
 *
 * **왜 필요한가.** 예전에는 키를 `gtas.apiKey`로 `settings.json`에 **평문 저장**했다.
 * Settings Sync를 켜면 클라우드로 동기화되고, 설정 파일을 공유하면 그대로 새어 나간다.
 * 인증 모드가 `byok`(Bring Your Own Key — 사용자가 가져온 자기 벤더 키로 실행)가 되면
 * 이 키는 실제 과금 자격증명이 되므로 노출 = 금전 피해다.
 *
 * **왜 프로바이더별인가(ADR-0005).** 키가 하나뿐일 때는 OpenAI에서 입력한 키가 vLLM을 골라도
 * 그대로 딸려 나갔다 — 사내 vLLM 엔드포인트로 **외부 벤더 자격증명이 새는** 경로다. 저장을
 * 프로바이더 단위로 쪼개면 "지금 고른 프로바이더의 키"만 존재하므로 누출이 구조적으로 없다.
 * 보관은 **비밀 하나에 JSON 맵**으로 한다 — 프로바이더 목록은 서버가 늦게(session_init)
 * 알려주므로, 키마다 별도 시크릿을 쓰면 `load()` 시점에 무엇을 읽어야 할지 알 수 없다.
 *
 * **왜 캐시를 두는가.** `SecretStorage`는 async인데 `WSClient.sendPrompt()`는 동기 경로다
 * (매 user_message에 provider_config를 동봉한다). sendPrompt를 async로 바꾸면 채팅 전송
 * 경로 전체가 파급되므로, 대신 **activate에서 1회 로드해 메모리에 캐시**하고 동기 `get()`을
 * 제공한다. 쓰기는 항상 async(`set()`)이며 캐시와 키체인을 함께 갱신한다.
 *
 * ⚠ 캐시는 이 확장 인스턴스의 것이다. 다른 창에서 값이 바뀌면 `onDidChange`로 동기화한다.
 *
 * ⚠ **실패를 조용히 넘기지 않는다.** 서버 `.env`에 공용 키가 있는 동안에는 이 경로가 끊겨도
 *   서버가 폴백으로 받아내 아무도 몰랐다(`llm/base.py resolve()` = `클라 입력 or .env`).
 *   `.env`를 비우는 순간 이 경로가 **유일한** 키 전달 수단이 되므로, 읽기/저장 실패는 반드시
 *   드러나야 한다. 두 규칙을 지킬 것:
 *     ① 읽기는 **실패**와 **정말 비었음**을 구분한다(`ReadResult`) — 합치면 `onDidChange`가
 *        방금 저장한 키를 스스로 지운다.
 *     ② 저장 실패는 로그 + 사용자 알림으로 알린다 — 캐시로 이번 세션만 동작하고 재시작하면
 *        사라지는데, 그 사실을 모르면 "키를 넣었는데 안 된다"로만 보인다.
 */

import * as vscode from 'vscode';

const SECRET_KEY = 'deepassist.apiKeys';        // { [providerId]: key }
const LEGACY_SECRET_KEY = 'deepassist.apiKey';  // 단일 키 시절(≤ v0.1.15)
const LEGACY_SETTING = 'apiKey';                // 평문 settings.json 시절

type KeyMap = Record<string, string>;

/** 읽기 결과 — **실패**와 **정말 비었음**을 구분한다. 둘을 합치면 캐시를 지워도 되는지 알 수 없다. */
type ReadResult = { ok: true; map: KeyMap } | { ok: false; error: string };

interface Logger { log: (m: string) => void }

export class CredentialStore implements vscode.Disposable {
    private cached: KeyMap = {};
    private subscription: vscode.Disposable | null = null;
    // ⚠ logger를 인스턴스가 들고 있어야 하는 이유: 예전에는 `load(logger)`만 받아서
    //   `set()` → `writeMap()` 경로가 logger 없이 돌았고, catch 블록의 `logger?.log(...)`가
    //   **아무 일도 하지 않았다**. 키체인 저장 실패가 완전 무음이 되어, 사용자는 키를
    //   입력했다고 믿고 서버는 키가 없다고 답하는 상태가 됐다.
    private logger: Logger | null = null;
    // 저장 실패 안내를 매 입력마다 띄우지 않기 위한 래치. 저장이 한 번 성공하면 풀린다.
    private warnedWriteFailure = false;
    // 프로바이더 없이 조회된 경우의 안내 래치(매 프롬프트마다 찍지 않는다).
    private warnedEmptyProvider = false;

    constructor(private context: vscode.ExtensionContext) {}

    /**
     * activate에서 **1회** 호출. 키체인에서 읽고, 구 저장형태를 이관한다.
     *
     * 이관 경로는 둘이다:
     *  ① `settings.json`의 평문 `gtas.apiKey` → 키체인 (읽은 뒤 모든 스코프에서 삭제).
     *  ② 단일 키 시크릿 `deepassist.apiKey` → **그 시점에 선택돼 있던 프로바이더**의 키.
     *     프로바이더 이름을 코드에 박지 않으려고 `gtas.llmProvider`를 근거로 삼는다.
     *     선택된 프로바이더가 없으면 귀속시킬 곳이 없으므로 버린다(사용자가 다시 입력).
     */
    async load(logger?: Logger): Promise<void> {
        this.logger = logger ?? null;
        const first = await this.readMap();
        // 기동 시점에는 보존할 캐시가 없으므로 실패해도 빈 맵으로 출발한다 — 다만 그 사실을
        // **반드시 남긴다**. 이 줄이 없으면 "키가 저장이 안 되는 환경"이라는 진단 단서가
        // 어디에도 남지 않는다(키체인 없는 리눅스·Remote-SSH·컨테이너).
        this.cached = first.ok ? first.map : {};

        const legacyProvider = vscode.workspace
            .getConfiguration('gtas').get<string>('llmProvider', '') || '';
        const legacySecret = await this.readLegacySecret();
        const legacyPlain = this.readLegacySetting();
        const legacy = legacySecret || legacyPlain;

        if (legacy && legacyProvider && !this.cached[legacyProvider]) {
            this.cached[legacyProvider] = legacy;
            await this.writeMap();
            logger?.log(`🔐 API Key를 ${legacyProvider} 전용으로 이관했습니다.`);
        }
        if (legacySecret) await this.clearLegacySecret();
        if (legacyPlain) await this.clearLegacySetting();

        // 다른 창에서 바뀐 값을 따라간다(캐시가 낡아 인증이 실패하는 것을 막는다).
        //
        // ⚠ 읽기에 **실패하면 캐시를 건드리지 않는다.** 이 이벤트는 우리 자신의 `store()`
        //   로도 발화하므로, 실패를 빈 맵으로 취급하면 **방금 저장에 성공한 키를 곧바로
        //   스스로 지운다**(저장 → onDidChange → 읽기 실패 → cached = {}). 그 상태에서
        //   sendPrompt는 빈 키를 보내고 서버는 "키 없음"으로 턴을 거부한다.
        this.subscription = this.context.secrets.onDidChange(async (e) => {
            if (e.key !== SECRET_KEY) return;
            const result = await this.readMap();
            if (!result.ok) {
                this.logger?.log(
                    '⚠ SecretStorage 변경 통지를 받았으나 재읽기에 실패했습니다 — '
                    + '기존 캐시를 유지합니다(덮어쓰면 저장된 키를 잃습니다).');
                return;
            }
            this.cached = result.map;
        });
    }

    /**
     * 동기 조회 — sendPrompt처럼 async가 될 수 없는 경로용. 없으면 빈 문자열.
     *
     * ⚠ **프로바이더가 빈 값이면 조회 자체가 성립하지 않는다.** 키는 프로바이더별로
     *   보관되므로(ADR-0005) `get('')`은 언제나 빈 문자열이고, 그러면 서버는 "키 없음"으로
     *   턴을 거부한다. 이 상태는 **키 문제가 아니라 프로바이더 선택이 유실된 것**이므로
     *   조용히 넘기면 진단이 정반대 방향으로 간다(2026-08-11 실사고: settings.json 쓰기
     *   실패로 gtas.llmProvider가 ""가 되어 키를 다른 칸에서 찾았다).
     */
    get(provider: string): string {
        if (!provider) {
            if (!this.warnedEmptyProvider) {
                this.warnedEmptyProvider = true;
                this.logger?.log(
                    '⚠ 프로바이더가 비어 있어 API Key를 조회할 수 없습니다 — 키 문제가 아니라 '
                    + '프로바이더 선택이 전달되지 않은 것입니다. '
                    + 'gtas.llmProvider 저장 실패(User settings.json의 JSON 오류 등)를 확인하세요.');
            }
            return '';
        }
        this.warnedEmptyProvider = false;
        return this.cached[provider] || '';
    }

    /** 프로바이더별 전체 맵(설정 패널 초기화용). 사본을 준다. */
    all(): KeyMap {
        return { ...this.cached };
    }

    /**
     * 저장. 빈 값이면 그 프로바이더 항목을 지운다(빈 문자열을 남겨두지 않는다).
     *
     * @returns 키체인까지 실제로 기록됐는지. **호출부가 "저장됨"을 표시하려면 이 값을
     *   봐야 한다** — 메모리 캐시는 항상 갱신되므로 반환값 없이는 성공과 실패가 같아 보이고,
     *   UI가 사실과 어긋난 확인을 사용자에게 보여주게 된다.
     */
    async set(provider: string, value: string): Promise<boolean> {
        if (!provider) return false;
        const trimmed = (value || '').trim();
        if (trimmed) this.cached[provider] = trimmed;
        else delete this.cached[provider];
        return this.writeMap();
    }

    private async readMap(): Promise<ReadResult> {
        try {
            const raw = (await this.context.secrets.get(SECRET_KEY)) || '';
            if (!raw) return { ok: true, map: {} };
            const parsed = JSON.parse(raw);
            // ⚠ 형태가 깨진 것은 **읽기 실패**로 분류한다. "비었다"로 취급하면 호출부가
            //   캐시를 지워도 된다고 오판한다 — 손상된 JSON은 아직 키가 있을 수 있다.
            if (!parsed || typeof parsed !== 'object') {
                return { ok: false, error: 'JSON 형태가 올바르지 않습니다' };
            }
            const out: KeyMap = {};
            for (const [k, v] of Object.entries(parsed)) {
                if (typeof v === 'string' && v) out[k] = v;
            }
            return { ok: true, map: out };
        } catch (e: any) {
            // 키체인 접근 실패(원격/컨테이너 등)나 손상된 JSON. 조용히 삼키지 않는다.
            const error = String(e?.message ?? e);
            this.logger?.log(`⚠ SecretStorage 읽기 실패: ${error}`);
            return { ok: false, error };
        }
    }

    /**
     * 캐시를 키체인에 반영한다.
     *
     * ⚠ **실패를 삼키지 않는다.** 이번 세션은 메모리 캐시로 계속 동작하지만, 창을 닫으면
     *   키가 사라진다 — 사용자에게는 "분명히 키를 넣었는데 다음에 켜니 안 된다"로 보인다.
     *   로그만으로는 사용자가 보지 않으므로 **알림까지** 띄운다(저장이 성공할 때까지 1회).
     */
    private async writeMap(): Promise<boolean> {
        try {
            if (Object.keys(this.cached).length) {
                await this.context.secrets.store(SECRET_KEY, JSON.stringify(this.cached));
            } else {
                await this.context.secrets.delete(SECRET_KEY);
            }
            this.warnedWriteFailure = false;
            return true;
        } catch (e: any) {
            const error = String(e?.message ?? e);
            this.logger?.log(`⚠ SecretStorage 저장 실패: ${error}`);
            if (this.warnedWriteFailure) return false;
            this.warnedWriteFailure = true;
            void vscode.window.showWarningMessage(
                'DeepAssist: API Key를 OS 키체인에 저장하지 못했습니다. '
                + `이번 창에서는 동작하지만 재시작하면 사라집니다. (${error})`);
            return false;
        }
    }

    private async readLegacySecret(): Promise<string> {
        try {
            return ((await this.context.secrets.get(LEGACY_SECRET_KEY)) || '').trim();
        } catch (e: any) {
            // 이관 실패는 치명적이지 않다(사용자가 다시 입력하면 된다). 다만 여기가 실패하면
            // 키체인 자체가 동작하지 않는 환경이라는 신호이므로 삼키지 않고 남긴다.
            this.logger?.log(`⚠ SecretStorage 구 키 읽기 실패: ${e?.message ?? e}`);
            return '';
        }
    }

    private async clearLegacySecret(): Promise<void> {
        try {
            await this.context.secrets.delete(LEGACY_SECRET_KEY);
        } catch (_) { /* 다음 기동에 다시 시도된다 */ }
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
        this.cached = {};
    }
}
