/**
 * DeepAssist 설정 webview.
 *
 * - LLM 프로바이더 + LLM 모델 + API Key (Base URL은 서버 `.env`가 유일한 출처 — ADR-0005)
 * - 연결 테스트 (서버 경유 WS 메시지 — test_llm_connection)
 * - VSCode Settings의 gtas.* 와 양방향 동기화
 *
 * ⚠ **설정은 프로바이더 단위로 보관한다**(ADR-0005). 예전에는 `gtas.model` 하나를 모든
 *   프로바이더가 공유해서, vLLM에서 고른 모델이 OpenAI로 바꿔도 그대로 따라갔다. 그걸
 *   "프로바이더가 바뀌면 model을 지운다"로 덮어 왔는데, 그건 **원인(공유 저장소)을 두고
 *   증상만 지운 것**이라 되돌아올 때 이전 값도 함께 잃었다. 지금은 `gtas.providerConfigs`가
 *   프로바이더별 칸을 갖고, API Key도 `CredentialStore`가 프로바이더별로 나눠 보관한다.
 */

import * as vscode from 'vscode';
import { randomUUID } from 'crypto';
import { loadWebviewHtml } from '../util/webview-html';
import { WSClient } from '../connection/ws-client';
import { CredentialStore } from '../util/credential-store';

interface PendingTest {
    resolve: (result: { ok: boolean; message: string }) => void;
    timer: ReturnType<typeof setTimeout>;
}

/**
 * 서버가 내려주는 입력란 렌더링 규칙 (ADR-0003).
 *
 * ⚠ 플래그는 **프로바이더마다 실제로 다른 것**만 남긴다(ADR-0005). Base URL은 이제 어떤
 *   프로바이더에서도 입력하지 않고(서버 `.env`), 모델은 어떤 프로바이더에서도 텍스트로
 *   입력하므로 `editable_base_url`·`supports_model_listing`은 폐기됐다.
 */
interface ProviderCapabilities {
    needs_api_key: boolean;
}

/** 프로바이더별로 따로 보관하는 값(`gtas.providerConfigs`). */
interface ProviderConfig {
    model?: string;
}

/**
 * 무엇이 오든 `{ id: { model } }`로 정규화한다.
 * settings.json은 손편집될 수 있고 webview 메시지도 그대로 믿지 않는다.
 */
function normalizeConfigs(raw: any): Record<string, ProviderConfig> {
    if (!raw || typeof raw !== 'object') return {};
    const out: Record<string, ProviderConfig> = {};
    for (const [id, value] of Object.entries(raw)) {
        if (value && typeof value === 'object') {
            out[id] = { model: String((value as any).model ?? '') };
        }
    }
    return out;
}

interface ProviderMeta {
    id: string;
    label?: string;
    visible: boolean;
    enabled: boolean;
    default_url: string;
    default_model: string;
    default_api_key?: string;
    has_env_api_key?: boolean;
    capabilities?: ProviderCapabilities;
}

// ⚠ 하드코딩 목록을 두지 않는다 — 프로바이더의 단일 출처는 서버 llm/registry.py이고
//   session_init.config.providers로 내려온다. 여기에 기본값을 두면 서버와 조용히 드리프트하고,
//   프로바이더를 추가할 때마다 vsix를 다시 배포해야 한다.
const DEFAULT_PROVIDERS: ProviderMeta[] = [];

export class SettingsViewProvider implements vscode.WebviewViewProvider {
    public static readonly viewType = 'gtas.settingsView';

    private view?: vscode.WebviewView;
    private providers: ProviderMeta[] = [...DEFAULT_PROVIDERS];
    private defaultProvider = '';   // 서버 .env(DEEPASSIST_DEFAULT_PROVIDER) — 미선택 시 기본
    private pendingTests: Map<string, PendingTest> = new Map();
    // 모델 목록 조회 — 최신 요청 id만 추적(사용자가 빠르게 바꾸면 이전 결과는 버린다).
    private pendingModelsFetch: string | null = null;

    constructor(
        private context: vscode.ExtensionContext,
        private wsClient: WSClient,
        // API Key는 settings.json이 아니라 OS 키체인에 있다(평문 저장 금지).
        private credentials: CredentialStore,
    ) {}

    resolveWebviewView(webviewView: vscode.WebviewView): void {
        this.view = webviewView;

        webviewView.webview.options = {
            enableScripts: true,
            localResourceRoots: [
                vscode.Uri.joinPath(this.context.extensionUri, 'webview'),
            ],
        };

        webviewView.webview.html = this._getHtml(webviewView.webview);

        webviewView.webview.onDidReceiveMessage(async (msg) => {
            switch (msg.type) {
                case 'webview_ready':
                    this._sendInit();
                    break;

                case 'persist_config':
                    await this._persistConfig(msg.config);
                    break;

                case 'request_models':
                    this._fetchModels(msg.provider || '');
                    break;

                case 'test_connection':
                    await this._testConnection(msg);
                    break;
            }
        });
    }

    /**
     * session_init.payload.config의 프로바이더 목록 + 기본 활성 프로바이더를 webview에 전달.
     *
     * 기본 프로바이더(.env DEEPASSIST_DEFAULT_PROVIDER)는 "미선택 시 기본"이다. 사용자가
     * 설정 패널에서 명시적으로 고른 값이 있으면 그 값이 우선한다. 이를 위해 gtas.llmProvider의
     * globalValue가 없거나 "이전에 .env로 자동 시드한 값 그대로"일 때만 서버 기본값으로 시드한다
     * → .env를 바꾸면 (사용자가 UI에서 직접 고르지 않은 한) 다음 연결에 반영된다.
     */
    setProvidersFromServer(providers: ProviderMeta[], defaultProvider?: string): void {
        this.providers = providers;
        if (defaultProvider) {
            this.defaultProvider = defaultProvider;
            this._seedDefaultProvider(defaultProvider);
        }
        // 연결(재연결)마다 모델을 서버 `.env` 값으로 되돌린다 — API Key는 건드리지 않는다.
        void this._resetModelsToServerDefaults(providers).then(() => {
            this.view?.webview.postMessage({
                type: 'session_config',
                payload: {
                    providers,
                    default_provider: this.defaultProvider,
                    provider_configs: this._readProviderConfigs(),
                },
            });
        });
    }

    /**
     * 서버 연결마다 **모델 칸을 서버 `.env` 값으로 초기화**한다.
     *
     * **왜.** 모델 이름의 유효성은 서버 쪽 LiteLLM `model_name`에 달려 있다(ADR-0004).
     * 서버 설정이 바뀌면 클라 `settings.json`에 남은 이름은 그 순간 유효하지 않은 값이 되고,
     * 실행에서 404가 날 때까지 아무도 모른다. 연결 시점에 서버가 알려준 값으로 되돌리면
     * "UI에 보이는 모델 = 지금 서버에서 도는 모델"이 항상 성립한다.
     *
     * ⚠ **API Key는 되돌리지 않는다** — 사용자 자격증명이고 서버가 대신 정할 수 있는 값이
     *   아니다(`.env` 키는 폴백일 뿐). 키까지 초기화하면 매 재연결마다 재입력이 된다.
     *
     * 목록에서 사라진 프로바이더의 칸은 함께 지운다(폐기된 프로바이더의 stale 값 방지).
     */
    private async _resetModelsToServerDefaults(providers: ProviderMeta[]): Promise<void> {
        if (!providers.length) return;
        const next: Record<string, ProviderConfig> = {};
        for (const p of providers) {
            next[p.id] = { model: p.default_model || '' };
        }
        await this._writeProviderConfigs(next);
    }

    /** .env 기본 프로바이더를 gtas.llmProvider에 시드(사용자 명시 선택은 보존). */
    private _seedDefaultProvider(defaultProvider: string): void {
        const cfg = vscode.workspace.getConfiguration('gtas');
        const current = cfg.inspect<string>('llmProvider')?.globalValue;   // 미설정이면 undefined
        const seeded = this.context.globalState.get<string>('deepassist.seededProvider');
        // 미설정이거나, 직전 .env 시드값 그대로(=사용자가 안 바꿈)면 새 .env 기본값으로 갱신.
        if (current === undefined || current === seeded) {
            if (current !== defaultProvider) {
                cfg.update('llmProvider', defaultProvider, vscode.ConfigurationTarget.Global)
                    .then(undefined, () => { /* 쓰기 불가 무시 */ });
            }
            this.context.globalState.update('deepassist.seededProvider', defaultProvider);
        }
    }

    private _sendInit(): void {
        const cfg = vscode.workspace.getConfiguration('gtas');
        // 사용자가 명시적으로 고른 값이 없으면 서버 .env 기본 프로바이더로 초기화.
        // (session_init이 패널 열기보다 늦게 와서 아직 시드가 안 됐을 수 있으므로 여기서도 보정.)
        const userProvider = cfg.inspect<string>('llmProvider')?.globalValue;
        const llmProvider = userProvider ?? this.defaultProvider ?? cfg.get<string>('llmProvider', '');
        this.view?.webview.postMessage({
            type: 'init',
            payload: {
                // ⚠ 하드코딩 기본값을 넣지 말 것 — 저장값이 없으면 빈 문자열이어야 webview가
                //   서버 .env(default_*)로 채운다. 여기에 값을 두면 .env가 영원히 무시된다.
                config: {
                    serverUrl: cfg.get<string>('serverUrl', ''),
                    llmProvider,
                    // 프로바이더별 칸. 키는 settings.json이 아니라 키체인에서 온다.
                    providerConfigs: this._readProviderConfigs(),
                    apiKeys: this.credentials.all(),
                },
                providers: this.providers,
                default_provider: this.defaultProvider,
            },
        });
    }

    /** `gtas.providerConfigs` 읽기. 형태가 깨져 있으면 빈 맵(설정 파일은 손편집될 수 있다). */
    private _readProviderConfigs(): Record<string, ProviderConfig> {
        return normalizeConfigs(vscode.workspace.getConfiguration('gtas')
            .get<Record<string, ProviderConfig>>('providerConfigs', {}));
    }

    private async _writeProviderConfigs(next: Record<string, ProviderConfig>): Promise<void> {
        await this._updateGlobalOnly('providerConfigs', next);
    }

    /**
     * 설정 하나를 Global에 쓰고, 워크스페이스/폴더 스코프에 남은 값을 제거한다.
     *
     * 남아 있으면 `sendPrompt`의 병합 읽기(`cfg.get`)가 Global보다 워크스페이스를 우선해,
     * 설정 패널에서 고른 것과 실제 실행 대상이 갈리는 회귀가 발생한다(과거 실측 사고).
     * provider/모델의 per-workspace 분리는 쓰지 않는다.
     */
    private async _updateGlobalOnly(key: string, value: any): Promise<void> {
        const cfg = vscode.workspace.getConfiguration('gtas');
        try {
            await cfg.update(key, value, vscode.ConfigurationTarget.Global);
        } catch (_) {
            // package.json에 없는 키 등 — 무시
        }
        for (const scope of [
            vscode.ConfigurationTarget.Workspace,
            vscode.ConfigurationTarget.WorkspaceFolder,
        ]) {
            try {
                const inspected = cfg.inspect(key);
                const shadowing = scope === vscode.ConfigurationTarget.Workspace
                    ? inspected?.workspaceValue !== undefined
                    : inspected?.workspaceFolderValue !== undefined;
                if (shadowing) await cfg.update(key, undefined, scope);
            } catch (_) {
                // 워크스페이스 미오픈 등으로 쓰기 불가 시 무시
            }
        }
    }

    /**
     * webview가 보낸 "현재 프로바이더의 값"을 저장한다.
     *
     * ⚠ 프로바이더 전환 시 model을 지우는 처리를 되살리지 말 것 — 그건 저장소를 공유하던
     *   시절의 회피였고, 지금은 프로바이더마다 칸이 따로 있어 서로 섞이지 않는다(ADR-0005).
     */
    private async _persistConfig(c: any): Promise<void> {
        const provider = (c.llmProvider || '') as string;
        // ⚠ apiKey는 settings.json에 쓰지 말 것 — 평문으로 남는다. 키체인으로만 저장한다.
        //    현재 프로바이더 것만 온다(webview가 나머지 비밀을 왕복시키지 않는다).
        if (c.apiKey !== undefined && provider) await this.credentials.set(provider, c.apiKey);
        // 모델은 전체 맵으로 온다 — 전환 직전 타이핑한 값이 이벤트 순서에 따라 유실되지 않게.
        if (c.providerConfigs) await this._writeProviderConfigs(normalizeConfigs(c.providerConfigs));
        for (const [key, value] of [
            ['serverUrl', c.serverUrl],
            ['llmProvider', c.llmProvider],
        ] as [string, any][]) {
            if (value === undefined) continue;
            await this._updateGlobalOnly(key, value);
        }
    }

    /**
     * 모델 **참고 목록** 조회 — 서버 경유(WS). 출처는 LiteLLM의 model_name이다(ADR-0004).
     *
     * 모델은 셀렉트가 아니라 텍스트로 입력하므로(ADR-0005) 이 목록은 입력란 아래 힌트로만
     * 쓰인다. 그래도 조회를 남기는 이유: 유효한 이름이 무엇인지 보이지 않으면 사용자가
     * 추측해서 적고, 틀린 이름은 실행 시점 404로만 드러난다.
     *
     * 클라이언트가 직접 LLM에 붙지 않는 이유: vLLM/LiteLLM이 서버 사내망에만 있고
     * 클라이언트는 외부에서 WS만 붙는 토폴로지에서도 동작해야 하기 때문. 미연결이면 빈 목록.
     */
    private _fetchModels(provider: string): void {
        if (!this.wsClient.isConnected) {
            this._postModels([], 'DeepAssist 서버에 연결되어 있지 않습니다.');
            return;
        }
        const id = randomUUID();
        this.pendingModelsFetch = id;
        const sent = this.wsClient.send('fetch_models', id, { provider });
        if (!sent) {
            this.pendingModelsFetch = null;
            this._postModels([], '모델 목록 요청을 보내지 못했습니다.');
        }
    }

    /** wsClient의 fetch_models_result 라우터에서 호출. */
    handleModelsResult(id: string, models: string[], error = ''): void {
        if (id !== this.pendingModelsFetch) return;   // 지난 요청의 지각 응답은 버린다
        this.pendingModelsFetch = null;
        this._postModels(models, error);
    }

    private _postModels(models: string[], error: string): void {
        this.view?.webview.postMessage({ type: 'models', payload: { models, error } });
    }

    /**
     * 연결 테스트 — 서버 경유.
     *
     * 클라이언트에서 직접 LLM 엔드포인트에 붙는 대신 DeepAssist Server에 위임. vLLM이
     * 서버 사내망에만 있고 클라이언트는 외부에서 WS만 붙는 토폴로지에서도 실제
     * Agent 실행과 동일한 망에서 검증된다.
     *
     * WS 미연결 시는 명시 에러 — 직접 HTTP 폴백 안 함(테스트 의미 흐려짐 방지).
     */
    private async _testConnection(req: any): Promise<void> {
        const provider = req.provider as string;
        let result: { ok: boolean; message: string };

        if (!this.wsClient.isConnected) {
            result = { ok: false, message: '서버 미연결 — 먼저 서버에 연결한 뒤 다시 시도하세요.' };
        } else {
            // OpenAI Key가 비어 있어도 서버가 .env(OPENAI_API_KEY)로 폴백하므로 여기서 막지 않는다.
            // 클라·서버 모두 키가 없으면 서버 test가 명확한 메시지를 회신한다.
            try {
                result = await this._testViaServer(provider, req);
            } catch (e: any) {
                result = { ok: false, message: `연결 오류: ${e.message || e}` };
            }
        }
        this.view?.webview.postMessage({
            type: 'connection_test_result',
            payload: result,
        });
    }

    private _testViaServer(provider: string, req: any): Promise<{ ok: boolean; message: string }> {
        return new Promise((resolve, reject) => {
            const id = randomUUID();
            const timer = setTimeout(() => {
                this.pendingTests.delete(id);
                reject(new Error('타임아웃 (15초) — 서버가 LLM 엔드포인트에 응답하지 못했습니다'));
            }, 15000);
            this.pendingTests.set(id, { resolve, timer });

            // 사용자 입력을 **그대로** 보낸다. 빈값이면 서버가 .env로 폴백하고, 그 폴백
            // 규칙은 실행과 같은 함수(llm/base.py resolve())에 있다 — 테스트는 통과하는데
            // 실행은 다른 곳으로 나가는 오탐이 구조적으로 생기지 않는다(ADR-0003).
            // ⚠ base_url을 다시 실어 보내지 말 것 — 엔드포인트의 출처는 서버 `.env` 하나이고
            //   서버는 payload의 URL을 읽지 않는다(ADR-0005).
            const sent = this.wsClient.send('test_llm_connection', id, {
                provider,
                api_key: req.apiKey || '',
                model: req.model || '',
            });
            if (!sent) {
                clearTimeout(timer);
                this.pendingTests.delete(id);
                reject(new Error('WebSocket 전송 실패'));
            }
        });
    }

    /** wsClient의 test_llm_connection_result 메시지 라우터에서 호출. */
    handleTestResult(id: string, ok: boolean, message: string): void {
        const pending = this.pendingTests.get(id);
        if (!pending) return;
        clearTimeout(pending.timer);
        this.pendingTests.delete(id);
        pending.resolve({ ok, message });
    }

    private _getHtml(webview: vscode.Webview): string {
        const extUri = this.context.extensionUri;
        return loadWebviewHtml({
            htmlPath: vscode.Uri.joinPath(extUri, 'webview', 'settings', 'index.html'),
            webview,
            extensionUri: extUri,
            resources: {
                THEME_CSS: ['webview', 'shared', 'theme.css'],
                STYLES_CSS: ['webview', 'settings', 'styles.css'],
                MAIN_JS: ['webview', 'settings', 'main.js'],
            },
        });
    }
}
