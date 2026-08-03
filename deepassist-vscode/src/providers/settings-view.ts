/**
 * DeepAssist 설정 webview.
 *
 * - LLM 프로바이더 + 모델 + API Key (엔드포인트는 서버가 정한다 — ADR-0004)
 * - 연결 확인(무료, test_llm_connection) / 생성 테스트(과금, test_llm_generation)
 * - VSCode Settings의 gtas.* 와 양방향 동기화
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

/** 서버가 내려주는 입력란 렌더링 규칙 (ADR-0003). */
interface ProviderCapabilities {
    needs_api_key: boolean;
    supports_model_listing: boolean;
    // ⚠ editable_base_url은 폐기됐다(ADR-0004) — 엔드포인트는 LiteLLM 하나뿐이다.
}

interface ProviderMeta {
    id: string;
    label?: string;
    visible: boolean;
    enabled: boolean;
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

                case 'request_provider_config':
                    await this._sendProviderConfig(msg.provider || '');
                    break;

                case 'request_models':
                    this._fetchModels(msg.provider || '');
                    break;

                case 'test_connection':
                    await this._testConnection(msg);
                    break;

                case 'test_generation':
                    await this._testConnection(msg, { generation: true });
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
        this.view?.webview.postMessage({
            type: 'session_config',
            payload: { providers, default_provider: this.defaultProvider },
        });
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

    // ── 프로바이더별 입력값 보관 ──
    // **왜 나누는가.** 예전에는 URL·모델·키가 `gtas.baseUrl`·`gtas.model`·시크릿 1개로
    // 프로바이더 공용이었다. 그래서 프로바이더를 바꾸면 직전 값이 그대로 따라왔고, 실제로
    // OpenAI에 넣은 주소로 vLLM 연결 테스트가 나가 401이 났다(2026-08-03). 전환 시 값을
    // 비우는 회피도 있었지만(그러면 매번 다시 입력해야 한다) 근본은 **저장을 나누는 것**이다.
    // 평문이어도 무방한 URL·모델만 여기 두고, 키는 프로바이더별 키체인 슬롯에 둔다.
    private static readonly STORE_KEY = 'deepassist.providerSettings';

    private _allProviderSettings(): Record<string, { model?: string }> {
        return this.context.globalState.get<Record<string, { model?: string }>>(
            SettingsViewProvider.STORE_KEY, {}) || {};
    }

    private _settingsOf(provider: string): { model: string } {
        const saved = this._allProviderSettings()[provider] || {};
        return { model: saved.model || '' };
    }

    private async _saveSettingsOf(provider: string, values: { model?: string })
        : Promise<void> {
        if (!provider) return;
        const all = { ...this._allProviderSettings() };
        all[provider] = { ...(all[provider] || {}), ...values };
        await this.context.globalState.update(SettingsViewProvider.STORE_KEY, all);
    }

    /** 프로바이더 전환 시 그 프로바이더의 저장값을 webview로. 키는 키체인에서 데워 읽는다. */
    private async _sendProviderConfig(provider: string): Promise<void> {
        if (!provider) return;
        await this.credentials.ensureLoaded(provider);
        const saved = this._settingsOf(provider);
        this.view?.webview.postMessage({
            type: 'provider_config',
            payload: {
                provider,
                model: saved.model,
                apiKey: this.credentials.get(provider),
            },
        });
    }

    private _sendInit(): void {
        const cfg = vscode.workspace.getConfiguration('gtas');
        // 사용자가 명시적으로 고른 값이 없으면 서버 .env 기본 프로바이더로 초기화.
        // (session_init이 패널 열기보다 늦게 와서 아직 시드가 안 됐을 수 있으므로 여기서도 보정.)
        const userProvider = cfg.inspect<string>('llmProvider')?.globalValue;
        const llmProvider = userProvider ?? this.defaultProvider ?? cfg.get<string>('llmProvider', '');
        // 활성 프로바이더의 저장값. 프로바이더별 보관소가 비어 있으면(구버전에서 올라온 첫
        // 실행) 공용 설정이던 flat 키를 그 프로바이더의 값으로 본다 — 한 번은 이어받아야
        // 사용자가 다시 입력하지 않는다.
        const saved = this._settingsOf(llmProvider);
        this.view?.webview.postMessage({
            type: 'init',
            payload: {
                // ⚠ 하드코딩 기본값을 넣지 말 것 — 저장값이 없으면 빈 문자열이어야 webview가
                //   서버 .env(default_*)로 채운다. 여기에 값을 두면 .env가 영원히 무시된다.
                config: {
                    serverUrl: cfg.get<string>('serverUrl', ''),
                    llmProvider,
                    apiKey: this.credentials.get(llmProvider),
                    model: saved.model || cfg.get<string>('model', ''),
                },
                providers: this.providers,
                default_provider: this.defaultProvider,
            },
        });
    }

    private async _persistConfig(c: any): Promise<void> {
        const cfg = vscode.workspace.getConfiguration('gtas');
        const provider = (c.llmProvider ?? cfg.get<string>('llmProvider', '')) || '';
        const switching = c.llmProvider !== undefined
            && c.llmProvider !== cfg.get<string>('llmProvider', '');
        if (switching) {
            // ⚠ 전환 시 **직전 프로바이더의 값을 그대로 쓰지 않는다.** 예전에는 여기서
            //   model·baseUrl을 빈값으로 밀었는데(공용 설정이라 stale 값이 따라가는 것을
            //   막으려는 회피), 그러면 되돌아올 때마다 다시 입력해야 했다. 지금은 보관소가
            //   프로바이더별이므로 **새 프로바이더의 저장값을 꺼내 쓴다**(없으면 빈값 →
            //   webview가 서버 .env의 default_*로 채운다).
            c.model = this._settingsOf(provider).model;
        }
        // ⚠ apiKey는 아래 flat 키 목록에 넣지 말 것 — settings.json에 평문으로 남는다.
        //    키체인(CredentialStore)의 **프로바이더별 슬롯**에만 저장한다.
        if (c.apiKey !== undefined && !switching) await this.credentials.set(provider, c.apiKey);
        // 프로바이더별 보관소가 SSOT. 아래 flat 키(gtas.baseUrl·gtas.model)는 **활성
        // 프로바이더의 사본**일 뿐이다 — ws-client가 매 user_message에 그걸 읽어 보내므로
        // 함께 갱신해야 패널과 실행 대상이 갈리지 않는다.
        await this._saveSettingsOf(provider, { model: c.model });
        const keys: [string, any][] = [
            ['serverUrl', c.serverUrl],
            ['llmProvider', c.llmProvider],
            ['model', c.model],
        ];
        for (const [key, value] of keys) {
            if (value === undefined) continue;
            try {
                // Global을 단일 출처로 영속화.
                await cfg.update(key, value, vscode.ConfigurationTarget.Global);
            } catch (_) {
                // openaiBaseUrl 등 package.json에 없으면 무시
            }
            // 워크스페이스/폴더 스코프에 남은 값을 제거해 Global을 가리지 못하게 한다.
            // 이 값이 남아 있으면 sendPrompt의 cfg.get(병합 읽기)이 Global보다 워크스페이스를
            // 우선 적용해, 설정 패널에서 고른 것과 실제 실행 대상이 갈리는 회귀가 발생한다
            // (과거 실측 사고). provider/URL/모델의 per-workspace 분리는 쓰지 않는다.
            for (const scope of [
                vscode.ConfigurationTarget.Workspace,
                vscode.ConfigurationTarget.WorkspaceFolder,
            ]) {
                try {
                    const inspected = cfg.inspect(key);
                    const shadowing = scope === vscode.ConfigurationTarget.Workspace
                        ? inspected?.workspaceValue !== undefined
                        : inspected?.workspaceFolderValue !== undefined;
                    if (shadowing) {
                        await cfg.update(key, undefined, scope);
                    }
                } catch (_) {
                    // 워크스페이스 미오픈 등으로 쓰기 불가 시 무시
                }
            }
        }
    }

    /**
     * 모델 목록 조회 — 서버 경유(WS). **출처는 LiteLLM의 model_name**이다(ADR-0004).
     *
     * 예전에는 프로바이더별로 다른 메시지(Ollama/vLLM)를 썼고 목록도 백엔드 서빙 id였다.
     * 그 이름은 실행이 요구하는 LiteLLM model_name과 달라서 고른 값을 보내면 404가 났고,
     * 그래서 "vLLM이면 모델을 항상 비워 보내는" 회피가 생겼다(= 셀렉트박스가 장식이 됨).
     * 이제 목록과 실행이 같은 네임스페이스를 쓰므로 고른 값을 그대로 보낸다.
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
    private async _testConnection(req: any, opts: { generation?: boolean } = {}): Promise<void> {
        const provider = req.provider as string;
        let result: { ok: boolean; message: string };

        if (!this.wsClient.isConnected) {
            result = { ok: false, message: '서버 미연결 — 먼저 서버에 연결한 뒤 다시 시도하세요.' };
        } else {
            // OpenAI Key가 비어 있어도 서버가 .env(OPENAI_API_KEY)로 폴백하므로 여기서 막지 않는다.
            // 클라·서버 모두 키가 없으면 서버 test가 명확한 메시지를 회신한다.
            try {
                result = await this._testViaServer(provider, req, opts.generation === true);
            } catch (e: any) {
                result = { ok: false, message: `연결 오류: ${e.message || e}` };
            }
        }
        this.view?.webview.postMessage({
            type: 'connection_test_result',
            payload: result,
        });
    }

    private _testViaServer(provider: string, req: any, generation: boolean)
        : Promise<{ ok: boolean; message: string }> {
        return new Promise((resolve, reject) => {
            const id = randomUUID();
            // 생성 테스트는 실제 추론이라 훨씬 오래 걸린다(콜드 스타트한 vLLM은 수십 초).
            // 무료 확인은 목록 조회 한 번이라 짧게 잡는다.
            const budgetMs = generation ? 90000 : 15000;
            const timer = setTimeout(() => {
                this.pendingTests.delete(id);
                reject(new Error(`타임아웃 (${budgetMs / 1000}초) — 서버가 LiteLLM에 응답하지 못했습니다`));
            }, budgetMs);
            this.pendingTests.set(id, { resolve, timer });

            // 사용자 입력을 **그대로** 보낸다. 빈값이면 서버가 .env로 폴백하고, 그 폴백
            // 규칙은 실행과 같은 함수(llm/base.py resolve())에 있다 — 테스트는 통과하는데
            // 실행은 다른 곳으로 나가는 오탐이 구조적으로 생기지 않는다(ADR-0003).
            // ⚠ URL은 보내지 않는다. 엔드포인트는 LiteLLM 하나뿐이고 백엔드 주소는 LiteLLM
            //   config.yaml이 정한다(ADR-0004) — 클라가 정할 것이 없다.
            const sent = this.wsClient.send(
                generation ? 'test_llm_generation' : 'test_llm_connection', id, {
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
