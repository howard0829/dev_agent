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
import { EffectiveSettings } from '../util/effective-settings';
import type { UserSkillsView } from '../skills/skill-sync';
import { NAME_RE as SKILL_NAME_RE } from '../skills/skill-rules';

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
    /** 엔드포인트 주소를 클라에 알려도 되는지. False면 서버가 `default_url`을 빈 값으로 보낸다. */
    exposes_endpoint: boolean;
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
    /**
     * 서버 `.env`가 선언한 모델 선택지(ADR-0006). 비었거나 없으면 webview가 텍스트 입력을
     * 그린다 — **별도 플래그를 만들지 말 것.** "목록이 있는가"는 이미 데이터에 있고,
     * 같은 사실을 capability로 한 번 더 말하면 둘이 어긋날 수 있다.
     */
    models?: string[];
    default_api_key?: string;
    has_env_api_key?: boolean;
    capabilities?: ProviderCapabilities;
}

// ⚠ 하드코딩 목록을 두지 않는다 — 프로바이더의 단일 출처는 서버 llm/registry.py이고
//   session_init.config.providers로 내려온다. 여기에 기본값을 두면 서버와 조용히 드리프트하고,
//   프로바이더를 추가할 때마다 vsix를 다시 배포해야 한다.
const DEFAULT_PROVIDERS: ProviderMeta[] = [];

/** 스킬 id 형식(서버 `orchestrator._SKILL_ID_RE`와 같은 규칙) — 내장 스킬을 걸러낸다. */
const SKILL_ID_RE = /^(deepassist|mine):[a-z0-9][a-z0-9-]{0,47}$/;

interface SkillsPanelState {
    status: 'unknown' | 'unsupported' | 'ok';
    connected: boolean;
    skills: { id: string; name: string; description: string; argument_hint: string }[];
    userSkills: boolean;
    /** 사내 스킬 마켓 주소(서버 `.env` `DEEPASSIST_SKILL_MARKET_URL` → `session_init.config.skill_market_url`). 없으면 줄을 그리지 않는다. */
    market?: string;
    /** 내 스킬(PC 폴더 · 항목별 동기화 상태) — `SkillsState`가 채운다. 없으면 패널이 내 스킬 영역을 그리지 않는다. */
    mine?: UserSkillsView;
}

/**
 * 스킬 마켓 주소 검사 — http(s) 절대 URL만. 서버가 이미 거르지만 와이어 값은 신뢰 경계 밖이고,
 * 이 값은 패널의 링크와 `openExternal` 인자가 된다(`javascript:`·`file:`·`command:`를 열지 않는다).
 */
export function skillMarketUrl(raw: unknown): string | undefined {
    if (typeof raw !== 'string' || !raw || raw.length > 2048 || /\s/.test(raw)) return undefined;
    try {
        const u = new URL(raw);
        return (u.protocol === 'http:' || u.protocol === 'https:') && u.host ? raw : undefined;
    } catch {
        return undefined;
    }
}

/** 설정 패널에서 오는 내 스킬 동작(§08 확장 ↔ 설정 패널 내부 메시지). */
export type SkillPanelAction = 'new' | 'import' | 'open_folder' | 'edit' | 'delete';

export class SettingsViewProvider implements vscode.WebviewViewProvider {
    public static readonly viewType = 'gtas.settingsView';

    private view?: vscode.WebviewView;
    /**
     * 스킬 상태(skills-ui.html §06) — 패널은 session_init보다 늦게 열리는 일이 흔하므로 여기 보관했다가
     * `_sendInit`에도 싣는다. status: unknown = 아직 session_init 없음 · unsupported = skills 키 없는 구 서버.
     */
    private skillsState: SkillsPanelState = { status: 'unknown', connected: false, skills: [], userSkills: false };
    private skillAction?: (action: SkillPanelAction, name?: string) => void;
    private providers: ProviderMeta[] = [...DEFAULT_PROVIDERS];
    private defaultProvider = '';   // 서버 .env(DEEPASSIST_DEFAULT_PROVIDER) — 미선택 시 기본
    private pendingTests: Map<string, PendingTest> = new Map();
    // 설정 쓰기 실패 알림의 중복 방지(설정 키별 1회). 성공하면 해제된다.
    private warnedSettingWrite: Set<string> = new Set();

    constructor(
        private context: vscode.ExtensionContext,
        /**
         * 연결 테스트가 쓰는 연결 — 대화 탭이 여럿이면 **제어 세션의 연결을 돌려주는 함수**다(multi-session-tabs.html M10).
         * 고정 `WSClient`를 넘기면 그것을 쓴다(종전).
         */
        private wsClient: WSClient | (() => WSClient | undefined),
        private credentials: CredentialStore,
        private effective: EffectiveSettings,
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

                case 'test_connection':
                    await this._testConnection(msg);
                    break;

                case 'skill_new': this.skillAction?.('new'); break;
                case 'skill_import': this.skillAction?.('import'); break;
                case 'skills_open_folder': this.skillAction?.('open_folder'); break;
                case 'skill_market_open':
                    await this._openSkillMarket();
                    break;
                case 'skill_edit':
                case 'skill_delete':
                    if (typeof msg.name === 'string' && SKILL_NAME_RE.test(msg.name)) {
                        this.skillAction?.(msg.type === 'skill_edit' ? 'edit' : 'delete', msg.name);
                    }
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
     * ⚠ **선택지 목록(`models`)이 있는 프로바이더는 예외**다(ADR-0006). 고른 값이 그 목록에
     *   아직 있으면 유지한다. 되돌리는 이유가 "서버 구성이 바뀌면 그 이름은 유효하지 않은
     *   값이 된다"였는데, 서버가 방금 그 이름을 **선택지로 내려보냈다면 여전히 유효**하다.
     *   그래도 덮으면 사용자가 고른 모델이 재연결마다 첫 항목으로 돌아가 "골라도 안 먹는"
     *   것으로 보인다. 목록에 없는 값은 종전대로 `default_model`로 되돌린다.
     *
     * 목록에서 사라진 프로바이더의 칸은 함께 지운다(폐기된 프로바이더의 stale 값 방지).
     */
    private async _resetModelsToServerDefaults(providers: ProviderMeta[]): Promise<void> {
        if (!providers.length) return;
        const saved = this._readProviderConfigs();
        const next: Record<string, ProviderConfig> = {};
        for (const p of providers) {
            const choices = Array.isArray(p.models) ? p.models : [];
            const keep = saved[p.id]?.model ?? '';
            next[p.id] = { model: choices.includes(keep) ? keep : (p.default_model || '') };
        }
        await this._writeProviderConfigs(next);
    }

    /** .env 기본 프로바이더를 gtas.llmProvider에 시드(사용자 명시 선택은 보존). */
    private _seedDefaultProvider(defaultProvider: string): void {
        const cfg = vscode.workspace.getConfiguration('gtas');
        const current = cfg.inspect<string>('llmProvider')?.globalValue;
        const seeded = this.context.globalState.get<string>('deepassist.seededProvider');
        if (current === undefined || current === seeded) {
            if (current !== defaultProvider) {
                cfg.update('llmProvider', defaultProvider, vscode.ConfigurationTarget.Global)
                    .then(undefined, () => { });
            }
            this.context.globalState.update('deepassist.seededProvider', defaultProvider);
        }
    }

    /** session_init을 받았다 — 기본 스킬 목록을 패널에 반영한다(구 서버면 키가 없다). */
    setSkillsFromServer(payload: { skills?: unknown; config?: { user_skills?: unknown; skill_market_url?: unknown } }): void {
        const list = Array.isArray(payload.skills) ? payload.skills : null;
        this.skillsState = {
            status: list ? 'ok' : 'unsupported',
            connected: true,
            skills: (list || []).filter((x: any) => x && typeof x.id === 'string' && SKILL_ID_RE.test(x.id))
                .map((x: any) => ({ id: x.id, name: String(x.name || ''), description: String(x.description || ''),
                    argument_hint: String(x.argument_hint || '') })),
            userSkills: payload.config?.user_skills === true,
            market: skillMarketUrl(payload.config?.skill_market_url),
            mine: this.skillsState.mine,
        };
        this._postSkills();
    }

    /** 내 스킬 상태(폴더 · 항목별 동기화 상태) — `SkillsState.onChange`가 부른다. */
    setUserSkills(view: UserSkillsView): void {
        this.skillsState = { ...this.skillsState, mine: view };
        this._postSkills();
    }

    setSkillAction(fn: (action: SkillPanelAction, name?: string) => void): void {
        this.skillAction = fn;
    }

    /** 연결 상태 — 끊기면 "연결되면 불러온다"를 보인다(목록은 마지막 것을 둔다). */
    setSkillsConnection(connected: boolean): void {
        if (this.skillsState.connected === connected) return;
        this.skillsState = { ...this.skillsState, connected };
        this._postSkills();
    }

    /**
     * 스킬 마켓을 기본 브라우저로 연다. ⚠ webview가 보낸 URL은 받지 않는다 — 여는 것은 언제나 서버가 마지막으로
     * 알려 준 주소다(패널 스크립트가 임의 주소를 열게 하지 않는다).
     */
    private async _openSkillMarket(): Promise<void> {
        const url = this.skillsState.market;
        if (!url) return;
        try {
            await vscode.env.openExternal(vscode.Uri.parse(url));
        } catch (e) {
            vscode.window.showWarningMessage(`스킬 마켓을 열지 못했습니다: ${url} (${e instanceof Error ? e.message : String(e)})`);
        }
    }

    private _postSkills(): void {
        this.view?.webview.postMessage({ type: 'skills_state', payload: this.skillsState });
    }

    private _sendInit(): void {
        const cfg = vscode.workspace.getConfiguration('gtas');
        const userProvider = cfg.inspect<string>('llmProvider')?.globalValue;
        const llmProvider = userProvider ?? this.defaultProvider ?? cfg.get<string>('llmProvider', '');
        this.view?.webview.postMessage({
            type: 'init',
            payload: {
                config: {
                    llmProvider,
                    providerConfigs: this._readProviderConfigs(),
                    apiKeys: this.credentials.all(),
                },
                providers: this.providers,
                default_provider: this.defaultProvider,
                skills: this.skillsState,
            },
        });
    }

    /** `gtas.providerConfigs` 읽기. 형태가 깨져 있으면 빈 맵(설정 파일은 손편집될 수 있다). */
    private _readProviderConfigs(): Record<string, ProviderConfig> {
        return normalizeConfigs(vscode.workspace.getConfiguration('gtas')
            .get<Record<string, ProviderConfig>>('providerConfigs', {}));
    }

    private async _writeProviderConfigs(next: Record<string, ProviderConfig>): Promise<boolean> {
        return this._updateGlobalOnly('providerConfigs', next);
    }

    /**
     * 설정 하나를 Global에 쓰고, 워크스페이스/폴더 스코프에 남은 값을 제거한다.
     *
     * 남아 있으면 `sendPrompt`의 병합 읽기(`cfg.get`)가 Global보다 워크스페이스를 우선해,
     * 설정 패널에서 고른 것과 실제 실행 대상이 갈리는 회귀가 발생한다(과거 실측 사고).
     * provider/모델의 per-workspace 분리는 쓰지 않는다.
     */
    private async _updateGlobalOnly(key: string, value: any): Promise<boolean> {
        const cfg = vscode.workspace.getConfiguration('gtas');
        let ok = true;
        try {
            await cfg.update(key, value, vscode.ConfigurationTarget.Global);
            this.effective.noteWriteSuccess(key);
        } catch (e: any) {
            this.effective.noteWriteFailure(key, value);
            ok = false;
            if (!this.warnedSettingWrite.has(key)) {
                this.warnedSettingWrite.add(key);
                void vscode.window.showWarningMessage(
                    `DeepAssist: 설정 gtas.${key} 저장에 실패했습니다. (${e?.message ?? e})`);
            }
        }
        if (ok) this.warnedSettingWrite.delete(key);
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
            }
        }
        return ok;
    }

    /**
     * webview가 보낸 "현재 프로바이더의 값"을 저장한다.
     *
     * ⚠ 프로바이더 전환 시 model을 지우는 처리를 되살리지 말 것 — 그건 저장소를 공유하던
     *   시절의 회피였고, 지금은 프로바이더마다 칸이 따로 있어 서로 섞이지 않는다(ADR-0005).
     */
    private async _persistConfig(c: any): Promise<void> {
        const provider = (c.llmProvider || '') as string;
        let ok = true;
        if (c.apiKey !== undefined && provider) {
            ok = await this.credentials.set(provider, c.apiKey);
        }
        if (c.providerConfigs) {
            if (!await this._writeProviderConfigs(normalizeConfigs(c.providerConfigs))) ok = false;
        }
        for (const [key, value] of [
            ['llmProvider', c.llmProvider],
        ] as [string, any][]) {
            if (value === undefined) continue;
            if (!await this._updateGlobalOnly(key, value)) ok = false;
        }
        this.view?.webview.postMessage({ type: 'persist_result', payload: { ok } });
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

        const ws = this._ws();
        if (!ws || !ws.isConnected) {
            result = { ok: false, message: '서버 미연결 — 먼저 서버에 연결한 뒤 다시 시도하세요.' };
        } else {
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

            const ws = this._ws();
            const sent = !!ws && ws.send('test_llm_connection', id, {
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

    private _ws(): WSClient | undefined {
        return typeof this.wsClient === 'function' ? this.wsClient() : this.wsClient;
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
                CONTRAST_JS: ['webview', 'shared', 'contrast.js'],
                STYLES_CSS: ['webview', 'settings', 'styles.css'],
                MAIN_JS: ['webview', 'settings', 'main.js'],
            },
        });
    }
}
