/*
 * 설정 webview 진입점.
 *
 * ⚠ 이 파일은 **프로바이더 이름을 모른다**(ADR-0003). 어떤 입력란을 보일지·모델을 어떻게
 *   고를지는 서버가 session_init으로 내려주는 capabilities가 결정한다:
 *     needs_api_key          → API Key 입력란
 *     supports_model_listing → 셀렉트(라이브 조회) / 아니면 모델명 직접 입력
 *     editable_base_url      → Base URL 입력란
 *   isVllm/isOpenAI 같은 분기를 다시 넣지 말 것 — 넣는 순간 프로바이더 추가마다
 *   vsix를 다시 배포해야 한다.
 *
 * ⚠ 하드코딩 기본값도 넣지 말 것. 초기값의 유일한 출처는 서버 .env이며,
 *   비어 있으면 **빈칸**이 정상이다.
 */

(function () {
    'use strict';

    const vscode = acquireVsCodeApi();
    const $ = (id) => document.getElementById(id);

    // 서버 session_init이 채운다. 하드코딩 목록을 두지 않는다 — 도착 전에는 아무것도 못 그린다.
    let providers = [];
    let currentProvider = '';
    let currentConfig = {};
    let defaultProvider = '';      // 서버 .env 기본 프로바이더 (미선택 시 활성)
    let userPicked = false;        // 사용자가 이 패널에서 프로바이더를 직접 눌렀는지

    // ── Extension → Webview ──
    window.addEventListener('message', (event) => {
        const msg = event.data || {};
        const payload = msg.payload || {};
        switch (msg.type) {
            case 'init':
                currentConfig = payload.config || {};
                if (payload.providers) providers = payload.providers;
                if (payload.default_provider) defaultProvider = payload.default_provider;
                hydrate();
                break;
            case 'session_config':
                if (payload.providers) {
                    providers = payload.providers;
                    if (payload.default_provider) defaultProvider = payload.default_provider;
                    // 사용자가 이 세션에서 직접 고르지 않았으면 서버 .env 기본값을 활성화.
                    // (session_init이 패널 열기보다 늦게 도착한 경우 여기서 반영.)
                    if (defaultProvider && !userPicked && findProvider(defaultProvider)) {
                        currentProvider = defaultProvider;
                    }
                    renderProviderRadios();
                    onProviderChange(currentProvider);
                }
                break;
            case 'connection_test_result':
                showTestResult(payload.ok, payload.message);
                break;
            case 'models':
                populateModelSelect(payload.models || [], payload.error || '');
                break;
        }
    });

    function findProvider(id) {
        return providers.find((p) => p.id === id && p.visible !== false) || null;
    }

    /** 현재 프로바이더의 capabilities. 서버 메타가 아직 없으면 전부 숨김(안전한 기본). */
    function capsOf(id) {
        const p = findProvider(id);
        return (p && p.capabilities) || {
            needs_api_key: false, supports_model_listing: false, editable_base_url: false,
        };
    }

    /** providers[id][key]를 안전 조회. **폴백 기본값을 두지 않는다** — 없으면 빈 문자열. */
    function providerDefault(id, key) {
        const p = findProvider(id);
        return (p && p[key]) || '';
    }

    function hydrate() {
        $('server-url').value = currentConfig.serverUrl || '';
        currentProvider = currentConfig.llmProvider || defaultProvider || '';
        // 저장된 provider가 목록에 없으면(예: 폐기된 Ollama) 첫 프로바이더로 보정.
        if (!findProvider(currentProvider)) {
            currentProvider = (providers.find((p) => p.visible !== false) || {}).id || '';
        }
        renderProviderRadios();
        onProviderChange(currentProvider);
    }

    function renderProviderRadios() {
        const container = $('provider-radios');
        const visible = providers.filter((p) => p.visible !== false);
        container.innerHTML = visible.map((p) => {
            const disabled = p.enabled === false;
            const active = p.id === currentProvider;
            const cls = ['provider-pill', active ? 'active' : ''].filter(Boolean).join(' ');
            const label = p.label || p.id;
            return `<button class="${cls}" data-provider="${p.id}" ${disabled ? 'disabled' : ''}>${label}</button>`;
        }).join('');
        container.querySelectorAll('.provider-pill').forEach((el) => {
            el.addEventListener('click', () => {
                if (el.disabled) return;
                userPicked = true;   // 사용자가 직접 고름 → 서버 .env 기본값이 덮어쓰지 않음
                currentProvider = el.dataset.provider;
                container.querySelectorAll('.provider-pill').forEach((x) => {
                    x.classList.toggle('active', x.dataset.provider === currentProvider);
                });
                onProviderChange(currentProvider);
                persistConfig();
            });
        });
    }

    /** capabilities에 따라 입력란을 그리고 초기값을 채운다. */
    function onProviderChange(provider) {
        const caps = capsOf(provider);

        $('row-base-url').style.display = caps.editable_base_url ? '' : 'none';
        $('row-api-key').style.display = caps.needs_api_key ? '' : 'none';
        $('row-model-select').style.display = caps.supports_model_listing ? '' : 'none';
        $('row-model-input').style.display = caps.supports_model_listing ? 'none' : '';

        // 초기값: 사용자가 저장한 값 → 서버 .env(default_*). 둘 다 없으면 빈칸.
        $('base-url').value = currentConfig.baseUrl || providerDefault(provider, 'default_url');
        $('api-key').value = currentConfig.apiKey || providerDefault(provider, 'default_api_key');
        $('model-input').value = currentConfig.model || providerDefault(provider, 'default_model');

        const hasEnvKey = !!(findProvider(provider) || {}).has_env_api_key;
        $('api-key-hint').textContent = hasEnvKey
            ? '비우면 서버 .env의 키를 사용합니다.'
            : '이 키로 사용량이 과금됩니다.';

        if (caps.supports_model_listing) requestModels();
        else $('model-hint').textContent = '';
    }

    /** 모델 목록 조회 — 서버가 LiteLLM에서 가져온다(실행이 요청하는 이름과 동일). */
    function requestModels() {
        $('model-hint').textContent = '모델 목록을 불러오는 중...';
        vscode.postMessage({ type: 'request_models', provider: currentProvider });
    }

    function populateModelSelect(models, error) {
        const select = $('model-select');
        const current = currentConfig.model || '';
        if (!models.length) {
            select.innerHTML = '<option value="">(모델을 가져올 수 없음)</option>';
            $('model-hint').textContent = error || '모델 목록이 비어 있습니다.';
            return;
        }
        select.innerHTML = models.map((m) => {
            const sel = m === current ? 'selected' : '';
            return `<option value="${m}" ${sel}>${m}</option>`;
        }).join('');
        // 저장값이 목록에 없으면 첫 항목이 선택된다 — 그 값을 즉시 반영해 UI와 실제를 맞춘다.
        if (current && !models.includes(current)) persistConfig();
        $('model-hint').textContent = error || '';
    }

    function showTestResult(ok, message) {
        const el = $('test-result');
        el.className = 'test-result visible ' + (ok ? 'ok' : 'err');
        el.textContent = message;
    }

    function showPending() {
        const el = $('test-result');
        el.className = 'test-result visible pending';
        el.textContent = '🔄 연결 테스트 중...';
    }

    /** 현재 입력 상태 → 설정 객체. **강제 공백 처리를 넣지 말 것.** */
    function collect() {
        const caps = capsOf(currentProvider);
        return {
            serverUrl: $('server-url').value,
            llmProvider: currentProvider,
            baseUrl: caps.editable_base_url ? $('base-url').value : '',
            apiKey: caps.needs_api_key ? $('api-key').value : '',
            model: caps.supports_model_listing ? $('model-select').value : $('model-input').value,
        };
    }

    function persistConfig() {
        currentConfig = collect();
        vscode.postMessage({ type: 'persist_config', config: currentConfig });
    }

    ['server-url', 'base-url', 'api-key', 'model-input'].forEach((id) => {
        $(id).addEventListener('change', persistConfig);
    });
    $('model-select').addEventListener('change', persistConfig);
    // Base URL이 바뀌면 그 엔드포인트 기준으로 목록을 다시 가져와야 일관된다.
    $('base-url').addEventListener('change', () => {
        if (capsOf(currentProvider).supports_model_listing) requestModels();
    });

    $('connection-test-btn').addEventListener('click', () => {
        showPending();
        const cfg = collect();
        vscode.postMessage({
            type: 'test_connection',
            provider: cfg.llmProvider,
            baseUrl: cfg.baseUrl,
            apiKey: cfg.apiKey,
            model: cfg.model,
        });
    });

    vscode.postMessage({ type: 'webview_ready' });
})();
