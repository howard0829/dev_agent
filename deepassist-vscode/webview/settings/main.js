/*
 * 설정 webview 진입점.
 *
 * ⚠ 이 파일은 **프로바이더 이름을 모른다**(ADR-0003). 어떤 입력란을 보일지는 서버가
 *   session_init으로 내려주는 capabilities가 결정한다:
 *     needs_api_key → API Key 입력란
 *   isVllm/isOpenAI 같은 분기를 다시 넣지 말 것 — 넣는 순간 프로바이더 추가마다
 *   vsix를 다시 배포해야 한다.
 *
 * ⚠ 값은 **프로바이더별로 따로 들고 있다**(ADR-0005). 예전에는 model/apiKey를 단일
 *   변수로 두어, vLLM에서 입력한 값이 OpenAI를 눌러도 그대로 남아 있었다(사용자 신고).
 *   `configs[provider]`·`keys[provider]`로 나눈 것이 그 근본 원인의 제거다 —
 *   "전환하면 지운다" 같은 보정으로 되돌리지 말 것.
 *
 * ⚠ Base URL은 입력하지 않는다 — 서버 `.env`가 유일한 출처이고 여기서는 표시만 한다.
 * ⚠ 모델은 항상 텍스트 입력이다(셀렉트 없음). 서버가 주는 목록은 힌트로만 쓴다.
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
    let serverUrl = '';
    // 프로바이더별 값. configs[id] = { model }, keys[id] = apiKey.
    let configs = {};
    let keys = {};
    let defaultProvider = '';      // 서버 .env 기본 프로바이더 (미선택 시 활성)
    let userPicked = false;        // 사용자가 이 패널에서 프로바이더를 직접 눌렀는지

    // ── Extension → Webview ──
    window.addEventListener('message', (event) => {
        const msg = event.data || {};
        const payload = msg.payload || {};
        switch (msg.type) {
            case 'init': {
                const config = payload.config || {};
                serverUrl = config.serverUrl || '';
                configs = normalizeConfigs(config.providerConfigs);
                keys = Object.assign({}, config.apiKeys || {});
                currentProvider = config.llmProvider || '';
                if (payload.providers) providers = payload.providers;
                if (payload.default_provider) defaultProvider = payload.default_provider;
                hydrate();
                break;
            }
            case 'session_config':
                if (payload.providers) {
                    providers = payload.providers;
                    if (payload.default_provider) defaultProvider = payload.default_provider;
                    // 재연결마다 모델은 서버 .env 값으로 되돌아온다(확장이 이미 저장까지
                    // 마친 상태로 내려준다). API Key(keys)는 그대로 둔다 — 사용자 자격증명이다.
                    if (payload.provider_configs) {
                        configs = normalizeConfigs(payload.provider_configs);
                    }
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
                showModelHint(payload.models || [], payload.error || '');
                break;
        }
    });

    /** 어떤 형태로 와도 { id: { model } } 로 정규화한다(설정 파일은 손편집될 수 있다). */
    function normalizeConfigs(raw) {
        const out = {};
        if (raw && typeof raw === 'object') {
            Object.keys(raw).forEach((id) => {
                const value = raw[id];
                if (value && typeof value === 'object') out[id] = { model: value.model || '' };
            });
        }
        return out;
    }

    function findProvider(id) {
        return providers.find((p) => p.id === id && p.visible !== false) || null;
    }

    /** 현재 프로바이더의 capabilities. 서버 메타가 아직 없으면 전부 숨김(안전한 기본). */
    function capsOf(id) {
        const p = findProvider(id);
        return (p && p.capabilities) || { needs_api_key: false };
    }

    /** providers[id][key]를 안전 조회. **폴백 기본값을 두지 않는다** — 없으면 빈 문자열. */
    function providerDefault(id, key) {
        const p = findProvider(id);
        return (p && p[key]) || '';
    }

    function hydrate() {
        $('server-url').value = serverUrl;
        if (!currentProvider) currentProvider = defaultProvider || '';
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
                // 떠나는 프로바이더의 입력값을 먼저 거둬들인다 — 안 하면 방금 타이핑한 값이
                // change 이벤트 없이 사라진다(입력 직후 다른 pill을 누르는 흔한 조작).
                captureCurrent();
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

    /** 현재 입력란의 값을 현재 프로바이더 칸에 담아 둔다(전환 직전에 호출). */
    function captureCurrent() {
        if (!currentProvider) return;
        configs[currentProvider] = { model: $('model-input').value };
        if (capsOf(currentProvider).needs_api_key) keys[currentProvider] = $('api-key').value;
    }

    /** capabilities에 따라 입력란을 그리고 **그 프로바이더의** 값을 채운다. */
    function onProviderChange(provider) {
        const caps = capsOf(provider);
        $('row-api-key').style.display = caps.needs_api_key ? '' : 'none';

        const saved = configs[provider] || {};
        // 초기값: 그 프로바이더에 저장된 값 → 서버 .env(default_*). 둘 다 없으면 빈칸.
        $('model-input').value = saved.model || providerDefault(provider, 'default_model');
        $('api-key').value = keys[provider] || providerDefault(provider, 'default_api_key');

        const envUrl = providerDefault(provider, 'default_url');
        $('base-url-display').textContent = envUrl
            ? `엔드포인트(서버 .env): ${envUrl}`
            : '엔드포인트가 서버 .env에 설정되어 있지 않습니다.';

        const hasEnvKey = !!(findProvider(provider) || {}).has_env_api_key;
        $('api-key-hint').textContent = hasEnvKey
            ? '비우면 서버 .env의 키를 사용합니다.'
            : '이 키로 사용량이 과금됩니다.';

        requestModels();
    }

    /** 모델 참고 목록 조회 — 서버가 LiteLLM에서 가져온다(실행이 요청하는 이름과 동일). */
    function requestModels() {
        $('model-hint').textContent = '사용 가능한 모델을 불러오는 중...';
        vscode.postMessage({ type: 'request_models', provider: currentProvider });
    }

    /**
     * 목록은 **힌트**다 — 값을 대신 고르지 않는다(ADR-0005).
     * 서버가 못 가져와도 사용자가 적은 모델명은 그대로 유효할 수 있으므로, 실패를 이유로
     * 입력값을 지우거나 막지 않는다.
     */
    function showModelHint(models, error) {
        if (models.length) {
            $('model-hint').textContent = `사용 가능: ${models.join(', ')}`;
            return;
        }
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

    /**
     * 현재 입력 상태 → 확장에 보낼 설정. **강제 공백 처리를 넣지 말 것.**
     *
     * 모델은 **전체 맵**을 보낸다. "현재 프로바이더 것만" 보내면 전환 직전에 타이핑한 값이
     * change 이벤트 순서에 따라 저장되기도, 안 되기도 한다 — 그 타이밍 의존을 없앤다.
     * API Key는 현재 프로바이더 것만 보낸다(다른 프로바이더의 비밀을 매번 왕복시키지 않는다).
     */
    function collect() {
        const caps = capsOf(currentProvider);
        return {
            serverUrl: $('server-url').value,
            llmProvider: currentProvider,
            providerConfigs: configs,
            apiKey: caps.needs_api_key ? $('api-key').value : undefined,
        };
    }

    function persistConfig() {
        captureCurrent();
        serverUrl = $('server-url').value;
        vscode.postMessage({ type: 'persist_config', config: collect() });
    }

    ['server-url', 'api-key', 'model-input'].forEach((id) => {
        $(id).addEventListener('change', persistConfig);
    });

    $('connection-test-btn').addEventListener('click', () => {
        showPending();
        captureCurrent();
        // 화면에 보이는 값 그대로 테스트한다 — 저장 왕복을 기다리지 않는다.
        // ⚠ base_url은 보내지 않는다: 엔드포인트의 출처는 서버 `.env` 하나다(ADR-0005).
        vscode.postMessage({
            type: 'test_connection',
            provider: currentProvider,
            apiKey: capsOf(currentProvider).needs_api_key ? $('api-key').value : '',
            model: $('model-input').value,
        });
    });

    vscode.postMessage({ type: 'webview_ready' });
})();
