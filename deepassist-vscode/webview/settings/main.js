/*
 * 설정 webview 진입점.
 *
 * ⚠ 이 파일은 **프로바이더 이름을 모른다**(ADR-0003). 어떤 입력란을 보일지·모델을 어떻게
 *   고를지는 서버가 session_init으로 내려주는 capabilities가 결정한다:
 *     needs_api_key          → API Key 입력란
 *     supports_model_listing → 셀렉트(라이브 조회) / 아니면 모델명 직접 입력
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
                    const before = currentProvider;
                    if (defaultProvider && !userPicked && findProvider(defaultProvider)) {
                        currentProvider = defaultProvider;
                    }
                    renderProviderRadios();
                    // 프로바이더가 실제로 바뀌었으면 직전 값을 들고 가지 않는다(전환 규칙은
                    // switchProvider 한 곳 — 클릭 경로와 여기가 같은 규칙을 쓰게 한다).
                    if (currentProvider !== before) switchProvider(currentProvider);
                    else onProviderChange(currentProvider);
                }
                break;
            case 'provider_config':
                // 프로바이더 전환 시 그 프로바이더의 저장값이 도착한다(키는 키체인에 있어
                // 비동기다). 늦게 온 응답이 그 사이 또 바뀐 선택을 덮지 않도록 확인한다.
                if (payload.provider && payload.provider !== currentProvider) break;
                currentConfig = Object.assign({}, currentConfig, {
                    apiKey: payload.apiKey || '',
                    model: payload.model || '',
                });
                fillProviderFields(currentProvider);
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
            needs_api_key: false, supports_model_listing: false,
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
                switchProvider(currentProvider);
                persistConfig();
            });
        });
    }

    /**
     * 프로바이더 전환 — **입력값은 프로바이더마다 따로**다.
     *
     * ⚠ 직전 프로바이더의 URL·키·모델을 그대로 들고 가지 않는다. 예전엔 하나를 공유해서
     *   OpenAI에 넣은 주소가 vLLM 칸에 그대로 남았고, 그 주소로 연결 테스트가 나가 401이
     *   났다(2026-08-03). 여기서 일단 비워 서버 `.env` 기본값을 보이고, 그 프로바이더에
     *   저장된 값이 있으면 확장이 `provider_config`로 돌려줘 덮어쓴다(키는 키체인이라 async).
     */
    function switchProvider(provider) {
        if (!provider) return;
        currentProvider = provider;
        currentConfig = Object.assign({}, currentConfig, { apiKey: '', model: '' });
        onProviderChange(provider);
        vscode.postMessage({ type: 'request_provider_config', provider: provider });
    }

    /** capabilities에 따라 입력란을 그리고 초기값을 채운다. */
    function onProviderChange(provider) {
        const caps = capsOf(provider);

        $('row-api-key').style.display = caps.needs_api_key ? '' : 'none';
        $('row-model-select').style.display = caps.supports_model_listing ? '' : 'none';
        $('row-model-input').style.display = caps.supports_model_listing ? 'none' : '';

        fillProviderFields(provider);

        const hasEnvKey = !!(findProvider(provider) || {}).has_env_api_key;
        $('api-key-hint').textContent = hasEnvKey
            ? '비우면 서버 .env의 키를 사용합니다.'
            : '이 키로 사용량이 과금됩니다.';

        if (caps.supports_model_listing) requestModels();
        else $('model-hint').textContent = '';
    }

    /**
     * 입력란 값 채우기 — **이 프로바이더의** 저장값 → 서버 `.env`(default_*) → 빈칸.
     *
     * ⚠ `currentConfig`는 항상 **현재 선택된 프로바이더 하나의** 값이다. 프로바이더별 보관은
     *   확장(globalState + 키체인 슬롯)이 하고, 전환할 때마다 `provider_config`로 받아온다.
     *   여기에 프로바이더별 캐시를 또 두지 말 것 — 두 곳이 갈라지면 어느 쪽이 진짜인지
     *   알 수 없게 된다.
     */
    function fillProviderFields(provider) {
        $('api-key').value = currentConfig.apiKey || providerDefault(provider, 'default_api_key');
        $('model-input').value = currentConfig.model || providerDefault(provider, 'default_model');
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
            // ⚠ 목록 출처가 LiteLLM 하나뿐이라(직접 조회 폴백 폐기, ADR-0004 §3) 조회가
            //   실패하면 고를 것이 없다. 그때는 **직접 입력**으로 내려가 사용자가 막히지
            //   않게 한다 — 이름은 LiteLLM config.yaml의 model_name과 같아야 한다.
            select.innerHTML = '<option value="">(모델을 가져올 수 없음)</option>';
            $('row-model-select').style.display = 'none';
            $('row-model-input').style.display = '';
            $('model-hint').textContent =
                (error || '모델 목록이 비어 있습니다.') + ' — 모델명을 직접 입력하세요.';
            return;
        }
        $('row-model-select').style.display = '';
        $('row-model-input').style.display = 'none';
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

    function showPending(message) {
        const el = $('test-result');
        el.className = 'test-result visible pending';
        el.textContent = message || '🔄 확인 중...';
    }

    /** 현재 입력 상태 → 설정 객체. **강제 공백 처리를 넣지 말 것.** */
    function collect() {
        const caps = capsOf(currentProvider);
        return {
            serverUrl: $('server-url').value,
            llmProvider: currentProvider,
            apiKey: caps.needs_api_key ? $('api-key').value : '',
            model: currentModelValue(),
        };
    }

    /**
     * 지금 화면에 보이는 입력에서 모델명을 읽는다.
     *
     * ⚠ capabilities만 보고 셀렉트/입력을 고르면 안 된다 — LiteLLM 조회가 실패하면
     *   `supports_model_listing=true`인 프로바이더도 **직접 입력으로 내려간다**
     *   (populateModelSelect). 그때 셀렉트(빈 값)를 읽으면 사용자가 적은 이름이 버려진다.
     */
    function currentModelValue() {
        const usingSelect = $('row-model-select').style.display !== 'none';
        return usingSelect ? $('model-select').value : $('model-input').value;
    }

    function persistConfig() {
        currentConfig = collect();
        vscode.postMessage({ type: 'persist_config', config: currentConfig });
    }

    ['server-url', 'api-key', 'model-input'].forEach((id) => {
        $(id).addEventListener('change', persistConfig);
    });
    $('model-select').addEventListener('change', persistConfig);

    // 연결 확인(무료) — LiteLLM에 그 model_name이 등록됐는지만 본다.
    $('connection-test-btn').addEventListener('click', () => {
        showPending('🔄 연결 확인 중...');
        const cfg = collect();
        vscode.postMessage({
            type: 'test_connection',
            provider: cfg.llmProvider,
            apiKey: cfg.apiKey,
            model: cfg.model,
        });
    });

    // 생성 테스트(과금) — 1토큰을 실제로 생성해 백엔드·인증·예산까지 확인한다.
    // ⚠ 과금되므로 확인을 받는다. 무료 확인과 버튼을 나눈 이유가 이것이다(ADR-0004 §4).
    $('generation-test-btn').addEventListener('click', () => {
        const cfg = collect();
        const ok = window.confirm(
            '1토큰을 실제로 생성해 백엔드까지 확인합니다.\n'
            + 'OpenAI를 선택했다면 입력한 자기 키로 과금됩니다(금액은 매우 작습니다).\n\n'
            + '진행할까요?');
        if (!ok) return;
        showPending('🔄 생성 테스트 중... (콜드 스타트면 수십 초 걸릴 수 있습니다)');
        vscode.postMessage({
            type: 'test_generation',
            provider: cfg.llmProvider,
            apiKey: cfg.apiKey,
            model: cfg.model,
        });
    });

    vscode.postMessage({ type: 'webview_ready' });
})();
