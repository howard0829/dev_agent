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
 * ⚠ Base URL은 입력하지 않는다 — 서버 `.env`가 유일한 출처다. 표시조차 서버가
 *   `default_url`을 내려준 프로바이더에서만 한다(`capabilities.exposes_endpoint`).
 * ⚠ 모델은 항상 텍스트 입력이고 **목록 힌트는 없다.** 모델명 유효성은 "연결 테스트"가
 *   확인한다 — 안내 문구를 여러 곳에 늘리지 말 것.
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
            case 'persist_result':
                showSaveResult(!!payload.ok);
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
        return (p && p.capabilities) || { needs_api_key: false, exposes_endpoint: false };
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

        // 서버가 주지 않으면(사내망 주소 등) 줄 자체를 숨긴다. "미설정" 문구를 대신 띄우지
        // 말 것 — 클라는 "비공개"와 "미설정"을 구분할 수 없고, 미설정은 연결 테스트가 알린다.
        const envUrl = providerDefault(provider, 'default_url');
        $('base-url-display').textContent = envUrl ? `엔드포인트(서버 .env): ${envUrl}` : '';
        $('base-url-display').style.display = envUrl ? '' : 'none';

        const hasEnvKey = !!(findProvider(provider) || {}).has_env_api_key;
        $('api-key-hint').textContent = hasEnvKey
            ? '비우면 서버 .env의 키를 사용합니다.'
            : '이 키로 사용량이 과금됩니다.';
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

    /**
     * 자동 저장 결과를 알리는 **수동적 표시**. 사용자에게 아무 조작도 요구하지 않는다.
     *
     * ⚠ 낙관적으로 띄우지 말 것 — 실제 저장은 확장이 비동기로 하고 실패할 수 있다
     * (키체인 없는 리눅스·Remote-SSH·컨테이너). 여기서 미리 "저장됨"을 보이면 UI가 사실과
     * 어긋나고, 사용자는 키를 넣었다고 믿는데 서버는 키가 없다고 답하는 상태가 된다.
     * 표시는 확장의 `persist_result`를 받은 뒤에만 한다.
     */
    let savedTimer = null;
    function showSaveResult(ok) {
        const el = $('save-status');
        el.className = ok ? 'save-status' : 'save-status err';
        el.textContent = ok ? '✓ 저장됨' : '⚠ 저장 실패 — 이 창에서만 유지됩니다';
        if (savedTimer) clearTimeout(savedTimer);
        // 실패는 지우지 않는다 — 사라지면 못 보고 지나간다.
        if (ok) savedTimer = setTimeout(() => { el.textContent = ''; }, 2000);
    }

    /**
     * ⚠ 저장 트리거는 **`input`**이다 — `change`만 걸면 blur/Enter 전에는 저장되지 않아,
     *   키를 입력하고 포커스를 빼기 전에 패널을 접으면(뷰 dispose) 입력값이 조용히 사라진다.
     *   서버 `.env`에 공용 키가 있는 동안에는 서버가 폴백으로 받아내 이 유실이 드러나지
     *   않았다. `.env`를 비우면 이 경로가 유일한 키 전달 수단이 된다.
     *
     *   ⚠ **저장 버튼으로 되돌리지 말 것.** 사용자에게 조작을 하나 더 시키는 것은 유실
     *   경로를 없애는 것이 아니라 유실 조건을 "안 눌렀을 때"로 옮기는 것뿐이다.
     *
     *   디바운스는 타이핑 중간값이 키체인에 매 글자 기록되는 것만 막는다(붙여넣기는
     *   `input` 1회라 지연 없이 저장된다). `change`도 함께 걸어 blur 시점에 즉시 확정한다.
     */
    const SAVE_DEBOUNCE_MS = 400;
    let saveTimer = null;
    function persistSoon() {
        if (saveTimer) clearTimeout(saveTimer);
        saveTimer = setTimeout(() => { saveTimer = null; persistConfig(); }, SAVE_DEBOUNCE_MS);
    }
    function persistNow() {
        if (saveTimer) { clearTimeout(saveTimer); saveTimer = null; }
        persistConfig();
    }

    ['server-url', 'api-key', 'model-input'].forEach((id) => {
        $(id).addEventListener('input', persistSoon);
        $(id).addEventListener('change', persistNow);
    });

    $('connection-test-btn').addEventListener('click', () => {
        showPending();
        captureCurrent();
        // 대기 중인 디바운스를 먼저 확정한다 — 테스트한 값과 실행이 쓸 값을 같게 만든다.
        // (예전에는 테스트가 DOM 값을 직접 보내고 저장은 하지 않아, "테스트는 통과하는데
        //  실행만 인증 실패"가 구조적으로 가능했다.)
        persistNow();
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
