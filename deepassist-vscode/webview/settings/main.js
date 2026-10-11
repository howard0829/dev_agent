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
 * ⚠ 모델 칸의 형태도 **서버 데이터가 정한다**(ADR-0006): `models` 목록이 오면 드롭다운,
 *   비어 있으면 텍스트 입력. 목록의 출처는 서버 `.env` 선언 하나이고 **조회하지 않는다**.
 *   폐기된 것은 LiteLLM 조회 기반 "사용 가능: …" **힌트**이며(연결 테스트와 다른 말을
 *   했다), 그것을 되살리지 말 것 — 모델명 유효성은 여전히 "연결 테스트"가 확인한다.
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
                configs = normalizeConfigs(config.providerConfigs);
                keys = Object.assign({}, config.apiKeys || {});
                currentProvider = config.llmProvider || '';
                if (payload.providers) providers = payload.providers;
                if (payload.default_provider) defaultProvider = payload.default_provider;
                hydrate();
                if (payload.skills) renderSkills(payload.skills);
                break;
            }
            case 'skills_state':
                renderSkills(payload);
                break;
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

    /** 서버가 선언한 모델 선택지. 비어 있으면 이 프로바이더는 텍스트 입력을 쓴다. */
    function modelsOf(id) {
        const p = findProvider(id);
        return (p && Array.isArray(p.models) ? p.models : [])
            .map((m) => String(m || '')).filter(Boolean);
    }

    /** 지금 모델 값을 들고 있는 엘리먼트(드롭다운 또는 텍스트 입력). */
    function modelEl(id) {
        return modelsOf(id).length ? $('model-select') : $('model-input');
    }

    /**
     * 스킬 섹션(skills-ui.html §06). 이름·설명은 서버 운영자 파일에서 온다 — textContent로만 넣는다.
     * 상태 문구는 운영자가 볼 것이 달라 갈라 쓴다: 연결 전 · 구 서버(skills 키 없음) · 목록 없음.
     */
    function renderSkills(state) {
        const status = document.getElementById('skills-status');
        const group = document.getElementById('skills-default-group');
        const list = document.getElementById('skills-default');
        if (!status || !group || !list) return;
        const skills = Array.isArray(state.skills) ? state.skills : [];
        let text = '';
        if (state.status === 'unsupported') text = '서버 버전이 스킬을 지원하지 않습니다.';
        else if (state.status === 'unknown') text = state.connected ? '기본 스킬 목록을 불러오는 중…' : '서버에 연결되면 기본 스킬 목록을 불러옵니다.';
        else if (!state.connected) text = '서버 연결이 끊겼습니다 — 마지막으로 받은 목록입니다.';
        else if (!skills.length) text = '기본 스킬이 없습니다. 서버 운영자가 추가하면 다시 연결할 때 보입니다.';
        status.textContent = text;
        status.hidden = !text;
        list.textContent = '';
        for (const sk of skills) {
            const li = document.createElement('li');
            li.className = 'skills-item';
            const head = document.createElement('div');
            head.className = 'skills-item-head';
            const name = document.createElement('span');
            name.className = 'skills-item-name';
            name.textContent = '/' + sk.name;
            const badge = document.createElement('span');
            badge.className = 'skills-badge';
            badge.textContent = '기본';
            head.append(name, badge);
            if (sk.argument_hint) {
                const hint = document.createElement('span');
                hint.className = 'field-hint';
                hint.textContent = sk.argument_hint;
                head.appendChild(hint);
            }
            li.appendChild(head);
            if (sk.description) {
                const d = document.createElement('div');
                d.className = 'skills-item-desc';
                d.textContent = sk.description;
                li.appendChild(d);
            }
            list.appendChild(li);
        }
        group.hidden = !skills.length;
        renderMySkills(state.mine);
    }

    // 내 스킬 항목의 상태 표시 — 거부 사유는 서버 결과(또는 같은 규칙의 미리 검사)와 같은 문구다.
    const MINE_TAG = { synced: '✓ 동기화됨', rejected: '거부', invalid: '거부', pending: '동기화 대기', local: '' };

    /** 내 스킬(PC 폴더 · 항목별 동기화 상태). 상태 문구는 운영자가 볼 것이 달라 갈라 쓴다(§06). */
    function renderMySkills(mine) {
        const group = document.getElementById('skills-mine-group');
        if (!group) return;
        if (!mine || typeof mine !== 'object') { group.hidden = true; return; }
        group.hidden = false;
        document.getElementById('skills-mine-dir').textContent = mine.dir || '';
        const items = Array.isArray(mine.items) ? mine.items : [];
        let text = '';
        if (!mine.connected) text = '서버에 연결되면 동기화합니다. 만들기·가져오기·편집·삭제는 지금도 됩니다.';
        else if (mine.server === 'unsupported') text = '';        // 위 상태 줄이 "서버 버전이 스킬을 지원하지 않습니다"를 보인다
        else if (mine.server === 'ok' && !mine.accepted) text = '이 서버는 사용자 스킬을 받지 않습니다.';
        else if (mine.syncing) text = '동기화 중…';
        if (!items.length) text = (text ? text + ' ' : '') + '내 스킬이 없습니다 — ＋ 새 스킬로 만들거나 SKILL.md를 가져옵니다.';
        const status = document.getElementById('skills-mine-status');
        status.textContent = text;
        status.hidden = !text;
        const list = document.getElementById('skills-mine');
        list.textContent = '';
        for (const it of items) {
            if (!it || typeof it.name !== 'string') continue;
            const li = document.createElement('li');
            li.className = 'skills-item';
            const head = document.createElement('div');
            head.className = 'skills-item-head';
            const name = document.createElement('span');
            name.className = 'skills-item-name';
            name.textContent = '/' + it.name;
            const badge = document.createElement('span');
            badge.className = 'skills-badge';
            badge.textContent = '내 스킬';
            head.append(name, badge);
            const tagText = MINE_TAG[it.status] || '';
            if (tagText) {
                const tag = document.createElement('span');
                tag.className = 'skills-tag ' + it.status;
                tag.textContent = tagText;
                head.appendChild(tag);
            }
            const tools = document.createElement('span');
            tools.className = 'skills-tools';
            for (const [label, type] of [['편집', 'skill_edit'], ['삭제', 'skill_delete']]) {
                const b = document.createElement('button');
                b.className = 'link-btn';
                b.textContent = label;
                b.addEventListener('click', () => vscode.postMessage({ type, name: it.name }));
                tools.appendChild(b);
            }
            head.appendChild(tools);
            li.appendChild(head);
            if (it.reason) {
                const r = document.createElement('div');
                r.className = 'skills-item-reason';
                r.textContent = it.reason;
                li.appendChild(r);
            }
            if (it.description) {
                const d = document.createElement('div');
                d.className = 'skills-item-desc';
                d.textContent = it.description;
                li.appendChild(d);
            }
            list.appendChild(li);
        }
    }

    function escapeHtml(s) {
        return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;').replace(/'/g, '&#039;');
    }

    /**
     * 모델 칸을 그린다 — 목록이 있으면 드롭다운, 없으면 텍스트 입력(ADR-0006).
     *
     * ⚠ 목록 밖의 저장값은 **첫 항목으로 보정**한다. 그대로 두면 select가 표시할 수 없는
     *   값이라 빈칸으로 보이는데, 저장소에는 남아 실행은 그 값으로 나간다 — "보이는 모델
     *   ≠ 도는 모델"이 된다. 보정 결과는 호출부가 곧바로 저장한다.
     */
    function renderModelField(provider, value) {
        const list = modelsOf(provider);
        const select = $('model-select');
        const input = $('model-input');
        const label = $('model-label');
        if (list.length) {
            select.innerHTML = list.map((m) =>
                `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`).join('');
            select.value = list.indexOf(value) >= 0 ? value : list[0];
            select.style.display = '';
            input.style.display = 'none';
            if (label) label.htmlFor = 'model-select';
        } else {
            input.value = value;
            input.style.display = '';
            select.style.display = 'none';
            select.innerHTML = '';       // 안 보이는 칸에 남은 값이 잡히지 않게 비운다
            if (label) label.htmlFor = 'model-input';
        }
    }

    function hydrate() {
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
        configs[currentProvider] = { model: modelEl(currentProvider).value };
        if (capsOf(currentProvider).needs_api_key) keys[currentProvider] = $('api-key').value;
    }

    /** capabilities에 따라 입력란을 그리고 **그 프로바이더의** 값을 채운다. */
    function onProviderChange(provider) {
        const caps = capsOf(provider);
        $('row-api-key').style.display = caps.needs_api_key ? '' : 'none';

        const saved = configs[provider] || {};
        // 초기값: 그 프로바이더에 저장된 값 → 서버 .env(default_*). 둘 다 없으면 빈칸.
        renderModelField(provider, saved.model || providerDefault(provider, 'default_model'));
        $('api-key').value = keys[provider] || providerDefault(provider, 'default_api_key');

        // 서버가 주지 않으면(사내망 주소 등) 줄 자체를 숨긴다. "미설정" 문구를 대신 띄우지
        // 말 것 — 클라는 "비공개"와 "미설정"을 구분할 수 없고, 미설정은 연결 테스트가 알린다.
        const envUrl = providerDefault(provider, 'default_url');
        $('base-url-display').textContent = envUrl ? `엔드포인트(서버 .env): ${envUrl}` : '';
        $('base-url-display').style.display = envUrl ? '' : 'none';

        // 화면에 그려진 값을 그대로 메모리 칸에도 반영한다 — 드롭다운이 목록 밖 저장값을
        // 보정했을 때, 다음 저장까지 "보이는 값"과 "보낼 값"이 갈리지 않게.
        if (provider) configs[provider] = { model: modelEl(provider).value };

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
            llmProvider: currentProvider,
            providerConfigs: configs,
            apiKey: caps.needs_api_key ? $('api-key').value : undefined,
        };
    }

    function persistConfig() {
        captureCurrent();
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

    // ⚠ 드롭다운(`model-select`)도 함께 건다 — 빠뜨리면 모델을 골라도 저장되지 않아,
    //   화면에는 고른 값이 보이는데 실행은 종전 값으로 나간다.
    ['api-key', 'model-input', 'model-select'].forEach((id) => {
        $(id).addEventListener('input', persistSoon);
        $(id).addEventListener('change', persistNow);
    });

    // 내 스킬 버튼 — 동작은 확장이 한다(입력 상자·파일 대화상자·에디터는 webview 밖이다).
    $('skill-new-btn').addEventListener('click', () => vscode.postMessage({ type: 'skill_new' }));
    $('skill-import-btn').addEventListener('click', () => vscode.postMessage({ type: 'skill_import' }));
    $('skills-folder-btn').addEventListener('click', () => vscode.postMessage({ type: 'skills_open_folder' }));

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
            model: modelEl(currentProvider).value,
        });
    });

    vscode.postMessage({ type: 'webview_ready' });
})();
