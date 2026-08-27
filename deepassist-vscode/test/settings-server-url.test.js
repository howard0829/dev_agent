/*
 * 서버 주소는 설정 패널의 소유가 아니다 — 회귀 고정.
 *
 * 배경(2026-08-27): `index.html`에 "main.js 호환용"으로 숨겨 둔 빈 `#server-url` input이
 * `collect()`를 타고 확장으로 흘러가 `gtas.serverUrl`을 `""`로 덮어썼다. 주소의 출처는
 * `설정 gtas.serverUrl` > `환경변수 GTAS_SERVER_URL` > `빌드 주입값` 셋뿐이고, 패널은
 * 그 셋 중 무엇도 읽거나 쓰지 않는다.
 *
 * ⚠ 이 테스트가 막는 것은 "입력란을 되살리는 것"이 아니라 **패널이 주소를 저장 경로에
 *   싣는 것**이다. 표시용으로 되살리더라도 `persist_config`에는 실리면 안 된다.
 *
 * 실행: npm test  (node --test · jsdom)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadSettings, providerMeta } = require('./helpers/settings-dom');

const VLLM = providerMeta('vLLM', { default_model: 'm1', models: ['m1', 'm2'] });
const OPENAI = providerMeta('OpenAI', {
    default_model: 'gpt-x',
    capabilities: { needs_api_key: true, exposes_endpoint: false },
});

/** 서버 session_init 1건. `extra`로 구버전 필드를 섞어 볼 수 있다. */
function init(h, config = {}) {
    h.send('init', {
        config: Object.assign({ llmProvider: 'vLLM', providerConfigs: {}, apiKeys: {} }, config),
        providers: [VLLM, OPENAI],
        default_provider: 'vLLM',
    });
}

const persists = (h) => h.posted.filter((m) => m.type === 'persist_config');

test('저장 메시지에 serverUrl을 싣지 않는다', () => {
    const h = loadSettings();
    init(h);
    h.setValue('model-select', 'm2');
    h.clickProvider('OpenAI');
    h.setValue('api-key', 'sk-test');

    const sent = persists(h);
    assert.ok(sent.length > 0, 'persist_config가 한 번은 나가야 한다');
    for (const m of sent) {
        assert.ok(!('serverUrl' in m.config),
            `persist_config.config에 serverUrl이 실렸다: ${JSON.stringify(m.config)}`);
    }
    // 저장돼야 할 것들은 그대로 나간다 — "안 보낸다"가 "아무것도 안 보낸다"가 되면 안 된다.
    const last = sent[sent.length - 1].config;
    assert.equal(last.llmProvider, 'OpenAI');
    assert.equal(last.apiKey, 'sk-test');
    assert.equal(last.providerConfigs.vLLM.model, 'm2');
});

test('확장이 serverUrl을 내려줘도(구버전 계약) 되돌려 보내지 않는다', () => {
    const h = loadSettings();
    init(h, { serverUrl: 'ws://user-typed:8000' });
    h.setValue('model-select', 'm2');

    for (const m of persists(h)) {
        assert.ok(!('serverUrl' in m.config),
            '내려받은 serverUrl이 저장 경로로 되돌아갔다 — 사용자 설정을 덮어쓴다');
    }
});

test('#server-url 없이도 로드·조작에 예외가 없다', () => {
    const h = loadSettings();
    init(h);
    h.clickProvider('OpenAI');
    h.clickProvider('vLLM');
    assert.deepEqual(h.errors, [], `webview 예외 발생: ${h.errors.join(' | ')}`);
    // 리스너 등록 목록에서 빠뜨리면 `$('server-url')`이 null이라 로드 시점에 전부 죽는다.
    assert.equal(h.$('server-url'), null, '숨은 입력란은 제거된 상태여야 한다');
});
