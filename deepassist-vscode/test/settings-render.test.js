/*
 * 설정 패널 렌더 계약 — 모델 칸의 형태는 **서버 데이터가 정한다**(ADR-0006).
 *
 * 서버 `ui_meta()`가 내려주는 `models` 목록이 비어 있지 않으면 드롭다운, 비어 있으면
 * 종전대로 텍스트 입력이다. 프로바이더 이름으로 분기하지 않는다는 ADR-0003의 성질을
 * 그대로 유지해야 하므로, 여기서 고정하는 것은 "이름"이 아니라 "데이터 → 형태"다.
 *
 * ⚠ jsdom에는 레이아웃이 없다 — 여기서 볼 수 있는 것은 `style.display`와 값·이벤트뿐이다.
 *
 * 실행: npm test  (node --test · jsdom)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadSettings, providerMeta } = require('./helpers/settings-dom');

/** 서버 session_init을 흉내 낸 init 1건. */
function init(h, providers, config = {}) {
    h.send('init', {
        config: Object.assign({
            serverUrl: 'ws://server:8000',
            llmProvider: providers[0].id,
            providerConfigs: {},
            apiKeys: {},
        }, config),
        providers,
        default_provider: providers[0].id,
    });
}

const OPENAI = providerMeta('OpenAI', {
    default_model: 'GLM-5.2',
    models: ['GLM-5.2', 'Kimi-K2.6'],
    capabilities: { needs_api_key: true, exposes_endpoint: true },
});
const VLLM = providerMeta('vLLM', {
    default_model: 'minimax-m2.5',
    models: ['minimax-m2.5'],
});

test('목록이 오면 드롭다운으로 그리고, 첫 항목(= default_model)이 선택된다', () => {
    const h = loadSettings();
    init(h, [OPENAI]);

    assert.ok(h.shown('model-select'), '목록이 있으면 드롭다운이 보여야 한다');
    assert.ok(!h.shown('model-input'), '텍스트 입력은 숨어야 한다');
    assert.deepStrictEqual(h.options('model-select'), ['GLM-5.2', 'Kimi-K2.6'],
        '선택지는 서버 목록 그대로여야 한다');
    assert.strictEqual(h.$('model-select').value, 'GLM-5.2');
    assert.deepStrictEqual(h.errors, []);
});

test('목록이 없으면 종전대로 텍스트 입력이다', () => {
    const h = loadSettings();
    init(h, [providerMeta('OpenAI', { default_model: 'gpt-4o-mini', models: [] })]);

    assert.ok(h.shown('model-input'), '목록이 없으면 텍스트 입력이어야 한다');
    assert.ok(!h.shown('model-select'));
    assert.strictEqual(h.$('model-input').value, 'gpt-4o-mini');
    assert.strictEqual(h.$('model-select').options.length, 0,
        '안 보이는 드롭다운에 값이 남으면 안 된다');
});

test('구버전 서버(models 필드 자체가 없음)에서도 종전대로 동작한다', () => {
    const h = loadSettings();
    // `providerMeta` 헬퍼를 쓰지 않는다 — 필드가 **아예 없는** 상태가 이 테스트의 대상이다.
    init(h, [{
        id: 'OpenAI', label: 'OpenAI', visible: true, enabled: true,
        default_url: '', default_model: 'gpt-4o-mini', default_api_key: '',
        capabilities: { needs_api_key: true, exposes_endpoint: false },
    }]);

    assert.ok(h.shown('model-input'), '필드가 없으면 텍스트 입력이어야 한다(하위호환)');
    assert.strictEqual(h.$('model-input').value, 'gpt-4o-mini');
    assert.deepStrictEqual(h.errors, [], 'undefined 목록에 접근해 터지면 안 된다');
});

test('드롭다운에서 고른 값이 그대로 저장 요청에 실린다', () => {
    const h = loadSettings();
    init(h, [OPENAI]);
    h.setValue('model-select', 'Kimi-K2.6');

    const persisted = h.posted.filter((m) => m.type === 'persist_config').pop();
    assert.ok(persisted, '고르면 저장 요청이 나가야 한다(리스너 누락 회귀 방어)');
    assert.strictEqual(persisted.config.providerConfigs.OpenAI.model, 'Kimi-K2.6');
});

test('연결 테스트는 드롭다운에서 고른 모델을 보낸다', () => {
    const h = loadSettings();
    init(h, [OPENAI]);
    h.setValue('model-select', 'Kimi-K2.6');
    h.$('connection-test-btn').click();

    const req = h.posted.filter((m) => m.type === 'test_connection').pop();
    assert.strictEqual(req.model, 'Kimi-K2.6',
        '텍스트 입력만 읽으면 테스트한 값과 실행할 값이 갈린다');
});

test('프로바이더마다 칸의 형태와 값이 따로 유지된다', () => {
    const h = loadSettings();
    init(h, [VLLM, providerMeta('OpenAI', { default_model: 'gpt-4o-mini', models: [] })],
        { llmProvider: 'vLLM' });

    assert.ok(h.shown('model-select'), 'vLLM은 목록이 있으므로 드롭다운');
    h.clickProvider('OpenAI');
    assert.ok(h.shown('model-input'), 'OpenAI는 목록이 없으므로 텍스트 입력');
    h.setValue('model-input', 'gpt-4o');

    h.clickProvider('vLLM');
    assert.strictEqual(h.$('model-select').value, 'minimax-m2.5');
    h.clickProvider('OpenAI');
    assert.strictEqual(h.$('model-input').value, 'gpt-4o',
        '떠날 때 담아 둔 값이 돌아왔을 때 남아 있어야 한다(ADR-0005)');
});

test('목록 밖의 저장값은 첫 항목으로 보정된다', () => {
    const h = loadSettings();
    // 손편집·구버전 잔재로 목록에 없는 이름이 남아 있는 상태.
    init(h, [OPENAI], { providerConfigs: { OpenAI: { model: '없어진-모델' } } });

    assert.strictEqual(h.$('model-select').value, 'GLM-5.2',
        'select가 표시할 수 없는 값을 두면 빈칸으로 보이는데 실행은 그 값으로 나간다');
    h.$('connection-test-btn').click();
    const req = h.posted.filter((m) => m.type === 'test_connection').pop();
    assert.strictEqual(req.model, 'GLM-5.2', '보이는 값과 보내는 값이 같아야 한다');
});

test('재연결(session_config)로 목록이 바뀌면 칸의 형태도 따라 바뀐다', () => {
    const h = loadSettings();
    init(h, [providerMeta('OpenAI', { default_model: 'gpt-4o-mini', models: [] })]);
    assert.ok(h.shown('model-input'));

    // 서버 `.env`에 목록이 생긴 뒤 재연결.
    h.send('session_config', {
        providers: [OPENAI],
        default_provider: 'OpenAI',
        provider_configs: { OpenAI: { model: 'GLM-5.2' } },
    });
    assert.ok(h.shown('model-select'), '목록이 생기면 드롭다운으로 전환되어야 한다');
    assert.deepStrictEqual(h.options('model-select'), ['GLM-5.2', 'Kimi-K2.6']);
});
