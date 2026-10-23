/*
 * provider_config.rag_api_key — 문서 RAG용 키는 현재 프로바이더와 무관하게 저장된 키를 싣는다(서버 ADR-0016).
 *
 * vLLM(키 입력란 없음)을 골라도 OpenAI 칸에 저장해 둔 키가 rag_api_key로 나가야 한다. api_key는 종전처럼
 * 현재 프로바이더 것만 — vLLM에 OpenAI 키가 실려 나가면 안 된다(ADR-0002·0005).
 * 음성 대조(2026-10-23): 구현 전 ws-client에는 rag_api_key가 없어 둘째·셋째 테스트가 실패한다.
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');

function client(keys, provider) {
    class FakeWS { constructor() {} close() {} terminate() {} send() {} }
    const { mod, vscode } = loadTs('connection/ws-client.ts', { ws: FakeWS });
    vscode.__reset();
    vscode.__state.config['gtas.llmProvider'] = provider;
    const creds = { get: (p) => keys[p] || '', all: () => ({ ...keys }) };
    const c = new mod.WSClient('ws://127.0.0.1:1', '', creds);
    const sent = [];
    c.ws = { send: (s) => sent.push(JSON.parse(s)) };
    c.connected = true;
    return { c, sent, mod, creds };
}

test('ragApiKey — 현재 프로바이더 키 우선, 없으면 저장된 키(id 정렬순), 아무것도 없으면 빈 문자열', () => {
    const { mod } = client({}, '');
    const creds = (keys) => ({ get: (p) => keys[p] || '', all: () => ({ ...keys }) });
    assert.strictEqual(mod.ragApiKey(creds({ OpenAI: 'sk-o', vLLM: '' }), 'vLLM'), 'sk-o');
    assert.strictEqual(mod.ragApiKey(creds({ OpenAI: 'sk-o', vLLM: 'sk-v' }), 'vLLM'), 'sk-v');
    assert.strictEqual(mod.ragApiKey(creds({ Zeta: 'sk-z', Alpha: 'sk-a' }), 'vLLM'), 'sk-a');
    assert.strictEqual(mod.ragApiKey(creds({}), 'vLLM'), '');
    assert.strictEqual(mod.ragApiKey(null, 'vLLM'), '');
});

test('vLLM 선택 — api_key는 비고 rag_api_key에 OpenAI 저장 키가 실린다', () => {
    const { c, sent } = client({ OpenAI: 'sk-saved' }, 'vLLM');
    assert.strictEqual(c.sendPrompt('q', '', '/ws', 'linux', 'agent', [], null, []), true);
    const pc = sent[0].payload.provider_config;
    assert.strictEqual(pc.provider, 'vLLM');
    assert.strictEqual(pc.rag_api_key, 'sk-saved');
    assert.strictEqual(pc.api_key, '', 'vLLM 칸에 OpenAI 키를 섞지 않는다');
    assert.deepStrictEqual(Object.keys(pc).sort(), ['api_key', 'model', 'provider', 'rag_api_key']);
});

test('저장된 키가 하나도 없으면 rag_api_key는 빈 문자열(서버가 게이트웨이 키로 폴백)', () => {
    const { c, sent } = client({}, 'vLLM');
    c.sendPrompt('q', '', '/ws', 'linux', 'agent', [], null, []);
    assert.strictEqual(sent[0].payload.provider_config.rag_api_key, '');
});
