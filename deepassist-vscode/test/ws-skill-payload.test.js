/*
 * user_message의 skill 필드 — 값이 있을 때만 싣는다(docs/design/skills-ui.html §08 · D9).
 *
 * 스킬 없는 전송의 payload가 **필드 집합까지** 종전과 같아야 한다(V14). 서버는 필드가 없으면 일반 턴으로 본다.
 * 음성 대조(2026-10-11): 구현 전 ws-client로 돌리면 둘째 테스트(skill 실림)가 실패한다. 첫 테스트는 구현 전에도
 * 통과한다 — 바뀌면 안 되는 쪽의 고정이다.
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');

function client() {
    class FakeWS { constructor() {} close() {} terminate() {} send() {} }
    const { mod, vscode } = loadTs('connection/ws-client.ts', { ws: FakeWS });
    vscode.__reset();
    const c = new mod.WSClient('ws://127.0.0.1:1');
    const sent = [];
    c.ws = { send: (s) => sent.push(JSON.parse(s)) };
    c.connected = true;
    return { c, sent };
}

const BASE_KEYS = ['active_file', 'app', 'attached_paths', 'attached_snippets', 'conversation_history', 'mode',
    'os', 'prompt', 'provider_config', 'workspace'];

test('스킬 없는 전송 — payload 필드 집합이 종전과 같다', () => {
    const { c, sent } = client();
    assert.strictEqual(c.sendPrompt('질문', '', '/ws', 'linux', 'agent', [], null, []), true);
    assert.deepStrictEqual(Object.keys(sent[0].payload).sort(), BASE_KEYS);
});

test('스킬 전송 — skill 필드가 붙고 나머지는 같다', () => {
    const { c, sent } = client();
    c.sendPrompt('이 파일', '', '/ws', 'linux', 'agent', [], null, [], 3, false, 'deepassist:review');
    assert.strictEqual(sent[0].payload.skill, 'deepassist:review');
    assert.strictEqual(sent[0].payload.prompt, '이 파일');
    assert.deepStrictEqual(Object.keys(sent[0].payload).sort(), [...BASE_KEYS, 'client_turn', 'skill'].sort());
    c.sendPrompt('x', '', '/ws', 'linux', 'agent', [], null, [], undefined, false, '');
    assert.ok(!('skill' in sent[1].payload), '빈 문자열은 싣지 않는다');
});

// ── 내 스킬 동기화 송신(2단계) — 전용 프레임, id를 끼우지 않고, 미연결이면 보류 없이 false ──
// 음성 대조(2026-10-11): 구현 전 ws-client에는 sendSkillsSync가 없어 실패한다.
test('sendSkillsSync — {seq, skills}만 싣고, 미연결이면 보내지 않는다', () => {
    const { c, sent } = client();
    assert.strictEqual(c.sendSkillsSync(4, [{ name: 'pr', content: '---\n---\n' }]), true);
    assert.deepStrictEqual(sent[0], { type: 'skills_sync', payload: { seq: 4, skills: [{ name: 'pr', content: '---\n---\n' }] } });
    c.connected = false;
    assert.strictEqual(c.sendSkillsSync(5, []), false);
    assert.strictEqual(sent.length, 1);
});
