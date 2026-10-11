/*
 * 내 스킬 규칙(클라 사본 src/skills/skill-rules.ts) — 서버(SSOT)와 같은 사유를 내는가 · 이름 입력 검사 · 상한 광고.
 * 설계: docs/design/skills-ui.html §06 "규칙은 한 곳에서" · D12 · S24
 *
 * 말뭉치(test/fixtures/skill-rules-corpus.json)의 기대 사유는 서버 `validate_user_skill`이 낸 것이고, 서버 쪽은
 * tests/test_skill_rules_pair.py가 같은 말뭉치로 고정한다 — 두 테스트가 함께 "같은 입력 → 같은 사유"를 보장한다.
 *
 * 음성 대조(2026-10-11): 모듈이 없던 시점에는 번들부터 실패한다. 변이 — allowlist 검사를 뺀 사본 · 바이트 대신 글자 수로 센
 * 사본 · 줄 끝 주석을 버리지 않는 사본에서 각각 말뭉치 항목이 실패한다.
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');
const corpus = require('./fixtures/skill-rules-corpus.json').cases;

const { mod: R } = loadTs('skills/skill-rules.ts');

for (const c of corpus) {
    test(`말뭉치 — ${c.why}`, () => {
        assert.strictEqual(R.validateUserSkill(c.name, c.content, { maxBytes: c.max_bytes, maxCount: 50 }), c.expect);
        if (c.expect === null && 'description' in c) assert.strictEqual(R.describe(c.content).description, c.description);
    });
}

test('새 스킬 이름 입력 — 형식 · 중복 · 개수 상한', () => {
    const lim = { maxBytes: 100, maxCount: 2 };
    assert.strictEqual(R.newNameProblem('pr-summary', [], lim), null);
    assert.match(R.newNameProblem('PR', [], lim), /소문자/);
    assert.match(R.newNameProblem('a', ['a'], lim), /이미 있습니다/);
    assert.match(R.newNameProblem('c', ['a', 'b'], lim), /2개까지/);
});

test('상한 광고 — 서버 값이 있으면 그것, 없거나 이상하면 기본값', () => {
    assert.deepStrictEqual(R.limitsFrom({ max_bytes: 1000, max_count: 3 }), { maxBytes: 1000, maxCount: 3 });
    assert.deepStrictEqual(R.limitsFrom(undefined), R.DEFAULT_LIMITS);
    assert.deepStrictEqual(R.limitsFrom({ max_bytes: -1, max_count: 'x' }), R.DEFAULT_LIMITS);
});
