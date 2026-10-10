/*
 * 화면 사본 저장의 박자 — `src/transcript/screen-persister.ts` (Phase 3, 설계 client-owned-transcript §24).
 * 실행: npm test
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');
const { ScreenPersister } = loadTs('transcript/screen-persister.ts').mod;

function setup(delayMs = 20) {
    const saved = [];
    let v = 0;
    const p = new ScreenPersister({
        exportState: () => ({ v }), save: async (s) => { saved.push(s.v); }, log: () => {}, delayMs,
    });
    return { p, saved, bump: () => { v += 1; p.schedule(); } };
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

test('스로틀 — 변경이 계속돼도 주기마다 저장한다(디바운스면 스트리밍 동안 한 번도 쓰지 않는다)', async () => {
    const { saved, bump } = setup(30);
    for (let i = 0; i < 12; i++) { bump(); await sleep(8); }
    await sleep(40);
    assert.ok(saved.length >= 2, `저장 ${saved.length}회`);
    assert.strictEqual(saved.at(-1), 12, '마지막 상태가 남는다');
});

test('flush는 예약을 당겨 지금 저장하고, 바뀐 것이 없으면 쓰지 않는다 · dispose 뒤에는 받지 않는다', async () => {
    const { p, saved, bump } = setup(10_000);
    bump();
    await p.flush();
    assert.deepStrictEqual(saved, [1]);
    await p.flush();
    assert.deepStrictEqual(saved, [1]);
    bump();
    await p.dispose();
    assert.deepStrictEqual(saved, [1, 2]);
    bump();
    await sleep(20);
    assert.deepStrictEqual(saved, [1, 2]);
});
