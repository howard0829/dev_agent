/*
 * 화면 사본 저장의 박자 — `src/transcript/screen-persister.ts` (Phase 3, 설계 client-owned-transcript §24·§25).
 * 실행: npm test
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');
const { ScreenPersister } = loadTs('transcript/screen-persister.ts').mod;

function setup({ historyDelayMs = 10, openDelayMs = 30, canSave = () => true } = {}) {
    const rev = { history: 0, open: 0 };
    const saved = [];
    const calls = { history: 0, open: 0 };
    const p = new ScreenPersister({
        source: {
            revisions: () => ({ ...rev }),
            exportHistory: () => { calls.history++; return { h: rev.history }; },
            exportOpen: () => { calls.open++; return { o: rev.open }; },
        },
        canSave, save: async (part) => { saved.push(part); }, log: () => {}, historyDelayMs, openDelayMs,
    });
    return {
        p, saved, calls,
        openChange: () => { rev.open++; p.schedule(); },
        historyChange: () => { rev.history++; rev.open++; p.schedule(); },
    };
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

test('열린 턴만 바뀌면 열린 턴만 — 끝난 턴(큰 기록)은 바뀔 때만 다시 쓴다', async () => {
    const { p, saved, calls, openChange, historyChange } = setup();
    historyChange();
    await p.flush();
    for (let i = 0; i < 5; i++) { openChange(); await p.flush(); }
    assert.strictEqual(calls.history, 1, '턴 도중의 변화가 끝난 턴 전체를 다시 쓰게 하면 긴 턴 하나에 수백 MB를 쓴다');
    assert.strictEqual(saved.filter((s) => 'history' in s).length, 1);
    assert.strictEqual(saved.filter((s) => 'open' in s).length, 6);
});

test('스로틀 — 변화가 계속돼도 주기마다 저장한다(디바운스면 스트리밍 동안 한 번도 쓰지 않는다)', async () => {
    const { saved, openChange } = setup({ historyDelayMs: 10, openDelayMs: 60 });
    for (let i = 0; i < 10; i++) { openChange(); await sleep(15); }
    assert.ok(saved.length >= 1);
});

test('열린 턴의 긴 예약 중에 턴이 닫히면 저장을 짧게 당긴다', async () => {
    const { saved, openChange, historyChange } = setup({ historyDelayMs: 10, openDelayMs: 1000 });
    openChange();                  // 긴 예약(1초)
    historyChange();               // 턴이 닫혔다
    await sleep(40);
    assert.strictEqual(saved.length, 1, '닫힌 턴이 1초(운영 15초) 늦게 남으면 그 사이 종료에서 빠진다');
    assert.ok('history' in saved[0]);
});

test('쓸 곳이 없으면 직렬화하지 않는다(기능 꺼짐·활성 대화 없음) · dispose 뒤에는 받지 않는다', async () => {
    let can = false;
    const { p, saved, calls, historyChange } = setup({ canSave: () => can });
    historyChange();
    await p.flush();
    assert.deepStrictEqual(calls, { history: 0, open: 0 }, '꺼져 있어도 매번 버퍼를 깊은 복사하면 확장 호스트가 그만큼 멈춘다');
    assert.deepStrictEqual(saved, []);
    can = true;
    historyChange();
    await p.dispose();
    assert.strictEqual(saved.length, 1);
    historyChange();
    await sleep(20);
    assert.strictEqual(saved.length, 1);
});

test('쓸 곳이 없던 동안의 변경은 저장한 것으로 치지 않는다 — 쓸 곳이 생기면 끝난 턴부터 쓴다', async () => {
    let can = false;
    const { p, saved, historyChange } = setup({ canSave: () => can });
    historyChange();
    await p.flush();                       // 대화 생성이 아직 큐에 있다
    can = true;
    await p.flush();                       // 새 변경 없이 — 그래도 써야 한다
    assert.strictEqual(saved.length, 1);
    assert.ok('history' in saved[0], '끝난 턴 파일이 영영 쓰이지 않는다');
});
