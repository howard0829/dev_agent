/*
 * 열린 대화 탭 목록(`src/session/open-tabs.ts`) — 재시작 뒤 탭을 되살리는 저장 형식.
 * 설계: docs/design/multi-session-tabs.html §07.
 *
 * 고정하는 것: 형식 검사 · 옛 키 이관 · 옛 키 동시 기록(구버전 vsix로 되돌려도 첫 대화가 이어진다) · 되돌렸다 다시 올리면 구버전의 대화 · 손상된 값은 버린다 ·
 * 탭마다 포인터 칸이 따로다(M8 — 공유하면 둘째 탭의 대화가 재시작 때 돌아오지 않는다, §11 C1).
 * 음성 대조: `save()`에서 옛 키 쓰기를 빼면 "옛 키 동시 기록"이, `pointer()`가 항목 하나를 공유하면 "칸이 따로다"가 실패한다.
 *
 * 실행: npm test
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');

const { mod } = loadTs('session/open-tabs.ts');
const { OpenTabs, parseOpenTabs, OPEN_TABS_KEY, LEGACY_POINTER_KEY } = mod;

function memento(init = {}) {
    const m = new Map(Object.entries(init));
    return { get: (k) => m.get(k), update: (k, v) => { if (v === undefined) m.delete(k); else m.set(k, v); }, m };
}
let n = 0;
const keyGen = () => `key${++n}`;
const C1 = '11111111-1111-4111-8111-111111111111';
const C2 = '22222222-2222-4222-8222-222222222222';

test('형식 검사 — 버전이 다르거나 배열이 아니면 빈 목록 · 잘못된 항목은 버린다 · 키 중복은 앞의 것', () => {
    assert.deepStrictEqual(parseOpenTabs(undefined), []);
    assert.deepStrictEqual(parseOpenTabs('x'), []);
    assert.deepStrictEqual(parseOpenTabs({ v: 2, tabs: [] }), []);
    assert.deepStrictEqual(parseOpenTabs({ v: 1, tabs: 'x' }), []);
    assert.deepStrictEqual(parseOpenTabs({ v: 1, tabs: [
        { key: 'a', conversation: C1 }, { key: 'bad key!' }, null, { key: 'a', conversation: C2 },
        { key: 'b', conversation: 5, detached: true },
    ] }), [
        { key: 'a', conversation: C1, detached: false },
        { key: 'b', conversation: null, detached: true },
    ]);
});

test('손상된 값은 버린다 — 기동이 막히지 않고, 첫 대화는 옛 키(첫 항목과 늘 같다)로 되찾는다', () => {
    assert.deepStrictEqual(new OpenTabs(memento({ [OPEN_TABS_KEY]: { v: 1, tabs: [{ nope: true }] } }), keyGen).load(), []);
    const kv = memento({ [OPEN_TABS_KEY]: { v: 1, tabs: [{ nope: true }] }, [LEGACY_POINTER_KEY]: C1 });
    const list = new OpenTabs(kv, keyGen).load();
    assert.deepStrictEqual(list.map((e) => [e.conversation, e.detached]), [[C1, false]]);
});

test('옛 키 이관 — 새 키가 없고 옛 포인터가 있으면 항목 하나로 옮겨 저장한다', () => {
    const kv = memento({ [LEGACY_POINTER_KEY]: C1 });
    const tabs = new OpenTabs(kv, () => 'migrated');
    assert.deepStrictEqual(tabs.load(), [{ key: 'migrated', conversation: C1, detached: false }]);
    assert.deepStrictEqual(kv.get(OPEN_TABS_KEY), { v: 1, tabs: [{ key: 'migrated', conversation: C1, detached: false }] });
    assert.deepStrictEqual(new OpenTabs(memento(), keyGen).load(), [], '둘 다 없으면 빈 목록');
});

test('옛 키 동시 기록 — 첫 항목의 대화를 옛 키에도 쓴다(구버전으로 되돌려도 이어진다)', () => {
    const kv = memento();
    const tabs = new OpenTabs(kv, keyGen);
    tabs.load();
    tabs.add('a'); tabs.add('b');
    tabs.pointer('b').set(C2);
    assert.strictEqual(kv.get(LEGACY_POINTER_KEY), undefined, '둘째 탭의 대화는 옛 키에 쓰지 않는다');
    tabs.pointer('a').set(C1);
    assert.strictEqual(kv.get(LEGACY_POINTER_KEY), C1);
    tabs.remove('a');
    assert.strictEqual(kv.get(LEGACY_POINTER_KEY), C2, '첫 항목이 빠지면 다음 항목의 대화가 옛 키에 간다');
    tabs.pointer('b').set(undefined);
    assert.strictEqual(kv.get(LEGACY_POINTER_KEY), undefined);
});

/** 부작용 재검토(2026-11-27) — 1.4.0 → 구버전으로 되돌렸다가 → 다시 1.4.0. 구버전은 옛 키만 바꾼다. */
test('되돌렸다가 다시 올리면 구버전이 이어 쓰던 대화(옛 키)를 첫 항목으로 되찾는다', () => {
    const C3 = '33333333-3333-4333-8333-333333333333';
    const kv = memento();
    const v14 = new OpenTabs(kv, keyGen);
    v14.load();
    v14.add('a'); v14.add('b');
    v14.pointer('a').set(C1);
    v14.pointer('b').set(C2);
    kv.update(LEGACY_POINTER_KEY, C3);
    const again = new OpenTabs(kv, keyGen);
    const list = again.load();
    assert.deepStrictEqual(list.map((e) => [e.key, e.conversation]), [['a', C3], ['b', C2]], '첫 항목은 구버전의 대화 · 다른 탭은 그대로');
    assert.strictEqual(kv.get(LEGACY_POINTER_KEY), C3, '저장이 옛 키를 낡은 값으로 덮지 않는다');
    assert.strictEqual(kv.get(OPEN_TABS_KEY).tabs[0].conversation, C3, '바로 저장한다');

    kv.update(LEGACY_POINTER_KEY, C2);
    assert.deepStrictEqual(new OpenTabs(kv, keyGen).load().map((e) => e.conversation), [C3, C2], '다른 탭이 쥔 대화면 건드리지 않는다');

    const empty = memento({ [OPEN_TABS_KEY]: { v: 1, tabs: [] }, [LEGACY_POINTER_KEY]: C1 });
    const one = new OpenTabs(empty, keyGen).load();
    assert.strictEqual(one.length, 1);
    assert.strictEqual(one[0].conversation, C1, '목록이 비어 있어도 구버전의 대화를 되찾는다');

    const same = memento();
    const t = new OpenTabs(same, keyGen);
    t.load(); t.add('x'); t.pointer('x').set(C1);
    const updates = [];
    const spy = { get: same.get, update: (k, v) => { updates.push(k); same.update(k, v); } };
    assert.deepStrictEqual(new OpenTabs(spy, keyGen).load().map((e) => e.conversation), [C1]);
    assert.deepStrictEqual(updates, [], '옛 키가 첫 항목과 같으면(평상시) 아무것도 쓰지 않는다');
});

test('포인터 칸은 탭마다 따로다 · 목록 정리(retain)와 분리 표시', () => {
    const kv = memento();
    const tabs = new OpenTabs(kv, keyGen);
    tabs.load();
    tabs.add('a'); tabs.add('b'); tabs.add('c');
    tabs.pointer('a').set(C1);
    tabs.pointer('b').set(C2);
    assert.strictEqual(tabs.pointer('a').get(), C1);
    assert.strictEqual(tabs.pointer('b').get(), C2);
    assert.strictEqual(tabs.pointer('c').get(), undefined);
    tabs.setDetached('b', true);
    tabs.retain(['b', 'a']);
    assert.deepStrictEqual(kv.get(OPEN_TABS_KEY).tabs, [
        { key: 'b', conversation: C2, detached: true },
        { key: 'a', conversation: C1, detached: false },
    ]);
    assert.strictEqual(kv.get(LEGACY_POINTER_KEY), C2, '순서가 바뀌면 옛 키도 새 첫 항목을 따른다');
    tabs.pointer('zzz').set(C1);
    assert.strictEqual(tabs.has('zzz'), false, '없는 탭의 칸에 쓰면 무시한다');
});
