/*
 * 내 스킬 동기화 상태(src/skills/skill-sync.ts) — 연결 단위 광고 · seq · 연결 세대 · 항목별 상태.
 * 설계: docs/design/skills-ui.html §04 · §08 · §10 · S18 · S24
 *
 * 고정하는 계약
 *   · 서버가 광고(`config.user_skills === true`)할 때만 보낸다 — 구 서버·내 스킬 꺼짐이면 0회.
 *   · session_init마다 전체 집합을 보내고, 결과는 이 연결의 것만 받는다(마지막으로 보낸 seq보다 작은 결과는 버린다).
 *   · 끊기면 광고를 내린다 — 끊긴 동안·재접속 직후(session_init 전)의 변경은 보내지 않는다.
 *   · 폴더를 읽는 동안 연결이 바뀌면 그 읽기는 보내지 않는다(이전 연결의 광고로 보내지 않게).
 *   · 미리 검사에 걸린 항목은 보내지 않고 사유를 보인다. 개수 상한을 넘는 항목도.
 *
 * 음성 대조(2026-10-11): 모듈이 없던 시점에는 번들부터 실패한다. 변이 — 끊김 때 광고를 내리지 않는 사본 · seq 검사를 뺀
 * 사본 · 세대 검사를 뺀 사본에서 각각 해당 테스트가 실패한다.
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');

const { mod: S } = loadTs('skills/skill-sync.ts');

const md = (n, extra = '') => `---\nname: ${n}\ndescription: ${n} 설명\n${extra}---\n본문\n`;

function setup(files = [{ name: 'pr', content: md('pr') }], opts = {}) {
    const sent = [];
    const sender = { connected: true, sendSkillsSync(seq, skills) { if (!this.connected) return false; sent.push({ seq, skills }); return true; } };
    let read = async () => files.map((f) => ({ file: `/d/${f.name}/SKILL.md`, ...f }));
    const st = new S.SkillsState(sender, () => '/d', () => {}, (...a) => (opts.reader || read)(...a), 5);
    const views = [];
    st.onChange((v) => views.push(v));
    return { st, sent, sender, views, setRead: (fn) => { read = fn; } };
}
const INIT_ON = { skills: [], config: { user_skills: true, user_skill_limits: { max_bytes: 4096, max_count: 2 } } };
const tick = () => new Promise((r) => setTimeout(r, 20));

test('광고가 없으면 보내지 않는다 — 구 서버 · 내 스킬 꺼짐', async () => {
    const { st, sent } = setup();
    st.onSessionInit({ config: {} });                         // skills 키 없음 = 구 서버
    await tick();
    assert.strictEqual(st.view().server, 'unsupported');
    st.onSessionInit({ skills: [], config: { user_skills: false } });
    await tick();
    assert.deepStrictEqual(sent, []);
    assert.strictEqual(st.view().items[0].status, 'local');   // 목록은 보인다(D8)
});

test('광고하면 session_init 직후 전체 집합을 보내고 결과로 상태가 갈린다', async () => {
    const { st, sent } = setup([{ name: 'pr', content: md('pr') }, { name: 'bad', content: md('bad', 'model: x\n') },
                                { name: 'srv', content: md('srv') }]);
    st.onSessionInit(INIT_ON);
    await tick();
    assert.deepStrictEqual(sent.map((s) => [s.seq, s.skills.map((x) => x.name)]), [[1, ['pr', 'srv']]]);
    assert.ok(st.view().syncing);
    assert.strictEqual(st.onSyncResult({ seq: 1, ok: true, skills: [{ id: 'mine:pr' }],
                                        errors: [{ name: 'srv', reason: '서버가 거부' }] }), true);
    const v = st.view();
    assert.deepStrictEqual(v.items.map((i) => [i.name, i.status, i.reason]),
        [['pr', 'synced', undefined], ['bad', 'invalid', '허용되지 않는 frontmatter 키: model'], ['srv', 'rejected', '서버가 거부']]);
    assert.strictEqual(v.syncing, false);
});

test('개수 상한을 넘는 항목은 보내지 않고 사유를 보인다', async () => {
    const { st, sent } = setup(['a', 'b', 'c'].map((n) => ({ name: n, content: md(n) })));
    st.onSessionInit(INIT_ON);
    await tick();
    assert.deepStrictEqual(sent[0].skills.map((x) => x.name), ['a', 'b']);
    assert.strictEqual(st.view().items[2].reason, '내 스킬은 2개까지입니다.');
});

test('오래된 결과는 버린다 · 광고가 없으면 결과도 받지 않는다', async () => {
    const { st } = setup();
    assert.strictEqual(st.onSyncResult({ seq: 1, skills: [] }), false);
    st.onSessionInit(INIT_ON);
    await tick();
    st.scheduleSync();
    await tick();                                             // seq 2까지 보냈다
    assert.strictEqual(st.onSyncResult({ seq: 1, skills: [] }), false);
    assert.strictEqual(st.onSyncResult({ seq: 2, skills: [] }), true);
});

test('끊기면 광고를 내린다 — 끊긴 동안의 변경은 보내지 않고, 다음 session_init이 다시 보낸다', async () => {
    const { st, sent, sender } = setup();
    st.onSessionInit(INIT_ON);
    await tick();
    st.onConnection(false);
    sender.connected = false;
    st.scheduleSync();
    await tick();
    st.onConnection(true);                                    // 소켓은 열렸지만 아직 session_init 전
    sender.connected = true;
    st.scheduleSync();
    await tick();
    assert.strictEqual(sent.length, 1);
    assert.strictEqual(st.view().accepted, false);
    st.onSessionInit(INIT_ON);
    await tick();
    assert.strictEqual(sent.length, 2);
});

test('겹친 읽기 — 먼저 시작해 늦게 끝난 읽기(옛 내용)는 보내지 않는다', async () => {
    const gates = [];
    const reader = (content) => async () => { await new Promise((r) => gates.push(r)); return [{ name: 'pr', file: 'x', content }]; };
    let n = 0;
    const { st, sent } = setup([], { reader: async (...a) => (n++ === 0 ? reader(md('pr', 'description: 옛\n')) : reader(md('pr')))(...a) });
    st.onSessionInit(INIT_ON);                                // 읽기 1(옛 내용) 시작
    await tick();
    st.scheduleSync();                                        // 파일이 바뀌어 읽기 2(새 내용) 시작
    await tick();
    gates[1]();                                               // 새 읽기가 먼저 끝난다
    await tick();
    gates[0]();                                               // 옛 읽기가 나중에 끝난다
    await tick();
    assert.strictEqual(sent.length, 1);
    assert.ok(!sent[0].skills[0].content.includes('옛'));
});

test('이전 연결에서 시작한 읽기는 새 연결로 보내지 않는다', async () => {
    let release;
    const gate = new Promise((r) => { release = r; });
    let n = 0;
    const { st, sent } = setup([], { reader: async () => {
        if (n++ === 0) await gate;
        return [{ name: 'pr', file: 'x', content: md('pr') }];
    } });
    st.onSessionInit(INIT_ON);                                // 연결 A — 읽기가 매달린다
    st.onConnection(false);
    st.onConnection(true);
    st.onSessionInit(INIT_ON);                                // 연결 B — 새 읽기가 곧바로 보낸다
    await tick();
    release();                                                // A의 읽기가 이제 끝난다
    await tick();
    assert.strictEqual(sent.length, 1);
});
