/*
 * 채팅 렌더 계약 — 진행 표시 개편(v0.1.36~38)이 고정해야 할 것들.
 * 설계: docs/design/progress-streaming.html
 *
 * 이 파일이 생기기 전까지 클라 렌더는 **문법·타입 검사까지만** 확인됐고, 실제 배치는
 * VSCode에서 눈으로 보는 수밖에 없었다. 그래서 아래 회귀들은 전부 "배포하고 나서" 발견됐다:
 *   · 서버는 블록 단위로 보내는데 클라가 덮어써서 **앞 서술이 사라짐**
 *   · agent_complete가 버블 전체를 다시 덮어써 **중간 기록이 최종 화면에 없음**
 *   · 본문이 타임라인으로 옮겨가며 **복사 버튼이 빈 클립보드**가 될 뻔함
 *
 * 실행: npm test  (node --test · jsdom)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadChat } = require('./helpers/chat-dom');

const text = (el) => (el ? el.textContent.replace(/\s+/g, ' ').trim() : '');

test('텍스트 → 도구 → 텍스트: 앞 서술이 살아남고 순서가 보존된다', () => {
    const h = loadChat();
    h.send('agent_text', { text: '먼저 파일을 봅니다', block_id: 1, delta: false, channel: 'answer' });
    h.send('tool_call_start', { call_id: 'tc1', tool_name: 'Read', arguments: { file_path: '/a.txt' } });
    h.send('tool_call_update', { call_id: 'tc1', tool_name: 'Read', arguments: {}, ok: true, result_preview: '본문', duration: 1.2 });
    h.send('agent_text', { text: '확인했습니다', block_id: 2, delta: false, channel: 'answer' });

    const kinds = h.$$('.agent-timeline > *').map((el) => el.className.split(' ')[0]);
    assert.deepStrictEqual(kinds, ['agent-seg', 'tool-card', 'agent-seg'],
        '도착 순서대로 쌓여야 한다(덮어쓰기 회귀 방어)');
    const body = text(h.$('.agent-timeline'));
    assert.ok(body.includes('먼저 파일을 봅니다'), '앞 서술이 사라졌다');
    assert.ok(body.includes('확인했습니다'));
});

test('델타는 같은 block_id에 이어붙이고, 완결본은 그 자리를 교체한다', () => {
    const h = loadChat();
    h.send('agent_text', { text: '안', block_id: 1, delta: true, channel: 'answer' });
    h.send('agent_text', { text: '녕하', block_id: 1, delta: true, channel: 'answer' });
    h.send('agent_text', { text: '세요', block_id: 1, delta: true, channel: 'answer' });
    assert.strictEqual(h.$$('.agent-seg').length, 1, '같은 블록은 한 세그먼트다');
    assert.strictEqual(text(h.$('.agent-seg')), '안녕하세요');

    // 완결본(delta=false)이 같은 id로 오면 누적본을 대체한다(중복 표시 방지).
    h.send('agent_text', { text: '안녕하세요', block_id: 1, delta: false, channel: 'answer' });
    assert.strictEqual(text(h.$('.agent-seg')), '안녕하세요');
});

test('도구 카드: 시작은 실행 중, 완료/실패가 제자리에서 갱신된다', () => {
    const h = loadChat();
    h.send('tool_call_start', { call_id: 'tc1', tool_name: 'Bash', arguments: { command: 'npm test' } });
    let card = h.$('.tool-card');
    assert.ok(card.classList.contains('running'), '시작 카드는 실행 중이어야 한다');
    assert.ok(text(card).includes('npm test'), '인자를 시작 시점에 보여준다');

    h.send('tool_call_update', { call_id: 'tc1', tool_name: 'Bash', arguments: {}, ok: false, result_preview: '❌ 타임아웃', duration: 300 });
    assert.strictEqual(h.$$('.tool-card').length, 1, '카드가 늘어나면 안 된다(제자리 갱신)');
    card = h.$('.tool-card');
    assert.ok(!card.classList.contains('running'));
    assert.ok(card.classList.contains('failed'), '실패가 시각적으로 드러나야 한다');
    assert.ok(text(card).includes('타임아웃'));
});

test('추론은 흐르는 동안 펼쳐지고 답변이 시작되면 접힌다', () => {
    const h = loadChat();
    h.send('agent_text', { text: '어디를 볼지 정한다', block_id: 1, delta: true, channel: 'reasoning' });
    const seg = h.$('.reasoning-seg');
    assert.ok(seg, '추론 세그먼트가 만들어져야 한다');
    assert.strictEqual(seg.open, true, '흐르는 동안 펼쳐야 무음 구간이 사라진다');
    assert.ok(text(seg).includes('어디를 볼지'), '추론은 삭제가 아니라 분류다');

    h.send('agent_text', { text: '답변입니다', block_id: 2, delta: false, channel: 'answer' });
    assert.strictEqual(seg.open, false, '답변이 시작되면 접혀야 한다');
    assert.ok(text(seg).includes('어디를 볼지'), '접혀도 내용은 남는다');
});

test('도구 호출도 추론 국면을 끝낸다', () => {
    const h = loadChat();
    h.send('agent_text', { text: '생각 중', block_id: 1, delta: true, channel: 'reasoning' });
    assert.strictEqual(h.$('.reasoning-seg').open, true);
    h.send('tool_call_start', { call_id: 'tc1', tool_name: 'Grep', arguments: { pattern: 'x' } });
    assert.strictEqual(h.$('.reasoning-seg').open, false);
});

test('agent_complete는 덮어쓰지 않는다 — 같으면 무시, 다르면 append', () => {
    const h = loadChat();
    h.send('agent_text', { text: '중간 서술', block_id: 1, delta: false, channel: 'answer' });
    h.send('agent_text', { text: '최종 답변', block_id: 2, delta: false, channel: 'answer' });

    // ① 마지막 세그먼트와 같은 response → 무시(중복 표시 방지)
    h.send('agent_complete', { response: '최종 답변', modified_files: [], diffs: {} });
    let segs = h.$$('.agent-seg');
    assert.strictEqual(segs.length, 2, '같은 내용이면 세그먼트가 늘지 않는다');
    assert.ok(text(h.$('.agent-timeline')).includes('중간 서술'), '중간 서술이 사라졌다');

    // ② 다른 response(서버 종합 답변) → append. 불확실하면 누락보다 중복이 낫다.
    const h2 = loadChat();
    h2.send('agent_text', { text: '중간 서술', block_id: 1, delta: false, channel: 'answer' });
    h2.send('agent_complete', { response: '수집 결과를 종합하면…', modified_files: [], diffs: {} });
    segs = h2.$$('.agent-seg');
    assert.strictEqual(segs.length, 2);
    assert.ok(text(segs[1]).includes('종합'));
});

test('복사 범위: 답변만 담고 도구 카드·추론은 제외한다', () => {
    const h = loadChat();
    h.send('agent_text', { text: '추론 내용', block_id: 1, delta: false, channel: 'reasoning' });
    h.send('agent_text', { text: '답변 본문', block_id: 2, delta: false, channel: 'answer' });
    h.send('tool_call_start', { call_id: 'tc1', tool_name: 'Read', arguments: { file_path: '/a' } });

    const bubble = h.$('.message.agent');
    const md = bubble.dataset.mdSource || '';
    assert.ok(md.includes('답변 본문'), '답변이 복사에서 빠지면 클립보드가 비어 보인다');
    assert.ok(!md.includes('추론 내용'), '추론은 복사에 섞이지 않는다');
    assert.ok(!md.includes('Read'), '도구 카드는 복사에 섞이지 않는다');
});

test('서브에이전트는 종료 후에도 타임라인에 요약 한 줄을 남긴다', () => {
    const h = loadChat();
    h.send('agent_activity', { event: 'start', agent_id: 'a1', name: '탐색', status: 'running' });
    assert.strictEqual(h.$$('.subagent-summary').length, 0, '시작만으로는 기록하지 않는다');
    h.send('agent_activity', { event: 'end', agent_id: 'a1', name: '탐색', status: 'done', duration: 12.3, tool_count: 4 });
    const row = h.$('.subagent-summary');
    assert.ok(row, '라이브 패널에서 사라져도 대화에는 남아야 한다');
    assert.ok(text(row).includes('탐색') && text(row).includes('4'));
});

test('구버전 서버 호환: block_id/call_id가 없어도 깨지지 않는다', () => {
    const h = loadChat();
    // block_id 없음 → 덮어쓰지 않고 매번 새 세그먼트(누락보다 중복이 낫다)
    h.send('agent_text', { text: '첫째', is_final: false });
    h.send('agent_text', { text: '둘째', is_final: false });
    assert.strictEqual(h.$$('.agent-seg').length, 2);

    // call_id 없는 완료 → 인라인 카드가 아니라 종전 expander 경로로 강등
    h.send('tool_call_update', { tool_name: 'Read', arguments: {}, result_preview: 'x', duration: 0.1 });
    assert.strictEqual(h.$$('.tool-card').length, 0, 'call_id 없이 카드를 만들면 짝을 못 찾는다');
    h.send('agent_complete', { response: '끝', modified_files: [], diffs: {} });
    assert.ok(h.$('.tool-calls-expander'), '구경로 폴백(expander)이 살아 있어야 한다');
});

test('회귀 방어: agent-current id는 agent_complete까지 유지된다', () => {
    // 과거에 is_final 시점에 id를 떼서 도구 expander·수정파일 카드가 통째로 사라졌다.
    const h = loadChat();
    h.send('agent_text', { text: '작업 중', block_id: 1, delta: false, channel: 'answer', is_final: true });
    assert.ok(h.$('#agent-current'), 'is_final로 id를 떼면 후속 카드가 붙을 곳을 잃는다');
    h.send('agent_complete', { response: '작업 중', modified_files: [], diffs: {} });
    assert.strictEqual(h.$('#agent-current'), null, '턴이 끝나면 id를 떼어 다음 턴과 섞이지 않게 한다');
});
