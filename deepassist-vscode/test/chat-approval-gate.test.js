/*
 * 승인 카드 × 서버 승인 게이트(deepassist/orchestrator.approval_request_payload) — 실물 webview(jsdom).
 *
 * 고정하는 계약
 *   · 서버 모양의 요청(`id`·`request_id` 같은 값 · title · summary · timeout_seconds · on_timeout)으로 카드가 그려진다.
 *   · 예전 서버처럼 `id`만 와도 그려진다(그때는 카드가 아예 없어 서버가 대기 시간 끝까지 기다렸다 — 2026-10-11).
 *   · 무응답 처리 문구는 서버의 `on_timeout`을 따른다 — 게이트는 거부("자동 중단"). 필드가 없으면 종전대로 "자동 승인".
 *   · 응답은 그 값을 `id`로 돌려보낸다(서버 브리지가 `id`로 짝짓는다).
 *   · 서버의 `approval_resolved`(시간 초과 자동 거부)가 카드를 닫는다.
 *
 * 음성 대조(2026-10-11): `request_id`만 보던 main.js에서 `id`만 온 요청 테스트가, 고정 문구("자동 승인") main.js에서
 * 거부 문구 테스트가 실패한다.
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadChat } = require('./helpers/chat-dom');

const SERVER = {
    id: 'g1', request_id: 'g1', tool_name: 'mcp__deepassist__bash', input: { command: 'rm -rf build' },
    title: '도구 실행 승인 — bash', summary: '`mcp__deepassist__bash`\n\n```json\n{"command": "rm -rf build"}\n```',
    estimated_files: [], timeout_seconds: 600, on_timeout: 'reject',
};
const card = (h, id) => h.$(`.approval-card[data-request-id="${id}"]`);
// 카드의 카운트다운 타이머가 프로세스를 붙잡지 않게 — 테스트마다 jsdom 창을 닫는다.
const opened = [];
const chat = () => { const h = loadChat(); opened.push(h); return h; };
test.afterEach(() => { while (opened.length) opened.pop().window.close(); });

test('서버 모양의 요청으로 카드가 그려지고 무응답 문구는 "자동 중단"이다', () => {
    const h = chat();
    h.send('approval_request', SERVER);
    const c = card(h, 'g1');
    assert.ok(c, '카드 없음');
    assert.match(c.querySelector('.approval-title').textContent, /도구 실행 승인 — bash/);
    assert.match(c.querySelector('.approval-countdown').textContent, /600초 무응답 시 자동 중단/);
    c.querySelector('button[data-decision="approve"]').click();
    const sent = h.posted.filter((m) => m.type === 'approval_response');
    assert.deepStrictEqual(sent.map((m) => m.payload.id), ['g1']);
});

test('예전 서버처럼 id만 와도 카드가 그려진다', () => {
    const h = chat();
    h.send('approval_request', { id: 'old1', tool_name: 'bash', input: {} });
    assert.ok(card(h, 'old1'));
});

test('on_timeout이 없으면 종전 문구("자동 승인")', () => {
    const h = chat();
    h.send('approval_request', { request_id: 'p1', title: '구현 진입 승인', summary: '계획', timeout_seconds: 120 });
    assert.match(card(h, 'p1').querySelector('.approval-countdown').textContent, /자동 승인/);
});

test('서버의 시간 초과 통지가 카드를 닫는다', () => {
    const h = chat();
    h.send('approval_request', SERVER);
    h.send('approval_resolved', { request_id: 'g1', decision: 'reject', auto: true, reason: '응답 시간 초과' });
    const c = card(h, 'g1');
    assert.ok(c.classList.contains('resolved'));
    assert.match(c.querySelector('.approval-decision').textContent, /중단.*자동 — 응답 시간 초과/);
    assert.ok([...c.querySelectorAll('.approval-actions button')].every((b) => b.disabled));
});
