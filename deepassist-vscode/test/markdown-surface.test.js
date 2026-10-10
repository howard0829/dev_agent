/*
 * 마크다운 본문 표면 계약 — v0.1.39가 고정하는 것.
 *
 * 경위: v0.1.36에서 답변 본문이 `.message-content` → `.agent-seg`로 옮겨갔는데
 * `styles.css`의 본문 타이포그래피 규칙은 `.message-content` 스코프에 남았다.
 * `theme.css`의 전역 리셋(`* { padding: 0 }`)이 지운 `ul/ol` 들여쓰기가 되살아나지
 * 않아, `list-style-position: outside` 마커가 콘텐츠 박스 **왼쪽 바깥**에 그려졌다
 * (실측 340px 사이드바: 말풍선 콘텐츠 좌단 x=25 / 불렛 마커 x=7, `10.`은 x=0.2로
 * 창 경계). 문법·타입 검사도, 기존 렌더 테스트도 이걸 잡지 못했다 — 렌더 **배치**만
 * 봤지 스타일이 그 배치에 **적용되는지**는 아무도 묻지 않았기 때문이다.
 *
 * 그래서 여기서 묻는 것은 두 가지다:
 *   ① 마크다운을 넣는 **모든** 지점이 본문 클래스(`md-body`)를 찍는가
 *   ② 그 클래스에 본문 규칙이 실제로 **적용되는가**(jsdom 캐스케이드로 실측)
 *
 * ⚠ jsdom에는 레이아웃이 없다. 마커의 픽셀 좌표는 여기서 잴 수 없고, 대신
 *   오버플로의 **원인 조건**(padding-left=0 + list-style-position:outside)을 고정한다.
 *   좌표 실측은 실제 Chromium 하네스 몫이다(개념 문서 참조).
 *
 * ⚠ **하네스를 테스트마다 새로 만들지 말 것.** jsdom은 인스턴스별 첫
 *   `getComputedStyle`에서 스타일시트 전체를 캐스케이드하느라 **~1.8초**를 쓴다.
 *   테스트당 하나씩 만들면 이 파일 혼자 15초가 된다(측정값). 대신 **한 턴을 한 번
 *   재현해 두고** 그 화면을 여러 각도에서 검사한다 — 표면들은 서로 다른 DOM 노드라
 *   단언이 섞이지 않는다.
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadChat } = require('./helpers/chat-dom');

/** 마크다운 스텁은 입력을 그대로 통과시킨다 — HTML을 넣으면 진짜 목록이 만들어진다. */
const LIST_MD = '<ul><li>항목</li></ul><ol><li>항목</li></ol>';

/** 마크다운이 흐르는 표면이 **모두** 한 화면에 있도록 한 턴을 재현한다. */
const h = loadChat();
h.send('connection_state', { connected: true });     // 실제 확장은 준비 직후 연결 상태를 먼저 보낸다
h.window.document.getElementById('prompt-input').value = LIST_MD;
h.window.document.getElementById('send-btn').click();                       // 사용자 메시지
h.send('agent_text', { text: LIST_MD, block_id: 0, delta: false, channel: 'reasoning' });
h.send('agent_text', { text: LIST_MD, block_id: 1, delta: false, channel: 'answer' });
h.send('agent_text', { text: '<table><tr><td>x</td></tr></table>', block_id: 2, delta: false, channel: 'answer' });
h.send('agent_activity', { event: 'end', name: 'x'.repeat(200), agent_id: 'a1', status: 'done', tool_count: 1, duration: 1 });
h.send('approval_request', { request_id: 'r1', title: 't', summary: LIST_MD, plan: [], timeout_seconds: 1 });
h.send('clarification_request', { request_id: 'q1', question: LIST_MD, timeout_seconds: 1 });
h.send('agent_complete', { response: LIST_MD });                            // 완결본 = 새 세그먼트
// ⚠ 승인·질문 카드의 카운트다운은 `setInterval`이라 마감까지 프로세스를 붙잡는다.
//   `timeout_seconds`를 크게 주면 그 초만큼 `npm test`가 통째로 늦어진다(10 → 10초).

test('턴을 재현하는 동안 핸들러에서 예외가 나지 않는다', () => {
    // jsdom은 핸들러 예외를 삼킨다 — 명시적으로 묻지 않으면 "통과"로 보인다.
    assert.deepStrictEqual(h.errors, [], `webview 핸들러에서 예외가 났다: ${h.errors[0]}`);
});

/** 본문 규칙이 살아있는가 — 목록 들여쓰기가 0이면 마커가 박스 밖으로 나간다. */
function assertBodyStyled(container, label) {
    const el = typeof container === 'string' ? h.$(container) : container;
    assert.ok(el, `${label}: 컨테이너를 찾지 못했다`);
    assert.ok(el.classList.contains('md-body'),
        `${label}: 마크다운 본문인데 md-body가 없다 — 본문 스타일이 통째로 적용되지 않는다`);

    // `overflow-wrap`은 **상속 속성**이라 목록에서 함께 읽는다 — 호출을 늘리지 말 것.
    const s = h.window.getComputedStyle(el.querySelector('ul'));
    const pad = parseFloat(s.paddingLeft) || 0;
    assert.ok(pad > 0,
        `${label}: ul padding-left=${s.paddingLeft} — list-style-position:`
        + ` ${s.listStylePosition}에서 마커가 콘텐츠 박스 왼쪽 바깥에 그려진다`);
    // 공백 없는 긴 토큰(URL·Windows 경로)이 창 밖으로 나가지 않게 하는 규칙(상속값).
    assert.notStrictEqual(s.overflowWrap, 'normal',
        `${label}: overflow-wrap이 없다 — 긴 URL·경로가 창 밖으로 나간다`);
}

test('에이전트 답변 본문(.agent-seg)에 마크다운 본문 규칙이 적용된다', () => {
    assertBodyStyled('.agent-seg', '답변 세그먼트');
});

test('번호 목록(ol)도 같은 들여쓰기를 받는다', () => {
    // 신고 증상이 "불렛**이나 숫자**"였다 — ul/ol은 같은 선언 블록이지만 한 번은 확인한다.
    const s = h.window.getComputedStyle(h.$('.agent-seg ol'));
    assert.ok((parseFloat(s.paddingLeft) || 0) > 0,
        `ol padding-left=${s.paddingLeft} — 번호가 콘텐츠 박스 왼쪽 바깥에 그려진다`);
});

test('추론 본문(.reasoning-body)에도 같은 규칙이 적용된다', () => {
    assertBodyStyled('.reasoning-body', '추론 본문');
});

test('agent_complete가 덧붙이는 최종 세그먼트에도 적용된다', () => {
    // 스트리밍이 만든 버블에 완결본이 **새 세그먼트로** 붙는다(마지막 것이 그것이다).
    const segs = h.$$('.agent-seg');
    assert.ok(segs.length >= 2, '완결 응답이 새 세그먼트로 붙어야 한다');
    assertBodyStyled(segs[segs.length - 1], 'agent_complete 세그먼트');
});

test('사용자 메시지(.message-content)에도 적용된다', () => {
    assertBodyStyled('.message.user .message-content', '사용자 메시지');
});

test('승인 카드·질문 카드의 마크다운 본문에도 적용된다', () => {
    assertBodyStyled('.approval-summary', '승인 카드 요약');
    assertBodyStyled('.clarification-question', '질문 카드');
});

test('넓은 표는 대화 전체가 아니라 표만 가로 스크롤한다', () => {
    const s = h.window.getComputedStyle(h.$('.agent-seg table'));
    assert.strictEqual(s.overflowX, 'auto', '표가 자체 스크롤 컨테이너가 아니다');
    assert.strictEqual(s.display, 'block', 'display:block이 아니면 overflow가 먹지 않는다');
    assert.strictEqual(s.maxWidth, '100%', '표가 컨테이너보다 넓어지면 대화 전체가 밀린다');
});

test('서브에이전트 요약의 긴 이름은 말줄임된다(창 밖으로 나가지 않는다)', () => {
    const s = h.window.getComputedStyle(h.$('.subagent-summary .sa-name'));
    assert.strictEqual(s.whiteSpace, 'nowrap');
    assert.strictEqual(s.textOverflow, 'ellipsis');
    assert.strictEqual(s.overflow, 'hidden');
    assert.strictEqual(parseFloat(s.minWidth) || 0, 0, 'flex 항목은 min-width:0이라야 줄어든다');
    // ⚠ 늘어나면 안 된다 — 짧은 이름에서 메타가 오른쪽 끝으로 밀려 종전 배치가 바뀐다.
    assert.strictEqual(s.flexGrow, '0', 'sa-name이 늘어나면 메타 위치가 바뀐다');
});
