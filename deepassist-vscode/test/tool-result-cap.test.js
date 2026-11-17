/*
 * 도구 결과의 바이트 상한 — `tool_result` 프레임이 서버 WS 수신 상한(16MiB)을 넘지 않게 한다.
 *
 * 한 줄이 몇 MB인 파일을 `read`하면 줄 수 상한(500줄)으로는 크기가 막히지 않는다. 16MiB를 넘는 프레임을 받은 서버
 * (uvicorn)는 연결을 1009로 닫고, 서버는 그 턴을 취소한다 — 사용자에게는 작업 도중 서버가 끊기고 복구가 도는 것으로
 * 보인다(2026-11-17 실서버 재현: 21MB 프레임 → close 1009 · 턴 미완료, 16.4MB → 정상).
 *
 * 고정하는 계약
 *   · 상한 안의 결과는 **같은 객체**를 돌려준다(아무것도 바꾸지 않는다).
 *   · 넘으면 앞부분만 남기고, 잘렸다는 사실과 다음 수를 본문에 적는다. 다른 필드는 그대로 둔다.
 *   · 잘린 결과를 실은 프레임은 JSON 이스케이프가 최악(전부 따옴표)이어도 16MiB 안이다.
 *   · 멀티바이트 문자가 경계에서 잘려도 깨진 문자를 남기지 않는다.
 *
 * 음성 대조: 호출을 빼면(`extension.ts`가 `result`를 그대로 보내면) 마지막 테스트의 프레임이 16MiB를 넘는다.
 *
 * 실행: npm test  (node --test)
 */
const test = require('node:test');
const assert = require('node:assert');
const { loadTs } = require('./helpers/load-ts');

const { mod } = loadTs('util/tool-result-cap.ts');
const { capToolResult, TOOL_RESULT_MAX_BYTES } = mod;

const WS_MAX_SIZE = 16 * 1024 * 1024;   // 서버 config.WS_MAX_SIZE 기본값
const frame = (result) => Buffer.byteLength(JSON.stringify({ type: 'tool_result', id: 'x'.repeat(32), payload: result }));

test('상한 안의 결과는 같은 객체를 그대로 돌려준다', () => {
    const r = { output: 'a'.repeat(1000), success: true, side_effects: { modified_files: ['a.py'] } };
    assert.strictEqual(capToolResult(r), r);
    const exact = { output: 'a'.repeat(TOOL_RESULT_MAX_BYTES), success: true };
    assert.strictEqual(capToolResult(exact), exact);
});

test('output이 문자열이 아니면 건드리지 않는다', () => {
    for (const r of [null, undefined, {}, { output: 42 }, { output: null }, 'text']) {
        assert.strictEqual(capToolResult(r), r);
    }
});

test('상한을 넘으면 앞부분만 남기고 잘렸다는 사실과 다음 수를 적는다', () => {
    const big = { output: 'HEAD' + 'a'.repeat(TOOL_RESULT_MAX_BYTES + 5000), success: true, duration: 1.5 };
    const out = capToolResult(big);
    assert.notStrictEqual(out, big);
    assert.ok(out.output.startsWith('HEAD'));
    assert.match(out.output, /앞 4\.0MB만 전달했습니다/);
    assert.match(out.output, /start_line\/end_line/);
    assert.strictEqual(out.success, true);
    assert.strictEqual(out.duration, 1.5);
    assert.strictEqual(big.output.length, 4 + TOOL_RESULT_MAX_BYTES + 5000, '원본은 바꾸지 않는다');
});

test('멀티바이트 문자가 경계에서 잘려도 깨진 문자를 남기지 않는다', () => {
    const out = capToolResult({ output: '가'.repeat(100) }, 100);   // '가' = 3바이트 → 100바이트는 문자 중간
    const body = out.output.split('\n\n… (')[0];
    assert.strictEqual(body, '가'.repeat(33));
    assert.ok(!out.output.includes('�'));
});

test('잘린 결과의 프레임은 이스케이프가 최악이어도 서버 수신 상한 안이다', () => {
    const worst = { output: '"'.repeat(30 * 1024 * 1024), success: true };   // 따옴표는 JSON에서 2바이트가 된다
    assert.ok(frame(worst) > WS_MAX_SIZE, '자르지 않으면 서버가 1009로 닫는 크기다');
    assert.ok(frame(capToolResult(worst)) < WS_MAX_SIZE);
    const korean = { output: '가나다라마바사 line\n'.repeat(1_500_000), success: true };   // 약 40MB
    assert.ok(frame(korean) > WS_MAX_SIZE);
    assert.ok(frame(capToolResult(korean)) < WS_MAX_SIZE);
});
