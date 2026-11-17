/**
 * 도구 결과의 바이트 상한 — `tool_result` 프레임 하나가 서버의 WS 수신 상한을 넘지 않게 한다.
 *
 * 왜 필요한가
 *   도구 출력의 상한은 전부 줄·건수 기준이다(`read` 500줄 · `grep` 매치 수 · `glob` 경로 수). 한 줄이 몇 MB인 파일
 *   (minified · lock · 한 줄짜리 JSON · 긴 줄의 로그)에는 무력해서, 5MB를 넘는 파일의 `read`가 수십 MB를 돌려줄 수 있다.
 *   서버(uvicorn)는 16MiB(`DEEPASSIST_WS_MAX_SIZE`)를 넘는 프레임을 받으면 **연결을 1009로 닫는다.** 서버는 연결이
 *   끊기면 그 턴을 취소하므로, 사용자에게는 "작업 도중 서버가 끊기고 복구(재접속 · 기록 복원 · 자동 이어가기)가 도는 것"으로
 *   보인다. 이어 받은 턴이 같은 파일을 다시 읽으면 같은 자리에서 또 끊긴다(2026-11-17 실서버 재현 —
 *   `memory/trouble_shootings/ws-transport.md`).
 *
 * 무엇을 하나
 *   출력이 상한을 넘으면 앞부분만 남기고, **잘렸다는 사실과 다음 수를 본문에 적는다** — 모델이 못 본 것을 모른 채
 *   답하면 더 나쁘다. 상한 안의 결과는 객체를 그대로 돌려준다(같은 참조).
 *
 * ⚠ 한 세트: 이 상한(4MiB) ↔ 서버 `config.WS_MAX_SIZE`(기본 16MiB). JSON 이스케이프로 최대 2배가 되고 프레임에는
 *   다른 필드도 실리므로 서버 상한의 1/4로 둔다. 서버 상한을 8MiB 아래로 내리면 이 값도 함께 내린다.
 * ⚠ `image` 필드(이미지 Read의 base64)는 이 함수가 건드리지 않는다. 그 크기는 서버가 광고한 이미지 상한(`image_limits.max_bytes`,
 *   서버 `config._fit_image_bytes`가 WS 상한 − 이 상한 − 여유에서 맞춘다)이 막는다 — 두 상한의 합이 WS 상한 안에 든다.
 * ⚠ 전송 보호일 뿐이다. 모델이 한 번에 읽을 수 있는 양은 훨씬 작다(CLI가 MCP 결과를 약 25,000토큰에서 막는다) —
 *   컨텍스트를 아끼는 것은 범위 인자(`start_line` · `end_line` · `max_matches` · `limit`)의 몫이다.
 */
export const TOOL_RESULT_MAX_BYTES = 4 * 1024 * 1024;

export function capToolResult<T>(result: T, maxBytes: number = TOOL_RESULT_MAX_BYTES): T {
    const output = (result as { output?: unknown } | null | undefined)?.output;
    if (typeof output !== 'string') return result;
    const bytes = Buffer.byteLength(output, 'utf-8');
    if (bytes <= maxBytes) return result;
    const head = Buffer.from(output, 'utf-8').subarray(0, maxBytes).toString('utf-8').replace(/�+$/, '');
    const mb = (n: number) => (n / (1024 * 1024)).toFixed(1);
    const note = `\n\n… (도구 결과가 ${mb(bytes)}MB라 앞 ${mb(maxBytes)}MB만 전달했습니다. 나머지는 전달되지 않았습니다 — `
        + `start_line/end_line · max_matches · limit으로 범위를 좁혀 다시 요청하세요.)`;
    return { ...(result as object), output: head + note } as T;
}
