# 연결 (`deepassist-vscode/src/connection/`) — `ws-client.ts` · `auth.ts`

> 이 디렉토리의 파일에 걸리는 규칙만 둔다. 클라 공통 · 교차 기능 규칙은 부모 [`CLAUDE.md`](../../CLAUDE.md)(끊긴 턴의 마감 · 신원 · LLM 설정)에 있다.
> 서버 쪽 짝: [`deepassist/ws/CLAUDE.md`](../../../deepassist/ws/CLAUDE.md) "keepalive는 3계층" · 전체 그림 [`docs/concepts/websocket-keepalive-layers.html`](../../../docs/concepts/websocket-keepalive-layers.html) ·
> 경위 [`memory/trouble_shootings/vscode-client.md`](../../../memory/trouble_shootings/vscode-client.md) · [`docs/rev_history/2026-07-30_reconnect-state-machine.html`](../../../docs/rev_history/2026-07-30_reconnect-state-machine.html).

## ⚠ 재연결 상태머신

서버 재시작 · 네트워크 절단은 **정상 시나리오**다. 하나라도 깨지면 "연결됨인데 쿼리가 안 나가는" 유령 상태가 된다([R1]~[R4]).

1. **소켓 콜백은 정체성부터 확인한다.** `onopen/onmessage/onclose/onerror`의 첫 줄은 `isCurrent()`(`this.ws === sock`) 확인이다(버려진 소켓이 살아 있는 연결을 죽인다).
   버려진 소켓의 `onopen`은 그 소켓을 닫고, `onopen` · `onclose`는 그 시도를 `reject`한다 — 단순 `return`으로 바꾸면 대체된 `connect()`가 settle되지 않아 `connectPromise`가 풀리지 않는다.
2. **소켓은 `closeSocket()`으로만 버린다**(방치하면 서버에 `Session`이 남는다).
3. **동시 `connect()`를 만들지 않는다** — `connectPromise`로 단일화. 대체된 시도는 `connectPromise`를 반드시 비우고(남으면 이후 `connect()`가 모두 무응답), 해제는 자기 시도가 현역일 때만 한다.
4. **`scheduleReconnect()`는 `clearReconnectTimer()`로 시작한다**(핸들을 덮으면 재연결 체인이 병렬 증식한다).
5. **`pingIntervalMs`(15s) · `livenessTickMs`(5s) · `deadAfterMs`(45s)를 한 상수로 묶지 않는다.** 생존 판정은 응답(`lastPongAt`)까지 본다(half-open). 이 앱 ping은 keepalive 세 계층 중 하나다.
6. **소켓은 옵션 없이 열지 않는다**: `handshakeTimeout`(업그레이드를 삼키는 프록시) · `perMessageDeflate`(`gtas.ws.perMessageDeflate`, 원인 판별용).
7. **자동 재연결은 연속 3회 실패에서 멈춘다**(`maxAutoAttempts` → `autoReconnectHalted`). 다시 시작은 `manualReconnect()`뿐이고, 무한 폴링으로 되돌리지 않는다(접속 로그 도배).
   카운터는 **성공과 수동 재연결에서만** 0이 된다.
8. **close 코드는 실패가 아니라 답이다.** `IDENTITY_REQUIRED_CLOSE_CODE`=4401(서버 `ws/handler.py` 신원 게이트와 한 세트, `tests/test_identity_gate.py`)은 `rejected`만 세우고 재연결을
   예약하지 않는다. `EVICTED_CLOSE_CODE`=4409(서버 `ws/registry.EVICT_CLOSE_CODE`와 한 세트)는 퇴거 — 재연결은 하되 복원하지 않는다.

고정(7 · 8번 · `dispose`): `test/ws-reconnect.test.js`. 1~6번과 `tool_result` 보관은 고정 테스트가 없다 — 만지면 실측한다.

## ⚠ 턴 생존 조회 — 서버에게 묻는다, 시간으로 추정하지 않는다

- 앱 ping은 `seq`와 함께 **그때 열려 있던 턴**(`setTurnProbe`)을 기록하고, 짝지어진 pong(`seq` 에코 · `turn_running`)을 `onServerTurnState({turn, running})`로 올린다.
  필드는 서버 `protocol.py` · `ws/handler.py` `pong_payload`와 한 세트다(추가만).
- **`turn_running`이 없는 pong(구 서버) · 번호 없음 · 모르는 번호 · 열린 턴 없이 보낸 ping의 답은 "모름"이다** — 아무것도 올리지 않는다.
- "N초 무응답"으로 턴을 닫지 않는다(느린 LLM과 구분되지 않는다). 닫는 판정은 `ChatController` 몫이다(부모 "끊긴 턴 · 잃은 턴의 마감").

고정: `test/ws-turn-probe.test.js` · `test/lost-turn-e2e.test.js` ↔ 서버 `tests/test_steer_handler.py`. 실측: `tools/harness/lost_turn_e2e.py`.

## 그 밖의 `ws-client.ts` 계약

- **`sendPrompt`는 실제 전송 성공 여부를 돌려준다**(턴 번호 확정 · 실행 표시가 이 값에 걸린다). 동기 경로라 자격증명은 `CredentialStore` 캐시, 설정은 `EffectiveSettings`에서 읽는다.
- **`send()`가 실패한 `tool_result`는 버리지 않는다**(보관 후 재전송, 상한 20건 · TTL 120초). ⚠ 완화이지 해결이 아니다 — 서버는 새 세션이라 부수효과만 흡수한다(ADR-0007).
- `notifyState`는 콜백 반환값을 버린다 — **`onConnectionChange` 콜백을 async로 만들지 않는다**(미처리 rejection).
- 신원 헤더(`setIdentity`) · `provider_config.rag_api_key`(`ragApiKey` — `api_key`와 섞지 않는다) · `user_message.active_file`(항상 `null`)의 계약은 부모의 "신원은 클라가 만들고" ·
  "LLM 설정은 프로바이더 단위다" · "환경은 실측해서 보고한다"에 있다.
