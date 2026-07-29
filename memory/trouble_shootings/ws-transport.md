# 트러블슈팅 — ws-transport

> 도메인: `deepassist/ws/` — 연결 수명주기·메시지 라우팅·위임 왕복 브리지(`AsyncBridge`).
> 작성법·양식은 [README](README.md). 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-07-29 | [중지·재연결 시 터미널에 오류 트레이스백](#중지재연결-시-터미널에-오류-트레이스백) | 해결 |
| 2026-07-29 | 위임 왕복 강제 취소 → 주인 없는 `tool_result` (본문: [orchestration.md](orchestration.md#백그라운드-서브에이전트-오인--위임-왕복-강제-취소cancellederror)) | 해결 (P0~P3) |
| 2026-07-26 | [WS 위임 브리지 관측성 강화](#ws-위임-브리지-관측성-강화) | 반영·커밋 `300184c` |

---

> **2026-07-29 교차 메모** — `bridge`가 이 이슈로 얻은 것: `last_activity`(무활동 판정),
> `wait_settled()`(aclose 전 정산), `_send_soon()`(취소 컨텍스트에서도 `tool_cancel` 통지),
> 취소 id 기억으로 **"취소된 요청의 지각 결과" vs "id 불일치"를 구분**하는 로그, 그리고
> `Session.absorb_late_result()`로의 지각 결과 부수효과 흡수(`handler.py`가 `resolve()` 실패 시 호출).
> 이전 문구 *"타임아웃 후 지각 결과 또는 id 불일치"* 는 **취소를 타임아웃으로 오도**했다 —
> 관측 문구도 원인 분류의 일부다.

---

## 중지·재연결 시 터미널에 오류 트레이스백
- **날짜** 2026-07-29 · **기준 커밋** `4ab565f`

### 증상
에이전트 동작 중 사용자가 **중지** 또는 **재연결**을 누르면 서버 터미널에 오류가 찍혔다.
기능은 대체로 동작했지만 정상 종료인데도 트레이스백이 남아 **진짜 버그와 구분되지 않았다.**

### 원인 (두 개, 독립)
1. **`Future exception was never retrieved: ConnectionError: connection_closed`** — 위임 도구가
   in-flight인 채 연결이 끊기면 `handler`의 `finally`가 `run_task.cancel()` → `bridge.close()`를
   차례로 한다. cancel이 먼저 전달되면 `request()`의 `finally`가 pending을 pop하지만,
   **`asyncio.shield(fut)`는 바깥 대기만 취소하고 `fut` 자체는 살려둔다.** 뒤이어 `close()`가
   그 `fut`에 `ConnectionError`를 심는데 아무도 회수하지 않아, GC 시점에 asyncio가 트레이스백을
   뱉었다. 위임 도구가 도는 중의 **모든** 끊김에서 재현.
2. **`logger.exception("WS 핸들러 오류")`** — 재연결/창닫기가 항상 `WebSocketDisconnect`로 오지
   않는다. 백엔드·타이밍에 따라 `ConnectionResetError`나 starlette의 상태 `RuntimeError`
   (`Cannot call "receive" once a disconnect message has been received.`)로 올라오는데, 이들은
   `except Exception` 갈래로 빠져 **정상 종료가 서버 오류 트레이스백으로** 기록됐다.

### 해결
- `bridge.request()` `finally`: 대기를 그만두면 **내부 `fut`도 `cancel()`** — 이후
  `_set_result/exc_if_pending`이 `fut.done()`으로 건너뛴다(미회수 예외 소멸).
- `bridge.is_disconnect(exc)` 신설(타입 + 클래스명 + RuntimeError 메시지 힌트) →
  `handler`가 절단성 예외를 `info` 한 줄로 처리. **진짜 예외는 그대로 `logger.exception`.**
- `bridge._send_on_owner`: 이미 끊긴 연결로의 전송 실패를 흡수하고 `_closed`로 표시(정리 중
  연쇄 예외 차단). fire-and-forget 통지는 `_send_quiet`로 감싸 태스크 예외를 남기지 않음.
- `handler` `finally`: `bridge.close()` 후 `asyncio.wait({run_task}, timeout=10)`으로 **취소한
  태스크의 결과를 의도적으로 회수** — 방치 시의 "Task exception was never retrieved" 방지.
  (`asyncio.wait`는 타임아웃에도 태스크를 취소하지 않아 정리를 방해하지 않는다.)
- `handler`에 `except asyncio.CancelledError` 명시(서버 종료 시 정리 후 전파).

### 검증
실제 `WSHandler.handle()`을 가짜 WebSocket으로 구동하는 하니스 6케이스: 중지 · 정상 close ·
급작 `ConnectionResetError` · 급작 `RuntimeError` · `session_reset` 모두 **오류 0건**이며
handler가 정상 종료하고 중지·리셋은 클라에 `status_update("중지됨")` + `tool_cancel`을 보낸다.
**음성 대조**로 넣은 `ValueError`는 여전히 트레이스백을 남긴다(과잉 억제 아님).

### 교훈 (재발 방지)
- **`asyncio.shield`로 감싼 Future는 대기를 그만둘 때 직접 정리하라.** shield는 바깥 대기만
  취소한다 — 남은 Future에 나중에 예외가 실리면 조용히 터미널 트레이스백이 된다.
- **취소한 태스크의 결과는 의도적으로 회수하라.** 방치하면 asyncio가 GC 시점에 대신 보고한다.
- **"연결 끊김"은 서버 오류가 아니다.** 절단 예외를 분류(`is_disconnect`)해 `info`로 낮추되,
  **미분류 예외는 반드시 트레이스백을 유지**한다 — 과잉 억제는 진짜 버그를 가린다.
- 끊김 예외 형태는 백엔드·타이밍에 따라 다르다. `WebSocketDisconnect` 하나만 처리하면 부족하다.

## WS 위임 브리지 관측성 강화
- **날짜** 2026-07-26 · **기준 커밋** `a10ba9a` + 후속 · **상세 보고서** `docs/rev_history/2026-07-26_ws-bridge-observability.html`

### 증상
직전 커밋 `a10ba9a`가 "폴더 리뷰 중 턴 미종료 freeze + heartbeat 무한 대기"를 코드상 고쳤으나,
그 수정이 실제로 유효한지, 그리고 위임 왕복(`request/resolve/heartbeat`)이 비정상 종료될 때
**어느 경로에서 무슨 이유로** 벌어지는지를 로그만으로 판별할 수 없었다(정상 완료 / 지각 결과 /
id 불일치 / 타임아웃 / 취소를 구분 불가).

### 원인
관측점 부재. 특히 종료 경로에서 예외 타입을 남기지 않아 취소·타임아웃·id 불일치가 뭉뚱그려졌다.

### 해결
`deepassist/ws/bridge.py` 로그 6곳 + `handler.py` 수신 단 교차 로그 2줄로 **관측성만** 강화(로직 무변경):

1. `request()` 진입 debug→info + `pending` 키 노출
2. 대기 중 pending 소실 경로 WARNING
3. **종료 원인 구분 로깅** — `except BaseException`으로 타입 로깅 후 **반드시 `raise` 재전파**
   (삼키면 취소·타임아웃 시 위임 왕복이 깨짐 — 핵심 안전 관문)
4. `finally` pop 결과(True/False) 로깅
5. `resolve()` "대기 없음" info→WARNING + pending 키 노출 (지각 vs id 불일치 구분)
6. `heartbeat()` "대기 없음" debug 로깅(지각 progress는 정상이라 스팸 방지) + `pending_ids` 접근자
7. handler에서 `tool_result`(info)/`tool_progress`(debug) 수신 시 id + `pending_ids` 교차 로깅

`request()` 진입·`tool_result` 수신 로그는 `DEEPASSIST_BRIDGE_DIAG` 플래그로 게이팅(기본 off=debug,
on=info 왕복 추적). 부수: `package.json`/`package-lock.json` 버전 정합(→ `0.1.1`).

### 교훈 (재발 방지)
- **브리지 종료 경로에서 예외를 삼키지 마라** — 타입을 로깅한 뒤 **반드시 재전파**한다. 삼키면
  취소(`CancelledError`)·타임아웃(`TimeoutError`) semantics가 깨져 위임 왕복이 조용히 무너진다.
- 정적 검사(py_compile)만으로는 부족 — 실제 `AsyncBridge` 구동 런타임 테스트(17/17 PASS)로
  타임아웃/취소 재전파를 직접 확인했다.
- 관측 로그는 **볼륨 게이팅**(플래그/레벨)과 짝지어라 — 폴더 리뷰처럼 위임 호출이 폭증하는
  경로에서 info 스팸이 되지 않도록.
- 재현 미발생 ≠ 완전 검증. SDK/CLI + 외부 LiteLLM 조합 스트레스 검증은 별도로 남았다.
- 별도 현상(모델 GLM-5.2 조기 `success` 종료 = **서버 버그 아님**)은 orchestration 도메인 이슈로
  분리 → [orchestration.md](orchestration.md) 참조.
