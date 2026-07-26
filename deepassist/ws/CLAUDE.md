# 모듈: ws-transport (`deepassist/ws/`)

> 세션 스코프 컨텍스트. 전체 지도는 [`docs/module-map.md`](../../docs/module-map.md), 파급 규칙은
> 루트 [`CLAUDE.md`](../../CLAUDE.md) "변경 시 확산" 표.

## 책임

WebSocket 연결 1개의 **수명주기·메시지 라우팅·위임 왕복 브리지**.

- `handler.py` — `WSHandler`. 수신 루프가 클라 메시지를 분기(`user_message`→오케스트레이터 태스크,
  `tool_result`→`bridge.resolve`, `tool_progress`→`bridge.heartbeat`, `stop`/`reset`/설정 조회 등).
- `bridge.py` — `AsyncBridge`. **루프/스레드 안전 위임 브리지**. `request()`가 `tool_request`를 보내고
  `asyncio.Future`를 대기, 수신 루프가 `resolve()`로 완료. `heartbeat()`가 deadline 연장(단 `hard_deadline`
  절대 상한으로 클램프). cross-loop 대응이 이 파일의 존재 이유 — 소유 루프 기록 + `call_soon_threadsafe`.
- `session.py` — `Session`. 연결 상태(워크스페이스·provider_config·`sdk_session_id`·`modified_files`·
  `diffs`)와 클라 OS 자동 인식(`client_os()`).

## 넘으면 안 되는 계약 (읽기만)

- `..protocol.MessageType` — 라우팅 분기의 근거. 필드/타입명 변경은 tools·orchestration·확장까지 파급.
- `..config.TOOL_TIMEOUT` / `TOOL_MAX_TIMEOUT` — `request()`의 deadline·절대 상한.
- `AsyncBridge` 공개 API(`request/resolve/heartbeat/send/pending_ids`) — tools(`_delegate`)가 의존.

## 자주 하는 작업

- 새 클라 메시지 타입 처리 → `handler.py` 분기 추가 + `protocol.MessageType` 상수(계약: 확장과 일치).
- 위임 왕복 타임아웃/heartbeat 로직 → `bridge.py`. 예외는 **반드시 재전파**(취소·타임아웃 semantics).
- 관측성/진단 → 로그는 `debug` 기본, 비정상 경로만 `warning`. 완료 후 지각 progress는 정상(스팸 금지).

## 검증

```bash
python -m py_compile deepassist/ws/*.py
```
bridge 왕복·재전파는 `AsyncBridge`를 직접 구동하는 런타임 테스트로 확인(참고:
`memory/2026-07-26_ws-bridge-observability.md`). 테스트 스위트는 아직 없음.
