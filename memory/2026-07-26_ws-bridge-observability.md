# WS 위임 브리지 관측성 강화

- **날짜**: 2026-07-26
- **기준**: `a10ba9a` + 미커밋
- **상세 보고서**: `docs/rev_history/2026-07-26_ws-bridge-observability.html`

## 문제

직전 커밋 `a10ba9a`가 "폴더 리뷰 중 턴 미종료 freeze + heartbeat 무한 대기"를 코드상 고쳤으나,
그 수정이 실제로 유효한지, 그리고 위임 왕복(`request/resolve/heartbeat`)이 비정상 종료될 때
**어느 경로에서 무슨 이유로** 벌어지는지를 로그만으로 판별할 수 없었다.
(정상 완료 / 지각 결과 / id 불일치 / 타임아웃 / 취소를 구분 불가)

## 개선

`deepassist/ws/bridge.py` 로그 6곳 + `handler.py` 수신 단 교차 로그 2줄로 관측성만 강화(로직 무변경).

1. `request()` 진입 로그 debug→info + `pending` 키 노출
2. 대기 중 pending 소실 경로 WARNING
3. **종료 원인 구분 로깅** — `except BaseException`으로 타입 로깅 후 **반드시 `raise` 재전파**
   (삼키면 취소·타임아웃 시 위임 왕복이 깨짐 — 핵심 안전 관문)
4. `finally` pop 결과(True/False) 로깅
5. `resolve()` "대기 없음" info→WARNING + pending 키 노출 (지각 vs id 불일치 구분)
6. `heartbeat()` "대기 없음" debug 로깅(지각 progress는 정상이라 스팸 방지) + `pending_ids` 접근자
7. handler에서 `tool_result`(info)/`tool_progress`(debug) 수신 시 id + `pending_ids` 교차 로깅

부수: `package.json`/`package-lock.json` 버전 정합 (→ `0.1.1`).

## 검증

정적(py_compile·JSON·버전) + 실제 `AsyncBridge` 구동 런타임 테스트 **17/17 PASS**.
특히 타임아웃 → `TimeoutError` 재전파, 취소 → `CancelledError` 재전파(삼켜지지 않음) 확인.

## 메모

- ✅ `request()` 진입·`tool_result` 수신 로그는 `DEEPASSIST_BRIDGE_DIAG` 플래그로 게이팅 완료
  (기본 off=debug 볼륨 억제, on=info 왕복 추적). `request()`의 연속 락 2회도 병합.
- 별도 현상(모델 GLM-5.2 조기 `success` 종료 = 서버 버그 아님) 권고 P0~P4는 미반영.
- 재현 미발생 ≠ 완전 검증. SDK/CLI + 외부 LiteLLM 조합 스트레스 검증은 별도 필요.
