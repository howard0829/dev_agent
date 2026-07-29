# 트러블슈팅 — ws-transport

> 도메인: `deepassist/ws/` — 연결 수명주기·메시지 라우팅·위임 왕복 브리지(`AsyncBridge`).
> 작성법·양식은 [README](README.md). 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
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
