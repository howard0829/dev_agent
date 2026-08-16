# 트러블슈팅 — ws-transport

> 도메인: `deepassist/ws/` — 연결 수명주기·메시지 라우팅·위임 왕복 브리지(`AsyncBridge`).
> 작성법·양식은 [README](README.md). 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-08-16 | [취소 처리 중에는 `await send()`가 끝까지 가지 못한다 — 통지가 조용히 증발](#취소-처리-중에는-await-send가-끝까지-가지-못한다--통지가-조용히-증발) | 해결 (`send_soon` 공개) |
| 2026-08-07 | 세션 부산물 절반만 회수 — `<세션id>/`(스풀) 무기한 누적 (본문: [tools.md](tools.md#cli가-서버에-spool한-도구-결과를-read하면-실패--서버-경로를-클라에-위임)) | 해결 (`Session.spool_dirs()`) |
| 2026-07-29 | [세션별 cwd가 대화 트랜스크립트를 영구 누적시킴 (L-3 전제 오류)](#세션별-cwd가-대화-트랜스크립트를-영구-누적시킴-l-3-전제-오류) | 해결 |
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

## 취소 처리 중에는 `await send()`가 끝까지 가지 못한다 — 통지가 조용히 증발
- **날짜** 2026-08-16 · **기준 커밋** `6526419` · **상세 보고서** [`docs/rev_history/2026-08-16_…`](../../docs/rev_history/2026-08-16_test-foundation-and-orchestrator-split.html) · **개념** [`docs/concepts/async-bridge-roundtrip.html`](../../docs/concepts/async-bridge-roundtrip.html)

### 증상
사용자가 중지를 눌렀을 때 실행 중이던 도구 카드에 "⏹ 중지되었습니다"가 뜨지 않는다.
카드는 턴 종료 시점에야 "미완"으로 마감된다. **서버 로그에는 아무 오류도 없다.**

### 원인
`tools/delegated.py`의 취소 경로가 `await session.send(...)`로 통지를 보냈다. 그런데
**`CancelledError` 처리 중에는 `await`가 즉시 CancelledError로 되튕겨** 전송이 끝까지 가지 못한다.
브리지에 `send_soon`(fire-and-forget, 소유 루프에 `call_soon_threadsafe`)이 있는 이유가 정확히
이것이고 `tool_cancel`도 그 경로로 나가는데, **새로 추가한 코드가 같은 함정을 반복했다.**

⚠ 테스트는 통과했다 — 가짜 세션의 `send`가 취소 상황을 흉내 내지 않았기 때문이다.

### 해결
- `AsyncBridge._send_soon` → **공개 `send_soon`**으로 승격(`ws/CLAUDE.md` 공개 API 목록·
  module-map 계약 카탈로그에 등재). 취소 경로 통지는 이 창구로만 보낸다.
- `_emit_tool_end_cancelled`를 **동기 함수**로 만들어 `await`가 아예 없게 했다.
- 테스트의 가짜 세션이 **취소 후 `await send()`가 되튕기는 동작을 재현**하도록 보강
  (`tests/test_tool_call_events.py`). 음성 대조: await 경로로 되돌리면 그 테스트만 실패한다.

### 교훈 (재발 방지)
- **취소·teardown 경로에 `await`를 새로 넣지 마라.** 통지가 필요하면 `bridge.send_soon`.
  "보냈는데 안 갔다"는 로그도 남지 않아 **증상만 보고는 영영 못 찾는다**.
- **가짜 객체는 실패 모드까지 흉내 내야 한다.** 성공 경로만 흉내 낸 스텁은 이 부류를 통과시킨다 —
  이번에도 그랬다.
- ⚠ 이 결함을 잡은 것은 테스트가 아니라 **개념 문서**였다(`async-bridge-roundtrip.html` §취소).
  같은 함정이 문서에 이미 적혀 있었다 — **그 영역을 고치기 전에 개념 문서를 먼저 읽을 것.**

---

## 세션별 cwd가 대화 트랜스크립트를 영구 누적시킴 (L-3 전제 오류)
- **날짜** 2026-07-29 · **기준 커밋** `52a4705` · **관측** 실서버 직접 확인 · **상세 보고서** `docs/rev_history/2026-07-29_turn-lifecycle-and-multiclient.html`

### 증상
실서버 관찰 결과 두 가지가 드러났다.
1. `AGENT_CWD/<uuid>` 디렉토리는 세션이 살아있는 동안에도 **완전히 비어 있었다.**
2. 대신 `~/.claude/projects/-...-deepassist-agent-<uuid>/` 디렉토리가 **접속할 때마다 하나씩**
   생기고, 그 안에 대화 전문(`<세션id>.jsonl`)이 들어 있었다. 아무도 지우지 않았다.

### 원인
`[L-3]`(2026-07-26 구조 리뷰)의 전제가 틀렸다. "여러 세션이 같은 cwd를 공유하면 SDK가 그곳에
쓰는 세션/임시 파일이 간섭한다"고 보고 `AGENT_CWD/<session.id>`로 쪼갰는데, **SDK는 cwd에
아무것도 쓰지 않는다.** 세션 상태는 `<CLAUDE_CONFIG_DIR>/projects/<cwd 슬러그>/`에 쌓인다.

그 결과 cwd를 쪼갠 것이 **역효과**를 냈다 — 연결마다 cwd가 달라지니 슬러그도 달라져서,
접속 1회당 프로젝트 디렉토리가 하나씩 영구히 생겼다. 게다가 그 안의 `.jsonl`은 **모든 사용자의
대화 전문**이다(로컬 참고치: 프로젝트 3개에 220MB). 연결이 끝나면 `sdk_session_id`가 사라져
연결 간 resume이 불가능하므로 **기능적으로 쓰이지도 않는** 파일이었다.
즉 그동안의 회수·기동정리·소유자표식 로직은 **빈 껍데기를 지키고** 있었다.

### 해결
- `Session.agent_cwd`를 **고정 경로**(`config.AGENT_CWD`)로 되돌림. 세션 구분은 SDK가 파일명
  (`<세션id>.jsonl`)으로 하므로 동시 세션도 안전하다.
- `Session.release()`의 회수 대상을 **대화 트랜스크립트**로 교체(정책: 연결 종료 시 삭제).
  공유 cwd는 지우지 않는다.
- 트랜스크립트는 cwd 슬러그를 재구성하지 않고 **세션 id(uuid)로 glob 검색**해 찾는다 —
  슬러그 규칙은 Claude Code 내부 구현(§11 미검증)이라 바뀌면 조용히 빗나간다.
- 멀티턴에서 세션 id가 바뀔 수 있어 `Session.note_sdk_session()`이 **본 id를 모두** 모으고
  `release()`가 전부 회수한다(`reset()`도 이 집합은 비우지 않는다).
- `config.CLAUDE_CONFIG_DIR` 추가(SDK 표준 변수명 그대로). `prune_agent_cwd()`는 구버전이
  남긴 `<uuid>` 디렉토리 정리용 **이행 코드**로 격하.

### 검증
전용 테스트 12/12 — 자기 세션 트랜스크립트만 삭제(다른 세션·다른 프로젝트·SDK 설정 파일 보존),
공유 cwd 미삭제, 멀티턴 id 2개 모두 회수, 세션 id 없이 종료해도 무해, 멱등.
회귀: 동시 접속 20/20(트랜스크립트가 세션별로 분리·각자 것만 회수), 부작용 17/17,
감사(종료·재연결) 충족, 끊김 6케이스 오류 0.

### 교훈 (재발 방지)
- **"어디에 무엇이 쌓이는지"를 실측하기 전에 격리 구조를 설계하지 마라.** L-3은 그럴듯한
  추론이었지만 파일 하나 확인하지 않아 정반대 효과를 냈다. `ls`가 리뷰보다 강하다.
- 격리를 위해 **경로를 쪼개면 그 경로를 키로 쓰는 하위 시스템도 함께 쪼개진다.** 이번엔
  Claude Code의 프로젝트 디렉토리가 그랬다 — 의도치 않은 누적의 원인이 된다.
- 외부 도구가 만드는 산출물의 **경로 규칙을 재구성하지 마라.** 내부 구현이라 바뀐다.
  대신 우리가 아는 안정적인 키(세션 id)로 찾아라.
- 회수 로직을 짜기 전에 **정말 회수할 게 있는지** 확인하라. 빈 디렉토리를 지키느라
  소유자 표식·생존 판정까지 만들었다.

---

## 중지·재연결 시 터미널에 오류 트레이스백
- **날짜** 2026-07-29 · **기준 커밋** `4ab565f` · **상세 보고서** `docs/rev_history/2026-07-29_turn-lifecycle-and-multiclient.html`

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
