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
  **왕복이 정상적으로 안 끝날 때**(취소·타임아웃·절단·지각 결과·정산 유예)의 전체 그림은 개념 문서
  [`docs/concepts/async-bridge-roundtrip.html`](../../docs/concepts/async-bridge-roundtrip.html) —
  이 파일을 고치기 전에 읽을 것.
- `session.py` — `Session`. 연결 상태(워크스페이스·provider_config·`sdk_session_id`·`modified_files`·
  `diffs`·`turn_done`)와 클라 OS 자동 인식(`client_os()`), 세션 리소스(`agent_cwd`/`release()`).
- `registry.py` — `SessionRegistry`(`app.state` 소유). SDK 세션 id 소유 등록과 복원 시 퇴거(close 4409). 아래 "세션 기록 동기화·복원의 배선".
- `skills_sync.py` — `UserSkills`. 연결 단위 내 스킬 사본(동기화 태스크 · 버전 고정 · 회수). 아래 회수 표의 "내 스킬 세션 사본".
- `access_log.py` — 접속 로그와 `RepeatSuppressor`(신원 미보고 줄 30분 억제, `app.state` 소유).

## ⚠ 불변식: 사용자의 중단 조작 (반드시 지킬 것)

> **UI의 "종료"(`stop_request`)·"재연결"(연결 종료)을 사용자가 누르면, 어떠한 오류도 없이 즉시
> 중단되어야 한다. "종료"는 그 **턴**의 리소스를, "재연결"은 그 **세션**의 리소스를 회수한다.**

이 세 가지(무오류·즉시·리소스 회수)는 각각 과거에 깨진 적이 있다
([트러블슈팅](../../memory/trouble_shootings/ws-transport.md)·[orchestration](../../memory/trouble_shootings/orchestration.md)).
중단 경로를 건드릴 땐 아래를 전부 만족하는지 확인한다.

**① 오류 없이** — 사용자 조작은 정상 종료다. 서버 터미널에 트레이스백이 남으면 안 된다.
- 절단성 예외는 `bridge.is_disconnect()`로 분류해 `info` 한 줄. **미분류 예외는 반드시
  `logger.exception` 유지** — 과잉 억제는 진짜 버그를 가린다.
- 취소한 태스크·Future는 **예외를 의도적으로 회수**한다. 방치하면 GC 시점에 asyncio가
  "Task/Future exception was never retrieved"를 대신 뱉는다. `asyncio.shield`로 감싼 Future는
  대기를 그만둘 때 직접 `cancel()`할 것(`request()`의 `finally`).

**② 즉시** — 사용자 조작에 대한 응답을 **무거운 정리 뒤에 두지 말 것**. 취소를 걸고 곧바로
`orchestrator.finish_turn()`으로 통지한 다음, SDK `aclose()` 같은 teardown은 `retired`에서
뒤에서 진행한다. (UI는 `agent_complete`를 받아야만 입력창을 되살린다.)

**③ 리소스 회수**

| 조작 | 회수 대상 | 담당 |
|---|---|---|
| 공통 | 진행 중 위임 왕복(`bridge.pending_ids`) | `request()` 취소 → pending pop |
| 공통 | 살아있는 서브에이전트(`active_agents`) | `finish_turn()`이 `incomplete`로 flush |
| 공통 | SDK 제너레이터·서브프로세스 | `run()`의 `finally` `aclose()` |
| **종료** | 클라 PC에서 도는 도구 | 서버가 `tool_cancel` 발송 (소켓 살아 있음) |
| **종료** | 턴 상태(`turn_done`·부수효과 보고) | `finish_turn()` 1회 |
| **재연결** | 클라 PC에서 도는 도구 | **클라가 스스로** `toolExecutor.cancelAll()` — 소켓이 없어 서버는 통지 불가 |
| **재연결** | 대화 트랜스크립트 `<CLAUDE_CONFIG_DIR>/projects/*/<세션id>.jsonl` | `Session.release()` (안 지우면 모든 사용자 대화가 서버에 무기한 누적) |
| **재연결** | 세션 기록 동기화(턴 도중 태스크·확인응답 대기) | `session.transcript_sync.close()` — `finally`에서 `release()` **전에**(읽는 파일을 먼저 지우지 않게). 동기 함수다 — 종료 경로에 await를 늘리지 않는다 |
| **재연결** | 복원 임시 파일 `.restore-<연결id>.part` | `Session.release()`(`_restore_parts`) — 복원 도중 끊긴 연결의 것. 비정상 종료로 남은 것은 기동 정리(`sweep_orphans`)가 지운다 |
| **재연결** | 세션 id 소유 등록(`SessionRegistry`) | `registry.detach()` — `finally`의 **맨 끝**, `release()` 뒤. 퇴거를 기다리는 새 연결은 이것을 보고 복원을 시작한다. 앞당기면 새 연결이 막 복원한 파일을 옛 연결의 `release()`가 지운다 |
| **재연결** | 내 스킬 세션 사본 `<SESSION_SKILLS_ROOT>/<연결id>/` | `UserSkills.release(skills_settled)` — `release()` 다음. ⚠ 동기화 태스크는 **취소하지 않고** `_cancel_once` 루프 뒤에 같은 `asyncio.wait`에 더한다(`to_thread`는 취소돼도 써서, 취소 후 지우면 디렉토리가 되살아난다). 판정은 실행 쪽(`settled`)과 **따로** — 묶으면 늦은 동기화가 트랜스크립트 회수까지 보류시킨다. 고정한 턴이 남아 있으면 보류(WARNING) — 다음 기동 sweep이 치운다 |
| **재연결** | 부산물 디렉토리 `<CLAUDE_CONFIG_DIR>/projects/*/<세션id>/` (도구 결과 스풀 `tool-results/`·`subagents/`·`workflows/`) | `Session.release()` — 트랜스크립트와 **한 쌍**이다. 파일만 지우고 같은 이름의 디렉토리를 남기면 같은 성격의 데이터를 절반만 회수하게 된다(실측: 세션 1개 49MB) |

⚠ **실행 태스크는 한 번만 취소한다**(`handle()`의 `_cancel_once` — 중지·새로고침·퇴거·`finally`가 모두 거친다).
첫 취소로 `run()`은 `finally`에서 위임 정산·SDK `aclose()`를 기다린다. 거기에 두 번째 취소가 떨어지면 CancelledError가
`except Exception`을 지나 aclose를 건너뛰고 **CLI 서브프로세스가 서버 종료까지 남는다** — 그 CLI는 서버 종료 때 LLM을 한 번
더 부르고 지운 기록을 다시 만든다(2026-10-11 실측: 퇴거·중지 직후 끊김마다 고아 1개). `finally`에서 "끝나지 않은 태스크를
모두 취소"로 되돌리지 말 것. 고정: `tests/test_handler_cancel_once.py`.

회수의 경계 — 넘지도 모자라지도 말 것:
- `release()`는 **SDK 서브프로세스가 실제로 끝난 뒤에만** 부른다. 실행 태스크가 제한 시간 내
  정리되지 않으면 **회수를 보류**한다(아직 기록 중인 트랜스크립트를 지우면 그쪽에서 오류가
  난다). 파일 하나를 남기는 편이 안전하다.
- `finally`는 현재 실행 태스크와 `retired`를 **한 예산**(`_RUN_TASK_CLEANUP_SECONDS`)으로 함께 기다린다. retired에
  태스크당 1s씩 따로 주던 때는 중지 직후 끊김에서 SDK `aclose`가 끝나지 못해 `settled=False`가 되고 트랜스크립트가
  영영 회수되지 않았다 — 태스크별 소예산으로 되돌리지 말 것.
- `_tool_call_seq`(call_id 일련번호)와 `open_tool_calls`는 `begin_turn`에서 초기화하지 않는다 — 지각 결과
  (`absorb_late_result`)가 다음 턴에 도착할 수 있어 번호를 재사용하면 남의 카드를 갱신하고, pending을 비우면 이전 턴
  카드가 마감되지 못한 채 추적에서만 사라져 UI에서 영원히 돈다. 마감은 `finish_turn`이 한다.
- **유휴 상태에서 온 `stop_request`는 no-op**이다. 무조건 `finish_turn()`을 부르면 돌지도 않은
  턴에 대해 "중지됨"+`agent_complete`가 가짜로 나간다.
- 회수 대상은 **서버가 만든 것**뿐이다. 클라 워크스페이스에 이미 쓰여진 파일은 되돌리지 않는다
  (취소된 도구의 부수효과도 `absorb_late_result`로 **보고**할 뿐 롤백하지 않는다).
- **`AGENT_CWD`(SDK 작업 디렉토리)는 모든 세션이 공유하는 고정 경로다 — 절대 지우지 말 것.**
  실서버 관찰로 SDK가 여기에 **아무것도 쓰지 않는 것**이 확인됐다(spawn에 필요한 빈 자리
  표시자). 세션 상태는 `<CLAUDE_CONFIG_DIR>/projects/<cwd 슬러그>/<세션id>.jsonl`에 쌓인다.
  ⚠ 예전엔 `AGENT_CWD/<session.id>`로 쪼갰다([L-3]) — 그 전제가 틀렸고, 오히려 슬러그가 매번
  바뀌어 **접속 1회당 프로젝트 디렉토리가 하나씩 영구히** 생겼다. 고정으로 되돌렸다.
- 트랜스크립트는 **세션 id(uuid)로 찾아 지운다** — cwd 슬러그 규칙은 Claude Code 내부
  구현(§11 미검증)이라 재구성하면 조용히 빗나간다. 멀티턴에서 id가 바뀔 수 있으므로
  `Session.note_sdk_session()`이 **본 id를 모두** 모으고 `release()`가 전부 회수한다.
- **스풀 디렉토리 삭제(`spool_dirs()`)는 파일 삭제보다 실패의 파장이 크다** — `rmtree`는 트리
  통째다. 안전장치 세 겹을 유지할 것: ① 디렉토리 이름이 **uuid 형식**인 것만(sid는 SDK가 준
  외부 문자열이다) ② **심볼릭 링크 제외**(따라가면 대상 트리가 지워진다) ③ `realpath`가
  `projects/` 아래인지 재확인. 애매하면 지우지 않는다 — 실패 방향은 "하나 남김" 쪽으로 고정.
- `session.prune_agent_cwd()`(기동 시)는 이제 **구버전이 남긴 `<uuid>` 디렉토리 정리용**이다.
  안전장치 두 겹은 유지: ① `uuid4().hex` 형식 디렉토리만, ② 소유자 표식(`.deepassist-owner`)의
  pid가 살아 있으면 건너뛴다(구버전 인스턴스의 진행 중인 세션 보호). 생존 판정은 **애매하면
  살아있다고 본다** — 최악이 "하나 남김"이지 "남의 것 삭제"가 되지 않게 실패 방향을 고정.
  (Windows의 `os.kill(pid, 0)`은 대상을 **죽이므로** 확인 자체를 안 한다.)

## ⚠ 불변식: keepalive는 3계층 — 가장 촘촘한 것이 끊고, 끊기면 턴이 죽는다

`handle()`의 `finally`가 `run_task.cancel()`을 하므로 **연결이 끊기는 순간 그 턴은 회수 불가**다
(`agent_complete`·`tool_call_update`가 영원히 안 나간다). 즉 keepalive는 성능 튜닝이 아니라
**턴 생존 계약**이다. 그런데 계층이 셋이고 서로를 모른다 — **하나만 조여도 증상은 안 사라진다.**

| | 보내는 쪽 | 끊는 주체 | 노브 |
|---|---|---|---|
| ① 프로토콜 PING | uvicorn(websockets) | **서버** — PONG 미도착 시 | `config.WS_PING_INTERVAL/TIMEOUT` |
| ② 앱 ping/pong | 클라 `ws-client.ts` → `handler.py`의 `MT.PING` | **클라** — half-open 판정 시 | 클라 코드 상수 |
| ③ 도구 heartbeat | 클라 25s `tool_progress` → `bridge.heartbeat` | 안 끊음 — deadline만 연장 | `TOOL_TIMEOUT`/`TOOL_MAX_TIMEOUT` |

- ⚠ **①의 기본값(uvicorn 20s/20s)이 코드에 없어서** 끊김 원인 후보로조차 오르지 못했다(2026-08-27).
  동작에 영향을 주는 프레임워크 기본값은 **같은 값으로라도 명시**한다 — 지금은 `main.py`의
  `uvicorn.run(..., ws_ping_interval=, ws_ping_timeout=)`이고 `/api/health`가 실효값을 돌려준다.
- ⚠ **③이 흐른다고 연결이 안전한 게 아니다.** ③은 끊지 않으므로, ③이 도는 동안에도 ①이 끊는다.
- ⚠ **루프가 막히면 네트워크가 멀쩡해도 끊긴다.** ①의 PONG은 이벤트 루프에서 나간다 —
  단일 루프에 여러 세션이 타므로 정체는 **모든 세션**을 함께 죽인다. 추측 금지, `_loop_lag_monitor`
  (`DEEPASSIST_LOOP_LAG_*`)의 실측 경고로 판단한다.
- 클라 쪽 짝(끊김 시 진행 UI 마감 · 미전송 `tool_result` 보관·재전송)은
  [`deepassist-vscode/CLAUDE.md`](../../deepassist-vscode/CLAUDE.md) "재연결 상태머신".
- 전체 그림 [`docs/concepts/websocket-keepalive-layers.html`](../../docs/concepts/websocket-keepalive-layers.html) ·
  어느 계층이 끊었는지 가르는 법 [`docs/observability/disconnect-triage.html`](../../docs/observability/disconnect-triage.html) ·
  재개를 기각한 근거 [ADR-0007](../../docs/adr/0007-interrupt-over-resume.html)

## ⚠ 불변식: 거절(`busy`)은 **무응답으로 체감된다** — 이유와 다음 수를 함께 준다

`user_message`는 진행 중인 실행이 있으면 `busy`로 거절된다. 이 경로는 정상 동작이지만,
**진행 중인 턴이 멈춰 있으면 사용자에게는 "입력해도 아무 반응이 없다"로 보인다** — 실제로
2026-09-03 사고의 후반부가 이것이었다(SDK 스트림이 끊긴 턴이 정리되지 않은 채 남아, 이후 모든
입력이 여기서 막혔고 클라는 그것을 토스트로만 띄웠다).

- **문구에 경과 시간과 다음 수를 싣는다** — "이미 실행 중입니다 (N초 경과) — 중지 버튼을 누른 뒤
  다시 보내세요". 상태만 알리는 문구("이미 실행 중입니다")는 사용자가 할 수 있는 일을 알려주지
  않는다.
- **거절할 때 WARNING을 남긴다.** 사용자가 다시 보냈다는 것은 *기다리다 지쳤다*는 신호다. 로그의
  경과 시간이 크면 그 턴이 멈춘 것을 의심할 근거가 된다 — 기본 로그 레벨이 WARNING이라 INFO로
  두면 정작 사고 난 배포에서 보이지 않는다.
- ⚠ **아직 스톨 워치독은 없다.** 첫 SDK 메시지까지의 타임아웃이 없어(`run()`의 `__anext__`는
  무한 대기) CLI가 멈추면 그 턴은 영원히 살아 있다. 지금 남는 신호는 위 WARNING뿐이다 —
  "확인 못 했다"와 "문제없다"는 다르므로 여기 적어 둔다.
  판정 절차: [`docs/observability/sdk-stream-broken.html`](../../docs/observability/sdk-stream-broken.html)
- **실행 중 추가 지시**(`user_steer`, 노브 `DEEPASSIST_STEER`)를 광고한 연결에서는 `busy`가 **구버전 클라 경로**로만 남는다 —
  신버전 클라는 실행 중 입력을 `user_steer`로 보내고 handler가 `session.active_steer`(실행 태스크 소유)에 넣는다. 광고와 수신은
  같은 판정값(`steer_supported()`)이고, 중지·리셋은 `_cancel_once` 직후 **동기로** 채널을 닫는다(D14). 배선: [`../CLAUDE.md`](../CLAUDE.md) `steer.py`.
- 오류 프레임(`MT.ERROR`)이 사용자에게 **어떻게 보이는가**는 클라 계약이다 —
  [`deepassist-vscode/CLAUDE.md`](../../deepassist-vscode/CLAUDE.md) "오류는 대화에 남긴다".

## ⚠ 세션 기록 동기화·복원의 배선 (`transcript_sync.py` · `transcript_restore.py` · `registry.py`)

handler가 동기화를 거는 곳은 셋이고, 각각 이유가 있다 — 옮기지 말 것.
- **예약은 `run_task` 완료 콜백**이다(`run()` 안이 아니다). 중지·예외·취소 어느 경로든 aclose와 종합
  쿼리까지 **실제로 끝난 뒤** 한 번 발화한다 — `finish_turn()`에 걸면 CLI가 아직 쓰는 파일을 읽는다.
  콜백에 담긴 세대(`epoch`)가 다르면(새로고침·연결 종료 뒤) 무시된다.
- **새로고침(`session_reset`)은 `transcript_sync.reset()`** — 그 시점의 세션 id를 제외 목록에 넣는다.
  `sdk_session_ids`는 회수용이라 비우지 않으므로(아래 "두 집합"), 동기화 범위를 따로 끊어야 옛 대화가
  새 대화로 새어 나가지 않는다.
- **busy 거절은 `client_turn`을 되돌려 준다**(있을 때만 — 구버전 클라에는 필드를 더하지 않는다).
- **턴 도중 동기화는 그 턴의 `run_task`를 소유자로 기억한다**(`start_live(run_task)`, 완료 콜백도 태스크를
  넘긴다). 세대(`epoch`)는 새로고침·연결 종료만 가린다 — 중지한 턴의 콜백이 다음 턴이 시작된 뒤에 오면
  그 턴의 동기화를 멈추고 옛 번호로 commit했다(2026-10-10 검증에서 발견).
서버는 `workspace_metadata.transcript.sync`(클라 광고)를 본 뒤에만 조각을 보낸다. 고정:
`tests/test_transcript_handler.py`(가짜 WS가 클라 역할 · 배선 다섯 곳 음성 대조).

**복원(Phase 2)** — `sdk_transcript_restore_begin/chunk/end`를 handler가 받는다. 되돌리면 안 되는 것:
- ⚠ **복원은 수신 루프 밖의 연결 단위 작업이다**(`_RestoreJob`, `handle()`의 지역 변수). 수신 루프는 조각·끝을
  복원 id로 골라 그 큐에 넣기만 한다. 루프 안에서 퇴거를 기다리면 그동안 앱 ping·중지를 못 받고, 쌓인 조각
  프레임이 프로토콜 pong까지 밀어 클라가 연결을 죽은 것으로 본다(2026-10-11 검증). 큐 상한은 복원 상한의 두 배.
- 복원 중에 `user_message`·`session_reset`이 오면 복원을 버리고 `interrupted`로 답한다 — 사용자 입력이 이긴다.
  ⚠ 단 **붙이기 단계(`finishing`)는 취소하지 않고 기다린다** — 스레드의 `os.link`가 뒤늦게 대상을 만들고 등록은
  빠져 회수되지 않는다. 이미 턴이 돌았거나 resume 대상이 있으면 `late`로 거절한다(새 대화를 덮지 않는다).
- ⚠ **같은 세션을 복원하려는 연결이 둘이면 나중 것이 이긴다** — 등록부가 복원 예약(`_pending`)을 쥐고, 나중 요청이
  앞의 요청도 퇴거한다. 소유는 파일을 붙인 뒤에야 생기므로 예약이 없으면 둘 다 옛 연결의 퇴거를 기다리다 함께 진행해
  나중 쪽(대개 살아 있는 쪽)이 `exists`로 졌다. 복원 작업은 `finally`에서 예약을 푼다.
- **클라가 결과를 기다리다 포기하면(`sdk_transcript_restore_abort`) 진행 중이면 멈추고, 이미 성공했으면 되돌린다**(`transcript_sync.reset()`
  + `session.reset()`) — 클라는 이미 "새 대화"라고 알렸다.
- **형식·상한 검사(`validate_begin`)는 퇴거보다 먼저** — 잘못된 요청 하나로 살아 있는 창을 닫으면 안 된다.
  줄 검사는 계약상 잘못된 입력을 **모두** `invalid`로 분류한다(홀로 선 surrogate·깊은 중첩이 다른 예외로 새어
  수신 루프를 죽였다). 분류되지 않은 예외는 트레이스백을 남기고 `server_error`로 답한다.
- **퇴거는 `SessionRegistry.evict()`를 거친다.** 같은 세션 id를 쥔 옛 연결이 있으면 그 실행 태스크를
  취소하고 4409로 닫은 뒤 **`detach()`까지 기다린다**(`TRANSCRIPT_EVICT_TIMEOUT`, 넘으면 `busy`). 사번이
  다르거나 어느 한쪽이 없으면 `foreign` — 사번은 인증이 아니지만 세션 id 하나로 남의 턴을 끊지 않게 한다.
  ⚠ **퇴거 콜백은 그 연결의 핸들러 태스크를 직접 취소한다**(수신 루프 안일 때만 — `finally`에 들어간 뒤에는
  아니다). 닫기만 하면 수신 루프는 닫기 핸드셰이크가 끝나야 깨어나는데 half-open 상대는 응답하지 않는다 —
  실측(SIGSTOP 클라) 10초 뒤 `busy` → 직접 취소 뒤 0.5초. 그 취소는 `evicted` 표시로 가려 전파하지 않는다.
  삼킨 뒤 3.11+에서는 `handler_task.uncancel()`로 취소 계수를 되돌린다 — 되돌리지 않으면 `finally`의 `asyncio.wait`가
  곧바로 다시 취소돼 정리 대기가 동작하지 않는다.
- **등록부 등록(`attach`)은 try 바로 앞**(`load.session_opened()` 옆) — 사이에 await가 있으면 거기서 던질 때
  `detach`가 돌지 않는다. 복원 임시 파일은 이름이 연결 id로 정해져 있어 `release()`가 찾아 지운다.
- **`release()`는 다른 연결이 claim한 id를 건너뛴다**(`owned_by_other`). 소유자가 없는 id(서브에이전트
  기록)는 종전대로 지운다 — "내 것만 지운다"로 쓰면 서브에이전트 기록이 서버에 남는다.
- 성공하면 `note_sdk_session` · `transcript_sync.seed(sid, size)` · `restored_interrupted`(중단 안내 1회) —
  그 뒤는 기존 resume 경로 그대로다. resume이 "No conversation found"로 실패하면 orchestrator가
  `resume_not_found`로 분류하고 resume 대상을 비운다(다음 메시지는 새 대화).
고정: `tests/test_transcript_restore.py`(가짜 WS 두 개로 재접속·퇴거·거절).

## ⚠ 불변식: SDK 세션 id는 **두 집합**이다 — 합치지 말 것

`Session`은 목적이 다른 두 집합을 들고 있다. 하나로 합치면 양쪽이 동시에 깨진다.

| 집합 | 목적 | 규칙 |
|---|---|---|
| `sdk_session_id` (단수) | **다음 턴 `resume`** — 멀티턴 맥락 연속성 | 메인 세션 id **하나만**. 터미널 이후 관측된 id로 **갱신 금지** |
| `sdk_session_ids` (복수) | **트랜스크립트 회수**(`release()`) | 이 연결에서 **본 id를 전부** 모은다 |

**멀티턴 `resume`는 배선 완료**다 — `orchestrator._build_options()`가 `session.sdk_session_id`를
`resume` 옵션으로 주입하고 `_synthesize`도 같은 경로를 쓴다.

⚠ **터미널 `ResultMessage` 이후 관측된 세션 id로 resume 대상을 갱신하지 말 것.** 그것은
서브에이전트 세션이라, 갱신하면 다음 턴이 서브에이전트의 맥락을 이어받아 **메인 대화가 끊긴다.**
`Session.note_sdk_session()`의 잠금(`_sid_locked`)이 이를 막고 있으니 풀지 말 것.
회수 집합은 반대로 **누락이 손해**다(안 지운 트랜스크립트가 서버에 무기한 누적) — 그래서 전부 모은다.

## ⚠ 불변식: 부가 정보는 핸드셰이크를 볼모로 잡지 않는다 (`session_init`)

`session_init`에는 LLM 설정 외에 **클라 배포본 정보**(`client_update`)가 실린다 — 확장 자동
업데이트의 통지 경로다(ADR-0008). 폴링을 새로 만들지 않기 위해 이미 있는 핸드셰이크에 얹었다.

- ⚠ **예외 하나 — `skills`는 언제나 싣는다**(기능이 꺼져 있어도 `[]`). 클라는 이 키의 **부재**로 구 서버를 알아보고 칩 상태를
  판정한다(skills-ui.html §08). 기본 스킬 재스캔(`_refresh_skills_safely`)은 매니페스트 읽기와 **동시에**(`asyncio.gather`) —
  직렬이면 핸드셰이크가 두 상한의 합만큼 늦어진다. 신원 게이트 뒤에서만 돈다. 카탈로그는 `WSHandler(…, skills)`로 주입된다
  (핸들러가 만들지 않는다 — `tests/test_server_load.py`가 고정).
  내 스킬은 `config.user_skills`(+ `user_skill_limits`)로 광고한다 — 참일 때만 클라가 `skills_sync`를 보낸다. `skills_sync`는
  연결의 동기화 태스크(`ws/skills_sync.UserSkills`)로 넘기고 곧바로 다음 프레임으로 간다(inline이면 그 접속의 `tool_result`·heartbeat가
  밀린다). **`_restore_stop`을 부르지 않는다** — 복원을 끊는 것은 `user_message`·`session_reset`·복원 제어 프레임뿐이다.
- **필드 추가만 한다.** 배포본이 없으면 키 자체를 넣지 않는다 — 구버전 확장은 모르는 필드를
  무시하므로 종전대로 동작하고, 새 확장은 "미게시"와 "구버전 서버"를 같은 모양으로 본다.
- **읽기는 `_read_manifest_safely()`로.** 파일 IO는 `to_thread`, 시간 상한
  (`client_dist.MANIFEST_READ_TIMEOUT`), 예상 못 한 예외는 트레이스백을 남기고 미게시로 취급.
  ⚠ 배포 디렉토리 하나 때문에 **접속이 막히면 안 된다**(네트워크 마운트가 응답하지 않는 경우).
  ⚠ 우회가 아니다 — 원인은 WARNING으로 드러내고 영향만 "이번 접속엔 알림이 안 나간다"로 좁힌다.
- 접속한 확장 버전은 `workspace_metadata.client_version`으로 오고 `_log_client_version()`이
  남긴다. **`min_version` 미달일 때만 WARNING** — 기본 로그 레벨이 WARNING이라 정상 접속까지
  올리면 진짜 경고가 묻힌다.

## 넘으면 안 되는 계약 (읽기만)

- `..protocol.MessageType` — 라우팅 분기의 근거. 필드/타입명 변경은 tools·orchestration·확장까지 파급.
- `..config.TOOL_TIMEOUT` / `TOOL_MAX_TIMEOUT` — `request()`의 deadline·절대 상한.
- `..config.WS_PING_INTERVAL` / `WS_PING_TIMEOUT` — `main.py`가 uvicorn에 넘기는 keepalive.
  여기서 읽지는 않지만 **연결 수명을 결정**하므로 위 불변식과 한 세트로 본다.
- `AsyncBridge` 공개 API(`request/resolve/heartbeat/send/send_soon/pending_ids/last_activity/wait_settled`) —
  tools(`_delegate`)·orchestration(`_end_gate`·정산)이 의존.
- `..orchestrator.Orchestrator.finish_turn()` — 턴 종료 통지의 **유일한** 창구(멱등). handler의
  `stop_request`/`session_reset`이 즉시 통지용으로 직접 호출한다.

## 자주 하는 작업

- 새 클라 메시지 타입 처리 → `handler.py` 분기 추가 + `protocol.MessageType` 상수(계약: 확장과 일치).
- 위임 왕복 타임아웃/heartbeat 로직 → `bridge.py`. 예외는 **반드시 재전파**(취소·타임아웃 semantics).
  서버 파이썬 3.10에서는 `asyncio.TimeoutError`가 `builtins.TimeoutError`와 별개 클래스다 — `request()`의 포기 통지
  (`tool_cancel`) 분기는 둘을 함께 잡는다(하나만 잡으면 타임아웃 왕복의 클라 통지가 빠진다).
- 관측성/진단 → 로그는 `debug` 기본, 비정상 경로만 `warning`. 완료 후 지각 progress는 정상(스팸 금지).
- 접속 게이트(사번 없는 접속 거절) → `identity_rejection` + `WSHandler._reject`. **accept 뒤** `error`
  프레임 → `close(4401)` 순서가 계약이다(프레임이 이유를, 코드가 "재연결하지 말라"를 나른다). 기준은
  사번 유무 하나 — 조회 실패(`timeout`·`http-401`)로 거절을 넓히지 말 것. 노브 `config.REQUIRE_IDENTITY`.
- 접속 로그(`deepassist.ws.access`) → **신원 미보고** 접속만 같은 출처에서 30분에 한 줄(`access_log.py`
  `RepeatSuppressor` — `app.state`가 소유, handler 생성자로 주입). 생략 횟수는 다음 줄에 붙는다.
  ⚠ 사번 있는 접속에 억제를 넓히지 말 것 — 그 줄이 "누가 언제 붙었나"의 기록이다. 접속 한 줄(`_log_identity_line`)은
  `session_init` 전송 **뒤**다(부가 기능인 로그가 핸드셰이크 응답을 앞서지 않게). `Session.identity`는 연결 수명 동안
  불변이라 `reset()`에서 비우지 않는다 — 새 대화는 접속자가 바뀌는 것이 아니다.
- **중단(stop/reset/연결종료) 경로 수정 → 위 "불변식: 사용자의 중단 조작" 3항목을 모두 재확인.**
  세션 리소스를 새로 만들면(디렉토리·임시파일·외부 핸들) `Session.release()`에 회수를 추가한다.

## 검증

```bash
python -m pytest tests/test_bridge_roundtrip.py -q   # 브리지 계약 17건
python -m py_compile deepassist/ws/*.py
```

`tests/test_bridge_roundtrip.py`가 **WebSocket 없이** 브리지를 구동한다 — 브리지가 WS에 요구하는
것은 `await send_json(dict)` 하나뿐이라 그 한 점만 가짜로 주면 된다. cross-loop 완료는 **별도
스레드에 두 번째 루프를 실제로 띄워** 검증한다(단일 루프 테스트는 그 실패를 100% 통과한다).
고정한 계약: cross-loop 완료·지각 결과 · heartbeat 절대 상한 클램프 · 취소(재전파+정리+통지) ·
close 시 대기자 깨우기 · `is_disconnect` 분류(정상 5 / 진짜 버그 3).
왜 이렇게 검증하는지·새 계약 추가법은 개념 문서
[`docs/concepts/bridge-contract-testing.html`](../../docs/concepts/bridge-contract-testing.html).

⚠ `to_thread`를 매달아 두는 테스트는 스레드를 1초 안에 풀어 주고 시간은 핸드셰이크 시각으로 잰다 — `asyncio.run`은
종료 때 기본 executor 스레드를 기다리므로 긴 sleep이 스위트 전체 대기 시간이 된다(실서버 루프는 닫히지 않아 해당 없음;
`tests/test_client_version_log.py`·`tests/test_skills_handshake.py`).

⚠ **WS 수신 루프·재연결 상태머신은 여전히 실측 영역**이다(참고:
[`docs/rev_history/2026-07-26_ws-bridge-observability.html`](../../docs/rev_history/2026-07-26_ws-bridge-observability.html)).
