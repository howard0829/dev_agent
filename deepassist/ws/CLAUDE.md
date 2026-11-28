# 모듈: ws-transport (`deepassist/ws/`)

> 세션 스코프 컨텍스트. 전체 지도는 [`docs/module-map.md`](../../docs/module-map.md), 파급 규칙은 루트 [`CLAUDE.md`](../../CLAUDE.md) "변경 시 확산" 표.
> 동작 원리는 모듈 머리말·docstring에, 사고 경위는 [`memory/trouble_shootings/ws-transport.md`](../../memory/trouble_shootings/ws-transport.md)에 있다. 여기는 **지켜야 할 규칙**만 적는다.

## 책임

WebSocket 연결 1개의 **수명주기·메시지 라우팅·위임 왕복 브리지**.

- `handler.py` — `WSHandler`. 수신 루프가 클라 메시지를 분기(`user_message`→오케스트레이터 태스크, `tool_result`→`bridge.resolve`,
  `tool_progress`→`bridge.heartbeat`, `stop_request`·`session_reset`·설정 조회 등).
- `bridge.py` — `AsyncBridge`. **루프·스레드 안전 위임 브리지**(`request()`가 `tool_request`를 보내고 Future 대기, `resolve()`가 완료, `heartbeat()`가
  deadline 연장 — `hard_deadline`으로 클램프). cross-loop 대응이 존재 이유다. 고치기 전에 [`docs/concepts/async-bridge-roundtrip.html`](../../docs/concepts/async-bridge-roundtrip.html)을 읽는다.
- `session.py` — `Session`. 연결 상태(워크스페이스·`provider_config`·`sdk_session_id`·`modified_files`·`diffs`·`turn_done`), 클라 OS 자동 인식,
  세션 리소스(`agent_cwd`/`release()`).
- `registry.py` — `SessionRegistry`(`app.state` 소유). SDK 세션 id 소유 등록과 복원 시 퇴거(close 4409).
- `skills_sync.py` — `UserSkills`. 연결 단위 내 스킬 사본(동기화 태스크 · 버전 고정 · 회수).
- `access_log.py` — 접속 로그와 `RepeatSuppressor`(신원 미보고 줄 30분 억제, `app.state` 소유).

## ⚠ 불변식: 사용자의 중단 조작 (반드시 지킬 것)

> **UI의 "종료"(`stop_request`)·"재연결"(연결 종료)을 누르면 어떠한 오류도 없이 즉시 중단되어야 한다. "종료"는 그 턴의, "재연결"은 그 세션의 리소스를 회수한다.**

무오류·즉시·리소스 회수는 각각 깨진 적이 있다([ws-transport](../../memory/trouble_shootings/ws-transport.md) · [orchestration](../../memory/trouble_shootings/orchestration.md)).

⚠ **실행 태스크는 한 번만 취소한다**(`handle()`의 `_cancel_once`). 중지·새로고침·퇴거·`finally`가 모두 거친다. 두 번째 취소가 `run()`의
`finally`에 떨어지면 aclose를 건너뛰어 **CLI 서브프로세스가 서버 종료까지 남고**, 종료 때 LLM을 한 번 더 부른다(2026-10-11). `finally`를
"끝나지 않은 태스크를 모두 취소"로 되돌리지 않는다. 고정: `tests/test_handler_cancel_once.py`.

**① 오류 없이** — 사용자 조작은 정상 종료다.

- 절단성 예외는 `bridge.is_disconnect()`로 분류해 `info` 한 줄. **미분류 예외는 `logger.exception`을 유지한다.**
- 취소한 태스크·Future의 예외는 의도적으로 회수한다(방치하면 GC 시점에 "exception was never retrieved").
- `asyncio.shield`로 감싼 Future는 대기를 그만둘 때 직접 `cancel()`한다(`request()`의 `finally`).

**② 즉시** — 응답을 무거운 정리 뒤에 두지 않는다.

- 취소를 걸고 곧바로 `orchestrator.finish_turn()`으로 통지한다. SDK `aclose()` 같은 teardown은 `retired`에서 진행한다(UI는 `agent_complete`를
  받아야 입력창을 되살린다).
- **유휴 상태에서 온 `stop_request`는 no-op이다.** 무조건 `finish_turn()`을 부르면 돌지도 않은 턴에 "중지됨"+`agent_complete`가 가짜로 나간다.

**③ 리소스 회수**

| 조작 | 회수 대상 | 담당 |
|---|---|---|
| 공통 | 진행 중 위임 왕복(`bridge.pending_ids`) | `request()` 취소 → pending pop |
| 공통 | 살아 있는 서브에이전트(`active_agents`) | `finish_turn()`이 `incomplete`로 flush |
| 공통 | SDK 제너레이터·서브프로세스 | `run()`의 `finally` `aclose()` |
| **종료** | 클라 PC에서 도는 도구 | 서버가 `tool_cancel` 발송 |
| **종료** | 턴 상태(`turn_done`·부수효과 보고) | `finish_turn()` 1회 |
| **재연결** | 클라 PC에서 도는 도구 | **클라가 스스로** `toolExecutor.cancelAll()` — 소켓이 없어 서버는 통지 불가 |
| **재연결** | 세션 기록 동기화(턴 도중 태스크·확인응답 대기) | `session.transcript_sync.close()` — `release()` **전에**. 동기 함수다 |
| **재연결** | 대화 트랜스크립트·부산물 디렉토리(스풀·`subagents/`·`workflows/`) | `Session.release()` — 둘은 **한 쌍**(파일만 지우면 절반 회수, 실측 세션 1개 49MB). 안 지우면 모든 사용자 대화가 서버에 무기한 누적 |
| **재연결** | 복원 임시 파일 `.restore-<연결id>.part` | `Session.release()`(`_restore_parts`). 비정상 종료의 잔여물은 기동 `sweep_orphans` |
| **재연결** | 내 스킬 세션 사본 `<SESSION_SKILLS_ROOT>/<연결id>/` | `UserSkills.release(skills_settled)` — `release()` 다음(아래 경계) |
| **재연결** | 세션 id 소유 등록(`SessionRegistry`) | `registry.detach()` — `finally`의 **맨 끝**, `release()` 뒤. 앞당기면 새 연결이 막 복원한 파일을 옛 연결의 `release()`가 지운다 |
| **기동** | 죽은 이전 인스턴스가 남긴 CLI(서브에이전트를 마저 돌며 기록을 되살린다) | `transcript_restore.reap_orphan_clis` — 인스턴스 잠금을 쥔 인스턴스가 `sweep_orphans` **앞에서**(아래 경계) |

**회수의 경계** — 넘지도 모자라지도 말 것.

- **`AGENT_CWD`는 모든 세션이 공유하는 고정 경로다. 절대 지우지 않는다.** SDK는 여기에 아무것도 쓰지 않는다(spawn용 자리 표시자, 세션 상태는
  `<CLAUDE_CONFIG_DIR>/projects/<cwd 슬러그>/<세션id>.jsonl`). 세션별로 쪼개던 [L-3]은 전제가 틀려 접속 1회당 프로젝트 디렉토리가 영구히 생겼다.
- `release()`는 **SDK 서브프로세스가 실제로 끝난 뒤에만** 부른다. 제한 시간 안에 정리되지 않으면 **회수를 보류한다**(파일 하나를 남기는 편이 안전).
- "실행 태스크가 끝났다 = CLI가 끝났다"는 `orchestrator._sdk_query`가 성립시킨다. 공개 `query()`를 직접 부르지 않는다 — 닫혀도 CLI 종료를
  기다리지 않아 `release()` 뒤에 CLI가 기록 파일을 다시 썼다(2026-10-23, `memory/trouble_shootings/orchestration.md`).
- `finally`는 현재 실행 태스크와 `retired`를 **한 예산**(`_RUN_TASK_CLEANUP_SECONDS`)으로 함께 기다린다. 태스크당 소예산으로 되돌리면 중지 직후 끊김에서
  `aclose`가 못 끝나 트랜스크립트가 영영 회수되지 않는다.
- 내 스킬 동기화 태스크는 **취소하지 않고** `_cancel_once` 루프 뒤 같은 `asyncio.wait`에 더한다(`to_thread`는 취소돼도 써서 디렉토리가 되살아난다).
  판정(`skills_settled`)은 실행 쪽(`settled`)과 **따로**. 고정한 턴이 남아 있으면 보류(WARNING)하고 다음 기동 sweep이 치운다.
- 기동 CLI 회수의 키: 같은 사용자 · SDK 명령줄 표식 · cwd == `AGENT_CWD` · 내 자식 아님. ⚠ 이 준비가 끝나기 전에는 세션을 만들지 않는다 — `handle()`이
  신원 게이트 뒤 `self.startup`(`app.state.startup_ready`)을 기다린 뒤 `Session`·`session_init`(정리 전에 생긴 기록은 정리가 지운다).
- 회수 대상은 **서버가 만든 것**뿐이다. 클라 워크스페이스에 쓰인 파일은 되돌리지 않는다(취소된 도구의 부수효과도 `absorb_late_result`로 **보고**만).
- `_tool_call_seq`(call_id 일련번호)와 `open_tool_calls`는 `begin_turn`에서 초기화하지 않는다. 지각 결과(`absorb_late_result`)가 다음 턴에 올 수 있어
  번호 재사용은 남의 카드를 갱신하고, pending을 비우면 이전 턴 카드가 UI에서 영원히 돈다. 마감은 `finish_turn`.
- 트랜스크립트는 **세션 id(uuid)로 찾아 지운다**(cwd 슬러그 규칙은 §11 미검증). 멀티턴에서 id가 바뀔 수 있어 `Session.note_sdk_session()`이 본 id를 모두 모은다.
- 스풀 디렉토리 삭제(`spool_dirs()`)는 `rmtree`라 실패의 파장이 크다. 안전장치 세 겹(uuid 형식만 · 심볼릭 링크 제외 · `realpath`가 `projects/` 아래)을
  유지하고 애매하면 지우지 않는다.
- `session.prune_agent_cwd()`(기동 시)는 구버전이 남긴 `<uuid>` 디렉토리 정리용이다. 안전장치 두 겹(docstring)을 유지하고 생존 판정은 **애매하면 살아
  있다고 본다**(Windows의 `os.kill(pid, 0)`은 대상을 죽이므로 확인 자체를 안 한다).

## ⚠ 불변식: keepalive는 3계층 — 가장 촘촘한 것이 끊고, 끊기면 턴이 죽는다

`handle()`의 `finally`가 실행 태스크를 취소하므로(`_cancel_once`) **연결이 끊기는 순간 그 턴은 회수할 수 없다**(`agent_complete`·`tool_call_update`가
영영 안 나간다). keepalive는 **턴 생존 계약**이고 계층이 셋이라 **하나만 조여서는 증상이 사라지지 않는다.**

| | 보내는 쪽 | 끊는 주체 | 노브 |
|---|---|---|---|
| ① 프로토콜 PING | uvicorn(websockets) | **서버** — PONG 미도착 시 | `config.WS_PING_INTERVAL/TIMEOUT` |
| ② 앱 ping/pong | 클라 `ws-client.ts` → `handler.py`의 `MT.PING` | **클라** — half-open 판정 시 | 클라 코드 상수 |
| ③ 도구 heartbeat | 클라 25s `tool_progress` → `bridge.heartbeat` | 안 끊음 — deadline만 연장 | `TOOL_TIMEOUT`/`TOOL_MAX_TIMEOUT` |

- ⚠ 동작에 영향을 주는 프레임워크 기본값은 **같은 값으로라도 명시한다**(`main.py` `uvicorn.run(..., ws_ping_interval=, ws_ping_timeout=)`, `/api/health`가
  실효값). ①의 uvicorn 기본값(20s/20s)이 코드에 없어 끊김 원인 후보에 오르지 못했다(2026-08-27).
- ⚠ ③이 흐른다고 안전하지 않다 — ③은 끊지 않으므로 ③이 도는 동안에도 ①이 끊는다.
- ⚠ **루프가 막히면 네트워크가 멀쩡해도 끊긴다.** PONG은 이벤트 루프에서 나가므로 정체는 모든 세션을 함께 죽인다.
  CLI 생성(`uv_spawn`)도 루프 스레드를 잡는다 — 동시에 시작한 턴들의 생성은 `spawn_gate`가 한 바퀴에 하나로 나눈다(`deepassist/CLAUDE.md` `spawn_gate.py`).
  추측하지 말고 `_loop_lag_monitor`(`DEEPASSIST_LOOP_LAG_*`) 실측 경고로 판단한다.
- 클라 쪽 짝 [`deepassist-vscode/CLAUDE.md`](../../deepassist-vscode/CLAUDE.md) "재연결 상태머신" · 전체 그림 [`docs/concepts/websocket-keepalive-layers.html`](../../docs/concepts/websocket-keepalive-layers.html) ·
  어느 계층이 끊었는지 [`docs/observability/disconnect-triage.html`](../../docs/observability/disconnect-triage.html) · 재개 기각 근거 [ADR-0007](../../docs/adr/0007-interrupt-over-resume.html).

## ⚠ 불변식: SDK 세션 id는 두 집합이다 — 합치지 말 것

| 집합 | 목적 | 규칙 |
|---|---|---|
| `sdk_session_id` (단수) | **다음 턴 `resume`** | 메인 세션 id **하나만**. 터미널 이후 관측된 id로 **갱신 금지** |
| `sdk_session_ids` (복수) | **트랜스크립트 회수**(`release()`) | 이 연결에서 **본 id를 전부** |

멀티턴 `resume`는 `orchestrator._build_options()`가 `session.sdk_session_id`를 주입하고 `_synthesize`도 같은 경로다. ⚠ 터미널 `ResultMessage` 이후 관측된
id는 서브에이전트 세션이라 갱신하면 **메인 대화가 끊긴다** — `Session.note_sdk_session()`의 잠금(`_sid_locked`)을 풀지 않는다. 회수 집합은 반대로 **누락이 손해**라 전부 모은다.

## ⚠ 불변식: 거절(`busy`)은 무응답으로 체감된다 — 이유와 다음 수를 함께 준다

`user_message`는 진행 중인 실행이 있으면 `busy`로 거절된다. 그 턴이 멈춰 있으면 사용자에게는 **"입력해도 반응이 없다"**다(2026-09-03).

- **문구에 경과 시간과 다음 수를 싣는다** — "이미 실행 중입니다 (N초 경과) — 중지 버튼을 누른 뒤 다시 보내세요".
- **거절할 때 WARNING을 남긴다.** 다시 보냈다는 것은 기다리다 지쳤다는 신호이고, 기본 로그 레벨이 WARNING이라 INFO는 사고 난 배포에서 안 보인다.
- ⚠ **스톨 워치독은 아직 없다.** 첫 SDK 메시지까지의 타임아웃이 없어 CLI가 멈추면 그 턴은 영원히 살아 있고, 남는 신호는 위 WARNING뿐이다.
  판정 절차: [`docs/observability/sdk-stream-broken.html`](../../docs/observability/sdk-stream-broken.html).
- **실행 중 추가 지시**(`user_steer`, 노브 `DEEPASSIST_STEER`)를 광고한 연결에서 `busy`는 구버전 클라 경로로만 남는다. handler가
  `session.active_steer`(실행 태스크 소유)에 넣고, 광고와 수신은 같은 판정값(`steer_supported()`)이며, 중지·리셋은 `_cancel_once` 직후 **동기로**
  채널을 닫는다(D14). 배선: [`deepassist/CLAUDE.md`](../CLAUDE.md) `steer.py`.
- **`not_running` 거절은 WARNING이다**(진단: `직전 턴 종료 통지 전송`=`session.turn_done` · `client_turn` · 실행 태스크 상태). 서버가 유휴인데 클라가 턴을 열어 둔 채 추가 지시를 보냈다는 것은
  `agent_complete`가 닿지 않았거나 그 턴이 실행되지 않았다는 신호이고, INFO로는 기본 로그 레벨(WARNING)에서 안 보인다(2026-11-27, 클라 `_closeLostTurn`의 짝). 고정 `tests/test_steer_handler.py`.
- **pong은 "이 연결에 실행 중인 턴이 있는가"를 싣는다**(`pong_payload`: `turn_running` = `run_task`가 살아 있다, `seq` 에코, v1.3.2). 클라가 턴을 열어 두고 `false`를 받으면 그 턴을 닫는다 —
  ⚠ **판정이 서버 사실이어야 하므로 `turn_running`의 정의를 바꾸지 않는다**(`run_task`가 끝나기 전에 `agent_complete`가 나가는 순서와 한 세트: `false`인 pong은 언제나 완료 통지 뒤에 도착한다,
  `tests/test_steer_handler.py::test_idle_pong_always_follows_the_completion_notice`). 필드는 추가만 — 구 클라는 무시한다.
- **턴을 받으면 접속 로거(`deepassist.ws.access`, INFO — 기본 레벨 WARNING에서도 남는다)에 한 줄**(`턴 수신`: 사번 · 세션 · client_turn · 프롬프트 **길이**, 본문 금지)과 연결 종료 때 요약 한 줄
  (`연결 종료`: 받은 턴 수 · 마지막 턴 종료 통지 전송 여부 · 종료 시 실행 중 턴)을 남긴다. "서버가 그 메시지를 받았는가"를 사후에 가리는 유일한 기록이다(2026-11-27 메시지 유실 재발).
- 오류 프레임(`MT.ERROR`) 표시는 클라 계약 — [`deepassist-vscode/CLAUDE.md`](../../deepassist-vscode/CLAUDE.md) "오류는 대화에 남긴다".

## ⚠ 불변식: 부가 정보는 핸드셰이크를 볼모로 잡지 않는다 (`session_init`)

`session_init`에는 LLM 설정 외에 클라 배포본 정보(`client_update`)가 실린다(ADR-0008 — 폴링 대신 핸드셰이크에 얹었다).

- **필드 추가만 한다.** 배포본이 없으면 키 자체를 넣지 않는다(구버전 확장은 모르는 필드를 무시한다).
- ⚠ **예외 하나 — `skills`는 언제나 싣는다**(꺼져 있어도 `[]`). 클라는 이 키의 부재로 구 서버를 알아본다(skills-ui.html §08).
- 기본 스킬 재스캔(`_refresh_skills_safely`)은 매니페스트 읽기와 **동시에**(`asyncio.gather`), 신원 게이트 뒤에서만. 카탈로그는 `WSHandler(…, skills)`로
  주입한다(`tests/test_server_load.py`).
- 내 스킬은 `config.user_skills`(+ `user_skill_limits`)로 광고한다. `skills_sync`는 연결의 동기화 태스크(`ws/skills_sync.UserSkills`)로 넘기고 곧바로 다음
  프레임으로 간다(inline이면 `tool_result`·heartbeat가 밀린다). **`_restore_stop`을 부르지 않는다.**
- **읽기는 `_read_manifest_safely()`로 한다** — `to_thread` + 시간 상한(`client_dist.MANIFEST_READ_TIMEOUT`) + 예외는 트레이스백 남기고 미게시 취급.
  배포 디렉토리 하나 때문에 접속이 막히면 안 된다. 우회가 아니다 — 원인은 WARNING으로 드러낸다.
- 접속한 확장 버전은 `workspace_metadata.client_version`으로 오고 `_log_client_version()`이 남긴다. **`min_version` 미달일 때만 WARNING**(정상 접속까지
  올리면 진짜 경고가 묻힌다).

## ⚠ 세션 기록 동기화·복원의 배선 (`transcript_sync.py` · `transcript_restore.py` · `registry.py`)

**동기화** — handler가 동기화를 거는 자리마다 이유가 있다. 옮기지 않는다.

- **예약은 `run_task` 완료 콜백**(`run()` 안이 아니다). 어느 경로든 aclose와 종합 쿼리까지 **실제로 끝난 뒤** 발화한다(`finish_turn()`에 걸면 CLI가
  아직 쓰는 파일을 읽는다). 세대(`epoch`)가 다르면 무시.
- **턴 도중 동기화는 그 턴의 `run_task`를 소유자로 기억한다**(`start_live(run_task)`). 세대는 새로고침·연결 종료만 가린다(중지한 턴의
  콜백이 다음 턴 시작 뒤에 오면 옛 번호로 commit했다, 2026-10-10).
- **새로고침(`session_reset`)은 `transcript_sync.reset()`** — 그 시점의 세션 id를 제외 목록에 넣는다(`sdk_session_ids`는 회수용이라 비우지 않으므로, 위 "두 집합").
- **busy 거절은 `client_turn`을 되돌려 준다**(있을 때만 — 구버전 클라에는 필드를 더하지 않는다).

서버는 `workspace_metadata.transcript.sync`(클라 광고)를 본 뒤에만 조각을 보낸다. 고정: `tests/test_transcript_handler.py`(배선 다섯 곳 음성 대조).

**복원(Phase 2)** — `sdk_transcript_restore_begin/chunk/end`를 handler가 받는다. 되돌리면 안 되는 것:

- ⚠ **복원은 수신 루프 밖의 연결 단위 작업이다**(`_RestoreJob`). 수신 루프는 조각·끝을 큐에 넣기만 한다 — 루프 안에서 퇴거를 기다리면 앱 ping·중지를 못 받고
  쌓인 조각이 pong까지 밀어 클라가 연결을 죽은 것으로 본다(2026-10-11). 큐 상한은 복원 상한의 두 배.
- **형식·상한 검사(`validate_begin`)는 퇴거보다 먼저** — 잘못된 요청 하나로 살아 있는 창을 닫으면 안 된다. 줄 검사는 계약상 잘못된 입력을 **모두**
  `invalid`로(홀로 선 surrogate·깊은 중첩이 다른 예외로 새어 수신 루프를 죽였다). 분류되지 않은 예외는 트레이스백 + `server_error`.
- **퇴거는 `SessionRegistry.evict()`를 거친다.** 옛 연결의 실행 태스크를 취소하고 4409로 닫은 뒤 **`detach()`까지 기다린다**(`TRANSCRIPT_EVICT_TIMEOUT`, 넘으면
  `busy`). 사번이 다르거나 없으면 `foreign`.
- ⚠ **퇴거 콜백은 핸들러 태스크를 직접 취소한다**(수신 루프 안일 때만). 닫기만 하면 half-open 상대는 핸드셰이크에 응답하지 않는다(실측 10초 → 0.5초).
  취소는 `evicted` 표시로 가려 전파하지 않고, 삼킨 뒤 3.11+에서는 `handler_task.uncancel()`로 취소 계수를 되돌린다(안 되돌리면 `finally`의
  `asyncio.wait`가 곧바로 다시 취소된다).
- ⚠ **같은 세션을 복원하려는 연결이 둘이면 나중 것이 이긴다.** 등록부가 복원 예약(`_pending`)을 쥐고 나중 요청이 앞의 요청도 퇴거한다(예약이 없으면 둘 다
  옛 연결의 퇴거를 기다리다 나중 쪽이 `exists`로 졌다). 복원 작업은 `finally`에서 예약을 푼다.
- **등록부 등록(`attach`)은 try 바로 앞**(`load.session_opened()` 옆) — 사이에 await가 있으면 거기서 던질 때 `detach`가 돌지 않는다.
- **`release()`는 다른 연결이 claim한 id를 건너뛴다**(`owned_by_other`). 소유자가 없는 id(서브에이전트 기록)는 종전대로 지운다 — "내 것만"으로 쓰면 서브에이전트
  기록이 남는다.
- 복원 중 `user_message`·`session_reset`이 오면 복원을 버리고 `interrupted` — 사용자 입력이 이긴다. ⚠ 단 **붙이기 단계(`finishing`)는 기다린다**
  (취소하면 `os.link` 결과가 회수되지 않는다). 이미 턴이 돌았거나 resume 대상이 있으면 `late`.
- 클라가 포기하면(`sdk_transcript_restore_abort`) 진행 중이면 멈추고, 이미 성공했으면 되돌린다(`transcript_sync.reset()` + `session.reset()`).
- 성공하면 `note_sdk_session` · `transcript_sync.seed(sid, size)` · `restored_interrupted`(중단 안내 1회). 그 뒤는 기존 resume 경로다. resume이
  "No conversation found"면 orchestrator가 `resume_not_found`로 분류하고 resume 대상을 비운다.

고정: `tests/test_transcript_restore.py`(가짜 WS 두 개로 재접속·퇴거·거절).

## 넘으면 안 되는 계약 (읽기만)

- `..protocol.MessageType` — 라우팅 분기의 근거. 필드·타입명 변경은 tools·orchestration·확장까지 파급.
- `..config.TOOL_TIMEOUT` / `TOOL_MAX_TIMEOUT` — `request()`의 deadline·절대 상한. `..config.WS_PING_INTERVAL` / `WS_PING_TIMEOUT` — 연결 수명(위 keepalive 불변식과 한 세트).
- `AsyncBridge` 공개 API(`request/resolve/heartbeat/send/send_soon/pending_ids/last_activity/wait_settled/close/is_closed`) — tools(`_delegate`)·
  orchestration(`_end_gate`·정산)·`skills_sync`가 의존.
- `..orchestrator.Orchestrator.finish_turn()` — 턴 종료 통지의 **유일한** 창구(멱등). handler의 `stop_request`/`session_reset`이 직접 호출.

## 자주 하는 작업

- **중단(stop/reset/연결종료) 경로 수정 → 위 "불변식: 사용자의 중단 조작" 3항목 재확인.** 세션 리소스를 새로 만들면 `Session.release()`에 회수를 더한다.
- 새 클라 메시지 타입 → `handler.py` 분기 + `protocol.MessageType` 상수(확장과 일치).
- 위임 왕복 타임아웃·heartbeat → `bridge.py`. 예외는 **반드시 재전파**. 서버 Python 3.10에서는 `asyncio.TimeoutError`가 `builtins.TimeoutError`와 별개
  클래스라 `request()`의 포기 통지(`tool_cancel`) 분기는 둘을 함께 잡는다.
- 접속 게이트(사번 없는 접속 거절) → `identity_rejection` + `WSHandler._reject`. **accept 뒤** `error` 프레임 → `close(4401)` 순서가 계약. 기준은 사번
  유무 하나 — 조회 실패로 거절을 넓히지 않는다. 노브 `config.REQUIRE_IDENTITY`.
- 접속 로그(`deepassist.ws.access`) → **신원 미보고** 접속만 같은 출처에서 30분에 한 줄(`access_log.py` `RepeatSuppressor`). ⚠ 사번 있는 접속에 억제를
  넓히지 않는다. 접속 한 줄(`_log_identity_line`)은 `session_init` 전송 **뒤**. `Session.identity`는 연결 수명 동안 불변이라 `reset()`에서 비우지 않는다.
- 구 메시지 `fetch_vllm_models`는 `fetch_models`와 같은 분기로 받는다 — 구버전 vsix 호환 경로이므로 상수(`MessageType.FETCH_VLLM_MODELS`)와 분기를 지우지 않는다.
- 관측성 → 로그는 `debug` 기본, 비정상 경로만 `warning`. 완료 후 지각 progress는 정상(스팸 금지).

## 검증

```bash
python -m pytest tests/test_bridge_roundtrip.py -q   # 브리지 계약
python -m py_compile deepassist/ws/*.py
```

`tests/test_bridge_roundtrip.py`가 **WebSocket 없이** 브리지를 구동한다(브리지가 WS에 요구하는 것은 `await send_json(dict)` 하나). cross-loop 완료는
**별도 스레드에 두 번째 루프를 실제로 띄워** 검증한다. 고정한 계약: cross-loop 완료·지각 결과 · heartbeat 절대 상한 클램프 · 취소(재전파+정리+통지) ·
close 시 대기자 깨우기 · `is_disconnect` 분류. 새 계약 추가법: [`docs/concepts/bridge-contract-testing.html`](../../docs/concepts/bridge-contract-testing.html).

- ⚠ `to_thread`를 매달아 두는 테스트는 스레드를 1초 안에 풀어 주고 시간은 핸드셰이크 시각으로 잰다 — `asyncio.run`은 종료 때 기본 executor 스레드를
  기다리므로 긴 sleep이 스위트 전체 대기 시간이 된다(`tests/test_client_version_log.py`·`tests/test_skills_handshake.py`).
- ⚠ WS 수신 루프·재연결 상태머신은 여전히 실측 영역이다([`docs/rev_history/2026-07-26_ws-bridge-observability.html`](../../docs/rev_history/2026-07-26_ws-bridge-observability.html)).
