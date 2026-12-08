# 모듈: ws-transport (`deepassist/ws/`)

> 규칙만 적는다. 근거는 모듈 머리말·docstring, 사고 경위는 [`memory/trouble_shootings/ws-transport.md`](../../memory/trouble_shootings/ws-transport.md),
> 지도는 [`docs/module-map.md`](../../docs/module-map.md), 파급은 루트 [`CLAUDE.md`](../../CLAUDE.md) 확산 표.

## 책임

WebSocket 연결 1개의 수명주기 · 메시지 라우팅 · 위임 왕복 브리지.
`handler.py`(`WSHandler` 수신 루프 · 종료 정리) · `bridge.py`(`AsyncBridge` — 고치기 전에 [`docs/concepts/async-bridge-roundtrip.html`](../../docs/concepts/async-bridge-roundtrip.html)) ·
`session.py`(`Session` 연결 상태 · `release()`) · `registry.py`(`SessionRegistry` 세션 id 소유 · 퇴거) · `skills_sync.py`(`UserSkills`) · `access_log.py`(`RepeatSuppressor`).

## ⚠ 불변식: 사용자의 중단 조작 (반드시 지킬 것)

> **"종료"(`stop_request`)·"재연결"(연결 종료)은 어떠한 오류도 없이 즉시 중단되어야 한다. "종료"는 그 턴의, "재연결"은 그 세션의 리소스를 회수한다.**

- ⚠ **실행 태스크는 한 번만 취소한다**(`_cancel_once` — 중지·새로고침·퇴거·`finally` 공통). 두 번째 취소는 `run()`의 aclose를 건너뛰어 CLI가 남는다.
  `finally`를 "남은 태스크 모두 취소"로 되돌리지 않는다. 고정 `tests/test_handler_cancel_once.py`.
- **① 오류 없이** — 절단성 예외는 `bridge.is_disconnect()`로 분류해 `info` 한 줄, **미분류 예외는 `logger.exception` 유지.** 취소한 태스크·Future의 예외는
  회수하고, `asyncio.shield`한 Future는 대기를 그만둘 때 직접 `cancel()`한다.
- **② 즉시** — 취소를 걸고 곧바로 `orchestrator.finish_turn()`. SDK teardown은 `retired`에서. **유휴 상태의 `stop_request`는 no-op**(가짜 `agent_complete` 금지).
- **③ 리소스 회수** — 아래 표. 세션 리소스를 새로 만들면 `Session.release()`에 회수를 더한다.

| 조작 | 회수 대상 | 담당 |
|---|---|---|
| 공통 | 진행 중 위임 왕복(`bridge.pending_ids`) | `request()` 취소 → pending pop |
| 공통 | 살아 있는 서브에이전트(`active_agents`) | `finish_turn()`이 `incomplete`로 flush |
| 공통 | SDK 제너레이터·서브프로세스 | `run()`의 `finally` `aclose()` |
| 종료 | 클라 PC의 도구 · 턴 상태 | 서버 `tool_cancel` · `finish_turn()` 1회 |
| 재연결 | 클라 PC의 도구 | 클라가 스스로 `toolExecutor.cancelAll()` |
| 재연결 | 세션 기록 동기화 | `session.transcript_sync.close()` — `release()` **전에** |
| 재연결 | 트랜스크립트 + 부산물 디렉토리 · `.restore-<연결id>.part` · 그 세션 id의 CLI MCP 로그 | `Session.release()`(파일과 디렉토리는 한 쌍 · 로그는 맨 끝에 `app.state`의 `LogReclaimer`에 맡긴다 — 서버에 스레드 하나 · 구간은 `[연결 시작, 연결 종료]` · 예외를 내지 않는다. 루프 · 기본 executor · 연결마다 스레드 금지, `tests/test_cli_cache.py`) |
| 재연결 | 내 스킬 세션 사본 | `UserSkills.release(skills_settled)` — `release()` 다음 |
| 재연결 | 세션 id 소유 등록 | `registry.detach()` — `finally`의 **맨 끝**(앞당기면 새 연결이 복원한 파일을 지운다). 정리 제한 시간을 넘기면 남은 실행 태스크가 끝날 때 `release()` 다음에(`_release_when_done`) |
| 기동 | 죽은 인스턴스가 남긴 CLI · 잔여 기록 · MCP 로그 | 인스턴스 잠금을 쥔 쪽이 `reap_orphan_clis` → `sweep_mcp_logs` → `sweep_orphans` 순서로 |

**회수 경계** — 넘지도 모자라지도 말 것.

- **`AGENT_CWD`는 모든 세션이 공유한다. 절대 지우지 않는다.** 세션 상태는 `<CLAUDE_CONFIG_DIR>/projects/<cwd 슬러그>/`에 있다.
- 회수 대상은 **서버가 만든 것**뿐이다. 클라 워크스페이스의 파일은 되돌리지 않는다(`absorb_late_result`로 보고만).
- `release()`는 **CLI가 실제로 끝난 뒤에만**, 제한 시간 안에 안 끝나면 끝날 때까지 미루고 **`detach`도 함께 미룬다**(먼저 풀면 새 연결의 복원이 퇴거 대기 없이 옛 기록에 부딪혀 `exists`로 지고, 아무도 회수하지 않는다 — `tests/test_transcript_restore.py`). "실행 태스크 종료 = CLI 종료"는 `orchestrator._sdk_query`가
  성립시킨다 — 공개 `query()`를 직접 부르지 않는다.
- `finally`는 실행 태스크와 `retired`를 **한 예산**(`_RUN_TASK_CLEANUP_SECONDS`)으로 기다린다. 내 스킬 동기화 태스크는 **취소하지 않고** 같은 대기에
  더한다(`to_thread`는 취소돼도 쓴다). 판정 `skills_settled`는 `settled`와 따로.
- 트랜스크립트는 **세션 id(uuid)로 찾아 지운다**(슬러그 규칙은 §11 미검증). 스풀 `rmtree`의 안전장치 세 겹(uuid 형식 · 심볼릭 링크 제외 ·
  `realpath`가 `projects/` 아래)과 `prune_agent_cwd()`의 두 겹을 유지한다. 애매하면 지우지 않는다.
- `release()`는 다른 연결이 claim한 id를 건너뛰고(`owned_by_other`) 소유자 없는 id(서브에이전트 기록)는 지운다.
- `_tool_call_seq` · `open_tool_calls`는 `begin_turn`에서 비우지 않는다(지각 결과가 다음 턴에 온다). 마감은 `finish_turn`.
- ⚠ 기동 정리는 `AGENT_CWD`의 uuid 세션을 주인과 무관하게 지우고 거기서 도는 SDK CLI를 끝낸다 — 거기서 손으로 `claude`를 돌리지 않는다.
  준비가 끝나기 전에는 세션을 만들지 않는다: `handle()`이 신원 게이트 뒤 `self.startup`(`app.state.startup_ready` ← `main._prepare_instance`)을
  기다린다. 대기 노브 `DEEPASSIST_INSTANCE_LOCK_WAIT`.

고정 `tests/test_session_release.py`(스풀 세 겹 · `release()`) · `test_transcript_restore.py`(`owned_by_other` · `.part`) · 실측 `tools/harness/server_stability.py`. `prune_agent_cwd`는 테스트가 없다.

## ⚠ 불변식: keepalive는 3계층 — 가장 촘촘한 것이 끊고, 끊기면 턴이 죽는다

연결이 끊기면 실행 태스크가 취소돼 **그 턴은 회수할 수 없다.** 계층 하나만 조여서는 증상이 사라지지 않는다.

| | 보내는 쪽 | 끊는 주체 | 노브 |
|---|---|---|---|
| ① 프로토콜 PING | uvicorn | **서버**(PONG 미도착) | `config.WS_PING_INTERVAL/TIMEOUT` |
| ② 앱 ping/pong | 클라 `ws-client.ts` → `MT.PING` | **클라**(half-open 판정) | 클라 코드 상수 |
| ③ 도구 heartbeat | 클라 `tool_progress` → `bridge.heartbeat` | 안 끊음(deadline 연장) | `TOOL_TIMEOUT`/`TOOL_MAX_TIMEOUT` |

- ⚠ 프레임워크 기본값도 **명시한다**(`main.py` `uvicorn.run(ws_ping_interval=, ws_ping_timeout=)`, 실효값은 `/api/health`).
- ⚠ ③이 흘러도 ①이 끊는다. **루프가 막히면 망이 멀쩡해도 모든 세션이 끊긴다** — `_loop_lag_monitor`(`DEEPASSIST_LOOP_LAG_*`) 경고로 판단한다(WARNING은 최악값을
  갱신할 때만, 그 밖의 임계 초과는 INFO — 재발 빈도는 로그 레벨을 INFO로 내려서 본다).
- ⚠ **앱 ping/pong 필드는 한 세트**: `ping.seq` → `pong.seq` · `pong.turn_running`(`protocol.py` ↔ `handler.py` `pong_payload` ↔ `ws-client.ts`). 필드는
  추가만, 없으면 클라는 "모름". `turn_running` = `run_task`가 살아 있다 — **정의를 바꾸지 않는다**(클라가 잃은 턴을 시간이 아니라 이 값으로 판정하고,
  `false`인 pong은 언제나 `agent_complete` 뒤에 온다). 고정 `tests/test_steer_handler.py` ↔ 클라 `test/ws-turn-probe.test.js` · `lost-turn-e2e.test.js`.
- 클라 짝 [`deepassist-vscode/CLAUDE.md`](../../deepassist-vscode/CLAUDE.md) "재연결 상태머신" · [`docs/concepts/websocket-keepalive-layers.html`](../../docs/concepts/websocket-keepalive-layers.html) ·
  끊은 계층 판별 [`docs/observability/disconnect-triage.html`](../../docs/observability/disconnect-triage.html) · 재개 기각 [ADR-0007](../../docs/adr/0007-interrupt-over-resume.html).

## ⚠ 불변식: SDK 세션 id는 두 집합이다 — 합치지 말 것

| 집합 | 목적 | 규칙 |
|---|---|---|
| `sdk_session_id` | 다음 턴 `resume` | 메인 세션 id **하나만**. 터미널 이후 관측된 id(서브에이전트)로 **갱신 금지** — `note_sdk_session()`의 `_sid_locked`를 풀지 않는다 |
| `sdk_session_ids` | 트랜스크립트 회수 | 이 연결에서 **본 id 전부**(누락이 손해). 새로고침에도 비우지 않는다. 새 대화의 id는 CLI 보고 전에 미리 넣는다(`reserve_sdk_session`) |

## ⚠ 불변식: 거절(`busy`)은 무응답으로 체감된다 — 이유와 다음 수를 함께 준다

- `busy` 문구에 **경과 시간과 다음 수**(중지 후 재전송)를 싣고 **WARNING**을 남긴다(기본 로그 레벨에서 보여야 한다).
- ⚠ **스톨 워치독은 없다** — CLI가 멈추면 신호는 이 WARNING뿐. 판정 [`docs/observability/sdk-stream-broken.html`](../../docs/observability/sdk-stream-broken.html).
- 추가 지시(`user_steer`)를 광고한 연결에서 `busy`는 구버전 클라 경로다. 광고와 수신은 같은 판정값(`steer_supported()`), 중지·리셋은 `_cancel_once` 직후
  **동기로** 채널을 닫는다 → [`deepassist/CLAUDE.md`](../CLAUDE.md) `steer.py`.
- **`not_running` 거절도 WARNING**(`turn_done` · `client_turn` · 실행 태스크 상태) — `agent_complete`가 닿지 않았다는 신호다(클라 `_closeLostTurn`의 짝).
- 접속 로거(`deepassist.ws.access`, INFO)에 연결이 끝날 때 **`연결 종료`** 요약 한 줄(받은 턴 수 · 마지막 턴 종료 통지 · 종료 시 실행 중 턴, 본문 금지)을 남긴다 —
  "서버가 그 메시지를 받았는가"의 유일한 기록. 턴마다 남기던 `턴 수신` 줄은 2026-12-02에 뺐다(연결 중 확인은 `/api/health`의 `load.turns_total`).
- `MT.ERROR` 표시는 클라 계약 → [`deepassist-vscode/CLAUDE.md`](../../deepassist-vscode/CLAUDE.md) "오류는 대화에 남긴다".

## ⚠ 불변식: 부가 정보는 핸드셰이크를 볼모로 잡지 않는다 (`session_init` 규칙)

- **필드는 추가만.** 없는 것은 키를 넣지 않는다(미게시 `client_update`, ADR-0008). ⚠ 예외 — **`skills`는 언제나 싣는다**(`[]`라도. 클라가 키 부재로 구 서버를 안다).
- 매니페스트는 **`_read_manifest_safely()`로만**(`to_thread` + `client_dist.MANIFEST_READ_TIMEOUT`, 예외는 트레이스백 + 미게시 취급). 기본 스킬 재스캔
  (`_refresh_skills_safely`)은 그와 `asyncio.gather`로, 신원 게이트 뒤에서만. 카탈로그는 `WSHandler(…, skills)`로 주입.
- `skills_sync`는 연결의 동기화 태스크로 넘기고 곧바로 다음 프레임으로(inline 금지). **`_restore_stop`을 부르지 않는다.** 광고는 `config.user_skills` · `user_skill_limits`.
- 확장 버전 로그(`_log_client_version`)는 **`min_version` 미달일 때만 WARNING.**

고정 `tests/test_client_version_log.py` · `test_skills_handshake.py` · `test_skills_sync_handler.py` · `test_server_load.py`.

## ⚠ 불변식: 접속 신원은 관측 라벨이다 — 사번 없는 접속만 거절한다

- 조회·파싱은 클라(`util/identity.ts`), 서버는 헤더 6개를 로그로만. **한 세트**: 헤더 이름(`_IDENTITY_HEADERS` ↔ 클라 `setIdentity` — 대조 테스트가
  없어 손으로 맞춘다) · 값 인코딩(클라 `encodeURIComponent` ↔ `unquote`) · 사유 길이 상한(`_IDENTITY_DETAIL_MAX_LEN` ↔ 클라 `identity.ts` `MAX_DETAIL_LEN`, `tests/test_client_identity.py`) · 거절 close **4401**
  (`tests/test_identity_gate.py`). `_IDENTITY_MAX_LEN` · `_IDENTITY_IP_MAX_LEN`은 서버 단독 상한이다.
- 거절(`identity_rejection` → `WSHandler._reject`)은 **accept 뒤** `error` 프레임 → `close(4401)`. 기준은 사번 유무 하나(조회 실패로 넓히지 않는다).
  노브 `config.REQUIRE_IDENTITY`.
- 로그 억제(`RepeatSuppressor`)는 **신원 미보고** 접속에만(고정 `tests/test_access_log_repeat.py`). 접속 한 줄(`_log_identity_line`)은 `session_init` 전송 **뒤**.
  `Session.identity`는 `reset()`에서 비우지 않는다(이 둘은 테스트가 없다).

## ⚠ 세션 기록 동기화·복원의 배선 (`transcript_sync.py` · `transcript_restore.py` · `registry.py`)

모듈 규칙은 [`deepassist/CLAUDE.md`](../CLAUDE.md), 설계는 [`docs/design/client-owned-transcript.html`](../../docs/design/client-owned-transcript.html), 클라 짝은
`deepassist-vscode/CLAUDE.md` "세션 기록은 클라가 보존한다". **한 세트**: 퇴거 close **4409**(`registry.EVICT_CLOSE_CODE` ↔ 클라 `EVICTED_CLOSE_CODE`) ·
`sdk_transcript_*` 필드(추가만).

**동기화** — 거는 자리를 옮기지 않는다. 고정 `tests/test_transcript_handler.py`.

- 예약은 **`run_task` 완료 콜백**(`run()` 안도 `finish_turn()`도 아니다 — CLI가 쓰기를 끝낸 뒤). 세대(`epoch`)가 다르면 무시.
- 턴 도중 동기화는 소유 턴을 기억한다(`start_live(run_task)`). 새로고침은 `transcript_sync.reset()`(그 시점 세션 id를 제외 목록에).
- busy 거절은 `client_turn`을 되돌려 준다(있을 때만). 조각은 클라 광고(`workspace_metadata.transcript.sync`)를 본 뒤에만 보낸다.

**복원** — 되돌리면 안 되는 것. 고정 `tests/test_transcript_restore.py`.

- ⚠ **수신 루프 밖의 연결 단위 작업**(`_RestoreJob`)이다. 수신 루프는 프레임을 큐에 넣기만 한다(루프 안에서 퇴거를 기다리면 ping·중지를 못 받는다).
- `validate_begin`은 **퇴거보다 먼저.** 잘못된 줄은 **모두** `invalid`, 미분류 예외는 트레이스백 + `server_error`.
- 퇴거는 **`SessionRegistry.evict()`** — 옛 연결을 취소 · 4409로 닫고 `detach()`까지 기다린다(`TRANSCRIPT_EVICT_TIMEOUT` 초과 `busy`, 사번이 다르면 `foreign`).
  콜백은 핸들러 태스크를 **직접 취소**하고(half-open 상대는 close에 응답하지 않는다) `evicted` 표시로 가린 뒤 3.11+에서 `uncancel()`한다.
- 같은 세션의 복원 요청이 둘이면 **나중 것이 이긴다**(등록부 `_pending`, 작업의 `finally`가 푼다). `attach`는 try 바로 앞 — 사이에 await 금지.
- 복원 중 `user_message`·`session_reset`이 오면 `interrupted`(사용자 입력이 이긴다). ⚠ **붙이기 단계(`finishing`)는 기다린다.** 이미 턴이 돌았으면 `late`.
- `sdk_transcript_restore_abort`는 진행 중이면 멈추고 성공했으면 되돌린다(`transcript_sync.reset()` + `session.reset()`).
- 성공하면 `note_sdk_session` · `transcript_sync.seed(sid, size)` · `restored_interrupted`. resume 실패("No conversation found")는 orchestrator의 `resume_not_found`.

## 넘으면 안 되는 계약 (읽기만)

- `..protocol.MessageType` — 필드·타입명 변경은 tools·orchestration·확장까지 파급. 새 클라 메시지 = `handler.py` 분기 + 상수(확장과 일치).
- `..config.TOOL_TIMEOUT`/`TOOL_MAX_TIMEOUT` · `WS_PING_*` · `WS_MAX_SIZE`(클라 결과 상한과 한 세트 → `tools/CLAUDE.md` "관측").
- `AsyncBridge` 공개 API(`request/resolve/heartbeat/send/send_soon/pending_ids/last_activity/wait_settled/close/is_closed`) — tools · orchestration · `skills_sync`가 의존.
- `Orchestrator.finish_turn()` — 턴 종료 통지의 **유일한** 창구(멱등).

## 자주 하는 작업

- 중단 경로(stop/reset/연결 종료) 수정 → 위 "사용자의 중단 조작" 재확인.
- `bridge.py`의 예외는 **반드시 재전파.** Python 3.10은 `asyncio.TimeoutError` ≠ `builtins.TimeoutError`라 `request()`의 `tool_cancel` 분기는 둘을 함께 잡는다.
- 구 메시지 `fetch_vllm_models`는 `fetch_models`와 같은 분기다(구버전 vsix 호환 — 지우지 않는다).
- 로그는 `debug` 기본, 비정상 경로만 `warning`. 완료 후 지각 progress는 정상이다.

## 검증

```bash
python -m pytest tests/test_bridge_roundtrip.py -q   # WebSocket 없이 브리지 계약(cross-loop는 실제 두 번째 루프)
python -m py_compile deepassist/ws/*.py
```

- 새 브리지 계약 → [`docs/concepts/bridge-contract-testing.html`](../../docs/concepts/bridge-contract-testing.html). `to_thread`를 매다는 테스트는 스레드를 1초 안에 푼다.
- ⚠ 수신 루프·재연결 상태머신은 실측 영역이다([`docs/rev_history/2026-07-26_ws-bridge-observability.html`](../../docs/rev_history/2026-07-26_ws-bridge-observability.html)).
