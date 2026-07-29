# 트러블슈팅 — orchestration

> 도메인: `deepassist/orchestrator.py` · `prompts.py` — SDK `query()` 옵션 조립·메시지 번역
> (`_translate`)·시스템 프롬프트·서브에이전트 흐름제어. 작성법·양식은 [README](README.md).
> 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-07-29 | [원인 확정 — Agent는 기본 백그라운드, ack(0.0s)를 완료로 오인](#원인-확정--agent는-기본-백그라운드-ack00s를-완료로-오인) | 해결 (서브에이전트 기본 OFF) |
| 2026-07-29 | [“예고만 하고 종료”가 리비전마다 재발 — 관측 수단 부재](#예고만-하고-종료가-리비전마다-재발--관측-수단-부재) | 관측 반영, 원인 확정 대기 |
| 2026-07-29 | [중지 버튼을 눌러도 UI가 종료되지 않음 (agent_complete 미발송)](#중지-버튼을-눌러도-ui가-종료되지-않음-agent_complete-미발송) | 해결 |
| 2026-07-29 | [백그라운드 서브에이전트 오인 + 위임 왕복 강제 취소(CancelledError)](#백그라운드-서브에이전트-오인--위임-왕복-강제-취소cancellederror) | 해결 (P0~P3) |
| 2026-07-28 | [서브에이전트를 스폰하고 턴이 조기 종료됨](#서브에이전트를-스폰하고-턴이-조기-종료됨) | 해결·커밋 `b0c50a9` |
| 2026-07-26 | [모델 조기 `success` 종료 (GLM-5.2)](#모델-조기-success-종료-glm-52) | 관찰 — 서버 버그 아님, 후속 미반영 |

---

## 원인 확정 — Agent는 기본 백그라운드, ack(0.0s)를 완료로 오인
- **날짜** 2026-07-29 · **기준 커밋** `62647ac` · **상세 보고서** `docs/rev_history/2026-07-29_turn-lifecycle-and-multiclient.html` (§11)

### 결정적 증거 (사용자 로그)
```
ResultMessage 수신 (subtype=success, num_turns=10)
턴 종료 요약 — 위임도구 47회 · 서브에이전트 4개(done=4) · 수정파일 0개 · 응답 508자
서브에이전트 종료: general-purpose (id=call_82…a9, 0.0s, status=done)   ← 전부 0.0s
```
`done=4`(성공)인데 응답은 예고문 — **모순**이다. 그리고 **전부 0.0s**다. 실제 검토가 0초에
끝날 수는 없다. 0.0s로 오는 "성공"은 `"Agent … started in background"` **ack**뿐이다.

### 원인 — 내 P0-C 판정이 반대였다
`_begin_subagent`가 `background = bool(inp.get("run_in_background"))`로 판정했다.
**모델이 인자를 생략하면 `False`(동기)로 읽는데, SDK의 실제 기본값은 백그라운드다.**
그래서 ack를 완료(`done`)로 기록 → `active_agents`가 비어 턴 종료 → 모델은 "started"만 본
상태라 예고문을 씀. 2026-07-29 P0-C가 “고쳤다”고 한 그 버그가 **판정 방향이 뒤집힌 채 그대로
남아 있었다.** 그래서 리비전마다 같은 증상이 재발했다.

더 근본적으로: **백그라운드 스폰은 이 아키텍처와 맞지 않는다.** ack 이후 검토 결과가 모델
컨텍스트로 들어올 경로가 없고(연결 단위 Session, 연결 간 resume 없음), DeepAssist가 더 기다려도
없는 결과가 생기지 않는다. 프롬프트로 동기 실행을 요구한 P0-A도 실사용에서 지켜지지 않았다.

### 해결
- **`config.ALLOW_SUBAGENTS` 신설, 기본 OFF** — `Agent`/`Task`를 `disallowed_tools`에 넣어
  아예 못 쓰게 한다. 모델은 메인 루프에서 위임 도구로 직접 처리한다(실측: 한 턴 47회 정상).
- **판정을 요청 인자에서 관측 소요시간으로 교체** — `_SUBAGENT_ACK_SECONDS`(1.0s) 미만에
  돌아온 성공은 `background-ack`로 분류하고 **WARNING**. `done`으로 세지 않는다.
- `prompts.py`의 “병렬 서브에이전트” 절을 **“큰 작업 처리 방식”**으로 교체 — 서브에이전트가
  비활성임을 알리고, 미루지 말고 부분 결과 + 정직한 한계를 내라고 지시.
- `.env.sample`·루트 `CLAUDE.md` 확산 표 등재.

### 교훈 (재발 방지)
- **외부 도구의 기본값을 “인자 없으면 꺼짐”으로 가정하지 마라.** SDK Agent의 기본은 백그라운드다.
  요청 인자로 판정하면 생략 시 정반대로 읽는다 — **관측된 사실(소요시간·결과 내용)로 판정하라.**
- **0.0s 완료는 완료가 아니다.** 실제 작업에 걸리는 최소 시간을 아는 도구라면, 그보다 빠른 성공은
  ack나 no-op으로 의심하라. 이 지문을 2026-07-29 기록에 남겼는데도 코드는 인자로 판정했다.
- **아키텍처가 못 받는 기능은 끄는 게 맞다.** 턴을 넘겨 결과를 받을 수단이 없으면 백그라운드
  스폰은 어떤 흐름제어로도 구제할 수 없다. 프롬프트로 “하지 마라”는 신뢰할 수 없다 — 도구를 끈다.
- **내 직전 수정을 용의자 1순위로 올려라.** 네 번의 재발 중 두 번이 내가 넣은 안전망 때문이었다.

---

## “예고만 하고 종료”가 리비전마다 재발 — 관측 수단 부재
- **날짜** 2026-07-29 · **기준 커밋** `ca925c6` · **상태** 관측 강화 반영, 원인 확정은 실서버 로그 대기 · **상세 보고서** `docs/rev_history/2026-07-29_turn-lifecycle-and-multiclient.html` (§9)

### 증상
“병렬 에이전트를 수행하고 결과가 모이는 대로 종합 리뷰를 제공하겠다”고 말하고 턴 종료.
전송 버튼 활성. 서버 로그 마지막 줄은 `ResultMessage 수신 (subtype=success, num_turns=10)` 하나.
**이 증상 자체가 2026-07-26 이후 리비전마다 반복**됐다(GLM 조기 success → 서브에이전트 drain →
백그라운드 오인 → 이번).

### 원인 — 매번 “그럴듯한 서버측 원인”을 하나씩 고쳤을 뿐
가설 3종을 하니스로 각각 구동한 결과 **셋 모두 사용자가 본 것과 완전히 동일한 로그·UI 상태**로
끝났다. 즉 그 로그로는 원인을 가를 수 없었다:

| 가설 | 실제 내용 | 대응이 완전히 다름 |
|---|---|---|
| H1 | Agent를 아예 호출하지 않고 텍스트로만 예고 | 프롬프트 문제 |
| H2 | Agent 동기 스폰·정상 완료했는데 예고문으로 종료 | 순수 모델 행동 |
| H3 | Agent 호출이 **인자 오류로 실패** → 포기 | 도구/인자 문제(서버 잘못) |

`_end_gate`는 정상 동작했다 — `active_agents`도 `pending_ids`도 비어 있었으므로 종료가 맞다.
**진짜 결함은 흐름제어가 아니라 “모델이 이 턴에 무엇을 했는지”를 서버가 기록하지 않은 것**이다.
그래서 매 리비전마다 로그로 원인을 못 가르고, 추측으로 한 가지를 고치고, 증상은 다시 나타났다.

`status=error`로 끝난 서브에이전트도 `INFO`에 묻혀 있었다 — H3의 유일한 단서인데도.

### 해결 (관측)
- `Session.turn_tool_calls` / `turn_agents` 카운터 추가(`begin_turn`에서 리셋).
- `_end_subagent`: 실패는 **WARNING + 실패 본문**으로 승격(기존 INFO `status=error`는 눈에 안 띔).
- `Orchestrator._log_turn_summary()` — `finish_turn`이 턴마다 한 줄 요약:
  `위임도구 N회 · 서브에이전트 N개(done/error/incomplete) · 수정파일 N개 · 응답 N자`.
  **산출물이 하나도 없으면 WARNING**으로 올리고 원인 확인 지침을 함께 적는다.
- 이제 로그 한 줄로 H1(`서브에이전트 0개`) / H2(`done=N`) / H3(`error=N` + 실패 본문)가 갈린다.

### 남은 것
H3라면 **오늘 P0-A가 넣은 `run_in_background: false` 강제가 원인**이다(§11 미검증 인자를 프롬프트로
요구했다). 실서버 로그의 `서브에이전트 실패` 유무로 확정한 뒤 프롬프트를 되돌린다.

### 후속 신고 — "완료되어 결과가 출력됐는데 잠시 후 서브에이전트가 수행됨" → **원인 확정·수정**
전송 버튼이 **활성**이었다(= 턴이 실제로 종료됨). 원인은 **오늘 P0-C가 넣은 quiet 판정**이다.

`_end_gate`의 quiet 판정이 **위임 왕복 활동(`bridge.last_activity`)만** 봤다. 서브에이전트가 LLM
추론 중이면 도구를 부르지 않으므로 브리지는 조용하다 — 그런데 **SDK 스트림에는 그 에이전트의 진행
메시지가 계속 흐른다.** 살아있다는 증거가 있는데도 죽은 것으로 판정해 30초 만에 턴을 끝냈고,
그 뒤 에이전트가 깨어나 도구를 불렀다. LLM 한 턴이 30초를 넘는 것은 흔하므로 **상시 발생 조건**이다.
이것이 §9의 “예고만 하고 종료”와 **같은 뿌리**다 — 최종 응답이 예고문으로 굳는 이유가 이것이다.

수정 4곳:
1. **생존 근거에 스트림 활동 포함** — `idle = now - max(bridge.last_activity, last_msg_at)`.
   스트림 메시지든 위임 왕복이든 **하나라도** 있으면 살아있는 것으로 본다.
2. **`_SUBAGENT_QUIET_SECONDS` 30s → 180s** — 병리 케이스 안전망이므로 넉넉히.
3. **`aclose()` 실패를 삼키지 않는다** — `except Exception: pass`가 "SDK가 살아남았다"는 결정적
   신호를 지우고 있었다. WARNING으로 남긴다.
4. **턴 종료 후 위임 호출 차단** — 결과를 볼 사람이 없고 부수효과가 다음 턴에 섞인다.
   클라로 보내지 않고 오류로 되돌려 에이전트를 멈춘다.

검증: `quiet_gate.py` — 수정 전 예고문으로 조기 종료 → 수정 후 **실제 종합 결과**를 담고
턴 종료 후 도구 실행 0건. 회귀 부작용 17/17 · 동시 접속 20/20 · 감사 충족.

교훈 추가: **"조용하다"를 한 채널만 보고 판정하지 마라.** 브리지 침묵은 죽음이 아니라 사고 중일 수
있다. 생존 판정은 관측 가능한 **모든** 채널의 OR여야 한다.

---

### (참고) 신고 당시 세웠던 두 해석
해석이 **둘로 갈리고 하나는 정상**이라, 판별 계측을 먼저 추가했다.
- **A(정상)** 모델이 중간 요약을 `agent_text`로 흘린 뒤 계속 작업한다. 사용자는 그 텍스트를
  '결과'로 읽지만 **턴은 끝나지 않았다**. 프레임 순서가 `text → activity → request → activity →
  complete`로 재현된다. 이때 **전송 버튼은 비활성 상태**여야 한다.
- **B(이상)** 턴 종료(`agent_complete`) 후에도 SDK가 살아 도구를 부른다. `aclose()`는
  `finish_turn()`보다 **먼저** 실행되므로 이 경우 SDK가 aclose를 견뎠다는 뜻이고, 결과를 아무도
  보지 않는 작업이 사용자 PC에서 돈다.
- 계측: `_delegate`와 `_begin_subagent`가 `session.turn_done`이면 **⚠ WARNING**을 남긴다
  (동작은 무변경 — 기전을 모른 채 차단하면 정상 경로를 깬다).
- **판별**: 그 WARNING이 없으면 A(정상), 있으면 B. 사용자 관점 판별은 더 간단하다 —
  **결과가 보일 때 전송 버튼이 활성이었는지.**

### 교훈 (재발 방지)
- **증상이 반복되면 다음 수정 대상은 “원인”이 아니라 “원인을 가를 수단”이다.** 관측 없이 고치면
  그럴듯한 후보를 하나씩 소거하며 같은 신고를 계속 받는다 — 실제로 4번 반복했다.
- **턴이 끝날 때 그 턴이 무엇을 했는지 한 줄로 남겨라.** 사용자에게는 ‘완료’로 보이는 턴이므로
  서버 로그가 “빈 턴”이었음을 알 수 있는 유일한 창구다.
- **실패는 성공과 같은 로그 레벨에 두지 마라.** `status=error`가 INFO에 묻혀 결정적 단서가 사라졌다.
- **§11 미검증 인자를 프롬프트로 “반드시 넣어라”라고 강제하지 마라** — 도구 호출이 통째로 실패해
  모델이 포기하는 경로를 만든다. 유도하되 실패해도 진행되게 쓴다.

---

## 중지 버튼을 눌러도 UI가 종료되지 않음 (agent_complete 미발송)
- **날짜** 2026-07-29 · **기준 커밋** `05f11ba` · **교차** [ws-transport.md](ws-transport.md) · **상세 보고서** `docs/rev_history/2026-07-29_turn-lifecycle-and-multiclient.html`

### 증상
에이전트 실행 중 **중지** 버튼을 눌러도 즉시 종료되지 않았다. 서버는 취소를 수행했는데
UI는 계속 '실행 중'(전송 버튼 숨김·중지 버튼 active·입력창 disabled)에 머물렀다.

### 원인
**UI가 턴 종료로 인식하는 프레임은 `agent_complete` 하나뿐인데, 중지 경로가 그것을 보내지
않았다.** webview `handleAgentComplete()`만 `send-btn`/`stop-btn`/입력창 상태를 되돌리고,
`stop_request` 클릭 자체는 UI 상태를 바꾸지 않는다(서버 응답을 기다리는 설계).
그런데 `orchestrator.run()`의 취소 경로는 `status_update("중지됨")`만 보내고 `raise`해
`agent_complete`를 건너뛰었다. **오류 경로(`except Exception`)도 동일**하게 `error`만 보내고
`return`해 같은 증상을 만든다(webview에 `error` 케이스 자체가 없다).

두 번째 원인: 통지를 `run()` 안에서 보내면 **SDK 정리(`aclose`, 서브프로세스 종료)가 끝난
뒤에야** 나간다. 정리가 수 초 걸리면 그만큼 UI가 늦게 풀린다.

### 해결
- `Orchestrator.finish_turn(session, result_payload, *, stopped)` 신설 — **어떤 경로로 끝나든
  정확히 1회** 종료 통지(`session.turn_done` 멱등 플래그). 정상·중지·오류 경로가 모두 이걸 쓴다.
  `stopped=True`면 `status_update("중지됨")`도 함께, payload에 `stopped` 필드 추가.
- `WSHandler`의 `stop_request`/`session_reset`: `run_task.cancel()` 직후 **핸들러가 직접**
  `finish_turn()`을 호출한다 — SDK 정리를 기다리지 않으므로 체감 지연 0. 정리는 `retired`
  목록에서 뒤에서 진행되고, `run()`이 나중에 부르는 `finish_turn()`은 멱등이라 no-op.
- 중지된 실행이 정리 중이어도 다음 `user_message`가 "이미 실행 중입니다"로 막히지 않게
  `run_task=None`으로 내리고, 다음 메시지에서 `_drain_retired()`로 최대 10s만 회수한다
  (같은 세션에 SDK query가 겹치지 않게).

### 검증
하니스에서 `aclose`가 **8초** 걸리는 상황을 만들어도 `agent_complete` 도착 지연 **0.00s**.
중지·세션 초기화 모두 `status_update("중지됨")` + `tool_cancel` + `agent_complete` 수신.
앞선 P0~P3 하니스 6/6, 끊김 하니스 6케이스 회귀 없음.

### 교훈 (재발 방지)
- **턴 종료 통지는 모든 종료 경로에서 정확히 1회** — 정상·중지·오류·예외. 한 경로라도 빠지면
  UI는 영영 '실행 중'에 갇힌다. 종료 통지 지점을 여러 곳에 복제하지 말고 멱등 함수 하나로 모아라.
- **사용자 조작에 대한 응답은 정리 작업 뒤에 두지 마라.** 취소를 걸고 즉시 응답한 뒤, 무거운
  teardown은 뒤에서 진행한다(`retired`).
- UI가 어떤 프레임으로 상태를 되돌리는지 확인하고 고쳐라 — 서버가 "취소했다"고 로그를 남긴 것과
  사용자가 "종료됐다"고 인식하는 것은 다른 사건이다.

---

## 백그라운드 서브에이전트 오인 + 위임 왕복 강제 취소(CancelledError)
- **날짜** 2026-07-29 · **기준 커밋** `a620be0` · **교차** [ws-transport.md](ws-transport.md) · [vscode-client.md](vscode-client.md) · **상세 보고서** `docs/rev_history/2026-07-29_turn-lifecycle-and-multiclient.html`

### 증상
대규모 리뷰에서 모델이 병렬 서브에이전트 6개를 띄운 뒤 *"진행 중인 병렬 리뷰가 완료되는 대로
이어서 정리해 드리겠습니다"* 만 남기고 턴이 끝났다(전송 버튼 재활성화). 이어서 물어도 같은 식으로
또 끝났다. 서버 터미널:

```
INFO  bridge.request id=9744…33 종료: CancelledError:
WARN  bridge.resolve: 대기 없음 id=9744…33 pending=[] (타임아웃 후 지각 결과 또는 id 불일치)
```

id는 일치했다 — 즉 **id 불일치도 타임아웃도 아니고 서버가 스스로 왕복을 끊은 것**이다.
`b0c50a9`가 넣은 drain은 한 번도 발동하지 않았다.

### 원인 (두 겹)
1. **`active_agents`가 서브에이전트 생존의 지표가 아니었다.** SDK의 `Agent` 도구는 **기본이
   백그라운드 스폰**이라 ToolResult가 "started in background" 확인용으로 **즉시** 온다.
   `_translate`가 이걸 완료로 읽어 6개를 전부 `0.0s status=done`으로 마감 → `active_agents`가
   비어 drain 게이트가 무력화 → 즉시 `break`. (로그 지문: **서브에이전트가 전부 `0.0s done`**)
2. **턴 종료 게이트가 in-flight 위임 왕복을 보지 않았다.** `break` → `finally`의 `aclose()`가
   SDK task group을 무너뜨려 **실행 중이던 위임 도구 handler가 CancelledError로 사망**.
   `_delegate`는 `TimeoutError/ConnectionError`만 잡아 그대로 전파됐고, pending이 pop된 뒤
   클라가 보낸 진짜 결과는 주인을 잃었다. 서브에이전트가 없어도 재현된다.
   부수 피해: 클라가 **실제로 수행한 파일 수정**의 `side_effects`가 통째로 유실(수정 목록·diff 누락).

프롬프트는 "결과를 기다리는 척하고 끝내지 마라"를 금지했지만, 모델에게 **동기 실행 수단
(`run_in_background: false`)을 알려주지 않아** 지킬 방법이 없는 금지였다.

### 해결 (P0~P3)
- **P0-A `prompts.py`** — `Agent` 호출에 **`run_in_background: false` 필수**를 각인(+ 한 턴에 여러 개
  발행하면 동기여도 병렬로 돈다는 점 명시). SDK 재구현 금지 원칙대로 *옵션·프롬프트로 유도*.
- **P0-B `orchestrator.run`** — 종료 게이트 `_end_gate()`에 **`bridge.pending_ids`** 포함, 터미널
  ResultMessage 시 pending도 drain 대상, `aclose()` **전에** `bridge.wait_settled(60s)`로 정산.
  중지(stop) 시엔 유예 0 — 즉시 반응.
- **P0-C `_begin_subagent`/`_translate`** — `run_in_background`를 기록해 **백그라운드 스폰의
  ToolResult를 완료로 읽지 않는다**(`_note_background_ack`). 백그라운드만 남으면 왕복 무활동
  `_SUBAGENT_QUIET_SECONDS`(30s)로 판정해 `incomplete`로 정직하게 정리.
- **P1 취소 통지** — `protocol.TOOL_CANCEL` 신설. 서버가 왕복을 포기하면 클라가 실행을 중단.
- **P2 지각 결과 흡수** — `Session.absorb_late_result()`가 주인 없는 결과의 부수효과만 반영.
- **P3** — `ResultMessage`에는 `parent_tool_use_id`가 **없어** 기존 서브에이전트 귀속 가드가 사실상
  죽은 코드임을 명시하고, 실제 안전망이 `_end_gate`임을 코드/로그로 남김.

**drain 폴링 주의**: 게이트를 주기적으로 재평가해야 하는데 `wait_for(ait.__anext__(), t)`는 타임아웃
시 `__anext__`을 취소해 async generator를 **손상**시킨다(재진입 불가). `asyncio.ensure_future` +
`asyncio.wait`로 폴링하면 타임아웃이 나도 Task가 살아 있어 안전하다.

### 검증
`claude_agent_sdk` 스텁(“도구 handler는 query의 task group 자식, aclose 시 취소” 의미론 모사) +
실제 `Orchestrator`/`AsyncBridge`/`Session` 구동 하니스로 6/6 통과: 사용자 사례 재현→해소,
동기 대조군, 서브에이전트 없는 재현, 6개 병렬 동기 스폰, 정산 유예 초과(취소통지+흡수),
중지 즉시 반응(0.00s). `python -m py_compile` · `tsc --noEmit` 통과.

### 교훈 (재발 방지)
- **"서브에이전트가 끝났다"의 근거를 ToolResult 하나에 의존하지 마라** — 백그라운드 스폰에서는
  그게 *시작* 신호다. 스폰 인자(`run_in_background`)로 의미가 뒤집힌다.
- **턴 종료 판정에는 클라이언트가 하고 있는 일(`bridge.pending_ids`)을 반드시 포함하라.**
  서버가 아는 종료 신호만으로 끝내면 사용자 PC의 실제 작업을 잘라먹는다.
- **`aclose()`는 파괴적이다** — SDK task group teardown = 위임 도구 handler 취소. 닫기 전에 정산.
- **모델에게 금지만 시키고 수단을 안 주면 못 지킨다** — 금지 문구 옆에 항상 대안 인자를 적어라.
- `wait_for`로 async generator의 `__anext__`을 폴링하지 마라(취소=손상). `asyncio.wait`를 써라.

---

## 서브에이전트를 스폰하고 턴이 조기 종료됨
- **날짜** 2026-07-28 · **기준 커밋** `b0c50a9` · **상세 보고서** `docs/rev_history/2026-07-28_subagent-flow-control.html`

### 증상
대규모 작업(여러 폴더/파일을 훑는 온보딩 문서 작성 등)에서, 모델이 서브에이전트를 스폰한 뒤 그
결과를 최종 산출물에 반영하지 못하고 턴이 **먼저 끝나 버렸다**. UI는 "완료" + 전송 버튼 활성
상태가 되어, 실제로는 서브에이전트가 죽거나 버려진 채였다.

### 원인
두 겹의 문제:
1. **관측·통제 부재** — DeepAssist에 서브에이전트 메커니즘이 전무했다. SDK 내장 `Agent`(구 `Task`)
   도구는 `DISABLED_BUILTINS`(파일/셸 6종)에 없어 끄지도, `allowed_tools`에 넣어 허용·관측하지도
   않은 채 방치돼 있었다.
2. **터미널 ResultMessage에서 즉시 종료** — SDK(v2.1.198+)는 서브에이전트를 **기본 백그라운드**로
   돌려, 최종 `ResultMessage`가 서브에이전트 종료 **전에** 먼저 나올 수 있다. 그런데 `run()`은 그
   `ResultMessage`를 보면 곧장 `break` + `aclose()`로 SDK 서브프로세스를 닫아, 실행 중이던
   서브에이전트를 죽였다. (모델이 "결과를 기다리겠다"고 **텍스트로만** 말하고 미뤄 둔 것도 겹쳤다.)

### 해결
원칙: **DeepAssist는 서브에이전트를 정의·통제하지 않는다**(`agents=` 미지정 — 무엇을·몇 개·어떻게
스폰할지는 SDK/모델이 결정). 역할은 **흐름제어**뿐이다.
- `orchestrator._build_options`: `Agent`/`Task`를 **상시 사전승인**(두 이름 모두 — v2.1.63에서
  `Task`→`Agent` 개명). 스폰 결정은 SDK/모델에 위임하되 관측 대상으로 삼는다.
- `run()` **drain 루프**: 터미널 `ResultMessage`를 봐도 `session.active_agents`가 비어 있을 때만
  즉시 종료하고, 남은 서브에이전트가 있으면 **끝날 때까지 종료(`AGENT_COMPLETE`)를 미룬다**. 유한
  예산 `_DRAIN_BUDGET_SECONDS`(1800s)로 "종료를 영영 보고 안 하는" 병리 케이스의 영구 freeze 방어.
- `_translate()` 라이프사이클 감지: 메인 세션의 `Agent` `ToolUseBlock`=시작 →
  `ToolResultBlock`(`tool_use_id` 매칭)=종료. `parent_tool_use_id`가 있는 메시지는 서브에이전트
  내부 산출이라 메인 답변으로 흘리지 않고 **진행 신호(`AGENT_ACTIVITY`)로만** 노출.
- `ws/session.py`: 턴 단위 `active_agents` 상태 + `begin_turn()`에서 clear(이전 턴 잔여 격리).
- `prompts.py`: 병렬 서브에이전트 사용법 + **"결과를 기다리는 척 문구만 남기고 끝내지 말라"** 각인.
- 클라(`0.1.1→0.1.3`): `AGENT_ACTIVITY` 배선 + 실행 중 에이전트 **라이브 패널**(로스터·초 타이머).

### 교훈 (재발 방지)
- **SDK가 이미 하는 일(서브에이전트 스폰·종료 판정)을 재구현·강제하지 마라** — 옵션(허용 도구)으로
  유도하고 **흐름만 제어**한다(관측 + 미완 drain).
- **터미널 `ResultMessage` = 턴 종료로 곧장 단정하지 마라** — 백그라운드 서브에이전트가 남아 있으면
  종료 신호(그 `Agent` 도구의 `ToolResult`)는 나중에 온다. `active_agents`가 빌 때만 종료.
- drain 같은 무한 대기 경로엔 **항상 유한 예산**을 둔다(종료 미보고 병리 케이스의 freeze 방어).
- `Agent`/`Task`처럼 **SDK 버전에 따라 개명되는 도구명은 두 이름을 모두** 사전승인·감시한다.
- 서브에이전트 활동은 메인 답변과 분리해 노출한다 — `parent_tool_use_id`로 귀속을 가른다.

---

## 모델 조기 `success` 종료 (GLM-5.2)
- **날짜** 2026-07-26 · **관련** ws-bridge 관측성 작업 중 분리 관찰 · **교차** [ws-transport.md](ws-transport.md)

### 증상
일부 모델(GLM-5.2)에서 실제 작업이 남았는데도 턴이 이르게 `success` `ResultMessage`로 끝나
UI가 "완료"로 전환되는 현상.

### 원인
**서버(브리지/오케스트레이터) 버그가 아니다.** 모델이 종료 신호를 조기에 낸 것 — 즉 SDK/모델
행동 이슈. DeepAssist는 SDK가 하는 일을 재구현하지 않으므로(중복 제어 금지), 스트림을 가로채
강제 종료를 막는 대신 **옵션·프롬프트로 유도**하는 것이 원칙.

### 해결
현 시점 미반영(권고 P0~P4 보류). 흐름제어 측 방어는 이후 서브에이전트 drain 작업(`b0c50a9`,
상세 `docs/rev_history/2026-07-28_subagent-flow-control.html`)에서 "터미널 ResultMessage 후에도
남은 서브에이전트가 있으면 종료를 미룬다"로 일부 보강됨.

### 교훈 (재발 방지)
- 조기 종료를 봤을 때 **먼저 서버/모델 책임을 가른다** — 브리지 왕복 로그(`DEEPASSIST_BRIDGE_DIAG`)로
  위임이 정상 완료됐는지 확인. 위임이 멀쩡하면 모델 종료 행동 쪽이다.
- SDK가 이미 하는 종료 판정을 **서버에서 흉내내 강제하지 마라** — 프롬프트(`prompts.py`)로
  "미완 작업을 남기고 끝내지 말라"를 각인하는 방향으로 유도한다.
