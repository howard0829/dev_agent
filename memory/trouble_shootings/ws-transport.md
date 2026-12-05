# 트러블슈팅 — ws-transport

> 도메인: `deepassist/ws/` — 연결 수명주기·메시지 라우팅·위임 왕복 브리지(`AsyncBridge`).
> 작성법·양식은 [README](README.md). 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-12-05 | [CLI 보고 전에 끊긴 대화의 기록 · 실행마다 쌓이는 MCP 로그가 서버에 남았다](#cli-보고-전에-끊긴-대화의-기록--실행마다-쌓이는-mcp-로그가-서버에-남았다) | 해결·`1.4.5` · 실서버 재현 + 음성 대조 |
| 2026-11-28 | [동시 턴 54개가 같은 순간 시작되면 이벤트 루프가 1.5초 멈춘다 — 한 루프 바퀴 안에서 CLI 생성(`uv_spawn`)이 연달아 돈다](#동시-턴-54개가-같은-순간-시작되면-이벤트-루프가-15초-멈춘다--한-루프-바퀴-안에서-cli-생성uv_spawn이-연달아-돈다) | 해결 · `spawn_gate` · 수정 전후 54연결 정체 1/2 → 0/3 · ping p95 ~680 → ~175ms |
| 2026-11-17 | [복원 상한을 넘은 대화는 재연결한 뒤에야 복원 불가를 알았다 — 이미지가 기록을 빨리 키운다](#복원-상한을-넘은-대화는-재연결한-뒤에야-복원-불가를-알았다--이미지가-기록을-빨리-키운다) | 해결(서버) · 80% 안내 · 실제 VSCode · 음성 대조 |
| 2026-11-17 | [작업 도중 서버가 끊기고 복구가 돌았다 — 16MiB를 넘는 도구 결과 프레임을 서버가 1009로 닫았다](#작업-도중-서버가-끊기고-복구가-돌았다--16mib를-넘는-도구-결과-프레임을-서버가-1009로-닫았다) | 해결·클라 `1.2.12` · 실서버 하네스 재현 · ⚠ 신고된 운영 사례가 이 원인인지는 미확인 |
| 2026-11-04 | [LLM 첫 토큰 전에 중지·끊긴 대화의 기록이 서버에 남았다 — init의 세션 id를 읽지 않았다](#llm-첫-토큰-전에-중지끊긴-대화의-기록이-서버에-남았다--init의-세션-id를-읽지-않았다) | 해결 · 실서버 하네스 잔류 jsonl 2~5개 → 0 + 음성 대조 |
| 2026-11-04 | [JSON이 아닌 프레임 하나가 연결을 끝냈다 — 진행 중인 턴까지 취소](#json이-아닌-프레임-하나가-연결을-끝냈다--진행-중인-턴까지-취소) | 해결 · 실서버 하네스 + 음성 대조 |
| 2026-10-23 | [서버를 재시작하면 서브에이전트가 돌던 대화가 복원되지 않았다 — 고아 CLI의 기록 부활(SIGKILL)과 인스턴스 겹침(SIGTERM)](#서버를-재시작하면-서브에이전트가-돌던-대화가-복원되지-않았다--고아-cli의-기록-부활sigkill과-인스턴스-겹침sigterm) | 해결·`f5b831c`·`b0a3072` · 복원 SIGKILL 1/4 → 4/4 · SIGTERM 0/3 → 3/3 (macOS 종단) · ⚠ Ubuntu 종단 실측 남음 |
| 2026-10-11 | [중지·퇴거가 취소한 실행 태스크를 연결 종료가 다시 취소해 CLI가 남았다 — 취소는 한 번만](#중지퇴거가-취소한-실행-태스크를-연결-종료가-다시-취소해-cli가-남았다--취소는-한-번만) | 해결·`1.0.37` · 실서버 고아 CLI 수 실측 + 음성 대조 |
| 2026-10-11 | [세션 기록 복원의 퇴거가 half-open 옛 연결에서 busy로 실패하고, 기다리는 동안 수신 루프가 멈췄다](#세션-기록-복원의-퇴거가-half-open-옛-연결에서-busy로-실패하고-기다리는-동안-수신-루프가-멈췄다) | 해결·클라 `1.0.33` · ⚠ 실제 SDK aclose 낀 운영 실측 남음 |
| 2026-09-28 | [신원 미보고 접속이 서버 로그를 도배한다 — 차단인 줄 알았지만 차단은 없고, 클라가 영원히 두드렸다](#신원-미보고-접속이-서버-로그를-도배한다--차단인-줄-알았지만-차단은-없고-클라가-영원히-두드렸다) | 해결·클라 `1.0.29` |
| 2026-08-27 | [연결이 끊기면 턴이 죽는데 UI는 계속 돈다 — keepalive 계층이 셋인 줄 몰랐다](#연결이-끊기면-턴이-죽는데-ui는-계속-돈다--keepalive-계층이-셋인-줄-몰랐다) | 해결·클라 `1.0.1` · ⚠ 실제 HCP 망 미실측 |
| 2026-08-16 | [취소 처리 중에는 `await send()`가 끝까지 가지 못한다 — 통지가 조용히 증발](#취소-처리-중에는-await-send가-끝까지-가지-못한다--통지가-조용히-증발) | 해결 (`send_soon` 공개) |
| 2026-08-07 | 세션 부산물 절반만 회수 — `<세션id>/`(스풀) 무기한 누적 (본문: [tools.md](tools.md#cli가-서버에-spool한-도구-결과를-read하면-실패--서버-경로를-클라에-위임)) | 해결 (`Session.spool_dirs()`) |
| 2026-07-29 | [세션별 cwd가 대화 트랜스크립트를 영구 누적시킴 (L-3 전제 오류)](#세션별-cwd가-대화-트랜스크립트를-영구-누적시킴-l-3-전제-오류) | 해결 |
| 2026-07-29 | [중지·재연결 시 터미널에 오류 트레이스백](#중지재연결-시-터미널에-오류-트레이스백) | 해결 |
| 2026-07-29 | 위임 왕복 강제 취소 → 주인 없는 `tool_result` (본문: [orchestration.md](orchestration.md#백그라운드-서브에이전트-오인--위임-왕복-강제-취소cancellederror)) | 해결 (P0~P3) |
| 2026-07-26 | [WS 위임 브리지 관측성 강화](#ws-위임-브리지-관측성-강화) | 반영·커밋 `300184c` |

---

## CLI 보고 전에 끊긴 대화의 기록 · 실행마다 쌓이는 MCP 로그가 서버에 남았다
- **날짜** 2026-12-05 · **기준 커밋** `a208551` · 메모리 누수 점검 중 발견(실제 서버 · SDK/CLI · 가짜 LLM)

### 증상 · 원인 · 해결
1. 턴 시작 직후 끊긴 연결의 세션 기록(프롬프트 원문)이 다음 기동까지 남음(60회 중 6~11회) — CLI가 id를 보고(init)하기 전이라 `release()`가 회수할 id를 몰랐다 → 새 대화의 id를 서버가 정해 `session_id`로 넘기고 회수 대상에 먼저 올린다(`Session.reserve_sdk_session`). 2026-11-04 항목(init 뒤)의 남은 틈이다.
2. CLI가 도구를 쓴 실행마다 `mcp-logs-*/*.jsonl`을 남기고, 우리 설정에서는 30일 정리가 돌지 않음(40일 전 파일 잔존) → 연결 종료 때 그 세션 id의 것 · 기동 때 이 서버 슬러그의 전부를 지운다(`cli_cache.py`). 연결 종료의 회수는 전용 스레드에서 한 번에 하나 — 루프에서 돌리면 동시 끊김 30개 · 로그 3000개에 루프 1.5초 정지(리뷰), 기본 executor에 넣으면 `to_thread`가 밀린다.

### 실측
- 1: 수정 전 6 · 7 · 11/60 → 0/60 ×3. 2: 연결 10개 종료 뒤 0개(유지 중인 연결의 1개만 남음) · 재기동이 심은 5개를 지움.
- 400회 혼합 부하(턴 · 도중 끊김 · 중지): RSS 평탄 · fd 12 · CLI 0 · 남은 `Session` 0. `server_stability` 70/70.

### 교훈
- "본 id로 회수"는 보기 전에 끊기면 빈다. 회수 키는 시작 전에 정한다.
- 외부 도구가 남기는 파일은 그 도구의 정리를 믿기 전에 실제로 지워지는지 잰다.

## 동시 턴 54개가 같은 순간 시작되면 이벤트 루프가 1.5초 멈춘다 — 한 루프 바퀴 안에서 CLI 생성(`uv_spawn`)이 연달아 돈다
- **날짜** 2026-11-28 · **기준 커밋** `cbedd02`(진단 `1dceb22`) · 수정 `deepassist/spawn_gate.py` · 하네스 `tools/harness/multi_tab_concurrency.py`(`--strace` · `--stall-trace`) · `loop_stall_probe.py`

### 증상
다중 탭 동시 접속 실측(4코어 Linux, 실제 서버 · SDK 0.2.174 · 가짜 LLM)에서 54연결(사용자 8 × 탭 6 + 두 창 3+3)이 같은 순간 턴을 시작하면 `이벤트 루프 정체 1.4~2.0s` WARNING이 한 번 나고
그 구간 앱 ping p95가 0.7~1.1초(최대 2초)다 — **11회 중 11회.** 기능 판정은 모두 통과하고 끊긴 연결은 없다(uvicorn PING 20s · 클라 판정 45s보다 짧다). 22연결에서는 없다(6회, p95 26ms).

### 원인(확정)
SDK가 CLI를 띄우는 `anyio.open_process`는 uvloop에서 libuv `uv_spawn`이고, `uv_spawn`은 **루프 스레드에서** fork한 뒤 자식이 exec할 때까지 상태 파이프를 읽으며 기다린다.
동시에 준비된 턴 수십 개가 **한 루프 바퀴 안에서 연달아** 이 생성을 하므로(epoll로 한 번도 돌아가지 않고 36~51회), 생성 1회의 막힘이 그대로 더해진다 —
CPU가 한가하면 1회 6ms(중앙, 최대 10ms)지만 CLI 수십 개가 함께 기동해 CPU가 포화하면 중앙 26ms · 최대 183ms로 늘어 1.4~2.2초가 된다.

### 판별
- **메인 스레드 strace**(`--strace`, -f 없음): 가장 긴 루프 한 바퀴(`epoll_pwait` 사이) 2.23초 = fork 51회 · 상태 파이프 `read(fd, "", 4)=0` 51회 합 0.76s(1회 최대 68ms) ·
  `socketpair` 153 · `pipe2` 102 · `ioctl` 663 · `close` 357 — 전부 생성 절차다. 같은 실행에서 fork가 든 바퀴의 fork 1회당 막힘: 중앙 25.6ms · p95 87ms · 최대 183ms.
  대조(1+1+1연결, CPU 한가): 중앙 6.4ms · 최대 10.3ms.
- **스택 표본**(`--stall-trace`)과 strace를 함께: 3.8초 바퀴의 표본 122개가 모두 `subprocess_cli.connect` → `anyio.open_process` 안 · 메인 스레드 CPU 0.13s · 실행 대기열 1.75s ·
  호출 안 2.2s(exec 대기 read 0.86s) — 파이썬이 바쁜 것이 아니라 생성과 CPU를 기다렸다.
- **개입 실험**(인과): 하네스 래퍼에서만 생성을 한 번에 하나씩, 생성 사이에 루프가 한 바퀴 돌게 했다(`STALL_PROBE_SPAWN_ONE_PER_TICK=1` — 제품 코드 무변경).
  정체 경고 2/2 → **0/2** · 부하 구간 ping p95 745 · 793ms → **191 · 186ms** · 재시작 구간 394 · 494ms → **114 · 106ms** · 판정 294/297 → **297/297**(교대 실행 A·B·A·B).
- 배제한 것: SDK 버전 확인 프로세스(`claude -v`, 턴마다 1회) — 꺼도 정체가 같았다(2회). 파이썬 CPU · GIL 대기 — 정체 구간 메인 스레드 CPU 0.1s, `futex`는 짧다.
- 부차(1초 미만): fork가 없는 0.5~0.9초 바퀴는 WS 송신 압축(`permessage_deflate.encode`, 클라가 협상)이 루프에서 돈 것이다. 경고 임계 아래이고 이번 원인과 별개다.

### 수정 — CLI 생성 게이트(`deepassist/spawn_gate.py`)
- `SpawnGate`(`app.state` 소유 → `WSHandler` → `Session.spawn_gate`)가 transport의 `connect`를 감싸 **생성을 하나씩, 생성 뒤 한 틱 있다가 다음 차례로** 넘긴다(잠금을 `call_later`로 푼다 —
  `connect()` 안에서 `await`로 양보하면 그 자리의 취소가 띄운 CLI를 남긴다: SDK는 `connect()`를 정리 블록 밖에서 부른다).
- **세 경로가 모두 지난다**: 추가 지시 켬(`steer.build_tap_transport`) · 꺼짐 · `_synthesize`(둘은 SDK에 맡기던 transport를 `spawn_gate.plain_transport`로 우리가 만든다).
  우리가 만드는 transport는 SDK가 만들 때와 같은 옵션 조정(`_configure_can_use_tool`)을 거친다 — 이 과정에서 **추가 지시 켬 경로가 날 옵션으로 transport를 만들어 승인 콜백이 있는 턴의
  CLI에 `--permission-prompt-tool stdio`가 빠지던 기존 결함**도 드러나 함께 맞췄다(승인 도구는 기본 꺼짐이라 기본 동작은 같다).
- SDK 버전 확인(`claude -v`)을 끈다(`config._skip_sdk_version_probe`) — `connect()` 안에서 출력을 최대 2초 기다리므로 켜 두면 그 기다림까지 게이트 안에서 직렬화된다. SDK · CLI는 정확히 고정이다.

### 검증(수정 전후, 같은 하네스 · 교대 실행, 54연결)
| | 정체 경고 | 부하 구간 ping p95 | 재시작 구간 ping p95 | 첫 동시 턴 첫 글자 p50 | 판정 |
|---|---|---|---|---|---|
| 수정 전 ×2 | 1/2(1.84s · 다른 1회는 1초 미만 정체, ping 최대 852ms) | 447 · 904ms | 439 · 386ms | 13.66 · 13.29s | 296 · 295/298 |
| 수정 후 ×3 | **0/3** | **152 · 175 · 201ms** | **92 · 108 · 118ms** | **13.13 · 12.04 · 11.74s** | **298/298 ×3** |

- 메인 스레드 strace(수정 후): fork가 든 루프 바퀴 153개 전부 **바퀴당 fork 1회**(최대 0.248s) — 수정 전 "한 바퀴에 fork 51회 · 2.23s"가 사라졌다.
- 턴 시작 지연(걱정했던 비용)은 없다 — 버전 확인 프로세스가 빠져 조금 빨라졌다.
- `tests/test_spawn_gate.py`: 동기로 막는 가짜 생성 12개 — 게이트 없으면 루프 멈춤 ≈ 합(파일 안 음성 대조), 있으면 생성 1회 크기 · 세 경로 배선(배선을 지우면 3건 실패) ·
  옵션 조정(실물 SDK 하위 프로세스, 조정을 빼면 실패).
- 남은 것: fork 없는 0.2~0.4s 바퀴(WS 송신 압축 `permessage_deflate` 등) — 경고 임계 아래 · 별개 원인. 4코어 하네스 머신에는 구동기 8개가 함께 돈다(운영 서버에서는 생성 1회 막힘이 작을 수 있다).

### 같은 실측에서 나온 하네스의 함정(제품 결함 아님)
구동기가 webview 대신 `user_message`를 넣으면서 webview의 전송 규칙(`session_ready` · 복원 중 아님)을 보지 않았다 → 기록에서 연 새 탭이 `session_init` 전에 보내 서버가 복원을 `late`로 거절하고
그 대화의 맥락이 초기화됐다(부하 중 3/3). 실제 webview는 이 틈에 보내지 않는다(`main.js` `send()`). 구동기가 마지막 `connection_state`를 보게 고친 뒤 0/4.
**교훈: 화면 대신 보내는 하네스는 화면이 지키는 전송 규칙까지 흉내 내야 한다 — 아니면 하네스가 만든 실패를 제품 결함으로 쫓는다.**
**교훈 2: "기다렸다"는 표본만으로는 무엇을 기다렸는지 모른다 — 메인 스레드의 시스템 호출을 시각과 함께 남기고(strace -p), 루프 바퀴(`epoll_pwait` 사이)로 묶어 본다. 그다음 개입으로 인과를 닫는다.**

## 복원 상한을 넘은 대화는 재연결한 뒤에야 복원 불가를 알았다 — 이미지가 기록을 빨리 키운다
- **날짜** 2026-11-17 · **기준 커밋** `8c8d9c5+` · 파일 `deepassist/transcript_sync.py`(`_note_restore_budget` · `client_restores`) · `config.py`(`TRANSCRIPT_RESTORE_WARN_PERCENT`)

### 증상
이미지 입력 실검증에서 이미지 한 장이 세션 기록을 0.4~1.3MB 키우는 것을 쟀다(3장 턴 = 1.76MB). 복원 상한(32MB)을 넘은 대화는 commit에서 `restorable=false`가
되지만 사용자에게는 아무 표시가 없고, 재연결 · 서버 재기동 뒤 복원이 실패하고서야 "새 대화로 처리합니다"를 본다.

### 원인
연결이 끝나면 서버의 대화는 회수되고(`Session.release`) 이어가는 길은 클라가 올리는 복원뿐인데, 상한 판정 결과를 사용자에게 미리 알리는 경로가 없었다.

### 해결
턴 종료 commit 뒤 메인 기록(`restorable`과 같은 확인된 오프셋)이 상한의 `DEEPASSIST_TRANSCRIPT_RESTORE_WARN_PERCENT`%(기본 80) 이상이면 `status_update` 한 줄,
상한을 넘으면 한 줄 더 — 대화마다 각 1회. 서버(노브 · SDK)와 클라(`workspace_metadata.transcript.restore`)가 모두 복원을 광고하는 연결에서만. 클라 변경 없음
(끝난 턴 뒤의 `status_update`도 화면 사본에 남는다, `transcript-buffer.ts` `push`).

### 검증
`tests/test_transcript_sync.py`(기준 도달 1회 · 초과 1회 · 반복 없음 · 복원이 불가능한 네 경우 무음 · 턴 도중 무음) + 음성 대조 · 실제 VSCode H(상한 2.1MB로
낮춰 이미지 3장 턴 뒤 83% 안내 · 큰 이미지를 더 읽어 "넘었습니다" · 넘은 뒤에도 그 연결의 대화는 이어짐).
⚠ 복원한 대화는 새 연결에서 같은 안내를 한 번 더 받는다(상태가 연결 단위 — 의도).

### 교훈 (재발 방지)
- "나중에 실패할 것"이 지금 확정되면(크기는 줄지 않는다) 그때 알린다 — 실패 시점의 안내는 이미 늦다.

---

## 작업 도중 서버가 끊기고 복구가 돌았다 — 16MiB를 넘는 도구 결과 프레임을 서버가 1009로 닫았다
- **날짜** 2026-11-17 · SDK 0.2.173 · CLI 2.1.309
- 관련: `config.WS_MAX_SIZE` · 클라 `src/util/tool-result-cap.ts` · `extension.ts`의 `tool_request` 처리부 · `tools/harness/server_stability.py`(`overflow`)

### 증상
"작업 도중 컨텍스트 한도를 넘으면 서버가 종료되고 복구 기능이 돈다"는 신고. 복구(재접속 · 세션 기록 복원 · 자동 이어가기)는 **연결이 끊겨야** 돈다 —
오류로 끝난 턴에는 돌지 않는다. 그래서 먼저 "초과가 연결을 끊는가"를 쟀다.

### 원인
**컨텍스트 초과 자체는 서버도 연결도 죽이지 않는다.** 실서버(실제 SDK·CLI, 가짜 LLM)에서 세 경우를 쟀다 — 도구를 돈 뒤의 초과 400 · 큰 응답이 쌓인
뒤의 초과(압축 실패 포함) · 서브에이전트의 400. 셋 다 오류 카드와 `agent_complete`로 끝났고 같은 연결의 다음 턴이 돌았다.

연결을 끊는 것은 **WS 수신 상한(16MiB)을 넘는 `tool_result` 프레임**이었다. uvicorn이 그 프레임을 받는 즉시 1009로 닫고, 서버는 연결이 끊기면 그 턴을
취소한다(`agent_complete` 없음). 서버 프로세스는 산다. 실측: 16.4MB 프레임은 정상, 21MB부터 close 1009.
그런 프레임이 생기는 이유는 도구 출력의 상한이 전부 줄·건수 기준이기 때문이다. 5MB를 넘는 파일의 `read`는 500줄을 **줄 길이와 무관하게** 돌려준다 —
한 줄이 몇 MB인 파일(minified · lock · 한 줄짜리 JSON · 긴 줄의 로그)이면 수십 MB가 된다. 큰 파일을 읽는 작업은 컨텍스트도 함께 채우므로 사용자에게는
"한도를 넘을 때쯤 끊긴다"로 보일 수 있다. 이어 받은 턴이 같은 파일을 다시 읽으면 같은 자리에서 또 끊긴다.

### 해결
확장이 `tool_result`를 보내기 직전에 출력을 4MiB에서 자르고, 잘렸다는 사실과 다음 수(범위 인자)를 본문에 적는다(`capToolResult`). 서버는 그 프레임을
받기 전에 닫히므로 서버 쪽에서 막을 자리가 없다 — 구버전 확장은 여전히 끊긴다(상한을 올리는 것은 완화다). 하네스에 `overflow` 시나리오를 더해
초과 400(연결 유지) · 4MiB(정상) · 17MiB(1009)를 고정했다. 음성 대조: 클라 `test/tool-result-cap.test.js`가 자르지 않은 프레임이 16MiB를 넘는 것을 함께 단언한다.

⚠ **미확인.** 신고된 운영 사례의 서버 로그를 보지 못했다. 이 원인이 맞다면 그 시각 서버 로그에 `도구 출력이 크다` WARNING 없이
`도구 위임 실패 ← Read: connection_closed`와 uvicorn의 `connection closed`가 남고, 확장 로그에 close 코드 1009가 남는다. 다르면 다른 원인이다 —
`docs/observability/disconnect-triage.html`의 순서로 가른다(프로토콜 PING 시간 초과 · 클라 half-open 판정 · 루프 정체 경고).

### 교훈 (재발 방지)
- **"끊겼다"와 "오류로 끝났다"는 다른 사건이다.** 복구가 돌았다면 끊긴 것이다 — 오류 문구가 아니라 close 코드부터 본다.
- 줄·건수 상한은 바이트를 막지 못한다. 전송 경계에는 바이트 상한을 따로 둔다(서버 상한과 한 세트 — 루트 `CLAUDE.md` 확산 표).
- 프레임워크가 닫는 연결은 앱 로그에 이유가 남지 않는다. 1009는 uvicorn이 앱 코드에 닿기 전에 닫는다.


> **2026-07-29 교차 메모** — `bridge`가 이 이슈로 얻은 것: `last_activity`(무활동 판정),
> `wait_settled()`(aclose 전 정산), `_send_soon()`(취소 컨텍스트에서도 `tool_cancel` 통지),
> 취소 id 기억으로 **"취소된 요청의 지각 결과" vs "id 불일치"를 구분**하는 로그, 그리고
> `Session.absorb_late_result()`로의 지각 결과 부수효과 흡수(`handler.py`가 `resolve()` 실패 시 호출).
> 이전 문구 *"타임아웃 후 지각 결과 또는 id 불일치"* 는 **취소를 타임아웃으로 오도**했다 —
> 관측 문구도 원인 분류의 일부다.

---

## LLM 첫 토큰 전에 중지·끊긴 대화의 기록이 서버에 남았다 — init의 세션 id를 읽지 않았다
- **날짜** 2026-11-04 · SDK 0.2.174 · CLI 2.1.310
- 관련: `orchestrator._translate` · `Session.note_sdk_session` · `Session.release` · `tests/test_init_session_id.py` · `tools/harness/server_stability.py`

### 증상
실서버 안정성 하네스(`server_stability.py` — 실제 SDK·CLI, 가짜 LLM)에서 **LLM 응답을 기다리는 중에** 중지하거나 소켓을 끊으면,
연결이 끝난 뒤에도 `~/.claude/projects/<cwd 슬러그>/<uuid>.jsonl`이 남았다(중지 1 · 끊김 2 · 접속 반복 2개). 남은 파일에는 사용자 프롬프트
원문과 CLI 요청 본문 전체(`api-request-blob` — 시스템 프롬프트 포함)가 들어 있었다. 도구 대기·스트리밍 도중의 중지·끊김은 회수됐다.
"회수 보류" WARNING도 없었다 — `release()`는 돌았는데 그 id를 몰랐다.

### 원인
`_translate()`는 세션 id를 `getattr(msg, "session_id")`로만 읽었다. SDK `SystemMessage`(init)에는 그 속성이 없고 **`data["session_id"]`에만 있다**.
그래서 회수 집합(`sdk_session_ids`)은 첫 `StreamEvent`가 와야 채워졌다. CLI는 init 직후 첫 요청을 보내면서 기록 파일을 쓰므로, 첫 토큰 전에 끊긴 턴의
파일은 주인을 잃었다. 운영에서는 vLLM 큐가 길어 첫 토큰이 늦을수록, 사용자가 "생각 중"에 중지·재연결할수록 쌓인다(기동 `sweep_orphans`만이 지운다).

### 해결
init의 `data.session_id`도 읽는다. resume 대상이 비어 있으면 그 id로 채우고(뒤따르는 메시지가 같은 id로 확정하는 종전 결과와 같다), 이미 있으면
회수 집합에만 넣는다. 실서버 하네스 재실측에서 중지·끊김·접속 반복 시나리오의 잔류 jsonl 0. 음성 대조: 수정 전 코드에서 `tests/test_init_session_id.py` 3개 실패.

### 교훈 (재발 방지)
- SDK 메시지 필드는 **클래스마다 위치가 다르다**(속성 vs `data`) — `getattr` 한 줄로 모든 메시지를 덮었다고 믿지 말 것(§11).
- 단일 클라·정상 턴 테스트는 이것을 못 잡는다. 회수 계약은 **"언제 끊겨도"**로 잰다 — 도구 대기 · 스트리밍 · LLM 정체 세 지점(`server_stability.py` `stop`·`disconnect`).

## JSON이 아닌 프레임 하나가 연결을 끝냈다 — 진행 중인 턴까지 취소
- **날짜** 2026-11-04
- 관련: `WSHandler.handle` 수신 루프 · `protocol.decode` · `tests/test_malformed_frames.py`

### 증상
실서버 하네스가 잘못된 프레임(JSON이 아닌 텍스트 · 배열 · 비dict payload)을 보내자 서버 로그에 `WS 핸들러 오류: Expecting value` 트레이스백이 남고
연결이 끝났다. 클라는 close 프레임도 받지 못했다("no close frame received or sent"). 그 연결의 진행 중인 턴은 취소되고 세션은 회수됐다.

### 원인
수신 루프가 `receive_json()`·`decode()`를 예외 처리 없이 불렀다. 프레임 하나의 `JSONDecodeError`·`AttributeError`가 `handle()`의 `except Exception`으로
새어 `finally`(턴 취소·회수)로 갔다. 남의 세션에는 영향이 없다 — 그 연결 하나의 문제다.

### 해결
`receive_json()`의 `ValueError`(JSONDecodeError)·`KeyError`(바이너리 프레임)와 type 없는 값은 WARNING 한 줄로 버리고 다음 프레임으로 간다.
`decode()`는 어떤 입력에도 `(str, dict)`를 돌려준다. 모르는 type은 종전대로 조용히 무시(하위 호환). 음성 대조: 수정 전 코드에서 테스트 8개 실패.

### 교훈 (재발 방지)
- 연결 수명을 끝내는 예외는 **연결이 끝났다는 사실**(`is_disconnect`)뿐이어야 한다. 입력 한 줄의 결함은 그 줄만 버린다 — 버린 사실은 로그에 남긴다.

## 서버를 재시작하면 서브에이전트가 돌던 대화가 복원되지 않았다 — 고아 CLI의 기록 부활(SIGKILL)과 인스턴스 겹침(SIGTERM)
- **날짜** 2026-10-23(발견) · 2026-10-26(해결) · **커밋** `f5b831c`(고아 CLI 회수) · `b0a3072`(잠금 대기) · SDK 0.2.173 · CLI 2.1.309
- 관련: `transcript_restore.reap_orphan_clis` · `prepare_at_startup` · `main._prepare_instance` · `WSHandler`의 `startup` · `tests/test_orphan_cli_reap.py` · `tests/test_instance_lock_wait.py`

### 증상
백그라운드 서브에이전트가 도는 중에 서버를 재시작하면, 재접속한 클라의 복원이 `exists`로 거절되고 맥락 초기화 카드가 떴다.
복원 성공은 SIGKILL 1/4, SIGTERM 0/3이었다. 서브에이전트 없는 턴과 소켓만 끊긴 경우는 성공했다. `start.sh`의 재시작은 `kill -9`다.

### 원인 — 둘이다
- **SIGKILL** — 서버가 죽어도 SDK가 띄운 CLI는 init에 입양돼 살아남는다. 남은 서브에이전트를 수십 초 더 돌리면서, 새 인스턴스의 기동 정리
  (`sweep_orphans`)가 지운 세션 기록을 정리 **뒤에** 다시 썼다. 고아가 정리보다 먼저 끝난 회차만 성공했다.
- **SIGTERM** — uvicorn은 듣기 소켓부터 닫고 턴을 정리한다. 그 사이 뜬 새 인스턴스는 옛 인스턴스가 쥔 잠금을 못 얻어 정리를 건너뛰었고,
  복원은 옛 인스턴스가 아직 소유한 파일에 막혔다(5/5 잠금 실패). 처음 기록한 "잠금을 일찍 놓는다"는 틀린 가설이었다.

### 해결
- **고아 CLI 회수**(`reap_orphan_clis`) — 잠금을 쥔 인스턴스가 정리 **앞에서** 이 `AGENT_CWD`의 남의 SDK CLI를 끝낸다(SIGTERM → 3초 → SIGKILL, 종료 확인 뒤 정리).
  키는 같은 사용자 · 명령줄의 `--output-format`/`--input-format stream-json` · cwd == `AGENT_CWD` · 이 프로세스와 그 자식 제외. PDEATHSIG 래퍼(방향 A)는 Linux 전용이고 SDK의 CLI 탐색을 우회해 택하지 않았다.
- **잠금 대기**(`DEEPASSIST_INSTANCE_LOCK_WAIT`, 기본 30초, `0`이면 종전) — 옛 인스턴스가 턴 정리 뒤 잠금을 놓을 때까지 기다린다. 포트를 닫아 두면
  클라 자동 재연결(3회, 약 7초)이 먼저 멈추므로, 준비는 lifespan 밖 태스크로 돌리고 접속은 받되 `session_init` 전에 준비 신호를 기다린다.
  상한까지 못 얻으면 종전대로 정리를 건너뛴다. `/api/health`에 `instance_ready`.
- **검증** — 단위 9건(음성 대조 포함, macOS · Linux 컨테이너). 종단(macOS, Claude Sonnet, 서브에이전트 4개 실행 중) SIGKILL 4/4+2/2 · SIGTERM 3/3(대기 3.2~3.6초) · 소켓 끊김 1/1,
  모두 이어가기 완료 + done 4/4 · 잔여 CLI 0 · 서버 파일 0.
- **남은 것** — Ubuntu 실서버 종단 실측. 옛 인스턴스 정리가 30초를 넘기면 종전 증상이 남는다(기동 로그 "인스턴스 잠금 획득 — N초"로 확인).
  같은 `AGENT_CWD`를 공유하는 오설정 인스턴스는 기동마다 그만큼 접속이 늦어진다.

### 교훈
- 고아 프로세스는 테스트와 로그 어디에도 오류로 나타나지 않는다. "기동 정리 2개 삭제" 로그는 정상으로 보였다.
- 서버 재시작 시험은 **서브에이전트가 도는 중**에, **SIGKILL과 SIGTERM 둘 다**로 한다. 종료 신호에 따라 원인이 달랐다.
- 가설은 로그로 확인한 뒤에 적는다 — SIGTERM 쪽 첫 가설은 기동 로그 한 줄("잠금을 얻지 못해")로 바로 반증됐다.

---

## 중지·퇴거가 취소한 실행 태스크를 연결 종료가 다시 취소해 CLI가 남았다 — 취소는 한 번만
- **날짜** 2026-10-11 · **기준 커밋** `c93e1ec` · 세션 기록 Phase 0~4 서버 리뷰에서 발견(사용자 신고 없음)
- 관련: `deepassist/ws/handler.py` `handle()`의 `_cancel_once` · `orchestrator.run()`의 `finally` · `tests/test_handler_cancel_once.py`

### 증상
- 턴 실행 중에 같은 사번의 다른 연결이 그 대화를 복원하면(퇴거 4409), 서버의 자식 CLI 수가 퇴거마다 하나씩 늘었다.
- 중지 버튼 직후 연결이 끊기면(재연결 버튼) 같은 일이 났다 — 이것은 세션 기록 작업 전부터 있었다.
- 남은 CLI는 서버가 끝날 때까지 산다. 서버 종료 때 stdin EOF를 받고 "interrupted" 도구 결과를 쓴 뒤 LLM을 한 번 더 부르고,
  `release()`가 지운 세션 기록 파일을 다시 만든다. 실측: 퇴거 3회 → 고아 [1, 2, 3] · 종료 뒤 세션 파일 3개,
  중지 직후 끊김 4회 → [1, 2, 3, 4] · 4개.

### 원인
실행 태스크를 **두 번** 취소했다. 중지·퇴거가 한 번 취소하면 `run()`은 `finally`에서 위임 정산과 SDK `aclose()`를 기다린다.
그 사이 연결이 끝나면 `handle()`의 `finally`가 "끝나지 않은 태스크"를 모두 다시 취소했고, 두 번째 CancelledError가 그 대기
자리에 떨어졌다. CancelledError는 `except Exception`에 잡히지 않으므로 `aclose()`가 건너뛰어지고 CLI가 종료되지 않았다.
퇴거 경로는 Phase 2가 `_evict`에서 실행 태스크를 먼저 취소하도록 하면서 이 이중 취소에 들어섰다.

### 해결
`handle()`이 취소한 태스크를 기억하고(`cancel_sent`) 모든 취소 지점(중지·새로고침·퇴거·`finally`)이 `_cancel_once`를 거친다.
`finally`는 이미 취소한 태스크를 다시 취소하지 않고 정리 예산(`_RUN_TASK_CLEANUP_SECONDS`) 안에서 기다리기만 한다.
실측(실제 CLI · SDK 0.2.165 · Python 3.11·3.10): 퇴거·중지 직후 끊김·새로고침 직후 끊김 모두 고아 0, 종료 뒤 파일 0.
`tests/test_handler_cancel_once.py`는 취소되면 정리를 기다리는 가짜 `run()`으로 정리가 끝까지 가는지 본다 — 수정 전 2/2 실패.

### 교훈
- **취소는 한 번이다.** 정리 중인 코루틴에 다시 거는 취소는 "더 빨리 끝내라"가 아니라 "정리를 버려라"다.
- "끝나지 않은 것을 모두 취소"하는 정리 블록은 앞서 누가 이미 취소했는지를 알아야 한다 — 상태를 들고 다니지 않으면
  모른다.
- 고아 프로세스는 테스트·로그 어디에도 오류로 나타나지 않는다. **서버 자식 프로세스 수**를 재야 보인다.

## 세션 기록 복원의 퇴거가 half-open 옛 연결에서 busy로 실패하고, 기다리는 동안 수신 루프가 멈췄다
- **날짜** 2026-10-11 · **기준 커밋** `72d7b92`(+미커밋 2단계) · 파일 `deepassist/ws/handler.py` · `ws/registry.py` ·
  `transcript_restore.py` · 설계 `docs/design/client-owned-transcript.html` §23

### 증상
실제 uvicorn에 여러 클라를 붙인 하네스에서, 옛 클라 프로세스를 SIGSTOP(half-open 흉내)한 뒤 같은 사번의 새 연결이
그 대화를 복원하자 10초(`EVICT_TIMEOUT`) 뒤 `busy`로 실패했다 — 클라는 대화를 닫고 "복원하지 못했습니다"를 띄운다.
독립 리뷰는 같은 경로에서 퇴거를 기다리는 동안 **복원하는 쪽 연결의 수신 루프가 통째로 멈춘다**는 것도 찾았다.

### 원인
둘이다.
1. 퇴거 콜백은 옛 연결의 실행 태스크를 취소하고 소켓 닫기를 걸었지만, 옛 핸들러의 수신 루프는
   **닫기 핸드셰이크가 끝나야** 깨어난다. half-open 상대는 응답하지 않으므로 ping 시간 초과까지 `finally`가 돌지
   않고, 등록부는 `detach`를 받지 못한다. 설계는 이 대기를 "예산에 넣는다"로 다뤘을 뿐 없애지 않았다.
2. `restore_begin` 처리가 수신 루프 안에서 `await registry.evict()`를 했다. 그동안 그 연결은 앱 ping·중지를 받지
   못하고, 쌓인 조각 프레임이 `websockets` 수신 큐(32)를 채우면 프로토콜 pong까지 밀린다.

### 해결
1. 퇴거 콜백이 **옛 연결의 핸들러 태스크를 직접 취소**한다(수신 루프 안일 때만). 그 취소는 `evicted` 표시로 가려
   전파하지 않고 `finally`로 간다(3.11+는 `uncancel`). 실측 10초 `busy` → 0.5초 성공.
2. 복원을 연결 단위 작업(`_RestoreJob`)으로 수신 루프 밖에서 돌리고, 수신 루프는 복원 id로 프레임을 골라 큐에
   넣기만 한다. 붙이기 단계는 취소하지 않는다(`os.link`가 뒤늦게 파일을 만들고 등록은 빠지는 것을 막는다).
3. 고정: `tests/test_transcript_restore.py`의 `test_half_open_old_connection_is_evicted_without_waiting_for_close_handshake`
   · `test_receive_loop_keeps_serving_during_eviction_wait` — 둘 다 수정 전 코드에서 실패하는 것을 확인했다.

### 교훈 (재발 방지)
- **"소켓을 닫았다"는 "그 연결의 정리가 끝난다"가 아니다.** 닫기는 상대가 응답해야 끝나는 핸드셰이크다. 다른
  연결이 이 연결의 정리를 기다리는 구조라면, 정리를 상대의 응답에 걸지 말고 이쪽에서 끝낼 것.
- **수신 루프 안에서 다른 연결을 기다리지 말 것.** 그 연결의 ping·중지·흐름 제어가 함께 멈춘다 — 단일 클라
  테스트(가짜 WS는 즉시 닫힌다)로는 잡히지 않고, 실제 서버에 얼어붙은 클라를 붙여서야 드러났다.

---

## 신원 미보고 접속이 서버 로그를 도배한다 — 차단인 줄 알았지만 차단은 없고, 클라가 영원히 두드렸다
- **날짜** 2026-09-28 · **기준 커밋** `2b78a39` · 파일 `deepassist/ws/access_log.py`(신설) · `ws/handler.py` · `main.py` ·
  클라 `src/connection/ws-client.ts` · `webview/chat/main.js`(v1.0.29)

### 증상
서버 접속 로그(`deepassist.ws.access`)에 `접속 — 신원 미보고(구버전 확장 또는 조회 불가)` 줄이 같은
peer에서 반복해 찍혀 다른 사용자의 접속 줄과 경고를 밀어냈다. 신고는 "사번이 안 나오는 클라는
차단되는데, 차단된 사용자가 계속 접속을 시도해서"였다.

### 원인
둘로 갈린다 — 그리고 **전제가 틀렸다.**
1. **서버는 사번 없는 접속을 차단하지 않는다.** `_log_connection_identity`는 관측용이고 어떤 경우에도
   접속을 막지 않는다(루트 `CLAUDE.md` "관측용 라벨이지 인증이 아니다"). 차단은
   **로드맵**이지 구현이 아니다. 반복 접속은 차단
   때문이 아니라, 그 클라가 (서버 재시작·네트워크·주소 오류 등으로) **끊기고 다시 붙기를
   반복**하고 있었던 것이다.
2. 클라의 재연결 정책이 **10회 백오프 뒤 60초 간격 무한 폴링**이라, 붙지 못하는 클라는 영원히
   서버를 두드렸다. 그리고 서버는 접속마다 한 줄을 남기므로 신원을 모르는 같은 줄이 무한히 쌓였다.

### 해결
- **서버**: `ws/access_log.py`의 `RepeatSuppressor`. **신원 미보고 접속만** 같은 출처(peer + 내부 IP)에서
  30분에 한 줄. 창 안의 반복은 세어 두었다가 다음 통과 줄에 `같은 출처에서 지난 30분간 N회 더
  접속(로그 생략)`으로 붙인다 — 줄 수는 줄이되 "얼마나 자주 오는가"는 잃지 않는다. 접속을 가로질러
  세므로 `ServerLoad`처럼 `app.state`가 소유하고 `WSHandler` 생성자로 주입한다(모듈 전역 금지).
  사번 있는 접속은 종전대로 매번 남긴다.
- **클라**: 자동 재연결을 **3회 연속 실패(1s·2s·4s)에서 중단**. 그 뒤엔 타이머를 걸지 않고
  `autoReconnectHalted`로 UI에 알린다(채팅 상태 "자동 재연결 중단 — 클릭하여 재시도" + 알림의
  "재연결" 버튼). 다시 시작시키는 경로는 `manualReconnect()`뿐. 카운터는 성공·수동 재연결에서만 0.
- **후속(같은 날, 사용자 결정) — 사번 게이트 구현(클라 v1.0.30)**: 처음엔 차단을 넣지 않았다(헤더는 클라가
  만드는 값이라 인증 근거가 될 수 없고, 디렉토리 조회 실패는 실제 사원에게도 흔하다). 그 우려를 전한 뒤
  사용자가 "사번 있는 사용자만"을 재확인해 §2.2(a) 설계대로 넣었다: `identity_rejection`(기준은 **사번
  유무 하나** — 조회 실패로는 거절하지 않는다) → accept 후 `error(identity_required)` → `close(4401)`.
  클라는 4401을 보면 `rejected`만 세우고 재연결을 예약하지 않는다. 노브 `DEEPASSIST_REQUIRE_IDENTITY`.
  읽기 실패는 **닫힌 쪽**(거절)으로 떨어뜨렸다 — 열린 쪽이면 서버 결함 하나가 게이트를 통째로 연다.
  `tests/test_identity_gate.py` 6건 · 클라 `ws-reconnect.test.js` +2건.

### 검증
- `tests/test_access_log_repeat.py` 6건(억제기 계약 + handler 배선: 사번 있음=매번, 없음=창당 1줄+생략 횟수,
  출처 다르면 합치지 않음). 기존 `test_client_identity.py`·`test_server_load.py`는 새 시그니처로 갱신.
- 클라 `test/ws-reconnect.test.js` 3건(3회 뒤 10분이 지나도 소켓 0개 · 수동 재연결이 풀고 다시 3회 · 알림
  버튼이 `manualReconnect`). **음성 대조**: 같은 하네스를 수정 전 `ws-client.ts`에 돌리면 10분 뒤 소켓이
  더 열려 실패한다(확인함).
- 미확인: 실제 다중 클라 환경에서 30분 창의 체감. 억제는 로그에만 걸리므로 접속 동작엔 영향이 없다.

### 교훈 (재발 방지)
- **"차단되게 되어 있지?"는 코드로 답한다.** 설계 문서의 로드맵이 구현으로 기억되면 증상 해석이
  통째로 틀어진다 — 이번엔 "차단된 사용자의 재시도"가 아니라 "차단 없는 서버 + 무한 재연결"이었다.
- 반복 억제는 **세어서 붙인다.** 조용히 버리면 조치의 근거(빈도)가 사라진다.
- 접속을 가로지르는 상태는 `app.state` 소유 + 생성자 주입 — `ServerLoad`와 같은 패턴을 따르면
  테스트(`test_handler_does_not_fabricate_its_own_gauge`류)가 폴백 생성을 막아 준다.

## 연결이 끊기면 턴이 죽는데 UI는 계속 돈다 — keepalive 계층이 셋인 줄 몰랐다
- **날짜** 2026-08-27 · **기준 커밋** `fa0d1a3+` · **상세 보고서** [`docs/rev_history/2026-08-27_…`](../../docs/rev_history/2026-08-27_hcp-disconnect-and-server-url.html) · **개념** [`docs/concepts/websocket-keepalive-layers.html`](../../docs/concepts/websocket-keepalive-layers.html) · **결정** [ADR-0007](../../docs/adr/0007-interrupt-over-resume.html) · **분류법** [`docs/observability/disconnect-triage.html`](../../docs/observability/disconnect-triage.html)

### 증상
사내 Hybrid Cloud Platform(HCP)으로 옮긴 뒤 두 가지가 함께 나왔다. ① 도구 호출이 **완료됐는데도**
채팅의 도구 카드가 계속 도는 진행 아이콘으로 남는다. ② task 수행 중간에 연결이 끊긴다.
**로컬 서버에서는 재현되지 않았다.**

### 원인
**틀린 진단부터 지웠다.** 선행 분석은 "half-open 감지 최대 65초"라고 했는데 **실제는 90초**다.
판정식은 65초(`pingInterval*2+5000`)가 맞지만 그 검사가 **30초 tick에서만** 돌아, 30/60/90 중 90초
tick에서야 감지된다. 가짜 시계 하네스로 수정 전 코드를 돌려 확인했다. 같은 분석의 "끊김 시 상태바를
idle로 안 바꿈"도 틀렸다 — `setConnected(false)`가 `_render()`로 스피너를 지운다.
**정체된 표면은 상태바가 아니라 채팅 webview였다.**

진짜 원인은 넷이 겹쳤다.

1. **uvicorn 프로토콜 PING 계층이 코드에 없었다.** `requirements.txt`가 `websockets>=12.0`을
   요구하므로 uvicorn은 websockets 백엔드를 쓰고, 기본 `ws_ping_interval=20s`·`ws_ping_timeout=20s`가
   그대로 적용된다 — **PONG이 20초 안에 안 오면 uvicorn이 스스로 끊는다.** 클라의 30초/90초 체계보다
   훨씬 촘촘한데 `uvicorn.run(app, host, port)`만 있어 **원인 후보로조차 오르지 못했다.**
2. **클라 확장 호스트의 동기 블로킹.** `tool-executor.ts`의 `_loadSystemCAs()`가 `execFileSync`로
   OS 인증서 저장소를 열거했다(Windows는 PowerShell 전량 열거). 확장 호스트는 단일 스레드라 그동안
   `ws`가 프로토콜 PONG을 못 보낸다. **사내망에서만 이 경로가 실제로 무겁다** — 로컬에서 안 나던
   이유가 여기 있다. 리포 자신의 불변식("확장 호스트에서 동기 spawn 금지")을 어긴 잔존 지점이었다.
3. **끊기면 턴이 죽는데 UI가 몰랐다.** `ws/handler.py`의 finally가 `run_task.cancel()`을 하므로 그 턴의
   `agent_complete`·`tool_call_update`는 **영원히 오지 않는다.** 그런데 webview의
   `applyConnectionInfo()`는 연결 점·라벨만 갱신했다 → 도구 카드는 계속 돌고 입력창은 잠긴 채 남았다.
   재연결의 `session_init`이 입력창만 풀어 줘서 **카드는 끝까지 돌았다.**
4. **`tool_result`가 조용히 유실됐다.** `send()`는 미연결이면 `console.warn` 후 버리고, half-open이면
   `ws.send()`가 성공한 척 반환한다. 사용자 PC에서 끝난 작업의 보고가 사라진다.

### 해결
- `config.WS_PING_INTERVAL/WS_PING_TIMEOUT`(20/60) 신설 → `uvicorn.run`에 **명시**. `/api/health`에
  실효값 노출. 음수는 `max(0.0, …)`로 접는다 — websockets가 `sleep(음수)`로 **바쁜 루프**가 되는 것을 막는다.
- `_loop_lag_monitor` 신설(`DEEPASSIST_LOOP_LAG_*`) — 이벤트 루프 정체를 실측해 경고. 최악값 갱신 시
  WARNING, 반복은 INFO. lifespan `finally`에서 확실히 회수(종료 통지를 막지 않음을 3경로로 확인).
- `_loadSystemCAs()`를 `cp.execFile` 비동기로 전환 + 동시 진입 dedupe(`_caBundlePending`).
- `ws-client.ts`: ping 송신(15s)과 생존 판정(5s tick / 45s 임계)을 **분리** → 감지 90초 → **50초**.
  소켓 옵션 신설(`handshakeTimeout: 15s`, `perMessageDeflate`는 `gtas.ws.perMessageDeflate` 노브).
  미전송 `tool_result` 보관 후 재연결 시 재전송(상한 20 / TTL 120s) + 출력 채널 로그.
- `webview/chat/main.js`에 `markTurnInterrupted()` — 끊김이 확정되면 도는 도구 카드를 실패로 마감하고,
  진행·서브에이전트 패널을 닫고, 입력창을 풀고, 대기 중 승인/확인 카드에 `resolved`를 붙여
  **카운트다운 tick까지 멈춘다**. 유휴 상태에서는 아무것도 하지 않는다.

**검증** — ws-client는 가짜 시계 하네스(수정 전 90초/30초 주기/옵션 없음 → 수정 후 50초/15초/옵션 있음),
CA 로딩은 win32 강제 + 200ms 작업으로 **루프 tick 0회 → 18회**, 채팅 UI는 실물 webview를 jsdom에 띄워
확인. `test/chat-disconnect.test.js` 5건 신설(**음성 대조**: 수정 전 3건 실패 + 카운트다운 tick 때문에
테스트 프로세스가 종료되지 않음). uvicorn kwarg는 0.52.4를 설치해 `Config` 생성까지 실측
(이름이 틀리면 **서버가 부팅되지 않는** 지점이라 추정으로 넘기지 않았다).

**⚠ 남은 근본 원인(우회임을 명시).** `tool_result` 재전송은 **완화이지 해결이 아니다.** 서버는 끊길 때
실행 태스크를 취소하므로 재연결은 새 세션이고, 재전송된 결과는 `session.absorb_late_result`가
**부수효과만** 흡수한다 — 중단된 턴은 되살아나지 않는다. 재개(resume) 설계의 선행 조건과 기각 사유는
[ADR-0007](../../docs/adr/0007-interrupt-over-resume.html).
**⚠ 미확인**: 실제 HCP 망의 끊김 원인·재현율. 판별 수단만 갖췄고 현장 실측은 하지 않았다.

### 교훈 (재발 방지)
- **keepalive는 한 계층이 아니다.** 앱 레벨 ping만 보고 튜닝하면 프레임워크 기본값이 깔아 둔 더 촘촘한
  계층에 계속 끊긴다. **동작에 영향을 주는 기본값은 같은 값으로라도 코드에 적는다** — 적혀 있지 않은
  값은 의심되지 않고, 의심되지 않는 값은 원인에서 영원히 제외된다.
- **"주기"와 "판정 임계"를 같은 상수로 묶으면 감지 시각이 조용히 배수로 늘어난다.** 판정식만 읽고
  감지 시각을 말하면 틀린다 — **검사 주기를 함께 봐야 한다.**
- **끊김은 예외가 아니라 상수다.** 경로에 프록시가 하나라도 끼면 반드시 끊긴다. 끊김을 UI가 확정하지
  않으면 사용자는 "완료된 일이 아직 도는" 화면을 본다. 그리고 **버튼만 잠그는 것으로는 부족하다** —
  카운트다운처럼 **스스로 도는 것**은 따로 멈춰야 한다.
- **로컬에서만 멀쩡한 증상은 환경이 실제로 다른 코드 경로를 깨우는지부터 본다**(사내 CA·프록시).
- 선행 분석을 검증 없이 받지 말 것. 이번엔 4개 중 1개만 사실이었고, 수치 하나(65초 vs 90초)가 틀리자
  판별 방향 자체가 어긋났다.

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
