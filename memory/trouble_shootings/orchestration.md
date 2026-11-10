# 트러블슈팅 — orchestration

> 도메인: `deepassist/orchestrator.py` · `prompts.py` — SDK `query()` 옵션 조립·메시지 번역
> (`_translate`)·시스템 프롬프트·서브에이전트 흐름제어. 작성법·양식은 [README](README.md).
> 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-11-10 | [서브에이전트가 전부 400으로 즉시 실패했다 — `Agent(model="haiku")` 별칭을 CLI가 게이트웨이에 없는 `claude-haiku-5-5`로 풀었다](#서브에이전트가-전부-400으로-즉시-실패했다--agentmodelhaiku-별칭을-cli가-게이트웨이에-없는-claude-haiku-5-5로-풀었다) | 해결 (`llm/env.py` 별칭 4개 = 이 턴의 모델 · `CLAUDE_CODE_SUBAGENT_MODEL=inherit`) · 실 CLI `strict=1` 전후(별칭 4종 실패 → 통과) · 음성 대조 · ⚠ 운영 GLM 미확인 |
| 2026-11-10 | [병렬 서브에이전트 20개 중 마지막 웨이브의 알림만 모델에 닿았다 — CLI가 메인 턴 도중 끝난 에이전트의 알림을 대화 중간 `role: system`으로 싣는다](#병렬-서브에이전트-20개-중-마지막-웨이브의-알림만-모델에-닿았다--cli가-메인-턴-도중-끝난-에이전트의-알림을-대화-중간-role-system으로-싣는다) | **재해석** — 신고의 주원인은 위 항목(별칭 모델 400). 대화 중간 `system` 전달이 운영 GLM에 닿는지는 별개로 미확인 |
| 2026-11-10 | [HTTP 500이 "요청이 일시적으로 제한되었습니다(429)"로 안내됐다 — 오류 분류표가 상태 코드를 맨 substring으로 찾아 게이트웨이 포트에 걸렸다](#http-500이-요청이-일시적으로-제한되었습니다429로-안내됐다--오류-분류표가-상태-코드를-맨-substring으로-찾아-게이트웨이-포트에-걸렸다) | 해결 (`_status()` — 홀로 선 숫자) · 실제 VSCode에서 발견 · 실 서버·CLI 재현 전후 · 음성 대조 |
| 2026-11-10 | [독립 리뷰 후속 — 잘린 턴의 안내와 회수가 어긋났고, 재개한 에이전트는 앞 턴 보고를 내보냈다](#독립-리뷰-후속--잘린-턴의-안내와-회수가-어긋났고-재개한-에이전트는-앞-턴-보고를-내보냈다) | 해결 (회수 뒤 안내 · 종합 전 마감 · 이번 턴 레코드만 · id 형식) · 실 CLI 재개 실측 · 실제 VSCode 재확인 · 음성 대조 · 회귀 하네스 |
| 2026-11-10 | [잘린 턴이 앞 턴의 서브에이전트 결과를 이번 턴의 산출물로 내보냈다 — 트랜스크립트 폴백이 파일을 수정 시각으로 골랐다](#잘린-턴이-앞-턴의-서브에이전트-결과를-이번-턴의-산출물로-내보냈다--트랜스크립트-폴백이-파일을-수정-시각으로-골랐다) | 해결 (태스크 id로 선택 · `Session.turn_task_ids`) · 실제 VSCode에서 발견·재확인 · 음성 대조 |
| 2026-11-10 | [대규모 병렬에서 일하던 서브에이전트가 알림 없이 멈추고 턴이 끝났다 — drain 예산의 벽시계 절대 상한(3600s)이 진행 중인 작업을 끊었다](#대규모-병렬에서-일하던-서브에이전트가-알림-없이-멈추고-턴이-끝났다--drain-예산의-벽시계-절대-상한3600s이-진행-중인-작업을-끊었다) | 해결 (벽시계 상한 제거 · `turn_truncated` 오류 · 로그 문구 · v1.2.10) · 운영 상수 실측: 수정 전 3600s에 10/10 incomplete · 수정 후 3924s에 10/10 결과 반영 · 음성 대조 · ⚠ 운영 GLM 미측정 |
| 2026-11-09 | [종료 판정을 SDK에 넘김 — 게이트가 틀려도 결과를 잃지 않게(SDK·CLI 변화 내성) · 리뷰가 찾은 구멍 4개 · tap이 SDK의 오류 판정을 깨뜨렸다](#종료-판정을-sdk에-넘김--게이트가-틀려도-결과를-잃지-않게sdkcli-변화-내성--리뷰가-찾은-구멍-4개--tap이-sdk의-오류-판정을-깨뜨렸다) | 해결 (게이트 해제 = 입력만 닫기 · `notifications_integrated` · tap이 lifecycle 소비) · `--fault all` 옛 코드 5/5 실패 → 재설계 통과 · 음성 대조 · ⚠ 운영 GLM 미측정 |
| 2026-11-09 | [병렬 서브에이전트가 한꺼번에 끝나면 예고문으로 턴 종료 — CLI가 알림을 묶으며 낸 빈 ResultMessage를 후속 답변으로 셌다](#병렬-서브에이전트가-한꺼번에-끝나면-예고문으로-턴-종료--cli가-알림을-묶으며-낸-빈-resultmessage를-후속-답변으로-셌다) | 해결 (빈 결과 제외 · CLI 실행 상태를 게이트 1차 근거로 · ack 접두) · 실 CLI 하네스(수정 전 coalesced 0/5 · early 0/2 · failed 0/2 · 동시 3명 0/6 → 수정 후 8 시나리오 64/64) · 음성 대조 · ⚠ 운영 GLM 미측정 |
| 2026-11-05 | [수정 파일을 되돌려도 모델은 몰랐다 — 클라가 보내는 `user_reject_change`를 서버가 받은 적이 없다](#수정-파일을-되돌려도-모델은-몰랐다--클라가-보내는-user_reject_change를-서버가-받은-적이-없다) | 해결·`1.2.7` |
| 2026-11-04 | [LLM이 401·429·5xx를 주면 턴이 약 3분 아무 표시 없이 돌았다 — CLI 재시도(api_retry)를 중계하지 않았다](#llm이-4014295xx를-주면-턴이-약-3분-아무-표시-없이-돌았다--cli-재시도api_retry를-중계하지-않았다) | 해결 (`_relay_api_retry` — 표시만, 재시도 정책은 CLI 그대로) · 실서버 하네스 · 음성 대조 |
| 2026-10-26 | [대화 첫 1~2턴에 도구 없이 예고만 하고 종료 — CLI 2.1.304+가 MCP 도구를 지연 로딩(ToolSearch)해 첫 요청에 우리 도구가 없었다](#대화-첫-12턴에-도구-없이-예고만-하고-종료--cli-21304가-mcp-도구를-지연-로딩toolsearch해-첫-요청에-우리-도구가-없었다) | 해결 (`ENABLE_TOOL_SEARCH=false` · init 경고 · 하네스 · SDK·CLI 고정) · 운영 하네스 PASS · ⚠ 운영 GLM 첫 턴 불량률 미측정 |
| 2026-10-23 | [포그라운드 서브에이전트를 "백그라운드 스폰 확인"으로 기록·표시했다 — task_started의 is_backgrounded를 저장만 하고 보지 않았다](#포그라운드-서브에이전트를-백그라운드-스폰-확인으로-기록표시했다--task_started의-is_backgrounded를-저장만-하고-보지-않았다) | 해결 (`subagent.note_task_started` · `note_task_progress`) · 실서버 재확인 · 음성 대조 · 회수 판정에는 영향 없었음 |
| 2026-10-23 | [표지형 추가 지시를 Haiku가 절반 가까이 따르지 않았다 — 와이어는 completed, 모델은 "도구 결과 안의 주입"으로 판정](#표지형-추가-지시를-haiku가-절반-가까이-따르지-않았다--와이어는-completed-모델은-도구-결과-안의-주입으로-판정) | 관찰 — DeepAssist 결함 아님. 운영 모델 재측정 필요 |
| 2026-10-23 | [턴 직후 연결을 끊으면 서버에 기록 파일(사용자 프롬프트 원문)이 남았다 — SDK query()는 닫혀도 CLI 종료를 기다리지 않는다](#턴-직후-연결을-끊으면-서버에-기록-파일사용자-프롬프트-원문이-남았다--sdk-query는-닫혀도-cli-종료를-기다리지-않는다) | 해결 (`orchestrator._sdk_query`) · 실서버 즉시 끊기 10/10 → 0/15(SDK 0.2.165·0.2.173) · 음성 대조 · SDK 결함은 특성 테스트로 고정 |
| 2026-10-23 | [추가 지시 노브를 기본 켬으로 바꾸자 SDK가 설치된 환경에서만 테스트 15건 실패 — 가짜 오케스트레이터가 steer= 를 받지 않았다](#추가-지시-노브를-기본-켬으로-바꾸자-sdk가-설치된-환경에서만-테스트-15건-실패--가짜-오케스트레이터가-steer-를-받지-않았다) | 해결 (가짜 시그니처 + 계약 테스트) · SDK 설치/미달 두 환경 통과 · 음성 대조 |
| 2026-10-23 | ["~을 먼저 확인하겠습니다."만 남기고 종료, 다음 메시지에서야 실행 — 세 번째 재발, 원인을 가를 stop_reason이 로그에 없었다](#을-먼저-확인하겠습니다만-남기고-종료-다음-메시지에서야-실행--세-번째-재발-원인을-가를-stop_reason이-로그에-없었다) | 원인 후보 수정(프롬프트) · ⚠ **재해석 필요** — 2026-10-26 항목(MCP 도구 지연 로딩)이 같은 증상을 설명한다 · 운영 A/B 대기 |
| 2026-10-12 | [추가 지시 턴 요약이 중지한 턴의 유실을 "유실 0"으로 적었다 — 요약이 steers 확정보다 먼저 찍힌다](#추가-지시-턴-요약이-중지한-턴의-유실을-유실-0으로-적었다--요약이-steers-확정보다-먼저-찍힌다) | 해결 · **실제 VSCode + 실제 모델 검증에서 발견** · 재현 테스트 + 음성 대조 · 실서버 재확인 |
| 2026-10-11 | [승인 게이트를 켜면 승인 카드가 그려지지 않았다 — 서버는 `id`, 카드는 `request_id`를 보았다](#승인-게이트를-켜면-승인-카드가-그려지지-않았다--서버는-id-카드는-request_id를-보았다) | 해결 (서버 payload 계약 + 카드가 `id`도 받음) · 실 CLI + 실제 VSCode 확인 · 음성 대조 · ⚠ 기본 꺼짐 유지 |
| 2026-10-11 | [복원 뒤 첫 턴이 스킬 턴이면 중단 안내가 모델에 닿지 않았다 — CLI는 이어가는 세션에서 첫 턴의 시스템 프롬프트를 다시 쓴다](#복원-뒤-첫-턴이-스킬-턴이면-중단-안내가-모델에-닿지-않았다--cli는-이어가는-세션에서-첫-턴의-시스템-프롬프트를-다시-쓴다) | 해결 (`UserPromptSubmit` 훅 · 훅 코드 `hooks.py`로 모음) · **실제 VSCode 복합 실검증에서 발견** · 음성 대조 |
| 2026-10-05 | [서브에이전트 완료 인식 재검증 — SDK 하한이 전제를 보장하지 않았고, ack 판정과 task_updated 처리에 구멍이 있었다](#서브에이전트-완료-인식-재검증--sdk-하한이-전제를-보장하지-않았고-ack-판정과-task_updated-처리에-구멍이-있었다) | 해결 (하한 0.2.160 + 기동 로그/health · `is_background_ack` · 터미널 updated 유예 마감) · ⚠ 실서버 SDK 버전 확인 필요 |
| 2026-09-27 | [컨텍스트 한도 초과가 반복 — 지침은 전량 읽기를 시켰고 나눠 읽을 인자는 선언돼 있지 않았다](#컨텍스트-한도-초과가-반복--지침은-전량-읽기를-시켰고-나눠-읽을-인자는-선언돼-있지-않았다) | **완화** (지침 + 범위 인자 선언 + 이어 읽기 안내) · ⚠ **근본 원인(창 불일치, ADR-0009)은 남아 있다** |
| 2026-09-16 | [백그라운드 서브에이전트가 다 끝나도 메인이 완료 알림을 영원히 기다림 — 종료 게이트가 첫 ResultMessage에서 프로세스를 닫았다](#백그라운드-서브에이전트가-다-끝나도-메인이-완료-알림을-영원히-기다림--종료-게이트가-첫-resultmessage에서-프로세스를-닫았다) | 해결 (알림 기반 종료 + 게이트 대기) |
| 2026-09-03 | [SDK stdout 프레임 1MB 상한에 걸려 턴이 통째로 사망 — 그리고 아무도 그 사실을 말하지 않았다](#sdk-stdout-프레임-1mb-상한에-걸려-턴이-통째로-사망--그리고-아무도-그-사실을-말하지-않았다) | 부분 해결 (분류·표면·계측) · ⚠ **완화 포함 — 근본 상한은 남아 있다** |
| 2026-09-03 | [`agent_complete`가 SDK `usage`를 통째로 실어 보낸다 — 직렬화 실패 시 완전 무음](#agent_complete가-sdk-usage를-통째로-실어-보낸다--직렬화-실패-시-완전-무음) | 해결 (와이어 화이트리스트 + 전송 안전망) · **잠재 결함 — 실사고 아님** |
| 2026-08-16 | [리팩터링 중 임포트 누락을 테스트 279건이 통과 — "테스트가 지나지 않는 경로"](#리팩터링-중-임포트-누락을-테스트-279건이-통과--테스트가-지나지-않는-경로) | 해결·`5d031eb` · 회귀 테스트 9건 신설 |
| 2026-08-15 | [진행 표시가 "사후 요약"이라 실행 중 침묵 · 실패 무통지 · 중간 서술 소실](#진행-표시가-사후-요약이라-실행-중-침묵--실패-무통지--중간-서술-소실) | 해결·`0.1.37` · ⚠ 부하 실측 미완 |
| 2026-08-10 | [인터프리터를 "하나도 못 잡음"과 "실측 자체가 없음"을 구분 못 해 안내가 사라짐 → exit 127 재발](#인터프리터를-하나도-못-잡음과-실측-자체가-없음을-구분-못-해-안내가-사라짐--exit-127-재발) | 해결 (`{}` vs `null` 구분) |
| 2026-08-10 | Bash 실패 유형별 안내를 도구 결과에 주입 (본문: [tools.md](tools.md#bash-실패가-같은-형태로-반복--결과-본문에-유형별-안내를-주입127타임아웃128시그널)) | 해결 (`_maybe_bash_hint`) |
| 2026-08-07 | 프롬프트 본문의 경로는 검증된 적이 없다 — `_augment_prompt`에 경로 확인 규칙 주입 (본문: [tools.md](tools.md#없는-경로-반복-시도--glob-스키마가-path를-필수로-강제--한-턴에-도구-실패-6건)) | 해결 (프롬프트) |
| 2026-08-07 | `[L-4 정정]` cwd 전제의 예외 — CLI가 `projects/<sid>/tool-results/`에 도구 결과를 spool (본문: [tools.md](tools.md#cli가-서버에-spool한-도구-결과를-read하면-실패--서버-경로를-클라에-위임)) | 해결 (주석·우회 경로) |
| 2026-08-06 | 도구 입력 JSON이 잘려 `InputValidationError` — 프롬프트에 JSON 완결성 지시 추가 (본문: [vscode-client.md](vscode-client.md#webfetch가-http-4xx의-사유를-버린다--상태-코드만-보고-엔드포인트를-헤맴)) | 억제 (프롬프트) |
| 2026-08-05 | ["hi" 한 마디에 "산출물 없이 종료" WARNING — 인사 턴 오탐](#hi-한-마디에-산출물-없이-종료-warning--인사-턴-오탐) | 해결 (`attempted` 경고 게이트) |
| 2026-08-05 | [실패한 도구 시도가 "산출물"로 위장 — 도구 실패 후 포기한 턴이 정상 턴으로 분류](#실패한-도구-시도가-산출물로-위장--도구-실패-후-포기한-턴이-정상-턴으로-분류) | 해결 (실패 id 제외 + 문구 분기) |
| 2026-08-05 | [모델이 인터프리터 존재를 추측 → bash `exit 127` (python3: command not found)](#모델이-인터프리터-존재를-추측--bash-exit-127-python3-command-not-found) | 해결 (환경 메타 실측 주입) |
| 2026-08-03 | ["산출물 없이 종료" 경고가 정상 대화 턴에 도배 — 판정식에 답변이 빠졌다](#산출물-없이-종료-경고가-정상-대화-턴에-도배--판정식에-답변이-빠졌다) | 해결 (판정식 3항 교정) |
| 2026-07-30 | [안전망이 잡았는지 로그로 가릴 수 없다 — 관측성·판별력 보강](#안전망이-잡았는지-로그로-가릴-수-없다--관측성판별력-보강) | 해결 (관측 4종) |
| 2026-07-30 | [산출물 본문을 버리고 있었다 + 서브에이전트 sid 미기록](#산출물-본문을-버리고-있었다--서브에이전트-sid-미기록) | 해결 (3중 수집) |
| 2026-07-30 | [`resume` 기반 종합 완성 + resume 대상 오염 버그](#resume-기반-종합-완성--resume-대상-오염-버그) | 해결 |
| 2026-07-30 | [모델이 안 기다린다 — 서버가 산출물을 대신 수확](#모델이-안-기다린다--서버가-산출물을-대신-수확) | 해결 (모델 무의존) |
| 2026-07-30 | [회수 실패의 실제 원인 — task id를 못 얻어 `TaskOutput`을 부를 수 없었다](#회수-실패의-실제-원인--task-id를-못-얻어-taskoutput을-부를-수-없었다) | 해결 (`TaskList` 경로) |
| 2026-07-30 | [터미널 이후 서브에이전트 대기는 무용 — 최종 답변이 갈아치워짐](#터미널-이후-서브에이전트-대기는-무용--최종-답변이-갈아치워짐) | 해결 |
| 2026-07-30 | [진짜 근본 원인 — 스폰만 승인하고 **결과 회수 도구를 승인하지 않았다**](#진짜-근본-원인--스폰만-승인하고-결과-회수-도구를-승인하지-않았다) | 해결 (회수 도구 승인) |
| 2026-07-29 | [Agent는 기본 백그라운드, ack(0.0s)를 완료로 오인](#agent는-기본-백그라운드-ack00s를-완료로-오인) | 부분 해결 · ⚠ **“기본 OFF”는 회피였다**(위 항목에서 정정) |
| 2026-07-29 | [“예고만 하고 종료”가 리비전마다 재발 — 관측 수단 부재](#예고만-하고-종료가-리비전마다-재발--관측-수단-부재) | 관측 반영 → **원인은 위 항목에서 확정** |
| 2026-07-29 | [중지 버튼을 눌러도 UI가 종료되지 않음 (agent_complete 미발송)](#중지-버튼을-눌러도-ui가-종료되지-않음-agent_complete-미발송) | 해결 |
| 2026-07-29 | [백그라운드 서브에이전트 오인 + 위임 왕복 강제 취소(CancelledError)](#백그라운드-서브에이전트-오인--위임-왕복-강제-취소cancellederror) | P0-B/P1/P2 해결 · ⚠ **P0-A·P0-C는 오답**(위 항목에서 정정) |
| 2026-07-28 | [서브에이전트를 스폰하고 턴이 조기 종료됨](#서브에이전트를-스폰하고-턴이-조기-종료됨) | 해결·커밋 `b0c50a9` |
| 2026-07-26 | [모델 조기 `success` 종료 (GLM-5.2)](#모델-조기-success-종료-glm-52) | ⚠ **재해석 필요** — “모델 행동”으로 종결했으나 서브에이전트 ack 오인이 원인이었을 수 있다 |

---

## 서브에이전트가 전부 400으로 즉시 실패했다 — `Agent(model="haiku")` 별칭을 CLI가 게이트웨이에 없는 `claude-haiku-5-5`로 풀었다

### 증상 (운영, 웨이브 1·4·7·8 = 20개)
- 20개가 모두 1초 안에 끝났고 모델이 받은 알림은 1개였다. 사용자가 LiteLLM 로그에서 확인: 서브에이전트 전부가 `claude-haiku-5-5`를 불러
  400("해당 모델의 가용 배포 없음")으로 실패했다. 게이트웨이로서는 당연한 응답이다 — 잘못은 그 이름을 내보낸 쪽이다.

### 원인 (한 문장)
`build_agent_env`가 CLI의 모델 별칭 변수(`ANTHROPIC_DEFAULT_{FABLE,OPUS,SONNET,HAIKU}_MODEL`)를 비워 두어, 메인 모델이 `Agent` 도구에
`model: "haiku"`를 주면 CLI가 별칭을 내장 Anthropic id로 풀었고, 게이트웨이에는 그 `model_name`이 없었다.

### 재현 (실 SDK 0.2.174 · CLI 2.1.310 · 가짜 LLM `strict=1` — 게이트웨이처럼 모르는 모델을 400)
- 수정 전: `smodel=haiku|sonnet|opus|fable` → 각각 `claude-haiku-5-5` · `claude-sonnet-5-5` · `claude-opus-5-5` · `claude-fable-5-1`, 카드 `error`.
- 별칭 없이 `subagent_type`만 바꾸면(`Explore`·`Plan`) 메인 모델을 상속했다 — 문제는 별칭 경로뿐이다.
- 메인 호출이 실패해도 CLI는 다른 모델로 갈아타지 않았다 — 529·500은 같은 모델로 11회 재시도(약 3분) 뒤 종료, 404는 재시도 없이 종료(`mfail`).

### 수정
- 별칭 4개를 언제나 `target.model`(이 턴의 모델 — 메인과 같은 프로바이더·키)로 싣는다. `small_model`로 묶지 않은 이유: 다른 프로바이더일 수 있어 키 누출 방지 원칙과 어긋난다.
- `CLAUDE_CODE_SUBAGENT_MODEL=inherit` — 부모 환경 값이 되살아나 서브에이전트 기본 모델을 바꾸지 못하게(SDK `{**os.environ, **env}`).
- `_FORCE`는 쓰지 않는다 — 별칭이 모두 같은 모델을 가리키므로 모델의 선택을 덮을 이유가 없다.

### 검증
- `tests/test_agent_env.py` 새 5건 — 수정 전 코드에서 5건 실패(음성 대조), 수정 후 통과.
- 실 CLI `strict=1`: 수정 후 `haiku`로 20개(웨이브) 전부 `done`, 호출 모델은 GLM 하나뿐 · `sonnet`·`opus`·`fable` 통과.
- 미확인: 운영 GLM·LiteLLM에서의 재확인.

### 교훈
- 모델 이름 네임스페이스는 게이트웨이 하나다(ADR-0004) — **CLI가 스스로 고르는 이름**(별칭)도 그 안으로 묶어야 한다. 메인 모델만 묶으면 서브에이전트가 샌다.
- 즉시 끝난 에이전트(0.66s)는 "가벼운 작업"보다 "즉시 실패"를 먼저 의심한다 — 알림의 `<status>`와 게이트웨이 로그가 단서다.

## 병렬 서브에이전트 20개 중 마지막 웨이브의 알림만 모델에 닿았다 — CLI가 메인 턴 도중 끝난 에이전트의 알림을 대화 중간 `role: system`으로 싣는다

### 증상 (운영 신고, 웨이브 1·4·7·8 = 20개, 도구 없이 한 줄 출력)
- 13분이 지나도 모델이 받은 완료 알림은 1개(W4-A8, 0.66s)뿐이었다. 모델이 `SendMessage`로 W1을 확인하자 "재개(resume)"됐다.
- ⚠ 모델의 해석("에이전트는 살아 있고 메시지를 보내야 응답한다")은 틀렸다. `SendMessage`가 재개했다는 것은 에이전트가 **이미 끝나 있었다**는
  뜻이다 — 잃은 것은 에이전트가 아니라 완료 알림의 전달이다.

### 재현 (실 SDK 0.2.174 · CLI 2.1.310 · 각본 가짜 LLM, `tools/harness/subagent_parallel.py` 웨이브 각본)
- 메인 호출마다 3s 지연(`mhold=3`)을 주면 W1~W3(12개)는 메인이 일하는 도중에 끝난다. CLI는 그 알림을 다음 메인 호출에 **대화 중간의
  `role: "system"` 메시지**("[SYSTEM NOTIFICATION - NOT USER INPUT]" + `<task-notification>` + `<result>` 원문)로 싣고, 메인 답변이 끝난 뒤
  끝난 것(W4)은 종전대로 `user` 메시지의 `<system-reminder>`로 싣는다. 첫 턴의 `# Environment` 안내도 `role: system`이다.
- 서버 카드는 20개 모두 `done`이다(서버는 `task_notification`을 다 받는다).
- `system`을 읽는 백엔드(가짜 LLM 기본): 20/20 반영. `system`을 읽지 않는 백엔드(`sysblind=1`): W4의 8개만 반영 — 신고와 같은 모양.
  (처음에는 가짜 LLM이 `user`만 읽어 같은 실패가 나왔다 — 하네스의 맹점이었다.)

### 원인 (확정된 부분과 아닌 부분)
- 확정: CLI 2.1.310은 모르는 모델명(GLM 등)에 대화 중간 `system` 턴을 **기본으로 켠다**(번들 정적 조사: 기능 판정 기본값 참).
  서버가 400/422로 거절할 때만 끄고 다시 보낸다 — LiteLLM·vLLM은 200으로 받으므로 폴백이 일어나지 않는다.
- 확인: LiteLLM 1.106.2·1.108.4는 그 메시지를 버리지 않는다(Chat 경로는 `user`로 변환, Responses 경로는 `role: system` 입력으로 유지).
  vLLM 0.31.0 Responses API도 그대로 채팅 템플릿에 넘긴다.
- **미확인**: GLM 채팅 템플릿·모델이 대화 중간 `system`을 실제로 보는가(HF 차단으로 템플릿을 받지 못했다), 운영 LiteLLM 버전·설정.
  → 원인을 한 문장으로 쓸 수 있을 때까지 고치지 않는다.

### 끄는 수단 (실측)
- `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1` — 효과 없음.
- `ANTHROPIC_CUSTOM_MODEL_OPTION` + `ANTHROPIC_CUSTOM_MODEL_OPTION_SUPPORTED_CAPABILITIES`(목록에서 `mid_conversation_system` 제외) — 우리 연결
  경로(firstParty + `ANTHROPIC_BASE_URL`)에서는 무시됐다(`system` 메시지 그대로).

### 다음 단계
- 운영 서버에서 LiteLLM `/v1/messages`로 대화 중간 `system`에 암호를 넣은 요청 1회 → 모델이 암호를 아는가. 모르면 vLLM `--enable-log-requests`로
  렌더된 프롬프트에 그 문장이 있는지(템플릿 vs 모델).

## HTTP 500이 "요청이 일시적으로 제한되었습니다(429)"로 안내됐다 — 오류 분류표가 상태 코드를 맨 substring으로 찾아 게이트웨이 포트에 걸렸다
- **날짜** 2026-11-10 · 테스트 `tests/test_error_status_codes.py` · 관련 `orchestrator._ERROR_HINTS` · `_status` · `_classify_error_text`

### 증상 (실제 VSCode 확인 중 발견)
메인 에이전트의 LLM 호출이 HTTP 500으로 끝났는데 오류 카드가 `llm_rate_limited` "요청이 일시적으로 제한되었습니다(429) — 잠시 후 다시 시도하세요"였다.
같은 각본을 다시 돌렸을 때는 `agent_error`였다 — 바뀐 것은 가짜 게이트웨이의 포트(42915 → 36393)뿐이었다.

### 원인 (한 문장)
분류표가 HTTP 상태 코드를 맨 substring("429"·"401"·"404")으로 찾아, CLI 원문에 실린 게이트웨이 주소 `127.0.0.1:42915`의 "429"에 걸렸다.

같은 부류가 이미 한 번 있었다: 맨 "401"이 컨텍스트 초과 메시지의 토큰 수("140100 tokens")에 걸려, 컨텍스트 항목을 auth 앞으로 옮기는 **순서 우회**로 막았다
(2026-09). 그때 원인(맨 substring)을 없애지 않아 다른 숫자(포트)에서 재발했다. 운영에서도 게이트웨이 주소 · 요청 id · 소요 시간에 같은 숫자가 섞일 수 있다.

### 해결
상태 코드는 `_status(코드)` — **홀로 선 숫자**만 맞는 패턴(앞뒤가 글자·숫자가 아니고, 앞이 `.`·`:`·`/`·`-`가 아님)으로 넣는다. 문구 힌트는 종전대로 substring이다.
컨텍스트 항목의 순서는 "더 구체적인 원인이 먼저"라는 이유로 두되, 주석을 우회가 아니라고 고쳤다.

### 검증
- 실 서버 · CLI 2.1.310 · 각본 LLM을 포트 42915에 고정, 메인 후속 HTTP 500(`CLAUDE_CODE_MAX_RETRIES=2`): 수정 전 `llm_rate_limited`(429 안내) → 수정 후 `agent_error`(원문 그대로).
- `tests/test_error_status_codes.py` 14건 — 오탐 7형태(포트 42915·4010·40429·404 · 요청 id · 소수 · 주소의 포트)는 수정 전 7/7 실패, 진짜 상태 코드 7형태
  ("API Error: 429" · "Error code: 429 -" · "status_code=429" · "(429)" · "API Error: 401" · "HTTP/1.1 401" · "API Error: 404")는 양쪽 통과. 기존 분류 테스트 전부 통과.

### 교훈
- **우회로 막은 결함은 다른 입력에서 돌아온다.** 401 오분류를 순서로 막고 원인(맨 substring)을 남겨 둔 것이 429에서 재발했다.
- **숫자는 문맥 없이 찾지 않는다.** 오류 원문에는 상태 코드 말고도 숫자가 많다.

## 독립 리뷰 후속 — 잘린 턴의 안내와 회수가 어긋났고, 재개한 에이전트는 앞 턴 보고를 내보냈다
- **날짜** 2026-11-10 · 선행: 위 두 항목(벽시계 상한 · 앞 턴 결과) · 테스트 `tests/test_drain_budget.py` · `tests/test_harvest_turn_scope.py` · 클라 `test/turn-status.test.js`
- 관련: `orchestrator.run`(회수 뒤 `_truncation_notice` · 종합 전 마감) · `_synthesize` · `transcript.harvest_from_transcripts`(`since` · 끝난 태스크만 · `_TASK_ID`)

독립 리뷰(diff만 받은 별도 에이전트)가 7건을 냈고 1·2·3·5·6을 고쳤다(4는 의도한 절충, 7은 개발용 하네스).

### 1. 잘린 턴의 안내가 회수보다 먼저 나갔다
`turn_truncated`("결과는 받지 못했습니다")를 회수·종합 **전에** 보내, 서버가 먼저 끝난 에이전트의 결과로 답변을 채우면 "못 받았다" 카드 뒤에 그 답변이 이어졌다.
→ 회수가 끝난 뒤, 종합 전에 보내고 회수한 건수를 밝힌다("먼저 끝난 에이전트의 결과 N건으로 답변을 정리했습니다").

### 2. "종합하는 중"이 어디에도 보이지 않거나 답변 아래에 남았다
첫 수정에서 이 안내를 `transient`로 바꾸자, 상태 줄은 서브에이전트 수를 먼저 말하므로 잘린 턴의 종합(최대 180s) 동안 이미 끊긴 에이전트를 "N개 실행 중"으로
보였다(리뷰). 타임라인 줄로 되돌리자 실제 VSCode에서 회수한 답변이 위쪽 말풍선에 들어가 안내가 다시 답변 **아래**에 남았다(되돌린 판단의 근거 "답변 위에 남는다"가
틀렸다). 원인은 둘이고 둘 다 없앴다: 남은 서브에이전트를 `finish_turn`까지 미뤄 닫았다 → **종합 전에** 미완으로 닫는다 · 안내는 `transient`.

### 3. `SendMessage`로 재개한 에이전트가 새 말 전에 잘리면 앞 턴 보고가 이번 턴 산출물로 나왔다 (실측으로 확정)
실 서버 · CLI 2.1.310 · 각본 LLM(서버 프로세스만 무활동 예산 20s): 턴 1에서 A가 보고 → 턴 2에서 메인이 `SendMessage(to=<A의 agentId>)`로 재개 → 재개한 A의
LLM이 무응답 → 20s에 잘림. 재개한 A의 `task_started`는 **같은 task_id**였고(`tool_use_id`만 SendMessage 호출의 것) 같은 `agent-<id>.jsonl`에 이어 썼다.
폴백 ③이 그 파일의 마지막 발화(턴 1의 "SUB-A 결과…")를 턴 2의 "서브에이전트 산출물 1건"으로 내보냈다.
원인(한 문장): ③이 파일의 마지막 발화를 읽는데, 재개한 에이전트의 파일은 여러 턴에 걸쳐 있다.
→ 두 겹: ① ③은 **끝난** 이번 턴 태스크만 읽는다(회수 시점에 장부에 남은 = 방금 잘린 에이전트 제외 — 그 파일에는 일하던 중 문장이나 앞 턴 보고만 있다)
② 파일 안에서는 레코드 `timestamp`(ISO 8601, CLI가 쓸 때 찍는다 · 실측)가 이번 턴 시작 이후인 것만 읽는다 — ①②③ 경로 모두. 시간 창 추정이 아니라 순서다
(CLI는 서버의 자식 프로세스로 같은 시계를 쓰고, 이번 턴의 레코드는 턴이 시작된 뒤에만 쓰인다). 턴 시작은 밀리초로 내림해 비교한다(레코드 정밀도). 시각 없는 레코드는 버린다.
재실측: 같은 시나리오에서 `③subagents/ 건너뜀 — 끝난 이번 턴 태스크가 없다(관측 1개 · 아직 돌던 1개 제외)`, 턴 2에 앞 턴 보고 없음.

### 5·6. 문구 · 경로
남은 위임 수는 정산 유예(60s) 뒤가 아니라 루프를 끊은 시점의 수로 센다 · `_span(150)`은 "2분 30초" · CLI `task_id`는 형식(`[A-Za-z0-9_-]{1,64}`)을
본 뒤에만 경로에 넣는다(테스트는 `x/../agent-<남의 id>`로 실제 탈출을 만들어 음성 대조).

### 검증
- 음성 대조: 직전 커밋 코드에서 새 테스트 7건이 실패(회수 뒤 안내 · 종합 전 마감 · `_span` · 재개 누출 · 잘린 에이전트 제외 · 시각 없는 레코드 · 경로 탈출).
- 실제 VSCode(code-server 4.145.2) 재확인: 둘 중 하나가 끝나고 메인 후속이 500으로 실패, 다른 하나가 잘린 턴 — 종합 중 상태 줄·진행 패널 "수집한 결과를 종합하는 중입니다…",
  잘린 카드는 이미 `incomplete`, 카드 문구 "…먼저 끝난 에이전트의 결과 1건으로 답변을 정리했습니다", 끝난 뒤 타임라인에 종합 줄 없음.
- 실 CLI 회귀: `subagent_parallel.py` 전체 · `--fault all` · `server_stability.py` — 결과는 커밋 `검증`.

### 교훈
- **되돌리기도 근거를 실제 화면에서 확인한다.** "종합 안내는 답변 위에 남는다"는 코드만 보고 세운 가정이었고, 실제 화면에서 틀렸다.
- **"이번 턴"은 파일 단위가 아니라 레코드 단위다.** 같은 에이전트가 여러 턴을 한 파일에 쓴다.
- **리뷰는 내 결론이 아니라 diff와 의도를 준다.** 지적 2·3은 내 검증(단위 테스트 · 각본 하네스)이 모두 통과한 상태에서 나왔다.

## 잘린 턴이 앞 턴의 서브에이전트 결과를 이번 턴의 산출물로 내보냈다 — 트랜스크립트 폴백이 파일을 수정 시각으로 골랐다
- **날짜** 2026-11-10 · 테스트 `tests/test_harvest_turn_scope.py` · 관련 `transcript.harvest_from_transcripts`(③) · `subagent.note_task_started` · `ws/session.py`(`turn_task_ids`)

### 증상 (실제 VSCode 확인 중 발견)
턴 1에서 병렬 서브에이전트 A·B·C가 돌고(B는 실패) 끝났다. 2초 뒤 보낸 턴 2의 에이전트 A·B는 응답 없이 무활동 예산에 잘렸는데, 턴 2의 답변에
"서브에이전트 산출물 2건 — **SUB-A 결과 · SUB-C 결과**"가 나왔다. 턴 2에는 C가 없다 — 턴 1의 결과를 턴 2의 것으로 보여 줬다.

### 원인 (한 문장)
트랜스크립트 폴백 ③이 `<스풀>/subagents/agent-*.jsonl` 가운데 "이번 턴" 파일을 **수정 시각 ≥ 턴 시작 − 5s**로 골라, 앞 턴이 끝나고 5초 안에 시작한 턴이
앞 턴 에이전트의 파일(06:04:31.9 수정, 턴 2 시작 06:04:33.9)을 자기 것으로 읽었다.

같은 연결의 스풀 디렉토리는 턴마다 쌓이고(메인 세션 id가 같다), 이번 턴의 에이전트는 아무것도 쓰지 못해 앞 턴의 결과만 남았다. 이 폴백은 모델이 알림을 반영하지
못한 턴(잘린 턴이 대표적)에서만 돌기 때문에 단위 테스트와 각본 하네스(턴마다 새 연결)로는 보이지 않았다.

### 해결
- 파일 이름의 `<id>`가 CLI `task_id`와 같음을 실측했다(`.meta.json`의 `toolUseId`도 스폰 호출과 일치). `note_task_started`가 이번 턴의 태스크 id를
  `Session.turn_task_ids`(`begin_turn`이 비운다)에 남기고, ③은 그 id의 파일만 읽는다. 에이전트 자신의 백그라운드 작업(`owned_by_subagent`)은 빠진다.
- id를 하나도 모르면 ③을 건너뛴다 — 시각으로 추정하지 않는다.
- ⚠ 남은 위험: ⓪(별도 세션 레이아웃의 sid 보강)은 아직 수정 시각으로 고른다. 현행 CLI(2.1.310)에서는 그 레이아웃이 발견되지 않는다(이번 실측 0건).
  ~~`SendMessage`로 지난 턴의 에이전트를 재개하면 그 파일은 이번 턴 대상이 된다(재개한 에이전트의 마지막 발화이므로 맞다).~~ — **틀린 판단이었다.**
  재개한 에이전트가 새 말 전에 잘리면 마지막 발화는 앞 턴의 보고다. 같은 날 실측·수정: 아래 "독립 리뷰 후속" 항목.

### 검증
- 실제 VSCode 재확인: 같은 순서(턴 1 병렬 → 곧바로 잘리는 턴 2)에서 턴 2에 앞 턴 결과가 나오지 않는다 — 서버 로그
  `트랜스크립트 폴백 ③subagents/ — 이번 턴 태스크 2개 / 파일 2개 / 산출물 0건`.
- `tests/test_harvest_turn_scope.py` 3건. 음성 대조: 수정 전 코드는 `['SUB-A 결과: 지난 턴의 결과']`를 돌려줘 실패한다.

### 교훈
- **"이번 턴의 것"은 시각이 아니라 정체성으로 고른다.** 우리가 이미 받은 id(`task_id`)가 있는데 수정 시각으로 추정했다. 연속된 턴은 초 단위로 붙는다.
- **안전망 경로는 실제 화면에서 한 번 돌려 본다.** 이 폴백은 잘린 턴에서만 돌아, 상한을 고치기 전에는 사실상 1시간 뒤에만 보였다.

## 대규모 병렬에서 일하던 서브에이전트가 알림 없이 멈추고 턴이 끝났다 — drain 예산의 벽시계 절대 상한(3600s)이 진행 중인 작업을 끊었다
- **날짜** 2026-11-10 · **선행** 2026-07-30 "산출물 본문을 버리고 있었다"(상한을 넣은 항목) · 테스트 `tests/test_drain_budget.py` · 하네스 `tools/harness/subagent_parallel.py --only custom`
- 관련: `orchestrator.run`(`_extend_drain` · drain 예산 분기) · `_truncation_notice` · `subagent._SUBAGENT_COLLECT_MAX_SECONDS`(폐기) · `finish_turn`의 미완 flush

### 증상 (신고)
대규모 병렬(10개 수준)에서 일부 서브에이전트가 완료 알림 없이 멈췄고, 그때 계속 진행돼야 할 턴이 끝났다. 오류 카드는 없었다.

### 재현 — 운영 상수 그대로, 아무것도 고치지 않고 (실 서버 · SDK 0.2.174 · CLI 2.1.310 · 각본 가짜 LLM · 가짜 클라)
`--only custom --spec "[[MAIN n=10 sleep=3900 reads=120]]"` — 서브에이전트 10개가 각자 약 32초마다 위임 `read`를 부르며 65분 일한다(무활동 창 1800s는 한 번도 차지 않는다).
- 메인의 첫 결과(예고문) 04:30:39 → **05:30:39.148**(정확히 3600s)에 `drain 예산 초과(무활동 1800s, 절대 상한 도달, 사유=agents) — 서브에이전트 10개 … 미완료로 턴 종료`.
- 그때까지 위임 `Read` 1110건이 오갔고 마지막은 **끊기 1초 전**(05:30:38.1)이었다 — 일하던 중이다.
- 카드 10/10 `incomplete`(`미완 마감 … 턴 종료 flush`) · 완료 알림 0건 · 최종 답변 = 예고문 · **오류 프레임 0건** — 신고와 같다.

배제한 것(같은 하네스, 모두 정상 종료): 10개 같은 길이 3/3 · 10개 × 90s에 CLI 대기 상한(`CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS`) 60s — 서버가 stdin을 열어 두는 동안은
발동하지 않는다 · 강제 자동 백그라운드 전환(`CLAUDE_AUTO_BACKGROUND_TASKS=1`) · 메인 후속 답변 20s(알림이 바쁜 메인에 쌓임) · LLM 동시 처리 3(`--llm-slots 3`, 421s).
LLM이 600s 동안 바이트를 내지 않으면 CLI stall watchdog이 그 에이전트를 끊지만 **`failed` 알림**과 `Agent stalled: no progress` WARNING이 남아 신고와 모습이 다르다.

### 원인 (한 문장)
drain 예산이 첫 터미널 결과부터 벽시계 3600s(`_SUBAGENT_COLLECT_MAX_SECONDS`)로 클램프돼 진행을 보고하며 일하던 서브에이전트까지 끊었고, 남은 에이전트는
`finish_turn`이 `incomplete`로 닫아 "알림 없이 멈춤"으로 보였으며, 끊은 사실은 WARNING 로그에만 있어 사용자에게 닿지 않았다.

두 증상은 **한 사건**이다(턴이 먼저 끝나 에이전트가 함께 잘렸다). 상한은 2026-07-30 "무한 연장 방지"로 넣었는데, 지금은 같은 일을 무활동 창과 CLI stall watchdog(무진행 600s →
`failed` 알림, 번들 CLI 2.1.310 `Lfo()`=`max(스트림 무응답 상한, 300s)+300s`)이 한다 — 상한이 추가로 끊는 것은 정상적으로 일하는 긴 작업뿐이었다. 로그 문구도 거짓이었다:
"무활동 1800s"는 상수를 찍었을 뿐 실제로 흐른 무활동이 아니었다.

### 해결
- 벽시계 상한 제거 — drain 예산은 SDK 메시지 무활동으로만 잰다. 일하는 에이전트를 끝내는 것은 사용자의 중지뿐이다. 상수는 (폐기)로 남겼다(문서 참조 보존).
- `_truncation_notice` → 예산으로 끊은 턴은 `agent_complete` **앞에** `MT.ERROR{code: turn_truncated}`. `drain_budget`은 언제나, `settle_timeout`·`steer_timeout`은 남은 서브에이전트·위임이
  있을 때만(게이트가 "남은 일 없음"으로 본 뒤라 대개 잃은 것이 없다 — 오류 카드가 거짓 경보가 된다).
- drain 로그가 실제 무활동과 예산을 함께 찍는다(`무활동 …s ≥ 예산 …s`). 관측 문서 `turn-summary-barren.html` 같은 커밋.
- 함께 고친 표시: "기다리는 중"이 끝난 턴에 남던 것(`status_update.transient`, `vscode-client.md` 2026-11-10).

### 검증
- 운영 상수 그대로 같은 각본, 수정 후 코드: 메인의 첫 결과 04:49:48 → 종전 상한 시점(05:49:48)을 지나 **3923.9s(65.4분)**에 `stream_end`(SDK 스트림 자연 종료)로 끝났다. 위임 `Read` 1200건 · 완료 알림 10건 · 카드 10/10 `done` · 최종 답변에 결과 10개 전부 · 오류 프레임 0 · `drain 예산 초과` 0건 · 끝난 뒤 CLI 자식 0 · 기록 회수(`--only custom --spec "[[MAIN n=10 sleep=3900 reads=120]]" --timeout 4500 --tool-timeout 300`).
- `tests/test_drain_budget.py` 7건. 음성 대조: 수정 전 코드에서 "상한을 넘겨도 일하던 에이전트의 결과를 받는다"(예고문으로 끝남)와 "끊은 턴은 `turn_truncated`"(오류 0건)가
  실패하고, 무활동 안전망 테스트는 양쪽에서 통과한다(안전망은 남았다).
- 실제 VSCode(code-server 4.145.2 = VSCode 1.145.2) + vsix 1.2.10 + 실제 서버·CLI 2.1.310 · 각본 LLM으로 확인(2026-11-10), 데모 서버만 무활동 예산 20s(`sitecustomize`): 응답 없는 서브에이전트 2개 턴이 25초에 끝나며 `⚠️ 오류 (turn_truncated)` 카드 · VSCode 오류 토스트 ·
  턴 끝 "⚠ 오류로 종료". 이 확인에서 문구 결함("2개이(가) 0분 동안")과 아래 2026-11-10 "앞 턴의 결과" 결함을 발견해 고쳤다.
- 미확인: 운영 GLM/vLLM에서의 재현.

### 교훈 (재발 방지)
- **안전망의 기준은 "무진행"이어야 한다. 벽시계 상한은 정상 작업을 끊는다.** 규모가 커지면(에이전트 10개 · 큰 파일) 정상 작업이 상한을 넘는다 — 상한을 늘리는 것도 같은 결함을 뒤로 미룰 뿐이다.
- **끊었으면 말한다.** 예산이 끊은 턴이 정상 완료와 똑같이 보이면 사용자는 "멈췄다"고만 신고할 수 있다. 끊는 경로마다 사용자 표면을 함께 둔다.
- **로그는 실제로 잰 값을 찍는다.** 상수를 찍는 문구("무활동 1800s")는 다른 한도가 발동한 사실을 가렸다.
- **재현은 운영 상수 그대로 한 번은 한다.** 상수를 줄인 재현은 메커니즘을 보이지만, "그 규모에서 실제로 걸리는가"는 운영 값으로만 말할 수 있다(이번에는 65분 실행).

## 종료 판정을 SDK에 넘김 — 게이트가 틀려도 결과를 잃지 않게(SDK·CLI 변화 내성) · 리뷰가 찾은 구멍 4개 · tap이 SDK의 오류 판정을 깨뜨렸다
- **날짜** 2026-11-09(같은 날 후속) · **선행** 바로 아래 항목(빈 ResultMessage) · 코드 `orchestrator.run`(`settling_since` · `_SETTLE_STREAM_SECONDS` 머리말 ·
  `_is_reported_result_error`) · `_end_gate` · `subagent.notifications_integrated` · `steer.is_lifecycle_frame` · 테스트 `tests/test_cli_session_state.py`
  (`TestNaturalStreamEnd` · `TestIntegrationJudgment` · `TestBareProcessErrorAfterErrorResult` · `TestLifecycleTap`) · 하네스 `subagent_parallel.py --fault`

### 증상 (검증 요청)
"수정이 의도대로인가 · 부작용은 없는가 · SDK·CLI가 바뀌어도 영향받지 않는 수정안을 마련하라." 앞 수정(87cf62d)은 CLI의 신호(빈 결과 형태 ·
`session_state_changed`)를 **우리가 해석해** 게이트를 고쳤다. 해석이 맞는 동안만 안전하다 — 그리고 게이트 해제 = `aclose()`라, 해석이 한 번
틀리면 후속 답변·서브에이전트가 죽는 구조는 그대로였다.

### 원인 (한 문장)
턴을 끝낼지(= CLI를 죽일지)를 **우리 추측**이 정하고 있었는데, 같은 판정을 SDK가 CLI와 짝이 맞는 근거로 이미 하고 있었다 — 입력이 끝나면
`Query.stream_input` → `wait_for_result_and_end_input`이 CLI의 `idle`(또는 SDK 자체 태스크 장부)을 기다려 stdin을 닫고 CLI가 스스로 끝난다.

### 해결
1. **게이트는 입력만 닫는다** — `_end_gate`가 None이면(추가 지시 무활동 상한도) `steer.close()` 후 `settling_since`를 찍고 **SDK가 스트림을 닫을 때까지**
   읽는다. 늦게 온 후속 답변도 최종 답변이 된다. 우리가 CLI를 끊는 것은 중지·끊김 · drain 예산 · `_SETTLE_STREAM_SECONDS`(600s, SDK ceiling과 같다)뿐.
   SDK·CLI가 한 패키지로 고정돼(`sdk_cli.py`) SDK의 판정은 늘 CLI와 짝이 맞는다 — 우리 판정이 틀리면 잃는 것은 추가 지시 창뿐이다.
2. **리뷰(독립 에이전트, 87cf62d 대상)가 찾은 구멍** —
   ① 알림이 예고문보다 먼저 오고 CLI의 후속 턴이 실패하면 예고문을 "반영"으로 셌다 → `notifications_integrated`(채택 답변이 마지막 미채택 후속
   결과 `last_unadopted_at`보다 늦어야 반영). ② 평범한 턴까지 `idle`에 묶였다(빠뜨리는 CLI면 600s) · `requires_action`·모르는 상태도 붙잡았다 →
   백그라운드 일이 있었던 턴에서 정확히 `running`일 때만. ③ 오류 결과 뒤 CLI 종료의 `ResultError`가 두 번째 오류 카드 → `_is_reported_result_error`.
   ④ `idle`이 결과보다 먼저 오고 AssistantMessage가 없으면 오류 결과를 버렸다 → 1이 해소(입력을 닫은 뒤에도 읽는다).
3. **재설계가 드러낸 회귀와 그 근본 원인** — 오류 턴마다 서버 로그에 SDK `ERROR: Fatal error in message reader` + 트레이스백(`server_stability.py` 69/70).
   SDK는 오류 결과 뒤 CLI의 종료 코드 1을 `ResultError`로 바꾸는데, 그 사이에 **다른 프레임이 끼면** `_last_error_result`를 지워 맨 `ProcessError`를
   낸다. 끼어든 것은 추가 지시 tap이 SDK로 흘린 `command_lifecycle completed`(첫 메시지의 lifecycle이 오류 결과 바로 뒤에 온다)였다. SDK 파서는 이
   프레임을 어차피 버리고 SDK 어디도 쓰지 않으므로 **tap이 소비한다**(`steer.is_lifecycle_frame`). 옛 설계는 게이트 해제 즉시 끊어 이 예외까지 읽지
   않았을 뿐이다. 방어로 "이미 전한 오류 결과 뒤의 종료 코드 1 `ProcessError`"도 부산물로 받는다.

### 검증
- **SDK·CLI 변화 모의**(`--fault all` = 게이트 맹목 · 상태 신호 없음 · 빈 결과 분류 불가, 서버 프로세스에 주입): 87cf62d 코드는 coalesced · early · harvest ·
  harvest_slow_followup · harvest_fallback **5/5 실패**(에이전트 incomplete 절단 · 보고 유실 · 보강 0). 재설계는 전 시나리오 통과(최종 수치는 커밋 `검증`).
- **보고 원문 회수**(사용자 재요청): 서브에이전트마다 고유 태그로 감싼 3000자·200KB 보고가 메인 모델의 후속 요청에 **잘림 없이** 들어갔는지 각본 LLM이
  기록 — 4개 동시 · 200KB×3 · 후속 답변 작성 중 도착 · 후속 실패 시 서버 보강 모두 통과. 수정 전 코드는 4종 모두 실패하는데 "모델이 보고를 받음"은
  그때도 통과 — **유실은 전부 우리 게이트의 aclose에서 났다.**
- 추가 지시가 서브에이전트 대기 중 CLI 큐를 지나 `accepted → queued → started → completed`(`steer_wait`) · `server_stability.py` 70/70(턴 p50 2.7s ·
  ping p95 17ms — 재설계 전 2.8s · 16ms) · LLM 400·500 오류 턴은 `idle`이 결과와 같은 틱에 온다(실 CLI 캡처) · pytest 전체 통과.
- 음성 대조: 87cf62d로 새 행동 테스트 8건 실패(리뷰 ③의 오류 카드 2회 재현) · 옛 `steer.py`로 `TestLifecycleTap` 실패 · 옛 즉시 끊기는 `settle=0`으로 재현.
- ⚠ **미확인**: 운영 GLM(vLLM) · 실제 VSCode end-to-end · 실제 모델의 추가 지시 처리(P0-4) · CLI가 `idle`을 끝내 안 내는 경우는 SDK도 600s 기다린다(우리 상한과 같다).

### 2차 독립 리뷰(61887d7·786039c 대상)와 후속 수정
리뷰가 찾은 것 — ① **결과 없는 추가 지시는 SDK가 끝내지 못한다**: SDK는 입력 스트림의 메시지마다 실행을 다시 열고(`_reopen_run` ·
`_result_received=False`) 그 메시지의 result로만 다시 닫는다(`idle`은 `_result_received`일 때만 유효). CLI가 추가 지시를 결과 없이
`queued`에 둔 채 멈추면 입력을 닫아도 SDK가 stdin을 닫지 못해 `STEER_IDLE_SECONDS`(180s)가 `_SETTLE_STREAM_SECONDS`(600s)로 늘어났다
→ 미종결 추가 지시가 있을 때만 종전처럼 180s에 끊는다(`steer_timeout`, `_LOOP_EXIT_TRUNCATED`). ⚠ (2026-11-10 정정) 처음엔 `discarded`도
이 경로로 적었으나 틀렸다 — `discarded`는 종결 상태라 게이트 사유 `steer`가 서지 않아 `settle_timeout`(600s)으로 끝난다. CLI가 `discarded` 뒤
result나 `idle`을 내는지는 미측정이다. ② "평범한 턴을 `idle`에 묶지 않는다"는 게이트에만 해당 — 턴이
끝나는 시점은 어느 입력 형태든(문자열 프롬프트도 `wait_for_result_and_end_input`) SDK가 `idle`로 정하므로 `idle`을 안 내는 CLI면 SDK ceiling까지
열린다. SDK·CLI 고정의 대가로 받아들이고 docstring·CLAUDE.md의 과장을 고쳤다. ③ 오류 결과 뒤 빈 결과(`bookkeeping`)가 `last_failed`를 지워
종료 코드 1이 다시 오류로 → 빈 결과는 `last_failed`를 바꾸지 않는다. ④ 부산물로 분류한 종료에서 stderr 꼬리를 남기지 않았다 → `_log_cli_stderr_tail`
호출. ⑦ drain WARNING의 `사유`가 settling 중 stale → `settling` 표기. ⑤(settle 경계 0.5s 폴링 틱) · ⑥(settling 중 중지 시 추가 지시 라벨이
`turn_ending` — 창은 게이트 해제 때 이미 닫혔으니 사실이다)은 고치지 않았다.
리뷰가 문제 없다고 확인한 것: 게이트 None과 `steer.close` 사이 await 없음 · drain·settle 상호작용(break 하나) · tap 전제(SDK 어디도
`command_lifecycle`을 쓰지 않음) · `_synthesize`는 `_translate`를 거치지 않아 턴 상태를 건드리지 않음 · 세션 단위 상태·`begin_turn` 초기화 ·
취소 경로 불변. 내가 더 잰 것: settling 창에서의 취소(steer 유/무) · 서브에이전트 대기 중 끊김(`disconnect_wait`) · 승인 게이트 입력 경로
(`DEEPASSIST_APPROVAL_TOOLS=bash`, `can_use_tool` 배선 확인) · 문자열 프롬프트 경로 — 전부 통과.

### 교훈 (재발 방지)
- **판정이 틀릴 수 있는 곳에 파괴적 행동을 묶지 마라.** 게이트의 오판은 "추가 지시 창이 일찍 닫힘"이어야지 "CLI 사망"이면 안 된다 — 판정을
  아무리 정교하게 해도 외부 계약은 바뀐다. 이번 설계의 내성은 신호 해석이 아니라 **"끝내는 쪽은 SDK"**라는 구조에서 나온다(`--fault`로 증명).
- **고장을 주입해 내성을 잰다.** "신호가 바뀌면?"은 말로 답하지 말고 신호를 끊어 보고 결과가 남는지 본다.
- **"부작용 없음"은 기존 하네스로 확인한다** — 이번 회귀(tap ↔ SDK 오류 판정)는 단위 테스트 1092건이 아니라 `server_stability.py`의 로그 판독이 잡았다.
- **"끝내지 않는다"에도 예외는 소스로 증명한다.** 입력 닫기만으로 SDK가 못 끝내는 경우(결과 없는 추가 지시)는 SDK 소스(`stream_input`·`_on_session_state`)에서 확인된 뒤에만 끊기 경로로 남겼다.

---

## 병렬 서브에이전트가 한꺼번에 끝나면 예고문으로 턴 종료 — CLI가 알림을 묶으며 낸 빈 ResultMessage를 후속 답변으로 셌다
- **날짜** 2026-11-09 · **선행** 2026-09-16 · 2026-10-05 항목(아래) · 테스트 `tests/test_cli_session_state.py` · `tests/test_subagent_ack_detection.py` ·
  하네스 `tools/harness/subagent_parallel.py`
- 관련: `orchestrator.run` · `_end_gate` · `_note_cli_state` · `_result_origin` · `llm/env.build_agent_env` · `ws/session.py`(`cli_state`·`last_answer_at`·`answer_open`) ·
  `turn_summary` · `subagent.is_background_ack`(`_BG_ACK_PREFIXES`)

### 증상
큰 파일을 병렬 서브에이전트로 나눠 처리하던 턴이 "서브에이전트의 결과가 아직 오지 않아, 완료를 기다리는 중입니다."로 내용을 정리하고 끝났다.
사용자가 "위 내용을 확인해줘"라고 하자 모델은 "서브에이전트가 더 이상 실행 목록에 없습니다(완료 알림 없이 종료된 것으로 보임)"라며
남은 대조 항목을 직접 grep으로 다시 했다 — 서브에이전트가 해 둔 일이 버려지고 같은 일을 두 번 했다.

### 재현 (실 서버 · SDK 0.2.174 · CLI 2.1.310 · 각본 가짜 LLM · 가짜 클라)
- SDK `query()`를 직접 돌려 스트림을 떴다. 같은 길이의 백그라운드 `Agent` 3개가 거의 동시에 끝나면 CLI는 완료 알림 3건을 **한 번의 모델
  호출로 묶고**, 묶인 알림마다 **빈 `ResultMessage(num_turns=0, result="", origin={"kind": "task-notification"}, terminal_reason=None)`를
  후속 답변보다 먼저** 낸다(3건 → 빈 결과 2 + 실제 답변 1). 따로 끝나면(5·10·15s) 빈 결과는 없다 — **간헐적인 이유**다. 큰 파일을 같은
  크기로 나누는 작업은 정확히 "한꺼번에 끝나는" 경우다.
- 실서버(`python -m deepassist.main`)로 같은 각본: 수정 전 `coalesced` **0/5**(최종 답변 = 예고문), 3명 동시 **0/6**, 서브에이전트가 메인의
  예고문보다 먼저 끝나는 `early` **0/2**, 하나가 빨리 실패하고 나머지가 함께 끝나는 `failed` **0/2**. 따로 끝나는 `staggered`는 2/2 통과.
  `DEEPASSIST_STEER=0`(문자열 프롬프트 경로)도 같다.
- 서버 로그의 지문: `후속 ResultMessage 2번째가 오류·빈 응답 — 직전 답변(36자) 유지` 직후 `메시지 루프 종료 — 사유=gate_clear`, 그리고 가짜
  LLM에는 그 28ms 뒤 메인의 후속 호출이 도착했다(= 시작하자마자 `aclose()`로 죽었다). 턴 요약은 "모델이 알림 뒤 답변을 **갱신했다**"로
  거짓 기록했다.

### 원인 (한 문장)
`run()`이 알림 병합의 부산물인 빈 `ResultMessage(num_turns=0)`에도 `session.last_result_at`을 찍어, `_end_gate`의 `followup`("마지막 알림보다
늦은 결과가 있는가")이 실제 후속 답변 전에 풀렸고, 루프가 끝나 `aclose()`가 막 시작한 후속 답변과 CLI를 함께 죽였다.

더 깊은 원인: `followup`은 **CLI가 아직 일이 있는가를 우리가 시각으로 추정하는 장부**였다(루트 CLAUDE.md "중복 제어 금지"의 회색지대). CLI는
같은 사실을 `system/session_state_changed`(`running`/`idle`)로 알고 있었고 SDK도 그것으로 stdin 종료를 판정하지만(0.2.174 `Query._read_messages`),
그 프레임은 `sdk_host_only`로 우리에게 숨겨져 있었다. `early`(알림이 예고문보다 먼저 옴)는 장부로는 **원리적으로** 가릴 수 없다 — 예고문이
알림 뒤의 결과로 보인다.

다음 턴의 "실행 목록에 없다"는 결과다 — CLI 프로세스가 닫혀 알림이 모델에 닿지 못했고, resume한 새 CLI에는 그 에이전트가 없다.

### 해결 (근본 원인 제거 — 회피 아님)
1. **빈 결과는 후속 답변이 아니다** — `_translate`가 `bookkeeping`(성공 · `num_turns == 0` · 본문 없음)을 표시하고 `run()`이 터미널 이후의 그런
   결과는 `last_result_at`을 건드리지 않고 INFO로만 남긴다(`origin` 함께). 상태 신호가 없는 CLI에서도 `coalesced`를 고친다.
2. **CLI 자신의 실행 상태를 게이트의 1차 근거로** — `build_agent_env`가 `CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS=1`을 싣고 `_note_cli_state`가
   `session.cli_state`를 채운다. `_end_gate`: `pending` → `agents`(장부) → 상태가 보고됐으면 `running`인 동안 `cli_running`(무활동 상한
   `_CLI_RUNNING_IDLE_SECONDS` 600s = SDK 기본 run-end ceiling, 넘으면 WARNING 후 해제) · `idle`이면 해제 → 상태 미보고면 종전 `followup`.
   `idle`이 최종 결과보다 먼저 오는 순서(SDK 소스가 언급)에서도 결과를 버리지 않도록, 메인 AssistantMessage 뒤 ResultMessage가 아직이면
   (`answer_open`) `followup`으로 기다린다. 실측: 병렬 3개가 한꺼번에 끝나도 `idle`은 실제 후속 답변 **뒤**에 온다.
3. **"반영했다"는 답변으로만 판정** — `session.last_answer_at`(채택된 답변 시각)을 따로 두고 `run()`의 `model_integrated`와 `turn_summary`가 그것을
   본다. 알림 뒤 후속 답변이 **오류**로 끝나면 종전엔 "반영함"으로 세어 서버 수집분(알림 summary)을 버리고 예고문 + 오류만 나갔다.
4. **ack 문구 판정 복구** — CLI 2.1.310의 스폰 ack는 1044자라 `_BG_ACK_MAX_CHARS`(400)에 걸려 문구 판정이 한 번도 맞지 않았다(task_started
   바인딩 하나에 기대고 있었다). CLI 고정 접두 `_BG_ACK_PREFIXES`("async agent launched")로 시작하면 길이와 무관하게 ack.

두 층(1·2)은 각각 단독으로 `coalesced`를 고친다(층 하나씩 끈 실측). `early`는 2가 있어야만 고쳐진다.

### 검증
- **하네스**(`tools/harness/subagent_parallel.py`, 실 서버·실 CLI): 수정 뒤 전체 8 시나리오(coalesced · staggered · early · failed · foreground ·
  stop · resume · multi) 통과, `coalesced`·`early`·`multi` 3회 반복 통과, `DEEPASSIST_STEER=0` 통과. 중지는 즉시 `agent_complete` 1회 · CLI 자식 0 ·
  기록 회수.
- **음성 대조**: 수정 전 `deepassist/`로 같은 하네스 — coalesced 0/2 · early 0/2 · failed 0/2 · multi 0/6. 새 단위 테스트 16+1건 중 행동 테스트
  (coalesced 무상태 · early · 오류 후속 · 1044자 ack)가 수정 전 코드에서 실패. `answer_open` 가드만 끄면 `idle` 선행 테스트가 실패.
- 전체 `pytest` 통과. `tools/harness/server_stability.py`로 일반 턴 회귀(지연·누수) 확인 — 결과는 커밋 `검증` 절.
- ⚠ **미확인**: 운영 GLM(vLLM)에서의 불량률 — 각본 LLM은 응답이 즉시라 "후속 답변이 길게 생성되는 동안"의 상태 프레임 순서는 실측하지 못했다.
  모델이 첫 토큰 전 180s 넘게 침묵하는 경우는 상태 미보고 CLI에서만 문제다(`followup` 상한). 실제 VSCode 클라 end-to-end 미실시.

### 교훈 (재발 방지)
- **CLI가 이미 아는 사실을 시각으로 추정하지 마라.** "알림보다 늦은 결과가 있는가"는 CLI 내부의 큐를 우리가 다시 계산한 것이고, CLI가
  큐를 묶는 방식을 바꾸자 틀렸다. CLI가 내는 상태 신호가 있으면 그것을 받는다 — SDK가 숨기면 opt-in 노브를 찾는다.
- **"한 결과 = 한 답변"은 계약이 아니다.** ResultMessage는 CLI 명령 큐의 항목 하나가 끝났다는 뜻이고, 모델이 돌았는지는 `num_turns`가 말한다.
- **SDK를 올릴 때 이 하네스를 돌린다** — 이번 결함은 CLI 동작 변화(알림 병합)로 생겼고 단위 테스트는 손으로 만든 옛 순서만 재생했다.
  `tools/harness/subagent_parallel.py`를 SDK 고정 버전 상향 절차의 하네스 세트에 넣었다.

---

## 수정 파일을 되돌려도 모델은 몰랐다 — 클라가 보내는 `user_reject_change`를 서버가 받은 적이 없다
- **날짜** 2026-11-05 · 문서 점검(클라 CLAUDE.md "다음 턴에 LLM 피드백으로 주입" 서술 대조) 중 발견
- 관련: `ws/session.py` `note_change_feedback` · `prompts.change_feedback_note` · `orchestrator._augment_prompt` · `_turn_prompt_context` · `ws/handler.py` · `tests/test_change_feedback.py`

### 증상
수정 파일 카드에서 "되돌리기"를 누르면 파일은 원래대로 돌아가지만, 다음 턴의 모델은 그 사실을 몰라 같은 변경을 다시 시도할 수 있었다.
클라 CLAUDE.md는 "서버에 USER_REJECT_CHANGE를 보내 다음 턴에 LLM 피드백으로 주입"된다고 적고 있었다.

### 원인
클라 확장은 전신(G-TAS)에서 가져온 코드라 `user_reject_change` 송신부를 처음부터 갖고 있었다(2026-07-21 설계안도 "되돌리기 로직 재사용"이라고만 적었다).
DeepAssist 서버에는 **수신부가 구현된 적이 없다** — `protocol.py`에 타입이 없고 `ws/handler.py`는 모르는 타입을 무시한다(전체 이력 `git log -S`로 확인).
"되돌리기 취소"는 서버에 아무것도 보내지 않았다.

### 해결
서버가 두 메시지를 연결 단위(`Session.change_feedback`)로 모아 **다음 턴**에 모델에게 전한다 — 일반 턴은 프롬프트 앞, 스킬 턴은 `UserPromptSubmit` 훅
(슬래시가 0번 위치여야 한다). 전하는 순간(`_augment_prompt`) 비우므로 스킬 거절 등으로 그 전에 끝난 턴의 피드백은 다음 턴으로 넘어간다.
클라는 되돌리기 취소를 `user_unreject_change`로 알린다(v1.2.7) — 아직 전하지 않은 되돌리기와는 상쇄, 전한 뒤면 "다시 적용했다"로 전한다.
문구는 "같은 변경을 그대로 반복하지 말라 · 현재 내용을 먼저 읽어라"까지 — 확인을 구하라는 말은 넣지 않는다(prompts.py 규칙).

### 검증
- `tests/test_change_feedback.py` 9건 — handler 분기 · `_augment_prompt` 주입 · 훅 조립을 각각 지우면 해당 테스트가 실패(음성 대조).
- 실제 VSCode(code-server)에서 가짜 서버가 `Edit`를 위임 → 카드 "되돌리기"(파일 원복 + `user_reject_change` 도착) → "되돌리기 취소"(재적용 + `user_unreject_change` 도착).
- 미확인: 실제 LLM이 이 피드백을 어떻게 반영하는지(모델 행동, §11).

### 교훈 (재발 방지)
- **가져온 코드의 송신부는 수신부가 있다는 증거가 아니다.** 메시지 타입은 양쪽 목록(`protocol.py` ↔ `ws-client.ts`)을 대조할 것.
- 문서가 기능을 서술하면 그 기능이 **코드 어디서** 일어나는지까지 확인한다 — 이번 결함은 문서 점검에서 나왔다.

---


## LLM이 401·429·5xx를 주면 턴이 약 3분 아무 표시 없이 돌았다 — CLI 재시도(api_retry)를 중계하지 않았다
- **날짜** 2026-11-04 · SDK 0.2.174 · CLI 2.1.310
- 관련: `orchestrator._relay_api_retry` · `Session.turn_api_retry_statuses` · `tests/test_api_retry_relay.py` · `tools/harness/server_stability.py`(`faults`)

### 증상
실서버 하네스에서 가짜 LLM이 오류를 주게 하자 턴이 끝나기까지(`agent_complete` + 오류 카드) 이만큼 걸렸다.

| 응답 | 턴 길이 | LLM 요청 수 |
|---|---|---|
| 401 | 192초 | 11 |
| 429 | 190초 | 11 |
| 500 | 172초 | 11 |
| 529 | 178초 | 11 |
| 403 · 400 | 0.6초 | 1 |

그동안 클라에는 아무 프레임도 가지 않았다. 사용자에게는 무응답이고, 다시 보내면 `busy`다(ws/CLAUDE.md "거절은 무응답으로 체감된다").
기본 로그 레벨(WARNING)에서는 마지막 오류 전까지 서버 로그도 비어 있다. LiteLLM 키 오설정(`byok` — core-infra.md)이면 **모든 턴이** 이렇게 된다.

### 원인
CLI는 업스트림 오류에 스스로 재시도하고(1 + 10회) 그동안 `system/api_retry`(`attempt`·`max_retries`·`retry_delay_ms`·`error_status`·`error`)를 낸다.
`_translate()`는 이것을 "미처리 SystemMessage subtype" INFO 한 줄로만 남겼다.

### 해결
`_relay_api_retry`가 **오류 상태별 턴당 1회** `status_update` 한 줄(기존 타입 — 구버전 클라도 채팅 상태 줄로 그린다)과 WARNING 한 줄을 낸다.
401·403에는 키·LiteLLM 설정 안내를 붙인다. 재시도 횟수·간격(`CLAUDE_CODE_MAX_RETRIES`)은 **바꾸지 않았다** — CLI의 정책이고, 일시적 429·529는 재시도로 풀리는 것이 맞다.
음성 대조: 수정 전 코드에서 `tests/test_api_retry_relay.py` 5개 실패.

### 교훈 (재발 방지)
- "미처리 subtype" INFO는 **관측의 시작이지 끝이 아니다** — 새 subtype이 보이면 사용자 체감(턴이 얼마나 길어지나)을 재고 분류할 것.
- 오류 경로는 "끝났을 때 오류가 보이는가"만이 아니라 **"끝나기 전까지 무엇이 보이는가"**로도 잰다.
- 남은 판단: 401처럼 재시도로 풀리지 않는 오류에서 3분을 줄이려면 `CLAUDE_CODE_MAX_RETRIES`를 옵션으로 낮추는 안이 있다. 429·529의 회복력과 맞바꾸므로 운영 결정으로 남긴다.

## 대화 첫 1~2턴에 도구 없이 예고만 하고 종료 — CLI 2.1.304+가 MCP 도구를 지연 로딩(ToolSearch)해 첫 요청에 우리 도구가 없었다
- **날짜** 2026-10-26 · **기준 커밋** `57138b4` · 운영 SDK 0.2.160 · 사용자 신고(네 번째 재발)
- 관련: `deepassist/llm/env.py` `build_agent_env` · `orchestrator._warn_tool_search` · `tests/test_tool_search_off.py` ·
  `tools/harness/tool_search_probe.py`

### 증상
세션의 첫 번째나 두 번째 메시지에서 100자 미만 응답("~을 확인하겠습니다") · 도구 0 · 턴 종료가 반복됐다. barren 여섯 조건을 모두
만족하지만 도구를 시도하지 않아(`attempted=False`) INFO "(대화 턴)"으로만 찍혀 경고가 없었다. 다시 지시하면 그제서야 수행했다.

### 원인
CLI 2.1.304부터 MCP 도구를 **지연 로딩**한다(ToolSearch 모드). GLM 같은 모르는 모델명에도 켜진다. 첫 요청의 tools에는
`ToolSearch` · `DeferredToolPlaceholder`만 가고, 우리 워크스페이스 도구(전부 MCP `mcp__deepassist__*`)는 시스템 텍스트의
"deferred tools … Their schemas are NOT loaded — calling them directly will fail" 목록에 이름만 나온다. 모델이 ToolSearch를
먼저 부르지 않으면 도구를 쓸 수 없다. 한 번 불러오면(`tool_reference`) 그 대화의 이후 턴에는 도구가 실리므로 증상이 첫 1~2턴에
몰린다. 운영 확인: 증상 세션의 기록 파일에 위 문구가 있었다(사용자 확인).

실측(가짜 Anthropic 서버 + SDK 제어 프로토콜 흉내):
| CLI | 기본 | `ENABLE_TOOL_SEARCH=false` |
|---|---|---|
| 2.1.300 · 2.1.303 | 바로 실림 | 바로 실림 |
| 2.1.304 · 2.1.310 | **안 실림**(ToolSearch만) | 바로 실림 |

함께 배제한 것: MCP 연결 비차단 경합 — in-process MCP 응답을 3초 늦춰도 2.1.310은 tools/list를 기다린 뒤 요청했다.
게이트웨이 도구 호출 유실(`stop=tool_use` 경고 없음) · 출력 상한(`stop=max_tokens` 경고 없음)은 10-23과 같이 해당 없음.

### 해결
- `build_agent_env`가 `ENABLE_TOOL_SEARCH=false`를 언제나 싣는다(부모 환경 값도 덮는다). 불러오는 경로(`tool_reference` ·
  `defer_loading`)는 Anthropic API 전용이라 LiteLLM 뒤의 오픈웨이트 백엔드를 전제로 할 수 없다. SDK 동작은 env 옵션으로만 바꿨다.
- 판별 수단: `_warn_tool_search` — init의 `tools`에 `ToolSearch`가 있으면(지연 로딩이 켜졌을 때만 있다, 실측) WARNING.
  노브를 CLI가 바꾸거나 무시해도 로그에 드러난다.
- 하네스: `python tools/harness/tool_search_probe.py` — 서버 env로 PASS, 노브를 뺀 음성 대조로 판별력을 함께 본다. CLI를 올릴 때마다.
- 고정: `tests/test_tool_search_off.py`(수정 전 코드에서 8건 실패 확인).
- 운영 확인(2026-10-26, `42bd45a` 반영 뒤 · 사용자 보고): `pip install -r requirements.txt` → SDK 0.2.174 · 기동 로그
  `Claude Code CLI 2.1.310 — SDK에 함께 든 것 (…/_bundled/claude)` · `python tools/harness/tool_search_probe.py` **PASS**.
- 미확인: 운영 GLM에서 수정 전후 첫 턴 불량률 비교(`tools/harness/first_turn_ab.js`) · LiteLLM이 `tool_reference`를 어떻게 다루는가.
- 후속(같은 날, 근본): CLI가 배포 없이 바뀐 것 자체를 막았다 — `requirements.txt`를 `claude-agent-sdk==0.2.174`(CLI 2.1.310)로 고정하고
  `deepassist/sdk_cli.py`가 SDK에 함께 든 CLI를 `cli_path`로 넘긴다. 실제로 돈 CLI 버전은 턴마다 "CLI init" INFO와 `/api/health` `cli`에 남는다.
  사용자가 알린 운영 SDK는 0.2.160(함께 든 CLI 2.1.283 — 지연 로딩 전)인데 기록에는 지연 로딩 문구가 있었다. 실행 venv가 달랐거나
  함께 든 CLI 없이 PATH의 `claude`가 돌았다는 뜻이다. 운영 PATH의 `claude`는 2.1.210(지연 로딩 전)이었으므로(사용자 확인 — 뒤에
  `claude update`로 2.1.310, 서버는 쓰지 않는다) PATH 경로는 원인에서 멀어진다. 남는 추정은 "실행 venv의 SDK가 알려진 0.2.160보다
  새것이었다"이다(미확인 — 이제는 기동 로그의 CLI 줄과 `/api/health` `cli`로 늘 보인다).

### 교훈
- 도구가 전부 MCP인 구조는 CLI의 MCP 도구 정책(지연 로딩·연결 방식)에 통째로 기댄다 — CLI를 올리면 첫 요청 tools부터 잰다.
- "도구 0 · 짧은 응답 · end_turn"은 모델 행동(G1)으로 보이기 쉽다. 그 전에 모델이 **받은 tools**에 우리 도구가 있었는지 본다.
- 10-23 항목(G1으로 좁힘)도 같은 증상이다 — 운영 CLI가 2.1.304 이상이었다면 이 원인이었을 수 있다.

---

## 포그라운드 서브에이전트를 "백그라운드 스폰 확인"으로 기록·표시했다 — task_started의 is_backgrounded를 저장만 하고 보지 않았다
- **날짜** 2026-10-23 · **기준 커밋** `5ae3697` · SDK 0.2.173 · CLI 2.1.309 · 종단 실측(실제 서버 + 확장 실물 코드 하네스, Claude Sonnet 직결)

### 증상
`CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1`로 서버를 띄워 병렬 서브에이전트 4개를 돌리면 회수는 정상(4/4 `done`, ResultMessage 1개 — 모델이 결과를
ToolResult로 동기 수신)인데, 서버 로그는 스폰 직후 4개 모두 "서브에이전트 백그라운드 스폰 확인 — 완료 아님"을 찍었고 클라에는
`agent_activity{detail: "백그라운드 실행 중", background: true}`가 나갔다. 기록 파일로 보면 Agent의 tool_result는 완료 시점에 실제 보고를 싣고 왔다(진짜 포그라운드).

### 원인
CLI는 포그라운드 태스크에도 `task_started`를 보내고 `is_backgrounded: false`를 싣는다(실측). `note_task_started`는 그 값을 `info["background"]`에
저장만 하고 **무조건** `note_background_ack`를 불렀다. `note_task_progress`도 `background: True`를 하드코딩했다.
회수 판정(`is_background_ack`)은 `background`를 보므로 포그라운드의 진짜 완료를 ack로 오판하지는 않았다 — 틀린 것은 로그와 와이어 표시뿐이다.

### 수정
`note_task_started`: `background`가 거짓이면 스폰 ack를 내지 않고 "포그라운드 태스크 확인"을 남긴다. `note_task_progress`: 태스크의 실제 값을 싣는다.
고정 `tests/test_subagent_ack_detection.py`의 `test_foreground_task_started_is_not_announced_as_background`(수정 전 코드에서 실패 확인) ·
대조 `test_background_task_started_is_still_announced`. 실서버 재실행에서 로그가 "포그라운드 태스크 확인"으로 바뀌고 회수 4/4 `done` 유지.

### 남은 것
- 운영은 이 노브를 쓰지 않는다 — 모델이 `run_in_background`를 생략하면 백그라운드다. 다만 이번 실측에서 모델이 `run_in_background: True`를 **명시**한 턴이
  있었다(CLI 2.1.309의 Agent는 이 인자를 받는다 — 2026-07-29 "인자 없음" 기록은 그 시점 CLI 기준). 모델이 `false`를 주면 이 경로를 탄다.
- `prompts.py`의 "서브에이전트는 백그라운드로 뜬다 … 산출물은 완료 알림으로 온다"는 포그라운드에서는 사실이 아니다(모델은 문제없이 처리했다). 턴 요약의
  "모델이 알림 뒤 답변을 갱신했다"도 포그라운드에서는 CLI가 함께 보내는 알림을 센 것이다. 둘 다 미수정.

---

## 표지형 추가 지시를 Haiku가 절반 가까이 따르지 않았다 — 와이어는 completed, 모델은 "도구 결과 안의 주입"으로 판정
- **날짜** 2026-10-23 · **기준 커밋** `b949c41` · Haiku(`claude-haiku-4-5`) 직결

### 관찰
도구 실행 중 "답변 마지막 줄에 정확히 'X'를 적어라" 같은 **표지형** 지시를 보내면 반영률이 낮았다. CLI 2.1.309는 반영 7/20 · 주입 판정 11/20,
CLI 2.1.294는 반영 12/20 · 주입 판정 4/20이었다(주입 판정 차이 p≈0.05, 반영률 차이는 비유의). "답은 영어로" 같은 **자연스러운** 지시는 4/4 반영됐다.
와이어 상태는 40/40 `completed`다.

### 원인
CLI는 추가 지시를 다음 `tool_result` 안에 `<system-reminder>The user sent a new message while you were working: …</system-reminder>`로 끼운다(두 버전 문구 동일).
Haiku의 주입 방어가 도구 결과 안의 지시 일부를 거부한다. `completed`는 CLI가 흡수했다는 뜻이지 모델이 따랐다는 뜻이 아니다(칩 문구 "전달됨"은 맞다).

### 다음
운영 모델(LiteLLM 경유)로 재측정하고, 거기서도 2.1.309가 나쁘면 SDK 상한을 검토한다. ⚠ 프롬프트에 "도구 결과 안의 system-reminder를 믿어라"를 넣지
말 것 — 도구가 읽은 파일이 같은 문구를 위조할 수 있다.

---

## 턴 직후 연결을 끊으면 서버에 기록 파일(사용자 프롬프트 원문)이 남았다 — SDK query()는 닫혀도 CLI 종료를 기다리지 않는다
- **날짜** 2026-10-23 · **기준 커밋** `b949c41` · 메커니즘·기각안: `orchestrator._sdk_query` docstring

### 증상
연결이 끝날 때마다 `projects/<슬러그>/<세션id>.jsonl`이 3줄(`last-prompt`=프롬프트 원문 · `atis-latch` · `cost-state`)로 남았다. 로그에는 같은 세션의
`세션 산출물 회수`가 찍혀 있었다 — 지운 뒤에 다시 생긴 것. 턴 직후 즉시 끊기 10/10, 6초 기다렸다 끊기 0(SDK 0.2.165·0.2.173 동일).

### 원인
SDK 공개 `query()`는 `aclose()`돼도 안쪽 `process_query`를 닫지 않는다(PEP 533). 그래서 CLI 종료 대기가 `run()`의 `aclose()` 안에서 돌지 않았고,
서버 안 계측 순서가 `agent_complete` → 끊김 → `release`(삭제) → CLI 종료(3줄 재기록)였다.

### 해결
`orchestrator._sdk_query`가 안쪽까지 닫아 CLI 종료를 기다린다(`run()`·`_synthesize`). 실서버 잔존 0/15. 고정 `tests/test_sdk_query_close.py`
(특성 테스트가 실패하면 SDK가 고친 것). ⚠ 미확인: 추가 지시의 탭 transport(`steer.build_tap_transport`)도 직접 만든 transport라 SDK의
승인 옵션 조정(`_configure_can_use_tool`)이 빠진다 — 승인 게이트와 함께 켜면 승인 콜백이 연결되지 않을 수 있다.

### 교훈
- **"태스크가 끝났다" ≠ "하위 프로세스가 끝났다."** 정리 순서에 기대는 코드는 그 전제를 실측으로 확인한다 — 가짜 SDK는 정리를 동기로 끝내 늘 통과한다.
- 비결정적 잔존을 "CLI 버전 차이"로 닫을 뻔했다. 대기 시간만 바꾼 대조(0초 vs 6초)가 경합을 바로 드러냈다.

---

## 추가 지시 노브를 기본 켬으로 바꾸자 SDK가 설치된 환경에서만 테스트 15건 실패 — 가짜 오케스트레이터가 steer= 를 받지 않았다
- **날짜** 2026-10-23 · **기준 커밋** `b949c41`

### 증상 · 원인
`b949c41` 이후 SDK 0.2.160+ 설치 환경에서만 15건 실패 — 그 커밋은 SDK 없는 박스에서 검증했다. 광고 판정(`steer_supported()` = 노브 + **설치 SDK 버전**)이
참이면 handler가 `run(..., steer=)`로 부르는데, 테스트의 가짜 4곳은 `steer`를 받지 않아 `TypeError`로 실행 태스크가 죽었다.

### 해결
가짜 시그니처를 실제와 맞추고, `tests/test_fake_orchestrator_signature.py`가 가짜와 실제 `Orchestrator.run`의 인자를 정적으로 대조한다. README에 "SDK 설치 환경에서도 pytest".

### 교훈
노브 기본값을 바꾸면 켬 경로가 기본인 환경(SDK 설치)에서 전체 테스트를 돌린다. 테스트 결과가 설치 환경에 따라 갈리면 그 자체가 결함이다.

---

## "~을 먼저 확인하겠습니다."만 남기고 종료, 다음 메시지에서야 실행 — 세 번째 재발, 원인을 가를 stop_reason이 로그에 없었다
- **날짜** 2026-10-23 · **기준 커밋** `dae8256+` · **상태** 원인 후보 수정 · 운영 A/B 대기(아래 "후속")
- 관련: `orchestrator._translate`(`message_delta`) · `ws/session.py` `turn_stop_reasons` · `turn_summary._warn_on_stop_reason` ·
  `tests/test_stop_reason_capture.py` · `docs/observability/turn-summary-barren.html` §7·§10

### 증상
실측(RAG 키 수정 검증 중) — 지침을 보내면 "~을 먼저 확인하겠습니다." / "~을 수행하겠습니다." 한 줄 뒤 턴 종료(입력창 활성).
바로 "왜 실행 안해?" / "끝난거야?"를 보내면 "죄송합니다"와 함께 그제서야 정상 수행.

### 이전 신고와의 관계
같은 모양의 신고가 세 번째다. 앞선 둘은 **서버 쪽 원인**으로 확정됐다 — 2026-07-26(GLM "모델 조기 success", 뒤에 서브에이전트 ack 오인으로
재해석) · 2026-07-29(quiet 게이트가 브리지 침묵만 보고 30초에 턴을 끊음, `b0c50a9`~). **이번은 그 둘과 다르다**: 서브에이전트를 띄우지도,
도구를 부르지도 않았다(사용자 관측). quiet 게이트·ack 판정은 서브에이전트가 있을 때만 작동하므로 재발이 아니다. 턴 요약 기준으로
`위임도구 0 · 서브에이전트 0 · 응답 수십 자 · num_turns=1`, 그리고 짧은 응답은 `attempted=False`라 barren WARNING이 아니라 INFO
"(대화 턴)"으로 찍혀 **아무 경고도 남지 않는 턴**이다.

### 원인
G1(모델이 예고문만 내고 `end_turn`) · G2(게이트웨이가 도구 호출 유실) · G3(출력 상한) 중 G2·G3는 배제되고 G1(프롬프트)로 좁혀졌다 — 아래 "후속".

### 해결(관측) — 원인이 아니라 판별 수단
- `_translate`: `message_delta.delta.stop_reason`을 `Session.turn_stop_reasons`에 적재(메인 턴만, `begin_turn`에서 비움).
- 턴 요약에 `· stop=<마지막 stop_reason|?>` 상시 노출. `tool_use`인데 tool_use 블록 0개 → **WARNING(게이트웨이)** · `max_tokens` → **WARNING(상한)**.
  `DEEPASSIST_STREAM_PARTIAL=0`이면 `stop=?`(관측 불가 — 켜고 재현).
- 이번 신고는 RAG 키 수정(`3e70727`·`dae8256`)과 무관하다 — 그 변경은 knowledge 핸들러 안의 키 선택만 바꿨고 턴 흐름·스트림·프롬프트를 건드리지
  않았다(e2e 하네스로 핸들러 kwargs 종전 동일 확인).

### 후속(같은 날)
- 배제: vLLM(사용자 확인) · LiteLLM(실제 1.106.2로 응답 7종을 CLI까지 통과 — 호출 유실 없음) · 추론 설정(CLI 2.1.111~2.1.309 동일).
- v1.0.27(`8f4e953`)과 HEAD가 모델에 보내는 요청의 차이는 프롬프트(`2b78a39`·`9487dc6`)와 도구 스키마뿐이었다.
- 원인 후보: "이번 턴을 단위 경계에서 마쳐라 … 다음 메시지를 받으면 이어간다" — 멈춤과 "다음 메시지에서 재개"를 함께 설명한다. 제거했다
  (`test_guide_never_permits_ending_the_turn_midway`).
- 미확인: Haiku로는 재현되지 않는다. 운영 GLM에서 `tools/harness/first_turn_ab.js`로 수정 전후 비교 필요.
- 참고(실측): 도구 호출이 추론(reasoning) 안에 갇히거나 본문 마크업으로 새도 같은 증상 + `stop=end_turn`이라 서버 로그로는
  구분되지 않는다 — 그때는 LiteLLM/vLLM 원시 응답을 본다.
- 참고(실측): LiteLLM 1.106.2는 `openai/` 모델의 `/v1/messages`를 vLLM `/v1/responses`로 보낸다 — Chat Completions로 고정하려면
  `use_chat_completions_url_for_anthropic_messages: true`.

### 교훈
- 스트림 이벤트는 "렌더용"으로만 보지 말 것 — `message_delta`는 SDK 객체가 버린 메타(stop_reason·usage)가 유일하게 지나가는 자리다.
- 지침으로 턴을 끝내라고 시키지 마라 — 모델은 그 경계를 첫 응답에 적용할 수 있다.
- 문제 없던 릴리즈와 모델이 받는 요청 전체를 diff하면 후보가 빨리 준다.

---

## 추가 지시 턴 요약이 중지한 턴의 유실을 "유실 0"으로 적었다 — 요약이 steers 확정보다 먼저 찍힌다
- **날짜** 2026-10-12 · **상세** `docs/design/mid-turn-steering.html` §13 "실제 VSCode 실동작 검증" · §15 개정 5

### 증상
실제 VSCode + 실제 모델(haiku)로 "추가 지시가 대기인 채 중지"를 돌리자, 클라 칩과 `agent_complete.steers`는 `dropped/stopped`(유실)인데 서버 턴 요약은
`추가지시 1건(전달 0 · 유실 0) · 중지됨`이었다. 이 줄은 운영에서 추가 지시 유실률을 볼 지표다.

### 원인
`orchestrator.finish_turn`이 `log_turn_summary`(→ `turn_summary.steer_note` → `SteerChannel.counts()`)를 먼저 부르고, 그 뒤에 `channel.summary()`로
미종결을 `dropped`로 확정한다. `counts()`는 상태가 이미 `dropped`인 것만 셌다 — CLI로 흘려 `queued`·`started`인 채 닫힌 지시는 로그 시점에 아직 `dropped`가 아니다.

### 해결
`counts()`가 닫힌 채널에서는 `summary()`와 같은 규칙(미종결 = 유실)으로 계산해 센다(상태는 바꾸지 않는다). 재현 테스트
`tests/test_steer_channel.py::test_counts_agree_with_summary_after_close` — 수정 전 `(3, 2, 0)` 대 와이어 `완료 1 · 유실 2`로 실패. 실서버 재확인: 같은 시나리오의
로그가 `전달 0 · 유실 1 · 중지됨`.

### 교훈 (재발 방지)
- **같은 사실을 두 곳에서 세면 규칙도 한 곳이어야 한다.** 와이어용 확정(`summary`)과 로그용 집계(`counts`)가 각자 규칙을 가져, 호출 순서 하나로 서로 다른 말을 했다.
- **재현 테스트는 실제 경로의 상태를 만들어야 한다.** 처음 쓴 테스트는 항목을 입력 스트림으로 흘리지 않아 `close()`가 곧바로 `dropped`로 바꿨고, 결함이 있는데도 통과했다 —
  "흘려보낸 뒤 닫는다"가 실제 중지 경로다.
- 단위·끝단 테스트는 와이어(`agent_complete.steers`)만 봤다. 로그도 계약이다 — 운영 판단에 쓰는 줄은 와이어와 대조하는 검증에 넣는다.

## 승인 게이트를 켜면 승인 카드가 그려지지 않았다 — 서버는 `id`, 카드는 `request_id`를 보았다
- **날짜** 2026-10-11 · 문서 점검 중 발견(기본 꺼진 경로라 사용자 영향 없음)
- 관련: `orchestrator.approval_request_payload` · `_make_can_use_tool` · `protocol.APPROVAL_RESOLVED` · 클라 `webview/chat/main.js` `handleApprovalRequest` ·
  `tests/test_approval_gate.py` · 클라 `test/chat-approval-gate.test.js`

### 증상(잠재)
`DEEPASSIST_APPROVAL_TOOLS`를 켜면 서버가 `approval_request`를 보내지만 채팅에 카드가 나타나지 않고, 서버는 대기 상한
(`TOOL_MAX_TIMEOUT`, 기본 1800초)까지 기다린 뒤 거부했다. 카드가 그려졌더라도 "N초 무응답 시 **자동 승인**"이라고 적어 실제 동작(거부)과
반대를 약속했고, 내용은 Plan Mode용 기본 문구라 어떤 도구를 묻는지 보이지 않았다.

### 원인
카드는 전신(Plan Mode 승인)의 계약 — `request_id` · `title` · `summary` · `timeout_seconds` — 을 기대했는데, 승인 게이트는 브리지 관례대로
`{tool_name, input, id}`만 보냈다. 응답 방향(`id`)은 양쪽이 맞아 테스트·리뷰에서 드러나지 않았고, 경로가 기본 꺼짐이라 실행된 적이 없었다.

### 해결
서버가 카드 계약을 지킨다(`approval_request_payload` — `id`=`request_id`, 도구·인자를 담은 `title`·`summary`, 실제 대기 시간, `on_timeout: "reject"`).
무응답이면 거부와 함께 `approval_resolved`로 카드를 닫는다. 카드는 `id`도 받고, 무응답 문구를 `on_timeout`에서 읽는다(없으면 종전 "자동 승인").
실 CLI로 3조건에서 콜백이 불림을 처음 확인했다 — 승인 → 위임 실행, 거부 → 위임 없음, 무응답 → 거부 + 카드 닫힘. 실제 VSCode에서도 카드 렌더·승인·시간 초과 닫힘을 봤다.

### 교훈
- 한 번도 켜 본 적 없는 경로의 계약은 **양쪽 소스가 아니라 실제 프레임**으로 확인한다 — 받는 쪽이 조용히 무시하면 테스트는 둘 다 통과한다.
- ⚠ 이 게이트는 **기본 꺼짐으로 둔다** — 제품의 기본 흐름은 "모순·비가역 변경이 아니면 묻지 않고 진행"이다(2026-10-11 사용자 지시).

## 복원 뒤 첫 턴이 스킬 턴이면 중단 안내가 모델에 닿지 않았다 — CLI는 이어가는 세션에서 첫 턴의 시스템 프롬프트를 다시 쓴다
- **날짜** 2026-10-11 · 세션 기록 복원 × 스킬 복합 실검증(실제 VSCode 1.137 + 실서버 · CLI 2.1.294 · SDK 0.2.165 + 가짜 LLM)에서 발견
- 관련: `deepassist/hooks.py` · `orchestrator._build_options` · `_augment_prompt` · `tests/test_sdk_hooks.py` · `tests/test_skill_turn.py`

### 증상
스킬 턴 도중 연결이 끊기고 복원된 뒤, 사용자가 **스킬로** 다음 턴을 시작하면 모델이 중단 안내("마지막 도구가 실제로는 실행됐을 수
있다 — 다시 하기 전에 현재 상태를 확인하라", ADR-0007의 안전장치)를 받지 못했다. 일반 턴·자동 이어가기는 안내가 본문 앞에 실려 정상이었다.

### 원인
슬래시는 0번 위치여야 디스패치되므로 스킬 턴의 안내는 `system_prompt.append`에 두었다. 그런데 CLI는 **이어가는 세션(resume)에서 첫 턴의
시스템 프롬프트를 기록 파일에서 다시 쓰고, 이후 턴에 바꾼 `append`를 버린다** — 턴마다 다른 표식을 넣은 프로브에서 2·3번째 resume 턴
요청에 첫 턴의 표식만 있었고, 그 표식은 세션 기록 jsonl에 들어 있었다. 복원된 대화는 언제나 resume이라 이 경로는 한 번도 동작하지 않았다.
서버 쪽 값은 맞았다(임시 로그로 `_build_options` 시점 `restored_interrupted=True` · 플러그인 경로 확인) — 단위 테스트는 서버가 넘기는
옵션까지만 보므로 통과했다.

### 해결
안내를 `UserPromptSubmit` 훅의 `additionalContext`로 싣는다(그 턴에만). 프로브로 새 세션 · resume · 스트리밍 입력 모두에서 그 턴 메시지에
실리고 슬래시 디스패치가 유지됨을 확인했고, 훅 없는 대조에서는 실리지 않았다. 훅 코드(승인 게이트 keep-alive 포함)는 `deepassist/hooks.py`
한 곳으로 모았다(`build_hooks`). 테스트: 변경 전 orchestrator에서 2건 실패(안내 위치 · `HookMatcher` 위치), 두 이벤트를 같은 키로 조립한 변이에서 2건 실패.

### 교훈
- **턴마다 달라야 하는 글을 시스템 프롬프트에 두지 말 것** — 이어가는 세션에서는 첫 턴의 것만 닿는다. 환경 안내(`session_context_note`)도
  같은 제약을 받는다(세션 첫 턴의 값으로 고정 — 지금까지 드러난 문제는 없다).
- 옵션 조립을 단위로 고정해도 **CLI가 그 옵션을 실제로 쓰는지**는 별개다. SDK·CLI 경계의 계약은 요청 본문을 보는 실측으로 확인한다.
- 프로브의 판정식은 **턴마다 다른 값**으로 — 같은 접두사만 보면 이전 턴의 값이 남아 있어도 통과한다(이번 프로브 초안이 그랬다).

## 서브에이전트 완료 인식 재검증 — SDK 하한이 전제를 보장하지 않았고, ack 판정과 task_updated 처리에 구멍이 있었다
- **날짜** 2026-10-05 · **기준 커밋** `106ad6f+` · **선행** 2026-09-16 항목(아래) · 테스트
  `tests/test_sdk_version_gate.py` · `tests/test_subagent_ack_detection.py` · `tests/test_subagent_task_updated.py`

### 증상 (검증 요청)
"완료된 서브에이전트를 인식하지 못하거나 결과를 잃어버리는 현상"의 2026-09-16 수정이 다양한 관점에서
충분한지 재검증을 요청받았다. 신고된 재발은 없었고, 코드 읽기·SDK 소스/CHANGELOG 대조·가짜 세션 재현으로
구멍 셋을 찾았다. 셋 다 **원래 증상(에이전트가 돌고 있는데 턴이 닫혀 aclose로 죽는다 / 턴이 끝나지
않는다)**으로 이어진다.

### 원인
1. **SDK 버전 하한이 수정의 전제를 보장하지 않았다.** 수정의 전제 "첫 ResultMessage 뒤에도 SDK가 stdin을
   열어 둔다"는 **0.2.127**부터다(SDK CHANGELOG: "no longer closes stdin on the first result frame when
   background tasks are in flight"; 0.2.160이 "서브에이전트가 결과 직전에 끝난 경우"를 보강). 리포 하한은
   `>=0.1.60`이었다. 0.1.50 설치본의 `wait_for_result_and_end_input`이 위임 MCP 서버가 있으면 첫 result
   에서 `end_input()`하는 것을 소스로 확인했다 — 그 범위 설치본에서는 코드가 맞아도 증상이 그대로다.
   서버는 설치 버전을 로그에 남기지 않았고 09-16 항목도 "서버 SDK 버전 미확인"으로 남겨 두었다.
2. **스폰 ack를 소요시간 1.0s 하나로 판정했다.** ack ToolResult가 1.2s 뒤 도착하는 상황을 재현하자
   `turn_agents={'done':1}`, `collected_outputs=['Async agent launched successfully…']`, `_end_gate → None`.
   에이전트가 돌고 있는데 턴이 닫히고, 뒤에 온 진짜 알림은 "추적 밖"으로 버려졌다. `task_started`가 이미
   task_id를 묶어 둔 사실을 판정에 쓰지 않았다. 서버 이벤트 루프 지연·다중 사용자 부하·CLI 지연이면
   1.0s는 쉽게 넘는다.
3. **터미널 `task_updated`만 오면 최대 1800s 기다렸다.** updated는 알림이 뒤따를 것을 전제로 무시했고,
   알림 누락은 `background_tasks_changed` 대조에만 의존했다. 둘 다 없으면 게이트가 `agents`를 유지해
   drain 무활동 예산까지 턴이 열려 있었다(재현). SDK CHANGELOG 0.2.101이 "알림 없이 task_updated로 끝나는
   경우"를 명시한다 — 가정 밖이 아니라 알려진 경로다.

### 해결
1. `requirements.txt` 하한 **`>=0.2.160`**. `subagent.py`에 `_SDK_MIN_FOR_BG_NOTIFICATIONS=(0,2,127)`·
   `_SDK_RECOMMENDED=(0,2,160)`·`installed_sdk_version()`(배포판 메타데이터만, SDK import 없음)·
   `sdk_version_warning()`. `main.py` lifespan이 기동 때 버전을 남기고 전제 미달이면 WARNING,
   `/api/health`에 `sdk_version` 필드 추가(추가만). 테스트가 requirements 하한 ≥ 코드 권고를 대조한다.
2. `subagent.is_background_ack(info, result_block, dur)` — ① task_started가 **백그라운드**로 묶었다
   (`task_id`+`background`; 포그라운드 `is_backgrounded=False`는 제외 — 동기 완료를 ack로 보면 영원히
   산다) ② 본문이 **짧고**(≤400자) CLI 고유 스폰 확인 문구(`_BG_ACK_HINTS`: "async agent launched"·"you
   will be notified"·"started in background") ③ 소요시간 < 1.0s. `_translate`·`end_subagent`가 같은 함수를
   쓴다. ⚠ 첫 구현의 시그니처는 "launched successfully"·"running in the background" 같은 **일반 어구**였고
   재검증에서 "Server launched successfully…"라는 동기 에이전트의 진짜 보고를 ack로 오판함을 재현했다
   (그 에이전트는 영원히 살아 게이트가 안 풀린다) — CLI 고유 표현 + 길이 상한으로 좁혔다.
3. `note_task_terminal`: 터미널 updated는 `terminal_seen_at`·`terminal_status`를 찍고,
   `reconcile_missing_agents`가 유예(5s) 뒤 알림이 없으면 `incomplete`로 마감(사유에 status 명시).
   `missing_since`와 독립 신호 — live 목록이 다시 보여도 되돌아가지 않는다. 알림이 유예 안에 오면 종전과
   같다(done + summary).

### 검증
- 음성 대조: 수정 전 `subagent.py`·`orchestrator.py`·`requirements.txt`로 새 테스트 3파일을 돌려 실패 확인
  (ack 늦은 도착 → done으로 셈 · 터미널 updated → 유예 뒤에도 `agents` · 하한 0.1.60 < 권고).
- 기존 `test_subagent_notifications.py`(27)·`test_subagent_lifecycle.py` 전부 통과 — ack 즉시 판정·
  updated 즉시 미마감·live 목록 대조 등 종전 계약 유지.
- ⚠ **미확인**: 실서버 설치 SDK 버전(기동 로그 `claude-agent-sdk x.y.z` 또는 `/api/health`의 `sdk_version`
  으로 확인할 것). 하한 상향 뒤 옵션 kwarg 호환(§11)은 SDK 스모크로 재확인 필요. ack 문구는 CLI 2.1.272
  실측 형태이고 바뀌면 ①③이 받는다.

### 교훈 (재발 방지)
- **"수정했다"의 전제가 외부 버전에 있으면 그 버전을 하한으로 못 박고 기동 때 확인한다.** 09-16 수정은
  SDK 동작 변경 위에 서 있었는데 하한은 다른 이유(skills 옵션)로 정해진 옛 값이었다.
- **단일 임계값 판정은 부하에서 깨진다.** 관측 가능한 독립 근거가 둘 이상 있으면 함께 쓴다(시간 + 바인딩 + 문구).
- **"X가 뒤따른다"는 가정에는 상한을 둔다.** updated → notification이 정상 순서여도, 안 오는 경우의 종료
  시각이 1800s면 그것은 안전망이 아니라 멈춤이다.

---

## 컨텍스트 한도 초과가 반복 — 지침은 전량 읽기를 시켰고 나눠 읽을 인자는 선언돼 있지 않았다
- **날짜** 2026-09-27 · **기준 커밋** `ec6de4f` · **교차** [tools.md](tools.md) ·
  결정 `docs/adr/0010-delegated-tool-range-args.html` · 남은 원인 `docs/adr/0009-context-window-knob.html`
- 파일 `deepassist/prompts.py`(`[컨텍스트 한도]`) · `deepassist/tools/registry.py`(`_READ_SCHEMA`) ·
  `deepassist/tools/delegated.py`(`_clamp_range_args`·`_read_continuation_hint`) · `deepassist/config.py` ·
  테스트 `tests/test_tool_range_args.py`

### 증상
모델의 컨텍스트 한도(max context length)를 넘겨 턴이 오류로 끝나는 일이 반복됐다. 한 번 넘으면
`resume`이 같은 기록을 다시 붙이므로 그 대화는 복구되지 않는다 — 새 대화만이 탈출구다.

### 원인
읽는 양을 줄이라고 지시하려 했더니, 지금의 지침과 도구가 **그 반대로** 짜여 있었다.

1. **지침이 전량 읽기를 시켰다.** `[폴더/프로젝트 리뷰 방법]`이 "glob `**/*` → 목록의 각 파일을 read"였다.
2. **나눠 읽을 수단이 없었다.** `read`는 어떤 파일이든 첫 500줄만 돌려주는데 `start_line`/`end_line`이
   스키마에 선언돼 있지 않아 모델이 나머지를 요청할 수 없었다(클라는 전부 지원한다 — ADR-0010).
   그래서 "큰 파일은 나눠 읽어라"는 **실행할 수 없는 지시**가 된다.
3. **지침과 오류 안내가 없는 인자를 가리켰다.** "glob의 limit 인자를 키워라", "read의
   start_line/end_line …" — 컨텍스트가 터진 바로 그 순간의 복구 안내가 실행 불가였다.
4. **서브에이전트에 지침이 닿는지 알 수 없다.** 시스템 프롬프트의 도구 지침을 서브에이전트가
   받는지는 확인하지 못했다(§11 미검증).

### 해결
- **지침** — `[컨텍스트 한도]` 절 신설(읽기 전에 좁힌다 · grep으로 찾고 구간만 읽는다 · 작업을 작은
  단위로 나눈다 · 못 끝내면 끝낸 범위와 남은 범위를 밝힌다). 폴더 리뷰는 "고른 파일만". 서브에이전트는
  범위를 작게, 보고는 요약으로.
- **범위 인자 선언**(ADR-0010 구현) — `read`의 `start_line`/`end_line`/`max_lines`, `grep`의
  `include`/`max_matches`, `glob`의 `limit`. 실효 기본값은 그대로다.
- **상한** — `_clamp_range_args`가 `config`의 값으로 줄인다. 인자만 열고 상한을 빠뜨리면 즉시 악화된다.
- **이어 읽기 안내** — 파일의 일부만 읽혔으면 결과 본문에 `start_line=<다음 줄>`을 붙인다. 도구 설명에도
  같은 내용을 넣었다. 이 둘은 도구를 부른 쪽이 누구든 읽는다.

### 검증
- `tests/test_tool_range_args.py` 78건 + 전체 테스트 통과. **음성 대조** 8종(방어를 하나씩 뺀
  복사본에서 해당 테스트가 실패) 확인.
- **교차 검증** — 확장의 실제 `ToolExecutor`를 띄워 서버가 만든 인자를 실행시켰다. 인자를 생략한
  read/glob/grep은 수정 전 요청과 결과가 **같다**(실효 기본값 불변). 안내가 준 `start_line`만
  따라가면 1,730줄 파일(4회)과 7MB·9만 줄 파일(181회)이 **빈틈·중복 없이** 모인다.
  이 실행이 결함 둘을 찾았다 — 단위 테스트는 클라 출력을 문자열로 흉내낼 뿐이라 통과하고 있었다:
  ① `start_line`이 `end_line`보다 크면 클라가 본문 없는 헤더(`줄 900-800/1731`)를 돌려주고 안내가
  엉뚱한 다음 줄을 가리켰다 → 끝을 버리고 시작부터 읽는다. ② 클라는 줄 수를 `split('\n')`으로 세어
  개행으로 끝나는 500줄 파일이 `/501`로 온다 → "1줄을 읽지 않았다"가 아니라 마지막 빈 줄일 수
  있다고 말한다.
- 실제 SDK(0.1.50)로 서버를 만들어 모델에게 나가는 스키마를 확인 — `read`의 `required`가
  `["file_path"]` 하나. 0.2.160은 소스에서 같은 통과 규칙을 확인.
- ⚠ **미확인** — 실모델이 잘림을 보고 `start_line`으로 이어 읽는지, 한도 초과 빈도가 실제로 줄었는지는
  재지 않았다. 도입 전후로 턴 요약의 `turn_tool_calls`와 입력 토큰(`format_usage`)을 비교할 것.

### 교훈 (재발 방지)
- **지침을 쓰기 전에 그 지시가 실행 가능한지 본다.** 모델이 부를 수 있는 것은 스키마에 선언된
  인자뿐이다. 지침·오류 안내가 가리키는 인자는 테스트로 스키마와 대조한다.
- **상대가 만드는 문자열에 기대는 코드는 상대를 실제로 돌려 본다.** 흉내낸 문자열로 쓴 테스트는
  내가 아는 형태만 통과시킨다 — 뒤집힌 구간과 끝의 빈 줄은 클라를 돌려 보기 전에는 몰랐던 형태다.
- **모델이 읽어야 할 말은 읽는 자리에 둔다.** 시스템 프롬프트는 턴 시작에 한 번, 메인 세션에만 읽힌다.
  잘린 결과의 다음 수는 그 결과 안에 둔다.
- ⚠ **이것은 완화다.** CLI는 모르는 모델의 창을 200,000토큰으로 가정하고 180,000에서 압축한다.
  엔드포인트가 그보다 짧게 서빙 중이면 압축이 걸리기 전에 업스트림 400이 먼저 터진다 — 모델이 아무리
  아껴 읽어도 긴 대화는 결국 같은 자리에서 죽는다. 창을 맞추는 것이 수정이다(ADR-0009, 서빙 길이 실측 뒤).

## 백그라운드 서브에이전트가 다 끝나도 메인이 완료 알림을 영원히 기다림 — 종료 게이트가 첫 ResultMessage에서 프로세스를 닫았다
- **날짜** 2026-09-16 · **회귀 테스트** `tests/test_subagent_notifications.py`(27건) · **재현/실측** 세션 스크래치 `repro/`

### 증상
큰 파일 검토를 병렬 서브에이전트로 돌렸다. UI에는 **모든 에이전트가 상황 보고를 마치고 최종 완료
보고까지 했는데**, 메인은 계속 "에이전트 완료 알림을 기다리는 중"에 머물렀다. 여러 번 기다리고
확인한 끝에 사용자가 **직접** 에이전트 완료를 확인해야 했다(입력창이 실질적으로 잠긴 셈).

### 재현 (CLI 2.1.272, print+stream-json — SDK가 띄우는 것과 동일)
- **A**: 백그라운드 `Agent` 2개 스폰 후 "완료 알림을 기다리겠습니다"로 턴 종료 → Agent ToolResult는
  0.1s ack, 첫 `ResultMessage`는 **stash되어 30초 뒤** 도착, 알림마다 **후속 `ResultMessage`가 하나씩 더**.
- **C**: A와 같되 그 발화 직후 CLI에 SIGTERM(=orchestrator의 `aclose`) → 서브에이전트 작업 중 사망.
- **B1**: C 세션을 `--resume`해 "다 끝났어?" → CLI가 두 에이전트를 `stopped "didn't finish before the
  previous session ended"`로 통지, 모델 첫 답 **"아직 끝나지 않았습니다 … 완료 알림이 오면 정리하겠습니다"**
  (= 사용자가 본 문장).
- **B2**: A 세션 resume해 회수 도구 호출 → `TaskList`=`No tasks found`, `TaskOutput(agentId)`=`No task
  found`, `TaskGet`=`Task not found`. **완료한 에이전트도 목록에 없다.**

### 원인 (한 문장)
백그라운드 서브에이전트의 완료는 **같은 CLI 프로세스 안에서** `task_notification`으로 모델을 다시
깨우는 방식으로만 돌아오는데, `orchestrator._end_gate`가 **첫 `ResultMessage`에서 서브에이전트를
기다리지 않고** `aclose()`로 프로세스를 닫아 그 알림 경로를 없앴다. 그 근거였던 "터미널 이후엔 CLI가
도구 결과를 못 받는다"는 **첫 result에서 stdin을 닫던 옛 SDK** 전제였고, 현행 SDK(0.2.x)는 in-flight
태스크가 없을 때까지 stdin을 연다(claude-agent-sdk #1088). 겹친 하류 결함들:
- **완료 신호를 못 봄** — `_translate`가 `task_notification`(SDK `TaskNotificationMessage`/`system`
  서브타입)을 버렸다. 종료를 Agent ToolResult로만 기다리니 모든 에이전트가 `incomplete`로 마감됐다.
- **회수 절차가 이 CLI에서 성립 안 함** — `prompts.py`의 `TaskList→TaskOutput` 지시는 작업 보드용이라
  에이전트를 못 본다(B2). 하네스 Agent 도구 설명("you'll be notified … say it's still running")이
  프롬프트의 "턴을 넘어 재개되지 않는다"와 정면 충돌해 모델이 도구 설명을 따랐다.
- **후속 ResultMessage 오인** — 알림에 깨어난 메인 모델의 후속 답변을 "서브에이전트 산출물"로 보고
  `_synthesize`에 되먹였다(실제로는 이미 종합된 최종 답변).

### 수정 (근본 원인 제거 — 회피 아님)
- **A. 알림 기반 라이프사이클**(`subagent.py`) — `note_task_started`(tool_use↔task_id, 모르는
  id면 SendMessage 재개로 보고 새 항목 생성) · `note_task_progress`(진행 신호) ·
  `note_task_terminal`(status 매핑 `completed→done`/`failed→error`/`stopped·killed→stopped`,
  `summary`=최종 발화 보존) · `note_background_tasks`+`reconcile_missing_agents`(알림을 놓친 항목을
  live 목록 대조로 유예 뒤 `incomplete` 마감 — 무한 대기 방지). `_translate`가 **subtype으로 분기**해
  `SystemMessage`/전용 클래스 두 형태를 모두 받는다(§11).
- **B. 종료 게이트가 서브에이전트·후속 답변을 기다린다**(`orchestrator._end_gate`) — 진행 중인
  서브에이전트면 `agents`, 마지막 알림보다 늦은 ResultMessage가 아직 없으면 `followup`을 반환해
  턴을 연다. 무활동 창(`_DRAIN_BUDGET_SECONDS`)·절대 상한(`_SUBAGENT_COLLECT_MAX_SECONDS`)·후속
  대기 상한(`_NOTIFICATION_FOLLOWUP_SECONDS`)으로 클램프.
- **C. 후속 ResultMessage = 최종 답변 갱신** — 옛 "collected로 모아 _synthesize" 경로 대신, 터미널
  이후 ResultMessage로 `result_payload`를 갱신한다. 서버 수집분은 **모델이 알림 뒤 답을 갱신하지
  못한 경우**(drain 예산 초과·스트림 파손)의 폴백으로만 쓴다. 알림이 없던 **옛 CLI 동기 경로**는
  `turn_harvests==0`이면 서버 수집을 살리는 종전 안전망을 그대로 보존.
- **D. 프롬프트 정정**(`prompts.py`) — TaskList/TaskOutput 조회를 **금지**하고("No tasks found만
  돌려준다"), 결과는 완료 알림으로 오며 서버가 모든 에이전트 완료까지 턴을 열어 둔다고 명시.
- **E. resume 프리앰블 무시** — resume 직후 CLI가 미완 에이전트 통지 뒤 내놓는 **빈
  `ResultMessage`(num_turns=0, 본문 없음, 모델 발화 전)**를 터미널로 보지 않는다. 실패·실제 빈 답변은 종전대로.
- **F. 디스크 폴백 ③** — 현행 레이아웃 `<메인sid>/subagents/agent-<taskId>.jsonl`(자기 session_id가
  없어 ①로는 못 닿는다)을 mtime 경계로 읽는다. `tasks/<taskId>.output`은 이 파일로의 심링크라 따로 읽지
  않고(읽으면 같은 산출물이 두 번 실린다), ②(sidechain 혼재)는 ①이 0건일 때만 본다 — 같은 이유.
- **G. 알림 순서** — CLI는 `task_changed → task_updated → task_notification`(0.1s 간격) 순으로 보낸다.
  `task_updated`에서 마감하면 뒤따르는 `task_notification`의 summary를 잃는다(`tests/test_subagent_notifications.py`).

### 검증
- **음성 대조**: 실측 B1 스트림을 옛 게이트(위임 왕복만 대기)로 재생하면 **예고문으로 종료**(=신고
  증상), 새 게이트로는 서브에이전트 완료까지 대기. 단위 테스트 `test_negative_control_old_gate_ends_with_placeholder`가
  이를 고정 — 이 테스트가 실패하면(옛 게이트로도 정상 종료) 다른 테스트의 판별력이 없다는 뜻.
- **in-order 재생**: 손으로 만든 진짜 wire 순서 스트림(spawn→예고문 result→알림→후속 result)에서
  최종 답변이 **알림 뒤 후속 답변**이고 종료 통지 1회(`test_final_answer_is_the_post_notification_result`).
- **회귀 방어**: 짧아도 모델이 종합한 답은 서버 dump로 안 덮음 · 옛 CLI 동기 경로 안전망 보존 ·
  서브에이전트 없는 평범한 턴은 종전처럼 첫 result에서 즉시 종료(<5s) · 알림 없는 병리 케이스는
  reconcile로 유한 종료. 신규 27건 + 전체 스위트 **524 passed, 15 skipped**.
- **미확인(§11 명시)**: ① 서버 설치 SDK/CLI 버전(요구 `>=0.1.60`) — 실측은 이 박스의 2.1.272다.
  실서버가 더 낮으면 `task_notification`이 다른 형태일 수 있다. ② 실서버 end-to-end(VSCode 클라 연결).
  ③ 캡처 파일(A/B1)은 stream-json이 `result`를 파일 끝에 몰아 써서 **파일 순서 재생으로는 result/알림
  interleaving을 재현 못 한다** — 그래서 순서 검증은 in-order 단위 테스트가 담당한다.

### 교훈 (재발 방지)
- **"기다릴 경로가 없다"는 SDK 버전에 종속된 판정이다.** 2026-07-30에 서브에이전트 대기를 폐지한
  근거가 그새 뒤집혔는데(SDK가 stdin을 열게 됨) 그 전제가 코드에 굳어 있었다. **완료가 어느 채널로
  오는지**를 SDK 버전마다 실측으로 재확인한다.
- **하네스가 모델에게 주는 지시(도구 설명)가 우리 프롬프트를 이긴다.** "TaskOutput으로 회수하라"는
  실행 불가능한 지시였고, 하네스는 "알림을 기다리라"고 정반대로 안내했다. 프롬프트는 하네스 실제
  동작과 **일치**시켜야지 맞서면 진다.
- **비결정 증상은 경합의 지문**이라 했지만, 이번은 반대로 **결정적 재현**(클릭=항상 실패)이었다 —
  그럴 땐 로그 추측 말고 CLI를 직접 돌려 스트림을 떠서 본다.

## SDK stdout 프레임 1MB 상한에 걸려 턴이 통째로 사망 — 그리고 아무도 그 사실을 말하지 않았다
- **날짜** 2026-09-03 · **기준 커밋** `2d0d974` · **판정 절차** `docs/observability/sdk-stream-broken.html`

### 증상
대규모 코드 리뷰 도중 턴이 **답도 오류도 없이** 중간에서 멈췄다. 채팅에는 리뷰가 쓰다 만 채로
남고 이유가 없다. 이후 무엇을 입력해도 반응이 없어 사용자에게는 **세션이 죽은 것**으로 보였다.
서버 로그에만 한 줄:

```
Exception: Failed to decode JSON: JSON message exceeded maximum buffer size of 1048576 bytes...
```

### 원인
**한 문장:** CLI stdout NDJSON 프레임 하나가 SDK 전송 계층의 누적 상한(1MB)을 넘겨 리더 태스크가
죽었고, SDK에는 재동기화가 없어 그 턴의 스트림 전체가 끝났다.

- 맨 `Exception:`은 **우리가 붙인 것**이다 — SDK 0.1.6x는 리더 예외를 문자열로만 스트림에 실어
  보내고(`{"type":"error","error": str(e)}`) `receive_messages`가 맨 `Exception`으로 다시 던진다.
  즉 예외는 `run()`의 `except`까지 정상적으로 올라왔다.
- 1MB에 도달하는 경로는 **둘**이고, 당시 로그로는 어느 쪽인지 가릴 수 없었다:
  ① 프레임 하나가 정말로 컸다(도구 결과·서브에이전트 결과·첨부 큰 프롬프트) —
     서버 `_delegate`는 클라 출력을 그대로 돌려주고, 클라 상한은 전부 줄·건수 기준이라
     **바이트를 막지 못한다**. ② 0.1.6x 파서는 파싱에 성공해야만 버퍼를 비우므로, JSON이 아닌
     줄 하나 뒤로 **모든 메시지가 한 버퍼에 누적**된다(0.2.x는 줄 단위 framer로 재작성됨).
- **왜 조용했나 — 세 구멍이 함께 비어 있었다.**
  ⓐ `_ERROR_HINTS`에 이 부류가 없어 `code=agent_error`·안내 문구 없음(영문 예외 원문만 나갔다).
  ⓑ 확장이 `error` 프레임을 **토스트로만** 띄웠고 webview에는 `case 'error'` 분기 자체가 없었다 —
     대화에 흔적 0. `finish_turn`은 정상 동작해 `agent_complete`를 보냈지만, 그것은 "끝났다"만
     알릴 뿐 **"왜"** 를 전달하지 않는다.
  ⓒ 도구 결과 크기를 아무도 남기지 않았고 CLI stderr 콜백이 없어 CLI측 단서가 0줄이었다.
- **"이후 무응답"은 별개의 세 원인이 겹친 것이다.** ⓑ + 진행 중인 턴이 다음 입력을 `busy`로
  막는데 그 문구가 "이미 실행 중입니다"뿐이었다 + `resume`이 오염된 히스토리를 매 턴 다시
  보낸다(`sdk_session_id`는 새 대화·재접속 전까지 고정).

### 해결
- **분류**: `_ERROR_HINTS`에 `sdk_stream_broken`을 **맨 앞**에 추가(문구가 다른 분류와 겹치지
  않는다). 안내는 범위 축소 + **새 대화**를 지시한다.
- **표면**: `extension.ts`가 `chatController.postMessage`로 채팅에도 보내고, webview
  `case 'error'` → `appendErrorCard()`가 `code` 배지와 함께 타임라인에 남긴다(vsix 1.0.14).
  토스트는 `busy` 제외.
- **계측**: `tools.note_tool_output_size()`(모든 도구 결과가 지나는 한 곳, 임계 초과 WARNING) ·
  SDK `stderr` 콜백 → `Session.note_cli_stderr` 링버퍼 → 오류 경로에서 `_log_cli_stderr_tail()`.
  호출처는 **위임(`_delegate`·`_read_server_spool`)과 서버직접(`knowledge._call_sync`) 전부** —
  한 도구라도 빠지면 스트림이 끊겼을 때 그 도구만 용의자 목록에서 조용히 사라진다.
- **거절 문구**: `busy`에 경과 시간과 다음 수(중지)를 싣고, 서버는 그때 WARNING을 남긴다.
- **완화(수정 아님)**: `ClaudeAgentOptions.max_buffer_size`를 `DEEPASSIST_SDK_MAX_BUFFER_BYTES`
  (기본 8MB, SDK 기본 1MB 아래로는 못 내림)로 명시 주입.
- 회귀 방어: `tests/test_stream_broken.py` 13건. 음성 대조 확인 — 분류 항목과 크기 WARNING을
  되돌리면 3건이, rag 계측 호출을 지우면 1건이 실패한다.

### 남은 것 (미확인/미조치 — 명시)
- **바이트 상한 없음**(서버 `_delegate` · 클라 `read`/`grep`/`glob`). 도입하면 서버·클라를 한 세트로.
- **스톨 워치독 없음**: 첫 SDK 메시지까지 타임아웃이 없어(`__anext__` 무한 대기) CLI가 멈추면 그
  턴은 영원히 살아 있고 이후 입력이 전부 `busy`가 된다. 지금 남는 신호는 거절 WARNING뿐이다.
- **오염된 세션 자동 탈출 없음**: `resume`을 서버가 조용히 버리면 맥락이 말없이 사라지므로,
  안내 문구로 사용자에게 "새 대화"를 맡겼다.
- **SDK 업그레이드(0.2.x) 미검토**: 파서 desync를 구조적으로 없애지만 옵션 kwarg·메시지 클래스가
  §11 미검증이라 스모크 선행 필요.
- **실사고 로그 미확보**: 서버가 다른 머신이라 ①/② 중 어느 쪽이었는지 **확정하지 못했다.**
  이번 커밋이 넣은 것은 그 판별 수단이다.

### 교훈 (재발 방지)
- **종료 통지는 "끝났다"만 말한다. "왜"는 따로 보내야 한다.** `agent_complete`가 정상적으로
  나갔다는 사실이 사용자가 이유를 안다는 뜻이 아니다.
- **토스트는 표면이 아니다.** 놓치면 끝이고 대화 기록에 남지 않는다 — 오류는 대화의 일부다.
- **거절도 응답이다.** `busy`처럼 "정상 동작"인 거절이 사용자에게는 무응답으로 체감된다.
  상태만 알리지 말고 **경과와 다음 수**를 준다.
- **예외가 원인을 담지 못하는 부류가 있다.** 상한을 넘긴 버퍼는 SDK가 버린다 — 그런 실패는
  *예외를 더 잘 읽는 것*이 아니라 **평소에 계측을 남겨 두는 것**으로만 갈린다.
- **상한을 올리는 것은 수정이 아니다.** 올렸다면 남은 근본 원인을 코드 주석·문서·커밋에 함께
  적는다(이 항목의 "남은 것"이 그 기록이다).

## `agent_complete`가 SDK `usage`를 통째로 실어 보낸다 — 직렬화 실패 시 완전 무음
- **날짜** 2026-09-03 · **기준 커밋** `87df718` · 코드 검증에서 발견(**실사고 아님 — 잠재 결함**)
- 관련: `tests/test_agent_complete_wire.py` · `deepassist/CLAUDE.md` "와이어 페이로드에 SDK 값을 그대로 싣지 않는다"

### 증상
없다. **아직 일어나지 않았다** — 이것이 이 항목의 요점이다. 현재 SDK에서는 재현되지 않고,
일어나면 **서버 로그에 한 줄도 남지 않는다.**

### 원인
`_translate`의 터미널 `ResultMessage` 처리가 SDK가 준 값을 **가공 없이** 페이로드에 실었다:

```python
usage = getattr(msg, "usage", None) or {}
...
metrics["usage"] = usage          # → agent_complete로 그대로 나간다
```

**어떻게 들어왔나.** `metrics` 칸은 전신 리포(`dev_agent_client`)의 `AgentComplete` 계약에서
왔고, 거기서는 서버가 손으로 만든 정수 dict였다(`{"llm_calls": 0, "tool_calls": 0, ...}`) —
타입이 서버 코드 안에서 완결돼 직렬화 위험이 존재할 수 없었다. DeepAssist가 자체 루프를
버리고 SDK를 감싸면서 그 칸을 채울 자체 카운터가 사라졌고, 골격 커밋(`0bfc328`)이 빈 칸을
SDK 값으로 메웠다. **값의 신뢰 경계가 그때 바뀌었는데 이름도 타입 힌트도 그대로(dict)라
코드에 흔적이 남지 않았다.**

**왜 리뷰를 통과했나.** `getattr(msg, ..., 기본값)`은 이 리포의 명시적 규칙이고(§11) 그 줄은
규칙을 정확히 따른다. 그러나 **그 패턴이 막는 것은 "필드 부재"이지 "타입"이 아니다** —
`or {}`는 None만 걸러내고 객체는 통과시킨다.

**왜 반쪽만 방어됐나.** `4f1de46`에서 같은 값을 로그로도 쓰기 시작하며 `_usage_get`에
`isinstance(usage, dict) else getattr(...)` 폴백을 넣었다. **usage가 dict가 아닐 수 있다는 것을
그때 인정했지만 방어는 로그 경로에만 들어갔다.** 같은 값이 이미 와이어로도 나가고 있다는
점은 검토되지 않았다.

### 실측
- SDK 0.2.152 확인: `usage: dict[str, Any] | None`, 파서는 `usage=data.get("usage")` —
  `json.loads` 결과의 **raw pass-through**다. **타입 기반 실패는 현재 도달 불가.**
- 단 핀은 상한 없는 `claude-agent-sdk>=0.1.60`이고 락파일이 없다(재설치 한 번에 올라간다).
- **`json.loads`/`json.dumps` 비대칭이 하나 열려 있다**: `loads`는 `NaN`/`Infinity`를 기본
  허용하고 `dumps`는 그대로 방출하는데(Starlette는 `allow_nan=False`를 주지 않는다) 클라
  `JSON.parse`는 거부한다. 실측: `JSON.parse('{"a":NaN}')` → `SyntaxError`. 클라
  `ws-client.ts`는 파싱 예외를 catch해 **그 프레임만 버린다** — 결과는 같다.

### 실패했을 때 왜 무음인가 (재현함)
`usage`에 객체를 넣어 실제 `Session`/`AsyncBridge`/`finish_turn`을 돌린 결과: 전송 프레임 0건,
`turn_done=True`, 재시도 불가, **로그 0줄**. 셋이 겹친다 — **각각은 옳은 코드다**:

| 코드 | 원래 목적 | 이 상황에서의 작용 |
|---|---|---|
| `turn_done = True`를 send **앞**에 | 종료 통지 1회 멱등성 | 재시도가 가드에 막힌다 |
| `run()`의 마지막 `finish_turn`이 try **밖** | 정상 경로엔 오류가 없다는 전제 | 예외가 태스크로 탈출 |
| `contextlib.suppress(BaseException)` | "Task exception was never retrieved" 소음 제거 | 로그 0줄 |

게다가 **직전 턴 요약은 완전히 정상으로 찍힌다**(`format_usage`의 getattr 폴백이 객체에서도
숫자를 뽑는다) — `토큰 in=199,000 out=50 입력합=199,000`. 사용자 화면은 재접속 전까지
입력창이 잠긴 '실행 중'이다(상태바 `running`은 `agent_complete`나 `setConnected(false)`로만 풀린다).
⚠ **"실행 중에 갇힌다"는 이 리포에 이미 여러 원인이 등록된 증상**이다(`call_id` 충돌·끊김
처리·도구 카드 미마감). 단서 없는 무음 원인을 그 클래스에 더해 두면 **반드시 오진한다.**

### 왜 테스트가 못 잡았나
`tests/test_context_overflow.py`의 `_RecordingBridge.send`가 payload dict를 **그대로 append**
한다. 직렬화를 거치지 않으므로 **직렬화 불가 페이로드도 전 테스트를 통과**한다. 결함이 사는
지점을 테스트가 통째로 우회하고 있었다(이 리포에서 반복된 패턴).

### 해결
- **① 와이어 metrics를 열거해서 만든다** — `finish_turn`의 `wire_metrics`. `usage`는 싣지 않는다
  (클라 `handleAgentComplete`는 `response`·`modified_files`·`diffs`만 읽고, **구버전 확장에도
  소비자가 없다** — 형제 리포 확장까지 grep으로 확인). "지우기"가 아니라 "열거"인 이유:
  지우면 `metrics`에 값을 추가할 때 재발한다.
  ⚠ **소스(`_translate`)에서 빼지 않았다** — 바로 위 `log_turn_summary`가 같은 dict의 `usage`로
  토큰 계측을 찍는다(`4f1de46`의 컨텍스트 초과 곡선 관측). 로그가 먼저·전송이 나중이라
  전송 경계에서만 걸러야 관측이 산다. **소비자가 둘인 값은 경계마다 따로 판단한다.**
- **② 종료 통지 전송을 실패에 견디게** — 첫 전송이 실패하면 `_unserializable_keys()`로 **어느
  필드가 문제인지 이름을 남기고**(NaN도 잡도록 `allow_nan=False`로 더 좁게 본다) 최소
  페이로드로 1회 재시도한다. 여기서 예외를 밖으로 내보내지 않는 이유는 **삼키려는 것이
  아니라 그 반대**다 — 내보내면 위 표대로 완전 무음이 되고, 잡으면 트레이스백이 남는다.

**검증** — 서버 428 passed(신규 10). 음성 대조 양방향 확인: ①을 되돌리면(`final.get("metrics")`
그대로 전달) 4건 실패, ②의 try/except를 걷어내면 2건 실패. 새 가짜 브리지는 서버와 **같은
조건**으로 `json.dumps`를 통과시킨다(`test_bridge_actually_serializes`가 그 판별력 자체를 고정).
⚠ **미확인**: 실제 SDK를 깐 서버에서의 스모크(SDK 미설치 환경이라 소스 대조로만 확인).

### 교훈 (재발 방지)
- **같은 이름의 칸에 다른 출처의 값을 넣는 것이 신뢰 경계 변경이다.** 타입이 같으면(dict→dict)
  코드에 흔적이 남지 않는다. 물려받은 계약의 칸을 새 출처로 채울 때는 **그 사실을 주석으로라도
  남긴다** — 다음 사람은 전신 리포를 보지 않는다.
- **방어 패턴을 지켰다고 방어된 것이 아니다.** `getattr(msg, ..., 기본값)`은 **필드 부재**만
  막는다. 타입은 별개의 방어이고, 값이 **프로세스 밖으로 나가는 경계**에서 따로 필요하다.
- **소비자가 둘인 값은 한쪽만 강화하면 반쪽 방어다.** `usage`는 로그와 와이어 둘 다 쓰는데
  로그만 형태 방어를 얻었다. 방어를 넣을 때 **그 값의 다른 소비자를 grep한다.**
- **옳은 코드 셋이 가정 밖에서 만나면 은폐 장치가 된다.** 멱등 가드·try 범위·예외 회수는
  각각 사고를 겪고 세운 규칙이지만, "종료 페이로드가 직렬화에 실패한다"가 가정되지 않아
  합쳐지면 로그 0줄이 됐다. **종료 경로에 코드를 추가할 때는 "이게 실패하면 무엇이 안
  나가는가"를 묻는다**(루트 CLAUDE.md 회귀 점검 첫 줄).
- **가짜 전송이 직렬화를 건너뛰면 와이어 계약은 검증되지 않은 것이다.** 페이로드를 dict로
  보관하는 스텁은 "보냈다"를 증명하지 못한다.


## 리팩터링 중 임포트 누락을 테스트 279건이 통과 — "테스트가 지나지 않는 경로"
- **날짜** 2026-08-16 · **기준 커밋** `5d031eb` · **상세 보고서** [`docs/rev_history/2026-08-16_…`](../../docs/rev_history/2026-08-16_test-foundation-and-orchestrator-split.html)

### 증상
`orchestrator.py`를 분할하며 서브에이전트 라이프사이클을 `subagent.py`로 옮겼다.
**전체 279건이 통과**했고 `py_compile`도 통과했다. 그런데 스폰↔종료를 손으로 돌려 보니
`NameError: _SUBAGENT_ACK_SECONDS is not defined` — `_translate`의 ack 판정 분기가 죽어 있었다.

### 원인
임포트 목록에서 그 상수를 빠뜨렸다. **그 코드 경로를 지나는 테스트가 하나도 없었다** —
서브에이전트 스폰·ack·종료는 이 저장소에서 사고가 가장 많이 난 영역인데도 커버리지가 0이었다.
`py_compile`은 이름 해석을 하지 않으므로 잡지 못한다.

### 해결
- `tests/test_subagent_lifecycle.py` 신설(9건) — 스폰 관측(`Agent`/`Task` 두 이름) ·
  **ack는 완료가 아니다**(즉시 성공=진행 신호 / 느린 성공=종료 / 오류=즉시 종료) ·
  산출물 본문 보존 · 회수와 폴링 구분 · 서브에이전트 텍스트 미유출 · 고아 부모 무시.
- 음성 대조 2건으로 판별력 확인(임포트 누락 재현 → 3건 실패, ack 판정 무력화 → 1건 실패).
- 신설 5개 모듈에 **AST 정적 검사**를 돌려 미정의 참조 0건 확인(`py_compile`의 사각을 메운다).

### 교훈 (재발 방지)
- **커버리지의 총량이 아니라 배치를 보라.** 순수 함수 145줄에 20건이 있는 동안 동시성 314줄과
  서브에이전트 경로에는 0건이었다. 숫자가 커도 사고 나는 곳이 비어 있으면 소용이 없다.
- **테스트를 늘려도 "테스트가 지나지 않는 경로"는 남는다.** 그 잔여를 잡는 유일한 수단이
  **커밋 전 자체 점검**이었다(루트 CLAUDE.md "구현 후 회귀 점검"). 이번엔 그 절차가 값을 했다.
- **파일을 옮길 때는 옮긴 뒤 그 경로를 한 번 실제로 실행해 보라.** 임포트 누락·상수 유실은
  컴파일과 기존 테스트를 모두 통과한다.
- ⚠ 곁가지 교훈 — 문서의 **코드 줄번호 참조는 리팩터링 한 번에 전부 어긋난다.** 일괄 치환으로
  고치면 서로 다른 항목이 같은 번호로 수렴해 **더 틀린 문서**가 된다(이번에 실제로 두 번).
  참조는 심볼 이름으로 한다 — 규칙은 루트 CLAUDE.md에 등재했다.

---

## 진행 표시가 "사후 요약"이라 실행 중 침묵 · 실패 무통지 · 중간 서술 소실
- **날짜** 2026-08-15 · **기준 커밋** `5666569` · **상세 보고서** [`docs/rev_history/2026-08-15_progress-streaming.html`](../../docs/rev_history/2026-08-15_progress-streaming.html) · **설계** [`docs/design/progress-streaming.html`](../../docs/design/progress-streaming.html)

### 증상
① 도구가 도는 동안 화면이 멈춘다(긴 bash·빌드는 수십 초). ② `텍스트 → 도구 → 텍스트`로 답하면
**앞 서술이 사라진다**. ③ 도구가 타임아웃·연결끊김·취소로 끝나면 UI에 흔적이 없어 "그냥 멈춘 것"으로
보인다. ④ 모델이 보낸 `<think>` 추론이 **답변 본문에 섞여** 보인다(sanitizer가 태그만 지우고 내용은 남긴다).

### 원인
하나의 뿌리 — **상류와 하류의 계약 불일치**. 서버는 `agent_text`를 *블록 단위*로 보내는데 클라는
*누적 전문*으로 보고 `innerHTML`을 교체했다(②③은 여기서 파생). 도구 쪽은 이벤트가 부족했다 —
`tool_call_update`가 `_delegate`의 **성공 경로에만** 있어 "실행 중"도 "실패"도 표현할 수 없었다(①③).
`<think>`는 제거 규칙이 클라 두 곳에 복제돼 있었는데, 그중 `progress.js` 경로는 **도달 불가능한
죽은 코드**였다(서버가 `is_final=true`를 보낸 적이 없다) — 규칙이 둘인데 동작하는 것은 없었다(④).

### 해결
- **도구 이벤트를 `_delegate` 양끝으로.** `tool_call_start`(신규 타입) + 모든 종료 경로의
  `tool_call_update{call_id, ok}`. `finish_turn`이 남은 pending을 마감해 **고아 pending 0**.
  취소 경로는 `Exception`만 잡아 `CancelledError`를 그대로 전파한다.
- **클라 렌더를 append 타임라인으로.** `block_id`별 세그먼트, `agent_complete`는
  "마지막과 같으면 무시·다르면 append"(방어 규칙).
- **`agent_text` 발송 창구를 `textstream.AgentTextEmitter` 하나로.** 델타로 나간 블록은
  완결본에서 재전송하지 않는다 → 토큰 스트리밍을 켜도 중복이 없다.
- **`<think>`는 서버가 채널로 분리**(`reasoning.ThinkSplitter`). 지우지 않고 UI가 접어서 보여주되,
  **흐르는 동안은 펼친다**(접어 두면 추론 구간의 무음이 그대로 남는다). 여는 태그는 **블록 맨 앞**
  에서만 인정한다 — 본문에 언급된 태그를 오인하면 답변 나머지가 접히고 **복사에서 빠진다**.
- `_translate`에 **미분류 블록/메시지 타입 관측**(턴당 1회 INFO) — 착수 전 스파이크의 대체물.

### 교훈 (재발 방지)
- **성공 경로만 통지하는 코드는 실패를 보이지 않게 만든다.** 시작·종료를 짝으로 두면
  "고아 pending 0"이라는 **검사 가능한 불변식**이 생긴다. 새 왕복을 추가할 때 이 짝을 먼저 만들 것.
- **계약이 어긋나면 어느 쪽이 옳은지부터 정한다.** 여기선 상류(블록 단위)가 옳아 하류를 고쳤다 —
  반대로 서버가 누적 전문을 재전송하게 했으면 델타를 켜는 순간 대역폭이 O(n²)였다.
- **같은 규칙이 두 곳에 있으면 갈라지고, 둘 중 하나는 죽어 있을 수도 있다**(`<think>` 제거는
  두 곳에 있었지만 실행되는 곳은 없었다). 방어 코드는 "있다"가 아니라 **"불리는가"**를 확인할 것.
- **"실측이 필요하다"는 판단도 설계 대상이다.** 착수 전 SDK 실측 6건 중 5건은, *어느 결과가 나와도
  옳은* 방어 규칙이나 **우리가 소유한 지점으로 발송을 옮기는 것**으로 사라졌다.
- ⚠ **미완**: 다중 클라 부하 실측(`DEEPASSIST_STREAM_PARTIAL`은 실측 전에 기본 on으로 켰다).
  여러 명 동시 접속에서만 나타나는 도구 타임아웃·heartbeat·중지 지연은 이것부터 의심하고,
  `STREAM_COALESCE_SEC` 상향 → `STREAM_PARTIAL=0` 순으로 되돌린다.

---

## 인터프리터를 "하나도 못 잡음"과 "실측 자체가 없음"을 구분 못 해 안내가 사라짐 → exit 127 재발
- **날짜** 2026-08-10 · **기준 커밋** `19c6718` · **교차** [vscode-client.md](vscode-client.md) ·
  [tools.md](tools.md) · **선행 항목** [2026-08-05 인터프리터 실측 주입](#모델이-인터프리터-존재를-추측--bash-exit-127-python3-command-not-found)
- 파일 `deepassist/orchestrator.py`(`_interpreter_note`·`_interpreter_probe_failed_note`) ·
  `deepassist-vscode/src/util/workspace-metadata.ts`(`_probeInterpreters`) ·
  테스트 `tests/test_interpreter_note.py`

### 증상
2026-08-05에 "인터프리터를 실측해 프롬프트에 싣는" 대책을 넣었는데도, 2026-08-10 Linux 클라
세션에서 **같은 `python3: command not found`(exit 127)** 가 다시 나왔다. 시스템 프롬프트에는
런타임 안내가 **한 줄도 없었다**.

### 원인
**"클라가 메타를 보냈지만 인터프리터를 하나도 못 잡은 경우"를 "메타 없음"과 구분하지 못했다.**
둘 다 빈 문자열로 붕괴했기 때문이다.

- 클라 `_probeInterpreters`: 프로브가 **실행은 됐지만 셋 다 못 찾으면 `null`** 을 반환했다
  (= 메타 미수신과 동급).
- 서버 `_interpreter_note`: `raw`가 dict인지로 두 경우를 가르려 했으나, 클라가 `null`을 보내
  dict가 아니게 되어 "메타 없음"으로 떨어졌다 → **안내 생략**.

그 결과 모델의 "리눅스니 python3는 있겠지"라는 추측이 **아무 제지 없이** 살아남았다. 대책이
있었지만 대책이 도달하지 못한 것이다.

### 해결
`{}`와 `null`을 **다른 사건**으로 규정하고 프로토콜을 갈랐다.

| 클라가 보낸 값 | 뜻 | 서버 문단 |
|---|---|---|
| `{"python3": "…"}` | 실측된 것들 | 목록 + 실측 범위 안내(종전) |
| `{}` | 프로브는 돌았고 **셋 다 못 잡았다** | "모른다 — 있다고 가정하지 말 것" + `command -v …` |
| `null`·비-dict | 실측 **수단 자체가 없다**(cmd 폴백·spawn 실패/타임아웃) | 없음(침묵, 종전) |

`{}` 안내는 **"없다"고 단정하지 않는다** — 비대화형 셸에서 안 잡혔을 뿐 대화형 셸엔 있을 수
있다. 사실 그대로 "모르는 상태"라고 말하고, 필요하면 `command -v python3 || command -v python`
으로 **직접 확인**한 뒤 나온 경로로 실행하라고 시킨다. 확인 명령도 `_INTERPRETER_KEYS`에서
파생시켜 대상을 늘렸을 때 안내만 낡는 드리프트를 막았다. 선행 항목의 교훈(과잉 일반화 방지)
대로 **"그 밖의 명령(git·npm)은 종전대로 시도하라"** 는 문구는 이 문단에도 그대로 있다.

### 교훈 (재발 방지)
- **"측정했으나 없었다"는 것도 측정 결과다.** 그것을 "측정하지 않았다"와 같은 값으로 표현하면
  하류에서 **정보가 사라진다** — 여기서는 대책 전체가 무력화됐다. 빈 값 하나에 두 의미를
  겹치게 하지 말 것.
- **대책을 넣었는데 같은 증상이 재발하면, 다음에 고칠 것은 또 하나의 추측이 아니라 "대책이
  실제로 도달했는지"다.** 프롬프트에 문단이 실렸는지부터 확인했으면 하루가 줄었다.
- 서버·클라 양쪽이 함께 지켜야 하는 3상태 계약이므로, 클라 주석·서버 docstring·테스트
  docstring 세 곳에 같은 표를 남겼다(한 곳만 고쳐지는 것을 막는다).

---

## "hi" 한 마디에 "산출물 없이 종료" WARNING — 인사 턴 오탐
- **날짜** 2026-08-05 · **기준 커밋** `ce5fabf`(직전) · **상세 보고서**
  [`2026-08-05_barren-and-web-resilience.html`](../../docs/rev_history/2026-08-05_barren-and-web-resilience.html#greeting) · 관측 문서
  [`docs/observability/turn-summary-barren.html`](../../docs/observability/turn-summary-barren.html) §6
- 파일 `deepassist/orchestrator.py`(`_log_turn_summary` 경고 게이트)

### 증상
사용자가 습관적으로 `hi`·`hello`·`안녕하세요`를 치면 **매번** 서버 터미널에
`← **산출물 없이 종료**` WARNING이 찍힌다.

### 원인
조건 ①(`substantive`)이 **응답 길이**로 실질 답변을 판정한다(`>= 300자`). 짧은 질문에는 짧은
답이 정상인데, 판정식은 **이 턴이 산출물을 기대받는 턴인지**를 보지 않았다.

**임계 조정은 답이 아니다** — 실측으로 인사 응답 **18자**, 기록된 예고문 **25자**로 두 분포가
겹친다. 어디에 선을 그어도 한쪽을 살리면 다른 쪽이 죽는다. 게다가 `_PLACEHOLDER_MAX_CHARS`는
`_synthesize`(산출물 앞에 메인 응답을 둘지 결정)와 **공유 상수**라 값 변경이 그쪽까지 파급된다.

⚠ 이것은 2026-08-03 오탐과 **같은 근본 원인이 형태만 바꾼 것**이다. 당시 기록한 뿌리가
"스폰 여부라는 전제 없이 모든 턴에 적용된 것"이었는데, 그 전제가 여전히 없었다.

### 해결
판정식(6조건)은 그대로 두고 **경고 게이트**에 조건을 하나 더 뒀다(판정과 보고의 분리 유지):

```python
attempted = bool(session.turn_agents_spawned or session.turn_tool_uses)
```

- `attempted`면 WARNING(문구는 도구 실패 유무로 종전처럼 두 갈래), 아니면
  **INFO + 꼬리말 `(대화 턴 — 시작한 작업 없음)`**.
- barren 분기 안에서 `turn_tool_uses`가 비어있지 않다는 것은 "도구를 시도했으나 전부 실패했거나
  제외 대상이었다"는 뜻이다 — 성공한 생산적 도구가 있었으면 애초에 barren이 아니다.
- **응답 문구로 예고를 판별하는 안(정규식)은 기각**했다. 기록된 실제 사고 3건이 모두
  `attempted=True`였고(2026-07-29 스폰 · 2026-07-30 폴링 · 2026-08-05 도구 실패),
  `attempted=False`인 barren은 **테스트 픽스처에만** 존재했다. 말버릇·언어(한/영)에 거는 판정은
  모델이 바뀌면 조용히 낡는다.
- 검증: 인사 5종 + 대조 케이스 추가(126 passed). **음성 대조** — 수정 전 코드에서 7건 실패.
  게이트가 "전부 INFO로 내려 조용해진" 것이 아님을 보이려고 **같은 짧은 응답이라도 도구를
  시도했거나 스폰했으면 WARNING**인 대조 테스트를 함께 뒀다.

### 남은 미탐 (우회임을 명시)
도구를 하나도 안 쓰고 **말로만** 끝낸 턴은 이제 INFO다. 꼬리말로 전수 조사는 가능하다.
미탐이 실측되면 그때 **구조 신호**(사용자의 명시 첨부 `attached_paths` 등)부터 검토할 것 —
텍스트 매칭으로 되돌아가지 말 것.

### 교훈 (재발 방지)
- **경고는 "기대받은 것을 못 했을 때" 뜨는 것이다.** 기대 자체가 없는 턴(인사·잡담)에 같은 잣대를
  들이대면 그 경고는 배경 소음이 된다 — 경고의 가치는 희소성에서 나온다.
- **두 분포가 겹치면 임계값은 답이 아니다.** 18자 vs 25자처럼 겹치는 것을 확인했으면 **다른 축**을
  찾아야 한다(여기서는 "일을 시작했는가"라는 구조 신호).
- **텍스트(말버릇) 매칭보다 구조 신호를 택하라.** 구조는 위조 불가·로케일 무관·유지비 0이고,
  정규식은 모델이 바뀌는 순간 아무도 모르게 죽는다.
- 오탐을 없앨 때는 **"조용해진 것"과 "정확해진 것"을 구분하는 대조 테스트**를 반드시 함께 둔다.

---

## 실패한 도구 시도가 "산출물"로 위장 — 도구 실패 후 포기한 턴이 정상 턴으로 분류
- **날짜** 2026-08-05 · **기준 커밋** `bcab522`(직전) · **클라** `0.1.28` · **상세 보고서**
  [`2026-08-05_barren-and-web-resilience.html`](../../docs/rev_history/2026-08-05_barren-and-web-resilience.html#failed)
- 파일 `deepassist/orchestrator.py`(`_log_turn_summary`·`_translate`) · `deepassist/ws/session.py`
  (`turn_failed_tool_ids`) · `deepassist/tools/registry.py`·`prompts.py`(예방 지시) ·
  교차: [vscode-client.md](vscode-client.md#websearch가-단발-503으로-끝난다--재시도-없음--bash-타임아웃이-서버보다-먼저-끊긴다)

### 증상
WebSearch가 HTTP 503으로 실패하자 모델이 85자짜리 예고문만 남기고 턴을 끝냈다. 사용자에게는
'완료'로 보이고, 서버 로그의 "산출물 없이 종료" 경고는 **뜨지 않았다.**

### 원인
barren 판정이 **도구를 불렀다는 사실**만 봤다(`any_tool = bool(turn_tool_calls) or …`).
위임 왕복이 0회면 잡히지만, **1회 + 그 1회가 실패**한 경우는 실패한 시도가 그대로 "활동"으로
세어져 정상 턴으로 분류됐다. 실패 여부는 `_translate`의 `is_error` 분기가 이미 알고 있었지만
로그 한 줄로 흘려보내고 판정에 쓰지 않았다.

### 해결
- `Session.turn_failed_tool_ids`(턴 단위 리셋)에 실패한 메인 세션 `tool_use` id를 모은다.
- barren 판정에서 실패 id를 제외한다. 위임 왕복 수는 **위임 도구 실패분만**(`mcp__deepassist__`
  접두사) 차감한다 — RAG·Task* 실패까지 빼면 과잉 차감으로 정상 턴이 빈 턴으로 뒤집힌다.
- 경고 문구를 둘로 가른다: 실패 도구가 있으면 `(도구 실패 N건 후 포기: <도구명>)`, 없으면
  "모델이 예고만 하고 끝낸 것". **대응이 반대**라(도구/네트워크 vs 프롬프트/모델 행동) 한 문구에
  묻으면 경고를 보고도 원인을 못 가른다.
- 예방: `registry.py`의 WebSearch 설명과 `prompts.py`에 "한 번 실패로 검색을 포기하지 말고,
  실패했다는 사실이라도 답변에 남겨라"를 명시.
- 검증: `tests/test_turn_summary.py` 2건 추가. **음성 대조** — 수정 전 코드에서 둘 다 실패하는
  것을 확인했다(수정 전엔 "위임도구 1회" 요약이 INFO로 조용히 나갔다).

### 교훈 (재발 방지)
- **"시도했다"를 "해냈다"로 세지 마라.** 활동 카운터는 성패를 함께 봐야 한다 — 실패한 시도는
  그 자체가 경고가 잡아야 할 대상이지 알리바이가 아니다(서브에이전트 스폰에 이미 같은 교훈이
  있었는데 도구 실패에는 적용하지 않았다).
- **경고 문구는 대응이 갈리는 지점에서 갈라라.** 원인 분류를 사람이 로그 여러 줄을 대조해
  복원하게 만들면, 그 경고는 결국 읽히지 않는다.

---

## 모델이 인터프리터 존재를 추측 → bash `exit 127` (python3: command not found)
- **날짜** 2026-08-05 · **기준 커밋** `ee2f27b`(직전) · **클라** `0.1.26` · **상세 보고서**
  [`docs/rev_history/2026-08-05_env-probe-and-exit-code.html`](../../docs/rev_history/2026-08-05_env-probe-and-exit-code.html)
- 파일 `deepassist/orchestrator.py` · 클라 `src/util/workspace-metadata.ts` ·
  `src/connection/ws-client.ts` (교차: [vscode-client.md](vscode-client.md))

### 증상
모델이 `python3 …` 스크립트를 짜서 Bash 도구로 보내면 클라에서 `python3: command not found`,
`exit 127`로 실패한다. 사용자 PC에 파이썬이 **깔려 있는데도** 그렇다.

### 원인
**모델이 "리눅스니 python3는 있겠지"라고 추측했고, 아무도 그 추측을 반박할 정보를 주지 않았다.**

Bash 도구는 **비대화형** 셸(`bash -c`, `shell:false`)로 실행된다. pyenv·conda·`~/.local/bin`
처럼 `.bashrc`·`.profile` 같은 init 스크립트로만 PATH에 들어가는 인터프리터는 **이 셸에서
보이지 않는다.** 대화형 터미널에서 `python3`가 되는 것과 무관하다.

⚠ 서버는 사용자 PC에 무엇이 깔렸는지 **알 수 없다**(멀티 OS 불변식 — 클라 환경을 가정하지
않는다). 그래서 서버가 목록을 지어내는 것도 답이 아니다. **아는 쪽(클라)이 실측해서
알려주는 것**이 유일하게 옳은 경로다.

### 해결
환경 메타 채널(`workspace_metadata`)에 실측값을 실어 보내고, 서버가 시스템 프롬프트에 주입한다.

- 클라 `detectInterpreters()` — **`detectShell()`이 고른 그 셸**(WSL/Git Bash/PowerShell//bin/bash)
  에서 `command -v` + `--version`으로 실측. 세션 1회 캐시, 타임아웃 6초, 실패 시 `null`.
- 서버 `_format_interpreters()` — 등록된 키만, 제어문자 제거, 길이 상한(초과 시 **절단이
  아니라 폐기**). 값이 없으면
  **빈 문자열**이고 호출부는 **아무 안내도 덧붙이지 않는다**.
- 프롬프트 문구(`_interpreter_note()`): 실측 목록 + **실측 범위** + "이 셋 중 목록에 없는 것은
  있다고 가정하지 말 것" + **"그 밖의 명령(git·npm 등)은 종전대로 시도하라"**.

⚠ **범위를 밝히는 문장이 빠지면 반대편 과잉이 생긴다**(리뷰에서 잡혀 `0.1.27`에 보강). 초안은
"목록에 없는 인터프리터는 있다고 가정하지 말 것"만 썼는데, 실측 대상이 python3·python·node
셋뿐이라는 말이 없었다. 모델(특히 로컬 모델)이 이를 일반화해 `git`·`npm`·`cargo`처럼 **실측한
적도 없는 명령까지 "없다"로 읽고 회피**할 수 있다 — 추측을 없애려던 지시가 다른 방향의 오작동을
만드는 것이다. 범위 문구는 `_INTERPRETER_KEYS`에서 **파생**시켜, 대상을 늘렸을 때 안내만 낡는
드리프트를 구조적으로 막는다(테스트로 고정).

**검증** — 순수 함수 테스트 13건(누적 109 passed). **음성 대조**: 순진한 구현
(`" · ".join(f"{k}: {v}" for k,v in raw.items())`)을 넣으면 13건 중 **7건이 실패**하는 것을
확인했다(판별력 입증). 실측 스크립트 자체도 셸에서 직접 돌려 경로 3종을 얻고, 존재하지 않는
인터프리터는 출력되지 않음을 확인했다.

### 교훈 (재발 방지)
- **모델의 추측은 프롬프트가 만든다.** 환경을 알려주지 않으면 모델은 "보통 그렇다"로 채운다 —
  그건 모델의 결함이 아니라 **옵션 조립(orchestration)의 누락**이다.
- **서버가 모르는 것을 서버가 정하지 말 것.** 클라가 실측해 보내고 서버는 그대로 전달한다.
  이것이 "서버는 클라이언트 OS·환경을 가정하지 않는다"의 확장이다.
- **모르면 침묵한다.** 실측값이 없을 때 그럴듯한 기본값(`/usr/bin/python3`)을 넣으면 같은
  실패를 이름만 바꿔 반복한다. 빈 목록이면 아무 말도 하지 않는 쪽이 옳다.
- ⚠ **보고부와 실행부는 같은 셸을 가리켜야 한다.** 예전엔 `workspace-metadata.ts`가 셸 감지를
  **따로 구현**하고 있었다(드리프트 대기 상태). `shell-detector.ts` 재사용으로 일원화했다 —
  WSL 안의 `python3`와 Windows의 `python`은 서로 다른 것이라, 여기가 갈리면 "있다고 했는데
  없다"가 된다.
- **경로는 불투명 라벨로 다룬다.** `C:\...`와 `/usr/bin/...`이 함께 온다 — 파싱·정규화 금지.
- ⚠ **클라가 보낸 문자열은 시스템 프롬프트로 들어간다.** 다중 사용자 서버에서는 신뢰 경계를
  넘는 값이므로 줄바꿈·제어문자 제거가 **선택이 아니다**(프롬프트 주입).
- ⚠ **상한을 넘겼을 때 자르면 안 된다.** 잘린 경로는 *틀린 경로가 "실측값"의 얼굴로* 올라가
  모델이 그걸 믿고 쓴다 — 추측을 없애려던 기능이 추측을 다시 만드는 꼴이다. 버리고 침묵한다.
  상한 자체도 Windows `MAX_PATH`(260)보다 넉넉해야 정상 경로가 걸리지 않는다(첫 구현은 200이라
  이 조건을 못 채웠다 — 리뷰에서 잡혀 512 + 폐기로 정정).

---

## "산출물 없이 종료" 경고가 정상 대화 턴에 도배 — 판정식에 답변이 빠졌다
- **날짜** 2026-08-03 · **기준 커밋** `cdd725e`

### 증상
사용자 눈에 **정상적으로 완료된 턴**인데도 서버 터미널에 상당한 확률로 WARNING이 뜬다.

```
턴 종료 요약 — 위임도구 0회 · … · 응답 1842자 · num_turns=1 ← **산출물 없이 종료**
```

### 원인
`_log_turn_summary`의 `barren` 판정식이 **모델의 답변 자체를 산출물로 세지 않았다.** `response`를
바로 윗줄에서 꺼내 요약문에 `응답 N자`로 찍기만 하고 조건에는 넣지 않았다. 결과:

1. **오탐(주 증상).** 도구 왕복이 0이면 SDK 루프는 첫 응답에서 끝나므로 `num_turns=1`이 되고,
   그 순간 판정식의 5개 조건이 **자동으로 전부 참**이 된다. 즉 도구 없이 대화로 답한 턴은
   답변이 몇 자든 무조건 경고였다 — **판별력이 0인 구간**. 멀티턴 `resume`가 켜져 있어
   지난 턴에 읽은 파일이 컨텍스트에 남아 있으면 모델은 도구 없이 답한다 → 발생률이 높다.
2. **오탐(2차 계열).** `turn_tool_calls`의 유일한 증가 지점이 `tools/delegated._delegate`라,
   `mcp__knowledge__rag_search`(서버직접)와 외부 MCP 도구는 활동으로 세지 않는다.
   RAG로 근거를 찾아 답한 턴도 "위임도구 0회"로 경고 대상이 됐다.
3. **미탐(반대 방향).** `sum(agents.values()) - n_err <= 0`은 `error`만 뺐는데,
   `_end_subagent`의 상태 어휘는 `done/error/incomplete/background-ack`이고 뒤의 둘은 주석이
   명시하듯 **완료가 아니다**. 그래서 이 경고가 원래 잡으려던 사고(스폰만 하고 끝난 턴)에서
   되레 침묵했다(별도 경고 경로가 있어 유실 감지 자체는 살아 있었다).

경위: 이 경고는 `9762ae3 [DIAG]`에서 **서브에이전트 회수 실패**를 가르려고 들어왔다. 그 맥락에선
"도구 흔적 없음 = 사고"가 맞았지만, **스폰 여부라는 전제 없이 모든 턴에 적용**된 것이 오탐의 뿌리다.

### 해결 (관측 로직만 — 흐름제어 무변경)
- **답변을 산출물로 센다** — `substantive = len(response.strip()) >= _PLACEHOLDER_MAX_CHARS`.
  예고문 판정 기준을 `_synthesize`와 **같은 상수로 공유**한다(실측 74자 예고문으로 보정된 값).
- **위임 외 도구도 활동으로 센다** — `turn_tool_uses`(메인 세션이 시도한 모든 도구)를 함께 본다.
  ⚠ 단 `_NON_PRODUCTIVE_TOOLS`(서브에이전트 스폰·상태조회·회수 + `TodoWrite`)는 제외한다.
  스폰 호출 자체를 활동으로 세면 **경고가 스스로 알리바이를 만들어** 미탐이 된다.
- **산출물로 인정되는 서브에이전트는 `done`뿐** — `incomplete`·`background-ack` 제외.

### 검증
`tests/test_turn_summary.py`(실제 `Orchestrator._log_turn_summary`·`Session` 구동, fastapi는
`setdefault` 스텁) — 정상 6 + 사고 3 시나리오 + 회귀 방어 2건.
- **음성 대조**: 같은 테스트를 `git worktree`로 뽑은 **수정 전 코드**에 돌려 **6 실패 / 5 통과**
  (대화 답변·RAG 답변 오탐, incomplete·ack 미탐)를 재현 → 판별력 확인. 수정 후 **11/11 통과**.
- 회귀: 위임 도구 사용 턴·파일 수정 턴·안전망이 건진 턴·중지된 턴 모두 종전대로 INFO,
  진짜 빈 턴(예고문 50자)은 WARNING 유지.
- `python -m py_compile deepassist/*.py deepassist/ws/*.py deepassist/tools/*.py` 통과.
- **잔여 한계**: 도구 없이 300자 **미만**으로 답한 턴(짧은 대화 응답)은 여전히 경고 대상이다.
  서버는 사용자 의도를 모르므로 "짧은 정상 답변"과 "예고문"을 구분할 수단이 없다 —
  실사용 로그에서 이 대역의 소음이 남으면 `_PLACEHOLDER_MAX_CHARS`를 분리·하향할 것.

### 교훈
- **경고의 판정식은 "정상 동작"을 반드시 한 번 통과시켜 봐야 한다.** 이 판정식은 사고 시나리오로만
  검증됐고 정상 대화 턴을 넣어본 적이 없어, 판별력 0인 구간을 그대로 달고 배포됐다.
- **진단 목적으로 도입한 조건은 도입 맥락(여기선 "서브에이전트를 스폰한 턴")을 조건에 함께
  적어야 한다.** 맥락을 생략하면 다른 모든 턴에 조용히 적용된다.
- 같은 함수 안에서 이미 지켜지던 원칙("경고 강도는 산출물의 생사로 가른다", `1062~1064`행)이
  **바로 옆 블록에서는 지켜지지 않았다.** 원칙은 함수 단위가 아니라 **판정식 단위로** 확인할 것.

---

## 안전망이 잡았는지 로그로 가릴 수 없다 — 관측성·판별력 보강
- **날짜** 2026-07-30 · **기준 커밋** `1d80654` · **상세 보고서** `memory/onboarding.html` §12 v1.11

### 증상
버그가 아니라 **판별 불가**다. 실측 턴에서 서버 수집 안전망(collect 모드)이 실제로 산출물을
건졌는데, 서버 로그로는 그것을 확인할 수 없었다.
- collect 진입 로그(`…drain 대기`)는 있는데 **어떻게 끝났는지**가 없다 → 산출물이 다 들어와
  정상 종료한 것인지, 예산이 만료돼 뒤쪽을 버린 것인지 구분 불가.
- 안전망이 전부 건진 턴에도 `turn_harvests==0` **WARNING**이 그대로 떠서, 잦은 경고에 진짜
  회귀(수집 0건)가 묻힌다.
- `num_turns=67`까지 갔는데 요약 로그에 값이 없어 "회수를 시도하다 턴 한도에 걸렸나"를 못 가린다.
- 도구 실패 로그(`모델 도구 실패(메인): …`)에 **도구명이 없다**(ToolResult에는 `tool_use_id`만
  실린다) → 회수 도구가 승인 누락으로 거부됐는지 알 수 없다.

### 원인 — 구조적 약점 하나
관측성 문제 외에, 코드 리뷰에서 **트랜스크립트 폴백(마지막 안전망)의 sid 의존성**이 드러났다.
`_harvest_from_transcripts`의 대상은 `turn_sdk_session_ids`(스트림에서 **관측된** 세션 id)인데,
서브에이전트가 끝까지 백그라운드로만 돌아 메인 스트림에 메시지를 한 번도 섞지 않으면
**그 id가 기록될 기회 자체가 없다.** 그러면 ①②가 비었을 때 마지막 안전망이 0건이 된다.

### 해결
- **A. 루프 종료 사유 확정** — `run()`의 각 `break` 지점이 `exit_reason`을 남기고, 루프 종료 직후
  한 줄로 확정한다(`_LOOP_EXIT_LABELS`: `stream_end`/`gate_clear`/`collect_budget`/`drain_budget`).
  **예산이 끊은 종료만 WARNING** — 나머지는 INFO.
- **B. sid 보강(⓪)** — `_scan_transcript_session_ids()`가 **메인 트랜스크립트가 언급하는 세션 id**를
  (중첩 구조까지) 긁어 폴백 대상을 보강한다. 발견한 id는 `release()` 회수 대상에도 등록한다
  (안 하면 그 트랜스크립트가 서버에 무기한 남는다). **오염 방지 3중 가드**:
  ① **우리 파일 안에서 참조된 id만** — `AGENT_CWD` 고정이라 `projects/<슬러그>/`에는 다른
  사용자 세션이 함께 쌓인다. 디렉토리를 mtime 순으로 훑는 방식은 **남의 대화를 실어 나른다.**
  ② **메인 계열 제외**(지난 턴 메인 id 포함) — resume 트랜스크립트에 남은 지난 턴 id를 안 빼면
  모델 자신의 지난 답변을 "서브에이전트 산출물"로 되먹인다.
  ③ **파일 mtime ≥ 이번 턴 시작**(`Session.turn_started_at`) — 같은 파일에 지난 턴 서브에이전트
  id도 남아 있어, 거르지 않으면 지난 턴 산출물이 이번 답변에 섞인다.
- **C. 경고 강도** — 안전망이 산출물을 건진 턴은 `turn_harvests==0`이어도 INFO(모델 회수 실패
  사실은 그대로 기록). **수집도 0건일 때만** 종전 WARNING을 유지한다.
- **D. 턴 한도·도구 실패 판별** — 턴 요약에 `num_turns` 상시 노출, `subtype=error_max_turns`는
  WARNING. 메인 세션의 `tool_use id→도구명`을 턴 단위로 기억해(`Session.turn_tool_uses`, 상한
  512) 실패 로그에 이름을 붙이고, 회수/스폰 도구 실패는 "사전승인·도구명 확인" 문구로 분리.

### 검증
SDK·fastapi 스텁 하네스로 실제 `Orchestrator`/`Session` 구동 — **35/35 통과**.
- **음성 대조**: 보강 ⓪을 무력화하면 같은 픽스처에서 **회수 0건**(수정 전 동작 재현) → 테스트의
  판별력 확인. 지난 턴 파일(오래된 mtime)·지난 턴 메인 id가 실제로 제외되는지도 별도 확인.
- 회귀: sidechain 레이아웃 회수 유지 · 서브에이전트 없는 평범한 턴 무변경 · 모델이 정상 회수한
  턴은 서버 수집분 미사용 · `agent_complete` 1회.
- 미검증(§11): 실서버 end-to-end(백그라운드 전용 서브에이전트에서 ⓪이 실제로 id를 찾는지).
  트랜스크립트의 서브에이전트 id 키 이름은 여전히 §11 미검증이라 후보 4종을 모두 본다.

### 교훈 (재발 방지)
- **"들어갔다" 로그만 있고 "어떻게 나왔다" 로그가 없으면 관측이 아니다.** 대기·수집처럼 예산이
  붙은 경로는 **종료 사유를 라벨로** 남긴다 — 정상 종료와 예산 만료는 대응이 완전히 다르다.
- **경고는 강도를 유지해야 신호다.** 안전망이 잡은 정상 동작까지 WARNING으로 찍으면 진짜 회귀가
  묻힌다. 사실 기록(모델이 회수 안 함)은 남기되 **레벨은 결과(데이터 유실 여부)로 정한다.**
- **관측에 의존하는 폴백은 관측이 죽으면 함께 죽는다.** id를 못 봐서 회수를 못 하는 구조라면,
  **다른 출처(디스크에 이미 있는 파일)에서 그 id를 되찾을 경로**를 둔다.
- **공유 디렉토리에서 "최근 파일"로 대상을 고르지 마라.** 단일 프로세스에 여러 사용자 세션이
  타는 서버에서 mtime 스캔은 **남의 대화를 답변에 싣는 사고**가 된다. 대상은 항상 **우리가
  소유한 식별자에서 출발**해야 한다.
- **턴 경계는 id 집합만으로 못 가른다.** 같은 트랜스크립트가 여러 턴에 걸치므로 시간 경계
  (`turn_started_at` vs 파일 mtime)를 함께 봐야 지난 턴 산출물 혼입을 막는다.

---

## 산출물 본문을 버리고 있었다 + 서브에이전트 sid 미기록
- **날짜** 2026-07-30 · **기준 커밋** `cba178e` · **상세 보고서** `docs/rev_history/2026-07-30_subagent-harvest-hardening.html`

### 증상
병렬 서브에이전트를 띄우면 턴이 중간에 끝나고 작업이 통째로 버려진다. 실측 1회:
`turn_agents_spawned=6` · `turn_harvests=0` · `turn_polls=19`(`TaskList`만 폴링) →
92자 예고문으로 종료. 직전 리비전에서 넣은 **서버 수집 안전망도 산출물 0건**으로 끝나
6개 전부 `incomplete` 폐기됐다. 즉 "모델이 회수 안 함"은 이미 알던 문제였고, **안전망까지
0건인 것**이 새로 드러난 문제다.

### 원인 — 수집기의 세 간격
1. **`_end_subagent`가 산출물 본문을 버렸다.** 서브에이전트가 자연 완료하면 SDK가 산출물을
   메인 스트림의 `UserMessage → ToolResultBlock.content`로 실어 보낸다. 그런데 이 함수는
   에러 로깅과 activity 이벤트만 내고 **`content`를 읽지 않았다.** 안전망은
   `ResultMessage.response`만 보고 있어 이 형태를 통째로 놓쳤다.
2. **스트림에 안 오면 폴백이 없었다.** 트랜스크립트(`…/projects/*/<세션id>.jsonl`)에 산출물이
   남아 있어도 그것을 읽는 경로가 아예 없었다.
3. **서브에이전트 세션 id가 어디에도 기록되지 않았다.** `_translate`는 `SystemMessage`와
   `ResultMessage` 두 분기에서만 `note_sdk_session()`을 불렀는데, `ResultMessage` 분기의 호출은
   `if parent: return None` **뒤**에 있었다. 그래서 서브에이전트 id는 기록될 기회가 없었고,
   그 결과 ① 서브에이전트 트랜스크립트가 `release()` 회수 대상에서 빠져 서버에 무기한 남고
   ② 위 2번 폴백을 만들어도 **읽을 파일을 찾지 못한다.**
4. (부수) 수집 예산 `300s` **고정**. 서브에이전트가 순차로 끝나면 앞쪽만 받고 뒤쪽은 버려진다.

### 해결
- **A. 본문 수집** — `_end_subagent`가 `status=="done"`일 때만 `result_block.content`를
  `_stringify_tool_result()`로 직렬화해 `session.collected_outputs`에 담는다.
  `error`/`background-ack`/`incomplete`는 제외(본문이 없거나 실패 메시지).
- **B. 세션 id 기록을 분기보다 앞으로** — `_translate` 진입 직후 `session_id`를 한 번에 잡고,
  `note_sdk_session(sid, resume_candidate=not parent)`로 넘긴다. 서브에이전트 id는 회수·폴백
  대상에만 들어가고 **resume 대상은 절대 건드리지 않는다**. `lock_sdk_session()`만으로는 부족했다 —
  서브에이전트 메시지는 터미널 **이전에도** 오므로 잠금 전에 덮어쓸 수 있었다.
- **C. 트랜스크립트 디스크 폴백** — 스트림 수집이 0건이면 `_harvest_from_transcripts()`가
  jsonl에서 최종 발화를 읽는다. **두 레이아웃 모두** 지원: ① 서브에이전트가 자기 세션 파일을
  갖는 경우 ② 부모 파일에 `isSidechain: true`로 섞이는 경우. 블로킹 IO는 `asyncio.to_thread`로
  offload(다중 클라이언트 불변식). SDK `aclose()` **이후**에 불러 flush를 보장한다.
- **D. 종료 합성 통합** — 세 소스(터미널 이후 `ResultMessage` / `ToolResult` 본문 / 트랜스크립트)를
  `_dedupe_outputs()`로 합쳐 기존 `_synthesize` → 원문 이어붙이기 경로에 태운다.
  **`turn_harvests>0`이면 서버 수집분을 전부 버린다** — 정상 경로는 종전과 완전히 동일.
- **E. 활동 기반 예산 연장** — `_SUBAGENT_COLLECT_SECONDS`를 **무활동 창 1800s**로 바꾸고,
  산출물이 하나 들어올 때마다 창을 다시 연다. 무한 연장은 `_SUBAGENT_COLLECT_MAX_SECONDS`(3600s)로
  클램프(`AsyncBridge.hard_deadline`과 같은 사상).
- **F. 관측** — 턴 요약에 `서버수집 N건 · 서브세션id N개`를 상시 노출. 후자가 0이면 위 3번
  회귀이고, 그 즉시 회수·폴백이 둘 다 무력화된다는 신호다.

### 검증
- 트랜스크립트 포맷 가정을 **실제 파일로 확인**(§11 해소): `{"type":"assistant",
  "isSidechain":bool,"message":{"role":"assistant","content":[{"type":"text"|"thinking"|…}]}}`.
  실제 기록 20개 중 18개에서 텍스트 추출 성공(나머지 2개는 assistant 발화 없는 파일).
- 하네스 30항목 전부 통과 — 직렬화 7형태 · 두 레이아웃 파싱 · 중복 제거 · sid 분리 ·
  `_end_subagent` 상태별 수집/제외 · `begin_turn` 초기화.
- **음성 대조 2건**: `resume_candidate` 구분을 빼면 실제로 resume 대상이 덮이고,
  옛 `_end_subagent` 경로였다면 수집 0건이 된다 — 테스트의 판별력을 확인했다.
- 미검증(§11): 실서버 end-to-end. 로컬 GLM-5.2 재현으로 확인 필요.

### 교훈 (재발 방지)
- **안전망을 만들었으면 안전망이 실제로 잡는지를 계측하라.** "수집 안전망 있음"과 "수집 0건"이
  동시에 성립했는데, 그 사실이 로그로 드러나기까지 한 리비전이 통째로 낭비됐다.
  이제 턴 요약이 `서버수집 N건`을 항상 찍는다.
- **한 데이터가 여러 형태로 오면 한 형태만 잡는 코드는 "가끔 되는" 코드다.** 산출물은
  ResultMessage·ToolResult·디스크 세 경로로 온다. 하나만 보면 SDK 버전이 바뀔 때마다 재발한다.
- **early return 뒤에 있는 부수 기록은 조용히 죽는다.** `note_sdk_session()`이 `if parent: return`
  **아래**에 있어서 서브에이전트 id가 영영 기록되지 않았다. 분기와 무관하게 항상 해야 할 일은
  **분기보다 위**에 둔다.
- **식별자는 "기록"과 "선택"을 분리하라.** 같은 `session_id`라도 회수 대상(전부 모은다)과 resume
  대상(메인만)은 목적이 정반대다. 한 함수에 넣되 **인자로 의도를 명시**(`resume_candidate`)한다.
- **고정 타임아웃은 순차 완료에 약하다.** 대기 대상이 N개면 예산은 "총량"이 아니라 "무활동 창 +
  절대 상한"이어야 한다.

---

## `resume` 기반 종합 완성 + resume 대상 오염 버그
- **날짜** 2026-07-30 · **기준 커밋** `ed8d6cc` · **상세 보고서** `docs/rev_history/2026-07-29_turn-lifecycle-and-multiclient.html` (§16)

### 코드 리뷰에서 찾은 버그 — resume 대상이 서브에이전트 세션으로 오염된다
`_translate`가 **모든** `ResultMessage`에서 `note_sdk_session(sid)`를 불러
`sdk_session_id`를 갱신했다. 그런데 터미널 이후 도착하는 것은 **서브에이전트의**
`ResultMessage`이고 그 `session_id`는 다르다(§13). 결과적으로
**다음 턴의 `resume`이 서브에이전트 세션을 이어받아 메인 대화 맥락이 끊긴다.**
→ `lock_sdk_session()`으로 **터미널 이후 갱신을 잠근다**. 잠금은 `begin_turn()`에서 풀리므로
턴마다 SDK가 새 id를 줘도 정상 반영된다. 회수 대상(`sdk_session_ids`)에는 여전히 전부 넣는다
(서브에이전트 트랜스크립트도 연결 종료 시 지워야 하므로).

### 종합 구현
서버가 수집한 산출물을 원문 나열로만 주던 것을 **모델이 정리한 최종 답변**으로 올렸다.
- `Orchestrator._synthesize()`: `resume=sdk_session_id`로 2차 `query()`를 띄워 직전 대화 맥락을
  유지한 채 산출물을 넘기고 종합시킨다. 프롬프트에 "도구 쓰지 마라 / 예고문 금지 / 지금이
  마지막 기회" 명시. 예산 `_SYNTHESIS_BUDGET_SECONDS`(180s).
- **실패해도 턴을 깨지 않는다** — 타임아웃·예외·결과 부실(300자 미만)이면 기존 **원문 이어붙이기로
  폴백**한다. 사용자는 어느 경로로든 내용을 받는다.

### 검증 (`synth.py`)
- A(종합 성공): 2차 query 실행 · `resume=sdk-MAIN`(서브에이전트 id로 오염 안 됨) ·
  최종 답변이 종합 결과 · 예고문 제거. 회수 대상엔 5개 세션 id 전부 포함.
- B(종합 실패): 원문 4건 폴백 전달, 각 영역 원문 포함.
- 회귀: 부작용 17/17 · 동시 접속 20/20 · 감사 충족 · dup_terminal · collect · harvest 전부 통과.

### 교훈 (재발 방지)
- **식별자를 무조건 최신값으로 갱신하지 마라.** `session_id`처럼 "무엇을 이어받을지"를 정하는
  값은 **누가 보낸 것인지**가 중요하다. 서브에이전트가 보낸 id로 메인 세션을 대체하면 조용히
  맥락이 끊긴다.
- **폴백 없는 개선은 개악이 될 수 있다.** 종합은 LLM 호출이라 실패할 수 있다 — 실패 시 원문
  전달로 떨어지게 해서, 어떤 경우에도 사용자가 빈손이 되지 않게 했다.

---

## 모델이 안 기다린다 — 서버가 산출물을 대신 수확
- **날짜** 2026-07-30 · **기준 커밋** `b565e85` · **상세 보고서** `docs/rev_history/2026-07-29_turn-lifecycle-and-multiclient.html` (§15)

### 증상
`TaskList` 지시는 먹혔다(2회 호출). 그런데 “아직 실행 중”을 보고 **기다리지 않고** 74자 예고문
(“완료되는 대로 결과를 취합해 전달하겠습니다. 잠시만 기다려 주세요”)으로 턴을 끝냈다.
`TaskOutput`은 0회. 서브에이전트 4개는 `incomplete`, 그 예고문이 **최종 답변**이 됐다.

### 원인
**프롬프트로 모델 행동을 바꾸려는 시도가 세 번 연속 실패했다**(P0-A 동기 스폰 요구 →
TaskOutput 회수 지시 → TaskList 폴링 지시). 모델은 미완료를 보면 기다리지 않는다.

### 해결 — 모델 행동에 의존하지 않는 경로
§13에서 확인된 사실을 다시 썼다: **서브에이전트 산출물은 터미널 이후 `ResultMessage`로
DeepAssist에 도착한다**(실측 192초 뒤 5건). 모델은 안 기다리지만 **서버는 받을 수 있다.**
- 터미널 시점에 `스폰>0 이고 회수==0`이면 **수집 모드**로 전환하고, 이후 도착하는
  `ResultMessage` 내용을 모은다(`_SUBAGENT_COLLECT_SECONDS` 300s 예산, 사용자에게 진행 표시).
- 최종 답변 구성 규칙: 메인 응답이 **실질적이면 머리에 두고** 산출물을 아래 덧붙인다.
  **예고문(`_PLACEHOLDER_MAX_CHARS` 300자 미만)이면 버리고** 산출물을 본문으로 올린다
  — 그대로 두면 사용자가 보는 첫 문장이 여전히 “기다려 주세요”가 된다.
- 계측 정정: `TaskList`(상태조회)를 회수로 세던 것을 분리(`turn_polls` vs `turn_harvests`).
  폴링만 하고 끝난 경우를 **정확히 지목하는 경고** 추가.
- 거짓 로그 2건 정정: `요청 run_in_background`가 생략/명시False를 구분 못 하던 것,
  P3 경고가 “_end_gate가 종료를 보류한다”고 말하던 것(§13 이후 보류하지 않는다).

### 검증
`collect.py`(예고문 사례): 4건 전부 수집, 각 영역 원문이 답변에 포함, **예고문은 제외**.
`dup_terminal.py`(실질 답변 사례): 4400자 메인 답변이 **머리에 유지**되고 산출물은 아래로.
회귀: 부작용 17/17 · 동시 접속 20/20 · 감사 충족 · harvest A/B 유지.

### 교훈 (재발 방지)
- **프롬프트로 모델 행동을 세 번 고치려 했으면 멈추고 설계를 바꿔라.** 모델이 안 하는 일을
  시키는 대신, **서버가 대신 할 수 있는지**를 먼저 본다. 여기서는 이미 받고 있던 데이터를
  버리고 있었다.
- **버리는 데이터가 있는지 먼저 확인하라.** 터미널 이후 `ResultMessage`를 `continue`로 흘리고
  있었는데, 그 안에 사용자가 원하던 결과가 들어 있었다.
- **최종 답변의 머리에 무엇이 오는지가 사용자 경험을 결정한다.** 내용을 붙여도 예고문이 먼저면
  “기다리라는 답”으로 읽힌다.
- **상태조회와 실제 회수를 같은 카운터로 세지 마라.** “회수 1회”가 실은 폴링이었다.

---

## 회수 실패의 실제 원인 — task id를 못 얻어 `TaskOutput`을 부를 수 없었다
- **날짜** 2026-07-30 · **기준 커밋** `2b4a600` · **상세 보고서** `docs/rev_history/2026-07-29_turn-lifecycle-and-multiclient.html` (§14)

### 확인 방법이 결정적이었다
도구 존재 여부를 CLI 번들 grep으로 확인하려 했으나, 이 설치에는 **SDK가 CLI를 동봉하지 않아**
(`site-packages/claude_agent_sdk/`에 `cli.js`·`.mjs` 없음) 실패했다.
→ **에이전트에게 직접 물었다**: “너가 지금 사용할 수 있는 도구의 전체 목록을 나열해라.”
이것이 권위 있는 답이었다. 결과:

```
Agent                                                        ← 스폰
TaskCreate TaskGet TaskList TaskOutput TaskStop TaskUpdate    ← 작업 관리 6종
SendMessage
```

### 원인
`TaskOutput`은 **존재했다.** 그런데 모델은 `Agent` 5회만 부르고 회수를 시도조차 하지 않았다
(`모델 도구 호출` 로그에 `TaskOutput` 없음). 이유: **`Agent` 호출의 ToolResult가 오지 않아
task id를 얻지 못했다.** `TaskOutput`은 id를 인자로 받으므로 **부를 수가 없었다.**
프롬프트가 “TaskOutput으로 회수하라”고 지시해도 id가 없으면 실행 불가능한 지시다.

### 해결
- **`TaskList`를 회수 경로의 첫 단계로.** id를 몰라도 자기 작업을 열거할 수 있다.
  프롬프트를 `스폰 → TaskList로 열거 → 완료분마다 TaskOutput → 전부 반영 후 종료`로 재작성.
  **“`TaskList`를 부르지 않고 답을 쓰지 마라”**를 명시.
- **`Task*` 6종 + `SendMessage` 전체를 사전승인**(`_SUBAGENT_HARVEST_TOOLS`). 기존엔
  `TaskOutput`/`TaskList`/`TaskStop`만 있었다 — 계열은 통째로 열어야 한다.
- 회수 실패 시 대안 경로(직접 위임 도구로 확인 후 결론)를 프롬프트에 명시 — 지시가 실행
  불가능할 때 모델이 예고문으로 도피하지 않게.

### 검증
`harvest.py`: A(회수 없음)=`회수 0회` + 경고 → B(TaskList→TaskOutput)=**`회수 5회`**, 실제 종합.
회귀: 부작용 17/17 · 동시 접속 20/20 · 감사 충족 · dup_terminal 통과.

### 교훈 (재발 방지)
- **도구 목록은 에이전트에게 직접 물어라.** 번들 grep·문서 추측보다 정확하고 10초면 된다.
  이 한 번의 질문이 세 번의 잘못된 결론(“아키텍처 불가” → “승인 누락” → “도구 없음”)을 끝냈다.
- **인자가 필요한 도구를 지시할 때는 그 인자를 얻는 경로도 함께 지시하라.** id를 주지 않고
  “id로 조회하라”고 하면 실행 불가능한 지시다 — 모델은 그럴 때 말로 도피한다.
- **도구 계열은 통째로 승인하라.** `Task*` 중 일부만 열면 열거→조회 흐름이 끊긴다.
- **실행 불가능한 지시에는 항상 대안 경로를 붙여라.** 그것이 예고문 도피를 막는 마지막 방어선이다.

---

## 터미널 이후 서브에이전트 대기는 무용 — 최종 답변이 갈아치워짐
- **날짜** 2026-07-30 · **기준 커밋** `7ed77ce` · **상세 보고서** `docs/rev_history/2026-07-29_turn-lifecycle-and-multiclient.html` (§13)

### 실서버 로그가 알려준 세 가지 새 사실
```
09:42:14 ResultMessage 수신 (num_turns=13)   ← 메인 답변 완성(7923자), 서브에이전트 5개 생존
09:42:15 도구 완료 ← Bash  →  asyncio ERROR: Task exception was never retrieved
         CLIConnectionError('ProcessTransport is not ready for writing')   ×2
09:45:26 ResultMessage(num_turns=1) ×5 연속 → 각각 "터미널 …drain 대기" 재기록
09:45:26 서브에이전트 5개 incomplete (210~239s)
```

1. **터미널 ResultMessage 이후 CLI 서브프로세스는 도구 결과를 받지 못한다.** 위임 Bash가 끝나
   SDK가 결과를 되돌려 쓰려는 순간 `ProcessTransport is not ready for writing`이 났다.
   → **그 시점 이후 서브에이전트가 무엇을 하든 모델에게 전달될 경로가 없다.**
   그런데 `_end_gate`는 서브에이전트가 살아있다고 판단해 **192초를 기다렸다가 전부 버렸다**.
   사용자 대기 시간만 3분 늘었다 — 기다림이 아무것도 회수하지 못했다.
2. **서브에이전트발 ResultMessage가 `parent_tool_use_id` 없이 5개 연달아 온다.** P3에서 "가드가
   발동하지 않는다"고 적어둔 그 상황이 실제로 발생했다. 그리고 `run()`이 `result_payload`를
   **덮어써서 7923자 메인 답변이 짧은 서브에이전트 결과로 갈아치워질 수 있었다.**
3. SDK 내부 태스크의 transport 오류가 **전체 트레이스백**으로 찍힌다(우리가 await할 수 없는 태스크).

### 해결
- **`_end_gate`에서 서브에이전트 대기 제거.** 이제 기다리는 것은 **진행 중인 위임 왕복뿐**이다
  (사용자 PC에서 실행 중인 도구의 결과·부수효과를 잃지 않기 위해 — P0-B). 서브에이전트 산출물은
  모델이 **턴 안에서** 회수해야 하며, 못 했으면 이미 잃은 것이다. `_SUBAGENT_QUIET_SECONDS`는 폐기.
- **터미널 결과를 덮어쓰지 않는다.** `saw_result` 이후 오는 ResultMessage는 무시하고 WARNING만
  남긴다(첫 터미널 = 메인 답변).
- **SDK teardown 부산물 소음 차단.** `main.py`에 루프 예외 핸들러를 달아 transport 오류만
  INFO 한 줄로 낮춘다. ⚠ 그 밖의 예외는 기본 핸들러로 넘겨 **트레이스백을 유지**한다.

### 검증
`dup_terminal.py`로 로그 순서를 그대로 재현: 최종 답변이 메인 것(4400자)으로 유지되고,
서브에이전트를 기다리지 않아 종료까지 **0.2s**(로그는 192s 대기).
회귀: 부작용 17/17 · 동시 접속 20/20 · 감사 충족 · harvest A/B 유지.

### 교훈 (재발 방지)
- **"살아있다"와 "결과를 받을 수 있다"는 다르다.** 서브에이전트는 살아 있었지만 결과가 도달할
  통로(transport)가 이미 닫혔다. **기다림의 전제는 '받을 수 있는가'이지 '살아있는가'가 아니다.**
- **터미널 신호는 한 번만 유효하다.** 이후 같은 타입 메시지가 와도 최초 결과를 유지하라 —
  덮어쓰면 사용자가 받는 최종 답변이 조용히 바뀐다.
- **우리가 await할 수 없는 남의 태스크 예외는 예외 핸들러로 분류하라.** 단 알려진 무해 조건만
  낮추고 나머지는 트레이스백을 유지해야 한다(과잉 억제 금지).

---

## 진짜 근본 원인 — 스폰만 승인하고 **결과 회수 도구를 승인하지 않았다**
- **날짜** 2026-07-30 · **기준 커밋** `bf3a6cc` · **상세 보고서** `docs/rev_history/2026-07-29_turn-lifecycle-and-multiclient.html` (§12)

### 증상
“병렬 에이전트를 수행하고 결과가 모이는 대로 종합 리뷰를 제공하겠다”며 턴 종료.
2026-07-26 이후 **다섯 번** 재발. 직전 대응은 서브에이전트를 아예 끈 것이었다(= 회피).

### 원인
`_build_options`가 **스폰 도구(`Agent`/`Task`)만** `allowed_tools`에 넣었다. SDK는 서브에이전트를
백그라운드로 띄우고 ToolResult로 `"started in background"` ack만 준다 — **실제 산출물은 모델이
회수 도구(`TaskOutput`/`TaskList`)로 읽어야 한다.** 그 도구가 사전승인 목록에 없었으므로 모델은
결과를 읽을 수단이 없었고, 할 수 있는 유일하게 정직한 말을 했다: “결과가 모이는 대로 정리하겠다.”

**즉 시작하는 문은 열고 수확하는 문은 닫아둔 것이다.** 이는 이 저장소에 이미 기록된
`[H-2] 등록해도 allow 누락 → 차단/대기`와 **완전히 같은 부류**의 실수다(외부 MCP 서버를 등록만
하고 도구를 allow하지 않아 차단되던 건). 그 교훈이 있었는데도 서브에이전트에 적용하지 못했다.

### 해결
- **`_SUBAGENT_HARVEST_TOOLS`**(`TaskOutput`/`TaskList`/`TaskStop` + `Agent*` 변형) 신설,
  스폰 도구와 **한 세트로** 승인. 도구명이 SDK 버전에 따라 두 계열이라 양쪽을 모두 등재(무해).
- **`ALLOW_SUBAGENTS` 기본 ON 복귀** — 스위치는 kill switch로만 남긴다.
- **ack는 완료로 세지 않고 살려둔다** — `_end_gate`가 턴을 붙잡아 모델이 회수할 시간을 준다.
  단 **회수 이력이 1회라도 있으면**(`turn_harvests > 0`) 모델의 종료 판단을 신뢰해 즉시 끝낸다
  (안 그러면 정상 턴이 무활동 창 180초만큼 지연된다).
- **관측**: 메인 세션의 **모든 도구 호출명**을 INFO로 남긴다(회수 도구가 승인 누락으로 거부돼도
  지금까지 아무 로그가 없었다). 메인 세션 도구 실패는 WARNING. 턴 요약에 `산출물 회수 N회` 추가.
  **스폰했는데 회수 0회면 WARNING** — 원인을 직접 지목한다.
- `prompts.py`: 병렬 스폰 지시 복원 + **“스폰은 시작일 뿐이다. TaskOutput으로 반드시 회수하라”**를
  최상위 규칙으로. 회수 실패 시 직접 위임 도구로 확인하라는 대안 경로도 명시.

### 검증
`harvest.py` 하니스 A/B 대조:
- A(회수 도구 없음) = 신고 증상 재현 → `4개 스폰 · 회수 0회` + 원인 지목 WARNING, 응답은 예고문.
- B(회수 도구 승인) → `4개 스폰 · 회수 4회`, 응답은 **실제 종합 리뷰**.
회귀: 부작용 17/17 · 동시 접속 20/20 · 감사 충족 · 리뷰 수정 6/6 · quiet_gate 2/2.

### 교훈 (재발 방지)
- **권한을 열 때는 “왕복 한 세트”를 열어라.** 시작(spawn)·조회(list)·수확(output)·중단(stop)은
  한 기능의 부분들이다. 하나만 승인하면 모델은 시작만 하고 아무것도 못 가져온다.
  이미 `[H-2]`로 기록된 교훈인데 서브에이전트에 적용하지 못했다 — **교훈은 부류로 일반화해서
  적용해야 한다.**
- **“기능을 끈다”는 근본 원인 제거가 아니다.** 끄면 증상은 사라지지만 사용자는 기능을 잃는다.
  끄기 전에 **“이 기능이 성립하려면 무엇이 더 필요한가”**를 먼저 묻는다.
- **“아키텍처가 불가능하다”는 결론은 증거가 필요하다.** 나는 회수 경로를 확인하지 않고
  불가능하다고 단정했다. 도구 목록 한 번만 봤으면 알 수 있었다.
- **모델이 시도한 도구명을 남겨라.** 승인 누락은 모델 쪽에서 조용히 실패하므로, 서버가 시도를
  기록하지 않으면 영원히 보이지 않는다. 이 로그 한 줄이 다섯 번의 재발을 막을 수 있었다.

---

## Agent는 기본 백그라운드, ack(0.0s)를 완료로 오인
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
> ⚠ **2026-07-30 정정** — 아래 “기본 OFF”는 **근본 원인 제거가 아니라 회피**였다. “아키텍처가
> 백그라운드 결과를 받을 수 없다”는 결론 자체가 틀렸다 — 받을 **도구**가 있는데 그것을 승인하지
> 않았을 뿐이다. [진짜 근본 원인](#진짜-근본-원인--스폰만-승인하고-결과-회수-도구를-승인하지-않았다) 참조.
> 유효하게 남은 것은 **ack 판정을 관측 소요시간으로 바꾼 것**이다.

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
> ⚠ **후일 정정** — 아래 **P0-A(프롬프트로 동기 스폰 요구)와 P0-C(요청 인자로 background 판정)는
> 둘 다 오답이었다.** SDK 기본값이 백그라운드라 요청 인자 판정은 정반대로 읽혔고, 프롬프트 요구는
> 지켜지지 않았다. 최종 결론은 **서브에이전트 기본 비활성화**다 —
> [원인 확정 항목](#agent는-기본-백그라운드-ack00s를-완료로-오인) 참조.
> P0-B(종료 게이트에 위임 왕복 포함)·P1(tool_cancel)·P2(지각 결과 흡수)는 유효하다.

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

> ⚠ **2026-07-29 재해석** — 당시 “모델 행동, 서버 버그 아님”으로 종결했으나, 그 뒤 같은 증상이
> 네 번 재발한 끝에 원인이 **서브에이전트 ack(0.0s) 오인**으로 확정됐다. 이 관측도 같은 뿌리였을
> 가능성이 있다. **“모델 행동”으로 결론 내기 전에 서버가 무엇을 관측하고 있는지 먼저 확인할 것** —
> 당시엔 턴 활동 요약 로그가 없어 가릴 수단 자체가 없었다.

### 교훈 (재발 방지)
- 조기 종료를 봤을 때 **먼저 서버/모델 책임을 가른다** — 브리지 왕복 로그(`DEEPASSIST_BRIDGE_DIAG`)로
  위임이 정상 완료됐는지 확인. 위임이 멀쩡하면 모델 종료 행동 쪽이다.
- SDK가 이미 하는 종료 판정을 **서버에서 흉내내 강제하지 마라** — 프롬프트(`prompts.py`)로
  "미완 작업을 남기고 끝내지 말라"를 각인하는 방향으로 유도한다.
