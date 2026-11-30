# 트러블슈팅 — tools

> 도메인: `deepassist/tools/` — 위임 MCP(`delegated`) + knowledge MCP(`knowledge`) 정의.
> 도구 이름·클라이언트명·비활성 내장의 SSOT는 `tools/registry.py`. 작성법·양식은 [README](README.md).
> 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-11-30 | [타임아웃으로 끝난 bash 뒤의 같은 검색에 "그 사이 파일을 바꾸지 않았다"가 붙는다 — 계수를 결과를 받은 경로에서만 비웠다](#타임아웃으로-끝난-bash-뒤의-같은-검색에-그-사이-파일을-바꾸지-않았다가-붙는다--계수를-결과를-받은-경로에서만-비웠다) | 해결·`1.4.3` · 규칙 문서 ↔ 코드 대조에서 발견 · 재현 테스트 + 음성 대조 |
| 2026-11-17 | [모델이 이미지의 서버 사본 경로를 다시 읽으면 깨진 텍스트 20만 자가 컨텍스트에 든다 — 서버 스풀 읽기가 텍스트 전용이었다](#모델이-이미지의-서버-사본-경로를-다시-읽으면-깨진-텍스트-20만-자가-컨텍스트에-든다--서버-스풀-읽기가-텍스트-전용이었다) | 해결·`1.3.0` (`_spool_image_result`) · 0단계 하네스로 발견 |
| 2026-11-15 | [한 대화의 모델이 만든 예약(Cron)이 다른 사용자의 대화에 들어간다 — 서버에서만 도는 내장 도구가 켜져 있었다](#한-대화의-모델이-만든-예약cron이-다른-사용자의-대화에-들어간다--서버에서만-도는-내장-도구가-켜져-있었다) | 해결 (`SERVER_SIDE_BUILTINS` · `CLAUDE_CODE_DISABLE_CRON=1` · v1.2.11) · 하네스 재현 + 음성 대조 · ⚠ 운영 서버에 이미 남은 예약 파일은 미확인 |
| 2026-10-23 | [첫 rag_search에서 이벤트 루프가 1.3초 멈췄다 — faiss 로드 구간(to_thread 안인데도)](#첫-rag_search에서-이벤트-루프가-13초-멈췄다--faiss-로드-구간to_thread-안인데도) | 관찰 — 원인 미확정 |
| 2026-10-23 | 임베딩 401에도 키 출처 로그가 없었다(`knowledge._call_sync`) — 본문은 [rag.md](rag.md#임베딩-401에도-키-출처-로그가-한-건도-남지-않았다--rag가-예외를-문자열로-바꿔-돌려줘-knowledge의-except에-닿지-않았다) | 해결 |
| 2026-10-05 | [내장 도구 인자명(offset/limit)이 조용히 무시됨 — read가 매번 첫 500줄만 돌려줬다](#내장-도구-인자명offsetlimit이-조용히-무시됨--read가-매번-첫-500줄만-돌려줬다) | 해결 (`_fold_builtin_aliases`·`_drop_unknown_args`) |
| 2026-10-05 | [같은 grep 반복으로 턴이 중단 — 서버에 검색 반복을 보는 장치가 없었다](#같은-grep-반복으로-턴이-중단--서버에-검색-반복을-보는-장치가-없었다) | 완화 (`_track_search_repeat`) · 중단 원인 미확정 |
| 2026-09-27 | 위임 도구 범위 인자 선언 + 서버 상한 + `read` 이어 읽기 안내 (본문: [orchestration.md](orchestration.md#컨텍스트-한도-초과가-반복--지침은-전량-읽기를-시켰고-나눠-읽을-인자는-선언돼-있지-않았다)) | 완화 (ADR-0010 구현) |
| 2026-08-16 | 취소 경로 도구 통지가 실제로는 안 나감(`await`가 되튕김 → `bridge.send_soon`) (본문: [ws-transport.md](ws-transport.md#취소-처리-중에는-await-send가-끝까지-가지-못한다--통지가-조용히-증발)) | 해결·`6526419` |
| 2026-08-15 | 위임 도구 시작 통지 신설 + 타임아웃·연결끊김·취소에도 완료 통지 (본문: [orchestration.md](orchestration.md#진행-표시가-사후-요약이라-실행-중-침묵--실패-무통지--중간-서술-소실)) | 해결·`5666569` |
| 2026-08-10 | [Bash 실패가 같은 형태로 반복 — 결과 본문에 유형별 안내를 주입(127·타임아웃·128·시그널)](#bash-실패가-같은-형태로-반복--결과-본문에-유형별-안내를-주입127타임아웃128시그널) | 해결 (`_maybe_bash_hint`) |
| 2026-08-07 | [없는 경로 반복 시도 + glob 스키마가 `path`를 필수로 강제 — 한 턴에 도구 실패 6건](#없는-경로-반복-시도--glob-스키마가-path를-필수로-강제--한-턴에-도구-실패-6건) | 해결 (스키마 완화 · 반복 감지 · 타임아웃 정렬 · 경로 검증) |
| 2026-08-07 | [CLI가 서버에 spool한 도구 결과를 read하면 실패 — 서버 경로를 클라에 위임](#cli가-서버에-spool한-도구-결과를-read하면-실패--서버-경로를-클라에-위임) | 해결 (스풀 직접 읽기) |
| 2026-08-06 | 모델 생성 `python -c` 코드의 SyntaxError(`!r`)·`ModuleNotFoundError` — bash 도구 설명 보강 (본문: [vscode-client.md](vscode-client.md#webfetch가-http-4xx의-사유를-버린다--상태-코드만-보고-엔드포인트를-헤맴)) | 억제 (도구 설명) |
| 2026-07-29 | [RAG 도구가 이벤트 루프를 막아 다중 클라이언트 전체가 정지](#rag-도구가-이벤트-루프를-막아-다중-클라이언트-전체가-정지) | 해결 |

---

## 타임아웃으로 끝난 bash 뒤의 같은 검색에 "그 사이 파일을 바꾸지 않았다"가 붙는다 — 계수를 결과를 받은 경로에서만 비웠다
- **날짜** 2026-11-30 · **기준 커밋** `7afaed2` · 규칙 문서(`CLAUDE.md`)를 코드와 대조하다 발견(운영 신고 아님)
- 관련: `tools/delegated._delegate` · `_forget_searches_after_mutation` · `tests/test_search_repeat_tracking.py` · `tests/test_tool_range_args.py`

### 증상
`grep` → `bash`(위임이 `TimeoutError`로 끝남) → 같은 인자의 `grep` 순서에서 두 번째 검색 결과에 "이번 턴에 같은 인자의 검색이 2번째다 … 그 사이 파일을
바꾸지 않았으므로 결과는 같다"가 붙는다. 재현: `test_bash_that_timed_out_also_clears_the_counters`(변경 전 코드에서 실패).

### 원인
검색 계수(`turn_repeat_calls` · `turn_empty_searches`)를 비우는 줄이 `_delegate`의 **결과를 받은 뒤 경로**에만 있었다. 위임이 타임아웃 · 연결 오류로 끝나면
그 앞에서 반환하므로 비우지 않는다. 서버가 결과를 받지 못한 것과 클라에서 명령이 돌지 않은 것은 다르다 — 상한을 넘긴 빌드는 파일을 이미 바꿨을 수 있다.

### 해결
비우는 일을 `_forget_searches_after_mutation`으로 떼어 두 경로(결과 수신 · 타임아웃/연결 오류)에서 부른다. 취소(`CancelledError`)는 턴이 끝나는 경로라
`begin_turn`이 비운다.

함께 고친 검증 수단: `tests/test_tool_range_args.py`의 `_POINTER`가 도구명 앞 경계에 `\b`를 써서 한글에 붙은 도구명(`이때read의 start_line`)을 놓쳤다
(한글도 `\w`). `_guide_pointers`와 같은 `(?<![A-Za-z_])`로 바꾸고 판별력 테스트를 더했다(변경 전 패턴에서 실패).

### 교훈 (재발 방지)
- "도구가 실행됐다"와 "결과를 받았다"는 다른 사건이다. 부수효과에 걸린 상태 정리는 **요청이 나간 뒤의 모든 종료 경로**에 건다.
- 안내 문구가 사실을 단정하면("바꾸지 않았으므로") 그 사실을 보장하는 경로를 전부 확인한다.

## 모델이 이미지의 서버 사본 경로를 다시 읽으면 깨진 텍스트 20만 자가 컨텍스트에 든다 — 서버 스풀 읽기가 텍스트 전용이었다
- **날짜** 2026-11-17 · SDK 0.2.173 · CLI 2.1.309
- 관련: `tools/delegated._read_server_spool` · `_spool_image_result` · `tools/harness/image_phase0.py` · `docs/design/image-input.html` D13

### 증상
이미지 입력 0단계 실측에서 드러났다(운영 사고가 아니라 구현 전 발견). CLI는 MCP 도구 결과의 이미지 뒤에 `[Image: source: <서버의 tool-results 경로>]`
한 줄을 붙여 모델에 보내고 원본을 그 경로에 저장한다. 그 경로를 위임 `read`로 다시 열면 서버 스풀 우회가 원본 JPEG를 UTF-8로 읽어,
2MB JPEG에서 **200,000자(U+FFFD 45%)**를 컨텍스트에 넣었다.

### 원인
`_read_server_spool`은 스풀을 언제나 텍스트로 읽었다(`open(..., errors="replace")`). 스풀이 도구 결과의 텍스트 사본뿐이던 때는 맞았지만,
CLI는 이미지 결과도 같은 자리에 원본으로 저장한다.

### 해결
스풀 파일의 앞부분 매직 바이트로 이미지를 알아보면 텍스트로 읽지 않는다. 이 턴의 모델이 이미지를 볼 수 있으면 이미지 블록으로, 아니면
"이미 받은 이미지다 — 다시 읽지 마라" 안내로 돌려준다(`_spool_image_result`). 도구 지침에도 같은 문장을 둔다(`prompts.IMAGE_GUIDE`).
고정 `tests/test_image_result.py`(스풀 4건 · 종전 동작 기록 1건) · 실측 `tools/harness/image_e2e.py` E4(재참조는 클라로 위임되지 않고 서버가 이미지로 돌려준다).

### 교훈 (재발 방지)
- CLI가 결과를 어디에 · 어떤 형태로 저장하는지는 도구 종류마다 다르다. 스풀을 읽는 코드는 "텍스트 사본"이라고 단정하지 않는다.
- 새 결과 형태(이미지)를 들이기 전에 실측 하네스로 CLI가 그것을 어떻게 다루는지 먼저 본다 — 정적 조사로는 이 줄이 보이지 않았다.

## 한 대화의 모델이 만든 예약(Cron)이 다른 사용자의 대화에 들어간다 — 서버에서만 도는 내장 도구가 켜져 있었다
- **날짜** 2026-11-15 · **기준 커밋** `6984d35+` · 파일 `deepassist/tools/registry.py`(`SERVER_SIDE_BUILTINS`) · `deepassist/llm/env.py`
  (`CLAUDE_CODE_DISABLE_CRON`) · 테스트 `tests/test_server_side_builtins.py` · 하네스 `tools/harness/server_builtins_probe.py`

### 증상
운영 신고는 없다. 스킬 평가 중 "모델이 가진 도구로 서버 공간에 닿을 수 있는가"를 실제 서버와 CLI(SDK 0.2.173 · CLI 2.1.309)로 확인하다가 발견했다.
각본 LLM이 `CronCreate(cron="* * * * *", durable=true)`를 부르자 성공했고, 서버의 에이전트 작업 폴더에 `.claude/scheduled_tasks.json`이 생겼다.
그 대화의 연결을 150초 열어 두는 동안에는 예약이 터지지 않았다. 연결을 끊고 **새로 접속한 다른 대화**의 첫 턴에 예약 문구가 사용자 메시지로
들어갔다(예약 파일의 `lastFiredAt`이 그 턴의 시각과 같다). 예약은 7일 뒤 만료된다(CLI 안내).

### 원인
SDK 내장 도구는 서버에서 실행된다. 파일 · 셸 · 웹 8종은 위임 도구로 바꿔 껐지만(`DISABLED_BUILTINS`), **위임 대체물이 없는 내장 도구는 도구 목록에
그대로 남아 있었다** — `CronCreate` · `CronDelete` · `CronList` · `ScheduleWakeup` · `NotebookEdit` · `EnterWorktree` · `ExitWorktree` · `Workflow`.
`CronCreate`의 durable 예약은 CLI 작업 폴더에 적히고, 그 폴더에서 도는 어느 CLI든 때가 된 예약을 사용자 메시지로 넣는다. 작업 폴더(`config.AGENT_CWD`)는
모든 접속이 함께 쓰는 고정 경로다(루트 `CLAUDE.md` "공유 자원은 세션 소유가 아니다"). 그래서 한 사용자의 모델이 남긴 예약이 다른 사용자의 대화에 들어간다.
나머지 도구는 같은 탐침에서 언제나 오류였다(`NotebookEdit`: 내장 Read가 꺼져 있어 "먼저 읽어라" · `EnterWorktree`: 작업 폴더가 git 저장소가 아니다 ·
`Workflow`: 승인 대기). `ScheduleWakeup`은 성공했고 `/loop` 전용이다.

### 해결
- `tools/registry.py`에 `SERVER_SIDE_BUILTINS`(위 8종)를 두고 `DISABLED_BUILTINS`에 더했다 → `disallowed_tools`로 도구 목록에서 빠진다.
- `llm/env.build_agent_env`가 `CLAUDE_CODE_DISABLE_CRON=1`을 언제나 싣는다. 도구만 빼면 **이미 남아 있는 예약 파일이 계속 터진다** — 하네스에서
  env 노브만 넣었을 때 남은 예약이 들어오지 않았고, 노브를 뺀 음성 대조 대화에서는 같은 파일의 예약이 들어왔다.
- 하네스 결과(수정 전 → 후): server 대화 "예약이 대화에 들어옴" True → False, 서버 내장 도구 8종 → 없음. 음성 대조(control-B)는 True로 판별력이 있다.
- 실제 서버 경로(DeepAssist + SDK)로도 확인했다: 각본 LLM이 부른 `CronCreate` · `NotebookEdit` · `EnterWorktree` · `Workflow` · `ScheduleWakeup`이
  모두 "No such tool available"로 끝나고, 작업 폴더에 파일이 생기지 않는다.

### 교훈 (재발 방지)
- **"내장 도구를 끈다"는 위임 대체물이 있는 것만 끈다는 뜻이 아니다.** 서버의 파일 · 예약 · 작업 폴더에 닿는 내장 도구는 대체물이 없어도 끈다.
  CLI가 새 내장 도구를 더하면 도구 목록(CLI init의 `tools`)에서 보이므로, SDK·CLI를 올릴 때 하네스로 목록을 다시 본다.
- 도구를 목록에서 빼는 것과 기능을 끄는 것은 다르다. 남아 있는 상태(예약 파일)가 계속 동작하는지는 음성 대조로 확인한다.
- ⚠ 미확인: 운영 서버의 `AGENT_CWD/.claude/scheduled_tasks.json`에 이미 예약이 남아 있는지. 노브가 읽기를 막으므로 터지지는 않지만, 배포 때 파일이
  있으면 내용을 보고 지운다. `TaskCreate`가 서버 `~/.claude/tasks/<세션>/`에 남기는 파일은 세션 단위라 다른 대화로 새지 않는다(그대로 둔다).

## 첫 rag_search에서 이벤트 루프가 1.3초 멈췄다 — faiss 로드 구간(to_thread 안인데도)
- **날짜** 2026-10-23 · **기준 커밋** `b949c41`

서버 기동 뒤 첫 `rag_search`에서 `이벤트 루프 정체 1.31s`. 로그상 `Loading faiss.` → `Successfully loaded faiss.` 구간과 정확히 겹친다. 지연 import는
`asyncio.to_thread` 안에서 도므로, C 확장 로드가 GIL을 쥐는 것으로 **추정**한다(미확인). 첫 호출 1회뿐이지만 그동안 모든 세션이 멈춘다.
다음: `python -X importtime`·루프 tick 계측으로 확인하고, 맞다면 기동 시 미리 로드하는 안을 검토한다.

---

## 내장 도구 인자명(offset/limit)이 조용히 무시됨 — read가 매번 첫 500줄만 돌려줬다
- **날짜** 2026-10-05 · **기준 커밋** `057e850+` · 파일 `deepassist/tools/delegated.py`
  (`_BUILTIN_ARG_ALIASES`·`_fold_builtin_aliases`·`_drop_unknown_args`·`_unknown_args_hint`·`_LOG_KEYS`) ·
  테스트 `tests/test_builtin_arg_aliases.py`

### 증상
실서비스에서 "Read 도구의 오프셋이 동작하지 않는다" — 모델이 뒷부분을 읽으려 해도 결과는 늘
`(줄 1-500/N)`. 오류 없음, 서버 로그에도 아무 흔적 없음(위임 로그가 `file_path`만 찍었다).

### 원인
모델(GLM·Kimi)이 **Claude Code 내장 Read의 인자명** `offset`/`limit`으로 위임 `read`를 불렀다. 위임
스키마는 `start_line`/`end_line`/`max_lines`만 선언하는데, **MCP 입력 검증은 `additionalProperties`를
막지 않아** 미선언 인자가 그대로 통과했다(실제 SDK 0.1.50 + mcp 1.26으로 가짜 세션에 핸들러를 직접
호출해 재현: 클라 수신 `{'file_path': '/a', 'offset': 200, 'limit': 50, 'max_lines': 500}`). 서버의
`_clamp_range_args`도 클라 `tool-executor.read()`도 그 이름을 몰라 기본값(1줄부터 500줄)으로 돌았다.
모델은 내장 도구 인자명으로 학습돼 있어 "선언된 이름만 쓰라"는 지침은 지켜지지 않는다.

### 해결
- **뜻이 같은 이름은 정식 이름으로 접는다**: read `offset`→`start_line`(내장 Read도 1 기준, 0은
  처음부터) · `limit`→`max_lines`(상한 그대로) · grep `glob`→`include` · `head_limit`→`max_matches`.
  정식 이름이 함께 오면 그쪽이 이긴다.
- **접을 곳이 없는 미선언 인자는 버리되 결과에 알린다**("이 인자를 무시했다 + 받는 인자 목록").
  내장 Grep의 `-i`는 "이 grep은 대소문자를 구분한다"를 덧붙인다 — 조용히 버리면 모델은 자기가 요청한
  조건으로 검색됐다고 믿는다. 실행 의미가 없는 `description`만 조용히 버린다.
- ⚠ **스키마엔 없지만 클라가 받는 인자는 `_CLIENT_EXTRA_ARGS`로 보존**: bash `timeout` · edit
  `replace_all` · web_search `max_results`. **검증 중 뒤의 둘이 빠져 있었다** — 첫 구현은 클라에
  닿아 동작하던 `replace_all`·`max_results`를 조용히 버리는 회귀였다(테스트가 모두 통과한 상태에서,
  `tool-executor.ts`의 `args.*` 읽기를 전수 대조해 발견). 클라에 인자를 추가하면 같은 커밋에서 여기도.
- 버린 인자의 WARNING은 같은 (도구, 인자)에 대해 **세션당 한 번**(`Session.seen_unknown_args`) —
  모델이 습관적으로 실어 보내는 인자가 사용자마다 호출 수만큼 찍히지 않게. 모델 안내는 매번.
- 위임 로그에 `pattern`·`include`·`start_line`·`end_line`을 함께 찍는다(`_LOG_KEYS`).
- 별칭을 스키마에 **선언하지는 않는다** — 이름은 하나여야 지침·오류 안내 대조(`test_tool_range_args`)가 산다.

### 검증
- 음성 대조: 수정 전 `delegated.py`로 새 테스트 31건 중 19건 실패(통과 12건은 "붙지 않아야 한다"류).
- 전체 `tests/` 645 passed.
- ⚠ **미확인**: 실서버에서 모델이 실제로 `offset`을 보냈다는 로그는 없다(찍히지 않았으므로). 재현은
  메커니즘(미선언 인자 통과 → 무시)이고, 신고 증상과 일치한다. 배포 뒤 `내장 인자명 접음 ←` 로그로 확정.
- ⚠ **미확인**: 내장 Bash `timeout`(밀리초) 단위 문제 — 로그로 관측되면 그때 정한다.

### 교훈 (재발 방지)
- **스키마 검증이 통과시키는 것과 도구가 이해하는 것은 다르다.** 미선언 인자는 "거부"가 아니라 "무시"가
  기본이고, 무시는 가장 조용한 실패다. 클라에 위임하는 인자는 **서버가 선언 집합과 대조**해야 한다.
- **모델은 자기가 아는 도구의 인자명으로 부른다.** 내장 도구를 shadow하는 위임 도구는 내장 인자명도
  받아야 한다 — 지침으로 막을 수 없다.
- **로그에 인자가 없으면 그 부류의 버그는 보이지 않는다.** 경로만 찍던 로그가 신고 두 건을 모두 가렸다.

---

## 같은 grep 반복으로 턴이 중단 — 서버에 검색 반복을 보는 장치가 없었다
- **날짜** 2026-10-05 · **기준 커밋** `057e850+` · 파일 `deepassist/tools/delegated.py`
  (`_track_search_repeat`·`_SEARCH_TOOLS`·`_EMPTY_SEARCH_HINTS`) · `deepassist/ws/session.py`
  (`turn_repeat_calls`·`turn_empty_searches`) · 테스트 `tests/test_search_repeat_tracking.py`

### 증상
실서비스에서 모델이 grep을 같은(또는 조금씩 다른) 패턴으로 거듭 부르다 턴이 중단됐다.

### 원인
⚠ **중단의 직접 원인은 확정하지 못했다** — 턴 한도(`error_max_turns`)·컨텍스트 초과·사용자 중지 중
어느 경로였는지 로그가 없다(성공한 grep은 pattern조차 로그에 남지 않았다). 확정된 것은 **서버에 반복을
보는 장치가 없었다**는 사실이다: 반복 감지는 "없는 경로"(`_track_missing_path`)와 Bash 실패 유형
(`_maybe_bash_hint`)뿐이고, grep은 0건이어도 `success=True`라 아무 안내가 붙지 않았다.

### 해결 (완화)
- 성공한 grep/glob에 대해 두 신호를 센다: **같은 인자의 반복**(2회째부터 — "같은 호출을 다시 하지 마라,
  전제를 바꿔라") · **결과 없는 검색의 연속**(3회부터 — "패턴을 조금씩 바꾸지 말고 glob으로 파일부터,
  없으면 그것이 결론"). 안내는 하나만 붙인다.
- `write`/`edit`/`bash` 뒤에는 계수를 비운다(워크스페이스가 바뀌면 같은 검색도 반복이 아니다). `read`는
  세지 않는다(이어 읽기·수정 뒤 확인이 정상). 실패한 검색도 세지 않는다(본문이 이미 원인을 말한다).
- **턴은 끊지 않는다** — 끊으면 그것이 또 하나의 조용한 중단이다.
- 반복·연속 임계 도달은 WARNING으로 남긴다. 위임 로그에 `pattern`이 찍힌다(`_LOG_KEYS`).
- ⚠ **알려진 한계**: 계수가 세션 공유라 병렬 서브에이전트의 같은 검색이 서로 반복으로 센다(handler는
  호출자를 모른다). 안내 문구를 "지금 받은 이 결과를 쓰라"로 써서 어느 에이전트에게든 틀리지 않게 했다.

### 검증
- 음성 대조: 수정 전 코드로 반복 감지 테스트 실패 확인. 오탐 경계(다른 인자·수정 뒤·read·실패)는 테스트로 고정.
- ⚠ **미확인**: 이 안내가 실제 모델(GLM·Kimi)의 반복을 멈추는가 — 배포 뒤 `동일 검색 반복`·`빈 검색 연속`
  WARNING 빈도와 그 뒤 턴의 결말로 판단. 안내 뒤에도 반복이 이어지면 다음 수는 **중단 경로를 확정할
  로그**(turn 종료 subtype·누적 토큰)다, 더 긴 안내가 아니다.

### 교훈 (재발 방지)
- **"성공"한 도구 결과도 반복이면 실패다.** 안내 주입을 실패 경로에만 두면 0건 검색의 반복은 영원히 보이지 않는다.
- **같은 문제가 반복되면 다음에 고칠 것은 판별 수단이다**(루트 CLAUDE.md). 이번 변경의 절반은 로그에
  pattern을 찍는 것이다 — 다음 신고는 원인을 확정할 수 있어야 한다.

---

## Bash 실패가 같은 형태로 반복 — 결과 본문에 유형별 안내를 주입(127·타임아웃·128·시그널)
- **날짜** 2026-08-10 · **기준 커밋** `19c6718` · **교차** [orchestration.md](orchestration.md) ·
  [vscode-client.md](vscode-client.md)
- 파일 `deepassist/tools/delegated.py`(`_maybe_bash_hint`·`_BASH_HINTS`) ·
  테스트 `tests/test_bash_hint.py`

### 증상
2026-08-10 서버 터미널 로그에서 Bash 실패 4종이 **각각 한 턴에 여러 번** 반복됐다.

```
09:19:50 [delegated] WARNING: 도구 실패 상세 ← Bash: ⚠️ 종료 코드: 127
         /usr/bin/bash: line 1: python3: command not found
09:33:54 [delegated] WARNING: 도구 실패 상세 ← Bash: ❌ 명령 타임아웃 (300초 초과): …
15:30:35 [delegated] WARNING: 도구 실패 상세 ← Bash: ⚠️ 종료 코드: 128   (stdout엔 ls 결과가 정상)
17:12~17:15 [delegated] WARNING: ⚠️ 종료 코드: null   (3회 연속 — 시그널 종료)
```

### 원인
네 가지 모두 **모델이 실패의 원인과 대처를 모른 채 같은 명령을 다시 냈다**는 공통 구조다.

- **127** — bash 도구는 비대화형 셸(`bash -c`)로 돌아 pyenv·conda·`~/.local/bin`처럼 init
  스크립트로만 PATH에 들어가는 인터프리터가 잡히지 않는다. 모델은 "리눅스니 python3는 있겠지"로 짰다.
- **타임아웃** — `registry.py`의 Bash 설명에 "응답이 없을 수 있는 명령엔 `timeout 60 …`을 붙여라"가
  있었지만 **모델이 긴 명령에 상한을 붙이지 않았다**.
- **128** — 치명 오류(잘못된 인자·저장소 밖 git). stdout에 앞 단계(`ls`)의 정상 결과가 남아 있는데
  모델은 그것을 버리고 재시도했다.
- **null** — 클라 `child.on('close', code)`에 `code === null`이 온 것 = 프로세스가 **시그널로**
  죽었다. 로그 맥락(`파이프라인 중지 (PID=… 및 자식)`)이 원인을 가리킨다: 모델이 `nohup`으로
  띄운 백그라운드 작업을 `pkill`/`kill`로 정리하다 **도구가 띄운 bash 자신(또는 그 프로세스
  그룹 `$$`)까지** 죽였다.

**공통 결함은 안내의 위치였다.** 지침은 시스템 프롬프트에 있었지만 모델이 **실패한 그 순간**
떠올리지 못한다. 이미 `_track_missing_path`(없는 경로 반복)에서 검증된 것과 같은 구조다.

### 해결
`delegated._delegate`가 **bash 실패(success=False)일 때만** `_maybe_bash_hint(output)`를 불러
결과 본문 끝에 유형별 안내를 덧붙인다. 유형은 클라가 실제로 만드는 문구로 판정한다
(`⚠️ 종료 코드: ${code}` · `❌ 명령 타임아웃 (…초 초과)`), 안내는 **하나만** 붙이고
`[서버 안내]` 마커로 중복 주입을 막는다.

- **127** → 빠진 명령 이름을 정규로 뽑아 `command -v <그 명령>`으로 **구체화**해 안내.
- **타임아웃** → 상한 값(`config.TOOL_TIMEOUT`)을 밝히고 ① 명령 자체 상한(`timeout 60 …`)
  ② 작업 분할 ③ `nohup … & echo $!` 후 별도 호출로 로그 확인.
- **128** → 재시도 금지 + **stdout의 부분 결과를 활용**하라 + git이면 저장소 안인지 확인 +
  체인을 분리해 어느 단계가 128을 냈는지 좁혀라.
- **null** → `pkill -P $$`·`kill -- -$$`·범위 넓은 `pkill <이름>` 금지, `pid=$!`로 PID를 남겨
  `kill $pid`, 놓쳤으면 `pgrep -f '<고유 패턴>'`으로 좁혀 확인 후 그 PID만.

⚠ **판정은 건드리지 않았다.** `null`을 success로 정규화하자는 안은 기각했다 — SIGSEGV 같은
진짜 크래시를 삼키게 되고(CLAUDE.md 최우선 원칙), 성공/실패 분류는 클라 tool-executor 책임이다.

### 교훈 (재발 방지)
- **모델에게 줄 안내는 "모델이 반드시 읽는 자리"에 둔다.** 시스템 프롬프트는 턴 시작에 한 번
  읽히고, 실패 순간엔 도구 결과가 유일하게 확실히 읽히는 텍스트다. 같은 실패가 **반복**되면
  지침을 더 쓸 게 아니라 **지침의 위치**를 옮겨야 한다.
- **안내는 구체적이어야 한다** — `command -v python3`처럼 그 자리에서 실행 가능한 다음 수를
  줘야 모델이 같은 명령을 다시 두드리지 않는다.
- **안내와 판정을 섞지 마라.** 안내 주입은 결과 본문만 늘릴 뿐 `is_error`를 뒤집지 않는다.
  뒤집는 순간 그것은 안내가 아니라 은폐다.
- **아무 실패에나 붙이지 마라** — 배경 소음이 되면 정작 필요한 자리에서 읽히지 않는다.
  판별력을 테스트로 고정했다(`TestSilence`).

---

## 없는 경로 반복 시도 + glob 스키마가 `path`를 필수로 강제 — 한 턴에 도구 실패 6건
- **날짜** 2026-08-07 · **기준 커밋** `0b1b590` · **교차** [orchestration.md](orchestration.md) ·
  [vscode-client.md](vscode-client.md) · **상세 보고서** `docs/rev_history/2026-08-07_missing-path-and-glob-schema.html`
- 파일 `deepassist/tools/registry.py`(`_optional_path_schema`) ·
  `deepassist/tools/delegated.py`(`_track_missing_path`·bash timeout 주입) ·
  `deepassist/ws/session.py`(`turn_failed_paths`) · `deepassist/orchestrator.py`(`_augment_prompt`) ·
  `deepassist/prompts.py`(glob `path` 선택 · 경로 없음 대응) ·
  `deepassist-vscode/src/providers/chat-controller.ts`(`attachPaths`, `0.1.32`) ·
  테스트 `tests/test_missing_path_tracking.py` · `tests/test_tool_schema.py`

### 증상
서버 터미널에서 **한 턴에 "모델 도구 실패(메인)" WARNING 6건이 연쇄**로 찍혔다. 모델은
`general_parser/parallel_version` 프로젝트에서 작업하려 했으나 그 경로는 사용자 PC에 없었다
(전수 조사로 시스템 어디에도 없음 — 삭제·이동됐거나 다른 머신의 경로).

```
10:14:12 glob — Input validation error: 'path' is a required property
10:14:41 read — ❌ 파일을 찾을 수 없습니다: …/parallel_version/CURRENT_STATUS.md
10:15:05 bash — ⚠️ 종료 코드: 1 (출력 없음)
10:15:27 bash — head: cannot open 'o_ocp_2p6_pipeline.log' … No such file
10:17:51 bash — ❌ 명령 타임아웃 (120초 초과): cd …/parallel_version && PDF_PATH="…"
```
턴이 실패 연쇄로 낭비되고 사용자에게 산출물이 돌아가지 않는다.

### 원인 (독립 4가지가 한 로그로 수렴)
1. **glob 스키마가 `path`를 필수로 강제**(결정적). `registry.py`의 glob/grep 스키마가 단순 dict
   `{"pattern": str, "path": str}`였다. SDK(`claude_agent_sdk.tool` → `_build_schema`)는 단순
   dict를 받으면 **모든 키를 `required`로** 펼친다. 그래서 표준 Glob처럼 `pattern`만 넘기는
   정상 호출이 거부됐다 — 클라 `tool-executor`는 `path`가 없으면 워크스페이스 루트를 쓰는데
   (`args.path ? resolvePath(args.path) : this.workspace`) **서버 스키마만 표준보다 엄격했다.**
2. **없는 경로로 반복 시도.** 서버는 실패를 그대로 모델에 돌려줄 뿐 "이 경로가 없다"는 사실을
   말해주지 않아, 모델이 같은 경로로 read→bash를 4회 두드렸다.
3. **서버·클라 타임아웃 불일치.** 서버 `TOOL_TIMEOUT=300s`인데 클라는 `args.timeout`이 없으면
   자기 기본값으로 끊는다. 서버가 상한을 **실어 보내지 않아** 값이 두 곳에 따로 적혀 있었다
   (클라 기본 120s 시절 서버가 180초를 더 기다려 줄 작업이 클라에서 먼저 죽었다 — `0.1.28`에서
   클라 기본값만 300s로 올려 **증상만** 사라진 상태였다).
4. **세션 컨텍스트 검증 부재.** `attached_paths`가 사용자 PC에 실제로 있는지 아무도 확인하지
   않았다. 프롬프트 본문에 타이핑된 경로는 더 무방비다(모델이 사실로 믿는다).

### 해결
- **A. 스키마** — glob/grep 파라미터를 **JSON Schema dict**로 직접 쓴다(`_optional_path_schema`).
  이미 JSON Schema 형태이면 SDK가 그대로 통과시키므로 `required: ["pattern"]`이 유지된다.
  ⚠ SDK 내부 동작 의존(§11) → `tests/test_tool_schema.py`가 required 목록을 값으로 고정.
- **B. 반복 감지** — `Session.turn_failed_paths`(턴 단위)에 "없는 경로" 실패를 세고, **2회째부터**
  결과 본문에 `[서버 안내]`(같은 경로 재시도 금지 · glob으로 실제 위치 탐색 · 없으면 사용자에게
  질문)를 덧붙이고 서버에도 WARNING을 남긴다. **도구를 막지는 않는다** — 판단은 모델 몫이다.
- **C. 타임아웃** — `_delegate`가 bash 위임에 `args.timeout = config.TOOL_TIMEOUT`을 실어 보낸다
  (상한의 SSOT는 서버 config, 클라는 1~1800s로 clamp). 모델이 명시한 값은 덮어쓰지 않는다.
- **D. 경로 검증** — 클라 `attachPaths`가 `fs.existsSync`로 거른 뒤 없는 경로는 첨부하지 않고
  경고를 띄운다(존재를 아는 쪽은 클라뿐). 서버는 프롬프트 본문에 절대경로가 보이면
  `_augment_prompt`가 "적힌 경로는 아직 확인되지 않은 문자열"이라는 규칙을 덧붙인다.

### 검증
`pytest tests/ -q` **175 passed**(신규 25). **음성 대조**: 수정 전 소스에 같은 테스트를 돌려
19건 실패(스키마 `KeyError: 'type'`, 추적 상태 `AttributeError`, 안내 미주입, 타임아웃 미전달) —
판별력 확인. 클라 `tsc --noEmit` 통과. ⚠ 서버 재기동해야 반영된다.

### 교훈 (재발 방지)
- **`{"a": str, "b": str}`는 "인자 두 개"가 아니라 "둘 다 필수"라는 뜻이다.** SDK가 dict를 펼치는
  방식 때문에 선택 인자가 조용히 필수가 된다. **선택 인자가 하나라도 있으면 JSON Schema로 직접
  쓸 것** — 그리고 그 전제(SDK가 JSON Schema를 그대로 통과)는 §11 미검증이므로 테스트로 고정한다.
- **서버 스키마는 클라 구현보다 엄격하면 안 된다.** 도구 계약의 실제 관대함은 `tool-executor`에
  있다 — 스키마를 쓸 때 클라 구현의 기본값 처리를 함께 읽을 것.
- **실패를 그대로 돌려주는 것만으로는 루프가 끊기지 않는다.** 모델은 같은 시도를 반복한다.
  반복이 관측되면 **결과에 사실을 한 줄 덧붙여** 다음 행동을 바꾸게 하되, 도구를 막지는 않는다
  (막으면 회피가 되고, 모델이 정당하게 재시도할 여지까지 사라진다).
- **양쪽이 같은 상한을 각자 적어두면 반드시 어긋난다.** 한쪽(서버 config)을 SSOT로 두고 **값을
  실어 보내라.** `0.1.28`에서 클라 기본값만 올린 것은 증상 제거였고, 근본 원인(값의 이중 관리)은
  이번에 제거했다.
- **서버가 검증할 수 없는 사실은 아는 쪽이 검증해 보낸다.** 클라 파일 존재 여부가 그렇다.

---

## CLI가 서버에 spool한 도구 결과를 read하면 실패 — 서버 경로를 클라에 위임
- **날짜** 2026-08-07 · **기준 커밋** `c3b7a20` · **교차** [orchestration.md](orchestration.md)
- 파일 `deepassist/tools/delegated.py`(`_is_server_spool_path`·`_read_server_spool`) ·
  `deepassist/orchestrator.py`(`[L-4 정정]` 주석) · 테스트 `tests/test_spool_read.py`

### 증상
`Read c:\home\ssdeng\…\tool-results\….txt` → "파일 없음". 경로가 **리눅스 절대경로인데
`c:\home\…`로 둔갑**해 있다. 실제 파일은 서버에 91,803바이트로 **존재**했다.

### 원인 (3단계 연쇄)
1. Claude Code CLI가 큰 MCP 도구 결과를 **서버 디스크**에 spool한다 —
   `<CLAUDE_CONFIG_DIR>/projects/<슬러그>/<SDK 세션id>/tool-results/…` — 그리고 그 **서버 경로를
   모델에게 노출**한다.
2. 모델이 이전 결과를 재참조하려고 그 경로를 `read`에 넘긴다.
3. `read`는 **클라이언트로 위임**된다. 그 파일은 서버에만 있으므로 위임할 대상 자체가 없고,
   Windows 클라가 절대 POSIX 경로를 드라이브 경로로 오판해 "없음"으로 끝난다.

### 해결
`_delegate` 진입부에서 **`read` + 스풀 경로**인 경우에만 위임을 우회해 서버에서 직접 읽는다.

- **소유 판정이 핵심**이다. `projects/` 아래에는 이 서버에 붙은 **모든 사용자**의 스풀이 함께
  쌓인다(`AGENT_CWD`가 고정이라 슬러그도 공유). 경로 **모양**만 보고 열어주면 남의 도구 결과를
  읽어주는 통로가 된다 → 판정 키는 `Session.sdk_session_ids`(이 세션이 본 메인·서브에이전트 id 전부).
- `realpath`로 심볼릭 링크·`..`를 먼저 접는다. 문자열 prefix 검사만 하면
  `…/tool-results/../../../etc/passwd`가 통과한다.
- 파일 IO는 `asyncio.to_thread`로 offload(단일 루프 · 다중 클라). 본문 상한 20만 자,
  잘리면 **잘렸다고 밝힌다**. `turn_tool_calls`도 위임 경로와 똑같이 올린다 —
  빠뜨리면 barren("산출물 없이 종료") 판정이 이 활동을 못 본다.

### 후속 — 회수 범위 확장 (2026-08-07, 같은 날)
처음엔 **읽기만 고치고 정리는 남겨 두었다.** 그 상태의 문제: `Session.release()`가 트랜스크립트
`<세션id>.jsonl`만 지우고 **같은 이름의 디렉토리 `<세션id>/`는 아무도 안 지웠다** — 접속마다
무기한 누적(실측: 세션 1개가 49MB, 개발 머신 한 대에 스풀만 65MB). 내용이 사용자 파일 본문·
검색 결과·명령 출력이라 트랜스크립트와 성격이 같은데 **절반만 회수하던 상태**였다.

→ `Session.spool_dirs()`를 추가해 `release()`가 **한 쌍을 함께** 지운다. 판정 키는 그대로
`sdk_session_ids`. 기능 손실은 없다(연결이 끝나면 `sdk_session_id`가 사라져 연결 간 resume
자체가 불가 — 둘 다 이미 안 쓰이는 파일이다).

⚠ **`rmtree`는 파일 삭제와 파장이 다르다.** 안전장치 세 겹을 유지할 것:
① 디렉토리 이름이 **uuid 형식**인 것만 — sid는 SDK가 준 외부 문자열이다.
② **심볼릭 링크 제외** ③ `realpath`가 `projects/` 아래인지 재확인.
**음성 대조로 판별력을 확인했다**(수정 전 방식에 같은 입력):
- 형식 검사가 없으면 `sid="*"`가 프로젝트 안의 **다른 디렉토리를 실제로 삭제**했다.
- realpath 검사가 없으면 프로젝트 디렉토리가 심볼릭 링크일 때 **`projects/` 밖의 트리가
  삭제**됐다.
- (심볼릭 링크 자체는 `shutil.rmtree`가 원래 거부한다 — 이 겹은 데이터 손실이 아니라
  **오류 로그**를 막는다. 셋의 역할이 서로 다르다는 것을 알고 유지할 것.)

### 교훈 (재발 방지)
- **"위임 도구는 전부 클라에서 돈다"는 전제에 예외가 생겼다.** SDK/CLI가 서버 디스크에 무언가를
  쓰고 그 경로를 모델에게 노출하면, 그 경로는 클라에 위임할 수 없다. 새 예외를 만들 때는
  **경로 모양이 아니라 소유권**으로 판정할 것 — 다중 사용자 서버에서 모양은 모두가 공유한다.
- 증상이 "Windows 경로로 둔갑"처럼 보여도 **경로 변환 버그가 아니었다.** 파일이 어느 머신에
  있는지부터 확인하면 3단계 연쇄가 한 번에 보인다.

---

## RAG 도구가 이벤트 루프를 막아 다중 클라이언트 전체가 정지
- **날짜** 2026-07-29 · **기준 커밋** `83b332b` · **교차** [ws-transport.md](ws-transport.md) · **상세 보고서** `docs/rev_history/2026-07-29_turn-lifecycle-and-multiclient.html`

### 증상
다중 클라이언트 동시 접속 정밀 검증 중 발견. 한 클라이언트가 `mcp__knowledge__rag_search`를
호출하는 동안 **다른 모든 클라이언트가 멈췄다.** 실측: 2초짜리 검색 = 이벤트 루프 지연 2053ms,
다른 클라의 ping 왕복 2006ms(유휴 기준선 51ms).

### 원인
`knowledge._make_knowledge_tool`의 `_handler`는 `async def`였지만, 내부 `_call`이
`rag.search.search_knowledge(...)`를 **동기로 그대로 호출**했다. DeepAssist는 단일 이벤트 루프에
다수 클라이언트를 태우므로, 이 CPU 작업(FAISS 조회 + CrossEncoder 리랭킹, 첫 호출은 모델 로드까지)이
도는 동안 WS 수신 루프·위임 왕복·heartbeat·**중지 요청**이 전부 정지했다.
(`from rag import search` 지연 import가 langchain·faiss·sentence-transformers를 끌어오는 첫 호출이 최악.)

부가로 `rag/`는 **락 없는 모듈 전역 상태**를 쓴다 — `rag.search._rag_cache`(DB 캐시),
`rag.base._reranker_model`(리랭커). 스레드로 옮기기만 하면 동시 캐시 미스 시 같은 인덱스/모델을
중복 로드하고 딕셔너리를 동시에 갱신하게 된다.

### 해결
- `_call`을 async로 바꾸고 `asyncio.to_thread(_call_sync, ...)`로 offload(지연 import 포함).
- `_call_sync`를 `_rag_lock`(**`threading.Lock`**)으로 감싸 호출을 직렬화 — `rag/`는 재사용 코드라
  손대지 않고 이쪽에서 보호한다. `asyncio.Semaphore`를 쓰지 않은 이유: SDK가 in-process MCP
  handler를 WSHandler와 다른 이벤트 루프/스레드에서 호출할 수 있어(ws/bridge.py) 루프에 묶인
  동기화 객체는 깨진다.
- `tools/CLAUDE.md`에 "서버직접 도구는 이벤트 루프를 막지 마라" 불변식 신설.

### 검증
동시 접속 하니스 17/17. 루프 지연 **2053ms → 63ms**, 다른 클라 ping 2006ms → 58ms.
3대 동시 RAG 호출 시 rag 동시 진입 최대 1(직렬화 확인), 3대 모두 정상 완료, 루프 지연 54ms.
같이 확인된 것(이상 없음): 세션 작업 디렉토리·`sdk_session_id`·부수효과·`agent_complete` 귀속 격리,
위임 요청 id 전역 유일(오배정 불가), 한 클라의 중지/끊김이 다른 클라에 무영향.

### 교훈 (재발 방지)
- **단일 이벤트 루프 = 한 클라의 동기 작업이 전원의 장애다.** 서버직접 도구(위임하지 않는 것)에
  동기 라이브러리를 쓸 땐 무조건 `asyncio.to_thread`. 무거운 **지연 import도 스레드 안에** 둘 것.
- 재사용 코드(`rag/`)의 전역 상태를 스레드로 노출시키기 전에 **락을 어디서 잡을지 먼저 정하라.**
  남의 모듈을 고치는 대신 호출측에서 직렬화하는 편이 경계를 지킨다.
- SDK handler는 **다른 루프/스레드에서 호출될 수 있다** — 동기화 객체는 루프에 묶이지 않는
  `threading` 계열로.
- 성능/블로킹 측정에서 **관측 태스크를 작업 직후 취소하지 마라.** 지연이 기록되기 전에 죽어
  "통과"로 오독된다(이 이슈도 첫 측정에서 그렇게 놓칠 뻔했다).
