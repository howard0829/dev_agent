# 모듈: tools (`deepassist/tools/`)

> 세션 스코프 컨텍스트. 전체 지도는 [`docs/module-map.md`](../../docs/module-map.md), 파급 규칙은
> 루트 [`CLAUDE.md`](../../CLAUDE.md) "변경 시 확산" 표.

## 책임

Agent SDK MCP 도구 정의. **두 종류**를 구분한다:

- `delegated.py` — **위임형**. 워크스페이스 도구(bash/read/write/edit/glob/grep)를 서버 FS가 아니라
  **클라 PC에서** 실행. `_delegate()`가 `bridge.request(TOOL_REQUEST, {tool_name, arguments})`로 위임하고
  `tool_result`를 기다린 뒤 부수효과(`modified_files`/`diffs`)를 세션에 반영. 경로 인자는 백슬래시→슬래시
  정규화(Windows JSON 이스케이프 방어)하고 `glob` **출력**도 같이 정규화한다 — Windows 클라의 결과는 네이티브
  구분자로 오고 모델이 그 경로를 그대로 `read`에 넘기면 손상이 재발한다(순수 경로 목록이라 안전 — 다른 도구 출력에는
  적용하지 않는다). 위임 호출마다 "{tool} 실행" `status_update`는 보내지 않는다(확장이 Output 채널과 채팅에 매번
  기록해 중복 출력됐다 — 도구 호출 기록은 `tool_call_start/update`가 한다). `build_delegated_server(session)`이 세션 bridge에 바인딩.
  **실패 결과에는 안내를 덧붙인다** — 같은 경로 반복(`_track_missing_path`)과 Bash 실패 유형
  (`_maybe_bash_hint`: 127·타임아웃·128·시그널 종료). 아래 불변식 참조.
  **범위 인자는 정리하고 상한으로 줄여 보낸다**(`_clamp_range_args`), `read`가 파일의 일부만
  돌려줬으면 **이어 읽는 법을 결과에 붙인다**(`_read_continuation_hint`). 아래 "범위 인자" 참조.
  **내장 도구 인자명은 정식 이름으로 접고**(`_fold_builtin_aliases`), 스키마에 없는 인자는
  **버리되 결과에 알린다**(`_drop_unknown_args`). **같은 검색의 반복·빈 검색의 연속**도 센다
  (`_track_search_repeat`). 아래 "모델은 내장 도구의 인자명으로 부른다" 참조.
- `knowledge.py` — **서버직접**. 위임하지 않고 서버에서 `rag/` 모듈을 직접 호출(문서 RAG 의미 검색).
  rag 의존성 미설치 시 graceful 메시지(지연 import). `build_knowledge_server()`는 **세션을 받지
  않는다** — rag 임베딩·리랭커 키는 세션이 아니라 서버 게이트웨이 키(`_rag_api_key`, ADR-0012).
  코드 RAG(심볼·아웃라인·콜그래프)는 폐기 — 소스코드는 위임 도구(glob/grep/read)로 본다.

## ⚠ 불변식: 서버직접 도구는 이벤트 루프를 막지 마라

DeepAssist는 **단일 이벤트 루프에 다수 클라이언트**를 태운다. `knowledge.py`처럼 위임하지 않고
서버에서 직접 도는 도구가 동기 CPU/IO 작업을 루프에서 그대로 실행하면, 그 시간 동안 **모든
클라이언트**의 WS 수신 루프·위임 왕복·heartbeat·**중지 요청**이 함께 멈춘다.
(실측: 2s짜리 rag 검색 = 이벤트 루프 지연 2.05s → offload 후 63ms.)

- 동기 라이브러리 호출은 **`asyncio.to_thread`로 offload**한다(`llm/base.py`의 `urllib_fetch`도 같은 패턴).
  무거운 지연 import(`from rag import search`가 langchain·faiss를 끌어온다)도 스레드 안에 두어야
  한다 — 첫 호출의 인덱스 로드가 가장 오래 막는다. 임베딩·리랭커는 이제 **HTTP 왕복**이라
  블로킹 시간이 네트워크에 좌우된다.
- `rag/`는 **락 없는 모듈 전역 상태**를 쓴다 — `rag.search._rag_cache`(DB 캐시). 여러 스레드가
  동시에 캐시 미스를 내면 같은 인덱스를 중복 로드하고 딕셔너리를 동시에 갱신한다. `rag/`는 재사용
  코드라 손대지 않고 `knowledge._rag_lock`으로 **호출을 직렬화**해 막는다. 검색은 큐잉되지만
  이벤트 루프는 계속 돈다.
  ⚠ **이 캐시에 자격증명은 없다.** API Key는 캐시된 인스턴스가 아니라 호출 시점의 활성 Config에서
  온다(`rag/base.py`의 `_RuntimeEmbeddings`) — 그래서 캐시를 공유해도 키가 섞이지 않는다.
  키는 `_rag_api_key()`가 **게이트웨이 키**(`config.LITELLM_PROXY_KEY`)를 돌려준다(ADR-0012) —
  세션의 LLM 프로바이더 키가 **아니다**. 예전엔 `llm_registry.resolve()`로 세션 키를 썼는데
  vLLM(`needs_api_key=False`)은 패널에 키 입력란이 없어 문서 검색이 죽었다(2026-09-16).
  `build_knowledge_server()`가 세션을 받지 않는 것이 그 계약이다(`tests/test_knowledge_api_key.py`).
  ⚠ 락 범위는 **rag 호출 구간만**이다. 지연 import는 락 **밖**에 둔다 — 파이썬 import 락으로
  이미 스레드 안전한데 우리 락까지 씌우면 첫 호출이 끝날 때까지 뒤 요청이 불필요하게 줄선다.
- 동기화 객체는 **`threading.Lock`**을 쓴다(`asyncio.Semaphore` 아님). SDK가 in-process MCP handler를
  WSHandler와 **다른 이벤트 루프/스레드**에서 호출할 수 있어(`ws/bridge.py` 참조) 루프에 묶인
  객체는 그 경우 깨진다.

새 서버직접 도구를 추가할 때 이 세 가지를 그대로 따를 것.

**검증은 실측으로** — 루프 블로킹은 단일 클라 테스트를 100% 통과한다. 백그라운드 태스크로 이벤트 루프
tick 지연을 재고(`asyncio.sleep(0.01)` 반복 + 실제 경과 시간 비교) 도구를 돌린다.
⚠ **관측 태스크를 작업 직후 취소하면 지연이 기록되기 전에 죽어 "가짜 통과"가 된다** — 실제로 한 번
놓칠 뻔했다. 관측을 충분히 더 돌린 뒤 종료할 것.

## ⚠ 불변식: 안내는 주입하되 **판정은 뒤집지 않는다**

모델에게 줄 지침은 "모델이 반드시 읽는 자리"에 둔다. 시스템 프롬프트는 턴 시작에 한 번 읽히지만
**도구 결과는 실패한 그 순간에 읽힌다** — 같은 실패가 반복되면 지침을 더 쓸 게 아니라 **위치를
옮긴다**(실측: 없는 경로 반복, Bash 127·타임아웃·128·시그널 종료가 모두 한 턴에 반복됐다).

- **성공/실패 분류는 클라 tool-executor 책임이다.** `_maybe_bash_hint`는 `output` 문자열만
  늘리고 `success`/`is_error`를 건드리지 않는다. 뒤집는 순간 그것은 안내가 아니라 은폐다
  (시그널 종료 `code=null`을 success로 정규화하자는 안은 이 이유로 기각됐다 — SIGSEGV 같은
  진짜 크래시를 삼킨다).
- **안내는 구체적이어야 한다** — `command -v python3`처럼 그 자리에서 실행 가능한 다음 수를
  준다. 일반론이면 모델이 같은 명령을 다시 두드린다.
- **아무 실패에나 붙이지 마라.** 배경 소음이 되면 정작 필요한 자리에서 안 읽힌다. 판별력은
  `tests/test_bash_hint.py`의 `TestSilence`가 고정한다.
- ⚠ **턴 단위 계수는 메인과 서브에이전트가 공유한다 — handler는 호출자를 모른다**(루트 CLAUDE.md
  "멀티 에이전트" 불변식). `turn_failed_paths`(없는 경로 반복)·`turn_repeat_calls`·`turn_empty_searches`
  모두 그렇다: 병렬 서브에이전트의 호출이 서로 반복으로 센다. 새 계수·안내를 만들 때는 **① 문구가 다른
  에이전트의 첫 호출에도 거짓이 아닌가 ② 임계가 교차 호출로 오탐을 내지 않는가**를 확인하고, 한계를
  여기 적는다. 검증 중 `_track_search_repeat`에서 실제로 놓쳤다(2026-10-05).
- ⚠ **매칭 시그니처는 클라가 실제로 만드는 문구다**(`⚠️ 종료 코드: ${code}` ·
  `❌ 명령 타임아웃 (…초 초과)` · grep/glob 0건 `일치하는 결과가/파일이 없습니다`). 클라 포맷을
  바꾸면 **같은 커밋에서** 여기도 고칠 것 — 어긋나면 안내가 조용히 사라진다.
- **성공한 결과에도 반복은 센다**(`_track_search_repeat`, 2026-10-05). grep/glob을 **같은 인자로**
  다시 부르면 2회째부터, **결과 없는 검색이 연속** 3회면 안내를 붙인다. `write`/`edit`/`bash` 뒤에는
  계수를 비운다(워크스페이스가 바뀌면 같은 검색도 반복이 아니다 — **성공·실패 무관**, exit≠0으로 끝난 bash도 파일을
  바꾼 뒤일 수 있고 오탐 쪽이 손해다). `read`는 세지 않는다(이어 읽기·
  수정 뒤 확인이 정상 동작이다). **턴은 끊지 않는다** — 끊으면 그것이 또 하나의 조용한 중단이다.
  오탐 경계는 `tests/test_search_repeat_tracking.py`가 고정한다.
  ⚠ **알려진 한계 — 계수는 세션 공유다.** MCP handler는 어느 에이전트가 불렀는지 모르므로 병렬
  서브에이전트가 같은 검색을 하면 서로의 호출이 반복으로 센다. 그래서 안내는 "네가 이미 받았다"가
  아니라 "지금 받은 이 결과를 쓰라"로 쓴다 — 어느 에이전트에게든 맞는 말이다. 호출자를 가릴 수단이
  생기면(SDK가 tool_use에 agent id를 싣는다면, §11) 그때 에이전트 단위로 나눈다.

## ⚠ 불변식: 모델은 **내장 도구의 인자명**으로도 부른다 — 접거나, 버리되 알린다

실측(2026-10-05): 모델이 Claude Code 내장 Read의 `offset`/`limit`으로 위임 `read`를 불렀다. 스키마에
없는 인자인데 **MCP 입력 검증은 `additionalProperties`를 막지 않아** 그대로 통과했고(실제 SDK 0.1.50 +
mcp 1.26으로 재현), 서버도 클라도 그 이름을 몰라 **매번 1~500줄**이 돌아갔다. 오류도 로그도 없었다 —
위임 로그는 `file_path`만 찍었다. 모델은 내장 도구 인자명으로 학습돼 있어 "선언된 이름만 쓰라"는
지침은 지켜지지 않는다.

- **뜻이 같은 이름은 정식 이름으로 접는다**(`_BUILTIN_ARG_ALIASES`): read `offset`→`start_line`
  (내장 Read도 1 기준, 0은 처음부터) · `limit`→`max_lines`(상한은 그대로) · grep `glob`→`include` ·
  `head_limit`→`max_matches`. 정식 이름이 함께 오면 그쪽이 이긴다. **뜻이 같을 때만** 등재할 것.
- **접을 곳이 없는 미선언 인자는 버리되 결과에 알린다**(`_drop_unknown_args` → `_unknown_args_hint`):
  "이 인자를 무시했다 + 이 도구가 받는 인자 목록". 내장 Grep의 `-i`는 특히 — 클라 grep은
  대소문자를 구분하므로 조용히 버리면 모델은 "무시로 검색했는데 없다"고 믿는다. 실행 의미가
  없는 것(`description`)만 조용히 버린다(`_SILENT_EXTRA_ARGS`). 로그는 같은 (도구, 인자)를 **세션당
  한 번만 WARNING**(`Session.seen_unknown_args`, 턴이 바뀌어도 유지) — 모델이 습관적으로 실어 보내는
  인자가 사용자마다 호출 수만큼 찍히지 않게. 모델에게 가는 안내는 매번 붙는다.
- ⚠ **스키마엔 없지만 클라가 받는 인자는 버리면 조용한 회귀다** — `_CLIENT_EXTRA_ARGS`(bash
  `timeout` · edit `replace_all` · web_search `max_results`). 출처는 `tool-executor.ts`의 handler
  시그니처와 `args.*` 읽기 — 클라에 인자를 추가하면 **같은 커밋에서** 여기도. (검증 중 `replace_all`·
  `max_results`가 실제로 빠져 있었다, 2026-10-05.)
  ⚠ 미확인: 내장 Bash의 `timeout`은 **밀리초**다. 로그의 값으로 관측되면 그때 단위를 정한다.
- 위임 로그는 `_LOG_KEYS`(경로 + `pattern`·`include`·`start_line`·`end_line`)를 찍는다 — 신고 두 건
  모두 로그로는 보이지 않았던 것이 이 변경의 절반이다.
- 고정: `tests/test_builtin_arg_aliases.py`. ⚠ 별칭을 스키마에 **선언하지는 않는다** — 이름은 하나여야
  지침·오류 안내와의 대조(`tests/test_tool_range_args.py`)가 유지된다.

## ⚠ 불변식: 도구 결과의 **크기**를 관측한다 (돌려주기 직전에)

도구 결과는 SDK stdin → CLI → **CLI stdout의 NDJSON 한 프레임**으로 되돌아온다. 그 프레임이 SDK
전송 계층의 누적 상한(`config.SDK_MAX_BUFFER_BYTES`, SDK 기본 1MB)을 넘으면 **리더 태스크가 죽고
재동기화 없이 그 턴 전체가 끝난다.** 2026-09-03 대규모 코드 리뷰에서 실제로 그랬는데, 예외에는
길이만 실려 오고 **어느 도구의 결과였는지가 남지 않아** 원인을 확정할 수 없었다(상한을 넘긴
버퍼는 SDK가 그 자리에서 버린다).

- **결과를 반환하기 직전에 `note_tool_output_size(도구, len(출력), 인자요약)`을 부른다.**
  `tools/__init__.py`에 있고 임계(`config.TOOL_OUTPUT_WARN_CHARS`) 초과만 WARNING을 낸다 —
  새 도구를 추가하면 이 호출도 함께 넣을 것(빠지면 그 도구만 사후 추적 불가가 된다).
- **관측이지 절단이 아니다.** 여기서 자르지 않는다. 자를 거면 **잘렸다는 사실을 결과 본문에
  함께 실어야 한다**(`_read_server_spool`의 `_SPOOL_MAX_CHARS` 방식) — 조용한 절단은 모델이
  못 본 것을 모른 채 답하게 만들어 더 나쁘다.
- 스풀 경로 판정(`_is_server_spool_path`)은 `<슬러그>/<세션id>/tool-results/` **접두**만 본다 — 스풀 안에 하위
  디렉토리(`pdf-*` 등, CLI 레이아웃 실측)가 더 있을 수 있어 깊이를 고정하면 그 파일이 위임으로 흘러 실패한다.
- **현재 바이트 상한은 어디에도 없다.** 서버 `_delegate`는 클라 출력을 그대로 돌려주고, 클라
  `tool-executor`의 상한은 전부 **줄·건수 기준**이다(`read` 500줄 · `grep` 200~2000매치 ·
  `glob` 최대 50000경로) — 한 줄이 몇 MB인 minified·lock·생성 파일에는 무력하다. 유일하게 도는
  방벽은 CLI 자체의 `MAX_MCP_OUTPUT_TOKENS`(기본 25,000토큰) 절단뿐이고 그것도 **MCP 도구
  결과에만** 적용된다. 바이트 상한을 도입한다면 서버·클라 **양쪽**을 한 세트로 본다.
- 진단 절차: [`docs/observability/sdk-stream-broken.html`](../../docs/observability/sdk-stream-broken.html)

## ⚠ 불변식: 범위 인자는 **선언 · 상한 · 지침**이 한 세트다 (ADR-0010)

모델이 부를 수 있는 것은 **스키마에 선언된 인자뿐**이다. 클라 `tool-executor`가 지원해도
`registry.py`에 없으면 모델은 그 인자의 존재를 모른다 — `read`가 첫 500줄만 돌려주는데 나머지를
요청할 수단이 없던 것이 그 상태였다(2026-09-27까지).

| 도구 | 범위 인자 | 생략하면 | 상한(`config`) |
|---|---|---|---|
| `read` | `start_line` · `end_line` · `max_lines` | 1줄부터 `READ_MAX_LINES`줄 | `READ_MAX_LINES`(500) |
| `grep` | `include` · `max_matches` | 모든 파일 · 클라 기본 200건 | `GREP_MAX_MATCHES`(500) |
| `glob` | `limit` | 클라 기본(앞의 100개만 노출) | `GLOB_MAX_LIMIT`(1000) |

- ⚠ **인자를 열 때는 상한이 함께 간다.** `read`의 `max_lines`는 클라측 상한이 없다 — 상한 없이
  열면 `max_lines: 999999` 한 번에 파일 전체가 올라와 컨텍스트 한도와 stdout 프레임 상한을 차례로
  건드린다. 인자만 열고 상한을 빠뜨린 중간 상태로 커밋하지 말 것.
- ⚠ **선택 인자가 있는 도구는 JSON Schema로 쓴다.** 단순 dict(`{"file_path": str, "start_line": int}`)는
  SDK가 **모든 키를 required로** 펼쳐, `file_path`만 넘기는 평범한 호출이 전부 거부된다
  (`tests/test_tool_schema.py`).
- ⚠ **`read`만 `max_lines`를 언제나 실어 보낸다**(bash `timeout`과 같은 패턴). `grep`·`glob`은
  명시했을 때만 줄인다 — `glob`은 `limit`이 **있으면 결과 전부를, 없으면 앞의 100개만** 보여 주므로
  생략을 값으로 채우면 동작이 바뀐다.
- ⚠ **상한을 올려 읽는 양을 늘리지 말 것.** 긴 파일을 보는 방법은 나눠 읽기다. 상한은 도구 결과
  하나의 크기이고, 그것이 곧 컨텍스트에 한 번에 들어오는 양이다.
- ⚠ **이어 읽기 안내의 매칭 시그니처는 클라가 만드는 헤더다** — `📄 <경로> (줄 1-500/3000)`.
  클라 포맷을 바꾸면 **같은 커밋에서** `_READ_RANGE`도 고칠 것(어긋나면 안내가 조용히 사라진다).
  다 읽은 파일에는 붙이지 않는다 — 배경 소음이 되면 필요한 자리에서 안 읽힌다.
  ⚠ **클라는 줄 수를 `split('\n')`으로 센다** — 개행으로 끝나는 파일은 끝에 빈 줄 하나가 더
  세어져 500줄 파일이 `(줄 1-500/501)`로 온다. 남은 것이 1줄이면 안내는 그 사실을 말한다.
- `start_line`이 `end_line`보다 크면 **끝을 버리고 시작부터 읽는다** — 그대로 보내면 클라가 본문
  없는 헤더만 돌려준다. 읽을 수 없는 값(음수·문자·bool)을 인자째 버리는 것과 같은 취급이다.
- **지침이 가리키는 인자는 테스트가 스키마와 대조한다**(`tests/test_tool_range_args.py`) —
  `prompts.py`와 `orchestrator._ERROR_HINTS`가 선언 없는 인자를 가리키면 실패한다.
  ⚠ 지침 문구 검사에 `\b`를 쓰지 않는다 — 한글도 `\w`라 "include로"에는 단어 경계가 없다.
  `(?<![A-Za-z_])…(?![A-Za-z_])` lookaround를 유지할 것.
- ⚠ **서브에이전트가 시스템 프롬프트의 도구 지침을 받는지는 확인하지 못했다**(§11 미검증).
  받지 못해도 닿아야 하는 사용법은 도구 설명(`registry.py`)과 도구 결과에도 둔다 — 이 둘은
  도구를 부른 쪽이 누구든 읽는다.
- 남은 것: `web_search`의 `max_results`는 아직 선언하지 않았다(ADR-0010의 나머지).

## 넘으면 안 되는 계약 (읽기만)

- `..config.CLIENT_TOOL_NAME` — 위임 시 클라 tool-executor가 기대하는 도구명 매핑. 불일치 시 도구 실패.
- `..config.DELEGATED_TOOLS` / `DISABLED_BUILTINS` — 도구 집합의 SSOT.
- `rag.search`의 함수명·인자: `search_knowledge(query, top_k, api_key)`
  (knowledge.py가 이 이름으로 호출 — rag 도메인과의 seam).
- `..ws.bridge.AsyncBridge.request` 시그니처 · `..protocol.MessageType`.

## ⚠ 도구 추가/삭제 — `registry.py`가 SSOT, 손으로 맞출 곳은 하나뿐

**`tools/registry.py`의 `DELEGATED`에 항목을 하나 넣으면 나머지는 전부 파생된다** —
`config.DELEGATED_TOOLS`·`DISABLED_BUILTINS`·`CLIENT_TOOL_NAME`·`KNOWLEDGE_TOOL_NAMES`,
`delegated.build_delegated_server`의 `@tool` 정의, `orchestrator._build_options`의
`allowed_tools`까지. 예전에는 이 넷을 손으로 맞췄고 **실제로 드리프트했다**(`config.py`의
"도구 분류" 주석에 경위가 있다) — 그래서 목록을 되살리지 말 것.

**손으로 맞출 곳은 `prompts.py`의 도구 지침 하나다**(모델이 쓰는 법은 파생될 수 없다).
인자를 더하거나 빼면 지침과 `orchestrator._ERROR_HINTS`의 복구 안내도 함께 본다 — 위 "범위 인자".

- ⚠ `CLIENT_TOOL_NAME`은 클라 `tool-executor`가 기대하는 이름과 **정확히** 일치해야 한다 —
  어긋나면 도구 실행이 실패한다(§11 미검증 구간).

## ⚠ 웹 도구(`web_search`·`web_fetch`) — egress는 서버가 아니라 클라에서 난다

`registry.py`에 `shadows_builtin="WebSearch"/"WebFetch"`로 선언하면 내장 웹 도구를 끄고
같은 이름의 위임 도구로 대체한다. **모든 웹 요청은 폐쇄망 서버가 아니라 사용자 PC에서 나간다** —
프록시 처리·인터스티셜 감지·SSRF 거부는 전부 **클라 책임**이다(`tool-executor.ts`의
`case 'WebSearch'/'WebFetch'`, egress 규칙은 `deepassist-vscode/CLAUDE.md`).

- 근거 우선순위(무엇을 먼저 믿을지)는 `prompts.py`가 정한다 — 도구를 늘리면 여기도 함께.
- 클라를 고치므로 **`package.json` version 상향 필수**. 설계: `docs/design/web-search.html`

## 검증

```bash
python -m py_compile deepassist/tools/*.py
```
