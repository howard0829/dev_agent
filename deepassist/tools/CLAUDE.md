# 모듈: tools (`deepassist/tools/`)

> 세션 스코프 컨텍스트. 전체 지도는 [`docs/module-map.md`](../../docs/module-map.md), 파급 규칙은 루트 [`CLAUDE.md`](../../CLAUDE.md) "변경 시 확산" 표.
> 동작 원리는 모듈 머리말·docstring에, 사고 경위는 [`memory/trouble_shootings/tools.md`](../../memory/trouble_shootings/tools.md) · [`rag.md`](../../memory/trouble_shootings/rag.md)에 있다. 여기는 **지켜야 할 규칙**만 적는다.

## 책임

Agent SDK MCP 도구 정의. **두 종류**를 구분한다.

- `delegated.py` — **위임형**. 워크스페이스 도구(bash/read/write/edit/glob/grep)와 웹 도구를 **클라 PC에서** 실행. `_delegate()`가 `bridge.request`로
  위임하고 `tool_result`를 기다린 뒤 부수효과(`modified_files`/`diffs`)를 세션에 반영. `build_delegated_server(session)`이 세션 bridge에 바인딩.
- `knowledge.py` — **서버직접**. 위임하지 않고 서버에서 `rag/`를 직접 호출(문서 RAG). rag 미설치 시 graceful 메시지(지연 import).
  `build_knowledge_server(session)`은 세션을 받되 `provider_config`의 `rag_api_key`·`api_key`만 **호출 시점에** 본다(`_rag_api_key`, 아래). 코드 RAG는 폐기 — 소스는 위임 도구로 본다.

`delegated.py`에서 되돌리면 안 되는 것:

- 경로 인자는 백슬래시→슬래시 정규화(Windows JSON 이스케이프 방어)하고 `glob` **출력**도 같이 정규화한다 — Windows 클라의 결과는 네이티브 구분자로 오고
  모델이 그대로 `read`에 넘기면 손상이 재발한다(순수 경로 목록이라 안전. 다른 도구 출력에는 적용하지 않는다).
- 위임 호출마다 "{tool} 실행" `status_update`를 보내지 않는다 — 확장이 Output 채널과 채팅에 매번 기록해 중복 출력됐다. 기록은 `tool_call_start/update`가 한다.
- 결과 후처리는 아래 불변식을 따른다 — 실패 안내(`_track_missing_path` · `_maybe_bash_hint`) · 범위 인자(`_clamp_range_args` · `_read_continuation_hint`) ·
  내장 인자명(`_fold_builtin_aliases` · `_drop_unknown_args`) · 검색 반복(`_track_search_repeat`).

## ⚠ 불변식: 서버직접 도구는 이벤트 루프를 막지 마라

**단일 이벤트 루프에 다수 클라이언트**가 탄다. 서버직접 도구가 동기 CPU/IO를 루프에서 돌리면 **모든 클라이언트**의 WS 수신·위임 왕복·heartbeat·
**중지 요청**이 함께 멈춘다(실측: 2s rag 검색 = 루프 지연 2.05s → offload 후 63ms). 새 서버직접 도구는 다음을 그대로 따른다:

- 동기 라이브러리 호출과 무거운 지연 import(`from rag import search`)는 **`asyncio.to_thread`로**(`llm/base.py`의 `urllib_fetch`도 같은 패턴).
- 동기화 객체는 **`threading.Lock`**(`asyncio.Semaphore` 아님) — SDK가 MCP handler를 다른 루프·스레드에서 부를 수 있다(`ws/bridge.py`).
- `rag/`의 락 없는 전역 캐시(`rag.search._rag_cache`)는 `knowledge._rag_lock`으로 **호출을 직렬화**한다(재사용 코드라 손대지 않는다).
  ⚠ 락 범위는 **rag 호출 구간만** — 지연 import는 락 **밖**. 캐시에 자격증명은 없다(`rag/CLAUDE.md`).
- **검증은 실측으로** — 루프 블로킹은 단일 클라 테스트를 100% 통과한다. 백그라운드 태스크로 루프 tick 지연을 재며 도구를 돌리고, ⚠ 관측 태스크를
  작업 직후 취소하지 않는다(지연이 기록되기 전에 죽어 가짜 통과가 된다).

**문서 RAG의 키**(`_rag_api_key(session)`, ADR-0016) — 전부 `tests/test_knowledge_api_key.py`가 고정.

- 순서는 **`provider_config.rag_api_key`(클라가 프로바이더와 무관하게 싣는 저장 키) → `api_key`(구버전 클라) → 게이트웨이 키**(`config.LITELLM_PROXY_KEY`).
  `rag_api_key`를 이 함수 밖에서 읽지 않는다.
- 한 단계만 있던 두 시기가 각각 사고를 냈다 — 세션 LLM 키(`llm_registry.resolve()`)만 쓰던 때는 vLLM(`needs_api_key=False`)에 입력란이 없어 검색이
  죽었고(2026-09-16), 게이트웨이 키만 쓰던 때는 실운영 게이트웨이가 공용 키를 거부해(401) 전원이 죽었다(2026-10-23).
  `resolve()`는 쓰지 않는다 — `.env` **벤더 키** 폴백이 게이트웨이로 흘러간다.
- 실패 로그에 `키 출처=client|gateway`를 남긴다(`_call_sync(key_source=)`, rag로는 안 넘김). 로그 문구의 키 원문은 `_scrub`이 지운다.
- ⚠ 실패는 **예외와 문자열 두 경로**로 온다. rag는 401을 `❌ …` 문자열로 돌려주고 사유는 반환값의 `error`(`rag.search.SearchText`)에
  싣는다. 예외만 보던 때는 이 로그가 한 번도 남지 않았다(2026-10-23).

## ⚠ 불변식: 안내는 주입하되 판정은 뒤집지 않는다

시스템 프롬프트는 턴 시작에 한 번, **도구 결과는 실패한 그 순간에** 읽힌다 — 같은 실패가 반복되면 지침을 더 쓸 게 아니라 **위치를 옮긴다.**

- **성공/실패 분류는 클라 tool-executor 책임.** `_maybe_bash_hint`는 `output`만 늘리고 `success`/`is_error`를 건드리지 않는다 — 뒤집으면 은폐다
  (시그널 종료 `code=null`을 success로 정규화하자는 안은 SIGSEGV를 삼키므로 기각).
- ⚠ **턴 단위 계수는 메인과 서브에이전트가 공유한다. handler는 호출자를 모른다**(루트 "멀티 에이전트" 불변식). `turn_failed_paths`·`turn_repeat_calls`·
  `turn_empty_searches` 모두 병렬 서브에이전트의 호출을 서로 반복으로 센다. 새 계수·안내는 ① 문구가 다른 에이전트의 첫 호출에도 거짓이 아닌가
  ② 임계가 교차 호출로 오탐을 내지 않는가를 확인하고 한계를 여기 적는다(`_track_search_repeat` 검증 중 실제로 놓쳤다, 2026-10-05). 그래서 안내는
  "네가 이미 받았다"가 아니라 "지금 받은 이 결과를 쓰라"다. 호출자를 가릴 수단이 생기면(SDK가 tool_use에 agent id를 싣는다면, §11) 그때 나눈다.
- ⚠ **매칭 시그니처는 클라가 실제로 만드는 문구다**(`⚠️ 종료 코드: ${code}` · `❌ 명령 타임아웃 (…초 초과)` · grep/glob 0건 `일치하는 결과가/파일이 없습니다`).
  클라 포맷을 바꾸면 **같은 커밋에서** 여기도 — 어긋나면 안내가 조용히 사라진다.
- **안내는 구체적으로**(`command -v python3`처럼 그 자리에서 실행 가능한 다음 수). **아무 실패에나 붙이지 않는다** — 배경 소음이 되면 필요한 자리에서
  안 읽힌다(`tests/test_bash_hint.py` `TestSilence`).
- **성공한 결과에도 반복은 센다**(`_track_search_repeat`). 같은 인자의 grep/glob은 2회째부터, 결과 없는 검색 연속 3회면 안내. `write`/`edit`/`bash` 뒤에는
  계수를 비운다 — **성공·실패 무관**(exit≠0 bash도 파일을 바꾼 뒤일 수 있고 오탐 쪽이 손해). `read`는 세지 않는다. **턴은 끊지 않는다.**
  오탐 경계: `tests/test_search_repeat_tracking.py`.

## ⚠ 불변식: 모델은 내장 도구의 인자명으로도 부른다 — 접거나, 버리되 알린다

모델은 내장 도구 인자명으로 학습돼 있어 "선언된 이름만 쓰라"는 지침은 지켜지지 않고, **MCP 입력 검증은 `additionalProperties`를 막지 않는다**
(2026-10-05 실측 — 경위는 `delegated.py`의 `_BUILTIN_ARG_ALIASES` 머리 주석).

- ⚠ **스키마엔 없지만 클라가 받는 인자는 버리면 조용한 회귀다** — `_CLIENT_EXTRA_ARGS`(bash `timeout` · edit `replace_all` · web_search `max_results`).
  출처는 `tool-executor.ts`의 handler 시그니처 — 클라에 인자를 추가하면 **같은 커밋에서** 여기도. ⚠ 미확인: 내장 Bash의 `timeout`은 **밀리초**다.
- **뜻이 같은 이름은 정식 이름으로 접는다**(`_BUILTIN_ARG_ALIASES`). read `offset`→`start_line`(1 기준, 0은 처음부터) · `limit`→`max_lines` ·
  grep `glob`→`include` · `head_limit`→`max_matches`. 정식 이름이 함께 오면 그쪽이 이긴다. **뜻이 같을 때만** 등재.
- **접을 곳이 없는 미선언 인자는 버리되 알린다**(`_drop_unknown_args` → `_unknown_args_hint`). 내장 Grep의 `-i`는 특히 — 클라 grep은 대소문자를
  구분하므로 조용히 버리면 모델은 "무시로 검색했는데 없다"고 믿는다. 실행 의미가 없는 것(`description`)만 조용히(`_SILENT_EXTRA_ARGS`).
- 로그는 같은 (도구, 인자)를 **세션당 한 번만 WARNING**(`Session.seen_unknown_args`). 모델에게 가는 안내는 매번.
- ⚠ 별칭을 스키마에 **선언하지는 않는다** — 이름이 하나여야 지침·오류 안내와의 대조(`tests/test_tool_range_args.py`)가 유지된다.
- 위임 로그는 `_LOG_KEYS`(경로 + `pattern`·`include`·`start_line`·`end_line`)를 찍는다.
- 고정: `tests/test_builtin_arg_aliases.py`.

## ⚠ 불변식: 도구 결과의 크기를 관측한다 (돌려주기 직전에)

도구 결과는 CLI stdout 한 프레임으로 돌아오고 상한을 넘으면 턴이 통째로 죽는다 — 원리와 노브는 `deepassist/CLAUDE.md` "SDK stdout 프레임에는 상한이 있다",
예외에 어느 도구였는지 남지 않는다는 사실은 `tools/__init__.py`의 `note_tool_output_size` docstring. 여기서 지킬 것:

- **모든 도구(위임·서버직접)는 결과를 반환하기 직전에 `note_tool_output_size(도구, len(출력), 인자요약)`를 부른다**(`tools/__init__.py`, 임계
  `config.TOOL_OUTPUT_WARN_CHARS` 초과만 WARNING). 새 도구를 추가하면 이 호출도 — 빠지면 그 도구만 사후 추적 불가.
- **관측이지 절단이 아니다.** 자를 거면 **잘렸다는 사실을 결과 본문에 실어야 한다**(`_read_server_spool`의 `_SPOOL_MAX_CHARS` 방식).
- 스풀 경로 판정(`_is_server_spool_path`)은 `<슬러그>/<세션id>/tool-results/` **접두**만 본다 — 하위 디렉토리(`pdf-*` 등, CLI 레이아웃 실측)가 있을 수
  있어 깊이를 고정하면 그 파일이 위임으로 흘러 실패한다.
- **바이트 상한은 전송 보호 하나뿐이다.** 도구의 상한은 전부 줄·건수 기준(`read` 500줄 · `grep` 200~2000매치 · `glob` 최대 50000경로)이라 한 줄이
  몇 MB인 minified·lock 파일에는 무력하다. 그런 결과가 WS 수신 상한(`config.WS_MAX_SIZE`, 16MiB)을 넘으면 uvicorn이 연결을 1009로 닫고 그 턴이
  취소된다 — 사용자에게는 작업 도중 서버가 끊기고 복구가 도는 것으로 보인다(2026-11-17 실서버 재현, `memory/trouble_shootings/ws-transport.md`).
  그래서 확장이 `tool_result`를 보내기 직전에 4MiB에서 자르고 잘렸다는 사실을 본문에 적는다(`src/util/tool-result-cap.ts`, 루트 확산 표 "도구 결과
  크기"). 서버는 이 프레임을 받기 전에 닫히므로 서버 쪽에서 막을 자리가 없다 — 구버전 확장은 여전히 끊긴다.
  모델이 읽는 양의 방벽은 따로다: CLI 환경변수 `MAX_MCP_OUTPUT_TOKENS`(우리는 설정하지 않는다 · 번들 CLI 2.1.310 기본 25,000토큰 · MCP 결과에만).
- 진단: [`docs/observability/sdk-stream-broken.html`](../../docs/observability/sdk-stream-broken.html)

## ⚠ 불변식: 이미지 결과 — 넘길지는 이 턴의 모델로, 서버는 디코드하지 않는다 (`delegated._image_block`)

확장의 `read`는 이미지 파일이면 `tool_result.image`(`media_type` · base64 `data` · `bytes` · `width?` · `height?`)를 더하고 `output`에는 헤더 한 줄만 둔다.
`_delegate`가 그것을 MCP 이미지 블록으로 바꿔 `content`를 [텍스트, 이미지]로 돌려준다. 설계: [`docs/design/image-input.html`](../../docs/design/image-input.html).
- ⚠ **이 턴의 모델이 `config.VISION_MODELS`에 없으면 이미지를 넘기지 않는다**(`Session.turn_model`, `_build_options`가 채운다). 넘기면 업스트림 400이 나고 이미지가 기록에 남아 그 대화의
  이후 턴이 전부 실패한다. 서브에이전트도 같은 모델로 돈다(`CLAUDE_CODE_SUBAGENT_MODEL=inherit`) — 0단계 실측에서 서브의 이미지는 서브 요청에만 갔다.
- ⚠ **서버는 이미지를 디코드하지 않는다.** base64 앞 24자만 풀어 매직 바이트를 본다(공유 이벤트 루프 비용). 선언 형식이 어긋나면 버리지 않고 고친다(CLI도 고친다). 모르는 형식 ·
  깨진 데이터 · 상한 초과는 이미지를 버리고 **이유를 `output`에 덧붙인다** — `success`는 클라 값 그대로다(위 "판정은 뒤집지 않는다").
- ⚠ **서버 스풀의 이미지를 텍스트로 읽지 않는다**(`_spool_image_result`). CLI는 이미지 뒤에 `[Image: source: <서버 tool-results 경로>]`를 붙여 원본을 그 경로에 저장한다. 모델이 그 경로를 다시
  읽으면 종전 텍스트 읽기는 2MB JPEG를 깨진 문자 20만 자로 컨텍스트에 넣었다. 이미지로 돌려주거나(넘길 수 있으면) "이미 받은 이미지다" 안내로 돌려준다.
- 이미지 바이트는 `note_tool_output_size`에 합산하지 않는다(서버 상한으로 이미 묶였다). 턴 요약에 장 수 · 바이트를 남긴다. **로그에 base64를 남기지 않는다.**
- 넘긴 이미지는 턴(`turn_images`)과 **대화**(`conversation_images` — `begin_turn`이 아니라 `reset()`에서 비운다)에 함께 센다. 대화 쪽은 목록 밖 모델로 바꾼 턴의
  거절을 사람 말로 바꾸는 근거다(`orchestrator._image_model_error`). 복원한 대화는 `transcript_restore`가 기록의 이미지 줄을 세어 채운다.
- "이미지로 보인다"는 안내는 이 턴의 모델이 볼 수 있을 때만 싣는다(`prompts.image_guide(model)` · 첨부 절). `read` 도구 설명은 정적이므로 모델과 무관하게 참인 문구다.
- 고정: `tests/test_image_result.py`. 실측: `tools/harness/image_phase0.py`(CLI가 이미지를 다루는 방식) · `tools/harness/image_e2e.py`(실제 서버 + 실제 확장 코드).

## ⚠ 불변식: 범위 인자는 선언 · 상한 · 지침이 한 세트다 (ADR-0010)

모델이 부를 수 있는 것은 **스키마에 선언된 인자뿐** — 클라가 지원해도 `registry.py`에 없으면 모델은 그 존재를 모른다.

| 도구 | 범위 인자 | 생략하면 | 상한(`config`) |
|---|---|---|---|
| `read` | `start_line` · `end_line` · `max_lines` | 1줄부터 `READ_MAX_LINES`줄 | `READ_MAX_LINES`(500) |
| `grep` | `include` · `max_matches` | 모든 파일 · 클라 기본 200건 | `GREP_MAX_MATCHES`(500) |
| `glob` | `limit` | 클라 기본(앞의 100개만 노출) | `GLOB_MAX_LIMIT`(1000) |

상한 기본값은 `config.py`와 `.env.sample`이 같다.

- ⚠ **인자를 열 때는 상한이 함께 간다** — 인자만 열고 상한을 빠뜨린 중간 상태로 커밋하지 말 것(이유는 `delegated._clamp_range_args` docstring).
- ⚠ **상한을 올려 읽는 양을 늘리지 말 것** — 긴 파일은 나눠 읽는다. 상한은 도구 결과 하나의 크기이고 그것이 곧 컨텍스트에 한 번에 들어오는 양이다.
- ⚠ **선택 인자가 있는 도구는 JSON Schema로 쓴다.** 단순 dict는 SDK가 **모든 키를 required로** 펼친다(`tests/test_tool_schema.py`).
- ⚠ **`read`만 `max_lines`를 언제나 실어 보낸다.** `grep`·`glob`은 명시했을 때만 — 생략을 값으로 채우면 `glob`의 동작이 바뀐다.
- `start_line`이 `end_line`보다 크면 **끝을 버리고 시작부터 읽는다**(그대로 보내면 본문 없는 헤더만 온다).
- ⚠ **이어 읽기 안내의 매칭 시그니처는 클라 헤더다** — `📄 <경로> (줄 1-500/3000)`. 클라 포맷을 바꾸면 같은 커밋에서 `_READ_RANGE`도. 다 읽은 파일에는 붙이지 않는다.
  ⚠ 클라는 줄 수를 `split('\n')`으로 세어 개행으로 끝나는 500줄 파일이 `(줄 1-500/501)`로 온다 — 남은 것이 1줄이면 안내는 그 사실을 말한다.
- **지침이 가리키는 인자는 테스트가 스키마와 대조한다**(`tests/test_tool_range_args.py`). `prompts.py`와 `orchestrator._ERROR_HINTS`가 선언 없는 인자를
  가리키면 실패. ⚠ 지침 문구 검사에 `\b`를 쓰지 않는다 — 한글도 `\w`라 "include로"에는 단어 경계가 없다. `(?<![A-Za-z_])…(?![A-Za-z_])` lookaround 유지.
- ⚠ **서브에이전트가 시스템 프롬프트의 도구 지침을 받는지는 확인하지 못했다**(§11 미검증) — 사용법은 도구 설명(`registry.py`)과 도구 결과에도 둔다.
- 남은 것: `web_search`의 `max_results`는 아직 선언하지 않았다(ADR-0010의 나머지).

## 넘으면 안 되는 계약 (읽기만)

- `..config.CLIENT_TOOL_NAME` — 클라 tool-executor가 기대하는 도구명 매핑. 불일치 시 도구 실패.
- `..config.DELEGATED_TOOLS` / `DISABLED_BUILTINS` — 도구 집합(`registry.py`에서 파생).
- `rag.search`의 `search_knowledge(query, top_k, api_key)` — rag 도메인과의 seam.
- `..ws.bridge.AsyncBridge.request` 시그니처 · `..protocol.MessageType`.

## ⚠ 도구 추가/삭제 — `registry.py`가 SSOT, 손으로 맞출 곳은 하나뿐

**`tools/registry.py`의 `DELEGATED`에 항목을 넣으면 나머지는 파생된다.** `config.DELEGATED_TOOLS`·`DISABLED_BUILTINS`·`CLIENT_TOOL_NAME`·`KNOWLEDGE_TOOL_NAMES`,
`delegated.build_delegated_server`의 `@tool` 정의, `orchestrator._build_options`의 `allowed_tools`까지. 예전엔 손으로 맞췄고 실제로 드리프트했다(`config.py`
"도구 분류" 주석) — 목록을 되살리지 말 것.

- **`access`(read · write · exec · web)를 정한다** — 승인 카드가 이 값으로 문구를 고른다(`DELEGATED_ACCESS` → `approval_request_payload`). 기본값 `exec`는 가장 조심스러운 문구가 나오는 쪽이다(`tests/test_approval_gate.py`가 값의 집합을 고정한다).
- **손으로 맞출 곳은 `prompts.py`의 도구 지침 하나.** 인자를 더하거나 빼면 지침과 `orchestrator._ERROR_HINTS`도(위 "범위 인자").
- ⚠ `CLIENT_TOOL_NAME`은 클라 `tool-executor`가 기대하는 이름과 **정확히** 일치해야 한다(§11 미검증 구간).
- **위임 대체물이 없는 서버 쪽 내장 도구는 `SERVER_SIDE_BUILTINS`에 적어 끈다**(`DISABLED_BUILTINS`에 더해진다). SDK 내장 도구는 서버에서 실행되고,
  작업 폴더(`AGENT_CWD`)와 `~/.claude`는 모든 접속이 함께 쓴다. `CronCreate`가 남아 있던 동안에는 한 대화의 모델이 만든 예약이 다른 대화에
  사용자 메시지로 들어갔다(2026-11-15, 트러블슈팅 `tools.md`). CLI가 새 내장 도구를 더하면 그것이 서버의 파일 · 예약 · 작업 폴더에 닿는지 보고
  닿으면 이 목록에 더한다. 쓰는 기능(`Skill` · `Agent` · `Task*` · `SendMessage`)은 넣지 않는다. 고정: `tests/test_server_side_builtins.py` ·
  실측: `tools/harness/server_builtins_probe.py`.

## ⚠ 웹 도구(`web_search`·`web_fetch`) — egress는 서버가 아니라 클라에서 난다

`registry.py`에 `shadows_builtin="WebSearch"/"WebFetch"`로 선언하면 내장 웹 도구를 끄고 같은 이름의 위임 도구로 대체한다.

- **모든 웹 요청은 사용자 PC에서 나간다** — 프록시·인터스티셜 감지·SSRF 거부는 전부 **클라 책임**(`tool-executor.ts`의 `case 'WebSearch'/'WebFetch'`,
  규칙은 `deepassist-vscode/CLAUDE.md`).
- 근거 우선순위는 `prompts.py`가 정한다.
- 클라를 고치므로 **`package.json` version 상향 필수**. 설계: `docs/design/web-search.html`

## 검증

```bash
python -m py_compile deepassist/tools/*.py
```
