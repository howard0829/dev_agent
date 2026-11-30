# 모듈: tools (`deepassist/tools/`)

> 규칙만 적는다. 근거는 모듈 머리말·docstring, 사고 경위는 [`memory/trouble_shootings/tools.md`](../../memory/trouble_shootings/tools.md) · [`rag.md`](../../memory/trouble_shootings/rag.md),
> 지도는 [`docs/module-map.md`](../../docs/module-map.md), 파급은 루트 [`CLAUDE.md`](../../CLAUDE.md) 확산 표.

## 책임

Agent SDK MCP 도구 정의. `delegated.py`(**위임형** — 워크스페이스·웹 도구를 클라 PC에서 실행, `_delegate()` → `bridge.request`) ·
`knowledge.py`(**서버직접** — `rag/`를 직접 부르는 문서 RAG, 지연 import) · `registry.py`(도구 목록 SSOT) · `__init__.py`(`note_tool_output_size`).

`delegated.py`에서 되돌리면 안 되는 것:

- 경로 인자는 백슬래시→슬래시로 정규화하고(`_normalize_path_args`) **`glob` 출력도** 정규화한다(Windows 결과를 모델이 그대로 `read`에 넘긴다). 루트 "멀티 OS"의
  유일한 예외다 — 구분자만 통일하고 경로를 해석하지는 않는다. 다른 도구 출력에는 적용하지 않는다.
- 위임 호출마다 "{tool} 실행" `status_update`를 보내지 않는다(확장이 중복 기록한다 — 기록은 `tool_call_start/update`).

## ⚠ 불변식: 서버직접 도구는 이벤트 루프를 막지 마라

동기 호출 하나가 모든 사용자의 수신·heartbeat·**중지 요청**을 멈춘다.

- 동기 라이브러리 호출과 무거운 지연 import(`from rag import search`)는 **`asyncio.to_thread`로**.
- 동기화 객체는 **`threading.Lock`**(SDK가 MCP handler를 다른 루프·스레드에서 부를 수 있다).
- `rag/`의 락 없는 전역 캐시는 `knowledge._rag_lock`으로 **호출을 직렬화**한다. ⚠ 락 범위는 rag 호출 구간만 — 지연 import는 락 밖.
- **검증은 실측으로**: 루프 tick 지연을 재며 도구를 돌린다. ⚠ 관측 태스크를 작업 직후 취소하지 않는다(가짜 통과).

**문서 RAG의 키**(`_rag_api_key(session)`, ADR-0016) — 고정 `tests/test_knowledge_api_key.py` ↔ 클라 `test/ws-rag-api-key.test.js`.

- 순서: **`provider_config.rag_api_key`**(클라 `ragApiKey` — 프로바이더와 무관한 저장 키) **→ `api_key`**(구버전 클라) **→ 게이트웨이 키**
  (`config.LITELLM_PROXY_KEY`), 호출 시점에. `rag_api_key`를 이 함수 밖에서 읽지 않고 `api_key`에 섞지 않는다(vLLM 누출).
- `llm_registry.resolve()`를 쓰지 않는다(`.env` 벤더 키가 게이트웨이로 흘러간다). 단계를 하나로 줄이지 않는다(트러블슈팅 `rag.md`).
- 실패 로그에 `키 출처=client|gateway`, 키 원문은 `_scrub`. ⚠ 실패는 **예외와 문자열(`❌ …` + 반환값 `error`) 두 경로**로 온다 — 둘 다 로그한다.

## ⚠ 불변식: 안내는 주입하되 판정은 뒤집지 않는다

도구 결과는 실패한 그 순간에 읽힌다 — 같은 실패가 반복되면 지침을 더 쓰지 말고 **결과에 안내를 싣는다**(`_track_missing_path` · `_maybe_bash_hint` ·
`_read_continuation_hint` · `_track_search_repeat`).

- **성공/실패 분류는 클라 tool-executor 책임.** 안내는 `output`만 늘리고 `success`/`is_error`를 건드리지 않는다(뒤집으면 은폐다).
- ⚠ **턴 단위 계수는 메인과 서브에이전트가 공유한다. handler는 호출자를 모른다**(루트 "멀티 에이전트"). `turn_failed_paths` · `turn_repeat_calls` ·
  `turn_empty_searches`는 병렬 서브에이전트의 호출을 서로 반복으로 센다 — **알려진 한계**다. 새 계수·안내는 ① 문구가 다른 에이전트의 첫 호출에도
  참인가 ② 임계가 교차 호출로 오탐을 내지 않는가를 확인하고 한계를 여기 적는다. 안내는 "네가 이미 받았다"가 아니라 "지금 받은 이 결과를 쓰라"다.
  SDK가 tool_use에 agent id를 싣게 되면(§11) 그때 나눈다.
- ⚠ **서브에이전트가 시스템 프롬프트의 도구 지침을 받는지는 미확인**(§11) — 사용법은 도구 설명(`registry.py`)과 도구 결과에도 둔다.
- ⚠ **매칭 시그니처는 클라가 실제로 만드는 문구다**(`⚠️ 종료 코드: ${code}` · `❌ 명령 타임아웃 (…초 초과)` · grep/glob 0건 `일치하는 결과가/파일이 없습니다`(`_EMPTY_SEARCH_HINTS`) ·
  `파일을 찾을 수 없습니다` 류(`_MISSING_HINTS`) · `read` 헤더 `📄 <경로> (줄 1-500/3000)` · `(줄 1-500, 대용량 …` ↔ `_READ_RANGE` · `_READ_RANGE_LARGE`). 0건 · 없는 경로 문구는
  클라 소스와 대조하는 테스트가 없다. 클라 포맷을 바꾸면 **같은 커밋에서** 여기도 — 어긋나면 안내가 조용히 사라진다.
- 안내는 그 자리에서 실행 가능한 다음 수로 쓰고 **아무 실패에나 붙이지 않는다**(`tests/test_bash_hint.py` `TestSilence`). 다 읽은 파일에는 이어 읽기 안내를 붙이지 않는다.
- 검색 반복(`_track_search_repeat`): 성공한 결과에도 센다. `write`/`edit`/`bash`가 **결과를 돌려주면 성공·실패 무관**하게 계수를 비운다(위임 타임아웃·연결 오류로 끝난 호출은 비우지 않는다 — 미확인 한계). `read`는 세지 않는다.
  **턴은 끊지 않는다.** 경계 고정 `tests/test_search_repeat_tracking.py` · `test_missing_path_tracking.py`.

## ⚠ 불변식: 모델은 내장 도구의 인자명으로도 부른다 — 접거나, 버리되 알린다

"선언된 이름만 쓰라"는 지침은 지켜지지 않고 MCP 입력 검증은 미선언 인자를 막지 않는다(경위 `_BUILTIN_ARG_ALIASES` 머리 주석). 고정 `tests/test_builtin_arg_aliases.py`.

- ⚠ **스키마엔 없지만 클라가 받는 인자는 버리지 않는다** — `_CLIENT_EXTRA_ARGS`(bash `timeout` · edit `replace_all` · web_search `max_results`). 출처는
  `tool-executor.ts`의 handler 시그니처 — 클라에 인자를 더하면 **같은 커밋에서** 여기도.
- **뜻이 같은 이름만 정식 이름으로 접는다**(`_BUILTIN_ARG_ALIASES`: read `offset`→`start_line` · `limit`→`max_lines` · grep `glob`→`include` ·
  `head_limit`→`max_matches`). 정식 이름이 함께 오면 그쪽이 이긴다. ⚠ 별칭을 스키마에 **선언하지 않는다**(이름이 하나여야 지침 대조가 유지된다).
- **접을 곳 없는 미선언 인자는 버리되 알린다**(`_drop_unknown_args` → `_unknown_args_hint` — 예: 내장 Grep `-i`). 조용히 버리는 것은 실행 의미가 없는
  `_SILENT_EXTRA_ARGS`뿐. 로그는 (도구, 인자)당 세션에 한 번 WARNING(`Session.seen_unknown_args`), 모델 안내는 매번.

## ⚠ 불변식: 도구 결과의 크기를 관측한다 (돌려주기 직전에)

도구 결과는 CLI stdout 한 프레임으로 돌아오고 상한을 넘으면 턴이 죽는다(`deepassist/CLAUDE.md` "SDK stdout 프레임에는 상한이 있다").

- **모든 도구(위임·서버직접)는 결과 본문을 반환하기 직전에 `note_tool_output_size(도구, len(출력), 인자요약)`를 부른다**(임계 `config.TOOL_OUTPUT_WARN_CHARS`,
  서버가 만든 짧은 오류 문구의 조기 반환은 제외). 새 도구에서 빠지면 그 도구만 사후 추적이 안 된다. 고정 `tests/test_stream_broken.py`(함수의 임계와
  rag 경로까지 — 위임 경로의 호출은 테스트가 없다).
- **관측이지 절단이 아니다.** 자를 거면 **잘렸다는 사실을 결과 본문에 싣는다**(`_read_server_spool`의 `_SPOOL_MAX_CHARS`).
- 스풀 경로 판정(`_is_server_spool_path`)은 `<슬러그>/<세션id>/tool-results/` **접두**만 본다(하위 디렉토리가 있다 — 깊이를 고정하지 않는다). 고정 `tests/test_spool_read.py`.
- ⚠ **바이트 상한은 전송 보호 하나뿐이고 한 세트다**: 서버 `config.WS_MAX_SIZE`(16MiB — 넘으면 uvicorn이 1009로 닫고 그 턴이 취소된다) ↔ 클라
  `src/util/tool-result-cap.ts` `TOOL_RESULT_MAX_BYTES`(4MiB — 보내기 직전에 자르고 본문에 적는다). 도구의 상한은 줄·건수 기준이라 긴 한 줄에는 무력하고,
  서버에는 막을 자리가 없다. 서버 상한을 8MiB 아래로 내리면 클라 값도(version 상향). 고정 클라 `test/tool-result-cap.test.js` · 실측
  `tools/harness/server_stability.py`(`overflow`). 모델이 읽는 양의 방벽은 별개다(CLI `MAX_MCP_OUTPUT_TOKENS` — 우리는 설정하지 않는다).
- 진단 [`docs/observability/sdk-stream-broken.html`](../../docs/observability/sdk-stream-broken.html).

## ⚠ 불변식: 이미지 결과 — 넘길지는 이 턴의 모델로, 서버는 디코드하지 않는다 (`delegated._image_block`)

확장 `read`가 `tool_result.image`를 더하면 `_delegate`가 MCP 이미지 블록으로 바꾼다. 설계 [`docs/design/image-input.html`](../../docs/design/image-input.html), 클라 짝
`deepassist-vscode/CLAUDE.md` "이미지 첨부", 노브 체인은 루트 확산 표 "이미지 입력".

- **한 세트**: 매직 바이트 판별(`_sniff_image` — `_IMAGE_MAGIC` + WebP ↔ 클라 `sniffImage`) · 모델 판정(`config.vision_allowed` ↔ 클라 `visionAllowed`, `*` = 전체) · 원본 상한
  (`config._fit_image_bytes` — WS 16MiB − 클라 output 4MiB − 여유, `image_limits` 광고).
- ⚠ **이 턴의 모델(`Session.turn_model`)이 `config.VISION_MODELS`에 없으면 넘기지 않는다** — 400이 기록에 남아 그 대화의 이후 턴이 전부 실패한다.
  서브에이전트도 같은 모델이다(`CLAUDE_CODE_SUBAGENT_MODEL=inherit`). 안내(`prompts.image_guide(model)` · 첨부 절)도 이 턴의 모델로 판정하고, 정적인 `read`
  도구 설명은 모델과 무관하게 참인 문구로 둔다.
- ⚠ **서버는 이미지를 디코드하지 않는다**(매직 바이트만). 선언 형식이 어긋나면 고치고, 모르는 형식 · 깨진 데이터 · 상한 초과는 버리되 **이유를 `output`에
  덧붙인다** — `success`는 클라 값 그대로.
- ⚠ **서버 스풀의 이미지를 텍스트로 읽지 않는다**(`_spool_image_result` — CLI가 붙이는 `[Image: source: …]` 경로). 이미지로 또는 "이미 받은 이미지다" 안내로 돌려준다.
- 이미지 바이트는 `note_tool_output_size`에 합산하지 않는다. **로그에 base64를 남기지 않는다.**
- 넘긴 이미지는 턴(`turn_images`)과 **대화**(`conversation_images` — `begin_turn`이 아니라 `reset()`과 `orchestrator.run()`의 `resume_not_found` 처리에서 비운다)에 함께 센다. 대화 쪽이
  `orchestrator._image_model_error`(`llm_image_unsupported`)의 근거다(복원한 대화는 `transcript_restore`가 채운다).
- 고정 `tests/test_image_result.py` · 실측 `tools/harness/image_phase0.py`(SDK·CLI) · `image_e2e.py`(실제 서버 + 실제 확장 코드).

## ⚠ 불변식: 범위 인자는 선언 · 상한 · 지침이 한 세트다 (ADR-0010)

체인: `registry.py`(선언) → `delegated._clamp_range_args`(상한, 값은 `config.py`) → `prompts.py` + `orchestrator._ERROR_HINTS`(지침) + 별칭 표
`_BUILTIN_ARG_ALIASES`. 모델이 부를 수 있는 것은 **스키마에 선언된 인자뿐**이다. 고정 `tests/test_tool_range_args.py`(지침이 가리키는 인자 ↔ 스키마) · `test_tool_schema.py`.

| 도구 | 범위 인자 | 생략하면 | 상한(`config` · `.env.sample` 같은 값) |
|---|---|---|---|
| `read` | `start_line` · `end_line` · `max_lines` | 1줄부터 `READ_MAX_LINES`줄 | `READ_MAX_LINES`(500) |
| `grep` | `include` · `max_matches` | 모든 파일 · 클라 기본 200건 | `GREP_MAX_MATCHES`(500) |
| `glob` | `limit` | 클라 기본(앞의 100개만 노출) | `GLOB_MAX_LIMIT`(1000) |

- ⚠ **인자를 열 때는 상한이 함께 간다**(`_clamp_range_args` docstring). **상한을 올려 읽는 양을 늘리지 않는다** — 긴 파일은 나눠 읽는다.
- ⚠ **선택 인자가 있는 도구는 JSON Schema로 쓴다**(단순 dict는 SDK가 모든 키를 required로 펼친다).
- ⚠ **`read`만 `max_lines`를 언제나 실어 보낸다.** `grep`·`glob`은 명시했을 때만(생략을 채우면 `glob` 동작이 바뀐다). `start_line` > `end_line`이면 끝을 버린다.
- ⚠ **`read` 결과 헤더는 클라 문구이자 서버 계약이다**(`_read_continuation_hint` ↔ `_READ_RANGE`). 클라는 줄 수를 `split('\n')`으로 세어 개행으로 끝나는
  500줄 파일이 `(줄 1-500/501)`로 온다.
- ⚠ 지침 문구 검사의 인자 이름 경계에 `\b`를 쓰지 않는다(한글도 `\w`) — `(?<![A-Za-z_])…(?![A-Za-z_])` 유지(`_guide_pointers`). 오류 안내 검사 `_POINTER`의
  도구명 앞에는 `\b`가 남아 있다 — `_ERROR_HINTS`에서 도구명을 한글에 붙여 쓰면 검사가 놓친다.
- 남은 것: `web_search`의 `max_results`는 아직 선언하지 않았다. 내장 Bash의 `timeout`은 밀리초라는 단위 차이도 미확인이다.

## 넘으면 안 되는 계약 (읽기만)

- `..config.CLIENT_TOOL_NAME` · `DELEGATED_TOOLS` · `DISABLED_BUILTINS` — `registry.py`에서 파생. 도구명은 클라 tool-executor와 **정확히** 일치(§11 미검증 구간).
- `rag.search`의 `search_knowledge(query, top_k, api_key)` — rag와의 seam. `rag_search`의 `top_k` 기본값은 `rag/config.py`의 복제다(`rag/CLAUDE.md`).
- `..ws.bridge.AsyncBridge.request` 시그니처 · `..protocol.MessageType`.

## ⚠ 도구 추가/삭제 — `registry.py`가 SSOT, 손으로 맞출 곳은 지침 · 클라 실행기 · 도구별 표

**`registry.py`의 `DELEGATED`에 항목을 넣으면 나머지는 파생된다**(`config.DELEGATED_TOOLS` · `DISABLED_BUILTINS` · `CLIENT_TOOL_NAME` ·
`build_delegated_server`의 `@tool` · `_build_options`의 `allowed_tools`). 손으로 맞추던 목록을 되살리지 않는다.

- **손으로 맞출 곳은 셋이다**: `prompts.py`의 도구 지침, 클라 `tool-executor.ts`의 도구별 `case`, 그리고 `delegated.py`의 도구별 표 중 해당하는 것(`_MUTATING_TOOLS` · `_SEARCH_TOOLS` ·
  `_RANGE_INT_ARGS` · `_CLIENT_EXTRA_ARGS` · `_BUILTIN_ARG_ALIASES`) — 쓰기 성격의 도구가 `_MUTATING_TOOLS`에서 빠지면 검색 반복 안내가 오탐한다.
  인자를 더하거나 빼면 지침과 `orchestrator._ERROR_HINTS`도(위 "범위 인자"). `KNOWLEDGE_TOOL_NAMES`는 `registry.KNOWLEDGE`에서 파생된다.
- **`access`(read · write · exec · web)를 정한다** — 승인 카드 문구의 근거(`DELEGATED_ACCESS` → `approval_request_payload`, `tests/test_approval_gate.py`).
- 새 도구는 반환 직전에 `note_tool_output_size`를 부른다(위 "관측").
- ⚠ **위임 대체물이 없는 서버 쪽 내장 도구는 `SERVER_SIDE_BUILTINS`로 끈다**(서버에서 실행되고 `AGENT_CWD` · `~/.claude`는 모든 접속이 함께 쓴다 — 한 대화의
  예약이 다른 사용자의 대화로 들어간다). 예약은 `llm/env.py`의 `CLAUDE_CODE_DISABLE_CRON`과 **한 쌍**. CLI가 새 내장 도구를 더하면 서버의 파일 · 예약 ·
  작업 폴더에 닿는지 보고 더한다. 쓰는 기능(`Skill` · `Agent` · `Task*` · `SendMessage`)은 넣지 않는다.
  고정 `tests/test_server_side_builtins.py` · 실측 `tools/harness/server_builtins_probe.py`.

## ⚠ 웹 도구(`web_search`·`web_fetch`) — egress는 서버가 아니라 클라에서 난다

- `registry.py`의 `shadows_builtin="WebSearch"/"WebFetch"`가 내장 웹 도구를 끄고 같은 이름의 위임 도구로 대체한다.
- **모든 웹 요청은 사용자 PC에서 나간다** — 프록시 · 인터스티셜 감지 · SSRF 거부는 전부 클라 책임(`tool-executor.ts`, 규칙은 `deepassist-vscode/src/executor/CLAUDE.md` "웹 도구").
- 근거 우선순위는 `prompts.py`가 정한다. 클라를 고치면 `package.json` version 상향. 설계 `docs/design/web-search.html`.

## 검증

```bash
python -m py_compile deepassist/tools/*.py
python -m pytest tests/test_tool_range_args.py tests/test_builtin_arg_aliases.py tests/test_image_result.py tests/test_knowledge_api_key.py -q
```
