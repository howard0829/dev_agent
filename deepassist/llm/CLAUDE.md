# 모듈: core/infra — LLM 연결 (`deepassist/llm/`)

> 계약층 ⚑이다. 바꾸면 전 도메인에 파급되므로 루트 [`CLAUDE.md`](../../CLAUDE.md) 확산 표의 llm 행을 전개한다. 상위 규칙은
> [`deepassist/CLAUDE.md`](../CLAUDE.md) "모델·엔드포인트·키가 정해지는 경로"(번호 ①~⑤가 같다). 근거는 각 모듈 머리말과 ADR-0002~0006 · 0009,
> 경위는 [`memory/trouble_shootings/core-infra.md`](../../memory/trouble_shootings/core-infra.md) · `orchestration.md`에 있다.

**모델과 키는 클라 입력이 `.env`보다 우선하고, 엔드포인트는 언제나 `.env`를 따른다**(ADR-0005).

## ① 프로바이더 목록 (`DEEPASSIST_DEFAULT_PROVIDER` · `OPENAI_*` · `VLLM_BASE_URL`)

`.env` → `config.py` → **`registry.py`(SSOT)** → `config.llm_providers()` → `ws/handler.py`(session_init `providers`) → 클라 설정 패널.

- 프로바이더 추가는 클래스 1개 + registry 1줄이다. UI는 `capabilities`로 그려져 vsix 재배포가 필요 없다(ADR-0003). HTTP는 `Fetcher` 주입 seam을
  쓴다(`tests/test_llm_registry.py`).
- ⚠ **`OPENAI_API_KEY`는 설정 패널 초기값으로 webview에 내려간다.** 다중 사용자 서버에서는 `.env`를 비운다.

## ② 값 해석

**`base.py`의 `resolve()` 한 곳** — 연결 테스트와 실행이 공유한다. 클라가 보낸 `base_url` · `vllm_url` · `openai_base_url`은 **무시하는 것이
의도다**(구버전 vsix가 아직 보내고, stale 주소가 `.env`를 이기지 못하게).

## ③ 모델 선택지 목록 (`OPENAI_MODELS` · `VLLM_MODELS`)

`.env` → `config.py` → **`providers.py`의 `env_models()`(SSOT)** → `ui_meta()`의 `models` · `default_model` → session_init → 클라.

- **목록이 비었는가 하나로 드롭다운과 텍스트 입력이 갈린다.** capability 플래그를 새로 만들지 않는다(ADR-0006).
- `default_model`은 **언제나 목록 안**에 있어야 한다.
- `.env` 값은 전체를 홑따옴표로 감싼다(`start.sh`가 `source`하므로 따옴표 없는 공백은 변수를 비운다).
- 테스트는 목록 변수를 비우고 돈다(`.env`를 source한 셸에서는 폴백 경로를 타지 않는다 — `tests/test_llm_registry.py`는 둘 다, `test_agent_env.py`는 OpenAI 쪽만).
- 구 메시지 `fetch_vllm_models`는 `fetch_models`와 같은 분기다(`ws/handler.py`). 구버전 vsix 호환이므로 상수와 분기를 지우지 않는다.

## ④ 이름 네임스페이스

**LiteLLM `model_name` 하나**다(ADR-0004). 설정 패널 목록(`.env`의 `*_MODELS` — 운영자가 이 이름으로 적는다)도 실행 모델(`ANTHROPIC_MODEL`)도 이 이름이다.
`litellm_gateway.py`의 `/v1/models` 조회는 구버전 vsix의 `fetch_models` 분기에만 남아 있다(현행 클라는 조회하지 않는다). `litellm_params.model` == vLLM `--served-model-name` 일치는 **리포 밖 `config.yaml` 소관**이다. `.env`의 `DEEPASSIST_MODEL`은 최종 폴백,
실행 모델 폴백은 `orchestrator._resolve_target`. CLI가 고르는 별칭도 이 이름으로 묶는다(⑤ `MODEL_ALIAS_ENV`).

## ⑤ 자격증명 · CLI env 조립 (`ANTHROPIC_BASE_URL` · `DEEPASSIST_LITELLM_KEY` · `DEEPASSIST_AUTH_MODE`)

**`env.py`의 `build_agent_env()`가 SDK 서브프로세스 env 조립의 유일한 출처다**(SDK 비의존 순수 함수 — "어떤 자격증명이 어느 백엔드로 나가는가"를
테스트한다). `main.py`의 `os.environ.setdefault`는 안전망일 뿐이다. env마다의 근거는 **`env.py` 머리말**에 있다.

- 인증 모드(`legacy`/`byok`)와 **vLLM에 사용자 벤더 키를 싣지 않는 누출 방지**가 여기 있다. 그 자리에는 게이트웨이 키를 넣는다(비우면 CLI가
  "Not logged in" — `pop`한 키는 부모 `os.environ`으로 되살아난다). `tests/test_agent_env.py`를 약화시키지 않는다.
- `byok`(기본)는 **리포 밖 LiteLLM `config.yaml`을 전제한다**(샘플 `litellm.config.sample.yaml`). 깨지면 "연결 테스트는 통과하는데 에이전트만 인증
  실패"가 된다 — 테스트는 프로바이더를 직접 부르고 실행만 LiteLLM을 지나 두 경로가 겹치지 않는다([`docs/concepts/byok-auth-flow.html`](../../docs/concepts/byok-auth-flow.html)).
- `DEEPASSIST_LITELLM_KEY`는 **문서 RAG의 임베딩·리랭커 폴백 키**이기도 하다(`tools/knowledge.py` `_rag_api_key`, ADR-0016). 비면 구 이름
  `ANTHROPIC_AUTH_TOKEN`, 그것도 비면 `dummy`가 나가 임베딩 401로 보인다.
- 에이전트가 실제로 어디로 나갔는가는 `orchestrator.run()`의 "query 시작" INFO(`redact_env`)로만 보인다. 자격증명 원문을 로깅하지 않는다.

**언제나 싣는 env — 빼지 않는다**(부모 환경 값도 덮는다. SDK가 `{**os.environ, **env}`로 합치므로 `pop`은 무력하다).

| env | 빼면 | 고정 · CLI를 올리면 돌릴 것 |
|---|---|---|
| `CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS=1` | 종료 게이트(`orchestrator._end_gate`)가 CLI 상태 신호를 못 받아 후속 답변 도중에 입력을 닫는다 | `tests/test_cli_session_state.py` · `tools/harness/subagent_parallel.py` |
| 모델 별칭 4개(`MODEL_ALIAS_ENV`) = 이 턴의 모델 · `CLAUDE_CODE_SUBAGENT_MODEL=inherit` | `Agent(model="haiku")` 같은 별칭이 내장 id로 풀려 게이트웨이 400 — 서브에이전트가 전부 즉시 실패한다 | `tests/test_agent_env.py` · `subagent_parallel.py`(`strict=1`) |
| `CLAUDE_CODE_MODEL_CAPABILITIES=-mid_conv_system`(`MODEL_CAPABILITIES`) | 완료 알림과 환경 안내가 대화 중간 `role: system`으로 가 모델이 못 보고, 턴이 "기다리는 중" 예고문으로 끝난다 | `tests/test_agent_env.py` · `subagent_parallel.py --only custom --spec "[[MAIN waves=1,4,7,8 sleep=0.5 mhold=3 hold=1 extra=1 sysblind=1]]"` |
| `ENABLE_TOOL_SEARCH=false` | CLI가 MCP 도구(워크스페이스 도구 전부)를 지연 로딩해 대화 첫 턴이 도구 0으로 끝난다 | `tests/test_tool_search_off.py` · `tools/harness/tool_search_probe.py` |
| `CLAUDE_CODE_DISABLE_CRON=1` | 공유 `AGENT_CWD`의 예약 파일이 다른 사용자의 대화에 사용자 메시지로 들어간다. 예약 도구 금지(`tools/registry.SERVER_SIDE_BUILTINS`)와 한 쌍 — 도구만 빼서는 남은 예약 파일이 터진다 | `tests/test_server_side_builtins.py` · `tools/harness/server_builtins_probe.py` |

**조건부로 싣는 env — 컨텍스트 창**(`CLAUDE_CODE_MAX_CONTEXT_TOKENS`, ADR-0009 · `docs/design/context-window.html`)

노브는 `VLLM_MAX_CONTEXT_TOKENS` · `OPENAI_MAX_CONTEXT_TOKENS`(프로바이더별)다. 전체 경로는 루트 확산 표 "컨텍스트 창" 행, 알림 쪽 규칙은
`deepassist/CLAUDE.md` "오류는 사용자에게 도달해야 한다"에 있다. 클라 변경은 없다(`status_update`).

- 이 턴의 프로바이더에 창 노브가 있을 때만 그 값으로 싣는다. **값은 모델 최대치가 아니라 실제 서빙 길이다** — 크게 적으면 압축 전에 400이 나고
  그 대화는 이후 매 턴 실패한다.
- 값을 다른 프로바이더의 턴에 싣지 않는다(CLI env는 그 프로세스의 모든 요청에 걸린다). 프로세스 환경의 같은 이름은
  `config._drop_inherited_context_window`가 import 시점에 지운다.
- `CLAUDE_CODE_AUTO_COMPACT_WINDOW`로 바꾸지 않는다(창을 내리기만 한다). 형식이 틀린 노브를 보정하지 않는다(ERROR + 주입 안 함).
- `providers.py`는 모델 조회 때 `/v1/models`의 `max_model_len`과 노브(`env_max_context_tokens`)를 대조해 노브가 더 크면 WARNING을 낸다.
- 초과 문구 변환은 리포 밖 LiteLLM 콜백이다(`tools/litellm/ptl_hook.py` ↔ `litellm.config.sample.yaml`).
- 고정: `tests/test_context_window.py` · `test_ptl_hook.py` · `test_context_overflow.py`. CLI를 올리면
  `tools/harness/context_overflow.py`(env 이름 · 압축 임계 · 초과 판정 문구 · `compact_boundary` 형태는 CLI 내부 계약), LiteLLM을 올리거나 모델
  접두사를 바꾸면 `tools/harness/context_gateway.py --litellm <실행 파일>`.

## 검증

```bash
python -m py_compile deepassist/llm/*.py
python -m pytest tests/test_agent_env.py tests/test_llm_registry.py tests/test_model_listing.py tests/test_context_window.py -q
```
