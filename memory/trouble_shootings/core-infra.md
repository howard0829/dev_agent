# 트러블슈팅 — core/infra ⚑

> 도메인: `config.py` · `protocol.py` · `llm/` · `main.py` — 설정 SSOT·프로토콜 계약·LLM 연결·앱 진입.
> **공유 계약층**이라 여기 이슈는 대개 여러 도메인에 파급된다 — 루트 [`CLAUDE.md`](../../CLAUDE.md)
> "변경 시 확산" 표와 함께 본다. 작성법·양식은 [README](README.md). 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-11-15 | `llm/env.build_agent_env`가 `CLAUDE_CODE_DISABLE_CRON=1`을 언제나 싣는다 (본문: [tools.md](tools.md#한-대화의-모델이-만든-예약cron이-다른-사용자의-대화에-들어간다--서버에서만-도는-내장-도구가-켜져-있었다)) | 해결 |
| 2026-10-26 | [실행 모델이 비어 `claude-opus-5-5`를 요청 — 스킬 등록 직후라 스킬로 오인](#실행-모델이-비어-claude-opus-5-5를-요청--스킬-등록-직후라-스킬로-오인) | 해결(`.env` 설정 + 기동 경고·오류 안내) |
| 2026-10-26 | `main.lifespan` 기동 준비를 태스크로 분리 · 노브 `DEEPASSIST_INSTANCE_LOCK_WAIT` (본문: [ws-transport.md](ws-transport.md#서버를-재시작하면-서브에이전트가-돌던-대화가-복원되지-않았다--고아-cli의-기록-부활sigkill과-인스턴스-겹침sigterm)) | 해결·`b0a3072` |
| 2026-10-11 | [byok에서 지운 인증 키가 되살아남 — 운영 vLLM은 그 누출로 돌고 있었다](#byok에서-지운-인증-키가-되살아남--운영-vllm은-그-누출로-돌고-있었다) | 해결(키를 명시 + 병합 순서 테스트) |
| 2026-08-30 | [`.env`가 빈 값으로 내보낸 노브가 기본값으로 안 떨어짐 — 자동 업데이트 전체 무동작](#env가-빈-값으로-내보낸-노브가-기본값으로-안-떨어짐--자동-업데이트-전체-무동작) | 해결(`.strip() or` + 검증 테스트) |
| 2026-08-21 | [`.env`의 공백 든 값이 셸에서 잘려 변수가 통째로 빔 — `command not found`](#env의-공백-든-값이-셸에서-잘려-변수가-통째로-빔--command-not-found) | 해결(따옴표 + 검증 테스트) |
| 2026-08-03 | [연결 테스트는 통과하는데 에이전트만 인증 실패 — LiteLLM `config.yaml` BYOK 미설정](#연결-테스트는-통과하는데-에이전트만-인증-실패--litellm-configyaml-byok-미설정) | 해결(리포 밖 설정) |
| 2026-08-01 | [`skills` 옵션 때문에 `~/.claude/settings.json`이 로드돼 LLM 접속이 가로채짐](#skills-옵션-때문에-claudesettingsjson이-로드돼-llm-접속이-가로채짐) | 해결(`setting_sources=[]`) |
| 2026-07-30 | [`CLAUDE_CONFIG_DIR` 틸드가 CLI 서브프로세스로 새어 설정 파일 유실](#claude_config_dir-틸드가-cli-서브프로세스로-새어-설정-파일-유실) | 해결(env 노브 제거) |

## 실행 모델이 비어 `claude-opus-5-5`를 요청 — 스킬 등록 직후라 스킬로 오인
- **날짜** 2026-10-26 · **기준 커밋** `04fdaa3`(기본 스킬 `karpathy-guidelines` 출고) · 실서버 사용자 신고
- 관련: `deepassist/llm/registry.py` `model_fallback_warnings` · `deepassist/main.py` `lifespan` ·
  `deepassist/orchestrator.py` `_ERROR_HINTS`(`llm_model_not_found`)·`_resolve_target` · `.env.sample` `DEEPASSIST_MODEL`

### 증상
기본 스킬을 반영한 직후 실서버 채팅에 `오류 (agent_error) — ResultMessage(subtype=success): There's an issue with the selected
model (claude-opus-5-5). It may not exist or you may not have access to it.`가 떴다. 백엔드는 GLM 계열 오픈웨이트 모델이다.

### 원인
실행 모델 폴백(클라 설정 패널 → 프로바이더 `.env` 목록 → `DEEPASSIST_MODEL`)이 셋 다 비어 `ANTHROPIC_MODEL=""`로 실행됐고,
CLI가 자기 기본 모델명 `claude-opus-5-5`를 LiteLLM에 요청해 404를 받았다. 스킬과는 무관하다 — 서버 `.env`에
`DEEPASSIST_MODEL`을 채우자 해결됐다. 스킬 무관의 근거: 스킬 턴과 일반 턴은 같은 `model`·env로 돌고 차이는 `plugins` 하나이며,
CLI는 SKILL.md에 `model` 키가 있을 때만 모델을 바꾼다. 가짜 LLM 서버로 CLI 2.1.300·2.1.310을 돌려 보니 스킬 턴도 `ANTHROPIC_MODEL`을
그대로 요청했고 스킬 본문도 실렸다.

빈 모델은 실패한 턴 안의 WARNING("실행 모델이 비었다")으로만 드러났고, 채팅의 영어 원문은 `_ERROR_HINTS`에 걸리지 않아 안내가 없었다.
그래서 직전 변경(스킬)이 원인으로 보였다.

### 해결
- 운영: 서버 `.env`에 `DEEPASSIST_MODEL`(LiteLLM `model_name`) 설정. `.env.sample`은 `GLM-5.3`을 적어 출고한다(코드 기본값은 여전히 빈 값).
- 기동 경고: `llm_registry.model_fallback_warnings()` — `DEEPASSIST_MODEL`이 비었고 `.env` 모델이 없는 프로바이더가 있으면,
  또 보조 모델(`SMALL_MODEL`)이 비면 `lifespan`이 WARNING을 남긴다. 값을 채워 넣지는 않는다.
- 오류 안내: `llm_model_not_found`에 `issue with the selected model`을 추가하고, 모델명이 `claude-…`이면 빈 모델이라고 안내한다.
- 고정: `tests/test_llm_registry.py`(`test_model_fallback_*`) · `tests/test_agent_env.py`(`test_classify_agent_error`). 수정 전 코드에서 4건 실패 확인.

### 교훈 (재발 방지)
- 오류 바로 앞의 변경을 원인으로 단정하지 말 것. 모델명이 `claude-…`로 보이면 먼저 실행 모델이 비었는지 본다(`query 시작` INFO의 `model`).
- 기본 스킬 출고 전 점검(`python -m deepassist.skills check`)은 파일 형식만 본다. 실서버 LLM으로 스킬 턴을 한 번 돌려 보는 일은 하지 않았고, 이번 신고가 그 빈틈에서 나왔다.

## byok에서 지운 인증 키가 되살아남 — 운영 vLLM은 그 누출로 돌고 있었다
- **날짜** 2026-10-11 · **기준 커밋** `c93e1ec` · 세션 기록 0~4단계 실서버 회귀 검증 중 발견(사용자 신고 없음)
- 관련: `deepassist/llm/env.py` `build_agent_env` · `deepassist/main.py`(os.environ 안전망) ·
  [`docs/adr/0002-byok-auth-split.html`](../../docs/adr/0002-byok-auth-split.html) 갱신 절 · `tests/test_agent_env.py`

### 증상
실서버 검증에서 byok·vLLM으로 띄운 서버의 CLI가 "Invalid API key"로 실패했다(검증 환경은 LiteLLM 대신
api.anthropic.com을 가리켰다). `build_agent_env`는 `ANTHROPIC_AUTH_TOKEN`·`ANTHROPIC_API_KEY`를 지웠는데 요청에는
게이트웨이 키가 `Authorization`·`x-api-key`로 실려 있었다.

### 원인
SDK(`subprocess_cli`)는 자식 env를 `{**os.environ, **options.env}`로 만든다. `options.env`에서 `pop`한 키는
`main.py`가 `os.environ.setdefault`로 심어 둔 값으로 되살아난다. 테스트는 `options.env`만 보고 "`not in env`"를
단언해 이 병합을 모형화하지 않았다 — 가짜 통과.

### 해결 — 그리고 "의도대로 지우기"를 하지 않은 이유
처음에는 빈 값으로 덮어 설계 의도(ADR-0002: vLLM에 키 없음, Authorization 없음)를 실현했다. 헤더 기록 스텁으로
실측하니 **로그인 없는 계정에서 CLI가 "Not logged in · Please run /login"으로 요청을 거절**했고, 로그인한 개발
PC에서는 그 계정의 OAuth 토큰을 대신 실었다. 운영 vLLM 경로는 누출된 게이트웨이 키 덕분에 돌고 있었던 것이다.
그래서 지우지 않고 **운영에서 실제로 나가던 값을 명시**했다(byok `Authorization` = 게이트웨이 키, vLLM `x-api-key`
= 게이트웨이 키, OpenAI `x-api-key` = 사용자 키). 수정 전후 실측 헤더가 vLLM·OpenAI 모두 같다. legacy의
`ANTHROPIC_CUSTOM_HEADERS`도 `pop` 대신 빈 값.
테스트는 자식 env를 SDK 병합 순서(`child_env`)로 판정하고, 부모 환경이 비어도 자격증명이 있는지 고정한다.
수정 전 코드에서 6건 실패(음성 대조).

### 교훈
- **`options.env`에서 지우기는 지우기가 아니다.** 자식에서 없애려면 값으로 덮어야 한다. 부모 `os.environ`에 무엇을
  심는 코드가 있으면 그 키는 모든 자식에 간다.
- **설계 의도와 실제 동작이 다르면, 의도 쪽으로 "고치기" 전에 지금의 동작이 무엇에 기대고 있는지 실측한다.** 이번엔
  의도대로 고친 판이 운영을 깨뜨렸을 것이다.
- env 조립 테스트는 **자식이 실제로 받는 env**를 판정해야 한다 — 조립 함수의 반환값만 보면 병합 규칙이 빠진다.

## `.env`가 빈 값으로 내보낸 노브가 기본값으로 안 떨어짐 — 자동 업데이트 전체 무동작
- **날짜** 2026-08-30 · **기준 커밋** `3d7265c` · 코드 리뷰에서 발견(사용자 신고 전)
- 관련: [`docs/adr/0008-server-hosted-client-update.html`](../../docs/adr/0008-server-hosted-client-update.html) ·
  `tests/test_config_blank_env.py`

### 증상
`build_client.sh`가 `dist/client/`에 vsix와 `latest.json`을 정상 게시했는데도, 서버는
`session_init.client_update`를 내보내지 않고 `/api/client/latest`는 404를 낸다. 확장은
"업데이트 없음"으로만 보이고, ADR-0008 기능 전체가 **아무 오류 없이** 무동작이다.

### 원인
`config.CLIENT_DIST_DIR`가 `os.getenv("DEEPASSIST_CLIENT_DIST_DIR", <기본값>)` 형태였다.
**`os.getenv`의 default는 변수가 *없을 때만* 쓰인다** — 빈 문자열로 존재하면 그 빈 값이 이긴다.

`.env.sample`은 이 노브를 `DEEPASSIST_CLIENT_DIST_DIR=`(빈 값)으로 내보내면서 주석에
"비워 두면 기본값이 쓰이고"라고 적어 두었고, `start.sh`는 `set -a; source ./.env`로 그것을
**export**한다. 그래서 `.env`를 복사해 `./start.sh`로 띄운 모든 설치본에서 값이 `""`가 되고,
`read_manifest(Path(""))`가 서버 CWD 기준 상대경로 `./latest.json`을 보게 된다.

**기동 방식에 따라 갈린다** — `python -m deepassist.main`으로 직접 띄우면 셸이 export하지
않으므로 변수가 진짜로 없고 기본값이 걸린다. 즉 개발 중에는 정상으로 보인다.

`.env.sample`이 빈 값으로 내보내는 다른 노브 4개(`DEEPASSIST_SMALL_MODEL`·`OPENAI_API_KEY`·
`DEEPASSIST_APPROVAL_TOOLS`·`DEEPASSIST_MCP_SERVERS`)는 모두 이미
`os.getenv(K, "").strip() or <기본값>` 관용구를 쓰고 있었다 — 이 한 곳만 관용구에서 벗어났다.

### 해결
`config.py`의 `CLIENT_DIST_DIR`를 같은 관용구로 맞췄다(빈 값·공백만도 미설정으로 처리).

**검증** — 미설정 / `""` / `"   "` / 명시값 네 경우를 실측: 앞 셋은 리포의 `dist/client`,
마지막은 준 값 그대로. 음성 대조로 수정 전 코드에서 신규 테스트 3건이 실패하는 것을 확인했다
(`tests/test_config_blank_env.py`). ⚠ 실제 게시→알림 왕복은 확장 호스트가 필요해 미확인
(`docs/ops/client-update-test.html` 체크리스트 소관).

### 교훈 (재발 방지)
- **`os.getenv(K, <기본값>)`은 `.env`를 export하는 저장소에서 폴백이 아니다.** "비워 두면
  기본값"이라고 문서에 쓸 생각이면 코드는 반드시 `os.getenv(K, "").strip() or <기본값>`이어야
  한다. 문서의 약속과 코드의 동작이 갈리는 전형적인 지점.
- **관용구에서 벗어난 한 줄을 찾는 테스트를 둔다.** 개별 노브마다 테스트를 쓰는 대신,
  `.env.sample`이 빈 값으로 내보내는 키 전부를 훑어 getenv default 의존을 금지했다 —
  다음에 추가되는 노브도 자동으로 덮인다.
- **증상이 "조용한 무동작"인 기능은 기동 방식을 바꿔 재현해 본다.** 여기서는
  `./start.sh`(셸 export)와 `python -m`(export 없음)이 정반대 결과를 냈다.

## `.env`의 공백 든 값이 셸에서 잘려 변수가 통째로 빔 — `command not found`
- **날짜** 2026-08-21 · **기준 커밋** `490b776`(모델 드롭다운 도입 직후) · 사용자 신고
- 관련: [`docs/adr/0006-env-declared-model-choices.html`](../../docs/adr/0006-env-declared-model-choices.html) ·
  `tests/test_env_sample.py`

### 증상
`.env.sample`대로 모델 목록을 적고 `./start.sh`를 돌리자:

```
./.env: line 81: Kimi-K2.6]: command not found
```

### 원인
**`.env`는 두 경로로 읽히는데 규칙이 다르다.** `start.sh`는 `set -a; source ./.env`로 이 파일을
**셸에 실행**시키고, `config.py`는 `python-dotenv`로 직접 파싱한다(직접 실행 지원).

따옴표 없는 `OPENAI_MODELS=["GLM-5.2", "Kimi-K2.6"]`은 셸에서 공백을 기준으로 갈려
`OPENAI_MODELS=["GLM-5.2",`(앞 명령 한정 할당) + `Kimi-K2.6"]`(실행할 명령)이 된다.
그래서 **명령을 못 찾았다는 오류가 나고 변수는 아예 설정되지 않는다** — 목록이 비면
설정 패널의 모델 칸이 텍스트 입력으로 돌아가므로 **증상은 "드롭다운이 안 뜬다"로 나타난다.**

`.env.sample`을 그 형식으로 쓴 것이 원인이고, 리뷰에서 안 걸린 이유는
**`python -m deepassist.main`으로는 정상 동작**하기 때문이다(dotenv는 줄 전체를 값으로 읽는다).

### 해결
1. `.env.sample`의 두 줄을 **홑따옴표로 감쌌다** — 셸도 dotenv도 바깥 따옴표를 벗겨
   **두 로더가 같은 값**을 읽는다(실측 확인).
2. `config._model_list()`가 **바깥 따옴표 한 겹을 방어적으로 벗긴다.** 벗기지 않는 로더를
   지나오면 첫 항목이 `["GLM-5.2`가 되어 **드롭다운이 있지도 않은 모델을 자신 있게 보여준다.**
3. `tests/test_env_sample.py` 신설 — ① `.env.sample`에 **따옴표 없는 공백 값이 있으면 실패**
   ② 실제로 `bash`로 `source`해 dotenv 결과와 **값이 같은지** 대조. 음성 대조 확인
   (따옴표를 지우면 2건 모두 실패).

### 교훈 (재발 방지)
- **`.env`는 설정 파일이 아니라 셸 스크립트로도 실행된다.** 공백·`#`·따옴표·`$`가 든 값은
  반드시 인용할 것. JSON 풍 값을 넣는 노브를 새로 만들면 이 함정을 그대로 만난다.
- **"내 기동 방식에서 된다"는 검증이 아니다.** 이 저장소에는 기동 경로가 둘(`start.sh` ·
  `python -m deepassist.main`) 있고, **틀린 쪽이 조용히 빈 값을 만든다.** 로더가 둘인 값은
  둘 다 돌려 보고 같은지 확인한다 — 그것을 자동화한 것이 `test_env_sample.py`다.
- 설정이 잘못됐을 때 **증상이 "기능이 사라짐"으로 나타나는 노브**는 파서를 관대하게 만드는
  것만으로 부족하다. 잘못 적을 수 있는 지점(`.env.sample`)을 **테스트로 고정**해야 한다.

## 연결 테스트는 통과하는데 에이전트만 인증 실패 — LiteLLM `config.yaml` BYOK 미설정
- **날짜** 2026-08-03 · **기준 커밋** `643abde`(v0.1.23) · **원인은 리포 밖**(LiteLLM 설정)
- 관련: [`litellm.config.sample.yaml`](../../litellm.config.sample.yaml) ·
  [`docs/adr/0002-byok-auth-split.html`](../../docs/adr/0002-byok-auth-split.html)

### 증상
설정 패널에 API Key를 넣고 **"🔌 연결 테스트"를 누르면 통과**하는데, 실제 에이전트 실행은
인증에 실패한다. "프로바이더 차원을 만든 커밋 직전까지는 동작했다"는 관찰이 함께 있어
**클라이언트 회귀로 의심**됐다.

### 원인
**LiteLLM `config.yaml`에 `litellm_settings.forward_llm_provider_auth_headers: true`가 없었다**
(리포 밖 설정). DeepAssist 코드 문제가 아니었다.

`DEEPASSIST_AUTH_MODE=byok`는 **기본값**이고, `llm/env.py`는 정상적으로 사용자 키를
`ANTHROPIC_API_KEY` → `x-api-key`로 실어 보낸다. 그런데 이 옵션이 없으면 LiteLLM이 그 헤더를
**업스트림으로 전달하지 않고 버린다** → 벤더 인증이 통째로 실패. 즉 키는 끝까지 잘 갔는데
LiteLLM에서 멈춘 것이라, 클라이언트·서버 어느 쪽 로그에도 "키가 없다"는 흔적이 남지 않는다.

**왜 클라이언트를 의심하게 되는가** — 이것이 이 이슈의 진짜 교훈이다.
두 경로가 **겹치지 않는다**:

| | 지나는 곳 |
|---|---|
| 🔌 연결 테스트 | DeepAssist → **프로바이더 엔드포인트 직접**(`{OPENAI_BASE_URL}/models`) |
| 에이전트 실행 | DeepAssist → **LiteLLM**(`{ANTHROPIC_BASE_URL}/v1/messages`) → 업스트림 |

즉 **연결 테스트는 LiteLLM을 지나지 않아 LiteLLM 오설정을 원리적으로 잡을 수 없다.**
통과는 "키와 엔드포인트가 유효하다"까지만 뜻하는데, UI 문구는 그보다 넓게 읽힌다.
게다가 증상 발생 시점이 클라이언트 대개편(v0.1.22)과 겹쳐 상관관계가 인과로 보였다.

### 해결
- LiteLLM `config.yaml`에 `forward_llm_provider_auth_headers: true` 추가(리포 밖).
- 리포에는 **복사해 쓸 수 있는 전체 샘플** `litellm.config.sample.yaml`을 추가하고,
  README·`.env.sample`에서 링크 + **"연결 테스트로는 못 잡는다"를 명시**했다.
- 클라이언트 코드는 **되돌리지 않았다** — 원인이 아니었다.

### 교훈 (재발 방지)
- **"A는 되는데 B는 안 된다"면 A와 B가 같은 경로를 지나는지부터 확인한다.** 여기서는 겹치는
  구간이 거의 없었는데도 "테스트가 통과했으니 설정은 맞다"로 읽어 클라이언트를 뒤졌다.
  검증 수단이 **무엇을 덮지 않는지**를 모르면 그 통과는 오히려 수사를 잘못된 곳으로 보낸다.
- **시점의 우연을 인과로 읽지 말 것.** "직전 커밋까지 동작했다"는 강력해 보이는 단서지만,
  그 사이에 리포 밖 설정이 바뀌었을 수 있다. 경계를 넘는 변경은 git log에 남지 않는다.
- **리포가 기동하지 않는 외부 컴포넌트라도, 이 리포의 기본값이 전제로 삼는 설정은 샘플로
  들고 있어야 한다.** `byok`가 기본값인 이상 LiteLLM 설정은 "남의 일"이 아니다.
- **연결 테스트의 범위를 넓히는 것으로 풀지 않는다**(결정 — 2026-08-03). LiteLLM 쪽 검증은
  `litellm.config.sample.yaml`의 curl 절차로 **분리해서** 한다.

---

## `skills` 옵션 때문에 `~/.claude/settings.json`이 로드돼 LLM 접속이 가로채짐
- **날짜** 2026-08-01 · **기준 커밋** `612b857+`

### 증상
`.env`의 `ANTHROPIC_BASE_URL`(외부 LiteLLM)을 설정했는데 에이전트 실행이 **다른 엔드포인트**로 나간다.
서버 계정으로 대화형 Claude Code도 함께 쓰는 환경에서만 발생.

### 원인
두 단계가 겹쳤다.

1. **SDK(0.1.70+)는 `skills` 옵션을 주면 `setting_sources`를 `["user","project"]`로 자동 설정한다**
   (스킬 탐색용, `subprocess_cli._apply_skills_defaults`). 우리는 `DEEPASSIST_SKILLS=all`이라 항상 걸린다.
2. 그래서 CLI가 `~/.claude/settings.json`을 읽는데, **settings의 `env` 블록은 상속 env(=`options.env`)보다
   뒤에 적용돼 덮어쓴다.** 개인 Claude Code 설정의 `ANTHROPIC_BASE_URL`·`AUTH_TOKEN`이 이긴다.

`options.env`에 넣었으니 적용됐으리라는 전제가 틀렸던 것이다. 모델명만은 `--model`(=`options.model`)이
settings보다 우선해 살아남아, **"우리 모델명으로 남의 엔드포인트를 때리는"** 형태로 증상이 나타났다.

### 해결
- `orchestrator._build_options`에 **`setting_sources=[]`** 명시 — settings 파일을 하나도 로드하지 않는다.
- `requirements.txt` 하한 `>=0.1.60`(`skills` 옵션이 있는 최소 계열). → 2026-10-05에 `>=0.2.160`으로
  상향 — 백그라운드 서브에이전트 완료 알림 경로의 전제(첫 result 뒤 stdin 유지, 0.2.127+). 경위는
  [orchestration.md](orchestration.md#서브에이전트-완료-인식-재검증--sdk-하한이-전제를-보장하지-않았고-ack-판정과-task_updated-처리에-구멍이-있었다).
- 대가: `~/.claude/skills`·프로젝트 스킬은 탐색되지 않는다(내장 스킬만 사용).
  - 후속(2026-10-11): 운영자 기본 스킬은 settings 파일을 읽지 않는 `plugins` 경로로 **스킬을 고른 턴에만** 넘긴다 —
    `setting_sources=[]`는 그대로. 미끼 settings로 누수가 없음을 실측했다(음성 대조 포함). [ADR-0014](../../docs/adr/0014-skills-plugins-per-turn.html) ·
    판별 하네스 `tools/harness/skills_phase0.py`(SDK 상향마다). 같은 실측에서 "내장 스킬만"이 **16개**이고 매 턴 모델에게 보인다는 것도 확인했다.

**검증**(SDK 0.2.128 + 가짜 `HOME`의 settings.json으로 프로브 서버 2대에 실측):
수정 전 → settings가 가리킨 8092로 나감(`FROM_SETTINGS`), 수정 후 → `.env`가 가리킨 8091로 나감(`FROM_ENV`).

### 교훈 (재발 방지)
- **`options.env`에 넣었다고 적용됐다고 믿지 마라.** 자식 프로세스가 자기 설정 파일로 그 위를 덮을 수
  있다. 검증은 옵션 덤프가 아니라 **요청이 실제로 어디로 갔는지**로 한다.
- **편의 기본값을 제공하는 옵션은 다른 옵션을 조용히 켠다.** `skills` 하나가 `setting_sources`를
  바꿔놓았다. SDK 옵션을 추가할 땐 그 옵션이 파생시키는 CLI 인자까지 확인할 것.
- 서버가 **사람이 대화형 도구를 쓰는 계정과 같다면**, 그 도구의 개인 설정이 서버 동작에 새어든다는
  전제로 설계한다.

## `CLAUDE_CONFIG_DIR` 틸드가 CLI 서브프로세스로 새어 설정 파일 유실
- **날짜** 2026-07-30 · **기준 커밋** `06254bb+` · **상세** [`memory/onboarding.html`](../onboarding.html) §9

### 증상
서버에서 동작 수행 시 stderr에 경고:

```
Claude configuration file not found at: /home/<user>/.claude/.claude.json
A backup file exists at: <...>/backups/.claude.json.backup.<ts>
You can manually restore it by running: cp "..." "..."
```

치명적이지 않다 — CLI는 기본 설정으로 계속 기동한다. 다만 그 파일에 있던 온보딩/신뢰 상태,
유저 스코프 MCP 등록, 프로젝트 히스토리가 초기화된다(인증은 별도 `.credentials.json`이라 무관).

### 원인
CLI 바이너리(`2.1.220`)에서 확인한 경로 규칙이 전제와 달랐다 — **디렉토리와 파일이 따로 논다**:

```js
설정 디렉토리 mn() = process.env.CLAUDE_CONFIG_DIR ?? join(homedir(), ".claude")   // 트랜스크립트는 여기 밑
설정 파일     cv() = join(process.env.CLAUDE_CONFIG_DIR || homedir(), ".claude.json")
```

두 가지가 겹쳤다.

1. **변수를 준 것 자체(원인 ①)** — 값을 넘겨도 `projects/` 위치는 어차피 `<home>/.claude` 그대로인데,
   **설정 파일만** 표준 `<home>/.claude.json`에서 `<home>/.claude/.claude.json`으로 옮겨간다.
   기존에 CLI를 쓰던 서버는 그 순간 이전 설정과 단절된다. (이 경고는 **백업이 발견될 때만**
   출력되고, 없으면 조용히 기본값으로 넘어간다.)
2. **틸드 드리프트(원인 ②)** — `.env`에 `CLAUDE_CONFIG_DIR=~/.claude`로 적으면 `config.py`는
   `expanduser`로 펴서 쓰지만 **`os.environ`에는 틸드 원문이 그대로 남는다.** SDK가 spawn하는
   CLI는 그 원문을 상속하므로 리터럴 `~/.claude/.claude.json`(상대경로)을 설정 파일로 삼는다.
   `config.py`만 보고 있으면 절대 눈에 띄지 않는 종류의 불일치다.

`Session.release()`의 회수 범위는 `<CLAUDE_CONFIG_DIR>/projects/*/<세션id>.jsonl|.json`뿐이라
서버 코드가 설정 파일을 지운 것은 아니다(범위 확인).

### 해결
**변수를 주지 않는다** — 넘겨서 얻는 것이 없고(트랜스크립트 위치 불변) 잃는 것만 있으므로.

- `config.py` — `_pin_claude_config_dir()`가 import 시점에 상속된 `CLAUDE_CONFIG_DIR`를
  **`os.environ.pop`으로 제거**한다(값이 달랐으면 WARNING 1줄 — 조용히 무시하지 않는다).
  모든 진입점이 config를 import하므로 정규화 지점은 여기 한 곳이다.
- 회수용 경로만 `CLAUDE_CONFIG_DIR = str(Path.home() / ".claude")`로 계산해 상수화
  (`Path.home()`은 `$HOME`이 없어도 pwd 엔트리로 폴백 → 항상 절대경로).
  ⚠ CLI 기본값 규칙에 의존하므로 **§11 미검증** — 회수 0건이 이어지면 여기부터 의심.
- `main.py`·`orchestrator._build_options()`·`.env.sample` — 주입 제거 + "넣지 말 것" 주석.

**검증** — 오염 상태(`CLAUDE_CONFIG_DIR=~/leaked-tilde`)로 import: 변수 제거·WARNING 1줄,
CLI 설정 파일 `<home>/.claude.json`, 회수 경로 `<home>/.claude`로 일치. 음성 대조로 구코드
로직이 `os.environ`에 틸드를 남기는 것도 재현했다.

### 교훈 (재발 방지)
- **외부 도구의 표준 환경변수를 "그냥 명시적으로 지정"하지 마라 — 기본값과 무엇이 달라지는지
  먼저 확인한다.** 여기서는 디렉토리를 고정하려고 준 변수가 **설정 파일 위치까지** 끌고 갔다.
  얻는 것이 없으면 주지 않는 쪽이 계약이 더 단순하다.
- **`.env` 값을 `expanduser`로 펴서 쓰는 변수가 서브프로세스에도 전달된다면, 편 값을
  `os.environ`에 되쓰거나 env 노브를 없애라.** config 상수만 펴는 것은 절반만 고친 것이다 —
  파이썬 쪽은 정상 동작하고 자식 프로세스에서만 조용히 어긋난다.
- **상속된 환경변수를 무시하기로 했으면 무시했다고 로그로 알린다.** 조용한 pop은 설정한
  사람 입장에서 "먹히지 않는 노브"가 된다.
- 서버 로그의 "…not found…" 부류는 **첫 줄만 보지 말 것** — 이 경고는 뒤 두 줄에 백업 위치와
  복구 `cp` 명령을 함께 준다.
