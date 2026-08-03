# DeepAssist

VSCode UI 기반 AI 코딩 에이전트/오케스트레이터. 자체 에이전트 루프를 구현하지 않고
**Claude Agent SDK를 core agent로 감싸며**, 서버는 `query()` 옵션 조립과 클라이언트 흐름 제어만 담당한다.
파일·셸·웹 도구는 서버가 아니라 **사용자 PC의 VSCode 확장이 native 실행**한다(위임).

- 설계 상세: [`docs/design/architecture.md`](docs/design/architecture.md)
- 기여 규칙·도메인 경계: [`CLAUDE.md`](CLAUDE.md) · [`docs/module-map.md`](docs/module-map.md)
- 구조 온보딩: [`memory/onboarding.html`](memory/onboarding.html)

---

## 배포 토폴로지

**서버와 클라이언트는 서로 다른 머신이다. 로컬 단일 머신 구성이 아니다.**

```
┌─ 클라이언트 PC (Windows | Linux) ────────┐         ┌─ 서버 (Ubuntu 22.04) ─────────────────┐
│  VSCode + DeepAssist 확장               │   WS    │  DeepAssist  :8000   ← 이 리포가 기동  │
│   · 파일/셸/웹 도구를 자기 OS에서 실행   │◄───────►│      │                                 │
│   · 워크스페이스·첨부파일 소유           │  :8000  │      │ Anthropic /v1/messages          │
└─────────────────────────────────────────┘         │      ▼                                 │
                                                    │  LiteLLM     :4000   ← 리포 밖에서 실행│
                                                    │      │ OpenAI 포맷                     │
                                                    │      ▼                                 │
                                                    │  vLLM :8080 또는 OpenAI  ← 리포 밖     │
                                                    └────────────────────────────────────────┘
```

- **이 리포가 기동하는 것은 DeepAssist(8000) 하나뿐**이다. vLLM·LiteLLM은 별도로 실행한다.
- Agent SDK는 Anthropic `/v1/messages` 포맷만 말한다. vLLM/OpenAI는 OpenAI 포맷이므로
  **LiteLLM이 번역 계층으로 필수**다. DeepAssist는 `.env`의 `ANTHROPIC_BASE_URL`로 LiteLLM에 접속한다.
- 설정 패널의 provider 선택(vLLM/OpenAI)은 **LiteLLM에 요청할 모델명을 바꾼다.** 실행 트래픽은
  항상 `ANTHROPIC_BASE_URL`(LiteLLM) 한 곳으로 나간다(`orchestrator._build_options`의 `env=`).
- 문서의 `localhost`/`127.0.0.1`은 **모두 서버 호스트 기준**이다 — 클라이언트 PC의 localhost가 아니다.

---

## 서버 설치·실행

### 0) 요구사항

Python 3.10+ / Ubuntu 22.04 기준.

```bash
pip install -r requirements.txt
```

RAG(`rag/`)를 쓰지 않는다면 `requirements.txt`의 RAG 블록은 생략해도 서버는 뜬다
(knowledge 도구가 graceful 메시지를 반환한다).

### 1) (외부) vLLM — 모델 서빙, OpenAI 호환, 8080

```bash
python -m vllm.entrypoints.openai.api_server \
    --model <모델경로/ID> \
    --served-model-name minimax-m2.5 \   # ← 이름 체인의 시작점 (아래 참조)
    --host 0.0.0.0 --port 8080
```

| 옵션 | 의미 |
|---|---|
| `--served-model-name` | `/v1/models`가 돌려주는 id. **LiteLLM `config.yaml`의 `litellm_params.model`이 이 이름을 가리켜야 한다.** |
| `--host 0.0.0.0` | LiteLLM이 같은 호스트면 생략 가능. 다른 머신이면 필수 |
| `--api-key <키>` | (선택) vLLM에 공통 키 1개를 걸 때. DeepAssist는 이 키를 다루지 않고 **LiteLLM이 보관**한다 |

확인:

```bash
curl http://localhost:8080/v1/models      # {"data":[{"id":"minimax-m2.5",...}]}
```

> **vLLM은 사용자별 예산 개념이 없다.** 키를 안 쓰거나 공통 키 1개를 쓰며, 그 키는 LiteLLM
> `config.yaml`에만 둔다. 사용자별 키(BYOK — Bring Your Own Key)는 OpenAI 쪽에만 해당한다.
>
> **백엔드 주소는 LiteLLM `config.yaml`이 정한다.** 설정 패널에 Base URL 입력란이 없고
> `VLLM_BASE_URL`·`OPENAI_BASE_URL`도 폐기됐다(ADR-0004 §3) — DeepAssist가 아는 엔드포인트는
> `ANTHROPIC_BASE_URL`(LiteLLM) 하나뿐이고 실행·모델 목록·연결 확인이 모두 그 한 곳을 지난다.
> ⚠ 설정 패널의 모델·API Key는 **프로바이더별로 따로 보관**된다 — 하나를 공유하던 시절
> OpenAI용 주소가 vLLM에 따라가 401이 났다(`memory/trouble_shootings/vscode-client.md`).

> **설정 패널의 모델 입력.** 드롭다운이 아니라 **텍스트 입력**이고 초기값은 `.env`의
> `VLLM_MODEL`·`OPENAI_MODEL`이다(프로바이더마다 따로).
>
> **`연결 테스트`는 1토큰을 실제로 생성한다.** ① 모델↔프로바이더 소속 → ② LiteLLM 등록 여부
> → ③ `max_tokens=1` 생성 순으로 확인하므로 **잘못된 API Key·죽은 백엔드·없는 모델이 모두
> 여기서 걸린다.** OpenAI 선택 시 자기 키로 과금되지만 1토큰이라 사실상 0원이고, vLLM은 무과금.
> (등록 조회만 하던 버전에서는 잘못된 키가 그대로 통과했다 — 사용자 키가 조회 경로에
> 등장하지 않기 때문이다.)

### 2) (외부) LiteLLM — Anthropic ↔ OpenAI 변환, 4000

Agent SDK(Claude Code CLI)는 **Anthropic `/v1/messages` 포맷만** 말하고 vLLM·OpenAI는 OpenAI
포맷만 말한다. LiteLLM이 그 사이를 잇는 **필수 번역 계층**이다(배경·기각한 대안:
[`docs/adr/0001-keep-litellm.html`](docs/adr/0001-keep-litellm.html)).

이 리포는 LiteLLM 설정·기동을 관리하지 않는다. 아래를 참고해 직접 운영한다.

#### `config.yaml`

⚠ **`model_name`에 `vllm/`·`openai/` 접두사를 붙일 것.** 서버는 이 접두사로만 모델의 소속을
판단한다. 없으면 판단할 수 없어 **vLLM을 골라도 OpenAI 모델이 그대로 실행된다**(실측 사고).

```yaml
model_list:
  # vLLM — 서버 소유 키(또는 없음)
  - model_name: vllm/minimax-m2.5            # ← 클라가 요청하는 이름 = .env VLLM_MODEL
    litellm_params:
      model: hosted_vllm/minimax-m2.5        # ← vLLM --served-model-name 과 일치
      api_base: http://localhost:8080/v1
      # api_key: os.environ/VLLM_SHARED_KEY  # vLLM에 --api-key를 걸었을 때만

  # OpenAI
  - model_name: openai/glm-5.2               # ← .env OPENAI_MODEL 과 일치
    litellm_params:
      model: openai/glm-5.2
      api_key: os.environ/OPENAI_API_KEY

general_settings:
  # master_key: os.environ/LITELLM_MASTER_KEY   # ⚠ 아래 주의 참조 — 현재 서버는 "dummy" 고정

litellm_settings:
  request_timeout: 1800    # ⚠ DEEPASSIST_TOOL_MAX_TIMEOUT(1800)과 맞출 것
  drop_params: true        # 백엔드가 모르는 파라미터로 400이 나는 것을 방지
```

```bash
litellm --config config.yaml --port 4000
```

#### ⚠ 이름 체인 — 한 곳만 어긋나도 조용히 실패한다

```
.env VLLM_MODEL   ==  LiteLLM model_name          (OpenAI는 .env OPENAI_MODEL)
   └ vllm/ 접두사        └─ litellm_params.model  ==  vLLM --served-model-name
```

> ⚠ **LiteLLM `master_key`를 걸면 현재 서버는 접속하지 못한다.** 프록시 인증 키 노브
> (`DEEPASSIST_LITELLM_KEY`)를 폐기하면서 값이 `"dummy"` 상수로 고정됐다(2026-08-03 —
> 운영 LiteLLM이 키를 쓰지 않아 늘 그 값이었다). 키를 걸어야 한다면
> `deepassist/config.py`의 `LITELLM_PROXY_KEY`를 `os.getenv(...)`로 되돌리고
> `.env.sample`·이 문서에 항목을 복원할 것. 헤더 전송 경로는 그대로 살아 있다.

확인:

```bash
curl http://localhost:4000/v1/models \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY"     # model_name 목록
curl http://localhost:4000/health \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY"     # 각 백엔드 도달 여부
```

#### 타임아웃 정합

LiteLLM의 요청 타임아웃이 DeepAssist의 도구 타임아웃보다 짧으면, 긴 생성 도중 LiteLLM이 먼저
끊는다. 그러면 서버 로그에는 SDK 예외만 남아 원인을 짚을 수 없다. `request_timeout`을
`DEEPASSIST_TOOL_MAX_TIMEOUT`(기본 1800)과 **명시적으로 같게** 둔다.

#### 다중 클라이언트 — 서브에이전트 팬아웃

`DEEPASSIST_ALLOW_SUBAGENTS=1`(기본)이면 **한 사용자의 한 턴이 동시 요청 5~10개**가 된다.
사용자가 늘면 vLLM 배치 용량에서 경합이 생기고, 증상은 LiteLLM이 아니라 DeepAssist 쪽에서
"가끔 멈춘다"로 나타난다. Claude Code가 모든 요청에 붙이는 헤더로 LiteLLM 로그에서 분해할 수 있다:

| 헤더 | 용도 |
|---|---|
| `x-claude-code-session-id` | 세션 단위 집계 |
| `x-claude-code-agent-id` | **서브에이전트 단위** 집계 |
| `x-claude-code-parent-agent-id` | 상위 에이전트 추적 |

#### 인증 모드 — `legacy` / `byok`

`.env`의 `DEEPASSIST_AUTH_MODE`가 **어떤 자격증명이 어디로 나가는지**를 결정한다.
**BYOK = Bring Your Own Key**("자기 키를 가져와 쓴다") — 서버가 소유한 공용 키 하나로 전원이
호출하는 대신, 사용자마다 자기 벤더 키로 실행해 **각자 계정에서 과금**되게 하는 방식이다.

| | `byok` (기본) | `legacy` (롤백용) |
|---|---|---|
| 프록시 인증 | `x-litellm-api-key: <프록시 키>` | `Authorization: Bearer <프록시 키>` |
| 업스트림 인증 | **사용자 키** → `x-api-key` | 프록시 키(= 서버 소유) |
| 과금 주체 | **각 사용자** | 서버 소유자 |
| vLLM 요청에 키 | **안 실림** (예산 없음 + 누출 방지) | 실림 |

`byok`가 **기본값**이므로(2026-08-02 전환) LiteLLM에 다음 설정이 **반드시** 있어야 한다.
없으면 업스트림 인증이 통째로 실패한다.

```yaml
litellm_settings:
  forward_llm_provider_auth_headers: true   # v1.82+
model_list:
  - model_name: gpt-4o-mini
    litellm_params:
      model: openai/gpt-4o-mini
      api_key: os.environ/OPENAI_FALLBACK_KEY   # 클라이언트 x-api-key가 우선한다
    forward_client_headers_to_llm_api: true     # 가능하면 모델 그룹 단위로 건다
```

> ⚠️ **`byok`는 아직 실서버에서 검증되지 않았다.** 기본값이므로 아무것도 설정하지 않으면
> `byok`로 뜬다 — LiteLLM 전제가 갖춰지지 않았다면 `.env`에 `DEEPASSIST_AUTH_MODE=legacy`를
> 명시해 되돌린다(재기동만 하면 된다). 검증은 아래로 한다:
>
> ```bash
> curl $LITELLM/v1/messages \
>   -H "x-litellm-api-key: $PROXY_KEY" -H "x-api-key: $USER_OPENAI_KEY" \
>   -H "anthropic-version: 2023-06-01" \
>   -d '{"model":"gpt-4o-mini","max_tokens":1,"messages":[{"role":"user","content":"hi"}]}'
> # → OpenAI 대시보드에서 **사용자 계정에 과금됐는지** 확인. 이것이 진짜 검증이다.
> ```
>
> 알려진 제약: LiteLLM 이슈 [#15237](https://github.com/BerriAI/litellm/issues/15237)로
> **커스텀 프로바이더(vLLM 등)에는 BYOK가 전달되지 않는다**(수정 계획 없음). vLLM에 예산이
> 없어 무해하지만, vLLM 측에 키·예산이 도입되면 재검토가 필요하다.
> 배경·기각한 대안: [`docs/adr/0002-byok-auth-split.html`](docs/adr/0002-byok-auth-split.html).

#### 설정 패널의 모델 목록 = LiteLLM `model_name`

설정 패널의 모델 입력란은 **텍스트**이고 초기값은 `.env`의 프로바이더별 기본값이다. 사용자가
적은 값이 곧 `ANTHROPIC_MODEL`이 되므로 이름이 어긋날 여지가 없다. `연결 확인`이
`GET {LiteLLM}/v1/models`로 **그 이름이 등록되어 있는지** 검증한다.

⚠ 예전에는 이 목록을 드롭다운으로 띄웠으나 폐기했다 — 접두사 없는 `model_name`은 어느
그룹에도 속하지 않아 **vLLM 칸에 OpenAI 모델까지 함께 떴다**.

- `model_name`에 `vllm/` · `openai/` 접두사를 쓰면 프로바이더별로 자동 분류된다.
- **접두사는 강제하지 않는다.** 없는 이름(예: `minimax-m2.5`)은 모든 프로바이더에서 보인다.
- LiteLLM 조회가 실패하면 프로바이더 직접 조회로 폴백하고 **경고를 함께 표시**한다.
  이때 목록은 백엔드 서빙 id라 `model_name`과 다를 수 있어 실행에서 404가 날 수 있다.

배경: [`docs/adr/0004-model-namespace.html`](docs/adr/0004-model-namespace.html).

### 3) `.env` 설정

```bash
cp .env.sample .env
```

최소 확인 항목 (전체 목록·기본값은 [`.env.sample`](.env.sample), SSOT는 `deepassist/config.py`):

| 변수 | 의미 |
|---|---|
| `ANTHROPIC_BASE_URL` | 외부 LiteLLM 접속 URL (예: `http://localhost:4000`) |

| `DEEPASSIST_AUTH_MODE` | `byok`(기본) \| `legacy` — 위 "인증 모드" 참조. **byok는 LiteLLM `forward_llm_provider_auth_headers` 전제 · 실서버 검증 전** |
| `VLLM_MODEL` | vLLM 그룹의 기본 모델명. **LiteLLM `model_name`과 동일해야 함**(예: `minimax-m2.5`) |
| `OPENAI_MODEL` | OpenAI 그룹의 기본 모델명(예: `glm-5.2`). 위와 같은 규칙 |
| `VLLM_BASE_URL` | vLLM 주소 — 모델 목록 조회·연결 테스트 전용(실행 경로 아님) |
| `DEEPASSIST_DEFAULT_PROVIDER` | 설정 패널 기본 활성 provider (`vLLM` \| `OpenAI`). 기본 `OpenAI` |
| `OPENAI_BASE_URL` · `OPENAI_MODEL` · `OPENAI_API_KEY` | OpenAI 백엔드. **설정 패널 초기 채움값으로 webview에 내려간다** — 비우면 UI도 빈칸. ⚠ Key는 아래 "키 운영" 필독 |
| `DEEPASSIST_HOST` · `DEEPASSIST_PORT` | 기본 `0.0.0.0:8000`. 외부 접속을 받으려면 `0.0.0.0` 유지 |
| `KNOWLEDGE_BASE_DIR` | RAG 벡터 DB 경로 (기본 `~/.deepassist/knowledge`) |
| `DEEPASSIST_MCP_SERVERS` | 외부 MCP 서버 등록 JSON (선택) |

### 4) 실행 — 8000

```bash
./start.sh                   # DeepAssist만 기동/정리 (.env 자동 로드)
# 또는
python -m deepassist.main    # 반드시 리포 루트에서 (rag의 절대 import 해석)

curl http://localhost:8000/api/health
# {"status":"ok","service":"DeepAssist","version":"...","model":"...","anthropic_base_url":"..."}
```

방화벽/보안그룹에서 **8000 포트가 클라이언트에 열려 있어야** 한다.

### 5) LLM 프로바이더 · 키 운영

`.env`의 프로바이더 값은 **설정 패널의 초기 채움값**으로 클라이언트에 전달된다(`session_init`).
값이 없으면 UI도 빈칸이다 — 코드에 하드코딩 기본값을 두지 않는다.

| `.env` | 설정 패널에서 |
|---|---|
| `DEEPASSIST_DEFAULT_PROVIDER` | 미선택 시 활성화될 프로바이더 |
| `OPENAI_BASE_URL` · `OPENAI_MODEL` | 해당 입력란 초기값 |
| `OPENAI_API_KEY` | API Key 입력란 초기값 |

사용자가 패널에서 입력한 값이 **항상 우선**하고, 비워 보내면 서버 `.env`로 폴백한다.

**클라이언트의 키 보관 위치** — 설정 패널에 입력한 API Key는 `settings.json`이 아니라
**OS 키체인**(VSCode SecretStorage)에 저장된다. 따라서 Settings Sync로 동기화되지 않고 설정
파일을 공유해도 새지 않는다. 구버전에서 쓰던 `gtas.apiKey`는 확장 최초 실행 시 자동으로
키체인에 옮겨지고 `settings.json`에서 삭제된다(사용자 조치 불필요).

> 다만 **전송 구간은 아직 평문이다** — `gtas.serverUrl`이 `ws://`이면 키가 매 메시지마다
> 평문으로 네트워크를 건넌다. `byok` 모드를 켜기 전에 `wss://` 전환이 필요하다.

> #### ⚠️ `OPENAI_API_KEY`는 다중 사용자 서버에서 반드시 비워 둔다
>
> 이 값은 접속한 **모든 클라이언트의 webview로 전달**된다. 채워 두면 아무도 값을 바꾸지 않는
> 한 전원이 서버 소유자의 키로 호출하게 되고, 예산이 고갈되는 순간 **전원이 에이전트를 쓸 수
> 없게 된다.**
>
> | 운영 형태 | `OPENAI_API_KEY` |
> |---|---|
> | 여러 사용자가 한 서버에 접속 | **비워 둔다** — 각자 설정 패널에 자기 키를 입력 |
> | 단독 개발 | 채워도 된다(편의) |
>
> 사용자별 예산 분리를 구조적으로 보장하는 방식(BYOK)은 설계만 되어 있고 실서버 검증 전이다 →
> [`docs/adr/0002-byok-auth-split.html`](docs/adr/0002-byok-auth-split.html).

프로바이더를 추가하려면 서버 `deepassist/llm/`에 클래스 1개 + `registry.py`에 한 줄이면 된다.
UI는 서버가 내려주는 `capabilities`(키 필요 여부·모델 조회 방식)로 입력란을 그리므로
**확장(vsix) 재배포가 필요 없다** → [`docs/adr/0003-provider-abstraction.html`](docs/adr/0003-provider-abstraction.html).

---

## 클라이언트(VSCode 확장) 설치

```bash
./build_client.sh                                   # Node.js 20 LTS+ → deepassist-vscode/*.vsix
code --install-extension deepassist-vscode/<파일>.vsix
```

VSCode 설정:

```jsonc
"gtas.serverUrl": "ws://<서버-IP>:8000"   // localhost 아님 — 서버 IP
```

- **기본 접속 주소는 `.env`의 `GTAS_SERVER_URL`에서 온다.** `build_client.sh`가 이 값을 vsix에
  구워 기본값으로 쓰므로, 사용자가 `gtas.serverUrl`을 넣지 않아도 바로 연결된다(확장 소스에 IP를
  하드코딩하지 않기 위한 경로 — 자세한 내용은 `.env.sample`의 해당 항목).
  ```bash
  GTAS_SERVER_URL=ws://<서버-IP>:8000     # .env.sample에 현재 배포 주소가 기본값으로 들어 있다
  ```
  `cp .env.sample .env` 후 그대로 빌드하면 종전대로 동작한다. **다른 서버에 배포할 때는 이 값을
  바꾸고 다시 빌드**할 것. 비워 두면 기본값 없이 빌드되고, 그 vsix는 사용자가 `gtas.serverUrl`을
  직접 넣어야 연결된다(미설정 시 확장이 설정 열기 버튼과 함께 경고를 띄운다).
- 런타임 우선순위: `gtas.serverUrl` > 클라 환경변수 `GTAS_SERVER_URL` > 빌드 주입 기본값.
- 명령/뷰/설정 ID는 재사용 원본(`../dev_agent_client/g-tas-vscode`)의 `gtas.*`로 남아 있다.
- 설치 후 webview 캐시 때문에 **Reload Window**가 필요할 수 있다.
- `build_client.sh`는 버전을 자동 증가시키지 않는다. 확장을 수정했으면
  `deepassist-vscode/package.json`의 `version`을 직접 올려야 재설치가 업데이트로 인식된다.

---

## 동작 방식 요약

| 계층 | 실행 위치 | 내용 |
|---|---|---|
| 에이전트 루프 | 서버 (Agent SDK) | 계획·도구 선택·서브에이전트 스폰은 전적으로 SDK/모델이 결정 |
| 워크스페이스 도구 | **클라이언트 PC** | `bash` `read` `write` `edit` `glob` `grep` — SDK 내장 동종 도구는 끄고(`disallowed_tools`) 위임 MCP로 대체 |
| 웹 도구 | **클라이언트 PC** | `web_search` `web_fetch` — 모든 웹 egress는 서버(폐쇄망)가 아닌 클라에서. 프록시·SSRF 차단은 클라 책임 |
| 지식(문서 RAG) | 서버 | `mcp__knowledge__rag_search` — `KNOWLEDGE_BASE_DIR`의 마크다운 벡터 DB를 서버가 직접 검색. 코드 RAG는 폐기 |

첨부 파일·폴더의 실제 내용도 **클라이언트에만 존재**한다. 서버는 경로를 불투명 라벨로만 들고 있으므로,
에이전트는 첨부 경로를 서버 로컬로 열지 않고 반드시 위임 도구로 읽고 편집한다.

---

## 개발

### 자주 쓰는 명령

```bash
cp .env.sample .env                 # 최초 1회 — ANTHROPIC_BASE_URL(외부 LiteLLM) 등 조정
pip install -r requirements.txt
./start.sh                          # DeepAssist(8000)만 기동/정리
python -m deepassist.main           # 단독 기동 (rag 절대 import 때문에 리포 루트에서)
curl http://localhost:8000/api/health

python -m py_compile deepassist/*.py deepassist/ws/*.py deepassist/tools/*.py   # 문법 검사
bash -n start.sh                    # 스크립트 문법 검사
pip install -r requirements-dev.txt && python -m pytest tests/ -q   # 테스트 (리포 루트에서)
./build_client.sh                   # VSCode 확장(deepassist-vscode/) → .vsix (Node 20+)
```

**테스트는 부분 커버리지다** — 네트워크·SDK 없이 도는 순수 계약(`llm/` 프로바이더·SDK env 조립·
턴 종료 요약 판정)만 덮는다. 그 밖의 경로는 문법 검사와 실측 하네스가 여전히 유일한 확인 수단이다.

- 값·계약은 SSOT 한 곳에 둔다: 환경변수는 `deepassist/config.py`, 와이어 계약은 `deepassist/protocol.py`,
  도구 목록은 `deepassist/tools/registry.py`.
- 한 곳을 바꾸면 [`CLAUDE.md`](CLAUDE.md)의 **"변경 시 확산(ripple)"** 표에서 함께 고칠 곳을 전개한다.
- 도메인별 트러블슈팅 누적: [`memory/trouble_shootings/`](memory/trouble_shootings/) — 작업 전에 해당
  도메인 파일을 먼저 훑는다.

### 문제 진단

| 증상 | 확인 |
|---|---|
| 응답 없음 / 모델 오류 | 서버 로그의 `query 시작 — model=..., base_url=...` 한 줄. `base_url`은 LiteLLM(4000)이어야 하고 `model`은 LiteLLM `model_name`과 일치해야 한다 |
| 위임 도구 실패 | `DEEPASSIST_BRIDGE_DIAG=1`로 위임 왕복(request↔tool_result) 추적. `DEEPASSIST_LOG_LEVEL=DEBUG`는 SDK 메시지까지 노출 |
| 도구 타임아웃 | `DEEPASSIST_TOOL_TIMEOUT`(기본 300s, heartbeat로 연장) / `DEEPASSIST_TOOL_MAX_TIMEOUT`(절대 상한 1800s) |
| RAG 도구가 안내 메시지만 반환 | RAG 의존성 미설치 또는 `KNOWLEDGE_BASE_DIR` 비어 있음 |
| 문서 DB가 목록에 안 보임 | 코드 RAG로 구축된 DB(`symbol_index.pkl`/`project_meta.pkl` 보유)는 폐기되어 제외된다. 마크다운으로 재구축 필요 |
