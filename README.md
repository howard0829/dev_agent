# DeepAssist

VSCode UI 기반 AI 코딩 에이전트/오케스트레이터다. 에이전트 루프는 **Claude Agent SDK**가 맡고, 서버는 `query()` 옵션 조립과
클라이언트 흐름 제어만 한다. 파일·셸·웹 도구는 서버가 아니라 사용자 PC의 VSCode 확장이 실행한다(위임).

- 처음 읽는다면: [`docs/reading/`](docs/reading/index.html) — 코드를 실행 순서대로 낭독하는 입문 12편
- 설계: [`docs/design/architecture.md`](docs/design/architecture.md) · 결정 근거: [`docs/adr/`](docs/adr/index.html)
- 기여 규칙·도메인 경계: [`CLAUDE.md`](CLAUDE.md) · [`docs/module-map.md`](docs/module-map.md)
- 구조 온보딩·릴리스 현황: [`memory/onboarding.html`](memory/onboarding.html)
- 문제·원인·교훈: [`memory/trouble_shootings/`](memory/trouble_shootings/README.md)
- 운영: [배포 런북](docs/ops/deployment.html) · [스킬 운영](docs/ops/default-skills.html) · [자동 업데이트 점검표](docs/ops/client-update-test.html)
- 사내 확산: [`docs/design/adoption-strategy.html`](docs/design/adoption-strategy.html)

---

## 배포 토폴로지

서버와 클라이언트는 서로 다른 머신이다. 여러 사용자의 클라이언트가 서버 한 대에 동시에 붙는다.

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

- 이 리포가 기동하는 것은 DeepAssist(8000) 하나다. vLLM·LiteLLM은 따로 실행한다.
- Agent SDK는 Anthropic `/v1/messages` 포맷만 쓴다. vLLM·OpenAI는 OpenAI 포맷이므로 LiteLLM이 번역 계층으로 필요하다
  ([ADR-0001](docs/adr/0001-keep-litellm.html)).
- 설정 패널의 provider 선택은 요청할 모델명만 바꾼다. 실행 트래픽은 언제나 `ANTHROPIC_BASE_URL`(LiteLLM)로 나간다.
- 문서의 `localhost`·`127.0.0.1`은 서버 호스트 기준이다.

---

## 서버 설치·실행

### 0) 요구사항

Python 3.10+ / Ubuntu 22.04 기준이다.

```bash
pip install -r requirements.txt          # 서버 실행 의존성
pip install -r requirements-dev.txt      # (선택) 테스트용 — pytest
```

- `claude-agent-sdk`는 정확한 버전으로 고정한다(`==`). SDK가 함께 담은 CLI가 실행 CLI이므로 하한으로 풀지 않는다
  → [`deepassist/CLAUDE.md`](deepassist/CLAUDE.md) "SDK·CLI 버전은 고정이다".
- RAG(`rag/`)를 쓰지 않으면 `requirements.txt`의 RAG 블록은 생략해도 서버가 뜬다. 그때 knowledge 도구는 안내 문구를 돌려준다.
  쓴다면 OpenAI 호환 임베딩 엔드포인트(`EMBEDDING_URL`)가 서버에서 닿아야 한다. 키 규칙은 [`rag/CLAUDE.md`](rag/CLAUDE.md)(ADR-0016).

### 1) 외부 vLLM(8080) · LiteLLM(4000)

이 리포는 두 컴포넌트를 관리하지 않는다. 복사해 쓸 LiteLLM 설정 샘플은 [`litellm.config.sample.yaml`](litellm.config.sample.yaml)이다.
기본 인증 모드 `byok`가 전제하는 `forward_llm_provider_auth_headers: true`와 `request_timeout`(= `DEEPASSIST_TOOL_MAX_TIMEOUT`)이 들어 있다.

⚠ 모델 이름 체인은 한 곳만 어긋나도 조용히 실패한다([ADR-0004](docs/adr/0004-model-namespace.html)).

```
설정 패널 "LLM 모델"(없으면 .env DEEPASSIST_MODEL)  ==  LiteLLM model_name
                                                      └─ litellm_params.model  ==  vLLM --served-model-name
```

```bash
curl http://localhost:8080/v1/models                                       # vLLM 서빙 이름
curl http://localhost:4000/v1/models -H "Authorization: Bearer $KEY"       # LiteLLM model_name 목록
```

> ⚠ 설정 패널의 "연결 테스트"는 LiteLLM을 지나지 않고 프로바이더 엔드포인트를 직접 부른다. 따라서 LiteLLM 오설정을 잡지 못한다.
> "연결 테스트는 통과하는데 에이전트만 인증 실패"가 이 경우다. LiteLLM 검증 절차는 [ADR-0002](docs/adr/0002-byok-auth-split.html) §검증과
> 샘플 파일의 curl에 있다.

### 2) `.env` 설정

```bash
cp .env.sample .env
```

전체 목록·기본값·주의는 [`.env.sample`](.env.sample)에, 값의 SSOT는 `deepassist/config.py`에 있다. 아래는 처음 확인할 항목이다.
`.env.sample`과 `config.py` 기본값이 다른 노브는 둘 다 적었다.

| 변수 | 의미 |
|---|---|
| `ANTHROPIC_BASE_URL` | 외부 LiteLLM 주소. `.env.sample` `http://localhost:4000` · `config.py` 기본 `http://127.0.0.1:4000` |
| `DEEPASSIST_LITELLM_KEY` | LiteLLM 프록시 키. master_key를 쓰지 않으면 `dummy`. 구 이름 `ANTHROPIC_AUTH_TOKEN`도 받는다. 문서 RAG의 폴백 키이기도 하다 |
| `DEEPASSIST_AUTH_MODE` | `byok`(기본, 사용자 키로 실행·각자 과금) \| `legacy`(서버 키로 실행, 롤백용) — [ADR-0002](docs/adr/0002-byok-auth-split.html) |
| `DEEPASSIST_MODEL` | 클라가 모델을 보내지 않을 때의 폴백. LiteLLM `model_name`과 같아야 한다. `config.py` 기본은 빈 값이고, 비면 LiteLLM이 404를 낸다(로그 "실행 모델이 비었다") |
| `OPENAI_BASE_URL` · `OPENAI_MODEL` · `OPENAI_API_KEY` | 설정 패널 초기 채움값. `config.py`에 하드코딩 기본값이 없다(`.env.sample`은 `https://api.openai.com/v1`). ⚠ 키는 아래 "키 운영" |
| `VLLM_MAX_CONTEXT_TOKENS` · `OPENAI_MAX_CONTEXT_TOKENS` | 프로바이더가 **실제로 서빙 중인** 컨텍스트 길이(토큰, vLLM `--max-model-len`). CLI가 이 값보다 약 33k 앞에서 대화를 자동 요약하고 채팅에 알린다. 비우면 CLI 기본(200,000 가정). ⚠ 서빙 길이보다 크게 적으면 요약 전에 400 — [ADR-0009](docs/adr/0009-context-window-knob.html) · [설계](docs/design/context-window.html) |
| `DEEPASSIST_VISION_MODELS` · `DEEPASSIST_IMAGE_MAX_BYTES` | 이미지 입력. 이미지를 볼 수 있는 모델 목록(`'["*"]'` = 전체, 비우면 꺼짐)과 원본 상한(기본 5MiB). 켜면 모델이 이미지 파일을 읽고, 사용자는 채팅 입력창에 붙여넣기(Ctrl+V) · Shift+드롭 · 📎로 첨부한다 — [설계](docs/design/image-input.html) |
| `DEEPASSIST_CONTEXT_WARN_PERCENT` | 메인 대화의 요청이 위 창의 이 비율(기본 85%) 이상을 쓰면 채팅에 미리 알린다. 0이면 끈다. 창 노브가 채워진 프로바이더에서만 동작한다 |
| `OPENAI_MODELS` · `VLLM_MODELS` | 설정 패널 모델 드롭다운의 선택지. 첫 항목이 기본값이고, 비우면 텍스트 입력이다. ⚠ 홑따옴표로 감싼다 — [ADR-0006](docs/adr/0006-env-declared-model-choices.html) |
| `DEEPASSIST_DEFAULT_PROVIDER` · `VLLM_BASE_URL` | 기본 프로바이더(`OpenAI`) · vLLM 주소(`http://localhost:8080`). vLLM 주소는 모델 목록 조회·연결 테스트 전용이다 |
| `DEEPASSIST_HOST` · `DEEPASSIST_PORT` | 기본 `0.0.0.0:8000`. 외부 접속을 받으려면 `0.0.0.0`을 유지한다 |
| `DEEPASSIST_LOG_LEVEL` | 기본 `WARNING`. 진단 때 `INFO` · `DEBUG` |
| `DEEPASSIST_TRANSCRIPT_SYNC` · `…_LIVE_INTERVAL` · `…_CHUNK_BYTES` · `…_MAX_LINE_BYTES` · `…_RESTORE_MAX_BYTES` · `…_ACK_TIMEOUT` | 세션 기록을 클라 PC로 복제한다. 기본 켬이고 `0`이 롤백이다 — [설계](docs/design/client-owned-transcript.html) |
| `DEEPASSIST_TRANSCRIPT_RESTORE_WARN_PERCENT` | 대화의 세션 기록이 복원 상한의 이 비율(기본 80%) 이상이면 턴이 끝날 때 채팅에 한 번 알린다(상한을 넘으면 한 번 더). 0이면 끈다. 상한을 넘은 대화는 재연결 · 서버 재기동 뒤 새 대화로 시작된다 — 이미지가 기록을 빨리 키운다 |
| `DEEPASSIST_TRANSCRIPT_RESTORE` · `…_EVICT_TIMEOUT` · `…_AUTO_CONTINUE` · `DEEPASSIST_INSTANCE_LOCK_WAIT` | 재접속한 클라의 보존본으로 대화를 복원한다(기본 켬, `SYNC`도 켜야 한다, SDK 하한 0.2.160). ⚠ 같은 `AGENT_CWD`를 쓰는 서버는 하나다 |
| `DEEPASSIST_SKILLS_DIR` · `DEEPASSIST_SKILLS` · `DEEPASSIST_SESSION_SKILLS_ROOT` · `DEEPASSIST_USER_SKILL_MAX_*` · `DEEPASSIST_SKILL_MARKET_URL` | 스킬. 기본 스킬 폴더(`DEEPASSIST_SKILLS_DIR`)는 `config.py` 기본이 리포 `skills/`이고 `.env.sample`은 리포 밖 `~/.deepassist/skills/`다(⚠ 폴더가 없으면 기본 스킬 0개 — 출고 스킬은 `cp -r skills ~/.deepassist/skills`). 내 스킬 루트는 `config.py` 기본이 빈 값(꺼짐)이고 `.env.sample`은 `~/.deepassist/session-skills`(켬)다 — [스킬 운영 가이드](docs/ops/default-skills.html) |
| `DEEPASSIST_WS_MAX_SIZE` | WS 수신 프레임 상한(바이트). 기본 16MB(uvicorn 기본값을 명시한 것) |
| `DEEPASSIST_CLIENT_DIST_DIR` | 확장 배포본 위치. 빈 값이면 리포 `dist/client` |
| `GTAS_SERVER_URL` | 서버 런타임은 쓰지 않는다. 확장 빌드에 구워 넣을 기본 접속 주소다(아래 "클라이언트 설치") |
| `KNOWLEDGE_BASE_DIR` · `EMBEDDING_URL` · `EMBEDDING_MODEL` · `RERANKER_URL` · `RERANKER_MODEL` · `RAG_HTTP_TIMEOUT` | RAG 전용(SSOT `rag/config.py`). 임베딩 키는 설정 패널의 저장 키, 없으면 `DEEPASSIST_LITELLM_KEY`다(ADR-0016) |

### 3) 실행 — 8000

```bash
./start.sh                   # .env를 source하고 DeepAssist만 기동한다. 같은 포트의 python·uvicorn을 먼저 정리한다
# 또는
python -m deepassist.main    # 리포 루트에서 실행한다(rag 절대 import)

curl http://localhost:8000/api/health
```

방화벽에서 8000 포트가 클라이언트에 열려 있어야 한다. `/api/health`의 필드는 `deepassist/main.py` `health()`가 정한다.

| 필드 | 내용 |
|---|---|
| `status` · `service` · `version` | `ok` · `DeepAssist` · 서버 릴리스(`deepassist/__init__.py`, 클라 `package.json` version과 같다) |
| `sdk_version` · `cli` | 설치된 SDK 버전 · 실행 CLI(`bundled=false`면 PATH의 `claude`로 돈다) |
| `model` · `anthropic_base_url` · `auth_mode` | 서버 `.env` 값. ⚠ 실행 시점의 실효값은 "query 시작" INFO 로그로 본다 |
| `ws_ping_interval` · `ws_ping_timeout` | uvicorn 프로토콜 PING 설정 |
| `load` | `sessions` · `turns_active` · `sessions_peak` · `turns_peak` · `turns_total` · `uptime_seconds`. 관측만 하고 상한은 없다 |
| `instance_ready` | 기동 준비(인스턴스 잠금·기록 정리)가 끝났는가. 끝나기 전에는 `session_init`을 미룬다 |
| `skills` | 기본 스킬 카탈로그와 내 스킬 상태 — [스킬 운영 가이드](docs/ops/default-skills.html) §4 |

#### 재기동 직후 점검 (필수 · 비용 0)

서버를 재시작·재배포한 직후에는 **정상 사용에 들어가기 전에 확인한다.** 재시작과 접속이 겹치는 순간에 보낸 메시지가 서버에 닿지 않고 화면만 "생각하는 중"으로 남은 사고가 있었다(2026-11-27, `memory/trouble_shootings/vscode-client.md`).

1. 서버 담당자: `curl -s localhost:8000/api/health`에서 `instance_ready`가 `true`이고, 리스너가 **하나뿐**인지 본다(`ss -ltnp | grep :8000` — 옛 프로세스가 같은 포트를 쥐고 있으면 안 된다).
2. 클라이언트에서 테스트 메시지 1건(예: "hi")을 보내 **답이 오는지** 확인한다. 같은 시각 `/api/health`의 `load.turns_total`이 1 오르는지 본다.
3. 서버 로그(`deepassist.ws.access`)에 `턴 수신 — 사번 … · client_turn=…` 줄이 찍혔는지 본다. 없으면 메시지가 서버에 닿지 않은 것이다.
4. 클라 v1.3.2+는 서버가 실행 중인 턴이 없다고 답하면 15초 안에 그 턴을 스스로 닫고 오류 카드(`turn_lost`)로 원문을 보여 준다. 그 카드가 보이면 위 2·3을 같은 시각으로 대조해 알려 준다.

### 4) LLM 프로바이더 · 키 운영

`.env`의 프로바이더 값은 설정 패널의 초기 채움값이다. 패널에서 입력한 모델·API Key가 우선하고, 엔드포인트는 클라가 바꿀 수 없다.
설정은 프로바이더별로 따로 보관되고 키는 OS 키체인에 저장된다([ADR-0005](docs/adr/0005-provider-scoped-settings.html)).

모델 칸을 드롭다운으로 만들려면 그 프로바이더의 선택지를 선언한다. 이름은 LiteLLM `model_name`이다.

```bash
OPENAI_MODELS='["<model_name>", "<model_name>"]'
VLLM_MODELS='["<model_name>"]'
```

> ⚠ 값 전체를 홑따옴표로 감싼다. `start.sh`는 `.env`를 `source`하므로 따옴표 없는 공백은 셸이 갈라 변수가 비고 드롭다운이 사라진다.
> `python -m deepassist.main`(dotenv 직접 로드)에서는 나타나지 않는다 → [트러블슈팅](memory/trouble_shootings/core-infra.md).

> ⚠ 다중 사용자 서버에서는 `OPENAI_API_KEY`를 비운다. 이 값은 접속한 모든 클라이언트의 webview로 내려가므로, 채우면 전원이
> 서버 소유자의 키로 호출하고 예산이 고갈되면 전원이 멈춘다. 단독 개발이면 채워도 된다.

> 전송 구간은 아직 평문이다. `gtas.serverUrl`이 `ws://`이면 키가 메시지마다 평문으로 네트워크를 건넌다.

프로바이더 추가는 `deepassist/llm/`에 클래스 하나와 `registry.py`에 한 줄이다. UI는 서버가 내려 주는 `capabilities`로 그려지므로
확장을 다시 배포하지 않는다([ADR-0003](docs/adr/0003-provider-abstraction.html)).

---

## 클라이언트(VSCode 확장) 설치

```bash
./build_client.sh                                            # Node.js 20+ → vsix 빌드 + dist/client 게시
code --install-extension deepassist-vscode/deepassist-<ver>.vsix
```

```jsonc
"gtas.serverUrl": "ws://<서버-IP>:8000"   // 서버 IP. 클라 PC의 localhost가 아니다
```

- 기본 접속 주소는 `.env`의 `GTAS_SERVER_URL`을 `build_client.sh`가 vsix에 구운 값이다. 확장 소스에 주소를 하드코딩하지 않는다.
  우선순위는 `gtas.serverUrl` > 클라 환경변수 `GTAS_SERVER_URL` > 빌드 주입값이다.
- 명령·뷰·설정 ID는 `gtas.*`다. 설치 후 webview 캐시 때문에 Reload Window가 필요할 수 있다.
- ⚠ `build_client.sh`는 버전을 올리지 않는다. 확장을 고쳤으면 `deepassist-vscode/package.json`의 `version`을 올린다.
  올리지 않으면 업데이트 알림이 아무에게도 가지 않고 VSCode도 업데이트로 보지 않는다.
- ⚠ vsix에는 코드와 아이콘만 싣는다 — 문서(README · `CLAUDE.md` 등 `*.md`)는 싣지 않는다(`.vscodeignore` · `deepassist-vscode/test/vsix-contents.test.js`).
  vsce는 확장 폴더의 `README.md`를 제외 규칙과 무관하게 싣기 때문에 확장 폴더에는 README를 두지 않는다 — 확장 소개는 아래 절에 있다.

### 확장이 하는 일

DeepAssist 서버에 WebSocket으로 연결해, 서버의 에이전트가 요청하는 파일·셸 도구를 **사용자 PC(워크스페이스)에서 직접 실행**하고
결과만 서버로 돌려준다. 서버는 사용자 파일을 직접 만지지 않는다(Windows/Linux).

- **에이전트/채팅 모드** — 자율 작업 수행 또는 도구 없는 단순 대화
- **위임 도구 실행** — read/write/edit/glob/grep/bash와 웹 검색·가져오기를 사용자 OS의 native 환경에서 실행
- **실행 상태 표시** — 입력창 위 상태 줄, 도구 카드, 병렬 서브에이전트 라이브 패널, 턴 끝 줄(완료·중지·오류·중단)
- **수정 파일 diff**(되돌리기 포함)
- **대화 탭 · 기록 패널** — 탭마다 대화 하나(최대 10), 지난 대화 다시 열기 · 이름 · 보관 · 삭제
- **스킬** — 입력창에서 `/`로 서버 스킬과 내 스킬(`~/.deepassist/skills`)을 고른다
- **실행 중 추가 지시** — 서버가 지원하면 턴이 도는 동안 보낸 글이 진행 중 작업에 전달된다
- **대화 보존** — 연결이 끊기거나 VSCode를 다시 열어도 이전 대화를 이 PC의 기록으로 복원한다
- **자동 업데이트** — 서버에 새 버전이 게시되면 알리고 설치한다(`gtas.autoUpdate`)
- **설정 패널** — LLM 프로바이더(vLLM/OpenAI)·모델 선택, API Key 입력(OS 키체인 보관) 및 연결 테스트(엔드포인트는 서버 `.env`가 정한다)

채팅은 에디터 탭으로 열린다(처음 설치 때 자동). 다시 열려면 활동 표시줄 DeepAssist 아이콘의 Settings 뷰 제목 버튼 또는
명령 `DeepAssist: Open Chat in Editor`를 쓴다. 확장 개발자: **kdkim** — 문의 [kidong.kim1@sk.com](mailto:kidong.kim1@sk.com)

### 확장 업데이트 배포 (자동 알림)

폐쇄망이라 마켓플레이스가 없으므로 배포 채널을 서버 자신으로 둔다([ADR-0008](docs/adr/0008-server-hosted-client-update.html)).
게시는 빌드의 기본 동작이다. 게시하면 그 서버에 접속하는 전원이 다음 접속 때 알림을 받는다.

```bash
./build_client.sh --notes "무엇이 바뀌었는지 한 줄"   # 빌드 + 게시
./build_client.sh --no-publish                       # vsix만 만든다(배포 디렉토리를 건드리지 않는다)
curl -s http://localhost:8000/api/client/latest      # 게시 확인 (서버 재기동 불필요)
```

```
dist/client/                      ← 게시 위치(DEEPASSIST_CLIENT_DIST_DIR, 빌드 쪽은 PUBLISH_DIR)
├── deepassist-<ver>.vsix         ← /api/client/download 가 내보내는 실체(한 개만 둔다)
└── latest.json                   ← 서버가 먼저 읽는 매니페스트(버전·sha256·크기)
```

- vsix를 손으로 복사하지 않는다. `latest.json`이 vsix와 맞지 않으면 서버가 그 배포본을 무시하고 WARNING(`클라이언트 배포본 무시 —`)을 남긴다.
- 빌드 머신과 서버가 다르면 `PUBLISH_DIR=<서버 경로> ./build_client.sh`로 게시하거나, 두 파일을 vsix → `latest.json` 순서로 옮긴다.
  매니페스트가 먼저 도착하면 그 사이 접속한 사용자에게는 알림이 나가지 않는다.
- 최소 요구 버전은 `PUBLISH_MIN_VERSION`으로 넣는다. 그보다 낮은 클라는 `gtas.autoUpdate=off`여도 알림을 받고 서버 로그에 WARNING이 남는다.
- 사용자 쪽 동작(검증·설치 순서·`gtas.autoUpdate`)은 [`deepassist-vscode/CLAUDE.md`](deepassist-vscode/CLAUDE.md)와
  [점검표](docs/ops/client-update-test.html)에 있다.

---

## 동작 방식 요약

| 계층 | 실행 위치 | 내용 |
|---|---|---|
| 에이전트 루프 | 서버 (Agent SDK) | 계획·도구 선택·서브에이전트 스폰은 SDK와 모델이 정한다 |
| 워크스페이스 도구 | 클라이언트 PC | `bash` `read` `write` `edit` `glob` `grep`. SDK 내장 도구는 끄고(`disallowed_tools`) 위임 MCP로 대체한다 |
| 웹 도구 | 클라이언트 PC | `web_search` `web_fetch`. 모든 웹 egress는 클라에서 나간다 |
| 지식(문서 RAG) | 서버 | `mcp__knowledge__rag_search`. 마크다운 벡터 DB를 서버가 직접 검색한다 |
| 스킬 | 서버 | 채팅 `/`로 고른 턴에만 SDK `plugins`로 싣는다(ADR-0014) — [개념](docs/concepts/skill-turn-flow.html) |
| 세션 기록 | 서버 → 클라이언트 PC | CLI 기록을 클라로 복제하고 재접속·재시작 때 복원한다 — [설계](docs/design/client-owned-transcript.html) |

첨부 파일·폴더의 내용은 클라이언트에만 있다. 서버는 경로를 불투명 라벨로만 다루고, 에이전트는 위임 도구로 읽고 편집한다.
요청 경로와 계약은 [`CLAUDE.md`](CLAUDE.md) "아키텍처 요약"과 [`architecture.md`](docs/design/architecture.md)에 있다.

---

## 개발

### 자주 쓰는 명령

리포 루트에서 실행한다.

```bash
cp .env.sample .env                 # 최초 1회 (개발 박스에는 .env가 없을 수 있다)
pip install -r requirements.txt -r requirements-dev.txt
./start.sh                          # DeepAssist(8000) 기동
curl http://localhost:8000/api/health

python -m compileall -q deepassist rag              # 문법 검사(하위 폴더 전부)
bash -n start.sh build_client.sh                    # 스크립트 문법 검사
python -m pytest tests/ -q                          # 서버 테스트
python -m deepassist.skills check                   # 기본 스킬 폴더 점검(SDK 없이 돈다)

./build_client.sh                   # VSCode 확장 → vsix + dist/client 게시 (Node 20+)
./build_client.sh --no-publish      # 게시 없이 vsix만
./build_client.sh --allow-no-url    # GTAS_SERVER_URL 없이 게시를 강행(사용자가 주소를 직접 넣는 배포만)
(cd deepassist-vscode && npm ci && npm test)        # 클라 테스트 (node --test · jsdom)
(cd deepassist-vscode && npm run check-types)       # 클라 타입 검사

python3.11 -m venv ~/venv-vllm && ~/venv-vllm/bin/pip install -r requirements-vllm.txt   # 권장 vLLM (별도 venv)
```

- `build_client.sh`는 `GTAS_SERVER_URL`이 비었거나 자리표시자(`<...>`)면 게시를 거부한다. 빌드는 성공하지만 주소 없는 vsix는 받는 사람이
  설정을 넣기 전까지 아무 서버에도 붙지 못하기 때문이다.
- ⚠ 서버 테스트는 SDK(`requirements.txt` 고정 버전)가 설치된 환경에서도 돌린다. SDK 버전으로 켜지는 경로(추가 지시 등)는 SDK 없는 박스에서 타지 않는다.

테스트는 부분 커버리지다. 네트워크·LiteLLM·SDK 없이 도는 순수 계약만 덮는다(`tests/conftest.py`가 `fastapi`·`claude_agent_sdk`를 스텁으로 넣는다).
WS 동작, SDK 계약, 다중 클라 문제는 문법 검사와 아래 실측 하네스로 확인한다. 클라 `npm test`는 webview 렌더와 순수 모듈만 덮고 확장 호스트 동작은 덮지 않는다.

### 실측 하네스 (`tools/harness/`)

SDK·CLI 고정 버전을 올릴 때 돌리는 세트는 `tool_search_probe.py` · `server_builtins_probe.py` · `skills_phase0.py` · `steer_phase0.py` · `subagent_parallel.py` · `first_turn_ab.js`다
([`deepassist/CLAUDE.md`](deepassist/CLAUDE.md) "SDK·CLI 버전은 고정이다"). 모두 리포 루트에서 서버와 같은 venv로 실행한다.

| 하네스 | 재는 것 | 필요한 것 |
|---|---|---|
| `server_stability.py` | 실제 서버·SDK/CLI에 가짜 LLM과 가짜 클라 여럿을 붙여 `agent_complete` 1회 · 중지 반응 · 앱 ping 지연 · 누수를 판정한다 | SDK · `psutil`(requirements에 없다) |
| `lost_turn_e2e.py` | "생각하는 중"에서 멈춤(잃은 턴)의 종단 실측 — 실제 서버·SDK/CLI · 실제 WSClient/ChatController · **실제 Chromium의 실제 webview** 사이에 손실 주입 프록시(메시지 삭제 · 좀비 연결 · pong 위조 · 필드 제거)를 둔다. 재발 시나리오(사용자 무조작) · 1.3.1 추가 지시 경로 · webview 예외 · 서버 재시작 · 오탐 스트레스(다중 클라 · ping 40ms) · 버전 조합. 수정 전 동작의 음성 대조 포함, 전체 약 10분 | SDK · `psutil` · node 20+ · `deepassist-vscode/node_modules` · playwright(chromium) |
| `subagent_parallel.py` | 병렬 서브에이전트의 스폰·회수·종료 게이트를 각본 가짜 LLM으로 판정한다. `--fault all`은 판정 고장을 주입한다. `--only custom --spec "[[MAIN waves=1,4,7,8 … strict=1 sysblind=1]]"`은 웨이브 스폰 · 게이트웨이에 없는 모델 거절 · 대화 중간 `system`을 못 보는 백엔드를 흉내 낸다 | SDK · `psutil` |
| `tool_search_probe.py` | CLI가 MCP 도구를 첫 요청에 싣는가(`ENABLE_TOOL_SEARCH=false`) | CLI(SDK 번들 또는 PATH) |
| `server_builtins_probe.py` | 서버에서만 도는 내장 도구가 도구 목록에서 빠졌는가 · 한 대화가 만든 예약(Cron)이 다른 대화에 들어오지 않는가(`CLAUDE_CODE_DISABLE_CRON=1` · `SERVER_SIDE_BUILTINS`). 음성 대조 포함, 약 2분 | CLI(SDK 번들 또는 PATH) |
| `skills_phase0.py` | `plugins` 로드 · 설정 파일 누수(V2) · `$ARGUMENTS` 전달 | SDK |
| `steer_phase0.py` | 실행 중 추가 지시의 CLI 큐 전달 · `command_lifecycle` | SDK |
| `prompt_suggestion_probe.py` | CLI의 다음 지시 추천 프레임이 언제 오는가 | CLI |
| `transcript_load.py` | 세션 기록 동기화의 다중 클라 부하(루프 지연 · ping) | fastapi · uvicorn · websockets |
| `transcript_phase0.py` | 세션 파일 배치·resume 의미론 | SDK · 실제 LLM |
| `first_turn_ab.js` | 실제 서버·모델에서 첫 턴이 도구 0회로 끝나는 비율 | 기동한 서버 · `deepassist-vscode/`의 `npm ci` |

### 작업 규칙

- 값·계약은 SSOT 한 곳에 둔다. 환경변수는 `deepassist/config.py`, 와이어 계약은 `deepassist/protocol.py`, 도구 목록은 `deepassist/tools/registry.py`다.
- 한 곳을 바꾸면 [`CLAUDE.md`](CLAUDE.md)의 "변경 시 확산(ripple)" 표에서 함께 고칠 곳을 찾는다.
- 작업 전 해당 도메인의 [`memory/trouble_shootings/`](memory/trouble_shootings/README.md)를 훑는다.

---

## 문제 진단

로그 읽는 법은 [`docs/observability/`](docs/observability/turn-summary-barren.html)에 있다.

| 증상 | 확인 |
|---|---|
| 응답 없음 / 모델 오류 | 먼저 `DEEPASSIST_LOG_LEVEL=INFO`. 턴마다 남는 `query 시작 —` 줄이 에이전트가 실제로 어디로 나갔는가의 유일한 관측 지점이다(자격증명은 마스킹) |
| 메시지를 보냈는데 "생각하는 중"에서 멈춘다(서버 재시작 직후) | 서버 로그의 `턴 수신`이 그 시각에 있는지 본다. 없으면 메시지가 서버에 닿지 않은 것이다(클라 v1.3.2+는 15초 안에 `turn_lost` 카드로 풀린다). 있는데 `연결 종료`의 `마지막 턴 종료 통지 전송=아니오`면 서버가 끝내지 못한 턴이다. 확장 출력 채널의 `완료 통지(agent_complete)를 받지 못한 것이다` 줄과 대조한다 → [`vscode-client.md`](memory/trouble_shootings/vscode-client.md) |
| 턴이 쓰다 말고 멈추고 이후 입력이 무반응 | 로그에서 `maximum buffer size`(`sdk_stream_broken`) 또는 `실행 중 세션에 새 요청이 들어옴 — 진행 중인 턴이 N초째다`를 찾는다. 전자는 SDK↔CLI 스트림 파손으로 그 턴은 회복되지 않는다(새 대화로 시작). 후자는 앞 턴이 멈춰 다음 입력을 막고 있다 → [`sdk-stream-broken.html`](docs/observability/sdk-stream-broken.html) |
| 위임 도구 실패 | `DEEPASSIST_BRIDGE_DIAG=1`과 `DEEPASSIST_LOG_LEVEL=INFO`를 함께 켠다(진단 로그가 INFO다) |
| `알 수 없는 도구`로 도구 실패 | 배포 불일치다. 설치된 확장이 구버전이므로 `./build_client.sh` 후 재설치한다 |
| 설정 패널 값이 반영 안 됨 / 키를 넣어도 `API Key가 없습니다` | VSCode는 문법 오류가 있는 `settings.json`에 쓰기를 전부 거부한다 → [`vscode-client.md`](memory/trouble_shootings/vscode-client.md) |
| 연결 테스트는 통과하는데 에이전트만 인증 실패 | LiteLLM 설정 문제일 가능성이 높다(위 §1) |
| 도구 타임아웃 | `DEEPASSIST_TOOL_TIMEOUT`(기본 300s, heartbeat로 연장) · `DEEPASSIST_TOOL_MAX_TIMEOUT`(절대 상한 1800s) |
| 여러 명이 붙으면 전체가 느려지거나 함께 멈춘다 | 서버는 단일 이벤트 루프라 한 세션이 루프를 막으면 전원이 멈춘다. `/api/health`의 `load`와 `이벤트 루프 정체` WARNING을 본다 |
| RAG 도구가 안내 문구만 돌려준다 | RAG 의존성 미설치 · `KNOWLEDGE_BASE_DIR` 비어 있음 · 임베딩 401/403. 로그 `knowledge.search_knowledge 오류(키 출처=…)`(또는 `실패`)에서 `client`면 패널 키, `gateway`면 `DEEPASSIST_LITELLM_KEY`가 거부된 것이다. vLLM 선택 시 패널 저장 키를 쓰려면 클라 v1.2.2+ |
| 문서 DB가 목록에 안 보인다 | 코드 RAG로 만든 DB는 폐기되어 제외된다. 마크다운으로 다시 구축한다 |
