# DeepAssist

VSCode UI 기반 AI 코딩 에이전트/오케스트레이터. 자체 에이전트 루프를 구현하지 않고
**Claude Agent SDK를 core agent로 감싸며**, 서버는 `query()` 옵션 조립과 클라이언트 흐름 제어만 담당한다.
파일·셸·웹 도구는 서버가 아니라 **사용자 PC의 VSCode 확장이 native 실행**한다(위임).

- 처음 읽는다면: [`docs/reading/`](docs/reading/index.html) — 코드를 실행 순서대로 낭독하는 입문 12편
- 설계 상세: [`docs/design/architecture.md`](docs/design/architecture.md) · 결정 배경: [`docs/adr/`](docs/adr/index.html)
- 기여 규칙·도메인 경계: [`CLAUDE.md`](CLAUDE.md) · [`docs/module-map.md`](docs/module-map.md)
- 구조 온보딩·릴리스 현황: [`memory/onboarding.html`](memory/onboarding.html)
- 문제·원인·교훈 누적: [`memory/trouble_shootings/`](memory/trouble_shootings/)
- 사내 도입·확산: [`docs/design/adoption-strategy.html`](docs/design/adoption-strategy.html) ·
  인증/통계 로드맵: [`docs/design/auth-and-analytics.md`](docs/design/auth-and-analytics.md)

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
  **LiteLLM이 번역 계층으로 필수**다(기각한 대안: [ADR-0001](docs/adr/0001-keep-litellm.html)).
- 설정 패널의 provider 선택은 **요청할 모델명을 바꿀 뿐**, 실행 트래픽은 언제나
  `ANTHROPIC_BASE_URL`(LiteLLM) 한 곳으로 나간다.
- 문서의 `localhost`/`127.0.0.1`은 **모두 서버 호스트 기준**이다 — 클라이언트 PC의 localhost가 아니다.

---

## 서버 설치·실행

### 0) 요구사항

Python 3.10+ / Ubuntu 22.04 기준.

```bash
pip install -r requirements.txt          # 서버 실행 의존성
pip install -r requirements-dev.txt      # (선택) 테스트용
```

RAG(`rag/`)를 쓰지 않으면 `requirements.txt`의 RAG 블록은 생략해도 서버는 뜬다(knowledge 도구가
안내 메시지를 반환한다). 쓴다면 **OpenAI 호환 임베딩 엔드포인트**(`.env EMBEDDING_URL`)가 서버에서
도달 가능해야 하고, 리랭커(`RERANKER_URL`)는 선택이다 — 비우면 리랭킹만 건너뛴다. **API Key는
설정 패널에 저장된 사용자 키(프로바이더 무관 — vLLM을 골라도 OpenAI 칸의 저장 키), 하나도 없으면 게이트웨이 키
`DEEPASSIST_LITELLM_KEY`**다(ADR-0016, 클라 v1.2.2+)
→ [`rag/CLAUDE.md`](rag/CLAUDE.md).

### 1) 외부 vLLM(8080) · LiteLLM(4000)

이 리포는 두 컴포넌트를 관리하지 않는다. **복사해서 쓸 수 있는 LiteLLM 설정 전체 샘플이
[`litellm.config.sample.yaml`](litellm.config.sample.yaml)에 있다** — 기본값 `byok`가 전제하는
`forward_llm_provider_auth_headers: true`와 타임아웃 정합(`request_timeout` =
`DEEPASSIST_TOOL_MAX_TIMEOUT`)이 함께 들어 있다.

**⚠ 이름 체인 — 한 곳만 어긋나도 조용히 실패한다**(배경: [ADR-0004](docs/adr/0004-model-namespace.html)):

```
설정 패널 "LLM 모델"(없으면 .env DEEPASSIST_MODEL)  ==  LiteLLM model_name
                                                      └─ litellm_params.model  ==  vLLM --served-model-name
```

```bash
curl http://localhost:8080/v1/models                                       # vLLM 서빙 이름
curl http://localhost:4000/v1/models -H "Authorization: Bearer $KEY"       # LiteLLM model_name 목록
```

> **⚠ 설정 패널의 "🔌 연결 테스트"는 LiteLLM을 지나지 않는다.** 프로바이더 엔드포인트를 직접
> 찌르므로 **LiteLLM 오설정을 원리적으로 잡을 수 없다** — "연결 테스트는 통과하는데 에이전트만
> 인증 실패"가 이 형태다(실제 사례 2026-08-03 ·
> [`memory/trouble_shootings/core-infra.md`](memory/trouble_shootings/core-infra.md)).
> LiteLLM 쪽 검증 절차는 [ADR-0002](docs/adr/0002-byok-auth-split.html) §검증.

### 2) `.env` 설정

```bash
cp .env.sample .env
```

**전체 목록·기본값·주의사항은 [`.env.sample`](.env.sample)에 있고, 값의 SSOT는
`deepassist/config.py`다.** 최소 확인 항목만:

| 변수 | 의미 |
|---|---|
| `ANTHROPIC_BASE_URL` | 외부 LiteLLM 접속 URL (예: `http://localhost:4000`) |
| `DEEPASSIST_LITELLM_KEY` | LiteLLM 프록시 인증 키. master_key 미사용이면 `dummy` |
| `DEEPASSIST_AUTH_MODE` | `byok`(기본, 사용자 키로 실행·각자 과금) \| `legacy`(서버 키로 실행, 롤백용) |
| `DEEPASSIST_MODEL` | **LiteLLM `model_name`과 동일해야 함**(클라가 모델을 보내지 않을 때의 폴백). ⚠ 하드코딩 기본값 없음 — 비우면 빈 값이 그대로 실행까지 가고 LiteLLM에서 404(로그에 "실행 모델이 비었다" 경고) |
| `OPENAI_BASE_URL` · `OPENAI_MODEL` · `OPENAI_API_KEY` | 설정 패널 **초기 채움값**으로 내려간다. ⚠ Key는 아래 "키 운영" |
| `OPENAI_MODELS` · `VLLM_MODELS` | 설정 패널 "LLM 모델"의 **드롭다운 선택지**(형식: `'["<model_name>", "<model_name>"]'` — ⚠ `.env`는 셸이 `source`하므로 **홑따옴표 필수**). **첫 항목이 기본값**, 비우면 텍스트 입력 → [ADR-0006](docs/adr/0006-env-declared-model-choices.html) |
| `VLLM_BASE_URL` | vLLM 주소 — 모델 목록 조회·연결 테스트 전용(실행 경로 아님) |
| `DEEPASSIST_HOST` · `DEEPASSIST_PORT` | 기본 `0.0.0.0:8000`. 외부 접속을 받으려면 `0.0.0.0` 유지 |
| `DEEPASSIST_LOG_LEVEL` | 기본 `WARNING`. 진단 시 `INFO` / `DEBUG` |
| `DEEPASSIST_TRANSCRIPT_SYNC` · `DEEPASSIST_TRANSCRIPT_LIVE_INTERVAL` · `…_CHUNK_BYTES` · `…_MAX_LINE_BYTES` · `…_RESTORE_MAX_BYTES` · `…_ACK_TIMEOUT` | 세션 기록을 클라 PC로 복제(기본 **켬** — 2026-10-11, `0`이 롤백, 클라 v1.0.32+). 턴 도중 간격(초, 0이면 턴 종료 때만)·조각·줄·복원 상한 · 확인응답 대기 — [설계](docs/design/client-owned-transcript.html) |
| `DEEPASSIST_TRANSCRIPT_RESTORE` · `…_EVICT_TIMEOUT` · `…_AUTO_CONTINUE` | 재접속한 클라가 보존본을 올려 이전 대화를 복원(기본 **켬**, `SYNC`도 켜야 함, 클라 v1.0.33+, SDK 0.2.160+). 대화 목록(클라 v1.0.36+)도 이것으로 이어간다(v1.1.0부터 UI 진입점은 꺼 두었다). 옛 연결 정리 대기(초) · 중단된 턴의 자동 이어가기 허용(운영자 스위치, 기본 켬). ⚠ 같은 `AGENT_CWD`를 쓰는 서버는 하나 |
| `DEEPASSIST_SKILLS_DIR` · `DEEPASSIST_SKILLS` | 운영자 기본 스킬 폴더(빈 값 = 리포 `skills/`, 출고 1개 `karpathy-guidelines`) · 허용 범위(기본 `all` — 목록형·빈 값은 CLI 내장 스킬 노출도 바꾼다). 스킬은 채팅 `/`로 고른 턴에만 `plugins`로 싣는다(ADR-0014, 클라 v1.0.38+) — [운영 가이드](docs/ops/default-skills.html) |
| `DEEPASSIST_SESSION_SKILLS_ROOT` · `DEEPASSIST_USER_SKILL_MAX_BYTES` · `…_MAX_COUNT` | 내 스킬(사용자 PC의 `SKILL.md`를 접속마다 동기화)의 연결 단위 세션 사본 폴더 — **비면 꺼짐(기본)** · SKILL.md 하나의 크기·개수 상한(WS 프레임 안으로 자동 조정). 클라·서버 v1.1.0+. 클라 패널의 "내 스킬" 폴더(사용자 PC 원본)와 다른 서버 폴더이고, 꺼진 이유는 `/api/health`의 `skills.user_skills_off_reason` |
| `DEEPASSIST_SKILL_MARKET_URL` | 사내 스킬 마켓 주소(http/https) — 설정 패널 Skills 제목 아래 `Skill market: <링크>`로 보이고 클릭하면 브라우저로 연다. 비면 줄 없음 · 형식이 틀리면 기동 ERROR와 함께 무시. 클라·서버 v1.2.8+ |
| `DEEPASSIST_WS_MAX_SIZE` | WS 수신 프레임 상한(바이트). uvicorn 기본값 16MB를 명시만 한다 |
| `GTAS_SERVER_URL` | 서버 런타임은 쓰지 않는다 — 확장 빌드에 구워 넣을 기본 접속 주소(아래 "클라이언트 설치") |
| `KNOWLEDGE_BASE_DIR` · `EMBEDDING_URL` · `EMBEDDING_MODEL` · `RERANKER_URL` · `RERANKER_MODEL` · `RAG_HTTP_TIMEOUT` | RAG 전용(SSOT는 `rag/config.py`). 임베딩·리랭커는 OpenAI 호환 엔드포인트, **API Key는 설정 패널의 저장 키, 없으면 `DEEPASSIST_LITELLM_KEY`(게이트웨이 키)** — 별도 노브 없음(ADR-0016) |

### 3) 실행 — 8000

```bash
./start.sh                   # DeepAssist만 기동/정리 (.env 자동 로드)
# 또는
python -m deepassist.main    # 반드시 리포 루트에서 (rag의 절대 import 해석)

curl http://localhost:8000/api/health
```

방화벽/보안그룹에서 **8000 포트가 클라이언트에 열려 있어야** 한다.
⚠ health가 돌려주는 `model`·`anthropic_base_url`은 **서버 `.env` 값**이라 실행 시점의 실효값과
다를 수 있다 — 실효값은 아래 "문제 진단"의 `query 시작` 로그로 본다.

### 4) LLM 프로바이더 · 키 운영

`.env`의 프로바이더 값은 **설정 패널의 초기 채움값**으로 내려간다. 패널에서 입력한 **모델·API
Key가 항상 우선**하고, **엔드포인트는 클라가 바꿀 수 없다**(서버 `.env`가 유일한 출처). 설정은
프로바이더별로 따로 보관되고, 키는 `settings.json`이 아니라 **OS 키체인**에 저장된다 →
[ADR-0005](docs/adr/0005-provider-scoped-settings.html).

**모델 칸을 드롭다운으로 만들려면** `.env`에 그 프로바이더의 선택지를 선언한다. 목록의
**첫 항목이 기본값**이고, 비워 두면 종전대로 텍스트 입력이다 — 목록의 존재 자체가 UI를
정하므로 별도 스위치는 없다. 이름은 **LiteLLM `model_name`**이어야 한다(ADR-0004)
→ [ADR-0006](docs/adr/0006-env-declared-model-choices.html).

```bash
# 이름은 LiteLLM `model_name` 그대로 적는다(리포 밖 config.yaml이 SSOT).
# 배포에 실제로 서빙 중인 이름은 `.env.sample`과 `curl $LITELLM/v1/models`로 확인할 것.
OPENAI_MODELS='["<model_name>", "<model_name>"]'
VLLM_MODELS='["<model_name>"]'
```

> ⚠ **값 전체를 홑따옴표로 감쌀 것.** `start.sh`는 `.env`를 `source`한다 — 따옴표 없는 공백은
> 셸이 단어로 갈라 `<마지막-이름>]: command not found`를 내고 **변수가 통째로 비어** 드롭다운이
> 사라진다. `python -m deepassist.main`(dotenv 직접 로드)에서는 이 증상이 안 나타나
> 기동 방식에 따라 갈린다 → [트러블슈팅](memory/trouble_shootings/core-infra.md).

> **⚠️ `OPENAI_API_KEY`는 다중 사용자 서버에서 반드시 비워 둔다.** 이 값은 접속한 **모든
> 클라이언트의 webview로 전달**되므로, 채워 두면 전원이 서버 소유자의 키로 호출하게 되고 예산이
> 고갈되는 순간 **전원이 에이전트를 쓸 수 없게 된다.** 단독 개발이면 채워도 된다.

> 전송 구간은 아직 평문이다 — `gtas.serverUrl`이 `ws://`이면 키가 매 메시지마다 평문으로
> 네트워크를 건넌다.

프로바이더 추가는 `deepassist/llm/`에 클래스 1개 + `registry.py`에 한 줄이면 되고, UI는 서버가
내려주는 `capabilities`로 입력란을 그리므로 **확장 재배포가 필요 없다**
→ [ADR-0003](docs/adr/0003-provider-abstraction.html).

---

## 클라이언트(VSCode 확장) 설치

```bash
./build_client.sh                                   # Node.js 20 LTS+ → vsix + dist/client 게시
code --install-extension deepassist-vscode/<파일>.vsix
```

**두 번째부터는 자동이다** — 서버에 게시하면 사용자에게 업데이트 알림이 간다(→ 아래).

```jsonc
"gtas.serverUrl": "ws://<서버-IP>:8000"   // localhost 아님 — 서버 IP
```

- **기본 접속 주소는 `.env`의 `GTAS_SERVER_URL`을 `build_client.sh`가 vsix에 구워 넣은 값**이다.
  확장 소스에 IP를 하드코딩하지 말 것 — **배포 서버가 바뀌면 이 값을 고치고 다시 빌드**한다.
  우선순위: `gtas.serverUrl` > 클라 환경변수 `GTAS_SERVER_URL` > 빌드 주입값.
- 명령/뷰/설정 ID는 `gtas.*`로 남아 있다.
- 설치 후 webview 캐시 때문에 **Reload Window**가 필요할 수 있다.
- `build_client.sh`는 버전을 올리지 않는다. 확장을 수정했으면 `deepassist-vscode/package.json`의
  `version`을 직접 올려야 재설치가 업데이트로 인식된다.

### 확장 업데이트 배포 (자동 알림)

폐쇄망이라 마켓플레이스가 없지만, **모든 클라이언트가 이미 이 서버에 붙어 있다.** 그래서
배포 채널을 서버 자신으로 둔다 → [ADR-0008](docs/adr/0008-server-hosted-client-update.html).
릴리스 전 실기능 점검은
[체크리스트](docs/ops/client-update-test.html)를 따른다(확장 호스트가 있어야 확인되는 부분).

```bash
./build_client.sh --notes "무엇이 바뀌었는지 한 줄"   # 빌드 + 게시(기본 동작)
curl -s http://localhost:8000/api/client/latest      # 게시 확인 (서버 재기동 불필요)
```

**게시는 빌드의 일부다** — 옵션 없이 실행해도 자동 업데이트 구조가 만들어진다.
⚠ 그 서버에 접속 중인 **전원**이 다음 접속 때 알림을 받으므로, 빌드만 하려면 `--no-publish`.

#### vsix는 어디에 두나

**손으로 복사하지 말 것** — `latest.json`(버전·sha256·크기)이 vsix와 정확히 맞지 않으면 서버가
그 배포본을 **아예 무시한다**(무시한 이유는 서버 로그에 warning으로 남는다). `build_client.sh`가
복사·매니페스트 생성·이전 vsix 정리를 한 번에 한다.

```
dist/client/                      ← build_client.sh가 만든다 (DEEPASSIST_CLIENT_DIST_DIR)
├── deepassist-<ver>.vsix         ← /api/client/download 가 내보내는 실체 (한 개만 둔다)
└── latest.json                   ← 서버가 먼저 읽는 매니페스트

deepassist-vscode/*.vsix          ← 패키징 원본. 서버는 보지 않는다(쌓이면 지워도 됨)
```

**빌드 머신과 서버가 다르면** 둘 중 하나로 맞춘다. `.env`가 있는 머신에서 빌드해야 서버 주소가
구워지므로 보통은 서버에서 빌드한다.

```bash
# ① 게시 위치를 서버 경로로 지정 (마운트되어 있을 때)
PUBLISH_DIR=/srv/deepassist/dist/client ./build_client.sh

# ② 두 파일을 함께 옮긴다 — vsix만 옮기면 매니페스트가 어긋나 무시된다
scp dist/client/deepassist-<ver>.vsix  <서버>:/srv/deepassist/dist/client/   # vsix 먼저
scp dist/client/latest.json           <서버>:/srv/deepassist/dist/client/   # 매니페스트 나중
```

②의 순서를 지킬 것 — 매니페스트가 먼저 도착하면 잠깐 동안 **없는 파일을 가리키고**, 그 사이
접속한 사용자에게는 알림이 나가지 않는다(서버가 걸러낸다).

게시 위치는 `.env`의 `DEEPASSIST_CLIENT_DIST_DIR`가 유일한 기준이고, 서버 재기동은 필요 없다
(요청마다 읽는다). `curl`이 404면 **서버가 그 디렉토리를 못 읽고 있는 것**이다.

#### 사용자 쪽 동작

- 사용자는 **다음 접속(재연결) 때** 알림을 받는다 — `session_init`에 최신 버전이 실려 온다.
  `지금 업데이트`를 누르면 확장이 직접 내려받아 **sha256·크기를 검증하고 설치**한 뒤 창 리로드를
  제안한다. 클릭 두 번이면 끝이고, `code` CLI도 관리자 권한도 필요 없다.
- **턴이 도는 중이면 리로드를 제안하지 않는다**(끊기면 그 턴이 취소된다 — ADR-0007). 설치는
  이미 끝난 상태이고, 턴이 끝나거나 재접속할 때 다시 묻는다.
- 설치는 **내장 명령 → `code` CLI → 수동** 순으로 시도한다. ⚠ 폐쇄망에서는 내장 명령이 확장
  갤러리에 붙어 `No Servers`로 실패하므로(2026-08-27 실사고) **CLI 폴백이 사실상의 정상 경로**다.
- 셋 다 실패하면 **받아 둔 파일을 남기고** 양쪽 사유와 함께 수동 경로(`Install from VSIX...` ·
  설치 명령 복사)를 연다.
- 동작은 클라 설정 **`gtas.autoUpdate`** 하나로 고른다 — `prompt`(기본, 묻고 설치) ·
  `auto`(묻지 않고 설치, 리로드만 제안) · `off`. ⚠ `off`여도 **서버가 요구하는 최소 버전보다
  낮으면 알린다**(`latest.json`의 `min_version`은 `PUBLISH_MIN_VERSION`으로 넣는다).
- **누가 몇 버전으로 붙어 있나**는 서버 로그에 남는다(`workspace_metadata.client_version`).
  전수 파악은 `DEEPASSIST_LOG_LEVEL=INFO`, 기본 레벨에서는 **최소 요구 미달만 WARNING**으로 뜬다.
- ⚠ **`package.json`의 `version`을 올리지 않으면 아무에게도 알림이 가지 않는다.** VSCode도
  같은 버전 vsix를 업데이트로 보지 않는다.

---

## 동작 방식 요약

| 계층 | 실행 위치 | 내용 |
|---|---|---|
| 에이전트 루프 | 서버 (Agent SDK) | 계획·도구 선택·서브에이전트 스폰은 전적으로 SDK/모델이 결정 |
| 워크스페이스 도구 | **클라이언트 PC** | `bash` `read` `write` `edit` `glob` `grep` — SDK 내장 동종 도구는 끄고(`disallowed_tools`) 위임 MCP로 대체 |
| 웹 도구 | **클라이언트 PC** | `web_search` `web_fetch` — 모든 웹 egress는 서버(폐쇄망)가 아닌 클라에서 |
| 지식(문서 RAG) | 서버 | `mcp__knowledge__rag_search` — 마크다운 벡터 DB를 서버가 직접 검색. 코드 RAG는 폐기 |
| 스킬 | 서버 | 채팅 `/`로 고른 턴에만 SDK `plugins`로 싣는다(ADR-0014). 운영자 기본 스킬(서버 폴더) + 내 스킬(PC 원본 → 연결 단위 서버 사본) |
| 세션 기록 | 서버 → **클라이언트 PC** | CLI 기록을 클라로 복제·보존하고 재접속·재시작 때 복원해 이어간다(기본 켬) — [설계](docs/design/client-owned-transcript.html) |

첨부 파일·폴더의 실제 내용도 **클라이언트에만 존재**한다. 서버는 경로를 불투명 라벨로만 들고 있으므로,
에이전트는 첨부 경로를 서버 로컬로 열지 않고 반드시 위임 도구로 읽고 편집한다.

---

## 개발

```bash
cp .env.sample .env                 # 최초 1회
pip install -r requirements.txt
./start.sh                          # DeepAssist(8000)만 기동/정리
curl http://localhost:8000/api/health   # 설정값 + load(현재/최고 동시 접속·턴)

python -m compileall -q deepassist rag              # 문법 검사 (하위 폴더 전부)
bash -n start.sh build_client.sh                    # 스크립트 문법 검사
pip install -r requirements-dev.txt && python -m pytest tests/ -q   # 테스트 (리포 루트에서)
python3.11 -m venv ~/venv-vllm && ~/venv-vllm/bin/pip install -r requirements-vllm.txt   # 권장 vLLM (별도 venv)
# ⚠ SDK(requirements.txt 고정 버전)가 **설치된** 환경에서도 돌릴 것 — SDK 버전으로 켜지는 경로(추가 지시 등)는
#   SDK 없는 박스에서 타지 않는다(2026-10-23: SDK 없는 박스에서 통과한 커밋이 설치 환경에서 15건 실패).
./build_client.sh                   # VSCode 확장 → .vsix + dist/client 게시 (Node 20+)
./build_client.sh --no-publish      # 게시 없이 vsix만 (배포 디렉토리를 건드리지 않는다)
# ⚠ .env에 GTAS_SERVER_URL이 없으면 게시를 거부한다 — 주소가 안 구워진 vsix는 받는 사람이
#   설정을 직접 넣기 전까지 아무 서버에도 붙지 못하는데, 빌드는 멀쩡히 성공하기 때문이다.
#   사용자가 주소를 직접 넣는 배포라면 --allow-no-url 로 강행한다.
cd deepassist-vscode && npm test    # 클라 테스트 (node --test · jsdom)
```

**테스트는 부분 커버리지다** — 네트워크·LiteLLM·SDK 없이 도는 **순수 계약**만 덮는다
(`conftest.py`가 `fastapi`·`claude_agent_sdk`를 스텁으로 통과시킨다). 바꿔 말해 **WS 동작·SDK
계약·다중 클라 문제는 이 테스트로 잡히지 않는다** — 문법 검사와 실측 하네스가 유일한 확인
수단이다. 클라이언트에는 webview 렌더·순수 모듈에 한해 `npm test`(node --test · jsdom)가 있고,
WS 경로·확장 호스트 동작은 덮지 않는다.

- 값·계약은 SSOT 한 곳에 둔다: 환경변수는 `deepassist/config.py`, 와이어 계약은 `deepassist/protocol.py`,
  도구 목록은 `deepassist/tools/registry.py`.
- 한 곳을 바꾸면 [`CLAUDE.md`](CLAUDE.md)의 **"변경 시 확산(ripple)"** 표에서 함께 고칠 곳을 전개한다.
- 작업 전 해당 도메인의 [`memory/trouble_shootings/`](memory/trouble_shootings/)를 먼저 훑는다.

---

## 문제 진단

로그를 읽는 법(턴 종료 요약 등)은 [`docs/observability/`](docs/observability/turn-summary-barren.html).

| 증상 | 확인 |
|---|---|
| 응답 없음 / 모델 오류 | **먼저 `DEEPASSIST_LOG_LEVEL=INFO`.** 매 턴 남는 `query 시작 —` 줄이 "에이전트가 실제로 어디로 나갔는가"의 유일한 관측 지점이다(자격증명은 마스킹) |
| 턴이 쓰다 말고 멈추고 이후 입력이 무반응 | 로그에서 `maximum buffer size`(=`sdk_stream_broken`) 또는 `실행 중 세션에 새 요청이 들어옴 — … N초째`를 찾는다. 전자는 SDK↔CLI **스트림 파손**(그 턴은 회복 불가 — **새 대화**로 시작), 후자는 앞 턴이 멈춰 다음 입력을 막고 있다는 뜻. 판정 절차: [`docs/observability/sdk-stream-broken.html`](docs/observability/sdk-stream-broken.html) |
| 위임 도구 실패 | `DEEPASSIST_BRIDGE_DIAG=1` **+ `DEEPASSIST_LOG_LEVEL=INFO`**(진단 로그가 INFO라 기본 WARNING에서는 켜도 안 보인다) |
| `알 수 없는 도구`로 도구 실패 | 코드가 아니라 **배포 불일치** — 설치된 확장이 구버전이다. `./build_client.sh` 후 재설치 |
| 설정 패널 값이 반영 안 됨 / 키를 넣어도 `API Key가 없습니다` | VSCode는 **문법 오류가 있는 `settings.json`에 쓰기를 전부 거부**한다(실제 사례 2026-08-11). 경위·판별 순서: [`memory/trouble_shootings/vscode-client.md`](memory/trouble_shootings/vscode-client.md) |
| 연결 테스트는 통과하는데 에이전트만 인증 실패 | LiteLLM 설정 문제일 확률이 높다(위 §1의 경고) |
| 도구 타임아웃 | `DEEPASSIST_TOOL_TIMEOUT`(기본 300s, heartbeat로 연장) / `DEEPASSIST_TOOL_MAX_TIMEOUT`(절대 상한 1800s) |
| 여러 명이 붙으면 전체가 느려지거나 함께 멈춘다 | 서버는 **워크스테이션 1대·단일 이벤트 루프**라 한 세션이 루프를 막으면 전원이 멈춘다. `curl .../api/health`의 `load`로 현재/최고 동시 접속·턴을 본다(⚠ **관측만 한다 — 동시 실행 상한은 아직 없다**). 루프 정체는 `이벤트 루프 정체` 경고로도 남는다 |
| RAG 도구가 안내 메시지만 반환 | RAG 의존성 미설치 · `KNOWLEDGE_BASE_DIR` 비어 있음 · **임베딩 401/403** — 서버 로그 `knowledge.search_knowledge 오류(키 출처=…)`를 본다: `client`면 설정 패널 키, `gateway`면 `.env DEEPASSIST_LITELLM_KEY`(비면 `dummy`)가 거부된 것. 임베딩 단계 실패는 `EMBEDDING_URL` 도달 여부 확인. ⚠ 2026-10-23 이전 서버는 패널 키를 무시하고 게이트웨이 키만 썼다(ADR-0012) — 서버 갱신으로 해소(ADR-0016). vLLM 선택 시 저장 키를 쓰려면 클라 v1.2.2+ |
| 문서 DB가 목록에 안 보임 | 코드 RAG로 구축된 DB는 폐기되어 제외된다. 마크다운으로 재구축 필요 |
