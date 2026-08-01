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
    --model <모델경로/ID> --served-model-name minimax-m2.5 --port 8080
```

DeepAssist는 서빙 모델명을 선언하지 않고 `VLLM_BASE_URL/v1/models`로 읽는다(설정 패널의 모델 목록).

### 2) (외부) LiteLLM — Anthropic ↔ OpenAI 변환, 4000

이 리포는 LiteLLM 설정·기동을 관리하지 않는다. 직접 실행하고, `.env`의 `ANTHROPIC_BASE_URL`이
그 주소를 가리키게 한다. **LiteLLM의 `model_name`과 `.env`의 `DEEPASSIST_MODEL`이 반드시 일치**해야 한다.

### 3) `.env` 설정

```bash
cp .env.sample .env
```

최소 확인 항목 (전체 목록·기본값은 [`.env.sample`](.env.sample), SSOT는 `deepassist/config.py`):

| 변수 | 의미 |
|---|---|
| `ANTHROPIC_BASE_URL` | 외부 LiteLLM 접속 URL (예: `http://localhost:4000`) |
| `ANTHROPIC_AUTH_TOKEN` | LiteLLM 인증 토큰. master_key 미사용이면 `dummy` |
| `DEEPASSIST_MODEL` | **LiteLLM의 `model_name`과 동일해야 함** (예: `minimax-m2.5`) |
| `DEEPASSIST_SMALL_MODEL` | 백그라운드/small 모델. 비우면 `DEEPASSIST_MODEL` 사용 |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` | 로컬/폐쇄망 필수(기본 `1`). 끄면 텔레메트리·자동업데이트가 외부로 나가 실패/행 |
| `VLLM_BASE_URL` | vLLM 주소 — 모델 목록 조회·연결 테스트 전용(실행 경로 아님) |
| `DEEPASSIST_DEFAULT_PROVIDER` | 설정 패널 기본 활성 provider (`vLLM` \| `OpenAI`) |
| `OPENAI_BASE_URL` · `OPENAI_MODEL` · `OPENAI_API_KEY` | OpenAI 백엔드(선택). Key는 webview로 내려가지 않고 서버측 폴백만 |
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
./build_client.sh                   # VSCode 확장(deepassist-vscode/) → .vsix (Node 20+)
```

**테스트 스위트는 아직 없다** — 위 두 문법 검사가 현재 유일한 정적 확인 수단이다.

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
