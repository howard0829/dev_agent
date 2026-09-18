# 개발 실적 보고서 2025-12 ~ 2026-09 (GitHub 커밋 기준)

> **작성일** 2026-09-17 · **기준** GitHub `howard0829` 계정의 리포지토리 중 **개발 계보 4개**(dev_agent_v1 → dev_agent_deepAssist → dev_agent_client → dev_agent), 모든 브랜치의 커밋을 **한국시간(KST)** 으로 환산 · **집계 도구** `git log --date=format-local`, `--numstat`(TZ=Asia/Seoul)
> **한 줄 요약** — 2026-04-01부터 09-17까지 **683 커밋, 약 21.1만 줄 추가 / 4.9만 줄 삭제, 활동일 88일**. Streamlit 단일 앱(dev_agent_v1)에서 출발해 자체 에이전트 루프(dev_agent_deepAssist) → 서버·VSCode 확장 분리(dev_agent_client, G-TAS) → Claude Agent SDK 오케스트레이터(dev_agent, DeepAssist v1.0.0 정식 릴리스)까지 **4세대**를 거쳐 다중 사용자 사내 배포 상태에 도달했다.

## 0. 한눈에 보기

| 항목 | 내용 |
|---|---|
| 기간 중 커밋이 있는 달 | 2026-04 ~ 2026-09 (6개월). **2025-12 ~ 2026-03은 GitHub 커밋 없음** — 첫 리포(dev_agent_v1)가 2026-04-01에 생성됐고, v1 초기 커밋(5,375줄)은 이미 동작하는 플랫폼의 일괄 업로드다 |
| 계보 | dev_agent_v1 → dev_agent_deepAssist → dev_agent_client(G-TAS) → **dev_agent(DeepAssist)** — 하나의 프로젝트가 네 번 설계를 바꾼 것(§2) |
| 현행 제품 | **DeepAssist** — Ubuntu 서버 1대(FastAPI/WebSocket + Claude Agent SDK + LiteLLM 게이트웨이) + Windows/Linux VSCode 확장. v1.0.0(08-27) → 클라 vsix 1.0.27(09-04). 다중 사용자 동시 접속 · 사내망 프록시/CA · 자동 업데이트 · 접속 신원 계측 |
| 테스트 | 서버 pytest 0 → **524건**, 클라 node --test 0 → **168건**(dev_agent, 09-17 기준) |

## 1. 범위와 방법

- **대상**: `gh repo list howard0829` 결과 11개 리포 중 **개발 계보 4개**. 로컬에 있는 2개(dev_agent · dev_agent_client)는 그대로, 나머지 2개(dev_agent_deepAssist · dev_agent_v1)는 클론해 집계했다. `gh api search/commits`로 계정 밖 리포 기여를 확인했으나 자기 리포 외 결과는 없었다.
- **제외**: 개인 연구(quant_research · quant_trade), RAG 보조 도구(code_RAG · gen_comment · dev_parser), 교육 자료(edu), 조직 포털(agent_dashboard) 7개 리포는 실적 범위에서 제외했다(합계 33 커밋). 단 deepAssist 안에서 이루어진 code_RAG **포팅** 작업은 deepAssist의 실적이므로 포함한다.
- **문서 갱신 제외**: 설계·운영·온보딩 문서, ADR 본문 작성, 리포트 등 문서만 바꾼 커밋은 월별·모듈별 내역에서 뺐다. 다만 **설계 결정 자체**(§5)와 테스트·인프라 작업은 남겼다.
- **기간 해석**: 요청 범위는 2025-12 ~ 2026-09-17이나, 실제 커밋은 2026-04-01 이후에만 존재한다. 그 이전 작업은 GitHub에 남아 있지 않으므로 이 보고서는 다루지 않는다(v1 초기 커밋에 포함된 기능은 §4.4에 "초기 커밋 포함 기능"으로 별도 표기).
- **집계 단위**: 커밋 수는 HEAD 브랜치 기준(모든 리포에서 브랜치 = main 하나). 줄 수는 `--numstat` 합산이라 이식·삭제 커밋(예: 확장 동봉 +10,496, 코드 RAG 폐기 −3,965)이 포함된다. 부록의 리포별 상세는 `--shortstat` 합산이라 소폭 차이가 있다.
- **분류 기준**: 각 커밋의 제목·본문(`증상/원인/수정/검증`)을 읽어 "무엇을 구현·개선했는가"로 묶었다. 해시(7자리)는 해당 리포에서 `git show <hash>`로 추적 가능하다.

## 2. 하나의 프로젝트, 네 번의 설계 전환

네 리포는 별개 프로젝트가 아니라 **같은 목표(사내 개발자용 AI 코딩 에이전트)를 향한 한 줄기 연장선**이다. 각 세대는 이전 세대를 포크하거나 코드를 그대로 이식해 출발했고, 그 시점의 제약(로컬 모델의 도구 호출 품질 · 사용자 파일이 어디 있는가 · 다중 사용자 · 자체 루프 유지 비용)에 부딪힐 때마다 **설계 구조만 바꾸고 자산은 가져갔다**. 그 결과가 현재의 DeepAssist v1.0이다.

```
 v1 ─────────► deepAssist ─────────► G-TAS (client) ─────────► DeepAssist (dev_agent)
 4/1~4/3        4/3~4/24              4/25~7/16                  7/21~ (현행)
 Streamlit      Streamlit             VSCode 확장 + WS 서버       VSCode 확장 + WS 서버
 SDK+프록시     자체 루프(DirectAgent) 자체 루프(단일 유연 루프)     Claude Agent SDK 오케스트레이션
 서버 FS        서버 FS               Filesystem-on-Client       위임형 MCP 도구(클라 native 실행)
                                                                 LiteLLM 게이트웨이 · BYOK · 다중 사용자
   │ 같은 날 포크   │ 엔진 9,300줄 이식     │ 확장 코드·위임 아키텍처·프로토콜 재사용
```

### 2.1 세대별 전환 — 무엇이 문제였고, 무엇을 바꿨고, 무엇을 가져갔나

| 세대 | 형태 | 그 세대가 부딪힌 한계 | 다음 세대에서 바꾼 것 | 다음 세대로 가져간 것 |
|---|---|---|---|---|
| **① dev_agent_v1** (4/1~4/3, 14 커밋) | Streamlit 멀티앱 + **Claude Agent SDK** + claude-code-proxy/LiteLLM 프록시. `rag/` 패키지·IP별 워크스페이스 파일 서버 | 로컬 모델(Ollama·vLLM)이 프록시 경유 SDK에서 tool calling이 불안정(`f9e042f`, `ac85c56`). 마지막 커밋이 이미 "프록시 없는 직접 연결"(`c9ddce6`)이었다 | SDK·프록시를 걷어내고 LLM API를 **직접 호출하는 자체 루프**로 전면 전환(같은 날 포크, `5390283`) | 멀티앱 UI(`apps/`·`core/`), `rag/` 패키지(MarkdownRAG 심볼 그대로), `config.py` SSOT, 파일 서버·MCP |
| **② dev_agent_deepAssist** (4/3~4/24, 152 커밋) | 자체 **DirectAgent** 루프 · 9종 의도 분류 · Coordinator/Dynamic Coordinator · 4단계 도구 호출 파싱 · Reranker RAG · code_RAG 포팅 | 서버가 사용자 파일을 직접 소유(업로드 워크스페이스) → 실제 개발 환경(로컬 IDE·리포)과 단절, Streamlit의 스레드·새로고침·다중 사용자 한계(`66fa4b9`, `c8910aa`), 3주 만에 도입한 정책·체크포인트를 부채로 되걷음(`97629ba`, `6bab0fa`) | **클라이언트-서버 분리** 설계 보고서(`849a520`) → 서버는 Agent+RAG, 클라이언트(VSCode)는 파일·셸·UI | 에이전트 엔진 9,300줄 이식(`agent/`·`tools/`·`rag/` 그대로, `phase_pipelines.py` 1,414줄 일치), G-TAS 브랜드, `.claude/rules` 규칙 체계 |
| **③ dev_agent_client, G-TAS** (4/25~7/16, 286 커밋) | FastAPI/WebSocket 서버 + **VSCode 확장** + `shared/protocol`. **Filesystem-on-Client**(파일·셸·LSP를 클라 OS에서 native 실행), 멀티 OS, Plan Mode 승인·Sub-agent·Scratch·LSP verifier, 로컬 모델 5종 적응, 단일 유연 루프, 분해-완주·완주 오케스트레이터 | 자체 루프는 모델이 바뀔 때마다(Gemma → Qwen → GLM → MiniMax) 파서·온도·루프 정책을 다시 써야 했고, 대규모 구현을 완주시키려 오케스트레이터 계층(백로그·창 드레인·크로스런 재개)이 계속 두꺼워졌다. 단일 사용자 로컬 모델 전제(`897caba`)로는 사내 다중 사용자 배포가 어려웠다 | 에이전트 루프·도구 실행 결정·서브에이전트를 **Claude Agent SDK에 맡기고**, DeepAssist는 ① `query()` 옵션 조립 ② 클라 흐름 제어만 담당(7/21 설계안 `136c5b8`). 모델 번역은 리포 밖 LiteLLM(ADR-0001) | **VSCode 확장 코드 전체**(`g-tas-vscode` → `deepassist-vscode`), 위임 도구 아키텍처(내장 도구를 끄고 클라 위임), 프로토콜 필드명, 멀티 OS 불변식, 재연결·heartbeat 개념, `rag/` |
| **④ dev_agent, DeepAssist** (7/21~, 231 커밋) | **Claude Agent SDK 오케스트레이터** · asyncio.Future 위임 브리지 · 위임형 MCP 도구 + 웹 도구 · LiteLLM 게이트웨이 · BYOK · capabilities 프로바이더 · 다중 사용자 불변식 · 확장 자동 업데이트 · 접속 신원 계측 · v1.0.0 | (현행) 남은 과제는 ADR-0009~0011: 컨텍스트 창 파생, 위임 도구 범위 인자, 브라우저 UI + 로컬 데몬 웹 클라이언트 | — | — |

### 2.2 세대를 관통해 누적된 자산

| 관심사 | ① v1 | ② deepAssist | ③ G-TAS | ④ DeepAssist (현행) |
|---|---|---|---|---|
| 에이전트 루프 | Claude Agent SDK + 프록시 | 자체 DirectAgent · 의도 분류 · Coordinator | 자체 루프 → 단일 유연 루프 · 분해-완주 오케스트레이터 | **Claude Agent SDK**(중복 제어 금지, 옵션으로만 유도) |
| 워크스페이스 도구 | SDK 내장(서버 FS) | 서버 FS 직접 | HybridToolExecutor → **Filesystem-on-Client** | SDK 내장 끄고 **위임형 MCP 도구**(registry SSOT) + web_search/fetch |
| 서버↔클라 통신 | Streamlit 단일 프로세스 | 〃 | WebSocket + `SyncAsyncBridge`(threading.Event) · 프로토콜 15종+ | WebSocket + **asyncio.Future 브리지** · keepalive 3계층 · `tool_cancel` · 신원 헤더 |
| LLM 연결 | LiteLLM/claude-code-proxy | Ollama/vLLM/OpenAI 직접(ChatOpenAI) | 서버 직접 호출, `.env` 단일 출처, 스트리밍 | SDK → **LiteLLM 게이트웨이(리포 밖)** · BYOK 헤더 분리 · capabilities 기반 프로바이더 |
| 로컬 모델 적응 | Ollama tool calling 안정화 | 4단계 텍스트 파싱·JSON 복구 | Qwen/GLM/MiniMax 파서·온도·reasoning 병합 | LiteLLM이 흡수(서버는 Anthropic 포맷만) |
| RAG | FAISS+BM25 마크다운/코드 | + Reranker·pinned·code_RAG 그래프 | 코드 RAG 3종 비활성 | **마크다운 전용**, 임베딩/리랭커 원격, 게이트웨이 키 |
| 다중 사용자 | IP별 워크스페이스 | 〃 | 세션 풀 200 | 이벤트 루프 비차단·연결 단위 상태·자기 것만 회수 불변식 · BYOK · ServerLoad |
| 클라이언트 UI | Streamlit | Streamlit 진행 UI 6종 | **VSCode 확장 g-tas-vscode** | 재사용 → deepassist-vscode · 자동 업데이트 · 오류 카드 |
| 서브에이전트 | — | — | Sub-agent Task(depth 1) | SDK Agent + 스폰/회수 한 세트 승인 · `task_notification` 대기 |
| 테스트 | pytest 5종 | 67케이스 | 30여 파일 | pytest 524 · node --test 168 · 계약 고정 테스트 |

**에이전트 코어의 왕복.** v1(SDK + 프록시) → ②③(자체 루프, 프록시 없음, 로컬 모델 전제) → ④(다시 SDK, 번역 계층은 리포 밖 LiteLLM). 자체 루프 기간(4/3~7/16)에 만든 의도 분류·Phase 파이프라인·도구 호출 파서·분해-완주 오케스트레이터는 ④에서 SDK에 위임되어 사라졌지만, 그 기간에 확립된 **"서버는 사용자 파일을 만지지 않는다 · 경로는 불투명 라벨 · 클라 계약 변경은 version 상향"** 같은 불변식과 **위임 도구·WebSocket 브리지·VSCode 확장·문서 RAG**가 현행 제품의 뼈대다. 포크 시각·동일 심볼·줄 수 일치 등 계보 근거는 부록 C "리포 간 계보"에 있다.

## 3. 월별 개선 내역

### 2025-12 ~ 2026-03 — GitHub 커밋 없음
이 기간에 생성·푸시된 리포지토리가 없다. 4월 1일의 dev_agent_v1 초기 커밋(13파일 5,375줄: SDK 코어·MCP 4도구·FAISS+BM25 마크다운/코드 RAG·IP별 워크스페이스 파일 서버)이 그 이전 작업의 결과물로 보이지만, 커밋 이력이 없으므로 시기를 특정하지 않는다.

### 2026-04 (210 커밋 · 21 활동일 · dev_agent_v1 14 + dev_agent_deepAssist 152 + dev_agent_client 44) — 플랫폼 4세대 중 3세대를 통과
**핵심 성과 한 줄**: Streamlit 단일 앱을 자체 에이전트 루프 플랫폼으로 재작성하고, 3주 만에 서버-클라이언트 분리 설계를 거쳐 VSCode 확장 클라이언트(Filesystem-on-Client)까지 도달했다.

- 신규 기능
  - [dev_agent_v1 · 4/1~4/3] 멀티 앱 아키텍처(`apps/` 레지스트리 + `core/` 공유 UI), claude-code-proxy + vLLM Guided Decoding 백엔드, 1,907줄 `rag.py`를 `rag/` 패키지로 분리, `config.py` 중앙화·TypedDict·pytest, 프록시 없는 `OpenAIDirectStrategy`, 실시간 진행 스트리밍·미완료 Task 재프롬프트 (`645713e`, `dd5fc40`, `e5803ce`, `c9ddce6`, `fdd1676`)
  - [dev_agent_deepAssist 1주차 · 4/3~4/9] SDK·프록시를 걷어낸 **DirectAgent 루프**(43파일 6,340줄), 4-Phase Coordinator(Research→Synthesis→Implementation→Verification), **9종 의도 분류**(규칙 ~270 키워드 + LLM fallback), 복합 의도 Dynamic Coordinator, 실시간 진행 UI 6종, Cross-encoder Reranker·pinned·자동 선행 검색 RAG, 도구 호출 JSON 3단계 파싱, IP 기반 워크스페이스 격리 (`5390283`, `7ae90f0`, `c5d3aaf`, `fc9cfbd`, `7755e91`, `e733abb`, `cdf6f5a`)
  - [deepAssist 2주차 · 4/10~4/16] **code_RAG 포팅**(tree-sitter AST 청킹·그래프 스토어·LookupSymbol/FileOutline/CallGraph·MCP 8도구), 에이전트 Mixin 4분할 + 멀티모델 라우팅·체크포인트·자기 테스트 루프, LLM 호출 최적화(병렬 도구 호출·의도별 검증 정책·3-Phase), JSON 파싱 실패 시 재출력 요청 (`ba4ba3e`, `939f3ad`, `2b066e8`, `26ac7a9`)
  - [deepAssist 3주차 · 4/17~4/24] 멀티턴 하이브리드 히스토리(최근 3턴 원문 + 8턴 이상 요약), Phase 계층 진행 UI, 프로바이더 visible/enabled 레지스트리, Ollama/vLLM 실행 스크립트, **클라이언트-서버 분리 설계 보고서 1,320줄** (`d68ea92`, `33f0af4`, `a1ec129`, `c04a684`, `849a520`)
  - [dev_agent_client · 4/25~4/30] `shared/`(프로토콜 15종) + `g_tas_server/`(FastAPI+WS, SyncAsyncBridge, 에이전트 9,300줄 이식) + `g-tas-vscode/`(WS 클라·도구 실행기·채팅 webview) 3-패키지; esbuild 단일 번들; Progress UI 8종·앱 스위처·마크다운 렌더·설정 패널; 활성 파일/스니펫 첨부; 2단계 자동 재연결; HybridToolExecutor(`execute=None`이면 클라 위임) + LSP 도구 7종; 슬라이스 단위 리뷰 파이프라인; **Phase 5 Filesystem-on-Client**(Read/Write/Edit/Glob/Grep/Bash 전부 클라 위임, 셸 자동 감지, 재앙 명령만 차단) (`dbfee0a`, `0bf3a68`, `b5b9761`, `0e257e9`, `25d40aa`, `dd4c9ae`, `df7acfa`, `7c86938`)
- 수정·개선
  - [deepAssist] 로컬 모델(Gemma 4·Qwen3) tool_calls 파싱 견고화(빈 이름 필터·raw_decode·잘림 감지·별칭 27개), 스레드 안전(Streamlit NoSessionContext), 검증 루프 조기 종료·stuck 태스크 개별 처리, Edit 파라미터명 불일치 근본 수정 (`48c64cc`, `ae64652`, `66fa4b9`, `a074250`, `593971b`)
  - [deepAssist 3주차 부채 제거] 체크포인트(−303)·Bash 3-Tier 정책(−552)·도구 허용 3테이블·`_verify_and_fix` 재시도·규칙 기반 분류(−336)·Verification Phase 폐기, 복합 의도 메시지 흐름 14개 이슈 일괄 수정 (`97629ba`, `6bab0fa`, `88443ec`, `a36161e`, `ea37e53`, `3793ccd`)
  - [dev_agent_client] handler `run_in_executor` 제거로 수신 루프 차단 해소, 경로 검증 `startsWith` 우회 취약점, TS strict 빌드 (`4a162ce`, `106f3aa`, `de2110a`)
- 인프라·테스트
  - [client] Phase 1 통신 시뮬레이션 테스트 29건 (`72ba38b`); [deepAssist] 모듈 분리·화이트리스트 테스트 67케이스 (`57e9814`); start.sh·build_client.sh·Node 20 체크·esbuild 번들 (`8603f32`, `0bf3a68`)

### 2026-05 (95 커밋 · 13 활동일 · dev_agent_client) — 에이전트 기능 확장 스프린트와 약모델 견고화
**핵심 성과 한 줄**: 멀티 OS 회귀를 정리한 뒤 Sprint 1~5로 MultiEdit·Diff·Plan Mode 승인·Hooks·Sub-agent·Scratch·병렬 디스패치·LSP verifier를 넣고, Qwen3.6-27B의 도구 호출 파싱을 회복시켰으며, LLM 설정을 서버 `.env` 단일 출처로 중앙화했다.

- 신규 기능
  - [대용량 리뷰·Survey] 슬라이스 한도·페이지네이션·Triage 가중·Diagnostics prescan; 폴더 전체 README-style 브리핑 파이프라인(디렉토리 트리·Mermaid 의존성 그래프) (`9cc3f62`, `f9abb79`, `16cf8f8`)
  - [멀티 클라이언트 100명] session_id 재사용 버그 수정, `GTAS_MAX_SESSIONS`·전용 ThreadPoolExecutor 200 (`e9a595d`)
  - [Sprint 1] 도구별 위임 타임아웃, 시스템 프롬프트 고정 prefix/동적 분리(vLLM prefix cache), `MultiEdit`, 도구 결과 unified diff → webview 인라인 diff, **Plan Mode 승인 게이트**(`APPROVAL_REQUEST/RESPONSE`) (`e5c2b6f`, `a2ec4da`, `037d6a5`)
  - [Sprint 2] Write/Edit 후 GetDiagnostics 자동 검증 → critical 시 자가수정, FindingsStore SQLite, plan 요약, post_tool_use Hooks, `USER_REJECT_CHANGE` 되돌리기, **Sub-agent `Task` 도구**(explore/research/verify) (`a73fb98`, `afcd048`, `f0b0488`)
  - [Sprint 3~5] read-only 도구 병렬 디스패치, `phase_enter/exit` JSON 메시지 + 장시간 도구 heartbeat(`tool_progress`), **Scratch 스토어**(큰 도구 결과를 컨텍스트 밖에 저장, ScratchRead/ScratchGrep) (`9e42157`, `6f3a620`, `aaa7b8b`, `dc448e8`)
  - [LLM 설정 중앙화] chat 모드도 서버가 호출, 연결 테스트·모델 조회 서버 경유, URL/모델 UI 숨김 → `.env` 단일 출처; Phase별 temperature 5그룹; provider별 도구 호출 strategy 분리 + per-tool 스키마 (`5aa1c92`, `23ad0f6`, `3c84144`)
  - [장비 코딩 컨벤션] 장비 ID 토큰 감지 → 컨벤션 문서 전문 결정론 주입(RAG 빌드안 폐기) (`f5b38c0`, `24cd420`)
  - [UI] 새 대화 버튼(`SESSION_RESET`), 답변 복사(markdown+HTML), 패널 접기, UI 로그를 jsonl로 영속 (`8dcaa5e`, `7910410`, `3d43fd1`)
- 수정·개선
  - 멀티 OS 회귀 일괄(Windows basename·캐시 키·EPERM 재시도+WorkspaceEdit 폴백·CRLF EOL 정규화) (`694073a`, `d33dac1`, `8d92b5a`)
  - Plan Mode 승인 카드 무음 자동 승인 2건(webview `window.prompt` 미지원·bridge id 매칭) (`a573608`, `01d70ba`); 승인된 plan을 Task seed로 전달해 도구 0건 종료 차단 (`e2087e6`)
  - **Qwen3.6-27B 도구 호출 파싱 회복**: Phase 0.5/1.5/0.6/0.7 파서, 실패 카테고리별 reformat hint, 토큰 자동 상향(16K→128K), vLLM stop sequence; 회귀 난 alias 정규화는 revert (`8dae70f`, `f94d680`, `ed07770`, `ba71cb2`→`172fc74`)
  - RAG 한글 조사 인접 요구사항 ID 매칭·인덱스 atomic write (`fce15da`, `5437cbf`); `.env` 단일 출처 회귀(클라 stale 값·VSIX 다운그레이드) (`2dd9c2e`, `25b31db`)
- 인프라·테스트
  - 테스트: heartbeat N3·병렬 디스패치·scratch store·per-tool schema·temperature·컨벤션 stem 가드; `.env.sample` 도입·VSIX 버전 규율·TTL cleanup 루프 (`c869fe9`, `25b31db`, `983d2d7`)

### 2026-06 (43 커밋 · 9 활동일 · dev_agent_client) — 스트리밍·거대 파일·근거 검증
**핵심 성과 한 줄**: LLM 응답 스트리밍과 되돌리기 UX를 완성하고, 5만~10만 줄 파일 리팩토링을 위한 적응형 Read·근거 검증·TransformFile·작업 원장을 구축했다.

- 신규 기능
  - [스트리밍] Ollama NDJSON / OpenAI·vLLM `llm.stream()` 실시간 토큰, 청크 사이 중단, bridge `send_nowait` 비블로킹; Agent 모드는 최종 답변만 의사 스트리밍 (`febae80`, `74014ae`, `a4c975c`)
  - [AskUser] 구현 중 모호함을 사용자에게 묻는 양방향 라운드트립(`CLARIFICATION_*`, Clarification Card) (`f6571e5`)
  - [거대 파일 G1/G2] implement/debug 전문 읽기(120K 예산), 편집 전 전문 Read+사용처 확인 규약, LSP 불가 시 py_compile/node --check 폴백, 요청↔diff LLM judge `_grounded_verify` + bounded 재수행, scratch 랜덤 액세스·GetOutline 내비게이션, **`TransformFile`** 청크 map-reduce 전사 변환(1000 edits·구문 인식 분할), 5MB 초과 스트리밍 범위 읽기 (`5c13354`, `996d5d5`, `a5b4d3a`, `d1ba83d`, `fe18b0e`, `35d0175`)
  - [작업 원장] 턴 간 {files, goal} 구조화 기록 주입 (`cfd3711`); vLLM 라이브 모델 드롭박스 (`042a5f3`); 되돌리기 취소(unrevert) (`363f807`)
- 수정·개선
  - Edit 트레일링 공백 허용 + `old_string/new_string` 통일, Base URL `/v1` 비대칭 404 차단, vLLM 선택에도 Ollama 404(설정 스코프 가림값), MultiEdit 멀티라인 JSON lenient 파서 (`9f96c8e`, `aeec1ed`, `7d535d0`, `f5917d9`)
- 인프라·테스트
  - 테스트: URL 정규화 10·스트리밍 abort 15·bridge 스트리밍·AskUser 8·read policy·g2 verify·chunk transform·work ledger; 코드 주석의 Sprint/Phase 태그 일괄 제거 (`20921d1`)

### 2026-07 (186 커밋 · 19 활동일 · dev_agent_client 104 + dev_agent 82) — 자체 루프의 완성과 SDK 오케스트레이터로의 재출발
**핵심 성과 한 줄**: 전신 리포는 intent 분류기를 폐기한 단일 유연 루프와 분해-완주·완주 오케스트레이터로 대규모 구현을 완주시키는 데 이르렀고, 7/21 시작한 dev_agent는 8주 안에 서버 골격·async 위임 브리지·다중 클라이언트 불변식·병렬 서브에이전트 회수 경로를 세웠다.

- 신규 기능 — dev_agent_client(7/1~7/16)
  - [단일 유연 루프] 트리오 턴 루프 통합 → `SingleLoopMixin`(결정론 위험 게이트 승인·stuck-detector·토큰 회로차단기) → 기본 ON → 분류기·coordinator/debug/dynamic 삭제(−1,624줄) (`a1f1e5e`, `b1f6b45`, `f0d89c7`)
  - [MiniMax-M2.5/GLM 호환] reasoning_content `<think>` 병합, 전용 온도 밴드, 토큰 기반 컨텍스트 예산(`token_budget.py`) (`580c0e5`, `a341b43`)
  - [분해-완주(ADaPT)] anti-stub 정적 탐지, 계층 마커 `Task N.M` + And 집계 + 재귀 재분해, 완결성 게이트, 행동 기준 judge (`b715ee2`, `f8e9c4b`, `01ff1c9`)
  - [완주 오케스트레이터] 백로그 외부화(`backlog.py`)·창 단위 배치 드레인·창 간 soft 리셋·per-window stub 게이트·as-needed 재계획·3-seam 재설계(엔게이지 결정론화·크로스런 재개·no-punt) (`7fe0b8e`, `7a0f7d2`, `b986086`, `e0f6f03`)
  - [첨부 결정론 prefetch] `attached_context.py` — 첨부 파일/폴더를 위임 Read/Glob로 모드 무관 임베드, 활성 파일 자동 첨부 폐지(확장 호스트 굶김 근인) (`dda4050`, `0569cdf`)
- 신규 기능 — dev_agent(7/21~7/31)
  - [서버 골격] 설계안 architecture.md → FastAPI `/ws` + **asyncio.Future 기반 위임 브리지** + orchestrator(`query()` 옵션 조립) + 위임형 SDK MCP 도구 6종 + knowledge RAG (`136c5b8`, `0bfc328`)
  - [확장 동봉·환경] g-tas-vscode 재사용·vsix 빌드, LiteLLM/vLLM 리포 밖 외부화, Claude Code CLI와 같은 env 주입, 클라 OS 자동 인식 → OS별 지시문 (`1936cd4`, `269e1e7`, `480c188`, `9d9feff`)
  - [도구 레지스트리 SSOT] `tools/registry.py`에서 `DELEGATED_TOOLS`·`DISABLED_BUILTINS`·`CLIENT_TOOL_NAME` 파생 (`9cb6f88`); 승인 게이트·외부 MCP 사전승인 (`9cdad99`, `4c4d6e4`)
  - [병렬 서브에이전트] Agent/Task 사전승인·drain·`agent_activity`·클라 실행 중 에이전트 패널; 회수 실패 5회 재발 추적 끝에 **회수 도구(TaskOutput/TaskList) 미승인이 근본 원인**임을 확정하고 스폰+회수 한 세트 승인, 서버 수확 + resume 종합 3중 안전망 (`b0c50a9`, `c9fa807`, `b565e85`, `ed8d6cc`, `38652b4`)
  - [웹 검색 도구] `web_search`·`web_fetch` 위임(DuckDuckGo·SSRF 방어·프록시·사내 CA 번들) (`5707da5`, `96b06ea`); [코드 RAG 폐기] 마크다운 문서 RAG 전용(약 3,360 LOC 삭제) (`1a645a7`)
  - [재연결 상태머신 재작성] 타이머 누수·콜백 오귀속·동시 connect·입력창 영구 잠금 5건 제거 (`56646e5`)
- 수정·개선
  - [client] GLM reasoning 잘림 빈 응답 복구, 드레인 라이브 회귀 10여 건(head-of-line 블로킹·anti-quit·stall 가드·크로스런 상한), Glob walk 예산·fs 행 `_withTimeout`·WSL 실검증 (`076e524`, `2c9d29c`, `c11d256`, `de91cc8`, `2e9af42`, `995f7ab`, `b101d47`)
  - [dev_agent] 위임 브리지 루프/스레드 안전화(`call_soon_threadsafe`·`threading.Lock`), 턴 미종료 freeze(능동 break+`aclose()`), 턴 종료 게이트(`wait_settled`·`tool_cancel`), `finish_turn()` 단일 창구로 `agent_complete` 1회 보장, **RAG가 이벤트 루프를 2초 막던 것을 `to_thread` offload**, 세션별 cwd 폐기, `CLAUDE_CONFIG_DIR` 주입 폐지 (`8631500`, `a10ba9a`, `4ab565f`, `007c004`, `18e31d4`, `12eb898`, `cba178e`)
- 인프라·테스트
  - [client] 테스트: stage0/1a/1b·token_budget·decompose_complete 39·completion_orchestrator 57·attached_context 14; 미사용 hooks·pre-commit hook 제거(분류 SSOT를 코드로) (`461446b`, `f3c5ebb`)
  - [dev_agent] 브랜드 G-TAS→DeepAssist 통일, 아이콘·vsix명 교체 (`32d58b7`, `429422e`)

### 2026-08 (114 커밋 · 18 활동일 · dev_agent) — 다중 사용자 운용 기반과 v1.0.0 정식 릴리스
**핵심 성과 한 줄**: LLM 프로바이더 추상화·BYOK 인증 분리·키체인·프로바이더별 설정(ADR-0002~0006)으로 다중 사용자 운용을 갖추고, 진행 표시/토큰 스트리밍 개편·테스트 기반 구축·확장 자동 업데이트(ADR-0008)를 거쳐 v1.0.0을 릴리스했다.

- 신규 기능
  - [ADR 체계] `docs/adr/` 신설(0001~0008), 루트 CLAUDE.md 슬림화 (`9fefb85`)
  - [LLM 프로바이더 추상화] `deepassist/llm/` 패키지(LLMProvider ABC·Capabilities·registry SSOT), 설정 패널을 capabilities로 렌더링, `/v1/models` 목록 일원화, `tests/` 최초 신설 (`1047003`, `c7bfc32`)
  - [BYOK] `build_agent_env()`가 프록시 인증(x-litellm-api-key)과 업스트림 키(x-api-key) 분리, 사용자별 과금; API Key를 VSCode SecretStorage로 이관; 프로바이더별 설정 저장소(`gtas.providerConfigs`·`deepassist.apiKeys`), Base URL은 서버 `.env` 고정; 모델 선택지 `.env` 선언 → 드롭다운 (`347165d`, `f910376`, `db2690d`, `490b776`)
  - [`GTAS_SERVER_URL` 빌드 주입] 확장 소스 하드코딩 제거, `.env`→`build_client.sh`→esbuild define (`d549f9f`)
  - [클라 환경 실측·인코딩] python/node 경로 실측 주입, 한국어 Windows CP949 셸 출력·레거시 파일 판별, web_fetch charset 준수, Bash 실패 유형별 힌트, 서버 스풀 read 우회·Edit 공백 관용 폴백 (`e0f9b78`, `4e2c4ad`, `ee2f27b`, `e068b3e`, `31e4766`)
  - [진행 표시·스트리밍 Phase 0~4] `tool_call_start` 이벤트, append 타임라인, **토큰 델타 스트리밍**(`AgentTextEmitter`)·`<think>` 채널 분리(`ThinkSplitter`), 기본 on (`bff233d`, `c0cae73`, `5666569`, `1058a48`)
  - [RAG 원격화] Ollama·CrossEncoder 폐기 → OpenAI 호환 임베딩/리랭커, ContextVar로 호출 단위 자격증명 격리 (`3c83ed9`)
  - [WS keepalive 3계층·끊김 대응] uvicorn PING 노브·이벤트 루프 lag 모니터·클라 half-open 감지·미전송 tool_result 재전송·`markTurnInterrupted()` (ADR-0007) (`d8d3ac0`)
  - [확장 자동 업데이트] `client_dist.py`·`/api/client/*`·`session_init.client_update`, 확장이 다운로드·sha256 검증·설치, 폐쇄망 설치 3경로(내장→`code --install-extension`→수동), `build_client.sh` 게시 기본 (ADR-0008) (`4235307`, `e16a7d5`, `1e48269`, `bf254ee`)
- 수정·개선
  - skills 옵션이 `~/.claude/settings.json`을 가로채던 문제(`setting_sources=[]`), barren 경고 오탐/미탐 3회, 엔드포인트 일원화 시도 → 401 회귀로 revert 후 **진짜 원인은 리포 밖 LiteLLM `forward_llm_provider_auth_headers` 누락**으로 확정, 키 전달 무음 실패 4곳, 세션 스풀 회수 rmtree 안전장치 3겹, `<think>` 오탐, 외부 RAG DB 미검색(term_index 선택·FAISS 후보 수), `npm test` 0건 실행(Node 21+ glob) 복원, 로그 기본 WARNING (`4b02e21`, `a09b444`, `fe26223`, `d64805c`, `e9b973f`, `0b1b590`, `3f7bd01`, `1f3890e`, `338a314`, `5407b77`)
- 인프라·테스트
  - **테스트 기반 구축**: AsyncBridge 계약 테스트 17건, jsdom 채팅 렌더 테스트, 서버 스위트 37→394건 (`76df907`, `e34e9d6`, `05f61cf`)
  - **orchestrator 분할** 1665→974줄(`env_notes`·`turn_summary`·`subagent`·`transcript`) (`005d266`, `44c1d27`)
  - 릴리스 beta.1~5 → **v1.0.0(08-27)** → v1.0.9, 서버 `__version__` 정렬 (`612b857`, `fc80f4c`, `dacc1aa`)

### 2026-09 (35 커밋 · 8 활동일 · dev_agent) — 조용한 실패의 표면화, 사내망 적응, 서브에이전트 종료 게이트
**핵심 성과 한 줄**: 턴이 조용히 죽는 경로(컨텍스트 초과·SDK 스트림 파손)를 분류해 사용자에게 보이게 만들고, 접속 신원 계측과 사내망 프록시/CA timeout 4연타를 닫았으며, 백그라운드 서브에이전트 완료 알림 대기로 종료 게이트를 바로잡았다.

- 신규 기능
  - [접속 신원 계측] 클라가 사번(os.userInfo)→사내 디렉토리 조회→업그레이드 헤더 6개, 내부 IP, 실패 detail; 정상 경로 실패 시 OS curl 폴백 (v1.0.15~27) (`d46f013`, `499d7c4`, `6f5530f`, `6ac0748`)
  - [서버 부하 관측] `ServerLoad` 동시 접속·동시 턴 현재/최고/누계를 `/api/health.load`로 (`ad9e47a`)
  - [컨텍스트 초과 · SDK 스트림 파손 표면화] 토큰 in/out/캐시 계측, `llm_context_length_exceeded`·`sdk_stream_broken` 분류, webview 오류 카드, `DEEPASSIST_SDK_MAX_BUFFER_BYTES` (`4f1de46`, `81c7793`)
  - [백그라운드 서브에이전트 완료 알림 대기] `task_notification` 기반 라이프사이클(`note_task_*`·`reconcile_missing_agents`), `_end_gate`가 agents/followup 대기 (`65929d2`)
  - [RAG 자격증명] vLLM 선택 시 문서 검색 불가 해소 — 게이트웨이 키를 호출 단위로 주입 (ADR-0012) (`8e3a8a2`)
- 수정·개선
  - 도구 카드 "실행 중" 갇힘(call_id에 연결 uuid 접두), 모델명 하드코딩 폴백 제거, `agent_complete` usage 화이트리스트, 서버 `__version__` 드리프트 테스트 고정, 신원 캐시 TTL·모양 검증, 자동 업데이트 "크기 불일치"(게시 원자성 `.part`→mv·다운그레이드 거부), **사내 조회 timeout 4연타**(CA 조립을 예산 밖으로 → NO_PROXY 판정 → 스킴별 프록시 → 사내 조회 프록시 미경유), 주소 없는 vsix 게시 거부 (`e062012`, `c1740af`, `44ec0dd`, `87df718`, `2825bc1`, `464cefd`, `18c3852`, `86ba2d0`, `6b94b6c`, `c87c7f7`, `78c96b0`)
- 인프라·테스트
  - 폴백 신원 헤더 적용 테스트, 서버 `__version__`·클라 version 정렬 테스트, `.claude/settings.json` bgIsolation none (`c810a45`, `87df718`, `58d86d2`); 설정 패널 모델 선택지에 GLM-5.3-Flash 추가 (`67f4e21`)

## 4. 최종 형태 — DeepAssist v1.0.27의 Client / Server feature 전수

### 4.1 아키텍처 개요

서버(Ubuntu 1대)는 Claude Agent SDK의 `query()`를 감싸 옵션을 조립하고, 워크스페이스 도구는 WebSocket으로 각 사용자의 VSCode 확장에 위임한다. 사용자 파일은 서버에 없고, 모든 파일·셸·웹 접근은 사용자 PC에서 native로 실행된다. LLM 호출은 리포 밖 LiteLLM 게이트웨이를 거쳐 vLLM/OpenAI로 나간다.

```
 [사용자 PC: Windows/Linux VSCode]                    [서버: Ubuntu 22.04, 1대, 다중 사용자]
 deepassist-vscode/                                    deepassist/
  ├ webview (채팅·진행 패널·설정·오류 카드)              ├ main.py ─ /ws · /api/health · /api/client/*
  ├ ws-client (재연결 상태머신·keepalive·신원 헤더)  ⇄WS⇄ ├ ws/handler·session·bridge (asyncio.Future 위임 브리지)
  ├ tool-executor (bash/read/write/edit/glob/grep·        ├ orchestrator (query() 옵션 조립·_translate·턴 종료 게이트)
  │   web_search/web_fetch, OS native 실행)                ├ tools/ (registry SSOT · delegated MCP · knowledge RAG)
  ├ update (자동 업데이트·설치 3경로)                       ├ subagent (스폰 관측·task_notification 회수)
  └ util (identity·http-dispatcher: CA·프록시 SSOT)        ├ llm/ (providers·registry·env: BYOK 헤더 조립)
                                                           ├ rag/ (FAISS+BM25+리랭커, 마크다운 전용)
                                                           └ config.py (.env SSOT) · client_dist · serverload
                                        Claude Agent SDK(query) ──► LiteLLM(4000, 리포 밖) ──► vLLM(8080)/OpenAI
```

아래 §4.2·§4.3은 **2026-09-17 main HEAD 코드를 직접 읽어** 만든 인벤토리다(커밋 로그가 아니라 현재 존재하는 기능 기준). 각 행은 "무엇이 가능해지는가"와 위치(모듈·심볼), 관련 설정 노브를 적었다.

### 4.2 Server — DeepAssist(Python, `deepassist/` · `rag/`)

대상: `/root/Project/dev_agent` 서버 측(Python). 코드·스코프 `CLAUDE.md`·`docs/module-map.md`에서 확인한 것만 적었다. 위치는 심볼 이름으로 가리킨다(줄번호 없음). 노브명은 `deepassist/config.py`·`rag/config.py`에서 확인했다.

---

#### 카테고리 1. 서버 부팅·앱 진입·헬스
FastAPI 앱을 띄우고, 기동 시 잔여물을 정리하며, 운영자가 서버 상태를 HTTP로 확인할 수 있게 한다.

| feature | 설명 | 위치(모듈·주요 심볼) | 노브(.env 등) |
|---|---|---|---|
| FastAPI 앱 + `/ws` WebSocket 진입점 | 확장이 접속하는 유일한 WS 엔드포인트. 연결마다 `WSHandler`를 만들어 수명주기를 위임한다. | `deepassist/main.py` `app`, `ws_endpoint` | `DEEPASSIST_HOST`·`DEEPASSIST_PORT` |
| `/api/health` 진단 응답 | 붙어 있는 서버가 어느 릴리스(`version`)인지, 어떤 모델·LiteLLM 주소·인증 모드·keepalive 값으로 도는지, 그리고 **실측 부하**(`load`)까지 한 번에 돌려준다. 키 자체는 노출하지 않는다. | `main.py` `health`, `deepassist/__init__.py` `__version__` | — |
| lifespan: 기동 정리·부하 게이지·루프 감시 시작 | 기동 시 `prune_agent_cwd()`로 구버전 잔여 디렉토리를 치우고, `ServerLoad`를 `app.state`에 만들고, 이벤트 루프 예외 핸들러와 루프 정체 감시 태스크를 띄운다. 종료 시 감시 태스크를 반드시 회수한다. | `main.py` `lifespan` | `DEEPASSIST_LOOP_LAG_INTERVAL`·`DEEPASSIST_LOOP_LAG_WARN` |
| SDK teardown 부산물 소음 억제 | SDK 내부 태스크가 정상 종료 중에 남기는 `CLIConnectionError("ProcessTransport is not ready…")` 트레이스백을 한 줄 INFO로 낮춘다. 그 밖의 예외는 기본 핸들러로 넘겨 트레이스백을 유지한다. | `main.py` `_loop_exception_handler`, `_SDK_TEARDOWN_HINTS` | — |
| uvicorn 프로토콜 PING 명시 | uvicorn 기본값(20s/20s)에 의존하지 않고 `ws_ping_interval`/`ws_ping_timeout`을 코드에서 명시한다. 0이면 해당 계층을 끈다(진단 전용). | `main.py` `main`, `config.WS_PING_INTERVAL/WS_PING_TIMEOUT` | `DEEPASSIST_WS_PING_INTERVAL`(20)·`DEEPASSIST_WS_PING_TIMEOUT`(60) |
| 로그 레벨 정책 + 접속 로거 고정 | 기본 WARNING(다중 사용자 로그가 한 스트림에 섞이므로). 단 접속 한 줄 로거(`deepassist.ws.access`)만 INFO로 고정해 "누가 붙었나"는 항상 보이게 한다. | `main.py` `main`, `config.LOG_LEVEL` | `DEEPASSIST_LOG_LEVEL` |
| CORS 미들웨어 | HTTP 라우트(`/api/*`)에 CORS 허용 목록을 적용한다. | `main.py` `CORSMiddleware` | `DEEPASSIST_CORS_ORIGINS`(기본 `*`) |
| SDK 프로세스 환경 안전망 주입 | SDK 서브프로세스가 프로세스 환경을 참조할 수 있으므로 `ANTHROPIC_BASE_URL`·토큰·small 모델·비필수 트래픽 차단을 `setdefault`로 심는다. 권위 있는 값은 `build_agent_env()`이며 여기는 폴백뿐이다. | `main.py` 모듈 상단 `os.environ.setdefault` | — |
| `start.sh` 기동 스크립트 | `.env`를 셸에 로드하고, 8000 포트를 점유한 **python/uvicorn 프로세스만** 정리한 뒤 `python3 -m deepassist.main`을 띄운다. fastapi/uvicorn이 없으면 requirements를 설치한다. vLLM·LiteLLM은 기동하지 않는다. | `start.sh` `kill_port`, `cleanup` | `.env` 전체 |

---

#### 카테고리 2. 설정(.env) SSOT · 값 파싱 방어
모든 환경변수의 단일 출처. 로더(셸 `source` vs dotenv)에 관계없이 같은 값이 되도록 파싱을 방어한다.

| feature | 설명 | 위치(모듈·주요 심볼) | 노브(.env 등) |
|---|---|---|---|
| `.env` 이중 로드 | `start.sh`가 셸에 `source`하지만, `python -m deepassist.main` 직접 실행도 지원하도록 `config.py`가 `load_dotenv`를 한 번 더 한다(dotenv 미설치여도 동작). | `config.py` 모듈 상단 | — |
| 모델 목록 관대 파서 | `OPENAI_MODELS`/`VLLM_MODELS`를 `["a","b"]`·뒤 콤마·`a, b` 어느 형식이든 같은 리스트로 읽고, 로더가 남긴 바깥 따옴표 한 겹을 벗긴다. `json.loads`를 쓰지 않아 뒤 콤마 하나로 드롭다운이 조용히 사라지는 일을 막는다. | `config._model_list` | `OPENAI_MODELS`·`VLLM_MODELS` |
| 불리언 노브 파서 | `1/true/yes/on`을 참으로 읽는 공통 헬퍼. | `config._bool` | `DEEPASSIST_STREAM_PARTIAL`·`DEEPASSIST_ALLOW_SUBAGENTS`·`DEEPASSIST_BRIDGE_DIAG` |
| 음수 keepalive/감시 주기 접기 | `WS_PING_*`·`LOOP_LAG_*`에 음수가 오면 0으로 접는다 — `asyncio.sleep(음수)`가 바쁜 루프가 되어 서버를 잡아먹는 오타 사고를 차단. | `config.WS_PING_INTERVAL` 등 `max(0.0, …)` | 위 4개 |
| 인증 모드 검증 | `DEEPASSIST_AUTH_MODE`가 `legacy`/`byok` 밖이면 경고 후 기본(`byok`)으로 떨어뜨린다. 폴백을 legacy로 두지 않는 이유는 오타 하나로 조용히 서버 공용 키 과금으로 되돌아가지 않게 하기 위함. | `config._auth_mode`, `llm/env.py` `AUTH_MODES`·`AUTH_MODE_DEFAULT` | `DEEPASSIST_AUTH_MODE` |
| 구 이름 호환(`ANTHROPIC_AUTH_TOKEN`) | 새 이름 `DEEPASSIST_LITELLM_KEY`가 비면 구 `ANTHROPIC_AUTH_TOKEN`을 받아들인다(기존 배포 호환). | `config.LITELLM_PROXY_KEY` | `DEEPASSIST_LITELLM_KEY`·`ANTHROPIC_AUTH_TOKEN` |
| 빈 모델명은 빈 값으로 유지 | `DEEPASSIST_MODEL`·`OPENAI_*`에 하드코딩 기본값을 두지 않는다 — 오설정이 소스 코드가 아니라 `.env`에서 즉시 드러나게. | `config.DEEPASSIST_MODEL`, `OPENAI_BASE_URL`, `OPENAI_MODEL` | `DEEPASSIST_MODEL`·`OPENAI_BASE_URL`·`OPENAI_MODEL` |
| `CLAUDE_CONFIG_DIR` 상속값 제거·고정 | 셸에서 새어 들어온 `CLAUDE_CONFIG_DIR`를 import 시점에 제거해 CLI 설정 파일 위치가 옮겨가는 사고를 막고, 같은 절대경로(`~/.claude`)를 상수로 계산해 트랜스크립트 회수에만 쓴다. 무시했으면 WARNING을 남긴다. | `config._pin_claude_config_dir`, `config.CLAUDE_CONFIG_DIR` | (노브 없음 — 의도적) |
| 빈 값도 미설정으로 취급 | `.env`가 `DEEPASSIST_CLIENT_DIST_DIR=`처럼 빈 값을 export해도 기본 `dist/client`로 폴백한다(`os.getenv` default는 변수가 **없을 때만** 쓰이므로). | `config.CLIENT_DIST_DIR` | `DEEPASSIST_CLIENT_DIST_DIR` |
| 외부 MCP 서버 JSON 파싱(관대) | `DEEPASSIST_MCP_SERVERS` JSON dict를 읽되 잘못된 JSON·dict 아님이면 빈 dict로 폴백해 서버가 뜨게 한다. | `config.MCP_SERVERS` | `DEEPASSIST_MCP_SERVERS` |
| 도구 목록 파생(SSOT=registry) | `DELEGATED_TOOLS`·`DISABLED_BUILTINS`·`CLIENT_TOOL_NAME`·`KNOWLEDGE_TOOL_NAMES`를 손으로 적지 않고 `tools/registry.py`에서 파생한다. | `config` `_registry` 재노출, `DELEGATED_PREFIX` | — |
| skills 옵션 변환 | `DEEPASSIST_SKILLS`(`all` / 콤마목록 / 빈값)를 SDK `skills` 옵션 형태로 바꾼다. | `config.skills_option` | `DEEPASSIST_SKILLS` |
| 프로바이더 UI 메타 파생 | 설정 패널에 보낼 프로바이더 목록을 `llm/registry.ui_meta()`에서 지연 import로 가져온다(순환 회피). | `config.llm_providers` | `DEEPASSIST_DEFAULT_PROVIDER` 등 |

---

#### 카테고리 3. 접속·세션 관리 (WS 핸들러 · Session)
연결 1개의 수명주기, 메시지 라우팅, 세션 상태와 접속자 관측.

| feature | 설명 | 위치(모듈·주요 심볼) | 노브(.env 등) |
|---|---|---|---|
| `session_init` 핸드셰이크 | accept 직후 모델·permission_mode·프로바이더 목록·기본 프로바이더를 실어 보낸다. 배포본이 있을 때만 `client_update` 필드를 **추가**한다(구버전 확장 호환). | `ws/handler.py` `WSHandler.handle` `init_payload` | `DEEPASSIST_MODEL`·`DEEPASSIST_PERMISSION_MODE`·`DEEPASSIST_DEFAULT_PROVIDER` |
| 메시지 라우팅 루프 | `user_message`→오케스트레이터 태스크, `tool_result`→`bridge.resolve`, `tool_progress`→`heartbeat`, `approval_response`→`resolve`, `stop_request`/`session_reset`→취소, `fetch_models`·`test_llm_connection`·`workspace_metadata`·`ping` 처리. | `WSHandler.handle` 분기 | — |
| 실행 중 `busy` 거절(경과시간+다음 수) | 턴이 도는 중에 새 `user_message`가 오면 "이미 실행 중입니다 (N초 경과) — 중지 버튼을 누른 뒤 다시 보내세요"를 `error(code=busy)`로 보내고 WARNING을 남긴다. 사용자가 다시 보냈다는 것 자체가 턴 스톨의 신호. | `WSHandler.handle` `MT.USER_MESSAGE` 분기 | — |
| 중지된 실행의 배경 정리 대기(`retired`) | 직전에 중지된 실행이 SDK aclose 중이면 다음 `user_message`가 최대 10초 기다려 같은 세션에 SDK query가 겹치지 않게 한다. 중지 응답은 이미 나갔으므로 체감 지연 없음. | `_drain_retired`, `_RETIRED_DRAIN_SECONDS` | — |
| 즉시 중지(`stop_request`) | 실행 태스크를 취소하고 SDK 정리를 기다리지 않은 채 곧바로 `finish_turn(stopped=True)`로 통지한다. 유휴 상태의 stop은 no-op(가짜 "중지됨" 방지). | `WSHandler.handle` `MT.STOP_REQUEST` 분기 | — |
| 세션 리셋(`session_reset`) | 실행 중이면 취소·통지 후 `Session.reset()`으로 resume 대상(`sdk_session_id`)을 비운다. 회수 집합(`sdk_session_ids`)은 남긴다. | `Session.reset` | — |
| 앱 레벨 ping/pong | 클라 `ws-client.ts`의 half-open 판정용 `ping`에 `pong`으로 답한다(keepalive 3계층 중 ②). | `WSHandler.handle` `MT.PING` | — |
| 연결 종료 시 정리·회수 | `finally`에서 부하 게이지 감소 → 실행/retired 태스크 취소 → 브리지 close → 최대 10초 대기해 예외 회수 → **모두 끝났을 때만** `Session.release()`. 정리 미완이면 회수를 보류하고 WARNING. | `WSHandler.handle` `finally`, `_RUN_TASK_CLEANUP_SECONDS`, `_swallow_result` | — |
| 절단 예외 분류(트레이스백 억제) | 재연결/창닫기가 `WebSocketDisconnect`가 아니라 `ConnectionResetError`·starlette `RuntimeError`로 올라와도 `is_disconnect()`로 분류해 INFO 한 줄로 끝낸다. 미분류는 `logger.exception` 유지. | `ws/bridge.py` `is_disconnect`, `_DISCONNECT_HINTS/_TYPES` | — |
| 접속 신원 헤더 수집·로그 | WS 업그레이드 헤더 6개(사번·이름·부서·상태·사유·내부IP)를 읽어 `Session.identity`에 보관하고 접속 한 줄을 남긴다. 조회는 클라가 끝냈고 서버는 I/O 없이 정리만 한다. 관측용 라벨이지 인증이 아니다. | `_IDENTITY_HEADERS`, `read_client_identity`, `_log_connection_identity`, `format_identity_line` | (클라 빌드 노브 `GTAS_DIRECTORY_URL`) |
| 신원 값 정제(로그 인젝션 방어·길이 상한) | percent-decoding 후 제어문자·개행을 제거하고 길이 상한(일반 64 · 사유 120 · IP 64)을 넘으면 `…`를 붙여 자른다(잘랐음을 표시). IP 자리는 IP 모양(`[0-9A-Fa-f.:]+` + zone id)만 허용, 아니면 버리되 WARNING. | `_clean_identity_value`, `_IDENTITY_MAX_LEN`·`_IDENTITY_DETAIL_MAX_LEN`·`_IDENTITY_IP_MAX_LEN`, `_IDENTITY_IP_RE` | — |
| 접속 로그의 실패 사유 구분 | status가 ok가 아니면 사유를 항상 붙이고, 사유가 올 자리인데 비었으면 "사유 미보고(구버전 확장 또는 헤더 누락)"로 명시한다. `no-url`·`no-account`는 사유 없이 완결. ok인데 사유가 붙으면(`via-curl`) 그대로 남긴다. | `format_identity_line`, `_STATUS_WITHOUT_DETAIL` | — |
| 내부IP·peer 나란히 기록 | 클라가 보고한 내부 IP와 소켓 peer를 라벨을 붙여 둘 다 찍는다(같으면 NAT 없음, 다르면 프록시/VPN 경유라는 정보). | `_format_where` | — |
| 접속 클라 버전 로그 | `workspace_metadata.client_version`을 남긴다. `min_version` 미달일 때만 WARNING, 정상은 INFO. | `_log_client_version` | (게시 시 `PUBLISH_MIN_VERSION`) |
| 클라 OS 자동 인식 | 명시값(`client_os`/`os`) → 없으면 워크스페이스·첨부 경로 형식(드라이브레터·UNC·POSIX)으로 `windows/linux/macos/unknown`을 추론한다. | `Session.client_os`, `_WIN_DRIVE` | — |
| 세션 상태 컨테이너 | 워크스페이스·OS·provider_config·첨부·SDK 세션 id 집합·수정 파일/diff·활성 서브에이전트·턴 계수·진행표시 상태·CLI stderr 링버퍼 등 연결 단위 상태를 소유한다(모듈 전역 금지). | `Session.__init__` | `DEEPASSIST_CLI_STDERR_TAIL_LINES` |
| 턴 경계 초기화(`begin_turn`) | 턴마다 비울 것(수정파일·diff·계수·활성 에이전트·텍스트 발송기·stderr)과 비우면 안 되는 것(`open_tool_calls`·`_tool_call_seq`·`identity`·`sdk_session_ids`)을 구분한다. | `Session.begin_turn` | — |
| 첨부 컨텍스트 갱신 | `user_message`마다 `workspace`·`os`·`provider_config`·`attached_paths`·`attached_snippets`를 세션에 반영한다. | `Session.update_from_user_message` | — |
| 부수효과 반영·diff 즉시 발송 | 위임 도구가 보고한 `modified_files`/`created_files`/`diffs`를 세션에 누적하고 `modified_file_diff`를 즉시 보낸다. 정상 왕복과 지각 결과가 같은 경로를 쓴다. | `Session.apply_side_effects` | — |
| 지각 `tool_result` 부수효과 흡수 | 취소·타임아웃 뒤 늦게 도착한 결과는 본문은 버리되 클라 PC에서 실제로 일어난 파일 수정은 UI 변경 목록에 남긴다. | `Session.absorb_late_result` | — |
| 접속자 신원 세션 보관(불변) | 헤더는 소켓을 열 때 한 번 정해지므로 `reset()`에서 비우지 않는다. 향후 per-user 제한·감사 로그의 축. | `Session.identity` | — |

---

#### 카테고리 4. 위임 브리지 (AsyncBridge)
서버의 MCP 도구 handler가 클라에 `tool_request`를 보내고 `tool_result`를 기다리는 왕복 계약. 루프/스레드 안전.

| feature | 설명 | 위치(모듈·주요 심볼) | 노브(.env 등) |
|---|---|---|---|
| Future 기반 요청-응답 왕복 | `request()`가 uuid id로 `tool_request`를 보내고 Future를 대기, 수신 루프가 `resolve()`로 완료. `asyncio.Future`라 handler와 `query()` 루프가 같은 루프에서 동시에 돈다. | `AsyncBridge.request`, `resolve`, `_pending` | `DEEPASSIST_TOOL_TIMEOUT`(300) |
| cross-loop/cross-thread 안전 | SDK가 MCP handler를 다른 루프/스레드에서 불러도 동작하도록 Future의 소유 루프를 기록하고 `call_soon_threadsafe`로 완료, 전송은 `run_coroutine_threadsafe`로 소유 루프에서만 수행. `_pending`은 `threading.Lock`. | `AsyncBridge.send`, `_send_on_owner`, `_set_result_if_pending` | — |
| heartbeat로 deadline 연장 + 절대 상한 클램프 | 클라 25초 `tool_progress`가 deadline을 초기 timeout만큼 연장하되 `hard_deadline`(`TOOL_MAX_TIMEOUT`)은 못 넘는다 — 행 걸린 도구가 heartbeat만 보내며 서버를 무한 대기시키는 것을 차단. 5초 chunk로 대기해 갱신을 확인. | `AsyncBridge.heartbeat`, `request` 루프, `_CHUNK_SECONDS` | `DEEPASSIST_TOOL_MAX_TIMEOUT`(1800) |
| 타임아웃 사유 구분 | 절대 상한 초과 여부를 `TimeoutError` 문구에 실어("절대 상한 초과") 어느 상한에 걸렸는지 로그로 갈린다. | `AsyncBridge.request` | — |
| 포기한 왕복의 `tool_cancel` 통지 | 취소·타임아웃으로 서버가 왕복을 포기하면 클라에 `tool_cancel{id, reason}`을 보내 사용자 PC에서 아무도 읽지 않을 빌드/검색이 계속 돌지 않게 한다. | `AsyncBridge.request` except 경로, `send_soon`, `_mark_cancelled` | — |
| 취소 경로 전용 fire-and-forget 전송 | `CancelledError` 처리 중에는 `await send()`가 되튕기므로 `send_soon()`이 소유 루프에 태스크를 스케줄해 통지한다(`tool_cancel`·도구 카드 마감이 사용). | `AsyncBridge.send_soon`, `_send_quiet` | — |
| 지각 결과 3분류 로그 | 대기 없는 `tool_result`를 "취소된 요청의 지각 결과(N초 전 취소)" / "그 밖의 지각" / "pending이 있는데 불일치(계약 버그 의심)"로 갈라 WARNING. 취소 id는 15분 TTL로 보관. | `AsyncBridge.resolve`, `_cancelled`, `_CANCELLED_TTL_SECONDS` | — |
| 예외 재전파 + Future 정리 | 타임아웃·취소·연결 예외를 삼키지 않고 재전파해 semantics를 보존하고, `finally`에서 pending pop과 내부 Future `cancel()`로 "Future exception was never retrieved" 소음을 없앤다. | `AsyncBridge.request` `finally` | — |
| 끊긴 연결로의 전송 흡수 | `send_json`이 절단 예외로 실패하면 서버 오류로 올리지 않고 `_closed`로 표시해 이후 전송을 조용히 생략(취소 정리 중 연쇄 예외 방지). | `AsyncBridge._send_on_owner` | — |
| 정산 유예 대기(`wait_settled`) | SDK `aclose()` 전에 진행 중 왕복이 끝나길 유한 대기(폴링)하고 남은 id를 돌려준다 — 사용자 PC에서 이미 도는 작업의 결과를 살린다. | `AsyncBridge.wait_settled` | (`orchestrator._SETTLE_GRACE_SECONDS`=60) |
| close 시 대기자 깨우기 | 연결 종료 시 pending Future 전부에 `ConnectionError("connection_closed")`를 심어 handler가 무한 대기하지 않게 한다. | `AsyncBridge.close` | — |
| 왕복 진단 로그 토글 | `BRIDGE_DIAG=1`이면 request 진입·tool_result 수신을 INFO로 노출(왕복 추적), 아니면 DEBUG. | `_DIAG_LEVEL`, `config.BRIDGE_DIAG` | `DEEPASSIST_BRIDGE_DIAG` |
| 마지막 활동 시각·pending 목록 노출 | `last_activity`·`pending_ids`(스레드 안전)를 오케스트레이터 종료 게이트가 읽는다. | `AsyncBridge.pending_ids`, `last_activity` | — |

---

#### 카테고리 5. 워크스페이스 도구 위임 (delegated MCP)
SDK 내장 파일/셸 도구를 끄고 같은 책임의 위임 도구로 대체해 **사용자 PC에서** 실행되게 한다.

| feature | 설명 | 위치(모듈·주요 심볼) | 노브(.env 등) |
|---|---|---|---|
| 도구 레지스트리(SSOT) | 위임 도구 8개(bash/read/write/edit/glob/grep/web_search/web_fetch)와 지식 도구 1개의 이름·클라 도구명·설명·스키마·끌 내장 도구를 한 곳에서 정의. config·delegated·knowledge·orchestrator가 모두 파생. SDK를 import하지 않는다. | `tools/registry.py` `DELEGATED`, `KNOWLEDGE`, `DelegatedTool`, `KnowledgeTool` | — |
| 내장 도구 shadow(disallowed) | 각 위임 도구의 `shadows_builtin`(Bash/Read/Write/Edit/Glob/Grep/WebSearch/WebFetch)을 `disallowed_tools`로 넘겨 서버 FS 오염을 막는다. | `registry.DISABLED_BUILTINS` → `orchestrator._build_options` | — |
| 선택 인자 JSON Schema | glob/grep의 `path`를 선택 인자로 만들기 위해 단순 dict 대신 JSON Schema를 직접 쓴다(단순 dict는 SDK가 모든 키를 required로 펼친다). | `registry._optional_path_schema` | — |
| 세션 바인딩 MCP 서버 생성 | 레지스트리 스펙마다 `@tool` handler를 만들어 세션 bridge에 클로저로 묶고 `create_sdk_mcp_server(name="deepassist")`로 등록. | `tools/delegated.py` `build_delegated_server`, `_make_delegated_tool` | — |
| 위임 공통 처리(`_delegate`) | 클라 도구명 매핑 → 경로 정규화 → 시작 통지 → `bridge.request` → 결과/부수효과 반영 → 종료 통지 → 크기 관측 → SDK로 반환. | `_delegate` | `DEEPASSIST_TOOL_TIMEOUT`·`DEEPASSIST_TOOL_MAX_TIMEOUT` |
| 경로 백슬래시→슬래시 정규화 | Windows 경로의 JSON 이스케이프 손상을 막기 위해 `file_path`/`path`의 `\`를 `/`로 바꾸고, glob 출력의 백슬래시도 슬래시로 통일한다. | `_normalize_path_args`, `_delegate`의 glob 분기 | — |
| bash timeout SSOT 전달 | 모델이 `timeout`을 안 주면 서버 `TOOL_TIMEOUT`을 인자에 실어 보내 클라 기본값(짧던 시절 120s)과 어긋나지 않게 한다. | `_delegate` bash 분기 | `DEEPASSIST_TOOL_TIMEOUT` |
| 턴 종료 후 위임 차단 | `turn_done` 이후에도 SDK가 도구를 부르면 클라로 보내지 않고 오류 결과를 돌려준다 — 아무도 읽지 않을 작업이 사용자 PC에서 돌고 다음 턴 수정 목록에 섞이는 것을 막는다. | `_delegate` `session.turn_done` 가드 | — |
| 서버 스풀(tool-results) 직접 읽기 | CLI가 서버 디스크에 떨어뜨린 큰 도구 결과 경로를 모델이 `read`하면 위임 대신 서버에서 직접 읽는다. **이 세션이 본 SDK 세션 id 밑의 경로만** 허용(남의 스풀 차단), realpath로 `..` 우회 차단, 200,000자 상한 초과 시 잘렸다고 명시. | `_is_server_spool_path`, `_read_server_spool`, `_read_spool_file`, `_SPOOL_MAX_CHARS` | — |
| 없는 경로 반복 시도 안내(2회째) | 실패 본문이 "파일/경로 없음" 시그니처면 경로 키(`file_path`/`path`/bash `cd <경로>`)별로 세어 **같은 경로 2회째**부터 결과 끝에 "같은 경로로 다시 시도하지 말고 glob으로 찾아라 / 없으면 사용자에게 알려라" 안내를 붙인다. 판정은 뒤집지 않는다. | `_track_missing_path`, `_looks_like_missing`, `_path_key`, `_MISSING_HINTS`, `_MISSING_REPEAT_THRESHOLD`, `_BASH_CD` | — |
| Bash 실패 유형별 즉시 안내 | bash 실패 본문에서 타임아웃 → 127(command not found, 명령명 추출해 `command -v` 제안) → 128(치명·재시도 무의미) → null(시그널 종료·pkill 자기살해 경고) 순으로 **하나만** 골라 안내를 덧붙인다. 이미 안내가 붙은 결과엔 중복 주입하지 않는다. `success`는 바꾸지 않는다. | `_maybe_bash_hint`, `_BASH_HINTS`, `_bash_hint_127/_timeout/_128/_signal`, `_BASH_HINT_MARKER`, `_CMD_NOT_FOUND` | — |
| 도구 실패 상세 로그 | 실패 시 도구명·경로 인자·클라 에러 본문(500자)을 WARNING으로 남긴다. | `_delegate` `if not success` | — |
| 도구 결과 크기 관측 | 모든 도구 결과(위임·스풀·RAG)가 SDK로 돌아가기 직전 길이를 재고 임계 초과면 WARNING — SDK stdout 프레임 상한 사고의 용의자 지목 수단. 자르지 않는다. | `tools/__init__.py` `note_tool_output_size` | `DEEPASSIST_TOOL_OUTPUT_WARN_CHARS`(262144) |
| 취소 시 카드 마감(await 없이) | handler가 `CancelledError`로 취소되면 `send_soon`으로 `tool_call_update(ok=false, "중지되었습니다")`를 보내 카드가 "실행 중"으로 남지 않게 하고 예외는 재전파한다. | `_emit_tool_end_cancelled`, `_delegate` except 분기 | — |
| 턴 활동 계수 | 위임 왕복 완료마다 `turn_tool_calls`를 올린다(barren 판정·턴 요약 근거). | `_delegate`, `_read_server_spool` | — |

---

#### 카테고리 6. 웹 도구 (web_search · web_fetch)
폐쇄망 서버 대신 인터넷이 되는 클라 PC에서 웹 검색·본문 읽기를 수행한다.

| feature | 설명 | 위치(모듈·주요 심볼) | 노브(.env 등) |
|---|---|---|---|
| `web_search` 위임 도구 | DuckDuckGo 무API키 검색을 클라 `WebSearch`로 위임. 설명문에 "한 번 실패했다고 포기하지 마라 — 다른 검색어로 재시도, 실패 사실을 밝혀라"를 각인. 내장 `WebSearch`를 shadow. | `registry.DELEGATED` `web_search` | — |
| `web_fetch` 위임 도구 | URL 본문 전문 읽기를 클라 `WebFetch`로 위임. 내장 `WebFetch`를 shadow. | `registry.DELEGATED` `web_fetch` | — |
| 근거 우선순위 지침 | 시스템 프롬프트에 "①지식베이스 → ②웹 검색/본문 → ③보안정책 차단 시 반복 금지 → ④일시적 실패(503 등)로 포기 금지"를 명시. | `prompts.DEEPASSIST_TOOL_GUIDE` `[웹 검색·전문 읽기]` | — |

---

#### 카테고리 7. 문서 RAG (서버직접 knowledge MCP + `rag/`)
마크다운 기술문서를 벡터 DB에서 의미 검색해 근거로 준다. 위임하지 않고 서버에서 실행.

| feature | 설명 | 위치(모듈·주요 심볼) | 노브(.env 등) |
|---|---|---|---|
| `mcp__knowledge__rag_search` 도구 | 레지스트리 `KNOWLEDGE` 스펙에서 `@tool`을 만들어 `create_sdk_mcp_server(name="knowledge")`로 등록. 세션을 받지 않는다(자격증명이 세션이 아니라 게이트웨이 키). | `tools/knowledge.py` `build_knowledge_server`, `_make_knowledge_tool` | — |
| 이벤트 루프 비차단 + 호출 직렬화 | rag 호출(FAISS+임베딩/리랭커 HTTP)을 `asyncio.to_thread`로 offload하고, `rag/`의 락 없는 전역 캐시를 `threading.Lock`으로 직렬화. 지연 import는 락 밖. | `_call`, `_call_sync`, `_rag_lock`, `_rag` | — |
| rag 의존성 미설치 graceful | langchain·faiss가 없어도 서버가 뜨고, 도구 호출 시 "[knowledge] RAG 사용 불가(의존성 미설치?)" 문자열을 돌려준다. | `_rag` 지연 import | — |
| 게이트웨이 키 주입(호출 단위) | 임베딩·리랭커 API Key로 사용자 프로바이더 키가 아니라 `DEEPASSIST_LITELLM_KEY`를 **호출 시점에** 읽어 넘긴다(vLLM 선택 시 키 입력란이 없어 검색이 죽던 문제 제거, ADR-0012). | `_rag_api_key`, `config.LITELLM_PROXY_KEY` | `DEEPASSIST_LITELLM_KEY` |
| 호출 단위 Config(ContextVar) | `load_config(api_key)`로 만든 frozen `Config`를 `use_config()`로 활성화하고, 임베딩 프록시가 호출 순간 `active_config()`로 조회 — 캐시된 인스턴스에 키가 남지 않는다. repr은 키를 마스킹. | `rag/config.py` `Config`, `load_config`, `use_config`, `active_config`; `rag/base.py` `_RuntimeEmbeddings` | `EMBEDDING_URL`·`EMBEDDING_MODEL`·`RERANKER_URL`·`RERANKER_MODEL`·`RAG_HTTP_TIMEOUT` |
| 설정 문제를 사람 말로 보고 | 키/임베딩 URL/모델이 비면 예외 대신 안내 문자열(`❌ …`)을 돌려준다 — 트레이스백은 모델이 원인 모른 채 재시도하게 만든다. | `Config.problem`, `search_knowledge` | — |
| 리랭커 미설정 기동 경고 | `RERANKER_URL/MODEL`이 비면 검색은 돌지만 정밀도가 떨어진다는 경고를, 값이 경로처럼 보이면(옛 로컬 모델 경로) 그 사실을 기동 시 WARNING으로 알린다. | `rag/config._startup_warnings` | `RERANKER_URL`·`RERANKER_MODEL` |
| OpenAI 호환 임베딩(원격) | `langchain_openai.OpenAIEmbeddings`로 `EMBEDDING_URL`에 요청. tiktoken 토큰화를 꺼 원문 문자열을 보낸다(vLLM·TEI 호환). | `_RuntimeEmbeddings._client` | `EMBEDDING_URL`·`EMBEDDING_MODEL` |
| OpenAI 호환 리랭커(원격) | `RERANKER_URL`에 직접 POST. `results`/`data`·`relevance_score`/`score` 양쪽 형태·숫자 문자열을 받고, 범위 밖 index는 버리되 경고. 요청보다 적게 돌아오면 원본 순서로 채우고 이전 질의의 `rerank_score`를 지운다. 실패 시 원본 상위 top_k로 폴백. | `rag/base.py` `run_reranker`, `_parse_rerank_results`, `rerank_documents`, `RERANK_DOC_MAX_CHARS` | 위 |
| 하이브리드 검색(BM25+FAISS 앙상블) | `EnsembleRetriever`(가중 0.4/0.6)로 BM25와 FAISS를 합치고, 검색마다 `set_k()`로 **양쪽** 후보 수를 맞춘다(리랭커 켜짐 시 top_k×2). | `BaseRAG._setup_ensemble`, `set_k`, `MarkdownRAG.retrieve` | (`rag/config.DEFAULT_TOP_K`=8, `registry` `extra_kwargs`에 복제) |
| 희귀 용어 pinned 검색 | 쿼리에서 Requirement ID(`STD-LOG-24`류)·약어·대문자 토큰을 뽑아 `term_index`에 직접 매칭된 문서를 상위 고정(top_k의 50%까지, 초과 시 리랭커로 선별). term_index 없는 외부 DB는 건너뛰고 앙상블→rerank만. | `MarkdownRAG._pinned_by_terms`, `_extract_terms`, `TERM_INDEX_MAX_HITS`, `MAX_TERM_RATIO`; `rag/constants._REQ_ID_RE` | — |
| 헤더 경계 청킹·용어 인덱스 구축 | 마크다운을 헤더 경계(1000~3000자)로 나누고 TOC를 건너뛰며, 청크별 requirement id·약어를 뽑아 `term_index.pkl`·`doc_meta.pkl`을 원자적으로(임시파일→`os.replace`) 저장. BM25 pkl·FAISS도 저장. | `rag/markdown.py` `_split_md_by_header_boundary`, `_find_content_start`, `MarkdownRAG.build_db_from_files`; `BaseRAG._save_vector_stores`, `FAISS_BATCH_SIZE` | — |
| BM25 전처리(ID 하이픈 보존) | `TEL-6` 같은 ID의 하이픈을 보존한 채 소문자화. `rag.bm25_preprocessor` 재노출을 유지해 기존 `.pkl` 로드 호환. | `rag/utils.bm25_preprocessor`, `rag/__init__.py` | — |
| 다중 DB fan-out + RRF 병합 | `db_path` 미지정 시 쿼리 텍스트에서 DB명/폴더명 키워드가 독립 토큰으로 매칭되는 DB를 고르고(없으면 전부), 여러 DB면 각각 검색 후 Reciprocal Rank Fusion으로 합친다. | `rag/search.py` `_search_text`, `_match_dbs_by_query`, `_keyword_in_query`, `_rrf_merge`, `_list_all_dbs` | `KNOWLEDGE_BASE_DIR` |
| 폐기된 코드 RAG DB 격리 | `symbol_index.pkl`/`project_meta.pkl`이 있는 DB는 목록·로드에서 제외해 마크다운 검색 결과 오염을 막는다. 외부 RAG DB(FAISS+BM25만)는 `external`로 목록에 남긴다. | `_is_code_db`, `_list_all_dbs`, `MarkdownRAG.is_db_exists` | — |
| 중단된 구축 DB 경고 | `doc_meta.pkl`은 있는데 `term_index.pkl`만 없으면 구축이 중단된 흔적으로 보고 WARNING(외부 DB와 구분). 손상된 인덱스는 조용히 빈 값으로 갈아치우지 않고 예외를 올린다. | `MarkdownRAG.load_db` | — |
| 결과 포맷(출처 메타) | `[결과 N] 문서 | 파일 | 섹션 | 페이지` 헤더와 본문으로 포맷해 모델이 인용할 수 있게 한다. | `_format_results` | — |
| DB 인스턴스 캐시 | 같은 `db_path`의 FAISS 인덱스를 프로세스 안에서 재로드하지 않는다(키는 캐시에 없음). | `rag/search._rag_cache`, `_load_and_search` | — |
| RAG CLI(`python -m rag`) | `build`/`query`/`list`/`interactive`/테스트 스위트. API Key는 getpass 프롬프트 또는 `--api-key`. 서버와 같은 `build_knowledge_db` 함수를 지난다. | `rag/__main__.py` `_cmd_build`, `_cmd_query`, `_cmd_list`, `_require_api_key` | — |
| RAG 결과 크기 관측 | 서버직접 도구도 위임 도구와 같은 규칙으로 `note_tool_output_size("rag.…")`를 락 밖에서 부른다. | `tools/knowledge._call_sync` | `DEEPASSIST_TOOL_OUTPUT_WARN_CHARS` |

---

#### 카테고리 8. 에이전트 오케스트레이션 — `query()` 옵션 조립 · 프롬프트 · 컨텍스트 주입
SDK를 core agent로 두고 DeepAssist는 옵션 조립과 프롬프트 보강만 한다.

| feature | 설명 | 위치(모듈·주요 심볼) | 노브(.env 등) |
|---|---|---|---|
| `ClaudeAgentOptions` 조립 | 모델·`system_prompt`(preset `claude_code` + append)·`disallowed_tools`·`allowed_tools`·`mcp_servers`(위임+knowledge+외부)·`permission_mode`·`skills`·`include_partial_messages`·`max_buffer_size`·`stderr` 콜백·`setting_sources=[]`·`env`·`cwd`·`resume`을 한 곳에서 만든다. SDK 지연 import. | `orchestrator.Orchestrator._build_options` | `DEEPASSIST_PERMISSION_MODE`·`DEEPASSIST_SKILLS`·`DEEPASSIST_STREAM_PARTIAL`·`DEEPASSIST_SDK_MAX_BUFFER_BYTES` |
| 도구 사전승인 목록 파생 | `mcp__deepassist__<tool>`(승인 게이트 대상 제외)·`mcp__knowledge__<tool>`·외부 MCP `mcp__<server>__*` glob·서브에이전트 스폰/회수 도구를 `allowed_tools`로 조립. | `_build_options` `allowed`, `config.DELEGATED_PREFIX` | `DEEPASSIST_APPROVAL_TOOLS`·`DEEPASSIST_MCP_SERVERS`·`DEEPASSIST_ALLOW_SUBAGENTS` |
| 외부 MCP 서버 병합·통째 승인 | `.env` JSON(stdio/http)을 SDK `mcp_servers`에 병합하고 `mcp__<name>__*`로 사전승인(introspection 불필요). | `_build_options` `mcp_servers.update`, `config.MCP_SERVERS` | `DEEPASSIST_MCP_SERVERS` |
| CLI settings 미로드(`setting_sources=[]`) | `skills` 지정 시 SDK가 자동으로 `~/.claude/settings.json`을 읽어 `env` 블록이 우리 env를 덮던 사고(다른 엔드포인트로 나감)를 막는다. | `_build_options` `setting_sources` | — |
| SDK cwd 고정 자리표시자 | 클라 경로가 아닌 서버의 빈 공유 디렉토리를 cwd로 준다(세션별 분할은 프로젝트 디렉토리 영구 증식 때문에 폐기). | `Session.agent_cwd`, `ensure_agent_cwd`, `config.AGENT_CWD` | `DEEPASSIST_AGENT_CWD` |
| 멀티턴 `resume` | 직전 턴의 메인 SDK 세션 id를 `resume` 옵션으로 넣어 대화 맥락을 잇는다. | `_build_options` `opts["resume"]`, `Session.sdk_session_id` | — |
| 제품 정체성 각인 | "G-TAS DeepAssist" 자기소개 블록을 프롬프트 맨 앞에 append(preset 교체 금지 — 작업 지침 보존). | `prompts.DEEPASSIST_IDENTITY` | — |
| 위임 도구 사용 지침 | 슬래시 경로·공백 허용·완결 JSON 인자·폴더 리뷰 절차(glob→read)·"경로 없다고 나올 때" 규칙·RAG 근거 규칙·웹 우선순위·서브에이전트 알림 흐름을 프롬프트로 각인. | `prompts.DEEPASSIST_TOOL_GUIDE` | — |
| 세션 컨텍스트 문단(OS·워크스페이스) | `[현재 세션] 사용자 PC OS: … · 워크스페이스: …`와 OS별 경로 형식·셸 안내를 런타임에 덧붙여 "Linux라서 Windows 경로 못 읽는다"는 거부를 없앤다. | `env_notes.session_context_note`, `os_label` | — |
| 실측 런타임 안내(python3/python/node) | 클라가 실측 보고한 인터프리터 경로만 프롬프트에 싣고(제어문자 제거·512자 초과는 통째 버림·알려진 키만), 실측했는데 하나도 못 잡았으면 "모른다 — `command -v`로 확인하라"를, 실측 자체가 없으면 침묵. 실측 범위(셋뿐)를 함께 밝혀 git·npm까지 "없다"로 일반화하지 않게 한다. | `env_notes.format_interpreters`, `interpreter_note`, `probe_failed_note`, `INTERPRETER_KEYS`, `INTERPRETER_VALUE_MAX` | — |
| 첨부 컨텍스트 주입 | 선택 코드 스니펫은 `### 파일 (a-b)` 코드블록으로 인라인, 첨부 경로는 슬래시 표기 목록으로 제시(폴더면 glob 안내). 서버는 파일을 열지 않는다. | `Orchestrator._augment_prompt` | — |
| 프롬프트 본문 경로 확인 규칙 | 프롬프트에 절대경로 형태(드라이브·`~/`·POSIX 2단계 이상, URL 제외)가 있으면 "아직 확인되지 않은 문자열이다 — 없으면 glob으로 찾고, 못 찾으면 사용자에게 알려라" 규칙을 덧붙인다. | `_augment_prompt`, `_TEXT_PATH` | — |
| 실행 대상(프로바이더·모델) 해석 | `llm/registry.resolve()`로 접속 정보를 얻고, 모델이 비면 `DEEPASSIST_MODEL`로 최종 폴백. 그것도 비면 WARNING("LiteLLM 404가 날 것")을 남기되 임의 모델명을 채우지 않는다. | `orchestrator._resolve_target` | `DEEPASSIST_MODEL` |
| 자격증명 없음 사전 거부 | 키가 필요한 프로바이더인데 클라 입력도 `.env`도 비면 SDK를 띄우기 전에 `error(code=missing_credential)`로 안내하고 종료 통지. 문구에 "클라이언트 값 없음 / 서버 .env 없음"을 갈라 적는다. | `llm/env.MissingCredential`, `Orchestrator.run` except 분기 | — |
| 매 턴 접속 설정 로그(마스킹) | "query 시작 — base_url/model/auth(마스킹)/서브에이전트 허용 여부"를 INFO로 남겨 에이전트가 어디로 나갔는지 관측. | `Orchestrator.run`, `llm/env.redact_env` | — |
| 승인 게이트 배선(§11 미검증) | `APPROVAL_TOOLS`에 든 도구는 `allowed_tools`에서 빼고 `can_use_tool` 콜백 + `PreToolUse` keep-alive 훅 + 스트리밍 입력으로 클라에 `approval_request`를 보내 `approval_response{decision}`를 기다린다. 비어 있으면(기본) 경로 전체를 건너뛴다. | `_make_can_use_tool`, `_keepalive_hook`, `_as_user_stream` | `DEEPASSIST_APPROVAL_TOOLS` |
| SDK 미설치 시 graceful | SDK import 실패여도 서버가 부팅되고 `user_message`에서만 `error(code=sdk_missing)`+종료 통지를 보낸다. | `orchestrator._SDK_OK/_SDK_ERR`, `run` | — |

---

#### 카테고리 9. 스트리밍 · 진행 표시
답변이 타이핑되듯 흐르고, 도구가 도는 동안 카드가 서며, 추론 구간은 채널로 분리된다.

| feature | 설명 | 위치(모듈·주요 심볼) | 노브(.env 등) |
|---|---|---|---|
| 토큰 델타 스트리밍(기본 on) | `include_partial_messages`로 `StreamEvent`를 받아 `content_block_delta/text_delta`를 `agent_text(delta=true)`로 흘린다. 서브에이전트 내부 델타는 메인 답변에 섞지 않는다. | `Orchestrator._translate` StreamEvent 분기, `textstream.AgentTextEmitter.stream_delta` | `DEEPASSIST_STREAM_PARTIAL`(1) |
| 델타 병합(타이머 없음) | 토큰마다 프레임을 보내지 않고 "누적 400자 또는 경과 창"에 도달할 때 flush. 블록 종료·메시지 종료·턴 종료에서 남김없이 flush해 버퍼에 갇히는 텍스트가 없다. 부하 시 창을 키우는 것이 1차 완화. | `AgentTextEmitter._maybe_flush`, `flush`, `_FLUSH_CHARS` | `DEEPASSIST_STREAM_COALESCE_SEC`(0.04) |
| 완결/델타 경로 중복 억제 | 델타로 이미 나간 텍스트 블록 수(`_streamed_blocks`)를 세어 완결 `AssistantMessage`의 같은 순번 블록을 다시 보내지 않는다. 스트리밍이 꺼지면 항상 0이라 종전 동작과 동일. | `AgentTextEmitter.emit_block`, `message_done` | — |
| 세그먼트 식별자(`block_id`) | 턴 단위 단조 증가 id로 클라가 덮어쓰지 않고 이어붙일 수 있게 하고, 채널이 바뀌면 새 id를 발급한다. | `Session.next_text_block_id`, `AgentTextEmitter._queue` | — |
| `<think>` 추론 채널 분리(서버 SSOT) | `<think>`/`<thinking>` 구간을 지우지 않고 `reasoning` 채널로 분류해 UI가 접힌 영역에 보여준다. 스트리밍 경계에 걸린 태그 접두사는 다음 입력까지 보류, 여는 태그는 블록 맨 앞에서만 인정(본문 속 언급은 글자로 취급), 닫히지 않으면 reasoning으로 마감. | `reasoning.ThinkSplitter`, `split_text`, `_partial_tag_suffix_len`, `ANSWER/REASONING` | — |
| 도구 실행 시작/종료 카드 | 위임 왕복 직전에 `tool_call_start{call_id, tool, args}`, 모든 종료 경로(성공·실패·타임아웃·취소·턴종료)에서 `tool_call_update{ok, preview(400자), duration}`를 보낸다. 시작 전 텍스트 버퍼를 flush해 타임라인 순서 역전을 막는다. | `tools/delegated._emit_tool_start`, `_emit_tool_end`; `protocol.tool_call_start/update`, `TOOL_PREVIEW_MAX_CHARS` | — |
| 연결 uuid 네임스페이스 `call_id` | `tc-<세션uuid>-<n>` 형식으로 재접속 후에도 webview의 옛 카드와 충돌하지 않는다. 턴 경계에서 일련번호를 리셋하지 않는다(지각 결과 대비). | `Session.open_tool_call`, `close_tool_call`, `_tool_call_seq` | — |
| 고아 pending 카드 마감 | 턴 종료 시 남은 `open_tool_calls`를 "턴이 종료되어 결과를 받지 못했습니다"로 마감해 영원히 도는 카드를 없앤다. 이 정리가 `agent_complete`를 막지 않도록 감싼다. | `Orchestrator.finish_turn` | — |
| 서브에이전트 라이브 패널 이벤트 | `agent_activity{event: start/progress/end, agent_id, name, status, detail, tool_count, duration}`로 서브에이전트 스폰·진행·종료를 UI에 노출. | `subagent.begin_subagent`, `emit_subagent_progress`, `note_background_ack`, `note_task_progress`, `end_subagent` | — |
| 상태 메시지(`status_update`) | "서브에이전트 N개의 완료를 기다리는 중", "수집한 결과를 종합하는 중", "중지됨" 등 진행 상태를 알린다. | `Orchestrator.run`, `_synthesize`, `finish_turn` | — |
| 미분류 SDK 타입 관측(턴당 1회, 상한 12) | 분류 못 한 메시지/블록/델타/StreamEvent 종류를 턴당 1회 INFO로 남겨 SDK 업그레이드·ThinkingBlock 수신 여부를 관측한다. | `Session.note_unclassified`, `_UNCLASSIFIED_LOG_CAP`, `_translate` else 분기 | — |

---

#### 카테고리 10. 서브에이전트 라이프사이클 · 산출물 회수
SDK가 스폰하는 서브에이전트를 정의·통제하지 않고 관측·drain·회수만 한다.

| feature | 설명 | 위치(모듈·주요 심볼) | 노브(.env 등) |
|---|---|---|---|
| 스폰+회수 도구 한 세트 사전승인 | `Agent`/`Task` 스폰과 `TaskList/TaskOutput/TaskGet/TaskStop/TaskCreate/TaskUpdate/SendMessage/Agent*` 회수 도구를 함께 승인(스폰만 열면 "결과가 모이는 대로 정리하겠다"로 끝나던 사고 제거). kill switch로 끄면 둘 다 disallowed. | `subagent._SUBAGENT_TOOL_NAMES`, `_SUBAGENT_HARVEST_TOOLS`, `_SUBAGENT_READ_TOOLS`; `_build_options` | `DEEPASSIST_ALLOW_SUBAGENTS`(1) |
| 스폰 관측(ToolUseBlock) | 메인 세션 `Agent`/`Task` ToolUseBlock을 보고 `active_agents`에 등록, `agent_activity start` 발송, `turn_agents_spawned` 증가. 요청 인자 `run_in_background`는 신뢰하지 않고 기록만. | `subagent.begin_subagent`, `subagent_label` | — |
| 백그라운드 ack 판정(소요시간 기준) | 1초 미만에 돌아온 성공 ToolResult는 완료가 아니라 "띄웠다" ack로 보고 살려 둔다(종료로 세면 턴이 조기 종료). | `subagent.note_background_ack`, `_SUBAGENT_ACK_SECONDS`, `_translate` UserMessage 분기 | — |
| CLI 태스크 이벤트 관측 | `task_started`(tool_use_id↔task_id 매핑, 모르는 id면 SendMessage 재개로 보고 새 항목 생성)·`task_progress`·`task_notification`(종료+summary)·`task_updated`(마감하지 않고 notification 대기)·`background_tasks_changed`(live 집합)를 subtype으로 분기해 받는다(클래스명 무관). | `_translate` `_TASK_EVENT_SUBTYPES` 분기; `subagent.note_task_started/progress/terminal`, `note_background_tasks`, `_AGENT_TASK_TYPES`, `_BG_TASK_TERMINAL` | — |
| 놓친 종료 알림 대조 마감 | live 목록에서 5초 넘게 빠져 있는데 알림이 안 온 서브에이전트를 `incomplete`로 마감(changed→notification 순서라 즉시 마감하면 summary를 잃는다). | `subagent.reconcile_missing_agents`, `_BG_RECONCILE_GRACE_SECONDS` | — |
| 종료 게이트(`_end_gate`) | 터미널 ResultMessage 뒤에도 ①진행 중 위임 왕복 ②진행 중 서브에이전트 ③마지막 알림 뒤 모델의 후속 턴(무활동 180초까지)이 남아 있으면 턴을 닫지 않는다 — 완료 알림이 같은 CLI 프로세스 안에서만 모델을 깨우기 때문. | `Orchestrator._end_gate`, `_NOTIFICATION_FOLLOWUP_SECONDS` | — |
| drain 루프(무활동 예산·절대 상한) | `__anext__`를 Task로 감싸 0.5초 폴링하며 게이트를 재평가(async generator 손상 없이). 메인 스트림 활동마다 무활동 창(1800초)을 연장하되 절대 상한(3600초)으로 클램프. 예산 초과는 WARNING. | `Orchestrator.run` 루프, `_DRAIN_BUDGET_SECONDS`, `_DRAIN_POLL_SECONDS`, `_SUBAGENT_COLLECT_MAX_SECONDS` | — |
| 후속 ResultMessage로 최종 답변 갱신 | 터미널 이후의 ResultMessage는 완료 알림에 깨어난 모델의 종합 답변이므로 최종 답변을 그것으로 갱신한다(옛 "서브에이전트 산출물" 오인 제거). | `Orchestrator.run` `if saw_result:` 분기 | — |
| resume 프리앰블 빈 ResultMessage 무시 | `num_turns=0`·본문 없음·AssistantMessage 미관측인 성공 결과는 모델 발화 전 프리앰블로 보고 턴 종료로 삼지 않는다. | `_translate` ResultMessage 분기, `Session.turn_saw_assistant` | — |
| 루프 종료 사유 1줄 확정 | `stream_end`/`gate_clear`/`drain_budget`을 ResultMessage 수·알림 수·수집 건수·잔여와 함께 남긴다(예산 만료는 WARNING). | `_LOOP_EXIT_LABELS`, `_LOOP_EXIT_TRUNCATED` | — |
| 산출물 스트림 수집(폴백용) | 완료 알림의 `summary` 또는 동기 ToolResult 본문을 `collected_outputs`에 담아 둔다(모델이 종합한 경우엔 쓰지 않는다). ToolResult content는 어떤 형태(str/list/dict/블록 객체)여도 예외 없이 문자열화. | `subagent.end_subagent`, `_stringify_tool_result`, `Session.collected_outputs` | — |
| 트랜스크립트 디스크 폴백 회수 | 스트림 수집이 0건이면 `<CLAUDE_CONFIG_DIR>/projects/*/`에서 ①서브에이전트 자기 세션 파일 ②부모 파일의 sidechain 구간 ③`<메인sid>/subagents/agent-*.jsonl`(현행 CLI) 순으로 마지막 assistant 발화를 건진다. 이번 턴 갱신 파일(mtime)만, 우리 세션 파일이 언급하는 id만(남의 대화 배제), 파일 32개·건당 20,000자 상한. `to_thread`로 offload. | `transcript.harvest_from_transcripts`, `_read_transcript_outputs`, `_scan_transcript_session_ids`, `_HARVEST_MAX_CHARS/_FILES`, `_HARVEST_MTIME_SLACK_SECONDS` | — |
| 산출물 종합(`_synthesize`) | 모델이 종합하지 못한 산출물을 `resume`으로 같은 세션에 되먹여 최종 답변을 완성시킨다(180초 예산, 300자 미만이면 부실로 폴백). 실패 시 원문 이어붙이기(예고문 300자 미만이면 버리고 산출물을 본문으로). | `Orchestrator._synthesize`, `_SYNTHESIS_BUDGET_SECONDS`, `turn_summary._PLACEHOLDER_MAX_CHARS`, `transcript._dedupe_outputs` | — |
| 모델 반영 여부 판정 | 알림이 온 CLI에서는 "마지막 알림보다 늦은 ResultMessage가 있는가", 알림 없는 옛 CLI에서는 "회수 도구를 실제로 불렀는가(`turn_harvests`)"로 갈라 서버 수집분 중복 삽입을 막는다. | `Orchestrator.run` `model_integrated`, `Session.last_notification_at/last_result_at` | — |
| 세션 id 두 집합 관리 | `sdk_session_id`(resume 대상, 터미널 이후 잠금·서브에이전트 id 제외)와 `sdk_session_ids`(회수 대상, 본 것 전부)·`turn_sdk_session_ids`(이번 턴 폴백 대상)·`subagent_sdk_session_ids`를 분리 관리. 어느 메시지로 오든 `_translate` 상단에서 한 번 기록. | `Session.note_sdk_session`, `lock_sdk_session`, `_sid_locked` | — |
| 회수/스폰 도구 실패 별도 경고 | 메인 세션 ToolResult `is_error`에 도구명을 붙여 남기고(`turn_tool_uses` 매핑, 상한 512), 그것이 스폰/회수 도구면 승인 누락·도구명 드리프트 의심으로 별도 WARNING. | `_translate` UserMessage 분기, `_TURN_TOOL_USE_CAP`, `Session.turn_failed_tool_ids` | — |
| 턴 종료 시 잔여 에이전트 flush | 중지·예산 초과로 남은 `active_agents`를 `incomplete`로 마감해 UI 라이브 타이머 좀비를 없앤다. | `finish_turn` → `end_subagent(incomplete=True)` | — |

---

#### 카테고리 11. 턴 종료 · 오류 처리 · 턴 요약 관측
어떤 경로로 끝나든 `agent_complete`가 정확히 1회 나가고, 오류는 원문을 보존한 채 사용자에게 도달한다.

| feature | 설명 | 위치(모듈·주요 심볼) | 노브(.env 등) |
|---|---|---|---|
| 멱등 종료 통지(`finish_turn`) | `turn_done` 가드로 정상·중지·오류·연결종료 어느 경로에서도 `agent_complete{response, modified_files, diffs, metrics, stopped}`를 1회만 보낸다. handler(즉시)와 run()(정리 후) 양쪽에서 안전. | `Orchestrator.finish_turn`, `Session.turn_done` | — |
| 종료 전 잔여 텍스트 flush | `agent_complete` 뒤에 도착한 델타는 클라가 버리므로 먼저 `session.text.finish()`를 부른다(실패해도 통지 진행). | `finish_turn`, `AgentTextEmitter.finish` | — |
| 와이어 metrics 화이트리스트 | SDK `usage`(형태 미보장)를 싣지 않고 `num_turns`만 열거해 보낸다. 로그용 `usage`는 소스에 남긴다(관측 유지). | `finish_turn` `wire_metrics` | — |
| `agent_complete` 전송 실패 재시도 | 직렬화 실패 등으로 전송이 실패하면 어떤 키가 문제였는지 진단해 로그하고 최소 페이로드로 한 번 더 보낸다(완전 무음 방지). | `finish_turn` try/except, `_unserializable_keys` | — |
| 예외 → 사용자 오류 프레임 | 실행 예외를 `error{code, message}`로 보내되 예외 원문(`타입: 메시지`)을 지우지 않고 확정 가능한 원인만 안내를 덧붙인다. 그 뒤 종료 통지. | `Orchestrator.run` except, `_classify_agent_error` | — |
| 오류 분류표(순서=우선순위) | `sdk_stream_broken`(버퍼 상한/JSON 디코드) → `llm_budget_exceeded` → `llm_context_length_exceeded`(401이 토큰 수에 섞이는 오탐 방지를 위해 auth보다 앞) → `llm_auth_failed` → `llm_rate_limited` → `llm_model_not_found`. 예외 경로와 ResultMessage 경로가 같은 표를 공유. | `orchestrator._ERROR_HINTS`, `_classify_error_text` | — |
| 오류 ResultMessage 사용자 통지 | `is_error` 또는 `subtype≠success`인 터미널 결과를 분류표+`_RESULT_ERROR_HINTS`(max_turns·error_during_execution)로 안내해 "오류 표시 없이 빈 답변"을 없앤다. `subtype is None`은 제외(필드명 변경 시 정상 턴 전부에 토스트 방지). | `_translate` ResultMessage 분기, `_RESULT_ERROR_HINTS`, `_TERMINAL_RESULT_SUBTYPES` | — |
| CLI stderr 꼬리 보존·출력 | SDK `stderr` 콜백으로 CLI 서브프로세스 stderr 마지막 N줄을 세션 링버퍼에 담고(턴마다 비움), 턴이 예외로 끝나면 WARNING으로 함께 남긴다. 한 줄도 없으면 그 사실도 남긴다. | `Session.note_cli_stderr`, `cli_stderr_tail`; `orchestrator._log_cli_stderr_tail` | `DEEPASSIST_CLI_STDERR_TAIL_LINES`(40) |
| SDK stdout 프레임 상한 완화 | `max_buffer_size`를 SDK 기본 1MB에서 8MB로 올린다(1MB 아래로는 내리지 않음). 완화이지 수정이 아니며 계측(출력 크기·stderr)이 본체. | `_build_options` `max_buffer_size`, `config.SDK_MAX_BUFFER_BYTES` | `DEEPASSIST_SDK_MAX_BUFFER_BYTES`(8388608) |
| 정산 → aclose 정리 순서 | 루프 종료 후 진행 중 위임 왕복을 60초 정산(중지면 0초) → `__anext__` 태스크 취소 → SDK `aclose()`. aclose 실패는 삼키지 않고 WARNING(SDK가 살아남으면 서브에이전트가 계속 도는 원인). | `Orchestrator.run` `finally`, `_SETTLE_GRACE_SECONDS` | — |
| 턴 종료 요약 1줄 | 위임도구 횟수·실패 건수·서브에이전트 스폰/상태·완료알림·산출물 회수/상태조회/서버수집/서브세션id·수정파일·응답 길이·`num_turns`·토큰 usage·중지 여부를 한 줄로 남긴다. | `turn_summary.log_turn_summary`, `format_usage` | — |
| barren("산출물 없이 종료") 판정 | 실질 응답(300자↑)·성공한 생산적 도구(스폰/조회/TodoWrite·실패 시도 제외)·수정 파일·회수·서버수집·done 에이전트가 **모두** 없으면 barren. 일을 시작했던 턴(`attempted`)만 WARNING으로 올리고 "도구 실패 후 포기"와 "실패 없이 시작만 하고 끝남"을 문구로 가른다. 인사 턴은 INFO. | `log_turn_summary` `barren`, `attempted`, `subagent._NON_PRODUCTIVE_TOOLS` | — |
| 서브에이전트 회수 성패 로그 | 알림이 온 턴은 "모델이 알림 뒤 답변을 갱신했는가", 알림 없는 턴은 "서버 안전망이 건졌는가 / 상태조회만 하고 끝났는가 / 알림 0건"으로 갈라 INFO/WARNING. | `log_turn_summary` 서브에이전트 분기 | — |
| 토큰 usage 관측(캐시 포함 입력합) | `input_tokens + cache_read + cache_creation`을 입력합으로 찍어 컨텍스트 창 점유를 추적(캐시분을 빼면 한도 예측 불가). 형태가 다르면 "해석 실패" 문구로 회귀를 드러낸다. | `turn_summary.format_usage`, `_usage_get`, `_USAGE_FIELDS` | — |
| max_turns 도달 경고 | `error_max_turns`로 끝나면 회수 절차가 잘렸을 수 있음을 WARNING으로 남긴다. | `_translate` ResultMessage 분기 | — |

---

#### 카테고리 12. keepalive · 끊김 · 세션 리소스 회수
연결이 끊기면 그 턴은 회수 불가이므로 keepalive는 턴 생존 계약이고, 세션이 끝나면 서버에 남긴 것을 스스로 치운다.

| feature | 설명 | 위치(모듈·주요 심볼) | 노브(.env 등) |
|---|---|---|---|
| keepalive 3계층 | ① uvicorn 프로토콜 PING(서버가 끊음) ② 앱 ping/pong(클라가 끊음) ③ 도구 heartbeat(끊지 않고 deadline만 연장). 셋을 함께 보는 것이 계약. | `main.py` `uvicorn.run`, `handler.py` `MT.PING`, `bridge.heartbeat` | `DEEPASSIST_WS_PING_INTERVAL/TIMEOUT`·`DEEPASSIST_TOOL_TIMEOUT/MAX_TIMEOUT` |
| 이벤트 루프 정체 실측 경고 | `asyncio.sleep(interval)`이 얼마나 늦게 깨는지 재어 임계 초과 시 WARNING(최악값 갱신 때만 수위 상승). 루프가 막히면 모든 세션의 왕복·heartbeat·중지·PONG이 함께 멈춘다는 사실을 추측이 아니라 수치로 판별. | `main._loop_lag_monitor` | `DEEPASSIST_LOOP_LAG_INTERVAL`(1)·`DEEPASSIST_LOOP_LAG_WARN`(1.0) |
| 연결 종료 시 턴 취소·통지 | `handle()`의 `finally`가 실행 태스크를 취소하고, `run()`의 `CancelledError` 경로가 `finish_turn(stopped=True)`를 멱등 호출한다. | `WSHandler.handle` `finally`, `Orchestrator.run` except CancelledError | — |
| 트랜스크립트 회수(`release`) | 연결 종료 시 이 세션이 본 SDK 세션 id 전부의 `projects/*/<sid>.jsonl|.json`을 지운다(안 지우면 모든 사용자 대화가 서버에 무기한 누적). sid는 `glob.escape`로 메타문자 방어. | `Session.release`, `transcript_paths` | (`CLAUDE_CONFIG_DIR` 고정) |
| 스풀 디렉토리 회수(3겹 안전장치) | `projects/*/<sid>/`(tool-results·subagents·workflows)를 `rmtree`하되 ①uuid 형식 이름만 ②심볼릭 링크 제외 ③realpath가 `projects/` 아래인지 재확인. 애매하면 남긴다. | `Session.spool_dirs`, `_SDK_SESSION_ID` | — |
| 회수 보류(정리 미완 시) | SDK 서브프로세스가 10초 내 안 끝나면 기록 중인 파일을 빼앗지 않고 회수를 보류·WARNING. | `WSHandler.handle` `settled` | — |
| 기동 시 구버전 잔여 디렉토리 정리 | `AGENT_CWD` 아래 `uuid4().hex` 형식 디렉토리만, 소유자 표식 pid가 살아 있으면(POSIX `os.kill(pid,0)`, 애매하면 살아있다고 봄) 건너뛰고 지운다. Windows에선 확인 자체를 안 한다. | `ws/session.prune_agent_cwd`, `_owner_pid`, `_pid_alive`, `_SESSION_DIR_NAME`, `_OWNER_FILE` | `DEEPASSIST_AGENT_CWD` |
| 공유 `AGENT_CWD` 보존 | 모든 세션이 공유하는 고정 cwd는 절대 지우지 않는다(실측: SDK가 여기에 아무것도 쓰지 않음). | `Session.agent_cwd` docstring, `release` | — |
| 종합 쿼리 세션 id도 회수 대상 등록 | `_synthesize`가 만든 SDK 세션 id와 트랜스크립트 스캔으로 알아낸 서브에이전트 id를 `note_sdk_session`에 넣어 회수에서 빠지지 않게 한다. | `_synthesize._run`, `harvest_from_transcripts` | — |

---

#### 카테고리 13. LLM 프로바이더 · 인증 · 모델 목록
프로바이더 지식을 registry 뒤로 감추고, 자격증명이 어디로 나가는지를 순수 함수 한 곳에서 결정한다.

| feature | 설명 | 위치(모듈·주요 심볼) | 노브(.env 등) |
|---|---|---|---|
| 프로바이더 레지스트리(SSOT) | `VllmProvider`·`OpenAIProvider` 두 인스턴스를 등록(무상태). 추가는 클래스 1개 + 1줄. `get`(대소문자 무시)·`default_provider`·`for_config`(폐기된 Ollama도 기본값으로 흡수)·`resolve`·`ui_meta`. | `llm/registry.py` `PROVIDERS`, `resolve`, `ui_meta` | `DEEPASSIST_DEFAULT_PROVIDER` |
| 값 해석 규칙(`resolve`) | base_url은 **언제나 서버 `.env`**(클라가 보낸 `base_url`·`vllm_url`·`openai_base_url`은 무시), 모델·키는 클라 입력 > `.env`. 키 출처(`client`/`env`/없음)를 진단용으로 보존. 연결 테스트와 실행이 같은 함수를 지난다. | `llm/base.LLMProvider.resolve`, `ResolvedTarget`, `api_key_source` | `OPENAI_BASE_URL`·`VLLM_BASE_URL`·`OPENAI_API_KEY`·`OPENAI_MODEL(S)`·`VLLM_MODELS` |
| Base URL `/v1` 정규화 | `.env` 표기 차이(`host:8080` vs `…/v1`)를 흡수해 호출부가 항상 `{base}/models`로 붙일 수 있게. 빈 값은 빈 값 유지. | `llm/base.normalize_base_url` | — |
| capabilities 기반 UI 메타 | `needs_api_key`·`exposes_endpoint` 두 플래그와 `default_url`(비공개면 아예 안 보냄)·`default_model`(목록 첫 항목, 없으면 `DEEPASSIST_MODEL`)·`models`(비어 있지 않으면 드롭다운)·`default_api_key`·`has_env_api_key`를 내려보내 vsix 재배포 없이 패널을 그린다. | `llm/base.Capabilities`, `LLMProvider.ui_meta`, `env_model`, `env_models` | 위 |
| vLLM 프로바이더 | 키 불필요·엔드포인트 비공개. 모델 목록은 `VLLM_MODELS`(첫 항목이 기본). | `llm/providers.VllmProvider` | `VLLM_BASE_URL`·`VLLM_MODELS` |
| OpenAI 프로바이더 | 키 필수·엔드포인트 공개. 목록 `OPENAI_MODELS`가 없으면 구형 단일 노브 `OPENAI_MODEL`(1개짜리 목록으로 승격하지 않음). | `llm/providers.OpenAIProvider` | `OPENAI_BASE_URL`·`OPENAI_MODELS`·`OPENAI_MODEL`·`OPENAI_API_KEY` |
| SDK 서브프로세스 env 조립(순수 함수) | `ANTHROPIC_BASE_URL`·`ANTHROPIC_MODEL`·small 모델·비필수 트래픽 차단을 넣고, byok면 프록시 키를 `ANTHROPIC_CUSTOM_HEADERS: x-litellm-api-key`로, 사용자 키를 `ANTHROPIC_API_KEY`로(키 불필요 프로바이더면 **제거** — vLLM으로 외부 키 누출 방지), 상속된 `ANTHROPIC_AUTH_TOKEN`은 pop. legacy면 프록시 키를 두 헤더 모두로. | `llm/env.build_agent_env`, `AgentEnvSpec.from_config`, `LITELLM_KEY_HEADER` | `ANTHROPIC_BASE_URL`·`DEEPASSIST_LITELLM_KEY`·`DEEPASSIST_AUTH_MODE`·`DEEPASSIST_SMALL_MODEL`·`CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` |
| 자격증명 마스킹 로그 | env의 토큰·키를 `***뒤4자리`로, 커스텀 헤더는 이름만 남긴다. `ResolvedTarget.redacted()`도 동일. | `llm/env.redact_env`, `ResolvedTarget.redacted` | — |
| 모델 목록 조회(LiteLLM 우선) | `fetch_models`가 LiteLLM `/v1/models`(Bearer 프록시 키)를 조회해 `vllm/`·`openai/` 접두사로 프로바이더별 그룹(접두사 없는 이름은 모든 그룹). 실패 시 프로바이더 엔드포인트 직접 조회로 폴백하되 에러 문자열을 함께 돌려준다. 구 메시지 `fetch_vllm_models`도 같은 경로. | `llm/__init__.fetch_models`, `llm/litellm_gateway.list_models`, `group_by_provider`; `handler.py` `MT.FETCH_MODELS` 분기 | `ANTHROPIC_BASE_URL`·`DEEPASSIST_LITELLM_KEY` |
| 연결 테스트 | 프로바이더 엔드포인트 `/models`를 직접 찔러 키 유무·응답·모델 미서빙(`사용 가능: …`)을 판정해 `test_llm_connection_result{ok, message}`로 답한다. 실행과 같은 `resolve()`를 지난다(LiteLLM 오설정은 잡지 않는다 — 의도). | `llm/__init__.test_llm_connection`, `OpenAICompatProvider.test_connection`, `list_models` | — |
| HTTP Fetcher 주입 seam | stdlib urllib을 `to_thread`로 offload하는 기본 Fetcher를 생성자로 주입 가능하게 해 테스트가 네트워크 없이 돈다. 4xx/5xx는 본문을 살려 전달. | `llm/base.urllib_fetch`, `Fetcher`, `LLMProvider.__init__`, `_get_json`, `DEFAULT_TIMEOUT` | — |
| LiteLLM 설정 샘플 | byok 전제(`forward_llm_provider_auth_headers`)를 갖춘 리포 밖 LiteLLM `config.yaml` 샘플과 curl 검증 절차를 제공. | `litellm.config.sample.yaml`, `.env.sample` 주석 | — |

---

#### 카테고리 14. 클라이언트 배포 · 자동 업데이트
폐쇄망에서 마켓플레이스 없이 서버 자신이 vsix 배포 채널이 된다(ADR-0008).

| feature | 설명 | 위치(모듈·주요 심볼) | 노브(.env 등) |
|---|---|---|---|
| `/api/client/latest` 매니페스트 | 검증 통과한 최신 빌드 정보(version·filename·sha256·size·notes·min_version)+`download_path`·`manifest_path`를 돌려준다. 미게시면 404(정상). 파일 IO는 `to_thread`. | `main.client_latest`, `client_dist.update_payload`, `DOWNLOAD_PATH`, `MANIFEST_PATH` | `DEEPASSIST_CLIENT_DIST_DIR` |
| `/api/client/download` vsix 서빙 | 매니페스트가 가리키는 vsix를 `FileResponse`로 내보낸다(호스트는 주지 않는다 — 클라가 붙어 있는 서버 주소에서 파생). | `main.client_download`, `client_dist.vsix_path` | 위 |
| 매니페스트 검증(신뢰 경계 밖) | JSON 객체·`N.N.N` 버전·경로 성분 없는 순수 `.vsix` 파일명(경로 순회 차단)·64자리 sha256·양의 정수 size·실물 존재·실제 크기 일치까지 검증. `min_version`은 형식 오류나 게시본보다 높으면 그 필드만 버린다. 왜 버렸는지 WARNING. | `client_dist.read_manifest`, `_reject`, `_VERSION_RE`, `_SHA256_RE` | — |
| 버전 비교(판단 보류) | `N.N.N` 형식이 아닌 값은 0(같음)으로 돌려 구버전 경고가 거짓으로 쏟아지지 않게 한다. | `client_dist.compare_versions` | — |
| `session_init.client_update` 통지 | 접속·재접속마다 매니페스트를 읽어 배포본이 있을 때만 필드를 추가한다(폴링 스케줄러 없이 핸드셰이크에 얹음). | `WSHandler.handle`, `_read_manifest_safely` | — |
| 매니페스트 읽기 시간 상한·예외 격리 | 네트워크 마운트가 응답하지 않아도 핸드셰이크가 막히지 않도록 3초 상한(`wait_for`)과 예외 격리(트레이스백 남기고 미게시 취급). | `handler._read_manifest_safely`, `client_dist.MANIFEST_READ_TIMEOUT` | — |
| `build_client.sh` 빌드+게시(기본) | Node 20+ 확인·의존성 설치·타입체크·esbuild·vsce 패키징 후 `dist/client/`에 게시. `--no-publish`·`--notes`·`--allow-no-url`·`PUBLISH_DIR`·`PUBLISH_NOTES`·`PUBLISH_MIN_VERSION`. 버전은 `package.json` 그대로(자동 증가 없음). | `build_client.sh` 옵션 파서·`PUBLISH-BEGIN~END` | `GTAS_SERVER_URL`·`GTAS_DIRECTORY_URL`(빌드 주입) |
| 게시 순서·원자성 | vsix를 `.part`로 쓰고 `mv` → sha256/size 계산 → `latest.json.tmp`를 node로 조립 후 `mv` → 그 다음에야 옛 vsix 삭제. 우리 배포 디렉토리임이 확실할 때만(`latest.json` 존재 또는 비어 있음) 정리. | `build_client.sh` `PUBLISH-BEGIN~END`, `MAY_PRUNE` | `PUBLISH_DIR` |
| 서버 URL 빌드 주입 + 출처 표시 | `.env`의 `GTAS_SERVER_URL` 한 줄만 뽑아(전체 source 안 함) esbuild define으로 굽고, 셸 환경변수가 우선했으면 그 사실을 경고한다. | `build_client.sh` URL 주입 블록 | `GTAS_SERVER_URL` |
| 주소 없는 vsix 게시 거부 | `GTAS_SERVER_URL`이 비면 빌드는 되지만 **게시를 거부**한다(`--allow-no-url`로만 강행). 받은 사람 PC에서만 나는 증상을 원천 차단. | `build_client.sh` `URLGUARD-BEGIN~END` | — |
| 신원 조회 URL 빌드 주입 | `GTAS_DIRECTORY_URL`을 같은 방식으로 굽는다. 비면 사번만 보고. | `build_client.sh` 신원 URL 블록 | `GTAS_DIRECTORY_URL` |
| 서버·클라 버전 정렬 | `deepassist/__init__.__version__`을 클라 `package.json` version과 같은 번호로 유지(테스트가 고정). | `deepassist/__init__.py`, `tests/test_version_alignment.py` | — |

---

#### 카테고리 15. 서버 부하 · 관측 · 진단 로그
"몇 명까지 초대해도 되는가"의 근거와, 사고 후 원인을 가를 수 있는 로그를 남긴다.

| feature | 설명 | 위치(모듈·주요 심볼) | 노브(.env 등) |
|---|---|---|---|
| 부하 게이지(`ServerLoad`) | 동시 접속·동시 턴의 현재값과 기동 이후 최고값·턴 누계·uptime을 `threading.Lock`으로 집계. `app.state`가 소유하고 `WSHandler`가 생성자로 받는다(모듈 전역 금지). 관측일 뿐 상한이 아니다. | `serverload.ServerLoad`, `snapshot`, `session_opened/closed`, `turn_started/ended` | — |
| 게이지 짝 불일치 경고 | 0 아래로 내려가려 하면 조용히 접지 않고 WARNING(기장 버그 노출). | `ServerLoad._drop` | — |
| 턴 계수를 태스크 수명에 결합 | `run_task.add_done_callback`으로 정상·예외·취소 어느 종료에서도 게이지가 내려간다. | `WSHandler.handle` `MT.USER_MESSAGE` 분기 | — |
| health `load` 노출 | `/api/health`가 게이지 스냅샷을 그대로 돌려준다(재기동 시 0). | `main.health` | — |
| 진단 신호 WARNING 원칙 | 판정에 쓰이는 신호(자격증명 없음·barren·예산 만료·도구 출력 과대·busy 거절·지각 결과·루프 정체)는 모두 WARNING 이상이라 기본 레벨에서 보인다. | `config.LOG_LEVEL` 주석, 각 모듈 | `DEEPASSIST_LOG_LEVEL` |
| 도구 위임 INFO 로그 | "도구 위임 → X {경로}" / "도구 완료 ← X (success, N자)" / "모델 도구 호출: X"를 INFO로 남긴다. | `tools/delegated._delegate`, `_translate` | — |

---

#### 카테고리 16. 테스트 · 계약 고정
네트워크·SDK 없이 도는 순수 계약만 덮는다(부분 커버리지). 셸 스크립트 블록은 마커로 잘라 실행한다.

| feature | 설명 | 위치(모듈·주요 심볼) | 노브(.env 등) |
|---|---|---|---|
| 브리지 왕복 계약 17건 | cross-loop 완료(별도 스레드에 두 번째 루프)·지각 결과·heartbeat 절대 상한 클램프·취소 재전파+정리+통지·close 시 대기자 깨우기·`is_disconnect` 분류. WS는 `send_json` 하나만 가짜로. | `tests/test_bridge_roundtrip.py` | — |
| 종료 통지·와이어 계약 | `agent_complete` 1회·직렬화 실패 재시도·`tool_call_start/update` 이벤트·텍스트 스트림 중복 억제·추론 분리. | `test_agent_complete_wire.py`, `test_tool_call_events.py`, `test_text_stream.py`, `test_reasoning_split.py` | — |
| 서브에이전트 라이프사이클·알림 | task_* 이벤트 처리·reconcile·완료 알림 대기·턴 요약 판정. | `test_subagent_lifecycle.py`, `test_subagent_notifications.py`, `test_turn_summary.py` | — |
| 오류 분류 우선순위 | 컨텍스트 초과와 스트림 파손이 서로를 삼키지 않는지 고정. | `test_context_overflow.py`, `test_stream_broken.py` | — |
| 도구 안내 판별력 | 없는 경로 2회째 추적·Bash 힌트(침묵 케이스 포함)·인터프리터 안내·스풀 읽기·`@tool` 스키마 required 목록. | `test_missing_path_tracking.py`, `test_bash_hint.py`, `test_interpreter_note.py`, `test_spool_read.py`, `test_tool_schema.py` | — |
| LLM env 누출 방지·레지스트리 | byok/legacy env 조립·vLLM 키 미주입 대조·프로바이더 resolve·모델 목록 파생·빈 `.env` 처리. | `test_agent_env.py`, `test_llm_registry.py`, `test_model_listing.py`, `test_config_blank_env.py` | — |
| RAG 설정·키 격리 | `DEFAULT_TOP_K` 복제 일치·ContextVar 격리(음성 대조)·knowledge 도구가 게이트웨이 키를 쓰는지. | `test_rag_config.py`, `test_knowledge_api_key.py` | — |
| 클라 배포 계약 | 매니페스트 검증·게시 순서/원자성(`PUBLISH` 블록 실행)·URL 가드(`URLGUARD` 블록 실행)·신원 헤더 이름/길이 양쪽 대조·클라 버전 로그·`.env.sample` 정합·버전 정렬·클라 테스트 스크립트. | `test_client_dist.py`, `test_client_publish.py`, `test_client_url_guard.py`, `test_client_identity.py`, `test_client_version_log.py`, `test_env_sample.py`, `test_version_alignment.py`, `test_client_test_script.py` | — |
| 세션·부하·문서 앵커 | 세션 리소스 회수·`ServerLoad` 주입 규칙·문서 앵커 유효성. | `test_session_release.py`, `test_server_load.py`, `test_doc_anchors.py` | — |

---

#### 프로토콜 메시지 유형 목록 (`deepassist/protocol.py` `MessageType`)

와이어 포맷: `{"type": <str>, "payload": <dict>}` (`encode`/`decode`).

##### 클라 → 서버

| 타입 | 뜻 |
|---|---|
| `user_message` | 사용자 프롬프트 + workspace·os·provider_config·attached_paths·attached_snippets → 턴 시작 |
| `tool_result` | 위임 도구 실행 결과(`id`·`output`·`success`·`side_effects`·`duration`) → `bridge.resolve` |
| `tool_progress` | 장시간 도구 heartbeat(클라 25초) → `bridge.heartbeat` |
| `stop_request` | 진행 중 턴 즉시 중지 |
| `approval_response` | 승인 게이트 응답(`decision`·`feedback`) |
| `workspace_metadata` | 클라 OS·셸·실측 인터프리터·`client_version` |
| `session_reset` | 세션 초기화(resume 대상 비움, 실행 중이면 취소) |
| `fetch_models` | 설정 패널 모델 목록 조회(`provider`) — 출처 LiteLLM `model_name` |
| `fetch_vllm_models` | 구 이름(구버전 vsix 호환) — 같은 경로로 처리 |
| `test_llm_connection` | 설정 패널 연결 테스트(`provider`·`api_key`·`model`; URL 필드는 무시) |
| `ping` | 앱 레벨 keepalive |

##### 서버 → 클라

| 타입 | 뜻 |
|---|---|
| `session_init` | 핸드셰이크: `config{model, permission_mode, providers, default_provider}` + (있을 때만) `client_update` |
| `fetch_models_result` | 모델 목록 응답(`id`·`models`·`error`) |
| `fetch_vllm_models_result` | 구 이름 응답(구버전 vsix 호환) |
| `test_llm_connection_result` | 연결 테스트 응답(`id`·`ok`·`message`) |
| `agent_text` | 답변 텍스트(`text`·`block_id`·`delta`·`channel: answer|reasoning`·`is_final`) |
| `agent_complete` | 턴 종료 통지(정확히 1회): `response`·`modified_files`·`diffs`·`metrics{num_turns}`·`stopped` |
| `agent_activity` | 서브에이전트 라이프사이클(`event: start|progress|end`, `agent_id`, `name`, `status`, `detail`, `tool_count`, `duration`) |
| `tool_request` | 워크스페이스 도구 위임(`id`·`tool_name`·`arguments`) |
| `tool_cancel` | 서버가 왕복을 포기했음(`id`·`reason`) — 클라는 실행 중단 |
| `tool_call_start` | 도구 실행 시작 카드(`call_id`·`tool_name`·`arguments`) |
| `tool_call_update` | 도구 실행 종료 카드(`call_id`·`ok`·`result_preview`(400자)·`duration`) — 모든 종료 경로 |
| `status_update` | 상태 문구(`message`) |
| `modified_file_diff` | 수정 파일 diff 즉시 발송(`file_path`·`diff`·`op`) |
| `approval_request` | 승인 게이트 요청(`id`·`tool_name`·`input`) |
| `error` | 오류 프레임(`code`·`message`) — code: `busy`·`sdk_missing`·`missing_credential`·`agent_error`·`sdk_stream_broken`·`llm_budget_exceeded`·`llm_context_length_exceeded`·`llm_auth_failed`·`llm_rate_limited`·`llm_model_not_found` |
| `pong` | 앱 레벨 keepalive 응답 |

---

#### 위임 도구 목록 (`deepassist/tools/registry.py` 기준)

모델 노출명은 `mcp__deepassist__<name>`. 타임아웃·heartbeat는 `_delegate`→`bridge.request(timeout=TOOL_TIMEOUT, max_timeout=TOOL_MAX_TIMEOUT)`로 **모든 위임 도구에 동일하게** 적용된다(기본 300초, heartbeat 연장, 절대 상한 1800초).

| 이름(mcp) | 클라 도구명 | 끄는 내장 도구 | 역할 | 인자 | 타임아웃/heartbeat |
|---|---|---|---|---|---|
| `bash` | `Bash` | `Bash` | 사용자 PC 셸에서 명령 실행. `timeout` 미지정 시 서버 `TOOL_TIMEOUT`을 실어 보냄. 실패 시 127/타임아웃/128/시그널 안내 주입. | `command` | 300s + heartbeat 연장, 상한 1800s |
| `read` | `Read` | `Read` | 파일 읽기(슬래시 경로). 서버 스풀 경로면 위임 없이 서버에서 직접 읽음(200,000자 상한). | `file_path` | 동일 |
| `write` | `Write` | `Write` | 파일 생성/덮어쓰기. 부수효과(`modified_files`/`diffs`) 세션 반영. | `file_path`·`content` | 동일 |
| `edit` | `Edit` | `Edit` | 문자열 치환. | `file_path`·`old_string`·`new_string` | 동일 |
| `glob` | `Glob` | `Glob` | 패턴으로 파일 경로 찾기. `path` 선택(생략 시 워크스페이스 루트). 출력 백슬래시→슬래시. | `pattern`(필수)·`path` | 동일 |
| `grep` | `Grep` | `Grep` | 정규식 내용 검색. `path` 선택. | `pattern`(필수)·`path` | 동일 |
| `web_search` | `WebSearch` | `WebSearch` | DuckDuckGo 무API키 웹 검색(클라 PC egress). | `query` | 동일 |
| `web_fetch` | `WebFetch` | `WebFetch` | URL 본문 전문 읽기(클라 PC egress). | `url` | 동일 |

##### 서버직접 지식 도구 (참고)

| 이름(mcp) | 역할 | 인자 | 실행 |
|---|---|---|---|
| `mcp__knowledge__rag_search` | 마크다운 문서 벡터 DB 의미 검색(`rag.search.search_knowledge`, `top_k=8`, 게이트웨이 키) | `query` | 서버 스레드(`to_thread` + `_rag_lock`), 위임·heartbeat 없음 |

### 4.3 Client — VSCode 확장(TypeScript + webview, `deepassist-vscode/`)

> 대상: `deepassist-vscode/` (VSCode 확장, TypeScript 확장 호스트 + 순수 JS webview). 명령/뷰/설정 ID는 형제 리포에서 재사용한 `gtas.*`를 유지하고 표시 이름만 DeepAssist. 서버와의 와이어 계약(`protocol.py` · `CLIENT_TOOL_NAME`)이 이 모듈의 존재 이유이며, 워크스페이스 도구는 전부 사용자 PC(Windows/Linux/macOS)에서 native 실행된다.
> 코드에서 직접 확인한 것만 적었다. 위치는 파일·심볼 이름으로 가리킨다(줄번호 없음).

---

#### 카테고리 1. 연결·재연결·keepalive·서버 주소
서버 WebSocket 연결의 수명 전체 — 주소 결정, 접속, 끊김 감지, 자동 재연결, 미전송 결과 보관을 책임진다.

| feature | 설명(무엇을 하는가, 왜 있는가) | 위치(파일·주요 심볼) | 설정(gtas.* 등) |
|---|---|---|---|
| 서버 주소 3단 우선순위 결정 | `gtas.serverUrl` 설정 > 클라 환경변수 `GTAS_SERVER_URL` > 빌드 주입값(`__DEFAULT_SERVER_URL__`) 순으로 실효 주소를 정한다. 어느 출처가 이겼는지(`serverUrlSource`)를 출력 채널 첫 줄과 상태바 툴팁에 남겨, `.env`를 고쳐 재빌드해도 옛 설정값이 이기는 상황을 사후에 판별할 수 있게 한다. | `src/extension.ts` `activate`(`serverUrl`·`serverUrlSource`), `src/providers/status-bar.ts` `setServerInfo` | `gtas.serverUrl`, env `GTAS_SERVER_URL` |
| `/ws` 접미사 1회 정규화 | 설정·환경변수·빌드값이 `/ws` 유무를 제각각 줘도 끝 슬래시·중복 `/ws`를 떼고 다시 붙여 한 형식으로 만든다. | `src/extension.ts` `activate`(`wsUrl`) | — |
| 주소 미설정 경고 + 설정 열기 버튼 | 기본값 없이 빌드된 vsix에서 주소가 비면 조용히 재연결만 반복하지 않고 경고 토스트와 `설정 열기` 버튼을 띄운다. | `src/extension.ts` `activate`(`showWarningMessage` … `workbench.action.openSettings`) | `gtas.serverUrl` |
| 소켓 옵션 강제(handshakeTimeout·perMessageDeflate) | 옵션 없이 열지 않는다. `handshakeTimeout: 15000`으로 업그레이드를 삼키는 프록시 뒤에서 영원히 매달리지 않게 하고, 압축(`perMessageDeflate`)은 사내 L7 장비 끊김 원인 판별용 노브로 설정에서 끌 수 있다. | `src/connection/ws-client.ts` `_connect` | `gtas.ws.perMessageDeflate` (기본 true) |
| 소켓 정체성 가드([R2]) | `onopen/onmessage/onclose/onerror` 첫 줄에서 `this.ws === sock`을 확인해, 버려진 옛 소켓의 콜백이 살아있는 연결을 `connected=false`로 죽이는 유령 상태를 막는다. | `src/connection/ws-client.ts` `_connect`(`isCurrent`) | — |
| `closeSocket()`로만 소켓 파기([R3]) | 새 소켓을 만들기 전 이전 소켓을 `close()`+`terminate()`로 확실히 버린다 — 방치된 소켓이 서버에 중복 `Session`으로 남는 것을 막는다. | `src/connection/ws-client.ts` `closeSocket` | — |
| 동시 `connect()` 단일화 | 진행 중인 시도를 `connectPromise`로 공유해 재연결 타이머와 사용자의 "재연결" 클릭이 겹쳐도 소켓이 하나만 생긴다. | `src/connection/ws-client.ts` `connect`, `manualReconnect` | — |
| 지수 백오프 burst → 60초 폴링 재연결 | 끊기면 1s,2s,4s,8s,16s,30s…(최대 10회) 후 60초 간격 무한 폴링으로 전환한다. 폴링 진입 시 1회만 경고 토스트("상태 표시줄 클릭 시 즉시 재시도"). 타이머 핸들은 `clearReconnectTimer()`로 항상 먼저 정리해 체인 병렬 증식을 막는다([R1]). | `src/connection/ws-client.ts` `scheduleReconnect`, `clearReconnectTimer` (`maxBurstAttempts`·`burstMaxDelay`·`idlePollDelay`) | — |
| 앱 레벨 ping/pong + half-open 감지([R4]) | 15초마다 ping을 보내고 5초 tick으로 "마지막 수신"을 검사해 45초 무수신이면 죽은 연결로 판정·강제 재연결한다. 어떤 수신이든(스트리밍 포함) 생존 신호로 인정하고, 서버 ping에는 pong으로 답한다. 송신 주기와 판정 주기를 분리해 감지 지연을 줄였다. | `src/connection/ws-client.ts` `startPingPong`, `handleMessage` (`pingIntervalMs`·`livenessTickMs`·`deadAfterMs`·`lastPongAt`) | — |
| 수동 재연결 | webview 상태 버튼 클릭·명령에서 burst 카운터를 리셋하고 즉시 재시도한다(폴링 중이어도). | `src/connection/ws-client.ts` `manualReconnect`, `src/providers/chat-controller.ts` `case 'manual_reconnect'` | — |
| 연결 상태 콜백(`ConnectionInfo`) | connected·lastError·재시도 횟수·폴링 여부·hasEverConnected를 묶어 상태바·webview에 통지한다(등록 즉시 1회 통지). | `src/connection/ws-client.ts` `onConnectionChange`, `getInfo`, `notifyState` | — |
| 미전송 `tool_result` 보관·재전송 | 미연결/half-open 상태에서 `send()`가 실패한 `tool_result`만 보관(상한 20건·TTL 120초)했다가 재연결 직후 재전송한다. 서버는 새 세션이라 부수효과(파일 수정)만 흡수하며 턴은 되살아나지 않는다는 사실을 로그에 남긴다(완화이지 해결 아님). ping/tool_progress는 보관하지 않는다. | `src/connection/ws-client.ts` `holdIfCritical`, `flushUnsent` (`maxUnsent`·`unsentTtlMs`) | — |
| `send()` 성공 여부 반환 | 전송 결과 boolean을 돌려줘 호출자(승인/질문 응답)가 사용자에게 실패를 보일 수 있게 한다. | `src/connection/ws-client.ts` `send` | — |
| 장시간 도구 heartbeat(`tool_progress`) | Bash/RunInTerminal/GetDiagnostics/Glob/Grep/GetOutline/FindReferences는 25초마다 `tool_progress`를 보내 서버 bridge의 타임아웃 deadline을 연장한다 — 분 단위 빌드가 도구별 고정 timeout에 죽지 않는다. | `src/extension.ts` `wsClient.on('tool_request')`(`HEARTBEAT_TOOLS`), `src/connection/ws-client.ts` `sendToolProgress` | — |
| 끊김 시 실행 중 도구 전부 회수 | 연결이 끊기면 서버가 `tool_cancel`을 보낼 수 없으므로 클라가 스스로 `cancelAll()`을 불러 결과를 받을 사람이 없는 빌드/검색을 멈춘다. 중단 건수를 로그에 남긴다. | `src/extension.ts` `wsClient.onConnectionChange`, `src/executor/tool-executor.ts` `cancelAll` | — |
| 연결 성공마다 `workspace_metadata` 재전송 | 재연결·서버 재시작 양쪽을 덮기 위해 연결될 때마다 환경 메타(OS·셸·인터프리터·DeepAssist.md·확장 버전)를 비동기로 만들어 보낸다. 빌드 중 끊기면 죽은 소켓에 쏘지 않는다. | `src/extension.ts` `wsClient.onConnectionChange`, `src/connection/ws-client.ts` `sendWorkspaceMetadata` | — |
| 세션 리셋(`session_reset`) + 재연결 | 새로고침 버튼은 UI 초기화 → 서버 세션 리셋 메시지 → WS 재연결 순으로 처리해 새 session_id를 받는다. | `src/extension.ts` `onResetChat` 콜백, `src/connection/ws-client.ts` `sendSessionReset` | — |
| 인증 토큰 자리(미사용) | `globalState`의 토큰이 있으면 `?token=`으로 붙이고, 없으면 빈 문자열(현재 인증 미사용 — 단일 사용자 로컬 모델 잔재). | `src/connection/auth.ts` `AuthManager.ensureAuthenticated` | — |

#### 카테고리 2. 접속 사용자 신원(관측용 라벨)
사번·이름·부서·내부 IP를 클라가 조회해 WS 업그레이드 헤더로 보내고, 서버는 접속 로그에 받아 적기만 한다. 인증이 아니라 "누가 붙어 있나"를 서버 로그에서 볼 수 있게 하는 기능이다.

| feature | 설명 | 위치 | 설정 |
|---|---|---|---|
| 사번 = OS 로그인 계정명 | `os.userInfo().username`(프로세스 spawn 없음)에서 `DOMAIN\사번`·`DOMAIN/사번`의 마지막 성분을 취한다. 실패 시에만 `whoami`를 비동기 spawn으로 폴백하고, 어느 경로가 답했는지 로그에 남긴다. | `src/util/identity.ts` `resolveEmployeeNo`, `lastSegment` | — |
| 디렉토리 URL 결정(설정 > 빌드 주입) | `gtas.directoryUrl`이 있으면 그것, 없으면 빌드 시 구워진 `__DEFAULT_DIRECTORY_URL__`(리포 `.env`의 `GTAS_DIRECTORY_URL`). 비어 있으면 조회를 건너뛰고 사번만 보고한다(정상 상태). | `src/util/identity.ts` `resolveDirectoryUrl`, `esbuild.js` define | `gtas.directoryUrl` (machine scope), env `GTAS_DIRECTORY_URL`(빌드) |
| 사내 디렉토리 조회 `<URL>/<사번>` | GET하여 `data.NAME_KOR`/`DEPT_NAME_KOR`를 읽는다. 사번은 `encodeURIComponent`. Content-Type으로 게이트하지 않고 `JSON.parse` 실패 시 `not-json`(로그인 페이지 200 대응). 응답 `EMP_NO`가 요청 사번과 다르면 `empno-mismatch`로 남의 신원 기록을 막는다. | `src/util/identity.ts` `lookupDirectory` | — |
| 실패 사유(`detail`) 헤더 동봉 · 120자 상한 | `status`(부류) 외에 `http-401`·`timeout`·URL·`data 키: …` 같은 갈래를 `x-gtas-identity-detail`로 보내 서버 로그만으로 원인이 갈리게 한다. 상한 `MAX_DETAIL_LEN=120`은 서버 `_IDENTITY_DETAIL_MAX_LEN`과 한 세트이고, 잘리면 `…`를 붙여 잘렸음을 보인다. 경로 표식(`direct`/`direct(proxy-off)`/`route?`)을 URL보다 앞에 둔다. | `src/util/identity.ts` `MAX_DETAIL_LEN`, `capped`, `detailOf`, `routed` | — |
| 신원 조회는 프록시 미사용(직접 접속) 고정 | 사내 인트라넷 호스트라 `getDirectDispatcher()`를 쓴다(잘못 잡힌 프록시가 조용히 매달려 timeout이 되던 사고 차단). 프록시가 설정돼 있으면 "설정돼 있으나 직접 접속"을 로그에 남긴다. | `src/util/identity.ts` `lookupDirectory`, `src/util/http-dispatcher.ts` `getDirectDispatcher` | — |
| CA 조립을 요청 예산 밖에 두기 | dispatcher(CA 번들) 조립이 끝난 **뒤에** 3초 타이머를 건다. 세션 첫 호출의 OS 인증서 열거(최대 8초)가 예산을 먹어 패킷 한 장 못 보내고 timeout이 되던 사고를 없앤다. 조립이 2초 넘게 걸리면 로그. | `src/util/identity.ts` `lookupDirectory`(`LOOKUP_TIMEOUT_MS`·`CA_SLOW_WARN_MS`) | — |
| OS `curl` 폴백(전송 단계 실패에만) | DNS·TLS·연결·타임아웃처럼 undici 스택이 못 넘은 경우에만 `curl -sS -L --noproxy * --max-time 5`로 한 번 더 시도한다(인자 배열, 셸 미경유, `-k` 없음). 성공해도 `detail: 'via-curl'`을 남겨 외부 바이너리 의존을 서버 로그에 드러낸다. 실패 사유는 `curl:exit-28`처럼 짧게. | `src/util/identity.ts` `fetchViaCurl` (`CURL_MAX_TIME_S`·`CURL_SPAWN_TIMEOUT_MS`) | — |
| 성공 12시간 / 실패 10분 캐시 · `no-url` 미캐시 | 재연결 폴링마다 사내 디렉토리를 두드리지 않도록 `globalState`에 캐시한다. 캐시 키에 URL·사번을 함께 넣어 URL을 바꾸면 즉시 무효. 실패를 캐시로 답할 때는 남은 분을 로그에 남긴다. | `src/util/identity.ts` `resolveIdentity`, `cacheTtl` (`CACHE_TTL_MS`·`CACHE_FAIL_TTL_MS`·`CACHE_KEY`) | — |
| 캐시 항목 형태 검증(`usableCacheEntry`) | 헤더로 나가는 필드(employeeNo·userName·department·status·detail)가 하나라도 없으면 구버전이 남긴 항목으로 보고 버린다 — 키를 v2로 올려 때우지 않는다. 버릴 때 누락 필드를 로그로. | `src/util/identity.ts` `usableCacheEntry` | — |
| 내부 IP = 라우팅 조회(UDP connect) | 서버 호스트로 UDP 소켓을 `connect()`해(패킷 안 나감) "이 서버로 나갈 때 내 출발지 주소"를 얻는다. 실패하면 인터페이스 목록에서 사설대역·비가상어댑터 우선으로 고르고 후보 전부를 로그에 남긴다. IP는 접속마다 바뀌므로 **캐시하지 않는다**. | `src/util/identity.ts` `probeLocalIp`, `pickInterfaceIp`, `resolveLocalIp`, `isPrivateIPv4`, `hostOfUrl`, `VIRTUAL_ADAPTER_RE` | — |
| 업그레이드 헤더 6종 송신 | `x-gtas-employee-no`·`user-name`·`department`·`identity-status`·`identity-detail`·`client-ip`를 `encodeURIComponent`(한글은 latin-1 헤더 불가)로 실어 보낸다. 빈 값은 헤더 자체를 만들지 않는다(서버는 "헤더 없음"=미보고). 쿼리스트링이 아닌 이유는 access log PII 축적 방지. | `src/connection/ws-client.ts` `setIdentity`, `_connect`(`headers`) | — |
| `activate`에서 1회, `connect()` 전에 해석 | 첫 접속부터 헤더에 실리도록 연결 전에 끝내고, 실패해도 접속은 그대로 진행한다(관측용 부가 기능). | `src/extension.ts` `activate`(`resolveIdentity(context, logger, wsUrl)`) | — |

#### 카테고리 3. 채팅 UI·마크다운 렌더링·복사
서버가 보내는 텍스트·추론·도구 이벤트를 하나의 시간순 타임라인으로 그리고, 마크다운을 안전하게 렌더하며, 답변을 복사할 수 있게 한다.

| feature | 설명 | 위치 | 설정 |
|---|---|---|---|
| 사이드바 view + 에디터 패널 동시 지원 | 채팅은 Activity Bar 사이드바 webview(`gtas.chatView`)와 에디터 영역 WebviewPanel(`gtas.chatPanel`) 어디에서든 열 수 있고, 둘은 같은 `ChatController`를 공유해 서버 메시지가 양쪽에 broadcast된다. 패널은 싱글턴이며 `WebviewPanelSerializer`로 창 리로드 후 자동 복원된다. | `src/providers/chat-view.ts` `ChatViewProvider`, `src/providers/chat-panel.ts` `ChatPanelProvider.revealOrCreate`·`deserializeWebviewPanel`, `src/providers/chat-controller.ts` `attach`·`postMessage` | 명령 `gtas.openChatInEditor` |
| `retainContextWhenHidden` | 사이드바 뷰를 다른 위치로 끌어다 놓거나 다른 탭으로 옮겨도 webview DOM/JS 상태(대화·진행 패널)가 유지된다. | `src/extension.ts` `registerWebviewViewProvider(... retainContextWhenHidden: true)`, `src/providers/chat-panel.ts` `_panelOptions` | — |
| 늦게 붙은 webview 스냅샷 동기화 | `webview_ready` 시 첫 webview면 pending 메시지를 flush하고, 이후 붙은 webview에는 마지막 `session_init`·컨텍스트·연결 상태 스냅샷을 그 webview에만 보낸다. | `src/providers/chat-controller.ts` `_handleWebviewMessage('webview_ready')`, `_syncSnapshotTo` | — |
| CSP + nonce 적용 webview HTML 로더 | 디스크의 HTML을 읽어 `{{토큰}}`을 webview URI로 치환하고 `default-src 'none'` 기반 CSP를 주입한다(`localResourceRoots`는 `webview/`로 한정). | `src/util/webview-html.ts` `loadWebviewHtml`, `generateNonce` | — |
| 마크다운 렌더(marked + DOMPurify) | GFM·breaks 옵션의 marked로 파싱 후 DOMPurify로 허용 태그/속성만 남긴다. `href`는 `ALLOWED_URI_REGEXP`(https/mailto/tel/#)로 검사. 로컬 번들 라이브러리를 쓴다(CDN 없음). | `webview/shared/markdown.js` `render`, `webview/lib/marked.min.js`·`purify.min.js` | — |
| 체크박스 sanitizer 훅 | `- [x]` 목록의 `<input type="checkbox">`만 살리고(`ADD_URI_SAFE_ATTR: type/checked/disabled`) 항상 `disabled`로 만든다. 체크박스가 아닌 `input`은 통째로 제거 — LLM 응답에 입력칸 미끼가 그려지지 않는다. | `webview/shared/markdown.js` `configure`(`DOMPurify.addHook('uponSanitizeElement')`) | — |
| `md-body` 단일 진입점(`mdInto`) | 마크다운 본문은 반드시 `mdInto(el, text)`로 넣어 `md-body` 클래스를 찍는다. `theme.css`의 전역 `padding:0` 리셋을 `.md-body` 규칙이 되살려 목록 들여쓰기·문단 여백·표 테두리가 유지된다. | `webview/chat/main.js` `mdInto`, `webview/chat/styles.css` `.md-body` | — |
| 긴 토큰 줄바꿈 · 표 자체 가로 스크롤 | 200px까지 줄어드는 사이드바에서 URL·Windows 경로가 대화 전체를 가로 스크롤시키지 않도록 `.md-body { overflow-wrap: anywhere }`, 표는 `display:block; overflow-x:auto`로 표만 스크롤한다. 코드 블록은 `pre { overflow-x:auto }`. | `webview/chat/styles.css` `.md-body`, `.md-body table`, `webview/shared/theme.css` `pre` | — |
| 블록 단위 세그먼트 append(덮어쓰기 금지) | 서버가 `agent_text`를 `block_id`별로 보내므로 세그먼트(`.agent-seg`)를 append하고, 같은 id의 델타만 그 안에 누적한다(`delta` 플래그). 텍스트→도구→텍스트 순서가 보존된다. `block_id`가 없는 구버전 서버는 매번 새 세그먼트. | `webview/chat/main.js` `handleAgentText`, `ensureTimeline`, `ensureAgentBubble` | — |
| 추론(reasoning) 채널 접힘 표시 | 서버가 `channel: 'reasoning'`으로 분리해 보낸 `<think>` 구간을 지우지 않고 `<details>`로 보여준다. 흐르는 동안은 펼쳐 두고(무음 구간 방지), 답변 세그먼트가 새로 생기거나 도구 호출이 시작되면 접는다. 본문은 max-height 스크롤이며 사용자가 위로 읽는 중이면 꼬리를 따라가지 않는다. | `webview/chat/main.js` `buildReasoningSeg`, `collapseReasoning`, `followReasoningTail`, `webview/chat/styles.css` `.reasoning-seg` | — |
| `agent_complete` 최종 응답 방어 규칙 | `response`가 마지막 세그먼트와 같으면 무시, 다르면 새 세그먼트로 append(중복이 누락보다 낫다). `agent-current` id 제거는 여기서만 한다(도구 expander·수정 파일 카드 누락 회귀 방지). | `webview/chat/main.js` `handleAgentComplete` | — |
| 답변 복사 버튼(markdown + HTML 동시) | 버블 hover 시 📋 버튼. `text/plain`(markdown 원본)과 `text/html`(렌더 서식)을 `ClipboardItem`으로 함께 쓰고, 미지원 환경은 `writeText` 폴백. 복사 범위는 `.agent-seg`만(도구 카드·추론·서브에이전트 요약 제외). 1.5초 ✅/⚠️ 피드백. | `webview/chat/main.js` `copyAgentMessage`, `collectMdSource`, `_stripHtmlToText`, `webview/chat/styles.css` `.msg-copy-btn` | — |
| 상태 라인 표시(`status_update` ui_visible) | 서버가 `ui_visible !== false`로 보낸 상태 메시지만 채팅에 한 줄로 남기고, 나머지는 진행 패널 상태만 갱신한다. | `webview/chat/main.js` `case 'status_update'`, `appendStatusLine` | — |
| Agent/Chat 모드 토글 + 영속 | 🤖 Agent(자율 작업) / 💬 Chat(도구 없는 대화)를 composer에서 고르고 `vscode.setState`로 세션 간 유지한다. 모드에 따라 placeholder가 바뀌고 Chat 모드에서는 진행 패널·앱 카드가 비활성. | `webview/chat/main.js` `applyMode`, `send`, `src/providers/chat-controller.ts` `case 'user_message'`(`mode`) | — |
| 앱 스위처(서버가 `apps`를 보낼 때만) | `session_init.apps`가 있으면 카드 그리드를 그리고 클릭·명령으로 앱을 바꾼다. DeepAssist 서버는 apps를 보내지 않으므로 영역이 접힌 채 남는다(빈 상태를 그리지 않음). | `webview/chat/main.js` `renderAppSwitcher`, `setActiveApp`, `src/providers/chat-controller.ts` `setApps`·`switchApp` | `gtas.defaultApp`, 명령 `gtas.switchApp` |
| 입력창 Enter 전송 / Shift+Enter 줄바꿈 · 자동 높이 | textarea가 내용에 따라 최대 120px까지 자라고, Enter는 전송, Shift+Enter는 줄바꿈. 전송 중에는 입력창 잠금·전송 버튼 숨김·중지 버튼 표시. | `webview/chat/main.js` `send`, `keydown`/`input` 핸들러, `restoreIdleState` | — |
| 새로고침(대화 삭제 + 세션 리셋 + 재연결) | 헤더 🔄 버튼이 webview를 비우고(`clearMessages`) 확장에 `reset_chat`을 보내 첨부·서버 세션을 초기화하고 재연결한다. 다른 webview(패널/사이드바)에도 broadcast. | `webview/chat/main.js` `clearMessages`, `src/providers/chat-controller.ts` `case 'reset_chat'` | — |
| 헤더 ⚙ 설정 열기 | 채팅 헤더에서 설정 뷰(`gtas.settingsView`)로 포커스를 옮긴다. | `webview/chat/main.js` `open-settings-btn`, `src/extension.ts` `onOpenSettings` → `gtas.openSettingsView` | 명령 `gtas.openSettingsView` |
| 접이식 섹션 상태 영속 | 진행 상태·실행 중 에이전트·발견사항 섹션의 접힘/펼침을 `vscode.setState`에 저장해 리로드 후에도 유지한다. 동적 생성 섹션에도 핸들러를 중복 없이 붙인다. | `webview/chat/main.js` `attachCollapsibleHandlers`, `getCollapsedState`, `setCollapsedState` | — |
| VSCode 테마 변수 기반 스타일 · 커스텀 스크롤바 | 모든 색은 `--vscode-*` 변수만 사용(라이트/다크 자동 적응). 전역 리셋·애니메이션 keyframes·스크롤바 스타일을 공통 테마에 둔다. | `webview/shared/theme.css` | — |

#### 카테고리 4. 컨텍스트 첨부
사용자가 파일·폴더·선택 코드를 명시적으로 프롬프트에 붙이는 경로. 활성 파일 자동 첨부는 폐지됐다(거대 파일 prefetch가 확장 호스트를 굶겨 도구 타임아웃을 유발했기 때문).

| feature | 설명 | 위치 | 설정 |
|---|---|---|---|
| 우클릭 "Add to Context" — 경로 첨부 | 탐색기 다중 선택·에디터 탭·에디터 본문 우클릭에서 파일/폴더 절대경로를 첨부한다(`file` 스킴만). 첨부 후 채팅 뷰를 드러낸다. | `src/extension.ts` `gtas.attachToContext`, `revealChat`, `src/providers/chat-controller.ts` `attachPaths` | 명령 `gtas.attachToContext`, 메뉴 explorer/context·editor/title/context·editor/context |
| 선택 영역 스니펫 첨부 | 에디터에 선택 영역이 있으면 경로 대신 `{file, start_line, end_line, text}` 스니펫으로 첨부해 서버가 프롬프트에 본문을 직접 임베드한다. 같은 (file, range) 중복은 무시. | `src/extension.ts` `gtas.attachToContext`(3), `src/providers/chat-controller.ts` `attachSnippet` | — |
| 존재하지 않는 경로 첨부 거부 | `fs.existsSync`로 확인해 없는 경로는 첨부하지 않고 경고 토스트(앞 3건 + 외 N건)를 띄운다 — 서버는 클라 FS를 볼 수 없어 모델이 없는 파일을 사실로 믿고 턴을 태우던 사고 차단. | `src/providers/chat-controller.ts` `attachPaths` | — |
| 컨텍스트 바 칩 UI(📎 경로 / 📋 스니펫) | 첨부 항목을 칩으로 표시(basename + 줄 범위, 툴팁에 전체 경로·미리보기 80자). 개별 × 제거, "비우기" 전체 제거. 스니펫 본문은 webview로 보내지 않고 메타만 보낸다. | `webview/chat/main.js` `renderContextBar`, `basename`, `src/providers/chat-controller.ts` `_buildContextPayload`, `remove_attached_path`/`remove_attached_snippet`/`clear_attached_paths` | — |
| 전송 후 첨부 자동 비움 | `user_message` 전송 시 첨부 경로·스니펫을 payload에 실은 뒤 즉시 비워 다음 턴에 따라가지 않게 한다. | `src/providers/chat-controller.ts` `case 'user_message'` | — |
| `user_message` payload 조립 | prompt·app·workspace(열린 폴더 또는 `~/gtas_workspace`)·os·mode·provider_config(프로바이더·모델·키체인 키)·attached_paths·attached_snippets·active_file(항상 null, 와이어 호환용)을 매 요청에 동봉한다. | `src/connection/ws-client.ts` `sendPrompt`, `src/util/workspace-default.ts` `resolveWorkspace` | `gtas.llmProvider`, `gtas.providerConfigs` |

#### 카테고리 5. 진행 표시·도구 카드·에이전트 패널·발견사항
턴이 도는 동안 "무엇을 하고 있는가"를 실시간으로 보여주는 표면들.

| feature | 설명 | 위치 | 설정 |
|---|---|---|---|
| 인라인 도구 카드(실행 시작 → 완료/실패 제자리 갱신) | `tool_call_start`에서 인자 요약(file_path/pattern/command/url/query 120자)과 함께 `running` 카드를 타임라인에 세우고, 같은 `call_id`의 `tool_call_update`가 오면 ✓/✕·소요초·결과 미리보기 400자로 제자리 갱신한다. 카드는 `<details>`라 펼치면 인자 JSON을 볼 수 있다. | `webview/chat/main.js` `handleToolCallStart`, `handleToolCallEnd`, `toolArgSummary`, `webview/chat/styles.css` `.tool-card` | — |
| 구버전 서버 폴백 — 도구 호출 기록 expander | `call_id`가 없거나 시작을 못 본 `tool_call_update`는 버퍼에 모았다가 `agent_complete`에서 "🔧 도구 호출 기록 (N)" expander로 붙인다. | `webview/chat/main.js` `toolCallBuffer`, `buildToolCallExpander` | — |
| 진행 상태 패널(아바타·경과·도구/LLM 카운트·진행 링) | `status_update`/`phase_enter`/`progress_update`로 활동 이모지·phase·경과 시간·도구 호출 수·LLM 호출 수·turn 진행률(conic-gradient 링)·생각 중 말풍선·마지막 diff 미리보기·Phase/Task 계층 진행률·답변 요약 카드를 그린다. Agent 모드에서만 표시. | `webview/chat/progress.js` `ProgressTracker`(`render`, `_renderAvatar`, `_renderMetricsAndRing`, `_renderThinkingBubble`, `_renderDiffPreview`, `_renderPhaseProgress`, `_renderAgentSummary`) | — |
| 1초 tick은 경과 시간만 갱신 | 타이머가 `render()` 전체를 다시 그리면 CSS 애니메이션이 매초 리셋돼 "멈춘 것처럼" 보이므로, tick은 `[data-role="elapsed"]` 텍스트만 고쳐 쓴다. | `webview/chat/progress.js` `ProgressTracker.tick`, `_elapsedText` | — |
| 스트리밍 청크는 패널 리렌더 안 함 | `agent_text`의 `is_final`일 때만 요약 카드를 갱신해 초당 수십 회 innerHTML 재생성으로 인한 깜빡임을 막는다. | `webview/chat/main.js` `case 'agent_text'`, `progress.js` `onAgentText` | — |
| 실행 중 서브에이전트 라이브 패널 | `agent_activity`(start/progress/end)로 실행 중인 서브에이전트만 이름·🔧 도구 수·경과초·detail과 함께 표시하고 종료 즉시 제거한다. 행 단위 증분 갱신으로 스피너 노드를 재사용해 회전 애니메이션이 매초 리셋되지 않는다. 로스터가 비면 패널·타이머 정지. | `webview/chat/progress.js` `AgentsTracker`(`onActivity`, `render`, `_createRow`, `_updateRow`) | — |
| 서브에이전트 종료 요약 한 줄 | 라이브 패널에서 지워져도 "🤖 이름 · 상태 · 도구 N회 · N.Ns"를 타임라인에 남긴다(긴 이름은 말줄임). | `webview/chat/main.js` `appendSubagentSummary`, `webview/chat/styles.css` `.subagent-summary` | — |
| reduced-motion 가드 의도적 미적용 | 무한 애니메이션 넷(tc-spin·agSpin·pulseDot·pulseGlow)에 `prefers-reduced-motion` 가드를 두지 않는다 — 가드가 한 곳에만 있어 어중간했고, 정지된 반쪽 링이 고장으로 보였다(2026-09-03 결정). 테스트가 이 정책을 고정한다. | `webview/chat/styles.css` `.tool-card .tc-spin` 주석, `test/progress-render.test.js` | — |
| 리뷰 발견사항 패널(현재 UI 숨김) | `finding_added`를 severity(critical/warning/info) 필터·카운트와 함께 카드로 모은다. 현재 `#findings-section { display:none !important }`로 노출만 꺼져 있고 데이터 누적·로직은 살아 있다(복구는 CSS 1줄). | `webview/chat/main.js` `appendFinding`, `ensureFindingsPanel`, `renderFindings`, `webview/chat/styles.css` `#findings-section` | — |
| 상태바 실행 상태 표시 | 턴 중에는 `$(sync~spin) <phase> turn/max`, 유휴/연결됨/끊김(⚠)을 상태바에 표시하고 툴팁에 실효 서버 주소·출처를 항상 합친다. 끊김이면 `running`을 강제로 푼다("끊김 ⇒ 실행 중 아님" 불변식). | `src/providers/status-bar.ts` `GtasStatusBar.setRunning`·`setConnected`·`setIdle`·`isRunning`·`_applyTip` | — |

#### 카테고리 6. 오류·연결 상태 표시
문제가 났을 때 사용자가 **왜** 멈췄는지 알 수 있게 하는 표면들.

| feature | 설명 | 위치 | 설정 |
|---|---|---|---|
| 서버 `error` 프레임 → 채팅 오류 카드 | 오류를 토스트만이 아니라 대화 타임라인에 `⚠️ 오류 (code)` 헤더 + 마크다운 본문 카드로 남긴다(서버 안내가 강조 문법을 쓴다). 색은 `--vscode-inputValidation-error*` 테마 변수만. | `webview/chat/main.js` `appendErrorCard`, `webview/chat/styles.css` `.message.error` | — |
| `busy`는 토스트 생략 | `code === 'busy'`(턴 진행 중 재입력 거절)는 채팅 줄로 충분하므로 토스트를 띄우지 않는다 — 연타 시 토스트 더미가 방해가 되던 것 방지. 그 밖의 오류는 `showErrorMessage` + 출력 채널 로그. | `src/extension.ts` `wsClient.on('error')` | — |
| 연결 상태 버튼(점 색·문구·툴팁) | 헤더의 상태 버튼이 연결됨/재연결 시도 중 (n/max)/60초 폴링 대기/끊김을 점 색과 문구로 보이고 툴팁에 마지막 오류를 담는다. burst 중에는 점이 펄스. 끊긴 상태에서 클릭하면 즉시 재연결. | `webview/chat/main.js` `applyConnectionInfo`, `webview/chat/styles.css` `.connection-status` | — |
| 첫 연결 실패 1회 안내 | 한 번도 성공한 적 없는데 재시도가 시작되면 "서버에 연결할 수 없습니다 … 서버가 켜지면 자동 연결" 시스템 안내를 세션당 1회만 채팅에 남긴다. | `webview/chat/main.js` `applyConnectionInfo`(`firstFailureNoticeShown`), `appendSystemNotice` | — |
| 연결 실패/폴링 토스트 | `activate`의 첫 연결 실패, 폴링 단계 진입(1회)에 각각 경고 토스트. | `src/extension.ts` `activate`(connect catch), `src/connection/ws-client.ts` `scheduleReconnect`(`notifiedPollingOnce`) | — |
| 출력 채널 `DeepAssist` 로거 | 타임스탬프 로그를 OutputChannel에 누적(버퍼 5000줄 → 3000줄로 절삭). 워크스페이스에 로그 파일을 만들지 않는다(`saveToFile`은 호환용으로만 존재). `DeepAssist: Show Logs`로 연다. | `src/providers/output-channel.ts` `OutputChannelLogger.log`·`show`·`saveToFile` | 명령 `gtas.showLogs` |

#### 카테고리 7. 승인·질문·중지·취소·턴 중단 처리
Plan Mode 승인, AskUser 질문, 사용자의 중지, 서버의 도구 취소, 끊김에 의한 턴 소멸을 UI와 실행기에 정확히 반영한다.

| feature | 설명 | 위치 | 설정 |
|---|---|---|---|
| Plan Mode 승인 카드 | `approval_request`로 제목·요약(마크다운)·계획 항목(최대 20)·예상 수정 파일(최대 8 표시)을 카드로 그리고 승인 ▶ / 수정 요청… / 중단 ⏹ 버튼과 "N초 무응답 시 자동 승인" 카운트다운을 준다. | `webview/chat/main.js` `handleApprovalRequest`, `webview/chat/styles.css` `.approval-card` | — |
| 승인 응답 pending → ack 확정 | 클릭은 pending 상태만 만들고, 확장이 `wsClient.send` 결과를 `approval_ack`로 회신해야 카드가 확정된다. `ok=false`면 버튼을 복원하고 "연결 복구 후 다시 눌러주세요"를 표시 — 미연결 시 무음 실패로 120초 후 자동 승인되던 회귀 차단. | `webview/chat/main.js` `_setApprovalPending`, `handleApprovalAck`, `_markApprovalResolved`, `src/providers/chat-controller.ts` `case 'approval_response'` | — |
| 서버측 승인 해소 통지(`approval_resolved`) | timeout 자동 승인·오류 폴백 등 서버가 게이트를 닫으면 카드 버튼을 잠그고 결정(자동 사유 포함)을 표시해 좀비 버튼이 남지 않게 한다(멱등). | `webview/chat/main.js` `handleApprovalResolved` | — |
| 수정 요청 입력 = `showInputBox` 왕복 | webview 샌드박스는 `window.prompt`가 안 되므로 `request_input`을 확장에 보내 `vscode.window.showInputBox`를 띄우고 `input_result`로 되받아 라우팅한다(kind·requestId·path echo). ESC 취소 시 버튼 복원. | `src/providers/chat-controller.ts` `case 'request_input'`, `webview/chat/main.js` `handleInputResult` | — |
| AskUser 질문 카드(`clarification_request`) | 에이전트 질문을 마크다운 카드로 그리고 "답변 입력…" 버튼(showInputBox 경유)과 "N초 무응답 시 가정 후 진행" 카운트다운을 준다. 답변도 pending→`clarification_ack` 확정 패턴. 빈 답변/취소는 버튼 복원. | `webview/chat/main.js` `handleClarificationRequest`, `_setClarificationPending`, `handleClarificationAck`, `src/providers/chat-controller.ts` `case 'clarification_response'` | — |
| 카운트다운 tick의 `resolved` 선검사 | 예약된 tick이 카드가 잠긴 뒤 한 번 더 발화해도 "⏹ 연결이 끊겨 무효" 문구를 덮지 않도록 문구를 쓰기 전에 종료 조건을 본다. | `webview/chat/main.js` `handleApprovalRequest`/`handleClarificationRequest`의 `tick` | — |
| 중지(Stop) 요청 | composer 중지 버튼·명령이 서버에 `stop_request`를 보낸다. | `webview/chat/main.js` `stop-btn`, `src/providers/chat-controller.ts` `case 'stop_request'`, `src/extension.ts` `gtas.stop` | 명령 `gtas.stop` |
| 서버 `tool_cancel` → 실행 중 도구 중단 | 서버가 위임 왕복을 포기하면(턴 종료·중지·정산 유예 초과) `ToolExecutor.cancel(id)`이 AbortController를 발화한다. 반환값 `'aborted' | 'not-abortable' | 'not-found'`를 그대로 로그에 써 로그가 사실과 어긋나지 않게 한다. 취소돼도 `tool_result`는 보낸다. | `src/extension.ts` `wsClient.on('tool_cancel')`, `src/executor/tool-executor.ts` `cancel`, `_inflight`, `ABORTABLE` | — |
| 중단 실제 반영 도구 목록(`ABORTABLE`) | Bash=SIGKILL, WebSearch/WebFetch=fetch abort(백오프 대기 중에도), Glob/Grep=walk·파일 루프에서 `signal.aborted` 검사 후 부분 결과 반환. Read/Write/Edit·VSCode API 계열은 즉답이라 제외. | `src/executor/tool-executor.ts` `ABORTABLE`, `bash`(`onAbort`), `_httpGet`, `_sleep`, `collectGlobMatches`, `grep` | — |
| 끊김 시 턴 중단 확정(`markTurnInterrupted`) | 연결이 끊기면 도는 도구 카드를 "중단됨 (연결 끊김)"으로 마감하고, 진행·에이전트 패널을 닫고, 대기 중 승인/질문 카드에 `resolved`를 붙여 카운트다운까지 멈춘 뒤 입력창을 풀고 상태 줄을 남긴다. 재연결의 `session_init`을 기다리지 않는다. | `webview/chat/main.js` `markTurnInterrupted`, `applyConnectionInfo`, `restoreIdleState`, `turnRunning` | — |
| 유휴 복원 4경로(`restoreIdleState`) | `agent_complete`·`session_init`(새 세션 = 이전 턴 소멸)·새로고침·`markTurnInterrupted` 모두에서 전송 버튼·중지 버튼·입력창을 유휴로 되돌린다(멱등). | `webview/chat/main.js` `restoreIdleState`, `handleSessionInit`, `clearMessages` | — |

#### 카테고리 8. 워크스페이스 도구 실행기 — 파일(Read/Write/Edit/MultiEdit)
서버가 위임한 파일 도구를 사용자 OS의 native FS에서 실행한다. 워크스페이스 경계 검사는 없고(재앙 명령만 차단하는 정책과 일관), 상대경로만 워크스페이스 기준으로 결합한다.

| feature | 설명 | 위치 | 설정 |
|---|---|---|---|
| 위임 도구 디스패치 + 실행 시간·오류 포장 | `tool_request`의 `tool_name`으로 분기하고 `{output, success, duration, side_effects}`를 돌려준다. 예외는 `도구 실행 오류`로 포장. `id`가 있으면 취소 가능 실행으로 등록. | `src/executor/tool-executor.ts` `ToolExecutor.execute`, `resolvePath` | — |
| Read — 줄 범위·줄 수 캡·대용량 스트리밍 | `start_line`/`end_line`/`max_lines`(기본 500) 지원. ≤5MB는 전량 읽고 정확한 총 줄수를 헤더에, >5MB는 readline 스트리밍으로 요청 범위만 수집, 200MB 초과는 거절. 줄 끝 공백은 제거해 보여준다. | `src/executor/tool-executor.ts` `read`, `_readHead` | — |
| Read — 인코딩 판별·경고 | 파일을 UTF-8로 단정하지 않고 `decodeFileBuffer`로 판별한다. UTF-8이 아니면 헤더에 "⚠ 인코딩 X — Edit/Write가 차단됩니다"를 붙이고, 바이너리는 거절. 대용량은 앞 64KB로 판별하되 잘린 UTF-8 꼬리를 정리해 오판을 막는다. | `src/executor/tool-executor.ts` `_readTextFile`, `_encodingNote`, `_encodingBlocked`, `text-encoding.ts` `trimIncompleteUtf8Tail` | — |
| Write — 디렉토리 자동 생성·10MB 상한·diff·side_effects | 부모 디렉토리를 만들고 쓴다. 신규면 `created_files`, 기존이면 `modified_files`와 unified diff를 `side_effects.diffs`로 보고한다. 기존 파일의 UTF-8 BOM은 보존. | `src/executor/tool-executor.ts` `write`, `_withBom` | — |
| Edit — old/new 문자열 치환 + `replace_all` | `old_string/new_string`(및 `old_text/new_text`) 모두 수용. 정확 매치 실패 시 폴백 체인을 탄다. 결과에 교체 건수·diff 동봉. | `src/executor/tool-executor.ts` `edit` | — |
| EOL(CRLF/LF) 자동 정규화 | 파일의 dominant EOL을 감지해 old/new를 같은 convention으로 정규화한 뒤 매칭하고 디스크 EOL은 보존한다 — Windows CRLF 파일에 LLM이 LF만 보내도 매치된다. | `src/executor/tool-executor.ts` `_detectEol`, `_normalizeEol` | — |
| Edit 폴백 #1 트레일링 공백 관용 | Read가 줄 끝 공백을 지워 보여주므로 old_string에 그 공백이 없다. 줄 단위 rtrim 비교로 매치를 회복하되, replace_all이 아닌데 2곳 이상이면 줄번호를 들어 "모호"로 보고한다. | `src/executor/tool-executor.ts` `_editTrailingWsTolerant` | — |
| Edit 폴백 #2 줄 내부 공백 관용 | 들여쓰기는 탭=4칸 열 수로만 비교(깊이가 다르면 다른 줄 — Python/YAML 오매치 방지), 줄 내부 연속 공백은 축약해 비교한다. 역시 모호하면 선택하지 않는다. Edit·MultiEdit가 같은 체인을 쓴다. | `src/executor/tool-executor.ts` `_wsKey`, `_editWhitespaceTolerant`, `_editFallbackChain` | — |
| 매치 실패 진단 메시지 | 추정 힌트(트레일링 공백·다중 라인) 대신 **가장 비슷한 파일 줄**을 공백 가시화(`·`/`→`)로 old_string과 나란히 보여주고(유사도 60% 이상만), 항상 "Read로 다시 읽고 짧은 old_string으로 재작성"을 지시한다. | `src/executor/tool-executor.ts` `_matchFailMessage`, `_nearestLineDiff`, `_lineSimilarity`, `_visibleWs` | — |
| MultiEdit — 원자적 다중 치환 | 모든 edit를 메모리에서 순차 검증(매치 없음·모호 매치 시 인덱스·줄번호와 함께 실패, 디스크 미변경)한 뒤 임시 파일 + rename으로 원자적으로 적용한다. EPERM/EBUSY/EACCES/EXDEV면 robust write로 폴백. | `src/executor/tool-executor.ts` `multiEdit`, `_atomicWrite` | — |
| 비UTF-8 파일 편집 차단(자동 변환 금지) | `editable=false`(레거시 코드페이지·UTF-16·바이너리·미상)면 Edit/Write/MultiEdit를 거부하고 VSCode "인코딩하여 다시 열기/저장" 절차를 안내한다 — UTF-8로 덮어쓰면 원문이 비가역 손상되고 되돌리기로도 복구되지 않기 때문. | `src/executor/tool-executor.ts` `_encodingBlocked`, `write`/`edit`/`multiEdit` | — |
| Windows 잠금 대응 robust write | `fs.writeFile` → EPERM/EBUSY/EACCES면 100ms·300ms 재시도 → `chmod 0o666` 후 재시도 → VSCode `WorkspaceEdit` 폴백 → 실패 시 원인 후보 5가지(빌드 watcher·백신·OneDrive·읽기전용·권한) 안내. | `src/executor/tool-executor.ts` `_writeFileRobust` | — |
| 자체 unified diff 생성기 | 외부 의존 없이 공통 prefix/suffix를 잘라 단일 hunk unified diff(컨텍스트 3줄)를 만든다. webview diff 카드와 서버 `modified_file_diff`의 데이터 원천. | `src/executor/tool-executor.ts` `_generateUnifiedDiff` | — |
| 변경 전/후 콘텐츠 메모리 캐시 | 파일별 최초 변경 전 내용(`_beforeContentCache`, BOM 포함)과 되돌리기 직전의 변경 후 내용(`_afterContentCache`)을 세션 메모리에 보관해 VSCode Diff·되돌리기·되돌리기 취소를 지원한다. | `src/executor/tool-executor.ts` `_captureBefore`, `getBeforeContent`, `revertFile`, `unrevertFile` | — |
| 되돌리기/취소 시 에디터 버퍼 동기화 | 파일이 에디터에 열려 있으면 `WorkspaceEdit`로 버퍼 전체를 교체하고 save해 "디스크는 되돌아갔는데 화면은 그대로"를 막는다. 신규 파일 되돌리기는 삭제(열린 탭도 닫음, ENOENT는 성공으로). | `src/executor/tool-executor.ts` `_writeFileSynced`, `_deleteFileSynced` | — |

#### 카테고리 9. 워크스페이스 도구 실행기 — 검색·셸(Glob/Grep/Bash)
child_process 의존 없는 JS 자체 탐색과, OS별 셸 자동 선택 + 재앙 명령 차단이 붙은 Bash.

| feature | 설명 | 위치 | 설정 |
|---|---|---|---|
| Glob — JS 자체 구현(Windows 호환) | `**`·`*`·`?` 패턴을 정규식으로 변환해(파일명만 주면 `**/` 자동 확장) 디렉토리를 재귀 탐색한다. `limit`(기본 200, 최대 50000) 지정 시 전부 노출, 미지정 시 100건만 보이고 "외 N개". | `src/executor/tool-executor.ts` `globFiles`, `globToRegex`, `collectGlobMatches` | — |
| 탐색 예산·스킵 디렉토리·이벤트루프 양보 | 방문 30만 항목/20초/깊이 20 상한, readdir 4초 타임아웃(행 걸린 마운트 방어), `node_modules`·`.git`·`dist`·`build`·`target`·`vendor`·`CMakeFiles`·`cmake-build*`·점 디렉토리 등 자동 스킵. 5000항목마다 `setImmediate`로 양보해 heartbeat가 실제로 나간다. 초과 시 "부분 결과" 표기. | `src/executor/tool-executor.ts` `collectGlobMatches`(`SKIP_DIRS`·`MAX_ENTRIES`·`MAX_MS`·`READDIR_TIMEOUT_MS`), `_lastGlobTruncated`, `_withTimeout` | — |
| Grep — JS 정규식 매칭 · include 필터 · 캡 | `pattern`을 RegExp로(잘못된 정규식은 즉시 실패), `include` glob으로 파일 필터, `max_matches`(기본 200, 최대 2000). 5MB 초과·바이너리 파일 건너뜀, 파일별 3초 I/O 타임아웃, 전체 20초 예산, 절단 시 명시. 레거시 인코딩 파일도 판별해 한글 패턴이 조용히 안 맞는 일을 막는다. | `src/executor/tool-executor.ts` `grep` (`PERFILE_MS`·`grepDeadline`·`MAX_MATCHES`) | — |
| Bash — OS별 셸 자동 선택 | Linux/macOS는 `/bin/bash -c`. Windows는 WSL(실제 배포판이 있을 때만) → Git Bash(2개 경로) → PowerShell(`-NoProfile -NonInteractive -Command`) 순. 감지는 비동기·세션 1회 캐시. | `src/executor/shell-detector.ts` `detectShell`, `isWslUsable`, `_probeWsl`, `GIT_BASH_CANDIDATES` | — |
| WSL 스텁 오탐 방지 | `wsl.exe` 존재만으로 판단하지 않고 `wsl -l -q`(2.5초 상한, UTF-16LE 출력)가 배포판을 돌려줄 때만 WSL을 쓴다. 진행 중 프로브는 하나만 둬 재연결과 첫 Bash가 겹쳐도 정지 상태 WSL을 여러 번 깨우지 않는다. | `src/executor/shell-detector.ts` `isWslUsable`(`_wslProbe`·`_wslUsableCache`) | — |
| 재앙 명령 차단(클라 책임) | `rm -rf /`·`mkfs`·`dd of=/dev/sd*`·fork bomb·`chmod/chown -R /`·`> /dev/sd*`·`shutdown/reboot`·`sudo rm -rf /`(POSIX) 및 `format c:`·`del /s /q C:\`·`rmdir /s /q C:\`·`cipher /w`·`diskpart clean`·`Remove-Item -Recurse -Force <드라이브>`·`shutdown /s`·`sdelete`(Windows) 패턴을 셸 종류와 무관하게 양쪽 다 검사한다. 그 외(cd·curl·ssh·패키지 매니저)는 모두 허용. | `src/executor/dangerous-commands.ts` `checkCatastrophic`, `CATASTROPHIC_PATTERNS_POSIX`, `CATASTROPHIC_PATTERNS_WINDOWS` | — |
| Bash 타임아웃(서버 상한 정렬) | 기본 300초, `args.timeout`은 1~1800초로 clamp. 타임아웃은 전체 경과 기준(재시도해도 리셋 안 함)이며 초과 시 SIGKILL + `❌ 명령 타임아웃 (N초 초과)`(서버 `_maybe_bash_hint` 계약 문구). | `src/executor/tool-executor.ts` `bash`(`timeoutSec`·`timer`) | — |
| `spawn EPERM/EBUSY/EACCES` 재시도 | AV/EDR·그룹 정책이 자식 프로세스 생성을 잠깐 막는 경우 120ms·400ms 두 번 재시도한다(Write의 재시도 코드 집합과 동일). 대기 중 취소·타임아웃이 오면 새 프로세스를 띄우지 않는다. | `src/executor/tool-executor.ts` `bash`(`attachChild`), `SPAWN_RETRYABLE`, `SPAWN_RETRY_DELAYS_MS` | — |
| 종료 코드 분류(`exit 1`만 성공 격하) | `0`=성공, `1`=정상 부산물(grep 매치 없음·test 거짓)로 `success:true`하되 `⚠️ 종료 코드: 1`을 출력에 남긴다. `2` 이상·127·시그널 종료(`null`)·타임아웃은 실패. | `src/executor/tool-executor.ts` `bash`(`c.on('close')`) | — |
| `exit 1` 진짜 실패 되돌리기(3조건) | `exit 1` AND stdout에 실질 결과 없음(`===`/`---` 장식 줄만 있으면 없음으로 봄) AND stderr에 입증된 시그니처(`no such file`·`permission denied`·`command not found`·`no module named`·`Traceback`·`is not recognized`)가 있을 때만 실패로 보고한다. 로케일 의존(한국어 PowerShell)은 남은 한계로 주석에 명시. | `src/executor/tool-executor.ts` `_stdoutHasSubstance`, `DECORATION_LINE`, `_stderrLooksRealFailure`, `EXIT1_FAILURE_SIGNATURES` | — |
| 출력 수집·절삭·디코딩 경고 | stdout/stderr 청크를 Buffer로 모아 종료 시 한 번 디코딩하고 `[stderr]` 구분, 10000자 초과면 앞 5000+뒤 3000으로 절삭, 디코딩 경고가 있으면 출력 맨 앞에 `⚠`로 붙인다. | `src/executor/tool-executor.ts` `bash`(`outChunks`·`errChunks`), `text-encoding.ts` `decodeProcessOutput` | — |
| 공용 비동기 spawn 헬퍼(`spawnCapture`) | 감지·프로브·CLI 설치·curl 폴백이 모두 쓰는 단일 spawn 경로 — 타임아웃 시 SIGKILL, stdout/stderr Buffer 수집, 종료 코드로 출력을 버리지 않음, `.cmd`용 `shell` 옵션. 동기 spawn 금지 불변식의 구현체. | `src/executor/shell-detector.ts` `spawnCapture`, `CaptureOptions` | — |

#### 카테고리 10. VSCode API 도구(진단·선택·터미널·LSP)
서버 FS로는 불가능한 VSCode 전용 정보를 위임 도구로 노출한다.

| feature | 설명 | 위치 | 설정 |
|---|---|---|---|
| GetDiagnostics | 파일 또는 워크스페이스 전체의 LSP 진단을 severity 필터(all/error/warning/info/hint)로 `path:line:col SEV [source] message` 형식으로 돌려준다(최대 200건). 워크스페이스 밖 파일 제외. | `src/executor/tool-executor.ts` `getDiagnostics`, `formatDiag`, `filterDiagBySeverity` | — |
| GetSelection | 활성 에디터의 선택 텍스트와 위치를 돌려준다. 에디터가 없거나 선택이 비었으면 "사용자에게 확인 요청" 안내와 함께 실패. | `src/executor/tool-executor.ts` `getSelection` | — |
| RunInTerminal | 이름(`DeepAssist` 기본)의 VSCode 터미널을 재사용/생성해 명령을 보낸다(`show` 옵션). 출력을 캡처하지 않음을 결과에 명시. | `src/executor/tool-executor.ts` `runInTerminal` | — |
| GetOutline | 문서를 열어(15초 타임아웃) `executeDocumentSymbolProvider`로 심볼 트리를 들여쓰기·줄 범위와 함께 돌려준다. DocumentSymbol/SymbolInformation 양쪽 처리. | `src/executor/tool-executor.ts` `getOutline`, `formatSymbolTree`, `symbolKindName` | — |
| FindSymbol | `executeWorkspaceSymbolProvider`로 워크스페이스 심볼 검색(`max_results` 기본 30, 생략 건수 안내). | `src/executor/tool-executor.ts` `findSymbol` | — |
| FindReferences / GoToDefinition | 1-based (line, character)를 0-based로 변환하며 줄·컬럼 범위와 "식별자 위에 있는가"를 검증해, 위치 오류를 "참조 없음"으로 오인하지 않게 명시 에러를 준다. 참조 조회는 15초 타임아웃. | `src/executor/tool-executor.ts` `_resolvePositionFromOneBased`, `findReferences`, `goToDefinition` | — |

#### 카테고리 11. 웹 도구·egress(프록시·CA)
폐쇄망 서버 대신 인터넷이 되는 클라 PC에서 검색·페치를 실행하고, 사내 CA·프록시·SSRF·인터스티셜을 여기서 통제한다.

| feature | 설명 | 위치 | 설정 |
|---|---|---|---|
| WebSearch — DuckDuckGo HTML 스크레이핑(무API키) | `html.duckduckgo.com`과 `lite.duckduckgo.com` 두 엔드포인트의 서로 다른 마크업을 모두 파싱해 제목/URL/스니펫(최대 20건, 기본 6)을 돌려준다. `uddg` 리다이렉트 링크를 실제 URL로 복원. | `src/executor/tool-executor.ts` `webSearch`, `DDG_ENDPOINTS`, `_parseDuckDuckGo`, `_resolveDdgUrl` | — |
| 검색 재시도(엔드포인트 순회 + 지수 백오프) | 5xx/429·네트워크·타임아웃에만 최대 3회, 1s·2s 백오프로 엔드포인트를 바꿔 재시도한다. 4xx·TLS·서버 취소는 즉시 포기. 백오프 대기 중에도 취소를 듣는다. 전부 실패해도 "검색이 안 된다는 이유로 답변 없이 끝내지 말 것"을 모델에 안내. | `src/executor/tool-executor.ts` `webSearch`(`WEB_SEARCH_ATTEMPTS`·`WEB_SEARCH_BACKOFF_MS`), `_isRetryableWebFailure`, `_sleep` | — |
| DDG 봇 챌린지 감지 | 202 + `anomaly.js` 페이지를 "결과 0건"이 아니라 레이트리밋으로 분류해 재시도 대상으로 삼는다. | `src/executor/tool-executor.ts` `_looksDdgChallenge` | — |
| WebFetch — URL 전문 읽기 | http/https만, 20초 타임아웃, 2MB 스트리밍 상한, 리다이렉트 follow, HTML은 script/style/nav/footer 제거 + 태그 스트립 + 엔티티 디코드로 본문 추출(JSON/평문/XML은 그대로), 30000자 절삭, 최종 URL·인코딩 표기. | `src/executor/tool-executor.ts` `webFetch`, `_extractText`, `_stripTags`, `_decodeEntities`, `_readCappedBytes` | — |
| SSRF 방어 | localhost·`*.localhost`·`::1`·127/10/0/172.16-31/192.168/169.254 대역·IPv6 링크로컬/ULA 리터럴 호스트를 거부한다. | `src/executor/tool-executor.ts` `_isBlockedHost` | — |
| 보안 게이트웨이 인터스티셜 감지 | 응답 앞 4000자에서 Zscaler·Forcepoint·FortiGuard·Netskope 등 벤더 시그니처와 "차단된 사이트"류 문구를 찾으면 raw HTML 대신 명확한 실패로 보고한다. | `src/executor/tool-executor.ts` `_looksBlocked` | — |
| 실패 응답 본문 동봉 | 4xx/5xx의 본문 앞 2KB를 `[응답 본문]`으로 함께 보고해 모델이 상태 코드만 보고 엔드포인트를 무작위로 바꾸지 않게 한다. | `src/executor/tool-executor.ts` `_httpGet` | — |
| TLS 실패 안내 | `CERT`/`SELF_SIGNED`/`UNABLE_TO_VERIFY`/`CHAIN` 코드면 사내 SSL 인터셉션 가능성과 `deepassist.tls.caFile` 설정을 안내한다. 취소와 자체 타임아웃을 구분해 보고. | `src/executor/tool-executor.ts` `_httpGet`(catch) | `deepassist.tls.caFile` |
| 사내 CA 번들 조립(세션 1회, 모듈 캐시) | undici는 OS 저장소·`NODE_EXTRA_CA_CERTS`를 보지 않고 `connect.ca`가 기본 저장소를 대체하므로, `tls.rootCertificates` + OS 저장소(Windows PowerShell `Cert:\`, macOS `security`, Linux 배포판 번들) + `NODE_EXTRA_CA_CERTS` + 확장 설정 PEM/파일을 병합한다. 비동기 `execFile`(8초 상한), 동시 진입은 하나의 Promise로 묶는다. | `src/util/http-dispatcher.ts` `buildCaBundle`, `collectCaBundle`, `loadSystemCAs`, `splitPems`, `_caBundle`, `_caBundlePending` | `deepassist.tls.caPem`, `deepassist.tls.caFile`, env `NODE_EXTRA_CA_CERTS` |
| TLS 검증 끄기 노브 | `deepassist.tls.rejectUnauthorized=false` 또는 VSCode `http.proxyStrictSSL=false`면 검증을 생략한다(임시 디버깅용). | `src/util/http-dispatcher.ts` `buildConnectOptions` | `deepassist.tls.rejectUnauthorized`, `http.proxyStrictSSL` |
| 프록시 결정(스킴별, 출처 기록) | VSCode `http.proxy` > 대상 스킴에 맞는 환경변수(`http://`→`http_proxy/HTTP_PROXY`, `https://`→`HTTPS_PROXY/https_proxy`) 순. 교차 폴백 없음(curl과 동일), `ALL_PROXY`는 일부러 안 봄. 결정의 `source`를 돌려줘 로그·서버 detail에 남긴다. | `src/util/http-dispatcher.ts` `resolveProxy`, `ProxyDecision`, `schemeOf` | `http.proxy`, env `HTTP_PROXY`/`HTTPS_PROXY` 등 |
| `NO_PROXY` 우회 판정(순수 함수) | `http.noProxy`(배열·문자열 모두) > 환경변수. `*`·정확 일치·하위 도메인·앞뒤 점·포트 한정·IPv6 대괄호·FQDN 끝 점을 처리하고 접미사만 같은 남의 도메인은 걸지 않는다. CIDR 미지원. 주소를 못 읽으면 우회하지 않는다. | `src/util/http-dispatcher.ts` `bypassesProxy`, `resolveNoProxy` | `http.noProxy`, env `NO_PROXY` |
| 프록시/직접 dispatcher 분리 | 웹 도구는 `getProxyDispatcher(url)`(ProxyAgent에 requestTls·proxyTls 모두 CA 주입), 신원 조회는 `getDirectDispatcher(url)`(항상 Agent 반환 — 전역 dispatcher를 타면 남의 확장이 깔아둔 프록시를 탄다). `http:`면 CA를 조립하지 않는다. | `src/util/http-dispatcher.ts` `getProxyDispatcher`, `getDirectDispatcher` | — |
| dispatcher 획득을 요청 타임아웃 밖에 | `_httpGet`은 `getProxyDispatcher()`를 기다린 뒤에 타이머를 걸고, 취소 배선은 그 앞에 둔다(조립 중에도 취소가 먹는다). | `src/executor/tool-executor.ts` `_httpGet` | — |
| 리다이렉트 홉별 프록시 재판정 미지원(명시된 한계) | undici가 홉별 dispatcher 교체를 주지 않아 다른 호스트로의 리다이렉트는 첫 결정을 그대로 쓴다 — 우회임을 주석에 남겼다. | `src/util/http-dispatcher.ts` `buildConnectOptions` 주석 | — |

#### 카테고리 12. 텍스트 인코딩·OS 적응·환경 실측
"세상은 UTF-8"이라는 단정을 걷어내고, 사용자 PC에 무엇이 있는지 실측해 서버에 알린다.

| feature | 설명 | 위치 | 설정 |
|---|---|---|---|
| 하위 프로세스 출력 디코딩(엄격 UTF-8 → 실측 코드페이지 → 손실+경고) | 청크를 모아 한 번에 디코딩한다. UTF-8이 아니면 `chcp`로 실측한 코드페이지로, 그것도 없으면 손실 디코딩 + 경고 문구를 돌려준다(조용히 깨진 텍스트를 올리지 않음). | `src/executor/text-encoding.ts` `decodeProcessOutput`, `decodeStrictUtf8` | — |
| 시스템 코드페이지 실측(`chcp.com`, 세션 1회) | Windows에서만, UTF-8 디코딩이 실패했을 때만 `chcp.com`을 동기 spawn(초소형 앱·1회 캐시)해 코드페이지 번호를 WHATWG 라벨로 매핑한다. 모르는 코드페이지는 비워 둔다(근사 매핑 금지). 유일하게 허용된 `spawnSync`. | `src/executor/text-encoding.ts` `systemLegacyEncoding`, `CODEPAGE_LABELS` | — |
| 파일 인코딩 판별(`decodeFileBuffer`) | UTF-8 BOM(보존)·UTF-16LE/BE(읽기만)·엄격 UTF-8·NUL 바이트=바이너리·레거시 코드페이지·미상을 갈라 `{text, encoding, editable, bom}`을 돌려준다. | `src/executor/text-encoding.ts` `decodeFileBuffer`, `DecodedFile` | — |
| HTTP 본문 charset 판별 | Content-Type 헤더 → BOM → `<meta charset>` → 엄격 UTF-8 순. `cp949`→`euc-kr` 등 WHATWG 비표준 별칭 흡수. 선언을 지원하지 못하면 사유를 경고로 돌려준다(EUC-KR 국내 사이트 대응). | `src/executor/text-encoding.ts` `decodeHttpBody`, `CHARSET_ALIASES`, `charsetFromContentType`, `charsetFromBom`, `charsetFromMetaTag` | — |
| 워크스페이스 경로 결정·폴백 | 열린 워크스페이스 폴더의 `fsPath`, 없으면 `~/gtas_workspace`를 자동 생성해 쓴다(OS native 경로). 도구 실행과 `user_message.workspace`가 같은 경로를 쓴다. | `src/util/workspace-default.ts` `resolveWorkspace` | — |
| 환경 메타 실측 보고(`workspace_metadata`) | OS·셸(shell-detector SSOT)·`DeepAssist.md` 본문(20000자 절삭)·테스트 러너 힌트(pytest.ini/pyproject/package.json/Cargo.toml/go.mod)·인터프리터 실측값·`protocol_version`·`client_version`을 연결마다 보낸다. | `src/util/workspace-metadata.ts` `buildWorkspaceMetadata`, `readDeepAssistMd`, `detectTestRunnerHint` | — |
| 인터프리터 실측(python3/python/node) | Bash가 실제로 쓰는 그 셸에서 `command -v` + `--version` 성공(PowerShell은 `Get-Command -CommandType Application`)만 보고한다(Store 스텁 오탐 방지). `{}`(프로브 돌았으나 없음)와 `null`(cmd 폴백·spawn 실패)을 구분해 서버가 세 경우를 갈라 안내한다. 세션 1회 캐시 + in-flight 중복 방지 + 6초 타임아웃. | `src/util/workspace-metadata.ts` `detectInterpreters`, `_probeInterpreters`, `INTERPRETERS`, `PROBE_TIMEOUT_MS` | — |
| 워크스페이스 변경 이벤트 통지 | 저장(100ms 디바운스)·삭제·이름 변경(옛 경로 삭제 + 새 경로 변경)을 `workspace_event`로 보내 서버측 도구 캐시를 무효화한다. | `src/extension.ts` `queueWorkspaceEvent`, `flushWorkspaceEvents`, `onDidSaveTextDocument`/`onDidDeleteFiles`/`onDidRenameFiles`, `src/connection/ws-client.ts` `sendWorkspaceEvent` | — |

#### 카테고리 13. 수정 파일 카드·diff·되돌리기·에디터 통합
에이전트가 고친 파일을 보고, 비교하고, 되돌리고, 채팅을 덮지 않게 여는 경로.

| feature | 설명 | 위치 | 설정 |
|---|---|---|---|
| 수정된 파일 카드 + 인라인 unified diff | `agent_complete.modified_files`를 카드 목록으로 그리고, 서버 `diffs` 또는 턴 중 누적한 `modified_file_diff`(파일별 마지막 것)를 펼침 영역에 렌더한다. 열기 / VSCode Diff / 되돌리기 버튼. | `webview/chat/main.js` `buildModifiedFiles`, `pendingDiffs` | — |
| diff 렌더러(외부 의존 없음) | unified diff를 파일 헤더·hunk 헤더·+/−/컨텍스트 줄 클래스로 변환하고 `+N -M` 스탯을 붙인다. 500줄 초과 절삭, 모든 텍스트 escape. | `webview/chat/diff-renderer.js` `renderUnifiedDiff`, `webview/chat/styles.css` `.diff-*` | — |
| "열기" | 카드의 파일을 에디터에 연다(diff 없는 카드는 행 클릭도 열기). | `src/extension.ts` `handleModifiedFileAction`(기본), `src/util/editor-target.ts` `showFile` | — |
| "VSCode Diff"(git 무관) | 실행기가 보관한 변경 전 콘텐츠를 `untitled:<path>.before` 문서에 채우고 `vscode.diff`로 변경 전↔후를 비교한다. 캐시가 없으면 일반 열기로 폴백. | `src/extension.ts` `handleModifiedFileAction('vscode_diff')`, `src/executor/tool-executor.ts` `getBeforeContent`, `src/util/editor-target.ts` `showDiff` | — |
| SCM diff(`git.openChange`) 폴백 경로 | `diff` 액션은 활성 그룹을 파일 컬럼으로 옮긴 뒤 `git.openChange`를 부르고, git이 없으면 일반 열기. | `src/extension.ts` `handleModifiedFileAction('diff')`, `src/util/editor-target.ts` `focusFileColumn` | — |
| 되돌리기 → 서버 `user_reject_change` 통지 | 변경 전 콘텐츠로 되돌리고(신규 파일은 삭제) 서버에 거부 사실(파일·사유·시각)을 보내 다음 턴 LLM 피드백에 반영한다. 카드는 "↩️ 되돌림" 표시 + VSCode Diff 비활성 + 버튼이 "되돌리기 취소"로 토글. | `src/extension.ts` `handleModifiedFileAction('revert')`, `src/executor/tool-executor.ts` `revertFile`, `webview/chat/main.js` `handleModifiedFileReverted` | — |
| 되돌리기 취소(재적용, 로컬 전용) | 되돌리기 직전 캡처한 변경 후 콘텐츠로 재적용한다. 서버에는 거부가 그대로 남는다(로컬 전용임을 주석에 명시). 반복 토글 가능. | `src/extension.ts` `handleModifiedFileAction('unrevert')`, `src/executor/tool-executor.ts` `unrevertFile`, `webview/chat/main.js` `handleModifiedFileUnreverted` | — |
| Write/Edit 직후 파일 자동 열기 | 위임 Write/Edit가 끝나면 그 파일을 preview로 연다. 채팅이 에디터에 있으면 다른 컬럼에 `preserveFocus`로 열어 커서를 뺏지 않고, 사이드바 모드는 종전 동작 그대로. | `src/extension.ts` `wsClient.on('tool_request')`, `src/util/editor-target.ts` `openEditedFile` | — |
| 채팅 그룹을 피하는 컬럼 산정 | `tabGroups`에서 `gtas.chatPanel`/`gtas.chatView` 탭이 있는 그룹을 찾아, 활성 그룹이 채팅이 아니면 그대로, 아니면 채팅 없는 기존 그룹, 없으면 옆 컬럼을 고른다. 채팅이 사이드바에 있으면 `undefined`(옵션을 얹지 않음 = 종전 동작). `showTextDocument` 직접 호출 금지의 근거. | `src/util/editor-target.ts` `fileColumn`, `chatColumns`, `showFile`, `showDiff`, `focusFileColumn` | — |

#### 카테고리 14. 설정 패널·LLM 프로바이더·키체인·설정 실효값
프로바이더·모델·API Key를 프로바이더 단위로 저장하고, 키는 OS 키체인에만 두며, 설정 파일 쓰기 실패에도 이번 창은 살아 있게 한다.

| feature | 설명 | 위치 | 설정 |
|---|---|---|---|
| 프로바이더 목록은 서버가 정한다(하드코딩 없음) | `session_init.config.providers`(또는 구 `LLM_PROVIDERS`)와 `default_provider`를 받아 pill 버튼을 그린다. 어떤 입력란을 보일지는 `capabilities.needs_api_key`/`exposes_endpoint`가 결정하고, 프로바이더 이름 분기(`isVllm` 등)는 없다 — 프로바이더 추가에 vsix 재배포가 필요 없다(ADR-0003). | `src/providers/settings-view.ts` `setProvidersFromServer`, `ProviderMeta`, `ProviderCapabilities`, `webview/settings/main.js` `renderProviderRadios`, `capsOf` | `gtas.llmProvider` |
| 서버 `.env` 기본 프로바이더 시드 | 사용자가 명시적으로 고른 적이 없거나 직전 시드값 그대로면 서버 기본값으로 `gtas.llmProvider`를 갱신한다(`globalState.deepassist.seededProvider`로 판별). | `src/providers/settings-view.ts` `_seedDefaultProvider`, `_sendInit` | `gtas.llmProvider` |
| 모델 칸 형태 = 데이터가 결정(드롭다운/텍스트) | `providers[].models`가 비어 있지 않으면 `<select>`, 비어 있으면 `<input>`. 목록 밖 저장값은 첫 항목으로 보정하고 즉시 메모리 칸에 반영해 "보이는 값 ≠ 보낼 값"을 막는다(ADR-0006). | `webview/settings/main.js` `renderModelField`, `modelsOf`, `modelEl`, `onProviderChange` | `gtas.providerConfigs` |
| 프로바이더별 값 분리 저장 | 모델은 `gtas.providerConfigs = { "<id>": { model } }`, 키는 키체인 `deepassist.apiKeys = { "<id>": key }`. 전환 직전 `captureCurrent()`로 떠나는 프로바이더 값을 거둔다. Base URL은 클라가 갖지 않는다(서버 `.env`가 유일한 출처, 표시는 `default_url`이 왔을 때만). | `webview/settings/main.js` `captureCurrent`, `collect`, `src/providers/settings-view.ts` `_persistConfig`, `normalizeConfigs` | `gtas.providerConfigs` |
| 재연결마다 모델을 서버 기본값으로 되돌림(목록 안 값은 유지) | `session_init`마다 각 프로바이더 모델을 `default_model`로 되돌리되, 서버가 방금 내려준 `models` 목록에 있는 값은 유지한다. 목록에서 사라진 프로바이더 칸은 지운다. API Key는 건드리지 않는다. | `src/providers/settings-view.ts` `_resetModelsToServerDefaults` | `gtas.providerConfigs` |
| Global 전용 쓰기 + 워크스페이스 잔재 제거 | 설정은 Global에만 쓰고 Workspace/WorkspaceFolder에 남은 값을 지워 병합 읽기가 다른 값을 집지 않게 한다. 실패는 키별 1회 경고 토스트. | `src/providers/settings-view.ts` `_updateGlobalOnly`(`warnedSettingWrite`) | — |
| 설정 실효값 오버레이(`EffectiveSettings`) | `settings.json` 쓰기가 실패하면(사용자 파일의 JSON 문법 오류 등) 그 값을 메모리 오버레이로 기억해 이번 창에서는 사용자가 고른 값으로 동작하고, 쓰기가 성공하면 즉시 버린다. `WSClient`와 `SettingsViewProvider`가 같은 인스턴스를 공유. 오버레이 발생/해제를 로그로. | `src/util/effective-settings.ts` `EffectiveSettings.get`·`noteWriteFailure`·`noteWriteSuccess`, `src/connection/ws-client.ts` `sendPrompt` | — |
| API Key 키체인 보관(`CredentialStore`) | VSCode `SecretStorage`(OS 키체인)에 프로바이더별 JSON 맵으로 저장. 동기 `get(provider)`를 위해 activate에서 1회 로드해 메모리 캐시하고, 다른 창의 변경은 `secrets.onDidChange`로 반영. 프로바이더가 빈 값이면 "키 문제가 아니라 프로바이더 선택 유실"을 1회 로그. | `src/util/credential-store.ts` `CredentialStore.load`·`get`·`set`·`all` | 키체인 `deepassist.apiKeys` |
| 읽기 실패와 "정말 비었음" 구분(`ReadResult`) | 손상된 JSON·키체인 접근 실패를 빈 맵으로 취급하지 않아, 자기 `store()`가 발화한 `onDidChange`가 방금 저장한 키를 지우는 일을 막는다. | `src/util/credential-store.ts` `readMap`, `ReadResult` | — |
| 저장 실패 알림(래치) | 키체인 쓰기 실패 시 로그 + "이번 창에서는 동작하지만 재시작하면 사라집니다" 경고를 성공할 때까지 1회 띄운다. `set()`은 실제 기록 여부를 boolean으로 돌려준다. | `src/util/credential-store.ts` `writeMap`(`warnedWriteFailure`) | — |
| 구 저장 형태 자동 이관 | 평문 `gtas.apiKey`(모든 스코프)와 단일 시크릿 `deepassist.apiKey`를 그 시점의 `gtas.llmProvider` 칸으로 옮기고 원본을 삭제한다. `gtas.ollamaUrl/vllmUrl/openaiBaseUrl`·Ollama 선택(v0.1.12), `gtas.model/baseUrl`(v0.1.22, 모델은 프로바이더 칸으로 이관)도 1회 정리(globalState 플래그). | `src/util/credential-store.ts` `readLegacySecret`·`readLegacySetting`·`clearLegacySetting`, `src/extension.ts` `migrateLegacySettings`, `migrateToProviderScopedSettings` | — |
| `input` 이벤트 자동 저장(디바운스 400ms) + `change` 즉시 확정 | 저장 버튼 없이 타이핑 중 자동 저장한다(패널을 접어도 유실 없음). 드롭다운도 같은 핸들러. | `webview/settings/main.js` `persistSoon`, `persistNow`, `SAVE_DEBOUNCE_MS` | — |
| "저장됨" 표시는 `persist_result` 후에만 | 확장이 키체인 쓰기 + Global 설정 쓰기의 실제 성공 여부를 `persist_result`로 돌려주면 그때 "✓ 저장됨"(2초 후 사라짐) 또는 "⚠ 저장 실패 — 이 창에서만 유지됩니다"(지우지 않음)를 표시한다. | `webview/settings/main.js` `showSaveResult`, `src/providers/settings-view.ts` `_persistConfig` | — |
| 연결 테스트(서버 경유) | 대기 중 디바운스를 먼저 확정한 뒤 `test_llm_connection`을 서버로 보내고 `test_llm_connection_result`를 15초 안에 기다린다. 서버가 실행과 같은 `resolve()` 규칙으로 판정하므로 "테스트는 통과하는데 실행만 실패"가 구조적으로 안 생긴다. WS 미연결이면 명시 에러(HTTP 폴백 없음). | `src/providers/settings-view.ts` `_testConnection`, `_testViaServer`, `handleTestResult`, `webview/settings/main.js` `connection-test-btn` | — |
| 설정 패널은 서버 URL을 읽지도 쓰지도 않음 | `#server-url` 입력란을 없애 저장 왕복이 사용자의 `gtas.serverUrl`을 `""`로 지우던 사고를 막는다(`test/settings-server-url.test.js`가 고정). | `webview/settings/index.html` 주석, `src/providers/settings-view.ts` `_sendInit` | — |
| `fetch_models` 미요청 | 모델 목록 조회 메시지는 구버전 vsix 호환용으로 protocol에만 남고 확장은 요청하지 않는다. | `src/extension.ts` 주석(`fetch_models`), `src/connection/ws-client.ts` `MessageType` | — |
| API Key 힌트 문구 | 서버 `.env`에 키가 있으면 "비우면 서버 .env의 키를 사용", 없으면 "이 키로 사용량이 과금됩니다"를 보인다(`has_env_api_key`). | `webview/settings/main.js` `onProviderChange` | — |

#### 카테고리 15. 자동 업데이트·설치
서버가 게시한 vsix를 `session_init`으로 알고, 검증해 내려받고, 폐쇄망에서도 설치되게 한다(ADR-0008).

| feature | 설명 | 위치 | 설정 |
|---|---|---|---|
| `session_init.client_update` 기반 알림(폴링 없음) | 접속·재접속마다 오는 핸드셰이크의 `client_update`를 `normalizeUpdateInfo`로 검사하고 설치본보다 높을 때만 알린다. 같은 창에서 같은 버전은 한 번만(`notified`). 모든 판정 근거를 출력 채널에 남긴다. | `src/update/update-notice.ts` `UpdateNotifier.handleSessionInit`, `maybeNotify` | — |
| payload 신뢰 경계(`normalizeUpdateInfo`) | version(`x.y.z`)·`.vsix` 파일명(경로 성분·`..`·선행 점 거부)·64자 hex sha256·size>0 중 하나라도 어긋나면 통째로 무시. `session_init`과 `/api/client/latest` 재확인이 같은 검사를 거친다. | `src/update/version.ts` `normalizeUpdateInfo`, `isValidVersion` | — |
| 숫자 semver 비교 | `1.0.10 > 1.0.9`처럼 숫자로 비교하고, 형식이 아니면 비교하지 않는다(판단 불가를 "업데이트 있음"으로 만들지 않음). | `src/update/version.ts` `compareVersions`, `isNewerVersion` | — |
| 다운로드 호스트는 현재 서버에서만 파생 | `ws://h:8000/ws` → `http://h:8000` 으로 바꾸고 `download_path`/`manifest_path`는 경로 형태일 때만 받아들인다(절대 URL·`//host`는 기본 경로로 대체). 매니페스트 한 줄로 임의 호스트에 붙일 수 없다. | `src/update/version.ts` `httpBaseFrom`, `joinPath`, `downloadUrlFrom`, `latestUrlFrom` | — |
| `gtas.autoUpdate` 3모드 | `prompt`(기본, 알림 후 사용자 선택) / `auto`(묻지 않고 설치, 리로드만 제안) / `off`(알리지 않음). 값은 판정 시점에 읽는다. `off`여도 서버 `min_version` 미달이면 경고로 알리고, `auto`여도 건너뛴 버전은 설치하지 않으며, 수동 확인은 모드와 무관하게 항상 묻는다. | `src/update/update-notice.ts` `readMode`, `maybeNotify` | `gtas.autoUpdate` |
| "이 버전 건너뛰기" | 알림에서 건너뛰면 `globalState`에 기록해 다음 창에서도 그 버전은 알리지 않는다(최소 요구 미달이면 버튼 자체를 주지 않음). | `src/update/update-notice.ts` `SKIP_KEY` | — |
| 서버 최소 요구 버전 경고 | `min_version`보다 낮으면 정보 알림이 아니라 경고 알림("업데이트가 필요합니다")으로 문구를 바꾼다. 접속 차단은 하지 않는다. | `src/update/update-notice.ts` `maybeNotify`(`stale`) | — |
| 수동 확인 명령 | `DeepAssist: Check for Update`가 건너뛰기·중복 억제를 무시하고 다시 판정한다. 서버가 배포본을 안 알려줬으면 그 사실을 안내. | `src/update/update-notice.ts` `checkNow` | 명령 `gtas.checkForUpdate` |
| 내려받기 직전 매니페스트 재확인 | 클릭 시점에 `/api/client/latest`를 다시 읽어(10초, 64KB 상한, 진행 알림 표시) 기대값(size·sha256)과 바이트를 같은 세대에서 얻는다. 배포본이 바뀌었으면 로그로 남기고 새 값으로 진행. | `src/update/update-notice.ts` `refreshed`, `src/update/installer.ts` `fetchManifestJson` | — |
| 다운그레이드 거부 | 재확인 결과가 설치본보다 높지 않으면(서버 롤백) 설치하지 않고 사유를 알린다 — "새 버전"을 보고 눌렀는데 더 낮은 버전이 깔리는 일을 막는다. | `src/update/update-notice.ts` `refreshed` | — |
| 진행률 표시 + 취소 가능 다운로드 | stdlib http/https(프록시 미경유 — 사내 서버라 인터스티셜 회피)로 받으며 1%마다 진행 알림 갱신, 30초 무응답 중단, 취소 토큰 지원. | `src/update/installer.ts` `downloadAndVerify`, `fetchBinary` (`IDLE_TIMEOUT_MS`) | — |
| 같은 호스트 리다이렉트만 추종(최대 3회) | 다른 호스트로의 3xx는 거부한다 — 호스트를 서버가 정하지 못하게 한 설계를 리다이렉트로 우회할 수 없게. | `src/update/installer.ts` `fetchBinary` (`MAX_REDIRECTS`) | — |
| sha256·크기 검증 후 globalStorage 저장 · 이전 vsix 정리 | 크기·해시가 어긋나면 설치하지 않는다(전송 손상·중간 절단 방어). 통과한 파일만 `globalStorageUri`에 두고 예전 `.vsix`를 지운다. | `src/update/installer.ts` `downloadAndVerify`, `pruneOldVsix` | — |
| 설치 3경로: 내장 명령 → code CLI → 수동 | `workbench.extensions.installExtension`(25초 상한)이 폐쇄망에서 갤러리에 붙다 실패하므로 언제나 CLI(`code --install-extension <vsix> --force`, 30초)를 시도하고, 둘 다 실패하면 양쪽 사유를 합쳐 알린다. 실패 분류는 로그용 꼬리표일 뿐 분기에 쓰지 않는다. | `src/update/installer.ts` `UpdateInstaller.run`, `installViaCli`, `classifyBuiltinFailure`, `withTimeout` | env `DEEPASSIST_UPDATE_DISABLE_CLI=1`(진단용) |
| CLI 탐색은 `process.execPath`부터 | 실행 중인 VSCode 자신의 `bin/code(.cmd)`·`bin/remote-cli` → `appRoot` 파생 → PATH(`PATHEXT` 순) 순으로 찾되 절대 경로만 쓴다(빈 execPath가 cwd의 `bin/code`를 실행하던 재현 사고 방지). | `src/update/installer.ts` `resolveCodeCli`, `isExecutable`, `whichOnPath` | — |
| Windows `.cmd`는 셸 spawn + 인자 따옴표 | Node의 CVE-2024-27980 변경으로 `.cmd/.bat`은 `shell:true`가 필요하고 그때만 공백 경로를 따옴표로 감싼다(플랫폼별 순수 함수로 테스트 고정). | `src/update/installer.ts` `buildCliSpawn`, `shellQuote` | — |
| 실패 단계 구분(`stage: download | install`) | 다운로드 실패는 "다시 시도 / 브라우저로 열기"만 주고(받아 둔 파일이 없다), 설치 실패는 파일을 남기고 "파일 위치 열기 / 설치 명령 복사"를 준다. CLI를 못 찾았으면 복사 버튼을 주지 않고, 복사 명령은 CLI 절대 경로를 쓴다. | `src/update/update-notice.ts` `update`, `src/update/installer.ts` `InstallOutcome` | — |
| 턴 실행 중 리로드 제안 보류 | 설치 후 리로드 제안은 `statusBar.isRunning()`이 false일 때만 하고, 미뤄진 제안은 `agent_complete`와 재접속 `session_init` 양쪽에서 다시 묻는다(턴 도중 끊기면 `agent_complete`가 영영 안 오므로). | `src/update/update-notice.ts` `promptReload`, `notifyTurnIdle`, `pendingReload` | — |

#### 카테고리 16. 명령·단축키·메뉴·활성화
package.json `contributes`와 확장 진입점의 등록 사항.

| feature | 설명 | 위치 | 설정 |
|---|---|---|---|
| Activity Bar 컨테이너 + Chat/Settings 뷰 | `gtas` 컨테이너(아이콘 `media/deepassist-icon.svg`)에 `gtas.chatView`·`gtas.settingsView` 두 webview 뷰. | `package.json` `contributes.viewsContainers`·`views` | — |
| 명령 9종 | Send Prompt / Stop Agent / Check for Update / Switch App / Open VSCode Settings / Open Settings Panel / Show Logs / Add to Context / Open Chat in Editor. | `package.json` `contributes.commands`, `src/extension.ts` `registerCommand` | (아래 목록 표) |
| 단축키 `Ctrl+Shift+G` | 채팅 뷰를 드러내고 입력창에 포커스. 상태바 클릭도 같은 명령. | `package.json` `keybindings`, `src/extension.ts` `gtas.sendPrompt`, `src/providers/chat-controller.ts` `focusInput` | — |
| 컨텍스트 메뉴 4곳 | explorer/context · editor/title/context · editor/context에 "Add to Context", 채팅 뷰 타이틀에 "Open Chat in Editor"(`$(layout-panel-off)` 아이콘). | `package.json` `contributes.menus` | — |
| `onStartupFinished` 활성화 · 서버 연결 순서 | 기동 후 자동 활성화 → 자격증명 로드 → 마이그레이션 → 뷰 등록 → 이벤트 배선 → 신원 해석 → 연결. 순서가 계약(키 이관이 프로바이더 마이그레이션보다 먼저, 신원이 connect보다 먼저). | `package.json` `activationEvents`, `src/extension.ts` `activate` | — |
| 서버 메시지 라우팅 배선 | `tool_request`·`tool_cancel`·`status_update`·`agent_text`·`progress_update`·`tool_call_start/update`·`agent_activity`·`finding_added`·`phase_enter/exit`·`modified_file_diff`·`approval_request/resolved`·`clarification_request`·`agent_complete`·`session_init`·`test_llm_connection_result`·`error`를 각각 실행기/컨트롤러/상태바/설정 뷰로 배선한다. | `src/extension.ts` `wsClient.on(...)` 일련, `src/connection/ws-client.ts` `MessageType` | — |

#### 카테고리 17. 빌드·배포·테스트
vsix를 만들고 서버 배포 디렉토리에 게시하며, 확장 호스트 없이 계약을 고정하는 테스트.

| feature | 설명 | 위치 | 설정 |
|---|---|---|---|
| esbuild 단일 번들 | `src/extension.ts`를 `dist/extension.js`(cjs, node20)로 번들하고 ws·marked·dompurify·undici를 인라인해 `node_modules` 없이 동작. `vscode`만 external. `--production`(minify) / `--watch`. | `esbuild.js`, `package.json` `scripts.compile/watch/vscode:prepublish` | — |
| 빌드 시점 URL 주입(`define`) | `GTAS_SERVER_URL`·`GTAS_DIRECTORY_URL`을 `__DEFAULT_SERVER_URL__`·`__DEFAULT_DIRECTORY_URL__`로 굽는다. 꺾쇠(`<...>`) 자리표시자는 걸러 빈 값으로 빌드하고 경고. | `esbuild.js` `defaultServerUrl`·`defaultDirectoryUrl` | env `GTAS_SERVER_URL`, `GTAS_DIRECTORY_URL` |
| `build_client.sh` — 빌드 + 기본 게시 | Node 20+ 확인 → npm install → `check-types` → 리포 `.env`에서 URL 두 줄만 뽑아(전체 source 안 함) 출처와 함께 출력 → production 번들 → `vsce package` → `dist/client/`(또는 `PUBLISH_DIR`)에 게시. `EXT_DIR`로 대상 지정, 형제 리포 폴백. `--no-publish`·`--notes`·`--allow-no-url`. | `build_client.sh`(루트) | env `PUBLISH_DIR`, `PUBLISH_NOTES`, `PUBLISH_MIN_VERSION`, `EXT_DIR` |
| 주소 없는 vsix 게시 거부(URLGUARD) | `GTAS_SERVER_URL`이 비면 빌드는 되지만 게시는 거부한다(`--allow-no-url`로만 강행). `tests/test_client_url_guard.py`가 `URLGUARD-BEGIN~END` 블록을 잘라 실행. | `build_client.sh` `URLGUARD` 블록 | — |
| 게시 순서·원자성(PUBLISH) | vsix를 `.part`에 쓰고 `mv` → sha256·size 계산 → `latest.json.tmp`를 `mv`로 교체 → 그 뒤에 예전 vsix 정리(우리가 만든 디렉토리임이 확실할 때만). `tests/test_client_publish.py`가 블록을 잘라 실행. | `build_client.sh` `PUBLISH-BEGIN~END` | — |
| version은 배포 조건 | `package.json.version`을 올리지 않으면 VSCode도 서버 알림도 새 버전으로 보지 않는다. 서버 `deepassist/__init__.py.__version__`과 한 세트(`tests/test_version_alignment.py`). | `package.json` `version`, `build_client.sh`(`CUR_VER`) | — |
| jsdom 렌더 계약 테스트 | 실물 `webview/chat/index.html`+`main.js`(marked/DOMPurify/progress 스텁)를 띄워 세그먼트 순서·델타/완결·도구 카드·추론 접힘·복사 범위·서브에이전트 요약·구버전 폴백·`agent-current` 수명, 끊김 시 마감(승인 카운트다운 포함)을 고정한다. | `test/chat-render.test.js`, `test/chat-disconnect.test.js`, `test/helpers/chat-dom.js` | `npm test` |
| 스타일 적용 테스트(캐스케이드) | `theme.css`·`styles.css`를 실물 그대로 인라인해 `getComputedStyle`로 `md-body` 적용·목록 들여쓰기·긴 토큰 줄바꿈·표 자체 스크롤·이름 말줄임을 확인한다. reduced-motion 가드 부재·스피너 노드 재사용·tick 최소 갱신도 고정. | `test/markdown-surface.test.js`, `test/progress-render.test.js` | — |
| 실물 sanitizer 테스트 | 실물 marked + DOMPurify로 체크박스 보존·항상 disabled·비체크박스 input 제거·href 검사 유지·스크립트 제거를 검증. | `test/markdown-sanitize.test.js` | — |
| 설정 패널 계약 테스트 | 실물 settings webview로 목록→드롭다운/텍스트, 저장·연결 테스트 payload, 프로바이더별 분리, 목록 밖 값 보정, 재연결 시 형태 변경, serverUrl 미송신을 고정. | `test/settings-render.test.js`, `test/settings-server-url.test.js`, `test/helpers/settings-dom.js` | — |
| 업데이트·설치·버전 테스트 | 순수 판정부(esbuild 번들 실행), 알림 정책(모드·건너뛰기·min_version·리로드 게이트·재확인·다운그레이드), 다운로드 검증·리다이렉트·CLI 폴백(Windows `.cmd`·execPath·상대 경로 방어)을 고정. | `test/update-version.test.js`, `test/update-notice.test.js`, `test/update-install.test.js`, `test/update-install-cli.test.js` | — |
| egress·신원·상태바 테스트 | `bypassesProxy`/dispatcher 선택 규칙, 신원 조회의 사번 파싱·URL 조립·모든 실패 경로의 detail·EMP_NO 대조·설정 우선순위, 상태바 "끊김 ⇒ 실행 중 아님"을 고정. | `test/http-dispatcher.test.js`, `test/identity.test.js`, `test/status-bar.test.js`, `test/helpers/vscode-stub.js`, `test/helpers/load-ts.js` | — |
| 타입 검사 | `tsc --noEmit`(strict). 빌드 스크립트가 번들 전에 돌린다. | `tsconfig.json`, `package.json` `scripts.check-types` | — |

---

#### 실행 가능한 클라 도구 목록
`ToolExecutor.execute()`의 `switch (req.tool_name)`이 처리하는 이름 전부. 결과 형태는 `{output, success, duration, side_effects?}`.

| tool name | 역할 | 주요 인자 | 안전장치·상한 | 취소(ABORTABLE) | heartbeat |
|---|---|---|---|---|---|
| `Read` | 텍스트 파일 읽기(줄번호 부여, 줄 끝 공백 제거) | `file_path`, `start_line`, `end_line`, `max_lines`(기본 500) | 인코딩 판별·비UTF-8 경고·바이너리 거절, ≤5MB 전량/ >5MB 스트리밍, 200MB 초과 거절 | 아니오 | 아니오 |
| `Write` | 파일 생성/덮어쓰기 + diff 보고 | `file_path`, `content` | 10MB 상한, 디렉토리 자동 생성, 비UTF-8 파일 덮어쓰기 차단, BOM 보존, EPERM/EBUSY 재시도→chmod→WorkspaceEdit 폴백 | 아니오 | 아니오 |
| `Edit` | 문자열 치환 1건(또는 `replace_all`) + diff | `file_path`, `old_string/new_string`(또는 `old_text/new_text`), `replace_all` | EOL 정규화, 트레일링 공백·내부 공백 관용 폴백(모호 시 미적용), 비UTF-8 차단, 가장 비슷한 줄 진단 | 아니오 | 아니오 |
| `MultiEdit` | 한 파일 다중 치환(all-or-nothing) | `file_path`, `edits[{old_string,new_string,replace_all}]` | 메모리 사전 검증(모호 매치 줄번호 보고), 임시파일+rename 원자 쓰기, 비UTF-8 차단 | 아니오 | 아니오 |
| `Glob` | 파일 패턴 탐색(JS 구현) | `pattern`, `path`, `limit`(기본 200, 최대 50000) | 30만 항목/20초/깊이 20, readdir 4초, SKIP_DIRS·점 디렉토리 스킵, 부분 결과 표기 | 예(부분 결과) | 예 |
| `Grep` | 정규식 내용 검색(JS 구현) | `pattern`, `path`, `include`, `max_matches`(기본 200, 최대 2000) | 잘못된 정규식 거절, 5MB 초과·바이너리 스킵, 파일별 3초·전체 20초, 절단 명시, 인코딩 판별 | 예(부분 결과) | 예 |
| `Bash` | 셸 명령 실행(cwd=워크스페이스) | `command`, `timeout`(초, 1~1800, 기본 300) | OS별 셸 자동 선택(bash/WSL/Git Bash/PowerShell), 재앙 명령 차단, spawn EPERM 재시도 2회, 전체 경과 타임아웃+SIGKILL, 출력 10000자 절삭, 인코딩 판별·경고, `exit 1` 분류 규칙 | 예(SIGKILL) | 예 |
| `WebSearch` | DuckDuckGo 검색(무API키, 클라 PC egress) | `query`, `max_results`(1~20, 기본 6) | 15초·2MB, 3회 재시도(5xx/429/네트워크만), 봇 챌린지·인터스티셜 감지, 프록시/NO_PROXY/사내 CA | 예(fetch abort) | 아니오 |
| `WebFetch` | URL 본문 읽기(HTML→텍스트) | `url` | http/https만, SSRF(사설·루프백·링크로컬) 거부, 20초·2MB, 30000자 절삭, 인터스티셜 감지, charset 판별, 프록시/CA | 예(fetch abort) | 아니오 |
| `GetDiagnostics` | VSCode LSP 진단 조회 | `file_path`(선택), `severity`(all/error/warning/info/hint) | 최대 200건, 워크스페이스 밖 제외 | 아니오 | 예 |
| `GetSelection` | 활성 에디터 선택 텍스트 | — | 선택 없음/에디터 없음 시 안내와 함께 실패 | 아니오 | 아니오 |
| `RunInTerminal` | VSCode 터미널에 명령 전송(출력 미캡처) | `command`, `name`(기본 DeepAssist), `show` | 터미널 재사용 | 아니오 | 예 |
| `GetOutline` | 문서 심볼 트리 | `file_path` | 문서 열기·심볼 조회 각 15초 타임아웃 | 아니오 | 예 |
| `FindSymbol` | 워크스페이스 심볼 검색 | `query`, `max_results`(기본 30) | 생략 건수 안내 | 아니오 | 아니오 |
| `FindReferences` | 참조 찾기 | `file_path`, `line`, `character`(1-based) | 위치·식별자 검증, 15초 타임아웃 | 아니오 | 예 |
| `GoToDefinition` | 정의로 이동 | `file_path`, `line`, `character`(1-based) | 위치·식별자 검증 | 아니오 | 아니오 |

(그 외 이름은 `알 수 없는 도구`로 실패 반환.)

#### 사용자 명령·설정 키 목록 (package.json 기준)

##### 명령
| 명령 ID | 제목 | 동작 | 노출 |
|---|---|---|---|
| `gtas.sendPrompt` | DeepAssist: Send Prompt | 채팅 뷰 표시 + 입력창 포커스 | 단축키 `ctrl+shift+g`, 상태바 클릭 |
| `gtas.stop` | DeepAssist: Stop Agent | 서버에 `stop_request` | 명령 팔레트 |
| `gtas.checkForUpdate` | DeepAssist: Check for Update | 배포본 재판정(모드·건너뛰기 무시) | 명령 팔레트 |
| `gtas.switchApp` | DeepAssist: Switch App | QuickPick으로 앱 선택(서버가 apps를 줄 때만 의미) | 명령 팔레트 |
| `gtas.configure` | DeepAssist: Open VSCode Settings | `workbench.action.openSettings gtas` | 명령 팔레트 |
| `gtas.openSettingsView` | DeepAssist: Open Settings Panel | `gtas.settingsView.focus` | 명령 팔레트, 채팅 헤더 ⚙ |
| `gtas.showLogs` | DeepAssist: Show Logs | 출력 채널 `DeepAssist` 열기 | 명령 팔레트 |
| `gtas.attachToContext` | DeepAssist: Add to Context | 경로/스니펫 첨부 | explorer/context, editor/title/context, editor/context |
| `gtas.openChatInEditor` | DeepAssist: Open Chat in Editor | 에디터 영역에 채팅 패널(Beside) | 채팅 뷰 타이틀 아이콘, 명령 팔레트 |

##### 설정 키 (`contributes.configuration`)
| 키 | 타입/기본값 | 의미 |
|---|---|---|
| `gtas.serverUrl` | string, `""` | 서버 WS URL. 비우면 빌드 주입값. 값이 있으면 재빌드보다 우선(우선순위 1위). |
| `gtas.directoryUrl` | string, `""`, scope machine | 사번→이름·부서 조회 URL. 비우면 빌드 주입값(`GTAS_DIRECTORY_URL`). 성공 12h/실패 10m 캐시. |
| `gtas.ws.perMessageDeflate` | boolean, `true` | WS 압축. 사내 L7 장비 끊김 원인 판별용 노브(창 리로드 필요). |
| `gtas.autoUpdate` | enum `prompt`/`auto`/`off`, `prompt` | 새 버전 게시 시 동작. `off`여도 최소 요구 미달이면 알림. |
| `gtas.defaultApp` | string, `deep_assist` | 기본 Agent App. |
| `gtas.llmProvider` | string, `""` | LLM 프로바이더 id(목록은 서버 session_init). 비우면 서버 `.env` 기본. |
| `gtas.providerConfigs` | object, `{}` | `{ "<provider>": { "model": "…" } }` — 설정 패널이 관리. 키·Base URL은 여기 없음. |
| `deepassist.tls.caFile` | string, `""` | 추가 신뢰 CA PEM 파일 경로(웹 도구·신원 조회 공용 CA 번들에 병합). |
| `deepassist.tls.caPem` | string, `""` | 추가 신뢰 CA PEM 본문. |
| `deepassist.tls.rejectUnauthorized` | boolean, `true` | false면 TLS 검증 생략(임시 디버깅). `http.proxyStrictSSL=false`도 동일. |

##### 그 밖의 저장소·환경 노브(코드 확인)
| 항목 | 위치 | 의미 |
|---|---|---|
| 키체인 `deepassist.apiKeys` | `SecretStorage` | 프로바이더별 API Key JSON 맵(유일한 키 보관소). 구 `deepassist.apiKey`·`gtas.apiKey`는 자동 이관 후 삭제. |
| `globalState` `deepassist.identity.v1` | identity 캐시 | `{at, url, identity}` — 형태 검증 후 사용. |
| `globalState` `deepassist.skippedUpdateVersion` / `deepassist.seededProvider` / `deepassist.migratedSettings.v0_1_12` / `.v0_1_22` / `gtas.authToken` | 각 모듈 | 건너뛴 버전 / 시드한 기본 프로바이더 / 마이그레이션 완료 플래그 / (미사용) 토큰. |
| webview `vscode.setState` | chat main.js | `mode`(agent/chat), `collapsedSections`. |
| env `GTAS_SERVER_URL`, `GTAS_DIRECTORY_URL` | 런타임(서버 URL만)·빌드 | 런타임 2순위 / 빌드 주입 원천. |
| env `HTTP_PROXY`/`HTTPS_PROXY`(대소문자)·`NO_PROXY`/`no_proxy`, VSCode `http.proxy`·`http.noProxy`·`http.proxyStrictSSL` | http-dispatcher | 웹 도구 프록시·우회·TLS 검증. |
| env `NODE_EXTRA_CA_CERTS` | http-dispatcher | CA 번들에 병합. |
| env `DEEPASSIST_UPDATE_DISABLE_CLI=1` | installer | CLI 설치 폴백 끄기(진단용). |
| env `PUBLISH_DIR`·`PUBLISH_NOTES`·`PUBLISH_MIN_VERSION`·`EXT_DIR` | build_client.sh | 게시 위치·변경 요약·최소 클라 버전·대상 확장 디렉토리. |

### 4.4 세대별 모듈 구현 이력 (커밋 기준)

최종 형태의 각 모듈이 어떤 커밋으로 만들어졌는지, 그리고 이전 세대에서 같은 자리에 무엇이 있었는지의 기록이다.

#### 4.4.1 ④ DeepAssist(dev_agent) — 모듈별 구현 커밋

| 모듈 | 구현·개선된 feature (월, 대표 커밋) |
|---|---|
| **orchestrator** (`query()` 조립 · `_translate` · 종료 게이트 · 프롬프트) | SDK 메시지→UI 프로토콜 번역 골격(07 `0bfc328`) · SDK env 정합·cwd 고정·첨부 전달(07 `480c188`) · OS별 지시문·위임 프롬프트(07 `9d9feff`) · 종료형 ResultMessage 능동 break로 freeze 해소(07 `a10ba9a`) · `_end_gate`(pending_ids·`wait_settled`)와 `finish_turn` 단일 창구(07 `4ab565f`, `007c004`) · 서브에이전트 서버 수확·resume 종합(07 `ed8d6cc`, `38652b4`) · 턴 요약·barren 판정(07~08 `9762ae3`, `a09b444`) · `setting_sources=[]`(08 `4b02e21`) · BYOK 배선·MissingCredential 사전 거부(08 `347165d`) · 토큰 스트리밍 `AgentTextEmitter`·`ThinkSplitter`(08 `5666569`, `3f7bd01`) · 1665→974줄 분할(08 `005d266`) · 컨텍스트 초과·`sdk_stream_broken` 분류·error 프레임(09 `4f1de46`, `81c7793`) · `task_notification` 대기(09 `65929d2`) |
| **ws** (bridge · session · handler) | async 위임 브리지 → 루프/스레드 안전화(07 `0bfc328`, `8631500`) · hard_deadline·heartbeat 클램프(07 `a10ba9a`) · `tool_cancel`·`send_soon`·지각 결과 흡수(07 `4ab565f`) · 절단 예외 분류 `is_disconnect`(07 `05f11ba`) · 세션 리소스 회수(cwd→트랜스크립트→스풀, 소유자 표식)(07~08 `c9354cc`, `0b1b590`) · session_init에 providers/capabilities/models/client_update(07~08) · uvicorn PING·루프 lag 모니터(08 `d8d3ac0`) · call_id 연결 uuid 접두(09 `e062012`) · 신원 헤더 6개 파싱·상한(09 `d46f013`~) · ServerLoad(09 `ad9e47a`) · 계약 테스트 17건(08 `76df907`) |
| **tools** (위임 도구 · registry · web · knowledge) | 위임형 MCP 6종(07 `0bfc328`) · `file_path` 정합·경로 정규화(07 `ffa0ead`) · **registry SSOT**(07 `9cb6f88`) · knowledge RAG → 코드 RAG 폐기 → `rag_search` 단일(07 `8205f71`, `1a645a7`) · `web_search`·`web_fetch`(07 `5707da5`) · RAG `to_thread` offload + 락(07 `18e31d4`) · 서버 스풀 read 우회(08 `31e4766`) · 없는 경로 안내·glob/grep `path`·bash timeout 주입(08 `19c6718`) · Bash 실패 힌트(08 `e068b3e`) · 도구 시작/종료 통지 전 경로(08 `bff233d`) · 게이트웨이 키 주입(09 `8e3a8a2`) · 도구 결과 크기 계측(09 `81c7793`) |
| **subagent** | Agent/Task 사전승인·drain(07 `b0c50a9`) · 백그라운드 ack 판정(07 `862056f`) · 기본 OFF 회피 → 철회, **회수 도구 한 세트 승인**(07 `c9fa807`) · TaskList 경로·Task* 6종+SendMessage(07 `b565e85`) · 서버 수확·트랜스크립트 폴백(07 `dc4dc92`) · 모듈 분리 + 라이프사이클 테스트(08 `44c1d27`) · `task_notification`·`reconcile_missing_agents`(09 `65929d2`) |
| **llm** (providers · env · registry) | 연결 테스트 서버 구현·Ollama 제거(07 `09a5c12`) · `.env` 기본값 SSOT(07 `7f2c4c3`) · `LLMProvider` ABC·Capabilities·registry·`resolve()` 단일화(08 `1047003`) · `build_agent_env()` legacy/byok·키 누출 방지·redact 로그(08 `347165d`) · `/v1/models` 조회(08 `c7bfc32`) · 엔드포인트 일원화 시도→revert(08 `b2db1a8`→`fe26223`) · `exposes_endpoint`·`needs_api_key`(08 `db2690d`) · `env_models()`·`ui_meta.models`(08 `490b776`) · `default_model` 빈 값 허용(09 `c1740af`) |
| **rag** | client에서 자기완결 이식(07 `8205f71`) · 마크다운 전용·`_is_code_db` 가드(07 `1a645a7`) · 외부 RAG DB(term_index 선택 파일)(08 `1f3890e`) · 임베딩·리랭커 OpenAI 호환 원격화·ContextVar Config(08 `3c83ed9`) · `set_k()` FAISS 후보 반영·top_k 조정(08 `8747db7`) · 호출자별 키 출처 문구(09 `8e3a8a2`) |
| **config · infra** (start.sh · .env · client_dist · 배포) | 포트 고정·`.env.sample`(07) · LiteLLM/vLLM 외부화(07 `269e1e7`) · `_pin_claude_config_dir()`(07 `cba178e`) · `GTAS_SERVER_URL` 빌드 주입 → 게시 가드(08~09 `d549f9f`, `78c96b0`) · `OPENAI_MODELS` 인용 규칙·`test_env_sample`(08) · LOG_LEVEL WARNING·access INFO(08~09) · `client_dist.py` 매니페스트 검증·`/api/client/*`·원자적 게시(08~09 `4235307`, `464cefd`) · `WS_PING_*`·`LOOP_LAG_*`·`STREAM_*`·`SDK_MAX_BUFFER_BYTES` 노브(08~09) · `serverload.py`·`__version__` 정렬 테스트(09) |
| **deepassist-vscode 확장** (webview · ws-client · tool-executor · settings · update · util) | 확장 동봉·브랜드 교체(07 `1936cd4`) · 실행 중 에이전트 패널·`tool_cancel`·`cancelAll()`(07) · web 도구·OS CA·프록시(07 `5707da5`) · 재연결 상태머신 R1~R5(07 `56646e5`) · capabilities 설정 패널·SecretStorage·프로바이더별 저장소·`EffectiveSettings`(08 `c7bfc32`, `f910376`, `db2690d`, `1ac221a`) · 텍스트 인코딩 CP949·charset(08 `4e2c4ad`) · 인터프리터 실측·EPERM 재시도·Edit 폴백(08) · append 타임라인·도구 카드·추론 `<details>`(08 `c0cae73`) · keepalive·미전송 재전송·`markTurnInterrupted`(08 `d8d3ac0`) · 자동 업데이트 `update/*`·설치 3경로·다운그레이드 거부(08~09) · `editor-target.ts`(08) · call_id·증분 렌더·reduced-motion(09) · 오류 카드(09 `81c7793`) · `util/identity.ts`·`util/http-dispatcher.ts`(CA·프록시 SSOT)·curl 폴백(09) · jsdom 테스트·`npm test` 복원(08). 클라 version 0.1.1 → 1.0.27 |
| **테스트** | 서버 pytest 0 → 37(08-02) → 216(08-13) → 394(08-30) → 524건(09-17) · 클라 node --test 0 → 10(08-16) → 168건(09-04) · AsyncBridge 계약 테스트 17건(별도 스레드 두 번째 루프)(08 `76df907`) · jsdom 채팅 렌더 테스트(08 `e34e9d6`) · 업데이트/설치 테스트(실제 로컬 HTTP)(08 `e16a7d5`) · `npm test` 0건 실행 복원(08 `338a314`) · 계약 고정 테스트(버전 정렬·.env 인용·URL 가드·클라/서버 상한 쌍)(08~09 `87df718`, `d503283`, `78c96b0`) |

#### 4.4.2 ③ G-TAS(dev_agent_client) — 자체 에이전트 엔진 세대

| 모듈 | 구현·개선된 feature (월, 대표 커밋) |
|---|---|
| **서버 에이전트 코어·파이프라인** (`g_tas_server/agent/`, `pipelines/`) | 파이프라인 패키지 분리(04 `1549add`) · 도구 결과 캐시·멀티턴 히스토리(04 `b152f3f`) · 리뷰 파이프라인 + Survey/Briefing·페이지네이션·Triage(04~05 `df7acfa`, `9cc3f62`) · 프롬프트 prefix/동적 분리(05 `a2ec4da`) · LSP verifier·FindingsStore SQLite·병렬 디스패치·Scratch(05) · Plan Mode 승인·되돌리기·Hooks·Sub-agent Task(05 `037d6a5`, `f0b0488`) · 장비 컨벤션 결정론 주입(05 `f5b38c0`) · Phase별 temperature·도구 strategy·per-tool 스키마(05) · G1/G2 거대 파일(적응형 Read·근거 검증·요구사항 핀·작업 원장)(06) · **단일 유연 루프**(07 `a1f1e5e`, `b1f6b45`, `f0d89c7`) · 토큰 기반 예산(07 `a341b43`) · 분해-완주·완주 오케스트레이터(07 `b715ee2`, `f8e9c4b`, `7fe0b8e`, `e0f6f03`) · 첨부 결정론 prefetch(07 `dda4050`) |
| **도구 실행·파싱** (`tools/`, `tool_extraction.py`) | HybridToolExecutor(04 `dd4c9ae`) · Phase 5 파일·Bash 위임 + 서버 본체 삭제(04 `7c86938`) · LSP 도구 1-based(04) · 도구별 타임아웃(05) · MultiEdit·diff(05) · **Qwen 파서 다단계 회복**(05 `8dae70f`~) · ScratchRead/Grep·AskUser·TransformFile(05~06) · CodeRAG 3종 비활성(05 `805a3ab`) |
| **WebSocket 브리지·프로토콜·세션** (`ws/`, `shared/protocol.py`) | 프로토콜 15종·SyncAsyncBridge·SessionPool(04 `dbfee0a`) · fire-and-forget·동시 실행 가드(04) → 원자적 `try_reserve`(07) · 멀티 클라 100명(05 `e9a595d`) · `phase_enter/exit`·heartbeat(05 `6f3a620`) · 메시지 10여 종 추가(SESSION_RESET·APPROVAL_*·CLARIFICATION_*·…) · `send_nowait`(06 `74014ae`) · 디버그 로그 jsonl(05) |
| **VSCode 확장 — 도구 실행기** | Glob/Grep JS 구현·shell-detector·dangerous-commands(04) · Windows EPERM·CRLF·트레일링 공백(05~06) · 5MB 스트리밍 범위 읽기(06) · revert/unrevert 버퍼 동기화(07) · Glob walk 예산·`_withTimeout`·WSL 실검증(07) |
| **VSCode 확장 — UI·채팅·설정** | webview 분리·Progress 8종·앱 스위처·설정 패널(04 `b5b9761`) · 첨부 3종(04) → 활성 파일 자동 첨부 폐지(07) · 자동 재연결·ChatController·에디터 패널(04) · 발견사항·새 대화·복사(04~05) · Approval/Clarification Card·인라인 diff·approval_resolved(05~07) · 스트리밍 UX(06 `a4c975c`) |
| **LLM 프로바이더·설정** | provider_config 3단계 폴백(04) → 서버 `.env` 단일 출처(05 `5aa1c92`) · Constrained Decoding → strategy 분기(05) · temperature 5그룹 + MiniMax 밴드(05·07) · 스트리밍(06 `febae80`) · URL 정규화·vLLM 라이브 모델(06) · GLM/MiniMax reasoning 병합(07) · 배포 모델 변천 Gemma 4 31B → Qwen3.6-27B → GLM-5.2 → MiniMax-M2.5 |
| **RAG** | 인덱스 atomic write·한글 조사 ID 매칭(05) · explain 자동 RAG 정합(05) · 장비 컨벤션 RAG 빌드안 폐기(05) · CodeRAG 비활성(05) |
| **빌드·배포·인프라** | start.sh/build_client.sh·Node 20·esbuild(04) · `.env.sample`·VSIX 버전 규율(05) · TTL cleanup 루프(05) · 클라 v1.0.0 → 1.0.18(07) |
| **테스트** | Phase 1 통신 시뮬레이션 29건(04 `72ba38b`) · heartbeat·병렬 디스패치·scratch store·per-tool schema·temperature(05) · URL 정규화·스트리밍 abort·AskUser·read policy·chunk transform·work ledger(06) · stage0/1a/1b·token_budget·decompose_complete 39·completion_orchestrator 57·attached_context 14(07) — tests/ 30여 파일 |

#### 4.4.3 ①② Streamlit 세대(dev_agent_v1 · dev_agent_deepAssist)

| 모듈 | 구현·개선된 feature (대표 커밋) |
|---|---|
| **에이전트 코어** (`deepassist_agent.py` + Mixin 4종) | DirectAgent 루프·3단계 도구 추출(`5390283`) → DeepAssistAgent·토큰 예산·결과 상한(`bd21972`) · Coordinator 4-Phase(`7ae90f0`) · 9종 의도 분류(`c5d3aaf`, `a5686fd`, `e733abb` → LLM 전용 `a36161e`) · Dynamic Coordinator(`fc9cfbd`) · Mixin 분리 + 멀티모델 라우팅·체크포인트·자기 테스트(`939f3ad`) → 체크포인트·3-Tier·Verification 폐기(`97629ba`, `6bab0fa`, `ea37e53`) · 멀티턴 하이브리드 히스토리(`d68ea92`) · Phase 결과 합성(`dc52b94`) |
| **도구 호출 파싱·실행** (`tool_extraction.py`, `tools/`) | JSON 3단계 파싱(`cdf6f5a`) · 재출력 요청·완화 파서(`26ac7a9`) · Qwen3-Coder XML 파서(`cfbbcbd`) · Bash 3계층 보안 → 폐기 · 검증 Phase 문법 검증 명령 자동 주입(`0884731`) · SearchKnowledge/SearchWeb/Wiki/LookupSymbol/FileOutline/CallGraph |
| **RAG** (`rag/`) | v1: `rag.py` 1,907줄 → 패키지 분리·10K 배치 빌드·병렬 로드(`e5803ce`) · deepAssist: Reranker·의도별 top_k·pinned·자동 선행 검색·CLI(`e733abb`, `947a8ac`, `ced875b`, `bd97881`) · **code_RAG 포팅**(`ba4ba3e`) · 요구사항 ID 매칭 강화(`95b35a7`) |
| **UI** (`core/`, `apps/`) | 멀티 앱 레지스트리 + 공유 UI(`645713e`) · 앱 자동 감지(`8e23649`) · 실시간 진행 UI 6종·Task 체크박스·Phase 계층(`7755e91`, `c8e821c`, `33f0af4`) · 워크스페이스 ZIP·미리보기(`bd21972`) · 스레드 안전(`66fa4b9`) |
| **LLM 백엔드** | v1: Proxy/Native/vLLM/OpenAIDirect 전략(`dd5fc40`, `c9ddce6`) · deepAssist: ChatOpenAI 직접 호출·프로바이더 레지스트리·Gemini 제거·실행 스크립트(`4fb8310`, `a1ec129`, `a786d3e`, `c04a684`) |
| **서버·설정·MCP** | IP별 워크스페이스 파일 서버(`server.py`)·`X-Real-Client-IP`(`7bb2037`) · `config.py` SSOT · Claude Code용 MCP 8도구 · `.env` 동기화 정책 |

## 5. 주요 설계 결정 목록

### 5.1 dev_agent — `docs/adr/` 0001~0012
| ADR | 결정 | 상태·근거 커밋 |
|---|---|---|
| 0001 | LiteLLM을 번역 계층으로 유지, 자체 게이트웨이 미도입 | 채택 (`9fefb85`, 외부화 `269e1e7`) |
| 0002 | 프록시 인증과 업스트림 인증을 헤더로 분리(BYOK), 사용자별 과금 | 08-02 기본 모드 (`347165d`, `357ea2d`, `d64805c`) |
| 0003 | 프로바이더 추상화를 capabilities 기반으로, Ollama 폐기 | 채택 (`1047003`, `c7bfc32`) |
| 0004 | 모델 네임스페이스를 LiteLLM `model_name` 하나로 | 채택, §4 철회 (`c7bfc32`, `63dda8b`) |
| 0005 | LLM 설정을 프로바이더 단위로 분리, Base URL은 서버 `.env` 고정 | 채택 (`db2690d`, `643abde`) |
| 0006 | 모델 선택지를 `.env` 선언으로, 설정 패널 드롭다운 복귀 | 채택 (`490b776`) |
| 0007 | 끊기면 턴을 재개하지 않고 즉시 중단 확정, tool_result 재전송은 완화 | 채택 (`d8d3ac0`) |
| 0008 | 확장 배포 채널을 DeepAssist 서버 자신으로, 설치 3경로 | 채택 (`4235307`, `1e48269`) |
| 0009 | 컨텍스트 창을 엔드포인트(vLLM max_model_len)에서 파생 | 제안 (`86784fc`) |
| 0010 | 위임 도구의 범위 인자 선언 | 제안 (`86784fc`) |
| 0011 | 웹 클라이언트 = 브라우저 UI + 로컬 데몬, VSIX와 core 한 벌 | 기안 + 구현 계획 (`7226af9`, `1fbf862`) |
| 0012 | 문서 RAG 자격증명은 게이트웨이 키 | 채택 (`8e3a8a2`) |

ADR 외 주요 결정: SDK core·중복 제어 금지(`b0c50a9`) · 서브에이전트 기본 ON 복귀 + 스폰·회수 한 세트 승인(`c9fa807`) · 세션별 cwd 폐기(`12eb898`) · `setting_sources=[]`(`4b02e21`) · 코드 RAG 폐기(`1a645a7`) · 토큰 스트리밍 기본 on(`1058a48`) · "회피·은폐 금지, 근본 원인 제거" 최우선 원칙(`a6ddd2e`).

### 5.2 dev_agent_client — 설계 결정(ADR 12~14 포함)
- 서버-클라이언트 분리 + **Filesystem-on-Client**, 경로는 불투명 라벨, 멀티 OS 불변식 7개 (`dbfee0a`, `7c86938`, `694073a`)
- HybridToolExecutor — 도구 분류 SSOT는 코드(`execute=None`이면 위임) (`dd4c9ae`, `461446b`)
- 단일 사용자 로컬 모델 확정 — JWT·원격 워크스페이스 폐기, 재앙 명령만 차단 (`897caba`)
- LLM·연결 설정은 서버 `.env` 단일 출처; 클라 계약 변경 시 version 상향 규율 (`5aa1c92`, `36a0ee7`)
- 시스템 프롬프트 고정 prefix/동적 분리(vLLM prefix cache) (`a2ec4da`); Architect/Editor 분리 폐기 → 단일 모델 + 결정론 verifier (`a73fb98`)
- 큰 도구 결과는 컨텍스트 밖(Scratch·FindingsStore·work_ledger) (`dc448e8`, `afcd048`, `cfd3711`)
- 장비 코딩 컨벤션은 RAG가 아니라 전문 결정론 주입 (`f5b38c0`)
- ADR 12 단일 유연 루프(분류기만 제거, 승인은 결정론 위험 게이트) · ADR 13 분해-완주(ADaPT, 실패가 분해 트리거) · ADR 14 완주 오케스트레이터(백로그 외부화·창 단위 드레인·크로스런 상한) (`fe49d3e`, `c47d988`, `e0f6f03`)
- 활성 파일 자동 첨부 폐지, 첨부는 서버가 결정론 prefetch (`dda4050`, `0569cdf`)

### 5.3 deepAssist — 3주 안에 뒤집힌 결정들(부채 제거)
프록시 제거·DirectAgent(`5390283`) → 규칙 기반 분류 도입(`a5686fd`) 후 LLM 전용으로 회귀(`a36161e`) · Bash 3-Tier 보안·체크포인트·Verification Phase 도입 후 전부 폐기(`6bab0fa`, `97629ba`, `ea37e53`) · LLM 호출 6종 최적화 전면 롤백 후 4종 재설계(`a58dda6`→`dd3724d`→`2b066e8`). 이 경험이 client 이후의 "확산 확인 필수·회귀 방어 규칙 보존" 규율로 이어졌다.

## 6. 통계

### 6.1 리포별
| 리포 | 기간(KST) | 커밋 | 추가 / 삭제 줄 | 성격 |
|---|---|---|---|---|
| dev_agent | 2026-07-21 ~ 09-17 | 231 | +82,475 / −15,850 | DeepAssist 서버 + VSCode 확장 (현행) |
| dev_agent_client | 2026-04-25 ~ 07-16 | 286 | +87,402 / −22,133 | G-TAS 서버 + 확장 (전신) |
| dev_agent_deepAssist | 2026-04-03 ~ 04-24 | 152 | +30,332 / −9,524 | DirectAgent Streamlit 플랫폼 |
| dev_agent_v1 | 2026-04-01 ~ 04-03 | 14 | +11,185 / −1,814 | SDK + 프록시 Streamlit 멀티앱 |
| **합계** | 2026-04-01 ~ 09-17 | **683** | **+211,394 / −49,321** | 활동일 88일 |

제외한 7개 리포(quant_research 3 · quant_trade 4 · code_RAG 1 · gen_comment 18 · dev_parser 3 · edu 1 · agent_dashboard 3 = 33 커밋)는 집계에 넣지 않았다.

### 6.2 월별(4개 리포 합산)
| 월 | 커밋 | 활동일 | 추가 / 삭제 줄 | 리포 |
|---|---|---|---|---|
| 2025-12 ~ 2026-03 | 0 | 0 | — | (GitHub 커밋 없음) |
| 2026-04 | 210 | 21 | +82,935 / −23,676 | deepAssist 152 · client 44 · v1 14 |
| 2026-05 | 95 | 13 | +22,671 / −4,437 | client 95 |
| 2026-06 | 43 | 9 | +8,541 / −986 | client 43 |
| 2026-07 | 186 | 19 | +44,907 / −10,349 | client 104 · dev_agent 82 |
| 2026-08 | 114 | 18 | +41,251 / −8,946 | dev_agent 114 |
| 2026-09 | 35 | 8 | +11,089 / −927 | dev_agent 35 (09-17 기준) |

### 6.3 커밋 성격(제목 접두 기준, 문서 커밋 제외)
| 리포 | 수정(FIX/fix) | 신규(FEAT/feat) | 리팩터·기타 | (제외한 문서 커밋) |
|---|---|---|---|---|
| dev_agent | 107 | 27 | 18 | 79 |
| dev_agent_client | 89 | 64 | 41 | 92 |
| dev_agent_deepAssist | 60 | 38 | 31 | 23 |

수정 커밋 비중이 높은 것은 이 저장소들의 커밋 규율(`증상/원인/수정/검증` 본문, 음성 대조) 때문이며, 대부분의 [FIX]가 실측 재현과 근본 원인 기술을 동반한다.

---

## 7. 부록 — 리포별 상세 (커밋 로그 전량 판독 요약)

부록은 각 리포의 커밋 로그를 전량 읽고 정리한 원문에서 문서 갱신 항목을 걷어낸 것이다. 본문 §3·§4.4는 여기서 추린 것이므로, 특정 항목의 맥락과 인접 커밋을 보려면 부록으로 내려온다. HTML판에서는 접혀 있다.

<!-- details:부록 A. ④ dev_agent (DeepAssist 서버 + VSCode 확장, 2026-07 ~ 09) -->
### dev_agent (서버 DeepAssist + VSCode 확장)

#### 1. 프로젝트 개요

DeepAssist는 VSCode UI 기반 AI 코딩 에이전트/오케스트레이터다. 자체 에이전트 루프를 만들지 않고 **Claude Agent SDK를 core agent로 감싸**, 서버(Ubuntu · Python 3.10+ · FastAPI/WebSocket)가 SDK `query()` 옵션을 조립하고 워크스페이스 도구(bash/read/write/edit/glob/grep + web_search/web_fetch)를 **WebSocket으로 VSCode 확장(TypeScript · Node 20)에 위임**해 사용자 PC(Windows/Linux)에서 native 실행한다. LLM 호출은 리포 밖 **LiteLLM 게이트웨이**(Anthropic 포맷 → vLLM/OpenAI 변환)로 나가며, 문서 RAG(`rag/`, FAISS+BM25+리랭커)는 서버에서 직접 실행된다. 핵심 결정은 "SDK 내장 도구를 끄고 같은 책임의 위임형 MCP 도구로 대체", "asyncio.Future 기반 위임 브리지", "서버 1대에 다중 사용자 동시 접속(이벤트 루프 비차단·연결 단위 상태)", "BYOK(사용자별 키) 인증 분리", "확장 자동 업데이트 채널을 서버 자신으로" 등 ADR 12건으로 기록돼 있다.

- 기간: 2026-07-21 (Initial commit) ~ 2026-09-17 · **231 커밋** · **+82,475 / −15,850 줄**
- 릴리스 태그: v0.2.0-beta.1(08-01) · beta.2(08-03) · beta.3(08-05) · v1.0.0(08-27) · v1.0.9(08-28); 클라 vsix는 0.1.1 → 1.0.27
- 작성자: howard0829 단독 (커밋 본문은 `증상/원인/수정/검증` 구조, 음성 대조(negative control) 관행)

#### 2. 월별 실적

##### 2026-07 (82 커밋, +30,135 / −5,977)

**서버 골격·위임 브리지·클라 확장을 세워 첫 동작을 만들고, 다중 클라이언트 불변식과 병렬 서브에이전트 회수 경로를 확립했다.**

- 신규 기능
  - [아키텍처 설계·서버 골격] 설계안(architecture.md/html) 작성 후 FastAPI `/ws` + async 위임 브리지 + orchestrator(`query()` 조립) + 위임형 SDK MCP 도구 6종 + knowledge RAG stub 구현 (`136c5b8`, `0bfc328`)
  - [클라 확장 동봉·vsix 빌드] 재사용 VSCode 확장(`deepassist-vscode/`)과 `build_client.sh` 도입, vLLM 모델 런타임 조회, LiteLLM/vLLM을 리포 밖 외부 실행으로 정리 (`1936cd4`, `269e1e7`)
  - [설정 패널 연결 테스트] 서버 `test_llm_connection`(vLLM/OpenAI) 구현, Ollama 프로바이더 제거 (`09a5c12`)
  - [SDK 실행 환경 정합] Claude Code CLI와 같은 env 주입(비필수 트래픽 차단·모델·토큰), 서버측 cwd 고정, UI 첨부 스니펫/경로 전달, `DEEPASSIST_LOG_LEVEL` (`480c188`, `abd2174`)
  - [클라 OS 자동 인식] 경로 형식으로 Windows/Linux 추론 후 OS별 지시문을 시스템 프롬프트에 주입, 위임 도구=사용자 PC 실행임을 프롬프트로 각인 (`9d9feff`, `1a4ed43`, `ce7efa9`)
  - [문서 RAG 연결·외부 MCP] `rag/` 패키지 이식, `mcp__knowledge__*` 4종 노출, `.env DEEPASSIST_MCP_SERVERS`를 SDK `mcp_servers`에 병합, RAG 결과 근거 채택 프롬프트 (`8205f71`, `56bac9c`)
  - [도구 레지스트리 SSOT] `tools/registry.py`에서 `DELEGATED_TOOLS`·`DISABLED_BUILTINS`·`CLIENT_TOOL_NAME`이 파생되도록 재구성, dead 설정(MAX_SESSIONS·AUTO_RAG) 폐기 (`9cb6f88`)
  - [승인 게이트·외부 MCP 사전승인] `can_use_tool` 콜백 + 브리지 승인 흐름 스캐폴딩(기본 비활성), 등록 MCP 서버 `mcp__<name>__*` glob 자동 허용 (`9cdad99`, `4c4d6e4`)
  - [LLM 프로바이더 기본값 .env SSOT] `DEEPASSIST_DEFAULT_PROVIDER`·`OPENAI_*`를 session_init으로 내려 설정 패널 프리필 (`7f2c4c3`)
  - [병렬 서브에이전트 흐름제어 + 라이브 패널] Agent/Task 사전승인, 터미널 후 drain, `agent_activity` 이벤트, 클라 '실행 중 에이전트' 패널 (`b0c50a9`)
  - [웹 검색 도구] `web_search`·`web_fetch`를 위임 도구로 추가(DuckDuckGo 스크레이핑·SSRF 방어·프록시), 사내 SSL 인터셉션용 OS CA 번들 병합 주입 (`5707da5`, `96b06ea`)
  - [코드 RAG 폐기] 마크다운 문서 RAG 전용으로 축소(약 3,360 LOC 삭제), knowledge 도구를 `rag_search` 하나로 (`1a645a7`)
  - [서브에이전트 산출물 서버 수확] 모델이 회수하지 않을 때 터미널 이후 ResultMessage를 서버가 수집하고 resume 기반 2차 query로 종합, ToolResult 본문·디스크 트랜스크립트 폴백까지 3중화 (`ed8d6cc`, `38652b4`, `dc4dc92`)
  - [재연결 상태머신 재작성] 타이머 누수·소켓 콜백 오귀속·동시 connect·pong 미확인·입력창 영구 잠금 5건 제거 (클라 0.1.9) (`56646e5`)
- 수정·개선(버그 픽스, 안정화)
  - [위임 브리지 루프/스레드 안전화] SDK가 다른 루프에서 handler를 부르는 경우 대비 `call_soon_threadsafe`·`threading.Lock` 적용, 관측 로그 보강 (`8631500`, `300184c`, `a0e17ca`)
  - [위임 인자 정합] `file_path` 키 통일, Windows 백슬래시→슬래시 3중 정규화, 폴더 리뷰 워크플로우, 도구별 status_update 중복 제거 (`ffa0ead`, `6ac2887`, `c32de22`)
  - [턴 미종료 freeze] 종료형 ResultMessage에서 능동 break+`aclose()`, heartbeat 절대 상한(`TOOL_MAX_TIMEOUT`) (`a10ba9a`)
  - [턴 종료 게이트 정비] 백그라운드 ack 오인 방지, in-flight 위임 왕복 정산(`wait_settled`), `tool_cancel` 프로토콜·클라 AbortController, 지각 결과 부수효과 흡수 (`4ab565f`)
  - [중지·재연결 안정화] 절단 예외 분류로 트레이스백 제거, `finish_turn()` 단일 창구로 `agent_complete` 1회 보장, 세션 리소스 회수·클라 `cancelAll()`, 유휴 중지 가짜 통지 제거 (`05f11ba`, `007c004`, `c9354cc`, `066b366`)
  - [다중 클라이언트 결함] RAG가 이벤트 루프를 2초 막던 것을 `to_thread`+`threading.Lock`으로 offload, 기동 정리 소유자 표식(pid), 세션별 cwd 폐기 + 트랜스크립트 회수 (`18e31d4`, `52a4705`, `12eb898`, `83b332b`)
  - [코드 리뷰 부작용] SDK 미설치 시 UI 잠김, glob 메타문자 삭제 번짐, 정리 예산 불균형; Glob/Grep 실제 중단(ABORTABLE), rag 락 범위 축소 (`c5ed55f`, `b555ca4`)
  - [서브에이전트 조기 종료 5회 재발 추적] quiet 판정에 스트림 활동 포함, Agent 기본 백그라운드 확인, **회수 도구(TaskOutput/TaskList) 미승인이 근본 원인**임을 확정하고 스폰+회수 한 세트 승인, TaskList 경로 신설 (`b980cba`, `862056f`, `c9fa807`, `b565e85`, `f03989a`)
  - [CLAUDE_CONFIG_DIR 주입 폐지] CLI 설정 파일 유실 원인 제거, import 시점 상속값 제거 (`cba178e`)
  - [관측 계측] 턴 요약 로그(위임도구·서브에이전트·수정파일·응답 길이), 턴 경계 위반 탐지, 종료 사유·서브세션 id 보강, 서브에이전트 허용 실효값 로그 (`9762ae3`, `d4a4ffd`, `2ed239a`, `d4279ac`, `2b4a600`)
  - [webview] "앱 정보 없음" 상시 노출 제거 (`b58459b`)
- 인프라·테스트
  - 브랜드 G-TAS→DeepAssist 통일, 아이콘·vsix명 교체 (`32d58b7`, `429422e`)

##### 2026-08 (114 커밋, +41,251 / −8,946)

**LLM 프로바이더 추상화·BYOK·프로바이더별 설정으로 다중 사용자 운용을 갖추고, 진행 표시 스트리밍 개편·테스트 기반 구축·확장 자동 업데이트를 거쳐 v1.0.0 정식 릴리스에 도달했다.**

- 신규 기능
  - [ADR 문서 체계] `docs/adr/` 신설(0001~0004), 루트 CLAUDE.md 슬림화 (`9fefb85`)
  - [LLM 프로바이더 추상화] `deepassist/llm/` 패키지(LLMProvider ABC·Capabilities·registry SSOT), 설정 패널을 capabilities 렌더링으로 전환, LiteLLM `/v1/models` 목록 일원화, Ollama 클라 잔재 폐기 — tests/ 최초 신설(37건) (`1047003`, `c7bfc32`)
  - [BYOK 인증 분리] `llm/env.py build_agent_env()` 순수 함수로 프록시 인증(x-litellm-api-key)과 업스트림 키(x-api-key) 분리, 오류 분류, 기본값 byok 전환 (`347165d`, `357ea2d`)
  - [API Key 키체인 이관] settings.json 평문 → VSCode SecretStorage + 메모리 캐시, 구 값 자동 이관 (`f910376`)
  - [프로바이더별 설정 저장소] `gtas.providerConfigs`·`deepassist.apiKeys`로 분리, Base URL은 서버 .env 고정, vLLM 엔드포인트 비노출 (ADR-0005) (`db2690d`, `643abde`)
  - [실효 설정 오버레이] settings.json 쓰기 실패 시에도 프로바이더 선택이 유실되지 않게 `EffectiveSettings` 도입 (`1ac221a`)
  - [모델 선택지 .env 선언] `OPENAI_MODELS`·`VLLM_MODELS` → 설정 패널 드롭다운 (ADR-0006) (`490b776`)
  - [GTAS_SERVER_URL 빌드 주입] 확장 소스 하드코딩 제거, `.env`→`build_client.sh`→esbuild define (`d549f9f`)
  - [환경 실측 주입] 클라가 python3/python/node 경로를 실측해 시스템 프롬프트에 주입, exit 1 정상 부산물 분류, 감지 spawn 비동기화 (`e0f9b78`, `32fc4b2`)
  - [텍스트 인코딩] 한국어 Windows CP949 셸 출력·레거시 파일 판별(`text-encoding.ts`), web_fetch charset(헤더→BOM→meta) 준수 (`4e2c4ad`, `ee2f27b`)
  - [서버 스풀 read 우회·Edit 공백 관용 폴백] CLI 도구 결과 스풀을 서버에서 직접 읽고(세션 소유 검증), Edit 실패 시 실측 diff 진단 (`31e4766`)
  - [없는 경로 안내·glob 스키마] 2회째 실패 경로에 `[서버 안내]`, glob/grep `path` 선택 인자, bash timeout SSOT 주입 (`19c6718`)
  - [Bash 실패 안내 주입] exit 127/타임아웃/128/시그널별 힌트, spawn EPERM 재시도, exit 1 실질 판정 (`e068b3e`)
  - [진행 표시·스트리밍 개편 Phase 0~4] `tool_call_start` 이벤트 + 모든 종료 경로 통지, 채팅 렌더 append 타임라인 전환, 토큰 델타 스트리밍(`AgentTextEmitter`)·`<think>` 채널 분리(`ThinkSplitter`), 스트리밍 기본 on (`bff233d`, `c0cae73`, `5666569`, `1058a48`)
  - [RAG 임베딩·리랭커 원격화] Ollama·CrossEncoder 폐기 → OpenAI 호환 엔드포인트, ContextVar로 호출 단위 자격증명 격리, `python -m rag build` (`3c83ed9`)
  - [제품 정체성 각인] `DEEPASSIST_IDENTITY` 프롬프트 append (`fc36ec1`)
  - [WS keepalive 3계층·끊김 대응] uvicorn PING 노브·이벤트 루프 lag 모니터·클라 half-open 감지 50초·미전송 tool_result 재전송·`markTurnInterrupted()` (ADR-0007) (`d8d3ac0`)
  - [확장 자동 업데이트 1~3단계] `client_dist.py`·`/api/client/*`·`session_init.client_update`, 확장이 직접 다운로드·sha256 검증·설치, `gtas.autoUpdate` 노브 + 접속 버전 관측 (ADR-0008) (`4235307`, `e16a7d5`, `df49cd4`)
  - [폐쇄망 설치 3경로] 내장 명령 → `code --install-extension` CLI → 수동; Windows `.cmd` 셸 spawn, `process.execPath` 기준 CLI 탐색 (`1e48269`, `3202197`, `68214d2`)
  - [build_client.sh 게시 기본 동작] `dist/client/{vsix,latest.json}` 자동 생성, `--no-publish`, 남의 디렉토리 가드 (`bf254ee`)
  - [파일 열기 컬럼 회피] `editor-target.ts`로 채팅 탭을 덮지 않는 에디터 그룹 선택 (`6d19476`, `6dbfc8c`)
- 수정·개선(버그 픽스, 안정화)
  - [skills 옵션 user settings 가로채기] `setting_sources=[]` 명시로 `~/.claude/settings.json` env 덮어쓰기 차단 (`4b02e21`)
  - [barren 경고 오탐/미탐] 모델 답변을 산출물로 계수, 실패 도구 제외, 인사 턴 attempted 게이트 (`a09b444`, `729bd66`, `d439411`)
  - [엔드포인트 일원화 시도와 revert] LiteLLM 단일 엔드포인트·생성 테스트·모델 소속 검증(`b2db1a8`, `f1d095d`, `6048a1e`) 후 401 회귀로 d549f9f 상태로 되돌림 (`fe26223`, `bb96484`); 진짜 원인은 리포 밖 LiteLLM `forward_llm_provider_auth_headers` 누락으로 확정 (`d64805c`)
  - [키 전달 경로 무음 실패 4곳] 저장 트리거·연결 테스트 저장·키체인 로그·readMap 실패 구분 (`e9b973f`)
  - [웹 검색 재시도·WebFetch 본문] 엔드포인트 2종 순회·3회 백오프, 실패 응답 본문 2KB 보고 (`729bd66`, `c3b7a20`)
  - [세션 스풀 디렉토리 회수] 트랜스크립트와 함께 `tool-results/` 등 회수, rmtree 안전장치 3겹 (`0b1b590`)
  - [`<think>` 오탐] 여는 태그를 블록 맨 앞에서만 인정; 추론 세그먼트 흐르는 동안 펼침·도구 이중 표시 해소 (`3f7bd01`, `1aaa968`)
  - [취소 통지 send_soon] CancelledError 처리 중 `await send()`가 되튕기는 결함 (`6526419`)
  - [자체 점검 회귀 3건] finish_turn 마감 루프 예외 보호, 델타 병합 창의 순서 역전 방지 flush (`e8ddbab`)
  - [불렛 마커 말풍선 밖 렌더] `md-body` 클래스로 타이포그래피 이관, 표 가로 스크롤, 체크박스 sanitizer (`d454c33`)
  - [.env 목록 값 따옴표] `OPENAI_MODELS` 셸 source 시 잘리는 문제 (`d503283`)
  - [외부 RAG DB 미검색] `term_index.pkl`을 선택 파일로, FAISS 후보 수 미반영·`set_k` 속성 대입 회피, top_k 6→12→8 (`1f3890e`, `8747db7`, `7d04a5e`, `70df7c0`)
  - [자동 업데이트 검증 회차] `--notes` 무출력 종료, 매니페스트 읽기 비동기·시간 상한, min_version 모순, payload 가드 (`098d982`); CLI 상대 경로 오발사·복사 버튼 (`a382581`)
  - [CLIENT_DIST_DIR 빈 값 폴백 누락] `.env`가 빈 값으로 내보내는 키 전부에 일반 가드 (`3a65263`)
  - [`npm test` 0건 실행] Node 21+ glob 의미 변화로 테스트가 통째로 안 돌던 것 복원 (`338a314`)
  - [끊긴 카드 카운트다운 되돌림·리로드 재질의 미발동] tick 종료 조건 순서, `setConnected(false)`가 running 해제 (`ab6bf61`, `ebd601a`)
  - [로그 기본 레벨 WARNING] 다중 사용자 로그 교차 대비, .env.sample 배포 값 정렬 (`5407b77`, `c0ccbd2`)
- 인프라·테스트
  - **테스트 기반 구축**: AsyncBridge 계약 테스트 17건(별도 스레드 두 번째 루프), jsdom 채팅 렌더 테스트(node --test), 설정 패널·업데이트·상태바 테스트, 문서 앵커 테스트, 서버 스위트 37→394건 (`76df907`, `e34e9d6`, `05f61cf`)
  - **orchestrator 분할** 1665→974줄: `env_notes.py`·`turn_summary.py`·`subagent.py`·`transcript.py` 분리 (`005d266`, `44c1d27`, `5d031eb`)
  - 릴리스 표기: beta.1~beta.5, v1.0.0, v1.0.9 + 서버 `__version__` 정렬 (`612b857`, `fc80f4c`, `67ce5bc`, `9d2223c`, `fa0d1a3`, `dacc1aa`)

##### 2026-09 (35 커밋, +11,089 / −927)

**턴이 조용히 죽는 경로(컨텍스트 초과·SDK 스트림 파손)를 사용자에게 보이게 만들고, 접속 로그 신원(사번·이름·부서·IP) 계측과 사내망 프록시/CA 문제를 닫았으며, 백그라운드 서브에이전트 완료 알림 대기를 바로잡았다.**

- 신규 기능
  - [접속 로그 신원] 클라가 사번(os.userInfo)→사내 디렉토리 조회→업그레이드 헤더 6개로 보고, 서버는 로그만 남김; 실패 사유 detail·내부 IP(UDP 라우팅 조회) 포함 (클라 v1.0.15~17) (`d46f013`, `499d7c4`, `6f5530f`)
  - [신원 조회 폴백] 정상 경로 전송 실패 시 OS curl로 한 번 더, `via-curl` 표식을 서버 로그까지 (v1.0.27) (`6ac0748`)
  - [서버 부하 관측] `ServerLoad`가 동시 접속·동시 턴 현재/최고/누계를 `/api/health.load`로 노출 (`ad9e47a`)
  - [컨텍스트 초과 계측·분류] 턴 요약에 토큰 in/out/캐시/입력합, `llm_context_length_exceeded` 분류, 오류 터미널 결과에 `error` 프레임 (`4f1de46`)
  - [SDK 스트림 파손 표면화] `sdk_stream_broken` 분류, webview 오류 카드, 도구 결과 크기·CLI stderr 계측, `DEEPASSIST_SDK_MAX_BUFFER_BYTES` (v1.0.14) (`81c7793`)
  - [백그라운드 서브에이전트 완료 알림 대기] `task_notification` 기반 라이프사이클(`note_task_*`·`reconcile_missing_agents`), `_end_gate`가 agents/followup을 대기, 후속 ResultMessage로 최종 답변 갱신 (`65929d2`)
  - [RAG 자격증명을 게이트웨이 키로] vLLM 선택 시 문서 검색 불가 해소 — `_rag_api_key()`=`DEEPASSIST_LITELLM_KEY` (ADR-0012) (`8e3a8a2`)
- 수정·개선(버그 픽스, 안정화)
  - [도구 카드 "실행 중" 갇힘] call_id에 연결 uuid 접두, 진행 패널 증분 렌더, reduced-motion 스피너 정리 (v1.0.12~13) (`e062012`, `c9ac828`)
  - [모델명 하드코딩 폴백 제거] `DEEPASSIST_MODEL` 빈 값은 빈 값으로 + WARNING, 문서 자리표시자화 (`c1740af`)
  - [agent_complete usage 통째 전송] 와이어 metrics 화이트리스트 + 직렬화 실패 안전망 (`44ec0dd`)
  - [서버 `__version__` 드리프트] 클라 vsix version과 일치를 테스트로 고정 (`87df718`)
  - [신원 캐시] 실패 10분/성공 12시간 TTL·URL 포함, 구버전 캐시 모양 검증, detail 상한 120자·말줄임 표시, IP 상한 64 (`2825bc1`, `b5c36f6`, `f397ffa`, `e46c38d`)
  - [자동 업데이트 "크기 불일치"] 내려받기 직전 매니페스트 재확인, 게시 원자성(.part→mv·순서 뒤집기), 다운그레이드 거부·진행 표시 (v1.0.18·21) (`464cefd`, `e46c38d`)
  - [신원 조회 timeout 4연타] CA 조립을 요청 예산 밖으로 → NO_PROXY 판정(`bypassesProxy`)·FQDN 끝 점·문자열 설정 → 스킴별 프록시 선택(`resolveProxy`) → 사내 조회는 프록시 미경유 `getDirectDispatcher` (v1.0.22~26) (`18c3852`, `86ba2d0`, `6b94b6c`, `c87c7f7`, `20e9a9c`)
  - [주소 없는 vsix 게시 거부] `GTAS_SERVER_URL` 비면 exit 1, `--allow-no-url` 강행 (`78c96b0`)
- 인프라·테스트
  - 폴백 신원 헤더 적용 테스트, `.claude/settings.json worktree.bgIsolation: "none"`으로 Git 정책과 하네스 일치 (`c810a45`, `58d86d2`)
  - 설정 패널 모델 선택지에 GLM-5.3-Flash 추가 (`67f4e21`)

#### 3. 모듈별 정리

##### 3.1 서버 orchestrator (query 옵션 조립 · `_translate` · 턴 종료 게이트 · 프롬프트)
- [골격] `query()` 옵션 조립·SDK 메시지→UI 프로토콜 번역 (07, `0bfc328`)
- [SDK env 정합·cwd 고정·첨부 전달] (07, `480c188`, `abd2174`)
- [OS별 지시문·위임 프롬프트 강화] (07, `9d9feff`, `1a4ed43`)
- [종료형 ResultMessage 능동 break + aclose] 턴 미종료 freeze 해소 (07, `a10ba9a`)
- [승인 게이트 스캐폴딩·외부 MCP 사전승인·subtype 감시] (07, `9cdad99`, `4c4d6e4`, `1f40941`)
- [병렬 서브에이전트 흐름제어] drain·agent_activity·`_end_gate`(pending_ids·wait_settled) (07, `b0c50a9`, `4ab565f`)
- [finish_turn 단일 창구] 모든 종료 경로에서 agent_complete 1회 (07, `007c004`, `c5ed55f`)
- [서브에이전트 회수 근본 원인] 회수 도구 한 세트 승인·TaskList 경로·서버 수확·resume 종합·3중 안전망 (07, `c9fa807`, `b565e85`, `ed8d6cc`, `38652b4`, `dc4dc92`)
- [quiet 판정·터미널 이후 대기 제거·최종 답변 덮어쓰기 방지] (07, `b980cba`, `f03989a`)
- [턴 요약 관측] 위임도구/서브에이전트/응답 계수, barren 판정식 보정 3회 (07~08, `9762ae3`, `2ed239a`, `a09b444`, `729bd66`, `d439411`)
- [setting_sources=[]] skills 옵션이 user settings를 켜던 문제 (08, `4b02e21`)
- [BYOK 배선·MissingCredential 사전 거부·오류 분류] (08, `347165d`)
- [토큰 스트리밍] StreamEvent 분기, `textstream.AgentTextEmitter`, `reasoning.ThinkSplitter`, 미분류 타입 턴당 1회 관측 (08, `5666569`, `3f7bd01`, `e8ddbab`)
- [모듈 분할] env_notes·turn_summary·subagent·transcript로 1665→974줄 (08, `005d266`, `44c1d27`, `5d031eb`)
- [프롬프트 튜닝] RAG 근거 채택·폴더 리뷰·웹 도구 우선순위·JSON 완결성·정체성 각인·개발자 연락처 (07~08, `56bac9c`, `6ac2887`, `c3b7a20`, `fc36ec1`, `3d7265c`)
- [컨텍스트 초과 분류·usage 계측·오류 error 프레임] (09, `4f1de46`)
- [sdk_stream_broken 분류·CLI stderr 링버퍼·busy 문구] (09, `81c7793`)
- [와이어 metrics 화이트리스트] (09, `44ec0dd`)
- [모델명 하드코딩 폴백 제거] (09, `c1740af`)
- [백그라운드 완료 알림 대기] `_end_gate` agents/followup, resume 프리앰블 무시 (09, `65929d2`)

##### 3.2 ws (bridge · session · handler)
- [async 위임 브리지 골격 → 루프/스레드 안전화] (07, `0bfc328`, `8631500`)
- [관측 로그·`BRIDGE_DIAG` 게이팅·락 병합] (07, `300184c`, `a0e17ca`)
- [hard_deadline·heartbeat 클램프] (07, `a10ba9a`)
- [`tool_cancel`·`send_soon`·지각 결과 흡수·`wait_settled`] (07, `4ab565f`)
- [절단 예외 분류 `is_disconnect`·Future 미회수 예외 제거·retired 태스크 회수] (07, `05f11ba`, `007c004`)
- [세션 리소스 회수] agent_cwd→트랜스크립트→스풀 디렉토리, 소유자 표식, 기동 정리 (07~08, `c9354cc`, `12eb898`, `52a4705`, `0b1b590`)
- [resume 대상 잠금·sid 분리·turn 계수기] (07, `38652b4`, `dc4dc92`)
- [session_init에 providers/capabilities/models/client_update 가산] (07~08, `7f2c4c3`, `1047003`, `490b776`, `4235307`)
- [`_read_manifest_safely` 비동기·시간 상한, 접속 버전 로그] (08, `098d982`, `df49cd4`)
- [uvicorn PING 노브·루프 lag 모니터] (08, `d8d3ac0`)
- [open_tool_call/close_tool_call·block_id·`send_soon` 공개] (08, `bff233d`, `6526419`)
- [call_id에 연결 uuid 접두] (09, `e062012`)
- [신원 헤더 6개 파싱·정리·상한·로그 문구] (09, `d46f013`, `499d7c4`, `6f5530f`, `b5c36f6`, `f397ffa`, `6ac0748`)
- [ServerLoad 게이지 배선] (09, `ad9e47a`)
- [bridge 계약 테스트 17건] (08, `76df907`)

##### 3.3 tools (위임 도구 · registry · web · knowledge)
- [위임형 MCP 도구 6종] (07, `0bfc328`)
- [file_path 정합·경로 슬래시 정규화·status_update 제거] (07, `ffa0ead`, `6ac2887`, `c32de22`)
- [registry.py SSOT] (07, `9cb6f88`)
- [knowledge RAG 연결 → 코드 RAG 폐기 → rag_search 단일] (07, `8205f71`, `1a645a7`)
- [web_search·web_fetch 위임 도구 등록] (07, `5707da5`)
- [RAG 이벤트 루프 offload + `_rag_lock`, 락 범위 축소] (07, `18e31d4`, `b555ca4`)
- [turn 종료 후 위임 차단·실패 본문 WARNING] (07, `a10ba9a`, `b980cba`)
- [서버 스풀 read 우회] (08, `31e4766`)
- [없는 경로 2회째 안내·glob/grep 선택 path 스키마·bash timeout 주입] (08, `19c6718`)
- [Bash 실패 유형별 힌트 `_maybe_bash_hint`] (08, `e068b3e`)
- [`_emit_tool_start/_end` 모든 종료 경로 통지·취소 send_soon] (08, `bff233d`, `6526419`)
- [knowledge 세션 키 호출 시점 조회 → 게이트웨이 키] (08~09, `3c83ed9`, `8e3a8a2`)
- [도구 결과 크기 계측 `note_tool_output_size`] (09, `81c7793`)

##### 3.4 subagent (스폰 관측 · 회수 라이프사이클)
- [Agent/Task 사전승인·drain] (07, `b0c50a9`)
- [백그라운드 ack 판정: 요청 인자 → 관측 소요시간] (07, `4ab565f`, `862056f`)
- [기본 OFF 회피 → 철회, 회수 도구 한 세트 승인] (07, `862056f`, `c9fa807`)
- [TaskList 열거 경로·Task* 6종+SendMessage 승인] (07, `b565e85`)
- [서버 수확·resume 종합·트랜스크립트 폴백·수집 예산 무활동 창 1800s] (07, `ed8d6cc`, `38652b4`, `dc4dc92`)
- [subagent.py 분리 + 라이프사이클 테스트 9건] (08, `44c1d27`, `5d031eb`)
- [task_notification 기반 라이프사이클·`reconcile_missing_agents`·프롬프트에서 TaskList/TaskOutput 조회 금지] (09, `65929d2`)

##### 3.5 llm (providers · env · registry · litellm_gateway)
- [연결 테스트 서버 구현·Ollama 제거] (07, `09a5c12`)
- [.env 기본값 SSOT (OpenAI 모델·키·기본 provider)] (07, `7f2c4c3`)
- [`deepassist/llm/` 패키지: ABC·Capabilities·registry·`resolve()` 단일화] (08, `1047003`)
- [`build_agent_env()` legacy/byok, 키 누출 방지(vLLM에 키 미주입), redact_env 로그] (08, `347165d`)
- [LiteLLM `/v1/models` 조회·접두사 그룹핑] (08, `c7bfc32`)
- [byok 기본값·오타 시 byok 폴백] (08, `357ea2d`)
- [엔드포인트 일원화·`build_gateway_headers`·모델 소속 검증·1토큰 생성 테스트 → revert] (08, `b2db1a8`, `f1d095d`, `6048a1e`, `fe26223`)
- [`resolve()`가 클라 URL 무시·`exposes_endpoint`·`needs_api_key`만 유지] (08, `db2690d`, `643abde`)
- [`api_key_source` 진단·MissingCredential 양쪽 표기] (08, `e9b973f`)
- [`env_models()`·`env_model()`=목록 첫 항목·`ui_meta.models`] (08, `490b776`)
- [`default_model` 빈 문자열 허용] (09, `c1740af`)

##### 3.6 rag
- [dev_agent_client에서 이식(자기완결)] (07, `8205f71`)
- [코드 RAG 폐기 · 마크다운 전용 · `_is_code_db` 가드] (07, `1a645a7`)
- [외부 RAG DB 지원: term_index/doc_meta 선택 파일] (08, `1f3890e`)
- [임베딩·리랭커 OpenAI 호환 원격화·ContextVar Config·`_RuntimeEmbeddings`·리랭커 응답 파서] (08, `3c83ed9`)
- [`BaseRAG.set_k()` FAISS 후보 수 반영·죽은 .env 노브 7개 제거·top_k 12→8] (08, `8747db7`, `7d04a5e`, `70df7c0`)
- [`problem()` 문구를 호출자별 키 출처로] (09, `8e3a8a2`)

##### 3.7 config · infra (start.sh · .env · client_dist · 배포)
- [포트 고정·start.sh·.env.sample] (07, `0bfc328`)
- [LiteLLM/vLLM 외부화] (07, `1936cd4`, `269e1e7`)
- [dead 설정 폐기·`TOOL_MAX_TIMEOUT`·`DELEGATED_PREFIX`] (07~08, `9cb6f88`, `a10ba9a`, `44c1d27`)
- [`_pin_claude_config_dir()` — CLAUDE_CONFIG_DIR 상속 제거] (07, `cba178e`)
- [`GTAS_SERVER_URL` 빌드 주입 → 게시 가드] (08~09, `d549f9f`, `78c96b0`)
- [`_model_list()`·`OPENAI_MODELS` 홑따옴표 규칙·`test_env_sample`] (08, `490b776`, `d503283`)
- [LOG_LEVEL 기본 WARNING·`deepassist.ws.access` INFO 고정] (08~09, `5407b77`, `d46f013`)
- [`client_dist.py` 매니페스트 검증 SSOT·`/api/client/*`·`build_client.sh --publish`→기본 게시·원자적 교체] (08~09, `4235307`, `bf254ee`, `464cefd`)
- [`CLIENT_DIST_DIR` 빈 값 가드·`test_config_blank_env`] (08, `3a65263`)
- [`WS_PING_INTERVAL/TIMEOUT`·`LOOP_LAG_*`] (08, `d8d3ac0`)
- [`STREAM_PARTIAL` 기본 on·`STREAM_COALESCE_SEC`] (08, `5666569`, `1058a48`)
- [`SDK_MAX_BUFFER_BYTES`] (09, `81c7793`)
- [`serverload.py`·`__version__` 정렬 테스트] (09, `ad9e47a`, `87df718`)
- [`.claude/settings.json bgIsolation none`] (09, `58d86d2`)

##### 3.8 deepassist-vscode 확장 (webview · ws-client · tool-executor · settings · update)
- [확장 동봉·vsix 빌드·브랜드/아이콘 교체] (07, `1936cd4`, `429422e`)
- [실행 중 에이전트 패널·`tool_cancel`·ABORTABLE·`cancelAll()`] (07, `b0c50a9`, `4ab565f`, `b555ca4`, `c9354cc`)
- [web_search/web_fetch 구현·OS CA 번들·프록시] (07, `5707da5`, `96b06ea`)
- [재연결 상태머신 R1~R5·`restoreIdleState()`] (07, `56646e5`)
- [설정 패널 capabilities 렌더링·모델 드롭다운·Ollama 폐기·SecretStorage 키체인·프로바이더별 저장소·EffectiveSettings] (08, `c7bfc32`, `f910376`, `db2690d`, `1ac221a`, `490b776`)
- [키 전달 무음 실패 4곳(디바운스 저장·persist_result)] (08, `e9b973f`)
- [텍스트 인코딩(CP949·청크 경계)·web_fetch charset·WebFetch 본문 보고] (08, `4e2c4ad`, `ee2f27b`, `c3b7a20`)
- [인터프리터 실측·`spawnCapture` 비동기·exit 1 분류·EPERM 재시도·Edit 공백 관용 폴백] (08, `e0f9b78`, `32fc4b2`, `729bd66`, `e068b3e`, `31e4766`)
- [append 타임라인·도구 카드 pending/완료·추론 `<details>`·reasoning 펼침 정책] (08, `c0cae73`, `5666569`, `1aaa968`)
- [`md-body` 스타일·표 스크롤·체크박스] (08, `d454c33`)
- [keepalive: ping 15s/생존 5s tick·handshakeTimeout·미전송 tool_result 재전송·`markTurnInterrupted`·serverUrl 왕복 제거] (08, `d8d3ac0`)
- [자동 업데이트: `update/version.ts`·`update-notice.ts`·`installer.ts`(sha256·같은 호스트 리다이렉트만)·`gtas.autoUpdate`·CLI 폴백·`.cmd` 셸·execPath 탐색·재확인·다운그레이드 거부] (08~09, `4235307`, `e16a7d5`, `df49cd4`, `1e48269`, `3202197`, `68214d2`, `a382581`, `464cefd`, `e46c38d`)
- [카운트다운 tick 순서·상태바 `setConnected(false)` running 해제] (08, `ab6bf61`, `ebd601a`)
- [`editor-target.ts` 파일 열기 컬럼 회피] (08, `6d19476`, `6dbfc8c`)
- [call_id 고유·진행 패널 증분 렌더·reduced-motion] (09, `e062012`, `c9ac828`)
- [오류 카드 `appendErrorCard`·busy 토스트 제외] (09, `81c7793`)
- [`util/identity.ts`·`util/http-dispatcher.ts`(CA·프록시 SSOT)·`x-gtas-*` 헤더·내부 IP·캐시 TTL/모양 검증·detail] (09, `d46f013`, `2825bc1`, `499d7c4`, `6f5530f`, `b5c36f6`, `f397ffa`)
- [프록시/CA: 타이머를 dispatcher 뒤로·`bypassesProxy`·`resolveProxy` 스킴별·`getDirectDispatcher`·`fetchViaCurl` 폴백] (09, `18c3852`, `86ba2d0`, `6b94b6c`, `c87c7f7`, `20e9a9c`, `6ac0748`)
- [jsdom 렌더 테스트·업데이트/설치 테스트(실제 로컬 HTTP)·`npm test` glob 복원] (08, `e34e9d6`, `e16a7d5`, `338a314`)
- 클라 version: 0.1.1(07-26) → 0.1.40(08-21) → 1.0.0(08-27) → 1.0.27(09-04)

##### 3.9 테스트
- [테스트] 서버 pytest 0 → 37(08-02) → 216(08-13) → 394(08-30) → 524건(09-17); 클라 node --test 0 → 10(08-16) → 168건(09-04); 계약 고정 테스트(버전 정렬·.env 인용·URL 가드·클라/서버 상한 쌍·문서 앵커)
- [클라 테스트 인프라] jsdom 렌더 테스트·업데이트/설치 테스트(실제 로컬 HTTP)·`npm test` glob 복원 (08, `e34e9d6`, `e16a7d5`, `338a314`)

#### 4. 주요 ADR·설계 결정 목록

- ADR-0001 LiteLLM을 번역 계층으로 유지한다 — 자체 Anthropic↔OpenAI 게이트웨이를 만들지 않음 (`9fefb85`, 외부화 `269e1e7`)
- ADR-0002 프록시 인증과 업스트림 인증을 헤더로 분리해 사용자별 과금(BYOK) — `x-litellm-api-key` + `x-api-key`, LiteLLM `forward_llm_provider_auth_headers` 전제 (`347165d`, `357ea2d`, `d64805c`)
- ADR-0003 LLM 프로바이더 추상화를 capabilities 기반으로, UI는 capabilities로 렌더링, Ollama 폐기 (`1047003`, `c7bfc32`)
- ADR-0004 모델 네임스페이스를 LiteLLM `model_name` 하나로 일원화; §4 "연결 테스트 범위 확대"는 철회 (`c7bfc32`, `63dda8b`)
- ADR-0005 LLM 설정을 프로바이더 단위로 분리하고 Base URL은 서버 .env 고정 (`db2690d`, `643abde`)
- ADR-0006 모델 선택지를 서버 .env 선언으로 두고 설정 패널을 드롭다운으로 되돌림 (`490b776`)
- ADR-0007 연결이 끊기면 턴을 재개하지 않고 즉시 중단으로 확정 — tool_result 재전송은 완화일 뿐 (`d8d3ac0`)
- ADR-0008 확장 배포 채널을 DeepAssist 서버 자신으로(사설 갤러리 기각), 설치는 내장→CLI→수동 3경로 (`4235307`, `e16a7d5`, `df49cd4`, `1e48269`)
- ADR-0009 컨텍스트 창을 엔드포인트(vLLM max_model_len)에서 파생하고 .env가 이긴다 — 제안됨, 구현 전 (`86784fc`)
- ADR-0010 위임 도구의 범위 인자(start_line 등)를 선언하되 기본값은 그대로 — 제안됨, 구현 전 (`86784fc`)
- ADR-0011 웹 클라이언트는 브라우저 UI + 로컬 데몬으로 만들고 VSIX와 한 몸(core 한 벌) — 기안 + 구현 계획 P0~P5 (`7226af9`, `1fbf862`)
- ADR-0012 문서 RAG의 자격증명은 사용자 프로바이더 키가 아니라 게이트웨이 키 (`8e3a8a2`)
- (ADR 외 주요 결정) SDK core·중복 제어 금지 원칙(`b0c50a9`); 서브에이전트 기본 ON 복귀 + 스폰·회수 한 세트 승인(`c9fa807`); 세션별 cwd 폐기(`12eb898`); `setting_sources=[]` 고정(`4b02e21`); 코드 RAG 폐기(`1a645a7`); 토큰 스트리밍 기본 on(`1058a48`); 클라 테스트 인프라 F1 착수 취소 후 08-16 jsdom으로 재도입(`bcab522`, `e34e9d6`)

#### 5. 통계 (문서 커밋 포함 원 집계)

| 월 | 커밋 | +/− 줄 | 주요 태그 분포 |
|---|---|---|---|
| 2026-07 | 82 | +30,135 / −5,977 | [FIX] 32 · docs 26 · feat/fix 13 · [DIAG] 4 · refactor 4 · chore/rebrand 2 · 기타 1 |
| 2026-08 | 114 | +41,251 / −8,946 | [FIX] 51 · docs 45 · feat 13 · refactor 3 · revert 2 |
| 2026-09 | 35 | +11,089 / −927 | [FIX] 21 · docs 8 · [FEAT] 4 · test 1 · chore 1 |
| **합계** | **231** | **+82,475 / −15,850** | [FIX] 104 · docs 79 · feat/[FEAT]/fix 30 · refactor 7 · [DIAG] 4 · 기타 7 |

- 집계 근거: 로그 shortstat 합산(파일 삭제·이식 포함 — 07 `8205f71` rag 이식 +6,134, `1936cd4` 확장 동봉 +10,496, `1a645a7` 코드 RAG 삭제 −3,965 등 대형 커밋 포함).
- 릴리스: v0.2.0-beta.1(08-01) · beta.2(08-03) · beta.3(08-05) · beta.4(08-11, 태그 없음) · beta.5(08-21, 태그 없음) · v1.0.0(08-27) · v1.0.9(08-28).
<!-- /details -->

<!-- details:부록 B. ③ dev_agent_client (G-TAS 서버 + 확장, 2026-04 ~ 07) -->
### dev_agent_client (G-TAS VSCode 확장 + 서버, dev_agent의 전신)

#### 1. 프로젝트 개요

**G-TAS**는 서버-클라이언트 분리 아키텍처의 자율 코딩 에이전트 플랫폼이다. 리포에는 세 패키지가 함께 들어 있다 — `g_tas_server/`(FastAPI + WebSocket, 자체 구현 에이전트 엔진 `DeepAssistAgent` + 파이프라인 + 도구 레지스트리 + RAG + MCP), `g-tas-vscode/`(TypeScript VSCode 확장: 채팅/설정 webview, WS 클라이언트, 파일·셸·LSP 도구를 클라 OS에서 native 실행하는 tool-executor), `shared/`(WS 프로토콜·모델·앱 메타). 서버는 사용자 워크스페이스를 직접 만지지 않고 `tool_request`로 클라이언트에 위임하며, LLM은 서버가 Ollama/vLLM/OpenAI 호환 API로 직접 호출한다(단일 로컬 모델 전제: Gemma 4 31B → Qwen3.6-27B → GLM-5.2 → MiniMax-M2.5로 변천).

개발 기간은 **2026-04-25 ~ 2026-07-16(약 12주), 286 커밋, +87,402 / −22,133 줄**(단독 작성자 howard0829/root). 4월에 Streamlit 단일 앱(`dev_agent_deepAssist`)을 서버-클라이언트로 쪼개고 VSCode 확장을 만들었고, 5월에 위임 도구·리뷰·승인 게이트·서브에이전트·약모델(Qwen) 도구 호출 견고화, 6월에 스트리밍·거대 파일·근거 검증·작업 원장, 7월에 intent 분류기를 버린 **단일 유연 루프** 전환과 대규모 멀티아이템 구현을 완주시키는 **분해-완주 / 완주 오케스트레이터**를 구현했다.

마지막 커밋(2026-07-16) 닷새 뒤인 2026-07-21 후속 리포 `dev_agent`가 시작됐다. `dev_agent`는 자체 에이전트 루프를 버리고 Claude Agent SDK를 core agent로 감싸는 방향으로 재출발했지만, **VSCode 확장(`deepassist-vscode/`)은 이 리포의 `g-tas-vscode` 코드를 재사용**하고, 위임 도구 아키텍처(내장 도구를 끄고 클라 위임 MCP 도구로 대체)·async 브리지·heartbeat·프로토콜 필드명·멀티 OS 불변식 등 설계 자산이 그대로 이어졌다.

#### 2. 월별 실적

##### 2026-04 (44 커밋, +41,418 / −12,338)
**Streamlit 단일 앱을 서버-클라이언트로 분리하고 VSCode 확장 클라이언트를 처음 만들어, 파일/셸/LSP 도구를 클라이언트에 위임하는 "Filesystem-on-Client" 아키텍처(Phase 5)까지 도달**

- 신규 기능
  - [v2.0 리팩토링] 1,414줄 `phase_pipelines.py`를 `agent/pipelines/`(base/intent/debug/coordinator/dynamic) 패키지로 분리, 하위호환 shim 유지 (`1549add`, tag v2.0-refactor)
  - [Phase 1 서버-클라 분리] `shared/`(프로토콜 15종) · `g_tas_server/`(FastAPI+WS, `SyncAsyncBridge`, 에이전트 9,300줄 이식) · `g-tas-vscode/`(WS 클라·도구 실행기 6종·채팅 webview) 3-패키지 구조. Streamlit UI 전량 삭제 (`dbfee0a`, `72ba38b`)
  - [빌드·운영 스크립트] `start.sh`(.env·pip·Reranker·포트 정리) + `build_client.sh`(Node 20 체크 → vsce) (`8603f32`, `7e3e5e9`); esbuild 단일 파일 번들 도입으로 `.vsix`에 `ws` 등 의존성 누락 문제 해결 (`0bf3a68`)
  - [UI 재구조화] webview 리소스 디스크 분리, Progress UI 8종(아바타·메트릭·턴 링·사고 버블·도구 타임라인·Diff 등), 카드형 앱 스위처, 마크다운 렌더(marked+DOMPurify), 설정 webview, Agent/Chat 모드 토글 (`b5b9761`); VSCode chat 스타일 composer 재배치 (`2a4c098`)
  - [컨텍스트 첨부] 활성 파일 자동 추적 + Explorer 우클릭 "Add to Context" → `<attached_context>` 주입 (`0e257e9`); 에디터 선택 영역을 스니펫(본문 임베드)으로 첨부 (`d227893`)
  - [연결 상태] 상태 표시줄 클릭 재연결, burst(지수 백오프)→polling(60s 무한) 2단계 자동 재연결 (`25d40aa`)
  - [Phase 2 에이전트 연결] `_run_agent_sync`에 `DeepAssistAgent` 실 연결, 콜백 4종, 중지 신호, 동시 실행 가드 (`14b0573`); Settings 패널 LLM 선택을 `provider_config` 3단계 폴백으로 agent 모드에 적용 (`9148ff0`)
  - [도구 호출 캐시 + 멀티턴 히스토리] 멱등 도구 결과 캐시로 재호출 차단, 서버 세션에 `conversation_history` 누적(50쌍, 4턴+ 요약) (`b152f3f`, `2e9bb1f`, `320a620`)
  - [Phase 4 HybridToolExecutor] 레지스트리에 `execute=None`이면 자동 클라 위임. LSP 도구 7종(GetDiagnostics/GetSelection/RunInTerminal/GetOutline/FindSymbol/FindReferences/GoToDefinition) (`dd4c9ae`, `842dee3`)
  - [Phase A 리뷰 파이프라인] 함수/클래스 슬라이스 단위 독립 LLM 리뷰 + `FindingsStore` 외부 누적 + webview 발견사항 패널 (`df7acfa`)
  - [채팅을 에디터 영역에서] `ChatController` 단일 인스턴스 + `ChatPanelProvider`(패널 싱글턴·복원), `retainContextWhenHidden` (`d07d812`, `c81c482`)
  - [Phase 5 Filesystem-on-Client] Read/Write/Edit/Glob/Grep/Bash를 전부 클라 위임, `workspace_metadata`(셸 자동 감지 WSL→Git Bash→PowerShell, DeepAssist.md), 재앙 명령만 차단하는 `dangerous-commands.ts`, `workspace_event` 캐시 무효화, 서버 파일 도구 본체 삭제 (`7c86938`)
- 수정·개선(버그 픽스, 안정화)
  - handler에서 `await run_in_executor` 제거 → fire-and-forget으로 수신 루프 차단 해소 (`4a162ce`)
  - 워크스페이스 폴백 `~/gtas_workspace` + 워크스페이스 내 로그 파일 생성 비활성화 (`e9ba705`)
  - 첨부+단발 질문이 question으로 오분류되는 회귀에 분류기 힌트 (`4cadf85`); LLM 카운터 미증가·npm 디버그 로그 누적 (`bdba669`)
  - TS strict 빌드 오류·누락 아이콘, 경로 검증 `startsWith` 우회 취약점 (`de2110a`, `106f3aa`)
- 인프라·테스트
  - Phase 1 통신 시뮬레이션 테스트 29건 (`72ba38b`); requirements 정리 (`59e63c7`)

##### 2026-05 (95 커밋, +22,671 / −4,437)
**멀티 OS 클라 회귀 정리 → 대용량 리뷰·Survey 브리핑 → Sprint 1~5(MultiEdit·Diff·Plan Mode 승인·Hooks·Sub-agent·Scratch·병렬 디스패치·LSP verifier) → Qwen3.6-27B 도구 호출 파싱 견고화 → LLM 설정을 서버 .env 단일 출처로 중앙화**

- 신규 기능
  - [대용량 리뷰] 슬라이스 한도·페이지네이션("계속")·Triage 가중 슬라이싱·Diagnostics prescan (`9cc3f62`); 디렉토리 첨부 자동 펼침 (`5478609`)
  - [Survey/Briefing 모드] 폴더 전체를 README-style 개요로 브리핑하는 전용 파이프라인 분리(코드 결함 보고 X), 디렉토리 트리·Mermaid 의존성 그래프, Deep 리뷰에도 구조 브리핑 (`f9abb79`, `16cf8f8`, `06fac09`); 명시 키워드 시 분류기 우회 (`e642ce9`)
  - [새 대화 버튼] 서버 세션 리셋(`SESSION_RESET`) + WS 재연결 (`8dcaa5e`, `342e9f3`); 진행 상태·발견사항 패널 접기/펼치기 (`b6234ca`)
  - [멀티 클라이언트 100명] session_id 재사용 버그 수정, `GTAS_MAX_SESSIONS`(200)·전용 ThreadPoolExecutor(200) (`e9a595d`)
  - [Week 0~Sprint 1] 도구별 위임 타임아웃(Bash 600s 등), 도구 분류 정합성 pre-commit hook, 시스템 프롬프트 고정 prefix/동적 영역 분리로 vLLM prefix cache 회수, 캐시 hit 3회+ 차단, Constrained Decoding opt-in (`e5c2b6f`, `4f35564`, `a2ec4da`, `211dd01`)
  - [Sprint 2 verifier] Write/Edit 후 GetDiagnostics 자동 검증 → critical 시 LLM 자가수정 cycle (`a73fb98`); FindingsStore SQLite 영속화 + implement/debug 일반화, TTL cleanup (`afcd048`, `983d2d7`)
  - [Sprint 3 병렬 디스패치] read-only 도구 ThreadPoolExecutor fan-out, 순서 보존 (`9e42157`)
  - [Sprint 4] `phase_enter/exit` JSON 메시지(정규식 의존 제거) + 장시간 도구 2단계 heartbeat(`tool_progress`, HEARTBEAT_TOOLS 7종 25s) (`6f3a620`)
  - [Sprint 5 Scratch] 큰 도구 결과를 `~/.gtas/scratch/`에 저장하고 head/tail+placeholder만 주입, `ScratchRead/ScratchGrep` 서버 도구 (`aaa7b8b`, `dc448e8`, `e90b185`)
  - [Sprint 1 UX] `MultiEdit`(원자적 N개 편집), 도구 결과 unified diff → webview 인라인 diff + "VSCode Diff", Plan Mode 승인 게이트(`APPROVAL_REQUEST/RESPONSE`, 120s default approve) (`037d6a5`)
  - [Sprint 2 UX] LLM 기반 plan 요약, post_tool_use Hooks, `USER_REJECT_CHANGE` 되돌리기, Sub-agent `Task` 도구(explore/research/verify, depth 1) (`f0b0488`); 승인 수정 요청 시 plan_items 재계획 (`3e8fb61`)
  - [답변 복사 버튼] markdown+HTML 동시 클립보드 (`7910410`); 앱 카드 컴팩트화 (`0ef7ce9`)
  - [LLM·연결 서버 중앙화] chat 모드도 서버가 직접 LLM 호출(`llm-caller.ts` 삭제), 연결 테스트·Ollama 모델 조회 서버 경유, URL/모델 UI 숨김 → .env 단일 출처 (`5aa1c92`)
  - [Phase별 temperature 차등] classify/judge 0.0 ~ ideate 0.7 5그룹 매핑 (`23ad0f6`)
  - [도구 호출 strategy 분기] provider별 native_tools/guided_json 분리(bind_tools⊕guided_json 충돌 제거) + per-tool oneOf 스키마 (`3c84144`)
  - [장비 코딩 컨벤션] 장비 ID 토큰 감지 → `~/.deepassist/coding_conventions/<ID>.md` 전문 주입(RAG DB 빌드안 폐기), 일반 `coding.md` implement 주입 (`0c71fcc`, `f5b38c0`, `24cd420`)
  - [UI 로그 정리] ✅/📊 접두만 chat 표시, 나머지는 `~/.gtas/debug_logs/*.jsonl` 영속(TTL 3d) (`3d43fd1`); git 명령 자제 정책 (`b955bf2`)
- 수정·개선(버그 픽스, 안정화)
  - 멀티 OS 회귀 일괄: Windows 경로 basename·캐시 키 escape 변형·`on_status` kwargs·완화 파서 디코드 (`694073a`, `3cdd88b`); Windows Write/Edit EPERM 재시도+WorkspaceEdit 폴백 (`d33dac1`); Edit/MultiEdit CRLF 매치 실패 EOL 정규화 (`8d92b5a`); modified-files 중복 카드 경로 충돌 (`068cbc7`)
  - Plan Mode 승인 카드 무음 자동 승인 2건(webview `window.prompt` 미지원 → `request_input`, bridge id 매칭) + ws send 실패 ack (`a573608`, `01d70ba`)
  - 파이프라인 확산 매트릭스 누락: 승인된 plan을 Task seed로 전달해 도구 0건 종료 차단(coordinator/dynamic/debug) (`e2087e6`, `07a2fed`, `896340c`, `2b5f84d`)
  - RAG: `_REQ_ID_RE` 한글 조사 인접 매칭, SearchKnowledge scratch 절단 누락, 인덱스 atomic write (`fce15da`, `fcd5c3f`, `5437cbf`); explain RAG 무음 폐기·nudge 상충·verify dead-end (`e18c72b`, `4af50a1`)
  - Qwen3.6-27B 도구 호출 파싱 회복: Phase 0.5/1.5/0.6/0.7 파서(orphan XML·lenient codeblock·inner-hybrid·confused-xml), 실패 카테고리별 reformat hint, `_on_parse_retry` 토큰 자동 상향(16K→64K/128K), vLLM stop sequence (`8dae70f`, `4af6556`, `f94d680`, `0d5aa8f`, `ed07770`, `c1160bb`); 인자 alias 정규화+bracket repair는 회귀로 revert (`ba71cb2`→`172fc74`)
  - .env 단일 출처 회귀: 클라 stale 모델/URL 오버라이드 차단, VSIX 버전 다운그레이드 해소, 연결 테스트 경로 통일 (`2dd9c2e`, `c869fe9`, `25b31db`, `7ee19a0`)
  - 새로고침 시 pending UI·첨부 동기 클리어, is_final id 라이프사이클 회귀 (`53a81d0`, `8c7a2ca`)
- 인프라·테스트
  - 테스트: heartbeat N3, 병렬 디스패치, scratch store 13+11, per-tool schema, temperature, 컨벤션 stem 가드 등

##### 2026-06 (43 커밋, +8,541 / −986)
**LLM 응답 스트리밍과 되돌리기 UX를 완성하고, 거대 파일(5만~10만 줄) 리팩토링을 위한 적응형 Read·근거 검증·TransformFile·작업 원장을 구축**

- 신규 기능
  - [vLLM 라이브 모델 드롭박스] `/v1/models` 조회·선택(`fetch_vllm_models`), Ollama는 capabilities로 임베딩 전용 모델 제외 (`042a5f3`, `7368ebb`)
  - [LLM 스트리밍] Ollama NDJSON / OpenAI·vLLM `llm.stream()` 청크 집계, 실시간 토큰 표시, 청크 사이 중단, `<think>` 표시 제거 (`febae80`); bridge `send_nowait` 비블로킹 전송 + 프레임 직렬화 (`74014ae`); Agent 모드는 최종 답변만 의사 스트리밍(중간 텍스트 미노출, 패널 깜빡임 제거) (`a4c975c`)
  - [되돌리기 UX] 코멘트 입력 제거·되돌리기 취소(unrevert)·Git 알림 차단 (`363f807`)
  - [AskUser] 구현 중 모호함 시 사용자에게 질문하는 양방향 라운드트립(`CLARIFICATION_REQUEST/RESPONSE`, Clarification Card, v1.0.9) (`f6571e5`)
  - [G1 적응형 Read 정책] implement/debug는 전문 읽기(120K 예산), Grep 캡 50→200 (`5c13354`)
  - [G2 검증 강화] 편집 전 전문 Read+사용처 확인 규약, LSP 불가 시 py_compile/node --check 스모크 폴백, 사용자 원 요청↔diff LLM judge `_grounded_verify` + 요구사항 핀 (`996d5d5`); FAIL 시 bounded 재수행 루프 (`a5b4d3a`)
  - [거대 파일] scratch 랜덤 액세스(120K 예산 전문 반환)+GetOutline→범위 Read 내비게이션 규약 (`d1ba83d`); `TransformFile` 청크 map-reduce 전사 변환 (`fe18b0e`), 용량 1000 edits·구문 인식 분할·완전성 검증 (`f3e9ad7`); Read 5MB 초과 readline 스트리밍 범위 읽기 (`35d0175`)
  - [작업 원장 work_ledger] 턴 간 {files, goal} 구조화 기록을 implement 시스템 프롬프트에 주입 (`cfd3711`)
- 수정·개선(버그 픽스, 안정화)
  - Edit 트레일링 공백 허용 매칭 + `old_string/new_string` 필드명 통일 (v1.0.3) (`9f96c8e`)
  - LLM Base URL 정규화 단일 헬퍼로 `/v1` 비대칭 404 차단 (`aeec1ed`); vLLM 선택에도 Ollama 404 — 설정 스코프 가림값 제거 + silent 폴백 제거 (v1.0.4) (`7d535d0`); base_url·model 하드코딩 제거 (v1.0.5, revert→reapply) (`1868202`, `2c39444`, `6573dbf`)
  - verify Phase MultiEdit 렌더 KeyError (`37500dc`); MultiEdit 멀티라인 JSON 파싱 최종 실패 회귀 차단(lenient 파서·`multiline_unescaped` 분류·프롬프트) (`f5917d9`)
- 인프라·테스트
  - 테스트: URL 정규화 10, 스트리밍 abort 15, bridge 스트리밍, pseudo stream, AskUser 8, read policy, g2 verify, chunk transform, work ledger

##### 2026-07 (104 커밋, +14,772 / −4,372)
**GLM/MiniMax 호환을 거쳐 intent 분류기를 폐기한 "단일 유연 루프"로 전환하고, 80개 시나리오급 대규모 구현을 stub 없이 완주시키는 분해-완주·완주 오케스트레이터(백로그 드레인)를 구축·라이브 안정화**

- 신규 기능
  - [단일 유연 루프] Stage 0 트리오 턴 루프를 `base._run_unified_turn_loop(cfg)`로 통합(−157줄) (`a1f1e5e`); Stage 1a 승인 자가판단 opt-in→AskUser 조건 SSOT로 정정 (`a124a12`, `e8a4bcc`); Stage 1b `SingleLoopMixin`(결정론 위험 게이트 승인, 궤적 continuous/segmented, stuck-detector·토큰 회로차단기) (`b1f6b45`); 강제 종료 wrap-up (`393e9c6`); 기본값 ON → Phase C 분류기·coordinator/debug/dynamic 삭제(−1,624줄) (`707a602`, `f0d89c7`, `bdc30d5`)
  - [MiniMax-M2.5 호환] vLLM stop 충돌 회피, reasoning_content `<think>` 병합, MiniMax 전용 온도 밴드·top_p/top_k (`580c0e5`); 컨텍스트 예산 char→토큰 기반(언어 인지 `token_budget.py`, 출력 클램프) (`a341b43`)
  - [분해-완주 Part A] thinking 보존 가시화, anti-stub 정적 탐지 `detect_stub_functions`, 열거 규율+work_ledger backlog 영속, 행동 기준 judge, LSP 미해결 표면화 (`13c555d`, `b715ee2`, `ddd29cc`, `c86ceec`, `fc258e1`)
  - [분해-완주 Part B] 계층 마커 `Task N.M` + ADaPT And 집계 + d_max 재귀 재분해(`todo_markers.py`), 자연 종료 완결성 게이트 (`f8e9c4b`, `01ff1c9`)
  - [첨부 결정론 prefetch] `attached_context.py` — 첨부 파일/폴더 본문을 위임 Read/Glob로 모드 무관 임베드(Chat 모드 포함), 적응형 예산 제거 (`dda4050`); 절단 loud 마커·세그먼터 과분할·멀티파일 공정 예산 (`f1a7a51`); 큰 코드 첨부 map 모드 opt-in (`28774d7`)
  - [완주 오케스트레이터] 단계 0~4 열거·백로그(`backlog.py`)·per-window stub 게이트 (`7fe0b8e`) → 단계 5 배치 드레이닝 + 창 간 soft 리셋 (`7a0f7d2`) → 기본 ON (`b986086`); 창별 스펙 슬라이싱 (`59e76c0`); as-needed 재계획·선행 산출물 큐 점프 (`a01a2a4`, `a3bafcc`); 3-seam 재설계(엔게이지 결정론화·검증 배치 스코프·크로스런 재개·no-punt) (`e0f6f03`)
  - [승인 해소 통지] `APPROVAL_RESOLVED`로 자동승인 좀비 카드 제거 (v1.0.18) (`705d945`)
- 수정·개선(버그 픽스, 안정화)
  - GLM-5.2/SGLang: reasoning 잘림 빈 응답 복구(4 파이프라인 확산), SearchKnowledge `top_k` 문자열 크래시, research/analyze 최종 합성, Task 마커 하드 삭제 제거(답변 유실) (`076e524`, `909470a`, `2f7770f`, `d9c80f0`)
  - 되돌리기: 열린 에디터 버퍼 동기화·신규파일 삭제 실패 삼킴 제거 (v1.0.11~12) (`f683e70`, `4777f06`)
  - 분해-완주 적대적 코드리뷰 3라운드: anti-stub 오탐·강제종료 backpressure 유실·읽기 backlog 누출·게이트 모순·reopen 라벨 (`016c959`, `1879c0d`, `8b62e36`)
  - 드레인 라이브 회귀: 열거 grounding·마커 견고화 (`a88438e`), 진입 가시화·anti-stub 프롬프트 (`fbc547d`), head-of-line 블로킹→항목별 deferred (`2c9d29c`), 탐색만 하고 종료 anti-quit (`c11d256`), 계획만 반복 stall 가드 (`23b8dfb`), 컨벤션 recency 리마인더·implement 온도 env (`795f8ad`), 크로스런 무한 재시도 상한 (`de91cc8`), 전역 backlog id 주입 (`af71fdd`), 장비 컨벤션 세션 영속 (`df5c4b6`), 동시실행 가드 원자화 `try_reserve` (`51b3762`)
  - 클라 도구 견고성: Glob 대형 트리 walk 예산·벤더 스킵 (v1.0.13) (`2e9af42`); 행 걸린 fs에서 heartbeat 도구 무한 대기 방어 `_withTimeout` (v1.0.14) (`995f7ab`); Windows WSL 배포판 실검증으로 Bash 타임아웃 해소 (v1.0.15) (`b101d47`); 활성 파일 자동 첨부 폐지(확장 호스트 굶김 근인) (v1.0.16~17) (`0569cdf`, `f662e32`)
  - 버짓 상향: `AGENT_MAX_TURNS` 300·`MAX_CONTINUATIONS` 6·`SINGLE_LOOP_MAX_TOKENS` 3M (`c16f97f`, `97f1bc7`, `3f613dd`); 디버그 로그 time 필드 (`1892818`)
- 인프라·테스트
  - 미사용 hooks·도구분류 pre-commit hook·일회용 gen_report.py 제거(분류 SSOT를 코드로) (`461446b`, `f3c5ebb`)
  - 테스트: stage0/1a/1b, token_budget, decompose_complete 39, completion_orchestrator 57, attached_context 14, intent_truncation 등

#### 3. 모듈별 정리

##### 3.1 서버 에이전트 코어·파이프라인 (`g_tas_server/agent/`, `pipelines/`)
- [파이프라인 패키지 분리] intent/debug/coordinator/dynamic/base 모듈화 (4월, `1549add`)
- [도구 결과 캐시·멀티턴 히스토리·히스토리 인지 강제] (4월, `b152f3f`, `2e9bb1f`, `320a620`)
- [리뷰 파이프라인] 슬라이스 리뷰 + Survey/Briefing 분리 + 페이지네이션·Triage·Diagnostics prescan (4~5월, `df7acfa`, `9cc3f62`, `16cf8f8`, `06fac09`)
- [시스템 프롬프트 prefix/동적 분리] vLLM prefix cache 회수 (5월, `a2ec4da`)
- [LSP 자동 verifier·FindingsStore SQLite·병렬 도구 디스패치·Scratch 스토어] (5월, `a73fb98`, `afcd048`, `9e42157`, `dc448e8`)
- [Plan Mode 승인 게이트·되돌리기·Hooks·Sub-agent Task] (5월, `037d6a5`, `f0b0488`)
- [장비/일반 코딩 컨벤션 결정론 주입] (5월, `f5b38c0`, `24cd420`; 세션 영속 7월 `df5c4b6`)
- [Phase별 temperature·도구 호출 strategy·per-tool 스키마] (5월, `23ad0f6`, `3c84144`)
- [G1/G2 거대 파일 리팩토링] 적응형 Read·근거 검증·스모크 폴백·요구사항 핀·작업 원장 (6월, `5c13354`, `996d5d5`, `a5b4d3a`, `cfd3711`)
- [단일 유연 루프 전환] 통합 턴 루프 → SingleLoopMixin → 분류기 삭제 (7월, `a1f1e5e`, `b1f6b45`, `f0d89c7`)
- [토큰 기반 컨텍스트 예산] `token_budget.py` + 출력 클램프 (7월, `a341b43`)
- [분해-완주] anti-stub 탐지·계층 마커·ADaPT And 집계·완결성 게이트 (7월, `b715ee2`, `f8e9c4b`, `01ff1c9`)
- [첨부 컨텍스트 결정론 prefetch] `attached_context.py` (7월, `dda4050`, `f1a7a51`, `28774d7`)
- [완주 오케스트레이터] `backlog.py` 열거→창 단위 드레인→창 간 리셋→3-seam 재설계 및 라이브 회귀 10여 건 (7월, `7fe0b8e`, `7a0f7d2`, `e0f6f03`, `2c9d29c`, `de91cc8`)

##### 3.2 도구 실행·파싱 (`g_tas_server/tools/`, `agent/tool_extraction.py`)
- [HybridToolExecutor] `execute=None` 자동 위임 + thread-local bridge (4월, `dd4c9ae`)
- [Phase 5 파일·Bash 도구 위임 + 서버 본체 삭제] (4월, `7c86938`)
- [LSP 도구 1-based 통일·캐시 등록·위치 검증] (4월, `842dee3`)
- [도구별 위임 타임아웃 dict] (5월, `e5c2b6f`)
- [MultiEdit·diff side_effects] (5월, `037d6a5`)
- [Qwen 도구 호출 파서 다단계 회복] Phase 0.5/1.5/0.6/0.7, 카테고리별 hint, 토큰 자동 상향, vLLM stop (5월, `8dae70f`, `f94d680`, `0d5aa8f`, `ed07770`); MultiEdit 멀티라인 lenient 파서 (6월, `f5917d9`)
- [ScratchRead/ScratchGrep·AskUser·TransformFile 서버 직접 도구] (5~6월, `dc448e8`, `f6571e5`, `fe18b0e`)
- [CodeRAG 3종 비활성·SearchKnowledge top_k 강제·scratch 제외] (5~7월, `805a3ab`, `909470a`, `fcd5c3f`)

##### 3.3 WebSocket 브리지·프로토콜·세션 (`g_tas_server/ws/`, `shared/protocol.py`)
- [Phase 1 프로토콜 15종·SyncAsyncBridge·SessionPool] (4월, `dbfee0a`)
- [handler fire-and-forget, 콜백 팩토리, 동시 실행 가드] (4월, `4a162ce`, `14b0573`); 원자적 `try_reserve` (7월, `51b3762`)
- [멀티 클라 100명: session_id 재사용·풀 200·executor 200] (5월, `e9a595d`)
- [phase_enter/exit·tool_progress heartbeat] (5월, `6f3a620`)
- [SESSION_RESET, APPROVAL_*, USER_REJECT_CHANGE, MODIFIED_FILE_DIFF, FINDING_ADDED, WORKSPACE_METADATA/EVENT, CLARIFICATION_*, FETCH_VLLM_MODELS, APPROVAL_RESOLVED 메시지] (4~7월, `8dcaa5e`, `037d6a5`, `f0b0488`, `df7acfa`, `7c86938`, `f6571e5`, `042a5f3`, `705d945`)
- [bridge id 매칭 규칙(payload.id 재사용)] (5월, `01d70ba`); [send_nowait 비블로킹 + 프레임 직렬화] (6월, `74014ae`)
- [디버그 로그 jsonl 영속·UI 노출 게이트] (5월, `3d43fd1`)

##### 3.4 VSCode 확장 — 도구 실행기 (`g-tas-vscode/src/executor/`)
- [Glob/Grep JS 자체 구현, shell-detector, dangerous-commands] (4월, `7c86938`); globToRegex 재작성 (5월, `f9abb79`)
- [Windows EPERM 재시도+WorkspaceEdit 폴백] (5월, `d33dac1`); [CRLF EOL 정규화] (5월, `8d92b5a`); [트레일링 공백 허용 매칭] (6월, `9f96c8e`)
- [Read max_lines·Grep 캡 상향, 5MB 초과 스트리밍 범위 읽기] (6월, `5c13354`, `35d0175`)
- [revert/unrevert 에디터 버퍼 동기화, 신규파일 삭제] (7월, `f683e70`, `4777f06`)
- [Glob walk 예산·벤더 스킵, fs 행 `_withTimeout`, WSL 실검증] (7월, `2e9af42`, `995f7ab`, `b101d47`)

##### 3.5 VSCode 확장 — UI·채팅·설정 (`src/providers/`, `webview/`)
- [webview 분리·Progress 8종·앱 스위처·설정 패널·모드 토글] (4월, `b5b9761`); composer 재배치 (4월, `2a4c098`)
- [컨텍스트 첨부 3종: 활성 파일·경로·스니펫] (4월, `0e257e9`, `d227893`); 활성 파일 자동 첨부 폐지 (7월, `0569cdf`)
- [연결 상태 인터랙티브·자동 재연결 정책] (4월, `25d40aa`); [ChatController·에디터 패널·retainContextWhenHidden] (4월, `d07d812`, `c81c482`)
- [발견사항 패널·접기/펼치기·새 대화 버튼·복사 버튼·카드 컴팩트화] (4~5월, `df7acfa`, `b6234ca`, `8dcaa5e`, `7910410`, `0ef7ce9`); 발견사항 패널 UI 숨김 (5월, `02fbb02`)
- [Approval Card·request_input 우회·ack·되돌리기 카드·인라인 diff·Clarification Card·approval_resolved] (5~7월, `037d6a5`, `01d70ba`, `a573608`, `363f807`, `f6571e5`, `705d945`)
- [스트리밍 UX: 패널 깜빡임 제거·의사 스트리밍] (6월, `a4c975c`)

##### 3.6 LLM 프로바이더·설정 (`agent/llm_providers.py`, `config.py`, settings)
- [provider_config 3단계 폴백] (4월, `9148ff0`) → [서버 .env 단일 출처 중앙화·연결 테스트/모델 조회 서버 경유] (5월, `5aa1c92`, `2dd9c2e`, `c869fe9`, `7ee19a0`)
- [Constrained Decoding opt-in → strategy 분기·per-tool 스키마] (5월, `211dd01`, `3c84144`)
- [Phase별 temperature 5그룹 + MiniMax 전용 밴드] (5·7월, `23ad0f6`, `580c0e5`)
- [스트리밍(Ollama/vLLM/OpenAI) + 청크 사이 중단] (6월, `febae80`)
- [URL 정규화 헬퍼·provider 스코프 통일·하드코딩 제거·vLLM 라이브 모델·Ollama 임베딩 필터] (6월, `aeec1ed`, `7d535d0`, `1868202`, `042a5f3`, `7368ebb`)
- [GLM/SGLang reasoning 잘림 복구, MiniMax reasoning_content 병합] (7월, `076e524`, `580c0e5`)
- [배포 모델 변천] Gemma 4 31B(5월 `5aa1c92`) → Qwen3.6-27B(5월 `cb0f70b`) → GLM-5.2(7월 `47473c5`) → gemma4-31B(7월 `8638f72`) → MiniMax-M2.5(7월 `c47d988`)

##### 3.7 RAG (`g_tas_server/rag/`)
- [인덱스 atomic write] (5월, `5437cbf`); [`_REQ_ID_RE` 한글 조사 경계] (5월, `fce15da`)
- [explain 자동 RAG rerank_score 부재 무음 폐기 수정·RAG-nudge 정합] (5월, `e18c72b`); [auto RAG 캐시 통합] (4월, `2e9bb1f`)
- [장비 컨벤션 RAG DB 빌드안 → 전문 주입으로 폐기] (5월, `0c71fcc`→`f5b38c0`); [CodeRAG 3종 비활성] (5월, `805a3ab`)
- [OllamaEmbeddings base_url 정규화] (6월, `7d535d0`)

##### 3.8 빌드·배포·인프라
- [start.sh/build_client.sh, Node 20 체크, esbuild 번들] (4월, `8603f32`, `7e3e5e9`, `0bf3a68`)
- [`.env.sample` 도입·.env.example 폐지, VSIX 버전 규율(0.0.1→1.0.1 다운그레이드 사고)] (5월, `c869fe9`, `2dd9c2e`, `25b31db`)
- [TTL cleanup 루프(findings/scratch/debug_logs 3d)] (5월, `983d2d7`, `dc448e8`, `3d43fd1`)
- [클라 버전 이력] v1.0.0 → 1.0.18 (7월 `705d945`); 클라 계약 변경 시 version 상향·재빌드·재설치 규율 (5월, `36a0ee7`)
- [hooks·pre-commit·scripts 정리, requirements 정리] (4·7월, `59e63c7`, `461446b`, `f3c5ebb`)

##### 3.9 테스트
- [tests/ 30여 파일] 통신 시뮬레이션·hybrid tools·heartbeat·parallel·scratch·schema·temperature·streaming·bridge·ask_user·chunk_transform·work_ledger·token_budget·stage0/1b·decompose_complete·completion_orchestrator·attached_context 등 (4~7월)

#### 4. 주요 설계 결정 목록

- **서버-클라이언트 분리 + Filesystem-on-Client** — 서버는 워크스페이스를 만지지 않고 파일/셸/LSP를 클라가 자기 OS에서 native 실행, 경로는 라벨. 멀티 OS 불변식 7개 명문화 (`dbfee0a`, `7c86938`, `694073a`)
- **HybridToolExecutor** — 레지스트리 `execute=None`이면 자동 클라 위임; 도구 분류 SSOT는 코드(`_ALL_TOOLS.execute`) (`dd4c9ae`, `461446b`)
- **단일 사용자 로컬 모델 확정** — JWT·원격 워크스페이스·워크스페이스 경계 검사 폐기, 재앙 명령만 차단 (`897caba`, `7c86938`)
- **handler는 fire-and-forget, 브리지 요청은 3요소(handler 루프·deliver_response·id 재사용)** (`4a162ce`, `01d70ba`)
- **LLM·연결 설정은 서버 .env 단일 출처** — chat 모드도 서버가 호출, 클라 stale 값 강제 빈값; 이후 vLLM 라이브 조회로 완화 (`5aa1c92`, `c869fe9`, `042a5f3`)
- **클라↔서버 계약 동기화 규율** — 클라 소스 변경 시 version 상향·재빌드·재설치 필수 (`36a0ee7`, `25b31db`)
- **시스템 프롬프트 고정 prefix/동적 영역 분리** — vLLM prefix cache 보존, 새 텍스트는 동적 영역에 (`a2ec4da`)
- **Architect/Editor 분리 폐기 → 단일 모델 + 결정론 verifier(LSP)** (`e5c2b6f`, `a73fb98`)
- **큰 도구 결과는 컨텍스트 밖(Scratch·FindingsStore·work_ledger)에 영속** (`dc448e8`, `afcd048`, `cfd3711`)
- **provider별 도구 호출 strategy 분리**(vLLM native_tools / Ollama guided_json) + model-aware temperature (`3c84144`, `23ad0f6`, `580c0e5`)
- **장비 코딩 컨벤션은 RAG 검색이 아니라 전문 결정론 주입** (`f5b38c0`)
- **Agent 모드 중간 텍스트는 버블에 미노출, 최종 답변만 의사 스트리밍** (`a4c975c`)
- **Task 마커 하드 삭제 재도입 금지**(GLM 답변 유실) (`d9c80f0`)
- **MiniMax interleaved thinking 보존 필수, fresh-context 리셋 금지(창 경계 soft 리셋만 조건부 채택)** (`3174b6d`, `580c0e5`, `34ac12f`)
- **ADR 12 단일 유연 루프** — 분류기(classifier)만 제거, 승인은 결정론 위험 게이트, review.py 불가침 (`fe49d3e`, `b1f6b45`, `f0d89c7`)
- **ADR 13 분해-완주(ADaPT)** — 실패가 분해 트리거, 완료는 And 집계, 프롬프트 외부화 YAGNI (`c47d988`, `f8e9c4b`, `cfc7127`)
- **ADR 14 완주 오케스트레이터** — 백로그 외부화·창 단위 드레인·per-window stub 게이트·엔게이지 결정론화·크로스런 재개 상한 (`7a0f7d2`, `b986086`, `e0f6f03`, `de91cc8`)
- **활성 파일 자동 첨부 폐지·첨부는 서버가 결정론 prefetch** (`dda4050`, `0569cdf`)

#### 5. 통계 (문서 커밋 포함 원 집계)

| 월 | 커밋 | +줄 / −줄 | 주요 태그 분포 |
|---|---|---|---|
| 2026-04 | 44 | +41,418 / −12,338 | FEAT 14 · docs 14 · FIX 9 · refactor 3 · build/test/chore 3 · initial 1 |
| 2026-05 | 95 | +22,671 / −4,437 | FIX 35 · FEAT 30 · docs 18 · chore 7 · test 2 · diag/ui/revert 3 |
| 2026-06 | 43 | +8,541 / −986 | docs 18 · FEAT 11 · FIX 10 · revert/reapply 2 · chore/diag 2 |
| 2026-07 | 104 | +14,772 / −4,372 | docs 44 · FIX 36 · FEAT(feat) 9 · chore 9 · refactor 5 · diag 1 |
| **합계** | **286** | **+87,402 / −22,133** | FIX 90 · FEAT 64 · docs 94 · 기타 38 |

(태그는 커밋 제목 접두 기준 집계. `feat(...)`/`refactor(...)`/`docs(...)`형 접두도 동일 범주로 셌다.)
<!-- /details -->

<!-- details:부록 C. ①② dev_agent_deepAssist · dev_agent_v1 + 리포 간 계보 -->
### dev_agent_deepAssist · dev_agent_v1 + 리포 간 계보

> 집계 기준: 각 리포의 `git log --shortstat` 합산(+삽입/-삭제). 해시는 7자리. 확인되지 않은 판단은 "(추정)"으로 표시.

---

#### dev_agent_deepAssist — 프록시 없는 DirectAgent 기반 자율 코딩 에이전트 플랫폼

- **기간** 2026-04-03 ~ 04-24 (3주) · **152 커밋** · **+31,573 / -8,283 줄** · 커밋 유형: feat 38 · fix 60 · refactor 21 · docs 23 · perf 2 · revert 2 · 기타 6
- **기술 스택** Python 3.10 · Streamlit(UI) · FastAPI/uvicorn(파일 서버·워크스페이스) · LangChain(ChatOpenAI/FAISS/BM25) · sentence-transformers(Cross-encoder Reranker) · tree-sitter(Python/C/C++/Java) · MCP(`mcp` SDK) · Ollama / vLLM / OpenAI 호환 API 직접 호출 · duckduckgo-search + trafilatura(웹) · pytest

##### 무엇을 만들었나
`dev_agent_v1`의 Claude Agent SDK + 프록시(claude-code-proxy/LiteLLM) 구조를 버리고, LLM API를 **직접 호출하는 자체 에이전트 루프(DirectAgent → DeepAssistAgent)**를 처음부터 구현했다(`5390283`). 로컬 LLM(Gemma 4, Qwen3 계열)이 structured tool_calls를 제대로 내지 못하는 문제를 4단계 텍스트 파싱 파이프라인·JSON 복구·재출력 요청으로 흡수하고, 요청을 9가지 의도(implement/research/question/ideate/analyze/review/debug/explain/plan)로 분류해 의도별 파이프라인과 도구 허용 정책·턴 예산을 달리하는 **Intent Classification + Coordinator(Research→Implementation→Verification) + 복합 의도 Dynamic Coordinator** 구조를 완성했다. RAG는 v1의 마크다운 RAG 위에 Reranker·pinned·자동 선행 검색을 얹고, `code_RAG`의 파서/청커/그래프 스토어를 포팅해 심볼 조회·파일 아웃라인·콜 그래프 도구를 추가했다. 3주차 말에는 H100 서버 배포 가이드와 **클라이언트-서버 분리 설계 보고서**(`849a520`)를 작성해 후속 리포(`dev_agent_client`)로 넘어가는 발판을 만들었다.

##### 모듈 구조 (최종 시점)
| 경로 | 역할 |
|---|---|
| `deepassist_agent.py` (1,103줄) | 에이전트 코어. Mixin 4종을 합성해 run() 진입 → 의도 분류 → 파이프라인 분기 |
| `agent/phase_pipelines.py` (1,414줄) | Intent/Debug/Coordinator/Dynamic Coordinator 파이프라인 · `_verify_and_fix` · Phase 합성 |
| `agent/tool_extraction.py` · `agent/prompts.py` · `agent/context_manager.py` | 4단계 도구 호출 텍스트 파싱 · 시스템 프롬프트 · 컨텍스트 압축/멀티턴 히스토리 |
| `agent/llm_providers.py` · `agent/test_loop.py` · `agent/metrics.py` · `agent/json_logger.py` | Ollama/OpenAI/vLLM 호출 · 자기 테스트 루프 · 구조화 메트릭/로그 |
| `tools/` (`file_tools.py`, `bash_tool.py`, `knowledge_tools.py`) | Read/Write/Edit/Glob/Grep · 3계층 Bash 보안 · SearchKnowledge/LookupSymbol/FileOutline/CallGraph |
| `rag/` (`base.py`, `markdown.py`, `code.py`, `search.py`, `parser/`, `chunker/`, `storage/`, `enricher.py`) | FAISS+BM25+Reranker 하이브리드 RAG · tree-sitter 코드 파서 · 콜 그래프 |
| `core/` (`chat_ui.py`, `sidebar.py`, `workspace_ui.py`, `session.py`, `styles.py`, `default_page.py`) + `apps/` | Streamlit 공통 UI · 앱 자동 감지(deep_assist, test_mancer) |
| `server.py` · `config.py` · `mcp/mcp_server.py` · `start.sh`/`ollama_serve.sh`/`vllm_serve.sh` | IP별 워크스페이스 파일 서버 · 환경변수 SSOT · Claude Code용 MCP(8 도구) · 실행 스크립트 |
| `.claude/rules/` (agent-rules/architecture/security/ui-rules/workflow) · `docs/architecture-redesign-report.md` · `design_report.md` | 개발 규칙 문서 · 클라-서버 분리 설계 · 연구 메모 |

##### 주차별 상세

###### 1주차 (4/3 ~ 4/9) — 74 커밋 · +17,464 / -3,872 · 에이전트 코어·의도 분류·RAG 고도화
**신규 기능**
- [DirectAgent 플랫폼 초기 구축] SDK/프록시 제거, 3단계 도구 호출 추출 + 빌트인 도구 실행기(Read/Write/Edit/Glob/Grep/Bash) 포함 에이전트 루프. 43파일 6,340줄 (`5390283`)
- [실시간 상태 표시] LLM 대기/도구 실행/완료 단계·경과 시간·응답 미리보기 (`b9037ed`) · Todo 체크박스 UI (`9247a80`) · 태스크 검증 + 자동 수정(최대 2회) (`4ce6718`) · `start.sh` 통합 실행 (`16a3f84`)
- [전면 개선 리팩토링] DirectAgent→DeepAssistAgent, 토큰 예산(MAX_CONTEXT_CHARS 초과 시 압축), 도구 결과 크기 상한, 경로 탈출 차단·파일 크기 검증·Bash 위험 명령 차단, `mcp/`·`rag/config.py`·`rag/search.py` 분리, SearchKnowledge/SearchWeb 도구, 워크스페이스 ZIP 업/다운로드·미리보기 토글. 24파일 +1,792 (`bd21972`)
- [Coordinator 패턴] Research→Synthesis→Implementation→Verification 4-Phase, Phase별 도구 제한·턴 비율 (`7ae90f0`)
- [IP 기반 워크스페이스 영속성] `st.context.ip_address`를 `X-Real-Client-IP` 헤더로 전달해 사용자별 격리 (`7bb2037`)
- [Intent Classification] 9가지 의도별 시스템 프롬프트·도구 정책·턴 예산 + PASS/FAIL 검증 루프 (`c5d3aaf`) → 규칙 기반 우선 분류(~130 키워드) + LLM fallback, Ollama 모델 selectbox 고정, SearchWeb/Wiki 비활성화 (`a5686fd`) → 키워드 ~270개 어간 매칭 (`e733abb`)
- [웹 검색/스크래핑] DDG 레이트 리밋 지수 백오프·프록시·스니펫 fallback (`9c22832`), UA 로테이션 + trafilatura fallback (`eec483c`), Wikipedia 검색 도구 + Bash 3계층 보안 (`b77f471`)
- [앱 자동 감지 3단계] 폴더만 만들면 UI 버튼 생성, `core/default_page.py` (`8e23649`)
- [실시간 진행 UI 6종] 상태 아바타·메트릭 대시보드·턴 프로그레스 링·사고 버블·도구 타임라인·코드 Diff 프리뷰 (`7755e91`)
- [RAG 고도화] top_k 4→6 · ensemble k 8 · Cross-encoder Reranker · 의도별 top_k 차등 (`e733abb`) · RAG CLI(query/interactive/list) + Reranker 로컬 자동 다운로드 (`bd97881`, `a0a5f67`) · 키워드 매칭 결과 pinned 상위 고정 (`947a8ac`) · explain/question 자동 선행 검색 + 관련성 게이트 (`ced875b`) · CLI에 pinned/rerank_score 표시 (`587ae8c`)
- [복합 의도 Dynamic Coordinator] LLM이 Phase 실행 계획(JSON)을 세워 순차 실행, 실패 시 지배 의도 fallback (`fc9cfbd`)
- [Task UI] GFM task list 실시간 렌더링 (`c8e821c`) · Phase 기반 Task 자동 등록으로 상태 로그와 1:1 동기화 (`ae32ba5`)
- [검증 Phase Bash 실행 정책] 직접 실행 차단 + 확장자별 문법 검증 명령 자동 주입 (`0884731`) → 전체 Phase로 확대 (`8b60893`)
- [도구 호출 JSON 파싱 3단계 파이프라인] `<think>` 스마트 추출 → raw_decode → JSON repair (`cdf6f5a`)

**수정·개선**
- OpenAI 호환 연결 정리: `ANTHROPIC_*`→`OPENAI_*` (`0410775`), `/v1` 중복 (`88c9eae`), sidebar 값 미전달 (`826223c`), requests→ChatOpenAI (`4fb8310`), API Key UI 입력 복원·기본 모델 GLM-4.7 (`1e3c2fc`, `8a3b44c`)
- RAG DB 구축 UX(tqdm·빈 db_path fallback) (`a0828b0`) · pinned 초과 시 Reranker 선별 (`fca9381`) · 자동 검색 콜백 누락 (`d68f77f`) · 다중 하이픈 요구사항 ID(STD-LOG-23) 매칭 (`95b35a7`) · 2차 분할 시 requirement_ids 재추출 (`7c92edc`)
- core/apps 중복 제거(TestMancer 45% 축소) (`bc2d98b`) · Web UI 캐싱·UX (`d7b61a9`) · 프롬프트 3계층 경량화(-80% 토큰) (`1ace51a`) · requirements 미사용 7종 제거 (`54c0ff7`)
- 스레드 안전: 콜백에서 Streamlit API 호출 제거(NoSessionContext) (`66fa4b9`) · check_connection 스레드 이동 (`2ffd1a2`) · 사이드바 위젯 중복(key 누락·sleep) (`1ce6cf3`, `163a344`, `7ce3e01`)
- 파싱 견고성: Ollama 빈 이름 tool_calls 필터 (`48c64cc`) · raw_decode 인덱스 버그 (`c0c2d5c`) · 파싱 실패 로깅/경고 오탐 (`d4b6898`, `989781d`, `04da5d1`, `30eb047`) · Phase Planning 실패 5가지 대응(think 제거·별칭 27개·max_tokens) (`8ecbc43`) · JSON 잘림 감지 재시도·부분 복구 (`ae64652`)
- 검증 루프: 반복 에러 조기 종료 (`a074250`) · stuck 태스크만 개별 실패 처리 (`3d74482`) · Verify Phase 리뷰+문법검증만(Read+Bash, `_modified_files` 추적) (`91296c9`) · Dynamic Coordinator 상태 UI 미표시·implement 실패 3건 (`b3d14e1`, `3a887d0`) · OpenAI 프로바이더 예외 누출 (`a67d352`)


###### 2주차 (4/10 ~ 4/16) — 25 커밋 · +8,500 / -3,379 · CodeRAG 포팅·모듈 분리·속도 최적화
**신규 기능**
- [codeRAG 포팅] `rag/models.py`(UnifiedASTNode/Chunk/GraphEdge), `rag/parser/`(tree-sitter Python·C), `rag/chunker/`(AST 계층 청킹·대형 함수 분할), `rag/storage/`(그래프·독 스토어), `enricher.py`(CALLS/USES_TYPE/DEFINED_IN 엣지), 3채널 검색, 새 도구 LookupSymbol/FileOutline/CallGraph + MCP 8도구. 기존 BaseRAG·pickle 호환 보존. 26파일 +3,170 (`ba4ba3e`)
- [에이전트 전면 개선 Sprint 1-4] `deepassist_agent.py`를 Mixin 4개 서브모듈로 분리 + 9개 기능: Bash 3-Tier 실행 정책·검증 정책 테이블·구조화 메트릭/로그·Few-shot 프롬프트·멀티모델 라우팅·체크포인트/재개·적응형 턴 예산·자기 테스트 루프. 19파일 +2,626/-1,316 (`939f3ad`) · 테스트 67케이스(모듈 분리 13 + 화이트리스트 54) + 체크포인트 복원 UI (`57e9814`)
- [LLM 호출 최적화 4종] 병렬 도구 호출(JSON 배열)·의도별 검증 정책(skip/light/full)·Research+Synthesis 통합(4→3 Phase)·ChatOpenAI 캐싱 (`2b066e8`) — 앞선 6종 최적화(`a58dda6`)는 품질 저하로 전면 롤백(`dd3724d`) 후 재설계해 재적용
- [JSON 파싱 실패 시 LLM 재출력 요청 + Write/Edit 완화 파서] 4개 루프에 MAX_PARSE_RETRIES=2 (`26ac7a9`)
- [UI] LLM 응답 미리보기 + 에이전트 행동 요약 카드 (`32fe3e9`) · 실행 차단 태스크 skipped 상태·소요 시간 로깅 (`e9cf9c0`, `2ab32ce`) · Verify 단계 Edit 허용 + 3단계 검증 프롬프트 (`134df84`)

**수정·개선**
- Bash 경로 탈출 검사 오탐(따옴표 리터럴 제외) (`b0a05b4`) · 미완료 태스크 재시도 위치·내용 로깅 (`df30f37`) · Gemini 프로바이더 완전 제거(-236) (`a786d3e`) · 화이트리스트를 WebUI 토글→config 플래그 (`29a995d`)
- Edit 파라미터명 불일치(old_string→old_text) 근본 원인 수정 (`593971b`) · Verification이 완료 태스크를 재수행하는 퇴행 방지 (`0353fe4`) · 실행 제약 환경 무한 재시도 방지 (`b27f696`)


###### 3주차 (4/17 ~ 4/24) — 53 커밋 · +4,368 / -2,273 · 배포 안정화·구조 단순화·클라-서버 분리 설계
**신규 기능**
- [멀티턴 대화] 슬라이딩 윈도우(최근 3턴 원문) + 8턴 이상 LLM 요약 하이브리드 히스토리 주입 (`d68ea92`)
- [Progress UI 계층화] Phase + 하위 task 계층 표시, 완료 Phase 한 줄 접기 (`33f0af4`, `82276e7`)
- [앱·프로바이더 visible/enabled 2단계 제어] `config.LLM_PROVIDERS` 레지스트리 (`a1ec129`, `9f5ee2b`, `b3349b1`)
- [Ollama/vLLM 실행 스크립트] KEEP_ALIVE·FLASH_ATTENTION·Tensor Parallel·Prefix Caching 자동 적용 (`c04a684`)
- [Phase 제약 위반 시 결과 보존] 도구 이력 추적 + LLM 정리 + 기계적 fallback 요약 (`e72c024`)
- [Phase 결과 통합 합성] `_synthesize_phase_results` + Bash python 실행→py_compile 변환 (`dc52b94`) → `SYNTHESIS_ENABLED` 플래그(기본 off) (`3391f35`)
- [G2] 요구사항 Phase(research/plan/analyze) 원문은 older여도 보존 (`abeafe1`)

**수정·개선**
- vLLM/OpenAI 연결: base_url `/v1` 자동 추가 (`d9f607e`, `cfcae9a`) · Qwen3-Coder malformed tool_calls·XML 파서 강화 (`cfbbcbd`) · 기본 모델 Qwen3-Coder-30B-A3B / 포트 8080 / gemma4:31b (`397b515`) · 미지원 옵션 제거 (`f69b659`) · 연결 실패 안내·`.env` 동기화 정책 3차례 조정 (`fef058a`, `b557781`, `fbb6449`)
- 구조 단순화(부채 제거): 체크포인트 기능 전체 폐기(-303) (`97629ba`) · Bash 3-Tier 정책 폐기(-552) (`6bab0fa`) · 도구 허용 3테이블→쓰기 차단 단일 정책→전 Phase 전체 허용 (`88443ec`, `5b688d4`) · `_verify_and_fix` 재시도 루프→1회 패스 (`3fe6516`) · 의도 분류 규칙 기반→LLM 전용(-336) (`a36161e`) · Verification Phase 폐기·explain→research 통합·verify를 리뷰 전용으로 (`ea37e53`) · Gemini 임베딩 제거 (`7555cca`)
- 복합 의도 메시지 흐름 14개 이슈 일괄 수정(C1~L3) (`3793ccd`) → RAG 누적기 M5 철회 (`9736760`) · prior_context/RAG를 goal 단일 메시지로 통합 (`0f432fa`, `d855efb`) · Phase 독립 동작 폴백 (`c4ef8b0`) · Synthesis off 시 병합 복원 (`c186027`)
- Ollama thinking 필드 병합·분류 max_tokens 200→2048 (`9bc2f93`, `44ca4a6`) · 도구 호출 반복 출력 방지 (`f76ec16`) · F5 새로고침 고착 (`c8910aa`) · 워크스페이스 `@st.fragment` 격리 (`f318af3`) · 서브디렉토리 파일 삭제 404(`:path` 컨버터) (`b2f9dd2`) · 탭 제목/파비콘/사이드바 문구 6건 (`4329828`, `58327ef`, `c8d436b`, `7510bbb`, `9f0716a`, `d808687`, `dacce57`)


---

#### dev_agent_v1 — Streamlit + FastAPI 멀티앱 에이전트 플랫폼 (DeepAssist / TestMancer), Claude Agent SDK 코어

- **기간** 2026-04-01 ~ 04-03 · **14 커밋** · **+11,185 / -1,814 줄** (초기 커밋 5,375줄 포함)
- **기술 스택** Python · Streamlit · FastAPI · Claude Agent SDK(`claude-agent-sdk`) · claude-code-proxy / LiteLLM 프록시 · Ollama · Gemini(google-genai) · vLLM · LangChain + FAISS + rank_bm25 · tree-sitter · MCP · pytest · Nginx

##### 무엇을 만들었나
Claude Agent SDK를 단일 에이전트 코어로 두고 비-Claude LLM(Ollama/Gemini/OpenRouter/vLLM)은 프록시로 Anthropic 포맷으로 변환해 붙이는 코딩 어시스턴트다. 3일간 (1) 단일 앱을 **멀티 앱 플랫폼**(앱 레지스트리 + `core/` 공유 UI)으로 리팩토링하고, (2) Claude/OpenRouter를 걷어내고 claude-code-proxy + vLLM 백엔드로 교체했으며, (3) 1,907줄 `rag.py`를 `rag/` 패키지로 분리하고 `config.py` 중앙화·TypedDict·로깅·pytest를 도입했다. 마지막 날 프록시 없는 OpenAI 직접 연결 전략과 진행 스트리밍·미완료 Task 재시도를 추가한 뒤, 같은 날 `dev_agent_deepAssist`로 갈라져 나갔다.

##### 초기 커밋(`38078e3`, 13파일 5,375줄)에 포함된 기능 — 당시 README 기준
- Claude Agent SDK 단일 코어 + LiteLLM 프록시로 Ollama/Gemini/OpenRouter 연결, OpenRouter 단일 키 지원
- 워크스페이스 `DeepAssist.md` 커스텀 룰 자동 주입 · Todo List(Plan) 작성→실행 강제 · 실시간 UI 로그 · 에이전트/단순 채팅 2모드
- MCP 서버(`mcp_server.py` 532줄): `list_knowledge_dbs`, `search_knowledge`(쿼리 기반 DB 자동 선택 + RRF 병합), `build_knowledge_db`, `search_web_and_scrape`
- FAISS(60%)+BM25(40%) 하이브리드 RAG(`rag.py` 1,907줄): MarkdownRAG(프론트매터 스킵·헤더 경계 청킹·`<!-- page: N -->` 페이지 마커·용어 인덱스(Req ID/약어)·BM25 하이픈 보존 전처리) + CodeRAG(tree-sitter AST, L1/L2/L3 청크, 서브 청크 재조립, 5종 인덱스)
- FastAPI 파일 서버(`server.py` 411줄): IP별 워크스페이스 자동 할당·24시간 만료·100MB 제한·Path Traversal 방지 · Streamlit 워크스페이스 탭(업로드/다운로드/편집/삭제) · Nginx 리버스 프록시 설정
- 등록 문서 예시: NVMe Base Spec 2.3, OCP Datacenter NVMe SSD 2.6 — 4월 이전에 만들어진 결과물의 일괄 업로드로 보이나 단정하지 않음(추정)

##### 구현된 기능 목록 (4/1 ~ 4/3)
- [공개 리포 정리] 로컬 경로 제거·.gitignore 강화 (`b58a842`, `7eaf876`, `2fa1c6d`)
- [멀티 앱 아키텍처] `app.py` thin launcher + `apps/{deep_assist,test_mancer}` + `core/`(session/styles/sidebar/chat_ui/workspace_ui) (`645713e`)
- [Ollama 에이전트 모드 안정화] 연결 사전 진단·프록시 stderr 캡처 (`ba48f17`) · tool calling 미작동(supports_function_calling, num_ctx 32768, qwen3:8b) (`f9e042f`) · drop_params 충돌·드롭 파라미터 감지 경고 (`ac85c56`)
- [백엔드 교체] Claude/OpenRouter 제거, claude-code-proxy + VllmStrategy(Guided Decoding) (`dd5fc40`)
- [전면 리팩토링] `config.py` 중앙화, `rag/` 패키지 분리(FAISS 10K 배치 빌드·병렬 인덱스 로드), TypedDict, 구조화 로깅, symlink 보안, pytest 5종 (`e5803ce`)
- [OpenAIDirectStrategy] 프록시 없이 OpenAI 호환 API 직접 연결 (`c9ddce6`)
- [실시간 진행 표시] 계획/Task/도구 호출 스트리밍(`on_agent_text`) (`fdd1676`) · 미완료 Task 자동 감지·최대 2회 재프롬프트 (`1def854`) · 도구 호출 JSON 텍스트 출력 감지·재프롬프트 (`8a4e4e7`)

##### 모듈 구조
`app.py`(런처) · `apps/`(앱 레지스트리) · `core/`(공유 UI) · `agent.py`(ClaudeAgentRunner) · `backend_strategy.py`(Proxy/Native/vLLM/OpenAIDirect 전략) · `llm_clients.py` · `rag/`(base/markdown/code/constants/utils) · `mcp_server.py` · `server.py`(파일 서버) · `config.py` · `tests/`

---

#### 리포 간 계보

##### 주 계보: dev_agent_v1 → dev_agent_deepAssist → dev_agent_client → dev_agent

```
dev_agent_v1 (4/1~4/3)  Claude Agent SDK + 프록시 · Streamlit 멀티앱 · rag/ 패키지
   │ 같은 날(4/3 14:26 → 15:06) 포크, 에이전트 코어 교체
   ▼
dev_agent_deepAssist (4/3~4/24)  DirectAgent(프록시 없음) · 의도 분류 · Coordinator
   │ 849a520(4/22) 클라이언트-서버 분리 설계 보고서
   ▼
dev_agent_client (4/25~7/16, 286 커밋)  G-TAS: g_tas_server(WebSocket) + g-tas-vscode 확장 + shared/protocol.py
   │ 7/21 설계안(136c5b8): "VSCode UI + Claude Agent SDK + LiteLLM", 도구 위임은 dev_agent_client 방식
   ▼
dev_agent (7/21~, 231 커밋)  DeepAssist = Claude Agent SDK 오케스트레이터 · deepassist-vscode/ = g-tas-vscode 재사용
```

**근거**
1. **v1 → deepAssist (포크 관계, 확실)**. v1 마지막 커밋 `8a4e4e7`(4/3 14:26) 40분 뒤 deepAssist 초기 커밋 `5390283`(4/3 15:06)이 "Claude Agent SDK + 프록시 의존성을 제거하고 … DirectAgent 패턴으로 전면 전환"이라고 명시. 디렉토리(`apps/`, `core/`, `rag/`, `server.py`, `config.py`, `models.py`, `llm_clients.py`)와 `tests/` 5개 파일명이 v1과 동일하고, `rag/markdown.py`의 `_split_md_by_header_boundary`·`_find_content_start`·`_REQ_ID_EXCLUDE`·`term_index`가 양쪽에 그대로 존재한다. v1의 `c9ddce6`(OpenAIDirectStrategy, 프록시 없는 직접 연결)이 deepAssist 방향의 전조.
2. **deepAssist → dev_agent_client (설계 보고서가 직접 이어짐, 확실)**. deepAssist `849a520`(4/22) 보고서의 "G-TAS Server(Agent+MCP+RAG) ↔ Client(LLM+Tool+UI), WebSocket"이 3일 뒤 `dev_agent_client` 초기 커밋 `ba2bc2a`(4/25, 88파일 20,808줄)로 구현됐다. 로컬 `/root/Project/dev_agent_client/g_tas_server/`에 `agent/deepassist_agent.py`, `agent/tool_extraction.py`, `agent/test_loop.py`, `rag/{chunker,parser,storage,enricher.py}`가 그대로 있고, 클라 `1549add`(v2.0)가 분리한 "`phase_pipelines.py` (1,414L)"는 deepAssist `agent/phase_pipelines.py`의 실제 줄 수(1,414)와 일치한다. 클라 README 제목 "G-TAS"는 deepAssist `0cf3f72`(4/15)의 탭 제목 "⭐ G-TAS"에서 온 브랜딩.
3. **dev_agent_client → dev_agent (설계·코드 재사용, 확실)**. dev_agent `1936cd4`(7/21)가 "재사용 VSCode 확장 동봉", "vLLM 모델 런타임 조회(dev_agent_client 방식)"라고 명시하고, 현재 리포 CLAUDE.md도 `deepassist-vscode/`를 "형제 리포 `../dev_agent_client/g-tas-vscode`의 재사용 코드"로 규정. `rag/markdown.py`·`rag/search.py`(`_rrf_merge`)의 심볼도 deepAssist·client와 동일. 단 코드 RAG(`chunker/`·`parser/`)는 제외됐다 — client에서 이미 CodeRAG 3종 도구를 비활성화(client 로그 "[FEAT] CodeRAG 3종 도구 비활성화")한 흐름의 연장.
4. **에이전트 코어의 왕복**. v1(Claude Agent SDK + 프록시) → deepAssist·client(자체 루프, 프록시 없음) → dev_agent(다시 Claude Agent SDK, 단 프록시는 리포 밖 LiteLLM). 자체 루프 기간(4/3~7/16)에 축적된 의도 분류·Phase 파이프라인·도구 파싱 자산은 dev_agent에서 SDK에 위임되고, 위임 도구·WebSocket 브리지·VSCode 확장·RAG만 살아남았다.

##### 보조 계보
- (참고) deepAssist 2주차의 code_RAG 포팅(`ba4ba3e`)은 별도 리포 `code_RAG`(4/13, 실적 범위 제외)의 parser/chunker/storage/enricher를 v1 계보의 `rag/code.py` 아래에 병합한 것이다. 이 병합본은 dev_agent_client에서 비활성화됐다가 dev_agent에서 폐기됐다.
<!-- /details -->
