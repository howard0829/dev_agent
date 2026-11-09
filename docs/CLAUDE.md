# docs/

## 파일 맵

| 경로 | 내용 |
|---|---|
| `module-map.md` | 모듈 지도 — 6개 도메인 경계와 계약 카탈로그 |
| `design/` | 설계안 |
| `design/architecture.md` · `architecture.html` | 권위 있는 설계. 코드의 `§N`이 이 문서의 절 |
| `design/client-owned-transcript.html` | 세션 기록의 클라 소유(Phase 0~4) |
| `design/progress-streaming.html` | 진행 표시 · 스트리밍 |
| `design/web-search.html` · `web-search-tls-ca.html` | 웹 검색 · TLS/CA |
| `design/chat-surface-placement.html` | 채팅 표면 배치 |
| `design/skills-ui.html` | Skills UI |
| `design/skill-companion-files.html` | 스킬 동반 파일 — 폴더 트리 · 서버 직접 읽기(제안 · 미구현) |
| `design/central-skill-distribution.html` | ATL 코딩 에이전트 — 진입점은 서버, 지식은 Git: ATL 계획 리뷰 · 얇은 릴리스 · `atl-knowledge` 하위 모듈 · 릴리스 고정/복구 · 정책 · 지식 버전 하한 · 평가 하네스 · 서버 파일 읽기 기각(개정 2 · 제안 · 미구현) |
| `design/mid-turn-steering.html` | 실행 중 추가 지시(mid-turn steering) — CLI 큐 위임 · 0단계 실측 · 1단계 서버 · 2단계 클라(개정 5) |
| `design/image-input.html` | 이미지 입력 — 위임 `read`의 이미지 블록 · 붙이기를 첨부 경로로 환원 · 모델 목록 노브 · 크기 예산(제안 · 미구현 · 0단계 실측 전) |
| `design/context-window.html` | 컨텍스트 한도 — 프로바이더별 `.env` 서빙 길이 → `CLAUDE_CODE_MAX_CONTEXT_TOKENS`(A) · LiteLLM 초과 문구 변환(B) · 압축 알림(C) · 사전 재현 결과(제안 · 미구현 · ADR-0009의 구현 설계) |
| `design/auth-and-analytics.md` | 신원 관리 · 사용 통계 |
| `design/web-client-implementation-plan.md` | ADR-0011 구현 계획 |
| `design/adoption-strategy.html` | 사내 확산 전략 |
| `adr/` | 결정 기록 `NNNN-<주제>.html`(근거·기각안). 목록은 `adr/index.html` |
| `concepts/` | 메커니즘 하나를 서사로 — 브리지 왕복 · 브리지 계약 테스트 · BYOK 인증 · 서브에이전트 스폰과 회수 · keepalive 3계층 · webview 렌더 테스트 · 스킬 한 턴의 흐름(`skill-turn-flow.html`) |
| `observability/` | 로그 읽는 법 — 끊김 진단 · SDK 스트림 파손 · 빈 턴(barren) 판정 |
| `ops/` | 운영 — 배포 런북 · 자동 업데이트 점검표 · 스킬 운영 가이드(기본 스킬 · 내 스킬 켜기) |
| `reading/` | 코드 낭독 가이드 — 문법 브리지 2편 · 흐름 워크스루 8편 · 리뷰 체크리스트(`index.html`부터) |
| `rev_history/` | 변경 기록 `YYYY-MM-DD_<주제>.html` |
| `reports/` | 보고서 |
| `reference/` | 외부에서 받은 원문 자료(내용을 고치지 않고 옮긴 것) — `atl-coding-agent-plan.md`: 「ATL Coding Agent 구축 계획」(2026-10-30, PDF 15쪽의 Markdown본. `design/central-skill-distribution.html`의 근거) |

## 문체

한글 문서는 AI스러운 문체를 지양하고 가독성 있게 쓴다.

- 영어 단어를 억지로 한국어로 옮기지 않는다. 통용되는 용어는 원어나 관용 표기를 그대로 쓴다.
- 한국어 논문의 문체를 따른다 — 간결한 서술체로 쓰고 번역투·과장·장식어를 피한다.

## 작성 후 검증

문서를 작성한 후에는 다음을 검증한다.

- 근거를 기반으로 작성하였는가.
- 출처가 어디인지 밝혔는가.
- AI스러운 문체 없이 가독성 있게 쓰였는가.
