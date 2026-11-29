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
| `design/chat-surface-placement.html` | 채팅 표면 배치(D8 자동 열기는 ADR-0019로 대체) |
| `design/skills-ui.html` | Skills UI |
| `design/mid-turn-steering.html` | 실행 중 추가 지시(mid-turn steering) — CLI 큐 위임 · 0단계 실측 · 1단계 서버 · 2단계 클라(개정 5) |
| `design/image-input.html` | 이미지 입력 — 위임 `read`의 이미지 블록 · 붙이기를 첨부 경로로 환원 · 모델 목록 노브 · 크기 예산(1~3단계 구현 2026-11-17 — 하네스 `image_phase0.py` · `image_e2e.py` · `webview_chromium.py`) |
| `design/multi-session-tabs.html` | 다중 대화 탭(v1.4.0 구현 2026-11-27 · ADR-0017 — 실제 VSCode 1.148(Linux) 실측 54/54, Windows · Remote-SSH는 게시 전) — 탭마다 WS 연결 하나 · 상한 10 · 기록 패널(다시 열기 · 이름 · 삭제) · 탭과 세션의 수명 · 기존 기능 부작용 검증 31항 · 0단계 실측(하네스 `multi_tab_phase0.py` · `multi_tab_phase0_client.test.js`) · 실 서버 종단(`multi_tab_e2e.py`) · 사후 검증(§16 — 독립 검토 2건 + UI 종단 `multi_tab_ui_e2e.py`, 13건 수정 · 실제 VSCode `vscode_multi_tab_e2e.py`, 2건 수정) |
| `design/context-window.html` | 컨텍스트 한도 — 프로바이더별 `.env` 서빙 길이 → `CLAUDE_CODE_MAX_CONTEXT_TOKENS`(A) · LiteLLM 초과 문구 변환(B) · 압축 알림(C) · 점유 안내 · 사전 재현 결과(1단계 A·C 구현 2026-11-17 · B는 콜백 원본만 · ADR-0009의 구현 설계) |
| `design/adoption-strategy.html` | 사내 확산 전략 |
| `adr/` | 결정 기록 `NNNN-<주제>.html`(근거·기각안). 목록은 `adr/index.html` |
| `concepts/` | 메커니즘 하나를 서사로 — 브리지 왕복 · 브리지 계약 테스트 · BYOK 인증 · 서브에이전트 스폰과 회수 · keepalive 3계층 · webview 렌더 테스트 · 스킬 한 턴의 흐름(`skill-turn-flow.html`) |
| `observability/` | 로그 읽는 법 — 끊김 진단 · SDK 스트림 파손 · 빈 턴(barren) 판정 |
| `ops/` | 운영 — 배포 런북 · 자동 업데이트 점검표 · 이미지 붙여넣기 Windows 점검표 · 스킬 운영 가이드(기본 스킬 · 내 스킬 켜기) |
| `reading/` | 코드 낭독 가이드 — 문법 브리지 2편 · 흐름 워크스루 8편 · 리뷰 체크리스트(`index.html`부터) |
| `rev_history/` | 변경 기록 `YYYY-MM-DD_<주제>.html` |
| `reports/` | 보고서 |

## 문체

한글 문서는 AI스러운 문체를 지양하고 가독성 있게 쓴다.

- 영어 단어를 억지로 한국어로 옮기지 않는다. 통용되는 용어는 원어나 관용 표기를 그대로 쓴다.
- 한국어 논문의 문체를 따른다 — 간결한 서술체로 쓰고 번역투·과장·장식어를 피한다.

## 작성 후 검증

문서를 작성한 후에는 다음을 검증한다.

- 근거를 기반으로 작성하였는가.
- 출처가 어디인지 밝혔는가.
- AI스러운 문체 없이 가독성 있게 쓰였는가.
