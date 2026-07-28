# memory — 구조 설명 가이드 + 이슈/개선 기록

## 📘 구조 설명 가이드 (살아있는 문서)

- **[onboarding.html](onboarding.html)** — 프로젝트 전체 구조를 설명하는 개발자용 가이드 문서. 전체 구조·개발 환경·최초
  query부터 출력까지의 처리 다이어그램·계약·제약을 담는다. **의미있는 변경이 생길 때마다**
  문서 내 "§11 유지보수 규칙"에 따라 해당 섹션 + 상단 변경 이력을 갱신한다.

## 이슈/개선 기록 → [`trouble_shootings/`](trouble_shootings/)

프로젝트에서 만난 문제·원인·해결·교훈은 **도메인별 누적 로그**로 관리한다. `CLAUDE.md`를 분할한
기준(= [`docs/module-map.md`](../docs/module-map.md)의 6개 논리 도메인)을 그대로 따르며, 문제가 난
코드가 속한 도메인 파일에 기록한다. 상세 변경 보고서는 `docs/rev_history/`, 여기는 요약+교훈만.

- 진입점·작성법: **[`trouble_shootings/README.md`](trouble_shootings/README.md)**
- 도메인 파일: `ws-transport` · `orchestration` · `tools` · `rag` · `vscode-client` · `core-infra`

> 이전의 단일 `YYYY-MM-DD_슬러그.md`(예: WS 위임 브리지 관측성)는 해당 도메인 파일
> ([`trouble_shootings/ws-transport.md`](trouble_shootings/ws-transport.md))로 이관됐다.
