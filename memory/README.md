# memory — 구조 설명 가이드 + 이슈/개선 기록

## 📘 구조 설명 가이드 (살아 있는 문서)

- **[onboarding.html](onboarding.html)** — 개발자용 전체 구조 요약이다. 구조·개발 환경·query 하나의 처리 흐름(다이어그램)·계약·제약을
  담고, 메커니즘의 상세는 `docs/concepts/`·`docs/reading/`·`docs/observability/`로 링크한다. 의미 있는 변경이 생기면 문서 안
  "§11 유지보수 규칙"에 따라 해당 절과 §12 변경 이력을 갱신한다.

## 이슈/개선 기록 → [`trouble_shootings/`](trouble_shootings/)

문제·원인·해결·교훈은 **도메인별 누적 로그**로 관리한다. 도메인은 `CLAUDE.md`를 나눈 기준인
[`docs/module-map.md`](../docs/module-map.md)의 6개 논리 도메인을 따르며, 문제가 난 코드가 속한 도메인 파일에 기록한다.
상세 변경 보고서는 `docs/rev_history/`에 두고, 여기에는 요약과 교훈만 둔다.

- 진입점·작성법: **[`trouble_shootings/README.md`](trouble_shootings/README.md)**
- 도메인 파일: `ws-transport` · `orchestration` · `tools` · `rag` · `vscode-client` · `core-infra`

> 예전의 단일 `YYYY-MM-DD_슬러그.md` 기록(예: WS 위임 브리지 관측성)은 해당 도메인 파일
> ([`trouble_shootings/ws-transport.md`](trouble_shootings/ws-transport.md))로 옮겼다.
