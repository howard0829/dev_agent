# 트러블슈팅 — vscode-client

> 도메인: `deepassist-vscode/` — connection·executor·providers·webview (클라 도구 native 실행).
> 작성법·양식은 [README](README.md). 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-07-28 | [undici 번들 시 Node 20 버전 충돌](#undici-번들-시-node-20-버전-충돌) | 해결 — `^6`로 고정 |

---

## undici 번들 시 Node 20 버전 충돌
- **날짜** 2026-07-28 · **기준 커밋** `5707da5`(웹서칭 도구) · **상세 보고서** `docs/rev_history/2026-07-28_web-search-tools.html`

### 증상
웹 도구(`web_fetch`)의 사내 프록시 지원을 위해 `undici.ProxyAgent`를 esbuild로 번들했더니,
**번들은 되지만 런타임에 크래시**: `TypeError: webidl.util.markAsUncloneable is not a function`
(모듈 로드 시점, `CacheStorage` 초기화 중).

### 원인
`undici@8`은 Node 21+의 내부 `webidl` API를 참조한다. 확장의 빌드/런타임은 **Node 20.19**
(`engines.vscode ^1.85` · `@vscode/vsce` 요구)라 그 심볼이 없어 로드 즉시 폭발. Node 20의 전역
`fetch`는 이미 내부 undici지만, **외부 패키지로 다른 메이저를 얹으면 내부 API 기대가 어긋난다.**

### 해결
- `undici`를 **`^6.21.0`으로 고정**(Node 20.19 호환. 6.28.0 번들·실행 실측 OK).
- 전역 `fetch` 대신 **undici가 제공하는 `fetch`**를 임포트해 사용 — 외부 undici의 `ProxyAgent`
  dispatcher가 전역 fetch의 **내부** `Dispatcher`와 `instanceof` 불일치하는 문제를 함께 회피.

### 교훈 (재발 방지)
- **Node 내장 모듈(undici 등)을 외부 패키지로 다시 얹을 땐 Node 메이저 호환을 먼저 확인**하고,
  `node esbuild.js --production` 후 **`node dist/extension.js` 로드 스모크**로 런타임까지 검증한다
  — **번들 성공 ≠ 실행 성공**(이 건이 정확히 그 함정이었다).
- `dispatcher`/`Agent`를 넘기는 fetch는 **같은 undici 인스턴스의 fetch**와 짝지어야 타입이 맞는다.
- 확장 의존성 추가는 `package.json` version 상향(재설치를 업데이트로 인식) + `build_client.sh`
  재빌드 + Reload Window가 **한 세트**(루트 CLAUDE.md 클라 빌드 규칙).
