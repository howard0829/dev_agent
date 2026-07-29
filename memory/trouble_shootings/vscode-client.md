# 트러블슈팅 — vscode-client

> 도메인: `deepassist-vscode/` — connection·executor·providers·webview (클라 도구 native 실행).
> 작성법·양식은 [README](README.md). 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-07-29 | `tool_cancel` 수신 → 실행 중단 배선 (본문: [orchestration.md](orchestration.md#백그라운드-서브에이전트-오인--위임-왕복-강제-취소cancellederror)) | 해결·`0.1.6` |
| 2026-07-28 | [사내 SSL 인터셉션에서 웹서칭 TLS 검증 실패 (undici 시스템 CA 미참조)](#사내-ssl-인터셉션에서-웹서칭-tls-검증-실패-undici-시스템-ca-미참조) | 해결·커밋 `0.1.5` |
| 2026-07-28 | [undici 번들 시 Node 20 버전 충돌](#undici-번들-시-node-20-버전-충돌) | 해결 — `^6`로 고정 |

---

> **2026-07-29 교차 메모 (`0.1.6`)** — 서버가 위임 왕복을 포기하면 `tool_cancel`을 보낸다.
> `ToolExecutor._inflight`(id→`AbortController`) + `cancel(id)`가 이를 받아 **Bash는 SIGKILL,
> WebSearch/WebFetch는 fetch abort**로 중단한다(즉답 도구는 중단 의미가 없어 제외). 중요한 계약:
> **취소돼도 `tool_result`는 그대로 보낸다** — 서버가 부수효과(수정 파일·diff)만 흡수하기 때문.
> 통지가 없던 시절엔 아무도 읽지 않을 빌드를 사용자 PC가 끝까지 돌렸다.

---

## 사내 SSL 인터셉션에서 웹서칭 TLS 검증 실패 (undici 시스템 CA 미참조)
- **날짜** 2026-07-28 · **클라 version** `0.1.4 → 0.1.5` · **설계안** `docs/design/web-search-tls-ca.html`

### 증상
사내 보안 프록시(SSL 가로채기) 환경에서 `web_search`/`web_fetch`가 100%
`❌ 요청 실패: unable to verify the first certificate`로 실패. 같은 PC의 OS `curl`은 `HTTP 200`인데
확장 내부 HTTP 클라이언트만 실패했다.

### 원인
undici(`fetch`)는 **OS 시스템 인증서 저장소를 보지 않고 내장 Mozilla CA 번들만** 신뢰한다. 사내
프록시가 외부 인증서를 **사내 루트 CA로 재서명(인터셉션)**하는데, 그 사내 CA는 Windows 저장소엔
등록돼 있지만 undici는 모른다 → 검증 실패. `curl`(schannel)은 시스템 저장소를 써서 통과했다.
**`NODE_EXTRA_CA_CERTS`는 Node 내장 `https`에만 적용되고 undici `fetch`엔 무효**라 환경변수로도 못 푼다.

### 해결
특정 회사 CA를 **하드코딩하지 않고**, 신뢰할 CA를 런타임에 병합해 undici Agent에 주입
(`tool-executor.ts`):
- `_buildCaBundle()`(세션 1회 캐시) = **① `tls.rootCertificates`(공인 루트) + ② OS 시스템 저장소
  자동 추출 + ③ `NODE_EXTRA_CA_CERTS` 파일 + ④ `deepassist.tls.caFile`/`caPem` 설정** 병합·dedup.
- `_loadSystemCAs()`: Windows=PowerShell(`Cert:\LocalMachine|CurrentUser\Root·CA`), macOS=`security
  find-certificate`, Linux=`/etc/ssl/certs/ca-certificates.crt`. `execFileSync` 직접(멀티 OS 안전).
- `_getProxyDispatcher()`: 프록시 있으면 `ProxyAgent({uri, requestTls, proxyTls})`, 없으면
  `Agent({connect:{ca}})`. **프록시가 없어도(투명 인터셉션 포함) 항상 CA를 실어 반환**.
- 설정 3종(`deepassist.tls.caFile`·`caPem`·`rejectUnauthorized`) 추가. VSCode `http.proxyStrictSSL`도 존중.
- TLS 오류(`CERT_*`/`UNABLE_TO_VERIFY_*`) 감지 시 "사내 CA를 `deepassist.tls.caFile`에 지정" 안내 메시지.

### 교훈 (재발 방지)
- **undici(`fetch`)는 시스템 CA도 `NODE_EXTRA_CA_CERTS`도 안 본다** — 사내 인터셉션 대응은
  `Agent({connect:{ca}})`로 **명시 주입**이 유일한 길. (Node 22.15+ `--use-system-ca` 전까지)
- **`connect.ca`는 기본 저장소를 '대체'(replace)한다** — 반드시 `tls.rootCertificates`와 **병합**해야
  프록시 미경유 공인 사이트가 안 깨진다(실측: 병합 300개 주입해도 공개 사이트 200 OK).
- **`ProxyAgent`는 단일 옵션 객체만** 받는다(`new ProxyAgent(uri, opts)` 2-arg는 타입 에러) —
  origin TLS는 `requestTls`, 프록시 TLS는 `proxyTls` 필드로 CA를 전달.
- 시스템 CA 추출은 프로세스 spawn이라 **세션 1회 캐시**(요청마다 실행 금지) + 타임아웃 + graceful.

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
