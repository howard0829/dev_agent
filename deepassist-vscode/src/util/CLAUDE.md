# 공용 유틸 (`deepassist-vscode/src/util/`)

> 스코프: `identity.ts` · `http-dispatcher.ts` · `credential-store.ts` · `effective-settings.ts` · `workspace-metadata.ts` · `tool-result-cap.ts` · `pasted-images.ts` · `image-sniff.ts`.
> 서버와 한 세트인 값 · 기능 전체의 계약은 부모 [`CLAUDE.md`](../../CLAUDE.md)의 같은 이름 절에 있고, 여기는 이 파일들 안에서 되돌리면 안 되는 것만 둔다.
> 이유의 상세는 각 파일 머리말 · JSDoc, 경위는 [`memory/trouble_shootings/vscode-client.md`](../../../memory/trouble_shootings/vscode-client.md).
> 하위 프로세스는 `executor/shell-detector.spawnCapture()`로 띄운다(동기 spawn 금지 — 직접 비동기 호출은 `http-dispatcher.loadSystemCAs()`의 `cp.execFile` 하나).

## `identity.ts` — 부모 "신원은 클라가 만들고"

- **실패 사유(헤더 `-identity-detail`)를 빼지 않는다.** `status`는 부류, `detail`이 갈래다(`http-401 direct @<url>` · `timeout curl:exit-28 …` · 응답 `data`의 키 목록). 길이 상한 `MAX_DETAIL_LEN`(120)은 서버와 한 세트이고 자를 때 `…`를 붙인다.
- **신원 구조체에 필드를 더하면 `usableCacheEntry`의 필수 필드 목록에도 더한다**(구버전 캐시가 새 필드만 조용히 미보고로 만든다). 캐시 키를 올려 때우지 않는다.
- **캐시는 성공 12시간 / 실패 10분 — 같은 값으로 되돌리지 않는다**(URL 오타를 고쳐도 조회가 안 나간다). `no-url`과 **IP는 캐시하지 않고**, 실패를 캐시로 답하면 로그에 남긴다.
- **내부 IP는 인터페이스 목록에서 고르지 않는다.** `probeLocalIp`가 서버 호스트로 UDP `connect`해 출발지 주소를 얻는다 — 호출부가 `wsUrl`을 넘겨야 한다(빼면 조용히 폴백).
  폴백의 `family`는 숫자 4/6과 문자열을 둘 다 받고 APIPA(169.254.x)는 뺀다.
- **전송 단계 실패에만 OS `curl`로 한 번 더 시도한다**(`fetchViaCurl` — HTTP 상태 · JSON 아닌 본문은 서버가 준 답이다). `--noproxy *` · **`-k` 금지** · 인자 배열(셸 금지).
  우회이므로 **성공해도 남긴다**(`status: ok` + `detail: 'via-curl'`).
- 조회는 `getDirectDispatcher()`로 나간다(프록시를 타지 않는다). ⚠ **로그에 프록시 주소 원문을 싣지 않는다 — 출처만**(자격증명). 고정: `test/identity.test.js`.

## `http-dispatcher.ts` — 부모 "egress HTTP는 한 곳에서"

- CA 조립(`buildConnectOptions`)은 여기 한 곳이다. undici의 `connect.ca`는 기본 저장소를 **대체**하므로 직접 연결에도 사내 CA를 싣는다. `getDirectDispatcher`는 `http:`면 조립하지 않는다(`getProxyDispatcher`는 스킴과 무관하게 조립한다).
- **`undefined`를 돌려주지 않는다**(`http:`도 빈 `Agent` — 남의 확장이 깐 전역 dispatcher를 타지 않게). **못 만들면 던진다** — `catch`로 낮추면 프록시를 타야 할 요청이
  전역 dispatcher로 직접 나간다. 쓸 수 없는 프록시 주소(스킴 없음 · `socks5://`)는 고쳐 쓰지 않고 오류로 올린다(메시지에는 출처만 — 주소 원문에는 자격증명이 있을 수 있다).
- **프록시 선택은 대상 스킴을 따른다**(`resolveProxy(targetUrl)` SSOT). 대문자 `HTTP_PROXY`도 계속 받는다. 결과의 `source`(프록시를 탔는가)를 지우지 않는다.
- **`NO_PROXY` 판정에는 대상 URL이 필요하다**(`getProxyDispatcher(targetUrl)` — 안 넘기면 우회가 조용히 꺼진다). 판정부는 순수 함수 `bypassesProxy`다. 규칙을 넓히지 않는다
  (과잉 우회는 정책 누출). CIDR은 지원하지 않는다.
- **dispatcher 획득을 요청 타임아웃 안에 두지 않는다**(세션 첫 호출은 OS 인증서 저장소를 훑는다 — 상한 8초). 타이머는 dispatcher를 받은 **뒤에**, `AbortController` · `tool_cancel` 배선은 앞에.
  상한을 올리는 것은 완화다.
- 세션 캐시 `_caBundle`은 **모듈 레벨**이 의도다. 인증서 열거 프로세스는 비동기로만 띄운다(PEM 파일 읽기는 `readFileSync`).
- 고정: `test/http-dispatcher.test.js`. 설계: [`docs/design/web-search-tls-ca.html`](../../../docs/design/web-search-tls-ca.html).

## `credential-store.ts` · `effective-settings.ts` — 부모 "API Key는 `settings.json`에 쓰지 않는다"

- **자격증명 저장 · 읽기 실패를 삼키지 않는다.** `readMap()`은 **실패**와 **정말 비었음**을 구분한다(`ReadResult` — 합치면 `secrets.onDidChange`가 방금 저장한 키를 지운다).
- 키는 프로바이더별이다(`get(provider)`). `all()`을 읽는 곳은 둘이다 — `ragApiKey`(RAG 키 선택)와 설정 패널 `_sendInit`(`apiKeys`). 그 밖에서는 `get(provider)`만 쓴다.
- 동기 `get()`을 위한 메모리 캐시가 있다 — `activate`의 `await credentials.load()`는 webview 등록 · 마이그레이션보다 먼저. 다른 창의 변경은 `secrets.onDidChange`로 반영한다.
- `EffectiveSettings`는 `WSClient`와 `SettingsViewProvider`가 **같은 인스턴스**를 공유한다. 쓰기에 성공하면 오버레이를 즉시 버리고, 쓰기 실패 알림은 그대로 띄운다.

## `workspace-metadata.ts` — 환경은 실측해서 보고한다

- 셸은 `executor/shell-detector.ts`가 SSOT다(다시 감지하지 않는다). **실측은 실행해 보는 것이다** — 경로 존재가 아니라 `--version` 성공(Store 스텁 `python.exe`).
- **못 찾은 항목은 키를 비운다. 전체가 비어도 `null`이 아니라 `{}`다** — `{}`(셋 다 못 잡음)와 `null`(실측 수단 없음: cmd 폴백 · 프로브 실패)을 서버 `env_notes.interpreter_note`가
  갈라 읽는다. 합치면 안내가 통째로 사라진다.
- **세션 1회 캐시** + in-flight 중복 방지 + 타임아웃(재연결과 첫 Bash 호출은 겹친다).
- 호출부(`onConnectionChange` 콜백)를 async로 만들지 않는다 — 콜백 안의 비동기 IIFE에서 빌드하고 전송 전 `isConnected`를 다시 본다.

## `tool-result-cap.ts` — 부모 "도구 결과에는 바이트 상한이 있다"

`TOOL_RESULT_MAX_BYTES`(4MiB)는 서버 `config.WS_MAX_SIZE`(16MiB)의 1/4이다(JSON 이스케이프로 최대 2배). 자르면 잘렸다는 사실과 다음 수(범위 인자)를 본문에 적는다. 고정: `test/tool-result-cap.test.js`.

## `pasted-images.ts` · `image-sniff.ts` — 부모 "이미지 첨부"

- 저장은 `globalStorageUri/pasted-images/<uuid>.<ext>`뿐이다. 저장 전에 **바이트로 형식을 다시 본다**(`sniffImage` — webview가 말한 형식을 믿지 않는다). 지울 때는 그 폴더 바로 아래의 uuid 이름 파일만.
- `sniffImage`는 서버 `_sniff_image`와, `visionAllowed`는 서버 `vision_allowed`와 한 쌍이다(`*` = 전체). 광고 해석은 `parseImageSupport`.
- 고정: `test/pasted-images.test.js` · `test/image-sniff.test.js`.
