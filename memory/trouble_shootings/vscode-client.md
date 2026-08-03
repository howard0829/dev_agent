# 트러블슈팅 — vscode-client

> 도메인: `deepassist-vscode/` — connection·executor·providers·webview (클라 도구 native 실행).
> 작성법·양식은 [README](README.md). 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-08-03 | [엔드포인트 폐기 후 3중 퇴보 — 초기값 혼선·프로바이더 무시·키 미검증](#엔드포인트-폐기-후-3중-퇴보--초기값-혼선프로바이더-무시키-미검증) | 해결·`0.1.19` |
| 2026-08-03 | [설정 패널 입력값이 프로바이더 공용 — OpenAI 주소로 vLLM 테스트가 나가 401](#설정-패널-입력값이-프로바이더-공용--openai-주소로-vllm-테스트가-나가-401) | 해결·`0.1.16` |
| 2026-07-30 | [서버 재시작 후 "연결됨"인데 쿼리가 안 나감 — 재연결 상태머신 붕괴](#서버-재시작-후-연결됨인데-쿼리가-안-나감--재연결-상태머신-붕괴) | 해결·`0.1.9` |
| 2026-07-29 | `tool_cancel` 수신 → 실행 중단 배선 (본문: [orchestration.md](orchestration.md#백그라운드-서브에이전트-오인--위임-왕복-강제-취소cancellederror)) | 해결·`0.1.6` |
| 2026-07-28 | [사내 SSL 인터셉션에서 웹서칭 TLS 검증 실패 (undici 시스템 CA 미참조)](#사내-ssl-인터셉션에서-웹서칭-tls-검증-실패-undici-시스템-ca-미참조) | 해결·커밋 `0.1.5` |
| 2026-07-28 | [undici 번들 시 Node 20 버전 충돌](#undici-번들-시-node-20-버전-충돌) | 해결 — `^6`로 고정 |

---

## 엔드포인트 폐기 후 3중 퇴보 — 초기값 혼선·프로바이더 무시·키 미검증
- **날짜** 2026-08-03 · **기준 커밋** `f1d095d` · **버전** `0.1.19`

### 증상 (사용자 신고 3건)
1. OpenAI를 골랐는데 모델 초기값이 `minimax-m2.5`(vLLM 것). `.env OPENAI_MODEL`이 무시됐다.
2. **OpenAI에서 vLLM 모델이, vLLM에서 OpenAI 모델이 그대로 동작**했다. 이전 커밋에서는
   각자의 모델만 됐다.
3. **잘못된 API Key로도 연결 테스트가 통과**했다. 이전 커밋에서는 401이 났다.

### 원인 — 하나의 뿌리, 세 갈래
프로바이더 엔드포인트(`VLLM_BASE_URL`·`OPENAI_BASE_URL`)를 폐기하면서, **그것이 암묵적으로
제공하던 두 기능을 대체하지 않았다**: ⓐ 모델 범위 제한(그 엔드포인트의 목록만 보였다)
ⓑ 사용자 키 검증(그 엔드포인트에 사용자 키로 붙었다).

1. **초기값** — `settings-view._sendInit`에 `saved.model || cfg.get('model')` 폴백을 넣었다.
   "구버전에서 올라온 첫 실행은 이어받자"는 편의였는데, flat 키는 **프로바이더 구분이 없다.**
   보관소가 비면 어느 프로바이더를 열든 옛 공용값이 떴다. 프로바이더 전환 경로에는 이 폴백이
   없어 **패널 최초 열기에서만** 재현됐다.
2. **프로바이더 무시** — 실행은 LiteLLM이 `model_name`만 보고 라우팅한다. 소속 검증이
   어디에도 없었다. 게다가 `group_by_provider`는 **접두사 없는 이름을 모든 그룹에 넣는다**
   (ADR-0004 §1 "명명 규칙 미강제"). 운영 중인 이름이 `minimax-m2.5`·`glm-5.2`로 접두사가
   없어 서버는 소속을 **알 방법이 없었다**.
3. **키 미검증** — 연결 테스트가 LiteLLM 목록 조회뿐이고 그 요청은 **프록시 키**로 인증한다.
   사용자 키는 경로에 등장조차 하지 않으니 틀려도 통과한다. 직전에 "버튼이 둘이라 무겁다"는
   이유로 1토큰 생성을 지운 것의 직접적 결과다 — **"무료 확인"은 확인이 아니었다.**

### 해결
1. flat 키 폴백 삭제. 보관소가 비면 빈 문자열 → webview가 `ui_meta.default_model`
   (= 그 프로바이더의 `.env`)로 채운다.
2. `litellm_gateway.belongs_to_provider()`(접두사 판정) + `llm.check_model_ownership()`.
   **연결 테스트와 실행이 같은 함수를 쓴다** — 한쪽만 두면 "테스트는 막는데 실행은 통과"가
   된다. 접두사가 없으면 분류 불가로 통과시키므로, `.env.sample`·README·ADR에
   **`vllm/`·`openai/` 접두사를 요구사항으로 명시**했다.
3. 연결 테스트를 **1토큰 생성**으로 되살렸다(버튼은 하나 유지). 3단 구성:
   소속 → 등록 여부 → 실제 생성. 헤더는 `build_gateway_headers()`로 실행과 동일.

### 검증
- 82 passed. 신규: 생성이 실제로 호출되는지 · 401을 실패로 보고하는지 ·
  소속 위반을 **연결 테스트와 `_resolve_target` 양쪽**이 거부하는지 · 접두사 없는 이름은 통과.
- **음성 대조**: 회귀 커밋(`f1d095d`)에 같은 테스트 → **2 실패**(새 계약을 기술한 것만).
- tsc · node --check · production 번들 · py_compile · bash -n 통과.

### 교훈
- **무언가를 없앨 때는 그것이 "부수적으로" 하던 일을 목록으로 적어야 한다.** 엔드포인트를
  없앤 결정 자체는 옳았지만, 그것이 떠받치던 모델 범위 제한과 키 검증이 함께 사라졌고
  둘 다 사용자가 발견했다.
- **"무료 확인"은 확인이 아니다.** 자격증명을 검증하는 유일한 방법은 그 자격증명으로 실제
  요청을 보내는 것이다. 비용을 아끼려고 우회하면 통과의 의미가 사라진다.
- **관용적 기본값(접두사 없으면 모든 그룹)이 사고를 만든다.** 규칙을 강제하지 않기로 했으면
  최소한 그 상태에서 무엇이 불가능해지는지를 문서와 기본값에 적어야 한다.
- 편의 폴백은 **분리하려는 축을 다시 합치지 않는지** 확인할 것. 이번 폴백은 프로바이더별
  분리를 하자마자 그 분리를 무효화했다.

## 설정 패널 입력값이 프로바이더 공용 — OpenAI 주소로 vLLM 테스트가 나가 401
- **날짜** 2026-08-03 · **기준 커밋** `d549f9f` · **버전** `0.1.16`

### 증상
설정 패널에서 vLLM 연결 테스트를 누르면 401이 떴다. **vLLM은 키 없이 띄운 상태였다.**

```
vLLM 연결 실패: HTTP 401: {"error":{"message":"Missing credentials: no Bearer token found",
                          "type":"token_not_found_in_request","param":"key","code":"401"}}
```

### 원인
그 401은 **vLLM이 낸 것이 아니다.** 요청이 vLLM에 가지 않았다.

설정 패널의 Base URL·모델·API Key가 **프로바이더 공용**이었다 — 저장소가
`gtas.baseUrl`·`gtas.model` 각각 하나, 키체인 시크릿도 `deepassist.apiKey` 하나. 그래서
프로바이더를 바꿔도 직전 값이 그대로 남았고, OpenAI용으로 넣은 주소(LiteLLM 앞단)가
vLLM 연결 테스트에 그대로 쓰여 **그 앞단이 Bearer 토큰을 요구해** 401이 났다.
`webview/settings/main.js`의 `onProviderChange()`가 `currentConfig.baseUrl || default_url`로
채우는데, 공용 값이 비어 있지 않으니 `.env`의 `VLLM_BASE_URL`은 영영 쓰이지 않았다.

`settings-view.ts`에는 "전환 시 model·baseUrl을 빈값으로 민다"는 **회피**가 있었지만, 그건
같은 세션에서 되돌아올 때마다 다시 입력하게 만들 뿐 근본(저장이 공용인 것)을 두지 않았다.

### 해결
1. **저장을 프로바이더별로 나눈다**(근본) — URL·모델은 `globalState`의
   `deepassist.providerSettings`(`{provider: {baseUrl, model}}`), 키는 키체인 슬롯
   `deepassist.apiKey.<provider>`. flat 키(`gtas.baseUrl`·`gtas.model`)는 **활성 프로바이더의
   사본**으로만 유지한다 — `ws-client`가 매 `user_message`에 그것을 읽어 보내기 때문.
   전환 시엔 비우는 대신 **그 프로바이더의 저장값을 꺼내 복원**한다.
2. **vLLM 주소는 서버가 정한다** — `VllmProvider.capabilities.editable_base_url=False`.
   패널에서 입력란이 사라지고(capabilities 기반 렌더링), `.env VLLM_BASE_URL`이 유일한 출처.
3. **서버가 강제한다** — `LLMProvider.resolve()`가 `editable_base_url=False`면 클라 URL을
   **무시**한다. UI만 숨기면 구버전 vsix가 보내는 `vllm_url`이 그대로 먹힌다.

### 검증
- `tests/test_llm_registry.py::test_vllm_base_url_ignores_client_and_uses_env` 신설
  (사고 형태 `{"vllm_url": "https://api.openai.com/v1"}` 포함) · capabilities·registry 테스트 갱신.
- **음성 대조**: `git worktree`로 뽑은 수정 전 코드에 같은 테스트 → **3 실패**(새 계약을
  기술한 것만 정확히 실패) → 판별력 확인. 수정 후 전체 **92 passed**.
- `npm run check-types` 통과 · esbuild 번들 성공.
- 미검증(§11): 실제 VSCode에서의 전환 UX(프로바이더를 오가며 값이 각각 보존되는지)는
  vsix 설치 후 확인이 필요하다.

### 후속 (2026-08-03, `0.1.17`)
근본 질문 하나가 남아 있었다 — **"그 URL이 실행에 쓰이기는 하는가?"** 답은 아니오였다.
실행 env에는 `ANTHROPIC_BASE_URL`(LiteLLM)만 들어가고 `VLLM_BASE_URL`·`OPENAI_BASE_URL`은
**연결 테스트에서만** 쓰였다. 즉 테스트와 실행이 서로 다른 곳을 보고 있었고, 그래서
"테스트는 실패하는데 실행은 정상"(이번 사고)도 그 반대도 가능했다.
→ 두 변수를 **폐기**하고 조회·연결 테스트를 LiteLLM으로 옮겼다(ADR-0004 §3 / Phase 2).
설정 패널의 Base URL 입력란도 사라졌다. 자세한 내용은 ADR-0004의 구현 상태 절.

그 뒤 같은 질문("에이전트와 연결 테스트가 같은 백엔드로 가는가")을 한 겹 더 파고들어
**남은 분기 하나**를 더 찾았다 — 모델 조회는 인증 모드와 무관하게 `Authorization`을 썼고
byok 실행은 `x-litellm-api-key`로 나갔다. 주소는 같아졌지만 **자격증명이 달랐다.** 한쪽만
통과하는 LiteLLM 구성에서는 여전히 "연결 테스트는 되는데 실행은 안 된다"가 된다.
→ `llm/env.build_proxy_headers()`를 프록시 인증의 SSOT로 만들고 조회·실행이 모두 거기서
파생하게 했다. 이제 **주소·모델/키·프록시 인증** 셋 다 한 곳에서 나온다.

### 교훈
- **"공유 저장 + 전환 시 초기화"는 회피다.** 값이 프로바이더마다 다른 것이 정상이면
  **저장을 나눠야** 한다. 초기화는 증상만 지우고 사용자에게 재입력을 떠넘긴다.
- **UI를 숨기는 것은 계약이 아니다.** 구버전 클라이언트는 계속 그 필드를 보낸다 —
  서버가 무시해야 계약이 된다(capabilities를 UI와 `resolve()` 양쪽의 단일 근거로).
- **에러 본문의 형식이 출처를 알려준다.** `token_not_found_in_request`는 vLLM의 어휘가
  아니었다. "그 오류를 낼 수 있는 주체가 누구인가"를 먼저 물었으면 더 빨랐다.
- 연결 테스트 실패 메시지에 **어느 URL을 찔렀는지가 없었다** — 이번 진단이 느려진 직접
  원인이다. 후속 폐기로 "찌를 수 있는 URL"이 하나가 되어 문제 자체가 사라졌다.
- **"이 값이 실제로 쓰이는가"를 먼저 물어야 한다.** 값이 공유돼서 생긴 버그로 보였지만,
  진짜 문제는 **그 값이 실행에 쓰이지 않는데도 테스트만 그것을 보고 있었다**는 것이었다.
  프로바이더별 분리(1차 수정)는 필요했지만 그것만으로는 오탐의 뿌리가 남았다.

> **2026-07-29 교차 메모 (`0.1.6`)** — 서버가 위임 왕복을 포기하면 `tool_cancel`을 보낸다.
> `ToolExecutor._inflight`(id→`AbortController`) + `cancel(id)`가 이를 받아 **Bash는 SIGKILL,
> WebSearch/WebFetch는 fetch abort**로 중단한다(즉답 도구는 중단 의미가 없어 제외). 중요한 계약:
> **취소돼도 `tool_result`는 그대로 보낸다** — 서버가 부수효과(수정 파일·diff)만 흡수하기 때문.
> 통지가 없던 시절엔 아무도 읽지 않을 빌드를 사용자 PC가 끝까지 돌렸다.

---

## 서버 재시작 후 "연결됨"인데 쿼리가 안 나감 — 재연결 상태머신 붕괴
- **날짜** 2026-07-30 · **기준 버전** `0.1.8` → **해결 `0.1.9`**(커밋 `56646e5`) · 파일 `src/connection/ws-client.ts` · `webview/chat/main.js`
- **상세 보고서** `docs/rev_history/2026-07-30_reconnect-state-machine.html`

### 증상
클라이언트를 켜 둔 채 **서버를 재시작**하면, 상태바는 "연결됨"으로 돌아오는데 쿼리가 동작하지
않는다. **"재연결"을 몇 번 누르면** 정상으로 돌아온다 — 이 "몇 번"이라는 비결정성이 단서였다.

### 재현 (실측)
실제 `ws-client.ts`를 esbuild로 번들해 진짜 WS 서버에 붙이고 서버를 죽였다 살리는 하네스
(`scratchpad/reconn/`). 다운 6초, 각 5~8회 시행:

| 다운 중 "재연결" 클릭 | 수정 전 | 수정 후 |
|---|---|---|
| 0회 (자동만) | 정상 8/8 | 정상 5/5 |
| 1회 | **불량 5/5** (복구 실패·쿼리 미도달 5/5) | 정상 5/5 |
| 2회 | 정상 5/5 (타이밍 운) | 정상 5/5 |
| 3회 | **불량 5/5** (동시 소켓 2개) | 정상 5/5 |
| 4회 | **불량** (동시 소켓 **3개**) | 정상 5/5 |

**클릭이 곧 파괴 요인**이었다. 사용자는 운 좋게 일관된 상태에 안착할 때까지 누르고 있었던 것.

### 원인 (5개, 전부 클라이언트)
1. **[R1] 재연결 타이머 핸들 덮어쓰기** — `scheduleReconnect()`가 기존 타이머를 지우지 않고
   `this.reconnectTimer`를 덮어썼다. 이전 타이머는 **핸들을 잃고도 살아남아** `clearTimeout`으로
   취소 불가. 재연결 체인이 병렬 증식 → `reconnectAttempts`가 배로 올라 백오프가 30s→60s 폴링까지
   폭주하고, 동시에 여러 소켓이 열렸다.
2. **[R2] 소켓 콜백에 정체성 검사 없음 (핵심)** — `onclose`가 **자기 소켓이 아니라 클라이언트
   인스턴스**를 건드렸다. 버려진 소켓이 뒤늦게 닫히면 살아 있는 최신 연결을 `connected=false`로
   뒤집고 ping을 끄고 또 재연결을 걸었다. 실측 로그에서 소켓 #7이 닫히자 #8·#9가 열려 있는데도
   클라가 "끊김"으로 전환하는 것을 확인.
3. **[R3] `connect()` 동시 호출 가드 없음** — `this.ws = new WebSocket(...)`이 이전 소켓을 **닫지 않고**
   덮어썼다. 버려진 소켓은 서버에서 살아 있는 `Session`으로 남아 세션이 2~3개 중복 생성됐다.
4. **[R4] ping 응답을 확인하지 않음** — 30초마다 `ping`을 보내고 서버는 `PONG`으로 답하는데
   (`handler.py`), 클라는 **받았는지 보지 않았다.** half-open이면 상태바는 영구히 "연결됨"인데
   `send()`는 조용히 유실된다.
5. **[R5] 턴 도중 서버 재시작 시 입력창 영구 잠김 (별개 결함)** — 전송 시 `input.disabled = true` +
   전송버튼 숨김을 되돌리는 곳이 **`agent_complete`와 새로고침 둘뿐**이었다. 서버가 턴 도중
   재시작되면 `agent_complete`는 영원히 오지 않고 `connection_state`·`session_init` 어느 쪽도
   복구하지 않아, **재연결을 아무리 눌러도 안 풀리고 새로고침만이 해법**이었다.

### 해결
- **[R1]** `clearReconnectTimer()` 신설, `scheduleReconnect()` 진입 시 무조건 호출 + 타이머 발화 시 핸들 null.
- **[R2]** 소켓을 지역 `const sock`으로 잡고 모든 콜백 첫 줄에 `if (this.ws !== sock) return;`.
  대체된 시도는 `reject`로 프라미스를 반드시 정리(안 하면 `connectPromise`가 영구히 남아 이후
  `connect()`가 전부 무응답).
- **[R3]** `connectPromise`로 in-flight 시도 단일화 + `closeSocket()`(먼저 `this.ws=null` → `close()` →
  `terminate()`)를 `_connect`·`manualReconnect`·`disconnect` 공통 경로로.
- **[R4]** `lastPongAt` 기록(모든 수신을 생존 신호로 인정), 2주기+5s 무응답 시 강제 파기 후 재연결.
- **[R5]** `restoreIdleState()`로 실행상태 복구를 일원화하고 **`handleSessionInit`에서도 호출**.
  새 `session_init` = 새 세션 = 이전 턴 소멸 확정이므로 안전하고 멱등.

### 검증
위 표(수정 후 전 시나리오 정상, 최대 동시 소켓 1) + **음성 대조**: 같은 테스트를 구버전
번들·구버전 `main.js`에 돌려 R4·R5 모두 "불량"이 나오는 것을 확인(테스트가 실제로 판별함).

### 교훈 (재발 방지)
- **소켓/커넥션 콜백은 반드시 "내가 아직 현역인가"를 먼저 물어야 한다.** 콜백이 공유 인스턴스
  상태를 직접 쓰면, 버려진 연결 하나가 살아 있는 연결을 죽인다. 재연결이 있는 모든 전송 계층의 기본기.
- **취소 가능한 타이머는 핸들을 덮어쓰지 마라** — 덮어쓰는 순간 이전 타이머는 영원히 취소 불가가
  되고, "재시도"가 "재시도 폭주"로 바뀐다.
- **heartbeat는 보내는 쪽이 아니라 받는 쪽을 확인해야 의미가 있다.** ping만 보내는 코드는
  연결 감시가 아니라 연결 감시의 흉내다.
- **UI의 "실행 중" 상태를 푸는 경로는 정상 종료 하나로 두지 마라.** 서버가 사라지면 그 경로는
  영원히 오지 않는다. 종료가 **확정되는 모든 시점**(새 세션 수립 포함)에서 멱등하게 풀 것.
- **비결정적 증상("몇 번 누르면 됨")은 경합의 지문이다.** 한 번 재현해 보고 넘기지 말고
  **시행을 반복해 불량률을 재라** — 5/5·0/5가 갈리는 지점이 곧 원인 위치였다.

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
