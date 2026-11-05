# 로그인(신원 관리)과 사용 통계 — 조사 결과 및 설계 권고

> 상태: **조사 완료 · 미구현** (예외: §2.2(a)의 "accept 후 close(4401)" 거절 경로는 2026-09-28 **사번 게이트**로
> 구현됨 — `DEEPASSIST_REQUIRE_IDENTITY`. 토큰 인증 자체는 여전히 미구현). 이 문서는 구현 계약이 아니라 **의사결정 근거**다.
> 실제 구현 시 `architecture.md`의 해당 절을 신설하고, 루트 `CLAUDE.md`의 확산(ripple) 표를 갱신할 것.
> 조사 시점: 2026-07-29.
>
> **왜 이걸 지금 하는가**는 [`adoption-strategy.html`](adoption-strategy.html)에 있다 — 사내 확산이
> 막힌 지점을 층으로 나눈 조사(2026-09-14)이고, 여기 §4 로드맵의 티어 0·1이 그 3층의 답에 해당한다.

## 0. 왜 이 둘을 한 문서에서 다루는가

**통계의 축(axis)이 인증에서 나온다.** 현재 `Session`은 연결 단위 `uuid`만 가지며 사용자 개념이 없다.
사용자 식별 없이 통계 스키마를 먼저 만들면 나중에 전부 다시 손봐야 한다.
따라서 **구현 순서는 인증 → 통계**로 고정한다.

난이도는 비대칭이다:
- **인증**은 직접 만들어야 한다(현재 사실상 전무).
- **통계**는 절반 이상을 **이미 스택에 있는 외부 LiteLLM이 무료로 제공**한다. 새로 만들 것은
  LiteLLM이 구조적으로 볼 수 없는 부분(위임 도구·세션·RAG·서브에이전트)뿐이다.

---

## 1. 현재 상태 (코드에서 확인한 사실)

> 2026-07-29 조사 시점의 사실이다. 2026-11-05 기준으로 달라진 것: 접속 직후 **사번 게이트**가 생겼다
> (`ws/handler.py` `identity_rejection` — §2.2(a) 주석). CA 병합은 `tool-executor.ts`에서
> `deepassist-vscode/src/util/http-dispatcher.ts`로 옮겨 웹 도구와 신원 조회가 공유한다. 줄번호 표기는 심볼 이름으로 바꿨다.

### 1.1 인증 — 골격만 있고 동작하지 않음

| 위치 | 사실 |
|---|---|
| `deepassist/main.py` `ws_endpoint` → `ws/handler.py` `WSHandler.handle()` | `handle()`의 첫 줄이 `await self.ws.accept()`. **인증 훅 자체가 없다** — 포트에 닿으면 누구나 세션 획득 (2026-09-28부터 accept 뒤 사번 헤더 유무로 거절한다 — 출입 통제이지 인증이 아니다, §2.2(a)) |
| `deepassist/config.py` | `CORS_ORIGINS` 기본 `*`, `DEEPASSIST_HOST` 기본 `0.0.0.0` |
| `deepassist-vscode/src/connection/auth.ts` | `AuthManager` 존재하나 주석 그대로 "인증 미사용". `ensureAuthenticated()`는 **빈 문자열 반환** |
| `auth.ts` `AuthManager` | 토큰을 `context.globalState`(디스크 평문 JSON)에 저장. VSCode 권장은 `SecretStorage` |
| `ws-client.ts` `WSClient._connect()` | 토큰이 있으면 `${url}?token=${token}`. **`encodeURIComponent` 누락** — base64/JWT의 `+`·`=`가 깨진다 |
| `ws-client.ts` (deps) | `require('ws')` = **Node WebSocket → 커스텀 헤더 사용 가능**. 브라우저 제약을 받지 않는다 |
| `ws-client.ts` `scheduleReconnect` | 재연결 = 자동 3회(1s·2s·4s) 후 **중단** — 이후는 사용자의 "재연결"만 (2026-09-28 이전엔 burst 10회 → 60초 간격 무한 폴링) |
| `deepassist-vscode/src/util/http-dispatcher.ts` `buildCaBundle` | 공인 루트 + OS 저장소 + `NODE_EXTRA_CA_CERTS` + 확장 설정을 병합해 undici에 주입하는 **CA 병합 로직이 이미 검증되어 있다**(커밋 96b06ea, 당시 `tool-executor.ts` — 이후 이 모듈로 이동). `wss` 전환 시 재사용 대상 |

### 1.2 통계 — 데이터는 흐르지만 아무데도 저장되지 않음

| 위치 | 사실 |
|---|---|
| `orchestrator.py` `_translate` | `usage = getattr(msg, "usage", None) or {}` — `ResultMessage`에서 usage를 뽑아 `metrics.usage`로 UI에 넘기지만 **저장하지 않는다** |
| `ws/session.py` | `Session.id`는 연결 uuid. **user 개념 없음**(2026-11-05 기준: 클라 헤더에서 읽은 `Session.identity`(사번·이름·부서)가 생겼으나 로그용 관측 라벨이고 검증된 신원이 아니다). `workspace`는 클라 경로 라벨 |
| `ws/session.py` | `active_agents`·`modified_files`·`diffs`가 이미 턴 단위로 채워진다 → 계측에 그대로 활용 가능 |
| `ws/bridge.py` | **모든 위임 도구 왕복이 `request()` 한 곳을 통과** → 도구 계측·감사 로그의 완벽한 단일 지점 |
| `handler.py` `USER_MESSAGE` 분기 | `busy` 가드가 **연결 단위**. 한 사용자가 VSCode 창을 여러 개 열면 동시 실행이 곱해진다 |

---

## 2. 로그인 (신원 관리)

### 2.1 권고: **opaque PAT + `Authorization` 헤더 + wss** → (사내 IdP 있으면) OIDC/PKCE

#### (a) 전송: `Authorization: Bearer` 헤더 — query param 아님

웹앱이 `?token=`·subprotocol 같은 우회를 쓰는 **유일한 이유**는 브라우저 `WebSocket` 생성자에
headers 파라미터가 없기 때문이다. 이 클라이언트는 Node `ws`이므로 해당 없음.

```ts
const ws = new WebSocket('wss://deepassist.corp:8443/ws', {
  headers: { Authorization: `Bearer ${token}` },
  ca: mergedCaBundle,        // util/http-dispatcher.ts buildCaBundle 재사용
});
```

**`?token=` 금지 사유: uvicorn/nginx access log에 토큰이 평문으로 축적된다.**
현재 배선된 query param 경로는 이행기 폴백으로만 남기고, 남길 경우 수명 60초 ticket으로 축소.

#### (b) 토큰 형태: JWT가 아니라 **opaque**

| | HS256 JWT | RS256 JWT | **opaque + 서버 레지스트리** |
|---|---|---|---|
| 검증자 다수 | ✗ | ✓ | ✓ |
| **즉시 폐기** | ✗ (blocklist 필요) | ✗ (동일) | **✓ 무료** |
| 크기 | 800B~2KB | 동일 | 32~64B |

서버가 1대이므로 **분산 검증의 이점이 0**인 반면, **즉시 폐기 필요성은 100%**다
(에이전트가 사용자 워크스테이션에서 셸을 실행한다 — 퇴사·유출 시 끊을 수 있어야 한다).
JWT에 blocklist를 붙이는 순간 stateless 이점은 증발하고 복잡도만 남는다.

저장 규칙(Sourcegraph Cody `access_tokens` 방식):
- 형식 `dpa_<32바이트 base64url>` — prefix로 시크릿 스캐너 탐지·라우팅 가능
- **원문 미보관.** `sha256(token)`을 UNIQUE 인덱스로 O(1) 조회
  (엔트로피가 충분한 랜덤 토큰이므로 argon2/bcrypt 불필요 — 그건 저엔트로피 비밀번호용)
- 필수 필드: `user_id`, `label`, `created_at`, `last_used_at`, `expires_at`(기본 90일), `revoked_at`
- 표시용 hint(`prefix + 마지막 4자`)만 별도 저장

#### (c) 목표 상태: OIDC — 단, **Device Flow를 1순위로 설계하지 말 것**

사내 IdP(Keycloak/Authentik/Entra ID)가 있으면 **Authorization Code + PKCE(S256)** 가 기본.

> 2025-02 Microsoft가 STORM-2372의 device code 피싱 캠페인을 공개한 이후,
> **Entra ID는 device code flow를 차단하는 managed Conditional Access 정책을 기본 롤아웃**했다.
> AWS CLI도 v2.22에서 기본을 Device Flow → PKCE로 변경했다.
> Device Flow는 개시 기기와 완료 기기가 바인딩되지 않아 구조적으로 피싱에 취약하다.
> → **Remote-SSH/헤드리스 전용 명시적 폴백**으로만 남긴다.

VSCode에서의 콜백은 raw loopback이 아니라 **`vscode.env.asExternalUri` + `registerUriHandler`** 를 쓴다.
Remote-SSH/WSL에서 확장 호스트(원격 Linux)와 브라우저(로컬 Windows)가 다른 머신에 있으면
`http.createServer(127.0.0.1)`은 깨지고 `asExternalUri`만 동작한다. 이 저장소의 배포 토폴로지상 필수.

**IdP를 붙이더라도 WS에는 서버 발급 opaque 세션 토큰만 흘린다:**
```
IdP JWT(RS256, 짧음) → 서버가 JWKS로 검증 → 서버 발급 opaque 세션 토큰(TTL 8~12h) → WS
```
이러면 PAT와 OIDC가 **하나의 인증 코드 경로**로 합쳐진다.

#### (d) 채택하지 않을 것

| 방식 | 사유 |
|---|---|
| **LDAP / AD simple bind** | VSCode 입력창에 도메인 비밀번호를 치는 습관을 조직에 심는다(피싱 위생 최악). IdP가 처리했을 **MFA·Conditional Access를 통째로 무력화**. service account 비번 회전, AD 계정 잠금 정책 전이 |
| **Kerberos / SPNEGO** | 다중 왕복 HTTP 핸드셰이크라 WS upgrade 한 방과 궁합이 나쁘다. keytab 배포·회전 부담. **Windows는 SSPI 자동 / Linux는 `kinit` 수동** → "서버는 클라 OS를 가정하지 않는다" 불변식과 정면 충돌 |
| **로컬 비밀번호 DB** | IdP가 아예 없을 때만. 비번 재설정 채널(폐쇄망이면 관리자 수동)·회전·잠금 해제·MFA 부재 + **자격증명 보관 책임을 조직 IdP가 아니라 이 저장소가 진다** |

#### (e) 라이브러리: **fastapi-users를 쓰지 말 것**

| 패키지 | 최신 | 상태 |
|---|---|---|
| fastapi-users | 15.0.5 (2026-03) | ⚠️ **maintenance mode** — *"no new features will be added"* |
| PyJWT | 2.13.0 (2026-05) | ✅ 활발 |
| pwdlib | 0.3.0 | ✅ FastAPI 공식 문서가 채택 |
| passlib | 1.7.4 (**2020-10**) | ☠️ 방치. `crypt` 모듈 제거로 **Python 3.13에서 import가 깨진다** |
| python-jose | 3.4.0 | ☠️ CVE-2024-33663(algorithm confusion), CVE-2024-33664(JWT bomb DoS) |

fastapi-users가 주는 등록/이메일 인증/비번 재설정/OAuth 라우터 중 폐쇄망 <100명에 실제로 필요한 게
거의 없고(SMTP 경로조차 없다), **정작 핵심인 WebSocket 인증은 1급 지원이 없어** 어차피 수동 호출이다.
→ **PyJWT + `pwdlib[argon2]`** 로 얇게 간다.

#### (f) 전송 보안: wss 필수

이 소켓에는 토큰뿐 아니라 **소스코드 전문·diff·셸 명령 출력**이 흐른다. 유출 피해가 세션 탈취보다 크다.

- nginx/caddy TLS 종단 + **사내 PKI 발급 인증서**
  (mkcert는 클라마다 root CA 개별 설치가 필요해 Windows+Linux 혼합 배포에 부적합)
- ⚠ **`proxy_read_timeout 3600s` 필수** — 기본 60초면 `TOOL_MAX_TIMEOUT`(1800s)까지 대기하는
  위임 도구 왕복 중에 조용히 끊긴다
- 프록시를 두면 `DEEPASSIST_HOST`를 `0.0.0.0` → `127.0.0.1`로 좁힐 수 있다
- 자체 서명 + `rejectUnauthorized:false`는 금지 — 토큰 도입의 의미가 사라진다

### 2.2 이 아키텍처 고유의 함정 (설계 시 반드시 반영)

**(a) accept 전 403 거절은 클라이언트를 무한 재시도 루프에 빠뜨린다.**
`accept()` 전 `WebSocketException`은 HTTP 403으로 나가고 Node `ws`는 `Unexpected server response: 403`만
받는다. 2026-09-28 이전의 정책(`ws-client.ts` `scheduleReconnect`: 60초 간격 무한 폴링)에서는 미로그인
클라가 **서버를 영원히 두드렸다** — 지금은 자동 재연결이 3회 연속 실패에서 멈추므로 폭주는 없지만,
403은 클라에게 "왜"를 주지 못한다는 문제는 그대로다.
→ 인증 실패는 **accept 후 `close(4401, 'unauthorized')`** 로 신호하고,
클라는 4401 수신 시 **재연결을 예약하지 않고 로그인 UI를 띄운다.**

> **2026-09-28 구현**: 위 경로 그대로 **사번 게이트**가 들어갔다 — `ws/handler.py` `identity_rejection`이
> 사번(`x-gtas-employee-no`) 없는 접속을 accept 후 `error(identity_required)` → `close(4401)`로 거절하고,
> 클라 `ws-client.ts`는 4401을 보면 재연결을 예약하지 않는다(`IDENTITY_REQUIRED_CLOSE_CODE`). 노브
> `DEEPASSIST_REQUIRE_IDENTITY`(기본 1). ⚠ 이것은 **출입 통제이지 인증이 아니다** — 헤더는 클라가 OS 계정명에서
> 만드는 값이라 위조를 막지 못한다(§2.2(e)). 위조까지 막으려면 §4 티어 0(토큰)이 필요하다. 신원 미보고 줄
> (거절 포함)은 같은 출처에서 30분에 한 줄로 줄인다(`ws/access_log.py`).

**(b) 토큰 만료로 소켓을 끊으면 대화가 소실되고, 최악의 경우 bridge가 영구 대기한다.**
`Session`/`Orchestrator`가 연결마다 생성되므로(`WSHandler.handle()`) 재연결 = `sdk_session_id`·
`modified_files`·`diffs` 전부 소실. 더 나쁘게, **위임 왕복 중에 끊기면** `AsyncBridge`의 `Future`를
resolve해 줄 `tool_result`가 영원히 오지 않는다.
→ **턴 경계에서만 재검증**(`handler.py`의 `USER_MESSAGE` 분기 진입 시). **턴 중간에는 절대 끊지 않는다.**
→ 만료 임박 시 소켓을 끊지 말고 in-band `auth_refresh` 메시지로 새 토큰을 밀어넣는다.

**(c) `SecretStorage`가 Linux에서 조용히 열화된다.**
Windows는 Credential Manager로 확실하지만 Linux는 libsecret/gnome-keyring에 의존한다.
헤드리스·SSH·keyring 미설치 환경에서 저장이 실패하거나 평문 폴백한다.
→ 저장 후 **read-back 검증**을 넣고, 실패 시 "매 실행마다 재로그인" 모드로 **명시적 degrade**.

**(d) `vscode://` URI 핸들러 등록이 Linux에서 불안정하다.**
Windows는 설치 시 레지스트리에 등록되지만 Linux는 `.desktop` + `xdg-mime`에 의존해
배포 방식(deb/rpm/snap/flatpak/tarball)에 따라 실패한다.
→ **"코드/토큰 수동 붙여넣기" 폴백을 반드시 제공**한다.

**(e) 신원은 오직 토큰에서만 나온다.**
`workspace_metadata`의 `client_os`·`workspace_label`은 **클라가 조작 가능한 불투명 라벨**이다.
`Session.client_os()`를 인가 결정에 쓰지 말 것.

**(f) 사소하지만 실제로 물리는 것**: 토큰을 파일로 배포하면 Windows에서 CRLF가 붙는다 → 서버 검증 시
`.strip()` 필수. 폐쇄망 워크스테이션은 NTP 드리프트가 흔하다 → JWT 검증 시 `leeway=60`.

### 2.3 로그인이 생기면 **새로** 발생하는 리스크

1. **`sdk_session_id` resume(§11 미완 기능)** — 붙이는 순간 session id가 곧 대화 접근권이 된다.
   **`(user_id, sdk_session_id)` 복합키 소유권 검증**을 지금 설계에 넣지 않으면 나중에 IDOR이 된다.
2. **RAG 지식 DB가 전역이다**(`KNOWLEDGE_BASE_DIR`) — 모든 로그인 사용자가 같은 문서를 본다.
   의도된 공유면 명시적으로 문서화만, 부서 기밀이 섞이면 컬렉션 스코핑이 필요하다.
3. **외부 MCP 서버는 서버 OS 사용자 1명의 권한으로 돈다** — 사용자별 자격증명 분리가 불가능하고
   "누가 요청했는지"가 MCP 쪽에 전달되지 않는다.
4. **동시 실행 제한이 연결 단위다**(`handler.py` `USER_MESSAGE` 분기의 `busy`) → per-user 동시 실행 수·시간당 토큰 쿼터 필요.

### 2.4 감사 로깅

**단일 지점이 이미 존재한다: `AsyncBridge.request()`.** 모든 파일 읽기/쓰기/셸 실행이 여기를 통과한다.

```
ts, user_id, session_uuid, workspace_hash, tool_name, args_digest, duration_ms, success
```

- `ws/bridge.py` `AsyncBridge.request()`에 이미 `BRIDGE_DIAG` 로그 지점(`_DIAG_LEVEL`, 수신 쪽은 `handler.py` `TOOL_RESULT` 분기)이 있으니 포맷만 확장하면 된다
- ⚠ `Bash`의 `command` 원문은 감사 가치가 가장 높지만 **비밀이 섞일 수 있다**
  → 별도 파일(0600)에 분리 기록 + 짧은 보존기간
- append-only. 나중에 SIEM(JSON lines/syslog) 전송으로 확장

### 2.5 참고한 유사 제품의 수렴 패턴

| 제품 | 인증 | IDE 토큰 저장 |
|---|---|---|
| **Continue.dev** | WorkOS OAuth + PKCE(S256), `registerAuthenticationProvider`. **온프렘은 서명된 라이선스키로 `apiUrl` 주입 + 로그인 자체 비활성** | `SecretStorage` |
| **Cody** | SSO(SAML/OIDC) + 토큰 콜백 **3단 폴백**(URI 핸들러 → 루프백 수신기 → 수동 붙여넣기). 서버는 `value_sha256`만 저장 | `SecretStorage` |
| **Cline** | 브라우저 → `vscode://` 콜백 | `context.secrets` |
| **Tabby** ⚑ | 웹=JWT 30분+refresh 7일 rotate / **IDE=만료 없는 opaque `auth_<uuid>`**, 하나의 `Bearer`로 둘 다 수용 | ⚠ `globalState` 평문 (반면교사) |
| **GitHub Copilot** | Device Flow → 장기 `ghu_` → **30분 단명 토큰 교환** 2단 구조 | SecretStorage |

**수렴점**: ① 웹 세션과 IDE 세션 분리(IDE는 장기 opaque), ② IDE 토큰은 반드시 SecretStorage,
③ 토큰 전달은 URI 콜백 → 루프백 → 수동 붙여넣기 3단 폴백, ④ 서버는 토큰 원문을 저장하지 않는다.

> ⚠ **GitLab의 반례**: 2025년 `vscode.authentication`을 걷어내고 자체 OAuth로 되돌렸다
> (OAuth 계정만 VS Code "Accounts" 메뉴에 뜨고 PAT 계정은 안 떠서 계정 관리 UX가 갈라짐).
> → PAT와 OIDC를 **둘 다** 지원할 거면 같은 provider의 `createSession` 안에서 QuickPick으로
> 분기해 계정 UX를 하나로 유지할 것.

---

## 3. 사용 통계

### 3.1 원칙: LiteLLM이 SSOT, 서버는 "LiteLLM이 못 보는 것"만 만든다

LiteLLM은 **LLM 게이트웨이를 지나가는 것만** 본다.
**위임 도구는 클라 PC에서 실행되므로 게이트웨이를 지나가지 않는다.** 이 경계가 역할 분담선이다.

#### (a) 이미 공짜로 있는 것 (LiteLLM OSS — 유료 구간 아님)

- `LiteLLM_SpendLogs` (요청 단위 원장): `spend`·`prompt/completion_tokens`·`request_duration_ms`·
  `completionStartTime`(TTFT)·`cache_hit`·`model`·`user`·`end_user`·`request_tags`·**`session_id`**·`agent_id`
- **일별 롤업 테이블 3종**: `LiteLLM_DailyUserSpend` / `DailyTeamSpend` / `DailyTagSpend`
  (`cache_read_input_tokens`·`cache_creation_input_tokens`·`successful/failed_requests` 포함)
- 조회 API: `/user/daily/activity`, `/spend/logs`, `/global/spend/report?group_by=team|customer`
- **Prometheus exporter** (`callbacks: [prometheus]`) — 지연·TTFT·실패율·예산 잔량
- **User-Agent 자동 태깅 기반 코딩툴별 DAU/WAU/MAU**
- OSS/Enterprise 경계: SSO·SCIM·audit·retention만 유료. **필요한 사용량 통계는 전부 무료 구간.**

#### (b) 귀속(attribution) 주입 — 코드 3줄

```python
# orchestrator._build_options() 의 env=
env={..., "ANTHROPIC_CUSTOM_HEADERS":
     f"x-litellm-end-user-id: {user_hash}\n"
     f"x-litellm-tags: app:deepassist,team:{team},os:{client_os}"}
```
→ `SpendLogs.end_user` / `request_tags` / `DailyTagSpend` 롤업에 자동 반영.
**⚠ `ANTHROPIC_CUSTOM_HEADERS`는 임의 헤더 주입 통로다. 서버측에서만 구성하고
클라가 보낸 값을 그대로 넣지 말 것.**

#### (c) 세션 상관 — 이미 동작하고 있을 가능성이 높다

Claude Agent SDK는 모든 요청에 `X-Claude-Code-Session-Id` / `X-Claude-Code-Agent-Id` /
`X-Claude-Code-Parent-Agent-Id`를 자동 전송하고, LiteLLM은 `x-<vendor>-session-id`를 자동 감지해
`SpendLogs.session_id`에 채운다(`agent_id` 컬럼 존재가 방증).
→ **티어 0에서 실제로 값이 차는지 먼저 확인**하면 세션·서브에이전트 단위 비용을 공짜로 얻는다.

### 3.2 🔴 현재 코드의 결함 — 서브에이전트 토큰 과소계상

`orchestrator.py` `_translate`가 `ResultMessage.usage`만 담는다. 그런데 Anthropic 공식 문서상:

| 필드 | 서브에이전트 활동 |
|---|---|
| `usage` | **제외** — 최상위 루프만 |
| `total_cost_usd` | 포함 |
| **`model_usage`** | **포함, 모델별 분해** |

> *"Use `model_usage` for whole-tree token accounting; the `usage` field undercounts as soon as
> nesting occurs."*

DeepAssist는 서브에이전트를 적극 사용하므로 **현재 metrics는 구조적으로 틀렸다.**
→ `model_usage` + `total_cost_usd` + `num_turns` + `duration_ms`/`duration_api_ms` + `subtype`을 함께 캡처.

부수 주의 2건:
- **`total_cost_usd`를 사내 원가로 쓰면 안 된다.** *"computed locally from a price table bundled at
  build time"* — 사내 vLLM 모델명은 그 표에 없어 0이나 엉뚱한 값이 나온다.
  → **원가 SSOT는 LiteLLM**(`model_info`에 토큰당 단가 설정), SDK 값은 참고용 보조 컬럼.
- per-step 집계 시 **`message_id`로 dedup 필수** — 병렬 도구 호출은 같은 id를 공유하며 usage가
  중복 보고된다(같은 id에서 값이 다르면 최댓값 채택). **실패한 턴에도 usage가 실리므로**
  `subtype`과 무관하게 항상 읽는다.

### 3.3 서버가 만들 것 — 계측 지점

전부 **관측(observation)**이며 SDK 스트림을 가로채 강제하지 않는다
→ CLAUDE.md의 "SDK 중복 제어 금지" 원칙에 저촉되지 않는다.

| 지점 | 얻는 것 |
|---|---|
| `ws/handler.py` `user_message` 수신 | 턴 시작, 프롬프트 **길이**(내용 아님), 첨부 개수 |
| `ws/bridge.py` `request()`/`resolve()` | **위임 도구 왕복 지연·성공/실패/타임아웃** — 단일 병목점 |
| `bridge.heartbeat()` | 장시간 도구 감지(`tool_progress` 수신 횟수) |
| `orchestrator` 서브에이전트 라이프사이클 | 스폰 수·소요·미완 drain (`session.active_agents` 기존 활용) |
| `orchestrator._translate` ResultMessage | `model_usage`·`total_cost_usd`·`num_turns`·`subtype` |
| `tools/knowledge.py` rag_search | 호출 수, **결과 0건 여부 = 지식 공백 신호** |
| `Session.modified_files`/`diffs` | 변경 파일 수·LOC (경로는 **해시**) |

### 3.4 저장소 · 쓰기 경로

**SQLite(WAL) 단독으로 시작한다.** 사용자 수십~수백 × 하루 수천 이벤트 = 연 수백만 행 수준.
WAL은 reader가 writer를 막지 않고, 단일 writer 제약이 아래 아키텍처와 정확히 일치한다. 백업 = 파일 복사.

- **Postgres**: LiteLLM이 이미 Postgres를 쓴다면 티어 3에서 같은 인스턴스에 별도 스키마로 통합
  (SQL 조인 한 방에 "이 세션의 도구 호출 + 실제 비용"이 나온다)
- **DuckDB**: 동시 write 불가 → 온라인 경로 금지. **읽기 전용 애드혹 분석 엔진으로만**
- **ClickHouse**: 1억 행 미만에서 MergeTree 오버헤드로 Postgres보다 느릴 수 있다 → 과잉

**쓰기는 반드시 비차단:**
```
이벤트 → asyncio.Queue(maxsize=N, put_nowait; 가득 차면 drop + 카운터 증가)
       → 단일 writer 태스크 (main.py lifespan에서 기동)
       → 100건 또는 2초마다 executemany() 1 트랜잭션 → SQLite WAL
```
**철칙: 분석이 에이전트 루프를 절대 블록하지 않는다.** write 예외는 삼키고 로깅만 한다.
FastAPI `BackgroundTasks`는 요청-응답 수명에 묶이므로 **장수명 WS 세션에는 부적합**.
(더 단순한 대안: append-only JSONL → 야간 배치 적재. 티어 1이면 이것도 충분.)

### 3.5 스키마 (초안)

컬럼명을 **OTel GenAI semantic conventions(`gen_ai.*`)에 1:1 대응**시켜 두면 나중에 OTel로
넘어가는 비용이 거의 0이 된다. (semconv는 2026-05 기준 여전히 experimental이므로 SDK 파이프라인
전체 도입은 티어 3으로 미룬다.)

```sql
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE session (
  session_id     TEXT PRIMARY KEY,   -- Session.id (연결 uuid)
  sdk_session_id TEXT,               -- ResultMessage.session_id (LiteLLM session_id 조인키)
  user_hash      TEXT NOT NULL,      -- HMAC-SHA256(서버 salt, user_id) — 원본 저장 금지
  team           TEXT,
  workspace_hash TEXT,               -- 경로 원문 저장 금지
  client_os      TEXT, client_version TEXT,
  model TEXT, provider TEXT,
  started_at INTEGER NOT NULL, ended_at INTEGER,
  end_reason TEXT                    -- normal|disconnect|error|stop_request
);

CREATE TABLE turn (
  turn_id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL REFERENCES session(session_id),
  seq INTEGER NOT NULL,
  started_at INTEGER NOT NULL, ended_at INTEGER,
  duration_ms INTEGER,               -- gen_ai.client.operation.duration
  duration_api_ms INTEGER, ttft_ms INTEGER,
  prompt_chars INTEGER,              -- 길이만. 내용 아님
  attached_paths_n INTEGER, attached_snippets_n INTEGER,
  status TEXT, result_subtype TEXT, stop_reason TEXT, error_type TEXT,
  permission_denials_n INTEGER DEFAULT 0,
  num_turns INTEGER, inference_calls INTEGER, tool_calls INTEGER,
  subagents_spawned INTEGER DEFAULT 0, subagents_unfinished INTEGER DEFAULT 0,
  input_tokens INTEGER, output_tokens INTEGER,          -- model_usage 합산 (usage 아님)
  cache_read_tokens INTEGER, cache_create_tokens INTEGER,
  cost_usd_litellm REAL,             -- SSOT
  cost_usd_sdk_est REAL,             -- ⚠ 추정치, 참고용
  modified_files_n INTEGER DEFAULT 0, lines_added INTEGER DEFAULT 0, lines_removed INTEGER DEFAULT 0
);

CREATE TABLE tool_call (
  call_id TEXT PRIMARY KEY,          -- tool_use_id
  turn_id TEXT NOT NULL REFERENCES turn(turn_id),
  parent_agent_id TEXT,              -- 서브에이전트 귀속
  tool_name TEXT NOT NULL,           -- gen_ai.tool.name
  tool_type TEXT NOT NULL,           -- delegated|knowledge
  started_at INTEGER NOT NULL,
  duration_ms INTEGER,               -- gen_ai.execute_tool.duration
  status TEXT NOT NULL,              -- ok|error|timeout|denied
  error_type TEXT, heartbeats INTEGER DEFAULT 0,
  result_bytes INTEGER,              -- 크기만. 내용 아님
  result_empty INTEGER               -- 1 = 0건 (RAG 미스 / grep no-match)
);

CREATE TABLE subagent_run (
  agent_id TEXT PRIMARY KEY,
  turn_id TEXT NOT NULL REFERENCES turn(turn_id),
  agent_name TEXT,                   -- gen_ai.agent.name
  started_at INTEGER NOT NULL, duration_ms INTEGER,   -- gen_ai.invoke_agent.duration
  tool_calls INTEGER DEFAULT 0,
  status TEXT                        -- completed|drained|abandoned
);

-- 롤업. n>=5 게이팅은 '조회'가 아니라 '저장' 시점에 강제한다.
CREATE TABLE daily_org  (day TEXT PRIMARY KEY, active_users INTEGER, engaged_users INTEGER, ...);
CREATE TABLE daily_team (day TEXT, team TEXT, member_count INTEGER, ...,  -- member_count<5 이면 행을 쓰지 않는다
                         PRIMARY KEY(day, team));
CREATE TABLE daily_tool (day TEXT, tool_name TEXT, calls INTEGER, errors INTEGER,
                         timeouts INTEGER, p50_ms INTEGER, p95_ms INTEGER, PRIMARY KEY(day, tool_name));

-- 개인 단위는 이것 하나뿐. 목적 = 라이선스/좌석 회수. (GitHub last_activity_at과 동일 설계)
CREATE TABLE user_last_activity (user_hash TEXT PRIMARY KEY, last_seen_at INTEGER NOT NULL, last_client TEXT);
```

**보존 정책 (야간 배치 1개):**

| 테이블 | 보존 |
|---|---|
| `tool_call`·`subagent_run` | 30일 |
| `turn`·`session` | 90일 |
| `user_last_activity` | 90일 (GitHub 동일) |
| `daily_*` 롤업 | 무기한 (개인 식별 불가) |

### 3.6 먼저 배포할 지표 (Top 12)

| # | 지표 | 비고 |
|---|---|---|
| 1 | **Engaged users** (D/W/M) | 턴을 1회 이상 **완료**한 고유 사용자 |
| 2 | **Active users** (D/W/M) | 세션만 연 사용자 포함. **#1과 반드시 분리 표시** |
| 3 | Retention W2 / W4 | |
| 4 | Turns / engaged user / week | 사용 깊이 |
| 5 | Turn success rate | `result_subtype` 분해 |
| 6 | **도구별 error rate** | **OS별 분해 필수** — Windows/Linux 이슈 조기 발견 |
| 7 | p50 / p95 turn latency + p50 TTFT | |
| 8 | Cost / engaged user / week | **LiteLLM이 SSOT** |
| 9 | 토큰 (input/output/cache_read/cache_create) | 캐시 절감 가시화 |
| 10 | **Tool mix** | 읽기만(read/grep/glob) vs 쓰기까지(write/edit/bash) 비율 = 실제 가치의 대리지표 |
| 11 | **RAG miss rate** | `rag_empty/rag_calls` — **문서화 투자 우선순위의 직접 신호** |
| 12 | 변경 파일 / 라인 수 | ⚠ 반드시 rework/revert 지표와 **짝으로** |

#### 의도적으로 제외한 것

- **acceptance rate** — DeepAssist는 "제안"이 아니라 파일을 직접 편집한다(Copilot 신 스키마 분류로는
  `agent_edit`이며 **suggestion 회계에서 아예 제외**된다). **"제안 대비 수락률" 모델이 성립하지 않는다.**
  GitHub 자신도 이를 "제안의 *관련성* 지표이지 생산성 지표가 아니다"라고 명시한다.
- **자체 산출 "절감 시간"** — GitHub도 DX도 acceptance→hours 환산 공식을 공개하지 못했다.
  검증 불가한 공식은 첫 경영 보고에서 무너진다.
  → 대신 `체감 절감(설문, n=…)`과 `머지 PR/주(텔레메트리)`를 **같은 행에** 놓고 괴리 자체를 신호로 읽는다.
- 종합 단일 점수, 개인 랭킹.

#### 티어 2에서 추가할 짝(대립) 지표

- **Rework / revert rate** — git 히스토리에서 "작성 후 2주 내 수정·revert된 라인 비율".
  DORA 5번째 지표이자 **가장 값싸고 반박하기 어려운 품질 신호**.
- **PR 리뷰 소요시간 / PR 크기** — Faros AI(10,000+ 개발자): 고도입 팀은 개발자당 머지 PR +98%지만
  **PR 리뷰 시간 +91%** — 병목이 리뷰로 이동한다. AI 도구가 만드는 가장 재현성 높은 2차 병목.
- **분기 설문 3문항** — SPACE의 "최소 1개 인지 지표" 요건 충족. 반드시 `(설문, n=…)` 라벨링.

> **속도 지표는 단독 배포 금지 — 속도 1개 : 불안정성 1개 쌍으로만 낸다.**
> DORA 2025(~5,000명): AI 도입과 처리량의 상관은 2024년 (−)에서 2025년 (+)로 반전됐지만,
> **불안정성은 여전히 (−)** — *"more change failures, increased rework, longer cycle times."*
> 프레이밍은 **"AI is an amplifier"** — 기존 조직 역량을 증폭할 뿐 고쳐주지 않는다.

### 3.7 프라이버시 · 거버넌스 — 기술 문제가 아니라 노무 문제

**개인 식별 지표를 애초에 만들지 않는 것이 가장 싼 컴플라이언스 전략이다**(만들고 접근 통제하는 것보다).

검증된 업계 표준은 사실상 두 개뿐이다:
- **GitHub Copilot**: 라이선스 활성 멤버 **5명 이상인 날만** 데이터 반환("for privacy reasons").
  **개인별 수락률·라인수는 어떤 API에서도 제공하지 않는다 — 사고가 아니라 설계다.**
  개인 단위는 `last_activity_at`뿐이며 **90일 롤링 후 null**.
- **Microsoft Viva Insights**: 전역 최소 그룹 **5 미만 설정 불가**, Copilot 대시보드 기본 **10**.

| ✅ 저장 | ❌ 저장 금지 |
|---|---|
| 토큰 수·비용·지연·도구명·상태 | **프롬프트/응답 본문** |
| 프롬프트 **길이**, 결과 **크기** | 파일 **내용**, diff 본문 |
| 파일 **경로 해시** | 파일 **경로 원문** (사내 프로젝트명·고객사명이 샌다) |
| 도구 인자 **존재 여부·크기** | 도구 **인자 원문** (`bash` command·`grep` pattern은 사실상 프롬프트) |
| `user_hash` = HMAC(서버 salt, user_id) | 이메일·사번·이름·IP |
| 팀/부서 라벨 | 개인별 순위·리더보드 테이블 |
| RAG 결과 **건수** | RAG **쿼리 원문** |

**구현 규칙:**
1. LiteLLM `general_settings.store_prompts_in_spend_logs`는 **기본 OFF이며 켜지 않는다**
   (꺼져 있으면 *"only metadata (tokens, cost, model) is stored"*).
2. OTel의 `gen_ai.input.messages`·`output.messages`·`tool.call.arguments`·`tool.call.result`는
   **Opt-In 속성 — 영구 미수집**으로 정책 문서화. (기본 미수집이라는 사실 자체가 방어 논거가 된다.)
3. 개인 단위 테이블은 `user_last_activity` 하나만. 목적을 "좌석 회수"로 한정.
4. **n≥5 게이팅을 롤업 저장 시점에 강제** — 정책이 아니라 스키마가 물리적으로 못 주게 한다.
5. **정렬 가능한 개인 테이블을 두지 않는다** — 리더보드를 UI에서 숨기는 게 아니라 데이터 모델에 없게.
6. opt-out 설정 제공(`gtas.telemetry.enabled`) + 대시보드 분모에 "텔레메트리 동의 N명" 명시.
7. **"어떤 지표도 개인 성과평가에 쓰지 않는다"를 사내 문서로 명문화.**
   SPACE 저자들·DX(*"never used at the individual level"*)·Kent Beck이 같은 말을 한다 —
   *"인센티브를 지표에 걸면, 다시는 정확한 데이터를 받지 못한다."* **이건 데이터 품질 요구사항이다.**

참고 법적 지형(한국 운영이어도 기본값으로 채택할 가치가 있다 — 완화는 쉽고, 쌓아놓은 개인 데이터를
되돌리는 건 불가능하다): GDPR Art.5(1)(c) 데이터 최소화 / Art.88 근로자 데이터 / Art.35 DPIA
(EDPB가 "직원 컴퓨터 사용 모니터링"을 명시적 대상으로 지목) / 독일 BetrVG §87(1) Nr.6 사업장평의회
공동결정권 / EU AI Act Annex III(4) 고위험 분류(적용일 2027-12-02로 연기, 단 폐지가 아님).

### 3.8 대시보드

| 옵션 | 노력 | 판정 |
|---|---|---|
| **LiteLLM Admin UI** | 0일 | ✅ 티어 0. 비용·토큰·모델·세션 로그·툴별 DAU/WAU/MAU 즉시 |
| **Grafana + Prometheus** | ~1일 | ✅ 티어 2. LiteLLM exporter 스크레이프 + 예산/실패율 알람 |
| **FastAPI + Chart.js 1페이지** | 2~4일 | ✅ **경영 보고용은 이게 낫다.** 지표 정의·n≥5 게이팅·"이건 설문값" 라벨링을 **코드로 강제**할 수 있다. Grafana는 누구나 임의 쿼리를 만들 수 있어 거버넌스가 샌다 |
| Metabase / Superset | 3~5일 | ⚠ 비개발자 셀프서비스가 정말 필요할 때만 |

**권장 조합**: LiteLLM UI(운영/비용) + Grafana(SRE/알람) + FastAPI 1페이지(경영 보고).
셋은 독자가 달라 서로 대체하지 않는다. 1페이지는 **Utilization / Impact / Cost 3탭**으로 분리해
경영진이 utilization을 impact로 오독하는 것을 구조적으로 막는다(DX AI Measurement Framework).

### 3.9 채택하지 않을 관측 스택

| 항목 | 사유 |
|---|---|
| **Langfuse v3 자체 호스팅** | **6컨테이너**(web·worker·Postgres·ClickHouse·Redis·S3/MinIO). LiteLLM과 기능 상당 중복. 결정적으로 **retention·masking·audit log가 유료 라이선스 구간** = 필요한 프라이버시 기능이 정확히 게이팅된다 |
| **Helicone** | 프록시 방식 = LiteLLM과 역할 정면 중복 |
| **ClickHouse** | 1억 행 미만에서 오히려 느릴 수 있다. 폐쇄망 단일 박스에 운영 부담만 |
| **Arize Phoenix** | ❌ 아님 — **티어 3 후보로 유효**. 단일 컨테이너·ELv2·feature gate 없음·OTel native로 폐쇄망에 가장 잘 맞는다. ⚠ 단 트레이스에 프롬프트가 딸려가므로 스팬 프로세서 필터링 + 30일 보존 + 개발자 전용 접근으로 격리 |

---

## 4. 단계별 로드맵

| 티어 | 내용 | 공수 |
|---|---|---|
| **0** | LiteLLM `callbacks: [prometheus]` 활성 / `model_info`에 사내 vLLM 모델 **토큰당 단가** 설정(원가가 0이 아닌 실제 값이 되기 시작) / `store_prompts_in_spend_logs: false` 명시 / **`SpendLogs.session_id`에 값이 차는지 확인** | **0.5~1인일, 코드 변경 없음** |
| **1** ★ | **인증**: PAT(sha256 저장) + `Authorization` 헤더 + `SecretStorage` + `close(4401)` + wss + bridge 감사 로그 → **~2인일**<br>**통계**: `user_id`/`team` 전달(protocol) + `ANTHROPIC_CUSTOM_HEADERS` 주입 + `analytics.py`(큐→SQLite WAL) + 계측 훅 5곳 + **`usage`→`model_usage` 버그 수정** + 야간 롤업/retention + FastAPI 1페이지 + opt-out → **~6인일** | ~8인일 |
| **2** | Grafana+Prometheus / rework·revert rate 배치 / PR 리뷰 시간·크기 / 분기 설문 3문항 / 대시보드 3탭 재구성 / 속도-품질 카드 물리적 짝 고정 | +5~7인일 |
| **3** | OIDC+PKCE(`vscode.authentication` provider + `asExternalUri`) / per-user 쿼터·동시성 / `(user_id, sdk_session_id)` 소유권 검증 / RAG 컬렉션 스코핑 / OTel 파이프라인 / Arize Phoenix / LiteLLM Postgres 통합 | +8~12인일 |

**순서 고정: 인증 → 통계.** 통계의 축이 될 `user_id`가 인증에서 나온다.

---

## 5. 변경 시 확산(ripple)

구현 착수 시 루트 `CLAUDE.md`의 확산 표에 아래 행을 추가할 것.

| 바꾸는 것 | 함께 확인/수정할 곳 |
|---|---|
| **인증 계약**(`auth`·`auth_refresh` 메시지, close code 4401) | `protocol.py` · `ws/handler.py`(accept 전 게이트) · `ws-client.ts`(헤더·4401 처리) · `auth.ts`(SecretStorage) · **`deepassist-vscode/package.json` version 상향** |
| **인증 설정** | `.env(.sample)` → `config.py` SSOT (`DEEPASSIST_AUTH_MODE`·`DEEPASSIST_TOKEN_DB`·`DEEPASSIST_TOKEN_TTL_DAYS`·`DEEPASSIST_USER_HASH_SALT`) · `README.md` |
| **텔레메트리 설정** | `config.py`(`DEEPASSIST_TELEMETRY_LEVEL`·`DEEPASSIST_ANALYTICS_DB`) · 확장 `gtas.telemetry.enabled` · `.env.sample` |
| **LiteLLM 귀속 헤더** | `orchestrator._build_options()`의 `env=` · 외부 LiteLLM `config.yaml`(`model_info` 단가·`callbacks`) |
| **wss 전환** | nginx/caddy(`proxy_read_timeout 3600s`) · `DEEPASSIST_HOST` · 클라 `gtas.serverUrl`(`wss://`) · `ws-client.ts`의 CA 병합(`util/http-dispatcher.ts` 재사용) |

문서 갱신 대상: `docs/design/architecture.md`(신설 절) · `memory/onboarding.html`(§11 유지보수 규칙) ·
`docs/module-map.md`(신규 도메인 `auth`/`analytics` 등재 검토).

---

## 6. 런타임 검증 필요 (§11 등재 대상)

로컬에 `claude_agent_sdk`가 설치되어 있지 않아 아래는 **공식 문서 기준이며 미검증**이다.
기존 `getattr` 방어 패턴을 반드시 유지할 것.

1. `ResultMessage.model_usage` 필드의 실재 여부와 형태 (서브에이전트 포함 여부).
2. SDK 서브프로세스가 `options.env`의 OTel 변수(`CLAUDE_CODE_ENABLE_TELEMETRY` 등)를 존중하는지.
   (`app.entrypoint` 속성값에 `sdk-py`가 존재하는 것이 방증이지만 미확인.)
3. 이 환경의 LiteLLM 버전이 `X-Claude-Code-Session-Id`를 자동 감지해 `SpendLogs.session_id`를
   채우는지 — **티어 0에서 가장 먼저 확인할 항목**.
4. `ANTHROPIC_CUSTOM_HEADERS`가 Agent SDK → LiteLLM 경로에서 실제로 전달되는지.

---

## 7. 인용 시 주의 — 증거의 강도

- **METR "AI 쓰면 19% 느려짐"(2025-07)은 그대로 인용하면 안 된다.** METR 자신의 **2026-02 후속**에서
  선택 편향이 발견되어(*"30~50%의 개발자가 AI 없이 하기 싫은 태스크를 제출하지 않았다"*) 부호가
  뒤집혔다 — 복귀 코호트 **−18%(빨라짐), 95% CI [−38%, +9%]**, METR 본인들도 *"only very weak
  evidence"*라고 명시. **강건한 발견은 −19%가 아니라 인식-실측 괴리(약 39%p) 그 자체다.**
- **GitClear 코드 churn 데이터**는 이해상충(같은 문제의 분석 도구 판매) + 독점 블랙박스 방법론 +
  상관 데이터다. **인과 주장 금지.** 다만 "2주 내 재수정 라인 비율"은 git 히스토리만으로 계산 가능한
  가장 값싼 품질 신호이므로 **지표 자체는 채택할 가치가 있다.**
- **DX의 절감시간·처리량 벤치마크**는 벤더 자기보고 + 자기신고 설문이며 환산 공식 미공개.
- **GitHub Copilot legacy Metrics API는 2026-04-02 sunset**되었다(신규는 NDJSON 리포트 다운로드 모델).
  다만 `active` vs `engaged` 사용자 분리, feature별 분해, n≥5 게이팅 같은 **분류 체계는 업계 공용어**로
  그대로 유효하다.
- **OTel GenAI semconv는 2026-05 기준 여전히 experimental**(1.0 타임라인 없음). 속성 *이름 규약*만
  선채택하고 SDK 파이프라인은 티어 3으로 미루는 근거.
- **Faros AI**: *"AI 도입과 핵심 성과 지표의 상관관계는 **전사 레벨에서 소멸한다**"* — 팀 단위 개선이
  조직 성과로 자동 환산되지 않는다는 점을 보고 시 미리 밝혀둘 것.

---

## 8. 주요 출처

**인증**
FastAPI WebSockets(https://fastapi.tiangolo.com/advanced/websockets/) ·
websocket.org Authentication(https://websocket.org/guides/authentication/) ·
WorkOS PKCE vs Device Flow(https://workos.com/blog/pkce-vs-device-flow-cli-auth) ·
Entra device code flow 차단(https://securityboulevard.com/2025/04/blocking-device-code-flow-in-microsoft-entra-id/) ·
VS Code API(https://code.visualstudio.com/api/references/vscode-api) ·
vscode-extension-samples authProvider(https://github.com/microsoft/vscode-extension-samples/blob/main/authenticationprovider-sample/src/authProvider.ts) ·
GitLab MR 1778 — auth provider 제거(https://gitlab.com/gitlab-org/gitlab-vscode-extension/-/merge_requests/1778) ·
Sourcegraph auth(https://sourcegraph.com/docs/admin/auth) ·
fastapi-users(https://github.com/fastapi-users/fastapi-users) ·
FastAPI OAuth2 JWT 튜토리얼(https://fastapi.tiangolo.com/tutorial/security/oauth2-jwt/) ·
pwdlib(https://frankie567.github.io/pwdlib/) ·
Continue WorkOsAuthProvider(https://github.com/continuedev/continue/blob/main/extensions/vscode/src/stubs/WorkOsAuthProvider.ts)

**통계**
LiteLLM Cost Tracking(https://docs.litellm.ai/docs/proxy/cost_tracking) ·
LiteLLM DB Info(https://docs.litellm.ai/docs/proxy/db_info) ·
LiteLLM Request Headers(https://docs.litellm.ai/docs/proxy/request_headers) ·
LiteLLM Prometheus(https://docs.litellm.ai/docs/proxy/prometheus) ·
LiteLLM Enterprise 경계(https://docs.litellm.ai/docs/enterprise) ·
LiteLLM spend log 프라이버시(https://docs.litellm.ai/docs/proxy/ui_spend_log_settings) ·
Claude Agent SDK cost tracking(https://code.claude.com/docs/en/agent-sdk/cost-tracking) ·
GitHub Copilot metrics(https://docs.github.com/en/rest/copilot/copilot-usage-metrics) ·
DORA 2025(https://dora.dev/dora-report-2025/) ·
DX Core 4(https://getdx.com/research/measuring-developer-productivity-with-the-dx-core-4/) ·
SPACE(https://dl.acm.org/doi/10.1145/3454122.3454124) ·
METR 2025 RCT(https://metr.org/blog/2025-07-10-early-2025-ai-experienced-os-dev-study/) ·
METR 2026 후속(https://metr.org/blog/2026-02-24-uplift-update/) ·
Faros AI(https://www.faros.ai/blog/ai-software-engineering) ·
LeadDev acceptance rate 비판(https://leaddev.com/reporting/the-rise-and-looming-fall-of-acceptance-rate) ·
OTel GenAI semconv(https://github.com/open-telemetry/semantic-conventions-genai) ·
Langfuse self-hosting(https://langfuse.com/self-hosting) · license key(https://langfuse.com/self-hosting/license-key) ·
Phoenix license(https://arize.com/docs/phoenix/self-hosting/license) ·
Viva Insights 프라이버시(https://learn.microsoft.com/en-us/viva/insights/Privacy/Privacy-considerations)

**유사 제품**
Tabby Usage Analytics(https://tabby.tabbyml.com/docs/administration/usage-analytics/) ·
Continue telemetry(https://docs.continue.dev/customize/telemetry) ·
Cline telemetry(https://docs.cline.bot/more-info/telemetry) ·
Roo Code events.ts(https://github.com/RooCodeInc/Roo-Code/blob/main/packages/types/src/events.ts) ·
Sourcegraph analytics(https://sourcegraph.com/docs/analytics)
