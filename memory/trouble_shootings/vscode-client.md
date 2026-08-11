# 트러블슈팅 — vscode-client

> 도메인: `deepassist-vscode/` — connection·executor·providers·webview (클라 도구 native 실행).
> 작성법·양식은 [README](README.md). 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-08-10 | [`spawn EPERM`에 재시도가 없다 + `echo` 마커가 `exit 1` **진짜 실패**를 success로 둔갑](#spawn-eperm에-재시도가-없다--echo-마커가-exit-1-진짜-실패를-success로-둔갑) | 해결·`0.1.33` |
| 2026-08-10 | 인터프리터를 하나도 못 잡으면 `{}`로 보고(`null`은 실측 수단 없음) (본문: [orchestration.md](orchestration.md#인터프리터를-하나도-못-잡음과-실측-자체가-없음을-구분-못-해-안내가-사라짐--exit-127-재발)) | 해결·`0.1.33` |
| 2026-08-10 | `WebSearch` "알 수 없는 도구" — 소스·빌드엔 핸들러가 있는데 사용자 PC 확장이 구버전 | 배포 불일치 — vsix 재설치로 해소 |
| 2026-08-07 | 없는 경로 첨부 차단(`attachPaths` 존재 검증) + bash 타임아웃을 서버가 실어 보냄 (본문: [tools.md](tools.md#없는-경로-반복-시도--glob-스키마가-path를-필수로-강제--한-턴에-도구-실패-6건)) | 해결·`0.1.32` |
| 2026-08-07 | [Edit `old_string` 매치 실패 — 힌트가 **추정**이라 모델이 틀린 원인을 따라감](#edit-old_string-매치-실패--힌트가-추정이라-모델이-틀린-원인을-따라감) | 해결·`0.1.31` |
| 2026-08-06 | [WebFetch가 HTTP 4xx의 **사유를 버린다** — 상태 코드만 보고 엔드포인트를 헤맴](#webfetch가-http-4xx의-사유를-버린다--상태-코드만-보고-엔드포인트를-헤맴) | 해결·`0.1.30` |
| 2026-08-05 | [`exit 1` 일괄 정규화가 **진짜 실패**까지 삼킨다 (`cat /없는경로`)](#exit-1-일괄-정규화가-진짜-실패까지-삼킨다-cat-없는경로) | 해결·`0.1.29` (아래 `0.1.26` 항목 보강) |
| 2026-08-05 | [WebSearch가 단발 503으로 끝난다 — 재시도 없음 + Bash 타임아웃이 서버보다 먼저 끊긴다](#websearch가-단발-503으로-끝난다--재시도-없음--bash-타임아웃이-서버보다-먼저-끊긴다) | 해결·`0.1.28` |
| 2026-08-05 | [감지용 `spawnSync`가 확장 호스트를 멈춘다 — 연결 직후 동기 정체](#감지용-spawnsync가-확장-호스트를-멈춘다--연결-직후-동기-정체) | 해결·`0.1.27` |
| 2026-08-05 | [`exit 1`(정상 신호)이 도구 실패로 승격돼 서버 WARNING이 도배](#exit-1정상-신호이-도구-실패로-승격돼-서버-warning이-도배) | 해결·`0.1.26` |
| 2026-08-05 | 인터프리터 실측을 환경 메타로 보고 (본문: [orchestration.md](orchestration.md#모델이-인터프리터-존재를-추측--bash-exit-127-python3-command-not-found)) | 해결·`0.1.26` |
| 2026-08-04 | [한국어 Windows에서 셸 출력·레거시 파일의 한글이 로 깨짐 (UTF-8 고정 가정)](#한국어-windows에서-셸-출력레거시-파일의-한글이-로-깨짐-utf-8-고정-가정) | 해결·`0.1.24` |
| 2026-08-03 | [프로바이더를 바꿔도 이전 프로바이더의 값이 그대로 적용됨](#프로바이더를-바꿔도-이전-프로바이더의-값이-그대로-적용됨) | 해결·`0.1.22`~`0.1.23` |
| 2026-07-30 | [서버 재시작 후 "연결됨"인데 쿼리가 안 나감 — 재연결 상태머신 붕괴](#서버-재시작-후-연결됨인데-쿼리가-안-나감--재연결-상태머신-붕괴) | 해결·`0.1.9` |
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

## `spawn EPERM`에 재시도가 없다 + `echo` 마커가 `exit 1` 진짜 실패를 success로 둔갑
- **날짜** 2026-08-10 · **기준 커밋** `19c6718` · **버전** `0.1.33` ·
  **교차** [tools.md](tools.md#bash-실패가-같은-형태로-반복--결과-본문에-유형별-안내를-주입127타임아웃128시그널) ·
  **선행 항목** [`exit 1` 일괄 정규화가 진짜 실패까지 삼킨다](#exit-1-일괄-정규화가-진짜-실패까지-삼킨다-cat-없는경로)
- 파일 `deepassist-vscode/src/executor/tool-executor.ts`(`bash()`의 `attachChild`·
  `SPAWN_RETRYABLE`·`_stdoutHasSubstance`)

### 증상
서버 로그에 서로 다른 두 종류가 함께 나왔다.

```
10:58:59 [delegated] WARNING: 도구 실패 상세 ← Bash: 도구 실행 오류 (Bash): spawn EPERM
15:35:29 [delegated] WARNING: ⚠️ 종료 코드: 1
         ===  ===
         Traceback (most recent call last): … FileNotFoundError: [Errno 2] … : ''
         ===  ===          ← 같은 실패가 계속 반복됨
```

### 원인
**(A) `spawn EPERM`** — `cp.spawn`이 OS 수준에서 거부됐다. 명령이 잘못된 것이 아니라
안티바이러스/EDR·그룹 정책이 자식 프로세스 생성을 **일시적으로** 막은 상황이다(Windows에서 흔함).
Write/Edit 경로엔 `_writeFileRobust`의 EPERM/EBUSY/EACCES 재시도가 이미 있었는데
**bash spawn에만 없어서**, 한 번 걸리면 잠깐 뒤면 성공했을 명령이 턴째로 실패했다.

**(B) `exit 1` 오분류** — 모델이 `echo "=== X ==="; python -c '…'`처럼 **구분자 echo와 실패
스크립트를 한 명령으로 묶어** 반복 실행했다. `exit 1` 판정은
`out.text.trim() ? null : _stderrLooksRealFailure(err.text)` 였는데, `echo`가 찍은 마커 한 줄
때문에 `out.text.trim()`이 참이 되어 **stderr의 `Traceback`/`FileNotFoundError`를 아예 보지
않고** success로 정규화했다. 근본 결함은 **"stdout에 무언가 있다"를 "실질 결과가 있다"로
오판**한 것 — `=== X ===` 같은 장식/구분자 라인은 결과가 아니다.

### 해결
- **(A)** spawn 로직을 `attachChild()` 헬퍼로 재구성해 **EPERM/EBUSY/EACCES면 재시도**한다
  (`SPAWN_RETRY_DELAYS_MS = [120, 400]`, 2회). 기존 종료 코드 분류는 그대로 두고 `close`
  핸들러를 헬퍼 안으로 옮겼을 뿐이다. ⚠ **타임아웃은 전체 경과 기준**이라 재시도로 연장되지
  않고(서버 왕복 상한과 어긋나면 아무도 안 읽을 명령이 계속 돈다), 재시도 대기 중 취소·
  타임아웃이 오면 **새 프로세스를 띄우지 않는다**. 상한을 소진하면 그대로 실패를 보고한다.
- **(B)** `_stdoutHasSubstance(stdout)`를 도입해 `out.text.trim() ?` 자리를 대체했다.
  `=`/`-`/`*`/`~` 3개 이상으로만 이뤄졌거나 그것으로 시작/끝나는 라벨 줄(`# ---`, `=== X ===`,
  `=== X`, `X ===`)만 장식으로 보고, **그 밖의 텍스트가 한 줄이라도 있으면 실질 있음**이다.
  판정 **순서는 뒤집지 않았다** — stdout에 실질 결과(pytest 리포트·tsc 진단)가 있고 stderr에
  치명 시그니처가 있으면 종전대로 정상 부산물(success)로 둔다.

### ⚠ 남은 위험과 방어
`_stdoutHasSubstance`가 실질 결과를 장식으로 오판하면 정상 부산물이 실패로 뒤집혀
`0.1.26`이 없앤 **WARNING 도배가 재발**한다. 그래서 장식 판정은 실측된 형태만 잡는 **보수적**
방향이고(모르면 "실질 있음"), 오판 시 손해가 큰 쪽으로 기울여 두었다. 클라 TS 테스트 인프라가
없어 단위 테스트 대신 **패턴 대조표**(pytest 리포트·tsc 진단·`ls` 목록·diff 헤더가 여전히
"실질 있음"인지)와 spawn 재시도 **상태머신 시뮬레이션**으로 확인했다.

### 교훈 (재발 방지)
- **같은 실패 코드를 다루는 경로가 둘이면 정책도 둘이 된다.** Write/Edit엔 EPERM 재시도가
  있는데 spawn엔 없던 것이 그랬다. 새 경로를 만들 때 **기존 경로가 이미 어떤 실패를 다루는지**
  먼저 볼 것.
- **"비었는가"와 "실질이 있는가"는 다른 질문이다.** 존재 여부로 묻는 가드는 장식·마커 한 줄에
  뚫린다 — 판정의 근거가 되는 값은 **의미 단위로** 정의할 것.
- **재시도를 넣을 땐 상위 예산(타임아웃·취소)과의 정합을 함께 검증한다.** 재시도가 타임아웃을
  연장하면 서버가 포기한 뒤에도 사용자 PC에서 명령이 계속 돈다.

---

## Edit `old_string` 매치 실패 — 힌트가 **추정**이라 모델이 틀린 원인을 따라감
- **날짜** 2026-08-07 · **기준 버전** `0.1.30` → **해결 `0.1.31`** ·
  **교차** [tools.md](tools.md) (같은 로그의 스풀 read 이슈)
- 파일 `src/executor/tool-executor.ts`
  (`_wsKey`·`_editWhitespaceTolerant`·`_editFallbackChain`·`_nearestLineDiff`·`_matchFailMessage`)

### 증상
`Edit`이 "`old_string`을 찾을 수 없습니다" 로 실패하고, 메시지에는 **CRLF/트레일링 공백 힌트**가
붙어 있었다. 모델이 그 힌트를 따라 고쳐 보내도 계속 실패했다.

### 원인
힌트가 **추정**이었고 실제 원인이 아니었다. 진짜 차이는 **줄 내부(mid-line) 공백**이다.

- `read()`가 줄 끝 공백을 `\s+$`로 제거해 보여주므로 모델의 `old_string`에는 그 공백이 없다.
- 기존 폴백 #1(`_editTrailingWsTolerant`)은 줄 끝 공백만 무시하는 **full-line 정확 비교**라
  `a  =  1` ↔ `a = 1` 같은 내부 공백 차이를 못 잡는다.
- 그래서 실패 메시지만 남는데, 그 메시지가 **틀린 원인**을 가리켜 모델이 헛다리를 짚었다.

### 해결
① 폴백 체인 확장 — `indexOf`(정확) → **#1 트레일링 공백** → **#2 공백 관용** → 실패.
`_editFallbackChain` 한 곳으로 모아 **Edit·MultiEdit가 같은 체인**을 쓰게 했다(한쪽만 고쳐
갈라지던 것을 막는다).

⚠ **관용을 넓히는 폴백은 오매치가 곧 파일 손상**이다. 상한을 둘 걸었다:
- **들여쓰기 깊이는 여전히 일치해야 한다**(`_wsKey` — 탭을 4칸 탭스톱으로 펼쳐 **열 수**로 비교).
  탭↔스페이스 스타일 차이는 흡수하되 깊이가 다르면 다른 줄이다. 들여쓰기를 통째로 무시하면
  Python·YAML에서 **엉뚱한 블록**에 매치된다.
- `replace_all`이 아닌데 2곳 이상 맞으면 **고르지 않고 모호로 보고**한다.

② 실패 메시지가 **추정 대신 실측을 보여준다** — `_nearestLineDiff`가 가장 비슷한 파일 줄을 찾아
`old_string`과 나란히, 공백을 눈에 보이게(`·`=스페이스, `→`=탭) 출력한다. 충분히 비슷한 줄이
없으면 **아무것도 지목하지 않는다**(없는 것을 있는 것처럼 가리키지 않는다). 그리고 힌트 유무와
무관하게 **"Read로 다시 읽고 짧은 고유 패턴으로 다시 만들라"** 를 항상 붙인다 — 파일이 이미
바뀌었을 가능성은 어떤 힌트로도 알 수 없고, 확인 수단은 다시 읽는 것뿐이다.

### 검증
`tsc --noEmit` 통과. **배포 소스에서 메서드를 잘라내** esbuild로 변환해 구동하는 하네스로 17케이스
(복사본이 아니라 실제 코드를 검증). **음성 대조 포함** — 같은 입력에 #1 단독은 `null`(실패)이고
#2가 붙어야 매치된다는 것을 테스트가 직접 확인한다. 상한 검증(들여쓰기 깊이 차이 거부·내용
불일치 거부·모호 보고)도 함께.
⚠ 유사도 문턱(0.6)은 실측으로 한 번 어긋났다 — 접두/접미 근사만으로는 `a = 1`↔`a  =  1`이
0.57이라 **정작 가장 필요한 케이스가 문턱 아래로** 떨어졌다. 비교 전 내부 공백을 축약해 고쳤다.

### 교훈 (재발 방지)
- **진단 메시지에 추정을 단정처럼 쓰지 마라.** 모델은 힌트를 사실로 받아들여 그 방향으로만
  고친다. 추정 힌트를 남기더라도 **실제 차이를 함께 보여주고**, 확인 수단(재Read)을 항상 준다.
- 관용적 매칭을 추가할 때는 **어디까지 관용할지의 상한을 코드에 고정**하고 그 상한을 테스트로
  지킨다. 상한 없는 관용은 "매치는 되는데 엉뚱한 곳을 고치는" 더 나쁜 실패로 바뀐다.

---

## WebFetch가 HTTP 4xx의 **사유를 버린다** — 상태 코드만 보고 엔드포인트를 헤맴
- **날짜** 2026-08-06 · **기준 버전** `0.1.29` → **해결 `0.1.30`** ·
  **교차** [orchestration.md](orchestration.md) · [tools.md](tools.md) (같은 로그 분석의 프롬프트/도구설명 쪽 조치)
- 파일 `src/executor/tool-executor.ts` (`_httpGet` 실패 분기)

### 증상
운영 로그에서 사내 REST API(`…/openAPI/v1` 등)를 web_fetch로 부른 모델이 경로를
`/openAPI/v1` → `/sheets/<id>` → `/sheet/<id>` → `/documents/<id>`로 **4번 바꿔가며** 전부
HTTP 400을 받고 끝났다. 도구는 정상 동작했다 — 서버가 요청을 거부한 것이다.

### 원인
`_httpGet`이 `!res.ok`일 때 **상태 코드만** 돌려주고 **응답 본문을 버렸다.** REST API는 4xx/5xx
사유(잘못된 경로·누락 파라미터·인증 헤더)를 본문 JSON에 담는 경우가 많은데, 그 사유가 모델에
도달하지 않으니 "거부됐다"까지만 알고 다음 행동을 정할 근거가 없었다. 남은 선택은 엔드포인트를
추측으로 바꿔보는 것뿐이고, 실측이 정확히 그 4회였다.

### 해결
실패 응답 본문을 **2048바이트 캡**으로 디코딩해 `[응답 본문]`으로 함께 보고한다.

- ⚠ **본문을 다시 읽지 않는다.** `bytes`는 `!res.ok` 검사 **전에** `_readCappedBytes`가 이미
  스트림을 소비해 읽어 둔다 — 실패 분기에서 `res`를 다시 읽으면 소진된 스트림이라 빈 값이 된다.
  이미 가진 버퍼를 `subarray(0, 2048)`로 잘라 `decodeHttpBody`에 넘긴다(charset 판별 재사용).
- 디코딩 실패는 삼키되 **상태 코드 보고는 그대로 남는다**(은폐 아님 — 정보가 줄 뿐 사라지지 않음).
- 캡이 두 겹(2048바이트 → 2000자)인 이유: 큰 HTML 에러 페이지가 모델 컨텍스트를 통째로 먹지 않게.

### 교훈 (재발 방지)
**실패를 보고할 때 "실패했다"만 남기고 서버가 준 사유를 버리지 마라.** 모델이 다음 행동을 정할
근거가 없으면 남는 행동은 추측 반복뿐이고, 로그에는 "도구를 여러 번 호출했다"만 남아 원인이
도구 쪽에 있는 것처럼 보인다. 응답 본문은 상한을 걸어서라도 전달한다.
⚠ 같은 로그의 나머지 4종(`read` 툴 입력 JSON 파싱 실패 · `ModuleNotFoundError` · f-string 밖 `!r`
SyntaxError · Edit `old_string` 불일치)은 **인프라 버그가 아니라** 모델이 생성한 JSON/코드 또는
사용자 PC 런타임 환경 문제였다 — vsix 버전과도 무관하다. 인프라 코드로 고칠 수 있는 것과
가이드로 재발만 억제할 수 있는 것을 **분류해서** 적는다(전부 코드로 막으려 하면 하류 방어 코드가 쌓인다).

---

## `exit 1` 일괄 정규화가 **진짜 실패**까지 삼킨다 (`cat /없는경로`)
- **날짜** 2026-08-05 · **기준 버전** `0.1.28` → **해결 `0.1.29`** · **상세 보고서**
  [`2026-08-05_barren-and-web-resilience.html`](../../docs/rev_history/2026-08-05_barren-and-web-resilience.html#exit1) ·
  아래 [`exit 1`(정상 신호)이 도구 실패로 승격돼 서버 WARNING이 도배](#exit-1정상-신호이-도구-실패로-승격돼-서버-warning이-도배)(`0.1.26`)의 **보강**
- 파일 `src/executor/tool-executor.ts` (`bash()` close 핸들러 · `_stderrLooksRealFailure`)

### 증상
`cat /없는경로`처럼 **명백히 실패한** 명령이 `success: true`로 보고된다.

### 원인
`0.1.26`이 exit 1을 **일괄** 정상 부산물로 낮췄는데, exit 1은 POSIX에서 과적재된 신호다.
실측: `ls`는 GNU coreutils에서 **2**(이미 실패로 잡힘)지만 `cat`·`cp`·`rm`·`mkdir`·`cd`의
"없는 경로", 권한 거부, 파이썬 예외/모듈 없음은 전부 **1**이다.
영향이 로그에 그치지 않는다 — `_delegate`가 `is_error=false`로 넘기므로 서버의 "산출물 없이
종료" 판정(`turn_failed_tool_ids`)이 **실패한 시도를 산출물 활동으로 센다.** 같은 날 고친
[orchestration 이슈](orchestration.md#실패한-도구-시도가-산출물로-위장--도구-실패-후-포기한-턴이-정상-턴으로-분류)의
Bash 쪽 입구다.

### 해결
세 조건이 **모두** 참일 때만 실패로 되돌린다:
`exit 1` **AND** `stdout 비었음` **AND** `stderr에 입증된 실패 시그니처`.

- 시그니처(실측): `No such file or directory` · `Permission denied` · `command not found` ·
  `No module named` · `Traceback (most recent call last)` · (⚠ 검증 §11) Windows `is not recognized as`.
- **`stdout 비었음` 가드가 재발 방지의 핵심**이다 — pytest·npm test·tsc는 결과를 stdout에 쏟고
  1로 끝나므로, 가드가 없으면 `0.1.26`이 없앤 WARNING 도배가 그대로 재발한다.
- 판정 방향은 단방향(오늘 success인 것 중 입증된 것만 failure로). 매치 실패 = 종전 동작.

### 검증
`tsc --noEmit` 통과. 실제 명령 18종을 돌리는 하네스로 확인(시그니처는 **소스에서 추출**해
복사본이 아니라 배포 코드를 검증): 18/18 통과. **음성 대조** — 수정 전 분류로는 7건이 틀린다
(`cat`/`cp`/`rm`/`mkdir`/`cd`/파이썬 예외/모듈 없음이 전부 success였다).
가드 검증 케이스 2건(stderr에 시그니처가 있어도 stdout이 있으면 benign 유지)도 포함.

### 교훈 (재발 방지)
- **"입증된 것만"은 양방향으로 적용된다.** `0.1.26`은 "실패로 올리는 것"에만 이 자격 심사를
  적용하고 "성공으로 낮추는 것"에는 적용하지 않았다 — 그래서 exit 1을 통째로 낮췄다.
  덮는 방향의 일괄 규칙도 은폐가 될 수 있다.
- **과잉 실패 보고와 과잉 성공 보고는 한 쌍이다.** 한쪽을 고칠 때 반대쪽으로 얼마나 갔는지
  **정상 케이스 하네스로 매번 확인**한다(이 항목의 음성 대조가 그 수단이다).
- 로케일 의존 매칭은 **우회임을 명시**한다 — 한국어 Windows PowerShell 폴백은 여전히 미탐이다.

---

## WebSearch가 단발 503으로 끝난다 — 재시도 없음 + Bash 타임아웃이 서버보다 먼저 끊긴다
- **날짜** 2026-08-05 · **기준 커밋** `bcab522`(직전) · **클라** `0.1.28` · **상세 보고서**
  [`2026-08-05_barren-and-web-resilience.html`](../../docs/rev_history/2026-08-05_barren-and-web-resilience.html#websearch)
- 파일 `src/executor/tool-executor.ts`(`webSearch`·`_httpGet`·`_parseDuckDuckGo`·`bash`) ·
  교차: [orchestration.md](orchestration.md#실패한-도구-시도가-산출물로-위장--도구-실패-후-포기한-턴이-정상-턴으로-분류)

### 증상
① DuckDuckGo의 일시적 503 하나로 web_search가 즉시 실패하고, 모델은 그 한 번의 실패를 보고
검색을 접은 뒤 예고문만 남기고 턴을 끝냈다(빈 턴).
② 서버는 위임 왕복을 300초까지 기다리는데(`TOOL_TIMEOUT`) 클라 Bash는 **120초**에 먼저 끊었다 —
빌드·테스트가 클라 쪽 타임아웃으로 죽었다.

### 원인
① `webSearch`가 요청을 **1회만** 보내고 어떤 실패든 그대로 반환했다. 재시도할 가치가 있는 실패
(5xx·429·네트워크·타임아웃)와 무의미한 실패(4xx·TLS·인터스티셜·서버 취소)를 구분하는 정보도
없었다(`_httpGet`이 상태코드를 문자열 메시지에 녹여 버렸다).
② 클라 기본 타임아웃 120s가 서버 상한(300s/1800s)과 정렬되지 않은 채 방치돼 있었다.

### 해결
- `_httpGet`이 `status`·`kind`(`http|network|timeout|abort|tls`)를 **사실 그대로** 돌려주고,
  재시도 여부는 호출부(`_isRetryableWebFailure`)가 정한다.
- `webSearch`는 엔드포인트 2종(`html.duckduckgo.com` → `lite.duckduckgo.com`)을 순회하며
  최대 3회, 1s→2s 지수 백오프로 재시도한다. 백오프 대기도 `tool_cancel`에 즉시 반응한다
  (`_sleep(ms, signal)`).
- 파서가 두 엔드포인트의 마크업을 모두 읽는다(`result__a`/`result-link`, 속성 순서·따옴표 무관).
  한쪽만 읽으면 폴백이 매번 "결과 0건"으로 돌아와 조용히 빈손이 된다.
- **DDG 봇 챌린지(`anomaly.js`, HTTP 202)를 따로 분류**한다. 이걸 "결과 0건"으로 처리하면
  레이트리밋이 "그런 검색 결과는 없다"로 둔갑한다.
- Bash 기본 타임아웃 120s → **300s**(서버 `TOOL_TIMEOUT`과 정렬), `args.timeout`은 1~1800s로 clamp.

### 검증
`tsc --noEmit` 통과. 파서는 두 엔드포인트의 실제 마크업 표본으로 하네스 검증(양쪽 동일 결과).
실측(데이터센터 IP): `html.duckduckgo.com` 200+결과 10건, `lite.duckduckgo.com` **202 봇 챌린지**
(GET·POST 동일). 웹 egress는 서버가 아니라 사용자 PC에서 나가므로 이 측정은 배포 환경을
대표하지 않는다 — lite를 빼지 않고 남기되 챌린지를 실패로 정직하게 보고하는 쪽을 택했다.
(클라 테스트 인프라는 착수하지 않기로 한 결정에 따라 자동화 테스트는 없다.)

### 교훈 (재발 방지)
- **오류를 문자열로만 돌려주면 상류가 판단할 수 없다.** 실패는 사실(상태코드·성격)을 구조로
  남기고, 정책(재시도할까)은 호출부에 둔다.
- **"결과 없음"과 "결과를 받지 못함"을 절대 합치지 마라.** 차단·레이트리밋을 결과 없음으로
  보고하면 모델이 사실과 다른 결론을 내고, 그 오류는 추적이 거의 불가능하다.
- **클라와 서버의 시간 상한은 한쪽만 고치면 반드시 어긋난다** — 짝을 이루는 값은 주석에 상대편
  출처(`deepassist/config.py`)를 적어 둔다.

---

## 감지용 `spawnSync`가 확장 호스트를 멈춘다 — 연결 직후 동기 정체
- **날짜** 2026-08-05 · **기준 버전** `0.1.26` → **해결 `0.1.27`** · **상세 보고서**
  [`docs/rev_history/2026-08-05_env-probe-and-exit-code.html`](../../docs/rev_history/2026-08-05_env-probe-and-exit-code.html) §6
- 파일 `src/executor/shell-detector.ts` · `src/util/workspace-metadata.ts` · `src/extension.ts`

### 증상
VSCode 기동 직후(서버 연결 시점) 편집기가 잠깐 굳는다. 리뷰에서 발견 — 사용자 신고 전이다.

### 원인
확장 호스트는 **단일 스레드**다. 그런데 감지 경로가 전부 `spawnSync`였다:

- `isWslUsable()` — `wsl -l -q`, 타임아웃 2.5초 (기존)
- `detectInterpreters()` — 셸 + `--version` ×3, 타임아웃 6초 (`0.1.26`에서 **새로 추가**)

둘 다 `onConnectionChange(connected)` → `buildWorkspaceMetadata()` 경로에 있어 **기동 직후에
몰린다.** 도는 동안 사용자의 타이핑·IntelliSense·다른 확장이 **전부 멈춘다.**

⚠ **내가 만든 회귀다.** `0.1.26`에서 인터프리터 실측을 넣으며 기존 `spawnSync` 관행을 그대로
따랐다 — "이미 그렇게 하고 있으니 괜찮겠지"가 판단 근거였고, 그건 근거가 아니다.

### 해결
`spawnCapture()`(비동기 · 타임아웃 · SIGKILL)를 만들고 감지 경로를 전부 비동기로 옮겼다.
`isWslUsable()`·`detectShell()`·인터프리터 실측이 모두 `Promise`를 돌려준다.

- 호출부 2곳: `tool-executor.bash()`는 이미 async라 `await` 한 줄, `extension.ts`는 콜백 안에서
  IIFE로 감싼다(⚠ 콜백 자체를 async로 만들면 `notifyState`가 반환값을 버려 미처리 rejection).
- 기다리는 동안 끊겼을 수 있으므로 전송 직전 `wsClient.isConnected`를 다시 본다.
- ⚠ `spawnCapture`는 **종료 코드로 stdout을 버리지 않는다.** 셸 스크립트는 마지막 명령의 상태를
  물려받는다 — `for` 루프의 마지막 `--version`이 실패하면 앞에서 찾은 인터프리터까지 버려진다.
  초안이 실제로 그랬고, 판정 근거를 **출력 줄**로 바꿔 고쳤다.

**검증(실측)** — 10ms 간격 타이머의 지연으로 이벤트 루프 정체를 잰다.

| | 소요 | 이벤트 루프 정체 |
|---|---|---|
| 수정 전 `spawnSync` | 131ms | **131ms** |
| 수정 후 `spawnCapture` | 152ms | **20ms** (3회 반복 19~22ms) |

**음성 대조**가 같은 하네스에 들어 있다 — 구 방식이 실제로 정체를 내는 것을 먼저 확인하고
비교한다. 잔여 20ms는 `uv_spawn`(fork/exec) 자체로 비동기로 없앨 수 없는 몫이다.
Linux/bash 기준이며 **Windows/WSL은 감소폭이 훨씬 크다**(PowerShell 콜드 스타트·정지 WSL은 초 단위).

### 교훈 (재발 방지)
- **단일 스레드 호스트에서 `spawnSync`는 "잠깐 기다리는 것"이 아니라 "전부 멈추는 것"이다.**
  서버 이벤트 루프에 대한 리포 불변식과 같은 이야기이고, 클라에도 그대로 적용된다.
- ⚠ **기존 코드가 그렇게 하고 있다는 것은 근거가 아니다.** 관행을 따라가면 원래 있던 결함을
  같이 복제한다 — 이번엔 2.5초짜리 옆에 6초짜리를 더했다.
- **부분 수정은 수정이 아니다.** 내 것만 async로 바꿨다면 Windows에서 6초→2.5초가 됐을 뿐이다.
  같은 경로의 기존 동기 spawn까지 걷어내야 실효가 생긴다.
- **비동기 전환은 판정 기준을 바꾼다.** `spawnSync`의 `status`를 그대로 옮기면 셸 루프의 종료
  코드에 걸려 결과를 버린다. 옮길 때 **무엇으로 성공을 판정하는지** 다시 정할 것.
- **정체는 재보다 재현이 쉽다** — 10ms 타이머 지연 측정 몇 줄이면 수치가 나온다. 체감으로
  논쟁하지 말 것.

---

## `exit 1`(정상 신호)이 도구 실패로 승격돼 서버 WARNING이 도배
- **날짜** 2026-08-05 · **기준 버전** `0.1.25` → **해결 `0.1.26`** · **상세 보고서**
  [`docs/rev_history/2026-08-05_env-probe-and-exit-code.html`](../../docs/rev_history/2026-08-05_env-probe-and-exit-code.html)
- 파일 `src/executor/tool-executor.ts` (`bash()` close 핸들러)

### 증상
Bash 도구를 쓸 때마다 서버 로그에 `도구 실패 상세 ← Bash …` WARNING이 쌓인다. 실제로는
정상 동작인데도 그렇고, **진짜 회귀가 이 노이즈에 묻힌다.**

### 원인
`code !== 0`이면 무조건 `success: false`로 만들고 있었다. 그런데 Unix에서 **`exit 1`은 오류가
아니라 정상 신호**로 널리 쓰인다:

- `grep` — 매치 없음
- `test` / `[ ]` — 조건 거짓
- 검증·린트 스크립트 — "불일치를 찾았다"

영향은 로그만이 아니다. `tools/delegated.py`의 `_delegate`가 `is_error=not success`로 SDK에
넘기므로 **모델도 "도구가 실패했다"로 읽는다** — 매치 없음과 실행 실패를 구분하지 못한다.

### 해결
`exit 1`만 **입증된 정상 부산물**로 분류해 `success: true`로 정규화했다. 출력에는
`⚠️ 종료 코드: 1`을 남겨 모델이 "0이 아니었다"를 여전히 인지한다.

| 종료 코드 | success | 근거 |
|---|---|---|
| `0` | `true` | 종전대로 |
| `1` | **`true`** (출력에 코드 표기) | grep 매치 없음·test 거짓·검증 불일치 — 정상 신호 |
| `2` 이상 | `false` | 오용·실행 오류 |
| `127` | `false` | 명령 없음 — 위 인터프리터 이슈가 이 코드로 드러난다 |
| `null`(시그널) · 타임아웃 | `false` | 비정상 종료 |

> ⚠ **후속 보강(`0.1.29`)** — 이 표의 `exit 1 → true`는 **일괄 규칙이라 과했다.** `cat /없는경로`
> 같은 진짜 실패도 1이다. 지금은 `stdout 비었음 + stderr 실패 시그니처`일 때만 실패로 되돌린다 →
> [위 항목](#exit-1-일괄-정규화가-진짜-실패까지-삼킨다-cat-없는경로).

### 교훈 (재발 방지)
- ⚠ **낮추는 것은 "정상 동작의 부산물임이 입증된 것"만**이다(루트 `CLAUDE.md` 최우선 원칙).
  여기서 그 자격이 있는 것은 **`exit 1` 하나뿐**이고, `2+`·`127`·시그널 종료는 그대로
  실패로 보고한다. "시끄러우니 다 낮추자"는 은폐다.
- **경고의 가치는 희소성에서 나온다.** 정상 경로에서 뜨는 경고는 경고가 아니라 배경 소음이고,
  그 상태에서는 진짜 사고가 나도 아무도 못 본다.
- **도구 결과의 success는 로그용 플래그가 아니다** — `is_error`로 모델에게 그대로 전달된다.
  분류를 틀리면 모델의 판단까지 틀어진다.

---

## 한국어 Windows에서 셸 출력·레거시 파일의 한글이 로 깨짐 (UTF-8 고정 가정)
- **날짜** 2026-08-04 · **기준 버전** `0.1.23` → **해결 `0.1.24`** · **상세 보고서**
  [`docs/rev_history/2026-08-04_client-text-encoding.html`](../../docs/rev_history/2026-08-04_client-text-encoding.html)
- 파일 `src/executor/text-encoding.ts`(신규) · `src/executor/tool-executor.ts`

### 증상
한국어 Windows 사용자에게서 Bash 도구 결과의 한글이 전부 ``로 나온다. `exit code`는 0이라
**도구는 성공으로 보고**되고, 서버·LLM에는 깨진 텍스트가 정상 결과로 올라간다. 실제 피해는
화면이 아니라 **에이전트가 한글 에러 메시지를 못 읽어 원인을 오진하는 것**이다.
일부 사용자에게만 나타난다.

### 원인
확장 전반이 "세상은 UTF-8"을 가정하고 있었다. 서로 다른 두 지점:

1. **셸 출력** — `child.stdout.on('data', d => stdout += d.toString())`. 인자 없는
   `Buffer.toString()`은 UTF-8 고정이다. WSL 배포판도 Git Bash도 없는 PC는
   `shell-detector`가 **PowerShell로 폴백**하는데, Windows PowerShell 5.1이 파이프로
   내보내는 바이트는 콘솔 코드페이지(한국어 Windows = **CP949**)다. UTF-8로 오해석하면
   한글 2바이트 시퀀스가 유효한 UTF-8이 아니라 전량 `U+FFFD`가 된다.
   → WSL/Git Bash 사용자는 UTF-8 출력이라 무증상. 이것이 "일부 사용자만"의 정체.
   - 입력 방향은 멀쩡했다(Node가 `CreateProcessW`에 UTF-16 커맨드라인을 넘긴다).
     "명령은 나가는데 결과만 깨진다"는 비대칭이 이 원인의 지문이다.
   - **별개의 결함이 겹쳐 있었다**: 청크마다 `toString()`을 부르면 멀티바이트 문자가
     **청크 경계**에서 잘려 UTF-8 환경(Linux·macOS 포함)에서도 그 글자가 깨진다.
2. **파일** — `fs.readFile(p, 'utf-8')`. 한국 기업 환경에 흔한 CP949 소스를 읽으면 한글이
   로 오고, `old_string`에 한글이 없으면 **Edit이 성공한다.** 그러면 쓰기가 파일 **전체**를
   UTF-8로 다시 써서 손상이 디스크에 확정된다. `_beforeContentCache`도 이미 손상된 문자열이라
   **되돌리기로도 복구되지 않는다.** VSCode 본체의 인코딩 자동 감지를 `fs` 직접 접근이
   우회하는 구조였다.

### 해결
`src/executor/text-encoding.ts` 신설 — 판별만 하고 **자동 변환은 하지 않는다**.

- **셸 출력**: 청크를 `Buffer[]`로 모아 종료 시 **한 번** 디코딩(`decodeProcessOutput`).
  엄격 UTF-8 → 실패 시 **실측한** 시스템 코드페이지 → 그것도 없으면 손실 UTF-8 **+ 경고 문구를
  출력에 실어 보낸다**. UTF-8을 먼저 시도하므로 WSL·Git Bash·Linux·macOS는 종전과 동일.
- **코드페이지는 `chcp.com` 1회 spawn으로 실측**(`shell-detector.isWslUsable`과 같은 캐시 패턴).
  UTF-8 디코딩이 실패했을 때만 호출되어 정상 경로 비용은 0. 문구는 로캘마다 다르므로
  latin1로 읽어 **끝의 숫자만** 취한다.
- **파일**: `decodeFileBuffer`가 BOM·UTF-16·UTF-8·레거시·바이너리를 판별하고 `editable`을 준다.
  `editable=false`면 **Edit/Write/MultiEdit를 거부**하고 UTF-8 변환 방법을 안내한다.
  Read는 올바른 인코딩으로 디코딩해 주되 헤더에 인코딩을 명시한다. Grep도 같은 경로를 탄다
  (전에는 레거시 파일에서 한글 패턴이 조용히 "결과 없음"이었다).
- UTF-8 BOM은 판별 시 떼고 **쓰기 시 복원**(`_withBom`) — 편집이 BOM을 삼키지 않게.

**검증** — 13건 하네스 통과. **음성 대조 포함**: 수정 전 방식(`c1.toString()+c2.toString()`)이
실제로 대체문자를 내는 것을 확인한 뒤 수정 후 복원을 확인했다. `TextDecoder('euc-kr')` 가용성도
실측(Node 20 full-icu / VSCode Electron 동일).

### 교훈 (재발 방지)
- **`Buffer.toString()`과 `fs.readFile(p,'utf-8')`은 "인코딩을 안 정한 것"이 아니라
  "UTF-8이라고 단정한 것"이다.** 멀티 OS 불변식("서버는 클라 OS를 가정하지 않는다")은
  경로·셸뿐 아니라 **인코딩**에도 적용된다.
- **코드페이지를 949로 박지 말 것.** 실측(`chcp`)하고, 모르면 **모른다고 출력에 남긴다.**
  근사 매핑은 "그럴듯하게 깨진" 텍스트를 만들어 원인 추적을 더 어렵게 한다.
- **스트림 청크는 문자 경계가 아니다.** 청크별 디코딩은 인코딩과 무관한 별개의 버그다.
- **인코딩을 자동 변환하지 말 것.** 레거시 파일을 UTF-8로 바꾸는 것은 사용자의 결정이고,
  조용히 바꾸면 빌드 스크립트·레거시 툴체인이 깨진다. 막고 알리는 쪽이 맞다.
- 이 코드베이스는 이미 `isWslUsable()`에서 `toString('utf16le')`로 인코딩을 명시하고 있었다 —
  **한 곳에서 알아낸 사실을 같은 도메인의 다른 경로에 전파하지 않으면 그대로 결함으로 남는다.**

### 후속 — 웹 본문도 같은 뿌리였다 (`0.1.25`, 2026-08-05)
`web_fetch`의 `_readCapped`가 **바이트를 수집한 그 자리에서** `TextDecoder('utf-8')`로
디코딩해 반환하고 있었다 — 그 지점에서는 응답 헤더를 볼 수 없어 **구조적으로 UTF-8을 단정할
수밖에 없는 배치**였다. EUC-KR로 서빙하는 국내 사이트 본문이 전부 로 왔다.

- `_readCappedBytes`가 **Buffer를 반환**하도록 바꿔 디코딩 책임을 헤더를 볼 수 있는 쪽으로 옮겼다.
- `decodeHttpBody`가 **Content-Type 헤더 → BOM → `<meta charset>` → 엄격 UTF-8** 순으로 판정한다.
  meta 폴백이 필수다 — 국내 레거시 사이트는 **헤더에 charset을 안 붙이고 meta로만 선언**하는
  경우가 많다(브라우저가 그걸 보고 렌더한다).
- ⚠ `TextDecoder('cp949')`는 **던진다**(표준 라벨은 `euc-kr`). 국내 사이트가 `charset=cp949`로
  선언하는 경우가 흔해 `CHARSET_ALIASES`로 흡수한다. **실측으로 확인한 것만** 넣을 것.
- 여기서도 **추측하지 않는다** — 선언이 없고 UTF-8도 아니면 손실 디코딩 + 경고다.
- 검증: 하네스 13건 추가(누적 26건), 음성 대조 포함. ⚠ 실제 EUC-KR 사이트 실측은 미완(네트워크 없음).

---

## 프로바이더를 바꿔도 이전 프로바이더의 값이 그대로 적용됨
- **날짜** 2026-08-03 · **기준 버전** `0.1.15` → **해결 `0.1.22`~`0.1.23`** · **설계 근거**
  [`docs/adr/0005-provider-scoped-settings.html`](../../docs/adr/0005-provider-scoped-settings.html)
- 파일 `src/providers/settings-view.ts` · `src/util/credential-store.ts` ·
  `webview/settings/main.js` · `src/connection/ws-client.ts` · `deepassist/llm/base.py`

### 증상
설정 패널에서 vLLM으로 URL·모델을 입력해 쓰다가 **OpenAI를 누르면 vLLM에서 넣은 값이 그대로
보이고 그대로 실행에 실린다**(사용자 신고).

### 원인
프로바이더는 둘인데 **값을 담는 칸이 하나씩만** 있었다 — `gtas.model`·`gtas.baseUrl`·키체인
`deepassist.apiKey`를 모든 프로바이더가 공유했다. 이미 증상은 알려져 있었고 대응도 있었지만,
그 대응이 **"프로바이더가 바뀌면 model·baseUrl을 지운다"**는 회피였다. 그래서
① **지우는 목록에 없던 API Key는 계속 따라다녔고**(OpenAI 키가 사내 vLLM 요청에 실림 —
ADR-0002가 막으려던 누출), ② 되돌아왔을 때 이전 프로바이더의 값도 함께 잃었으며,
③ 사용자에겐 여전히 "값이 따라온다"로 보였다.

### 해결
- **칸을 프로바이더별로 나눴다** — `gtas.providerConfigs`(모델) · 키체인 `deepassist.apiKeys`(키).
  섞일 저장소가 없으니 "전환 시 지운다" 보정을 함께 제거했다. 구 값은 `extension.ts`
  `migrateToProviderScopedSettings`가 1회 이관한다.
- **Base URL 입력란·설정 키를 폐기**했다. 서버 `resolve()`가 언제나 `.env`를 쓰고 클라가 보낸
  URL은 읽지 않는다(구버전 vsix가 보내도 무시 — 오히려 그쪽이 옳게 동작한다).
- 모델은 양쪽 모두 텍스트 입력("LLM 모델")으로 통일. LiteLLM 목록은 힌트로 강등했다가
  **`0.1.23`에서 폐기** — 유효성 안내 경로를 "연결 테스트" 하나로 모았다(힌트는 LiteLLM 조회,
  테스트는 프로바이더 엔드포인트라 실패 조건이 달라 서로 다른 말을 할 수 있었다).
- `session_init`마다 모델 칸을 서버 `default_model`로 되돌린다. **API Key는 되돌리지 않는다.**
- **`0.1.23`** — vLLM 엔드포인트는 패널에 표시하지 않는다(`capabilities.exposes_endpoint=False`).
  ⚠ UI에서 숨기는 게 아니라 **서버 `ui_meta()`가 `default_url`을 안 보낸다** — 숨기기만 하면
  주소는 `session_init`에 실려 webview에 도달하고 개발자 도구에서 그대로 보인다.

### 교훈 (재발 방지)
- **"전환 시 값을 지운다"가 나오면 대개 저장소 설계가 틀린 것이다.** 지우는 규칙은 지울 항목을
  하나 빠뜨리는 순간(여기선 API Key) 조용히 뚫린다 — 섞이면 안 되는 값은 **섞일 수 없는 자리에**
  둔다.
- **클라가 보낼 수 있는 값은 언젠가 stale이 되어 서버 `.env`를 이긴다.** 1회 마이그레이션으로
  청소해도 보낼 수 있는 한 다시 쌓인다(ADR-0004 → 0005의 경로). 서버 사실은 서버만 정하게 한다.
- **모든 프로바이더가 같은 값을 갖는 capability는 분기가 아니다** — UI·서버 양쪽에 죽은 갈래를
  남기므로 폐기한다. 반대로 **실제로 갈리는 판단은 클라에서 프로바이더 이름으로 분기하지 말고
  서버 capability로** 내려받는다(`exposes_endpoint`가 그 예).
- **감출 값은 "UI에서 숨기기"로 감춰지지 않는다** — webview로 보낸 순간 개발자 도구에 보인다.
  숨길 것이면 **보내지 않는다**.
- **같은 사실을 알려주는 UI 경로를 둘 두지 말 것** — 모델 유효성을 "목록 힌트"와 "연결 테스트"
  둘이 말하게 했더니 실패 조건이 달라 서로 어긋났다. 진단은 한 곳으로 모은다.
- 클라 설정 스키마를 바꾸면 **`package.json` version 상향 + 마이그레이션 + 재빌드**가 한 세트다.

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
