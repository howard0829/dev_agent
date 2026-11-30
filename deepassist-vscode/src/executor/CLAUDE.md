# 도구 실행 (`deepassist-vscode/src/executor/`) — `tool-executor.ts` · `shell-detector.ts` · `text-encoding.ts` · `dangerous-commands.ts` · `turn-changes.ts`

> 위임 도구를 **사용자 PC에서 native로** 실행한다. 셸 감지 · 위험 명령 차단은 클라 책임이다. 도구명은 서버 `config.CLIENT_TOOL_NAME`, 결과 형태(`output` · `success` ·
> `side_effects.{modified_files,diffs,created_files}`)는 서버 `_delegate`와의 계약이다. 이유의 상세는 각 파일 머리말 · JSDoc에 있다.
> 부모 [`CLAUDE.md`](../../CLAUDE.md): "수정 파일"(`turn-changes.ts`) · "도구 결과에는 바이트 상한이 있다" · "egress HTTP는 한 곳에서" · "이미지 첨부" · "중단 시 클라 리소스 회수".
> 서버 짝 [`deepassist/tools/CLAUDE.md`](../../../deepassist/tools/CLAUDE.md) · 경위 [`memory/trouble_shootings/vscode-client.md`](../../../memory/trouble_shootings/vscode-client.md).

## ⚠ 확장 호스트에서 동기 spawn 금지

확장 호스트는 **단일 스레드**다. 막히면 PONG을 못 보내 **서버가 연결을 끊고 실행 중인 턴을 취소한다**([`docs/concepts/websocket-keepalive-layers.html`](../../../docs/concepts/websocket-keepalive-layers.html)).

- 출력을 모아 받는 하위 프로세스는 `shell-detector.spawnCapture()`(비동기 · 타임아웃 · SIGKILL)로 띄운다(직접 호출은 `bash()`의 스트리밍 `cp.spawn`뿐, 동기 spawn은 `text-encoding.ts`의 `chcp.com` 하나). `detectShell()` · `isWslUsable()` · 인터프리터 실측은 셋 다 async다.
- `spawnCapture`는 **종료 코드로 stdout을 버리지 않는다**(판정은 호출부 몫).
- 예외는 `text-encoding.systemLegacyEncoding()`의 `chcp.com` 하나다. 전제가 깨지면 함께 비동기로 바꾼다.
- **셸 감지의 SSOT는 `shell-detector.ts`다** — 다른 곳에서 다시 감지하지 않는다.

## ⚠ Glob · Grep

- walk 예산(방문 수 · 총 시간 · 디렉토리당 readdir, 넘으면 부분 결과)과 루프 양보를 지우지 않는다(행 걸린 마운트 · heartbeat).
- `SKIP_DIRS`의 빌드 · 벤더 항목(out · obj · bin · target · vendor · third_party · CMakeFiles 등)과 `cmake-build*` · 점 디렉토리 접두 건너뛰기를 지우지 않는다(SPDK/DPDK/kernel류 트리에서 walk가 폭주한다).
- 패턴 문법은 `**` · `*` · `?` · `{a,b}`(중첩 가능)이고 Grep의 `include`도 같은 `globToRegex`를 쓴다. 대안은 정규식 `(?:a|b)`로 바꾼다 — 패턴을 펼치지 않는다. 고정: `test/glob-braces.test.js`.

## ⚠ 종료 코드 분류 (`bash()`)

**`exit 1`만** `success: true`로 낮춘다(grep 매치 없음 · test 거짓 — 실패로 보고하면 서버 WARNING이 도배되고 `is_error`가 모델을 오도한다).

- **`2` 이상 · `127` · 시그널 종료(`code=null`) · 타임아웃은 그대로 실패다.** 자격은 "정상 부산물임이 **입증된** 것"에만 준다(넓히면 은폐). 성공으로 분류해도 종료 코드는 출력에 남긴다.
- `exit 1`이어도 **stdout에 실질 결과가 없고**(`_stdoutHasSubstance`) **stderr에 입증된 실패 시그니처**(`EXIT1_FAILURE_SIGNATURES` → `_stderrLooksRealFailure()`)가 있으면 실패다.
  - **stdout 가드를 빼지 않는다**(pytest · npm test · tsc는 결과를 stdout에 쏟고 1로 끝난다). 가드는 "비었는가"가 아니라 "실질이 있는가"다 — 장식 줄(`===` · `---` · `***` · `~~~`)만 거른다.
  - **시그니처는 실측한 것만** 더하고 매번 **음성 대조**(정상 부산물이 여전히 success인가)를 한다.
  - 로케일 의존은 **남은 우회**다(지역화된 메시지는 미탐 = 종전 동작). 근본 원인은 종료 코드만으로 구분할 수 없다는 것이다.
- `attachChild()`의 `SPAWN_RETRYABLE`(`EPERM` · `EBUSY` · `EACCES`, 2회 재시도)은 Write/Edit의 `_writeFileRobust`와 같은 집합이다 — **한쪽만 바꾸지 않는다.** 재시도는 타임아웃을 연장하지 않는다.

## ⚠ 출력 문구는 서버의 계약이다 — 바꾸면 같은 커밋에서 서버도

- `⚠️ 종료 코드: ${code}`(null이면 `"null"`) · `❌ 명령 타임아웃 (…초 초과)` ↔ 서버 `tools/delegated._maybe_bash_hint`(`tests/test_bash_hint.py`).
- grep · glob 0건 문구 `일치하는 결과가 없습니다` · `일치하는 파일이 없습니다` ↔ 서버 `_EMPTY_SEARCH_HINTS`, `❌ 파일을 찾을 수 없습니다` ↔ 서버 `_MISSING_HINTS`(둘 다 대조 테스트가 없다 — 바꾸면 서버 안내가 조용히 사라진다).
- 서버가 넘기는 것 밖의 인자를 handler가 받게 하면 서버 `delegated._CLIENT_EXTRA_ARGS`도 같은 커밋에서 맞춘다.
- `read()` 헤더 `📄 <경로> (줄 1-500/3000)` · `(줄 1-500, 대용량 …` ↔ 서버 `_read_continuation_hint`(`_READ_RANGE` · `_READ_RANGE_LARGE`, `tests/test_tool_range_args.py`). 범위 인자 이름은 서버 `tools/registry.py`와 한 세트다.
- 이미지 `read`는 헤더가 다르고(`🖼 <경로> (이미지 image/png · 1280×720 · 412KB)` — `_READ_RANGE`에 걸리지 않는다) 결과에 `image` 필드를 싣는다. 판별은 앞부분 바이트(`sniffImage` ↔ 서버 `_sniff_image`)이고
  광고가 없는 연결은 이 분기를 타지 않는다. 고정: `test/read-image.test.js`.

## ⚠ 인코딩을 UTF-8로 단정하지 않는다 (`text-encoding.ts` 한 곳에서 판별)

한국어 Windows에서 WSL · Git Bash가 없으면 PowerShell 출력은 CP949다. `Buffer.toString()` · `fs.readFile(p, 'utf-8')`을 직접 쓰지 않는다.

- **하위 프로세스 출력**: 청크를 `Buffer[]`로 모아 **종료 때 한 번** `decodeProcessOutput`한다(청크마다 디코딩하면 멀티바이트가 경계에서 잘린다).
- **파일 읽기**: `_readTextFile` / `decodeFileBuffer`. `editable=false`(레거시 · UTF-16 · 바이너리)면 **Edit/Write/MultiEdit를 거부한다**(UTF-8로 덮어쓰면 비가역 손상).
  5MB 초과의 스트리밍 경로는 앞부분(`_readHead`)으로 먼저 판별하고 UTF-8이 아니면 거절한다.
- **인코딩을 자동 변환하지 않는다. 코드페이지를 949로 박지 않는다** — `chcp`로 실측(1회 캐시)하고 모르면 모른다고 출력에 남긴다.

## ⚠ 중단 — `ABORTABLE`

- 중단을 실제로 반영하는 도구는 **`ToolExecutor.ABORTABLE`에 등재된 것뿐**이다. 새 장시간 도구는 `abort.signal`을 넘기고 **등재도 한다**(하나만 하면 신호가 무시되거나 로그가 거짓말을 한다).
- `cancel(id)`의 반환값(`'aborted' | 'not-abortable' | 'not-found'`)을 호출부가 그대로 로그에 쓴다. **취소돼도 `tool_result`는 보낸다.** 실행기는 세션 단위다.

## 웹 도구 (`web_search` · `web_fetch`)

모든 웹 egress는 **클라 PC에서** 난다. HTTP는 `_httpGet` → `util/http-dispatcher.ts`의 `getProxyDispatcher(targetUrl)`만 쓴다. 인터스티셜 감지(`_looksBlocked`) · 사설 주소 거부(`_isBlockedHost`)를 지우지 않는다(근거는 JSDoc). 서버 쪽 선언 · 지침은 `deepassist/tools/CLAUDE.md` "웹 도구". 바꾸면 version 상향.
