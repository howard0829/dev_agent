# 모듈: vscode-client (`deepassist-vscode/`)

> 세션 스코프 컨텍스트. 전체 지도는 [`docs/module-map.md`](../docs/module-map.md), 파급 규칙은
> 루트 [`CLAUDE.md`](../CLAUDE.md) "변경 시 확산" 표.

## ⚠ 재사용 코드 — 수정 전 계약 먼저 확인

이 확장은 형제 리포 **`../dev_agent_client/g-tas-vscode`를 그대로 가져온 재사용 코드**다. 명령/뷰/설정
ID는 `gtas.*`로 남아 있고(표시 이름만 DeepAssist로 리브랜딩), **서버와의 계약이 이 모듈의 존재 이유**다.
확장 내부 로직을 바꾸기 전에 서버 `protocol.py`·`CLIENT_TOOL_NAME`과의 호환을 먼저 확인할 것.

## 책임

- `src/connection/` — `ws-client.ts`(서버 WS), `auth.ts`. 서버는 `ws://<서버-IP>:8000`(localhost 아님).
- `src/executor/` — `tool-executor.ts`(위임 도구를 **자기 OS에서 native 실행**), `shell-detector.ts`,
  `dangerous-commands.ts`(위험 명령 차단은 **클라 책임** — 서버는 POSIX 셸 가정 안 함).
- `src/providers/` — chat/settings/status UI. `webview/` — 프론트(`chat/main.js` 등, 순수 JS + 로컬 lib).

## ⚠ 불변식: 중단 시 클라 리소스 회수

사용자가 **"종료"/"재연결"** 을 누르면 사용자 PC에서 돌던 위임 도구도 함께 멈춰야 한다 —
아무도 결과를 읽지 않을 빌드/검색이 계속 도는 것을 막는다. 담당이 갈린다:

- **"종료"** → 서버가 `tool_cancel {id}`을 보낸다 → `ToolExecutor.cancel(id)`.
- **"재연결"/연결 끊김** → **소켓이 없어 서버는 통지할 수 없다.** 클라가 스스로 회수해야 한다:
  `wsClient.onConnectionChange`에서 `connected === false`면 `ToolExecutor.cancelAll()`.

`ToolExecutor._inflight`(id→`{ctrl, tool}`)가 근거다. 중단을 **실제로 반영하는 도구는
`ToolExecutor.ABORTABLE`에 등재된 것뿐**이다 — Bash=SIGKILL, WebSearch/WebFetch=fetch abort,
Glob/Grep=walk·파일 루프에서 `signal.aborted` 검사 후 부분 결과 반환. 나머지(Read/Write/Edit·
VSCode API 계열)는 밀리초 단위로 끝나거나 취소 가능한 API가 없어 제외한다.
`cancel()`은 `'aborted' | 'not-abortable' | 'not-found'`를 돌려주고 확장이 그대로 로그에
쓴다 — **로그가 사실과 어긋나지 않게** 하는 것이 이 반환값의 목적이다.
**취소돼도 `tool_result`는 그대로 보낸다** — 서버가 부수효과(수정 파일·diff)만 흡수하기 때문.
새 장시간 도구를 추가하면 `execute()`에서 `abort.signal`을 넘기고 **`ABORTABLE`에도 등재**할 것
(둘 중 하나만 하면 신호가 무시되거나 로그가 거짓말을 한다).
서버 쪽 전체 규칙: [`deepassist/ws/CLAUDE.md`](../deepassist/ws/CLAUDE.md) "불변식: 사용자의 중단 조작".

## 넘으면 안 되는 계약 (서버와의 seam)

- **와이어 필드명** — 서버 `deepassist/protocol.py`의 `MessageType`/payload 필드와 **완전 일치**.
  1글자만 달라도 서버가 조용히 무시/오동작.
- **도구명** — 서버 `config.CLIENT_TOOL_NAME`이 보내는 `tool_name`(`Bash`/`Read`/…)을 `tool-executor`가
  그대로 기대. 이름이 어긋나면 도구 실행 실패.
- 위임 도구 결과 형태(`output`·`success`·`side_effects.{modified_files,diffs,created_files}`)는
  서버 `_delegate`가 파싱한다.

## 자주 하는 작업

- 확장을 바꾸면 **`package.json`의 version을 직접 올려야** VSCode가 업데이트로 인식(같은 버전 vsix는
  갱신 안 됨). `build_client.sh`는 기록된 버전 그대로 빌드한다(자동 증가·`NO_BUMP` 없음).
- 설치 후 webview 캐시로 **Reload Window**가 필요할 수 있다.

## 빌드

```bash
./build_client.sh          # deepassist-vscode/ → .vsix (Node 20 LTS+)
```
빌드는 형제 리포로 폴백 가능(`EXT_DIR`로 대상 지정). 서버 계약 변경과 짝지어 검증할 것.
