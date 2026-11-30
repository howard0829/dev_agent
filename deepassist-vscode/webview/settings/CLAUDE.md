# 설정 패널 (`deepassist-vscode/webview/settings/`) — 짝 `src/providers/settings-view.ts`

> 계약(저장 칸 · `rag_api_key` · 키체인)은 부모 [`CLAUDE.md`](../../CLAUDE.md) "D. 설정과 자격증명", 저장소 내부는 [`src/util/CLAUDE.md`](../../src/util/CLAUDE.md).
> 결정: ADR-0003(프로바이더 추상화) · ADR-0005(프로바이더 단위 설정) · ADR-0006(모델 선택지). 고정: `test/settings-render.test.js` · `test/settings-server-url.test.js`.

## ⚠ 패널은 프로바이더 이름을 모른다 (ADR-0003)

- 보일 입력란은 서버의 `session_init.config.providers[].capabilities`(`needs_api_key` · `exposes_endpoint`)가 정한다. **`isVllm` / `isOpenAI` 분기를 다시 넣지 않는다**(프로바이더 추가마다 vsix 재배포).
- **하드코딩 기본값을 넣지 않는다.** 초기값의 유일한 출처는 서버 `.env`이고 비면 빈칸이 정상이다(`settings-view.ts` `_sendInit`도 같다).
- `exposes_endpoint=False`면 서버가 `default_url`을 **빈 값으로 보낸다** — UI에서 숨기는 것으로 바꾸지 않는다(주소가 webview에 도달한다).
- 모든 프로바이더가 같은 값을 갖는 capability를 추가하지 않는다(`editable_base_url` · `supports_model_listing`이 그래서 폐기됐다).
- ⚠ **서버 주소를 읽지도 쓰지도 않는다**(숨긴 빈 `#server-url` input이 저장 왕복에 실려 `gtas.serverUrl`을 지웠다).

## ⚠ 칸은 프로바이더 단위다 (ADR-0005)

- **모델 칸의 형태는 서버 데이터가 정한다**(ADR-0006): `providers[].models`가 있으면 드롭다운, 비면 텍스트 입력. 조회하지 않는다(`fetch_models`를 요청하지 않는다 — 서버 핸들러는 구버전 vsix용).
  "사용 가능" 목록 힌트를 되살리지 않는다. 목록 밖 저장값은 **첫 항목으로 보정**한다.
- **제어 세션의 `session_init`마다 모델 칸은 서버 `default_model`로 되돌아간다**(`setProvidersFromServer` — 그 밖의 탭은 프로바이더 메타가 달라졌을 때만, `SessionManager.applyProviders`). ⚠ 단, 고른 값이 방금 내려온 `models`에 있으면 유지한다(아니면 재연결마다 첫 항목으로 간다).
  **API Key는 되돌리지 않는다.**
- 저장 payload(`collect()`)의 모델은 `providerConfigs` **전체 맵**이다(현재 것만 보내면 전환 직전 값이 이벤트 순서에 따라 유실된다). pill 전환은 떠나는 프로바이더의 입력값을 먼저 거둔다
  (`captureCurrent`). API Key는 현재 것만 보낸다. `collect()`에 강제 공백 처리를 넣지 않는다.
- Base URL 입력란 · 설정 키를 되살리지 않는다.

## ⚠ 저장

- **저장은 `input` 자동 저장이다 — 저장 버튼을 만들지 않는다**(유실 조건을 "안 눌렀을 때"로 옮길 뿐이다). `input`(디바운스) + `change`(blur 즉시 확정)이고, 연결 테스트 버튼도 대기 중
  디바운스를 먼저 확정한다.
- ⚠ **"저장됨"을 낙관적으로 띄우지 않는다.** `persist_result`를 받은 뒤에만 띄우고, `_persistConfig`는 키체인 쓰기 + Global 설정 쓰기의 **실제 성공 여부**를 돌려준다.
- 기본 프로바이더 시드는 `globalState['deepassist.seededProvider']`로 "사용자가 안 바꿨는가"를 판정한다 — `gtas.llmProvider`가 미설정이거나 직전 시드값 그대로일 때만 새 `.env` 기본값으로 덮는다
  (표식을 지우면 재연결마다 사용자 선택을 덮는다).
