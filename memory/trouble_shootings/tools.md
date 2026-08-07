# 트러블슈팅 — tools

> 도메인: `deepassist/tools/` — 위임 MCP(`delegated`) + knowledge MCP(`knowledge`) 정의.
> 도구 이름·클라이언트명·비활성 내장의 SSOT는 `tools/registry.py`. 작성법·양식은 [README](README.md).
> 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-08-07 | [CLI가 서버에 spool한 도구 결과를 read하면 실패 — 서버 경로를 클라에 위임](#cli가-서버에-spool한-도구-결과를-read하면-실패--서버-경로를-클라에-위임) | 해결 (스풀 직접 읽기) |
| 2026-08-06 | 모델 생성 `python -c` 코드의 SyntaxError(`!r`)·`ModuleNotFoundError` — bash 도구 설명 보강 (본문: [vscode-client.md](vscode-client.md#webfetch가-http-4xx의-사유를-버린다--상태-코드만-보고-엔드포인트를-헤맴)) | 억제 (도구 설명) |
| 2026-07-29 | [RAG 도구가 이벤트 루프를 막아 다중 클라이언트 전체가 정지](#rag-도구가-이벤트-루프를-막아-다중-클라이언트-전체가-정지) | 해결 |

---

## CLI가 서버에 spool한 도구 결과를 read하면 실패 — 서버 경로를 클라에 위임
- **날짜** 2026-08-07 · **기준 커밋** `c3b7a20` · **교차** [orchestration.md](orchestration.md)
- 파일 `deepassist/tools/delegated.py`(`_is_server_spool_path`·`_read_server_spool`) ·
  `deepassist/orchestrator.py`(`[L-4 정정]` 주석) · 테스트 `tests/test_spool_read.py`

### 증상
`Read c:\home\ssdeng\…\tool-results\….txt` → "파일 없음". 경로가 **리눅스 절대경로인데
`c:\home\…`로 둔갑**해 있다. 실제 파일은 서버에 91,803바이트로 **존재**했다.

### 원인 (3단계 연쇄)
1. Claude Code CLI가 큰 MCP 도구 결과를 **서버 디스크**에 spool한다 —
   `<CLAUDE_CONFIG_DIR>/projects/<슬러그>/<SDK 세션id>/tool-results/…` — 그리고 그 **서버 경로를
   모델에게 노출**한다.
2. 모델이 이전 결과를 재참조하려고 그 경로를 `read`에 넘긴다.
3. `read`는 **클라이언트로 위임**된다. 그 파일은 서버에만 있으므로 위임할 대상 자체가 없고,
   Windows 클라가 절대 POSIX 경로를 드라이브 경로로 오판해 "없음"으로 끝난다.

### 해결
`_delegate` 진입부에서 **`read` + 스풀 경로**인 경우에만 위임을 우회해 서버에서 직접 읽는다.

- **소유 판정이 핵심**이다. `projects/` 아래에는 이 서버에 붙은 **모든 사용자**의 스풀이 함께
  쌓인다(`AGENT_CWD`가 고정이라 슬러그도 공유). 경로 **모양**만 보고 열어주면 남의 도구 결과를
  읽어주는 통로가 된다 → 판정 키는 `Session.sdk_session_ids`(이 세션이 본 메인·서브에이전트 id 전부).
- `realpath`로 심볼릭 링크·`..`를 먼저 접는다. 문자열 prefix 검사만 하면
  `…/tool-results/../../../etc/passwd`가 통과한다.
- 파일 IO는 `asyncio.to_thread`로 offload(단일 루프 · 다중 클라). 본문 상한 20만 자,
  잘리면 **잘렸다고 밝힌다**. `turn_tool_calls`도 위임 경로와 똑같이 올린다 —
  빠뜨리면 barren("산출물 없이 종료") 판정이 이 활동을 못 본다.

### 후속 — 회수 범위 확장 (2026-08-07, 같은 날)
처음엔 **읽기만 고치고 정리는 남겨 두었다.** 그 상태의 문제: `Session.release()`가 트랜스크립트
`<세션id>.jsonl`만 지우고 **같은 이름의 디렉토리 `<세션id>/`는 아무도 안 지웠다** — 접속마다
무기한 누적(실측: 세션 1개가 49MB, 개발 머신 한 대에 스풀만 65MB). 내용이 사용자 파일 본문·
검색 결과·명령 출력이라 트랜스크립트와 성격이 같은데 **절반만 회수하던 상태**였다.

→ `Session.spool_dirs()`를 추가해 `release()`가 **한 쌍을 함께** 지운다. 판정 키는 그대로
`sdk_session_ids`. 기능 손실은 없다(연결이 끝나면 `sdk_session_id`가 사라져 연결 간 resume
자체가 불가 — 둘 다 이미 안 쓰이는 파일이다).

⚠ **`rmtree`는 파일 삭제와 파장이 다르다.** 안전장치 세 겹을 유지할 것:
① 디렉토리 이름이 **uuid 형식**인 것만 — sid는 SDK가 준 외부 문자열이다.
② **심볼릭 링크 제외** ③ `realpath`가 `projects/` 아래인지 재확인.
**음성 대조로 판별력을 확인했다**(수정 전 방식에 같은 입력):
- 형식 검사가 없으면 `sid="*"`가 프로젝트 안의 **다른 디렉토리를 실제로 삭제**했다.
- realpath 검사가 없으면 프로젝트 디렉토리가 심볼릭 링크일 때 **`projects/` 밖의 트리가
  삭제**됐다.
- (심볼릭 링크 자체는 `shutil.rmtree`가 원래 거부한다 — 이 겹은 데이터 손실이 아니라
  **오류 로그**를 막는다. 셋의 역할이 서로 다르다는 것을 알고 유지할 것.)

### 교훈 (재발 방지)
- **"위임 도구는 전부 클라에서 돈다"는 전제에 예외가 생겼다.** SDK/CLI가 서버 디스크에 무언가를
  쓰고 그 경로를 모델에게 노출하면, 그 경로는 클라에 위임할 수 없다. 새 예외를 만들 때는
  **경로 모양이 아니라 소유권**으로 판정할 것 — 다중 사용자 서버에서 모양은 모두가 공유한다.
- 증상이 "Windows 경로로 둔갑"처럼 보여도 **경로 변환 버그가 아니었다.** 파일이 어느 머신에
  있는지부터 확인하면 3단계 연쇄가 한 번에 보인다.

---

## RAG 도구가 이벤트 루프를 막아 다중 클라이언트 전체가 정지
- **날짜** 2026-07-29 · **기준 커밋** `83b332b` · **교차** [ws-transport.md](ws-transport.md) · **상세 보고서** `docs/rev_history/2026-07-29_turn-lifecycle-and-multiclient.html`

### 증상
다중 클라이언트 동시 접속 정밀 검증 중 발견. 한 클라이언트가 `mcp__knowledge__rag_search`를
호출하는 동안 **다른 모든 클라이언트가 멈췄다.** 실측: 2초짜리 검색 = 이벤트 루프 지연 2053ms,
다른 클라의 ping 왕복 2006ms(유휴 기준선 51ms).

### 원인
`knowledge._make_knowledge_tool`의 `_handler`는 `async def`였지만, 내부 `_call`이
`rag.search.search_knowledge(...)`를 **동기로 그대로 호출**했다. DeepAssist는 단일 이벤트 루프에
다수 클라이언트를 태우므로, 이 CPU 작업(FAISS 조회 + CrossEncoder 리랭킹, 첫 호출은 모델 로드까지)이
도는 동안 WS 수신 루프·위임 왕복·heartbeat·**중지 요청**이 전부 정지했다.
(`from rag import search` 지연 import가 langchain·faiss·sentence-transformers를 끌어오는 첫 호출이 최악.)

부가로 `rag/`는 **락 없는 모듈 전역 상태**를 쓴다 — `rag.search._rag_cache`(DB 캐시),
`rag.base._reranker_model`(리랭커). 스레드로 옮기기만 하면 동시 캐시 미스 시 같은 인덱스/모델을
중복 로드하고 딕셔너리를 동시에 갱신하게 된다.

### 해결
- `_call`을 async로 바꾸고 `asyncio.to_thread(_call_sync, ...)`로 offload(지연 import 포함).
- `_call_sync`를 `_rag_lock`(**`threading.Lock`**)으로 감싸 호출을 직렬화 — `rag/`는 재사용 코드라
  손대지 않고 이쪽에서 보호한다. `asyncio.Semaphore`를 쓰지 않은 이유: SDK가 in-process MCP
  handler를 WSHandler와 다른 이벤트 루프/스레드에서 호출할 수 있어(ws/bridge.py) 루프에 묶인
  동기화 객체는 깨진다.
- `tools/CLAUDE.md`에 "서버직접 도구는 이벤트 루프를 막지 마라" 불변식 신설.

### 검증
동시 접속 하니스 17/17. 루프 지연 **2053ms → 63ms**, 다른 클라 ping 2006ms → 58ms.
3대 동시 RAG 호출 시 rag 동시 진입 최대 1(직렬화 확인), 3대 모두 정상 완료, 루프 지연 54ms.
같이 확인된 것(이상 없음): 세션 작업 디렉토리·`sdk_session_id`·부수효과·`agent_complete` 귀속 격리,
위임 요청 id 전역 유일(오배정 불가), 한 클라의 중지/끊김이 다른 클라에 무영향.

### 교훈 (재발 방지)
- **단일 이벤트 루프 = 한 클라의 동기 작업이 전원의 장애다.** 서버직접 도구(위임하지 않는 것)에
  동기 라이브러리를 쓸 땐 무조건 `asyncio.to_thread`. 무거운 **지연 import도 스레드 안에** 둘 것.
- 재사용 코드(`rag/`)의 전역 상태를 스레드로 노출시키기 전에 **락을 어디서 잡을지 먼저 정하라.**
  남의 모듈을 고치는 대신 호출측에서 직렬화하는 편이 경계를 지킨다.
- SDK handler는 **다른 루프/스레드에서 호출될 수 있다** — 동기화 객체는 루프에 묶이지 않는
  `threading` 계열로.
- 성능/블로킹 측정에서 **관측 태스크를 작업 직후 취소하지 마라.** 지연이 기록되기 전에 죽어
  "통과"로 오독된다(이 이슈도 첫 측정에서 그렇게 놓칠 뻔했다).
