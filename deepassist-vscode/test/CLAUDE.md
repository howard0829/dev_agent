# 클라 계약 테스트 (`deepassist-vscode/test/`)

> `npm test`(node --test + jsdom, 네트워크 · VSCode 불필요) · `npm run check-types`. 기능별 고정 테스트 이름은 부모 [`CLAUDE.md`](../CLAUDE.md)와 `src/*/CLAUDE.md`의 각 절 끝에 있다.
> 방법론(음성 대조 · 동치 테스트): [`docs/concepts/webview-render-testing.html`](../../docs/concepts/webview-render-testing.html).

- ⚠ 렌더를 바꾸면 **음성 대조**로 판별력을 확인한다(수정 전 코드에서 실패하는가).
- `chat-render.test.js` — **실제 `webview/chat/index.html`을 jsdom에 띄우고** `main.js`를 평가한다(손으로 흉내 낸 DOM은 id 불일치를 놓친다). `GtasMarkdown`(marked · DOMPurify 자리) · `GtasDiff`는 스텁, `progress.js`는 실물을 올린 뒤 트래커 세 클래스만 스텁으로 덮는다(`realProgress`면 그대로). 대상은 렌더 배치다.
- `markdown-surface.test.js` — 그 배치에 스타일이 적용되는가(`theme.css` · `chat/styles.css` 실물 → `getComputedStyle`). jsdom에는 레이아웃이 없어 픽셀 · 오버플로 폭은 못 재고 원인 조건만 고정한다.
- `settings-render.test.js` — "서버 메타 → 입력란 형태" 계약. 이름이 아니라 **데이터**로 갈린다(ADR-0003).
- `markdown-sanitize.test.js` — 실물 marked + DOMPurify. ⚠ `ALLOWED_ATTR`에 넣는 것만으로는 속성이 살아남지 않는다(값이 `ALLOWED_URI_REGEXP`로 검사된다). 면제는 `ADD_URI_SAFE_ATTR`로 주되
  **`href`는 넣지 않는다.** `input`은 체크박스 전용이다(LLM 응답은 신뢰 대상이 아니다).
- `vsix-contents.test.js` — vsix에 실리는 파일의 허용 목록. 새 코드 파일을 실어야 하면 `ALLOWED`에 올린다.

## 하네스의 함정 (실측)

- `loadTs`로 번들을 올리기 **전에** vscode 스텁에 필요한 속성(`ViewColumn` 등)을 채운다(esbuild는 `import * as vscode`를 로드 시점의 복사본으로 만든다). 스텁에 기록장(`state.*`)을 더하면
  `__reset`에서도 비운다(앞 테스트의 흔적이 다음 테스트를 통과시킨다).
- 모듈이 `console.log`를 찍으면(ws-client) node:test 러너가 "Unable to deserialize cloned data"로 간헐적으로 죽는다 — `t.mock.method(console, 'log', () => {})`로 조용히 시킨다.
- identity 테스트는 `tls` · `child_process` · `fs`까지 모킹한다(함께 번들된 http-dispatcher가 OS 인증서 저장소를 실제로 읽는다). CA 조립 여부는 `caProbe.reads`로 센다.
- `posted`의 postMessage 객체는 jsdom realm의 것이라 `assert.deepStrictEqual`이 프로토타입 차이로 실패한다 — 원시값만 비교한다. 분할 동치 스냅샷은 숨긴 패널의 innerHTML을 비교하지 않는다
  (`hide()`는 내용을 지우지 않는다).
- jsdom(cssstyle)은 `border: none`을 longhand로 푼다 — `borderStyle === 'none'`으로 묻는다.
- `loadChat({ realProgress })`는 실물 progress.js 전에 `setInterval` / `clearInterval`을 무효화한다(1초 interval이 살아 있으면 프로세스가 끝나지 않는다).
- I/O 실패는 권한 비트(`chmod`)로 만들지 않는다 — 클라우드 세션은 root로 돌고 root는 모드 비트를 무시해 실패가 일어나지 않는다. `fs.promises`의 해당 호출을 **대상 경로에만** 실패하도록 바꿔 끼우고(`finally`에서 원복) 실패가 실제로 났는지를 전제 단언으로 센다(`sdk-transcript-sync.test.js`).
