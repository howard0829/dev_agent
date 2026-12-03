# 자동 업데이트 (`deepassist-vscode/src/update/`) — `version.ts` · `update-notice.ts` · `installer.ts` · `cli-target.ts`

> 서버가 게시한 vsix가 설치본보다 높으면 `session_init.client_update`로 알리고 설치한다(ADR-0008). version을 올리는 규칙 · 빌드와 게시 · vsix에 싣는 파일은 부모 [`CLAUDE.md`](../../CLAUDE.md)
> "`version`은 배포 조건" · "빌드"에 있다. 서버 쪽: `build_client.sh` → `main.py` `/api/client/*` → `client_dist.read_manifest`(매니페스트는 신뢰 경계 밖).
> 결정 [`docs/adr/0008-server-hosted-client-update.html`](../../../docs/adr/0008-server-hosted-client-update.html) · 점검표 [`docs/ops/client-update-test.html`](../../../docs/ops/client-update-test.html) ·
> 경위 [`memory/trouble_shootings/vscode-client.md`](../../../memory/trouble_shootings/vscode-client.md).

## ⚠ 판정 · 알림 (`version.ts` · `update-notice.ts`)

- `version.ts`에 **`vscode`를 import하지 않는다**(순수해야 `test/update-version.test.js`가 번들해 돌린다).
- 폴링 타이머를 추가하지 않는다(`session_init`으로 충분, 수동 확인 `gtas.checkForUpdate`).
- 노브는 `gtas.autoUpdate` **하나**다(`prompt` / `auto` / `off`, 판정 시점에 읽는다). `off`여도 **서버 최소 요구(`min_version`) 미달이면 알린다.** `auto`는 건너뛴 버전을 설치하지 않되 최소 요구 미달이면
  건너뛰기를 무시하고, 설치 실패도 알린다. 수동 확인은 **항상 묻는다.**
- **턴 실행 중에는 리로드를 제안하지 않는다**(리로드가 WS를 끊어 턴이 취소된다). 미룬 제안은 **턴 종료와 재접속 양쪽**에서 다시 묻는다.
- **다시 로드한 창의 버전 대조(`checkAppliedAfterReload`)를 지우지 않는다** — "명령이 0으로 끝났다" ≠ "새 버전이 돈다".

## ⚠ 내려받기 · 검증 (`installer.ts`)

- **다운로드 호스트는 매니페스트가 정하지 않는다.** 붙어 있는 서버 주소에서만 파생하고 `download_path`의 절대 URL은 무시한다. 리다이렉트는 **같은 호스트로만** 따른다.
- **검증(sha256 · 크기)을 통과한 것만 설치한다.**
- **기대값은 내려받기 직전에 새로 얻는다**(`update-notice.refreshed` → `manifest_path` 재확인 · `normalizeUpdateInfo`) — 접속 시점의 값을 쓰면 그 사이의 재게시에 "크기 불일치"로 그 창이 갇힌다.
  **재확인 결과가 설치본보다 높지 않으면 설치하지 않는다**(동의 없는 다운그레이드). 재확인 구간에도 진행 표시를 한다.
- **실패는 단계로 갈라 알린다**(`InstallOutcome.stage` — `download`면 설치는 시도조차 않았다).

## ⚠ 설치 경로 — 내장 → CLI → 수동

- `workbench.extensions.installExtension`은 **폐쇄망에서 실패한다**(갤러리에 붙는다). 세 경로의 순서와 실패 경로(파일 보존 + `Install from VSIX...` 안내 + 명령 복사)를 지우지 않는다.
- **오류 문구로 갈라 태우지 않는다**(`No Servers`는 버전에 따라 바뀐다). 언제나 CLI(`code --install-extension <vsix> --force`)를 시도하고 실패하면 **양쪽 사유를 합쳐서** 낸다.
- **CLI 탐색의 출발점은 `process.execPath`**다(PATH가 아니다). **`execPath` · `appRoot`에서 만든 후보는 절대 경로만 쓴다**(`execPath`가 비면 워크스페이스의 `bin/code`를 실행한다). PATH 폴백(`whichOnPath`)도 절대 경로인 항목만 본다(`test/update-install-cli.test.js`). CLI를 못 찾았으면 명령 복사 버튼을 주지 않는다.
- **CLI에는 이 창의 확장 폴더 · 사용자 데이터 · 프로필을 넘긴다**(`cli-target.ts` — `extensionPath` · `globalStorageUri` · `storage.json`의 `profileAssociations` · `userDataProfiles`). 빼면 기본 위치 ·
  기본 프로필에 깔려 "설치 완료" 뒤에도 구버전이다. `globalStorageUri`에는 프로필이 없다. 프로필 이름을 못 찾으면 **깔지 않고** 수동 경로로 간다(거짓 성공 방지). 원격 · 개발 모드는 종전 인자다.
- 하위 프로세스는 `shell-detector.spawnCapture()`로 띄운다(동기 spawn 금지).

고정: `test/update-version.test.js` · `update-notice.test.js` · `update-install.test.js` · `update-install-cli.test.js` · `update-cli-target.test.js`.
실측: `tools/harness/vscode_upgrade_e2e.py`(실제 VSCode · 실제 `build_client.sh`, `--layout default|extdir|profile` · `--scenario legacy`(구버전의 보관 대화 · 활성 대화 · 입력 기록을 새 버전이 읽고 복원한 맥락이 모델에 들어가는가) · `--to-version`. ⚠ 설치를 수행하는 것은 **구버전의** 코드다 · 하네스는 HOME만 격리한다).
