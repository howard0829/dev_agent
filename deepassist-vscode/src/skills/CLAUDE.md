# 내 스킬 — PC 폴더 원본 → 서버 세션 사본 (`src/skills/`)

> `skill-folder.ts` · `skill-sync.ts`(`SkillsState`) · `skill-commands.ts`(`SkillActions`) · `skill-rules.ts`. 계약은 부모 [`CLAUDE.md`](../../CLAUDE.md) "스킬", 서버 쪽은 [`deepassist/CLAUDE.md`](../../../deepassist/CLAUDE.md) `skills.py`, 설계는 [`skills-ui.html`](../../../docs/design/skills-ui.html).

원본은 확장 호스트 머신의 `gtas.skillsDir`(기본 `~/.deepassist/skills`) 아래 `<이름>/SKILL.md`다(원격 개발이면 원격 홈).

- 설정은 **`scope: machine`**이다(리포의 `.vscode/settings.json`이 리포 안 폴더를 가리키면 그 파일이 서버로 가고 삭제가 리포 안에서 돈다).
- ⚠ 원격 창에는 로컬 PC의 `gtas.skillsDir`가 새어 들어온다 — `resolveSkillsDir`는 이 호스트의 절대 경로가 아닌 값을 버린다(`skillsDirProblem`).
- ⚠ **서버가 광고할 때만 보낸다**(`session_init.config.user_skills === true`, 연결 단위 — `SkillsState.onSessionInit`). 끊기면 `onConnection`이 내린다.
- ⚠ **가장 최근 읽기만 보낸다**(`SkillsState.gen` — 늦게 끝난 옛 읽기가 더 큰 seq로 가면 서버가 옛 집합을 최신으로 받는다).
- ⚠ `skill-rules.ts`는 서버 `deepassist/skills.py`의 **사본**이다. 바꾸면 서버와 공용 말뭉치(`test/fixtures/skill-rules-corpus.json`)를 같은 커밋에서(`tests/test_skill_rules_pair.py` · `test/skill-rules.test.js`).
- ⚠ 새 스킬 · 편집은 `editor-target.showFile(uri, { preview: false })`로만 연다. 삭제는 모달 확인과 `skill-folder.deleteSkill`의 안전장치를 전부 통과할 때만 한다.
- 입구 셋(명령 팔레트 `gtas.newSkill` · `gtas.importSkill` · `gtas.openSkillsFolder` / 설정 패널 버튼 / `/` 팝업의 `skill_action`)은 같은 `SkillActions`를 쓴다.
- 동기화는 와처(`RelativePattern(Uri, '**')`)와 저장 이벤트(`onDidSaveTextDocument`)로 건다 — 워크스페이스 밖 와처는 **Windows 미확인**이라 저장 이벤트가 보강한다. ⚠ 저장 판정은 `isInsideDir`(`path.relative`)로 한다(문자열 접두 비교는 Windows 드라이브 문자에 어긋난다).
- 템플릿의 `argument-hint` 값은 따옴표로 감싼다(맨 `[…]`은 YAML 배열이다).

고정: `test/skill-folder.test.js` · `skill-sync.test.js` · `skill-rules.test.js` · `skill-commands.test.js`.
