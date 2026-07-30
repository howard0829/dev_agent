# 트러블슈팅 — core/infra ⚑

> 도메인: `config.py` · `protocol.py` · `llm.py` · `main.py` — 설정 SSOT·프로토콜 계약·LLM 연결·앱 진입.
> **공유 계약층**이라 여기 이슈는 대개 여러 도메인에 파급된다 — 루트 [`CLAUDE.md`](../../CLAUDE.md)
> "변경 시 확산" 표와 함께 본다. 작성법·양식은 [README](README.md). 최신 항목을 위에 추가한다.

| 날짜 | 이슈 | 상태 |
|---|---|---|
| 2026-07-30 | [`CLAUDE_CONFIG_DIR` 틸드가 CLI 서브프로세스로 새어 설정 파일 유실](#claude_config_dir-틸드가-cli-서브프로세스로-새어-설정-파일-유실) | 해결(env 노브 제거) |

## `CLAUDE_CONFIG_DIR` 틸드가 CLI 서브프로세스로 새어 설정 파일 유실
- **날짜** 2026-07-30 · **기준 커밋** `06254bb+` · **상세** [`memory/onboarding.html`](../onboarding.html) §9

### 증상
서버에서 동작 수행 시 stderr에 경고:

```
Claude configuration file not found at: /home/<user>/.claude/.claude.json
A backup file exists at: <...>/backups/.claude.json.backup.<ts>
You can manually restore it by running: cp "..." "..."
```

치명적이지 않다 — CLI는 기본 설정으로 계속 기동한다. 다만 그 파일에 있던 온보딩/신뢰 상태,
유저 스코프 MCP 등록, 프로젝트 히스토리가 초기화된다(인증은 별도 `.credentials.json`이라 무관).

### 원인
CLI 바이너리(`2.1.220`)에서 확인한 경로 규칙이 전제와 달랐다 — **디렉토리와 파일이 따로 논다**:

```js
설정 디렉토리 mn() = process.env.CLAUDE_CONFIG_DIR ?? join(homedir(), ".claude")   // 트랜스크립트는 여기 밑
설정 파일     cv() = join(process.env.CLAUDE_CONFIG_DIR || homedir(), ".claude.json")
```

두 가지가 겹쳤다.

1. **변수를 준 것 자체(원인 ①)** — 값을 넘겨도 `projects/` 위치는 어차피 `<home>/.claude` 그대로인데,
   **설정 파일만** 표준 `<home>/.claude.json`에서 `<home>/.claude/.claude.json`으로 옮겨간다.
   기존에 CLI를 쓰던 서버는 그 순간 이전 설정과 단절된다. (이 경고는 **백업이 발견될 때만**
   출력되고, 없으면 조용히 기본값으로 넘어간다.)
2. **틸드 드리프트(원인 ②)** — `.env`에 `CLAUDE_CONFIG_DIR=~/.claude`로 적으면 `config.py`는
   `expanduser`로 펴서 쓰지만 **`os.environ`에는 틸드 원문이 그대로 남는다.** SDK가 spawn하는
   CLI는 그 원문을 상속하므로 리터럴 `~/.claude/.claude.json`(상대경로)을 설정 파일로 삼는다.
   `config.py`만 보고 있으면 절대 눈에 띄지 않는 종류의 불일치다.

`Session.release()`의 회수 범위는 `<CLAUDE_CONFIG_DIR>/projects/*/<세션id>.jsonl|.json`뿐이라
서버 코드가 설정 파일을 지운 것은 아니다(범위 확인).

### 해결
**변수를 주지 않는다** — 넘겨서 얻는 것이 없고(트랜스크립트 위치 불변) 잃는 것만 있으므로.

- `config.py` — `_pin_claude_config_dir()`가 import 시점에 상속된 `CLAUDE_CONFIG_DIR`를
  **`os.environ.pop`으로 제거**한다(값이 달랐으면 WARNING 1줄 — 조용히 무시하지 않는다).
  모든 진입점이 config를 import하므로 정규화 지점은 여기 한 곳이다.
- 회수용 경로만 `CLAUDE_CONFIG_DIR = str(Path.home() / ".claude")`로 계산해 상수화
  (`Path.home()`은 `$HOME`이 없어도 pwd 엔트리로 폴백 → 항상 절대경로).
  ⚠ CLI 기본값 규칙에 의존하므로 **§11 미검증** — 회수 0건이 이어지면 여기부터 의심.
- `main.py`·`orchestrator._build_options()`·`.env.sample` — 주입 제거 + "넣지 말 것" 주석.

**검증** — 오염 상태(`CLAUDE_CONFIG_DIR=~/leaked-tilde`)로 import: 변수 제거·WARNING 1줄,
CLI 설정 파일 `<home>/.claude.json`, 회수 경로 `<home>/.claude`로 일치. 음성 대조로 구코드
로직이 `os.environ`에 틸드를 남기는 것도 재현했다.

### 교훈 (재발 방지)
- **외부 도구의 표준 환경변수를 "그냥 명시적으로 지정"하지 마라 — 기본값과 무엇이 달라지는지
  먼저 확인한다.** 여기서는 디렉토리를 고정하려고 준 변수가 **설정 파일 위치까지** 끌고 갔다.
  얻는 것이 없으면 주지 않는 쪽이 계약이 더 단순하다.
- **`.env` 값을 `expanduser`로 펴서 쓰는 변수가 서브프로세스에도 전달된다면, 편 값을
  `os.environ`에 되쓰거나 env 노브를 없애라.** config 상수만 펴는 것은 절반만 고친 것이다 —
  파이썬 쪽은 정상 동작하고 자식 프로세스에서만 조용히 어긋난다.
- **상속된 환경변수를 무시하기로 했으면 무시했다고 로그로 알린다.** 조용한 pop은 설정한
  사람 입장에서 "먹히지 않는 노브"가 된다.
- 서버 로그의 "…not found…" 부류는 **첫 줄만 보지 말 것** — 이 경고는 뒤 두 줄에 백업 위치와
  복구 `cp` 명령을 함께 준다.
