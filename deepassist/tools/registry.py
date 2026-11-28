"""도구 레지스트리 — 위임/지식 MCP 도구의 단일 출처(SSOT).

도구의 이름·클라이언트명·설명·파라미터 스키마를 여기 한 곳에서 정의하고,
config(목록·매핑·비활성 내장) · tools/delegated(@tool 등록) · tools/knowledge(@tool 등록) ·
orchestrator(allow 목록)가 **모두 이 리스트에서 파생**한다. 도구를 추가/변경할 때 이 파일만
고치면 되므로, 이전처럼 이름이 4곳에 흩어져 조용히 드리프트하지 않는다.

**서버에서만 도는 내장 도구(`SERVER_SIDE_BUILTINS`).** 위임 도구로 바꾼 8종 말고도 SDK에는 서버에서 실행되는 내장 도구가 있다.
`CronCreate`(`durable: true`)는 CLI 작업 폴더의 `.claude/scheduled_tasks.json`에 예약을 적는데, 작업 폴더(`config.AGENT_CWD`)는
모든 접속이 함께 쓰므로 한 대화의 모델이 만든 예약이 **그 뒤에 접속한 다른 사용자의 대화에 사용자 메시지로 들어갔다**
(2026-11-15 실측, `memory/trouble_shootings/tools.md`). `NotebookEdit` · `EnterWorktree` · `ExitWorktree` · `Workflow`는
이 구성에서 언제나 오류로 끝나고(내장 Read가 꺼져 있다 · 작업 폴더가 git 저장소가 아니다 · 승인 대기), `ScheduleWakeup`은 `/loop` 전용이다.
모두 `DISABLED_BUILTINS`에 더해 도구 목록에서 뺀다. 예약 기능 자체는 `llm/env.build_agent_env`의 `CLAUDE_CODE_DISABLE_CRON=1`이 끈다
(도구를 빼는 것만으로는 이미 남아 있는 예약 파일이 계속 터진다). 서브에이전트 · 작업 도구(`Agent` · `Task*` · `SendMessage`)와 `Skill`은
쓰는 기능이므로 여기에 넣지 않는다(`subagent._SUBAGENT_*`). ⚠ 도구 이름은 CLI 내부 계약이다(§11) — SDK·CLI를 올리면
`tools/harness/server_builtins_probe.py`로 다시 재고, 새로 생긴 서버 쪽 내장 도구가 있으면 이 목록에 더한다. 고정: `tests/test_server_side_builtins.py`.

⚠ 이 모듈은 claude_agent_sdk를 import하지 않는다 — config가 SDK 미설치 환경에서도 import되어야
하므로. 프롬프트(prompts.DEEPASSIST_TOOL_GUIDE)의 사용법 문구는 튜닝 산출물이라 손으로 유지하되,
아래 이름과 반드시 일치해야 한다(정합성은 테스트로 감시).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DelegatedTool:
    """클라이언트(VSCode 확장)에 위임되는 워크스페이스 도구.

    모델에는 ``mcp__deepassist__<mcp_name>`` 으로 노출되고, 위임 시
    ``tool_request.tool_name = client_name`` 으로 클라 tool-executor가 실행한다.
    """
    mcp_name: str                        # 모델 노출명 (mcp__deepassist__<mcp_name>)
    client_name: str                     # 위임 tool_name (클라 tool-executor case)
    description: str                     # @tool 설명(모델용)
    params: dict                         # @tool 파라미터 스키마
    shadows_builtin: str | None = None   # 끌 SDK 내장 도구명(DISABLED_BUILTINS)
    access: str = "exec"                 # 사용자 PC에 하는 일 — read · write · exec · web(승인 카드 문구, `orchestrator.approval_request_payload`)


@dataclass(frozen=True)
class KnowledgeTool:
    """서버에서 직접 실행되는 지식(문서 RAG) 도구. rag.search의 함수를 호출한다."""
    name: str                            # 모델 노출명 (mcp__knowledge__<name>)
    description: str
    params: dict                         # @tool 파라미터 스키마 (단일 인자)
    rag_fn: str                          # 호출할 rag.search 함수명
    extra_kwargs: dict = field(default_factory=dict)   # 예: rag_search의 top_k


# ── 파라미터 스키마 ───────────────────────────────────────────────────────────
# ⚠ **`{"pattern": str, "path": str}` 같은 단순 dict는 "모든 키가 필수"라는 뜻이 된다.**
#   SDK(`claude_agent_sdk.tool` → `_build_schema`)는 단순 dict를 받으면
#   `{"type": "object", "properties": …, "required": list(properties.keys())}`로 펼쳐
#   **모든 인자를 required로** 만든다. 그래서 모델이 표준 Glob처럼 `pattern`만 넘기는 정상
#   호출이 `Input validation error: 'path' is a required property`로 거부됐다(실측, 2026-08-07).
#   dict가 **이미 JSON Schema 형태**(`type`/`properties` 보유)이면 SDK가 그대로 통과시키므로,
#   선택 인자가 있는 도구는 아래처럼 스키마를 직접 쓴다. ⚠ 검증(§11) — SDK 내부 동작 의존이라
#   업그레이드 시 `tests/test_tool_schema.py`(required 목록 고정)로 회귀를 감시한다.
def _int_arg(description: str) -> dict:
    """선택 정수 인자 하나의 스키마. 값의 **상한은 여기 없다** — `delegated._clamp_range_args`가
    `config`의 상한으로 줄인다(이 모듈은 config를 import할 수 없다: config가 여기서 파생한다)."""
    return {"type": "integer", "minimum": 1, "description": description}


def _optional_path_schema(pattern_desc: str, extra: dict | None = None) -> dict:
    """`pattern` 필수 + `path` 선택인 JSON Schema(glob/grep 공용). `extra`는 도구별 선택 인자."""
    return {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": pattern_desc},
            "path": {
                "type": "string",
                "description": "검색 대상 폴더의 절대경로(슬래시 표기). "
                               "생략하면 사용자 워크스페이스 루트에서 검색한다.",
            },
            **(extra or {}),
        },
        "required": ["pattern"],
    }


# ── 범위 인자 (ADR-0010) ──
# 클라 tool-executor는 아래 인자를 **전부 이미 지원한다.** 서버가 스키마에 선언하지 않아 모델이
# 존재를 알 수 없었을 뿐이다 — 그래서 `read`는 어떤 파일이든 첫 500줄만 돌려주는데 나머지를
# 요청할 수단이 없었고, "큰 파일은 나눠 읽어라"는 지침은 실행할 수 없는 지시였다.
# ⚠ **실효 기본값은 바꾸지 않는다**(read 500줄 · grep 200건 · glob 100개 노출). 그 캡이 컨텍스트
#   폭증을 막는 방어이기도 하다. 인자를 생략하면 클라 기본값이 그대로 걸린다.
# ⚠ **인자를 열 때는 상한이 함께 간다** — `read`의 `max_lines`는 클라측 상한이 없어 모델이 큰
#   값을 넣으면 파일 전체가 올라온다. 상한은 `delegated._clamp_range_args`(값은 `config`).
_READ_SCHEMA = {
    "type": "object",
    "properties": {
        "file_path": {"type": "string",
                      "description": "읽을 파일의 경로(슬래시 표기, 공백 허용)."},
        "start_line": _int_arg("읽기 시작할 줄 번호(1부터). 생략하면 1."),
        "end_line": _int_arg("읽기를 끝낼 줄 번호(포함). 생략하면 start_line부터 한 번에 읽을 수 "
                             "있는 만큼."),
        "max_lines": _int_arg("한 번에 읽을 최대 줄 수. 생략하면 500줄이고, 서버 상한을 넘는 값은 "
                              "상한으로 줄어든다."),
    },
    "required": ["file_path"],
}


# ── 위임 도구 (순서 = create_sdk_mcp_server tools 순서 유지) ──
DELEGATED: list[DelegatedTool] = [
    DelegatedTool("bash",  "Bash",
                  "사용자 PC 셸에서 명령을 실행한다. "
                  # pip 실행 파일은 없거나 PATH에 없을 수 있다(특히 Windows) — 파이썬 모듈로
                  # 부르면 그 차이가 사라진다. ⚠ 파이썬 실행 파일 이름은 여기서 단정하지 않는다:
                  # 클라가 실측해 보고한 값을 env_notes.interpreter_note가 따로 주입한다.
                  "패키지 설치는 `pip`/`pip3` 실행 파일 대신 `<파이썬> -m pip`로 부른다. "
                  # 상한 없는 명령이 걸리면 위임 왕복이 서버 상한까지 물려 그 턴 전체가 멈춘다.
                  "응답이 없을 수 있는 명령에는 명령 자체에 시간 상한을 붙여라"
                  "(POSIX 셸 `timeout 60 …`, `curl --max-time 30`). "
                  # 실측: `print('x:', v[:60]!r)` 한 줄이 SyntaxError로 턴을 끝냈다. `!r`은 f-string
                  # 치환 필드({...!r}) 안에서만 유효한 변환 지정자다.
                  "`<파이썬> -c '<코드>'`로 한 줄 스크립트를 짤 때는 따옴표 짝을 맞추고, "
                  "`!r`을 f-string 밖에서 쓰지 마라(값을 그대로 보려면 `repr(x)`, "
                  "f-string이면 `f\"{x!r}\"`). "
                  # 실측: 모델이 짠 스크립트가 ModuleNotFoundError로 끝났다. 사용자 PC의 파이썬
                  # 환경은 서버가 보장하지 않는다 — 없으면 설치하거나 다른 인터프리터를 쓴다.
                  "`ModuleNotFoundError`가 나면 그 패키지가 실행한 인터프리터에 없는 것이다 — "
                  "`<파이썬> -m pip install <패키지>`로 설치하거나, 가상환경의 파이썬을 직접 지정해 "
                  "다시 실행하라(시스템 파이썬과 venv/conda는 서로 다른 환경이다).",
                  {"command": str}, "Bash", access="exec"),
    DelegatedTool("read",  "Read",
                  "파일을 읽는다. file_path는 슬래시 경로(Windows도 D:/... 형식, 공백 허용). "
                  # 서브에이전트가 시스템 프롬프트의 도구 지침을 받는지는 **확인하지 못했다**
                  # (§11 미검증). 받지 못해도 닿도록 나눠 읽는 법을 **도구 설명에도** 둔다.
                  "한 번에 최대 500줄을 돌려주며, 결과 첫 줄의 `(줄 1-500/3000)`이 읽은 구간과 전체 "
                  "줄 수다. 나머지는 start_line으로 이어 읽는다. 찾는 것이 정해져 있으면 먼저 grep으로 "
                  "줄 번호를 찾고 start_line/end_line으로 그 주변만 읽어라 — 읽은 내용은 전부 "
                  "컨텍스트에 쌓인다. PNG·JPEG·GIF·WebP 이미지 파일은 서버와 지금 모델이 이미지를 지원하면 "
                  "이미지로 보이고, 아니면 그 사실이 결과에 적힌다.",
                  _READ_SCHEMA, "Read", access="read"),
    DelegatedTool("write", "Write", "파일을 생성/덮어쓴다.",
                  {"file_path": str, "content": str}, "Write", access="write"),
    DelegatedTool("edit",  "Edit",  "파일의 문자열을 치환한다. 먼저 read로 현재 내용을 확인할 것.",
                  {"file_path": str, "old_string": str, "new_string": str}, "Edit", access="write"),
    # ⚠ glob/grep의 `path`는 **선택 인자**다 — 생략하면 클라가 워크스페이스 루트를 쓴다
    #   (`tool-executor.globFiles/grep`: `args.path ? resolvePath(args.path) : this.workspace`).
    #   그래서 스키마를 `_optional_path_schema`로 **JSON Schema dict**로 직접 쓴다.
    DelegatedTool("glob",  "Glob",
                  "패턴으로 파일 경로를 찾는다. path를 주면 그 폴더(슬래시 경로) 아래에서, "
                  "생략하면 워크스페이스 루트에서 검색한다.",
                  _optional_path_schema(
                      "찾을 파일 glob 패턴 (예: **/*.py)",
                      {"limit": _int_arg("돌려줄 최대 경로 수. 생략하면 앞의 100개만 보인다. "
                                         "목록이 잘렸으면 값을 키우기보다 패턴·폴더를 좁혀라.")}),
                  "Glob", access="read"),
    DelegatedTool("grep",  "Grep",
                  "정규식으로 파일 내용을 검색한다. path를 주면 그 폴더(슬래시 경로) 아래에서, "
                  "생략하면 워크스페이스 루트에서 검색한다.",
                  _optional_path_schema(
                      "검색할 정규식",
                      {"include": {"type": "string",
                                   "description": "검색할 파일을 고르는 glob 패턴(예: **/*.py). "
                                                  "생략하면 모든 파일."},
                       "max_matches": _int_arg("돌려줄 최대 매치 수. 생략하면 200건. 결과가 잘렸으면 "
                                               "값을 키우기보다 패턴·include·path를 좁혀라.")}),
                  "Grep", access="read"),
    # ── 웹 도구 (무API키) — 서버는 폐쇄망이라 인터넷이 되는 클라 PC에서 native 실행(위임).
    #    빌트인 WebSearch/WebFetch는 서버에서 실행돼 폐쇄망에서 실패하므로 shadow로 끈다.
    DelegatedTool("web_search", "WebSearch",
                  "웹을 검색한다(무API키, DuckDuckGo). query에 검색어를 준다. 결과는 제목·URL·"
                  "스니펫 목록이며, 이어서 web_fetch로 볼 URL을 고른다. "
                  # 실측: 검색 1회가 503으로 실패하자 모델이 그대로 포기하고 예고문만 남긴 턴이
                  # 있었다(턴 요약 경고 '도구 실패 후 포기'). 일시적 실패는 클라가 이미 다른
                  # 엔드포인트까지 재시도한 뒤 보고하는 것이므로, 여기서 한 번 더 포기하면 끝이다.
                  "⚠ 한 번 실패했다고 검색을 포기하지 마라 — 다른 검색어로 다시 시도하고, "
                  "그래도 안 되면 아는 범위에서 답하되 검색이 실패했다는 사실을 답변에 밝혀라. "
                  "아무 산출물 없이 '나중에 알려주겠다'로 끝내지 마라.",
                  {"query": str}, "WebSearch", access="web"),
    DelegatedTool("web_fetch", "WebFetch",
                  "URL의 웹페이지 전문을 읽어 본문 텍스트를 반환한다. url에 대상 주소(http/https)를 "
                  "준다. 검색 스니펫만으로 부족한 근거를 페이지 본문으로 보강할 때 쓴다.",
                  {"url": str}, "WebFetch", access="web"),
]

# ── 지식(문서 RAG) 도구 (서버직접) ──
# 코드 RAG(심볼·아웃라인·콜그래프)는 폐기됨 — 마크다운 문서 검색만 남는다.
KNOWLEDGE: list[KnowledgeTool] = [
    KnowledgeTool(
        "rag_search",
        "문서 지식베이스(벡터 DB)를 의미 검색한다. 표준·요구사항 ID(예: STD-LOG-24), "
        "기술 개념, 오류 메시지, 문서 섹션 등을 조회할 때 사용. 결과가 반환되면 그 내용을 "
        "근거로 답하고, 결과에 있는 항목을 '없다'고 하지 마라.",
        # ⚠ top_k는 `rag/config.py`의 DEFAULT_TOP_K가 SSOT다. 여기서 rag를 import하면 서버
        #   부팅이 langchain 설치에 묶이므로(지연 import 규칙) 부득이 리터럴로 복제한다 —
        #   `tests/test_rag_config.py`가 두 값의 일치를 고정한다.
        {"query": str}, "search_knowledge", {"top_k": 8}),
]


# ── 서버에서만 도는 내장 도구 (위임 대체물 없음 — 끈다) ──
# 서버의 파일시스템 · 예약 · 작업 폴더 상태에 닿는 SDK 내장 도구. 서버에는 사용자 작업 폴더가 없고 AGENT_CWD는
# 모든 접속이 함께 쓰므로 쓸 자리가 없다(모듈 머리말 "서버에서만 도는 내장 도구").
SERVER_SIDE_BUILTINS: list[str] = ["CronCreate", "CronDelete", "CronList", "ScheduleWakeup",
                                   "NotebookEdit", "EnterWorktree", "ExitWorktree", "Workflow"]


# ── 파생 헬퍼 (config가 재노출) ──
DELEGATED_NAMES: list[str] = [t.mcp_name for t in DELEGATED]
DELEGATED_ACCESS: dict[str, str] = {t.mcp_name: t.access for t in DELEGATED}
CLIENT_TOOL_NAME: dict[str, str] = {t.mcp_name: t.client_name for t in DELEGATED}
DISABLED_BUILTINS: list[str] = [t.shadows_builtin for t in DELEGATED if t.shadows_builtin] + SERVER_SIDE_BUILTINS
KNOWLEDGE_TOOL_NAMES: tuple[str, ...] = tuple(t.name for t in KNOWLEDGE)
