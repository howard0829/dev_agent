"""도구 레지스트리 — 위임/지식 MCP 도구의 단일 출처(SSOT).

도구의 이름·클라이언트명·설명·파라미터 스키마를 여기 한 곳에서 정의하고,
config(목록·매핑·비활성 내장) · tools/delegated(@tool 등록) · tools/knowledge(@tool 등록) ·
orchestrator(allow 목록)가 **모두 이 리스트에서 파생**한다. 도구를 추가/변경할 때 이 파일만
고치면 되므로, 이전처럼 이름이 4곳에 흩어져 조용히 드리프트하지 않는다.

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
def _optional_path_schema(pattern_desc: str) -> dict:
    """`pattern` 필수 + `path` 선택인 JSON Schema(glob/grep 공용)."""
    return {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": pattern_desc},
            "path": {
                "type": "string",
                "description": "검색 대상 폴더의 절대경로(슬래시 표기). "
                               "생략하면 사용자 워크스페이스 루트에서 검색한다.",
            },
        },
        "required": ["pattern"],
    }


# ── 위임 도구 (순서 = create_sdk_mcp_server tools 순서 유지) ──
DELEGATED: list[DelegatedTool] = [
    DelegatedTool("bash",  "Bash",
                  "사용자 PC 셸에서 명령을 실행한다. "
                  # pip 실행 파일은 없거나 PATH에 없을 수 있다(특히 Windows) — 파이썬 모듈로
                  # 부르면 그 차이가 사라진다. ⚠ 파이썬 실행 파일 이름은 여기서 단정하지 않는다:
                  # 클라가 실측해 보고한 값을 orchestrator._interpreter_note가 따로 주입한다.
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
                  {"command": str}, "Bash"),
    DelegatedTool("read",  "Read",  "파일을 읽는다. file_path는 슬래시 경로(Windows도 D:/... 형식, 공백 허용).",
                  {"file_path": str}, "Read"),
    DelegatedTool("write", "Write", "파일을 생성/덮어쓴다.",
                  {"file_path": str, "content": str}, "Write"),
    DelegatedTool("edit",  "Edit",  "파일의 문자열을 치환한다. 먼저 read로 현재 내용을 확인할 것.",
                  {"file_path": str, "old_string": str, "new_string": str}, "Edit"),
    # ⚠ glob/grep의 `path`는 **선택 인자**다 — 생략하면 클라가 워크스페이스 루트를 쓴다
    #   (`tool-executor.globFiles/grep`: `args.path ? resolvePath(args.path) : this.workspace`).
    #   그래서 스키마를 아래 `_OPTIONAL_PATH_SCHEMA`처럼 **JSON Schema dict**로 직접 쓴다.
    DelegatedTool("glob",  "Glob",
                  "패턴으로 파일 경로를 찾는다. path를 주면 그 폴더(슬래시 경로) 아래에서, "
                  "생략하면 워크스페이스 루트에서 검색한다.",
                  _optional_path_schema("찾을 파일 glob 패턴 (예: **/*.py)"), "Glob"),
    DelegatedTool("grep",  "Grep",
                  "정규식으로 파일 내용을 검색한다. path를 주면 그 폴더(슬래시 경로) 아래에서, "
                  "생략하면 워크스페이스 루트에서 검색한다.",
                  _optional_path_schema("검색할 정규식"), "Grep"),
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
                  {"query": str}, "WebSearch"),
    DelegatedTool("web_fetch", "WebFetch",
                  "URL의 웹페이지 전문을 읽어 본문 텍스트를 반환한다. url에 대상 주소(http/https)를 "
                  "준다. 검색 스니펫만으로 부족한 근거를 페이지 본문으로 보강할 때 쓴다.",
                  {"url": str}, "WebFetch"),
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
        {"query": str}, "search_knowledge", {"top_k": 12}),
]


# ── 파생 헬퍼 (config가 재노출) ──
DELEGATED_NAMES: list[str] = [t.mcp_name for t in DELEGATED]
CLIENT_TOOL_NAME: dict[str, str] = {t.mcp_name: t.client_name for t in DELEGATED}
DISABLED_BUILTINS: list[str] = [t.shadows_builtin for t in DELEGATED if t.shadows_builtin]
KNOWLEDGE_TOOL_NAMES: tuple[str, ...] = tuple(t.name for t in KNOWLEDGE)
