"""위임 도구의 **범위 인자** 계약 (ADR-0010) — 선언 · 상한 · 이어 읽기 안내 · 지침과의 일치.

## 왜 이 테스트가 있나

`read`는 어떤 파일이든 첫 500줄만 돌려주는데, 모델에게는 나머지를 요청할 인자가 없었다. 클라
tool-executor는 `start_line`/`end_line`을 지원하지만 서버가 스키마에 선언하지 않아 모델이 존재를
알 수 없었다. 그 상태에서 도구 지침과 오류 안내는 **선언되지 않은 인자**를 가리키고 있었다
("glob의 limit 인자를 키워라", "read의 start_line/end_line …") — 실행할 수 없는 지시다.

컨텍스트 한도 초과를 줄이려고 "큰 파일은 나눠 읽어라"를 지침에 넣으면서(2026-09-27) 인자를
함께 선언했다. 여기서 고정하는 것은 넷이다.

1. **선언** — 지침이 가리키는 인자가 스키마에 선택 인자로 있다.
2. **상한** — 모델이 큰 값을 넣어도 서버 상한을 넘지 못한다. `read`의 `max_lines`는 클라측
   상한이 없어, 이것이 빠지면 `max_lines: 999999` 한 번에 파일 전체가 올라온다.
3. **이어 읽기 안내** — 파일의 일부만 읽혔을 때 결과 본문에 다음 수가 붙는다. 서브에이전트가
   시스템 프롬프트의 지침을 받는지는 확인하지 못했다 — 도구 결과는 누가 불렀든 읽는다.
4. **일치** — 지침과 오류 안내가 가리키는 인자가 실제로 선언돼 있다.

## 음성 대조 (방어를 하나씩 뺀 복사본에서 실패하는 것을 확인했다, 2026-09-27)

  · 스키마를 수정 전으로(`read`를 `{"file_path": str}`, glob/grep 추가 인자 제거)
    → `test_declared_as_optional` · `test_numeric_args_are_integers` ·
      `test_guide_points_only_to_declared_args` · `test_error_hints_point_only_to_declared_args`
  · `_clamp_range_args`의 상한 적용 제거 → `TestClamp`의 상한 3건 · `TestWire.test_cap_reaches_the_client`
  · `_delegate`에서 `_clamp_range_args` 호출 제거 → `TestWire`의 cap·range 2건
  · `_delegate`에서 이어 읽기 안내 제거 → `TestWire.test_partial_read_carries_hint_to_model`
  · 지침(`prompts.py`)을 수정 전으로 → `test_guide_*` 3종
  · 다 읽은 파일에도 안내를 붙임 → `TestContinuationHint`의 침묵 3건
  · 뒤집힌 구간 처리 제거 → `test_reversed_range_drops_end` · `test_reversed_window_gets_nothing`
  · 마지막 1줄 분기 제거 → `test_only_trailing_line_left_is_said_plainly`

## 교차 검증 (실제 클라 `ToolExecutor`를 띄워 확인했다, 2026-09-27)

여기 테스트는 클라의 출력을 **문자열로 흉내낸다.** 그 문자열이 실제와 같은지는 확장의
`tool-executor.ts`를 esbuild로 번들해 직접 실행해서 확인했다(커밋된 테스트는 아니다 — Node와
확장 의존성이 필요하다). 확인한 것: 인자를 생략한 read/glob/grep의 결과가 수정 전 요청과 **같다** ·
안내가 준 `start_line`만 따라가면 1,730줄 파일과 7MB(9만 줄) 파일이 **빈틈·중복 없이** 모인다 ·
문자열·실수로 온 줄 번호 · 상한 · `include` · `limit`. 위 두 항목(뒤집힌 구간, 마지막 1줄)은
이 실행에서 발견해 고친 것이다.

⚠ 안내의 매칭 시그니처는 **클라가 실제로 만드는 헤더**다(`tool-executor.ts`의 `read()`):
  `📄 <경로> (줄 1-500/3000)`. 클라 포맷을 바꾸면 **같은 커밋에서** 여기도 고칠 것.
⚠ SDK가 JSON Schema dict를 그대로 통과시키는지는 이 테스트가 보장하지 **않는다**
  (`conftest.py`의 스텁은 import만 통과시킨다). 실제 SDK를 깐 환경의 스모크로 확인한다.
"""

from __future__ import annotations

import asyncio
import re

import pytest

from deepassist import config, orchestrator, prompts
from deepassist.textstream import AgentTextEmitter
from deepassist.tools import delegated, registry
from deepassist.tools.delegated import _clamp_range_args, _read_continuation_hint

# 도구별 범위 인자 — 지침(`prompts.py`)과 오류 안내(`_ERROR_HINTS`)가 가리키는 이름들.
_RANGE_ARGS = {
    "read": ("start_line", "end_line", "max_lines"),
    "grep": ("include", "max_matches"),
    "glob": ("limit",),
}


def _spec(mcp_name: str) -> registry.DelegatedTool:
    return next(t for t in registry.DELEGATED if t.mcp_name == mcp_name)


def _declared(mcp_name: str) -> set[str]:
    params = _spec(mcp_name).params
    return set(params.get("properties", params))


# ── 1. 선언 ───────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("tool,arg", [(t, a) for t, args in _RANGE_ARGS.items() for a in args])
def test_declared_as_optional(tool, arg):
    params = _spec(tool).params
    assert arg in params.get("properties", {}), f"{tool}.{arg}가 스키마에 없다 — 모델이 보낼 수 없다"
    assert arg not in params["required"], f"{tool}.{arg}가 필수로 굳었다 — 평범한 호출이 거부된다"


@pytest.mark.parametrize("tool,arg", [
    ("read", "start_line"), ("read", "end_line"), ("read", "max_lines"),
    ("grep", "max_matches"), ("glob", "limit"),
])
def test_numeric_args_are_integers(tool, arg):
    assert _spec(tool).params["properties"][arg]["type"] == "integer"


def test_read_description_tells_how_to_continue():
    """나눠 읽는 법은 도구 설명에도 있어야 한다 — 시스템 프롬프트가 닿지 않는 호출자도 읽는다."""
    text = _spec("read").description
    assert "500" in text and "start_line" in text


# ── 2. 상한 ───────────────────────────────────────────────────────────────────
class TestClamp:
    def test_over_cap_is_reduced(self):
        out = _clamp_range_args("read", {"file_path": "/a", "max_lines": 999_999})
        assert out["max_lines"] == config.READ_MAX_LINES
        assert _clamp_range_args("grep", {"pattern": "x", "max_matches": 10**6})[
            "max_matches"] == config.GREP_MAX_MATCHES
        assert _clamp_range_args("glob", {"pattern": "*", "limit": 10**6})[
            "limit"] == config.GLOB_MAX_LIMIT

    @pytest.mark.parametrize("value", [1, 50, config.READ_MAX_LINES])
    def test_within_cap_is_kept(self, value):
        assert _clamp_range_args("read", {"file_path": "/a", "max_lines": value})[
            "max_lines"] == value

    def test_one_above_cap(self):
        """경계값 — 상한+1은 상한이 된다."""
        out = _clamp_range_args("read", {"file_path": "/a",
                                         "max_lines": config.READ_MAX_LINES + 1})
        assert out["max_lines"] == config.READ_MAX_LINES

    def test_read_always_carries_max_lines(self):
        """`read`는 생략해도 실어 보낸다 — 한 번에 읽는 줄 수의 출처를 서버 하나로 둔다."""
        assert _clamp_range_args("read", {"file_path": "/a"})["max_lines"] == config.READ_MAX_LINES

    @pytest.mark.parametrize("tool,arg", [("grep", "max_matches"), ("glob", "limit")])
    def test_omitted_stays_omitted(self, tool, arg):
        """`glob`은 `limit`이 있으면 결과 전부를, 없으면 앞의 100개만 보여 준다 — 채우면 동작이 바뀐다."""
        assert arg not in _clamp_range_args(tool, {"pattern": "x"})

    def test_line_positions_are_not_capped(self):
        """줄 **위치**에는 상한이 없다 — 3만 줄 파일의 끝을 읽을 수 있어야 한다."""
        out = _clamp_range_args("read", {"file_path": "/a", "start_line": 30_001,
                                         "end_line": 30_400})
        assert (out["start_line"], out["end_line"]) == (30_001, 30_400)

    @pytest.mark.parametrize("raw,expected", [("120", 120), (120.0, 120), ("120.0", 120)])
    def test_numeric_strings_and_floats_are_coerced(self, raw, expected):
        """클라는 `typeof === 'number'`만 받는다 — 문자열을 그대로 넘기면 조용히 기본값으로 돈다."""
        out = _clamp_range_args("read", {"file_path": "/a", "start_line": raw})
        assert out["start_line"] == expected and isinstance(out["start_line"], int)

    @pytest.mark.parametrize("bad", [0, -5, "abc", "", None, True, [1], float("inf")])
    def test_unreadable_values_are_dropped(self, bad):
        out = _clamp_range_args("read", {"file_path": "/a", "start_line": bad})
        assert "start_line" not in out

    def test_does_not_mutate_input(self):
        args = {"file_path": "/a", "max_lines": 999_999}
        _clamp_range_args("read", args)
        assert args == {"file_path": "/a", "max_lines": 999_999}

    @pytest.mark.parametrize("tool", ["write", "edit", "bash", "web_fetch"])
    def test_other_tools_untouched(self, tool):
        args = {"file_path": "/a", "limit": 10**6, "max_lines": 10**6}
        assert _clamp_range_args(tool, args) == args

    def test_reversed_range_drops_end(self):
        """끝이 시작보다 앞이면 읽을 구간이 없다 — 그대로 보내면 클라는 본문 없는 헤더만 돌려준다
        (실측 2026-09-27: `(줄 900-800/1731)`)."""
        out = _clamp_range_args("read", {"file_path": "/a", "start_line": 900, "end_line": 800})
        assert out["start_line"] == 900 and "end_line" not in out

    def test_single_line_range_is_kept(self):
        out = _clamp_range_args("read", {"file_path": "/a", "start_line": 42, "end_line": 42})
        assert (out["start_line"], out["end_line"]) == (42, 42)

    def test_cap_is_read_at_call_time(self, monkeypatch):
        monkeypatch.setattr(config, "READ_MAX_LINES", 120)
        assert _clamp_range_args("read", {"file_path": "/a", "max_lines": 500})["max_lines"] == 120
        assert _clamp_range_args("read", {"file_path": "/a"})["max_lines"] == 120


# ── 3. 이어 읽기 안내 ─────────────────────────────────────────────────────────
class TestContinuationHint:
    def test_partial_read_gets_next_start_line(self):
        hint = _read_continuation_hint("📄 D:/proj/big.c (줄 1-500/3000)\n1\tint main() {")
        assert "start_line=501" in hint
        assert "3000" in hint and "2500" in hint

    def test_middle_window(self):
        hint = _read_continuation_hint("📄 /a/b.py (줄 501-1000/3000)\n501\tx = 1")
        assert "start_line=1001" in hint

    def test_whole_file_gets_nothing(self):
        """⚠ 다 읽은 파일에는 붙이지 않는다 — 배경 소음이 되면 필요한 자리에서 안 읽힌다."""
        assert _read_continuation_hint("📄 /a/b.py (줄 1-120/120)\n1\tx") == ""

    def test_last_window_gets_nothing(self):
        assert _read_continuation_hint("📄 /a/b.py (줄 2501-3000/3000)\n2501\tx") == ""

    def test_reversed_window_gets_nothing(self):
        """읽힌 구간이 없는 결과에 "다음 줄"을 가리키면 모델을 엉뚱한 곳으로 보낸다."""
        assert _read_continuation_hint("📄 /a/b.py (줄 900-800/1731)") == ""

    def test_only_trailing_line_left_is_said_plainly(self):
        """클라는 `split('\\n')`으로 세므로 개행으로 끝나는 500줄 파일이 `/501`로 온다.
        "아직 1줄을 읽지 않았다"고만 하면 다 읽은 파일을 한 번 더 읽게 만든다."""
        hint = _read_continuation_hint("📄 /a/b.py (줄 1-500/501)\n1\tx")
        assert "start_line=501" in hint
        assert "비어" in hint and "읽지 않았다" not in hint

    def test_two_lines_left_is_a_normal_hint(self):
        assert "읽지 않았다" in _read_continuation_hint("📄 /a/b.py (줄 1-500/502)\n1\tx")

    def test_encoding_note_after_range(self):
        """헤더 뒤에 인코딩 안내가 붙어도 읽는다(클라 `_encodingNote`)."""
        hint = _read_continuation_hint("📄 /a/b.c (줄 1-500/900) [CP949]\n1\tx")
        assert "start_line=501" in hint

    def test_path_with_parentheses(self):
        hint = _read_continuation_hint("📄 D:/proj (v2)/a.c (줄 1-500/900)\n1\tx")
        assert "start_line=501" in hint

    def test_large_file_header(self):
        hint = _read_continuation_hint(
            "📄 /a/huge.log (줄 1-500, 대용량 ~12.3MB — start_line/end_line으로 범위 지정 권장)\n1\tx")
        assert "start_line=501" in hint

    def test_body_text_does_not_trigger(self):
        """⚠ 헤더는 **첫 줄**만 본다 — 본문에 같은 문구가 있는 파일(이 테스트 파일 등)에 걸리지 않게."""
        body = "📄 /a/b.py (줄 1-3/3)\n1\t# 예: (줄 1-500/3000)\n2\tx\n3\ty"
        assert _read_continuation_hint(body) == ""

    @pytest.mark.parametrize("output", ["", "❌ 파일을 찾을 수 없습니다: /a", "임의의 텍스트"])
    def test_unrecognized_output_gets_nothing(self, output):
        assert _read_continuation_hint(output) == ""

    def test_forbids_guessing(self):
        assert "추측" in _read_continuation_hint("📄 /a (줄 1-500/3000)\n1\tx")


# ── `_delegate`에 실제로 배선돼 있는가 ("있다" ≠ "동작한다") ───────────────────
class _Bridge:
    def __init__(self, result: dict):
        self.result = result
        self.requests: list[dict] = []
        self.pending_ids: list[str] = []

    async def request(self, msg_type, payload, timeout=0.0, max_timeout=None):
        self.requests.append(payload)
        return self.result

    async def send(self, msg_type, payload):
        pass

    def send_soon(self, msg_type, payload):
        pass


class _Session:
    """`_delegate`가 실제로 쓰는 면만 흉내낸다(`tests/test_tool_call_events.py`의 가짜와 같은 계약)."""

    def __init__(self, result: dict):
        self.bridge = _Bridge(result)
        self.turn_done = False
        self.turn_tool_calls = 0
        self.turn_failed_paths: dict[str, int] = {}
        self.turn_repeat_calls: dict[str, int] = {}
        self.turn_empty_searches = 0
        self.seen_unknown_args: set[str] = set()
        self.sdk_session_ids: set[str] = set()
        self.open_tool_calls: dict[str, dict] = {}
        self._seq = 0
        self._text_seq = 0
        self.text = AgentTextEmitter(self)

    def next_text_block_id(self) -> int:
        self._text_seq += 1
        return self._text_seq

    def open_tool_call(self, tool: str) -> str:
        self._seq += 1
        call_id = f"tc{self._seq}"
        self.open_tool_calls[call_id] = {"tool": tool, "start": 0.0}
        return call_id

    def close_tool_call(self, call_id: str):
        return self.open_tool_calls.pop(call_id, None)

    async def send(self, msg_type, payload):
        pass

    async def apply_side_effects(self, side, op=""):
        pass


def _session(result: dict) -> _Session:
    return _Session(result)


def _run(session, tool: str, args: dict) -> dict:
    return asyncio.run(delegated._delegate(session, tool, args))


class TestWire:
    def test_cap_reaches_the_client(self):
        session = _session({"output": "📄 /a (줄 1-3/3)\n1\tx", "success": True})
        _run(session, "read", {"file_path": "/a", "max_lines": 999_999})
        assert session.bridge.requests[0]["arguments"]["max_lines"] == config.READ_MAX_LINES

    def test_range_reaches_the_client(self):
        session = _session({"output": "📄 /a (줄 501-600/900)\n501\tx", "success": True})
        _run(session, "read", {"file_path": "/a", "start_line": "501", "end_line": 600})
        sent = session.bridge.requests[0]["arguments"]
        assert (sent["start_line"], sent["end_line"]) == (501, 600)

    def test_partial_read_carries_hint_to_model(self):
        session = _session({"output": "📄 /a (줄 1-500/3000)\n1\tx", "success": True})
        result = _run(session, "read", {"file_path": "/a"})
        text = result["content"][0]["text"]
        assert "start_line=501" in text
        assert result["is_error"] is False

    def test_failed_read_gets_no_continuation_hint(self):
        session = _session({"output": "❌ 파일을 찾을 수 없습니다: /a", "success": False})
        result = _run(session, "read", {"file_path": "/a"})
        assert "start_line=" not in result["content"][0]["text"]
        assert result["is_error"] is True

    def test_other_tools_get_no_continuation_hint(self):
        """`grep` 결과에 read 헤더와 같은 문구가 첫 줄로 와도 붙이지 않는다."""
        session = _session({"output": "📄 /a (줄 1-500/3000)", "success": True})
        result = _run(session, "grep", {"pattern": "x"})
        assert "start_line=" not in result["content"][0]["text"]


# ── 4. 지침·오류 안내가 가리키는 인자가 실제로 있는가 ─────────────────────────
# "<도구>의 <인자>" 또는 "<도구>(… <인자>=…)" 형태로 인자를 가리키는 자리를 찾는다.
_TOOLS = "|".join(_RANGE_ARGS)
_ALL_ARGS = sorted({a for args in _RANGE_ARGS.values() for a in args})
_POINTER = re.compile(rf"(?<![A-Za-z_])({_TOOLS})(?:은|는|의)?\s+((?:{'|'.join(_ALL_ARGS)})(?:/(?:{'|'.join(_ALL_ARGS)}))*)")


def _pointers(text: str) -> set[tuple[str, str]]:
    found = set()
    for tool, args in _POINTER.findall(text):
        for arg in args.split("/"):
            found.add((tool, arg))
    return found


def test_pointer_pattern_has_teeth():
    """판별력 확인 — 이 정규식이 아무것도 못 찾으면 아래 두 테스트는 공허하게 통과한다."""
    assert _pointers("read의 start_line/end_line · grep의 max_matches · glob의 limit") == {
        ("read", "start_line"), ("read", "end_line"), ("grep", "max_matches"), ("glob", "limit")}
    assert _pointers("grep은 include로 범위 축소") == {("grep", "include")}


def test_pointer_pattern_sees_a_tool_name_glued_to_hangul():
    """도구명 앞 경계에 `\\b`를 쓰면 한글에 붙은 도구명을 놓친다(한글도 `\\w`) — `_guide_pointers`와 같은 경계를 쓴다.

    음성 대조: `\\b`였던 변경 전 패턴에서 첫 단언이 실패한다.
    """
    assert _pointers("이때read의 start_line을 준다") == {("read", "start_line")}
    assert _pointers("thread의 limit") == set()


# 지침은 인자를 두 형태로 가리킨다 — 도구 목록의 항목(`- mcp__deepassist__read : … start_line …`)과
# 호출 예시(`mcp__deepassist__read(file_path="…", start_line=820)`).
_LIST_ENTRY = re.compile(r"^- mcp__deepassist__(\w+)\s*:(.*?)(?=^- |^\S|\Z)", re.M | re.S)
_CALL = re.compile(r"mcp__deepassist__(\w+)\(([^)]*)\)")
_KWARG = re.compile(r"(\w+)\s*=")


def _guide_pointers(text: str) -> set[tuple[str, str]]:
    found = set()
    for tool, body in _LIST_ENTRY.findall(text):
        for arg in _ALL_ARGS:
            if re.search(rf"(?<![A-Za-z_]){arg}(?![A-Za-z_])", body):
                found.add((tool, arg))
    for tool, inside in _CALL.findall(text):
        for arg in _KWARG.findall(inside):
            found.add((tool, arg))
    return found


def test_guide_pointer_patterns_have_teeth():
    sample = ("- mcp__deepassist__glob   : 경로 찾기 (pattern만 필수.\n"
              "                            limit으로 수를 정한다)\n"
              "- mcp__deepassist__write  : 쓰기 (file_path, content)\n"
              "예: mcp__deepassist__read(file_path=\"a\", start_line=820, end_line=900)\n")
    assert _guide_pointers(sample) == {
        ("glob", "limit"), ("read", "file_path"), ("read", "start_line"), ("read", "end_line")}


def test_guide_points_only_to_declared_args():
    pointers = _guide_pointers(prompts.DEEPASSIST_TOOL_GUIDE)
    for tool, args in _RANGE_ARGS.items():
        taught = {a for t, a in pointers if t == tool}
        assert taught & set(args), f"도구 지침이 {tool}의 범위 인자를 하나도 알려주지 않는다"
    missing = sorted(f"{t}.{a}" for t, a in pointers if a not in _declared(t))
    assert not missing, f"도구 지침이 선언되지 않은 인자를 가리킨다: {missing}"


def test_error_hints_point_only_to_declared_args():
    text = " ".join(message for _code, _hints, message in orchestrator._ERROR_HINTS)
    pointers = _pointers(text)
    assert pointers, "오류 안내에서 범위 인자를 가리키는 자리를 하나도 찾지 못했다"
    missing = sorted(f"{t}.{a}" for t, a in pointers if a not in _declared(t))
    assert not missing, f"오류 안내가 선언되지 않은 인자를 가리킨다: {missing}"


@pytest.mark.parametrize("needle", [
    "[컨텍스트 한도",          # 절 자체
    "start_line", "end_line",   # 나눠 읽기
    "include",                  # 검색 범위 좁히기
    "작은 단위로 나눠",          # 작업 나누기
    "처리하지 못한 범위",        # 일부만 처리했을 때의 정직성(최종 답에서)
])
def test_guide_carries_context_budget_rules(needle):
    assert needle in prompts.DEEPASSIST_TOOL_GUIDE


def test_guide_no_longer_orders_reading_everything():
    """예전 지침은 "glob `**/*` → 목록의 각 파일을 read"로 **전량 읽기를 지시**했다."""
    assert "목록의 각 파일을" not in prompts.DEEPASSIST_TOOL_GUIDE
    assert "전부 읽지 않는다" in prompts.DEEPASSIST_TOOL_GUIDE


# ── 노브 ──────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("raw,expected", [
    ("", 500), ("   ", 500), ("abc", 500), ("0", 500), ("-3", 500), ("250", 250), (" 250 ", 250),
])
def test_blank_or_invalid_knob_falls_back(monkeypatch, raw, expected):
    """`.env`가 `KEY=`로 내보내면 변수는 **빈 문자열로 존재**한다 — `int("")`가 부팅을 깨면 안 된다."""
    monkeypatch.setenv("DEEPASSIST_READ_MAX_LINES", raw)
    assert config._positive_int("DEEPASSIST_READ_MAX_LINES", 500) == expected


def test_guide_does_not_ask_whether_to_continue():
    """에이전트는 묻지 않고 진행한다 — 확인은 지시가 모순되거나 되돌릴 수 없는 변경일 때뿐(2026-10-11 사용자 지시).
    예전 지침은 한 턴에 못 끝낼 규모면 "이어서 진행할지 사용자에게 물어라"였다 — 변경 전 prompts.py에서 실패한다."""
    guide = prompts.DEEPASSIST_TOOL_GUIDE
    assert "진행할지 사용자에게 물어" not in guide
    assert "진행 여부를 묻지 마라" in guide
    assert "서로 모순되거나" in guide and "되돌릴 수 없는 변경" in guide
    assert "사용자가 명시하지 않은" in guide


def test_guide_never_permits_ending_the_turn_midway():
    """지침은 할 일이 남은 채 턴을 끝내라고 허용하지 않는다(2026-10-23).

    예전 "작업 나누기"는 "컨텍스트가 모자라면 이번 턴을 단위 경계에서 마치고, 다음 메시지를 받으면 이어간다"였다.
    운영 모델이 첫 응답부터 그 경계를 적용해 "~을 먼저 확인하겠습니다."만 쓰고 도구 호출 없이 턴을 끝내고, 아무 다음
    메시지에나 이어갔다. 대신 루프의 사실(도구 호출 없는 응답 = 최종 답)을 알린다.
    음성 대조: 변경 전 prompts.py에서 실패한다.
    """
    guide = prompts.DEEPASSIST_TOOL_GUIDE
    assert "단위 경계에서 마쳐라" not in guide
    assert "다음 메시지를 받으면" not in guide
    assert "처음부터 다시 시작해야" not in guide
    assert "도구를 호출하지 않고 응답을 끝내면 그 응답이 최종 답이 되고 턴이 끝난다" in guide
