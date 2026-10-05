"""위임 도구 인자 정규화 — 내장 도구 인자명 별칭 · 미선언 인자 처리.

## 왜 이 경로가 있나

실사용(2026-10-05): 모델이 Claude Code **내장 Read의 인자명** `offset`/`limit`으로 위임 read를
불렀다. 스키마에 없는 인자인데 MCP 입력 검증은 `additionalProperties`를 막지 않아 그대로 통과했고
(실제 SDK 0.1.50 + mcp 1.26으로 재현), 서버도 클라도 그 이름을 몰라 **매번 1~500줄**을 돌려줬다.
오류도 로그도 없었다. 모델은 내장 도구의 인자명으로 학습돼 있어 "선언된 이름만 쓰라"는 지침은
지켜지지 않는다 — 같은 뜻의 이름은 서버가 정식 이름으로 접는다(`_BUILTIN_ARG_ALIASES`).

뜻이 같지 않은 미선언 인자(내장 Grep의 `-i` 등)는 접을 곳이 없다. 버리되 **결과 본문에 알린다** —
조용히 버리면 모델은 "대소문자 무시로 검색했는데 없다"고 믿고 다음 판단을 그 위에 쌓는다.

## 음성 대조 (수정 전 `delegated.py`로 이 파일을 돌려 실패를 확인했다, 2026-10-05)

  · `_fold_builtin_aliases` 없이 → `TestAliases` 전부(offset이 그대로 클라로 가고 start_line이 없다)
  · `_drop_unknown_args` 없이 → `TestUnknownArgs`의 wire·hint 테스트
"""

from __future__ import annotations

import asyncio

import pytest

from deepassist import config
from deepassist.tools import delegated
from deepassist.ws.session import Session


class FakeBridge:
    def __init__(self, results: list[dict]):
        self.results = list(results)
        self.requests: list[dict] = []

    async def request(self, msg_type, payload, timeout=None, max_timeout=None):
        self.requests.append(payload)
        return self.results.pop(0) if self.results else {"output": "", "success": True}

    async def send(self, msg_type, payload):
        pass


def make_session(results: list[dict]) -> Session:
    s = Session(FakeBridge(results))       # type: ignore[arg-type]
    s.begin_turn()
    return s


def run(session: Session, tool: str, args: dict) -> dict:
    return asyncio.run(delegated._delegate(session, tool, args))


def sent(session: Session) -> dict:
    return session.bridge.requests[0]["arguments"]      # type: ignore[attr-defined]


def text(result: dict) -> str:
    return result["content"][0]["text"]


READ_OK = {"output": "📄 /a (줄 200-249/900)\n200\tx", "success": True}
GREP_OK = {"output": "🔍 1건 발견 (패턴: foo)\n/a.py:3:foo", "success": True}


# ── 별칭 ─────────────────────────────────────────────────────────────────────
class TestAliases:
    def test_read_offset_limit_become_start_line_max_lines(self):
        """내장 Read의 `offset`/`limit`이 클라가 아는 이름으로 도착한다 — 신고된 바로 그 경우."""
        session = make_session([READ_OK])
        run(session, "read", {"file_path": "/a", "offset": 200, "limit": 50})
        args = sent(session)
        assert args["start_line"] == 200
        assert args["max_lines"] == 50
        assert "offset" not in args and "limit" not in args

    def test_alias_values_still_get_the_server_cap(self):
        """별칭으로 와도 상한은 같다 — `limit: 999999`가 파일 전체를 올리면 안 된다(ADR-0010)."""
        session = make_session([READ_OK])
        run(session, "read", {"file_path": "/a", "limit": 999_999})
        assert sent(session)["max_lines"] == config.READ_MAX_LINES

    def test_offset_zero_reads_from_the_start(self):
        """내장 Read는 offset 0을 1로 취급한다 — 여기서도 처음부터 읽는다(인자 자체가 빠진다)."""
        session = make_session([READ_OK])
        run(session, "read", {"file_path": "/a", "offset": 0})
        assert "start_line" not in sent(session)

    def test_declared_name_wins_over_alias(self):
        """둘이 함께 오면 선언된 이름이 이긴다 — 어느 쪽이 의도인지 알 수 없을 때의 규칙."""
        session = make_session([READ_OK])
        run(session, "read", {"file_path": "/a", "offset": 10, "start_line": 200})
        assert sent(session)["start_line"] == 200

    def test_grep_glob_and_head_limit(self):
        """내장 Grep의 `glob`(파일 필터)·`head_limit`(결과 상한)."""
        session = make_session([GREP_OK])
        run(session, "grep", {"pattern": "foo", "glob": "**/*.py", "head_limit": 50})
        args = sent(session)
        assert args["include"] == "**/*.py"
        assert args["max_matches"] == 50
        assert "glob" not in args and "head_limit" not in args

    def test_aliases_leave_no_hint(self):
        """뜻이 보존됐으므로 모델에게 알릴 것이 없다 — 안내가 붙으면 배경 소음이다."""
        session = make_session([READ_OK])
        result = run(session, "read", {"file_path": "/a", "offset": 200})
        assert "무시했다" not in text(result)

    def test_aliases_only_for_listed_tools(self):
        """glob 도구의 `limit`은 **정식 인자**다 — read의 별칭 규칙이 번지면 안 된다."""
        session = make_session([{"output": "🔍 1개 파일 발견 (패턴: *)\n/a", "success": True}])
        run(session, "glob", {"pattern": "*", "limit": 10})
        assert sent(session)["limit"] == 10


# ── 미선언 인자 ─────────────────────────────────────────────────────────────
class TestUnknownArgs:
    def test_unknown_args_do_not_reach_the_client(self):
        session = make_session([GREP_OK])
        run(session, "grep", {"pattern": "foo", "-i": True, "output_mode": "content"})
        args = sent(session)
        assert "-i" not in args and "output_mode" not in args
        assert args["pattern"] == "foo"

    def test_model_is_told_what_was_dropped_and_what_is_accepted(self):
        session = make_session([GREP_OK])
        result = run(session, "grep", {"pattern": "foo", "-i": True, "output_mode": "content"})
        body = text(result)
        assert "[서버 안내]" in body
        assert "-i" in body and "output_mode" in body
        assert "pattern" in body and "include" in body       # 받는 인자 목록
        assert result["is_error"] is False                    # 판정은 바꾸지 않는다

    def test_case_insensitive_flag_gets_a_specific_note(self):
        """`-i`는 의미 손실이 크다 — 이 grep이 대소문자를 구분한다는 사실을 명시한다."""
        session = make_session([GREP_OK])
        assert "대소문자" in text(run(session, "grep", {"pattern": "foo", "-i": True}))

    def test_hint_is_appended_even_on_failure(self):
        """실패 원인이 그 인자일 수 있다 — 실패 결과에도 알린다."""
        session = make_session([{"output": "❌ 잘못된 정규식: x", "success": False}])
        result = run(session, "grep", {"pattern": "(", "-i": True})
        assert "무시했다" in text(result)
        assert result["is_error"] is True

    def test_description_is_dropped_silently(self):
        """내장 Bash의 `description`(UI용 설명)은 실행 의미가 없다 — 알리지 않는다."""
        session = make_session([{"output": "ok", "success": True}])
        result = run(session, "bash", {"command": "ls", "description": "list"})
        assert "description" not in sent(session)
        assert "무시했다" not in text(result)

    def test_bash_timeout_is_not_an_unknown_arg(self):
        """스키마엔 없지만 클라가 받는 인자 — 종전 계약(명시한 값 존중)을 유지한다."""
        session = make_session([{"output": "ok", "success": True}])
        result = run(session, "bash", {"command": "sleep 1", "timeout": 5})
        assert sent(session)["timeout"] == 5
        assert "무시했다" not in text(result)

    @pytest.mark.parametrize("tool,args,extra,result", [
        # 종전엔 그대로 클라에 닿아 동작하던 인자들 — 버리면 조용한 회귀다(검증 중 실제로 잡았다).
        ("edit", {"file_path": "/a", "old_string": "x", "new_string": "y"}, ("replace_all", True),
         {"output": "✅ 3곳 치환", "success": True}),
        ("web_search", {"query": "q"}, ("max_results", 10),
         {"output": "🔎 결과", "success": True}),
    ])
    def test_client_known_extras_still_reach_the_client(self, tool, args, extra, result):
        """`tool-executor.ts`가 읽는 인자는 스키마에 없어도 그대로 보낸다(`_CLIENT_EXTRA_ARGS`)."""
        session = make_session([result])
        out = run(session, tool, {**args, extra[0]: extra[1]})
        assert sent(session)[extra[0]] == extra[1]
        assert "무시했다" not in text(out)

    def test_same_dropped_arg_warns_once_per_session(self, caplog):
        """같은 (도구, 인자)는 세션당 첫 번째만 WARNING — 습관적으로 실어 보내는 모델이 로그를 도배하지 않게.
        모델에게 가는 안내는 **매번** 붙는다(그건 소음이 아니라 그 호출의 사실이다)."""
        session = make_session([GREP_OK, GREP_OK, GREP_OK])
        with caplog.at_level("INFO", logger="deepassist.tools.delegated"):
            outs = [run(session, "grep", {"pattern": p, "-i": True}) for p in ("a", "b", "c")]
        warns = [r for r in caplog.records if r.levelname == "WARNING" and "미선언 인자 버림" in r.getMessage()]
        assert len(warns) == 1
        assert all("무시했다" in text(o) for o in outs)
        assert session.seen_unknown_args == {"grep.-i"}

    def test_seen_set_survives_begin_turn(self):
        """억제 기억은 연결 단위다 — 턴마다 비우면 턴마다 한 번씩 다시 찍힌다."""
        session = make_session([GREP_OK])
        run(session, "grep", {"pattern": "a", "-i": True})
        session.begin_turn()
        assert session.seen_unknown_args == {"grep.-i"}

    def test_large_dropped_values_are_truncated_in_logs(self, caplog):
        """엉뚱한 이름으로 온 큰 본문(`write`의 `text=<10KB>`)이 로그 한 줄을 밀어내지 않는다."""
        session = make_session([{"output": "ok", "success": True}])
        with caplog.at_level("INFO", logger="deepassist.tools.delegated"):
            run(session, "write", {"file_path": "/a", "content": "", "text": "x" * 10_000})
        line = next(r.getMessage() for r in caplog.records if "미선언 인자 버림" in r.getMessage())
        assert len(line) < 400 and "+" in line and "자)" in line

    def test_clean_calls_are_untouched(self):
        """선언된 인자만 쓴 정상 호출엔 아무 것도 붙지 않는다."""
        session = make_session([GREP_OK])
        result = run(session, "grep", {"pattern": "foo", "include": "**/*.py"})
        assert "[서버 안내]" not in text(result)


# ── 선언 집합 ─────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("tool,expected", [
    ("bash", {"command"}),                                   # 단순 dict 스키마
    ("read", {"file_path", "start_line", "end_line", "max_lines"}),   # JSON Schema
    ("grep", {"pattern", "path", "include", "max_matches"}),
])
def test_declared_args_cover_both_schema_shapes(tool, expected):
    assert delegated._declared_args(tool) == frozenset(expected)


def test_unknown_tool_has_no_declared_args():
    """레지스트리에 없는 이름이면 아무 것도 버리지 않는다(판단 근거가 없다)."""
    args = {"a": 1}
    assert delegated._drop_unknown_args("nope", args) == (args, [])
