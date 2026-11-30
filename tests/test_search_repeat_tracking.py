"""같은 검색 반복 · 빈 검색 연속 감지 (`_track_search_repeat`).

## 왜 이 경로가 있나

실사용 신고(2026-10-05): 모델이 grep을 패턴만 조금씩 바꾸며(또는 같은 인자로) 거듭 부르다 턴이
중단됐다. 서버에는 이를 보는 장치가 없었다 — 반복 감지는 "없는 경로"와 Bash 실패 유형뿐이고,
grep은 결과가 0건이어도 `success=True`라 아무 안내도 붙지 않았다. 없는 경로 반복에서 검증된 것과
같은 근거로(도구 결과는 그 순간에 읽힌다) 결과 본문에 안내를 붙인다. **턴은 끊지 않는다.**

⚠ 턴이 중단된 **직접 원인**(턴 한도·컨텍스트 초과·사용자 중지)은 로그가 없어 확정하지 못했다.
이 장치는 반복 자체를 줄이고 **로그에 보이게** 하는 것이다(`_LOG_KEYS`에 pattern 추가).

## ⚠ 이 테스트가 지키는 것

오탐하지 않는 것이 절반이다 — 다른 인자의 검색, 파일을 바꾼 뒤의 같은 검색, read의 반복(이어 읽기)
에 안내가 붙으면 모델이 정상 탐색을 멈춘다.

## 음성 대조 (수정 전 `delegated.py`·`session.py`로 이 파일을 돌려 실패를 확인했다, 2026-10-05)
"""

from __future__ import annotations

import asyncio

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


def run(session: Session, tool: str, args: dict) -> str:
    return asyncio.run(delegated._delegate(session, tool, args))["content"][0]["text"]


HIT = {"output": "🔍 2건 발견 (패턴: foo)\n/a.py:3:foo\n/b.py:9:foo", "success": True}
MISS = {"output": "🔍 패턴 'foo'에 일치하는 결과가 없습니다.", "success": True}
GLOB_MISS = {"output": "🔍 패턴 '**/x*'에 일치하는 파일이 없습니다. (검색 경로: /w)", "success": True}
OK = {"output": "ok", "success": True}

REPEAT = "같은 인자의 검색이"
STREAK = "연속"


# ── 동일 호출 반복 ───────────────────────────────────────────────────────────
def test_first_call_is_silent_second_identical_call_is_flagged():
    session = make_session([HIT, HIT])
    first = run(session, "grep", {"pattern": "foo", "path": "/w"})
    second = run(session, "grep", {"pattern": "foo", "path": "/w"})
    assert "[서버 안내]" not in first
    assert REPEAT in second and "2번째" in second


def test_repeat_hint_says_whether_the_result_was_empty():
    session = make_session([MISS, MISS])
    run(session, "grep", {"pattern": "foo"})
    assert "비어 있다" in run(session, "grep", {"pattern": "foo"})


def test_repeat_hint_does_not_claim_the_caller_already_has_it():
    """계수는 세션 공유다 — 병렬 서브에이전트의 첫 호출도 '2번째'로 센다. 그래서 안내는 "네가 이미
    받았다"가 아니라 "지금 받은 이 결과를 쓰라"여야 어느 에이전트에게든 맞는 말이 된다."""
    session = make_session([HIT, HIT])
    run(session, "grep", {"pattern": "foo"})
    out = run(session, "grep", {"pattern": "foo"})
    assert "서브에이전트" in out and "지금 받은 이 결과" in out
    assert "이미 받았다" not in out


def test_counters_are_per_session():
    """다중 클라이언트 — 다른 세션의 같은 검색은 반복이 아니다(상태는 Session 소유, 모듈 전역 금지)."""
    a, b = make_session([MISS, MISS]), make_session([MISS, MISS])
    run(a, "grep", {"pattern": "foo"})
    assert REPEAT not in run(b, "grep", {"pattern": "foo"})
    assert REPEAT in run(a, "grep", {"pattern": "foo"})
    assert b.turn_repeat_calls != a.turn_repeat_calls


def test_different_args_are_not_a_repeat():
    session = make_session([HIT, HIT, HIT])
    for p in ("foo", "bar", "baz"):
        assert REPEAT not in run(session, "grep", {"pattern": p})


def test_key_ignores_server_owned_args_but_not_model_args():
    """`include`가 다르면 다른 검색이다. 별칭(`glob`)으로 와도 같은 뜻이면 같은 검색이다."""
    session = make_session([HIT, HIT, HIT])
    run(session, "grep", {"pattern": "foo", "include": "**/*.py"})
    assert REPEAT not in run(session, "grep", {"pattern": "foo", "include": "**/*.ts"})
    assert REPEAT in run(session, "grep", {"pattern": "foo", "glob": "**/*.py"})


def test_read_repeats_are_not_tracked():
    """read를 같은 구간으로 두 번 읽는 것은 흔한 정상 동작(이어 읽기·수정 뒤 확인)이다."""
    session = make_session([{"output": "📄 /a (줄 1-3/3)\n1\tx", "success": True}] * 2)
    run(session, "read", {"file_path": "/a"})
    assert "[서버 안내]" not in run(session, "read", {"file_path": "/a"})


def test_failed_searches_are_not_counted_as_repeats():
    """실패(잘못된 정규식 등)는 본문이 이미 원인을 말한다 — 여기서 겹쳐 붙이지 않는다."""
    bad = {"output": "❌ 잘못된 정규식: Unterminated group", "success": False}
    session = make_session([bad, bad])
    run(session, "grep", {"pattern": "("})
    assert REPEAT not in run(session, "grep", {"pattern": "("})


# ── 빈 검색 연속 ─────────────────────────────────────────────────────────────
def test_three_consecutive_empty_searches_are_flagged():
    session = make_session([MISS, MISS, MISS])
    outs = [run(session, "grep", {"pattern": p}) for p in ("a", "b", "c")]
    assert STREAK not in outs[0] and STREAK not in outs[1]
    assert STREAK in outs[2] and "3회" in outs[2]


def test_a_hit_resets_the_empty_streak():
    session = make_session([MISS, MISS, HIT, MISS])
    for p in ("a", "b"):
        run(session, "grep", {"pattern": p})
    run(session, "grep", {"pattern": "c"})
    assert STREAK not in run(session, "grep", {"pattern": "d"})


def test_glob_empty_results_count_toward_the_streak():
    """glob의 0건 문구도 빈 검색이다 — grep과 glob을 번갈아 두드리는 패턴을 놓치지 않는다."""
    session = make_session([MISS, GLOB_MISS, MISS])
    run(session, "grep", {"pattern": "a"})
    run(session, "glob", {"pattern": "**/x*"})
    assert STREAK in run(session, "grep", {"pattern": "b"})


def test_only_one_hint_per_result():
    """반복이면서 빈 연속이기도 할 때 — 더 구체적인 반복 안내 하나만 붙는다."""
    session = make_session([MISS, MISS, MISS])
    run(session, "grep", {"pattern": "a"})
    run(session, "grep", {"pattern": "a"})
    third = run(session, "grep", {"pattern": "a"})
    assert REPEAT in third and STREAK not in third


# ── 상태의 수명 ──────────────────────────────────────────────────────────────
def test_mutating_tools_clear_the_counters():
    """파일을 바꾼 뒤의 같은 검색은 반복이 아니다 — 결과가 달라질 수 있다."""
    session = make_session([MISS, MISS, OK, MISS])
    run(session, "grep", {"pattern": "a"})
    run(session, "grep", {"pattern": "b"})
    run(session, "edit", {"file_path": "/a", "old_string": "x", "new_string": "a"})
    out = run(session, "grep", {"pattern": "a"})
    assert REPEAT not in out and STREAK not in out


def test_failed_bash_also_clears_the_counters():
    """exit≠0으로 끝난 bash(테스트 실패 등)도 파일을 바꾼 뒤일 수 있다 — 성공·실패 무관하게 비운다."""
    failed = {"output": "⚠️ 종료 코드: 1\nFAILED test_x", "success": False}
    session = make_session([MISS, MISS, failed, MISS])
    run(session, "grep", {"pattern": "a"})
    run(session, "grep", {"pattern": "b"})
    run(session, "bash", {"command": "pytest -q"})
    assert STREAK not in run(session, "grep", {"pattern": "c"})


class TimeoutOnBashBridge(FakeBridge):
    """`Bash` 위임만 서버 쪽 대기 상한에 걸린 것처럼 던진다 — 명령은 클라에서 이미 돌았을 수 있다."""

    async def request(self, msg_type, payload, timeout=None, max_timeout=None):
        if payload.get("tool_name") == "Bash":
            self.requests.append(payload)
            raise TimeoutError("도구 응답 타임아웃")
        return await super().request(msg_type, payload, timeout=timeout, max_timeout=max_timeout)


def test_bash_that_timed_out_also_clears_the_counters():
    """결과를 못 받은 bash도 파일을 바꿨을 수 있다 — 위임이 타임아웃으로 끝나도 비운다.

    비우지 않으면 뒤의 같은 검색에 "그 사이 파일을 바꾸지 않았으므로 결과는 같다"가 붙는다(거짓 안내).
    음성 대조: 변경 전 `delegated.py`에서 실패한다.
    """
    session = Session(TimeoutOnBashBridge([MISS, MISS, MISS]))       # type: ignore[arg-type]
    session.begin_turn()
    run(session, "grep", {"pattern": "a"})
    run(session, "grep", {"pattern": "b"})
    assert "도구 위임 실패" in run(session, "bash", {"command": "make -j8"})
    out = run(session, "grep", {"pattern": "a"})
    assert REPEAT not in out and STREAK not in out
    assert session.turn_repeat_calls == {delegated._call_key("grep", {"pattern": "a"}): 1}


def test_begin_turn_resets_counts():
    session = make_session([])
    session.turn_repeat_calls["grep:{}"] = 5
    session.turn_empty_searches = 4
    session.begin_turn()
    assert session.turn_repeat_calls == {} and session.turn_empty_searches == 0


def test_log_args_include_pattern():
    """성공한 grep도 로그에 **무엇을** 검색했는지 남긴다 — 신고 당시 로그엔 경로만 있었다."""
    logged = delegated._log_args({"pattern": "foo", "include": "**/*.py", "path": "/w", "max_matches": 9})
    assert logged == {"pattern": "foo", "include": "**/*.py", "path": "/w"}
