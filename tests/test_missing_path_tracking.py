"""없는 경로 반복 시도 감지 + bash 타임아웃 주입 — 위임 경로 계약 테스트.

## 왜 이 경로가 있나

실측(2026-08-07): 사용자 PC에 **존재하지 않는** 프로젝트 경로로 read→bash→bash…를 4회 연속
시도하며 턴 하나가 통째로 낭비됐다(서버 로그에 "모델 도구 실패(메인)" 6건 연쇄). 서버는 클라의
실패 문구를 그대로 돌려줄 뿐 "이 경로가 없다"는 사실을 알려주지 않아 모델이 같은 경로를 계속
두드렸다. `_track_missing_path`가 반복을 세어 2회째부터 결과에 경로 확인 안내를 주입한다.

## ⚠ 이 테스트가 지키는 것

**오탐하지 않는 것**이 절반이다. 시그니처가 넓어지면 멀쩡한 실패(권한 없음·정규식 오류·
Edit의 `old_string을 찾을 수 없습니다`)에 엉뚱한 경로 안내가 붙어 모델을 더 헤매게 만든다 —
`test_edit_old_string_miss_is_not_a_missing_path`를 약화시키지 말 것.
"""

from __future__ import annotations

import asyncio

import pytest

from deepassist import config
from deepassist.tools import delegated
from deepassist.ws.session import Session


class FakeBridge:
    """`_delegate`가 실제로 쓰는 면만 흉내낸다 — 위임 요청을 받아 미리 정한 결과를 돌려준다."""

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


def run(coro):
    return asyncio.run(coro)


# ── 시그니처 판정 ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("output", [
    "❌ 파일을 찾을 수 없습니다: D:/proj/general_parser/CURRENT_STATUS.md",
    "head: cannot open 'o_ocp.log' for reading: No such file or directory",
    "ls: cannot access '/home/u/none': No such file or directory",
    "The system cannot find the path specified.",
])
def test_detects_missing_path_outputs(output):
    assert delegated._looks_like_missing(output) is True


@pytest.mark.parametrize("output", [
    "❌ 권한이 없습니다 (EACCES)",
    "❌ 잘못된 정규식: Unterminated group",
    "⚠️ 종료 코드: 1 (출력 없음)",
    # ⚠ 파일은 **있고** 문자열이 없는 경우다. 여기에 경로 안내를 붙이면 모델이 멀쩡한 파일을
    #   버리고 엉뚱한 곳을 뒤진다 — 맨 "찾을 수 없습니다"를 시그니처에 넣지 말 것.
    "❌ old_string을 찾을 수 없습니다. 먼저 read로 현재 내용을 확인하세요.",
])
def test_does_not_flag_other_failures(output):
    assert delegated._looks_like_missing(output) is False


def test_edit_old_string_miss_is_not_a_missing_path():
    """Edit의 문자열 불일치는 경로 문제가 아니다 — 카운트도 늘지 않아야 한다."""
    session = make_session([])
    hint = delegated._track_missing_path(
        session, "edit", {"file_path": "/home/u/a.py"},
        "❌ old_string을 찾을 수 없습니다")
    assert hint == ""
    assert session.turn_failed_paths == {}


# ── 추적 키 ─────────────────────────────────────────────────────────────────
def test_path_key_prefers_explicit_args():
    assert delegated._path_key("read", {"file_path": "/a/b.md"}) == "/a/b.md"
    assert delegated._path_key("glob", {"pattern": "**/*", "path": "/a/b/"}) == "/a/b"


def test_path_key_extracts_bash_cd_target():
    """bash엔 경로 인자가 없다 — 관측된 실패 형태(`cd <없는 경로> && …`)만 보수적으로 뽑는다."""
    key = delegated._path_key(
        "bash", {"command": 'cd "/home/u/parallel version" && PDF_PATH=x python3 run.py'})
    assert key == "/home/u/parallel version"
    # 앞에 cd가 없으면 추측하지 않는다(엉뚱한 경로에 실패를 귀속시키지 않기 위함).
    assert delegated._path_key("bash", {"command": "python3 run.py"}) is None


# ── 반복 감지 ────────────────────────────────────────────────────────────────
def test_first_failure_is_silent_second_injects_hint():
    """1회는 정상적인 탐색(추측→확인)이라 그대로 두고, 두 번째부터 개입한다."""
    session = make_session([])
    missing = "❌ 파일을 찾을 수 없습니다: /home/u/none/STATUS.md"

    first = delegated._track_missing_path(
        session, "read", {"file_path": "/home/u/none/STATUS.md"}, missing)
    assert first == ""
    assert session.turn_failed_paths["/home/u/none/STATUS.md"] == 1

    second = delegated._track_missing_path(
        session, "read", {"file_path": "/home/u/none/STATUS.md"}, missing)
    assert "/home/u/none/STATUS.md" in second
    assert "glob" in second                      # 실제 위치를 찾으라는 지시가 들어간다
    assert session.turn_failed_paths["/home/u/none/STATUS.md"] == 2


def test_counts_are_per_path():
    """서로 다른 경로 1회씩은 반복이 아니다 — 합산해서 안내를 붙이면 오탐이다."""
    session = make_session([])
    for p in ("/a/x.md", "/b/y.md"):
        assert delegated._track_missing_path(
            session, "read", {"file_path": p}, f"❌ 파일을 찾을 수 없습니다: {p}") == ""
    assert session.turn_failed_paths == {"/a/x.md": 1, "/b/y.md": 1}


def test_begin_turn_resets_counts():
    """카운트는 **턴 단위**다. 남겨두면 지난 턴에 없던 경로가 이번 턴에 생겨도 안내가 붙는다."""
    session = make_session([])
    session.turn_failed_paths["/a/x.md"] = 2
    session.begin_turn()
    assert session.turn_failed_paths == {}


# ── 위임 왕복 통합 ───────────────────────────────────────────────────────────
def test_delegate_appends_hint_on_repeated_failure():
    """실제 `_delegate` 경로에서 두 번째 실패 결과에 안내가 붙는가(모델이 보는 본문)."""
    fail = {"output": "❌ 파일을 찾을 수 없습니다: /home/u/none/STATUS.md", "success": False}
    session = make_session([dict(fail), dict(fail)])

    r1 = run(delegated._delegate(session, "read", {"file_path": "/home/u/none/STATUS.md"}))
    r2 = run(delegated._delegate(session, "read", {"file_path": "/home/u/none/STATUS.md"}))

    assert "[서버 안내]" not in r1["content"][0]["text"]
    assert "[서버 안내]" in r2["content"][0]["text"]
    assert r2["is_error"] is True                # 안내를 붙여도 실패는 실패다


def test_delegate_does_not_touch_successful_results():
    session = make_session([{"output": "🔍 0개 파일", "success": True}])
    r = run(delegated._delegate(session, "glob", {"pattern": "**/*", "path": "/a"}))
    assert r["is_error"] is False
    assert session.turn_failed_paths == {}


# ── bash 타임아웃 주입 ───────────────────────────────────────────────────────
def test_bash_request_carries_server_timeout():
    """상한의 SSOT는 서버 config다 — 클라가 자기 기본값으로 **서버보다 먼저** 끊지 않도록 싣는다."""
    session = make_session([{"output": "ok", "success": True}])
    run(delegated._delegate(session, "bash", {"command": "echo hi"}))
    sent = session.bridge.requests[0]            # type: ignore[attr-defined]
    assert sent["arguments"]["timeout"] == int(config.TOOL_TIMEOUT)


def test_bash_keeps_explicit_timeout():
    """모델이 명시한 값은 덮어쓰지 않는다(짧은 상한을 일부러 준 경우)."""
    session = make_session([{"output": "ok", "success": True}])
    run(delegated._delegate(session, "bash", {"command": "sleep 1", "timeout": 5}))
    assert session.bridge.requests[0]["arguments"]["timeout"] == 5   # type: ignore[attr-defined]


def test_non_bash_tools_get_no_timeout_arg():
    """read/glob은 클라 계약에 timeout 인자가 없다 — 없는 인자를 실어 보내지 않는다."""
    session = make_session([{"output": "본문", "success": True}])
    run(delegated._delegate(session, "read", {"file_path": "/a/b.md"}))
    assert "timeout" not in session.bridge.requests[0]["arguments"]   # type: ignore[attr-defined]
