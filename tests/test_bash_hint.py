"""Bash 실패 유형별 **즉시 안내 주입** 계약 (`tools/delegated._maybe_bash_hint`).

## 왜 결과 본문에 붙이나

실측(2026-08-10 서버 로그): 같은 종류의 Bash 실패가 한 턴에 반복됐다 — `python3: command not
found`(exit 127), 300초 타임아웃, exit 128, 시그널 종료(code=null). 시스템 프롬프트에 안내가
있어도 모델이 **실패한 그 순간에** 떠올리지 못한다. 이미 검증된 `_track_missing_path`와 같은
근거로, 모델이 반드시 읽는 **도구 결과 본문**에 안내를 덧붙인다.

⚠ 이 계층은 **안내일 뿐 판정이 아니다.** 성공/실패(exit 코드 분류)는 클라 tool-executor의
  책임이고, 여기서 뒤집으면 오류를 삼키는 것이 된다(CLAUDE.md 최우선 원칙).

⚠ 매칭 문구는 **클라가 실제로 만드는 형태**에서 가져왔다(`tool-executor.ts: bash()`):
  `⚠️ 종료 코드: ${code}` / `❌ 명령 타임아웃 (${timeoutSec}초 초과): …`.
  클라 포맷을 바꾸면 여기 시그니처도 **같은 커밋에서** 고칠 것 — 어긋나면 안내가 조용히 사라진다.
"""

from __future__ import annotations

from deepassist import config
from deepassist.tools.delegated import _BASH_HINT_MARKER, _maybe_bash_hint


class TestExit127:
    """`command not found` — 비대화형 셸의 PATH에 없다."""

    _BODY = (
        "⚠️ 종료 코드: 127\n"
        "[stderr]\n"
        "/usr/bin/bash: line 1: python3: command not found"
    )

    def test_korean_label_triggers_hint(self):
        hint = _maybe_bash_hint(self._BODY)
        assert hint, "exit 127 본문에 안내가 붙지 않았다"
        assert "127" in hint

    def test_names_the_missing_command(self):
        """⚠ 안내는 **구체적**이어야 한다 — 일반론이면 모델이 같은 명령을 또 두드린다."""
        hint = _maybe_bash_hint(self._BODY)
        assert "command -v python3" in hint

    def test_falls_back_when_command_name_unparsable(self):
        hint = _maybe_bash_hint("⚠️ 종료 코드: 127\n(출력 없음)")
        assert hint and "command -v" in hint

    def test_english_label_also_matches(self):
        assert _maybe_bash_hint("Exit code 127\nfoo: command not found")

    def test_forbids_blind_retry(self):
        assert "재시도하지" in _maybe_bash_hint(self._BODY)

    def test_not_duplicated(self):
        once = self._BODY + _maybe_bash_hint(self._BODY)
        assert _maybe_bash_hint(once) == ""


class TestTimeout:
    """상한 초과 — 같은 명령 재시도는 같은 자리에서 다시 끊긴다."""

    _BODY = "❌ 명령 타임아웃 (300초 초과): cd /home/x && echo '=== RoCE 모드 큰 테이블"

    def test_korean_label_triggers_hint(self):
        assert _maybe_bash_hint(self._BODY)

    def test_offers_bounded_and_background_alternatives(self):
        hint = _maybe_bash_hint(self._BODY)
        assert "timeout" in hint          # ① 명령 자체에 상한
        assert "백그라운드" in hint        # ③ 띄워 두고 나중에 확인

    def test_states_the_server_limit(self):
        """모델이 상한 값을 알아야 작업을 쪼갤 크기를 정한다 — 값은 config가 SSOT."""
        assert str(int(config.TOOL_TIMEOUT)) in _maybe_bash_hint(self._BODY)

    def test_english_label_also_matches(self):
        assert _maybe_bash_hint("Command timed out after 300s")

    def test_not_duplicated(self):
        once = self._BODY + _maybe_bash_hint(self._BODY)
        assert _maybe_bash_hint(once) == ""

    def test_wins_over_127_when_command_text_is_echoed(self):
        """⚠ 타임아웃 본문에는 잘린 명령이 실린다 — 그 안의 문구에 끌려가면 안 된다."""
        body = "❌ 명령 타임아웃 (300초 초과): sh -c 'python3 x.py # command not found'"
        assert "타임아웃" in _maybe_bash_hint(body) or "상한" in _maybe_bash_hint(body)
        assert "command -v" not in _maybe_bash_hint(body)


class TestExit128:
    """치명적 오류 — 재시도로 회복되지 않는다. 부분 결과는 활용하라."""

    _BODY = (
        "⚠️ 종료 코드: 128\n"
        "total 24\ndrwxr-xr-x 6 ssdeng ppt 4096 Aug  5 17:22 general_parser\n"
        "[stderr]\nfatal: not a git repository (or any of the parent directories): .git"
    )

    def test_korean_label_triggers_hint(self):
        assert _maybe_bash_hint(self._BODY)

    def test_forbids_retry_and_points_at_the_repo(self):
        hint = _maybe_bash_hint(self._BODY)
        assert "반복하지" in hint or "재시도" in hint
        assert "저장소" in hint

    def test_tells_the_model_to_use_partial_stdout(self):
        """stdout에 앞선 명령의 결과가 남아 있다 — 버리게 두면 같은 일을 또 시킨다."""
        assert "부분 결과" in _maybe_bash_hint(self._BODY)

    def test_not_duplicated(self):
        once = self._BODY + _maybe_bash_hint(self._BODY)
        assert _maybe_bash_hint(once) == ""


class TestSignalExit:
    """종료 코드 null — 셸이 시그널로 죽었다(대개 자기 자신을 kill한 것)."""

    _BODY = "⚠️ 종료 코드: null\n파이프라인 중지 (PID=1311037 및 자식)"

    def test_null_label_triggers_hint(self):
        assert _maybe_bash_hint(self._BODY)

    def test_names_the_self_kill_pattern(self):
        """관측된 원인을 **구체적으로** 짚어야 다음 턴에 같은 명령을 안 쓴다."""
        hint = _maybe_bash_hint(self._BODY)
        assert "pkill" in hint and "$$" in hint

    def test_offers_pid_scoped_alternative(self):
        hint = _maybe_bash_hint(self._BODY)
        assert "pid=$!" in hint or "kill $pid" in hint
        assert "pgrep" in hint

    def test_english_label_also_matches(self):
        assert _maybe_bash_hint("Exit code null\n(no output)")

    def test_not_duplicated(self):
        once = self._BODY + _maybe_bash_hint(self._BODY)
        assert _maybe_bash_hint(once) == ""

    def test_numeric_codes_do_not_match_null(self):
        """⚠ 음성 대조 — "null"이 숫자 코드 본문에 잘못 걸리면 안내가 사실과 어긋난다."""
        hint = _maybe_bash_hint("⚠️ 종료 코드: 2\nusage: grep …")
        assert hint == ""


class TestSilence:
    """⚠ 판별력 — 해당 없는 실패에는 **아무것도 붙이지 않는다**.

    아무 실패에나 붙기 시작하면 안내가 배경 소음이 되어, 정작 필요한 자리에서 읽히지 않는다.
    """

    def test_unrelated_failure(self):
        assert _maybe_bash_hint("⚠️ 종료 코드: 2\ngrep: 잘못된 정규식") == ""

    def test_catastrophic_block(self):
        assert _maybe_bash_hint("❌ 위험한 명령이 차단되었습니다\n명령: rm -rf /") == ""

    def test_empty_and_none(self):
        assert _maybe_bash_hint("") == ""
        assert _maybe_bash_hint(None) == ""


class TestShape:
    """주입 문구 자체의 형태 — 결과 본문 뒤에 그대로 이어 붙는다."""

    def test_marker_is_present(self):
        """중복 방지의 근거이자, 사람이 로그에서 '이건 서버가 붙인 것'을 구분하는 표식."""
        assert _BASH_HINT_MARKER in _maybe_bash_hint("⚠️ 종료 코드: 127\nfoo: command not found")

    def test_starts_with_blank_line(self):
        for body in ("⚠️ 종료 코드: 127\nx: command not found",
                     "❌ 명령 타임아웃 (300초 초과): x",
                     "⚠️ 종료 코드: 128\nfatal",
                     "⚠️ 종료 코드: null\n(출력 없음)"):
            assert _maybe_bash_hint(body).startswith("\n\n"), body
