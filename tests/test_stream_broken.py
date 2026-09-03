"""SDK↔CLI **스트림 파손**의 관측과 안내 (2026-09-03 사고).

대규모 코드 리뷰 도중 턴이 통째로 죽었다:

    Exception: Failed to decode JSON: JSON message exceeded maximum buffer size of 1048576 bytes…

SDK 전송 계층(`_internal/transport/subprocess_cli.py`)이 CLI stdout NDJSON을 누적하다 상한을
넘으면 리더 태스크가 죽는다 — **재동기화가 없어 그 턴의 스트림 전체가 끝난다.** 당시 우리 쪽에는
셋이 함께 비어 있었다:

  ① 분류표에 이 부류가 없어 `code=agent_error` · 안내 문구 없음(영문 예외 원문만 나갔다).
  ② 도구 결과 크기를 아무도 남기지 않아 "어느 프레임이 상한을 넘겼나"를 사후에 가릴 수 없었다.
  ③ CLI stderr 콜백이 없어 CLI측 단서가 0줄이었다.

여기서 고정하는 것은 ①② 그리고 ③의 **함수 동작**(`_log_cli_stderr_tail` · 링버퍼)이다.

⚠ **배선은 고정하지 못한다** — `_build_options`의 `stderr=session.note_cli_stderr`와
`run()`의 `except`가 `_log_cli_stderr_tail`을 부르는 지점은 SDK 실물(`query`·`ClaudeAgentOptions`)이
있어야 지나므로, 이 파일의 통과는 "배선이 살아 있다"를 뜻하지 않는다. 그 둘은 **SDK를 깐 환경의
스모크**로 확인한다. 여기 적어 두는 이유: "있다"와 "동작한다"를 이 파일이 구분하지 못한다는
사실 자체가 다음 사람에게 필요한 정보다(가짜 통과 금지).

음성 대조(판별력) — 아래 중 하나라도 되돌리면 이 파일이 실패해야 한다:
  · `_ERROR_HINTS`의 `sdk_stream_broken` 항목 삭제 → `test_stream_overflow_is_classified`
  · 그 항목을 다른 분류 **뒤로** 옮겨 문구가 가로채이게 함 → `test_*_still_wins` 두 건
  · `note_tool_output_size`의 WARNING 삭제/INFO 하향 → `test_large_tool_output_warns`
  · 임계를 무시하고 매번 경고 → `test_small_tool_output_is_silent`
  · `SDK_MAX_BUFFER_BYTES`의 하한(SDK 기본 1MB) 제거 → `test_buffer_knob_never_below_sdk_default`
  · CLI stderr 꼬리 로깅 삭제 → `test_stderr_tail_is_logged` 두 건
"""

from __future__ import annotations

import importlib
import logging

import types

from deepassist.orchestrator import _classify_error_text, _log_cli_stderr_tail
from deepassist.tools import note_tool_output_size
from deepassist.ws.session import Session


# ── ① 분류: 원인이 사용자 말로 전달되는가 ────────────────────────────────────

# 실제로 관측된 문구 그대로(0.1.6x는 타입을 잃고 맨 `Exception`으로 올라온다 —
# `_classify_agent_error`가 타입명을 앞에 붙여 이 형태가 된다).
_OBSERVED = ("Exception: Failed to decode JSON: JSON message exceeded maximum "
             "buffer size of 1048576 bytes...")


def test_stream_overflow_is_classified():
    """관측된 원문이 전용 코드 + 조치 문구로 분류된다(예전엔 agent_error·빈 문구)."""
    code, hint = _classify_error_text(_OBSERVED)
    assert code == "sdk_stream_broken"
    assert hint, "안내 문구가 비면 사용자는 영문 예외 원문만 본다 — 그게 사고 당시 상태다"
    # 조치가 실제로 적혀 있어야 한다. "오류가 났습니다"는 안내가 아니다.
    assert "새 대화" in hint


def test_plain_decode_failure_is_same_family():
    """상한 초과가 아닌 깨진 JSON도 같은 부류 — 조치(범위 축소·새 대화)가 같다."""
    code, _ = _classify_error_text("CLIJSONDecodeError: Failed to decode JSON: {\"type\"…")
    assert code == "sdk_stream_broken"


def test_unrelated_errors_are_not_swallowed():
    """판별력 — 아무 오류나 스트림 파손으로 몰지 않는다."""
    for text in ("ConnectionError: [Errno 111] Connection refused",
                 "TimeoutError: tool timed out",
                 "RuntimeError: something else entirely"):
        code, _ = _classify_error_text(text)
        assert code != "sdk_stream_broken", text


def test_context_overflow_still_wins():
    """새 항목이 **맨 앞**에 있어도 컨텍스트 초과를 가로채면 안 된다(문구가 겹치지 않는다)."""
    code, _ = _classify_error_text(
        "BadRequestError: This model's maximum context length is 32768 tokens")
    assert code == "llm_context_length_exceeded"


def test_auth_failure_still_wins():
    """401도 마찬가지 — 분류표의 순서를 바꿔도 서로를 삼키지 않아야 한다."""
    code, _ = _classify_error_text("AuthenticationError: 401 unauthorized")
    assert code == "llm_auth_failed"


# ── ② 계측: 큰 도구 출력이 로그에 남는가 ─────────────────────────────────────

def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def test_large_tool_output_warns(caplog):
    """임계 초과는 **WARNING**이다 — 기본 로그 레벨이 WARNING이라 INFO면 배포에서 안 보인다."""
    from deepassist import config
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="deepassist.tools"):
        note_tool_output_size("Grep", config.TOOL_OUTPUT_WARN_CHARS + 1, "pattern=x")
    hits = _warnings(caplog)
    assert len(hits) == 1, hits
    assert "Grep" in hits[0] and "pattern=x" in hits[0], hits[0]


def test_small_tool_output_is_silent(caplog):
    """평범한 출력은 조용하다 — 매번 경고하면 진짜 신호가 묻힌다."""
    from deepassist import config
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="deepassist.tools"):
        note_tool_output_size("Read", config.TOOL_OUTPUT_WARN_CHARS - 1)
    assert not _warnings(caplog)


# ── 노브: 완화값이 SDK 기본보다 낮아질 수 없는가 ─────────────────────────────

def test_buffer_knob_never_below_sdk_default(monkeypatch):
    """상한을 SDK 기본(1MB) **아래로** 내리면 더 자주 끊긴다 — 오설정을 바닥에서 막는다."""
    from deepassist import config
    monkeypatch.setenv("DEEPASSIST_SDK_MAX_BUFFER_BYTES", "1024")
    try:
        reloaded = importlib.reload(config)
        assert reloaded.SDK_MAX_BUFFER_BYTES == 1024 * 1024
    finally:
        monkeypatch.delenv("DEEPASSIST_SDK_MAX_BUFFER_BYTES", raising=False)
        importlib.reload(config)        # 다른 테스트가 보는 모듈 상태를 되돌린다


# ── ③ CLI stderr 꼬리: **있다 ≠ 동작한다** ─────────────────────────────────────

def _session() -> Session:
    """bridge 없이 상태만 가진 Session — 링버퍼만 쓴다."""
    s = Session.__new__(Session)
    Session.__init__(s, bridge=types.SimpleNamespace())
    return s


def test_stderr_tail_is_logged(caplog):
    """오류 경로에서 CLI stderr 꼬리가 **실제로** WARNING으로 나간다."""
    sess = _session()
    sess.note_cli_stderr("first line")
    sess.note_cli_stderr("  ")                  # 공백 줄은 담지 않는다
    sess.note_cli_stderr("last line")
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="deepassist.orchestrator"):
        _log_cli_stderr_tail(sess, "Exception")
    hits = _warnings(caplog)
    assert len(hits) == 1, hits
    assert "first line" in hits[0] and "last line" in hits[0]
    assert "2줄" in hits[0], hits[0]            # 공백 줄이 세어지면 안 된다


def test_stderr_absence_is_itself_reported(caplog):
    """한 줄도 못 받았다는 사실도 신호다 — 조용히 넘기면 콜백 미배선을 영영 못 본다."""
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="deepassist.orchestrator"):
        _log_cli_stderr_tail(_session(), "Exception")
    hits = _warnings(caplog)
    assert len(hits) == 1 and "CLI stderr 없음" in hits[0], hits


def test_stderr_tail_is_cleared_per_turn():
    """지난 턴의 잡음이 이번 진단에 섞이면 오진한다."""
    sess = _session()
    sess.note_cli_stderr("previous turn noise")
    sess.begin_turn()
    assert sess.cli_stderr_tail() == []


def test_stderr_ring_is_bounded():
    """무한 증가 금지 — 다중 세션이 한 프로세스에 함께 탄다."""
    from deepassist import config
    sess = _session()
    for i in range(config.CLI_STDERR_TAIL_LINES + 50):
        sess.note_cli_stderr(f"line {i}")
    tail = sess.cli_stderr_tail()
    assert len(tail) == config.CLI_STDERR_TAIL_LINES
    assert tail[-1] == f"line {config.CLI_STDERR_TAIL_LINES + 49}"   # 최신이 남는다


def test_server_direct_rag_result_is_measured_too(caplog, monkeypatch):
    """**서버직접 도구도 같은 규칙을 탄다** — rag 결과는 클라를 거치지 않을 뿐,
    CLI stdout의 NDJSON 한 프레임으로 되돌아가는 것은 위임 도구와 똑같다.

    ⚠ 판별력: `knowledge._call_sync`에서 `note_tool_output_size` 호출을 지우면 실패한다.
      (규칙은 `tools/CLAUDE.md`에 "모든 도구"로 적혀 있는데 이 도구만 빠져 있었다 —
       빠지면 스트림이 끊겼을 때 용의자 목록에서 조용히 사라진다.)
    """
    from types import SimpleNamespace
    from deepassist import config
    from deepassist.tools import knowledge

    big = "x" * (config.TOOL_OUTPUT_WARN_CHARS + 1)
    monkeypatch.setattr(knowledge, "_rag",
                        lambda: (SimpleNamespace(retrieve=lambda **kw: big), ""))
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="deepassist.tools"):
        out = knowledge._call_sync("retrieve", query="큰 결과가 나오는 질의")
    hits = _warnings(caplog)
    assert len(hits) == 1, hits
    assert "rag.retrieve" in hits[0] and "큰 결과가 나오는 질의" in hits[0], hits[0]
    # 관측이지 절단이 아니다 — 본문은 그대로 나간다.
    assert out["content"][0]["text"] == big
