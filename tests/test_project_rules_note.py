"""워크스페이스 루트의 `DeepAssist.md`(클라 `workspace_metadata.deepassist_md`) → 시스템 프롬프트 문단.

2026-12-05까지 클라는 접속마다 이 본문을 보냈지만 서버는 읽지 않았다 — 사용자가 둔 프로젝트 규칙이 모델에 닿지 않았다.
여기서 고정하는 것은 ① 본문이 `_build_options`의 `system_prompt.append`에 실린다 ② 없거나 이상한 값이면 아무것도 싣지 않는다
③ 상한을 넘으면 잘렸다는 사실이 보인다 ④ 제어 문자는 지우고 줄바꿈은 살린다.
"""

from __future__ import annotations

from types import SimpleNamespace

from deepassist import env_notes
from deepassist.env_notes import PROJECT_RULES_MAX, project_rules_note


def test_rules_are_included_with_heading():
    note = project_rules_note("# 규칙\n- 커밋 메시지는 한국어\n- tabs 금지")
    assert "DeepAssist.md" in note
    assert "- 커밋 메시지는 한국어\n- tabs 금지" in note


def test_missing_or_blank_or_non_string_gives_nothing():
    for raw in (None, "", "   \n\t", 123, {"a": 1}, ["x"]):
        assert project_rules_note(raw) == ""


def test_control_chars_stripped_newlines_kept():
    note = project_rules_note("A\x00B\x1b[31mC\nD\tE")
    assert "\x00" not in note and "\x1b" not in note
    assert "AB[31mC\nD\tE" in note


def test_overlong_is_cut_with_visible_marker():
    note = project_rules_note("x" * (PROJECT_RULES_MAX + 500))
    assert note.count("x") == PROJECT_RULES_MAX
    assert f"{PROJECT_RULES_MAX}자에서 잘렸습니다" in note


def test_build_options_appends_rules(monkeypatch):
    """`_build_options`가 실제로 그 문단을 `append`에 싣는다 — 함수만 있고 배선이 빠지는 것(이번 결함의 형태)을 막는다."""
    from deepassist import orchestrator

    captured = {}

    class FakeOptions:
        def __init__(self, **kw):
            captured.update(kw)

    monkeypatch.setattr(orchestrator, "ClaudeAgentOptions", FakeOptions, raising=False)
    monkeypatch.setattr(orchestrator, "build_agent_env", lambda *a, **k: {}, raising=False)
    monkeypatch.setattr(orchestrator, "context_window_of", lambda env: None, raising=False)
    monkeypatch.setattr(orchestrator, "_resolve_target", lambda s: (None, SimpleNamespace(model="m")), raising=False)
    monkeypatch.setattr(orchestrator, "_plugins_option", lambda s: None, raising=False)
    monkeypatch.setattr(orchestrator, "build_hooks", lambda **k: None, raising=False)
    monkeypatch.setattr(orchestrator, "_turn_prompt_context", lambda s: None, raising=False)
    monkeypatch.setattr(orchestrator.sdk_cli, "bundled_cli", lambda: None, raising=False)
    import deepassist.tools.delegated as delegated
    import deepassist.tools.knowledge as knowledge
    monkeypatch.setattr(delegated, "build_delegated_server", lambda s: object())
    monkeypatch.setattr(knowledge, "build_knowledge_server", lambda s: object())

    session = SimpleNamespace(
        workspace_meta={"shell": "bash", "deepassist_md": "규칙-ZEBRA-7731"},
        workspace="/home/u/proj", sdk_session_id=None, turn_model=None, context_window=None,
        client_os=lambda: "linux", ensure_agent_cwd=lambda: "/tmp/x", note_cli_stderr=lambda line: None,
        reserve_sdk_session=lambda: "00000000-0000-4000-8000-000000000000",
    )
    orchestrator.Orchestrator._build_options(orchestrator.Orchestrator.__new__(orchestrator.Orchestrator), session)
    append = captured["system_prompt"]["append"]
    assert "규칙-ZEBRA-7731" in append
    assert append.index("[현재 세션]") < append.index("규칙-ZEBRA-7731")

    captured.clear()
    session.workspace_meta = {"shell": "bash"}
    orchestrator.Orchestrator._build_options(orchestrator.Orchestrator.__new__(orchestrator.Orchestrator), session)
    assert "DeepAssist.md" not in captured["system_prompt"]["append"]
    assert env_notes.project_rules_note(None) == ""


def test_new_conversation_passes_reserved_session_id(monkeypatch):
    """새 대화는 서버가 정한 id를 `session_id`로 넘기고, 이어 가는 대화는 `resume`만 넘긴다."""
    from deepassist import orchestrator
    from deepassist.ws.session import Session

    captured = {}

    class FakeOptions:
        def __init__(self, **kw):
            captured.clear()
            captured.update(kw)

    monkeypatch.setattr(orchestrator, "ClaudeAgentOptions", FakeOptions, raising=False)
    monkeypatch.setattr(orchestrator, "build_agent_env", lambda *a, **k: {}, raising=False)
    monkeypatch.setattr(orchestrator, "context_window_of", lambda env: None, raising=False)
    monkeypatch.setattr(orchestrator, "_resolve_target", lambda s: (None, SimpleNamespace(model="m")), raising=False)
    monkeypatch.setattr(orchestrator, "_plugins_option", lambda s: None, raising=False)
    monkeypatch.setattr(orchestrator, "build_hooks", lambda **k: None, raising=False)
    monkeypatch.setattr(orchestrator, "_turn_prompt_context", lambda s: None, raising=False)
    monkeypatch.setattr(orchestrator.sdk_cli, "bundled_cli", lambda: None, raising=False)
    import deepassist.tools.delegated as delegated
    import deepassist.tools.knowledge as knowledge
    monkeypatch.setattr(delegated, "build_delegated_server", lambda s: object())
    monkeypatch.setattr(knowledge, "build_knowledge_server", lambda s: object())
    s = Session(bridge=None)        # type: ignore[arg-type]
    monkeypatch.setattr(s, "ensure_agent_cwd", lambda: "/tmp/x")
    build = orchestrator.Orchestrator._build_options
    o = orchestrator.Orchestrator.__new__(orchestrator.Orchestrator)

    build(o, s)
    sid = captured["session_id"]
    assert "resume" not in captured and sid in s.sdk_session_ids
    s.note_sdk_session(sid)
    build(o, s)
    assert captured["resume"] == sid and "session_id" not in captured


def test_meaningful_spaces_and_joiners_survive_crlf_normalized():
    """isprintable()로 거르던 때는 NBSP · 전각 공백 · ZWJ가 지워져 단어가 붙고 이모지가 깨졌다(2026-12-05 리뷰)."""
    note = project_rules_note("- a b　c\r\n- \U0001F468‍\U0001F469\x07")
    assert "a b　c\n- \U0001F468‍\U0001F469" in note
    assert "\r" not in note and "\x07" not in note
