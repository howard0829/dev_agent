"""SDK 훅 조립(deepassist/hooks.py) — 어느 턴에 어떤 훅이 실리는가.

고정하는 계약
  · 실을 것이 없으면 None — `_build_options`가 `hooks` 키를 넣지 않아 종전 opts와 같다.
  · 승인 게이트(APPROVAL_TOOLS)면 PreToolUse keep-alive(no-op, continue).
  · 추가 맥락이 있으면 UserPromptSubmit 훅이 그 글을 `additionalContext`로 돌려준다.
  · 둘이 함께면 이벤트별로 하나씩 — 서로를 덮지 않는다.
  · 오케스트레이터가 훅을 직접 만들지 않는다(HookMatcher는 hooks.py에만).

음성 대조(2026-10-11): 모듈이 없던 시점에는 import부터 실패한다. 변이 — 두 이벤트를 같은 키로 조립한 사본에서 셋째 테스트가,
orchestrator에 HookMatcher를 되살린 사본에서 마지막 테스트가 실패한다.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from deepassist.hooks import build_hooks, keepalive_pre_tool_use

ROOT = Path(__file__).resolve().parents[1]


def _call(matcher, payload=None):
    return asyncio.run(matcher.hooks[0](payload or {}, None, None))


def test_nothing_to_hook_is_none():
    assert build_hooks(approval_gate=False, prompt_context=None) is None
    assert build_hooks(approval_gate=False, prompt_context="") is None


def test_approval_gate_keepalive():
    h = build_hooks(approval_gate=True, prompt_context=None)
    assert set(h) == {"PreToolUse"}
    (m,) = h["PreToolUse"]
    assert m.matcher is None and _call(m) == {"continue_": True}
    assert asyncio.run(keepalive_pre_tool_use({}, None, None)) == {"continue_": True}


def test_prompt_context_and_both_events():
    h = build_hooks(approval_gate=True, prompt_context="안내")
    assert set(h) == {"PreToolUse", "UserPromptSubmit"}
    out = _call(h["UserPromptSubmit"][0], {"prompt": "/mine:x a"})
    assert out == {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": "안내"}}
    assert _call(h["PreToolUse"][0]) == {"continue_": True}


def test_hooks_are_built_only_in_hooks_module():
    for p in (ROOT / "deepassist").rglob("*.py"):
        if p.name == "hooks.py":
            continue
        assert "HookMatcher" not in p.read_text(encoding="utf-8"), f"{p}: 훅은 deepassist/hooks.py에서만 만든다"


def test_prompt_context_fires_once_per_hook():
    """D16 — 큐에서 꺼낸 추가 지시가 UserPromptSubmit을 다시 울려도(0단계 P0-13) 안내는 첫 발화에만 붙는다.
    음성 대조: `fired` 가드를 지우면 둘째 호출도 additionalContext를 돌려준다."""
    h = build_hooks(approval_gate=False, prompt_context="안내")
    m = h["UserPromptSubmit"][0]
    first, second = _call(m, {"prompt": "a"}), _call(m, {"prompt": "b"})
    assert first["hookSpecificOutput"]["additionalContext"] == "안내"
    assert second == {}
    fresh = build_hooks(approval_gate=False, prompt_context="안내")   # 턴마다 새로 조립 — 다음 턴에는 다시 1회
    assert _call(fresh["UserPromptSubmit"][0], {})["hookSpecificOutput"]["additionalContext"] == "안내"
