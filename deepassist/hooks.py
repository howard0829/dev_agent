"""SDK 훅 — `ClaudeAgentOptions(hooks=...)`에 싣는 훅은 모두 여기서 만든다(SSOT).

훅은 CLI가 부르는 콜백이라 **SDK가 하는 일을 대신하지 않는다**(루트 CLAUDE.md "중복 제어 금지") — 여기 있는 훅은
옵션으로 동작을 유도하는 두 가지뿐이다.

- **PreToolUse keep-alive**(승인 게이트, §11-미검증): `can_use_tool` 콜백이 불리려면 스트리밍 입력 · 이 훅 · 대상 도구를
  `allowed_tools`에서 빼기가 함께 필요하다. 훅 자체는 아무것도 하지 않는다. `config.APPROVAL_TOOLS`가 비면(기본) 싣지 않는다.
- **UserPromptSubmit 추가 맥락**: 이번 턴의 사용자 메시지에 글을 덧붙인다(`additionalContext`). **스킬 턴**에서만 쓴다 —
  싣는 글은 복원 뒤 중단 안내(`transcript_restore.INTERRUPTED_TURN_NOTE`)와 되돌리기 피드백(`prompts.change_feedback_note`, 2026-11-05)이고
  조립은 `orchestrator._turn_prompt_context` 한 곳이다. 일반 턴은 같은 글을 프롬프트 앞에 붙인다(`_augment_prompt`).
  ⚠ 이 안내를 시스템 프롬프트(`system_prompt.append`)에 두지 말 것 — CLI(2.1.294 실측)는 이어가는 세션에서 **첫 턴의
  시스템 프롬프트를 기록 파일에서 다시 쓰고** 이후 턴에 바꾼 `append`를 버린다. 복원된 대화는 언제나 이어가는 세션이라
  그 경로의 안내는 한 번도 모델에 닿지 않았다(2026-10-11 실검증). 프롬프트 앞에 두면 슬래시가 0번 위치가 아니어서
  디스패치되지 않는다. 훅의 글은 슬래시 디스패치를 깨지 않고 그 턴의 메시지에 실린다(새 세션 · resume · 스트리밍 입력 모두 실측).

훅을 더하면 `build_hooks`에 인자를 더하고 `tests/test_sdk_hooks.py`에 고정한다. 오케스트레이터에 훅을 직접 만들지 말 것 —
이벤트가 같은 훅이 두 곳에서 조립되면 한쪽이 다른 쪽을 덮는다(`hooks`는 이벤트 이름이 키인 dict다).
⚠ 검증(§11): 훅 콜백 시그니처 `(input_data, tool_use_id, context)`와 반환 형태는 SDK 0.2.165 · CLI 2.1.294 실측.
SDK 의존 import는 함수 안에서 한다(SDK 미설치에도 서버가 뜬다).
"""
from __future__ import annotations

from typing import Any, Awaitable, Callable

HookFn = Callable[[Any, Any, Any], Awaitable[dict]]


async def keepalive_pre_tool_use(input_data, tool_use_id, context) -> dict:
    """스트리밍 입력을 열어두기 위한 PreToolUse no-op 훅(can_use_tool 동작 요건)."""
    return {"continue_": True}


def prompt_context_hook(text: str) -> HookFn:
    """이번 턴의 사용자 메시지에 `text`를 덧붙이는 UserPromptSubmit 훅 — **첫 발화 1회만**.

    ⚠ 실행 중 추가 지시(mid-turn steering, D16)가 큐에서 꺼내질 때 CLI는 UserPromptSubmit을 **다시** 울린다(0단계 실측
    P0-13 — 안내가 1회 → 2회). 매번 돌려주면 복원 뒤 중단 안내가 추가 지시에도 붙는다. 지금의 턴은 이 이벤트가 1회뿐이라
    기존 동작은 바뀌지 않는다(`tests/test_sdk_hooks.py` 2회 호출 대조).
    """
    fired = False

    async def _hook(input_data, tool_use_id, context) -> dict:
        nonlocal fired
        if fired:
            return {}
        fired = True
        return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": text}}
    return _hook


def build_hooks(*, approval_gate: bool, prompt_context: str | None) -> dict | None:
    """이 턴의 `hooks` 옵션. 실을 것이 없으면 None — 그때 opts에 `hooks` 키를 넣지 않아 종전과 같다."""
    events: dict[str, list[HookFn]] = {}
    if approval_gate:
        events["PreToolUse"] = [keepalive_pre_tool_use]
    if prompt_context:
        events["UserPromptSubmit"] = [prompt_context_hook(prompt_context)]
    if not events:
        return None
    from claude_agent_sdk import HookMatcher
    return {name: [HookMatcher(matcher=None, hooks=fns)] for name, fns in events.items()}
