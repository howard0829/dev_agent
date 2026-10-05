"""터미널 `task_updated` 뒤 알림이 안 오면 유예 뒤 마감한다(`note_task_terminal` + `reconcile_missing_agents`).

## 왜 이 테스트가 있나

`task_updated`는 summary가 없어 즉시 마감하지 않고 `task_notification`을 기다린다 — 그건 맞다. 문제는
"영원히" 기다렸다는 것이다. 알림이 끝내 오지 않는 경우를 `background_tasks_changed` 대조에만 맡겼는데,
둘 다 오지 않으면 게이트가 `agents`를 돌려주고 drain 무활동 예산(1800s)까지 턴이 열려 있었다
(2026-10-05 검증에서 재현). SDK CHANGELOG 0.2.101은 "알림 없이 task_updated로 끝나는 경우"를 알려진
경로로 명시한다.

이제 터미널 updated는 `terminal_seen_at`을 찍고, 유예(`_BG_RECONCILE_GRACE_SECONDS`) 안에 알림이 오면
종전처럼 알림이 이기고(done + summary), 오지 않으면 `incomplete`로 마감한다(결과를 알 수 없다 — 디스크
폴백이 이어받는다).

## 음성 대조 (수정 전 `subagent.py`로 이 파일을 돌려 실패를 확인했다, 2026-10-05)
  · `test_terminal_updated_without_notification_ends_after_grace` — 옛 코드는 유예 뒤에도 `agents`.
"""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

from deepassist import subagent as sub_mod
from deepassist.orchestrator import Orchestrator

_spec = importlib.util.spec_from_file_location(
    "notif_fixtures", Path(__file__).with_name("test_subagent_notifications.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)


def updated(task_id, status, *, in_patch=True):
    data = {"task_id": task_id}
    if in_patch:
        data["patch"] = {"status": status}
    else:
        data["status"] = status
    return F.SystemMessage("task_updated", data)


def _spawned_and_updated(status="completed", **kw):
    return F._translate_all(F.AssistantMessage([F.ToolUseBlock("Agent", "t1")]),
                            F.started("t1", "a1"), updated("a1", status, **kw))


def test_terminal_updated_does_not_end_immediately():
    """종전 계약 유지 — 알림이 summary를 들고 뒤따르므로 updated만으로 즉시 마감하지 않는다."""
    s = _spawned_and_updated()
    assert "t1" in s.active_agents and s.turn_agents == {}
    assert s.active_agents["t1"]["terminal_seen_at"] is not None
    assert s.active_agents["t1"]["terminal_status"] == "completed"


def test_terminal_updated_without_notification_ends_after_grace(monkeypatch):
    """알림도 live 목록 변화도 없을 때 — 유예 뒤 incomplete로 마감한다(1800s 대기 금지)."""
    monkeypatch.setattr(sub_mod, "_BG_RECONCILE_GRACE_SECONDS", 0.2)
    s = _spawned_and_updated()

    async def go():
        first = await Orchestrator._end_gate(s)
        await asyncio.sleep(0.25)
        second = await Orchestrator._end_gate(s)
        return first, second
    assert asyncio.run(go()) == ("agents", None)
    assert s.turn_agents == {"incomplete": 1}


def test_notification_within_grace_wins(monkeypatch):
    """유예 안에 알림이 오면 종전과 똑같다 — done + summary, 이중 마감 없음."""
    monkeypatch.setattr(sub_mod, "_BG_RECONCILE_GRACE_SECONDS", 0.2)
    s = _spawned_and_updated()

    async def go():
        orc = Orchestrator()
        await orc._translate(s, F.notified("t1", "a1", summary="결과 본문"))
        await asyncio.sleep(0.25)
        # 알림 뒤의 게이트는 'followup'(모델의 후속 답변 대기)이지 'agents'가 아니다. 후속 대기 상한을
        # 넘긴 것으로 두면 None — 즉 유예가 지나도 reconcile이 두 번째 마감을 만들지 않는다.
        return await Orchestrator._end_gate(s, idle_seconds=10_000)
    assert asyncio.run(go()) is None
    assert s.turn_agents == {"done": 1} and s.collected_outputs == ["결과 본문"]
    assert s.active_agents == {}


def test_status_may_come_at_top_level_or_in_patch():
    a = _spawned_and_updated("failed", in_patch=True)
    b = _spawned_and_updated("stopped", in_patch=False)
    assert a.active_agents["t1"]["terminal_status"] == "failed"
    assert b.active_agents["t1"]["terminal_status"] == "stopped"


def test_non_terminal_updated_is_ignored():
    s = _spawned_and_updated("running")
    assert s.active_agents["t1"]["terminal_seen_at"] is None


def test_untracked_task_is_ignored():
    s = F._translate_all(F.AssistantMessage([F.ToolUseBlock("Agent", "t1")]),
                         updated("zzz", "completed"))
    assert s.active_agents["t1"]["terminal_seen_at"] is None


def test_live_list_reappearance_does_not_cancel_terminal_signal():
    """두 신호는 독립이다 — live 목록이 다시 보여 missing_since가 지워져도 터미널 updated는 남는다."""
    s = F._translate_all(F.AssistantMessage([F.ToolUseBlock("Agent", "t1")]), F.started("t1", "a1"),
                         F.changed(), updated("a1", "completed"), F.changed("a1"))
    assert s.active_agents["t1"]["missing_since"] is None
    assert s.active_agents["t1"]["terminal_seen_at"] is not None
