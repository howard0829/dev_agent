"""내 스킬 턴 — `mine:*` 검증 · 그 턴의 버전 고정 · 턴 도중 동기화(orchestrator `_skill_rejection` · ws/skills_sync).

설계: docs/design/skills-ui.html D2 · D7 · D10 · §09 · V12.

고정하는 계약
  · `mine:*`는 이 연결의 세션 사본만 본다: 받지 않는 연결 · 동기화 전 · 목록에 없음 → 각각의 사유로 거절(SDK 미기동,
    `agent_complete` 1회). 통과하면 `plugins=[{"type": "local", "path": <그 순간의 버전>}]`, 프롬프트 0번이 `/mine:<이름>`.
  · 그 버전은 **턴(실행 태스크)이 끝날 때까지** 고정된다 — 정상 종료·예외·취소 모두 끝나면 풀린다.
  · 턴 도중 동기화가 와도 그 턴의 버전은 지워지지 않고, 턴이 끝난 뒤의 동기화가 지운다. 중지된 턴이 정리 중일 때 새 턴이
    다른 버전을 고정해도 서로의 고정을 덮지 않는다.
  · 고정이 남아 있으면 세션 사본 회수를 보류한다(살아 있는 CLI가 쓰는 디렉토리를 지우지 않는다).

## 음성 대조 (2026-10-11)
  · 구현 전(2-2까지)의 `_skill_rejection`은 `mine:*`를 언제나 "받지 않습니다"로 거절해 통과·고정 테스트가 실패한다.
  · 고정을 턴 상태(`begin_turn`이 비우는 값)로 두는 변이 · 완료 콜백 없이 고정만 하는 변이에서 해제·회전 테스트가 실패한다.
"""
from __future__ import annotations

import asyncio
import importlib.util
import os
from pathlib import Path

import pytest

from deepassist import orchestrator as orch_mod
from deepassist import skills as sk
from deepassist.orchestrator import Orchestrator, _plugins_option, _skill_rejection
from deepassist.protocol import MessageType as MT
from deepassist.skills import SkillCatalog
from deepassist.ws.skills_sync import UserSkills

_spec = importlib.util.spec_from_file_location(
    "notif_fixtures", Path(__file__).with_name("test_subagent_notifications.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

SID = "c" * 32


def md(name, tag="v1"):
    return f"---\nname: {name}\ndescription: d\ndisable-model-invocation: true\n---\n{tag} $ARGUMENTS\n"


class Bridge:
    is_closed = False

    def __init__(self):
        self.sent = []

    async def send(self, t, p):
        self.sent.append((t, p))


@pytest.fixture
def cat(tmp_path):
    c = SkillCatalog(str(tmp_path / "none"))
    c.user_root = str(tmp_path / "ss")
    return c


def user_skills(cat, *names, tag="v1"):
    us = UserSkills(SID, Bridge(), cat)

    async def go():
        us.submit({"seq": 1, "skills": [{"name": n, "content": md(n, tag)} for n in names]})
        await us.task
    asyncio.run(go())
    return us


def session_with(cat, us, skill):
    s = F._session()
    s.skill_catalog, s.user_skills = cat, us
    s.update_from_user_message({"skill": skill})
    s.begin_turn()
    return s


def versions(cat):
    return sorted(n for n in os.listdir(os.path.join(cat.user_root, SID)) if n.startswith("v"))


# ── 검증 ──

def test_mine_reasons(cat):
    assert _skill_rejection(session_with(cat, None, "mine:pr")) == "이 서버는 내 스킬을 받지 않습니다."
    fresh = UserSkills(SID, Bridge(), cat)
    assert "동기화가 아직 끝나지" in _skill_rejection(session_with(cat, fresh, "mine:pr"))
    us = user_skills(cat, "other")
    assert "내 스킬에 없는 스킬입니다: /mine:pr" in _skill_rejection(session_with(cat, us, "mine:pr"))


def test_mine_passes_and_builds_plugin_and_prefix(cat):
    us = user_skills(cat, "pr")

    async def turn():
        s = session_with(cat, us, "mine:pr")
        assert _skill_rejection(s) is None
        return s
    s = asyncio.run(turn())
    assert _plugins_option(s) == [{"type": "local", "path": us.dir}]
    assert Orchestrator()._augment_prompt(s, "범위") == "/mine:pr 범위"
    assert us.pinned == {}                                  # 태스크가 끝나 고정이 풀렸다


# ── 고정의 수명 = 실행 태스크의 수명 ──

@pytest.mark.parametrize("ending", ["normal", "error", "cancel"])
def test_pin_released_when_turn_task_ends(cat, ending):
    us = user_skills(cat, "pr")

    async def go():
        held = asyncio.Event()

        async def turn():
            us.pin()
            held.set()
            if ending == "error":
                raise RuntimeError("x")
            if ending == "cancel":
                await asyncio.sleep(10)
        t = asyncio.create_task(turn())
        await held.wait()
        assert sum(us.pinned.values()) == 1
        if ending == "cancel":
            t.cancel()
        await asyncio.gather(t, return_exceptions=True)
        await asyncio.sleep(0)
        return dict(us.pinned)
    assert asyncio.run(go()) == {}


def test_sync_during_turn_keeps_pinned_version_until_turn_ends(cat):
    us = user_skills(cat, "pr", tag="v1")

    async def go():
        release = asyncio.Event()
        pinned_v = {}

        async def turn():
            pinned_v["path"] = us.pin()
            await release.wait()
        t = asyncio.create_task(turn())
        await asyncio.sleep(0)
        us.submit({"seq": 2, "skills": [{"name": "pr", "content": md("pr", "v2")}]})
        await us.task
        during = versions(cat)                              # 턴 도중: 고정된 v1 + 새 v2
        release.set()
        await t
        us.submit({"seq": 3, "skills": [{"name": "pr", "content": md("pr", "v3")}]})
        await us.task
        return pinned_v["path"], during, versions(cat)
    path, during, after = asyncio.run(go())
    assert os.path.basename(path) == "v1" and during == ["v1", "v2"] and after == ["v3"]


def test_retiring_turn_and_new_turn_pin_separately(cat):
    us = user_skills(cat, "pr", tag="v1")

    async def go():
        gate_old, gate_new = asyncio.Event(), asyncio.Event()

        async def turn(gate):
            us.pin()
            await gate.wait()
        old = asyncio.create_task(turn(gate_old))           # 중지되어 정리 중인 턴
        await asyncio.sleep(0)
        us.submit({"seq": 2, "skills": [{"name": "pr", "content": md("pr", "v2")}]})
        await us.task
        new = asyncio.create_task(turn(gate_new))           # 새 버전을 고정한 다음 턴
        await asyncio.sleep(0)
        both = sorted(os.path.basename(p) for p in us.pinned)
        gate_old.set()
        await old
        await asyncio.sleep(0)
        left = sorted(os.path.basename(p) for p in us.pinned)
        gate_new.set()
        await new
        return both, left
    both, left = asyncio.run(go())
    assert both == ["v1", "v2"] and left == ["v2"]


def test_release_holds_while_pinned(cat, caplog):
    us = user_skills(cat, "pr")
    us.pinned[us.dir] += 1                                  # 정리되지 않은 턴이 쥐고 있다
    us.release(True)
    assert os.path.isdir(us.dir) and "회수 보류" in caplog.text
    us.pinned.clear()
    us.release(True)
    assert not os.path.exists(os.path.join(cat.user_root, SID))


# ── run(): 거절은 빈 턴 1회 · 통과하면 SDK가 mine 플러그인을 받는다 ──

def run_turn(monkeypatch, session, prompt):
    seen = {}

    def fake_query(prompt, options):
        seen["prompt"], seen["options"] = prompt, options

        async def gen():
            yield F.AssistantMessage([F.TextBlock("OK")])
            yield F.ResultMessage("OK", num_turns=1)
        return gen()
    monkeypatch.setattr(orch_mod, "_SDK_OK", True)
    monkeypatch.setattr(orch_mod, "query", fake_query, raising=False)
    monkeypatch.setattr(Orchestrator, "_build_options", lambda self, s: {"plugins": _plugins_option(s)})
    monkeypatch.setattr(Orchestrator, "_synthesize", lambda self, s, c, o: F._none())
    asyncio.run(Orchestrator().run(session, prompt))
    return seen


def test_run_mine_turn(monkeypatch, cat):
    us = user_skills(cat, "pr")
    s = F._session()
    s.skill_catalog, s.user_skills = cat, us
    s.update_from_user_message({"skill": "mine:pr"})
    seen = run_turn(monkeypatch, s, "본문")
    assert seen["prompt"] == "/mine:pr 본문" and seen["options"] == {"plugins": [{"type": "local", "path": us.dir}]}
    assert len(F._of(s, MT.AGENT_COMPLETE)) == 1 and us.pinned == {}


def test_run_mine_rejected_once(monkeypatch, cat):
    s = F._session()
    s.skill_catalog, s.user_skills = cat, UserSkills(SID, Bridge(), cat)
    s.update_from_user_message({"skill": "mine:pr"})
    assert run_turn(monkeypatch, s, "본문") == {}
    assert [e["code"] for e in F._of(s, MT.ERROR)] == ["skill_unknown"]
    assert len(F._of(s, MT.AGENT_COMPLETE)) == 1
