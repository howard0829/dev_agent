"""스킬 턴 — 검증 · 거절 · `plugins`는 스킬 턴에만 · 슬래시 접두 · 복원 뒤 중단 안내 위치.

설계: docs/design/skills-ui.html D2 · D10 · D14 · §09 orchestrator · S1 · S22.

고정하는 계약
  · 스킬 없는 턴: `_build_options`의 opts에 `plugins` 키가 **없다**, 프롬프트는 종전과 같다(S1·V14).
  · 스킬 턴: `plugins=[{"type": "local", "path": <기본 스킬 폴더>}]`, 프롬프트 0번 위치가 `/deepassist:<이름> `.
  · 거절(형식·없는 스킬·기능 꺼짐·내 스킬): `error(skill_unknown)` + `agent_complete` **정확히 1회**, SDK를 띄우지
    않는다. CLI 내장 스킬 이름도 형식에서 거절된다(D14 — 칩 경로로 내장 스킬을 실행할 수 없다).
  · `turn_skill`은 메시지마다 덮어쓰고, 플러그인 경로는 턴마다 비운다 — 앞 스킬이 다음 턴에 남지 않는다.
  · 복원 뒤 첫 턴이 스킬 턴이면 중단 안내는 프롬프트가 아니라 system prompt에(슬래시 앞에 글이 있으면 CLI가
    디스패치하지 않는다 — 2026-10-11 실측). 스킬 없는 턴은 종전대로 프롬프트 맨 앞.

## 음성 대조 (구현 전 orchestrator·session으로 돌려 실패를 확인했다, 2026-10-11)
  · 구현 전에는 `_plugins_option`·`_skill_rejection`이 없어 import부터 실패하고, `turn_skill`을 무시해
    거절 없이 SDK가 돈다. 변이 확인: 검증을 `try` 밖으로 옮긴 버전에서 예외 테스트가, 플러그인 경로를
    begin_turn에서 비우지 않는 버전에서 잔존 테스트가 실패한다.
"""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import pytest

from deepassist import config
from deepassist import orchestrator as orch_mod
from deepassist.orchestrator import Orchestrator, _plugins_option, _skill_rejection
from deepassist.protocol import MessageType as MT
from deepassist.skills import SkillCatalog
from deepassist.transcript_restore import INTERRUPTED_TURN_NOTE

_spec = importlib.util.spec_from_file_location(
    "notif_fixtures", Path(__file__).with_name("test_subagent_notifications.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)

SKILL = "---\nname: review\ndescription: d\ndisable-model-invocation: true\n---\n본문 $ARGUMENTS\n"


@pytest.fixture
def catalog(tmp_path):
    root = tmp_path / "skills"
    (root / ".claude-plugin").mkdir(parents=True)
    (root / ".claude-plugin" / "plugin.json").write_text('{"name": "deepassist"}')
    (root / "skills" / "review").mkdir(parents=True)
    (root / "skills" / "review" / "SKILL.md").write_text(SKILL, encoding="utf-8")
    cat = SkillCatalog(str(root))
    cat.refresh()
    return cat


def session_with(catalog, payload=None):
    s = F._session()
    s.skill_catalog = catalog
    s.update_from_user_message(payload or {})
    s.begin_turn()
    return s


# ── 메시지 → turn_skill ──

def test_turn_skill_is_read_per_message_and_overwritten(catalog):
    s = session_with(catalog, {"skill": "deepassist:review"})
    assert s.turn_skill == "deepassist:review"
    s.update_from_user_message({"prompt": "다음"})          # 필드 없음 = 일반 턴(자동 이어가기 포함)
    assert s.turn_skill is None
    s.update_from_user_message({"skill": ""})
    assert s.turn_skill is None
    s.update_from_user_message({"skill": 3})                # 형식 위반은 남겨 거절되게 한다
    assert s.turn_skill == "3"


# ── 검증 ──

@pytest.mark.parametrize("sid,expect", [
    ("deepassist:review", None),
    ("code-review", "형식이 맞지 않습니다"),                # CLI 내장 스킬 — D14
    ("deepassist:Review", "형식이 맞지 않습니다"),
    ("deepassist:nope", "서버에 없는 스킬"),
    ("mine:review", "이 서버는 내 스킬을 받지 않습니다"),           # 내 스킬을 받지 않는 연결
])
def test_rejection_reasons(catalog, sid, expect):
    s = session_with(catalog, {"skill": sid})
    reason = _skill_rejection(s)
    if expect is None:
        assert reason is None and s.turn_skill_plugin == catalog.path
    else:
        assert expect in reason and s.turn_skill_plugin is None


def test_disabled_or_missing_catalog_rejects(catalog):
    assert "꺼져 있습니다" in _skill_rejection(session_with(None, {"skill": "deepassist:review"}))
    catalog.enabled = False
    assert "꺼져 있습니다" in _skill_rejection(session_with(catalog, {"skill": "deepassist:review"}))


def test_plugin_path_does_not_survive_into_next_turn(catalog):
    s = session_with(catalog, {"skill": "deepassist:review"})
    assert _skill_rejection(s) is None and _plugins_option(s) == [{"type": "local", "path": catalog.path}]
    s.update_from_user_message({})
    s.begin_turn()
    assert _plugins_option(s) is None                       # 스킬 없는 턴에 plugins가 실리지 않는다


# ── 프롬프트 ──

def test_prompt_unchanged_without_skill(catalog):
    s = session_with(catalog, {"attached_snippets": [{"file": "a.py", "start_line": 1, "end_line": 2, "text": "x"}]})
    out = Orchestrator()._augment_prompt(s, "질문")
    assert out == "## 첨부된 코드\n\n### a.py (1-2)\n```\nx\n```\n\n질문"


def test_skill_prefix_is_at_position_zero_with_attachments(catalog):
    s = session_with(catalog, {"skill": "deepassist:review",
                               "attached_snippets": [{"file": "a.py", "start_line": 1, "end_line": 2, "text": "x"}]})
    _skill_rejection(s)
    out = Orchestrator()._augment_prompt(s, "본문")
    assert out.startswith("/deepassist:review ## 첨부된 코드") and out.endswith("본문")
    s2 = session_with(catalog, {"skill": "deepassist:review"})
    _skill_rejection(s2)
    assert Orchestrator()._augment_prompt(s2, "") == "/deepassist:review"     # 빈 본문 허용


def test_interrupted_note_placement(catalog):
    plain = session_with(catalog, {})
    plain.restored_interrupted = True
    assert Orchestrator()._augment_prompt(plain, "q").startswith(INTERRUPTED_TURN_NOTE)    # 종전 그대로
    sk = session_with(catalog, {"skill": "deepassist:review"})
    _skill_rejection(sk)
    sk.restored_interrupted = True
    out = Orchestrator()._augment_prompt(sk, "q")
    assert out.startswith("/deepassist:review") and INTERRUPTED_TURN_NOTE not in out
    assert sk.restored_interrupted is False                 # 한 번만


# ── _build_options (ClaudeAgentOptions를 dict로 바꿔 opts를 본다) ──

@pytest.fixture
def opts_of(monkeypatch, tmp_path):
    monkeypatch.setattr(orch_mod, "ClaudeAgentOptions", lambda **kw: kw, raising=False)
    monkeypatch.setattr(config, "AGENT_CWD", str(tmp_path / "agent"))
    monkeypatch.setattr(config, "DEEPASSIST_MODEL", "m")

    def build(s):
        s.provider_config = {"provider": "vLLM"}
        return Orchestrator()._build_options(s)
    return build


def test_build_options_has_no_plugins_key_without_skill(catalog, opts_of):
    opts = opts_of(session_with(catalog, {}))
    assert "plugins" not in opts and opts["setting_sources"] == [] and opts["skills"] == config.skills_option()


def test_build_options_skill_turn_and_interrupted_note(catalog, opts_of):
    # 복원 뒤 첫 스킬 턴의 중단 안내는 UserPromptSubmit 훅으로 — 시스템 프롬프트는 이어가는 세션에서 CLI가 버린다
    # (2.1.294 실측, deepassist/hooks.py 머리말). 예전 기대(append 끝에 안내)는 단위로는 통과했지만 모델에 닿지 않았다.
    s = session_with(catalog, {"skill": "deepassist:review"})
    _skill_rejection(s)
    s.restored_interrupted = True
    opts = opts_of(s)
    assert opts["plugins"] == [{"type": "local", "path": catalog.path}]
    assert INTERRUPTED_TURN_NOTE not in opts["system_prompt"]["append"]
    (matcher,) = opts["hooks"]["UserPromptSubmit"]
    out = asyncio.run(matcher.hooks[0]({"prompt": "/deepassist:review"}, None, None))
    assert out["hookSpecificOutput"]["additionalContext"] == INTERRUPTED_TURN_NOTE
    assert set(opts["hooks"]) == {"UserPromptSubmit"}       # 승인 게이트가 꺼져 있으면 keep-alive는 없다
    assert opts["setting_sources"] == []                    # 함께 바뀌면 안 되는 것


def test_build_options_hooks_only_when_needed(catalog, opts_of):
    # 스킬 턴이어도 복원 직후가 아니면 · 복원 직후여도 일반 턴이면(안내는 본문 앞) hooks 키가 없다 — opts가 종전과 같다.
    sk = session_with(catalog, {"skill": "deepassist:review"})
    _skill_rejection(sk)
    assert "hooks" not in opts_of(sk)
    plain = session_with(catalog, {})
    plain.restored_interrupted = True
    assert "hooks" not in opts_of(plain)


# ── run(): 거절은 빈 턴을 한 번 닫는다 · 통과하면 SDK가 슬래시를 받는다 ──

def run_turn(monkeypatch, session, prompt, *, raise_in=None):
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
    if raise_in:
        monkeypatch.setattr(orch_mod, "_skill_rejection", raise_in)
    asyncio.run(Orchestrator().run(session, prompt))
    return seen


def test_run_rejects_unknown_skill_with_one_completion(monkeypatch, catalog):
    s = F._session()
    s.skill_catalog = catalog
    s.update_from_user_message({"skill": "deepassist:nope"})
    seen = run_turn(monkeypatch, s, "본문")
    assert seen == {}                                       # SDK를 띄우지 않았다
    errors = F._of(s, MT.ERROR)
    assert [e["code"] for e in errors] == ["skill_unknown"] and "서버에 없는 스킬" in errors[0]["message"]
    assert len(F._of(s, MT.AGENT_COMPLETE)) == 1


def test_run_valid_skill_reaches_sdk_with_slash_and_plugin(monkeypatch, catalog):
    s = F._session()
    s.skill_catalog = catalog
    s.update_from_user_message({"skill": "deepassist:review"})
    seen = run_turn(monkeypatch, s, "이 파일")
    assert seen["prompt"] == "/deepassist:review 이 파일"
    assert seen["options"] == {"plugins": [{"type": "local", "path": catalog.path}]}
    assert F._of(s, MT.ERROR) == [] and len(F._of(s, MT.AGENT_COMPLETE)) == 1


def test_run_without_skill_is_unchanged(monkeypatch, catalog):
    s = F._session()
    s.skill_catalog = catalog
    s.update_from_user_message({})
    seen = run_turn(monkeypatch, s, "질문")
    assert seen["prompt"] == "질문" and seen["options"] == {"plugins": None}


def test_run_validation_exception_still_completes_once(monkeypatch, catalog):
    s = F._session()
    s.skill_catalog = catalog
    s.update_from_user_message({"skill": "deepassist:review"})

    def boom(_s):
        raise RuntimeError("catalog")
    run_turn(monkeypatch, s, "x", raise_in=boom)
    assert len(F._of(s, MT.AGENT_COMPLETE)) == 1            # try 안 — 예외도 종료 통지를 지난다
    assert F._of(s, MT.ERROR)[0]["code"] != "skill_unknown"
