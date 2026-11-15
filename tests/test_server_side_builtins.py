"""서버에서만 도는 내장 도구를 끈다 — `tools/registry.SERVER_SIDE_BUILTINS` · `llm/env.build_agent_env`의 `CLAUDE_CODE_DISABLE_CRON`.

## 왜 이 테스트가 있나

SDK 내장 도구는 서버에서 실행된다. 파일 · 셸 · 웹 8종은 위임 도구로 바꿔 껐지만 `CronCreate`가 도구 목록에 남아 있었다.
`durable: true`로 만든 예약은 CLI 작업 폴더의 `.claude/scheduled_tasks.json`에 적히고, 작업 폴더(`config.AGENT_CWD`)는 모든 접속이
함께 쓴다. 그래서 한 대화의 모델이 만든 예약이 그 뒤에 접속한 다른 대화에 사용자 메시지로 들어갔다(2026-11-15 실측,
`memory/trouble_shootings/tools.md` · `tools/harness/server_builtins_probe.py`).

고정하는 계약
  · `SERVER_SIDE_BUILTINS`는 모두 `config.DISABLED_BUILTINS`에 있고, `_build_options`의 `disallowed_tools`로 나간다.
  · 예약 도구 3종(`CronCreate` · `CronDelete` · `CronList`)이 그 목록에 있다.
  · 쓰는 기능(`Skill` · 서브에이전트 스폰 · 회수 도구 · 위임 도구)은 그 목록에 없다 — 끄면 기능이 조용히 죽는다.
  · 위임 도구가 가리는 내장 8종은 종전대로 꺼져 있다(목록을 더하다가 파생식을 깨뜨리지 않았다).
  · 두 인증 모드 모두 자식 CLI 환경에 `CLAUDE_CODE_DISABLE_CRON=1`이 있다 — 부모 환경의 다른 값도 덮는다.
    도구를 목록에서 빼는 것만으로는 이미 남아 있는 예약 파일이 계속 터진다(하네스의 음성 대조).

## 음성 대조 (수정 전 `tools/registry.py` · `llm/env.py`로 이 파일을 돌려 실패를 확인했다, 2026-11-15)
  · 수정 전에는 `registry.SERVER_SIDE_BUILTINS`가 없어 목록 테스트가 AttributeError로, 환경 테스트가 KeyError로 실패한다.
"""

from __future__ import annotations

import pytest

from deepassist import config
from deepassist import orchestrator as orch_mod
from deepassist.llm.base import ResolvedTarget
from deepassist.llm.env import AUTH_MODE_BYOK, AUTH_MODE_LEGACY, AgentEnvSpec, build_agent_env
from deepassist.llm.providers import OpenAIProvider, VllmProvider
from deepassist.orchestrator import Orchestrator
from deepassist.subagent import _SUBAGENT_HARVEST_TOOLS, _SUBAGENT_TOOL_NAMES
from deepassist.tools import registry
from test_subagent_notifications import _session

PARENT = {"PATH": "/usr/bin", "HOME": "/home/svc"}
SHADOWED = ["Bash", "Read", "Write", "Edit", "Glob", "Grep", "WebSearch", "WebFetch"]


def spec(mode: str) -> AgentEnvSpec:
    return AgentEnvSpec(base_url="http://litellm:4000", litellm_key="proxy", small_model="m",
                        disable_nonessential="1", mode=mode)


def test_server_side_builtins_are_disabled():
    assert set(registry.SERVER_SIDE_BUILTINS) <= set(config.DISABLED_BUILTINS)
    assert {"CronCreate", "CronDelete", "CronList"} <= set(registry.SERVER_SIDE_BUILTINS)
    assert len(config.DISABLED_BUILTINS) == len(set(config.DISABLED_BUILTINS)), "같은 이름이 두 번 들어갔다"


def test_shadowed_builtins_still_disabled():
    assert config.DISABLED_BUILTINS[:len(SHADOWED)] == SHADOWED


def test_used_tools_are_not_disabled():
    used = {"Skill", *_SUBAGENT_TOOL_NAMES, *_SUBAGENT_HARVEST_TOOLS}
    assert not used & set(config.DISABLED_BUILTINS), "쓰는 기능의 도구가 꺼졌다"
    assert not any(t.startswith("mcp__") for t in config.DISABLED_BUILTINS), "위임 · 지식 도구는 내장 도구가 아니다"


def test_build_options_disallows_server_side_builtins(monkeypatch, tmp_path):
    monkeypatch.setattr(orch_mod, "ClaudeAgentOptions", lambda **kw: kw, raising=False)
    monkeypatch.setattr(config, "AGENT_CWD", str(tmp_path / "agent"))
    monkeypatch.setattr(config, "DEEPASSIST_MODEL", "m")
    s = _session()
    s.update_from_user_message({})
    s.begin_turn()
    s.provider_config = {"provider": "vLLM"}
    opts = Orchestrator()._build_options(s)
    assert set(registry.SERVER_SIDE_BUILTINS) <= set(opts["disallowed_tools"])
    assert not set(registry.SERVER_SIDE_BUILTINS) & set(opts["allowed_tools"])
    assert opts["env"]["CLAUDE_CODE_DISABLE_CRON"] == "1"


@pytest.mark.parametrize("mode", [AUTH_MODE_LEGACY, AUTH_MODE_BYOK])
def test_cron_is_off_for_vllm(mode):
    env = build_agent_env(VllmProvider(), ResolvedTarget("vLLM", "", "", "glm"), spec(mode), base_env=PARENT)
    assert {**PARENT, **env}["CLAUDE_CODE_DISABLE_CRON"] == "1"


@pytest.mark.parametrize("mode", [AUTH_MODE_LEGACY, AUTH_MODE_BYOK])
def test_cron_is_off_for_openai_and_overrides_parent(mode):
    parent = {**PARENT, "CLAUDE_CODE_DISABLE_CRON": "0"}
    env = build_agent_env(OpenAIProvider(), ResolvedTarget("OpenAI", "", "sk", "gpt"), spec(mode), base_env=parent)
    assert {**parent, **env}["CLAUDE_CODE_DISABLE_CRON"] == "1"
