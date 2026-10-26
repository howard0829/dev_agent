"""CLI의 MCP 도구 지연 로딩(ToolSearch 모드)을 끈다 — `llm/env.build_agent_env` · `orchestrator._warn_tool_search`.

## 왜 이 테스트가 있나

CLI 2.1.304+는 GLM 같은 모르는 모델명에도 MCP 도구를 지연 로딩한다. 첫 요청의 tools에는 `ToolSearch`만 가고
우리 워크스페이스 도구(전부 MCP)는 이름만 텍스트로 나간다. 그래서 대화 첫 1~2턴에 모델이 "확인하겠습니다"만 쓰고
도구 0으로 끝났다(2026-10-26 운영 기록에 "deferred tools are now available via ToolSearch" 문구 확인).
`ENABLE_TOOL_SEARCH=false`를 주면 2.1.310도 도구를 바로 싣는다(`tools/harness/tool_search_probe.py` 실측).

고정하는 계약
  · 두 인증 모드 모두 자식 CLI 환경에 `ENABLE_TOOL_SEARCH=false`가 있다 — 부모 환경의 다른 값도 덮는다.
  · CLI init의 `tools`에 `ToolSearch`가 있으면(지연 로딩이 켜졌다) WARNING 한 줄, 없으면 아무것도 남기지 않는다.

## 음성 대조 (수정 전 `llm/env.py`·`orchestrator.py`로 이 파일을 돌려 실패를 확인했다, 2026-10-26)
  · 환경 테스트 3건은 키가 없어 실패한다. 경고 테스트는 `_warn_tool_search`가 없어 import에서 실패한다.
"""

from __future__ import annotations

import logging

import pytest

from deepassist.llm.base import ResolvedTarget
from deepassist.llm.env import AUTH_MODE_BYOK, AUTH_MODE_LEGACY, AgentEnvSpec, build_agent_env
from deepassist.llm.providers import OpenAIProvider, VllmProvider

PARENT = {"PATH": "/usr/bin", "HOME": "/home/svc"}


def spec(mode: str) -> AgentEnvSpec:
    return AgentEnvSpec(base_url="http://litellm:4000", litellm_key="proxy", small_model="m",
                        disable_nonessential="1", mode=mode)


@pytest.mark.parametrize("mode", [AUTH_MODE_LEGACY, AUTH_MODE_BYOK])
def test_tool_search_is_off_for_vllm(mode):
    env = build_agent_env(VllmProvider(), ResolvedTarget("vLLM", "", "", "glm"), spec(mode), base_env=PARENT)
    assert {**PARENT, **env}["ENABLE_TOOL_SEARCH"] == "false"


def test_tool_search_off_overrides_parent_env():
    parent = {**PARENT, "ENABLE_TOOL_SEARCH": "true"}
    env = build_agent_env(OpenAIProvider(), ResolvedTarget("OpenAI", "", "sk", "GLM-5.3"),
                          spec(AUTH_MODE_BYOK), base_env=parent)
    assert {**parent, **env}["ENABLE_TOOL_SEARCH"] == "false"


def test_warns_when_cli_defers_mcp_tools(caplog):
    from deepassist.orchestrator import _warn_tool_search
    with caplog.at_level(logging.WARNING, logger="deepassist.orchestrator"):
        _warn_tool_search({"tools": ["Agent", "ToolSearch", "mcp__deepassist__read"]})
    assert any("ToolSearch" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("data", [{"tools": ["Agent", "mcp__deepassist__read"]}, {}, None, {"tools": "x"}])
def test_silent_when_tools_are_inline_or_unknown(caplog, data):
    from deepassist.orchestrator import _warn_tool_search
    with caplog.at_level(logging.WARNING, logger="deepassist.orchestrator"):
        _warn_tool_search(data)
    assert not caplog.records
