"""승인 게이트(§11-미검증 경로) — 서버가 보내는 approval_request가 webview 승인 카드의 계약을 지키는가.

고정하는 계약
  · 요청 payload: 브리지 키 `id`와 카드 키 `request_id`가 같은 값이다(예전엔 `id`만 실어 카드가 그려지지 않았다 — 2026-10-11).
  · 카드가 그리는 `title`·`summary`에 도구 이름과 인자가 있다 · 마감은 서버 대기 시간(`timeout_seconds`) · 무응답은 거부(`on_timeout`).
  · 승인/거부 응답은 SDK Allow/Deny로 · 시간 초과는 Deny + `approval_resolved`(같은 request_id, auto)로 카드를 닫는다.
  · 게이트 대상이 아닌 도구는 묻지 않는다.

음성 대조(2026-10-11): 변경 전 orchestrator(`{"tool_name", "input"}`만 보냄)에서 payload·시간 초과 테스트가 실패한다.
"""
from __future__ import annotations

import asyncio
import sys
import types

import pytest

from deepassist import config
from deepassist.orchestrator import Orchestrator, approval_request_payload
from deepassist.protocol import MessageType as MT


class Allow:
    def __init__(self, updated_input=None):
        self.updated_input = updated_input


class Deny:
    def __init__(self, message=""):
        self.message = message


class FakeBridge:
    def __init__(self, reply=None, exc=None):
        self.reply, self.exc, self.requests = reply, exc, []

    async def request(self, mtype, payload, timeout=0, max_timeout=None):
        self.requests.append((mtype, payload, timeout))
        if self.exc:
            raise self.exc
        return {"id": payload["id"], **(self.reply or {})}


class FakeSession:
    def __init__(self, bridge):
        self.bridge, self.sent = bridge, []

    async def send(self, mtype, payload):
        self.sent.append((mtype, payload))


@pytest.fixture
def gate(monkeypatch):
    mod = types.ModuleType("claude_agent_sdk.types")
    mod.PermissionResultAllow, mod.PermissionResultDeny = Allow, Deny
    monkeypatch.setitem(sys.modules, "claude_agent_sdk.types", mod)
    monkeypatch.setattr(config, "APPROVAL_TOOLS", ["bash"])
    monkeypatch.setattr(config, "TOOL_MAX_TIMEOUT", 600.0)

    def make(**kw):
        s = FakeSession(FakeBridge(**kw))
        return s, Orchestrator()._make_can_use_tool(s)
    return make


def test_payload_is_the_card_contract():
    p = approval_request_payload("r1", "mcp__deepassist__bash", {"command": "rm -rf build"}, 600.0)
    assert p["id"] == p["request_id"] == "r1"
    assert p["title"] == "도구 실행 승인 — bash" and "rm -rf build" in p["summary"] and "mcp__deepassist__bash" in p["summary"]
    assert p["timeout_seconds"] == 600 and p["on_timeout"] == "reject"
    assert p["tool_name"] == "mcp__deepassist__bash" and p["input"] == {"command": "rm -rf build"}
    assert approval_request_payload("r2", "write", {"file_path": "a.py", "content": "x"}, 1)["estimated_files"] == ["a.py"]
    long = approval_request_payload("r3", "write", {"content": "y" * 5000}, 1)["summary"]
    assert len(long) < 2300 and "생략" in long


def test_payload_carries_the_tool_access_for_the_card_wording():
    """카드가 도구의 성격에 맞는 문구를 고르는 근거(`access`) — 위임 도구만, 레지스트리가 SSOT. 필드 추가만(구 확장은 무시).
    음성 대조: `extra`를 비우면 이 테스트가 실패한다(2026-11-28)."""
    kinds = {t: approval_request_payload("r", f"mcp__deepassist__{t}", {}, 1).get("access")
             for t in ("read", "glob", "grep", "write", "edit", "bash", "web_search", "web_fetch")}
    assert kinds == {"read": "read", "glob": "read", "grep": "read", "write": "write", "edit": "write",
                     "bash": "exec", "web_search": "web", "web_fetch": "web"}
    assert "access" not in approval_request_payload("r", "mcp__other__thing", {}, 1)
    from deepassist.tools.registry import DELEGATED, DELEGATED_ACCESS
    assert set(DELEGATED_ACCESS) == {t.mcp_name for t in DELEGATED}
    assert set(DELEGATED_ACCESS.values()) <= {"read", "write", "exec", "web"}


def test_approve_and_reject(gate):
    s, can = gate(reply={"decision": "approve"})
    out = asyncio.run(can("mcp__deepassist__bash", {"command": "ls"}, None))
    assert isinstance(out, Allow) and out.updated_input == {"command": "ls"}
    (mtype, payload, timeout), = s.bridge.requests
    assert mtype == MT.APPROVAL_REQUEST and payload["request_id"] == payload["id"] and timeout == 600.0
    s, can = gate(reply={"decision": "reject", "feedback": "안 됨"})
    out = asyncio.run(can("mcp__deepassist__bash", {"command": "ls"}, None))
    assert isinstance(out, Deny) and out.message == "안 됨" and s.sent == []


def test_timeout_denies_and_closes_the_card(gate):
    s, can = gate(exc=TimeoutError("600s"))
    out = asyncio.run(can("mcp__deepassist__bash", {"command": "ls"}, None))
    assert isinstance(out, Deny)
    rid = s.bridge.requests[0][1]["request_id"]
    assert s.sent == [(MT.APPROVAL_RESOLVED, {"request_id": rid, "decision": "reject", "auto": True, "reason": "응답 시간 초과"})]


def test_connection_loss_denies_without_notice(gate):
    s, can = gate(exc=ConnectionError("끊김"))
    assert isinstance(asyncio.run(can("mcp__deepassist__bash", {}, None)), Deny) and s.sent == []


def test_ungated_tool_is_not_asked(gate):
    s, can = gate(reply={"decision": "approve"})
    assert isinstance(asyncio.run(can("mcp__deepassist__read", {"path": "a"}, None)), Allow) and s.bridge.requests == []
