"""턴 종료 통지(`agent_complete`)는 CLI 프로세스가 끝난 **뒤에** 나간다 — `orchestrator._sdk_query`.

SDK 공개 `query()`는 바깥이 닫혀도 안쪽 `process_query` 제너레이터를 닫지 않아(PEP 533), CLI 종료 대기
(`Query.close()` → `transport.close()`)가 `run()`의 `aclose()` 안에서 돌지 않았다. 그래서 `agent_complete` →
(클라가 끊으면) `Session.release()` 회수 → CLI 종료가 메타데이터 3줄을 다시 씀 순서가 되어, 사용자 프롬프트 원문이
담긴 기록 파일이 서버에 남았다(2026-10-23 실측: 즉시 끊기 10/10 잔존 → 이 래퍼로 0/10).

가짜 `InternalClient.process_query`의 `finally`가 "CLI 종료"를 흉내 낸다(잠깐 기다린 뒤 기록).

음성 대조(2026-10-23): `_sdk_query`의 본문을 SDK와 같은 한 겹(`async for m in inner: yield m`)으로 되돌리면
`test_wrapper_waits_for_cli_exit_on_aclose`·`test_run_sends_agent_complete_after_cli_exit`가 실패한다.
"""
from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import pytest

from deepassist import orchestrator as orch_mod
from deepassist.orchestrator import Orchestrator
from deepassist.protocol import MessageType as MT

_spec = importlib.util.spec_from_file_location(
    "notif_fixtures_sdk_close", Path(__file__).with_name("test_subagent_notifications.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)


def _fake_client(events: list, messages, *, on_exit=None):
    class FakeInternalClient:
        def process_query(self, *, prompt, options, transport):
            async def gen():
                try:
                    for m in messages:
                        yield m
                finally:
                    await asyncio.sleep(0.05)
                    if on_exit is not None:
                        on_exit()
                    events.append("cli_exit")
            return gen()
    return FakeInternalClient


@pytest.fixture
def sdk(monkeypatch):
    """`query`를 SDK 원본으로 보이게 하고(`_SDK_QUERY`와 같은 객체) 내부 클라이언트를 가짜로 바꾼다."""
    def install(events, messages, **kw):
        sentinel = object()
        monkeypatch.setattr(orch_mod, "_SDK_OK", True)
        monkeypatch.setattr(orch_mod, "query", sentinel, raising=False)
        monkeypatch.setattr(orch_mod, "_SDK_QUERY", sentinel)
        monkeypatch.setattr(orch_mod, "_InternalClient", _fake_client(events, messages, **kw))
    return install


def test_wrapper_waits_for_cli_exit_on_aclose(sdk):
    events: list = []
    sdk(events, ["m1", "m2"])

    async def main():
        agen = orch_mod._sdk_query(prompt="p", options={})
        assert await agen.__anext__() == "m1"
        await agen.aclose()
        events.append("aclose_returned")
    asyncio.run(main())
    assert events == ["cli_exit", "aclose_returned"]


def test_wrapper_delegates_to_replaced_query(monkeypatch):
    """`query`가 SDK 원본이 아니면(테스트 대역) 그대로 위임한다 — 기존 테스트의 대역이 계속 쓰인다."""
    seen = {}

    def fake_query(prompt, options):
        seen["args"] = (prompt, options)

        async def gen():
            yield "only"
        return gen()
    monkeypatch.setattr(orch_mod, "query", fake_query, raising=False)

    async def main():
        return [m async for m in orch_mod._sdk_query(prompt="p", options={"o": 1})]
    assert asyncio.run(main()) == ["only"] and seen["args"] == ("p", {"o": 1})


def test_run_sends_agent_complete_after_cli_exit(monkeypatch, sdk):
    """`run()`의 종료 경로 — CLI 종료 시점에 `agent_complete`가 아직 나가지 않았어야 한다."""
    events: list = []
    session = F._session()
    completes_at_exit: list = []
    sdk(events, [F.AssistantMessage([F.TextBlock("OK")]), F.ResultMessage("OK", num_turns=1)],
        on_exit=lambda: completes_at_exit.append(len(F._of(session, MT.AGENT_COMPLETE))))
    monkeypatch.setattr(Orchestrator, "_build_options", lambda self, s: {})
    monkeypatch.setattr(Orchestrator, "_synthesize", lambda self, s, c, o: F._none())
    asyncio.run(Orchestrator().run(session, "질문"))
    assert events == ["cli_exit"]
    assert completes_at_exit == [0], "CLI가 끝나기 전에 agent_complete가 나갔다"
    assert len(F._of(session, MT.AGENT_COMPLETE)) == 1


def test_upstream_query_still_leaks_inner_generator():
    """SDK 원본 `query()`의 결함을 고정한다 — **이 테스트가 실패하면 SDK가 고친 것**이다.

    conftest가 `claude_agent_sdk`를 스텁으로 덮으므로 모듈을 import하지 않고 **설치본 소스**를 읽는다. 공개 `query()`
    본문이 안쪽 제너레이터를 `aclose()`하지 않는 한 `_sdk_query`가 필요하다. 실패하면 `_sdk_query`를 걷어내고 공개
    `query()`로 돌아갈 수 있는지 실측으로 확인한다(§11 해소 절차). SDK가 설치되지 않은 환경에서는 건너뛴다.
    """
    import ast
    from importlib import metadata
    try:
        src_path = Path(str(metadata.distribution("claude-agent-sdk").locate_file("claude_agent_sdk/query.py")))
    except metadata.PackageNotFoundError:
        pytest.skip("claude-agent-sdk 미설치")
    if not src_path.exists():
        pytest.skip(f"설치본 소스를 찾지 못했다: {src_path}")
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    (fn,) = [n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "query"]
    calls = {getattr(c.func, "attr", None) for c in ast.walk(fn) if isinstance(c, ast.Call)}
    assert "process_query" in calls, "query() 구조가 바뀌었다 — _sdk_query의 전제를 다시 확인할 것"
    assert "aclose" not in calls, "SDK query()가 안쪽 제너레이터를 닫는다 — _sdk_query 제거를 검토할 것"
