"""CLI 생성 게이트(`deepassist/spawn_gate.py`) — 한 루프 바퀴에 생성 하나.

원인(2026-11-28, `memory/trouble_shootings/ws-transport.md`): SDK의 CLI 생성(uvloop `uv_spawn`)은 루프 스레드에서 자식 exec까지 동기로
기다리고, 동시에 준비된 턴들이 한 바퀴 안에서 연달아 생성해 그 합만큼 루프가 멈췄다(54연결 1.4~2.2s).

고정하는 계약
  · 게이트는 생성을 하나씩 하고 생성 사이에 루프가 돈다 — 동기로 막는 가짜 생성 N개에서 "루프가 멈춘 가장 긴 시간"이 생성 1회 크기다.
    같은 측정을 게이트 없이 하면 N회의 합이다(이 파일 안의 음성 대조 — 측정이 차이를 가린다는 증거).
  · `connect()`는 생성이 끝나면 곧바로 돌아온다(양보를 `connect()` 안의 await로 하지 않는다 — 거기서 취소되면 띄운 CLI가 남는다).
  · 기다리다 취소되거나 생성이 실패해도 차례가 막히지 않는다.
  · `orchestrator.run()`의 추가 지시 켬 · 꺼짐, `_synthesize` 세 경로가 모두 게이트를 지나는 transport를 넘긴다.
    음성 대조: `run()`의 꺼짐 분기에서 `query_kw["transport"] = …` 줄을 지우면 `test_run_without_steer_goes_through_the_gate`가,
    `_synthesize`의 `kw = …`를 `{}`로 두면 `test_synthesize_goes_through_the_gate`가 실패한다.
"""
from __future__ import annotations

import asyncio
import time

import pytest

from deepassist import orchestrator as orch_mod
from deepassist import spawn_gate
from deepassist.orchestrator import Orchestrator
from deepassist.protocol import MessageType as MT
from deepassist.spawn_gate import SpawnGate

from test_subagent_notifications import AssistantMessage, ResultMessage, TextBlock, _of, _session

SPAWN = 0.02


def _blocking_connect(log: list):
    """uv_spawn처럼 루프 스레드를 동기로 막는 가짜 생성."""
    async def connect():
        log.append(("start", time.monotonic()))
        time.sleep(SPAWN)
        log.append(("end", time.monotonic()))
    return connect


async def _longest_stall(n: int, gate: SpawnGate | None) -> float:
    """생성 n개를 동시에 시작하고, 5ms마다 깨어나는 감시 태스크가 본 가장 긴 공백(= 루프가 멈춘 시간)을 잰다."""
    stop = asyncio.Event()
    gaps: list[float] = []

    async def ticker():
        last = time.monotonic()
        while not stop.is_set():
            await asyncio.sleep(0.005)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    t = asyncio.create_task(ticker())
    await asyncio.sleep(0.02)
    log: list = []
    conns = [_blocking_connect(log) for _ in range(n)]
    if gate is None:
        await asyncio.gather(*(c() for c in conns))
    else:
        await asyncio.gather(*(gate.run(c) for c in conns))
    await asyncio.sleep(0.03)
    stop.set()
    await t
    return max(gaps)


def test_gate_bounds_the_stall_to_one_spawn_and_without_it_the_stall_is_the_sum():
    n = 12
    without = asyncio.run(_longest_stall(n, None))
    with_gate = asyncio.run(_longest_stall(n, SpawnGate()))
    assert without >= n * SPAWN * 0.8, f"음성 대조 — 게이트 없이 생성 {n}개가 한 바퀴에 몰려야 한다: {without:.3f}s"
    assert with_gate < 3 * SPAWN, f"게이트가 있으면 루프 멈춤은 생성 1회 크기여야 한다: {with_gate:.3f}s"


def test_spawns_never_overlap_and_all_run():
    gate = SpawnGate()
    log: list = []
    active = {"now": 0, "max": 0}

    async def connect():
        active["now"] += 1
        active["max"] = max(active["max"], active["now"])
        await asyncio.sleep(0.002)
        active["now"] -= 1
        log.append(1)

    async def main():
        await asyncio.gather(*(gate.run(connect) for _ in range(20)))
        await asyncio.sleep(0.01)
    asyncio.run(main())
    assert len(log) == 20 and active["max"] == 1
    snap = gate.snapshot()
    assert snap["spawned"] == 20 and snap["waiting"] == 0 and snap["max_waiting"] >= 19


def test_connect_returns_as_soon_as_the_spawn_is_done():
    """양보는 잠금을 한 틱 뒤에 푸는 것으로 한다 — 호출자는 생성 직후 돌아온다."""
    gate = SpawnGate()

    async def main():
        async def connect():
            return "spawned"
        t0 = time.monotonic()
        r = await gate.run(connect)
        return r, time.monotonic() - t0
    r, took = asyncio.run(main())
    assert r == "spawned" and took < spawn_gate._TICK_SECONDS


def test_cancel_while_waiting_and_failed_spawn_do_not_block_the_turn_after():
    gate = SpawnGate()

    async def main():
        hold = asyncio.Event()

        async def slow():
            await hold.wait()

        async def boom():
            raise OSError("spawn failed")

        async def ok():
            return "ok"

        first = asyncio.create_task(gate.run(slow))
        await asyncio.sleep(0)
        waiter = asyncio.create_task(gate.run(ok))
        await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        hold.set()
        await first
        with pytest.raises(OSError):
            await gate.run(boom)
        return await asyncio.wait_for(gate.run(ok), 1.0)
    assert asyncio.run(main()) == "ok"
    assert gate.waiting == 0


def test_gated_replaces_connect_on_the_instance_and_leaves_none_alone():
    gate = SpawnGate()

    class T:
        def __init__(self):
            self.n = 0

        async def connect(self):
            self.n += 1

    t = T()
    assert spawn_gate.gated(t, gate) is t
    asyncio.run(t.connect())
    assert t.n == 1 and gate.spawned == 1
    assert spawn_gate.gated(None, gate) is None
    u = T()
    assert spawn_gate.gated(u, None) is u and u.connect.__func__ is T.connect


# ── 배선: 세 경로가 모두 게이트를 지난다 ──

class _FakeTransport:
    def __init__(self, tag):
        self.tag = tag
        self.connected = False

    async def connect(self):
        self.connected = True


def _fake_query(seen: list):
    async def fake_query(prompt, options, transport=None):
        seen.append(transport)
        if transport is not None:
            await transport.connect()
        yield AssistantMessage([TextBlock("답")])
        yield ResultMessage("답")
    return fake_query


async def _none():
    return None


async def _no_disk(_s):
    return []


def _drive(monkeypatch, *, steer: bool):
    session = _session()
    gate = SpawnGate()
    session.spawn_gate = gate
    seen: list = []
    made: list = []
    monkeypatch.setattr(orch_mod, "_SETTLE_STREAM_SECONDS", 0.5, raising=False)
    monkeypatch.setattr(orch_mod, "_SDK_OK", True)
    monkeypatch.setattr(Orchestrator, "_build_options", lambda self, s: object())
    monkeypatch.setattr(Orchestrator, "_synthesize", lambda self, s, c, o: _none())
    monkeypatch.setattr(orch_mod, "harvest_from_transcripts", _no_disk)
    monkeypatch.setattr(orch_mod, "build_tap_transport", lambda p, o, cb: made.append("tap") or _FakeTransport("tap"))
    monkeypatch.setattr(spawn_gate, "plain_transport", lambda p, o: made.append("plain") or _FakeTransport("plain"))
    monkeypatch.setattr(orch_mod, "query", _fake_query(seen), raising=False)
    ch = None
    if steer:
        from deepassist.steer import SteerChannel, new_id
        ch = SteerChannel(new_id(), max_chars=2000, max_per_turn=5, queue_timeout=10.0)
        session.active_steer = ch

    async def main():
        await asyncio.wait_for(Orchestrator().run(session, "고쳐 줘", steer=ch), 10)
    asyncio.run(main())
    return session, gate, seen, made


def test_run_with_steer_goes_through_the_gate(monkeypatch):
    session, gate, seen, made = _drive(monkeypatch, steer=True)
    assert made == ["tap"] and len(seen) == 1 and seen[0].connected
    assert gate.spawned == 1
    assert len(_of(session, MT.AGENT_COMPLETE)) == 1


def test_run_without_steer_goes_through_the_gate(monkeypatch):
    session, gate, seen, made = _drive(monkeypatch, steer=False)
    assert made == ["plain"] and len(seen) == 1 and seen[0] is not None and seen[0].connected
    assert gate.spawned == 1
    assert len(_of(session, MT.AGENT_COMPLETE)) == 1


def test_run_without_a_gate_keeps_the_sdk_made_transport(monkeypatch):
    """게이트가 없는 세션(테스트 · 구성 누락)은 종전대로 SDK가 transport를 만든다."""
    session = _session()
    seen: list = []
    monkeypatch.setattr(orch_mod, "_SETTLE_STREAM_SECONDS", 0.5, raising=False)
    monkeypatch.setattr(orch_mod, "_SDK_OK", True)
    monkeypatch.setattr(Orchestrator, "_build_options", lambda self, s: object())
    monkeypatch.setattr(Orchestrator, "_synthesize", lambda self, s, c, o: _none())
    monkeypatch.setattr(orch_mod, "harvest_from_transcripts", _no_disk)
    monkeypatch.setattr(orch_mod, "query", _fake_query(seen), raising=False)
    asyncio.run(asyncio.wait_for(Orchestrator().run(session, "고쳐 줘"), 10))
    assert seen == [None]


def test_synthesize_goes_through_the_gate(monkeypatch):
    session = _session()
    session.sdk_session_id = "11111111-2222-3333-4444-555555555555"
    gate = SpawnGate()
    session.spawn_gate = gate
    seen: list = []
    monkeypatch.setattr(orch_mod, "_SDK_OK", True)
    monkeypatch.setattr(Orchestrator, "_build_options", lambda self, s: object())
    monkeypatch.setattr(spawn_gate, "plain_transport", lambda p, o: _FakeTransport("plain"))
    monkeypatch.setattr(orch_mod, "query", _fake_query(seen), raising=False)
    asyncio.run(Orchestrator()._synthesize(session, ["산출물 하나"], "원래 답"))
    assert len(seen) == 1 and seen[0] is not None and seen[0].connected and gate.spawned == 1


_OPTIONS_PROBE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from claude_agent_sdk import ClaudeAgentOptions
from deepassist import spawn_gate, steer
async def cb(*_a):
    return None
out = {}
for gate_cb in (False, True):
    opts = ClaudeAgentOptions(cli_path="/bin/true", can_use_tool=cb if gate_cb else None)
    for name, t in (("plain", spawn_gate.plain_transport("x", opts)), ("tap", steer.build_tap_transport("x", opts, lambda u, s: None))):
        cmd = t._build_command()
        out[f"{name}:{gate_cb}"] = cmd[cmd.index("--permission-prompt-tool") + 1] if "--permission-prompt-tool" in cmd else ""
print(json.dumps(out))
"""


def test_built_transports_get_the_options_the_sdk_would_have_given_them():
    """승인 콜백이 있으면 SDK는 권한 요청을 stdio로 돌린다 — 우리가 만드는 transport도 같아야 한다(추가 지시 켬 경로 포함).

    실제 SDK가 필요해 conftest 스텁 밖(하위 프로세스)에서 잰다. SDK가 없으면 건너뛴다.
    음성 대조: `build_tap_transport`가 `transport_options(options)` 대신 `options`로 만들면(2026-11-28 전) `tap:True`가 ""라 실패한다.
    """
    import json
    import subprocess
    import sys
    from pathlib import Path
    root = str(Path(__file__).resolve().parents[1])
    r = subprocess.run([sys.executable, "-c", _OPTIONS_PROBE, root], capture_output=True, text=True, timeout=60)
    if r.returncode != 0 and "No module named 'claude_agent_sdk" in r.stderr:
        pytest.skip("claude-agent-sdk 미설치")
    assert r.returncode == 0, r.stderr[-2000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got == {"plain:False": "", "tap:False": "", "plain:True": "stdio", "tap:True": "stdio"}, got
