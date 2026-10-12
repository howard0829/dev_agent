"""실행 중 추가 지시 — `steer.SteerChannel`의 상태 기계·입력 스트림·만료(설계 docs/design/mid-turn-steering.html §07·§09·D12).

고정하는 계약
  · submit: 사유별 거절(bad_id · too_long · too_many · 닫힌 뒤 turn_ending/stopped/unsupported) · 같은 id 재전송은 멱등.
  · 상태는 앞으로만 — 늦은 프레임이 종결 항목을 되돌리지 않는다. on_status는 바뀔 때만 1회.
  · stream(): 첫 메시지 → push된 순서대로 → close()에서 끝. 추가 지시 메시지는 uuid·priority:"next"·origin:human을 싣는다(D5).
  · close(): 아직 흘리지 않은 항목은 dropped(사유는 닫은 이유). summary()는 미종결을 dropped로 적는다.
  · expire(): accepted 뒤 queue_timeout 안에 queued가 없으면 unsupported로 닫는다(D12 ①).
  · 첫 메시지 uuid의 started는 first_started만 세우고 항목이 아니다(D11 감시선).

음성 대조(2026-10-11): `_set`의 순서 검사를 지우면 `test_state_only_moves_forward`가, `expire`를 비우면
`test_accepted_without_queued_expires`가 실패한다.
"""
from __future__ import annotations

import asyncio
import time

import pytest

from deepassist import steer
from deepassist.steer import SteerChannel


def _ch(**kw) -> tuple[SteerChannel, list]:
    events: list[tuple[str, str, str | None]] = []
    opts = dict(max_chars=20, max_per_turn=2, queue_timeout=10.0)
    opts.update(kw)
    ch = SteerChannel("first-uuid", on_status=lambda i, s, r: events.append((i, s, r)), **opts)
    return ch, events


def test_submit_rejections():
    ch, _ = _ch()
    assert ch.submit("", "x") == "bad_id"
    assert ch.submit("bad id!", "x") == "bad_id"
    assert ch.submit("a1b2c3d4", "   ") == "bad_id"
    assert ch.submit("a1b2c3d4", "x" * 21) == "too_long"
    assert ch.submit("a1b2c3d4", "one") is None
    assert ch.submit("a1b2c3d4", "one") is None, "같은 id 재전송은 멱등"
    assert ch.n_accepted == 1
    assert ch.submit("b1b2c3d4", "two") is None
    assert ch.submit("c1b2c3d4", "three") == "too_many"


@pytest.mark.parametrize("reason,expected", [("turn_ending", "turn_ending"), ("gate_clear", "turn_ending"),
                                             ("stopped", "stopped"), ("unsupported", "unsupported")])
def test_submit_after_close(reason, expected):
    ch, _ = _ch()
    ch.close(reason)
    assert ch.submit("a1b2c3d4", "late") == expected


def test_state_only_moves_forward_and_notifies_once():
    ch, events = _ch()
    assert ch.submit("a1b2c3d4", "one") is None
    item = ch.on_lifecycle("a1b2c3d4", "queued")
    ch.on_lifecycle("a1b2c3d4", "started")
    ch.on_lifecycle("a1b2c3d4", "queued")            # 역행 — 무시
    ch.on_lifecycle("a1b2c3d4", "started")           # 중복 — 통지 없음
    ch.on_lifecycle("a1b2c3d4", "completed")
    ch.on_lifecycle("a1b2c3d4", "cancelled")         # 종결 뒤 — 무시
    assert item is not None and item.state == "completed" and item.terminal
    assert [e[1] for e in events] == ["queued", "started", "completed"]
    assert ch.on_lifecycle("zzzz", "started") is None, "모르는 uuid는 무시"
    assert ch.on_lifecycle("first-uuid", "started") is None and ch.first_started
    assert not ch.has_unfinished()


def test_lifecycle_failures_map_to_dropped_with_reason():
    for state in ("cancelled", "discarded", "refused"):
        ch, events = _ch()
        ch.submit("a1b2c3d4", "x")
        ch.on_lifecycle("a1b2c3d4", state)
        assert ch.items["a1b2c3d4"].wire() == {"id": "a1b2c3d4", "state": "dropped", "reason": state}
        assert events[-1] == ("a1b2c3d4", "dropped", state)


def test_stream_yields_first_then_pushed_until_closed():
    ch, _ = _ch()

    async def run():
        got = []

        async def consume():
            async for m in ch.stream({"type": "user", "uuid": "first-uuid"}):
                got.append(m)
        t = asyncio.create_task(consume())
        await asyncio.sleep(0.01)
        ch.submit("a1b2c3d4", "hello")
        await asyncio.sleep(0.01)
        ch.close("turn_ending")
        await asyncio.wait_for(t, 1)
        return got
    got = asyncio.run(run())
    assert got[0] == {"type": "user", "uuid": "first-uuid"}
    m = got[1]
    assert m["uuid"] == "a1b2c3d4" and m["priority"] == "next" and m["origin"] == {"kind": "human"}
    assert m["message"] == {"role": "user", "content": "hello"} and m["parent_tool_use_id"] is None
    assert len(got) == 2
    assert ch.items["a1b2c3d4"].text is None, "SDK로 나간 본문은 더 들지 않는다"
    assert ch.items["a1b2c3d4"].state == "accepted", "흘린 것만으로는 상태가 바뀌지 않는다 — lifecycle이 바꾼다"


def test_close_drops_unsent_items_with_close_reason():
    ch, events = _ch()
    ch.submit("a1b2c3d4", "x")
    dropped = ch.close("stopped")
    assert [d.id for d in dropped] == ["a1b2c3d4"]
    assert ch.items["a1b2c3d4"].wire() == {"id": "a1b2c3d4", "state": "dropped", "reason": "stopped"}
    assert events[-1] == ("a1b2c3d4", "dropped", "stopped")
    assert ch.close("again") == [], "멱등"


def test_summary_marks_unfinished_as_dropped():
    ch, _ = _ch()
    ch.submit("a1b2c3d4", "x")
    ch.on_lifecycle("a1b2c3d4", "started")
    ch.submit("b1b2c3d4", "y")
    ch.on_lifecycle("b1b2c3d4", "completed")
    ch.close("turn_ending")
    assert sorted(ch.summary(), key=lambda d: d["id"]) == [
        {"id": "a1b2c3d4", "state": "dropped", "reason": "turn_ending"},
        {"id": "b1b2c3d4", "state": "completed"}]
    assert ch.counts() == (2, 1, 1)


def test_accepted_without_queued_expires(monkeypatch):
    ch, events = _ch(queue_timeout=0.05)
    ch.submit("a1b2c3d4", "x")
    assert ch.has_unfinished()
    time.sleep(0.08)
    assert not ch.has_unfinished(), "만료 — 더 붙들지 않는다"
    assert ch.closed_reason == "unsupported" and ch.unsupported
    assert ch.items["a1b2c3d4"].wire() == {"id": "a1b2c3d4", "state": "dropped", "reason": "unsupported"}
    assert ch.submit("b1b2c3d4", "y") == "unsupported"


def test_queued_item_does_not_expire():
    ch, _ = _ch(queue_timeout=0.05)
    ch.submit("a1b2c3d4", "x")
    ch.on_lifecycle("a1b2c3d4", "queued")
    time.sleep(0.08)
    assert ch.has_unfinished() and not ch.unsupported


def test_steer_supported_requires_knob_and_floor(monkeypatch):
    from deepassist import config
    monkeypatch.setattr(config, "STEER", False)
    monkeypatch.setattr(steer, "sdk_meets_floor", lambda: True)
    assert not steer.steer_supported()
    monkeypatch.setattr(config, "STEER", True)
    assert steer.steer_supported()
    monkeypatch.setattr(steer, "sdk_meets_floor", lambda: False)
    assert not steer.steer_supported()


def test_counts_agree_with_summary_after_close():
    """턴 요약(counts)은 agent_complete.steers(summary)와 같은 말을 해야 한다. 요약 로그는 summary()보다 **먼저** 찍히므로
    (orchestrator.finish_turn — log_turn_summary 뒤에 steers 확정), 닫힌 채널의 미종결 항목을 counts가 유실로 세지 않으면
    중지한 턴이 "유실 0"으로 남는다(2026-10-12 실 동작 검증: 와이어는 dropped/stopped인데 로그는 "전달 0 · 유실 0").
    항목은 **입력 스트림으로 흘려보낸 뒤**(= CLI stdin에 이미 썼다) 닫는다 — 흘리지 않은 항목은 close()가 곧바로 dropped로
    바꿔 이 틈을 재현하지 못한다. 음성 대조: counts가 state=="dropped"만 세면 유실이 0으로 나와 실패한다."""
    ch, _ = _ch(max_per_turn=3)

    async def run():
        async def consume():
            async for _m in ch.stream({"type": "user", "uuid": "first-uuid"}):
                pass
        t = asyncio.create_task(consume())
        await asyncio.sleep(0.01)
        for sid in ("a1b2c3d4", "b1b2c3d4", "c1b2c3d4"):
            ch.submit(sid, "x")
        await asyncio.sleep(0.01)                      # 셋 다 SDK로 흘렀다
        for sid in ("a1b2c3d4", "b1b2c3d4", "c1b2c3d4"):
            ch.on_lifecycle(sid, "queued")
        ch.on_lifecycle("b1b2c3d4", "started")
        ch.on_lifecycle("c1b2c3d4", "started")
        ch.on_lifecycle("c1b2c3d4", "completed")
        open_counts = ch.counts()
        ch.close("stopped")                            # handler의 동기 close(D14) — 흘린 항목은 건드리지 않는다
        await asyncio.wait_for(t, 1)
        return open_counts
    open_counts = asyncio.run(run())
    assert open_counts == (3, 2, 0), "열린 채널의 미종결은 아직 유실이 아니다"
    before = ch.counts()                               # log_turn_summary 시점
    wire = ch.summary()                                # finish_turn의 steers 확정
    dropped = sum(1 for w in wire if w["state"] == "dropped")
    delivered = sum(1 for w in wire if w["state"] in ("started", "completed"))
    assert before == (3, delivered, dropped) == (3, 1, 2), (before, wire)
    assert ch.counts() == before, "summary() 뒤에도 같은 값"
