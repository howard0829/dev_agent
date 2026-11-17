"""세션 기록 동기화(Phase 1) — `deepassist/transcript_sync.py`.

설계: docs/design/client-owned-transcript.html §06(오프셋 규칙) · §07 · §15.

가짜 클라(`FakeClient`)가 설계 §06의 오프셋 규칙대로 응답하고 받은 줄을 바이트로 모은다.
판정의 핵심은 **클라가 가진 바이트 == 서버 파일 바이트**다(Phase 1 완료 기준).
네트워크·SDK 없이 돈다 — 브리지가 동기화에 요구하는 것은 `send()`와 `is_closed` 둘뿐이다.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from deepassist import config
from deepassist.protocol import MessageType as MT
from deepassist.transcript_sync import TranscriptSync, client_supports, handshake_fields
from deepassist.ws.session import Session

SID = "4eea7587-12ec-4773-b17c-c5abfb1844a1"
OLD = "cdfa9654-f894-4a54-b9fe-292ce1f7ab54"
SLUG = "-root-deepassist-agent"


class FakeClient:
    """설계 §06 오프셋 규칙. `drop`이면 확인응답을 보내지 않는다(half-open)."""

    def __init__(self):
        self.files: dict[tuple[str, str], bytearray] = {}
        self.ends: dict[tuple[str, str], int] = {}
        self.drop = False
        self.force_gap_once: tuple[str, str] | None = None
        self.refuse: str = ""

    def on_append(self, p: dict) -> dict | None:
        if self.drop:
            return None
        if self.refuse:
            key = (p["session_id"], p.get("subpath", ""))
            return {"id": p["id"], "ok": False, "synced_offset": self.ends.get(key, 0), "reason": self.refuse}
        key = (p["session_id"], p.get("subpath", ""))
        if p.get("replace"):
            self.files[key] = bytearray()
            self.ends[key] = 0
        end = self.ends.get(key, 0)
        if self.force_gap_once == key:
            self.force_gap_once = None
            end = self.ends[key] = 0
            self.files[key] = bytearray()
            return {"id": p["id"], "ok": False, "synced_offset": 0, "reason": "gap"}
        if p["offset"] < end:
            return {"id": p["id"], "ok": True, "synced_offset": end, "reason": ""}
        if p["offset"] > end:
            return {"id": p["id"], "ok": False, "synced_offset": end, "reason": "gap"}
        body = "".join(line + "\n" for line in p["lines"]).encode("utf-8")
        assert len(body) == p["next_offset"] - p["offset"], "조각의 바이트 수가 오프셋 차이와 같아야 한다"
        self.files.setdefault(key, bytearray()).extend(body)
        self.ends[key] = p["next_offset"]
        return {"id": p["id"], "ok": True, "synced_offset": p["next_offset"], "reason": ""}


class FakeBridge:
    def __init__(self, client: FakeClient):
        self.client = client
        self.sent: list[tuple[str, dict]] = []
        self.is_closed = False
        self.sync: TranscriptSync | None = None

    async def send(self, msg_type, payload):
        if self.is_closed:
            return
        self.sent.append((msg_type, json.loads(json.dumps(payload))))
        if msg_type == MT.SDK_TRANSCRIPT_APPEND:
            ack = self.client.on_append(payload)
            if ack is not None:
                asyncio.get_running_loop().call_soon(self.sync.resolve, ack)

    async def request(self, *a, **k):                   # D5 — 쓰이면 안 된다
        raise AssertionError("동기화는 bridge.request()를 쓰지 않는다(전용 대기표)")

    def of(self, t):
        return [p for (mt, p) in self.sent if mt == t]


@pytest.fixture
def env(tmp_path, monkeypatch):
    root = tmp_path / ".claude"
    proj = root / "projects" / SLUG
    proj.mkdir(parents=True)
    monkeypatch.setattr(config, "CLAUDE_CONFIG_DIR", str(root))
    monkeypatch.setattr(config, "TRANSCRIPT_SYNC", True)
    monkeypatch.setattr(config, "TRANSCRIPT_ACK_TIMEOUT", 0.3)
    monkeypatch.setattr(config, "TRANSCRIPT_CHUNK_BYTES", 64)
    monkeypatch.setattr(config, "TRANSCRIPT_MAX_LINE_BYTES", 400)
    monkeypatch.setattr(config, "TRANSCRIPT_LIVE_INTERVAL", 0.05)
    client = FakeClient()
    bridge = FakeBridge(client)
    s = Session(bridge)           # type: ignore[arg-type]
    s.sdk_session_id = SID
    s.sdk_session_ids = {SID}
    bridge.sync = s.transcript_sync
    s.transcript_sync.note_client_capabilities({"transcript": {"sync": 1}})
    return s, bridge, client, proj


def line(i: int, pad: int = 10) -> bytes:
    return json.dumps({"type": "user", "i": i, "pad": "x" * pad, "n": 1.0e5}).encode() + b"\n"


async def settle(sync: TranscriptSync):
    while sync._task is not None and not sync._task.done():
        await asyncio.wait({sync._task})


def run_turn_end(s, turn=1):
    async def go():
        s.transcript_sync.schedule(turn)
        await settle(s.transcript_sync)
    asyncio.run(go())


# ── 핸드셰이크 ──

def test_handshake_absent_when_knob_off(monkeypatch):
    monkeypatch.setattr(config, "TRANSCRIPT_SYNC", False)
    assert handshake_fields() is None


def test_client_must_advertise():
    assert client_supports({"transcript": {"sync": 1}})
    for meta in ({}, {"transcript": {}}, {"transcript": {"sync": True}}, {"transcript": {"sync": "1"}}, None):
        assert not client_supports(meta), meta


def test_nothing_sent_without_client_advertisement(env):
    s, bridge, client, proj = env
    (proj / f"{SID}.jsonl").write_bytes(line(1))
    s.transcript_sync.note_client_capabilities({})
    run_turn_end(s)
    assert bridge.sent == []


# ── 바이트 동일성 · 줄 경계 ──

def test_client_bytes_equal_server_file_across_turns(env):
    s, bridge, client, proj = env
    f = proj / f"{SID}.jsonl"
    f.write_bytes(b"".join(line(i) for i in range(5)))
    run_turn_end(s, 1)
    with f.open("ab") as fh:
        fh.write(b"".join(line(i) for i in range(5, 9)))
    run_turn_end(s, 2)
    assert bytes(client.files[(SID, "")]) == f.read_bytes()
    commits = bridge.of(MT.SDK_TRANSCRIPT_COMMIT)
    assert [c["client_turn"] for c in commits] == [1, 2]
    assert commits[-1]["complete"] and commits[-1]["files"] == [
        {"session_id": SID, "subpath": "", "size": f.stat().st_size}]


def test_partial_tail_is_not_sent_until_newline(env):
    s, bridge, client, proj = env
    f = proj / f"{SID}.jsonl"
    f.write_bytes(line(1) + line(2) + b'{"type":"assist')
    run_turn_end(s)
    assert bytes(client.files[(SID, "")]) == line(1) + line(2)
    with f.open("ab") as fh:
        fh.write(b'ant"}\n')
    run_turn_end(s, 2)
    assert bytes(client.files[(SID, "")]) == f.read_bytes()


def test_chunks_respect_size_and_a_big_line_travels_alone(env):
    s, bridge, client, proj = env
    f = proj / f"{SID}.jsonl"
    f.write_bytes(line(1) + line(2, pad=200) + line(3))
    run_turn_end(s)
    appends = bridge.of(MT.SDK_TRANSCRIPT_APPEND)
    assert len(appends) == 3, "64바이트 조각 — 큰 줄은 혼자 간다"
    assert all(a["next_offset"] - a["offset"] <= 64 or len(a["lines"]) == 1 for a in appends)
    assert bytes(client.files[(SID, "")]) == f.read_bytes()


def test_line_over_limit_stops_that_file_without_skipping(env):
    s, bridge, client, proj = env
    f = proj / f"{SID}.jsonl"
    f.write_bytes(line(1) + line(2, pad=500) + line(3))
    run_turn_end(s)
    assert bytes(client.files[(SID, "")]) == line(1), "큰 줄 뒤를 건너뛰어 보내면 안 된다"
    commit = bridge.of(MT.SDK_TRANSCRIPT_COMMIT)[-1]
    assert not commit["complete"] and commit["reason"] == "line_too_large"


def test_invalid_utf8_is_read_error_not_skipped(env):
    s, bridge, client, proj = env
    (proj / f"{SID}.jsonl").write_bytes(line(1) + b'{"bad":"\xff"}\n' + line(3))
    run_turn_end(s)
    assert bytes(client.files[(SID, "")]) == line(1)
    assert bridge.of(MT.SDK_TRANSCRIPT_COMMIT)[-1]["reason"] == "read_error"


# ── 확인응답 · 빈틈 · 축소 ──

def test_ack_timeout_keeps_offset_and_next_sync_resumes_there(env):
    s, bridge, client, proj = env
    f = proj / f"{SID}.jsonl"
    f.write_bytes(line(1) + line(2))
    client.drop = True
    run_turn_end(s, 1)
    assert s.transcript_sync.offsets.get((SID, ""), 0) == 0
    c = bridge.of(MT.SDK_TRANSCRIPT_COMMIT)[-1]
    assert not c["complete"] and c["reason"] == "ack_timeout"
    client.drop = False
    run_turn_end(s, 2)
    assert bytes(client.files[(SID, "")]) == f.read_bytes()
    assert bridge.of(MT.SDK_TRANSCRIPT_COMMIT)[-1]["complete"]


def test_gap_resends_from_client_end(env):
    s, bridge, client, proj = env
    f = proj / f"{SID}.jsonl"
    f.write_bytes(line(1) + line(2))
    run_turn_end(s, 1)
    with f.open("ab") as fh:
        fh.write(line(3))
    client.force_gap_once = (SID, "")
    run_turn_end(s, 2)
    assert bytes(client.files[(SID, "")]) == f.read_bytes()


def test_shrunk_file_is_resent_with_replace(env):
    s, bridge, client, proj = env
    f = proj / f"{SID}.jsonl"
    f.write_bytes(line(1) + line(2) + line(3))
    run_turn_end(s, 1)
    f.write_bytes(line(9))
    run_turn_end(s, 2)
    last = bridge.of(MT.SDK_TRANSCRIPT_APPEND)[-1]
    assert last["replace"] and last["offset"] == 0
    assert bytes(client.files[(SID, "")]) == f.read_bytes()


# ── 턴 도중 · 서브에이전트 · 범위 ──

def test_live_sync_sends_lines_but_no_commit(env):
    s, bridge, client, proj = env
    f = proj / f"{SID}.jsonl"

    async def go():
        sync = s.transcript_sync
        sync.start_live()
        f.write_bytes(line(1))
        await asyncio.sleep(0.15)
        with f.open("ab") as fh:
            fh.write(line(2))
        await asyncio.sleep(0.15)
        assert bridge.of(MT.SDK_TRANSCRIPT_COMMIT) == [], "턴 도중엔 commit이 없다"
        assert bytes(client.files[(SID, "")]) == f.read_bytes()
        sync.on_turn_done(4, sync.epoch)
        await settle(sync)
        assert sync._live_task is None
    asyncio.run(go())
    assert [c["client_turn"] for c in bridge.of(MT.SDK_TRANSCRIPT_COMMIT)] == [4]


def test_subagent_spool_files_carry_subpath(env):
    s, bridge, client, proj = env
    (proj / f"{SID}.jsonl").write_bytes(line(1))
    sub = proj / SID / "subagents"
    sub.mkdir(parents=True)
    (sub / "agent-a1.jsonl").write_bytes(line(7))
    (proj / SID / "tool-results").mkdir()
    (proj / SID / "tool-results" / "big.txt").write_text("스풀은 복제하지 않는다")
    run_turn_end(s)
    keys = {(p["session_id"], p.get("subpath", "")) for p in bridge.of(MT.SDK_TRANSCRIPT_APPEND)}
    assert keys == {(SID, ""), (SID, "subagents/agent-a1")}
    first = bridge.of(MT.SDK_TRANSCRIPT_APPEND)[0]
    assert first.get("subpath") is None, "메인 기록을 먼저 보낸다"


def test_reset_stops_old_conversation_and_old_turn_callback(env):
    s, bridge, client, proj = env
    (proj / f"{SID}.jsonl").write_bytes(line(1))
    ep = s.transcript_sync.epoch

    async def go():
        s.transcript_sync.reset()
        s.sdk_session_id = None
        s.transcript_sync.on_turn_done(1, ep)
        await settle(s.transcript_sync)
        s.transcript_sync.schedule(1)
        await settle(s.transcript_sync)
    asyncio.run(go())
    assert bridge.of(MT.SDK_TRANSCRIPT_APPEND) == []
    assert [c["files"] for c in bridge.of(MT.SDK_TRANSCRIPT_COMMIT)] == [[]]


def test_closed_bridge_sends_nothing(env):
    s, bridge, client, proj = env
    (proj / f"{SID}.jsonl").write_bytes(line(1))
    bridge.is_closed = True
    run_turn_end(s)
    assert bridge.sent == []


def test_close_cancels_inflight_and_later_callbacks(env):
    s, bridge, client, proj = env
    (proj / f"{SID}.jsonl").write_bytes(line(1))
    client.drop = True

    async def go():
        sync = s.transcript_sync
        ep = sync.epoch
        sync.schedule(1)
        await asyncio.sleep(0.05)
        sync.close()
        sync.on_turn_done(2, ep)
        await asyncio.sleep(0.05)
        assert sync._task is None and not sync._waiters
    asyncio.run(go())
    assert bridge.of(MT.SDK_TRANSCRIPT_COMMIT) == []


def test_restorable_false_over_restore_cap(env, monkeypatch):
    s, bridge, client, proj = env
    monkeypatch.setattr(config, "TRANSCRIPT_RESTORE_MAX_BYTES", 50)
    (proj / f"{SID}.jsonl").write_bytes(line(1) + line(2))
    run_turn_end(s)
    c = bridge.of(MT.SDK_TRANSCRIPT_COMMIT)[-1]
    assert c["restorable"] is False and c["reason"] == "too_large"


# ── 복원 상한 안내 (2026-11-17) ──

def _budget_messages(bridge):
    return [p["message"] for p in bridge.of(MT.STATUS_UPDATE) if "복원 상한" in p.get("message", "")]


@pytest.fixture
def budget(env, monkeypatch):
    s, bridge, client, proj = env
    from deepassist import transcript_restore
    monkeypatch.setattr(transcript_restore, "restore_available", lambda: True)
    monkeypatch.setattr(config, "TRANSCRIPT_RESTORE", True)
    monkeypatch.setattr(config, "TRANSCRIPT_RESTORE_WARN_PERCENT", 80)
    monkeypatch.setattr(config, "TRANSCRIPT_RESTORE_MAX_BYTES", 1000)
    s.transcript_sync.note_client_capabilities({"transcript": {"sync": 1, "restore": 1}})
    return env


def _grow(f, upto: int, start: int):
    i = start
    with f.open("ab") as fh:
        while f.stat().st_size + len(line(i)) <= upto:
            fh.write(line(i))
            fh.flush()
            i += 1
    return i


def test_restore_budget_warns_once_at_threshold_and_once_over_the_limit(budget):
    s, bridge, client, proj = budget
    f = proj / f"{SID}.jsonl"
    f.touch()
    i = _grow(f, 700, 0)
    run_turn_end(s, 1)
    assert _budget_messages(bridge) == [], "기준 아래에서는 알리지 않는다"
    i = _grow(f, 880, i)
    run_turn_end(s, 2)
    assert len(_budget_messages(bridge)) == 1, "기준(80%)을 넘긴 턴이 끝날 때 알린다"
    i = _grow(f, 950, i)
    run_turn_end(s, 3)
    msgs = _budget_messages(bridge)
    assert len(msgs) == 1, "기준을 넘은 뒤에는 같은 대화에 다시 알리지 않는다"
    assert "복원 상한의 8" in msgs[0] and "새 대화" in msgs[0]
    with f.open("ab") as fh:
        fh.write(line(i) + line(i + 1))
    run_turn_end(s, 4)
    msgs = _budget_messages(bridge)
    assert len(msgs) == 2 and "넘었습니다" in msgs[1]
    run_turn_end(s, 5)
    assert len(_budget_messages(bridge)) == 2
    assert bridge.of(MT.SDK_TRANSCRIPT_COMMIT)[3]["reason"] == "too_large", "안내와 commit 판정은 같은 크기를 본다"


@pytest.mark.parametrize("why", ["client_no_restore", "knob_off", "server_restore_off", "sdk_cannot_restore"])
def test_restore_budget_silent_when_restore_is_not_possible(budget, monkeypatch, why):
    """복원이 실제로 가능한 연결이 아니면 "복원 상한"은 뜻이 없다."""
    s, bridge, client, proj = budget
    if why == "client_no_restore":
        s.transcript_sync.note_client_capabilities({"transcript": {"sync": 1}})
    elif why == "knob_off":
        monkeypatch.setattr(config, "TRANSCRIPT_RESTORE_WARN_PERCENT", 0)
    elif why == "server_restore_off":
        monkeypatch.setattr(config, "TRANSCRIPT_RESTORE", False)
    else:
        from deepassist import transcript_restore
        monkeypatch.setattr(transcript_restore, "restore_available", lambda: False)
    f = proj / f"{SID}.jsonl"
    f.touch()
    _grow(f, 950, 0)
    run_turn_end(s, 1)
    assert _budget_messages(bridge) == []
    assert bridge.of(MT.SDK_TRANSCRIPT_COMMIT), "동기화 자체는 종전대로"


def test_restore_budget_not_announced_mid_turn(budget):
    s, bridge, client, proj = budget
    f = proj / f"{SID}.jsonl"
    f.touch()
    _grow(f, 950, 0)

    async def go():
        sync = s.transcript_sync
        sync.start_live(object())
        await asyncio.sleep(0.2)
        sync.stop_live()
        await settle(sync)
    asyncio.run(go())
    assert _budget_messages(bridge) == [], "턴 도중 동기화(commit 없음)에서는 알리지 않는다 — 턴이 끝날 때 한 번"


# ── 리뷰가 찾은 결함의 회귀 고정 (1단계 사후 검증) ──

def test_late_callback_of_stopped_turn_does_not_touch_next_turn(env):
    """중지된 턴 A의 정리가 늦어 턴 B가 먼저 시작했다 — A의 완료 콜백은 B의 턴 도중 동기화를
    멈추지도, 옛 번호로 commit하지도 않는다(그 commit은 B의 진행분을 committed로 올린다)."""
    s, bridge, client, proj = env
    (proj / f"{SID}.jsonl").write_bytes(line(1))

    async def go():
        sync = s.transcript_sync
        a, b = object(), object()
        sync.start_live(a)
        ep = sync.epoch
        sync.start_live(b)
        live_b = sync._live_task
        sync.on_turn_done(1, ep, a)
        await asyncio.sleep(0.12)
        assert sync._live_task is live_b and not live_b.done(), "B의 턴 도중 동기화가 살아 있어야 한다"
        assert bridge.of(MT.SDK_TRANSCRIPT_COMMIT) == [], "옛 번호의 commit을 보내면 안 된다"
        sync.on_turn_done(2, ep, b)
        await settle(sync)
    asyncio.run(go())
    assert [c["client_turn"] for c in bridge.of(MT.SDK_TRANSCRIPT_COMMIT)] == [2]


def test_live_sync_starts_even_if_client_advertises_after_turn_start(env):
    """재접속 직후 곧바로 보낸 턴 — 클라 광고(workspace_metadata)가 턴 시작보다 늦게 온다."""
    s, bridge, client, proj = env
    f = proj / f"{SID}.jsonl"
    s.transcript_sync.note_client_capabilities({})

    async def go():
        sync = s.transcript_sync
        sync.start_live(object())
        f.write_bytes(line(1))
        await asyncio.sleep(0.08)
        sync.note_client_capabilities({"transcript": {"sync": 1}})
        await asyncio.sleep(0.15)
        assert bridge.of(MT.SDK_TRANSCRIPT_APPEND), "광고가 온 뒤 다음 tick부터 턴 도중 조각이 나가야 한다"
        assert bridge.of(MT.SDK_TRANSCRIPT_COMMIT) == []
        sync.stop_live()
    asyncio.run(go())


# ── 2단계 사후 검증이 찾은 결함 ──

def test_main_file_stopped_makes_commit_not_restorable(env):
    """메인 기록의 동기화를 멈췄으면 클라 사본은 그 앞까지다 — 그것으로 복원하면 이후 턴이 조용히 빠진다."""
    s, bridge, client, proj = env
    (proj / f"{SID}.jsonl").write_bytes(line(1) + line(2, pad=500) + line(3))
    run_turn_end(s)
    c = bridge.of(MT.SDK_TRANSCRIPT_COMMIT)[-1]
    assert c["restorable"] is False
    assert c["reason"] == "line_too_large", c


def test_stale_callback_after_next_turn_finished_is_ignored(env):
    """턴 B가 이미 끝나 소유 턴이 비었을 때 온 옛 턴 A의 콜백 — 옛 번호로 commit하면 클라의
    committed_turn이 뒤로 간다."""
    s, bridge, client, proj = env
    (proj / f"{SID}.jsonl").write_bytes(line(1))

    async def go():
        sync = s.transcript_sync
        a, b = object(), object()
        sync.start_live(a)
        ep = sync.epoch
        sync.start_live(b)
        sync.on_turn_done(2, ep, b)
        await settle(sync)
        sync.on_turn_done(1, ep, a)
        await settle(sync)
    asyncio.run(go())
    assert [c["client_turn"] for c in bridge.of(MT.SDK_TRANSCRIPT_COMMIT)] == [2]


# ── 전체 검증(2026-10-11)이 찾은 결함 ──

def test_disabled_ack_pauses_until_next_turn_instead_of_stopping(env):
    """클라가 그 순간 대화를 저장하지 않는다(`disabled`)는 일시적이다 — 영구 정지하면 그 연결의 나머지 대화가
    통째로 복원 불가가 됐다(재접속 직후 틈에 보낸 메시지 → 복원 late → 진행 중 턴의 조각이 disabled)."""
    s, bridge, client, proj = env
    f = proj / f"{SID}.jsonl"
    f.write_bytes(line(1) + line(2))
    client.refuse = "disabled"
    run_turn_end(s)
    c = bridge.of(MT.SDK_TRANSCRIPT_COMMIT)[-1]
    assert c["restorable"] is True and c["reason"] == "", c
    assert (SID, "") not in s.transcript_sync._stopped
    client.refuse = ""

    async def go():
        sync = s.transcript_sync
        sync.start_live(object())
        sync.stop_live()
        sync.schedule(2)
        await settle(sync)
    asyncio.run(go())
    assert bytes(client.files[(SID, "")]) == f.read_bytes(), "다음 턴에 처음부터 다시 받는다"


def test_client_side_ack_reasons_are_namespaced(env):
    s, bridge, client, proj = env
    (proj / f"{SID}.jsonl").write_bytes(line(1))
    client.refuse = "io_error"
    run_turn_end(s)
    c = bridge.of(MT.SDK_TRANSCRIPT_COMMIT)[-1]
    assert c["restorable"] is False and c["reason"] == "client_io_error", \
        "클라의 디스크 실패를 서버 실패로 읽으면 사용자에게 틀린 사유가 간다"


def test_line_that_restore_would_reject_stops_sync(env):
    """동기화는 통과시키고 복원만 거절하면 "복원 가능"이라 알린 기록이 복원에서 실패한다."""
    s, bridge, client, proj = env
    (proj / f"{SID}.jsonl").write_bytes(line(1) + b"\n" + line(2))
    run_turn_end(s)
    c = bridge.of(MT.SDK_TRANSCRIPT_COMMIT)[-1]
    assert c["restorable"] is False and c["reason"] == "line_invalid", c
    assert bytes(client.files[(SID, "")]) == line(1), "앞의 정상 줄은 보낸다"


def test_commit_reason_names_the_cause_of_not_restorable_first(env, monkeypatch):
    s, bridge, client, proj = env
    monkeypatch.setattr(config, "TRANSCRIPT_RESTORE_MAX_BYTES", 50)
    (proj / f"{SID}.jsonl").write_bytes(line(1) + line(2))
    sub = proj / SID / "subagents"
    sub.mkdir(parents=True)
    (sub / "a.jsonl").write_bytes(line(9))
    s.transcript_sync._stopped[(SID, "subagents/a")] = "ack_timeout"
    run_turn_end(s)
    c = bridge.of(MT.SDK_TRANSCRIPT_COMMIT)[-1]
    assert c["restorable"] is False and c["reason"] == "too_large", c


def test_subpath_with_trailing_newline_is_not_synced(env):
    """`$`는 끝 개행 앞에서도 맞는다 — 이름에 개행이 든 파일을 경로 성분으로 통과시키면 안 된다."""
    s, bridge, client, proj = env
    (proj / f"{SID}.jsonl").write_bytes(line(1))
    sub = proj / SID / "subagents"
    sub.mkdir(parents=True)
    (sub / "agent-1\n.jsonl").write_bytes(line(2))
    run_turn_end(s)
    assert [k for k in client.files if k[1]] == [], client.files.keys()


def test_main_file_missing_warns_and_is_not_restorable(env, caplog):
    """메인 세션 id는 있는데 그 기록 파일을 못 찾으면 WARNING + `restorable` 거짓(설계 §16 — 조용히 0건 금지).
    CLI가 기록 배치를 바꾸면 기능 전체가 표시 없이 무력해지고, 클라는 빈 사본을 복원 가능하다고 믿었다(2026-10-11)."""
    import logging
    s, bridge, client, proj = env
    caplog.set_level(logging.WARNING)
    run_turn_end(s)
    commits = bridge.of(MT.SDK_TRANSCRIPT_COMMIT)
    assert any("찾지 못했다" in r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING)
    assert commits and commits[-1]["restorable"] is False and commits[-1]["reason"] == "no_file"
