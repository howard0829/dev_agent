"""세션 기록 복원(Phase 2) — 검증·파일 쓰기 · 등록부 · release 소유 규칙 · handler 상태 기계.

설계: docs/design/client-owned-transcript.html §06(복원 계약) · §07(복원 상태 기계 · SessionRegistry) ·
§10 · §15 · §18 R1·R2·L4.

실측 근거(설계 §12): 같은 바이트를 같은 경로에 다시 쓰면 resume이 이전 대화를 기억한다(S4) ·
턴 도중 잘린 기록으로도 resume이 된다(S6). 여기서는 **서버가 그 바이트를 그대로 그 자리에 쓰는가**와
연결 사이의 중재를 고정한다.
"""
from __future__ import annotations

import asyncio
import json
import os
import time

import pytest

from deepassist.skills import SkillCatalog
from deepassist import config, transcript_restore as tr
from deepassist.orchestrator import Orchestrator, _classify_error_text
from deepassist.protocol import MessageType as MT
from deepassist.serverload import ServerLoad
from deepassist.ws import handler
from deepassist.ws.access_log import RepeatSuppressor
from deepassist.ws.registry import EVICT_CLOSE_CODE, SessionRegistry
from deepassist.ws.session import Session

SID = "7b1f0c1e-8a7d-4e43-9a51-3f7c0f2b9d10"
SUB = "0c0ffee0-1111-4222-8333-944445555666"
CONN = "a" * 32


def L(i: int) -> str:
    return json.dumps({"type": "user", "i": i, "n": 1.0e5, "big": 12345678901234567890})


@pytest.fixture
def proj(tmp_path, monkeypatch):
    root = tmp_path / ".claude"
    d = root / "projects" / "-srv-agent"
    d.mkdir(parents=True)
    monkeypatch.setattr(config, "CLAUDE_CONFIG_DIR", str(root))
    monkeypatch.setattr(tr, "project_dir", lambda: str(d))
    monkeypatch.setattr(tr, "restore_available", lambda: True)
    monkeypatch.setattr(config, "TRANSCRIPT_RESTORE_MAX_BYTES", 10_000)
    return d


def body(lines) -> bytes:
    return "".join(l + "\n" for l in lines).encode()


# ── 순수 함수 ──

def test_upload_counts_image_lines(proj):
    """복원한 대화도 기록의 이미지 때문에 비전을 못 보는 모델에서 거절될 수 있다 — 이미지 블록이 든 줄을 센다."""
    img = json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}]}]}},
        separators=(",", ":"))
    lines = [L(1), img, L(2)]
    up = tr.open_upload("rs-i", SID, len(body(lines)), 3, False, CONN)
    tr.write_chunk(up, 0, lines)
    assert up.images == 1
    tr.finish_upload(up, 1)

def test_upload_writes_received_strings_verbatim(proj):
    lines = [L(1), L(2), L(3)]
    up = tr.open_upload("rs-1", SID, len(body(lines)), 3, True, CONN)
    tr.write_chunk(up, 0, lines[:2])
    tr.write_chunk(up, 1, lines[2:])
    size = tr.finish_upload(up, 2)
    assert (proj / f"{SID}.jsonl").read_bytes() == body(lines), "재직렬화하면 숫자 표기가 바뀐다"
    assert size == len(body(lines))
    assert not os.path.exists(up.part), "임시 파일이 남으면 안 된다"


@pytest.mark.parametrize("sid,tb,tl,reason", [
    ("../etc", 10, 1, "invalid"), ("*", 10, 1, "invalid"),
    (SID, "10", 1, "invalid"), (SID, 10, 0, "invalid"), (SID, 999_999, 1, "too_large")])
def test_open_rejects_bad_begin(proj, sid, tb, tl, reason):
    with pytest.raises(tr.RestoreError) as e:
        tr.open_upload("rs", sid, tb, tl, False, CONN)
    assert e.value.reason == reason


def test_existing_target_is_never_overwritten(proj):
    (proj / f"{SID}.jsonl").write_text("남의 것\n")
    with pytest.raises(tr.RestoreError) as e:
        tr.open_upload("rs", SID, 10, 1, False, CONN)
    assert e.value.reason == "exists"
    assert (proj / f"{SID}.jsonl").read_text() == "남의 것\n"


@pytest.mark.parametrize("lines", [["a\nb"], ["not json"], ['{"no_type": 1}'], ['[1,2]'], [], [123]])
def test_chunk_rejects_malformed_lines(proj, lines):
    up = tr.open_upload("rs", SID, 100, 1, False, CONN)
    with pytest.raises(tr.RestoreError) as e:
        tr.write_chunk(up, 0, lines)
    assert e.value.reason == "invalid"


def test_chunk_sequence_and_declared_total(proj):
    up = tr.open_upload("rs", SID, len(body([L(1)])), 1, False, CONN)
    with pytest.raises(tr.RestoreError):
        tr.write_chunk(up, 1, [L(1)])
    with pytest.raises(tr.RestoreError):
        tr.write_chunk(up, 0, [L(1), L(2)])


def test_finish_with_mismatched_totals_writes_nothing(proj):
    up = tr.open_upload("rs", SID, len(body([L(1), L(2)])), 2, False, CONN)
    tr.write_chunk(up, 0, [L(1)])
    with pytest.raises(tr.RestoreError) as e:
        tr.finish_upload(up, 1)
    assert e.value.reason == "invalid"
    assert not (proj / f"{SID}.jsonl").exists() and not os.path.exists(up.part)


def test_finish_is_exclusive_if_target_appeared_meanwhile(proj):
    up = tr.open_upload("rs", SID, len(body([L(1)])), 1, False, CONN)
    tr.write_chunk(up, 0, [L(1)])
    (proj / f"{SID}.jsonl").write_text("그사이 생김\n")
    with pytest.raises(tr.RestoreError) as e:
        tr.finish_upload(up, 1)
    assert e.value.reason == "exists"
    assert (proj / f"{SID}.jsonl").read_text() == "그사이 생김\n"


def test_sweep_removes_only_old_orphans(proj):
    old = time.time() - 3600
    (proj / f"{SID}.jsonl").write_text("{}\n")
    (proj / SID).mkdir()
    (proj / f".restore-{CONN}.part").write_text("x")
    (proj / "notes.txt").write_text("사람이 둔 파일")
    for p in (proj / f"{SID}.jsonl", proj / SID, proj / f".restore-{CONN}.part", proj / "notes.txt"):
        os.utime(p, (old, old))
    (proj / f"{SUB}.jsonl").write_text("{}\n")
    os.symlink(proj / "notes.txt", proj / "0d0d0d0d-0000-4000-8000-000000000000.jsonl")
    assert tr.sweep_orphans(60) == 3
    assert sorted(os.listdir(proj)) == sorted(
        ["notes.txt", f"{SUB}.jsonl", "0d0d0d0d-0000-4000-8000-000000000000.jsonl"])


def test_resume_not_found_is_classified_and_does_not_swallow_others():
    code, hint = _classify_error_text(
        "ResultError: Claude Code returned an error result: No conversation found with session ID: x")
    assert code == "resume_not_found" and "새 대화" in hint
    assert _classify_error_text("model not found (404)")[0] == "llm_model_not_found"


def test_interrupted_note_is_added_once():
    s = Session(bridge=None)        # type: ignore[arg-type]
    s.restored_interrupted = True
    o = Orchestrator()
    first = o._augment_prompt(s, "이어서 해 줘")
    second = o._augment_prompt(s, "다음")
    assert first.startswith(tr.INTERRUPTED_TURN_NOTE) and first.endswith("이어서 해 줘")
    assert tr.INTERRUPTED_TURN_NOTE not in second


# ── 등록부 · release 소유 규칙 ──

def test_registry_evicts_same_employee_and_waits_for_detach():
    async def go():
        reg = SessionRegistry()
        closed = []
        reg.attach("old", lambda: closed.append(1), "E1")
        reg.attach("new", lambda: None, "E1")
        reg.claim(SID, "old")
        loop = asyncio.get_running_loop()
        loop.call_later(0.05, reg.detach, "old")
        why = await reg.evict(SID, "new", timeout=1)
        assert why == "" and closed == [1] and reg.owner_of(SID) is None
    asyncio.run(go())


@pytest.mark.parametrize("emp_old,emp_new", [("E1", "E2"), ("", ""), ("E1", "")])
def test_registry_refuses_foreign_eviction(emp_old, emp_new):
    async def go():
        reg = SessionRegistry()
        closed = []
        reg.attach("old", lambda: closed.append(1), emp_old)
        reg.attach("new", lambda: None, emp_new)
        reg.claim(SID, "old")
        assert await reg.evict(SID, "new", timeout=0.1) == "foreign"
        assert closed == [], "남의 연결을 닫으면 안 된다"
    asyncio.run(go())


def test_registry_busy_when_old_connection_does_not_finish():
    async def go():
        reg = SessionRegistry()
        reg.attach("old", lambda: None, "E1")
        reg.attach("new", lambda: None, "E1")
        reg.claim(SID, "old")
        assert await reg.evict(SID, "new", timeout=0.05) == "busy"
    asyncio.run(go())


def test_release_skips_ids_claimed_by_another_connection_but_not_unclaimed(proj):
    (proj / f"{SID}.jsonl").write_text("{}\n")
    (proj / f"{SUB}.jsonl").write_text("{}\n")
    reg = SessionRegistry()
    s = Session(bridge=None)        # type: ignore[arg-type]
    s.registry = reg
    s.sdk_session_ids = {SID, SUB}
    reg.claim(SID, "someone-else")
    s.release()
    assert (proj / f"{SID}.jsonl").exists(), "다른 연결이 복원한 작업 사본을 지우면 안 된다"
    assert not (proj / f"{SUB}.jsonl").exists(), "주인 없는 서브에이전트 기록은 종전대로 회수(§18 R1)"


# ── handler 상태 기계 ──

class WS:
    def __init__(self, emp="E1"):
        self.headers = {"x-gtas-employee-no": emp}
        self.client = type("C", (), {"host": "10.0.0.9"})()
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.sent: list[dict] = []
        self.closed: list[int] = []

    async def accept(self):
        pass

    async def close(self, code=1000, reason=""):
        self.closed.append(code)
        self.inbox.put_nowait(None)

    async def send_json(self, data):
        self.sent.append(json.loads(json.dumps(data)))

    async def receive_json(self):
        m = await self.inbox.get()
        if m is None:
            raise handler.WebSocketDisconnect()
        return m

    def of(self, t):
        return [m["payload"] for m in self.sent if m["type"] == t]

    def put(self, t, p):
        self.inbox.put_nowait({"type": t, "payload": p})


class Orch:
    """CLI 흉내: resume 대상이 있으면 그 파일에 덧붙이고, 없으면 새 세션을 만든다."""
    proj = None
    seen_resume: list = []

    async def run(self, session, prompt, steer=None):
        Orch.seen_resume.append(session.sdk_session_id)
        sid = session.sdk_session_id or SID
        session.note_sdk_session(sid)
        with (Orch.proj / f"{sid}.jsonl").open("a") as fh:
            fh.write(L(100) + "\n")
        await asyncio.sleep(0.05)
        await session.bridge.send(MT.AGENT_COMPLETE, {"response": "ok"})

    async def finish_turn(self, session, stopped=False):
        await session.bridge.send(MT.AGENT_COMPLETE, {"response": ""})


@pytest.fixture
def wired(proj, monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_IDENTITY", False)
    monkeypatch.setattr(config, "TRANSCRIPT_SYNC", True)
    monkeypatch.setattr(config, "TRANSCRIPT_RESTORE", True)
    monkeypatch.setattr(config, "TRANSCRIPT_EVICT_TIMEOUT", 2.0)
    monkeypatch.setattr(config, "TRANSCRIPT_LIVE_INTERVAL", 0)
    monkeypatch.setattr(handler, "Orchestrator", Orch)
    Orch.proj = proj
    Orch.seen_resume = []
    return proj


def start(ws, reg):
    return asyncio.create_task(handler.WSHandler(ws, ServerLoad(), RepeatSuppressor(), reg, SkillCatalog("")).handle())


def restore_msgs(ws, rid, lines, partial=False, chunk=2):
    data = body(lines)
    ws.put(MT.SDK_TRANSCRIPT_RESTORE_BEGIN, {"id": rid, "session_id": SID, "total_bytes": len(data),
                                             "total_lines": len(lines), "partial": partial})
    n = 0
    for i in range(0, len(lines), chunk):
        ws.put(MT.SDK_TRANSCRIPT_RESTORE_CHUNK, {"id": rid, "seq": n, "lines": lines[i:i + chunk]})
        n += 1
    ws.put(MT.SDK_TRANSCRIPT_RESTORE_END, {"id": rid, "chunks": n})


async def until(pred, timeout=3.0):
    t0 = time.monotonic()
    while not pred():
        if time.monotonic() - t0 > timeout:
            raise AssertionError("시간 초과")
        await asyncio.sleep(0.01)


def test_restore_after_reconnect_then_turn_resumes_that_session(wired):
    proj = wired
    lines = [L(1), L(2), L(3)]

    async def go():
        reg = SessionRegistry()
        ws = WS()
        task = start(ws, reg)
        restore_msgs(ws, "rs-1", lines, partial=True)
        await until(lambda: ws.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT))
        res = ws.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[0]
        assert res == {"id": "rs-1", "ok": True, "resume_session_id": SID,
                       "size": len(body(lines)), "reason": ""}
        assert (proj / f"{SID}.jsonl").read_bytes() == body(lines)
        assert reg.owner_of(SID) is not None, "복원한 연결이 주인이다"
        ws.put(MT.USER_MESSAGE, {"prompt": "이어서", "client_turn": 4, "auto": True})
        await until(lambda: ws.of(MT.AGENT_COMPLETE))
        assert Orch.seen_resume == [SID], "첫 턴이 복원한 세션을 resume한다"
        ws.inbox.put_nowait(None)
        await asyncio.wait_for(task, 5)
        assert not (proj / f"{SID}.jsonl").exists(), "연결 종료 시 서버 작업 사본은 회수된다(G1)"
    asyncio.run(go())


def test_restore_evicts_half_open_old_connection_of_same_employee(wired):
    proj = wired

    async def go():
        reg = SessionRegistry()
        old = WS("E1")
        t_old = start(old, reg)
        old.put(MT.USER_MESSAGE, {"prompt": "hi"})
        await until(lambda: old.of(MT.AGENT_COMPLETE))
        assert reg.owner_of(SID) is not None and (proj / f"{SID}.jsonl").exists()
        new = WS("E1")
        t_new = start(new, reg)
        restore_msgs(new, "rs-2", [L(1), L(2)])
        await until(lambda: new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT), timeout=5)
        res = new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[0]
        assert res["ok"], res
        assert old.closed == [EVICT_CLOSE_CODE]
        assert (proj / f"{SID}.jsonl").read_bytes() == body([L(1), L(2)]), \
            "옛 연결의 release가 새 작업 사본을 지우면 안 된다"
        await asyncio.wait_for(t_old, 5)
        new.inbox.put_nowait(None)
        await asyncio.wait_for(t_new, 5)
    asyncio.run(go())


def test_restore_refused_for_other_employee(wired):
    async def go():
        reg = SessionRegistry()
        old = WS("E1")
        t_old = start(old, reg)
        old.put(MT.USER_MESSAGE, {"prompt": "hi"})
        await until(lambda: old.of(MT.AGENT_COMPLETE))
        other = WS("E2")
        t_other = start(other, reg)
        restore_msgs(other, "rs-3", [L(1)])
        await until(lambda: other.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT))
        assert other.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[0]["reason"] == "foreign"
        assert old.closed == []
        for ws, t in ((old, t_old), (other, t_other)):
            ws.inbox.put_nowait(None)
            await asyncio.wait_for(t, 5)
    asyncio.run(go())


def test_message_during_restore_abandons_it(wired):
    proj = wired

    async def go():
        reg = SessionRegistry()
        ws = WS()
        task = start(ws, reg)
        data = body([L(1), L(2)])
        ws.put(MT.SDK_TRANSCRIPT_RESTORE_BEGIN, {"id": "rs-4", "session_id": SID,
                                                 "total_bytes": len(data), "total_lines": 2})
        ws.put(MT.SDK_TRANSCRIPT_RESTORE_CHUNK, {"id": "rs-4", "seq": 0, "lines": [L(1)]})
        ws.put(MT.USER_MESSAGE, {"prompt": "새 질문"})
        await until(lambda: ws.of(MT.AGENT_COMPLETE))
        assert ws.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[0]["reason"] == "interrupted"
        assert Orch.seen_resume == [None], "버린 복원은 resume 대상이 되지 않는다"
        assert not [n for n in os.listdir(proj) if n.endswith(".part")]
        ws.inbox.put_nowait(None)
        await asyncio.wait_for(task, 5)
    asyncio.run(go())


def test_restore_disabled_or_late(wired, monkeypatch):
    async def go():
        reg = SessionRegistry()
        ws = WS()
        task = start(ws, reg)
        ws.put(MT.USER_MESSAGE, {"prompt": "먼저 한 턴"})
        await until(lambda: ws.of(MT.AGENT_COMPLETE))
        restore_msgs(ws, "rs-5", [L(1)])
        await until(lambda: ws.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT))
        assert ws.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[0]["reason"] == "late"
        monkeypatch.setattr(config, "TRANSCRIPT_RESTORE", False)
        restore_msgs(ws, "rs-6", [L(1)])
        await until(lambda: len(ws.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)) == 2)
        assert ws.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[1]["reason"] == "disabled"
        ws.inbox.put_nowait(None)
        await asyncio.wait_for(task, 5)
    asyncio.run(go())


def test_handshake_advertises_restore_only_when_enabled(wired, monkeypatch):
    from deepassist.transcript_sync import handshake_fields
    f = handshake_fields()
    assert f["restore"] == 1 and f["auto_continue"] is True
    monkeypatch.setattr(config, "TRANSCRIPT_RESTORE", False)
    f = handshake_fields()
    assert "restore" not in f and "auto_continue" not in f


@pytest.mark.parametrize("installed, ok", [
    ("0.2.165", True), ("0.2.160", True), ("0.2.127", False), ("0.1.50", False), ("", False),
])
def test_restore_requires_sdk_floor(monkeypatch, installed, ok):
    """하한 미만이면 광고하지 않는다 — 광고한 뒤 import에서 터지면 그 연결의 수신 루프가 죽는다."""
    from deepassist import subagent
    monkeypatch.setattr(subagent, "installed_sdk_version", lambda: installed)
    tr.restore_available.cache_clear()
    try:
        assert tr.restore_available() is ok
    finally:
        tr.restore_available.cache_clear()


def test_restore_floor_matches_requirements():
    """requirements.txt는 2026-10-26부터 정확한 고정(==)이다 — 고정 버전이 복원 하한 이상이어야 설치본이 복원을 광고한다."""
    import pathlib, re
    req = (pathlib.Path(__file__).resolve().parents[1] / "requirements.txt").read_text()
    m = re.search(r"^claude-agent-sdk==(\d+)\.(\d+)\.(\d+)", req, re.M)
    assert m and tuple(map(int, m.groups())) >= tr._SDK_MIN_FOR_RESTORE


# ── 2단계 사후 검증이 찾은 결함 ──

@pytest.mark.parametrize("bad", [
    '{"type":"user","t":"\ud800"}',                       # 홀로 선 surrogate — UTF-8로 쓸 수 없다
    "[" * 100000 + "]" * 100000,                          # 깊은 중첩 — json.loads가 RecursionError
])
def test_unwritable_or_deep_lines_are_invalid_not_crash(proj, bad):
    up = tr.open_upload("rs", SID, 10, 1, False, CONN)
    with pytest.raises(tr.RestoreError) as e:
        tr.write_chunk(up, 0, [bad])
    assert e.value.reason == "invalid"
    tr.abort_upload(up)


def test_copy_fallback_failure_leaves_no_partial_target(proj, monkeypatch):
    lines = [L(1)]
    up = tr.open_upload("rs", SID, len(body(lines)), 1, False, CONN)
    tr.write_chunk(up, 0, lines)
    monkeypatch.setattr(tr.os, "link", lambda a, b: (_ for _ in ()).throw(OSError("EPERM")))
    monkeypatch.setattr(tr.shutil, "copyfileobj", lambda a, b: (b.write(b"half"), (_ for _ in ()).throw(OSError("ENOSPC")))[1])
    with pytest.raises(OSError):
        tr.finish_upload(up, 1)
    assert not (proj / f"{SID}.jsonl").exists(), "반쯤 쓴 대상이 남으면 그 세션 id 복원이 exists로 막힌다"


def test_release_removes_restore_part_by_connection_id(proj):
    """복원 단계가 취소돼 경로를 기록하지 못했어도 연결 id로 찾아 지운다."""
    from deepassist.ws.session import Session
    s = Session.__new__(Session)
    Session.__init__(s, bridge=None)
    part = proj / tr.part_name(s.id)
    part.write_bytes(b"x")
    s.release()
    assert not part.exists()


def test_instance_lock_is_exclusive(proj, tmp_path, monkeypatch):
    """잠금은 SDK 없이 정해지는 AGENT_CWD 안이다 — 노브·SDK와 무관하게 모든 인스턴스가 쥔다."""
    monkeypatch.setattr(config, "AGENT_CWD", str(tmp_path / "agent"))
    a = tr.acquire_instance_lock()
    try:
        assert a is not None
        import subprocess, sys
        code = ("import fcntl,sys;f=open(sys.argv[1],'a+');"
                "\ntry:\n fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);print('got')\nexcept OSError:\n print('busy')")
        out = subprocess.run([sys.executable, "-c", code, str(tmp_path / "agent" / tr._LOCK_NAME)],
                             capture_output=True, text=True).stdout.strip()
        assert out == "busy", "다른 프로세스는 잠금을 얻지 못해 기동 정리를 건너뛴다"
    finally:
        a.close()


def test_invalid_begin_does_not_evict_owner(wired):
    """형식·상한 위반은 퇴거 **전에** 거절한다 — 잘못된 요청이 살아 있는 창을 닫으면 안 된다."""
    async def go():
        reg = SessionRegistry()
        old = WS("E1")
        t_old = start(old, reg)
        old.put(MT.USER_MESSAGE, {"prompt": "hi"})
        await until(lambda: old.of(MT.AGENT_COMPLETE))
        new = WS("E1")
        t_new = start(new, reg)
        new.put(MT.SDK_TRANSCRIPT_RESTORE_BEGIN, {"id": "rs-x", "session_id": SID,
                                                  "total_bytes": 10 ** 9, "total_lines": 1})
        await until(lambda: new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT))
        assert new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[0]["reason"] == "too_large"
        assert old.closed == [], "옛 연결을 닫지 않는다"
        for ws, t in ((old, t_old), (new, t_new)):
            ws.inbox.put_nowait(None)
            await asyncio.wait_for(t, 5)
    asyncio.run(go())


def test_bad_line_in_chunk_answers_invalid_and_connection_survives(wired):
    async def go():
        reg = SessionRegistry()
        ws = WS()
        task = start(ws, reg)
        bad = '{"type":"user","t":"\ud800"}'
        ws.put(MT.SDK_TRANSCRIPT_RESTORE_BEGIN, {"id": "rs-b", "session_id": SID,
                                                 "total_bytes": 100, "total_lines": 1})
        ws.put(MT.SDK_TRANSCRIPT_RESTORE_CHUNK, {"id": "rs-b", "seq": 0, "lines": [bad]})
        await until(lambda: ws.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT))
        assert ws.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[0]["reason"] == "invalid"
        ws.put(MT.PING, {})
        await until(lambda: ws.of(MT.PONG))
        assert not task.done(), "수신 루프가 살아 있어야 한다"
        ws.inbox.put_nowait(None)
        await asyncio.wait_for(task, 5)
    asyncio.run(go())


def test_stale_end_does_not_drop_current_upload(wired):
    proj = wired

    async def go():
        reg = SessionRegistry()
        ws = WS()
        task = start(ws, reg)
        lines = [L(1), L(2)]
        data = body(lines)
        ws.put(MT.SDK_TRANSCRIPT_RESTORE_BEGIN, {"id": "rs-new", "session_id": SID,
                                                 "total_bytes": len(data), "total_lines": 2})
        ws.put(MT.SDK_TRANSCRIPT_RESTORE_CHUNK, {"id": "rs-new", "seq": 0, "lines": lines})
        ws.put(MT.SDK_TRANSCRIPT_RESTORE_END, {"id": "rs-old", "chunks": 9})
        ws.put(MT.SDK_TRANSCRIPT_RESTORE_END, {"id": "rs-new", "chunks": 1})
        await until(lambda: ws.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT))
        assert ws.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT) == [
            {"id": "rs-new", "ok": True, "resume_session_id": SID, "size": len(data), "reason": ""}]
        ws.inbox.put_nowait(None)
        await asyncio.wait_for(task, 5)
    asyncio.run(go())


def test_session_reset_during_upload_answers_interrupted(wired):
    proj = wired

    async def go():
        reg = SessionRegistry()
        ws = WS()
        task = start(ws, reg)
        ws.put(MT.SDK_TRANSCRIPT_RESTORE_BEGIN, {"id": "rs-r", "session_id": SID,
                                                 "total_bytes": 100, "total_lines": 2})
        ws.put(MT.SDK_TRANSCRIPT_RESTORE_CHUNK, {"id": "rs-r", "seq": 0, "lines": [L(1)]})
        await asyncio.sleep(0.1)
        ws.put(MT.SESSION_RESET, {})
        await until(lambda: ws.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT))
        assert ws.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[0]["reason"] == "interrupted"
        assert not [n for n in os.listdir(proj) if n.endswith(".part")]
        ws.inbox.put_nowait(None)
        await asyncio.wait_for(task, 5)
    asyncio.run(go())


class StuckWS(WS):
    """닫아도 끝나지 않는 옛 연결(half-open — 닫기 응답이 오지 않는다)."""
    async def close(self, code=1000, reason=""):
        self.closed.append(code)


class SlowCancelOrch(Orch):
    """취소돼도 정리에 시간이 걸리는 실행(SDK aclose 흉내) — 퇴거 대기가 길어진다."""
    async def run(self, session, prompt, steer=None):
        session.note_sdk_session(SID)
        (Orch.proj / f"{SID}.jsonl").write_text(L(1) + "\n")
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            end = asyncio.get_running_loop().time() + 1.0
            while (left := end - asyncio.get_running_loop().time()) > 0:
                try:
                    await asyncio.sleep(left)
                except asyncio.CancelledError:
                    pass
            raise


def test_half_open_old_connection_is_evicted_without_waiting_for_close_handshake(wired):
    """닫기 응답이 오지 않는 옛 연결도 곧바로 정리돼야 한다 — 기다리면 복원이 busy로 실패한다."""
    async def go():
        reg = SessionRegistry()
        old = StuckWS("E1")
        t_old = start(old, reg)
        old.put(MT.USER_MESSAGE, {"prompt": "hi"})
        await until(lambda: old.of(MT.AGENT_COMPLETE))
        new = WS("E1")
        t_new = start(new, reg)
        restore_msgs(new, "rs-h", [L(1)])
        await until(lambda: new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT), timeout=1.5)
        assert new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[0]["ok"] is True
        await asyncio.wait_for(t_old, 2)
        assert t_old.exception() is None, "퇴거로 끝난 핸들러는 취소를 전파하지 않는다"
        new.inbox.put_nowait(None)
        await asyncio.wait_for(t_new, 5)
    asyncio.run(go())


def test_receive_loop_keeps_serving_during_eviction_wait(wired, monkeypatch):
    """퇴거 대기(옛 연결의 정리) 동안에도 ping에 답한다 — 막히면 클라가 연결을 죽은 것으로 본다."""
    monkeypatch.setattr(handler, "Orchestrator", SlowCancelOrch)

    async def go():
        reg = SessionRegistry()
        old = WS("E1")
        t_old = start(old, reg)
        old.put(MT.USER_MESSAGE, {"prompt": "hi"})
        await until(lambda: reg.owner_of(SID) is not None)
        new = WS("E1")
        t_new = start(new, reg)
        restore_msgs(new, "rs-w", [L(1)])
        await until(lambda: old.closed)
        t0 = time.monotonic()
        new.put(MT.PING, {})
        await until(lambda: new.of(MT.PONG), timeout=1.0)
        assert time.monotonic() - t0 < 0.5
        assert not new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT), "전제: 아직 퇴거를 기다리는 중"
        await until(lambda: new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT), timeout=5)
        assert new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[0]["ok"] is True
        await asyncio.wait_for(t_old, 5)
        new.inbox.put_nowait(None)
        await asyncio.wait_for(t_new, 5)
    asyncio.run(go())


def test_result_errors_array_is_classified_as_resume_not_found():
    """CLI는 resume 실패 원문을 `result`가 아니라 `errors`에 싣는다 — 읽지 않으면 agent_error로 나가고
    resume 대상이 남아 이후 모든 메시지가 같은 실패를 되풀이한다."""
    from deepassist.orchestrator import Orchestrator
    from deepassist.ws.session import Session

    class B:
        def __init__(self): self.sent = []
        async def send(self, t, p): self.sent.append((t, p))
    b = B()
    s = Session.__new__(Session)
    Session.__init__(s, bridge=b)
    s.sdk_session_id = SID
    msg = type("ResultMessage", (), {})()
    for k, v in dict(subtype="error_during_execution", result="", is_error=True, usage={}, num_turns=0,
                     errors=[f"No conversation found with session ID: {SID}"]).items():
        setattr(msg, k, v)
    asyncio.run(Orchestrator()._translate(s, msg))
    err = [p for t, p in b.sent if t == MT.ERROR][0]
    assert err["code"] == "resume_not_found"
    assert s.sdk_session_id is None


def test_evict_close_code_pairs_with_client():
    """4409는 클라 ws-client.ts `EVICTED_CLOSE_CODE`와 한 세트 — 서버 쪽 드리프트도 잡는다."""
    import pathlib, re
    src = (pathlib.Path(__file__).resolve().parents[1]
           / "deepassist-vscode" / "src" / "connection" / "ws-client.ts").read_text()
    m = re.search(r"EVICTED_CLOSE_CODE\s*=\s*(\d+)", src)
    assert m and int(m.group(1)) == EVICT_CLOSE_CODE


# ── 전체 검증(2026-10-11)이 찾은 결함 ──

def test_session_id_with_trailing_newline_is_invalid(proj):
    with pytest.raises(tr.RestoreError) as e:
        tr.validate_begin(SID + "\n", 10, 1)
    assert e.value.reason == "invalid"


def test_newer_restore_of_same_session_evicts_the_older_waiting_one():
    """같은 세션을 복원하려는 연결이 둘이면 나중 것이 이긴다 — 둘 다 옛 연결의 퇴거를 기다리다 함께 진행하면
    나중 쪽이 `exists`로 졌다(살아 있는 연결이 10번 중 6번 짐)."""
    async def go():
        reg = SessionRegistry()
        closed = []
        reg.attach("c0", lambda: closed.append("c0"), "E1")
        reg.attach("c1", lambda: closed.append("c1"), "E1")
        reg.attach("c2", lambda: closed.append("c2"), "E1")
        reg.claim(SID, "c0")
        t1 = asyncio.create_task(reg.evict(SID, "c1", 2.0))
        await asyncio.sleep(0.05)
        t2 = asyncio.create_task(reg.evict(SID, "c2", 2.0))
        await asyncio.sleep(0.05)
        assert "c1" in closed, "먼저 기다리던 복원도 닫는다"
        reg.detach("c0")
        reg.detach("c1")
        assert await t2 == ""
        assert await t1 == "busy"
        reg.claim(SID, "c2")
        assert reg.owner_of(SID) == "c2"
    asyncio.run(go())


def test_pending_reservation_is_released_on_failure_and_detach():
    async def go():
        reg = SessionRegistry()
        reg.attach("c1", lambda: None, "E1")
        assert await reg.evict(SID, "c1", 1.0) == ""
        reg.release_pending(SID, "c1")
        reg.attach("c2", lambda: None, "E1")
        assert await reg.evict(SID, "c2", 1.0) == "", "풀린 예약은 다음 요청을 막지 않는다"
        reg.detach("c2")
        assert reg._pending == {}
    asyncio.run(go())


def test_abort_after_success_undoes_the_restore(wired):
    """클라가 결과를 기다리다 포기했다 — 서버가 이미 복원했으면 되돌린다. 안 그러면 "새 대화"라고 알린 뒤의
    메시지가 클라가 버린 맥락을 이어간다."""
    async def go():
        reg = SessionRegistry()
        ws = WS()
        task = start(ws, reg)
        restore_msgs(ws, "rs-a", [L(1), L(2)], partial=True)
        await until(lambda: ws.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT))
        ws.put(MT.SDK_TRANSCRIPT_RESTORE_ABORT, {"id": "rs-a"})
        ws.put(MT.USER_MESSAGE, {"prompt": "새 대화"})
        await until(lambda: ws.of(MT.AGENT_COMPLETE))
        assert Orch.seen_resume == [None], "버린 복원을 resume하면 안 된다"
        ws.inbox.put_nowait(None)
        await asyncio.wait_for(task, 5)
    asyncio.run(go())


def test_abort_during_eviction_wait_stops_the_job(wired, monkeypatch):
    monkeypatch.setattr(handler, "Orchestrator", SlowCancelOrch)

    async def go():
        reg = SessionRegistry()
        old = WS("E1")
        t_old = start(old, reg)
        old.put(MT.USER_MESSAGE, {"prompt": "hi"})
        await until(lambda: reg.owner_of(SID) is not None)
        new = WS("E1")
        t_new = start(new, reg)
        restore_msgs(new, "rs-b", [L(1)])
        await until(lambda: old.closed)
        new.put(MT.SDK_TRANSCRIPT_RESTORE_ABORT, {"id": "rs-b"})
        await until(lambda: new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT), timeout=3)
        assert new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[0]["reason"] == "aborted"
        await asyncio.wait_for(t_old, 5)
        new.inbox.put_nowait(None)
        await asyncio.wait_for(t_new, 5)
    asyncio.run(go())


def test_errors_array_does_not_reclassify_generic_failures():
    """`errors`의 "404"·"401"을 표 전체에 대면 도구 오류가 모델·인증 실패로 오분류된다."""
    from deepassist.orchestrator import Orchestrator
    from deepassist.ws.session import Session

    class B:
        def __init__(self): self.sent = []
        async def send(self, t, p): self.sent.append((t, p))
    b = B()
    s = Session.__new__(Session)
    Session.__init__(s, bridge=b)
    s.sdk_session_id = SID
    msg = type("ResultMessage", (), {})()
    for k, v in dict(subtype="error_during_execution", result="", is_error=True, usage={}, num_turns=0,
                     errors=["Request failed with status 404 (tool)"]).items():
        setattr(msg, k, v)
    asyncio.run(Orchestrator()._translate(s, msg))
    err = [p for t, p in b.sent if t == MT.ERROR][0]
    assert err["code"] == "agent_error"
    assert "404" in err["message"], "원문은 detail에 남긴다"
    assert s.sdk_session_id == SID


def test_restore_frames_fit_ws_max_size():
    assert config._fit_restore_frames(512 * 1024, 4 * 1024 * 1024, 16 * 1024 * 1024) == (512 * 1024, 4 * 1024 * 1024)
    c, m = config._fit_restore_frames(8 * 1024 * 1024, 9 * 1024 * 1024, 16 * 1024 * 1024)
    assert 2 * max(c, m) + 64 * 1024 <= 16 * 1024 * 1024, "넘으면 1009로 닫히고 재접속마다 같은 복원이 반복된다"


def test_failed_restore_releases_its_reservation(wired):
    """복원이 실패하면 그 연결의 예약을 푼다 — 남기면 다음 복원이 실패한 연결까지 4409로 닫는다."""
    async def go():
        reg = SessionRegistry()
        a = WS("E1")
        ta = start(a, reg)
        a.put(MT.SDK_TRANSCRIPT_RESTORE_BEGIN, {"id": "rs-f", "session_id": SID, "total_bytes": 100, "total_lines": 1})
        a.put(MT.SDK_TRANSCRIPT_RESTORE_CHUNK, {"id": "rs-f", "seq": 0, "lines": ["not json"]})
        await until(lambda: a.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT))
        assert a.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[0]["reason"] == "invalid"
        b = WS("E1")
        tb = start(b, reg)
        restore_msgs(b, "rs-g", [L(1)])
        await until(lambda: b.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT))
        assert b.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[0]["ok"] is True
        assert a.closed == [], "실패한 복원의 예약이 남아 그 연결을 닫았다"
        for ws, t in ((a, ta), (b, tb)):
            ws.inbox.put_nowait(None)
            await asyncio.wait_for(t, 5)
    asyncio.run(go())


def test_startup_always_takes_lock_and_sweeps_only_when_held_and_restore_on(tmp_path, monkeypatch):
    """기동 배선 — 노브·SDK와 무관하게 잠금을 쥐고, 정리는 잠금을 쥐고 복원이 켜졌을 때만. 복원을 끈 인스턴스가
    잠금을 쥐지 않으면 복원을 켠 인스턴스의 정리가 그쪽의 살아 있는 기록을 지웠다."""
    monkeypatch.setattr(config, "AGENT_CWD", str(tmp_path / "agent"))
    monkeypatch.setattr(config, "INSTANCE_LOCK_WAIT", 0)
    swept = []
    monkeypatch.setattr(tr, "sweep_orphans", lambda age: swept.append(age) or 0)

    def run(sync, restore, available):
        monkeypatch.setattr(config, "TRANSCRIPT_SYNC", sync)
        monkeypatch.setattr(config, "TRANSCRIPT_RESTORE", restore)
        monkeypatch.setattr(tr, "restore_available", lambda: available)
        lock = asyncio.run(tr.prepare_at_startup("x"))
        held = lock is not None
        if lock:
            lock.close()
        return held

    assert run(False, False, False) is True, "복원을 꺼도 잠금은 쥔다"
    assert swept == []
    assert run(True, True, False) is True
    assert swept == [], "SDK가 하한 미만이면 정리하지 않는다"
    assert run(True, True, True) is True
    assert swept == [0], "잠금을 쥐면 나이 조건 없이 정리한다"
    other = tr.acquire_instance_lock()
    try:
        assert run(True, True, True) is False
    finally:
        other.close()
    assert swept == [0], "잠금을 못 얻으면 남의 기록을 지울 수 있다 — 정리하지 않는다"


# ── 정리 제한 시간을 넘긴 연결(2026-12-08) — 등록부는 CLI가 끝날 때까지 그 세션 id를 놓지 않는다 ──

class StuckOrch(Orch):
    """취소를 받고도 끝나지 않는 CLI 흉내 — `go`가 울리면 종료하면서 기록에 한 줄을 더 쓴다(CLI 종료 시 메타데이터)."""
    go: asyncio.Event | None = None

    async def run(self, session, prompt, steer=None):
        session.note_sdk_session(SID)
        (Orch.proj / f"{SID}.jsonl").open("a").write(L(100) + "\n")
        (Orch.proj / SID).mkdir(exist_ok=True)
        await session.bridge.send(MT.AGENT_TEXT, {"text": "작업 중"})
        while True:
            try:
                await StuckOrch.go.wait()
                break
            except asyncio.CancelledError:
                continue
        (Orch.proj / f"{SID}.jsonl").open("a").write(L(101) + "\n")


def _released(go):
    """실패해도 흉내 CLI를 풀어 준다 — 취소를 삼키는 태스크가 남으면 `asyncio.run`의 정리가 끝나지 않는다."""
    async def wrapped():
        try:
            await go()
        finally:
            if StuckOrch.go is not None:
                StuckOrch.go.set()
            await asyncio.sleep(0.05)
    return wrapped()


@pytest.fixture
def stuck(wired, monkeypatch):
    monkeypatch.setattr(handler, "Orchestrator", StuckOrch)
    monkeypatch.setattr(handler, "_RUN_TASK_CLEANUP_SECONDS", 0.2)
    return wired


def test_unsettled_connection_reclaims_its_files_once_cli_ends(stuck):
    """정리 제한 시간 안에 CLI가 끝나지 않으면 회수를 보류했고, 그 뒤 CLI가 끝나도 아무도 회수하지 않았다 — 기록 · 스풀이 재기동까지 남았다."""
    proj = stuck

    async def go():
        StuckOrch.go = asyncio.Event()
        reg = SessionRegistry()
        ws = WS()
        task = start(ws, reg)
        ws.put(MT.USER_MESSAGE, {"prompt": "hi"})
        await until(lambda: (proj / SID).exists())
        ws.inbox.put_nowait(None)
        await asyncio.wait_for(task, 5)
        assert (proj / f"{SID}.jsonl").exists(), "CLI가 살아 있는 동안은 지우지 않는다"
        assert reg.owner_of(SID) is not None, "CLI가 살아 있는 동안은 등록부가 그 세션 id를 놓지 않는다"
        StuckOrch.go.set()
        await until(lambda: not (proj / f"{SID}.jsonl").exists() and not (proj / SID).exists())
        assert reg.owner_of(SID) is None, "회수 뒤에 등록부가 놓는다"
    asyncio.run(_released(go))


def test_restore_waits_for_unsettled_old_connection_instead_of_failing_exists(stuck):
    """옛 연결의 CLI가 정리 제한 시간을 넘기면 등록부가 먼저 풀려, 새 연결의 복원이 기다리지 않고 옛 기록에 부딪혀 `exists`로 거절됐다."""
    proj = stuck

    async def go():
        StuckOrch.go = asyncio.Event()
        reg = SessionRegistry()
        old = WS("E1")
        t_old = start(old, reg)
        old.put(MT.USER_MESSAGE, {"prompt": "hi"})
        await until(lambda: (proj / SID).exists())
        old.inbox.put_nowait(None)
        await asyncio.wait_for(t_old, 5)
        new = WS("E1")
        t_new = start(new, reg)
        restore_msgs(new, "rs-s", [L(1), L(2)])
        await asyncio.sleep(0.3)
        assert not new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT), "옛 CLI가 끝나기 전에 답하지 않는다(퇴거 대기)"
        StuckOrch.go.set()
        await until(lambda: new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT), timeout=5)
        res = new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[0]
        assert res["ok"], res
        assert (proj / f"{SID}.jsonl").read_bytes() == body([L(1), L(2)]), "새 작업 사본에 옛 CLI의 기록이 섞이면 안 된다"
        assert not (proj / SID).exists(), "옛 연결의 스풀은 회수된다"
        new.inbox.put_nowait(None)
        await asyncio.wait_for(t_new, 5)
    asyncio.run(_released(go))


def test_restore_is_busy_not_exists_while_old_cli_outlives_evict_timeout(stuck, monkeypatch):
    """옛 CLI가 퇴거 대기보다도 오래 살면 `busy`(다시 시도하면 된다) — 옛 기록은 건드리지 않는다."""
    proj = stuck
    monkeypatch.setattr(config, "TRANSCRIPT_EVICT_TIMEOUT", 0.3)

    async def go():
        StuckOrch.go = asyncio.Event()
        reg = SessionRegistry()
        old = WS("E1")
        t_old = start(old, reg)
        old.put(MT.USER_MESSAGE, {"prompt": "hi"})
        await until(lambda: (proj / SID).exists())
        old.inbox.put_nowait(None)
        await asyncio.wait_for(t_old, 5)
        new = WS("E1")
        t_new = start(new, reg)
        restore_msgs(new, "rs-b", [L(1)])
        await until(lambda: new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT), timeout=5)
        assert new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[0]["reason"] == "busy"
        assert (proj / f"{SID}.jsonl").exists()
        StuckOrch.go.set()
        await until(lambda: not (proj / f"{SID}.jsonl").exists())
        restore_msgs(new, "rs-b2", [L(1)])
        await until(lambda: len(new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)) == 2, timeout=5)
        assert new.of(MT.SDK_TRANSCRIPT_RESTORE_RESULT)[1]["ok"], "옛 CLI가 끝나면 다시 시도한 복원은 성공한다"
        new.inbox.put_nowait(None)
        await asyncio.wait_for(t_new, 5)
    asyncio.run(_released(go))
