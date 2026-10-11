"""내 스킬 동기화의 연결 배선 — `skills_sync` → 세션 사본 → `skills_sync_result` · 끊김 때 회수(handler · ws/skills_sync.py).

설계: docs/design/skills-ui.html §08 · §09 handler · S7 · S9 · S16.

고정하는 계약
  · 서버가 내 스킬을 받을 때만 `session_init.config.user_skills=true`와 `user_skill_limits`를 싣는다(아니면 false, 상한 없음).
  · `skills_sync`의 결과는 기본 + 내 스킬을 합친 카탈로그와 거부 사유다. 처리 중에 온 요청은 최신 하나만 처리한다.
  · 끊김 도중의 동기화는 **취소하지 않고 기다린 뒤** 세션 사본을 지운다 — 지운 디렉토리가 되살아나지 않는다(S7 ①).
  · 동기화가 정리 시간을 넘겨도 트랜스크립트 회수(`Session.release`)는 종전대로 돈다 — 스킬 쪽만 보류(S7 ②).
  · `skills_sync`는 복원을 끊지 않는다(S9). 광고하지 않은 연결의 `skills_sync`는 무시한다.

## 음성 대조 (2026-10-11)
  · 배선 전 handler(1단계 커밋 5c20bf5)는 `user_skills`를 언제나 false로 싣고 `skills_sync`를 버려 광고·결과 테스트가 실패한다.
  · finally에서 동기화 태스크를 `_cancel_once`로 취소하는 변이 → 끊김 도중 테스트에서 지운 디렉토리가 되살아나 실패.
  · `settled`를 하나로 묶는 변이(동기화 태스크도 실행 태스크로 셈) → 늦은 동기화 테스트에서 `release()`가 불리지 않아 실패.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time

import pytest

from deepassist import config
from deepassist import skills as sk
from deepassist.protocol import MessageType as MT
from deepassist.serverload import ServerLoad
from deepassist.skills import SkillCatalog
from deepassist.ws import handler
from deepassist.ws.access_log import RepeatSuppressor
from deepassist.ws.registry import SessionRegistry
from deepassist.ws.session import Session


def md(name, extra=""):
    return f"---\nname: {name}\ndescription: {name} 설명\n{extra}---\n본문 $ARGUMENTS\n"


class FakeWS:
    """대본대로 프레임을 내놓는 가짜 소켓. 대본 항목: dict(수신 프레임) 또는 async 함수(조건 대기)."""

    def __init__(self, script):
        self.headers = {"x-gtas-employee-no": "E1"}
        self.client = type("C", (), {"host": "10.0.0.9"})()
        self.sent: list[dict] = []
        self.script = list(script)

    async def accept(self):
        pass

    async def close(self, code=1000, reason=""):
        pass

    async def send_json(self, data):
        self.sent.append(json.loads(json.dumps(data)))

    async def receive_json(self):
        while self.script:
            item = self.script.pop(0)
            if callable(item):
                await item(self)
                continue
            return item
        raise handler.WebSocketDisconnect()

    def of(self, mtype):
        return [m["payload"] for m in self.sent if m["type"] == mtype]


def until(mtype, n=1, timeout=5.0):
    async def wait(ws):
        t0 = time.monotonic()
        while len(ws.of(mtype)) < n:
            assert time.monotonic() - t0 < timeout, f"{mtype} {n}개를 기다리다 시간 초과"
            await asyncio.sleep(0.01)
    return wait


def sleep(sec):
    async def s(_ws):
        await asyncio.sleep(sec)
    return s


def sync(seq, *items):
    return {"type": MT.SKILLS_SYNC, "payload": {"seq": seq, "skills": [{"name": n, "content": c} for n, c in items]}}


@pytest.fixture(autouse=True)
def no_identity_gate(monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_IDENTITY", False)


@pytest.fixture
def catalog(tmp_path):
    default = tmp_path / "default"
    (default / ".claude-plugin").mkdir(parents=True)
    (default / ".claude-plugin" / "plugin.json").write_text('{"name": "deepassist"}')
    (default / "skills" / "review").mkdir(parents=True)
    (default / "skills" / "review" / "SKILL.md").write_text(md("review"), encoding="utf-8")
    cat = SkillCatalog(str(default))
    cat.user_root = str(tmp_path / "ss")
    cat.user_limits = (4096, 3)
    return cat


def run(ws, cat):
    asyncio.run(handler.WSHandler(ws, ServerLoad(), RepeatSuppressor(), SessionRegistry(), cat).handle())
    return ws


def test_advertises_user_skills_and_limits(catalog):
    init = run(FakeWS([]), catalog).of(MT.SESSION_INIT)[0]
    assert init["config"]["user_skills"] is True
    assert init["config"]["user_skill_limits"] == {"max_bytes": 4096, "max_count": 3}
    catalog.user_root = None
    init = run(FakeWS([]), catalog).of(MT.SESSION_INIT)[0]
    assert init["config"]["user_skills"] is False and "user_skill_limits" not in init["config"]


def test_sync_result_merges_catalog_and_reports_rejections(catalog, tmp_path):
    seen = {}

    async def snap(_ws):
        seen["dirs"] = os.listdir(tmp_path / "ss")
    ws = run(FakeWS([sync(7, ("pr", md("pr")), ("fast", md("fast", "model: x\n"))),
                     until(MT.SKILLS_SYNC_RESULT), snap]), catalog)
    res = ws.of(MT.SKILLS_SYNC_RESULT)[0]
    assert res["seq"] == 7 and res["ok"] is True
    assert [(s["id"], s["source"]) for s in res["skills"]] == [("deepassist:review", "default"), ("mine:pr", "user")]
    assert res["errors"] == [{"name": "fast", "reason": "허용되지 않는 frontmatter 키: model"}]
    assert [d for d in seen["dirs"] if sk.SESSION_DIR_RE.match(d)] != []                 # 연결 중에는 사본이 있었다
    assert [d for d in os.listdir(tmp_path / "ss") if sk.SESSION_DIR_RE.match(d)] == []    # 끊긴 뒤 회수됐다


def test_only_latest_pending_request_is_processed(catalog, monkeypatch):
    started = threading.Event()
    real = sk.materialize

    def slow(*a, **k):
        started.set()
        time.sleep(0.2)
        return real(*a, **k)
    monkeypatch.setattr(sk, "materialize", slow)

    async def wait_started(_ws):
        while not started.is_set():
            await asyncio.sleep(0.01)
    # 1을 처리하는 동안 2·3이 온다 → 2는 3으로 덮인다(수신 루프는 기다리지 않는다)
    ws = run(FakeWS([sync(1, ("a", md("a"))), wait_started, sync(2, ("b", md("b"))), sync(3, ("c", md("c"))),
                     until(MT.SKILLS_SYNC_RESULT, 2)]), catalog)
    res = ws.of(MT.SKILLS_SYNC_RESULT)
    assert [r["seq"] for r in res] == [1, 3]
    assert [s["id"] for s in res[-1]["skills"]] == ["deepassist:review", "mine:c"]


def test_disconnect_mid_sync_waits_and_leaves_no_directory(catalog, tmp_path, monkeypatch):
    started = threading.Event()
    real = sk.materialize

    def slow(*a, **k):
        started.set()
        time.sleep(0.5)
        return real(*a, **k)
    monkeypatch.setattr(sk, "materialize", slow)

    async def wait_started(_ws):
        while not started.is_set():
            await asyncio.sleep(0.01)
    ws = run(FakeWS([sync(1, ("a", md("a"))), wait_started]), catalog)
    time.sleep(0.7)                                       # 스레드가 끝까지 쓴 뒤에도
    assert [d for d in os.listdir(tmp_path / "ss") if sk.SESSION_DIR_RE.match(d)] == []
    assert ws.of(MT.SKILLS_SYNC_RESULT) == []             # 닫힌 연결에는 보내지 않는다


def test_slow_sync_does_not_hold_transcript_release(catalog, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(handler, "_RUN_TASK_CLEANUP_SECONDS", 0.2)
    gate = threading.Event()
    real = sk.materialize

    def stuck(*a, **k):
        gate.wait(5)
        return real(*a, **k)
    monkeypatch.setattr(sk, "materialize", stuck)
    released = []
    monkeypatch.setattr(Session, "release", lambda self: released.append(self.id))
    try:
        run(FakeWS([sync(1, ("a", md("a"))), sleep(0.05)]), catalog)
    finally:
        gate.set()
    assert len(released) == 1                             # 트랜스크립트 회수는 종전대로
    assert "세션 스킬 디렉토리 회수 보류" in caplog.text


def test_sync_does_not_stop_restore(catalog, monkeypatch):
    calls = []
    real = handler.WSHandler._restore_stop

    async def spy(self, session, job, reason):
        calls.append(reason)
        return await real(self, session, job, reason)
    monkeypatch.setattr(handler.WSHandler, "_restore_stop", spy)
    run(FakeWS([sync(1, ("a", md("a"))), until(MT.SKILLS_SYNC_RESULT)]), catalog)
    assert calls == []


def test_unadvertised_connection_ignores_sync(catalog, caplog):
    catalog.user_root = None
    ws = run(FakeWS([sync(1, ("a", md("a"))), sleep(0.1)]), catalog)
    assert ws.of(MT.SKILLS_SYNC_RESULT) == [] and "광고하지 않은 연결" in caplog.text


def test_disk_failure_keeps_previous_version_and_reports(catalog, monkeypatch):
    real = sk.materialize
    calls = []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(*a, **k)
    monkeypatch.setattr(sk, "materialize", flaky)
    ws = run(FakeWS([sync(1, ("a", md("a"))), until(MT.SKILLS_SYNC_RESULT),
                     sync(2, ("b", md("b"))), until(MT.SKILLS_SYNC_RESULT, 2)]), catalog)
    first, second = ws.of(MT.SKILLS_SYNC_RESULT)
    assert second["ok"] is False and second["errors"][0]["name"] == "*"
    assert [s["id"] for s in second["skills"]] == [s["id"] for s in first["skills"]]   # 직전 버전 그대로
