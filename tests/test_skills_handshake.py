"""기본 스킬 카탈로그의 핸드셰이크 배선 — `session_init.skills` · 접속마다 재스캔 · 핸드셰이크 비차단.

설계: docs/design/skills-ui.html §08(와이어) · §09 handler · S14.

고정하는 계약
  · `session_init`에 `skills`(항목 = id·name·description·argument_hint·source)와 `config.user_skills=false`가
    **추가**된다. 기존 필드(config.providers 등)는 그대로다 — 구 클라는 모르는 필드를 무시한다.
  · 기능이 꺼져 있어도 `skills: []`로 키는 언제나 있다(키의 부재 = 구 서버, 클라의 칩 판정 근거).
  · 운영자가 폴더에 스킬을 넣으면 재기동 없이 **다음 접속**에 보인다.
  · 재스캔이 늦거나 예외를 내도 `session_init`은 나간다(직전 목록으로).
  · 신원 게이트에 걸린 접속은 재스캔하지 않는다(세션·스캔 어느 것도 만들지 않는다).

## 음성 대조 (배선 전 handler로 돌려 실패를 확인했다, 2026-10-11)
  · 배선 전에는 WSHandler가 카탈로그를 받지 않아 생성부터 TypeError — 키·재스캔·비차단 테스트가 모두 실패한다.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest

from deepassist import client_dist, config
from deepassist.protocol import MessageType as MT
from deepassist.serverload import ServerLoad
from deepassist.skills import SkillCatalog
from deepassist.ws import handler
from deepassist.ws.access_log import RepeatSuppressor
from deepassist.ws.registry import SessionRegistry

GOOD = "---\nname: {n}\ndescription: {n} 설명\nargument-hint: [x]\ndisable-model-invocation: true\n---\n본문\n"


class FakeWS:
    def __init__(self, headers=None):
        self.headers = {"x-gtas-employee-no": "E1"} if headers is None else headers
        self.client = type("C", (), {"host": "10.0.0.9"})()
        self.sent: list[dict] = []

    async def accept(self):
        pass

    async def close(self, code=1000, reason=""):
        self.closed = code

    async def send_json(self, data):
        self.sent.append(json.loads(json.dumps(data)))
        if data["type"] == MT.SESSION_INIT:
            self.init_at = time.monotonic()

    async def receive_json(self):
        raise handler.WebSocketDisconnect()           # session_init 직후 끊는다

    def init(self) -> dict | None:
        msgs = [m["payload"] for m in self.sent if m["type"] == MT.SESSION_INIT]
        return msgs[0] if msgs else None


def make_plugin(tmp_path, *names):
    (tmp_path / ".claude-plugin").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".claude-plugin" / "plugin.json").write_text('{"name": "deepassist"}')
    for n in names:
        d = tmp_path / "skills" / n
        d.mkdir(parents=True, exist_ok=True)
        (d / "SKILL.md").write_text(GOOD.format(n=n), encoding="utf-8")
    return tmp_path


def connect(catalog, headers=None) -> FakeWS:
    ws = FakeWS(headers)
    asyncio.run(handler.WSHandler(ws, ServerLoad(), RepeatSuppressor(), SessionRegistry(), catalog).handle())
    return ws


@pytest.fixture(autouse=True)
def no_identity_gate(monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_IDENTITY", False)


def test_session_init_carries_skills_and_keeps_existing_fields(tmp_path):
    cat = SkillCatalog(str(make_plugin(tmp_path, "review")))
    init = connect(cat).init()
    assert init["skills"] == [{"id": "deepassist:review", "name": "review", "description": "review 설명",
                               "argument_hint": "[x]", "source": "default"}]
    assert init["config"]["user_skills"] is False
    for key in ("model", "permission_mode", "providers", "default_provider"):
        assert key in init["config"]                    # 기존 필드는 그대로


def test_disabled_catalog_still_sends_empty_key(tmp_path):
    init = connect(SkillCatalog(str(make_plugin(tmp_path, "review")), enabled=False)).init()
    assert init["skills"] == []


def test_operator_added_skill_appears_on_next_connection(tmp_path):
    root = make_plugin(tmp_path, "review")
    cat = SkillCatalog(str(root))
    assert [s["id"] for s in connect(cat).init()["skills"]] == ["deepassist:review"]
    make_plugin(root, "added")                          # 운영자가 폴더에 넣는다 — 재기동 없음
    assert [s["id"] for s in connect(cat).init()["skills"]] == ["deepassist:added", "deepassist:review"]


class SlowCatalog(SkillCatalog):
    def __init__(self, path, delay):
        super().__init__(path)
        self.delay = delay
        self.calls = 0
        self.release = threading.Event()

    def refresh(self):
        self.calls += 1
        self.release.wait(self.delay)
        return super().refresh()


def test_slow_rescan_does_not_hold_the_handshake(tmp_path, monkeypatch):
    monkeypatch.setattr(client_dist, "MANIFEST_READ_TIMEOUT", 0.2)
    root = make_plugin(tmp_path, "review")
    cat = SlowCatalog(str(root), delay=5.0)
    SkillCatalog.refresh(cat)                           # 직전 캐시가 있는 상태
    t0 = time.monotonic()
    threading.Timer(1.0, cat.release.set).start()      # 매달린 스레드를 1초 뒤 풀어 준다(asyncio.run 종료 대기용)
    ws = connect(cat)
    init, elapsed = ws.init(), ws.init_at - t0          # ⚠ 핸드셰이크 시각으로 잰다 — asyncio.run은 종료 때
                                                        #   기본 스레드 풀을 기다린다(실서버 루프는 닫히지 않는다)
    assert init is not None and elapsed < 0.8
    assert [s["id"] for s in init["skills"]] == ["deepassist:review"]


def test_rescan_exception_does_not_break_handshake(tmp_path, caplog):
    class Boom(SkillCatalog):
        def refresh(self):
            raise RuntimeError("disk")
    init = connect(Boom(str(make_plugin(tmp_path, "review")))).init()
    assert init is not None and init["skills"] == []
    assert "기본 스킬 폴더 재스캔 실패" in caplog.text


def test_rejected_connection_does_not_rescan(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_IDENTITY", True)
    cat = SlowCatalog(str(make_plugin(tmp_path, "review")), delay=0)
    ws = connect(cat, headers={})                       # 사번 없음 → 거절
    assert ws.init() is None and cat.calls == 0


# ── 기동 경로(`skills.build_catalog` — main.lifespan이 부른다) ──

def test_startup_disables_when_sdk_lacks_plugins(tmp_path, monkeypatch, caplog):
    from deepassist import skills
    monkeypatch.setattr(config, "SKILLS_DIR", str(make_plugin(tmp_path, "review")))
    monkeypatch.setattr(skills, "sdk_supports_plugins", lambda: False)
    cat = asyncio.run(skills.build_catalog())
    assert cat.enabled is False and cat.snapshot() == () and cat.health()["plugins_supported"] is False
    assert "plugins 옵션이 없다" in caplog.text           # 매 턴 TypeError 대신 기동 때 한 번 크게


def test_startup_enables_with_plugins_and_respects_empty_skills_option(tmp_path, monkeypatch):
    from deepassist import skills
    monkeypatch.setattr(config, "SKILLS_DIR", str(make_plugin(tmp_path, "review")))
    monkeypatch.setattr(skills, "sdk_supports_plugins", lambda: True)
    cat = asyncio.run(skills.build_catalog())
    assert cat.enabled and [m.id for m in cat.snapshot()] == ["deepassist:review"]
    monkeypatch.setattr(config, "SKILLS", "")                # DEEPASSIST_SKILLS= → 스킬 기능 끔
    assert asyncio.run(skills.build_catalog()).snapshot() == ()
