"""접속 게이트 — 사번이 없는 접속은 accept 후 error(identity_required)+close(4401)로 거절한다.

## 왜 테스트인가

2026-09-28 결정: 사번이 있는 사용자만 접속한다. 게이트는 **핸드셰이크 맨 앞**에 있어서 여기가
틀리면 (a) 모두 잠기거나 (b) 아무도 안 잠기거나 (c) 거절당한 클라가 이유를 못 받고 재연결을
돈다. 셋 다 로그로는 늦게 보인다. 고정하는 것:

1. 기준은 **사번 유무 하나** — 이름·부서·조회 실패로는 거절하지 않는다(실제 사원의 조회 실패가
   장애가 되면 안 된다).
2. 거절 순서 = `error` 프레임 → `close(4401)`. 프레임이 이유를, 코드가 "재연결하지 말라"를 나른다.
3. 거절된 접속은 `session_init`을 받지 않고 부하 게이지에 세이지 않는다.
4. close 코드 4401은 **클라 `ws-client.ts`와 한 세트** — 소스를 읽어 대조한다.
5. 노브 `DEEPASSIST_REQUIRE_IDENTITY=0`이면 종전대로 받는다.
"""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path

from deepassist.skills import SkillCatalog
from deepassist import config
from deepassist.serverload import ServerLoad
from deepassist.ws import handler
from deepassist.ws.access_log import RepeatSuppressor
from deepassist.ws.registry import SessionRegistry

_ROOT = Path(__file__).resolve().parent.parent


# ── 판정 ─────────────────────────────────────────────────────────────────────

def test_rejects_only_when_emp_no_is_missing():
    assert handler.identity_rejection({"emp_no": "12345"}) is None
    # 조회 실패·이름 없음은 거절 사유가 아니다.
    assert handler.identity_rejection({"emp_no": "12345", "status": "lookup-failed",
                                       "detail": "timeout"}) is None
    assert handler.identity_rejection({}) is not None
    assert handler.identity_rejection({"name": "홍길동"}) is not None


def test_rejection_message_tells_the_next_step_apart():
    """구버전 확장(헤더 없음)과 계정명 미확인 PC(`no-account`)는 조치가 다르다."""
    old_ext = handler.identity_rejection({})
    no_acct = handler.identity_rejection({"status": "no-account"})
    assert "업데이트" in old_ext
    assert "계정" in no_acct
    assert old_ext != no_acct


def test_knob_off_admits_everyone():
    assert handler.identity_rejection({}, required=False) is None


# ── 핸드셰이크 배선 ───────────────────────────────────────────────────────────

class _FakeWS:
    def __init__(self, headers: dict):
        self.headers = headers
        self.client = type("C", (), {"host": "10.0.0.9"})()
        self.accepted = False
        self.sent: list[dict] = []
        self.closed: list[tuple] = []

    async def accept(self):
        self.accepted = True

    async def send_json(self, data):
        self.sent.append(data)

    async def close(self, code=1000, reason=""):
        self.closed.append((code, reason))

    async def receive_json(self):
        raise AssertionError("거절된 접속에서 수신 루프에 들어가면 안 된다")


def test_unidentified_connection_is_rejected_after_accept(monkeypatch, caplog):
    monkeypatch.setattr(config, "REQUIRE_IDENTITY", True)
    caplog.set_level(logging.INFO, logger="deepassist.ws.access")
    ws = _FakeWS({})
    load = ServerLoad()
    asyncio.run(handler.WSHandler(ws, load, RepeatSuppressor(), SessionRegistry(), SkillCatalog("")).handle())

    assert ws.accepted, "accept 전 403이 아니라 accept 후 거절이어야 클라가 이유를 받는다"
    assert [m["type"] for m in ws.sent] == ["error"], "session_init 없이 error 프레임 하나"
    assert ws.sent[0]["payload"]["code"] == handler.IDENTITY_REQUIRED_ERROR_CODE
    assert "거부" in ws.sent[0]["payload"]["message"]
    assert ws.closed == [(handler.IDENTITY_REQUIRED_CLOSE_CODE, handler.IDENTITY_REQUIRED_ERROR_CODE)]
    assert load.snapshot()["sessions"] == 0, "거절된 접속은 부하 게이지에 세지 않는다"
    lines = [r.getMessage() for r in caplog.records if r.name == "deepassist.ws.access"]
    assert lines and lines[0].startswith("접속 거부 — 신원 미보고"), lines


def test_rejected_repeats_are_throttled_like_any_unreported_line(monkeypatch, caplog):
    monkeypatch.setattr(config, "REQUIRE_IDENTITY", True)
    caplog.set_level(logging.INFO, logger="deepassist.ws.access")
    suppressor = RepeatSuppressor()
    for _ in range(3):
        asyncio.run(handler.WSHandler(_FakeWS({}), ServerLoad(), suppressor, SessionRegistry(), SkillCatalog("")).handle())
    lines = [r for r in caplog.records if r.name == "deepassist.ws.access"]
    assert len(lines) == 1


def test_close_code_matches_the_client():
    """서버 4401 ↔ 클라 `IDENTITY_REQUIRED_CLOSE_CODE`. 한쪽만 바꾸면 클라가 거절을 실패로
    오인해 재연결을 3회 돌고, 거절 이유 대신 "연결 끊김"만 보인다."""
    src = (_ROOT / "deepassist-vscode" / "src" / "connection" / "ws-client.ts").read_text(encoding="utf-8")
    m = re.search(r"IDENTITY_REQUIRED_CLOSE_CODE\s*=\s*(\d+)", src)
    assert m, "클라에 IDENTITY_REQUIRED_CLOSE_CODE가 없다"
    assert int(m.group(1)) == handler.IDENTITY_REQUIRED_CLOSE_CODE
