"""서버 부하 게이지 — 증감 짝과 health 배선.

## 왜 테스트인가

이 게이지의 목적은 **"몇 명까지 초대해도 되는가"에 답할 근거**를 만드는 것이다. 그런데
게이지가 틀린 값을 보여주면 없느니만 못하다 — 0으로 보여서 더 불러들이거나, 안 내려가서
멀쩡한 서버를 포화로 오판하게 만든다. 특히 **감소가 빠지는 쪽**이 위험하다: 늘어나기만
하는 카운터는 며칠 뒤에야 이상해 보이고, 그때는 원인이 될 접속이 이미 사라진 뒤다.

그래서 여기서 고정하는 것은 값의 정확성이 아니라 **증감의 짝**이다.
"""

from __future__ import annotations

import logging
from pathlib import Path

from deepassist.serverload import ServerLoad

_ROOT = Path(__file__).resolve().parent.parent


# ── 게이지 자체 ───────────────────────────────────────────────────────────────

def test_sessions_and_turns_are_counted_and_released():
    load = ServerLoad()
    assert load.snapshot()["sessions"] == 0

    load.session_opened()
    load.session_opened()
    load.turn_started()
    snap = load.snapshot()
    assert (snap["sessions"], snap["turns_active"]) == (2, 1)

    load.turn_ended()
    load.session_closed()
    load.session_closed()
    snap = load.snapshot()
    assert (snap["sessions"], snap["turns_active"]) == (0, 0)


def test_peaks_survive_the_dip():
    """최고값은 내려가지 않는다 — health를 찌른 순간이 한가했을 뿐인 경우를 걸러야 한다."""
    load = ServerLoad()
    for _ in range(3):
        load.session_opened()
        load.turn_started()
    for _ in range(3):
        load.turn_ended()
        load.session_closed()

    snap = load.snapshot()
    assert (snap["sessions"], snap["turns_active"]) == (0, 0)
    assert (snap["sessions_peak"], snap["turns_peak"]) == (3, 3)
    assert snap["turns_total"] == 3


def test_underflow_is_clamped_but_logged(caplog):
    """짝이 안 맞으면 **0으로 접되 경고를 남긴다.**

    음수는 기장 버그다. 조용히 접으면 게이지가 그럴듯한 값을 계속 보여줘서 버그가 영영
    보이지 않는다 — 리포 최우선 원칙("오류를 삼켜 조용하게 만들지 말 것").
    """
    load = ServerLoad()
    with caplog.at_level(logging.WARNING, logger="deepassist.serverload"):
        load.session_closed()
    assert load.snapshot()["sessions"] == 0
    assert any("0 아래로" in r.getMessage() for r in caplog.records), \
        "짝이 안 맞는데 경고가 없다"


def test_snapshot_shape_is_stable():
    """health가 그대로 내보내는 형태 — 키를 지우면 대시보드/진단 절차가 조용히 깨진다."""
    assert set(ServerLoad().snapshot()) == {
        "sessions", "turns_active", "sessions_peak", "turns_peak",
        "turns_total", "uptime_seconds",
    }


# ── 배선 ─────────────────────────────────────────────────────────────────────
# ⚠ `deepassist.main`을 import하지 않는다. conftest의 fastapi 스텁은 `WebSocket`만 갖고
#   있어서 실제 fastapi가 없는 개발 환경에서는 import 자체가 죽는다. 여기서 확인할 것은
#   런타임 동작이 아니라 **배선이 제자리에 있는가**뿐이므로 소스를 읽어 대조한다.

def test_gauge_is_owned_by_app_state_not_a_module_global():
    """모듈 수준 가변 상태 금지(`deepassist/CLAUDE.md`) — 게이지는 app.state가 소유한다."""
    main = (_ROOT / "deepassist" / "main.py").read_text(encoding="utf-8")
    assert "app.state.load = ServerLoad()" in main
    assert '"load": app.state.load.snapshot()' in main, "health가 부하를 내보내지 않는다"

    src = (_ROOT / "deepassist" / "serverload.py").read_text(encoding="utf-8")
    assert "\n_LOAD = ServerLoad()" not in src and "\nLOAD = ServerLoad()" not in src


def test_handler_releases_what_it_takes():
    """핸들러의 증감이 **짝으로** 존재하는가. 한쪽만 남으면 게이지가 영영 어긋난다."""
    src = (_ROOT / "deepassist" / "ws" / "handler.py").read_text(encoding="utf-8")
    for taken, released in (("session_opened()", "session_closed()"),
                            ("turn_started()", "turn_ended()")):
        assert taken in src, f"{taken}가 없다"
        assert released in src, f"{taken}만 있고 {released}가 없다"

    finally_body = src.split("\n        finally:\n", 1)[1]
    assert "self.load.session_closed()" in finally_body.split("\n            # 세션 리소스")[0]

    assert "add_done_callback(lambda _t: self.load.turn_ended())" in src


def test_handler_does_not_fabricate_its_own_gauge():
    """핸들러가 게이지를 **받는다**. 스스로 만들면 세션마다 따로 세어 전부 1로 보인다."""
    src = (_ROOT / "deepassist" / "ws" / "handler.py").read_text(encoding="utf-8")
    assert ("def __init__(self, websocket: WebSocket, load: ServerLoad, access_log: RepeatSuppressor,\n"
            "                 registry: SessionRegistry, skills: SkillCatalog, startup: asyncio.Event | None = None,\n"
            "                 spawn_gate: SpawnGate | None = None, log_reclaimer: LogReclaimer | None = None):") in src
    assert "LogReclaimer()" not in src, "핸들러가 MCP 로그 회수기를 직접 만든다 — 연결마다 스레드가 생긴다"
    assert "SpawnGate()" not in src, "핸들러가 CLI 생성 게이트를 직접 만든다 — 연결마다 따로 차례를 세어 게이트가 없는 것과 같다"
    assert "asyncio.Event()" not in src, "핸들러가 기동 준비 신호를 직접 만든다 — 기동 정리를 기다리지 않게 된다"
    assert "SkillCatalog(" not in src, "핸들러가 스킬 카탈로그를 직접 생성한다 — 연결마다 따로 스캔하게 된다"
    assert "ServerLoad()" not in src, "핸들러가 게이지를 직접 생성한다"
    assert "SessionRegistry()" not in src, "핸들러가 세션 등록부를 직접 생성한다 — 연결마다 따로 세게 된다"
