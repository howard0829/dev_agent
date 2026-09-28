"""접속 로그의 반복 억제 — 신원 미보고 접속은 같은 출처에서 30분에 한 줄.

## 왜 테스트인가

신원을 보고하지 않는 클라가 재접속을 반복하면 누구인지도 모를 같은 줄이 로그를 도배해
다른 사용자의 접속 줄과 경고를 밀어냈다(2026-09-28). 여기서 고정하는 것은 셋이다:

1. **사번이 있는 접속은 억제되지 않는다** — 그 줄이 "누가 언제 붙었나"의 기록이다.
2. 신원 미보고 접속은 같은 출처에서 창 안의 반복이 **사라지되 세어진다** — 창이 지난 뒤 첫
   줄에 생략 횟수가 붙는다. 조용히 버리면 "얼마나 자주 오는가"라는 조치의 근거가 사라진다.
3. 출처가 다르면 서로 억제하지 않는다 — NAT 뒤의 여러 PC를 한 줄로 뭉개면 안 된다.

⚠ 억제는 **로그**에만 걸린다. 접속 자체는 종전대로 받는다(신원은 인증이 아니다).
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

from deepassist.ws.access_log import RepeatSuppressor
from deepassist.ws.handler import _log_identity_line, _read_identity


def _log_connection_identity(ws, session, suppressor):
    identity, peer = _read_identity(ws)
    session.identity = identity
    _log_identity_line(identity, peer, suppressor)


# ── 억제기 자체 ───────────────────────────────────────────────────────────────

class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def test_first_passes_then_repeats_are_counted_until_the_window_closes():
    clock = _Clock()
    s = RepeatSuppressor(interval=1800, clock=clock)
    assert s.admit("a") == (True, 0)
    clock.t += 60
    assert s.admit("a") == (False, 0)
    clock.t += 60
    assert s.admit("a") == (False, 0)
    clock.t += 1800                      # 창이 닫혔다 — 통과하면서 생략 횟수를 싣는다
    assert s.admit("a") == (True, 2)
    assert s.admit("a") == (False, 0)    # 새 창이 열렸다


def test_keys_do_not_suppress_each_other():
    s = RepeatSuppressor(interval=1800, clock=_Clock())
    assert s.admit("a") == (True, 0)
    assert s.admit("b") == (True, 0)
    assert s.admit("a") == (False, 0)


def test_stale_windows_are_evicted_but_a_closed_window_keeps_its_count_for_one_more_window():
    clock = _Clock()
    s = RepeatSuppressor(interval=100, clock=clock)
    s.admit("a"); s.admit("a")
    clock.t += 150                       # 닫힌 지 한 창이 안 지났다 — 횟수가 살아 있다
    s.admit("b")                         # 다른 키의 호출이 걷어내기를 유발한다
    assert "a" in s._windows
    assert s.admit("a") == (True, 1)
    s.admit("a")
    clock.t += 250                       # 닫힌 지 한 창이 더 지났다 — 걷어낸다
    s.admit("b")
    assert "a" not in s._windows
    assert s.admit("a") == (True, 0)     # 횟수도 함께 사라졌다(실을 줄이 없었다)


# ── 핸들러 배선 ───────────────────────────────────────────────────────────────

def _ws(headers: dict, host: str = "10.0.0.5"):
    return SimpleNamespace(headers=headers, client=SimpleNamespace(host=host))


def _session():
    return SimpleNamespace(identity=None)


def _lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "deepassist.ws.access"]


def test_reported_identity_is_logged_every_time(caplog):
    caplog.set_level(logging.INFO, logger="deepassist.ws.access")
    s = RepeatSuppressor(interval=1800, clock=_Clock())
    for _ in range(3):
        _log_connection_identity(_ws({"x-gtas-employee-no": "12345"}), _session(), s)
    assert len(_lines(caplog)) == 3
    assert all("12345" in ln for ln in _lines(caplog))


def test_unreported_identity_is_logged_once_per_window_with_the_skipped_count(caplog):
    caplog.set_level(logging.INFO, logger="deepassist.ws.access")
    clock = _Clock()
    s = RepeatSuppressor(interval=1800, clock=clock)
    for _ in range(4):
        sess = _session()
        _log_connection_identity(_ws({}), sess, s)
        assert sess.identity == {}, "억제돼도 세션의 신원 보관은 종전대로다"
        clock.t += 60
    assert len(_lines(caplog)) == 1
    assert "신원 미보고" in _lines(caplog)[0]
    clock.t += 1800
    _log_connection_identity(_ws({}), _session(), s)
    lines = _lines(caplog)
    assert len(lines) == 2
    assert "30분간 3회 더 접속" in lines[1], lines[1]


def test_unreported_identity_from_different_sources_is_not_merged(caplog):
    caplog.set_level(logging.INFO, logger="deepassist.ws.access")
    s = RepeatSuppressor(interval=1800, clock=_Clock())
    # 같은 peer(NAT 게이트웨이) 뒤의 서로 다른 PC — 내부 IP로 갈린다.
    _log_connection_identity(_ws({"x-gtas-client-ip": "192.168.1.10"}), _session(), s)
    _log_connection_identity(_ws({"x-gtas-client-ip": "192.168.1.11"}), _session(), s)
    # 다른 peer.
    _log_connection_identity(_ws({}, host="10.0.0.6"), _session(), s)
    assert len(_lines(caplog)) == 3
