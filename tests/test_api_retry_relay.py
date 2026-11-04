"""CLI의 LLM 재시도(`system/api_retry`)는 사용자에게 보인다 — 오류 상태별 턴당 1회.

## 왜 이 테스트가 있나

업스트림이 401을 주면 CLI 2.1.310은 스스로 재시도하며 턴을 약 3분 끈다. 그동안 스트림에는 `api_retry`만 오는데,
서버가 이것을 "미처리 subtype" INFO로만 남겨 사용자에게는 무응답(다시 보내면 `busy`)이었고 기본 로그 레벨에서는
서버 로그에도 흔적이 없었다(2026-11-04 `tools/harness/server_stability.py` 실서버 실측).

고정하는 계약
  · 첫 `api_retry`에서 `status_update` 한 줄 + WARNING 한 줄. 같은 상태의 반복 시도는 다시 알리지 않는다.
  · 다른 상태(401 → 529)는 따로 한 번 · 다음 턴(`begin_turn`)에는 다시 알린다.
  · 인증 오류(401·403)에는 키·LiteLLM 설정 안내를 붙인다.
  · data 형태가 달라도 예외 없이 한 줄(아는 것만).
  · 번역 결과는 None — 턴 종료 판단에 끼지 않는다.

## 음성 대조 (수정 전 `orchestrator.py`·`ws/session.py`로 이 파일을 돌려 실패를 확인했다, 2026-11-04)
  · 다섯 테스트가 모두 실패한다 — 수정 전에는 `status_update`가 0개다.
"""

from __future__ import annotations

import asyncio
import logging

from deepassist.orchestrator import Orchestrator
from deepassist.protocol import MessageType as MT
from deepassist.ws.session import Session

from test_cli_skills_log import FakeBridge, SystemMessage

LOGGER = "deepassist.orchestrator"


def _retry(status=401, attempt=1):
    return SystemMessage("api_retry", {"type": "system", "subtype": "api_retry", "attempt": attempt,
                                       "max_retries": 10, "retry_delay_ms": 600, "error_status": status,
                                       "error": "authentication_failed"})


def _session() -> tuple[Session, FakeBridge]:
    b = FakeBridge()
    s = Session(b)  # type: ignore[arg-type]
    s.begin_turn()
    return s, b


def _statuses(b: FakeBridge) -> list[str]:
    return [p["message"] for t, p in b.sent if t == MT.STATUS_UPDATE]


def _feed(s, msgs):
    orc = Orchestrator()

    async def go():
        return [await orc._translate(s, m) for m in msgs]
    return asyncio.run(go())


def test_first_retry_is_shown_and_repeats_are_not(caplog):
    s, b = _session()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        out = _feed(s, [_retry(401, n) for n in range(1, 6)])
    assert out == [None] * 5
    lines = _statuses(b)
    assert len(lines) == 1 and "HTTP 401" in lines[0] and "최대 10회" in lines[0]
    warns = [r for r in caplog.records if r.name == LOGGER and r.levelno == logging.WARNING
             and "재시도" in r.getMessage()]
    assert len(warns) == 1 and "401" in warns[0].getMessage()


def test_auth_status_gets_key_hint_and_other_status_does_not():
    s, b = _session()
    _feed(s, [_retry(401), _retry(529)])
    first, second = _statuses(b)
    assert "API 키" in first
    assert "HTTP 529" in second and "API 키" not in second


def test_next_turn_reports_again():
    s, b = _session()
    _feed(s, [_retry(401)])
    s.begin_turn()
    _feed(s, [_retry(401)])
    assert len(_statuses(b)) == 2


def test_status_line_reaches_client_as_string():
    s, b = _session()
    _feed(s, [_retry(500)])
    (msg,) = _statuses(b)
    assert isinstance(msg, str) and "HTTP 500" in msg


def test_malformed_data_still_yields_one_line():
    for data in (None, "x", {}, {"error_status": "401", "max_retries": "10"}, {"error_status": True}):
        s, b = _session()
        out = _feed(s, [SystemMessage("api_retry", data), SystemMessage("api_retry", data)])
        assert out == [None, None]
        lines = _statuses(b)
        assert len(lines) == 1 and "응답 없음" in lines[0]
