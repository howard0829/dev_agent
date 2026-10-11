"""`agent_complete`가 **실제로 와이어에 나갈 수 있는가** — 직렬화 계약 고정.

## 왜 이 테스트인가

기존 테스트의 가짜 브리지(`_RecordingBridge`)는 payload dict를 **그대로 append**한다.
직렬화를 거치지 않으므로 **JSON으로 나갈 수 없는 payload도 전부 통과**했다 — 결함이 사는
지점을 테스트가 통째로 우회하고 있었다. 여기서는 서버가 실제로 쓰는 것과 **같은 조건**으로
`json.dumps`를 통과시킨다(Starlette `WebSocket.send_json`: `separators` + `ensure_ascii=False`).

## 무엇이 문제였나 (2026-09-03 정밀 검증)

`_translate`가 `metrics["usage"] = getattr(msg, "usage", None) or {}`로 **SDK가 준 값을
가공 없이** 페이로드에 실었다. 이 값은 전신 리포에서 서버가 손으로 만들던 `metrics` 칸을
SDK 값으로 메우면서 들어왔고, 그때 신뢰 경계가 바뀐 사실이 코드에 남지 않았다.
`or {}`는 **필드 부재**만 막고 **타입**은 막지 않는다.

현재 SDK(0.2.152)는 `usage=data.get("usage")`로 `json.loads` 결과를 그대로 넘기므로 실패
경로가 닫혀 있다. 그러나 핀은 상한 없는 `>=0.1.60`이고, 실패했을 때는 **완전 무음**이다:
`turn_done`이 이미 True라 재시도 불가 · run()의 마지막 호출은 try 밖 · 태스크 예외는
`contextlib.suppress`로 회수 → 로그 0줄, UI는 재접속까지 '실행 중'.

그래서 둘을 고정한다: **① 와이어 metrics는 열거된 것만** ② **전송이 실패해도 종료 통지는
나간다.** 로그 계측(`log_turn_summary`의 토큰 숫자)은 전송 **이전**에 끝나므로 살아 있다.
"""

from __future__ import annotations

import asyncio
import json
import logging

import pytest

from deepassist.orchestrator import Orchestrator, _unserializable_keys
from deepassist.protocol import MessageType as MT
from deepassist.ws.session import Session


class _WireBridge:
    """서버와 **같은 조건**으로 직렬화하는 가짜 브리지.

    ⚠ 이 클래스가 이 파일의 판별력 전부다 — `json.dumps`를 빼면 모든 테스트가 무의미해진다
      (`test_bridge_actually_serializes`가 그 회귀를 잡는다).
    """

    def __init__(self, fail_on: str | None = None):
        self.sent: list[tuple[str, dict]] = []
        self.wire: list[str] = []
        self._fail_on = fail_on          # 이 타입의 첫 전송만 강제로 실패시킨다

    async def send(self, msg_type: str, payload: dict) -> None:
        if self._fail_on == msg_type:
            self._fail_on = None         # 다음 전송(최소 페이로드)은 통과시킨다
            raise TypeError("Object of type Fake is not JSON serializable")
        self.wire.append(json.dumps({"type": msg_type, "payload": payload},
                                    separators=(",", ":"), ensure_ascii=False))
        self.sent.append((msg_type, payload))


class _UsageObj:
    """SDK가 usage를 dataclass로 주는 경우(§11 — 상한 없는 핀에서 언제든 가능)."""
    input_tokens = 199000
    output_tokens = 50
    cache_read_input_tokens = 0
    cache_creation_input_tokens = 0


def _finish(result_payload, *, fail_on=None):
    bridge = _WireBridge(fail_on=fail_on)
    session = Session.__new__(Session)
    Session.__init__(session, bridge=bridge)
    asyncio.run(Orchestrator().finish_turn(session, result_payload))
    return bridge


def _complete(bridge) -> dict:
    got = [p for t, p in bridge.sent if t == MT.AGENT_COMPLETE]
    assert len(got) == 1, f"agent_complete는 정확히 1회여야 한다 (실제 {len(got)}회)"
    return got[0]


# ── 판별력 확인 (이 파일이 무엇을 잡는지) ────────────────────────────────────

def test_bridge_actually_serializes():
    """가짜 브리지가 진짜로 직렬화하는가 — 이 테스트가 나머지 전부의 전제다."""
    bridge = _WireBridge()
    with pytest.raises(TypeError):
        asyncio.run(bridge.send("x", {"bad": _UsageObj()}))


# ── ① 와이어 metrics는 열거된 것만 ──────────────────────────────────────────

def test_usage_is_not_sent_to_client():
    """`usage`는 클라가 읽지 않고 형태도 보장되지 않는다 — 와이어에 싣지 않는다."""
    payload = _complete(_finish({"response": "답변",
                                 "metrics": {"usage": {"input_tokens": 1}, "num_turns": 3}}))
    assert "usage" not in payload["metrics"]


def test_num_turns_still_sent():
    """열거한 값은 그대로 나간다(칸을 통째로 없앤 것이 아니다)."""
    assert _complete(_finish({"response": "답변",
                              "metrics": {"num_turns": 7}}))["metrics"] == {"num_turns": 7}


def test_object_usage_does_not_break_the_wire():
    """usage가 **객체**로 와도 agent_complete는 정상 전송된다.

    음성 대조: `"metrics": final.get("metrics", {})`로 되돌리면 이 테스트가 실패한다.
    """
    bridge = _finish({"response": "답변", "metrics": {"usage": _UsageObj(), "num_turns": 7}})
    assert _complete(bridge)["response"] == "답변"
    assert json.loads(bridge.wire[-1])["payload"]["metrics"] == {"num_turns": 7}


def test_nan_usage_does_not_reach_the_wire():
    """`json.loads`는 NaN을 받고 `json.dumps`는 다시 뱉지만 클라 `JSON.parse`는 거부한다.

    usage가 pass-through인 한 이 경로는 열려 있다 — 화이트리스트가 함께 막는다.
    """
    bridge = _finish({"response": "답변",
                      "metrics": {"usage": {"input_tokens": float("nan")}, "num_turns": 1}})
    assert "NaN" not in bridge.wire[-1]
    json.loads(bridge.wire[-1])          # 클라와 같은 엄격도로 되읽힌다


def test_unknown_metrics_keys_are_not_forwarded():
    """열거하지 않은 값은 나가지 않는다 — 다음에 metrics에 뭘 넣어도 자동 유출되지 않는다."""
    payload = _complete(_finish({"response": "x",
                                 "metrics": {"num_turns": 1, "future_sdk_value": _UsageObj()}}))
    assert payload["metrics"] == {"num_turns": 1}


# ── ② 전송이 실패해도 종료 통지는 나간다 ────────────────────────────────────

def test_send_failure_still_delivers_agent_complete(caplog):
    """직렬화 외 이유로 첫 전송이 실패해도 **최소 페이로드로라도** 통지가 나가야 한다.

    안 나가면 UI는 재접속 전까지 '실행 중'에 잠긴다(`turn_done`이 이미 True라 재시도 불가).
    음성 대조: try/except를 걷어내면 예외가 finish_turn 밖으로 나가 이 테스트가 실패한다.
    """
    with caplog.at_level(logging.ERROR):
        bridge = _finish({"response": "모델의 답변", "metrics": {"num_turns": 2}},
                         fail_on=MT.AGENT_COMPLETE)
    payload = _complete(bridge)
    assert payload["response"] == "모델의 답변"      # 답변은 살린다
    assert payload["metrics"] == {}
    assert "agent_complete 전송 실패" in caplog.text  # 조용히 넘어가지 않는다


def test_failure_is_logged_with_traceback(caplog):
    """실패를 **삼키지 않는다** — 상류에 아무것도 안 남으므로 이 로그가 유일한 단서다."""
    with caplog.at_level(logging.ERROR):
        _finish({"response": "x", "metrics": {}}, fail_on=MT.AGENT_COMPLETE)
    assert any(r.exc_info for r in caplog.records), "트레이스백이 남아야 한다"


# ── 진단 헬퍼 ────────────────────────────────────────────────────────────────

def test_unserializable_keys_names_the_culprit():
    """실패 시 '무엇이' 문제였는지 로그 한 줄로 끝내기 위한 것."""
    bad = _unserializable_keys({"ok": 1, "obj": _UsageObj(), "nan": float("nan")})
    assert set(bad) == {"obj", "nan"}       # NaN도 잡는다(클라가 거부하므로)


def test_unserializable_keys_never_raises():
    """진단이 예외를 내면 원인 로그 자체가 사라진다."""
    assert _unserializable_keys({"weird": {1, 2, 3}}) == ["weird"]


class _FakeChannel:
    def __init__(self, items=None, boom=False):
        self._items, self._boom = items or [], boom

    def summary(self):
        if self._boom:
            raise RuntimeError("summary 폭발")
        return list(self._items)


def test_steers_are_listed_only_when_present():
    """실행 중 추가 지시 요약(설계 §06 `agent_complete.steers`) — 항목이 있을 때만 키가 생긴다."""
    bridge = _WireBridge()
    session = Session.__new__(Session)
    Session.__init__(session, bridge=bridge)
    session.active_steer = _FakeChannel([{"id": "a", "state": "completed"}])
    asyncio.run(Orchestrator().finish_turn(session, {"response": "ok"}))
    assert _complete(bridge)["steers"] == [{"id": "a", "state": "completed"}]
    bridge2 = _WireBridge()
    session2 = Session.__new__(Session)
    Session.__init__(session2, bridge=bridge2)
    session2.active_steer = _FakeChannel([])
    asyncio.run(Orchestrator().finish_turn(session2, {"response": "ok"}))
    assert "steers" not in _complete(bridge2)


def test_steers_summary_failure_does_not_block_agent_complete(caplog):
    """요약 조립은 payload 리터럴 **앞**에서 받는다 — 예외가 turn_done=True 뒤로 새면 종료 통지가 통째로 빠진다."""
    bridge = _WireBridge()
    session = Session.__new__(Session)
    Session.__init__(session, bridge=bridge)
    session.active_steer = _FakeChannel(boom=True)
    with caplog.at_level(logging.ERROR):
        asyncio.run(Orchestrator().finish_turn(session, {"response": "ok"}))
    got = _complete(bridge)
    assert "steers" not in got and got["response"] == "ok"
    assert any("추가 지시 요약 실패" in r.getMessage() for r in caplog.records)
