"""위임 도구의 **진행 표시 이벤트 계약** — `tool_call_start` ↔ `tool_call_update`.

설계: `docs/design/progress-streaming.html` Phase 1.

여기서 고정하는 것은 하나다: **모든 종료 경로가 시작 이벤트와 짝을 이룬다.**
짝이 깨지면 UI에 pending 카드가 영원히 남는다(고아 pending) — 사용자에게는 "도구가
아직 도는 중"으로 보이고, 실제로는 아무 일도 일어나지 않는다. 예전 코드는 성공 경로에서만
완료를 보냈기 때문에 타임아웃·연결끊김·취소가 통째로 보이지 않았다.

⚠ 이 테스트는 SDK도 네트워크도 쓰지 않는다 — `_delegate`가 실제로 쓰는 면만 흉내낸
가짜 세션/bridge로 **우리 코드의 계약**만 본다(SDK 계약은 여기서 검증하지 않는다, §11).

음성 대조(판별력) — 아래 중 하나라도 되돌리면 이 파일이 실패해야 한다:
  · 시작 통지 삭제 → `test_success_emits_start_then_end`
  · 타임아웃/연결끊김 경로의 완료 통지 삭제 → `test_timeout_emits_failed_end`
  · 취소 경로의 완료 통지 삭제 → `test_cancel_emits_end_and_reraises`
  · `call_id`를 짝짓지 않고 발송 → 전 케이스의 call_id 일치 단언
"""

from __future__ import annotations

import asyncio

import pytest

from deepassist import config
from deepassist.protocol import MessageType as MT
from deepassist.textstream import AgentTextEmitter
from deepassist.tools import delegated


class FakeBridge:
    """`request()`가 지정한 결과를 돌려주거나 지정한 예외를 던진다."""

    def __init__(self, result=None, error: BaseException | None = None):
        self._result = result if result is not None else {"output": "ok", "success": True}
        self._error = error
        self.requests: list[tuple[str, dict]] = []

        self.soon: list[tuple[str, dict]] = []
        self.session = None            # 취소 상태를 세션에 알리기 위해 연결(테스트용)

    async def request(self, msg_type, payload, timeout=None, max_timeout=None):
        self.requests.append((msg_type, payload))
        if self._error is not None:
            if isinstance(self._error, asyncio.CancelledError) and self.session is not None:
                # ⚠ 실제 동작 재현: 취소가 걸린 뒤에는 `await`가 즉시 CancelledError로
                #   되튕겨 일반 send()가 끝까지 가지 못한다(bridge.send_soon이 있는 이유).
                self.session.cancelling = True
            raise self._error
        return self._result

    def send_soon(self, msg_type, payload):
        """취소 경로 전용 fire-and-forget 창구(실제 AsyncBridge와 같은 계약)."""
        self.soon.append((msg_type, payload))


class FakeSession:
    """`_delegate`가 실제로 쓰는 면만 흉내낸다(실제 `Session`의 부분집합)."""

    def __init__(self, bridge: FakeBridge):
        self.bridge = bridge
        bridge.session = self
        self.cancelling = False        # True면 await send()가 취소로 되튕긴다(실제 동작)
        self.sent: list[tuple[str, dict]] = []
        self.turn_done = False
        self.turn_tool_calls = 0
        self.turn_failed_paths: dict[str, int] = {}
        self.turn_repeat_calls: dict[str, int] = {}
        self.turn_empty_searches = 0
        self.seen_unknown_args: set[str] = set()
        self.sdk_session_ids: set[str] = set()
        self.open_tool_calls: dict[str, dict] = {}
        self._seq = 0
        self._text_seq = 0
        self.text = AgentTextEmitter(self)

    def next_text_block_id(self) -> int:
        self._text_seq += 1
        return self._text_seq

    # ── 진행 표시 식별자(실제 Session과 같은 계약) ──
    # ⚠ 여기 형식은 **읽기 편하라고 짧게 둔 것**이다. 실제 발급 규칙(연결 uuid + 일련번호)은
    #   `ws/session.Session.open_tool_call`이고 `TestCallIdNamespace`가 그쪽을 고정한다 —
    #   이 가짜가 검증하는 것은 형식이 아니라 **시작·완료가 같은 id로 짝지어지는가**다.
    def open_tool_call(self, tool: str) -> str:
        self._seq += 1
        call_id = f"tc{self._seq}"
        self.open_tool_calls[call_id] = {"tool": tool, "start": 0.0}
        return call_id

    def close_tool_call(self, call_id: str):
        return self.open_tool_calls.pop(call_id, None)

    async def send(self, msg_type, payload):
        if self.cancelling:
            raise asyncio.CancelledError()
        self.sent.append((msg_type, payload))

    async def apply_side_effects(self, side, op=""):
        pass

    def of(self, msg_type) -> list[dict]:
        """`send`와 `send_soon` 양쪽에서 나간 것을 함께 본다(둘 다 클라에 도달한다)."""
        return ([p for t, p in self.sent if t == msg_type]
                + [p for t, p in self.bridge.soon if t == msg_type])


def _run(session: FakeSession, tool: str = "read", **args):
    return asyncio.run(delegated._delegate(session, tool, dict(args) or {"file_path": "/x"}))


class TestToolCallEvents:

    def test_success_emits_start_then_end(self):
        session = FakeSession(FakeBridge({"output": "본문", "success": True, "duration": 1.5}))
        _run(session, "read", file_path="/tmp/a.txt")

        types = [t for t, _ in session.sent]
        assert types.index(MT.TOOL_CALL_START) < types.index(MT.TOOL_CALL_UPDATE), \
            "시작 통지가 완료보다 먼저 나가야 pending 카드가 성립한다"
        start = session.of(MT.TOOL_CALL_START)[0]
        end = session.of(MT.TOOL_CALL_UPDATE)[0]
        assert start["call_id"] == end["call_id"], "call_id가 다르면 UI가 카드를 못 찾는다"
        assert start["tool_name"] == end["tool_name"] == "Read"
        assert start["arguments"]["file_path"] == "/tmp/a.txt"   # 인자를 시작 시점에 보여준다
        assert end["ok"] is True
        assert end["duration"] == 1.5
        assert not session.open_tool_calls, "완료했으면 추적에서 빠져야 한다"

    def test_failed_tool_result_is_marked_not_ok(self):
        # 도구가 실패를 **보고한** 경우(클라가 결과를 돌려줬지만 success=False).
        session = FakeSession(FakeBridge({"output": "no such file", "success": False}))
        _run(session, "read", file_path="/tmp/missing.txt")

        end = session.of(MT.TOOL_CALL_UPDATE)[0]
        assert end["ok"] is False
        assert not session.open_tool_calls

    @pytest.mark.parametrize("exc", [TimeoutError("시간 초과"), ConnectionError("연결 끊김")])
    def test_timeout_emits_failed_end(self, exc):
        # 예전엔 이 경로가 아무 통지도 보내지 않아 카드가 영원히 pending으로 남았다.
        session = FakeSession(FakeBridge(error=exc))
        res = _run(session, "bash", command="sleep 999")

        assert res["is_error"] is True
        end = session.of(MT.TOOL_CALL_UPDATE)
        assert len(end) == 1, "실패도 완료 이벤트를 정확히 1회 보낸다"
        assert end[0]["ok"] is False
        assert end[0]["call_id"] == session.of(MT.TOOL_CALL_START)[0]["call_id"]
        assert not session.open_tool_calls

    def test_cancel_emits_end_and_reraises(self):
        # 취소는 **재전파돼야** 취소 semantics가 보존된다(ws-transport 교훈).
        # 동시에 카드도 닫아야 한다 — 둘 중 하나만 하면 안 된다.
        session = FakeSession(FakeBridge(error=asyncio.CancelledError()))
        with pytest.raises(asyncio.CancelledError):
            _run(session, "bash", command="npm run build")

        end = session.of(MT.TOOL_CALL_UPDATE)
        assert len(end) == 1 and end[0]["ok"] is False
        assert "중지" in end[0]["result_preview"]
        assert not session.open_tool_calls
        # ⚠ 통지는 **send_soon**으로 나가야 한다 — 취소 중 `await send()`는 되튕긴다
        #   (위 FakeSession.send가 그 동작을 재현한다). await 경로로 보내면 이 단언이 깨진다.
        assert session.bridge.soon and session.bridge.soon[0][0] == MT.TOOL_CALL_UPDATE

    def test_no_start_after_turn_done(self):
        # 턴 종료 후 도착한 호출은 클라로 보내지 않는다(delegated의 turn_done 가드).
        # 그렇다면 **카드도 세우지 않아야** 한다 — 아무도 보지 않을 pending이 남으면 안 된다.
        session = FakeSession(FakeBridge())
        session.turn_done = True
        res = _run(session, "read", file_path="/tmp/a.txt")

        assert res["is_error"] is True
        assert session.sent == [], "차단된 호출은 어떤 진행 이벤트도 만들지 않는다"
        assert not session.open_tool_calls

    def test_pending_text_is_flushed_before_tool_card(self, monkeypatch):
        # 델타 병합 창에 텍스트가 갇힌 채 도구 카드가 나가면 **순서가 뒤집힌다**
        # (타임라인은 도착 순서대로 쌓인다). 시작 통지 전에 반드시 flush한다.
        # 창을 크게 잡아 "갇힌 상태"를 결정적으로 만든다 — 기본값(0.04s)에 기대면
        # 머신 속도에 따라 이미 나가 버려 판별력이 사라진다.
        monkeypatch.setattr(config, "STREAM_COALESCE_SEC", 60.0)
        session = FakeSession(FakeBridge())
        asyncio.run(session.text.stream_delta(0, "도구를 부르기 전 서술"))
        assert session.sent == [], "창 안에서는 아직 나가지 않는다(전제 확인)"
        _run(session, "read", file_path="/tmp/a.txt")
        kinds = [t for t, _ in session.sent]
        assert kinds.index(MT.AGENT_TEXT) < kinds.index(MT.TOOL_CALL_START), \
            "버퍼에 남은 텍스트가 도구 카드보다 먼저 나가야 한다"

    def test_timeout_is_passed_to_client_for_bash(self):
        # 회귀 방어(기존 계약) — 진행 표시를 끼워 넣으면서 인자 조립이 깨지지 않았는지.
        session = FakeSession(FakeBridge())
        _run(session, "bash", command="ls")
        sent_args = session.bridge.requests[0][1]["arguments"]
        assert sent_args["timeout"] == int(config.TOOL_TIMEOUT)


class TestCallIdNamespace:
    """`call_id`는 **연결 단위로 유일**해야 한다 — 재접속해도 겹치지 않는다.

    `Session`은 WS 연결마다 새로 만들어지므로 세션 지역 일련번호만 쓰면(`tc1`,`tc2`…)
    재접속 후 번호가 1부터 다시 나온다. 그런데 webview는 재접속(`session_init`)에서
    타임라인을 지우지 않아 같은 id의 카드가 DOM에 둘 생기고, 완료 통지를 받은
    `querySelector`가 **먼저 있는 옛 카드**를 집는다 — 옛 카드에 남의 결과가 찍히고
    새 카드는 영원히 "실행 중…"으로 돈다(2026-09-01 재현).

    음성 대조: `open_tool_call`을 옛 형식 `f"tc{seq}"`로 되돌리면
    `test_ids_do_not_collide_across_connections`가 실패한다.
    """

    @staticmethod
    def _session():
        from deepassist.ws.session import Session
        return Session(bridge=None)          # __init__은 bridge를 보관만 한다

    def test_ids_do_not_collide_across_connections(self):
        first, second = self._session(), self._session()
        a = [first.open_tool_call("Grep") for _ in range(3)]
        b = [second.open_tool_call("Grep") for _ in range(3)]
        assert len(set(a + b)) == 6, (
            "재접속(=새 Session)이 같은 call_id를 다시 발급한다 — UI 카드가 겹친다")

    def test_ids_are_unique_within_one_connection(self):
        session = self._session()
        ids = [session.open_tool_call("Read") for _ in range(5)]
        assert len(set(ids)) == 5
        assert set(ids) == set(session.open_tool_calls), "발급한 id가 그대로 추적에 들어간다"

    def test_id_carries_the_connection_id(self):
        # 형식을 못박는 것이 목적이 아니라, **유일성의 근거가 연결 id**임을 고정한다.
        session = self._session()
        assert session.id in session.open_tool_call("Bash")


class TestPayloadBuilder:
    """발송 지점이 셋이라 조립을 `protocol.py`로 모았다 — 세 경로가 같은 형태여야 한다.

    필드 하나를 추가하면서 한 곳을 빠뜨리면 그 경로만 조용히 다른 payload를 보낸다.
    """

    _FIELDS = {"call_id", "tool_name", "arguments", "result_preview", "duration", "ok"}

    def test_all_three_end_paths_share_the_same_shape(self):
        # ① 정상 완료
        ok_s = FakeSession(FakeBridge({"output": "본문", "success": True}))
        _run(ok_s, "read", file_path="/a")
        # ② 취소(fire-and-forget)
        cancel_s = FakeSession(FakeBridge(error=asyncio.CancelledError()))
        with pytest.raises(asyncio.CancelledError):
            _run(cancel_s, "bash", command="x")
        # ③ 타임아웃
        to_s = FakeSession(FakeBridge(error=TimeoutError("t")))
        _run(to_s, "bash", command="y")

        for label, s in (("완료", ok_s), ("취소", cancel_s), ("타임아웃", to_s)):
            payload = s.of(MT.TOOL_CALL_UPDATE)[0]
            assert set(payload) == self._FIELDS, f"{label} 경로의 payload 형태가 다르다"

    def test_preview_is_capped(self):
        from deepassist.protocol import TOOL_PREVIEW_MAX_CHARS, tool_call_update
        p = tool_call_update("tc1", "Bash", {}, ok=True, preview="가" * 5000)
        assert len(p["result_preview"]) == TOOL_PREVIEW_MAX_CHARS
