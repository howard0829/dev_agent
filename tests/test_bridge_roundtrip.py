"""`AsyncBridge` 위임 왕복 계약 — 이 저장소에서 가장 오래 테스트가 없던 코드.

개념: `docs/concepts/async-bridge-roundtrip.html` · 불변식: `deepassist/ws/CLAUDE.md`.

## 왜 이제 와서 테스트가 가능한가

지금까지 "WS가 필요해서 못 한다"고 여겨졌지만, 브리지가 실제로 WebSocket에 요구하는 것은
**`await send_json(dict)` 하나뿐**이다(`_send_on_owner`). 그 한 점만 가짜로 주면 나머지
(cross-loop Future·deadline·취소·지각 결과)는 전부 순수 asyncio라 검증할 수 있다.

## 여기서 고정하는 것

  ① **cross-loop 완료** — 다른 루프에서 건 `request()`를 소유 루프의 `resolve()`가 깨운다.
     이 파일의 존재 이유다. SDK가 MCP handler를 다른 루프/스레드에서 부르기 때문에
     `call_soon_threadsafe` 없이 그냥 `set_result`하면 **대기가 영원히 안 깨어난다**.
  ② **heartbeat는 연장하되 절대 상한을 못 넘는다** — 행 걸린 클라 도구의 무한 대기 차단.
  ③ **취소는 정리하고 통지한다** — pending에서 빠지고 `tool_cancel`이 클라로 나간다.
     통지가 없으면 사용자 PC가 아무도 읽지 않을 작업을 끝까지 돌린다.
  ④ **지각 결과는 False로 갈린다** — 호출부가 `absorb_late_result`로 넘길 근거.

⚠ 실제 WS 수신 루프·재연결은 여기서 덮이지 않는다(그건 여전히 실측 영역).
"""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from deepassist.protocol import MessageType as MT
from deepassist.ws.bridge import AsyncBridge, is_disconnect


class FakeWS:
    """브리지가 실제로 쓰는 면은 `send_json` 하나뿐이다."""

    def __init__(self, fail: BaseException | None = None):
        self.sent: list[dict] = []
        self._fail = fail

    async def send_json(self, message: dict) -> None:
        if self._fail is not None:
            raise self._fail
        self.sent.append(message)

    def of(self, msg_type: str) -> list[dict]:
        return [m["payload"] for m in self.sent if m["type"] == msg_type]


def _run(coro, timeout: float = 5.0):
    """테스트가 통째로 멈추지 않도록 상한을 건다(왕복이 안 깨어나면 그것이 곧 실패다)."""
    async def _wrapped():
        return await asyncio.wait_for(coro(), timeout)
    return asyncio.run(_wrapped())


class _OtherLoop:
    """별도 스레드에서 도는 두 번째 이벤트 루프 — SDK가 handler를 부르는 상황을 재현."""

    def __enter__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        return self

    def submit(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def __exit__(self, *exc):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=2)
        self.loop.close()


class TestCrossLoopRoundtrip:

    def test_request_from_other_loop_is_resolved_by_owner_loop(self):
        """①  다른 루프에서 건 요청을 소유 루프의 resolve가 깨운다."""
        ws = FakeWS()

        async def main():
            bridge = AsyncBridge(ws)                    # 소유 루프 = 여기
            with _OtherLoop() as other:
                fut = other.submit(                     # ← 다른 루프에서 대기 시작
                    bridge.request(MT.TOOL_REQUEST, {"tool_name": "Read"}, timeout=5))
                # 요청이 등록될 때까지 소유 루프를 계속 돌린다(send도 여기서 실행된다).
                for _ in range(200):
                    if bridge.pending_ids:
                        break
                    await asyncio.sleep(0.005)
                assert bridge.pending_ids, "request가 pending에 등록되지 않았다"
                req_id = bridge.pending_ids[0]

                assert bridge.resolve(req_id, {"output": "본문", "success": True}) is True
                # 소유 루프가 call_soon_threadsafe를 처리할 틈을 준다.
                for _ in range(200):
                    if fut.done():
                        break
                    await asyncio.sleep(0.005)
                assert fut.done(), "cross-loop 완료가 전달되지 않았다(대기가 안 깨어남)"
                return fut.result(), ws, bridge.pending_ids

        payload, ws_, left = _run(main)
        assert payload["output"] == "본문"
        assert left == [], "완료 후 pending은 비어야 한다"
        # 요청이 실제 클라로 나갔고 id가 실려 있다.
        req = ws_.of(MT.TOOL_REQUEST)
        assert len(req) == 1 and req[0]["tool_name"] == "Read" and req[0]["id"]

    def test_late_result_is_reported_as_unclaimed(self):
        """④  모르는 id의 resolve는 False — 호출부가 absorb_late_result로 넘긴다."""
        async def main():
            bridge = AsyncBridge(FakeWS())
            return bridge.resolve("없는-id", {"output": "x"})

        assert _run(main) is False


class TestDeadline:

    def test_heartbeat_extends_but_is_clamped_by_hard_deadline(self):
        """②  연장은 하되 절대 상한을 넘지 않는다(행 걸린 도구 방어)."""
        async def main():
            bridge = AsyncBridge(FakeWS())
            task = asyncio.create_task(
                bridge.request(MT.TOOL_REQUEST, {}, timeout=0.4, max_timeout=0.6))
            for _ in range(200):
                if bridge.pending_ids:
                    break
                await asyncio.sleep(0.005)
            req_id = bridge.pending_ids[0]

            entry = bridge._pending[req_id]          # 내부 상태 직접 확인(계약의 핵심 값)
            hard = entry["hard_deadline"]
            # ⚠ 상한에 **가까워진 뒤** 연장을 시도해야 클램프가 판별된다. 시작 직후에 재면
            #   `now + initial`이 아직 상한 안쪽이라 클램프가 없어도 통과한다(판별력 0).
            await asyncio.sleep(0.3)
            assert bridge.heartbeat(req_id) is True
            extended = entry["deadline"]
            assert extended <= hard + 1e-6, (
                "heartbeat가 절대 상한을 넘겨 연장했다 — 행 걸린 클라 도구가 무한 대기가 된다")

            # 상한을 지나도록 계속 heartbeat를 보내도 결국 타임아웃이어야 한다.
            with pytest.raises(TimeoutError) as ei:
                while True:
                    bridge.heartbeat(req_id)
                    await asyncio.sleep(0.05)
                    if task.done():
                        await task
            assert "절대 상한" in str(ei.value), "상한 초과임이 메시지에 드러나야 한다"
            return True

        assert _run(main) is True

    def test_heartbeat_on_unknown_id_is_false(self):
        async def main():
            bridge = AsyncBridge(FakeWS())
            return bridge.heartbeat("없는-id")

        assert _run(main) is False


class TestCancel:

    def test_cancel_cleans_pending_and_notifies_client(self):
        """③  취소하면 pending에서 빠지고 클라에 tool_cancel이 나간다."""
        ws = FakeWS()

        async def main():
            bridge = AsyncBridge(ws)
            task = asyncio.create_task(bridge.request(MT.TOOL_REQUEST, {}, timeout=30))
            for _ in range(200):
                if bridge.pending_ids:
                    break
                await asyncio.sleep(0.005)
            req_id = bridge.pending_ids[0]

            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            # send_soon은 fire-and-forget이라 소유 루프가 한 번 더 돌아야 나간다.
            for _ in range(200):
                if ws.of(MT.TOOL_CANCEL):
                    break
                await asyncio.sleep(0.005)
            return req_id, bridge

        req_id, bridge = _run(main)
        assert bridge.pending_ids == [], "취소 후 pending이 남으면 턴 종료 게이트가 안 풀린다"
        cancels = ws.of(MT.TOOL_CANCEL)
        assert len(cancels) == 1 and cancels[0]["id"] == req_id, \
            "통지가 없으면 클라가 아무도 읽지 않을 작업을 끝까지 돌린다"

    def test_result_after_cancel_is_still_unclaimed(self):
        """취소된 요청의 지각 결과 — False로 갈려 부수효과만 흡수된다."""
        async def main():
            bridge = AsyncBridge(FakeWS())
            task = asyncio.create_task(bridge.request(MT.TOOL_REQUEST, {}, timeout=30))
            for _ in range(200):
                if bridge.pending_ids:
                    break
                await asyncio.sleep(0.005)
            req_id = bridge.pending_ids[0]
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return bridge.resolve(req_id, {"output": "지각"})

        assert _run(main) is False


class TestClose:

    def test_close_wakes_waiters_with_connection_error(self):
        """연결 종료 시 대기 중인 왕복은 ConnectionError로 깨어난다(무한 대기 금지)."""
        async def main():
            bridge = AsyncBridge(FakeWS())
            task = asyncio.create_task(bridge.request(MT.TOOL_REQUEST, {}, timeout=30))
            for _ in range(200):
                if bridge.pending_ids:
                    break
                await asyncio.sleep(0.005)
            bridge.close()
            with pytest.raises(ConnectionError):
                await task
            return bridge.pending_ids, bridge.is_closed

        left, closed = _run(main)
        assert left == [] and closed is True

    def test_request_after_close_fails_fast(self):
        async def main():
            bridge = AsyncBridge(FakeWS())
            bridge.close()
            with pytest.raises(ConnectionError):
                await bridge.request(MT.TOOL_REQUEST, {}, timeout=1)
            return True

        assert _run(main) is True

    def test_disconnect_during_send_is_not_an_error(self):
        """끊긴 연결로의 전송 실패는 서버 오류가 아니다 — 조용히 닫힘 표시."""
        ws = FakeWS(fail=ConnectionResetError("peer gone"))

        async def main():
            bridge = AsyncBridge(ws)
            await bridge.send(MT.STATUS_UPDATE, {"message": "x"})   # 예외가 올라오면 실패
            return bridge.is_closed

        assert _run(main) is True


class TestDisconnectClassification:
    """`is_disconnect`는 '정상 종료'와 '진짜 버그'를 가르는 유일한 지점이다."""

    @pytest.mark.parametrize("exc", [
        ConnectionResetError("reset"),
        BrokenPipeError("pipe"),
        EOFError("eof"),
        RuntimeError('Cannot call "send" once a close message has been sent'),
        RuntimeError("WebSocket is not connected"),
    ])
    def test_disconnect_shapes(self, exc):
        assert is_disconnect(exc) is True

    @pytest.mark.parametrize("exc", [
        ValueError("bad payload"),
        RuntimeError("dictionary changed size during iteration"),
        KeyError("id"),
    ])
    def test_real_bugs_are_not_swallowed(self, exc):
        # 과잉 분류는 진짜 버그를 조용히 삼킨다 — 이 방향의 실패가 더 비싸다.
        assert is_disconnect(exc) is False
