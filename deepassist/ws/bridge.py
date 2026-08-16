"""AsyncBridge — 루프/스레드 안전 위임 브리지.

Agent SDK가 in-process MCP 도구 handler(_delegate)를 **WSHandler와 다른 이벤트 루프/
스레드**에서 호출할 수 있다. 이 경우 handler가 만든 Future를 WSHandler 루프에서 그냥
set_result 하면 대기 코루틴이 깨어나지 않아 무한 대기한다. 그래서:

  - 각 요청의 Future와 그 **소유 루프**를 함께 기록하고,
  - resolve/close는 그 소유 루프에 `call_soon_threadsafe`로 결과를 설정하며,
  - send는 호출 루프가 소유(WSHandler) 루프와 다르면 `run_coroutine_threadsafe`로
    소유 루프에서 실제 ws 전송을 수행한다(웹소켓·send_lock은 소유 루프 전용).
  - _pending은 threading.Lock으로 보호(다중 스레드 접근 대비).

동작: handler가 `await request()` → tool_request 전송 → WS 수신 루프가 tool_result 수신
시 `resolve()` → handler의 Future가 소유 루프에서 완료 → handler 재개.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid

from fastapi import WebSocket

from .. import config
from ..protocol import MessageType as MT

logger = logging.getLogger(__name__)

# heartbeat 갱신 확인용 wait chunk.
_CHUNK_SECONDS = 5.0

# 취소된 요청 id 보관 기간(초). 지각 결과가 도착했을 때 "취소된 요청"인지 "정말 모르는 id"인지
# 구분해 로깅하기 위한 것 — 무한 증식하지 않도록 이 기간이 지나면 정리한다.
_CANCELLED_TTL_SECONDS = 900.0

# 브리지 왕복 진단 로그 레벨 — 플래그 off면 debug(볼륨 억제), on이면 info(왕복 추적).
_DIAG_LEVEL = logging.INFO if config.BRIDGE_DIAG else logging.DEBUG


# 연결 절단으로 볼 RuntimeError 메시지 힌트(starlette/uvicorn이 상태 오류로 던진다).
_DISCONNECT_HINTS = ("disconnect", "close", "not connected", "connection lost",
                     "connection reset", "websocket is not connected")
# 백엔드(websockets/wsproto)별 절단 예외 클래스명 — 임포트 없이 이름으로 식별한다.
_DISCONNECT_TYPES = ("ConnectionClosed", "ConnectionClosedOK", "ConnectionClosedError",
                     "ClientDisconnected", "WebSocketDisconnect")


def is_disconnect(exc: BaseException) -> bool:
    """이 예외가 '클라이언트가 끊어졌다'는 뜻인가 — 서버 오류가 아니라 정상 종료인가.

    사용자가 재연결/창닫기를 하면 백엔드에 따라 `WebSocketDisconnect`가 아니라
    `ConnectionResetError`나 starlette의 상태 `RuntimeError`로 올라온다. 이걸 서버
    오류로 취급하면 터미널에 트레이스백이 찍혀 진짜 버그와 구분되지 않는다.
    """
    if isinstance(exc, (ConnectionError, BrokenPipeError, EOFError)):
        return True
    if type(exc).__name__ in _DISCONNECT_TYPES:
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(hint in msg for hint in _DISCONNECT_HINTS)
    return False


def _set_result_if_pending(fut: asyncio.Future, payload: dict) -> None:
    if not fut.done():
        fut.set_result(payload)


def _set_exc_if_pending(fut: asyncio.Future, exc: BaseException) -> None:
    if not fut.done():
        fut.set_exception(exc)


class AsyncBridge:
    def __init__(self, websocket: WebSocket):
        self._ws = websocket
        self._loop = asyncio.get_running_loop()   # WSHandler(소유) 루프
        self._pending: dict[str, dict] = {}       # id -> {future, loop, deadline, initial}
        self._lock = threading.Lock()             # _pending 보호
        self._send_lock = asyncio.Lock()          # 소유 루프 전용 — 프레임 인터리브 방지
        self._closed = False
        # 마지막 왕복 활동 시각(request/resolve/heartbeat). 오케스트레이터가 "클라 쪽이
        # 정말 조용한지"를 판정하는 데 쓴다(백그라운드 서브에이전트 quiet 창).
        self._last_activity = time.monotonic()
        self._cancelled: dict[str, float] = {}    # 취소된 id -> 취소 시각 (지각 결과 구분용)

    # ── 전송 (소유 루프에서 실제 write) ──
    async def _send_on_owner(self, message: dict) -> None:
        async with self._send_lock:
            try:
                await self._ws.send_json(message)
            except Exception as exc:  # noqa: BLE001
                if not is_disconnect(exc):
                    raise
                # 이미 끊긴 연결로의 전송 실패는 서버 오류가 아니다. 이후 전송은
                # 조용히 생략되도록 닫힘으로 표시한다(취소 정리 중 연쇄 예외 방지).
                if not self._closed:
                    logger.info("bridge: 연결이 이미 끊겨 전송 생략 (%s: %s)",
                                type(exc).__name__, exc)
                self._closed = True

    async def _send_quiet(self, message: dict) -> None:
        """fire-and-forget 전송 — 실패해도 태스크 예외로 남기지 않는다."""
        try:
            await self._send_on_owner(message)
        except Exception as exc:  # noqa: BLE001
            logger.debug("bridge: 통지 전송 실패(무시) %s: %s", type(exc).__name__, exc)

    def send_soon(self, msg_type: str, payload: dict) -> None:
        """대기 없이(fire-and-forget) 소유 루프에 전송을 스케줄한다. **공개 API**.

        취소(CancelledError) 처리 중에는 `await`가 즉시 CancelledError로 되튕기므로
        일반 `send()`를 쓸 수 없다. 그 경로에서 클라에 통지하기 위한 전용 창구다 —
        `tool_cancel`(브리지)과 도구 진행 표시 마감(`tools/delegated`)이 함께 쓴다.
        """
        if self._closed:
            return
        message = {"type": msg_type, "payload": payload or {}}

        def _spawn() -> None:
            self._loop.create_task(self._send_quiet(message))

        try:
            self._loop.call_soon_threadsafe(_spawn)
        except RuntimeError:      # 루프가 이미 닫힘 — 통지는 best-effort
            logger.debug("bridge.send_soon: 루프 종료로 전송 생략 type=%s", msg_type)

    def _mark_cancelled(self, req_id: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._cancelled[req_id] = now
            stale = [k for k, t in self._cancelled.items() if now - t > _CANCELLED_TTL_SECONDS]
            for k in stale:
                self._cancelled.pop(k, None)

    async def send(self, msg_type: str, payload: dict) -> None:
        if self._closed:
            return
        message = {"type": msg_type, "payload": payload or {}}
        cur = asyncio.get_running_loop()
        if cur is self._loop:
            await self._send_on_owner(message)
        else:
            # 다른 루프/스레드에서 호출 — 소유 루프에 스케줄하고 현재 루프에서 대기.
            cfut = asyncio.run_coroutine_threadsafe(self._send_on_owner(message), self._loop)
            await asyncio.wrap_future(cfut)

    # ── 요청-응답 (위임) ──
    async def request(self, msg_type: str, payload: dict, timeout: float = 300.0,
                      max_timeout: float | None = None) -> dict:
        if self._closed:
            raise ConnectionError("WebSocket 연결 종료됨")

        req_id = payload.get("id") or uuid.uuid4().hex
        cur = asyncio.get_running_loop()          # 호출자(_delegate) 루프
        fut: asyncio.Future = cur.create_future()
        now = time.monotonic()
        # hard_deadline: heartbeat로도 넘을 수 없는 절대 상한. 미지정/상한<기본이면 timeout과 동일.
        hard = now + (max_timeout if max_timeout and max_timeout > timeout else timeout)
        with self._lock:
            self._pending[req_id] = {
                "future": fut, "loop": cur,
                "deadline": now + timeout, "initial": timeout,
                "hard_deadline": hard,
            }
            pending_keys = list(self._pending.keys())   # 등록 직후 스냅샷(자기 id 포함)
            self._last_activity = now
        logger.log(_DIAG_LEVEL, "bridge.request id=%s type=%s pending=%s owner_loop=%s cur_loop=%s",
                   req_id, msg_type, pending_keys, id(self._loop), id(cur))

        await self.send(msg_type, {**payload, "id": req_id})

        try:
            while True:
                with self._lock:
                    entry = self._pending.get(req_id)
                    # heartbeat 연장(deadline)도 절대 상한(hard_deadline)은 못 넘는다.
                    deadline = min(entry["deadline"], entry["hard_deadline"]) if entry else 0.0
                    hard = entry["hard_deadline"] if entry else 0.0
                if entry is None:
                    logger.warning("bridge.request id=%s: 대기 중 pending에서 사라짐 "
                                   "(정리/취소) — 위임 왕복 미완료", req_id)
                    raise ConnectionError("요청이 정리되었습니다")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    capped = time.monotonic() >= hard   # heartbeat가 와도 못 넘은 절대 상한 초과
                    raise TimeoutError(
                        f"클라이언트 응답 타임아웃 ({msg_type}"
                        f"{', 절대 상한 초과' if capped else ''})")
                try:
                    return await asyncio.wait_for(
                        asyncio.shield(fut), timeout=min(remaining, _CHUNK_SECONDS))
                except asyncio.TimeoutError:
                    continue  # deadline 재확인 (heartbeat 갱신 가능)
        except BaseException as exc:  # noqa: BLE001 — 종료 원인만 로깅 후 반드시 재전파
            # Timeout/Cancelled/Connection 등 종료 원인을 구분해 남긴다. 로깅만 하고
            # raise로 그대로 올려 취소·타임아웃 semantics를 보존한다(삼키면 위임 왕복 깨짐).
            logger.info("bridge.request id=%s 종료: %s: %s",
                        req_id, type(exc).__name__, exc)
            # [P1] 서버가 이 왕복을 포기했다 — 클라는 아직 실행 중이므로 반드시 알려준다.
            # 통지가 없으면 사용자 PC가 아무도 읽지 않을 빌드/검색을 끝까지 돌리고, 그 결과가
            # 주인 없는 tool_result로 되돌아온다(= "대기 없음" 경고의 원인).
            # CancelledError는 SDK 제너레이터 종료(aclose)/stop 요청으로 도구 handler가
            # 함께 취소될 때 들어온다. Timeout도 같은 처지라 함께 통지한다.
            # (py3.10에서는 asyncio.TimeoutError가 builtins.TimeoutError와 별개라 함께 나열)
            if isinstance(exc, (asyncio.CancelledError, TimeoutError, asyncio.TimeoutError)):
                self._mark_cancelled(req_id)
                self.send_soon(MT.TOOL_CANCEL, {
                    "id": req_id, "reason": type(exc).__name__})
            raise
        finally:
            with self._lock:
                popped = self._pending.pop(req_id, None)
            # 대기를 그만두면 내부 Future도 반드시 정리한다. `asyncio.shield(fut)`는 바깥
            # 대기만 취소하고 fut 자체는 살려두므로, 이후 close()가 여기에
            # ConnectionError를 심으면 아무도 회수하지 않아 GC 시점에
            # "Future exception was never retrieved" 트레이스백이 터미널에 찍힌다
            # (재연결/창닫기 때 매번 발생). cancel해 두면 _set_*_if_pending이 건너뛴다.
            if not fut.done():
                fut.cancel()
            logger.debug("bridge.request id=%s finally pop=%s", req_id, popped is not None)

    # ── WS 수신 루프(소유 루프)에서 호출 ──
    def resolve(self, req_id: str, payload: dict) -> bool:
        with self._lock:
            entry = self._pending.get(req_id)
            pending_keys = list(self._pending.keys())
            cancelled_at = self._cancelled.pop(req_id, None)
            self._last_activity = time.monotonic()
        if entry is None:
            # 타임아웃/취소로 이미 정리된 요청에 뒤늦게 도착한 결과 — 무시해도 안전(uuid라
            # 다른 요청과 오배정 불가). 진짜 id 불일치 버그도 여기 걸리므로 로그는 남긴다.
            # 원인을 셋으로 갈라 남긴다(예전 문구는 '취소'를 '타임아웃'으로 오도했다):
            #   - cancelled_at 있음 → 서버가 포기한 요청의 지각 결과 (턴 종료·stop·정산 초과)
            #   - pending 비었음   → 그 밖의 지각 결과
            #   - pending 있음     → 진짜 id 불일치 의심 (계약 버그)
            if cancelled_at is not None:
                logger.warning("bridge.resolve: 취소된 요청의 지각 결과 id=%s (%.1fs 전 취소) "
                               "— 부수효과만 흡수한다", req_id, time.monotonic() - cancelled_at)
            else:
                logger.warning("bridge.resolve: 대기 없음 id=%s pending=%s "
                               "(지각 결과 또는 id 불일치)", req_id, pending_keys)
            return False
        fut = entry["future"]
        if fut.done():
            return False
        # Future의 소유 루프에서 안전하게 결과 설정 (cross-loop 대응).
        entry["loop"].call_soon_threadsafe(_set_result_if_pending, fut, payload)
        logger.debug("bridge.resolve: id=%s → 전달", req_id)
        return True

    def heartbeat(self, req_id: str) -> bool:
        with self._lock:
            entry = self._pending.get(req_id)
            self._last_activity = time.monotonic()
            if entry is not None:
                # 연장하되 절대 상한(hard_deadline) 초과는 클램프 — 행 걸린 도구의 무한 연장 차단.
                entry["deadline"] = min(time.monotonic() + entry["initial"], entry["hard_deadline"])
        if entry is None:
            # 완료 후 지각 progress는 정상 — 노이즈 방지 위해 debug로만 남긴다.
            logger.debug("bridge.heartbeat: 대기 없음 id=%s (완료 후 지각 progress)", req_id)
            return False
        return True

    @property
    def pending_ids(self) -> list[str]:
        """현재 대기 중인 요청 id 목록(스레드 안전) — 수신 단 교차 로깅 + 턴 종료 게이트용.

        비어 있지 않다 == **클라이언트가 이 턴을 위해 아직 일하고 있다**. 오케스트레이터는
        이 값이 빌 때까지 턴을 끝내지 않는다(orchestrator._turn_can_end).
        """
        with self._lock:
            return list(self._pending.keys())

    @property
    def last_activity(self) -> float:
        """마지막 왕복 활동(request/resolve/heartbeat) 시각(monotonic)."""
        with self._lock:
            return self._last_activity

    async def wait_settled(self, grace: float, poll: float = 0.1) -> list[str]:
        """in-flight 위임 왕복이 끝날 때까지 유한 대기하고, 끝내 남은 id를 돌려준다.

        SDK 제너레이터를 aclose()하면 도구 handler가 통째로 취소되므로, **닫기 전에**
        진행 중인 왕복을 정산할 시간을 준다. 유예를 넘긴 것은 호출자가 포기하되,
        `request()`의 취소 경로가 클라에 `tool_cancel`을 보낸다.
        """
        if not self.pending_ids or grace <= 0:
            return self.pending_ids
        deadline = time.monotonic() + grace
        while True:
            pending = self.pending_ids
            if not pending or time.monotonic() >= deadline:
                return pending
            await asyncio.sleep(poll)

    def close(self) -> None:
        self._closed = True
        with self._lock:
            entries = list(self._pending.values())
            self._pending.clear()
        for entry in entries:
            fut = entry["future"]
            if not fut.done():
                entry["loop"].call_soon_threadsafe(
                    _set_exc_if_pending, fut, ConnectionError("connection_closed"))

    @property
    def is_closed(self) -> bool:
        return self._closed
