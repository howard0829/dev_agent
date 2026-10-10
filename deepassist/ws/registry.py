"""세션 id의 소유 연결 — 프로세스 단위 등록부(설계 docs/design/client-owned-transcript.html D6 · §07).

세션 id의 소유는 **모든 연결에 걸친 사실**이라 연결이 가질 수 없다. `main.py`가 하나 만들어
`app.state`에 두고 `WSHandler`가 생성자로 받는다(`ServerLoad`와 같은 방식 — 모듈 수준 상태 금지).

왜 필요한가: 재접속은 옛 연결의 정리보다 빠르다. 중재가 없으면 옛 연결의 `release()`가 새 연결이
막 복원한 작업 사본을 지운다(회수가 세션 id로 찾기 때문). 그래서 세션 id를 제시한 새 연결이 오면
옛 연결을 닫고(4409) **정리가 끝난 뒤에** 복원한다.

- ⚠ 퇴거는 **같은 사번**의 연결끼리만 한다(설계 §18 R2). 사번은 인증이 아니지만, 세션 id 하나로 남의
  턴을 끊는 실수·오작동을 막는다. 사번이 없는 쪽이 있으면 거절(`foreign`).
- 표를 지키는 잠금은 `threading.Lock`(리포 규칙). 대기(`detached`)는 수신 루프와 같은 루프의 이벤트다.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import dataclass, field
from typing import Callable

logger = logging.getLogger(__name__)

EVICT_CLOSE_CODE = 4409          # 클라 ws-client.ts `EVICTED_CLOSE_CODE`와 한 세트


@dataclass
class _Conn:
    close_cb: Callable[[], None]
    emp_no: str
    detached: asyncio.Event = field(default_factory=asyncio.Event)


class SessionRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owner: dict[str, str] = {}       # 세션 id → 연결 id
        self._conns: dict[str, _Conn] = {}     # 연결 id → 퇴거 콜백·사번·종료 이벤트
        # 세션 id → 지금 그 id를 복원하려는 연결. 소유(claim)는 파일을 붙인 뒤에야 생기므로, 그 전에 같은 id를
        # 복원하려는 연결이 둘이면 옛 연결의 퇴거를 함께 기다리다 둘 다 진행해 나중 쪽이 `exists`로 졌다 —
        # 살아 있는 쪽이 지는 경우가 10번 중 6번(2026-10-11 검증). 나중에 온 요청이 앞의 요청도 퇴거한다.
        self._pending: dict[str, str] = {}

    def attach(self, conn_id: str, close_cb: Callable[[], None], emp_no: str = "") -> None:
        """연결 시작. `close_cb`는 그 연결의 실행 태스크를 먼저 취소하고 소켓을 닫는다."""
        with self._lock:
            self._conns[conn_id] = _Conn(close_cb, (emp_no or "").strip())

    def claim(self, sid: str, conn_id: str) -> None:
        """이 연결이 그 세션 id의 resume 주인이다(`note_sdk_session` · 복원 성공)."""
        with self._lock:
            self._owner[sid] = conn_id
            if self._pending.get(sid) == conn_id:
                self._pending.pop(sid, None)

    def owner_of(self, sid: str) -> str | None:
        with self._lock:
            return self._owner.get(sid)

    def owned_by_other(self, sid: str, conn_id: str) -> bool:
        """`release()`가 지우기 전에 확인한다 — **다른 연결이 claim한 것만** 건너뛴다.

        소유자가 없는 id(서브에이전트 id는 claim하지 않는다)는 종전대로 자기 것으로 보고 지운다 —
        "자기 소유인 것만"으로 쓰면 서브에이전트 기록이 서버에 남는다(설계 §18 R1).
        """
        with self._lock:
            owner = self._owner.get(sid)
        return owner is not None and owner != conn_id

    async def evict(self, sid: str, requester: str, timeout: float) -> str:
        """그 세션 id를 쥔 다른 연결 — 그리고 그 id를 먼저 복원하려던 다른 연결 — 을 닫고 정리가 끝날 때까지
        기다린다. 성공하면 요청한 연결이 그 id의 복원 예약을 쥔다(`claim` 또는 `release_pending`이 푼다).

        반환: "" 성공(또는 주인 없음) · "foreign" 사번이 다르다 · "busy" 제한 시간 안에 끝나지 않았다.
        """
        with self._lock:
            asker = self._conns.get(requester)
            victims: list[tuple[str, _Conn]] = []
            for who in (self._owner.get(sid), self._pending.get(sid)):
                if who is None or who == requester or any(v[0] == who for v in victims):
                    continue
                conn = self._conns.get(who)
                if conn is None:               # 연결은 이미 끝났는데 표가 남았다 — 정리한다
                    if self._owner.get(sid) == who:
                        self._owner.pop(sid, None)
                    if self._pending.get(sid) == who:
                        self._pending.pop(sid, None)
                    continue
                if not asker or not asker.emp_no or asker.emp_no != conn.emp_no:
                    return "foreign"
                victims.append((who, conn))
            self._pending[sid] = requester
        for _, victim in victims:
            logger.info("세션 %s를 쥔(또는 복원하려던) 옛 연결을 닫는다(4409) — 새 연결의 복원을 위해", sid)
            try:
                victim.close_cb()
            except Exception:  # noqa: BLE001 — 닫기 실패는 아래 대기 시간 초과로 드러난다
                logger.exception("옛 연결 닫기 실패")
        waits = [asyncio.ensure_future(v.detached.wait()) for _, v in victims]
        try:
            _, pending = (await asyncio.wait(waits, timeout=timeout)) if waits else (set(), set())
        finally:
            for w in waits:                    # 취소(복원 중단)·시간 초과 어느 쪽이든 남기지 않는다
                if not w.done():
                    w.cancel()
        if pending:
            logger.warning("옛 연결 정리가 %.0fs 안에 끝나지 않았다 — 복원 거절(busy) (세션 %s)",
                           timeout, sid)
            self.release_pending(sid, requester)
            return "busy"
        with self._lock:
            if self._pending.get(sid) != requester:
                return "busy"                  # 그사이 더 나중 요청이 이 예약을 가져갔다(이 연결도 곧 닫힌다)
        return ""

    def release_pending(self, sid: str, conn_id: str) -> None:
        """복원이 실패·중단됐다 — 그 연결의 예약을 푼다."""
        with self._lock:
            if self._pending.get(sid) == conn_id:
                self._pending.pop(sid, None)

    def detach(self, conn_id: str) -> None:
        """연결의 `finally` 맨 끝 — `release()`가 끝난 뒤. 대기 중인 퇴거를 깨운다."""
        with self._lock:
            conn = self._conns.pop(conn_id, None)
            for sid in [s for s, c in self._owner.items() if c == conn_id]:
                self._owner.pop(sid, None)
            for sid in [s for s, c in self._pending.items() if c == conn_id]:
                self._pending.pop(sid, None)
        if conn is not None:
            conn.detached.set()
