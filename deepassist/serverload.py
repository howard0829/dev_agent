"""서버 부하 게이지 — 지금 몇 명이 붙어 있고, 몇 턴이 도는가.

## 왜 필요한가

서버는 **워크스테이션 1대·단일 이벤트 루프**에 모든 사용자를 태운다(루트 `CLAUDE.md`
"배포 토폴로지"). 그런데 `/api/health`는 그동안 **설정값만** 돌려줬다 — 모델·base_url·
keepalive처럼 `.env`를 보면 알 수 있는 것들이다. 정작 "지금 몇 명이 붙어 있나",
"동시에 몇 턴이 도나"는 서버 자신도 몰랐고, 그래서 **"몇 명까지 초대해도 되는가"**에
답할 근거가 없었다.

이 모듈은 그 관측만 한다. **막지 않는다.** 동시 실행 상한·사용자별 쿼터는 이 수치를
**실측한 뒤에** 정하는 것이지, 값을 추측해 먼저 거는 것이 아니다(리포 최우선 원칙 —
"원인을 한 문장으로 쓸 수 있을 때 고친다"). 상한을 걸 때 판단 근거가 될 값이
`sessions_peak`·`turns_peak`다.

## 모듈 수준 가변 상태 금지 규칙과의 관계

`deepassist/CLAUDE.md`는 모듈 수준 가변 상태(전역 dict·캐시·**카운터**)를 금지한다.
금지의 이유는 **한 세션의 값이 다른 세션으로 새는 것**이다. 여기 수치는 성질이 다르다 —
세션 하나의 값이 아니라 **모든 세션에 걸친 합**이라 애초에 세션이 소유할 수 없다.

그래서 이 모듈은 상태를 **모듈에 두지 않는다.** 값은 `ServerLoad` 인스턴스가 들고,
그 인스턴스는 `main.py`의 `app.state`가 소유한다(프로세스 1개 = 게이지 1개). `WSHandler`는
생성자로 **받아서** 쓴다 — 여기서 꺼내 가지 않는다. 세션별 값은 종전대로 `Session`이
소유하며, 그것을 이리로 옮기지 말 것.

⚠ 동기화는 `threading.Lock`이다. SDK가 in-process MCP handler를 `WSHandler`와 **다른
이벤트 루프/스레드**에서 부를 수 있어(`ws/bridge.py`), 루프에 묶인 `asyncio.Lock`은 깨진다.
지금 갱신 지점은 모두 소유 루프 위에 있지만, 이 규칙은 리포 전역이라 여기서도 따른다.
"""

from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger(__name__)


class ServerLoad:
    """프로세스 전체의 동시 접속·동시 턴 게이지.

    수치는 두 종류다.

    - **현재값**(`sessions`·`turns_active`) — 지금 이 순간. 살아있는 접속에서만 올라간다.
    - **최고값**(`sessions_peak`·`turns_peak`) — 기동 이후 최대. 파일럿 규모를 정하는 값은
      현재값이 아니라 이쪽이다. health를 찔러 본 순간이 마침 한가했을 뿐인 경우를 거른다.

    `turns_total`은 기동 이후 시작된 턴의 누계다 — 사용량의 대략적인 규모를 기동 시각
    (`uptime_seconds`)과 함께 읽으면 별도 저장소 없이도 "하루에 몇 턴인가"가 나온다.
    ⚠ 재기동하면 전부 0으로 돌아간다. **영속 통계가 아니다** — 그쪽은
    `docs/design/auth-and-analytics.md`의 티어 1이 담당한다.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._sessions = 0
        self._turns = 0
        self._sessions_peak = 0
        self._turns_peak = 0
        self._turns_total = 0

    # ── 접속 ──────────────────────────────────────────────────────────
    def session_opened(self) -> None:
        with self._lock:
            self._sessions += 1
            if self._sessions > self._sessions_peak:
                self._sessions_peak = self._sessions

    def session_closed(self) -> None:
        with self._lock:
            self._sessions = self._drop(self._sessions, "sessions")

    # ── 턴 ────────────────────────────────────────────────────────────
    def turn_started(self) -> None:
        with self._lock:
            self._turns += 1
            self._turns_total += 1
            if self._turns > self._turns_peak:
                self._turns_peak = self._turns

    def turn_ended(self) -> None:
        with self._lock:
            self._turns = self._drop(self._turns, "turns")

    @staticmethod
    def _drop(value: int, what: str) -> int:
        """1 감소. 0 미만으로 내려가려 하면 **경고를 남기고** 0으로 접는다.

        음수는 짝이 안 맞는 기장(記帳) 버그이지 정상 상태가 아니다. 조용히 접으면
        게이지가 그럴듯한 값을 계속 보여줘서 버그가 영영 안 보인다 — 그래서 접되
        기본 레벨(WARNING)에서 보이게 남긴다.
        """
        if value <= 0:
            logger.warning("부하 게이지 %s가 0 아래로 내려가려 했다 — 증감 짝이 맞지 않는다", what)
            return 0
        return value - 1

    # ── 조회 ──────────────────────────────────────────────────────────
    def snapshot(self) -> dict:
        """health가 그대로 내보낼 형태. 락을 짧게 잡고 값만 복사한다."""
        with self._lock:
            return {
                "sessions": self._sessions,
                "turns_active": self._turns,
                "sessions_peak": self._sessions_peak,
                "turns_peak": self._turns_peak,
                "turns_total": self._turns_total,
                "uptime_seconds": round(time.time() - self._started_at, 1),
            }
