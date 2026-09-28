"""접속 로그의 반복 억제 — 같은 출처의 **신원 미보고** 접속을 30분에 한 줄만 남긴다.

## 왜 있는가

접속 로그(`deepassist.ws.access`)는 접속마다 한 줄이다. 신원을 보고하지 않는 클라(구버전 확장 ·
조회 불가)는 어느 사용자인지 가릴 수 없어 조치가 어렵고, 그런 클라가 재접속을 반복하면 같은
줄이 로그를 도배해 **다른 사용자의 접속 줄과 경고를 밀어낸다**(2026-09-28). 첫 줄은 그대로
남기고, 같은 출처의 반복은 창(기본 30분) 동안 세기만 하다가 창이 지난 뒤 첫 줄에 **생략한
횟수를 붙여** 남긴다 — 줄 수는 줄이되 "그동안 몇 번 왔는가"는 잃지 않는다.

⚠ 신원 미보고 접속은 기본적으로 **거절된다**(`config.REQUIRE_IDENTITY`, `handler.identity_rejection`)
  — 거절돼도 클라가 다시 붙으면 줄이 또 생기므로 억제기는 그대로 필요하다(클라는 4401을 보면
  자동 재연결을 멈추지만, 구버전 확장은 그 코드를 모르고 3회 더 두드린다). `REQUIRE_IDENTITY=0`
  이면 종전대로 받되 `접속 — 신원 미보고`로 남긴다. 어느 쪽이든 여기서 줄이는 것은 로그뿐이다.

## 소유

프로세스당 1개 — `app.state`가 소유하고 `WSHandler`가 생성자로 받는다(`ServerLoad`와 같은
취급, `deepassist/CLAUDE.md` "모듈 수준 가변 상태 금지"). 접속을 가로질러 세어야 하므로 연결
단위(`Session`)에 둘 수 없고, 그렇다고 모듈 전역에 두지도 않는다.

동기화는 `threading.Lock` — 이벤트 루프 안에서만 불리지만, 이 리포의 동기화 객체 규칙을
따른다(루트 `CLAUDE.md` "서버 코드 불변식").
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Hashable

# 같은 출처의 반복 줄을 다시 남기기까지의 창. 사용자 요구가 "30분에 1번"이다(2026-09-28).
DEFAULT_REPEAT_INTERVAL = 30 * 60.0


class RepeatSuppressor:
    """키별로 "창 안의 반복"을 세고, 창이 지나면 다시 통과시킨다.

    `admit(key)`는 `(통과 여부, 직전 창에서 생략한 횟수)`를 돌려준다. 통과하면 새 창이 열린다.
    창이 지난 뒤 처음 통과하는 호출에 **직전 창의 생략 횟수**가 실리므로, 호출부는 그 값을
    줄에 붙여 "그동안 N회"를 남길 수 있다.

    ⚠ 키는 출처마다 하나씩 늘 수 있다. 창이 닫힌 항목은 생략 횟수를 다음 통과 줄에 싣기 위해
      **한 창만큼 더** 보관하고, 그 뒤에는 걷어낸다 — 살아 있는 항목 수는 "최근 두 창 안에 온
      서로 다른 출처 수"를 넘지 않는다.
    """

    def __init__(self, interval: float = DEFAULT_REPEAT_INTERVAL,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if interval <= 0:
            raise ValueError("interval은 양수여야 한다")
        self._interval = float(interval)
        self._clock = clock
        self._lock = threading.Lock()
        # key → [창이 열린 시각, 창 안에서 생략한 횟수]
        self._windows: dict[Hashable, list] = {}

    @property
    def interval(self) -> float:
        return self._interval

    def admit(self, key: Hashable) -> tuple[bool, int]:
        now = self._clock()
        with self._lock:
            self._evict_stale(now)
            window = self._windows.get(key)
            if window is not None and now - window[0] < self._interval:
                # 창이 열려 있다 — 세기만 하고 통과시키지 않는다.
                window[1] += 1
                return False, 0
            skipped_before = window[1] if window is not None else 0
            self._windows[key] = [now, 0]
            return True, skipped_before

    def _evict_stale(self, now: float) -> None:
        """닫힌 지 한 창이 더 지난 항목을 걷어낸다 — 그 생략 횟수는 더 이상 실을 줄이 없다."""
        stale = [k for k, (opened, _) in self._windows.items()
                 if now - opened >= 2 * self._interval]
        for k in stale:
            del self._windows[k]
