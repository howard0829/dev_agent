"""CLI 생성 게이트 — 서버 전체에서 SDK CLI 프로세스를 **한 번에 하나씩**, 생성 사이에 이벤트 루프가 한 바퀴 돌게 띄운다.

**왜 있나.** SDK가 CLI를 띄우는 `SubprocessCLITransport.connect()` → `anyio.open_process`는 uvloop에서 libuv `uv_spawn`이고,
`uv_spawn`은 **루프 스레드에서** fork한 뒤 자식이 exec할 때까지 상태 파이프를 읽으며 동기로 기다린다. 동시에 준비된 턴 수십 개가
epoll로 돌아가지 않고 **한 루프 바퀴 안에서 연달아** 이 생성을 하면 생성 1회의 막힘(유휴 6ms · CPU 포화 시 중앙 26ms, 최대 183ms)이
그대로 더해져 루프가 1.4~2.2초 멈췄다 — 그동안 모든 사용자의 위임 왕복 · heartbeat · 중지 · PONG이 함께 멈춘다
(2026-11-28, 54연결 11/11회 재현 · 메인 스레드 strace로 확정, `memory/trouble_shootings/ws-transport.md`).
게이트는 생성 자체를 빠르게 하지 않는다 — **한 바퀴에 생성 하나**로 막힘을 생성 1회 크기로 묶어, 그 사이 루프가 다른 연결을 처리하게 한다.

**무엇을 감싸는가.** transport 인스턴스의 `connect`(그 안의 `anyio.open_process` 하나)다. SDK의 에이전트 동작은 건드리지 않는다
(언제 띄울지만 정한다 — 루트 CLAUDE.md "SDK가 하는 일을 재구현하지 않는다"). 세 경로가 모두 게이트를 지난다:
`orchestrator.run()`의 추가 지시 켬(`steer.build_tap_transport`) · 꺼짐(`plain_transport`) · `_synthesize`(`plain_transport`).
SDK가 스스로 transport를 만들면 감쌀 수 없으므로 꺼짐 · 종합 경로에서도 우리가 만든다 — 옵션은 SDK가 만들 때와 같게
SDK 자신의 `_configure_can_use_tool`을 거친다(`transport_options`).

⚠ `connect()` 안의 SDK 버전 확인(`claude -v`, 출력을 최대 2초 기다린다)은 `config._skip_sdk_version_probe`가 끈다 — 켜 두면 그 기다림까지
게이트 안에서 직렬화된다. SDK · CLI는 정확히 고정이라(`sdk_cli.py`) 이 확인은 중복이다.

⚠ 검증(§11): `SubprocessCLITransport(prompt=, options=)` 생성자 · `connect()`가 생성을 한 번 하는 것 · `InternalClient._process_query_inner`가
`transport.connect()`를 **정리 블록 밖에서** 부르는 것 · `_configure_can_use_tool`은 SDK 0.2.174 소스 기준이다.

되돌리면 안 되는 것:
⚠ 게이트는 `app.state`가 소유한다(모듈 수준 가변 상태 금지 — `ServerLoad`와 같은 방식). 연결은 `Session.spawn_gate`로 참조만 한다.
⚠ 생성 뒤 양보를 `connect()` 안의 `await`로 하지 않는다 — 그 `await`에서 취소되면 SDK가 `connect()`를 정리 블록 밖에서 불러 방금 띄운 CLI가
  닫히지 않고 남는다. 잠금을 **한 틱 뒤에** 푼다(`call_later`) — `connect()`는 생성이 끝나자마자 돌아온다.
⚠ 잠금은 `asyncio.Lock`이다(리포 규칙 "동기화 객체는 threading 계열"의 예외). `connect()`는 언제나 서버 루프의 실행 태스크에서
  불리고(`_sdk_query`는 그 루프에서 돈다), 기다림이 루프를 막으면 안 되기 때문이다. 다른 루프에서 불리면 게이트 없이 띄우고 WARNING을 남긴다.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

_TICK_SECONDS = 0.001
"""생성 뒤 다음 생성까지 최소 간격 — 타이머로 루프가 epoll을 한 번 거치게 한다(개입 실험과 같은 값, 2026-11-28)."""

_WAIT_WARN_SECONDS = 10.0


class SpawnGate:
    """서버 하나의 CLI 생성 차례. `app.state.spawn_gate`가 소유한다."""

    def __init__(self) -> None:
        self._lock: asyncio.Lock | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self.spawned = 0
        self.waiting = 0
        self.max_waiting = 0
        self.max_wait_seconds = 0.0

    def snapshot(self) -> dict:
        """`/api/health`용 관측값 — 상한이 아니다."""
        return {"spawned": self.spawned, "waiting": self.waiting, "max_waiting": self.max_waiting,
                "max_wait_seconds": round(self.max_wait_seconds, 3)}

    async def run(self, connect) -> Any:
        """`connect()`를 차례가 오면 부른다. 생성이 끝나면 곧바로 돌아오고, 차례는 한 틱 뒤에 다음으로 넘어간다."""
        loop = asyncio.get_running_loop()
        if self._lock is None:
            self._lock, self._loop = asyncio.Lock(), loop
        if loop is not self._loop:
            logger.warning("CLI 생성 게이트 — 다른 이벤트 루프에서 불렸다 · 게이트 없이 띄운다")
            return await connect()
        t0 = time.monotonic()
        self.waiting += 1
        self.max_waiting = max(self.max_waiting, self.waiting)
        try:
            await self._lock.acquire()
        finally:
            self.waiting -= 1
        waited = time.monotonic() - t0
        self.max_wait_seconds = max(self.max_wait_seconds, waited)
        if waited >= _WAIT_WARN_SECONDS:
            logger.warning("CLI 생성 차례를 %.1fs 기다렸다(대기 %d) — 동시에 시작한 턴이 많다", waited, self.waiting)
        try:
            return await connect()
        finally:
            self.spawned += 1
            loop.call_later(_TICK_SECONDS, self._lock.release)


def gated(transport: Any, gate: SpawnGate | None) -> Any:
    """transport의 `connect`를 게이트를 거치게 바꿔 끼운다(인스턴스 속성). 게이트나 transport가 없으면 그대로 둔다."""
    if gate is None or transport is None:
        return transport
    connect = transport.connect

    async def gated_connect() -> None:
        await gate.run(connect)

    transport.connect = gated_connect
    return transport


def transport_options(options: Any) -> Any:
    """SDK가 transport를 스스로 만들 때 거치는 옵션 조정(`_configure_can_use_tool` — 승인 콜백이 있으면 권한 요청을 stdio로)을 똑같이 거친다.
    ⚠ SDK import — `run()` 안에서만 부른다."""
    from claude_agent_sdk._internal.client import _configure_can_use_tool
    return _configure_can_use_tool(options)


def plain_transport(prompt: Any, options: Any) -> Any:
    """SDK가 `transport` 없이 만들었을 것과 같은 transport. ⚠ SDK import — `run()` 안에서만 부른다."""
    from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
    return SubprocessCLITransport(prompt=prompt, options=transport_options(options))
