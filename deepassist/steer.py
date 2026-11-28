"""실행 중 추가 지시(mid-turn steering) — 채널 · lifecycle tap · 버전 게이트.

설계: docs/design/mid-turn-steering.html (D1~D16) · 실측: tools/harness/steer_phase0.py.

전달 자체는 **CLI 명령 큐**가 한다(D1 — 서버는 끼워 넣을 시점과 문구를 정하지 않는다). 이 모듈이 맡는 것은 셋이다.
- `SteerChannel` — 실행 태스크 하나의 추가 지시 통로. SDK 입력 스트림(`stream()`)을 턴 수명 동안 열어 두고,
  handler가 넣은 메시지를 흘리며, CLI의 `command_lifecycle`로 항목 상태를 갱신한다. **실행 태스크가 소유**한다(D10) —
  `Session.active_steer`는 참조일 뿐이고 `begin_turn`이 비우지 않는다.
- `build_tap_transport` — lifecycle 프레임은 최상위 `type: "command_lifecycle"`이라 **SDK 파서가 버린다**(0단계 실측 F6·F9).
  `SubprocessCLITransport`를 상속해 `read_messages()`에서 먼저 보고 **SDK로 넘기지 않는다**(D15 — 2026-11-09 개정, `is_lifecycle_frame`). SDK 의존이라 함수 안에서 import한다.
- `steer_supported()` — 노브 + 설치 SDK 버전(0단계를 통과한 하한). SDK를 import하지 않는다(루프에서 부른다).

되돌리면 안 되는 것:
⚠ 상태는 앞으로만 간다 — 늦게 온 프레임이 종결된 항목을 되돌리지 않는다(§09).
⚠ `close()`는 동기·멱등이다 — 게이트 판정과 같은 동기 구간에서 불려야 메시지가 새지 않는다(D7).
⚠ `accepted`인 채 `queued`가 오지 않으면 `STEER_QUEUE_TIMEOUT` 안에 `dropped/unsupported`로 마감하고 채널을 닫는다(D12 ①) —
  SDK의 `stream_input` 태스크가 죽었거나 lifecycle이 끊긴 경우를 drain 예산(30분)까지 끌지 않기 위해서다.
⚠ 본문은 로그에 남기지 않는다(id·길이·상태만).
"""
from __future__ import annotations

import asyncio
import collections
import functools
import logging
import re
import time
import uuid
from typing import Any, Callable

from . import config

logger = logging.getLogger(__name__)

# 0단계 실측을 통과한 SDK 하한(2026-10-11 · claude-agent-sdk 0.2.160 + 번들 CLI 2.1.283). `requirements.txt` 하한과
# 한 세트다 — `tests/test_sdk_version_gate.py`가 대조한다. SDK·CLI를 올리면 `tools/harness/steer_phase0.py`를 다시 돈다.
_SDK_MIN_FOR_STEER = (0, 2, 160)

# 게이트 사유가 `steer`뿐일 때의 무활동 상한(초, D12 ②). 서브에이전트 drain 예산(30/60분)을 쓰지 않는다 —
# 추가 지시는 사용자가 직접 유발한 것이라 체감 대기가 짧아야 한다. `_NOTIFICATION_FOLLOWUP_SECONDS`와 같은 급.
STEER_IDLE_SECONDS = 180.0

# CLI command_lifecycle의 종결 상태(F6). 이 뒤에는 상태가 바뀌지 않는다.
TERMINAL_STATES = frozenset(("completed", "cancelled", "discarded", "refused"))
# 와이어 상태의 순서(§09 "상태는 앞으로만"). 종결 상태끼리는 같은 순위다.
_ORDER = {"accepted": 0, "queued": 1, "started": 2,
          "completed": 3, "cancelled": 3, "discarded": 3, "refused": 3, "dropped": 3, "rejected": 3}
# lifecycle 상태 → 와이어 상태(§06). 종결 실패는 `dropped`에 사유로 싣는다.
_LIFECYCLE_TO_WIRE = {"queued": ("queued", None), "started": ("started", None), "completed": ("completed", None),
                      "cancelled": ("dropped", "cancelled"), "discarded": ("dropped", "discarded"),
                      "refused": ("dropped", "refused")}

_ID_RE = re.compile(r"^[0-9A-Za-z-]{8,64}$")

StatusCallback = Callable[[str, str, "str | None"], None]


def parse_version(text: str | None) -> tuple[int, int, int] | None:
    from .subagent import parse_version as _pv
    return _pv(text)


@functools.lru_cache(maxsize=1)
def sdk_meets_floor() -> bool:
    """설치 SDK가 0단계를 통과한 하한 이상인가 — **버전**으로만 본다(SDK를 import하지 않는다)."""
    from .subagent import installed_sdk_version
    v = parse_version(installed_sdk_version())
    return v is not None and v >= _SDK_MIN_FOR_STEER


def steer_supported() -> bool:
    """이 인스턴스가 추가 지시를 광고·수신하는가 — 노브 + 설치 버전. 광고(`session_init`)와 수신 분기가 **같은 판정식**을 쓴다."""
    return bool(config.STEER) and sdk_meets_floor()


def steer_limits() -> dict:
    """`session_init.config.steer_limits` — 클라의 사전 검사용. 값의 SSOT는 config.py."""
    return {"max_chars": config.STEER_MAX_CHARS, "max_per_turn": config.STEER_MAX_PER_TURN}


def new_id() -> str:
    return uuid.uuid4().hex


class SteerItem:
    """추가 지시 한 건의 상태. 본문은 SDK로 흘릴 때까지만 든다."""
    __slots__ = ("id", "text", "state", "reason", "accepted_at", "queued_at", "started_at")

    def __init__(self, sid: str, text: str):
        self.id = sid
        self.text: str | None = text
        self.state = "accepted"
        self.reason: str | None = None
        self.accepted_at = time.monotonic()
        self.queued_at: float | None = None
        self.started_at: float | None = None

    @property
    def terminal(self) -> bool:
        return _ORDER.get(self.state, 0) >= 3

    def wire(self) -> dict:
        d = {"id": self.id, "state": self.state}
        if self.reason:
            d["reason"] = self.reason
        return d


class SteerChannel:
    """실행 태스크 하나의 추가 지시 통로(설계 §07).

    `on_status(id, state, reason)`는 항목 상태가 바뀔 때마다 불린다 — handler가 `bridge.send_soon(steer_status)`를 건다.
    `submit`·`on_lifecycle`·`stream`·`close`는 모두 서버 이벤트 루프에서 돈다(F12 — SDK가 입력 스트림과 transport 읽기를
    `query()`와 같은 루프의 태스크로 돌린다). 그래서 `asyncio.Event`로 충분하다.
    """

    def __init__(self, first_uuid: str, *, max_chars: int, max_per_turn: int, queue_timeout: float,
                 on_status: StatusCallback | None = None):
        self.first_uuid = first_uuid
        self.max_chars = max_chars
        self.max_per_turn = max_per_turn
        self.queue_timeout = queue_timeout
        self.on_status = on_status
        self.items: dict[str, SteerItem] = {}
        self._pending: collections.deque[SteerItem] = collections.deque()
        self._wake = asyncio.Event()
        self.closed_reason: str | None = None
        self.first_started = False
        self.unsupported = False
        self.n_accepted = 0

    # ── 상태 ──
    @property
    def closed(self) -> bool:
        return self.closed_reason is not None

    def _rejection_for_closed(self) -> str:
        if self.closed_reason in ("stopped", "unsupported"):
            return self.closed_reason
        return "turn_ending"

    def _set(self, item: SteerItem, state: str, reason: str | None = None) -> bool:
        """상태 전이 — 앞으로만. 바뀌었으면 True."""
        if _ORDER.get(state, 0) < _ORDER.get(item.state, 0) or item.terminal:
            return False
        if state == item.state and reason == item.reason:
            return False
        item.state, item.reason = state, reason
        if state == "queued":
            item.queued_at = time.monotonic()
        elif state == "started":
            item.started_at = time.monotonic()
        if self.on_status is not None:
            try:
                self.on_status(item.id, state, reason)
            except Exception:  # noqa: BLE001 — 통지 실패가 채널을 죽이면 안 된다
                logger.exception("steer_status 통지 실패 (id=%s state=%s)", item.id, state)
        return True

    # ── handler 쪽 ──
    def submit(self, sid: Any, text: Any) -> str | None:
        """추가 지시 수락. None이면 accepted, 아니면 거절 사유(§06). 같은 id의 재전송은 멱등이다."""
        if not isinstance(sid, str) or not _ID_RE.match(sid):
            return "bad_id"
        if sid in self.items:
            return None if self.items[sid].state != "rejected" else (self.items[sid].reason or "bad_id")
        if self.closed:
            return self._rejection_for_closed()
        if not isinstance(text, str) or not text.strip():
            return "bad_id"
        if len(text) > self.max_chars:
            return "too_long"
        if self.n_accepted >= self.max_per_turn:
            return "too_many"
        item = SteerItem(sid, text)
        self.items[sid] = item
        self.n_accepted += 1
        self._pending.append(item)
        self._wake.set()
        logger.info("추가 지시 수락 — id=%s · %d자 · 이 턴 %d/%d건", sid, len(text), self.n_accepted, self.max_per_turn)
        return None

    def close(self, reason: str) -> list[SteerItem]:
        """창을 닫는다(동기·멱등). 아직 SDK로 흘리지 않은 항목은 `dropped`가 된다. 돌려주는 것은 이번에 마감한 항목."""
        if self.closed:
            return []
        self.closed_reason = reason
        self._wake.set()
        dropped: list[SteerItem] = []
        drop_reason = "stopped" if reason == "stopped" else ("unsupported" if reason == "unsupported" else "turn_ending")
        for item in list(self._pending):
            if self._set(item, "dropped", drop_reason):
                dropped.append(item)
        self._pending.clear()
        for item in self.items.values():
            item.text = None
        return dropped

    def mark_unsupported(self, why: str) -> None:
        """D11 감시선 — lifecycle이 오지 않는다. WARNING으로 드러내고(숨기지 않는다) 채널을 닫는다."""
        if self.unsupported:
            return
        self.unsupported = True
        logger.warning("추가 지시 lifecycle을 받지 못했다(%s) — 이 턴의 추가 지시를 받지 않는다. /api/health의 "
                       "sdk_version·cli로 실행 SDK·CLI가 requirements.txt 고정 버전인지 확인할 것(설계 D11·K1)", why)
        for item in self.items.values():
            if not item.terminal:
                self._set(item, "dropped", "unsupported")
        self.close("unsupported")

    def expire(self, now: float | None = None) -> None:
        """accepted 뒤 queue_timeout 안에 `queued`가 오지 않은 항목을 마감한다(D12 ①). 루프 폴링마다 부른다."""
        now = time.monotonic() if now is None else now
        for item in list(self.items.values()):
            if item.state == "accepted" and now - item.accepted_at > self.queue_timeout:
                self.mark_unsupported(f"accepted 뒤 {self.queue_timeout:.0f}s 안에 queued 없음 — id={item.id}")
                return

    def has_unfinished(self) -> bool:
        """받았지만 종결되지 않은 추가 지시가 있는가 — 게이트 사유 `steer`(D6). 만료 검사를 함께 한다."""
        self.expire()
        return any(not item.terminal for item in self.items.values())

    # ── transport 쪽 ──
    def on_lifecycle(self, command_uuid: Any, state: Any) -> SteerItem | None:
        """CLI `command_lifecycle` 프레임. 모르는 uuid는 무시한다(중지된 옛 턴의 늦은 프레임 포함)."""
        if command_uuid == self.first_uuid:
            if state == "started":
                self.first_started = True
            return None
        item = self.items.get(command_uuid) if isinstance(command_uuid, str) else None
        if item is None:
            return None
        mapped = _LIFECYCLE_TO_WIRE.get(str(state))
        if mapped is None:
            logger.info("모르는 lifecycle 상태 %r (id=%s) — 무시(§11 관측)", state, item.id)
            return item
        self._set(item, *mapped)
        return item

    # ── SDK 쪽 ──
    def first_message(self, text: str) -> dict:
        """첫 사용자 메시지 — 문자열 경로와 같은 형태에 uuid만 더한다(D5 · P0-12로 본문 동일 확인)."""
        return {"type": "user", "message": {"role": "user", "content": text},
                "parent_tool_use_id": None, "session_id": "", "uuid": self.first_uuid}

    @staticmethod
    def _to_sdk(item: SteerItem) -> dict:
        """추가 지시 메시지(D5). `origin`은 필수다 — 없으면 사용자 발화가 아니라 system 메시지로 들어간다(F13)."""
        return {"type": "user", "message": {"role": "user", "content": item.text or ""},
                "parent_tool_use_id": None, "session_id": "", "uuid": item.id,
                "priority": "next", "origin": {"kind": "human"}}

    async def stream(self, first: dict):
        """SDK에 넘기는 입력 스트림(D2). 첫 메시지를 낸 뒤 `close()`될 때까지 추가 지시를 흘린다."""
        yield first
        while True:
            while self._pending:
                item = self._pending.popleft()
                msg = self._to_sdk(item)
                item.text = None
                yield msg
            if self.closed:
                return
            await self._wake.wait()
            self._wake.clear()

    # ── 요약 ──
    def summary(self) -> list[dict]:
        """`agent_complete.steers`(§06). 종결되지 않은 항목은 `dropped`로 적는다 — 닫힌 뒤에만 부른다."""
        out = []
        for item in self.items.values():
            if not item.terminal:
                self._set(item, "dropped", "stopped" if self.closed_reason == "stopped" else "turn_ending")
            out.append(item.wire())
        return out

    def counts(self) -> tuple[int, int, int]:
        """턴 요약용 (수락, 전달, 유실) — `summary()`(= `agent_complete.steers`)와 **같은 규칙**으로 센다.

        ⚠ 턴 요약 로그는 `finish_turn`이 `summary()`로 미종결을 `dropped`로 확정하기 **전에** 찍힌다. 닫힌 채널에서 종결되지
        않은 항목(queued·started 등 이미 CLI로 흘린 것)을 여기서 유실로 세지 않으면, 중지한 턴의 로그가 "유실 0"으로 남아
        와이어와 다른 말을 했다(2026-10-12 실 동작 검증). 그래서 상태를 바꾸지 않고 summary()가 줄 상태를 계산해 센다.
        """
        def final(i: SteerItem) -> str:
            return i.state if (i.terminal or not self.closed) else "dropped"
        states = [final(i) for i in self.items.values()]
        delivered = sum(1 for s in states if s in ("started", "completed"))
        dropped = sum(1 for s in states if s == "dropped")
        return self.n_accepted, delivered, dropped


def build_tap_transport(prompt, options, on_lifecycle: Callable[[Any, Any], Any]):
    """`query(transport=…)`에 넘길 transport(D15). ⚠ SDK import — `run()` 안에서만 부른다.

    같은 `options`로 **직접 생성**하므로 CLI 플래그는 상속한 생성자가 그대로 만든다(SDK 문서의 "custom transport에는
    옵션이 적용되지 않는다"는 SDK가 만들어 주지 않는다는 뜻이다). 옵션은 SDK가 스스로 만들 때와 같은 조정
    (`spawn_gate.transport_options` — 승인 콜백이 있으면 권한 요청을 stdio로)을 거친다. 2026-11-28 전에는 날 옵션으로 만들어,
    승인 도구(`DEEPASSIST_APPROVAL_TOOLS`, 기본 꺼짐)를 켠 서버에서 추가 지시가 켜진 턴의 CLI에 `--permission-prompt-tool stdio`가 빠졌다.
    CLI 생성 차례는 호출자가 `spawn_gate.gated`로 건다. ⚠ 검증(§11): `SubprocessCLITransport(prompt, options)`
    생성자와 `read_messages()`가 dict를 yield하는 것은 0.2.160 소스 기준이다(K11).
    """
    from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
    from .spawn_gate import transport_options

    class LifecycleTapTransport(SubprocessCLITransport):
        async def read_messages(self):
            async for data in super().read_messages():
                if is_lifecycle_frame(data):
                    try:
                        on_lifecycle(data.get("command_uuid"), data.get("state"))
                    except Exception:  # noqa: BLE001 — 읽기 루프를 죽이지 않는다
                        logger.exception("lifecycle 처리 실패 — 프레임은 SDK로 넘기지 않는다")
                    continue
                yield data

    return LifecycleTapTransport(prompt=prompt, options=transport_options(options))


def is_lifecycle_frame(data: Any) -> bool:
    """CLI `command_lifecycle` 프레임인가 — tap이 **소비하고 SDK로 넘기지 않는** 프레임(D15 2026-11-09 개정).

    SDK 파서는 이 최상위 type을 어차피 버린다(F9). 그런데 파서 앞의 `Query._read_messages`(SDK 0.2.174)는 "오류 결과 뒤에 다른
    프레임이 오면 대화가 진행된 것"으로 보고 `_last_error_result`를 지운다. 첫 메시지의 lifecycle `completed`가 오류 ResultMessage
    바로 뒤에 오므로, 넘기면 SDK가 CLI의 비정상 종료를 오류 결과의 부산물(`ResultError`)로 묶지 못하고 맨 `ProcessError` + ERROR 로그
    ("Fatal error in message reader")로 낸다 — 오류 턴마다 서버 로그에 ERROR와 트레이스백이 남았다(`server_stability.py faults`, 2026-11-09).
    종전에 흘린 이유는 "SDK 스트림을 바꾸지 않는다"였으나 SDK의 어떤 기능도 이 프레임을 쓰지 않는다(SDK 소스에 `command_lifecycle` 없음).
    """
    return isinstance(data, dict) and data.get("type") == "command_lifecycle"
