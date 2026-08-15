"""`agent_text` 발송 한 곳 — 세그먼트 식별·채널 분리·델타 병합.

## 왜 한 곳인가

텍스트는 두 경로로 온다: **완결 `AssistantMessage`의 TextBlock**(기본)과 **`StreamEvent`의
토큰 델타**(`DEEPASSIST_STREAM_PARTIAL`). 두 경로가 각자 발송하면 같은 문장이 두 번 나가거나
(중복) 한 번도 안 나간다(누락). 여기로 모아 **중복 억제 규칙 하나**로 판정한다.

## 중복 억제 규칙

> 델타로 이미 내보낸 텍스트 블록은 완결 메시지에서 **다시 보내지 않는다.**

메시지 안에서 텍스트 블록의 순서는 두 경로가 동일하므로, "이번 메시지에서 델타로 나간 텍스트
블록 수"만 세면 된다. 스트리밍이 꺼져 있으면 그 수가 항상 0이라 종전과 완전히 같은 동작이 된다
— 규칙이 **어느 쪽이든 옳게** 동작한다(설계안 §08).

## 델타 병합 (타이머 없음)

토큰마다 WS 프레임을 보내면 다중 클라 서버의 이벤트 루프가 프레임 생성에 잠식된다. 그렇다고
백그라운드 flush 태스크를 세션마다 띄우면 그 자체가 부하이자 취소 처리 대상이 된다. 그래서
**타이머를 쓰지 않고**, 델타가 도착할 때마다 "누적 크기 / 경과 시간"을 보고 흘려보낸다.
남는 꼬리는 블록 종료·메시지 종료·턴 종료에서 flush하므로 **버퍼에 갇히는 텍스트는 없다.**
"""

from __future__ import annotations

import logging
import time

from . import config
from .protocol import MessageType as MT
from .reasoning import ANSWER, ThinkSplitter

logger = logging.getLogger(__name__)

# 이 크기를 넘으면 창이 안 찼어도 보낸다 — 긴 코드블록이 한 번에 쏟아질 때 지연을 막는다.
_FLUSH_CHARS = 400


class AgentTextEmitter:
    """턴 하나의 텍스트 발송 상태. **세션이 소유한다**(모듈 전역 상태 금지)."""

    def __init__(self, session) -> None:
        self._session = session
        # 현재 메시지에서 델타로 내보낸 **텍스트 블록 수**(중복 억제의 근거).
        self._streamed_blocks = 0
        # 스트림 content block index → 그 블록의 분리기·현재 세그먼트 상태.
        self._blocks: dict[int, dict] = {}
        # 아직 보내지 않은 조각들 — [(block_id, channel, text)] 순서 보존.
        self._pending: list[list] = []
        self._pending_chars = 0
        self._pending_since = 0.0

    # ── 완결 경로(비스트리밍 기본) ──
    async def emit_block(self, text: str, seq: int) -> None:
        """완결 `AssistantMessage`의 `seq`번째 텍스트 블록을 발송한다.

        `seq`가 이미 델타로 나간 범위면 **건너뛴다**(중복 억제). 델타는 텍스트를 버리지 않고
        모아 보내기만 하므로, 그 블록은 화면에 이미 완전한 상태다.
        """
        if seq < self._streamed_blocks:
            return
        if not text:
            return
        # 완결 텍스트는 상태를 이어갈 필요가 없다(블록 전문이 한 번에 온다).
        splitter = ThinkSplitter()
        parts = splitter.feed(text) + splitter.close()
        for channel, chunk in parts:
            if not chunk:
                continue
            await self._send(self._session.next_text_block_id(), channel, chunk, delta=False)

    # ── 델타 경로(STREAM_PARTIAL) ──
    async def stream_delta(self, index: int, text: str) -> None:
        """`content_block_delta`의 `text_delta` 한 조각."""
        if not text:
            return
        entry = self._blocks.get(index)
        if entry is None:
            # 이 블록의 첫 델타 — 텍스트 블록 하나가 새로 시작됐다는 뜻이다.
            entry = {"splitter": ThinkSplitter(), "bid": None, "channel": None}
            self._blocks[index] = entry
            self._streamed_blocks += 1
        for channel, chunk in entry["splitter"].feed(text):
            if not chunk:
                continue
            # 채널이 바뀌면 **새 세그먼트**다 — 클라는 block_id로 세그먼트를 찾으므로
            # 한 id에 answer/reasoning을 섞으면 서로를 덮어쓴다.
            if entry["bid"] is None or entry["channel"] != channel:
                entry["bid"] = self._session.next_text_block_id()
                entry["channel"] = channel
            self._queue(entry["bid"], channel, chunk)
        await self._maybe_flush()

    async def block_stopped(self, index: int) -> None:
        """`content_block_stop` — 보류된 꼬리(태그 접두사 등)까지 확정해 내보낸다."""
        entry = self._blocks.get(index)
        if entry is not None:
            for channel, chunk in entry["splitter"].close():
                if not chunk:
                    continue
                if entry["bid"] is None or entry["channel"] != channel:
                    entry["bid"] = self._session.next_text_block_id()
                    entry["channel"] = channel
                self._queue(entry["bid"], channel, chunk)
        await self.flush()

    async def message_done(self) -> None:
        """메시지 하나가 끝났다 — 버퍼를 비우고 블록 상태를 초기화한다."""
        for index in list(self._blocks):
            await self.block_stopped(index)
        self._blocks.clear()
        self._streamed_blocks = 0
        await self.flush()

    async def finish(self) -> None:
        """턴 종료 — 남은 것을 남김없이 내보낸다. **삼키지 않는다.**"""
        await self.message_done()

    # ── 내부 ──
    def _queue(self, bid: int, channel: str, text: str) -> None:
        if self._pending and self._pending[-1][0] == bid and self._pending[-1][1] == channel:
            self._pending[-1][2] += text          # 같은 세그먼트 연속 — 이어붙인다
        else:
            self._pending.append([bid, channel, text])
        if not self._pending_chars:
            self._pending_since = time.monotonic()
        self._pending_chars += len(text)

    async def _maybe_flush(self) -> None:
        if not self._pending:
            return
        window = config.STREAM_COALESCE_SEC
        if (self._pending_chars >= _FLUSH_CHARS
                or window <= 0
                or (time.monotonic() - self._pending_since) >= window):
            await self.flush()

    async def flush(self) -> None:
        if not self._pending:
            return
        batch, self._pending = self._pending, []
        self._pending_chars = 0
        for bid, channel, text in batch:
            await self._send(bid, channel, text, delta=True)

    async def _send(self, bid: int, channel: str, text: str, *, delta: bool) -> None:
        payload = {
            "text": text,
            "is_final": False,
            "block_id": bid,
            "delta": delta,
        }
        # `channel`은 answer일 때도 싣는다 — 클라가 "필드가 없으면 answer"로 추측하지 않게.
        payload["channel"] = channel or ANSWER
        await self._session.send(MT.AGENT_TEXT, payload)
