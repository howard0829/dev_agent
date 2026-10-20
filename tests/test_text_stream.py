"""`agent_text` 발송 계약 — 중복 억제 · 채널 분리 · 델타 병합.

설계: `docs/design/progress-streaming.html` Phase 3·4.

여기서 고정하는 것:
  ① **중복 억제** — 델타로 나간 텍스트 블록은 완결 메시지에서 다시 나가지 않는다.
     스트리밍이 꺼져 있으면 이 규칙이 no-op이라 종전 동작과 같다.
  ② **누락 없음** — 병합 창에 걸린 꼬리는 블록/메시지/턴 종료에서 반드시 나온다.
  ③ **세그먼트 키** — 한 block_id에 answer/reasoning을 섞지 않는다(클라가 서로 덮어쓴다).
"""

from __future__ import annotations

import asyncio

import pytest

from deepassist import config
from deepassist.protocol import MessageType as MT
from deepassist.reasoning import ANSWER, REASONING
from deepassist.textstream import AgentTextEmitter


class FakeSession:
    def __init__(self):
        self.sent: list[tuple[str, dict]] = []
        self._seq = 0
        self.text = AgentTextEmitter(self)

    def next_text_block_id(self) -> int:
        self._seq += 1
        return self._seq

    async def send(self, msg_type, payload):
        self.sent.append((msg_type, payload))

    # 편의 — agent_text payload만
    @property
    def texts(self) -> list[dict]:
        return [p for t, p in self.sent if t == MT.AGENT_TEXT]

    def joined(self, channel=ANSWER) -> str:
        return "".join(p["text"] for p in self.texts if p.get("channel") == channel)


@pytest.fixture(autouse=True)
def _no_coalesce(monkeypatch):
    monkeypatch.setattr(config, "STREAM_COALESCE_SEC", 0.0)


class TestCompletedPath:
    """스트리밍 off — 종전 경로."""

    def test_block_is_sent_as_whole(self):
        s = FakeSession()
        asyncio.run(s.text.emit_block("안녕하세요", 0))
        assert len(s.texts) == 1
        p = s.texts[0]
        assert p["text"] == "안녕하세요" and p["delta"] is False
        assert p["channel"] == ANSWER and p["block_id"] == 1

    def test_each_block_gets_its_own_id(self):
        s = FakeSession()
        asyncio.run(s.text.emit_block("첫 번째", 0))
        asyncio.run(s.text.emit_block("두 번째", 1))
        assert {p["block_id"] for p in s.texts} == {1, 2}

    def test_think_block_is_split_into_channels(self):
        s = FakeSession()
        asyncio.run(s.text.emit_block("<think>추론</think>답변", 0))
        assert s.joined(ANSWER) == "답변"
        assert s.joined(REASONING) == "추론"
        ids = {(p["channel"], p["block_id"]) for p in s.texts}
        assert len({b for _, b in ids}) == len(ids)


class TestStreamingPath:

    def test_deltas_then_completed_block_is_not_resent(self):
        s = FakeSession()

        async def go():
            await s.text.stream_delta(0, "안녕")
            await s.text.stream_delta(0, "하세요")
            await s.text.block_stopped(0)
            await s.text.emit_block("안녕하세요", 0)
            await s.text.message_done()

        asyncio.run(go())
        assert s.joined(ANSWER) == "안녕하세요", "델타 내용은 그대로 나가야 한다"
        assert all(p["delta"] is True for p in s.texts), "완결본이 다시 나가면 안 된다"

    def test_second_block_after_streamed_first_is_emitted(self):
        s = FakeSession()

        async def go():
            await s.text.stream_delta(0, "스트림")
            await s.text.block_stopped(0)
            await s.text.emit_block("스트림", 0)
            await s.text.emit_block("완결만", 1)
            await s.text.message_done()

        asyncio.run(go())
        assert s.joined(ANSWER) == "스트림완결만"

    def test_streamed_count_resets_per_message(self):
        s = FakeSession()

        async def go():
            await s.text.stream_delta(0, "첫 메시지")
            await s.text.block_stopped(0)
            await s.text.emit_block("첫 메시지", 0)
            await s.text.message_done()
            await s.text.emit_block("둘째 메시지", 0)
            await s.text.message_done()

        asyncio.run(go())
        assert s.joined(ANSWER) == "첫 메시지둘째 메시지"

    def test_tag_across_deltas_does_not_leak(self):
        s = FakeSession()

        async def go():
            await s.text.stream_delta(0, "<thi")
            await s.text.stream_delta(0, "nk>추론</think>답변")
            await s.text.block_stopped(0)
            await s.text.message_done()

        asyncio.run(go())
        assert s.joined(ANSWER) == "답변"
        assert s.joined(REASONING) == "추론"
        assert "<thi" not in s.joined(ANSWER)

    def test_channel_switch_starts_new_segment(self):
        s = FakeSession()

        async def go():
            await s.text.stream_delta(0, "<think>생각</think>답변")
            await s.text.block_stopped(0)
            await s.text.message_done()

        asyncio.run(go())
        by_channel = {}
        for p in s.texts:
            by_channel.setdefault(p["channel"], set()).add(p["block_id"])
        assert by_channel[ANSWER].isdisjoint(by_channel[REASONING]), \
            "한 block_id에 두 채널이 섞이면 클라 세그먼트가 서로를 덮어쓴다"


class TestCoalescing:

    def test_window_holds_then_flush_releases(self, monkeypatch):
        monkeypatch.setattr(config, "STREAM_COALESCE_SEC", 60.0)
        s = FakeSession()

        async def go():
            await s.text.stream_delta(0, "조각1")
            await s.text.stream_delta(0, "조각2")
            assert s.texts == [], "창 안에서는 모아 둔다"
            await s.text.flush()

        asyncio.run(go())
        assert s.joined(ANSWER) == "조각1조각2"
        assert len(s.texts) == 1, "같은 세그먼트 연속은 한 프레임으로 합쳐 보낸다"

    def test_finish_flushes_everything(self, monkeypatch):
        monkeypatch.setattr(config, "STREAM_COALESCE_SEC", 60.0)
        s = FakeSession()

        async def go():
            await s.text.stream_delta(0, "마지막 조각")
            await s.text.finish()

        asyncio.run(go())
        assert s.joined(ANSWER) == "마지막 조각"

    def test_large_chunk_flushes_without_waiting(self, monkeypatch):
        monkeypatch.setattr(config, "STREAM_COALESCE_SEC", 60.0)
        s = FakeSession()
        asyncio.run(s.text.stream_delta(0, "가" * 500))
        assert s.texts, "창이 길어도 크기 상한을 넘으면 즉시 내보낸다"
