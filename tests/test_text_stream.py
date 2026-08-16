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
    # 기본은 즉시 flush로 두어 테스트가 창 길이에 의존하지 않게 한다.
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
        # 같은 id로 보내면 클라가 앞 세그먼트를 덮어쓴다 — 중간 서술 소실의 원인이었다.
        s = FakeSession()
        asyncio.run(s.text.emit_block("첫 번째", 0))
        asyncio.run(s.text.emit_block("두 번째", 1))
        assert {p["block_id"] for p in s.texts} == {1, 2}

    def test_think_block_is_split_into_channels(self):
        # ⚠ 여는 태그는 **블록 맨 앞**에서만 인정된다(reasoning.py A안).
        s = FakeSession()
        asyncio.run(s.text.emit_block("<think>추론</think>답변", 0))
        assert s.joined(ANSWER) == "답변"
        assert s.joined(REASONING) == "추론"
        # 채널이 다르면 세그먼트도 달라야 한다.
        ids = {(p["channel"], p["block_id"]) for p in s.texts}
        assert len({b for _, b in ids}) == len(ids)


class TestStreamingPath:

    def test_deltas_then_completed_block_is_not_resent(self):
        # 중복 억제의 핵심 — 델타로 다 보낸 블록이 완결본으로 또 나가면 화면에 두 번 보인다.
        s = FakeSession()

        async def go():
            # 실제 순서: 델타 → content_block_stop → 완결 AssistantMessage → 메시지 경계.
            # message_done()이 완결 블록보다 **먼저** 오면 중복 억제가 풀린다(아래 전용 테스트).
            await s.text.stream_delta(0, "안녕")
            await s.text.stream_delta(0, "하세요")
            await s.text.block_stopped(0)
            await s.text.emit_block("안녕하세요", 0)
            await s.text.message_done()

        asyncio.run(go())
        assert s.joined(ANSWER) == "안녕하세요", "델타 내용은 그대로 나가야 한다"
        assert all(p["delta"] is True for p in s.texts), "완결본이 다시 나가면 안 된다"

    def test_second_block_after_streamed_first_is_emitted(self):
        # 델타는 첫 블록만 왔고 완결 메시지에는 두 블록이 있는 경우 — 두 번째는 나가야 한다.
        s = FakeSession()

        async def go():
            await s.text.stream_delta(0, "스트림")
            await s.text.block_stopped(0)
            await s.text.emit_block("스트림", 0)      # 억제
            await s.text.emit_block("완결만", 1)      # 발송
            await s.text.message_done()

        asyncio.run(go())
        assert s.joined(ANSWER) == "스트림완결만"

    def test_streamed_count_resets_per_message(self):
        # 메시지가 끝나면 카운터가 초기화돼야 다음 메시지의 0번 블록이 억제되지 않는다.
        s = FakeSession()

        async def go():
            await s.text.stream_delta(0, "첫 메시지")
            await s.text.block_stopped(0)
            await s.text.emit_block("첫 메시지", 0)
            await s.text.message_done()                 # 메시지 1 종료 → 카운터 초기화
            await s.text.emit_block("둘째 메시지", 0)   # 메시지 2의 0번 — 억제되면 안 된다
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
        monkeypatch.setattr(config, "STREAM_COALESCE_SEC", 60.0)   # 사실상 무한 창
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
        # 버퍼에 갇힌 텍스트가 있으면 사용자에겐 "답이 잘렸다"로 보인다.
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
