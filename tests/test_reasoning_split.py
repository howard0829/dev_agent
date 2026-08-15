"""`<think>` 채널 분리 — 설계안 progress-streaming.html Phase 4(D5).

여기서 고정하는 것:
  ① 추론을 **삭제하지 않는다**(분류만 한다) — 지우면 은폐다.
  ② 태그가 **청크 경계에 걸려도** 본문에 새지 않는다(토큰 델타의 실제 형태).
  ③ 닫히지 않고 끝나도 **삼키지 않는다** — reasoning으로 마감한다.
"""

from __future__ import annotations

import pytest

from deepassist.reasoning import ANSWER, REASONING, ThinkSplitter, split_text


def _joined(parts, channel):
    return "".join(t for c, t in parts if c == channel)


class TestSingleShot:

    def test_plain_text_is_all_answer(self):
        parts = split_text("안녕하세요. 결과입니다.")
        assert parts == [(ANSWER, "안녕하세요. 결과입니다.")]

    def test_think_block_is_separated_not_dropped(self):
        parts = split_text("앞<think>속으로 생각</think>뒤")
        assert _joined(parts, ANSWER) == "앞뒤"
        # 삭제가 아니라 분류다 — 추론 본문이 그대로 남아 있어야 한다.
        assert _joined(parts, REASONING) == "속으로 생각"

    def test_multiple_blocks(self):
        parts = split_text("a<think>1</think>b<think>2</think>c")
        assert _joined(parts, ANSWER) == "abc"
        assert _joined(parts, REASONING) == "12"

    def test_thinking_tag_variant_and_case_insensitive(self):
        parts = split_text("x<THINKING>추론</Thinking>y")
        assert _joined(parts, ANSWER) == "xy"
        assert _joined(parts, REASONING) == "추론"

    def test_unclosed_block_is_kept_as_reasoning(self):
        # 닫는 태그가 없다고 답변으로 승격시키면 사용자가 추론을 본문으로 읽는다.
        parts = split_text("답변<think>끝나지 않은 추론")
        assert _joined(parts, ANSWER) == "답변"
        assert _joined(parts, REASONING) == "끝나지 않은 추론"

    def test_no_content_is_lost(self):
        src = "머리<think>속</think>몸통<think>말</think>꼬리"
        parts = split_text(src)
        assert _joined(parts, ANSWER) + _joined(parts, REASONING) == "머리몸통꼬리속말"


class TestStreaming:

    @pytest.mark.parametrize("chunks", [
        ["앞<th", "ink>속내", "</think>뒤"],          # 여는 태그가 잘림
        ["앞<think>속내</thi", "nk>뒤"],              # 닫는 태그가 잘림
        ["앞<", "t", "h", "i", "n", "k", ">속내</think>뒤"],   # 1글자씩
    ])
    def test_tag_split_across_chunks(self, chunks):
        sp = ThinkSplitter()
        parts = []
        for c in chunks:
            parts += sp.feed(c)
        parts += sp.close()
        # 태그 조각이 답변에 새면 사용자 화면에 "<thi"가 그대로 보인다.
        assert _joined(parts, ANSWER) == "앞뒤"
        assert _joined(parts, REASONING) == "속내"

    def test_partial_tag_that_turns_out_to_be_text(self):
        # 보류했다가 태그가 아니었으면 **되돌려 내보내야** 한다(삼키면 본문이 사라진다).
        sp = ThinkSplitter()
        parts = sp.feed("비교: a <")
        parts += sp.feed("b 입니다")
        parts += sp.close()
        assert _joined(parts, ANSWER) == "비교: a <b 입니다"

    def test_held_tail_is_flushed_on_close(self):
        sp = ThinkSplitter()
        parts = sp.feed("끝에 애매한 꼬리 <thin")
        parts += sp.close()
        assert _joined(parts, ANSWER) == "끝에 애매한 꼬리 <thin"

    def test_state_persists_across_chunks(self):
        sp = ThinkSplitter()
        sp.feed("a<think>")
        assert sp.in_reasoning is True
        parts = sp.feed("추론 계속")
        assert parts == [(REASONING, "추론 계속")]
        sp.feed("</think>")
        assert sp.in_reasoning is False
