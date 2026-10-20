"""`<think>` 채널 분리 — 설계안 progress-streaming.html Phase 4(D5) + 오탐 방지(A안).

여기서 고정하는 것:
  ① 추론을 **삭제하지 않는다**(분류만 한다) — 지우면 은폐다.
  ② 태그가 **청크 경계에 걸려도** 본문에 새지 않는다(토큰 델타의 실제 형태).
  ③ 닫히지 않고 끝나도 **삼키지 않는다** — reasoning으로 마감한다.
  ④ **여는 태그는 블록 맨 앞에서만 인정한다**(A안). 본문 중간의 `<think>`는 그 태그를
     *언급하는 글*이지 추론이 아니다 — 태그로 오인하면 답변의 나머지가 통째로 접히고
     **복사에서 빠진다**(reasoning은 클립보드에서 제외되므로).
"""

from __future__ import annotations

import pytest

from deepassist.reasoning import ANSWER, REASONING, ThinkSplitter, split_text


def _joined(parts, channel):
    return "".join(t for c, t in parts if c == channel)


class TestBlockStartTags:
    """맨 앞에서 시작한 추론 — 정상 인정."""

    def test_plain_text_is_all_answer(self):
        parts = split_text("안녕하세요. 결과입니다.")
        assert parts == [(ANSWER, "안녕하세요. 결과입니다.")]

    def test_think_block_is_separated_not_dropped(self):
        parts = split_text("<think>속으로 생각</think>답변입니다")
        assert _joined(parts, ANSWER) == "답변입니다"
        assert _joined(parts, REASONING) == "속으로 생각"

    def test_leading_whitespace_is_allowed(self):
        parts = split_text("\n\n<think>추론</think>답변")
        assert _joined(parts, REASONING) == "추론"
        assert _joined(parts, ANSWER).strip() == "답변"

    def test_back_to_back_blocks_at_start(self):
        parts = split_text("<think>1</think><think>2</think>답변")
        assert _joined(parts, REASONING) == "12"
        assert _joined(parts, ANSWER) == "답변"

    def test_thinking_tag_variant_and_case_insensitive(self):
        parts = split_text("<THINKING>추론</Thinking>답변")
        assert _joined(parts, ANSWER) == "답변"
        assert _joined(parts, REASONING) == "추론"

    def test_unclosed_block_is_kept_as_reasoning(self):
        parts = split_text("<think>끝나지 않은 추론")
        assert _joined(parts, ANSWER) == ""
        assert _joined(parts, REASONING) == "끝나지 않은 추론"

    def test_no_content_is_lost(self):
        src = "<think>속</think>몸통<think>이건 글자</think>꼬리"
        parts = split_text(src)
        assert _joined(parts, REASONING) == "속"
        assert _joined(parts, ANSWER) == "몸통<think>이건 글자</think>꼬리"


class TestFalsePositiveGuard:
    """본문에 등장한 `<think>` — 태그로 오인하지 않는다(A안)."""

    def test_mid_text_tag_stays_in_answer(self):
        parts = split_text("이 모델은 <think> 태그를 씁니다")
        assert _joined(parts, ANSWER) == "이 모델은 <think> 태그를 씁니다"
        assert _joined(parts, REASONING) == ""

    def test_unpaired_mid_text_tag_does_not_swallow_the_rest(self):
        src = "설명: <think>로 시작하는 구간이 추론입니다. 그리고 이 문장도 답변입니다."
        parts = split_text(src)
        assert _joined(parts, ANSWER) == src
        assert _joined(parts, REASONING) == ""

    def test_code_sample_mentioning_tags(self):
        src = '예시:\n```\n<think>내부</think>\n```\n위와 같습니다.'
        parts = split_text(src)
        assert _joined(parts, ANSWER) == src

    def test_paired_mid_text_tags_also_stay(self):
        parts = split_text("앞<think>가운데</think>뒤")
        assert _joined(parts, ANSWER) == "앞<think>가운데</think>뒤"
        assert _joined(parts, REASONING) == ""

    def test_close_tag_alone_is_literal(self):
        parts = split_text("</think>로 닫습니다")
        assert _joined(parts, ANSWER) == "</think>로 닫습니다"


class TestStreaming:

    @pytest.mark.parametrize("chunks", [
        ["<th", "ink>속내", "</think>뒤"],                    # 여는 태그가 잘림
        ["<think>속내</thi", "nk>뒤"],                        # 닫는 태그가 잘림
        ["<", "t", "h", "i", "n", "k", ">속내</think>뒤"],     # 1글자씩
    ])
    def test_tag_split_across_chunks(self, chunks):
        sp = ThinkSplitter()
        parts = []
        for c in chunks:
            parts += sp.feed(c)
        parts += sp.close()
        assert _joined(parts, ANSWER) == "뒤"
        assert _joined(parts, REASONING) == "속내"

    def test_content_then_tag_across_chunks_stays_literal(self):
        sp = ThinkSplitter()
        parts = sp.feed("답변입니다 <thi")
        parts += sp.feed("nk>이건 글자")
        parts += sp.close()
        assert _joined(parts, ANSWER) == "답변입니다 <think>이건 글자"
        assert _joined(parts, REASONING) == ""

    def test_partial_tag_that_turns_out_to_be_text(self):
        sp = ThinkSplitter()
        parts = sp.feed("<")
        parts += sp.feed("b 입니다")
        parts += sp.close()
        assert _joined(parts, ANSWER) == "<b 입니다"

    def test_held_tail_is_flushed_on_close(self):
        sp = ThinkSplitter()
        parts = sp.feed("<thin")
        parts += sp.close()
        assert _joined(parts, ANSWER) == "<thin"

    def test_state_persists_across_chunks(self):
        sp = ThinkSplitter()
        sp.feed("<think>")
        assert sp.in_reasoning is True
        parts = sp.feed("추론 계속")
        assert parts == [(REASONING, "추론 계속")]
        sp.feed("</think>")
        assert sp.in_reasoning is False

    def test_answer_first_disables_tag_matching_for_the_block(self):
        sp = ThinkSplitter()
        sp.feed("답변 시작")
        parts = sp.feed("<think>추론처럼 보이지만 글자</think>계속")
        assert _joined(parts, REASONING) == ""
        assert _joined(parts, ANSWER) == "<think>추론처럼 보이지만 글자</think>계속"
