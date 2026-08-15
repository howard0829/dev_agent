"""모델이 본문에 섞어 보내는 추론 구간(`<think>…</think>`)을 채널로 분리한다.

## 왜 서버에서 하나

처리 지점이 클라 두 곳으로 갈려 **같은 응답이 화면 두 곳에서 다르게 보였다**: 진행 패널의
요약 카드는 구간을 통째로 지웠지만, 채팅 버블은 sanitizer가 태그만 지우고 **내용은 남겨**
추론이 답변 본문에 섞였다. 규칙을 서버 한 곳(SSOT)에 두면 표면이 늘어도 어긋나지 않는다.

## 지우지 않고 나눈다

추론을 **삭제**하면 그것은 은폐다(루트 CLAUDE.md 최우선 원칙). 여기서는 `answer`/`reasoning`
두 채널로 **분류만** 하고, UI가 reasoning을 접힌 영역에 보여준다. 나중에 SDK의 확장 사고
(`ThinkingBlock`)가 실제로 온다는 것이 관측되면 **같은 reasoning 채널로 합류**시키면 되므로
클라는 다시 바꾸지 않는다(설계안 `docs/design/progress-streaming.html` D5·§12).

## 스트리밍 안전성

토큰 델타를 켜면 태그가 **청크 경계에 걸린다**(`"<thi"` + `"nk>"`). 그래서 이 분리기는
상태를 들고 있고, 태그의 접두사가 될 수 있는 꼬리는 다음 입력까지 **보류**한다.
`close()`를 부르면 보류분을 남김없이 내보낸다 — 삼키지 않는다.
"""

from __future__ import annotations

ANSWER = "answer"
REASONING = "reasoning"

# 지원하는 여는/닫는 태그. 소문자로 비교한다(대소문자 무시).
# `<think>`(DeepSeek·Qwen 계열)와 `<thinking>` 두 표기를 함께 받는다 — 어느 쪽이 오는지는
# 모델·서빙 스택에 달렸고, 하나만 처리하면 다른 하나가 그대로 답변에 실린다.
_OPEN_TAGS = ("<think>", "<thinking>")
_CLOSE_TAGS = ("</think>", "</thinking>")
_ALL_TAGS = _OPEN_TAGS + _CLOSE_TAGS
_MAX_TAG_LEN = max(len(t) for t in _ALL_TAGS)


def _partial_tag_suffix_len(lowered: str) -> int:
    """문자열 끝이 **태그의 접두사**로 보이면 그 길이를 돌려준다(아니면 0).

    예: `"…설명 <thi"` → 4(`"<thi"`). 이 꼬리를 지금 내보내면 태그가 본문에 노출되고,
    반대로 영원히 붙들면 출력이 멈춘다 — 다음 입력까지만 보류한다.
    """
    max_keep = min(_MAX_TAG_LEN - 1, len(lowered))
    for keep in range(max_keep, 0, -1):
        tail = lowered[-keep:]
        if any(tag.startswith(tail) for tag in _ALL_TAGS):
            return keep
    return 0


class ThinkSplitter:
    """텍스트를 `(channel, text)` 조각으로 나누는 상태 기계. **블록 하나당 하나** 쓴다."""

    def __init__(self) -> None:
        self._in_think = False
        self._held = ""          # 태그 접두사일 수 있어 보류 중인 꼬리

    @property
    def in_reasoning(self) -> bool:
        return self._in_think

    def feed(self, text: str) -> list[tuple[str, str]]:
        """조각들을 순서대로 돌려준다. 빈 조각은 넣지 않는다."""
        if not text:
            return []
        buf = self._held + text
        self._held = ""
        out: list[tuple[str, str]] = []
        pos = 0
        while True:
            lowered = buf.lower()
            tags = _CLOSE_TAGS if self._in_think else _OPEN_TAGS
            hit, hit_tag = -1, ""
            for tag in tags:
                idx = lowered.find(tag, pos)
                if idx != -1 and (hit == -1 or idx < hit):
                    hit, hit_tag = idx, tag
            if hit == -1:
                break
            if hit > pos:
                out.append((REASONING if self._in_think else ANSWER, buf[pos:hit]))
            pos = hit + len(hit_tag)
            self._in_think = not self._in_think
        rest = buf[pos:]
        # 남은 꼬리가 태그의 접두사일 수 있으면 다음 입력까지 보류한다.
        keep = _partial_tag_suffix_len(rest.lower())
        if keep:
            self._held = rest[len(rest) - keep:]
            rest = rest[:len(rest) - keep]
        if rest:
            out.append((REASONING if self._in_think else ANSWER, rest))
        return out

    def close(self) -> list[tuple[str, str]]:
        """보류분을 flush한다.

        닫는 태그 없이 끝난 경우(스트림 중단·모델이 태그를 안 닫음) 남은 것은 **reasoning으로
        마감**한다 — 추론을 답변으로 승격시키면 사용자가 본문으로 읽는다.
        """
        if not self._held:
            return []
        held, self._held = self._held, ""
        return [(REASONING if self._in_think else ANSWER, held)]


def split_text(text: str) -> list[tuple[str, str]]:
    """단발 텍스트(비스트리밍)용 편의 함수 — 상태를 남기지 않는다."""
    sp = ThinkSplitter()
    return sp.feed(text) + sp.close()
