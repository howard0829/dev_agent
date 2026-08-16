"""트러블슈팅 문서의 **앵커 링크가 실제 제목을 가리키는가**.

## 왜 테스트인가

이 문서들은 "한 도메인 작업 전 먼저 훑을 것"이라 목차 → 본문 이동이 핵심 동선인데,
제목을 다듬는 순간 앵커가 조용히 깨진다(클릭하면 페이지 맨 위로 간다). 눈으로는
알아채기 어렵고, 실제로 깨진 링크가 하나 있었다(2026-08-16 발견).

## GitHub 슬러그 규칙 — 두 번 틀렸던 지점

  · 연속 공백은 **합쳐지지 않는다**. `통과 — 테스트`처럼 대시가 제거되면 공백이 둘 남아
    하이픈도 **둘**이 된다(`통과--테스트`).
  · **언더스코어는 유지된다**. `agent_complete` → `agent_complete`(`agentcomplete` 아님).

⚠ 이 규칙을 손으로 계산하다 두 번 틀렸다. 그래서 코드로 고정한다.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_DOCS = sorted((Path(__file__).resolve().parent.parent / "memory" / "trouble_shootings").glob("*.md"))
# 제거 대상 구두점 — `_`와 `-`는 **남긴다**(슬러그의 일부다).
_PUNCT = re.compile(r'[`*\[\]()"“”\'.,:;!?/\\|+=~^&%$#@<>{}—–·→←⚠]')


def _slug(title: str) -> str:
    return _PUNCT.sub("", title.strip().lower()).replace(" ", "-")


def _headings(path: Path) -> set[str]:
    return {_slug(h) for h in re.findall(r"^#{2,3} (.+)$", path.read_text(encoding="utf-8"), re.M)}


@pytest.mark.parametrize("doc", _DOCS, ids=lambda p: p.name)
def test_same_file_anchors_resolve(doc: Path):
    heads = _headings(doc)
    src = doc.read_text(encoding="utf-8")
    broken = [a for a in re.findall(r"\]\(#([^)]+)\)", src) if a not in heads]
    assert not broken, f"{doc.name}: 제목과 맞지 않는 앵커 — {broken}"


@pytest.mark.parametrize("doc", _DOCS, ids=lambda p: p.name)
def test_cross_file_anchors_resolve(doc: Path):
    src = doc.read_text(encoding="utf-8")
    broken = []
    for target, anchor in re.findall(r"\]\((\w[\w.-]*\.md)#([^)]+)\)", src):
        tgt = doc.parent / target
        if not tgt.exists():
            broken.append(f"{target}(파일 없음)")
        elif anchor not in _headings(tgt):
            broken.append(f"{target}#{anchor}")
    assert not broken, f"{doc.name}: 다른 문서의 없는 앵커 — {broken}"


class TestSlugRules:
    """규칙 자체를 고정 — 손으로 계산하다 틀린 두 지점."""

    def test_consecutive_spaces_become_consecutive_hyphens(self):
        # 대시가 제거되면 양옆 공백이 남아 하이픈이 둘이 된다.
        assert _slug('통과 — "테스트가"') == "통과--테스트가"

    def test_underscore_survives(self):
        assert _slug("UI가 종료되지 않음 (agent_complete 미발송)") \
            == "ui가-종료되지-않음-agent_complete-미발송"
