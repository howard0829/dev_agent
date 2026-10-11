"""스킬 id 형식은 세 곳에 복제돼 있다 — 서버 검증 · 채팅 webview · 설정 패널. 한 글자라도 다르면 어긋난다.

서버가 거절하는 id를 화면이 그리면 고를 수는 있는데 보내면 `skill_unknown`이 되고, 반대면 서버가 받는 스킬이 화면에서
사라진다. 정의 위치가 언어별로 달라(파이썬 · 브라우저 JS · 확장 TS) 한 곳에서 가져다 쓸 수 없으므로 소스를 읽어 대조한다
(신원 길이 상한 대조와 같은 방식 — 루트 CLAUDE.md 확산 표 "스킬").

음성 대조(2026-10-11): webview의 패턴에서 `{0,47}`을 `{0,48}`로 바꾸면 실패한다.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _js_pattern(path: str, name: str) -> str:
    src = (ROOT / path).read_text(encoding="utf-8")
    m = re.search(rf"const {name} = /(.+?)/;", src)
    assert m, f"{path}에서 {name}을 찾지 못했다"
    return m.group(1)


def test_skill_id_pattern_is_the_same_everywhere():
    from deepassist.orchestrator import _SKILL_ID_RE
    server = _SKILL_ID_RE.pattern
    assert _js_pattern("deepassist-vscode/webview/chat/main.js", "SKILL_ID_RE") == server
    assert _js_pattern("deepassist-vscode/src/providers/settings-view.ts", "SKILL_ID_RE") == server


def test_name_part_matches_catalog_rule():
    # 카탈로그(skills.NAME_RE)가 받는 이름이면 id 형식도 받아야 한다 — 아니면 목록에 있는 스킬이 거절된다.
    from deepassist import skills
    from deepassist.orchestrator import _SKILL_ID_RE
    assert _SKILL_ID_RE.pattern.split(":", 1)[1].rstrip("$") == skills.NAME_RE.pattern.lstrip("^").rstrip("$")
