"""내 스킬 규칙 — 서버(`deepassist/skills.py`, SSOT)와 클라 사본(`deepassist-vscode/src/skills/skill-rules.ts`)이 같은가.

## 왜 이 테스트가 있나

클라는 입력 즉시 사유를 보이려고 서버 규칙의 사본을 든다(설계 skills-ui.html §06 "규칙은 한 곳에서"). 둘이 갈리면
① 클라가 통과시킨 스킬을 서버가 거부하거나(사용자는 "만들었는데 왜 거부?"를 본다) ② 클라가 서버라면 받았을 스킬을
보내지 않는다(조용히 사라진다). 그래서 상수(이름 정규식 · allowlist · 제어 문자 · 설명 상한 · 기본 상한)를 소스에서
읽어 대조하고, 같은 말뭉치(`deepassist-vscode/test/fixtures/skill-rules-corpus.json`)를 양쪽 테스트가 함께 읽는다 —
여기서는 서버가 말뭉치의 기대 사유를 내는지, `test/skill-rules.test.js`는 클라가 같은 사유를 내는지 본다.
(신원 길이 상한 `tests/test_client_identity.py`와 같은 방식.)

## 음성 대조 (2026-10-11)
  · 클라 `USER_FM_KEYS`에서 `user-invocable`을 뺀 변이 → 상수 대조가 실패한다. 서버 문구 하나를 바꾼 변이 → 말뭉치 대조가 실패한다.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from deepassist import skills as sk

ROOT = Path(__file__).resolve().parent.parent
TS = (ROOT / "deepassist-vscode" / "src" / "skills" / "skill-rules.ts").read_text(encoding="utf-8")
CONFIG = (ROOT / "deepassist" / "config.py").read_text(encoding="utf-8")
CORPUS = json.loads((ROOT / "deepassist-vscode" / "test" / "fixtures" / "skill-rules-corpus.json")
                    .read_text(encoding="utf-8"))["cases"]


def ts_regex(name: str) -> str:
    m = re.search(rf"export const {name} = /(.+)/;", TS)
    assert m, f"skill-rules.ts에 {name}가 없다"
    return m.group(1)


def test_name_and_control_regex_match():
    assert ts_regex("NAME_RE") == sk.NAME_RE.pattern
    assert ts_regex("CTRL_RE") == sk.CTRL_RE.pattern


def test_allowlist_and_desc_max_match():
    keys = re.search(r"export const USER_FM_KEYS = \[(.+?)\];", TS).group(1)
    assert [k.strip().strip("'") for k in keys.split(",")] == list(sk.USER_FM_KEYS)
    assert int(re.search(r"export const DESC_MAX = (\d+);", TS).group(1)) == sk.DESC_MAX


def test_default_limits_match_server_knob_defaults():
    def knob(name):
        expr = re.search(rf'_positive_int\("{name}", ([0-9 *]+)\)', CONFIG).group(1)
        return eval(expr, {"__builtins__": {}})          # noqa: S307 — 숫자 곱셈 리터럴뿐
    m = re.search(r"DEFAULT_LIMITS: SkillLimits = \{ maxBytes: ([0-9 *]+), maxCount: (\d+) \}", TS)
    assert eval(m.group(1), {"__builtins__": {}}) == knob("DEEPASSIST_USER_SKILL_MAX_BYTES")    # noqa: S307
    assert int(m.group(2)) == knob("DEEPASSIST_USER_SKILL_MAX_COUNT")


@pytest.mark.parametrize("case", CORPUS, ids=[c["why"] for c in CORPUS])
def test_server_produces_corpus_reasons(case):
    reason, meta = sk.validate_user_skill(case["name"], case["content"], case["max_bytes"])
    assert reason == case["expect"]
    if meta is not None and "description" in case:
        assert meta.description == case["description"]
