"""SDK 버전 전제 — 백그라운드 서브에이전트 완료 알림 경로는 claude-agent-sdk 0.2.127+ 를 요구한다.

## 왜 이 테스트가 있나

2026-09-16의 수정("첫 ResultMessage에서 프로세스를 닫지 말고 완료 알림을 기다린다")은 SDK가 첫 결과
뒤에도 stdin을 열어 둔다는 전제 위에 있다. 그 동작은 SDK **0.2.127**부터다(CHANGELOG). 그런데
`requirements.txt`의 하한은 `>=0.1.60`이었고, 0.1.50 설치본(`wait_for_result_and_end_input`)이 첫
결과에서 `end_input()`하는 것을 2026-10-05 검증에서 직접 확인했다 — 그 범위의 설치본에서는 코드가
맞아도 증상이 그대로 재발한다. 서버는 설치 버전을 로그에 남기지 않아 알 길도 없었다.

여기서 고정하는 것은 셋이다.
1. 판정 함수가 미설치·미만·권고 미만·충족을 올바로 가른다.
2. `requirements.txt`의 하한이 코드의 상수(권고 버전) 이상이다 — 둘이 어긋나면 "설치는 통과했는데
   기동 로그는 경고"가 된다.
3. 기동 시 설치 버전을 읽는 함수가 SDK를 **import하지 않는다**(미설치여도 부팅해야 한다).

## 음성 대조 (2026-10-05)
  · 수정 전 `requirements.txt`(`>=0.1.60`) → `test_requirements_floor_meets_the_code_constant` 실패
  · 판정 함수 자체가 없던 코드 → 이 파일 전체가 ImportError
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from deepassist import subagent

_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("text,expected", [
    ("0.2.127", (0, 2, 127)), ("0.2.163", (0, 2, 163)), ("0.1.50", (0, 1, 50)),
    ("v0.2.1", (0, 2, 1)), ("1.0", (1, 0, 0)), ("0.2.160rc1", (0, 2, 160)),
    ("", None), (None, None), ("abc", None),
])
def test_parse_version(text, expected):
    assert subagent.parse_version(text) == expected


class TestWarning:
    def test_missing_or_unparseable_warns(self):
        assert "확인할 수 없다" in subagent.sdk_version_warning("")
        assert "확인할 수 없다" in subagent.sdk_version_warning(None)
        assert "확인할 수 없다" in subagent.sdk_version_warning("garbage")

    @pytest.mark.parametrize("v", ["0.1.50", "0.1.60", "0.1.81", "0.2.100", "0.2.126"])
    def test_below_minimum_names_the_symptom(self, v):
        """재발이 확정되는 범위 — 증상(stdin 닫힘·알림 없음)과 조치(업그레이드)를 함께 말한다."""
        w = subagent.sdk_version_warning(v)
        assert "stdin" in w and "requirements.txt" in w

    @pytest.mark.parametrize("v", ["0.2.127", "0.2.150", "0.2.159"])
    def test_between_minimum_and_recommended_is_a_softer_warning(self, v):
        w = subagent.sdk_version_warning(v)
        assert w and "stdin을 닫는다" not in w and "권고" in w

    @pytest.mark.parametrize("v", ["0.2.160", "0.2.163", "0.3.0", "1.0.0"])
    def test_recommended_or_newer_is_silent(self, v):
        assert subagent.sdk_version_warning(v) == ""

    def test_minimum_is_not_above_recommended(self):
        assert subagent._SDK_MIN_FOR_BG_NOTIFICATIONS <= subagent._SDK_RECOMMENDED


def _requirements_floor() -> tuple[int, int, int]:
    text = (_ROOT / "requirements.txt").read_text(encoding="utf-8")
    m = re.search(r"^claude-agent-sdk>=(\d+\.\d+\.\d+)\s*$", text, re.M)
    assert m, "requirements.txt에 `claude-agent-sdk>=X.Y.Z` 줄이 없다"
    return subagent.parse_version(m.group(1))


def test_requirements_floor_meets_the_code_constant():
    """`pip install -r requirements.txt`를 통과한 설치본은 기동 경고를 받지 않아야 한다."""
    floor = _requirements_floor()
    assert floor >= subagent._SDK_RECOMMENDED, (
        f"requirements.txt 하한 {floor}이 코드의 권고 {subagent._SDK_RECOMMENDED}보다 낮다 — "
        "설치는 통과하는데 기동 로그는 경고하는 상태다")
    assert subagent.sdk_version_warning(".".join(map(str, floor))) == ""


def test_installed_version_lookup_does_not_import_the_sdk(monkeypatch):
    """미설치 환경에서도 부팅해야 한다 — 배포판 메타데이터만 읽고, 없으면 빈 문자열."""
    import importlib.metadata as md

    def boom(name):
        raise md.PackageNotFoundError(name)
    monkeypatch.setattr(md, "version", boom)
    assert subagent.installed_sdk_version() == ""


def test_requirements_floor_meets_steer_constant():
    """실행 중 추가 지시의 하한(`steer._SDK_MIN_FOR_STEER`)도 requirements.txt 하한과 한 세트다 — 0단계를 통과한
    버전 미만 설치본에서는 lifecycle 프레임·입력 스트림 수명을 보장할 수 없다."""
    from deepassist import steer
    text = (_ROOT / "requirements.txt").read_text(encoding="utf-8")
    m = re.search(r"^claude-agent-sdk>=(\d+\.\d+\.\d+)", text, re.M)
    assert m, "requirements.txt에 claude-agent-sdk 하한이 없다"
    assert subagent.parse_version(m.group(1)) >= steer._SDK_MIN_FOR_STEER
