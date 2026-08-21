"""`.env.sample`이 **셸에서 안전한가** — 그리고 두 로더가 같은 값을 읽는가.

## 왜 테스트인가

`.env`는 **두 경로로 읽힌다.** `start.sh`가 `set -a; source ./.env`로 **셸에 실행**시키고,
`config.py`는 `python-dotenv`로 직접 파싱한다(직접 실행 지원). 두 파서의 규칙이 달라서
**같은 줄이 기동 방식에 따라 다르게 해석**될 수 있다.

2026-08-21에 실제로 그랬다 — `OPENAI_MODELS=["GLM-5.2", "Kimi-K2.6"]`(따옴표 없음)은
dotenv에서는 정상이지만 셸에서는 공백에서 단어가 갈려
`line 81: Kimi-K2.6]: command not found`를 내고 **변수가 통째로 빈다.**
`python -m deepassist.main`으로 띄우면 증상이 안 보이므로 리뷰로 잡기 어렵다.

경위·교훈: `memory/trouble_shootings/core-infra.md`.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

_SAMPLE = Path(__file__).resolve().parent.parent / ".env.sample"
_ASSIGN = re.compile(r"^(?P<key>[A-Za-z_][A-Za-z_0-9]*)=(?P<value>.*)$")


def _assignments() -> list[tuple[int, str, str]]:
    out = []
    for lineno, line in enumerate(_SAMPLE.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = _ASSIGN.match(stripped)
        if m:
            out.append((lineno, m.group("key"), m.group("value")))
    return out


def test_values_with_spaces_are_quoted():
    """공백이 든 값은 **반드시** 따옴표로 감싼다 — 안 그러면 셸이 값을 잘라 버린다.

    ⚠ 이 테스트가 잡는 것은 문법 오류가 아니라 **로더별 해석 차이**다. dotenv만 쓰는
      기동에서는 아무 증상이 없으므로, 여기서 막지 않으면 `start.sh`로 띄우는 실서버에서만
      조용히 빈 값이 된다.
    """
    bad = [f"{lineno}행 {key}={value}" for lineno, key, value in _assignments()
           if re.search(r"\s", value) and not value.startswith(("'", '"'))]
    assert not bad, ("공백이 든 값은 홑따옴표로 감쌀 것"
                     " (start.sh가 .env를 source한다) — " + " · ".join(bad))


@pytest.mark.skipif(not shutil.which("bash"), reason="bash 없음")
def test_shell_and_dotenv_agree_on_model_lists():
    """모델 목록 노브를 **셸로 실제 source해** dotenv 결과와 같은지 확인한다.

    정적 검사(위)는 "따옴표가 있는가"만 본다. 여기서는 두 로더를 **실제로 돌려** 값이
    같은지 묻는다 — 이 두 값이 갈리면 설정 패널의 드롭다운이 기동 방식에 따라 생겼다
    사라진다.
    """
    from dotenv import dotenv_values

    parsed = dotenv_values(_SAMPLE)
    keys = [k for k in ("OPENAI_MODELS", "VLLM_MODELS") if parsed.get(k)]
    assert keys, ".env.sample에 모델 목록 예시가 사라졌다 — 문서와 함께 확인할 것"

    script = f'set -a; source "{_SAMPLE}"; set +a; ' + "; ".join(
        f'printf "%s\\n" "${{{k}}}"' for k in keys)
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert done.returncode == 0 and not done.stderr, \
        f".env.sample을 셸로 읽을 때 오류가 난다: {done.stderr.strip()}"

    shell_values = done.stdout.splitlines()
    assert shell_values == [parsed[k] for k in keys], \
        "셸과 dotenv가 다른 값을 읽는다 — 따옴표 규칙을 확인할 것"
