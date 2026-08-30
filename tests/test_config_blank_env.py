"""`.env`가 **빈 값으로 내보내는 노브**가 기본값으로 떨어지는가.

## 왜 테스트인가

`.env.sample`은 여러 노브를 `KEY=`(빈 값)로 내보내고 주석은 "비워 두면 기본값"이라고
말한다. 그런데 `start.sh`가 `set -a; source ./.env`로 로드하므로 그 변수는 **없는 것이
아니라 빈 문자열로 존재**한다 — `os.getenv(name, default)`의 default 인자는 변수가
**없을 때만** 쓰이므로 이 조합에서 폴백이 걸리지 않는다.

2026-08-30에 실제로 그랬다. `DEEPASSIST_CLIENT_DIST_DIR`가 빈 문자열이 되어
`read_manifest(Path(""))`가 서버 CWD 기준 `./latest.json`을 보게 됐고, `build_client.sh`가
`dist/client/`에 게시해도 서버는 영영 "배포본 없음"이었다 — 확장 자동 업데이트(ADR-0008)
전체가 무동작. **`python -m deepassist.main`으로 띄우면 증상이 안 보인다**(셸이 .env를
export하지 않으므로 변수가 진짜로 없어 기본값이 걸린다). 기동 방식에 따라 갈리는 종류다.

경위·교훈: `memory/trouble_shootings/core-infra.md`.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_SAMPLE = _ROOT / ".env.sample"

# `.env.sample`이 빈 값으로 내보내는 키 — 이들이 "미설정과 같게" 다뤄져야 하는 대상이다.
_BLANK_KEYS = sorted(
    m.group(1)
    for m in re.finditer(r"^([A-Za-z_][A-Za-z_0-9]*)=\s*$", _SAMPLE.read_text(encoding="utf-8"), re.M)
)


def _config_value(name: str, env_value: str | None) -> str:
    """`config.<name>`을 별도 프로세스에서 읽는다(모듈 전역이라 재import가 필요).

    ⚠ 값을 os.environ에 **명시적으로** 넣고 읽는다 — dotenv는 이미 있는 변수를 덮지
      않으므로, 서버에 `.env`가 있든 없든 결과가 같다(판별력이 .env 존재에 좌우되지 않는다).
    """
    env = {k: v for k, v in os.environ.items() if k != "DEEPASSIST_CLIENT_DIST_DIR"}
    if env_value is not None:
        env["DEEPASSIST_CLIENT_DIST_DIR"] = env_value
    out = subprocess.run(
        [sys.executable, "-c",
         f"from deepassist import config; print(config.{name})"],
        cwd=_ROOT, env=env, capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


_DEFAULT_DIST = str(_ROOT / "dist" / "client")


@pytest.mark.parametrize("env_value", ["", "   "])
def test_client_dist_dir_falls_back_when_blank(env_value):
    """빈 값·공백만 — `.env` 경유로 들어오는 실제 형태. 기본값으로 떨어져야 한다.

    ⚠ 이 두 케이스는 `.env` 존재와 무관하게 판정된다 — dotenv는 이미 있는 변수를 덮지 않으므로
      명시적으로 넣은 `""`가 언제나 이긴다.
    """
    assert _config_value("CLIENT_DIST_DIR", env_value) == _DEFAULT_DIST


def test_client_dist_dir_default_when_unset():
    """대조군 — 변수가 아예 없으면 리포의 `dist/client`. (빈 값 케이스의 기준선)

    ⚠ 리포에 `.env`가 있고 거기서 이 키를 정의하면 dotenv가 값을 채우므로 "미설정"을 만들 수
      없다. 그 경우는 판정 불가라 skip한다 — 통과로 위장하지 않는다.
    """
    env_file = _ROOT / ".env"
    if env_file.is_file() and re.search(
            r"^\s*DEEPASSIST_CLIENT_DIST_DIR\s*=", env_file.read_text(encoding="utf-8"), re.M):
        pytest.skip(".env가 이 키를 정의하고 있어 '미설정' 상태를 만들 수 없다")
    assert _config_value("CLIENT_DIST_DIR", None) == _DEFAULT_DIST


def test_client_dist_dir_honors_explicit_value():
    """빈 값을 무시한다고 해서 진짜 설정값까지 무시하면 안 된다(반대 방향 오탐)."""
    assert _config_value("CLIENT_DIST_DIR", "/srv/deepassist-dist") == "/srv/deepassist-dist"


def test_blank_sample_knobs_do_not_rely_on_getenv_default():
    """`.env.sample`이 빈 값으로 내보내는 키는 `os.getenv(K, <비어있지 않은 기본값>)`을
    쓰면 안 된다 — 그 default는 변수가 없을 때만 걸리므로 `.env` 경유 기동에서 죽는다.
    빈 값도 미설정으로 다루려면 `os.getenv(K, "").strip() or <기본값>` 관용구를 쓴다.
    """
    src = (_ROOT / "deepassist" / "config.py").read_text(encoding="utf-8")
    offenders = []
    for key in _BLANK_KEYS:
        for m in re.finditer(rf'os\.getenv\(\s*"{re.escape(key)}"\s*,\s*(?P<d>[^)]*)\)', src):
            default = m.group("d").strip()
            if default not in ('""', "''"):
                offenders.append(f"{key} → default={default}")
    assert not offenders, (
        "빈 값으로 내보내는 노브가 getenv default에 의존한다: " + "; ".join(offenders))
