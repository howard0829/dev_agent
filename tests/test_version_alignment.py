"""서버 `__version__`이 클라 vsix version과 **같은 번호인가**.

## 왜 테스트인가

`deepassist/__init__.py`의 `__version__`은 `/api/health`의 `version`으로 그대로 나간다 —
사용자가 붙어 있는 서버가 어느 릴리스인지 확인하는 **유일한 표면**이다. 그런데 실제로 값을
올리는 계기는 **클라 쪽**에 있다: 확장을 고치면 `deepassist-vscode/package.json`의 version을
올려야 알림이 나가므로(CLAUDE.md 확산 표) 그쪽은 커밋마다 올라가지만, 서버 `__version__`은
아무도 강제하지 않아 조용히 뒤처진다.

2026-09-03에 실제로 그랬다 — 클라가 1.0.11·1.0.12로 두 번 올라가는 동안(그중 `1.0.12`는
`deepassist/ws/session.py`까지 함께 고쳤다) 서버는 `1.0.10`에 멈춰 있었다. 증상이 없다:
서버는 정상 동작하고, health를 눈으로 대조해야만 어긋남이 보인다. 그래서 **리뷰로 잡히지 않고
드리프트가 누적**된다.

이 테스트는 그 대조를 커밋 전으로 옮긴다.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_INIT = _ROOT / "deepassist" / "__init__.py"
_PACKAGE_JSON = _ROOT / "deepassist-vscode" / "package.json"

_VERSION = re.compile(r'^__version__\s*=\s*"(?P<value>[^"]+)"', re.MULTILINE)


def _server_version() -> str:
    """`__init__.py`를 **import 없이** 읽는다 — SDK 미설치 환경에서도 돌아야 한다."""
    m = _VERSION.search(_INIT.read_text(encoding="utf-8"))
    assert m, f"{_INIT}에서 `__version__ = \"...\"` 줄을 찾지 못했다"
    return m.group("value")


def _client_version() -> str:
    return json.loads(_PACKAGE_JSON.read_text(encoding="utf-8"))["version"]


def test_server_version_matches_client_vsix() -> None:
    server, client = _server_version(), _client_version()
    assert server == client, (
        f"서버 __version__({server}) != 클라 vsix version({client}). "
        "클라 version을 올렸으면 deepassist/__init__.py의 __version__도 같은 번호로 올린다 "
        "— 이 값이 /api/health의 version으로 나가므로 어긋나면 붙어 있는 서버의 릴리스를 "
        "확인할 수 없다."
    )


def test_versions_are_semver_triplets() -> None:
    """`client_dist`의 버전 비교가 **정수 3개**를 전제한다 — 그 전제를 여기서도 고정."""
    for label, value in (("서버", _server_version()), ("클라", _client_version())):
        assert re.fullmatch(r"\d+\.\d+\.\d+", value), f"{label} version이 X.Y.Z 형태가 아니다: {value}"
