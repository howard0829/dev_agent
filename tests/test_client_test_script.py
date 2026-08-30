"""클라 `npm test`가 **실제로 테스트 파일을 집어 오는가**.

## 왜 테스트인가

클라 테스트는 파이썬 스위트와 따로 돌기 때문에, 러너 명령 자체가 무동작이 되면
**아무도 모른다.** 2026-08-21에 실제로 그랬다 — 스크립트가
`node --test "test/*.test.js"` → `node --test test/`로 바뀌었는데, Node 21+부터 위치
인자가 **경로가 아니라 glob 패턴**이라 `test/`는 디렉토리 자신에 매칭되고 Node가 그것을
테스트 파일로 실행하려다 `MODULE_NOT_FOUND`로 죽는다. 화면에는 `pass 0 / fail 1`로 찍혀
**"테스트 하나가 깨졌네"로 읽히지 "86건이 통째로 안 돌았다"로는 읽히지 않는다.**
Node 20에서는 정상 동작하므로 개발 머신의 Node 버전에 따라 갈린다.

⚠ 이 파일은 **파이썬 스위트**에 둔다. 클라 스위트에 두면 러너가 죽는 순간 가드도 함께
  죽어 자기 자신을 지키지 못한다.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path

_EXT = Path(__file__).resolve().parent.parent / "deepassist-vscode"
_PKG = json.loads((_EXT / "package.json").read_text(encoding="utf-8"))


def _matched_files() -> set[Path]:
    """`npm test` 명령의 위치 인자를 glob으로 풀어 실제로 매칭되는 파일 집합을 낸다."""
    argv = shlex.split(_PKG["scripts"]["test"])
    patterns = [a for a in argv[argv.index("--test") + 1:] if not a.startswith("-")]
    matched: set[Path] = set()
    for pattern in patterns:
        matched.update(p for p in _EXT.glob(pattern) if p.is_file())
    return matched


def test_npm_test_collects_every_test_file():
    """`test/**/*.test.js` 전부가 러너에 잡혀야 한다 — 하나라도 빠지면 조용히 안 돈다."""
    expected = set(_EXT.glob("test/**/*.test.js"))
    assert expected, "클라 테스트 파일이 하나도 없다 — 경로 전제가 깨졌다"
    missing = sorted(str(p.relative_to(_EXT)) for p in expected - _matched_files())
    assert not missing, (
        f"`npm test`가 집어오지 못하는 테스트: {missing} "
        f"(현재 스크립트: {_PKG['scripts']['test']!r})")


def test_npm_test_matches_only_test_files():
    """디렉토리·헬퍼처럼 테스트가 아닌 경로를 러너에 넘기면 Node가 그것을 실행하려다
    죽는다(`node --test test/`가 그랬다). 매칭 결과는 `*.test.js`뿐이어야 한다."""
    strays = sorted(str(p.relative_to(_EXT)) for p in _matched_files()
                    if not p.name.endswith(".test.js"))
    assert not strays, f"테스트가 아닌 경로가 러너에 넘어간다: {strays}"
