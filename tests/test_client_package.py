"""`build_client.sh`의 **패키징 단계** — 실패하면 멈추고, 게시할 파일은 방금 만든 그 버전뿐이다.

## 왜 테스트인가

v1.4.0까지 `npx @vscode/vsce package … | tail -3` 이었다. 파이프의 종료 코드는 `tail`의 것이라 패키징이 실패해도 `set -e`가
멈추지 않았고, 이어서 `ls -t ./*.vsix | head -1`이 **폴더에 남아 있던 옛 vsix**를 골랐다. 그 결과 1.2.2 파일이
`version: 1.4.0` 매니페스트로 게시됐고 스크립트는 "빌드 완료"와 종료 코드 0을 냈다(2026-11-29 재현). 받은 사람은 구버전으로
내려가고, 매니페스트 버전이 더 높으니 업데이트 알림이 끝없이 되풀이된다 — 증상이 빌드한 사람이 아니라 남의 PC에서 난다.

⚠ npm · vsce는 돌리지 않는다. `PACKAGE-BEGIN`~`PACKAGE-END` 사이를 잘라내 가짜 `npx`와 함께 그대로 실행한다.
"""

from __future__ import annotations

import json
import os
import subprocess
import zipfile
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = _ROOT / "build_client.sh"
_BEGIN = "# >>> PACKAGE-BEGIN"
_END = "# <<< PACKAGE-END"


def _block() -> str:
    src = _SCRIPT.read_text(encoding="utf-8")
    assert _BEGIN in src and _END in src, "build_client.sh의 패키징 마커가 사라졌다"
    return "set -e\nGREEN=''; YELLOW=''; RED=''; CYAN=''; NC=''\n" + src.split(_BEGIN, 1)[1].split(_END, 1)[0]


def _vsix(path: Path, version: str) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("extension/package.json", json.dumps({"name": "deepassist", "version": version}))
    return path


@pytest.fixture()
def ext(tmp_path):
    d = tmp_path / "ext"
    d.mkdir()
    (d / "package.json").write_text(json.dumps({"name": "deepassist", "version": "1.4.0"}), encoding="utf-8")
    return d


def _run(ext: Path, npx: str, tail: str = 'echo "PICKED=$VSIX_PATH"') -> subprocess.CompletedProcess:
    """가짜 `npx`는 `-o <경로>` 인자를 `$OUT`으로 받는다."""
    bin_dir = ext.parent / "bin"
    bin_dir.mkdir(exist_ok=True)
    fake = bin_dir / "npx"
    fake.write_text('#!/bin/bash\nOUT=""\nwhile [ $# -gt 0 ]; do case "$1" in -o|--out) OUT="$2"; shift;; esac; shift; done\n' + npx,
                    encoding="utf-8")
    fake.chmod(0o755)
    env = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "VSCODE_DIR": str(ext), "CUR_VER": "1.4.0",
           "TMPDIR": str(ext.parent), "SRC": str(ext.parent / "made.vsix")}
    return subprocess.run(["bash", "-c", _block() + "\n" + tail], cwd=ext, env=env, capture_output=True, text=True)


def test_failed_packaging_stops_and_never_picks_an_old_vsix(ext):
    _vsix(ext / "deepassist-1.2.2.vsix", "1.2.2")
    r = _run(ext, 'echo "ERROR  Extension entrypoint(s) missing." >&2\nexit 1\n')
    assert r.returncode != 0, "패키징이 실패했는데 계속 갔다"
    assert "PICKED" not in r.stdout
    assert "entrypoint(s) missing" in r.stdout + r.stderr, "vsce가 말한 이유가 보여야 한다"


def test_success_picks_exactly_this_version(ext, tmp_path):
    _vsix(tmp_path / "made.vsix", "1.4.0")
    old = _vsix(ext / "deepassist-9.9.9.vsix", "9.9.9")
    os.utime(old, (4_000_000_000, 4_000_000_000))
    r = _run(ext, 'cp "$SRC" "$OUT"\n')
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"PICKED={ext}/deepassist-1.4.0.vsix" in r.stdout, "가장 새 파일이 아니라 이 버전의 파일이어야 한다"


def test_success_without_output_stops(ext):
    _vsix(ext / "deepassist-1.4.0.vsix", "1.4.0")
    r = _run(ext, "exit 0\n")
    assert r.returncode != 0, "vsce가 파일을 만들지 않았는데 예전에 만든 같은 버전 파일로 넘어갔다"
    assert (ext / "deepassist-1.4.0.vsix").exists(), "예전 산출물은 지우지 않는다"


def test_version_mismatch_inside_the_package_stops(ext, tmp_path):
    _vsix(tmp_path / "made.vsix", "1.3.0")
    r = _run(ext, 'cp "$SRC" "$OUT"\n')
    assert r.returncode != 0, "안에 든 버전이 다른 패키지를 받아들였다"
