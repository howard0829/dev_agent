"""`build_client.sh`의 **게시 단계** — 순서와 원자성.

## 왜 테스트인가

게시는 살아있는 서버의 디렉토리를 바꾸는 동작이고, 그 순간 다른 사용자는 이미
`/api/client/latest`를 읽었거나 vsix를 내려받는 중일 수 있다. 순서가 어긋나면 증상이
**빌드한 사람이 아니라 남의 PC에서** 나타난다:

- 매니페스트를 먼저 바꾸고 파일을 나중에 놓으면 → 그 사이 클라는 **404**.
- 예전 vsix를 먼저 지우면 → 옛 매니페스트를 든 클라가 없는 파일을 받으러 간다(**404**).
- 같은 버전을 `cp`로 제자리에 덮어쓰면 → 내려받는 중인 파일이 **그 자리에서 잘린다**
  ("크기 불일치 — 기대 346706, 실제 346735", 2026-09-04 실사고).

⚠ 빌드(npm·vsce)는 돌리지 않는다. `PUBLISH-BEGIN`~`PUBLISH-END` 마커 사이를 **잘라내
  그대로 실행**하므로, 검증되는 것은 실제 스크립트의 그 줄들이다(복제본이 아니다).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = _ROOT / "build_client.sh"
_BEGIN = "# >>> PUBLISH-BEGIN"
_END = "# <<< PUBLISH-END"


def _publish_block() -> str:
    """스크립트에서 게시 단계만 잘라낸다. 마커가 없으면 **실패**한다(조용히 넘기지 않는다)."""
    src = _SCRIPT.read_text(encoding="utf-8")
    assert _BEGIN in src and _END in src, "build_client.sh의 게시 마커가 사라졌다"
    body = src.split(_BEGIN, 1)[1].split(_END, 1)[0]
    # 색상 변수와 PUBLISH 플래그만 채워 주면 이 블록은 자립한다.
    return "set -e\nPUBLISH=1\nGREEN=''; YELLOW=''; RED=''; CYAN=''; NC=''\n" + body


def _run_publish(tmp_path: Path, vsix: Path, version: str, expect_ok: bool = True,
                 **env_extra) -> subprocess.CompletedProcess:
    env = {
        "PATH": os.environ["PATH"],
        "PUBLISH_DIR": str(tmp_path),
        "VSIX_PATH": str(vsix),
        "CUR_VER": version,
        **env_extra,
    }
    proc = subprocess.run(
        ["bash", "-c", _publish_block()], env=env, capture_output=True, text=True)
    if expect_ok:
        assert proc.returncode == 0, f"게시 실패: {proc.stderr or proc.stdout}"
    else:
        assert proc.returncode != 0, "실패해야 할 게시가 성공했다"
    return proc


def _make_vsix(path: Path, payload: bytes) -> Path:
    path.write_bytes(payload)
    return path


def _manifest(dist: Path) -> dict:
    return json.loads((dist / "latest.json").read_text(encoding="utf-8"))


@pytest.fixture()
def dist(tmp_path):
    d = tmp_path / "client"
    d.mkdir()
    return d


def test_manifest_matches_the_published_file(dist, tmp_path):
    """가장 기본 — 매니페스트의 size·sha256이 실제로 놓인 파일과 같은가."""
    body = b"vsix bytes" * 40
    src = _make_vsix(tmp_path / "deepassist-1.0.18.vsix", body)
    _run_publish(dist, src, "1.0.18")

    m = _manifest(dist)
    placed = dist / m["filename"]
    assert placed.is_file()
    assert m["size"] == placed.stat().st_size == len(body)
    assert m["sha256"] == hashlib.sha256(body).hexdigest()
    assert m["version"] == "1.0.18"


def test_same_version_republish_replaces_by_rename(dist, tmp_path):
    """같은 버전으로 다시 게시할 때 **내려받는 중인 파일을 제자리에서 자르지 않는다**.

    `cp`로 덮어쓰면 이미 열려 있는 fd가 잘린 파일을 마저 읽는다. `mv`(rename)로 바꾸면
    열린 fd는 옛 inode를 끝까지 읽으므로 진행 중인 다운로드가 깨지지 않는다.
    여기서는 그것을 **inode가 바뀌었는가**로 판정한다(같으면 제자리 덮어쓰기다).
    """
    name = "deepassist-1.0.18.vsix"
    _run_publish(dist, _make_vsix(tmp_path / name, b"first generation"), "1.0.18")
    first_inode = (dist / name).stat().st_ino

    # 진행 중인 다운로드를 흉내 낸다 — 교체 전에 열어 둔 fd.
    with (dist / name).open("rb") as inflight:
        _run_publish(dist, _make_vsix(tmp_path / name, b"second generation, longer"), "1.0.18")
        # 옛 세대를 끝까지 읽을 수 있어야 한다(잘리지 않았다).
        assert inflight.read() == b"first generation"

    assert (dist / name).stat().st_ino != first_inode, "제자리에서 덮어썼다(cp)"
    m = _manifest(dist)
    assert m["size"] == len(b"second generation, longer")
    assert m["sha256"] == hashlib.sha256(b"second generation, longer").hexdigest()


def test_old_vsix_is_pruned_only_after_manifest_swap(dist, tmp_path):
    """예전 버전 파일은 정리하되, **새 매니페스트가 자리 잡은 뒤에** 지운다.

    ⚠ 순서를 뒤집으면 그 사이에 옛 매니페스트를 든 클라가 이미 없는 파일을 받으러 간다.
      여기서는 결과만 본다(정리됐고, 매니페스트가 가리키는 파일은 남아 있다).
    """
    _run_publish(dist, _make_vsix(tmp_path / "deepassist-1.0.17.vsix", b"old"), "1.0.17")
    assert (dist / "deepassist-1.0.17.vsix").is_file()

    _run_publish(dist, _make_vsix(tmp_path / "deepassist-1.0.18.vsix", b"new one"), "1.0.18")
    assert not (dist / "deepassist-1.0.17.vsix").exists(), "예전 vsix가 남았다"
    assert (dist / "deepassist-1.0.18.vsix").is_file()
    assert _manifest(dist)["filename"] == "deepassist-1.0.18.vsix"


def test_failed_publish_leaves_the_previous_generation_intact(dist, tmp_path):
    """게시가 도중에 실패해도 **이전 세대가 그대로 서빙돼야 한다**.

    이것이 정리 순서를 실제로 판별한다: 예전 vsix를 먼저 지우던 시절에는, 매니페스트를
    바꾸기 전에 죽으면 옛 매니페스트가 **이미 없는 파일**을 가리킨 채 남아 접속하는 모두가
    404를 만났다. 지금은 매니페스트 교체가 끝난 뒤에만 지우므로 실패는 무해하다.

    실패는 `latest.json.tmp` 자리를 디렉토리로 막아 만든다(리다이렉션이 실패 → `set -e`).
    """
    _run_publish(dist, _make_vsix(tmp_path / "deepassist-1.0.17.vsix", b"old"), "1.0.17")
    before = _manifest(dist)

    (dist / "latest.json.tmp").mkdir()          # 매니페스트 쓰기를 막는다
    _run_publish(dist, _make_vsix(tmp_path / "deepassist-1.0.18.vsix", b"new"), "1.0.18",
                 expect_ok=False)

    assert _manifest(dist) == before, "실패했는데 매니페스트가 바뀌었다"
    served = dist / before["filename"]
    assert served.is_file(), "옛 매니페스트가 가리키는 파일이 사라졌다 — 모두가 404를 만난다"
    assert served.stat().st_size == before["size"]


def test_temp_file_does_not_survive(dist, tmp_path):
    """임시 파일이 배포 디렉토리에 남지 않는다 — 남으면 다음 정리·서빙 판단을 흐린다."""
    _run_publish(dist, _make_vsix(tmp_path / "deepassist-1.0.18.vsix", b"x" * 10), "1.0.18")
    leftovers = [p.name for p in dist.iterdir() if p.name.endswith((".part", ".tmp"))]
    assert leftovers == [], f"임시 파일이 남았다: {leftovers}"


def test_foreign_directory_is_not_emptied(dist, tmp_path):
    """`latest.json`이 없는데 vsix가 있으면 **남의 디렉토리**로 보고 지우지 않는다.

    게시가 기본 동작이라 `PUBLISH_DIR`을 잘못 가리키면(예: 홈 디렉토리) 그 안의 vsix를
    통째로 날릴 수 있다 — 그 가드가 정리 시점을 뒤로 옮긴 뒤에도 살아 있는지 고정한다.
    """
    stranger = dist / "someone-elses-1.0.0.vsix"
    stranger.write_bytes(b"not ours")
    _run_publish(dist, _make_vsix(tmp_path / "deepassist-1.0.18.vsix", b"ours"), "1.0.18")
    assert stranger.is_file(), "남의 vsix를 지웠다"
    assert (dist / "deepassist-1.0.18.vsix").is_file()


def test_notes_and_min_version_are_carried(dist, tmp_path):
    """게시 메모·최소 요구 버전이 매니페스트에 실린다(따옴표가 들어와도 깨지지 않는다)."""
    _run_publish(
        dist, _make_vsix(tmp_path / "deepassist-1.0.18.vsix", b"y"), "1.0.18",
        PUBLISH_NOTES='크기 불일치 수정 — "재확인" 추가', PUBLISH_MIN_VERSION="1.0.15")
    m = _manifest(dist)
    assert m["notes"] == '크기 불일치 수정 — "재확인" 추가'
    assert m["min_version"] == "1.0.15"
