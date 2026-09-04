"""클라이언트 vsix 배포 매니페스트 — **어긋난 배포본을 알리지 않는가**.

## 왜 테스트인가

이 매니페스트는 사람이 손으로도 고칠 수 있는 파일이고, 그 내용이 그대로
`session_init.client_update`로 전 클라이언트에 나간다. 어긋난 값을 통과시키면 증상이
서버가 아니라 **사용자 PC에서** 나타난다 — "업데이트 알림을 눌렀더니 404"·"받은 파일의
해시가 안 맞는다". 게다가 `filename`은 그대로 파일 열기에 쓰이므로 **경로 순회**를
여기서 막지 않으면 배포 디렉토리 밖 파일이 서빙된다.

⚠ 커버하는 것은 **매니페스트 계약**뿐이다. HTTP 라우트·session_init 전송은 fastapi/WS가
  필요해 여기서 덮지 않는다(리포의 부분 커버리지 방침).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepassist import client_dist

_SHA = "a" * 64


def _publish(tmp_path, *, body: bytes = b"vsix-bytes", **overrides):
    """정상 배포본을 만들고, overrides로 한 항목만 어긋나게 한다."""
    (tmp_path / "deepassist-1.0.2.vsix").write_bytes(body)
    manifest = {
        "version": "1.0.2",
        "filename": "deepassist-1.0.2.vsix",
        "sha256": _SHA,
        "size": len(body),
    }
    manifest.update(overrides)
    for key, value in list(manifest.items()):
        if value is None:                   # None → 그 키를 아예 뺀다
            del manifest[key]
    (tmp_path / client_dist.MANIFEST_NAME).write_text(
        json.dumps(manifest), encoding="utf-8")
    return manifest


def test_valid_manifest_is_read(tmp_path):
    _publish(tmp_path)
    got = client_dist.read_manifest(tmp_path)
    assert got == {"version": "1.0.2", "filename": "deepassist-1.0.2.vsix",
                   "sha256": _SHA, "size": len(b"vsix-bytes")}


def test_missing_dir_is_not_an_error(tmp_path):
    """아직 게시하지 않은 상태는 **정상**이다 — None이면 서버가 필드를 붙이지 않는다."""
    assert client_dist.read_manifest(tmp_path / "nope") is None


def test_broken_json_is_rejected(tmp_path):
    _publish(tmp_path)
    (tmp_path / client_dist.MANIFEST_NAME).write_text("{ not json", encoding="utf-8")
    assert client_dist.read_manifest(tmp_path) is None


@pytest.mark.parametrize("bad", ["1.0", "v1.0.2", "1.0.2-rc1", ""])
def test_version_must_be_three_numbers(tmp_path, bad):
    _publish(tmp_path, version=bad)
    assert client_dist.read_manifest(tmp_path) is None


@pytest.mark.parametrize("bad", ["deepassist-1.0.2.zip", ".hidden.vsix", ""])
def test_filename_must_be_plain_vsix(tmp_path, bad):
    """`filename`은 파일 열기에 그대로 쓰인다 — 순수 .vsix 파일명만 통과시킨다."""
    _publish(tmp_path, filename=bad)
    assert client_dist.read_manifest(tmp_path) is None


@pytest.mark.parametrize("escape", ["../outside.vsix", "sub/inside.vsix"])
def test_filename_cannot_escape_dist_dir(tmp_path, escape):
    """배포 디렉토리 **밖**을 가리키면 거부한다.

    ⚠ 이 테스트는 "실물이 존재하고 크기까지 맞는" 파일을 심어 둔다 — 그러지 않으면
      존재 검사·크기 검사에 먼저 걸려 **경로 가드가 없어도 통과**한다(가짜 통과).
    """
    dist = tmp_path / "dist"
    dist.mkdir()
    body = b"vsix-bytes"
    target = dist / escape
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)
    _publish(dist, body=body, filename=escape)
    assert client_dist.read_manifest(dist) is None


def test_sha256_must_be_64_hex(tmp_path):
    _publish(tmp_path, sha256="deadbeef")
    assert client_dist.read_manifest(tmp_path) is None


@pytest.mark.parametrize("bad", [0, -1, "10", True, None])
def test_size_must_be_positive_int(tmp_path, bad):
    _publish(tmp_path, size=bad)
    assert client_dist.read_manifest(tmp_path) is None


def test_size_mismatch_is_rejected(tmp_path):
    """크기가 다르면 sha256도 틀렸다는 뜻 — 클라의 무결성 검증이 실패하기 전에 막는다."""
    _publish(tmp_path, size=999999)
    assert client_dist.read_manifest(tmp_path) is None


def test_manifest_pointing_at_missing_vsix_is_rejected(tmp_path):
    _publish(tmp_path)
    (tmp_path / "deepassist-1.0.2.vsix").unlink()
    assert client_dist.read_manifest(tmp_path) is None


def test_optional_fields_pass_through(tmp_path):
    _publish(tmp_path, notes="끊김 대응", min_version="1.0.0")
    got = client_dist.read_manifest(tmp_path)
    assert got["notes"] == "끊김 대응" and got["min_version"] == "1.0.0"


def test_min_version_above_published_is_dropped(tmp_path):
    """게시본보다 높은 최소 요구는 **아무도 만족할 수 없다** — 게시자의 오타다.

    통과시키면 사용자는 최신 버전을 설치하고도 "업데이트가 필요합니다" 경고를 계속 본다
    (그리고 자동 업데이트를 꺼 둔 사람에게도 뜬다). 배포본 자체는 유효하므로 요구만 버린다.
    """
    _publish(tmp_path, min_version="9.9.9")
    got = client_dist.read_manifest(tmp_path)
    assert got is not None and "min_version" not in got


def test_min_version_equal_to_published_is_kept(tmp_path):
    """같은 값은 정상이다 — "이 버전 이상"이라는 뜻이므로 경계에서 버리면 안 된다."""
    _publish(tmp_path, min_version="1.0.2")
    assert client_dist.read_manifest(tmp_path)["min_version"] == "1.0.2"


def test_bad_min_version_drops_only_that_field(tmp_path):
    """나머지가 멀쩡하면 배포 자체를 버리지 않는다 — 권고 필드 하나만 떨어뜨린다."""
    _publish(tmp_path, min_version="latest")
    got = client_dist.read_manifest(tmp_path)
    assert got is not None and "min_version" not in got


def test_unknown_fields_are_not_forwarded(tmp_path):
    """모르는 필드를 그대로 클라에 흘리지 않는다(매니페스트는 신뢰 경계 밖이다)."""
    _publish(tmp_path, secret="do-not-leak")
    got = client_dist.read_manifest(tmp_path)
    assert got is not None and "secret" not in got


def test_update_payload_adds_path_only(tmp_path):
    """호스트는 주지 않는다 — 클라가 자기가 붙어 있는 서버에서 파생한다."""
    manifest = _publish(tmp_path)
    payload = client_dist.update_payload(client_dist.read_manifest(tmp_path))
    assert payload["download_path"] == client_dist.DOWNLOAD_PATH
    assert "://" not in payload["download_path"]
    assert payload["version"] == manifest["version"]


def test_update_payload_carries_manifest_path(tmp_path):
    """매니페스트를 **다시 읽을** 경로도 함께 준다.

    ⚠ 이 필드가 없으면 클라는 접속 시점의 size·sha256에 갇힌다. 그 사이 재게시가 있으면
      "크기 불일치 — 기대 346706, 실제 346735"로 업데이트가 죽는다(2026-09-04 실사고).
      기대값과 바이트가 **같은 세대**에서 오게 하는 것이 이 경로의 존재 이유다.
    """
    _publish(tmp_path)
    payload = client_dist.update_payload(client_dist.read_manifest(tmp_path))
    assert payload["manifest_path"] == client_dist.MANIFEST_PATH
    # 호스트는 주지 않는다 — download_path와 같은 이유(임의 호스트 유도 차단).
    assert "://" not in payload["manifest_path"]


def test_paths_match_actual_routes():
    """`MANIFEST_PATH`·`DOWNLOAD_PATH`가 실제 라우트와 같은가 — 한쪽만 바꾸면 조용히 어긋난다.

    클라는 이 문자열을 그대로 GET한다. 라우트를 옮기고 상수를 두면 재확인이 404가 되고,
    그때 클라는 **옛 기대값으로 진행**해 원래 증상으로 되돌아간다(조용한 회귀).

    ⚠ `deepassist.main`을 import하지 않고 **소스 텍스트**로 확인한다 — fastapi가 필요한
      import는 이 스위트의 전제(네트워크·무거운 의존 없이 도는 순수 계약)를 깨기 때문이다.
    """
    src = (Path(__file__).resolve().parents[1] / "deepassist" / "main.py").read_text("utf-8")
    for path in (client_dist.MANIFEST_PATH, client_dist.DOWNLOAD_PATH):
        # ⚠ `in src`를 그대로 assert하면 실패 출력에 main.py 전문이 실린다 — 판정만 남긴다.
        declared = f'@app.get("{path}")' in src
        assert declared, f"main.py에 {path} 라우트가 없다"


# ── 접속 클라 버전 판정 (서버 로그의 INFO/WARNING을 가른다) ───────────────────

@pytest.mark.parametrize("a,b,expected", [
    ("1.0.3", "1.0.2", 1),
    ("1.0.2", "1.0.3", -1),
    ("1.0.2", "1.0.2", 0),
    ("1.0.10", "1.0.9", 1),      # 문자열 비교였다면 뒤집힌다
    ("1.2.0", "1.10.0", -1),
])
def test_compare_versions(a, b, expected):
    assert client_dist.compare_versions(a, b) == expected


@pytest.mark.parametrize("a,b", [("", "1.0.0"), ("1.0", "1.0.0"), ("v1.0.0", "1.0.0"),
                                 ("1.0.0", "latest")])
def test_compare_versions_suspends_judgement(a, b):
    """형식이 아니면 **판단 보류(0)** — 모르는 것을 '낮다'로 단정하면 거짓 경고가 쏟아진다.

    버전을 아예 보고하지 않는 구버전 확장이 실제로 있다(필드가 없던 시절의 vsix).
    """
    assert client_dist.compare_versions(a, b) == 0
