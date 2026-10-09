"""클라이언트 vsix 배포본 — 매니페스트 읽기·검증.

`build_client.sh`(게시가 기본 동작)가 vsix와 `latest.json`을 배포 디렉토리
(`config.CLIENT_DIST_DIR`)에 놓고, 서버는 그것을 **읽기만** 한다.
버전·해시를 서버가 계산하지 않는 이유는 SSOT가 하나여야 하기 때문이다 —
버전은 `deepassist-vscode/package.json`, 해시는 빌드 시점의 산출물이다.

⚠ 여기 함수들은 **동기 파일 IO**다. 호출부(WS 핸들러·HTTP 라우트)에서
  `asyncio.to_thread`로 감싼다 — 다중 클라가 한 이벤트 루프에 올라타 있다.

설계 배경·기각안: `docs/adr/0008-server-hosted-client-update.html`.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

# 배포 디렉토리 안의 매니페스트 파일명. build_client.sh와 **같은 이름**이어야 한다.
MANIFEST_NAME = "latest.json"
# 클라가 vsix를 받아 갈 경로. session_init payload에도 이 값이 실린다.
DOWNLOAD_PATH = "/api/client/download"
# 클라가 **내려받기 직전에** 매니페스트를 다시 읽어 갈 경로. `session_init`으로 준 size·sha256은
# 접속 시점의 값이라, 그 사이 재게시가 있으면 옛 기대값과 새 바이트가 만나 무결성 검증이
# 실패한다(2026-09-04 실사고). 기대값과 바이트를 같은 세대에서 얻게 하는 것이 이 경로다.
# ⚠ `main.py`의 라우트와 같은 문자열이어야 한다.
MANIFEST_PATH = "/api/client/latest"
# 매니페스트 읽기에 허용하는 시간. 로컬 디스크에서는 1ms도 안 걸리지만, 배포 디렉토리를
# 네트워크 마운트로 잡으면 **응답하지 않을 수 있다**. 그때 핸드셰이크가 함께 멈추면
# 부가 기능 하나가 접속 자체를 막는다 — 그건 이 기능이 가져도 되는 권한이 아니다.
MANIFEST_READ_TIMEOUT = 3.0

_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _reject(reason: str, **kv) -> None:
    """왜 배포본을 못 읽었는지 남긴다 — 조용히 None을 돌려주지 않는다."""
    logger.warning("클라이언트 배포본 무시 — %s%s", reason,
                   "".join(f" {k}={v!r}" for k, v in kv.items()))


def read_manifest(dist_dir: str | Path) -> dict | None:
    """검증을 통과한 매니페스트, 없거나 어긋나면 ``None``.

    "아직 배포하지 않음"(파일 없음)은 **정상 상태**라 debug로만 남기고, 그 밖의
    불일치(깨진 JSON·필드 누락·실물 vsix 없음)는 warning으로 남긴다. 여기서 걸러야
    클라가 "새 버전이 있다"는 알림을 받고도 404를 만나는 일이 없다.
    """
    base = Path(dist_dir)
    path = base / MANIFEST_NAME
    if not path.is_file():
        logger.debug("클라이언트 배포본 없음 — %s", path)
        return None

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        _reject(f"매니페스트를 읽을 수 없음: {exc}", path=str(path))
        return None
    if not isinstance(raw, dict):
        _reject("매니페스트가 객체가 아님", path=str(path))
        return None

    version = str(raw.get("version", "")).strip()
    filename = str(raw.get("filename", "")).strip()
    sha256 = str(raw.get("sha256", "")).strip().lower()
    size = raw.get("size")

    if not _VERSION_RE.match(version):
        _reject("version이 N.N.N 형식이 아님", version=version)
        return None
    # ⚠ 경로 순회 차단 — filename은 **디렉토리 성분 없는 순수 파일명**이어야 한다.
    #   매니페스트는 사람이 손으로 고칠 수 있는 파일이고, 이 값이 그대로 파일 열기에 쓰인다.
    if filename != Path(filename).name or not filename.endswith(".vsix") \
            or filename.startswith("."):
        _reject("filename이 순수 .vsix 파일명이 아님", filename=filename)
        return None
    if not _SHA256_RE.match(sha256):
        _reject("sha256이 64자리 16진수가 아님", sha256=sha256)
        return None
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        _reject("size가 양의 정수가 아님", size=size)
        return None

    vsix = base / filename
    if not vsix.is_file():
        _reject("매니페스트가 가리키는 vsix가 없음", path=str(vsix))
        return None
    actual = vsix.stat().st_size
    if actual != size:
        # 크기가 다르면 sha256도 틀렸다는 뜻 — 클라의 무결성 검증이 실패할 것이므로 여기서 막는다.
        _reject("vsix 크기가 매니페스트와 다름", expected=size, actual=actual)
        return None

    out = {"version": version, "filename": filename, "sha256": sha256, "size": size}
    notes = str(raw.get("notes", "")).strip()
    if notes:
        out["notes"] = notes
    # 권고값 — 서버가 구버전 클라를 차단하지는 않는다(와이어 계약은 추가만).
    min_version = str(raw.get("min_version", "")).strip()
    if min_version:
        if not _VERSION_RE.match(min_version):
            # 나머지가 멀쩡하면 배포 자체를 버릴 이유는 없다 — 이 필드만 떨어뜨린다.
            _reject("min_version 형식이 잘못됨 — 이 필드만 무시", min_version=min_version)
        elif compare_versions(min_version, version) > 0:
            # ⚠ 게시본보다 높은 최소 요구는 **아무도 만족할 수 없다** — 업데이트를 끝까지
            #   설치해도 경고가 계속 뜬다. 게시자의 오타이므로 요구 쪽을 버린다(게시본은 유효).
            _reject("min_version이 게시 버전보다 높음 — 이 필드만 무시",
                    min_version=min_version, version=version)
        else:
            out["min_version"] = min_version
    return out


def compare_versions(a: str, b: str) -> int:
    """`N.N.N` 두 개를 숫자로 비교. a>b면 1, a<b면 -1, 같으면 0.

    ⚠ 형식이 아닌 값은 **비교하지 않고 0**을 돌려준다(판단 보류). 모르는 것을 "낮다"로
      단정하면 구버전 경고가 거짓으로 쏟아진다 — 버전을 아예 보고하지 않는 구버전 확장이
      실제로 있다.
    """
    if not (_VERSION_RE.match(a.strip()) and _VERSION_RE.match(b.strip())):
        return 0
    pa = [int(x) for x in a.strip().split(".")]
    pb = [int(x) for x in b.strip().split(".")]
    return (pa > pb) - (pa < pb)


def vsix_path(dist_dir: str | Path, manifest: dict) -> Path:
    """매니페스트가 가리키는 vsix의 절대 경로. `read_manifest`가 검증한 값만 넘길 것."""
    return Path(dist_dir) / manifest["filename"]


def update_payload(manifest: dict) -> dict:
    """`session_init.client_update`에 실을 형태 — 매니페스트 + 내려받을 경로.

    경로만 주고 **호스트는 주지 않는다.** 클라는 자기가 이미 붙어 있는 서버 주소에서
    파생해 받는다 — 매니페스트가 임의 호스트로 유도할 수 없게 하기 위함이다.

    `manifest_path`는 **가산 필드**다(구버전 클라는 무시하고 기본 경로로 떨어진다).
    """
    return {
        **manifest,
        "download_path": DOWNLOAD_PATH,
        "manifest_path": MANIFEST_PATH,
    }
