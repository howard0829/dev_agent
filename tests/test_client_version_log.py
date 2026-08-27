"""접속한 확장 버전 로깅 — **언제 WARNING인가**.

## 왜 테스트인가

기본 로그 레벨이 WARNING이라 INFO 줄은 평소에 보이지 않는다. 그래서 "조치가 필요한 경우"의
판정이 틀리면 두 방향 모두 나쁘다: 너무 좁으면 구버전이 붙어 있어도 아무도 모르고, 너무
넓으면 정상 접속마다 경고가 쏟아져 **진짜 경고가 묻힌다**(이 저장소에서 반복된 실패 방식).

⚠ 여기서 덮는 것은 **판정과 문구**뿐이다. WS 수신 루프가 이 함수를 실제로 부르는지는
  fastapi/WS가 필요해 덮지 않는다(부분 커버리지 방침).
"""

from __future__ import annotations

import logging

from deepassist.ws import handler

_MANIFEST = {"version": "1.0.3", "filename": "x.vsix", "sha256": "a" * 64, "size": 1}


def _levels(caplog):
    return [(r.levelno, r.getMessage()) for r in caplog.records]


def test_normal_client_is_info(caplog):
    with caplog.at_level(logging.INFO, logger=handler.logger.name):
        handler._log_client_version({"client_version": "1.0.3"}, _MANIFEST)
    (level, msg), = _levels(caplog)
    assert level == logging.INFO
    assert "1.0.3" in msg


def test_below_min_version_is_warning(caplog):
    """조치가 필요한 유일한 경우 — 기본 레벨에서 보여야 한다."""
    manifest = {**_MANIFEST, "min_version": "1.0.3"}
    with caplog.at_level(logging.INFO, logger=handler.logger.name):
        handler._log_client_version({"client_version": "1.0.1"}, manifest)
    (level, msg), = _levels(caplog)
    assert level == logging.WARNING
    assert "1.0.1" in msg and "1.0.3" in msg


def test_at_min_version_is_not_warning(caplog):
    """최소 요구와 **같으면** 문제가 아니다 — 경계에서 거짓 경고를 내지 않는다."""
    manifest = {**_MANIFEST, "min_version": "1.0.3"}
    with caplog.at_level(logging.INFO, logger=handler.logger.name):
        handler._log_client_version({"client_version": "1.0.3"}, manifest)
    (level, _), = _levels(caplog)
    assert level == logging.INFO


def test_old_client_without_version_field_is_not_warning(caplog):
    """버전을 보고하지 않는 구버전 확장이 실제로 있다 — 그것만으로 경고하지 않는다."""
    manifest = {**_MANIFEST, "min_version": "1.0.3"}
    with caplog.at_level(logging.INFO, logger=handler.logger.name):
        handler._log_client_version({"client_os": "windows"}, manifest)
    (level, msg), = _levels(caplog)
    assert level == logging.INFO
    assert "미보고" in msg


def test_no_manifest_still_logs_version(caplog):
    """게시본이 없어도(미게시) 누가 붙었는지는 남는다."""
    with caplog.at_level(logging.INFO, logger=handler.logger.name):
        handler._log_client_version({"client_version": "1.0.2"}, None)
    (level, msg), = _levels(caplog)
    assert level == logging.INFO
    assert "1.0.2" in msg


def test_unparseable_version_is_not_warning(caplog):
    """형식이 아니면 판단 보류 — '낮다'로 단정해 거짓 경고를 내지 않는다."""
    manifest = {**_MANIFEST, "min_version": "1.0.3"}
    with caplog.at_level(logging.INFO, logger=handler.logger.name):
        handler._log_client_version({"client_version": "dev"}, manifest)
    (level, _), = _levels(caplog)
    assert level == logging.INFO
