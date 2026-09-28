"""접속 사용자 신원 — 헤더 읽기·정리·로그 문구.

## 왜 테스트인가

이 값은 **클라이언트가 만들어 보내고 그대로 로그 줄이 된다.** 두 가지가 조용히 깨질 수 있다:

1. **percent-decoding** — 이름·부서가 한글인데 HTTP 헤더 값은 latin-1 범위여야 한다. 클라가
   `encodeURIComponent`로 싣고 서버가 `unquote`로 되돌리는데, 한쪽만 바뀌면 로그에는
   `%ED%99%8D...`가 그대로 남거나 값이 통째로 사라진다.
2. **로그 인젝션** — 클라가 헤더에 개행을 넣으면 **가짜 로그 줄**을 만들 수 있다. 이건 실패가
   아니라 위조라서, 깨져도 아무 오류가 나지 않고 로그를 읽는 사람만 속는다.

그리고 문구가 세 상태(정상 / 이름·부서 없음 / 미보고)를 **구분해야** 원인을 짚을 수 있다 —
"안 왔다"와 "조회가 실패했다"를 합치면 다음 사고에서 또 추측만 하게 된다.

⚠ 여기서 덮는 것은 **읽기·정리·문구**뿐이다. WS 핸드셰이크가 이 함수를 실제로 부르는지는
  fastapi/WS가 필요해 덮지 않는다(부분 커버리지 방침).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from urllib.parse import quote

import pytest

from deepassist.ws import handler
from deepassist.ws.access_log import RepeatSuppressor


class _Headers(dict):
    """Starlette `Headers`의 최소 대역 — 소문자 키 조회만 쓴다."""

    def get(self, key, default=""):        # noqa: D102
        return super().get(key.lower(), default)


def _headers(**kwargs) -> _Headers:
    """클라가 보내는 형태 그대로 만든다 — 값은 percent-encoding 되어 있다."""
    name_map = {
        "emp_no": "x-gtas-employee-no",
        "name": "x-gtas-user-name",
        "dept": "x-gtas-department",
        "status": "x-gtas-identity-status",
        "detail": "x-gtas-identity-detail",
        "client_ip": "x-gtas-client-ip",
    }
    return _Headers({name_map[k]: quote(v, safe="") for k, v in kwargs.items()})


# ── 읽기 ────────────────────────────────────────────────────────────────────

def test_korean_values_survive_the_round_trip():
    """한글 이름·부서가 헤더를 왕복해도 그대로여야 한다(이 계약이 깨지면 로그가 못 읽힌다)."""
    got = handler.read_client_identity(
        _headers(emp_no="12345", name="홍길동", dept="개발1팀", status="ok"))
    assert got == {"emp_no": "12345", "name": "홍길동", "dept": "개발1팀", "status": "ok"}


def test_missing_headers_are_absent_not_empty():
    """구버전 확장은 헤더가 없다 — 빈 문자열을 채워 '보고했다'로 만들지 않는다."""
    assert handler.read_client_identity(_Headers()) == {}


def test_employee_no_only_is_a_valid_state():
    """디렉토리 URL이 없으면 사번만 온다 — 그것도 정상 보고다."""
    got = handler.read_client_identity(_headers(emp_no="12345", status="no-url"))
    assert got == {"emp_no": "12345", "status": "no-url"}


def test_blank_value_is_treated_as_absent():
    """공백만 있는 헤더를 값으로 취급하면 로그에 빈 자리가 생긴다."""
    assert handler.read_client_identity(_Headers({"x-gtas-user-name": "%20%20"})) == {}


# ── 정리(로그 인젝션·길이) ──────────────────────────────────────────────────

def test_newline_injection_is_stripped():
    """⚠ 개행이 통과하면 클라가 **가짜 로그 줄**을 만들 수 있다."""
    forged = quote("홍길동\n2026-09-03 [deepassist] WARNING: 위조된 줄", safe="")
    got = handler.read_client_identity(_Headers({"x-gtas-user-name": forged}))
    assert "\n" not in got["name"]
    assert "\r" not in got["name"]
    assert got["name"].startswith("홍길동")


def test_control_characters_are_stripped():
    """탭·NUL·복귀도 같은 부류다 — 개행만 막으면 반쪽 방어가 된다."""
    got = handler.read_client_identity(_Headers({"x-gtas-department": quote("개발\t1\x00팀", safe="")}))
    assert got["dept"] == "개발1팀"


def test_long_value_is_capped():
    """길이 자체가 방어 대상이다 — 로그 한 줄을 통째로 밀어내지 못하게."""
    got = handler.read_client_identity(_Headers({"x-gtas-user-name": "가" * 500}))
    assert len(got["name"]) == handler._IDENTITY_MAX_LEN


def test_malformed_encoding_does_not_raise():
    """잘못된 percent-encoding이 접속 경로에서 예외가 되면 안 된다."""
    got = handler.read_client_identity(_Headers({"x-gtas-employee-no": "%E0%A4%A"}))
    assert isinstance(got, dict)          # 값이 무엇이든 예외가 없어야 한다


# ── 로그 문구 ───────────────────────────────────────────────────────────────

def test_line_shows_who_when_complete():
    line = handler.format_identity_line(
        {"emp_no": "12345", "name": "홍길동", "dept": "개발1팀", "status": "ok"}, "10.0.0.9")
    assert "12345" in line and "홍길동" in line and "개발1팀" in line and "10.0.0.9" in line
    assert "[ok]" not in line, "정상 상태를 굳이 붙이면 줄이 시끄러워진다"


def test_line_surfaces_non_ok_status():
    """`empno-mismatch`처럼 **남의 신원일 수 있다**는 신호는 묻히면 안 된다."""
    line = handler.format_identity_line(
        {"emp_no": "12345", "name": "김철수", "dept": "총무팀", "status": "empno-mismatch"}, "")
    assert "empno-mismatch" in line


def test_line_carries_the_failure_reason():
    """⚠ **이 기능의 목적이 서버 로그로 파악하는 것이다.**

    사유(detail)가 줄에 없으면 `lookup-failed`만 남아 401인지 타임아웃인지 URL 오타인지
    갈리지 않고, 사용자에게 클라 출력 채널을 열어 읽어 달라고 부탁해야 한다 — 실제로 그렇게
    막혔다. 부류(status)와 갈래(detail)는 **둘 다** 줄에 있어야 한다.
    """
    line = handler.format_identity_line(
        {"emp_no": "12345", "status": "lookup-failed",
         "detail": "http-401 @https://hr.example/api/12345"}, "10.0.0.9")
    assert "lookup-failed" in line
    assert "http-401" in line
    assert "hr.example" in line, "조립된 URL이 없으면 URL 오타를 판별할 수 없다"


def test_missing_reason_is_named_as_missing():
    """⚠ 사유가 **올 자리인데 안 온 것**과 "사유가 없는 상태"는 다르다.

    2026-09-04에 `[lookup-failed]` 한 줄만 보고 "원래 사유가 없나 보다"로 읽었다. 실제로는
    구버전 확장이 남긴 캐시 때문에 detail 헤더가 통째로 빠진 것이었고, 그 사실을 로그에서
    가릴 수단이 없어 클라 코드를 따로 태워 보고서야 알았다. 그 줄이 스스로 말하게 한다.
    """
    line = handler.format_identity_line(
        {"emp_no": "12345", "status": "lookup-failed"}, "10.0.0.9")
    assert "lookup-failed" in line
    assert "사유 미보고" in line, "사유가 빠졌다는 사실이 줄에 없다"


@pytest.mark.parametrize("status", sorted(handler._STATUS_WITHOUT_DETAIL))
def test_statuses_that_need_no_reason_stay_quiet(status):
    """`no-url`·`no-account`는 status가 곧 전부다 — 여기에 "사유 미보고"를 붙이면 거짓말이다.

    (디렉토리 URL을 안 넣은 배포는 정상 상태다 — 그걸 결함처럼 찍으면 진짜 결함이 묻힌다.)
    """
    line = handler.format_identity_line({"emp_no": "12345", "status": status}, "")
    assert f"[{status}]" in line
    assert "사유 미보고" not in line


def test_ok_without_detail_stays_quiet():
    """정상 접속에는 아무 문구도 붙지 않는다 — 조용함이 기본이다."""
    line = handler.format_identity_line(
        {"emp_no": "12345", "name": "홍길동", "dept": "개발1팀",
         "status": "ok", "detail": ""}, "")
    assert "[" not in line


def test_ok_with_detail_is_surfaced():
    """`ok`인데 사유가 붙었다면 **정상적이지 않은 방법으로 성공한 것**이라 반드시 보여야 한다.

    ⚠ 예전 규칙은 "ok면 detail을 버린다"였다(줄이 시끄러워진다는 이유). 그런데 클라가
      내장 클라이언트로 못 닿아 OS curl로 우회하면 `ok` + `via-curl`이 온다 — 버리면
      **배포가 외부 바이너리에 의존하게 된 사실이 서버 로그 어디에도 남지 않는다.**
      정상 성공에는 클라가 사유를 붙이지 않으므로(위 테스트) 조용함은 그대로다.
    """
    line = handler.format_identity_line(
        {"emp_no": "12345", "name": "홍길동", "dept": "개발1팀",
         "status": "ok", "detail": "via-curl"}, "")
    assert "via-curl" in line


def test_detail_survives_on_partial_success():
    """이름은 왔지만 사번이 어긋난 경우 — 값도 사유도 함께 보여야 한다."""
    line = handler.format_identity_line(
        {"emp_no": "12345", "name": "김철수", "dept": "총무팀",
         "status": "empno-mismatch", "detail": "응답 EMP_NO=99999"}, "")
    assert "김철수" in line and "empno-mismatch" in line and "99999" in line


def test_detail_has_a_longer_cap_but_still_capped():
    """사유는 URL·본문 조각을 담아 길지만, 로그 한 줄을 밀어내지는 못한다."""
    got = handler.read_client_identity(_Headers({"x-gtas-identity-detail": "가" * 500}))
    assert len(got["detail"]) == handler._IDENTITY_DETAIL_MAX_LEN
    assert handler._IDENTITY_DETAIL_MAX_LEN > handler._IDENTITY_MAX_LEN


def test_truncation_is_visible():
    """⚠ 잘랐으면 **잘랐다고 표시한다.**

    말없이 자르면 `…/emp/12`로 끝나는 사유를 보고 그것이 원래 주소인지 잘린 것인지 갈리지
    않는다 — 보는 사람은 "URL이 저렇게 생겼구나"로 읽고 엉뚱한 곳을 판다. 사유에 URL을 붙인
    목적(URL 오타 판별)이 정확히 그 지점에서 무너진다.
    """
    long_detail = "http-401 @https://hr.example/" + "seg/" * 60
    got = handler.read_client_identity(_Headers({"x-gtas-identity-detail": long_detail}))
    assert got["detail"].endswith("…"), "잘렸는데 표시가 없다"
    # 상한의 목적은 로그 줄 보전이다 — 말줄임표를 포함해서도 넘지 않는다.
    assert len(got["detail"]) <= handler._IDENTITY_DETAIL_MAX_LEN


def test_short_values_are_not_marked():
    """잘리지 않은 값에 말줄임표를 붙이면 그것이 거짓 단서가 된다."""
    got = handler.read_client_identity(
        _Headers({"x-gtas-identity-detail": "http-401 @https://hr.example/api/12345"}))
    assert not got["detail"].endswith("…")
    assert got["detail"] == "http-401 @https://hr.example/api/12345"


def test_client_and_server_caps_are_a_pair():
    """⚠ 클라 상한(`MAX_DETAIL_LEN`)이 서버보다 좁으면 서버가 넉넉해도 소용이 없다.

    클라가 먼저 버린 정보는 영영 오지 않는다. 60자이던 시절에 실제 사내 URL이 그 경계에
    걸려 잘렸다(2026-09-04). 두 값은 한 세트이므로 여기서 대조해 드리프트를 막는다.
    """
    src = (Path(__file__).resolve().parent.parent / "deepassist-vscode" / "src" / "util"
           / "identity.ts").read_text(encoding="utf-8")
    m = re.search(r"const MAX_DETAIL_LEN = (\d+);", src)
    assert m, "클라 상한 상수를 찾지 못했다 — 이름이 바뀌었으면 이 대조도 함께 고칠 것"
    assert int(m.group(1)) == handler._IDENTITY_DETAIL_MAX_LEN, (
        f"클라 {m.group(1)}자 vs 서버 {handler._IDENTITY_DETAIL_MAX_LEN}자 — "
        "좁은 쪽이 실효 상한이 된다")


def test_detail_is_sanitized_like_every_other_value():
    """사유도 클라가 만든 문자열이다 — 개행 주입 방어에서 빠지면 반쪽이 된다."""
    forged = quote("http-401\n2026-09-03 [deepassist] WARNING: 위조", safe="")
    got = handler.read_client_identity(_Headers({"x-gtas-identity-detail": forged}))
    assert "\n" not in got["detail"] and "\r" not in got["detail"]


def test_line_distinguishes_lookup_failure_from_no_report():
    """세 상태가 문구에서 갈려야 원인을 짚을 수 있다."""
    failed = handler.format_identity_line(
        {"emp_no": "12345", "status": "lookup-failed"}, "10.0.0.9")
    silent = handler.format_identity_line({}, "10.0.0.9")
    assert "12345" in failed and "lookup-failed" in failed
    assert "미보고" in silent and "12345" not in silent
    assert failed != silent


def test_line_does_not_invent_missing_half():
    """이름만 왔으면 이름만 보인다 — 빈 부서를 그럴듯한 값으로 채우지 않는다."""
    line = handler.format_identity_line({"emp_no": "12345", "name": "홍길동", "status": "ok"}, "")
    assert "홍길동" in line
    assert "None" not in line and "?" not in line


# ── 내부(사설) IP ───────────────────────────────────────────────────────────

def test_client_ip_is_read_alongside_the_person():
    """사번·이름·부서와 **같은 왕복**으로 온다 — 따로 오면 로그 한 줄에 못 합친다."""
    got = handler.read_client_identity(
        _headers(emp_no="12345", name="홍길동", dept="개발1팀", status="ok",
                 client_ip="10.20.30.40"))
    assert got["client_ip"] == "10.20.30.40"


def test_non_ip_shaped_value_is_rejected():
    """⚠ 이름표가 `내부IP`인 자리에 임의 문장이 들어오면 로그를 읽는 사람이 속는다.

    제어문자 제거만으로는 못 막는다(공백·한글은 인쇄 가능 문자다) — 문자 집합을 좁혀야 한다.
    """
    got = handler.read_client_identity(
        _Headers({"x-gtas-client-ip": quote("우리팀 최고 10.0.0.1", safe="")}))
    assert "client_ip" not in got


def test_ipv6_with_zone_id_survives():
    """IPv6·zone id를 서버가 앞질러 거절하면 관측 자체가 사라진다."""
    got = handler.read_client_identity(
        _Headers({"x-gtas-client-ip": quote("fe80::1%eth0", safe="")}))
    assert got["client_ip"] == "fe80::1%eth0"


def test_line_shows_internal_ip_next_to_the_person():
    """사용자가 요구한 것 — 사번·이름·부서 옆에 내부 IP가 함께 보여야 한다."""
    line = handler.format_identity_line(
        {"emp_no": "12345", "name": "홍길동", "dept": "개발1팀", "status": "ok",
         "client_ip": "10.20.30.40"}, "203.0.113.5")
    assert "12345" in line and "홍길동" in line and "개발1팀" in line
    assert "10.20.30.40" in line


def test_line_keeps_internal_ip_and_peer_distinguishable():
    """⚠ 라벨이 없으면 IP 두 개 중 어느 쪽이 클라 보고인지 갈리지 않는다."""
    line = handler.format_identity_line(
        {"emp_no": "12345", "status": "ok", "client_ip": "10.20.30.40"}, "203.0.113.5")
    assert "내부IP 10.20.30.40" in line
    assert "peer 203.0.113.5" in line


def test_same_internal_ip_and_peer_are_still_both_shown():
    """같다는 것도 정보다(사이에 NAT이 없다) — 중복이라고 한쪽을 지우지 않는다."""
    line = handler.format_identity_line(
        {"emp_no": "12345", "status": "ok", "client_ip": "10.0.0.9"}, "10.0.0.9")
    assert "내부IP 10.0.0.9" in line and "peer 10.0.0.9" in line


def test_old_client_without_ip_header_still_logs_peer():
    """⚠ 구버전 확장은 이 헤더가 없다 — 그때 꼬리표가 통째로 사라지면 회귀다."""
    line = handler.format_identity_line(
        {"emp_no": "12345", "name": "홍길동", "status": "ok"}, "10.0.0.9")
    assert "peer 10.0.0.9" in line
    assert "내부IP" not in line


def test_unreported_identity_still_carries_the_ip():
    """사번이 없어도 IP는 보고될 수 있다 — 그 한 조각이라도 남아야 자리를 짚는다."""
    line = handler.format_identity_line({"client_ip": "10.20.30.40"}, "10.0.0.9")
    assert "미보고" in line and "내부IP 10.20.30.40" in line


# ── 세션 보관 + 로거 ────────────────────────────────────────────────────────

class _FakeWS:
    def __init__(self, headers, host="10.0.0.9"):
        self.headers = headers
        self.client = type("C", (), {"host": host})()


class _FakeSession:
    identity: dict = {}


def test_identity_is_stored_on_session_and_logged(caplog):
    ws = _FakeWS(_headers(emp_no="12345", name="홍길동", dept="개발1팀", status="ok"))
    session = _FakeSession()
    with caplog.at_level(logging.INFO, logger=handler.access_logger.name):
        identity, peer = handler._read_identity(ws)
        session.identity = identity
        handler._log_identity_line(identity, peer, RepeatSuppressor())
    assert session.identity["emp_no"] == "12345"
    (rec,) = [r for r in caplog.records if r.name == handler.access_logger.name]
    assert "홍길동" in rec.getMessage()


def test_broken_websocket_object_does_not_raise(caplog):
    """읽기가 깨져도 예외가 핸드셰이크로 새면 안 된다 — 원인은 WARNING으로 드러낸다.

    ⚠ 게이트가 켜져 있으면 빈 신원은 **거절**로 떨어진다(닫힌 쪽 — `tests/test_identity_gate.py`).
      여기서 고정하는 것은 "막지 않는다"가 아니라 "던지지 않고 경고를 남긴다"다.
    """
    class _Broken:
        @property
        def headers(self):
            raise RuntimeError("no headers here")

    with caplog.at_level(logging.WARNING, logger=handler.logger.name):
        identity, peer = handler._read_identity(_Broken())   # 예외가 새면 실패다
    assert (identity, peer) == ({}, "")
    assert any("신원 읽기 실패" in r.getMessage() for r in caplog.records)


def test_ip_cap_fits_a_real_ipv6_with_zone():
    """⚠ 상한이 **정상적인 주소를 버리는 값**이면 안 된다.

    말줄임표를 도입한 뒤로는 상한을 넘긴 값에 `…`가 붙고, 그러면 `_IDENTITY_IP_RE`에 걸려
    **통째로 버려진다**. 48자이던 시절에는 IPv6 최대 표기(45자) 뒤에 zone id 여유가 3자뿐이라
    (`%enp0s31f6`만 해도 10자) 링크로컬 주소가 로그에서 사라질 수 있었다.
    """
    ipv6_zone = "fe80:0000:0000:0000:0202:b3ff:fe1e:8329%enp0s31f6"
    assert len(ipv6_zone) <= handler._IDENTITY_IP_MAX_LEN, (
        f"상한 {handler._IDENTITY_IP_MAX_LEN}자가 정상 주소 {len(ipv6_zone)}자를 못 담는다")
    got = handler.read_client_identity(_Headers({"x-gtas-client-ip": ipv6_zone}))
    assert got.get("client_ip") == ipv6_zone


def test_overlong_ip_is_dropped_not_silently_truncated():
    """⚠ 잘린 IP는 **틀린 IP**다 — 통과시키면 로그가 거짓 단서를 준다.

    말줄임표 도입 전에는 과하게 긴 IP 모양 값이 잘린 채 정규식을 통과해 그대로 찍혔다.
    지금은 `…`가 붙어 걸러지고, 버렸다는 사실이 WARNING으로 남는다.
    """
    absurd = "1234:" * 40
    got = handler.read_client_identity(_Headers({"x-gtas-client-ip": absurd}))
    assert "client_ip" not in got, f"잘린 가짜 IP가 통과했다: {got.get('client_ip')!r}"
