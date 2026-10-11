"""WSHandler — 연결 수명주기 + 메시지 라우팅.

수신 루프가 클라 메시지를 분기한다:
  - user_message      → 오케스트레이터 실행 태스크 시작
  - user_steer        → 실행 중인 턴의 추가 지시 채널에 넣는다(steer.SteerChannel · 광고한 연결만)
  - tool_result       → bridge.resolve (위임 왕복 완료)
  - tool_progress     → bridge.heartbeat (timeout 연장)
  - approval_response → bridge.resolve (승인 게이트 해소)
  - stop_request      → 실행 태스크 취소
  - session_reset     → 세션 상태 초기화 + 실행 취소
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from urllib.parse import unquote

from fastapi import WebSocket, WebSocketDisconnect

from .. import client_dist, config
from ..orchestrator import Orchestrator
from ..protocol import MessageType as MT
from ..protocol import decode, encode, steer_status
from .. import steer as _steer
from .bridge import AsyncBridge, is_disconnect
from ..serverload import ServerLoad
from ..skills import SkillCatalog
from ..transcript_sync import handshake_fields as transcript_handshake_fields
from .. import transcript_restore
from ..transcript_restore import RestoreError, Upload
from .registry import EVICT_CLOSE_CODE, SessionRegistry
from .access_log import RepeatSuppressor
from .session import Session
from .skills_sync import UserSkills

logger = logging.getLogger(__name__)

# 접속 한 줄(누가 붙었나) 전용 로거. **`main.py`가 이것만 INFO로 고정한다** —
# 기본 `DEEPASSIST_LOG_LEVEL`이 WARNING이라 그냥 두면 uvicorn의 `connection open`만 보이고
# 이 줄은 안 보인다. 레벨을 이 한 줄에만 주는 이유는, 전체를 INFO로 올리면 진짜 경고가
# 묻히기 때문이다(`_log_client_version` 주석과 같은 판단).
access_logger = logging.getLogger("deepassist.ws.access")

# 연결 종료 후 실행 태스크(orchestrator.run)가 정리될 때까지 기다릴 시간(초).
# SDK 제너레이터 aclose(서브프로세스 종료)까지 포함해 여유를 둔다.
_RUN_TASK_CLEANUP_SECONDS = 10.0

# 중지된 실행이 뒤에서 정리될 때까지, 다음 user_message가 기다려 줄 시간(초).
_RETIRED_DRAIN_SECONDS = 10.0


def _swallow_result(task: asyncio.Task) -> None:
    """뒤늦게 끝난 태스크의 예외를 회수한다 — 방치 시 GC가 트레이스백을 뱉는다."""
    if task.cancelled():
        return
    with contextlib.suppress(BaseException):
        task.exception()


async def _drain_retired(retired: list[asyncio.Task]) -> None:
    """중지되어 정리 중인 실행 태스크를 회수한다(예외 회수 포함).

    중지 응답은 이미 나간 뒤이므로 여기서 기다려도 사용자 체감 지연은 없다. 목적은
    같은 세션에서 SDK query가 겹치지 않게 하는 것.
    """
    alive = [t for t in retired if not t.done()]
    if alive:
        await asyncio.wait(alive, timeout=_RETIRED_DRAIN_SECONDS)
    for t in list(retired):
        if t.done():
            with contextlib.suppress(BaseException):
                t.result()          # 예외 회수 — 방치 시 GC가 트레이스백을 뱉는다
            retired.remove(t)
        else:
            logger.warning("중지된 실행 태스크가 %.0fs 내 정리되지 않음 — 계속 진행",
                           _RETIRED_DRAIN_SECONDS)


async def _refresh_skills_safely(catalog: SkillCatalog) -> None:
    """접속 시 기본 스킬 폴더를 다시 훑는다(mtime이 같으면 IO 몇 번으로 끝난다). 실패해도 핸드셰이크를 막지 않는다.

    `_read_manifest_safely`와 같은 취급 — `to_thread` · 시간 상한 · 예외 격리. 늦으면 직전 캐시로 `session_init`을
    보낸다. 동시에 여러 접속이 와도 재스캔은 하나만 돈다(`SkillCatalog.refresh`의 비차단 잠금).
    """
    try:
        await asyncio.wait_for(asyncio.to_thread(catalog.refresh), timeout=client_dist.MANIFEST_READ_TIMEOUT)
    except asyncio.TimeoutError:
        logger.warning("기본 스킬 폴더 재스캔이 %.0fs 내 끝나지 않음 — 직전 목록으로 진행 (경로: %s)",
                       client_dist.MANIFEST_READ_TIMEOUT, catalog.path)
    except Exception:
        logger.warning("기본 스킬 폴더 재스캔 실패 — 직전 목록으로 진행", exc_info=True)


async def _read_manifest_safely() -> dict | None:
    """배포 매니페스트를 읽되, **실패해도 핸드셰이크를 막지 않는다**.

    이 기능은 부가 기능이다. 배포 디렉토리 하나 때문에 접속이 안 되면 안 된다.
    - 파일 IO는 `to_thread`로 — 여기서 막으면 *모든* 세션의 루프가 함께 멈춘다.
    - 응답하지 않는 경로(네트워크 마운트 등)는 `MANIFEST_READ_TIMEOUT`으로 끊는다.
      ⚠ **우회가 아니다** — 원인(응답 없는 경로)은 WARNING으로 그대로 드러내고, 다만 그
        영향이 "업데이트 알림이 이번엔 안 나간다"에 그치게 한다.
      ⚠ 남은 한계: `to_thread`는 취소해도 **스레드는 계속 매달려 있다**. 경로가 영영 응답하지
        않으면 스레드 풀이 서서히 잠식된다 — 그 상황의 진짜 해법은 배포 경로를 로컬로 두는 것이고,
        여기서는 그 사실이 로그에 남는 것까지가 목표다.
    - 예상 못 한 예외는 **트레이스백을 남기고**(exc_info) 미게시로 취급한다.
    """
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(client_dist.read_manifest, config.CLIENT_DIST_DIR),
            timeout=client_dist.MANIFEST_READ_TIMEOUT)
    except asyncio.TimeoutError:
        logger.warning("클라이언트 배포본 읽기가 %.0fs 내 끝나지 않음 — 이번 접속은 건너뜀 (경로: %s)",
                       client_dist.MANIFEST_READ_TIMEOUT, config.CLIENT_DIST_DIR)
    except Exception:
        logger.warning("클라이언트 배포본 읽기 실패 — 이번 접속은 건너뜀", exc_info=True)
    return None


# 접속 사용자 신원이 실려 오는 업그레이드 요청 헤더. **클라 `ws-client.ts`의 setIdentity와
# 한 세트다** — 이름이 1글자만 달라도 조용히 미보고가 된다.
_IDENTITY_HEADERS = {
    "emp_no": "x-gtas-employee-no",
    "name": "x-gtas-user-name",
    "dept": "x-gtas-department",
    "status": "x-gtas-identity-status",
    # 실패의 구체적 사유(`http-401`·`timeout`·`Failed to parse URL @<url>` 등).
    # ⚠ **이 필드를 빼지 말 것.** 없으면 서버 로그에 `lookup-failed`만 남아 401인지
    #   타임아웃인지 URL 오타인지 갈리지 않고, 사용자에게 클라 출력 채널을 열어 읽어 달라고
    #   부탁해야 한다 — 그러면 서버 로그에 남기는 이 기능의 의미가 없어진다.
    "detail": "x-gtas-identity-detail",
    # 클라 PC의 **내부(사설) IP**. 소켓에서 보이는 peer 주소와 **다른 값이다** —
    # NAT·프록시·VPN을 지나면 peer는 게이트웨이 주소라 "누가 어느 자리에서 붙었나"를 잃는다.
    # 둘을 나란히 찍어 대조할 수 있게 클라가 보고한 값을 그대로 받는다.
    "client_ip": "x-gtas-client-ip",
}

# 로그 한 줄에 넣을 값의 상한. 넘치면 잘라 낸다 — 길이 자체가 방어 대상이다.
_IDENTITY_MAX_LEN = 64
# 사유는 URL·응답 본문 조각을 담아 조금 길다. 그래도 상한은 둔다(한 줄을 밀어내지 못하게).
_IDENTITY_DETAIL_MAX_LEN = 120
# IPv6 최대 표기 길이(45자) + zone id 여유. 이름표가 `내부IP`인 자리에 문장이 들어오지 못하게.
# ⚠ 48이던 시절에는 **여유가 3자뿐**이라 주석이 말하는 "zone id 여유"가 실제로는 없었다
#   (`%enp0s31f6`만 해도 10자). 상한을 넘으면 잘려서 `…`가 붙고, 그러면 아래 정규식에 걸려
#   **통째로 버려진다** — 정상적인 링크로컬 주소가 로그에서 사라진다. 64면 45+zone이 들어간다.
_IDENTITY_IP_MAX_LEN = 64
# **사유(detail) 없이 그 자체로 완결되는 상태.** 이 둘은 status가 곧 전부라 detail이 비는 것이
# 정상이다(디렉토리 URL 미설정 · OS 계정명 미확인). 그 밖의 실패 상태에서 detail이 비어 있으면
# 그것은 "사유가 없다"가 아니라 **클라가 사유를 보내지 않았다**는 뜻이므로 줄에 그렇게 적는다.
# ⚠ 이 구분이 없으면 2026-09-04처럼 `[lookup-failed]` 한 줄을 보고 "원래 사유가 없나 보다"로
#   읽게 된다 — 실제로는 구버전 캐시 때문에 헤더가 통째로 빠진 것이었고, 그것을 가리는 수단이
#   로그에 없어 클라 코드를 프로브로 태워 보고서야 알았다.
_STATUS_WITHOUT_DETAIL = frozenset({"no-url", "no-account"})
# 사번 없는 접속을 거절할 때의 close 코드·오류 코드. **클라 `ws-client.ts`의
# `IDENTITY_REQUIRED_CLOSE_CODE`와 한 세트** — 클라는 이 코드를 보고 자동 재연결을 멈춘다.
# 4000~4999는 애플리케이션 전용 대역(RFC 6455 §7.4.2). 4401 = "HTTP 401에 해당".
IDENTITY_REQUIRED_CLOSE_CODE = 4401
IDENTITY_REQUIRED_ERROR_CODE = "identity_required"
# ⚠ **IP 자리에는 IP 모양만 넣는다.** 값은 클라가 만든 문자열이라, 제어문자를 지워도
#   `내부IP 아무말이나`처럼 이름표를 단 임의 텍스트가 로그 줄에 들어올 수 있다. 정확한
#   IP 검증(주소 파싱)까지 하지 않는 것은 의도다 — 여기서 하려는 일은 **인증이 아니라
#   로그 줄의 형태 보전**이고, zone id(`%eth0`)나 미래 표기를 서버가 앞질러 거절하면
#   관측 자체가 사라진다. 주소부는 문자 집합만 좁히고, `%` 뒤 zone id는 인터페이스
#   이름이라 임의 낱말을 허용한다(공백이 없다는 것만으로 로그 줄은 지켜진다).
_IDENTITY_IP_RE = re.compile(r"^[0-9A-Fa-f.:]+(?:%[A-Za-z0-9_.-]+)?$")


def _clean_identity_value(raw: str, max_len: int = _IDENTITY_MAX_LEN) -> str:
    """헤더 값을 로그에 넣을 수 있게 정리한다.

    ⚠ **이 값은 클라이언트가 만든 것이고, 그대로 로그 줄이 된다.** 개행·제어문자를 지우지
      않으면 클라가 헤더에 `\\n`을 넣어 **가짜 로그 줄을 만들 수 있다**(로그 인젝션).
      percent-decoding을 먼저 하기 때문에 인코딩 뒤에 숨은 개행도 여기서 걸러야 한다.
    """
    try:
        decoded = unquote(raw or "")
    except Exception:            # noqa: BLE001 — 잘못된 인코딩은 값이 없는 것으로 취급
        return ""
    # 제어문자 전부 제거(개행·복귀·탭·NUL 포함). 인쇄 가능한 문자만 남긴다.
    cleaned = "".join(ch for ch in decoded if ch.isprintable()).strip()
    if len(cleaned) <= max_len:
        return cleaned
    # ⚠ **잘랐으면 잘랐다고 표시한다.** 말없이 자르면 `…/emp/12`로 끝나는 URL을 보고 그것이
    #   원래 주소인지 잘린 것인지 갈리지 않아, 보는 사람이 엉뚱한 곳을 판다. 길이 상한은
    #   유지한다(말줄임표를 포함해 `max_len`을 넘지 않는다) — 상한의 목적은 로그 줄 보전이다.
    return cleaned[:max_len - 1] + "…"


def read_client_identity(headers) -> dict:
    """업그레이드 헤더에서 접속 사용자 신원을 읽는다(I/O 없음).

    조회·파싱은 **클라이언트가 이미 끝냈다** — 서버는 받아서 정리하고 로그에 남길 뿐이다.
    구버전 확장은 이 헤더가 없고, 그것도 정보다(미보고).
    """
    caps = {"detail": _IDENTITY_DETAIL_MAX_LEN, "client_ip": _IDENTITY_IP_MAX_LEN}
    out: dict = {}
    for key, header in _IDENTITY_HEADERS.items():
        try:
            value = _clean_identity_value(headers.get(header, ""), caps.get(key, _IDENTITY_MAX_LEN))
        except Exception:        # noqa: BLE001 — 헤더 접근 실패가 접속을 막으면 안 된다
            value = ""
        if key == "client_ip" and value and not _IDENTITY_IP_RE.match(value):
            # 버리되 조용히 버리지 않는다 — 클라가 이상한 값을 보내고 있다는 사실이 정보다.
            logger.warning("접속 신원: 내부 IP 헤더가 IP 모양이 아니어서 버림 — %r", value[:32])
            value = ""
        if value:
            out[key] = value
    return out


def _format_where(identity: dict, peer: str) -> str:
    """접속 위치 꼬리표 — 클라가 보고한 **내부 IP**와 소켓에서 본 **peer**를 나란히 찍는다.

    ⚠ **둘이 같아 보여도 합치지 않는다.** 값이 같다는 것은 "사이에 NAT이 없다"는 정보이고,
      다르면 "프록시/VPN을 지났다"는 정보다 — 한쪽만 남기면 그 구분이 사라진다. 이름표를
      붙이는 이유도 같다: IP 두 개가 라벨 없이 나란히 있으면 어느 쪽이 무엇인지 갈리지 않는다.
    """
    parts = []
    client_ip = identity.get("client_ip", "")
    if client_ip:
        parts.append(f"내부IP {client_ip}")
    if peer:
        parts.append(f"peer {peer}")
    return f" ({' · '.join(parts)})" if parts else ""


def format_identity_line(identity: dict, peer: str, *, rejected: bool = False) -> str:
    """접속 로그 한 줄. uvicorn의 `connection open` **바로 다음**에 찍힌다.

    `rejected`는 사번이 없어 거절한 접속 — 머리말이 `접속 거부`로 바뀐다. 받은 것과 거절한 것이
    같은 줄로 보이면 "그 사용자가 쓰고 있다"로 오독한다.
    """
    where = _format_where(identity, peer)
    emp_no = identity.get("emp_no", "")
    if not emp_no:
        head = "접속 거부" if rejected else "접속"
        status = identity.get("status", "")
        # 사번이 없는 이유는 둘이다 — 헤더 자체가 없거나(구버전 확장) 클라가 계정명을 못 알아냈거나
        # (`no-account`). 거절 줄에서 이 둘이 갈려야 조치(업데이트 vs PC 확인)가 정해진다.
        why = f"[{status}]" if status else "(구버전 확장 또는 헤더 누락)"
        return f"{head} — 신원 미보고{why}{where}"
    name, dept, status, detail = (identity.get("name", ""), identity.get("dept", ""),
                                  identity.get("status", ""), identity.get("detail", ""))
    # ⚠ 사유는 status가 ok가 아닐 때 **항상** 붙인다 — 이것이 "왜 실패했나"의 유일한 단서이고,
    #   없으면 클라 출력 채널을 열어 물어봐야 한다(그러면 서버 로그의 의미가 없다).
    #   ⚠ **비어 있으면 비어 있다고 적는다.** 사유가 올 자리인데 안 왔다는 사실 자체가 단서다
    #     (구버전 확장 · 헤더 누락). 아무 표시 없이 넘기면 "원래 사유가 없다"로 읽힌다.
    if status and status != "ok":
        if detail:
            why = f" [{status}: {detail}]"
        elif status in _STATUS_WITHOUT_DETAIL:
            why = f" [{status}]"
        else:
            why = f" [{status} · 사유 미보고(구버전 확장 또는 헤더 누락)]"
    elif detail:
        # ⚠ **`ok`인데 사유가 붙어 있다는 것은 "정상적이지 않은 방법으로 성공했다"는 뜻이다.**
        #   지금은 `via-curl` 하나 — 확장 내장 클라이언트가 사내 디렉토리에 못 닿아 OS의
        #   curl로 우회해 받아 온 경우다. 예전에는 ok면 사유를 통째로 버렸는데(줄이 시끄러워
        #   진다는 이유였다), 그러면 **배포가 외부 바이너리에 의존하게 된 사실이 서버 로그
        #   어디에도 남지 않는다.** 정상 성공에는 클라가 사유를 붙이지 않으므로 조용함은
        #   그대로다 — 붙어 있으면 그건 붙일 이유가 있었다는 뜻이다.
        why = f" [{detail}]"
    else:
        why = ""
    if name or dept:
        # 한쪽만 온 경우도 그대로 보인다 — 빈 자리를 그럴듯한 값으로 채우지 않는다.
        who = " · ".join(x for x in (name, dept) if x)
        return f"접속 — {emp_no} · {who}{why}{where}"
    if not status:
        return f"접속 — {emp_no} · 이름/부서 없음(사유 미보고){where}"
    return f"접속 — {emp_no} · 이름/부서 없음{why}{where}"


def _unreported_identity_key(identity: dict, peer: str) -> tuple:
    """신원 미보고 접속의 **출처** 키 — 반복 억제의 단위. 사번이 없으니 남는 단서는 주소뿐이다.

    peer와 내부 IP를 **함께** 쓴다: NAT 뒤에서는 peer가 게이트웨이 하나로 뭉치므로 peer만으로는
    서로 다른 PC가 한 출처로 묶이고, 내부 IP만으로는 구버전 확장(헤더 자체가 없다)이 전부 빈
    키 하나로 뭉친다.
    """
    return (peer, identity.get("client_ip", ""))


def _read_identity(ws) -> tuple[dict, str]:
    """업그레이드 헤더의 신원과 소켓 peer. 읽기가 깨지면 **빈 신원**으로 돌려준다(경고 남김).

    ⚠ 빈 신원은 게이트(`identity_rejection`)에서 거절로 이어진다 — 즉 읽기 실패는 **닫힌 쪽으로**
      떨어진다. 열린 쪽으로 떨어뜨리면 서버측 결함 하나가 게이트를 통째로 여는 구멍이 된다.
      대신 트레이스백을 남겨 그 결함이 보이게 한다.
    """
    try:
        identity = read_client_identity(ws.headers)
        peer = ""
        client = getattr(ws, "client", None)
        if client is not None:
            peer = str(getattr(client, "host", "") or "")
        return identity, peer
    except Exception:            # noqa: BLE001
        logger.warning("접속 신원 읽기 실패 — 신원 미보고로 취급한다", exc_info=True)
        return {}, ""


def identity_rejection(identity: dict, required: bool = True) -> str | None:
    """접속 게이트. 거절이면 **사용자에게 보낼 문구**를, 통과면 None을 돌려준다.

    기준은 하나 — **사번(`emp_no`)이 있는가.** 이름·부서·조회 상태는 보지 않는다: 디렉토리 조회는
    실제 사원에게도 자주 실패하고(`timeout`·`http-401`·`no-url`), 그것으로 거절하면 관측 실패가
    곧 장애가 된다. 사번은 클라가 OS 계정명에서 만들므로 없는 경우는 둘뿐이다 — 구버전 확장
    (헤더 없음) · 계정명 미확인 PC(`no-account`). 문구는 그 둘을 갈라 다음 수를 알려준다.

    ⚠ 이것은 **인증이 아니다.** 헤더는 클라가 만드는 값이라 위조를 막지 못한다
      (`config.REQUIRE_IDENTITY` 주석 · `docs/design/auth-and-analytics.md` §2.2(e)).
    """
    if not required or identity.get("emp_no"):
        return None
    if identity.get("status") == "no-account":
        return ("접속이 거부되었습니다 — 이 PC의 OS 계정명(사번)을 확인할 수 없습니다. "
                "사번 계정으로 로그인된 PC에서 다시 연결하세요.")
    return ("접속이 거부되었습니다 — 사번이 확인되지 않는 확장입니다. "
            "DeepAssist 확장을 최신 버전으로 업데이트한 뒤 다시 연결하세요.")


def _log_identity_line(identity: dict, peer: str, suppressor: RepeatSuppressor,
                       *, rejected: bool = False) -> None:
    """접속 로그 한 줄. 어떤 예외도 핸드셰이크로 번지지 않게 한다(`_read_manifest_safely`와 같은 취급).

    **신원 미보고 접속만** 같은 출처에 대해 창(`suppressor.interval`, 기본 30분)당 한 줄로
    줄인다. 그런 클라가 재접속을 반복하면 누구인지도 모를 같은 줄이 로그를 도배해 다른
    사용자의 줄을 밀어냈다(2026-09-28). 사번이 있는 접속은 종전대로 매번 남긴다 — 그 줄이
    "누가 언제 붙었나"의 기록이고, 재접속 빈도 자체가 그 사용자의 문제를 가리키는 단서다.
    """
    try:
        line = format_identity_line(identity, peer, rejected=rejected)
        if not identity.get("emp_no"):
            admitted, skipped = suppressor.admit(_unreported_identity_key(identity, peer))
            if not admitted:
                return
            if skipped:
                # 생략한 횟수를 잃지 않는다 — "얼마나 자주 오는가"가 조치의 근거다.
                line += (f" · 같은 출처에서 지난 {int(suppressor.interval // 60)}분간 "
                         f"{skipped}회 더 접속(로그 생략)")
        access_logger.info("%s", line)
    except Exception:            # noqa: BLE001
        logger.warning("접속 신원 로깅 실패 — 접속은 계속한다", exc_info=True)


def _log_client_version(payload: dict, manifest: dict | None) -> None:
    """접속한 확장의 버전을 남긴다. **최소 요구 미달일 때만 WARNING**이다.

    ⚠ 기본 로그 레벨이 WARNING이라 INFO 줄은 평소에 보이지 않는다. 그래서 "구버전이 붙어
      있다"처럼 **조치가 필요한 경우에만** WARNING으로 올린다(`min_version`은 게시자가
      명시적으로 넣었을 때만 있으므로 기본 상태에서는 이 경로 자체가 없다).
      전수 파악이 필요하면 `DEEPASSIST_LOG_LEVEL=INFO`로 띄운다.
    """
    reported = str(payload.get("client_version", "")).strip()
    latest = (manifest or {}).get("version", "")
    if not reported:
        logger.info("클라이언트 접속 — 버전 미보고(구버전 확장)%s",
                    f" · 게시본 v{latest}" if latest else "")
        return

    min_version = (manifest or {}).get("min_version", "")
    if min_version and client_dist.compare_versions(reported, min_version) < 0:
        logger.warning(
            "구버전 클라이언트 접속 — v%s (서버 최소 요구 v%s · 게시본 v%s)",
            reported, min_version, latest or "-")
        return
    logger.info("클라이언트 접속 — v%s%s", reported,
                f" (게시본 v{latest})" if latest else "")


def _restore_queue_cap() -> int:
    """퇴거 대기 중 메모리에 쌓을 수 있는 복원 프레임 수 — 복원 상한을 조각 크기로 나눈 값의 두 배(+끝 1)."""
    return 2 * max(1, config.TRANSCRIPT_RESTORE_MAX_BYTES // max(1, config.TRANSCRIPT_CHUNK_BYTES)) + 1


class _RestoreJob:
    """연결 하나의 진행 중인 복원 1건. `handle()`의 지역 변수가 소유한다(연결 단위 상태)."""

    def __init__(self, rid: str, sid: str) -> None:
        self.rid = rid
        self.sid = sid
        self.frames: asyncio.Queue = asyncio.Queue()   # 조각·끝 — 상한은 복원 최대 바이트(클라가 지킨다)
        self.task: asyncio.Task | None = None
        self.up: Upload | None = None
        self.finishing = False
        self.ok = False                                # 성공했는가 — 클라가 포기(abort)하면 되돌린다


class WSHandler:
    def __init__(self, websocket: WebSocket, load: ServerLoad, access_log: RepeatSuppressor,
                 registry: SessionRegistry, skills: SkillCatalog):
        self.ws = websocket
        # 부하 게이지·접속 로그 억제기·세션 등록부는 app.state가 소유한다 — 여기서 만들지도,
        # 전역에서 꺼내 오지도 않는다. 폴백을 두지 않는 것이 의도다: 주입이 빠지면 부팅 직후 첫
        # 접속에서 즉시 드러난다.
        self.load = load
        self.access_log = access_log
        self.registry = registry
        # 운영자 기본 스킬 카탈로그(skills-ui.html §09) — 같은 주입 원칙. 세션이 들고 run()이 검증에 쓴다.
        self.skills = skills

    async def _close_quietly(self, code: int, reason: str) -> None:
        with contextlib.suppress(Exception):
            await self.ws.close(code=code, reason=reason)

    # ── 세션 기록 복원 (설계 docs/design/client-owned-transcript.html §07 복원 상태 기계) ──
    async def _restore_result(self, bridge: AsyncBridge, rid: str, ok: bool, reason: str = "",
                              sid: str = "", size: int = 0) -> None:
        if not ok:
            logger.warning("세션 기록 복원 거절 — 사유 %s (세션 %s)", reason, sid or "-")
        await bridge.send(MT.SDK_TRANSCRIPT_RESTORE_RESULT, {
            "id": rid, "ok": ok, "resume_session_id": sid if ok else "", "size": size,
            "reason": reason})

    async def _restore_begin(self, session: Session, payload: dict,
                             busy: bool) -> Upload | None:
        rid = str(payload.get("id", ""))
        sid = str(payload.get("session_id", ""))
        bridge = session.bridge
        if not (config.TRANSCRIPT_SYNC and config.TRANSCRIPT_RESTORE
                and transcript_restore.restore_available()):
            await self._restore_result(bridge, rid, False, "disabled", sid)
            return None
        if busy or session.sdk_session_id:
            # 이 연결에서 이미 턴이 돌았거나 resume 대상이 있다 — 새 대화를 덮지 않는다.
            await self._restore_result(bridge, rid, False, "late", sid)
            return None
        try:
            # 순수 전제(형식·합계·상한)는 퇴거 **전에** 본다 — 잘못된 요청 하나로 살아 있는 옛 연결을
            # 닫으면 안 된다(설계 §07 순서, 2026-10-10 검증에서 발견).
            transcript_restore.validate_begin(sid, payload.get("total_bytes"), payload.get("total_lines"))
        except RestoreError as e:
            await self._restore_result(bridge, rid, False, e.reason, sid)
            return None
        why = await self.registry.evict(sid, session.id, config.TRANSCRIPT_EVICT_TIMEOUT)
        if why:
            await self._restore_result(bridge, rid, False, why, sid)
            return None
        try:
            up = await asyncio.to_thread(
                transcript_restore.open_upload, rid, sid, payload.get("total_bytes"),
                payload.get("total_lines"), bool(payload.get("partial")), session.id)
        except RestoreError as e:
            await self._restore_result(bridge, rid, False, e.reason, sid)
            return None
        except OSError as e:
            logger.warning("복원 임시 파일을 열지 못했다: %s", e)
            await self._restore_result(bridge, rid, False, "io_error", sid)
            return None
        logger.info("세션 기록 복원 시작 — 세션 %s · %s바이트 · %s줄%s", sid, up.total_bytes,
                    up.total_lines, " · 중단된 턴 포함" if up.partial else "")
        return up

    async def _restore_abort(self, session: Session, up: Upload, reason: str) -> None:
        await asyncio.to_thread(transcript_restore.abort_upload, up)
        await self._restore_result(session.bridge, up.rid, False, reason, up.sid)

    async def _restore_chunk(self, session: Session, payload: dict, up: Upload | None) -> Upload | None:
        if up is None or str(payload.get("id", "")) != up.rid:
            return up                      # 이미 거절된 복원의 늦은 조각 — 무시
        try:
            await asyncio.to_thread(transcript_restore.write_chunk, up,
                                    payload.get("seq"), payload.get("lines"))
            return up
        except RestoreError as e:
            await self._restore_abort(session, up, e.reason)
        except OSError as e:
            logger.warning("복원 조각을 쓰지 못했다: %s", e)
            await self._restore_abort(session, up, "io_error")
        return None

    async def _restore_end(self, session: Session, payload: dict, up: Upload | None) -> bool:
        """반환: 복원이 성공했는가."""
        if up is None or str(payload.get("id", "")) != up.rid:
            return False
        try:
            size = await asyncio.to_thread(transcript_restore.finish_upload, up, payload.get("chunks"))
        except RestoreError as e:
            await self._restore_result(session.bridge, up.rid, False, e.reason, up.sid)
            return False
        except OSError as e:
            logger.warning("복원 파일을 붙이지 못했다: %s", e)
            await self._restore_result(session.bridge, up.rid, False, "io_error", up.sid)
            return False
        # 이후는 지금의 resume 경로 그대로다(D2) — resume 대상 · 회수 대상 · 등록부 소유 · 동기화 시작점.
        session.note_sdk_session(up.sid)
        session.transcript_sync.seed(up.sid, size)
        session.restored_interrupted = up.partial
        logger.info("세션 기록 복원 완료 — 세션 %s · %d바이트", up.sid, size)
        await self._restore_result(session.bridge, up.rid, True, "", up.sid, size)
        return True

    async def _run_restore(self, session: Session, job: "_RestoreJob", begin: dict, busy: bool) -> None:
        """복원 1건을 수신 루프 **밖에서** 처리한다. 퇴거 대기(최대 `TRANSCRIPT_EVICT_TIMEOUT`) 동안에도
        수신 루프는 ping·중지·조각을 계속 받는다 — 루프가 여기서 멈추면 앱 ping이 막혀 클라가 연결을
        죽은 것으로 보고, 조각 프레임이 쌓여 프로토콜 pong까지 밀린다(2026-10-10 검증)."""
        try:
            up = await self._restore_begin(session, begin, busy)
            job.up = up
            while up is not None:
                mtype, payload = await job.frames.get()
                if mtype == MT.SDK_TRANSCRIPT_RESTORE_CHUNK:
                    up = await self._restore_chunk(session, payload, up)
                    job.up = up
                else:
                    job.finishing = True       # 붙이기는 취소하지 않는다 — 아래 `_restore_stop`
                    job.ok = await self._restore_end(session, payload, up)
                    job.up = None
                    return
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — 분류되지 않은 실패. 트레이스백을 남기고 클라에 알린다
            logger.exception("세션 기록 복원 처리 오류 (세션 %s)", job.sid or "-")
            if job.up is not None:
                await asyncio.to_thread(transcript_restore.abort_upload, job.up)
                job.up = None
            await self._restore_result(session.bridge, job.rid, False, "server_error", job.sid)
        finally:
            # 복원 예약을 푼다(성공이면 claim이 이미 풀었다) — 실패·취소·중단 어느 경로든.
            self.registry.release_pending(job.sid, session.id)

    async def _restore_stop(self, session: Session, job: "_RestoreJob | None", reason: str) -> None:
        """진행 중인 복원을 멈춘다(새 메시지 · 새 복원 · 새로고침).

        붙이기 단계(`finishing`)면 **끝나기를 기다린다** — 취소하면 스레드의 `os.link`가 뒤늦게 대상을
        만들고 등록(`note_sdk_session`)은 빠져 그 파일이 회수되지 않는다. 그 복원은 성공으로 남는다.
        """
        if job is None or job.task.done():
            return
        if job.finishing:
            await asyncio.wait({job.task})
            return
        job.task.cancel()
        await asyncio.wait({job.task})     # 예외를 올리지 않는다 — 이 코루틴의 취소는 그대로 전파된다
        if job.up is not None:
            await asyncio.to_thread(transcript_restore.abort_upload, job.up)
            job.up = None
        await self._restore_result(session.bridge, job.rid, False, reason, job.sid)

    async def _reject(self, message: str) -> None:
        """거절 통지 + 종료. 프레임이 안 나가도 close는 반드시 한다 — 게이트가 열리면 안 된다."""
        try:
            await self.ws.send_json(encode(MT.ERROR, {
                "code": IDENTITY_REQUIRED_ERROR_CODE,
                "message": message,
            }))
        except Exception:            # noqa: BLE001 — 이미 끊긴 소켓이면 통지는 포기, 종료는 진행
            logger.debug("접속 거부 통지 실패(이미 끊김?)", exc_info=True)
        with contextlib.suppress(Exception):
            await self.ws.close(code=IDENTITY_REQUIRED_CLOSE_CODE, reason=IDENTITY_REQUIRED_ERROR_CODE)

    async def handle(self) -> None:
        await self.ws.accept()
        # ── 접속 게이트: 사번 없는 접속은 여기서 끝난다 ──
        # accept **뒤**에 거절하는 이유: accept 전 403은 클라에 "왜"를 주지 못하고(Node `ws`는
        # `Unexpected server response: 403`뿐), 그러면 클라는 그냥 실패로 보고 재연결을 돈다.
        # accept 후 `error` 프레임 + close(4401)이면 이유가 채팅·토스트에 닿고, 클라는 4401을
        # 보고 자동 재연결을 예약하지 않는다(`docs/design/auth-and-analytics.md` §2.2(a)).
        # 세션·부하 게이지·SDK 어느 것도 아직 만들지 않았으므로 회수할 것도 없다.
        identity, peer = _read_identity(self.ws)
        rejection = identity_rejection(identity, config.REQUIRE_IDENTITY)
        if rejection is not None:
            _log_identity_line(identity, peer, self.access_log, rejected=True)
            await self._reject(rejection)
            return
        bridge = AsyncBridge(self.ws)
        session = Session(bridge)
        session.skill_catalog = self.skills
        if self.skills.user_skills:
            session.user_skills = UserSkills(session.id, bridge, self.skills)
        orchestrator = Orchestrator()
        run_task: asyncio.Task | None = None
        retired: list[asyncio.Task] = []    # 중지되어 뒤에서 정리 중인 실행 태스크
        # 취소를 이미 건 실행 태스크. ⚠ **실행 태스크는 한 번만 취소한다** — 첫 취소로 `run()`은 `finally`에서
        # 위임 정산·SDK `aclose()`를 기다린다. 거기에 두 번째 취소가 떨어지면 CancelledError가 `except Exception`을
        # 지나 aclose를 건너뛰고 CLI 서브프로세스가 서버 종료까지 남는다(2026-10-11 실측: 퇴거·중지 직후 끊김마다
        # 고아 CLI 1개 — 그 CLI가 서버 종료 때 LLM을 한 번 더 부르고 지운 기록을 다시 만들었다).
        cancel_sent: set[asyncio.Task] = set()

        def _cancel_once(t: asyncio.Task | None) -> None:
            if t is not None and not t.done() and t not in cancel_sent:
                cancel_sent.add(t)
                t.cancel()
        restore_job: _RestoreJob | None = None    # 진행 중인 세션 기록 복원(Phase 2) — 연결 단위

        handler_task = asyncio.current_task()
        in_loop = False                     # 수신 루프 안인가 — finally에 들어간 뒤에는 취소하지 않는다
        evicted = False

        def _evict() -> None:
            # 같은 세션 id를 다른 연결(같은 사번)이 복원한다. 실행 태스크를 **먼저** 취소해 정리를
            # 병행시키고 소켓을 닫는다(설계 §18 L4). 등록부가 이 연결의 detach를 기다린다.
            nonlocal evicted
            evicted = True
            _cancel_once(run_task)
            asyncio.get_running_loop().create_task(
                self._close_quietly(EVICT_CLOSE_CODE, "evicted"))
            # ⚠ 닫기만으로는 수신 루프가 깨어나지 않는다 — 닫기 핸드셰이크는 상대가 응답해야 끝나고,
            #   half-open이면 ping 시간 초과(수십 초)까지 기다린다. 그동안 detach가 없어 복원은 busy로
            #   실패한다(2026-10-10 실측: SIGSTOP한 옛 클라 → 10s 뒤 busy). 이 연결의 핸들러를 직접
            #   취소해 곧바로 정리(finally)로 보낸다.
            if in_loop and handler_task is not None and not handler_task.done():
                handler_task.cancel()

        init_payload: dict = {
            "config": {
                "model": config.DEEPASSIST_MODEL,
                "permission_mode": config.PERMISSION_MODE,
                # 설정 패널 초기화 — 서버 .env가 프로바이더 목록·기본 활성 프로바이더의 SSOT.
                "providers": config.llm_providers(),
                "default_provider": config.DEFAULT_PROVIDER,
            },
        }
        # 확장 자동 업데이트 — 배포본이 있을 때만 **필드를 추가**한다(ADR-0008).
        # 구버전 확장은 모르는 필드를 무시하므로 종전대로 동작한다. 폴링 스케줄러를 클라에
        # 새로 만들지 않기 위해 이미 있는 핸드셰이크에 얹었다 — 접속·재접속마다 확인된다.
        # 기본 스킬 재스캔은 매니페스트 읽기와 **동시에** — 직렬이면 핸드셰이크가 두 상한의 합만큼 늦어진다.
        manifest, _ = await asyncio.gather(_read_manifest_safely(), _refresh_skills_safely(self.skills))
        if manifest:
            init_payload["client_update"] = client_dist.update_payload(manifest)
        # 세션 기록 동기화 — 노브가 켜져 있을 때만 **필드를 추가**한다(설계 D9).
        transcript_caps = transcript_handshake_fields()
        if transcript_caps:
            init_payload["transcript"] = transcript_caps
        # 스킬 카탈로그(skills-ui.html §08) — ⚠ 기능이 꺼져 있어도 `skills: []`로 **언제나** 싣는다. "꺼지면 키가
        #   없다"(client_update·transcript)의 의도적 예외다: 클라는 키의 **부재**로 구 서버를 알아본다(칩 상태 판정).
        #   내 스킬은 `config.user_skills`가 광고다 — 참일 때만 클라가 `skills_sync`를 보낸다. 상한은 클라 미리 검사가 쓴다.
        init_payload["skills"] = [m.wire() for m in self.skills.snapshot()]
        init_payload["config"]["user_skills"] = session.user_skills is not None
        if session.user_skills is not None:
            init_payload["config"]["user_skill_limits"] = {
                "max_bytes": session.user_skills.max_bytes, "max_count": session.user_skills.max_count}
        # 실행 중 추가 지시(mid-turn-steering.html D4) — 노브가 켜져 있고 SDK가 하한 이상일 때만 **키를 더한다**.
        # 광고와 수신(`user_steer` 분기)이 같은 판정값(`steer_on`)을 쓴다 — 광고 없이 받는 경로를 만들지 않는다.
        steer_on = _steer.steer_supported()
        if steer_on:
            init_payload["config"]["steer"] = True
            init_payload["config"]["steer_limits"] = _steer.steer_limits()
        await bridge.send(MT.SESSION_INIT, init_payload)

        # 누가 붙었는가 — uvicorn의 `connection open` 바로 다음 줄. 조회·파싱은 클라가 이미
        # 끝냈으므로 여기엔 I/O가 없다(헤더 읽기 + 정리뿐).
        # ⚠ `session_init` **뒤**에 두는 것이 의도다. accept 직후에 두면 이 줄이 핸드셰이크
        #   응답보다 앞서게 되는데, 부가 기능이 클라의 UI 준비를 앞지를 이유가 없다.
        session.identity = identity
        _log_identity_line(identity, peer, self.access_log)

        # ⚠ 증가는 **try 바로 앞**이다. accept~여기 사이에서 던지면 애초에 세지 않으므로
        #   증감 짝이 맞고, 여기를 지났다면 아래 finally가 반드시 내린다.
        self.load.session_opened()
        # 등록부 등록도 **try 바로 앞** — 사이에 await가 있으면 거기서 던질 때 finally의 detach가
        # 돌지 않아 항목이 남는다(그 클로저가 세션·소켓을 붙든다).
        session.registry = self.registry
        self.registry.attach(session.id, _evict, identity.get("emp_no", ""))
        try:
            in_loop = True
            while True:
                data = await self.ws.receive_json()
                mtype, payload = decode(data)

                if mtype == MT.USER_MESSAGE:
                    if run_task and not run_task.done():
                        # ⚠ **이 거절은 "무응답"으로 체감된다.** 진행 중인 턴이 멈춰 있으면
                        #   사용자는 계속 입력하는데 매번 여기서 막히고, 예전엔 클라가 이
                        #   프레임을 토스트로만 띄워 채팅에는 아무것도 남지 않았다
                        #   (2026-09-03 사고의 후반부). 그래서 ① 얼마나 오래 물려 있는지를
                        #   문구에 싣고 ② 다음 수(중지)를 알려준다. 클라는 이 프레임을
                        #   채팅 줄로도 남긴다(vsix 1.0.14+).
                        elapsed = max(0.0, time.time() - session.turn_started_at)
                        # 진짜 멈춘 턴을 로그에서 가리는 신호 — 기본 레벨(WARNING)에서 보여야 한다.
                        logger.warning("실행 중 세션에 새 요청이 들어옴 — 진행 중인 턴이 %.0f초째다 "
                                       "(사용자가 다시 보냈다). 오래 물려 있으면 그 턴이 멈춘 것을 "
                                       "의심할 것", elapsed)
                        busy = {
                            "code": "busy",
                            "message": f"이미 실행 중입니다 ({elapsed:.0f}초 경과) — "
                                       f"중지 버튼을 누른 뒤 다시 보내세요."}
                        # 거절한 메시지의 턴 번호를 되돌려 클라가 그 번호를 무효로 한다 —
                        # 안 그러면 보낸 턴 수와 commit된 턴 수가 영구히 어긋난다(설계 §18 L2).
                        if "client_turn" in payload:
                            busy["client_turn"] = payload.get("client_turn")
                        await bridge.send(MT.ERROR, busy)
                        continue
                    # 직전에 중지된 실행이 아직 정리 중이면(SDK aclose 등) 잠깐 기다린다.
                    # 중지 응답 자체는 이미 즉시 나갔으므로 사용자가 체감하는 지연은 없고,
                    # 같은 세션에 SDK query가 겹치는 것만 피한다.
                    # 복원 도중 메시지 — 복원을 버리고 새 대화로 시작한다(설계 §07). 붙이기 단계면
                    # 끝나기를 기다리고, 그 복원은 성공으로 남는다(이 메시지가 복원된 대화를 잇는다).
                    await self._restore_stop(session, restore_job, "interrupted")
                    await _drain_retired(retired)
                    session.update_from_user_message(payload)
                    if payload.get("auto"):
                        logger.info("자동 이어가기 턴 — 복원된 대화의 중단된 작업 (세션 %s)",
                                    session.sdk_session_id or "-")
                    prompt = payload.get("prompt", "")
                    # 추가 지시 채널 — 실행 태스크가 소유한다(D10). session.active_steer는 참조이고 완료 콜백이 자기 것일
                    # 때만 비운다. 상태 통지는 send_soon(취소 처리 중에도 안전한 fire-and-forget 창구).
                    channel = None
                    if steer_on:
                        channel = _steer.SteerChannel(
                            _steer.new_id(), max_chars=config.STEER_MAX_CHARS,
                            max_per_turn=config.STEER_MAX_PER_TURN, queue_timeout=config.STEER_QUEUE_TIMEOUT,
                            on_status=lambda sid, state, reason: bridge.send_soon(
                                MT.STEER_STATUS, steer_status(sid, state, reason)))
                    # 노브가 꺼져 있으면 호출 형태까지 종전과 같다(가짜 오케스트레이터를 쓰는 테스트·롤백 모두).
                    run_task = asyncio.create_task(
                        orchestrator.run(session, prompt, steer=channel) if channel is not None
                        else orchestrator.run(session, prompt))
                    session.active_steer = channel
                    run_task.add_done_callback(lambda _t, ch=channel: session.clear_steer(ch))
                    # 턴 계수는 **태스크 수명에 맞춘다**. done 콜백은 정상 종료·예외·취소
                    # 어느 쪽에서도 발화하므로, 끊김이나 중지로 끝난 턴이 게이지에 남지 않는다.
                    self.load.turn_started()
                    run_task.add_done_callback(lambda _t: self.load.turn_ended())
                    # 세션 기록 동기화(설계 §07) — 턴 도중엔 간격마다, 끝나면 commit까지.
                    # ⚠ 예약 지점은 이 완료 콜백이다(run() 안이 아니다): 중지·예외·취소 어느
                    #   경로든 aclose·종합 쿼리까지 **실제로 끝난 뒤** 정확히 한 번 발화한다.
                    sync = session.transcript_sync
                    sync.start_live(run_task)
                    run_task.add_done_callback(
                        lambda t, ct=session.client_turn, ep=sync.epoch: sync.on_turn_done(ct, ep, t))

                elif mtype == MT.USER_STEER:
                    # 실행 중 추가 지시(mid-turn-steering.html §07). 전달은 CLI 큐가 한다 — 여기선 채널에 넣고 수락/거절만
                    # 알린다. ⚠ `accepted`는 "반영됨"이 아니다(§06) — 모델에 닿은 시점은 lifecycle `started`다.
                    sid = str(payload.get("id", ""))
                    ch = session.active_steer if (run_task and not run_task.done()) else None
                    if not steer_on:
                        reason = "unsupported"
                        logger.warning("광고하지 않은 연결에서 user_steer 수신 — 거절 (클라 버전 확인)")
                    elif ch is None:
                        reason = "not_running"
                    else:
                        reason = ch.submit(sid, payload.get("prompt"))
                    if reason is None:
                        await bridge.send(MT.STEER_STATUS, steer_status(sid, "accepted"))
                    else:
                        logger.info("추가 지시 거절 — id=%s 사유=%s", sid, reason)
                        await bridge.send(MT.STEER_STATUS, steer_status(sid, "rejected", reason))

                elif mtype == MT.TOOL_RESULT:
                    rid = payload.get("id", "")
                    logger.log(
                        logging.INFO if config.BRIDGE_DIAG else logging.DEBUG,
                        "WS 수신 tool_result id=%s pending=%s", rid, bridge.pending_ids)
                    # [P2] 주인 없는 결과(취소·타임아웃 후 지각)라도 클라가 사용자 PC에서
                    # 실제로 한 파일 수정은 유실시키지 않는다 — 부수효과만 흡수.
                    if not bridge.resolve(rid, payload):
                        await session.absorb_late_result(rid, payload)

                elif mtype == MT.TOOL_PROGRESS:
                    rid = payload.get("id", "")
                    logger.debug("WS 수신 tool_progress id=%s pending=%s", rid, bridge.pending_ids)
                    bridge.heartbeat(rid)

                elif mtype == MT.SDK_TRANSCRIPT_ACK:
                    session.transcript_sync.resolve(payload)

                elif mtype == MT.SDK_TRANSCRIPT_RESTORE_BEGIN:
                    await self._restore_stop(session, restore_job, "late")
                    restore_job = _RestoreJob(str(payload.get("id", "")), str(payload.get("session_id", "")))
                    restore_job.task = asyncio.create_task(self._run_restore(
                        session, restore_job, payload, busy=bool(run_task and not run_task.done())))

                elif mtype in (MT.SDK_TRANSCRIPT_RESTORE_CHUNK, MT.SDK_TRANSCRIPT_RESTORE_END):
                    # 복원 id로 가른다 — 끝났거나 거절된 복원의 늦은 프레임은 버린다.
                    if (restore_job is not None and not restore_job.task.done()
                            and str(payload.get("id", "")) == restore_job.rid):
                        if restore_job.frames.qsize() >= _restore_queue_cap():
                            # 퇴거 대기 중 쌓이는 조각의 상한 — 정상 클라는 상한 바이트를 넘겨 보내지 않는다.
                            await self._restore_stop(session, restore_job, "too_large")
                        else:
                            restore_job.frames.put_nowait((mtype, payload))

                elif mtype == MT.SDK_TRANSCRIPT_RESTORE_ABORT:
                    # 클라가 결과를 기다리다 포기했다 — 클라는 이미 "새 대화"라고 알렸다. 진행 중이면 멈추고, 이미
                    # 성공했으면 되돌린다(아니면 다음 메시지가 클라가 버린 맥락을 이어간다, 2026-10-11 검증).
                    if restore_job is not None and str(payload.get("id", "")) == restore_job.rid:
                        await self._restore_stop(session, restore_job, "aborted")
                        if (restore_job.ok and not (run_task and not run_task.done())
                                and session.sdk_session_id == restore_job.sid):
                            logger.info("복원을 되돌린다 — 클라가 결과를 기다리다 포기했다 (세션 %s)", restore_job.sid)
                            session.transcript_sync.reset()
                            session.reset()
                            restore_job.ok = False

                elif mtype == MT.APPROVAL_RESPONSE:
                    bridge.resolve(payload.get("id", ""), payload)

                elif mtype == MT.STOP_REQUEST:
                    # 중지는 **즉시** 반응해야 한다. 취소를 걸고, SDK 정리(aclose 등)가 끝나길
                    # 기다리지 않고 여기서 바로 턴 종료를 통지한다 — UI는 agent_complete를
                    # 받아야만 입력창을 되살리기 때문. 정리는 뒤에서 진행된다(retired).
                    # 유휴 상태에서 눌렀다면 아무것도 하지 않는다 — 무조건 통지하면 돌지도
                    # 않은 턴에 대해 "중지됨" + agent_complete가 가짜로 나간다.
                    if run_task and not run_task.done():
                        _cancel_once(run_task)
                        # 추가 지시 창은 **지금** 동기로 닫는다(D14) — cancel()은 예약일 뿐이고 취소는 아래 finish_turn의
                        # 첫 await에서야 처리되므로, run()의 finally에만 맡기면 요약이 열린 채널을 읽는다.
                        if session.active_steer is not None:
                            session.active_steer.close("stopped")
                        retired.append(run_task)
                        run_task = None
                        await orchestrator.finish_turn(session, stopped=True)
                    else:
                        logger.debug("stop_request — 진행 중인 실행 없음, 무시")

                elif mtype in (MT.FETCH_MODELS, MT.FETCH_VLLM_MODELS):
                    # 설정 패널 모델 참고 목록. **출처는 LiteLLM의 model_name**이다 — 실행이
                    # 실제로 요청하는 이름을 보여줘야 사용자가 적은 값이 그대로 동작한다
                    # (ADR-0004). 조회 실패 시 프로바이더 직접 조회로 폴백한다.
                    # 구 메시지(fetch_vllm_models)도 같은 경로로 처리해 구버전 vsix를 살린다.
                    from ..llm import fetch_models
                    models, error = await fetch_models(payload.get("provider", ""))
                    reply = (MT.FETCH_MODELS_RESULT if mtype == MT.FETCH_MODELS
                             else MT.FETCH_VLLM_MODELS_RESULT)
                    await bridge.send(reply, {
                        "id": payload.get("id", ""), "models": models, "error": error})

                elif mtype == MT.TEST_LLM_CONNECTION:
                    # 설정 패널 연결 테스트 — 서버 망에서 프로바이더 엔드포인트 검증.
                    # ⚠ payload의 URL 계열 필드(`base_url`·`vllm_url`·`openai_base_url`)는
                    #   **읽지 않는다.** 엔드포인트의 출처는 서버 `.env` 하나다(ADR-0005).
                    #   구버전 vsix가 계속 실어 보내지만 무시되며, 그게 의도한 동작이다.
                    from ..llm import test_llm_connection
                    ok, message = await test_llm_connection(
                        provider=payload.get("provider", ""),
                        api_key=payload.get("api_key", ""),
                        model=payload.get("model", ""),
                    )
                    await bridge.send(MT.TEST_LLM_CONNECTION_RESULT, {
                        "id": payload.get("id", ""), "ok": ok, "message": message})

                elif mtype == MT.WORKSPACE_METADATA:
                    session.workspace_meta = payload
                    session.transcript_sync.note_client_capabilities(payload)
                    # 누가 몇 버전으로 붙어 있는가 — 서버만 갱신된 상태에서 "왜 나만 안 되나"를
                    # 가리는 첫 단서다. 클라 버전은 workspace_metadata에 실려 온다(구버전
                    # 확장은 필드가 없다 — 그것도 정보다).
                    _log_client_version(payload, manifest)

                elif mtype == MT.SESSION_RESET:
                    await self._restore_stop(session, restore_job, "interrupted")
                    if run_task and not run_task.done():
                        _cancel_once(run_task)
                        if session.active_steer is not None:    # D14 — stop_request와 같은 이유
                            session.active_steer.close("stopped")
                        retired.append(run_task)
                        await orchestrator.finish_turn(session, stopped=True)
                    run_task = None
                    # 새로고침 이전 대화의 기록은 더 보내지 않는다 — 진행 중인 마지막 동기화·commit도 버린다. 클라가 그
                    # 대화를 지웠거나(기본), 보관 정책·목록 전환이면 **리셋을 보내기 전에** 마지막 commit을 기다린다
                    # (클라 `waitForCommit` — 2026-10-11 검증: 기다리지 않으면 보관한 대화가 마지막 바이트를 잃었다).
                    session.transcript_sync.reset()
                    session.reset()

                elif mtype == MT.SKILLS_SYNC:
                    # 내 스킬 동기화 — 연결의 동기화 태스크로 넘기고 곧바로 다음 프레임(S16). 복원을 끊지 않는다(S9 —
                    # `_restore_stop`을 부르지 않는다).
                    if session.user_skills is not None:
                        session.user_skills.submit(payload)
                    else:
                        logger.warning("내 스킬을 광고하지 않은 연결에서 skills_sync 수신 — 무시 (클라 버전 확인)")

                elif mtype == MT.PING:
                    await bridge.send(MT.PONG, {})

        except WebSocketDisconnect:
            logger.info("클라이언트 연결 종료")
        except asyncio.CancelledError:
            if not evicted:
                logger.info("WS 핸들러 취소됨 (서버 종료) — 정리 후 전파")
                raise
            # 퇴거가 건 취소다 — 전파하지 않고 정리로 간다(이 연결은 이미 닫혔다).
            logger.info("다른 연결이 이 대화를 이어받아 연결을 정리한다(close %d)", EVICT_CLOSE_CODE)
            if hasattr(handler_task, "uncancel"):      # 3.11+: 취소 계수를 되돌려 아래 대기가 정상 동작
                handler_task.uncancel()
        except Exception as e:  # noqa: BLE001
            # 사용자가 재연결/창닫기를 하면 백엔드에 따라 WebSocketDisconnect가 아니라
            # ConnectionResetError나 starlette 상태 RuntimeError로 올라온다. 이걸
            # logger.exception으로 찍으면 정상 종료인데도 터미널에 트레이스백이 남아
            # 진짜 버그와 구분되지 않는다 — 절단이면 info 한 줄로 끝낸다.
            if is_disconnect(e):
                logger.info("클라이언트 연결 종료 (%s: %s)", type(e).__name__, e)
            else:
                logger.exception("WS 핸들러 오류: %s", e)
        finally:
            in_loop = False
            self.load.session_closed()
            # 현재 실행 + 중지되어 정리 중인 것들을 **한 예산으로 함께** 기다린다.
            # (예전엔 retired에 1s씩만 줘서, 중지 직후 끊으면 SDK aclose가 못 끝나
            #  settled=False가 되고 트랜스크립트가 영영 회수되지 않았다.)
            tasks = {t for t in ([run_task] if run_task is not None else []) + retired}
            for t in tasks:
                _cancel_once(t)              # 중지·퇴거로 이미 취소한 것은 그 정리를 끊지 않는다
            if restore_job is not None and not restore_job.task.done():
                # 붙이기 단계는 취소하지 않고 끝나기를 기다린다(`_restore_stop`과 같은 이유). 나머지는
                # 취소 — 임시 파일은 release()가 연결 id로 찾아 지운다.
                if not restore_job.finishing:
                    restore_job.task.cancel()
                tasks.add(restore_job.task)
            # 내 스킬 동기화 태스크는 **취소하지 않고** 같은 대기에 더한다(S7) — `to_thread`는 취소돼도 스레드가 계속 써서
            # 회수가 지운 디렉토리가 되살아난다. 아래 `bridge.close()`를 보고 태스크가 새 버전을 쓰지 않는다.
            sync_task = session.user_skills.task if session.user_skills is not None else None
            if sync_task is not None and not sync_task.done():
                tasks.add(sync_task)
            bridge.close()
            # 세션 기록 동기화를 멈춘다 — `release()`가 파일을 지우기 **전에**(설계 §07 정리 순서).
            # 동기 함수다: 종료 경로의 await는 재취소에 끊길 수 있다. 취소된 실행 태스크의 완료
            # 콜백은 세대가 바뀌어 더 예약하지 않는다.
            session.transcript_sync.close()
            settled = True                   # 모든 실행 태스크가 실제로 끝났는가
            skills_settled = True            # 내 스킬 동기화가 끝났는가 — 따로 판정한다(아래)
            if tasks:
                # 취소한 태스크의 결과를 **의도적으로 회수**한다. 방치하면 GC 시점에
                # asyncio가 "Task exception was never retrieved" 트레이스백을 뱉는다.
                # (wait는 타임아웃이 나도 태스크를 취소하지 않으므로 정리를 방해하지 않는다.)
                done, alive = await asyncio.wait(tasks, timeout=_RUN_TASK_CLEANUP_SECONDS)
                for t in done:
                    with contextlib.suppress(BaseException):
                        t.result()
                # ⚠ 판정을 둘로 나눈다 — 하나로 묶으면 늦은 스킬 동기화가 트랜스크립트 회수까지 보류시키고, 이 연결을
                #   퇴거시키며 복원하던 새 연결이 `exists`로 실패한다(설계 S7).
                skills_settled = sync_task not in alive
                run_alive = alive - {sync_task}
                if run_alive:
                    settled = False
                    logger.warning("실행 태스크 %d개가 %.0fs 내 정리되지 않아 백그라운드로 남김",
                                   len(run_alive), _RUN_TASK_CLEANUP_SECONDS)
                for t in alive:              # 늦게 끝나도 예외가 방치되지 않게 미리 회수 예약
                    t.add_done_callback(_swallow_result)
            # 세션 리소스 회수 — SDK 서브프로세스가 끝난 **뒤에만** 대화 트랜스크립트를 지운다.
            # (안 지우면 접속할 때마다 모든 사용자의 대화 전문이 서버에 무기한 누적된다)
            # ⚠ 정리가 안 끝났으면 지우지 않는다 — 아직 살아있는 SDK가 기록 중인 파일을
            #   빼앗으면 그쪽에서 예상 못한 오류가 난다. 파일 하나 남기는 편이 안전하다.
            if settled:
                session.release()
            else:
                logger.warning("실행 태스크 정리 미완 — 세션 트랜스크립트 회수 보류 (세션 %s)",
                               session.sdk_session_id or "-")
            # 내 스킬 세션 사본 회수 — 동기화가 끝났고 고정한 턴이 없을 때만(`UserSkills.release`).
            if session.user_skills is not None:
                session.user_skills.release(skills_settled)
            # 등록부에서 뺀다 — **release() 뒤에**. 이 연결의 퇴거를 기다리던 복원이 여기서 깨어나
            # 파일을 쓴다(설계 D6). 정리가 안 끝났으면 파일이 남아 그 복원은 `exists`로 거절된다.
            self.registry.detach(session.id)
