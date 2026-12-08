"""WSHandler — 연결 수명주기 + 메시지 라우팅.

수신 루프가 클라 메시지를 분기한다:
  - user_message      → 오케스트레이터 실행 태스크 시작
  - user_steer        → 실행 중인 턴의 추가 지시 채널에 넣는다(steer.SteerChannel · 광고한 연결만)
  - tool_result       → bridge.resolve (위임 왕복 완료)
  - tool_progress     → bridge.heartbeat (timeout 연장)
  - approval_response → bridge.resolve (승인 게이트 해소)
  - stop_request      → 실행 태스크 취소
  - session_reset     → 세션 상태 초기화 + 실행 취소

⚠ 형태가 잘못된 프레임(JSON이 아닌 텍스트 · 바이너리 · type 없는 값)은 WARNING 한 줄로 **버리고 연결을 유지한다**.
  한 프레임의 예외가 `handle()`의 `except Exception`으로 새면 그 연결의 진행 중인 턴이 취소되고 세션이 회수된다
  (2026-11-04 `tools/harness/server_stability.py` 실측 — 클라는 close 프레임도 받지 못했다). 모르는 type은 종전대로
  조용히 무시한다(신규 타입의 하위 호환). 고정: `tests/test_malformed_frames.py`.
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
from ..spawn_gate import SpawnGate
from ..cli_cache import LogReclaimer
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


def _release_when_done(session: Session, registry: SessionRegistry, alive: set[asyncio.Task]) -> None:
    """정리 제한 시간을 넘긴 연결 — 남은 실행 태스크가 **모두 끝난 뒤에** `release()` → `registry.detach()`.

    등록부를 먼저 풀면 CLI가 살아 있는데 그 세션 id가 비었다고 말한다. 그러면 같은 id를 복원하려는 새 연결이 퇴거 대기 없이
    옛 기록에 부딪혀 `exists`로 거절됐고, 나중에 CLI가 끝나도 회수할 주체가 없어 기록 · 스풀이 재기동까지 남았다(2026-12-08 재현).
    detach를 미루면 새 연결은 퇴거 대기(`TRANSCRIPT_EVICT_TIMEOUT`)로 옛 CLI의 종료를 기다리고, 넘기면 `busy`(다시 시도)를 받는다.
    ⚠ "실행 태스크 종료 = CLI 종료"는 `orchestrator._sdk_query`가 성립시킨다(`release()` docstring).
    ⚠ CLI가 끝내 끝나지 않으면 그 세션 id는 재기동까지 `busy`다 — 기록이 남아 `exists`로 거절되던 종전과 같은 범위이고,
      남은 것은 기동 정리가 지운다. detach는 회수가 실패해도 부른다(콜백의 예외는 루프가 삼켜 detach를 건너뛴다).
    """
    remaining = set(alive)
    t0 = time.monotonic()

    def _done(task: asyncio.Task) -> None:
        remaining.discard(task)
        if remaining:
            return
        logger.info("미뤄 둔 세션 정리 — 실행 태스크가 %.1fs 뒤에 끝나 회수한다 (세션 %s)",
                    time.monotonic() - t0, session.sdk_session_id or "-")
        try:
            session.release()
        except Exception:  # noqa: BLE001 — 아래 detach를 건너뛰면 그 세션 id가 재기동까지 busy다
            logger.exception("미뤄 둔 세션 산출물 회수 실패 (세션 %s)", session.sdk_session_id or "-")
        finally:
            registry.detach(session.id)

    for task in alive:
        task.add_done_callback(_done)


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
                t.result()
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
    cleaned = "".join(ch for ch in decoded if ch.isprintable()).strip()
    if len(cleaned) <= max_len:
        return cleaned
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
        why = f"[{status}]" if status else "(구버전 확장 또는 헤더 누락)"
        return f"{head} — 신원 미보고{why}{where}"
    name, dept, status, detail = (identity.get("name", ""), identity.get("dept", ""),
                                  identity.get("status", ""), identity.get("detail", ""))
    if status and status != "ok":
        if detail:
            why = f" [{status}: {detail}]"
        elif status in _STATUS_WITHOUT_DETAIL:
            why = f" [{status}]"
        else:
            why = f" [{status} · 사유 미보고(구버전 확장 또는 헤더 누락)]"
    elif detail:
        why = f" [{detail}]"
    else:
        why = ""
    if name or dept:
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
      (`config.REQUIRE_IDENTITY` 주석).
    """
    if not required or identity.get("emp_no"):
        return None
    if identity.get("status") == "no-account":
        return ("접속이 거부되었습니다 — 이 PC의 OS 계정명(사번)을 확인할 수 없습니다. "
                "사번 계정으로 로그인된 PC에서 다시 연결하세요.")
    return ("접속이 거부되었습니다 — 사번이 확인되지 않는 확장입니다. "
            "DeepAssist 확장을 최신 버전으로 업데이트한 뒤 다시 연결하세요.")


def _log_access_line(line: str) -> None:
    """접속 로거에 한 줄 — 어떤 예외도 핸들러로 번지지 않게 한다(`_log_identity_line`과 같은 취급)."""
    try:
        access_logger.info("%s", line)
    except Exception:            # noqa: BLE001
        logger.warning("접속 로그 기록 실패 — 연결은 계속한다", exc_info=True)


def pong_payload(ping_payload, turn_running: bool) -> dict:
    """앱 ping에 대한 pong 본문. **필드는 추가만** 한다(구버전 클라는 모르는 필드를 무시한다).

    - `turn_running` — 이 연결에 **지금 실행 중인 턴이 있는가**(`run_task`가 살아 있다). 클라가 턴을 열어 두고 있는데 서버가
      `False`라고 답하면 그 턴은 끝났거나(그러면 `agent_complete`가 먼저 닿았어야 한다) 실행된 적이 없다 — 서버를 더
      기다려도 끝나지 않는 턴이다(2026-11-27 서버 재시작 직후 메시지 유실 사고). 판정이 서버 사실이라 느린 LLM과 섞이지 않는다.
    - `seq` — ping이 실어 온 정수를 그대로 돌려준다. 클라가 "이 ping을 보낸 시점에 열려 있던 턴"과 짝지을 수 있게 한다
      (같은 WS에서 `user_message`가 ping보다 먼저 처리되므로 짝지은 pong의 `False`는 그 턴에 대한 답이다). 없으면 싣지 않는다.
    """
    out: dict = {"turn_running": bool(turn_running)}
    seq = ping_payload.get("seq") if isinstance(ping_payload, dict) else None
    if isinstance(seq, int) and not isinstance(seq, bool):
        out["seq"] = seq
    return out


def format_connection_end_line(identity: dict, session_id: str, turns_received: int,
                               last_notice_sent, turn_running: bool) -> str:
    """연결 종료 요약 한 줄. 받은 턴 수와 **마지막 턴의 종료 통지를 보냈는가**가 핵심이다 — "끊기는 순간 실행 중인 턴이 있었다"와
    "받은 턴이 하나도 없다"(클라는 보냈다고 믿는데 서버에는 안 온 것)를 가른다. 접속 로거(`deepassist.ws.access`)가 INFO로 내므로
    기본 로그 레벨(WARNING)에서도 남는다.

    턴마다 남기던 `턴 수신` 줄은 2026-12-02에 뺐다 — 연결당 이 한 줄의 `받은 턴` 수로 "서버가 받았는가"를 가린다. 그 대가로 턴별 수신
    시각은 남지 않는다(연결 중 확인은 `/api/health`의 `load.turns_total`)."""
    emp = (identity or {}).get("emp_no") or "-"
    notice = "해당 없음" if turns_received == 0 else ("예" if last_notice_sent else "아니오")
    return (f"연결 종료 — 사번 {emp} · 세션 {session_id} · 받은 턴 {turns_received}건 · "
            f"마지막 턴 종료 통지 전송={notice} · 종료 시 실행 중 턴={'있음' if turn_running else '없음'}")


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
        self.frames: asyncio.Queue = asyncio.Queue()
        self.task: asyncio.Task | None = None
        self.up: Upload | None = None
        self.finishing = False
        self.ok = False


class WSHandler:
    def __init__(self, websocket: WebSocket, load: ServerLoad, access_log: RepeatSuppressor,
                 registry: SessionRegistry, skills: SkillCatalog, startup: asyncio.Event | None = None,
                 spawn_gate: SpawnGate | None = None, log_reclaimer: LogReclaimer | None = None):
        """`startup` — 기동 정리(잠금 대기·고아 CLI 회수·세션 기록 정리)가 끝나면 서는 신호(`main._prepare_instance`).
        세션은 그 뒤에 만든다 — 정리 전에 만든 기록은 정리가 지운다. None이면 기다리지 않는다(테스트).
        `log_reclaimer` — 연결 종료의 MCP 로그 회수기(`cli_cache.LogReclaimer`, 서버에 하나). None이면 회수하지 않는다(테스트 — 기동 정리가 지운다)."""
        self.ws = websocket
        self.load = load
        self.access_log = access_log
        self.registry = registry
        self.spawn_gate = spawn_gate
        self.log_reclaimer = log_reclaimer
        self.skills = skills
        self.startup = startup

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
            await self._restore_result(bridge, rid, False, "late", sid)
            return None
        try:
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
            return up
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
        session.note_sdk_session(up.sid)
        session.transcript_sync.seed(up.sid, size)
        session.restored_interrupted = up.partial
        session.conversation_images = up.images
        logger.info("세션 기록 복원 완료 — 세션 %s · %d바이트 · 이미지 줄 %d", up.sid, size, up.images)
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
                    job.finishing = True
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
        await asyncio.wait({job.task})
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
        identity, peer = _read_identity(self.ws)
        rejection = identity_rejection(identity, config.REQUIRE_IDENTITY)
        if rejection is not None:
            _log_identity_line(identity, peer, self.access_log, rejected=True)
            await self._reject(rejection)
            return
        if self.startup is not None and not self.startup.is_set():
            logger.info("기동 정리 대기 — 끝나면 session_init을 보낸다(%s)", identity.get("emp_no", "") or "-")
            await self.startup.wait()
        bridge = AsyncBridge(self.ws)
        session = Session(bridge)
        session.skill_catalog = self.skills
        if self.skills.user_skills:
            session.user_skills = UserSkills(session.id, bridge, self.skills)
        orchestrator = Orchestrator()
        run_task: asyncio.Task | None = None
        retired: list[asyncio.Task] = []
        cancel_sent: set[asyncio.Task] = set()

        def _cancel_once(t: asyncio.Task | None) -> None:
            if t is not None and not t.done() and t not in cancel_sent:
                cancel_sent.add(t)
                t.cancel()
        restore_job: _RestoreJob | None = None
        turns_received = 0

        handler_task = asyncio.current_task()
        in_loop = False
        evicted = False

        def _evict() -> None:
            nonlocal evicted
            evicted = True
            _cancel_once(run_task)
            asyncio.get_running_loop().create_task(
                self._close_quietly(EVICT_CLOSE_CODE, "evicted"))
            if in_loop and handler_task is not None and not handler_task.done():
                handler_task.cancel()

        init_payload: dict = {
            "config": {
                "model": config.DEEPASSIST_MODEL,
                "permission_mode": config.PERMISSION_MODE,
                "providers": config.llm_providers(),
                "default_provider": config.DEFAULT_PROVIDER,
            },
        }
        manifest, _ = await asyncio.gather(_read_manifest_safely(), _refresh_skills_safely(self.skills))
        if manifest:
            init_payload["client_update"] = client_dist.update_payload(manifest)
        transcript_caps = transcript_handshake_fields()
        if transcript_caps:
            init_payload["transcript"] = transcript_caps
        init_payload["skills"] = [m.wire() for m in self.skills.snapshot()]
        init_payload["config"]["user_skills"] = session.user_skills is not None
        if session.user_skills is not None:
            init_payload["config"]["user_skill_limits"] = {
                "max_bytes": session.user_skills.max_bytes, "max_count": session.user_skills.max_count}
        if config.SKILL_MARKET_URL:
            init_payload["config"]["skill_market_url"] = config.SKILL_MARKET_URL
        steer_on = _steer.steer_supported()
        if steer_on:
            init_payload["config"]["steer"] = True
            init_payload["config"]["steer_limits"] = _steer.steer_limits()
        if config.image_input_enabled():
            init_payload["config"]["image_input"] = True
            init_payload["config"]["vision_models"] = list(config.VISION_MODELS)
            init_payload["config"]["image_limits"] = config.image_limits()
        await bridge.send(MT.SESSION_INIT, init_payload)

        session.identity = identity
        _log_identity_line(identity, peer, self.access_log)

        self.load.session_opened()
        session.registry = self.registry
        session.spawn_gate = self.spawn_gate
        session.log_reclaimer = self.log_reclaimer
        self.registry.attach(session.id, _evict, identity.get("emp_no", ""))
        try:
            in_loop = True
            while True:
                try:
                    data = await self.ws.receive_json()
                except (ValueError, KeyError) as e:
                    logger.warning("JSON 텍스트가 아닌 프레임을 버림 — 연결은 유지한다 (%s: %s · 세션 %s)",
                                   type(e).__name__, str(e)[:120], session.id)
                    continue
                mtype, payload = decode(data)
                if not mtype:
                    logger.warning("type이 없는 프레임을 버림 (%s · 세션 %s)", type(data).__name__, session.id)
                    continue

                if mtype == MT.USER_MESSAGE:
                    if run_task and not run_task.done():
                        elapsed = max(0.0, time.time() - session.turn_started_at)
                        logger.warning("실행 중 세션에 새 요청이 들어옴 — 진행 중인 턴이 %.0f초째다 "
                                       "(사용자가 다시 보냈다). 오래 물려 있으면 그 턴이 멈춘 것을 "
                                       "의심할 것", elapsed)
                        busy = {
                            "code": "busy",
                            "message": f"이미 실행 중입니다 ({elapsed:.0f}초 경과) — "
                                       f"중지 버튼을 누른 뒤 다시 보내세요."}
                        if "client_turn" in payload:
                            busy["client_turn"] = payload.get("client_turn")
                        await bridge.send(MT.ERROR, busy)
                        continue
                    await self._restore_stop(session, restore_job, "interrupted")
                    await _drain_retired(retired)
                    session.update_from_user_message(payload)
                    turns_received += 1
                    if payload.get("auto"):
                        logger.info("자동 이어가기 턴 — 복원된 대화의 중단된 작업 (세션 %s)",
                                    session.sdk_session_id or "-")
                    prompt = payload.get("prompt", "")
                    channel = None
                    if steer_on:
                        channel = _steer.SteerChannel(
                            _steer.new_id(), max_chars=config.STEER_MAX_CHARS,
                            max_per_turn=config.STEER_MAX_PER_TURN, queue_timeout=config.STEER_QUEUE_TIMEOUT,
                            on_status=lambda sid, state, reason: bridge.send_soon(
                                MT.STEER_STATUS, steer_status(sid, state, reason)))
                    run_task = asyncio.create_task(
                        orchestrator.run(session, prompt, steer=channel) if channel is not None
                        else orchestrator.run(session, prompt))
                    session.active_steer = channel
                    run_task.add_done_callback(lambda _t, ch=channel: session.clear_steer(ch))
                    self.load.turn_started()
                    run_task.add_done_callback(lambda _t: self.load.turn_ended())
                    sync = session.transcript_sync
                    sync.start_live(run_task)
                    run_task.add_done_callback(
                        lambda t, ct=session.client_turn, ep=sync.epoch: sync.on_turn_done(ct, ep, t))

                elif mtype == MT.USER_STEER:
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
                        if reason == "not_running":
                            logger.warning(
                                "추가 지시 거절(not_running) — 서버에는 실행 중인 턴이 없다. 클라가 턴을 열어 둔 채 보낸 것이라면 "
                                "agent_complete가 닿지 않았거나 그 턴이 실행되지 않은 것이다(id=%s · 직전 턴 종료 통지 전송=%s · "
                                "client_turn=%s · 실행 태스크=%s · 세션 %s)", sid, session.turn_done, session.client_turn,
                                "없음" if run_task is None else "끝남", session.id)
                        else:
                            logger.info("추가 지시 거절 — id=%s 사유=%s", sid, reason)
                        await bridge.send(MT.STEER_STATUS, steer_status(sid, "rejected", reason))

                elif mtype in (MT.USER_REJECT_CHANGE, MT.USER_UNREJECT_CHANGE):
                    reverted = mtype == MT.USER_REJECT_CHANGE
                    noted = session.note_change_feedback(
                        payload.get("files"), reverted=reverted, reason=payload.get("reason"))
                    logger.info("수정 파일 %s — %d개 (다음 턴에 모델에게 전한다 · 대기 %d개)",
                                "되돌림" if reverted else "되돌리기 취소", noted, len(session.change_feedback))

                elif mtype == MT.TOOL_RESULT:
                    rid = payload.get("id", "")
                    logger.log(
                        logging.INFO if config.BRIDGE_DIAG else logging.DEBUG,
                        "WS 수신 tool_result id=%s pending=%s", rid, bridge.pending_ids)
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
                    if (restore_job is not None and not restore_job.task.done()
                            and str(payload.get("id", "")) == restore_job.rid):
                        if restore_job.frames.qsize() >= _restore_queue_cap():
                            await self._restore_stop(session, restore_job, "too_large")
                        else:
                            restore_job.frames.put_nowait((mtype, payload))

                elif mtype == MT.SDK_TRANSCRIPT_RESTORE_ABORT:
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
                    if run_task and not run_task.done():
                        _cancel_once(run_task)
                        if session.active_steer is not None:
                            session.active_steer.close("stopped")
                        retired.append(run_task)
                        run_task = None
                        await orchestrator.finish_turn(session, stopped=True)
                    else:
                        logger.debug("stop_request — 진행 중인 실행 없음, 무시")

                elif mtype in (MT.FETCH_MODELS, MT.FETCH_VLLM_MODELS):
                    from ..llm import fetch_models
                    models, error = await fetch_models(payload.get("provider", ""))
                    reply = (MT.FETCH_MODELS_RESULT if mtype == MT.FETCH_MODELS
                             else MT.FETCH_VLLM_MODELS_RESULT)
                    await bridge.send(reply, {
                        "id": payload.get("id", ""), "models": models, "error": error})

                elif mtype == MT.TEST_LLM_CONNECTION:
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
                    _log_client_version(payload, manifest)

                elif mtype == MT.SESSION_RESET:
                    await self._restore_stop(session, restore_job, "interrupted")
                    if run_task and not run_task.done():
                        _cancel_once(run_task)
                        if session.active_steer is not None:
                            session.active_steer.close("stopped")
                        retired.append(run_task)
                        await orchestrator.finish_turn(session, stopped=True)
                    run_task = None
                    session.transcript_sync.reset()
                    session.reset()

                elif mtype == MT.SKILLS_SYNC:
                    if session.user_skills is not None:
                        session.user_skills.submit(payload)
                    else:
                        logger.warning("내 스킬을 광고하지 않은 연결에서 skills_sync 수신 — 무시 (클라 버전 확인)")

                elif mtype == MT.PING:
                    await bridge.send(MT.PONG, pong_payload(payload, bool(run_task and not run_task.done())))

        except WebSocketDisconnect:
            logger.info("클라이언트 연결 종료")
        except asyncio.CancelledError:
            if not evicted:
                logger.info("WS 핸들러 취소됨 (서버 종료) — 정리 후 전파")
                raise
            logger.info("다른 연결이 이 대화를 이어받아 연결을 정리한다(close %d)", EVICT_CLOSE_CODE)
            if hasattr(handler_task, "uncancel"):
                handler_task.uncancel()
        except Exception as e:  # noqa: BLE001
            if is_disconnect(e):
                logger.info("클라이언트 연결 종료 (%s: %s)", type(e).__name__, e)
            else:
                logger.exception("WS 핸들러 오류: %s", e)
        finally:
            in_loop = False
            _log_access_line(format_connection_end_line(
                identity, session.id, turns_received, session.turn_done, bool(run_task and not run_task.done())))
            self.load.session_closed()
            tasks = {t for t in ([run_task] if run_task is not None else []) + retired}
            for t in tasks:
                _cancel_once(t)
            if restore_job is not None and not restore_job.task.done():
                if not restore_job.finishing:
                    restore_job.task.cancel()
                tasks.add(restore_job.task)
            sync_task = session.user_skills.task if session.user_skills is not None else None
            if sync_task is not None and not sync_task.done():
                tasks.add(sync_task)
            bridge.close()
            session.transcript_sync.close()
            settled = True
            skills_settled = True
            if tasks:
                done, alive = await asyncio.wait(tasks, timeout=_RUN_TASK_CLEANUP_SECONDS)
                for t in done:
                    with contextlib.suppress(BaseException):
                        t.result()
                skills_settled = sync_task not in alive
                run_alive = alive - {sync_task}
                if run_alive:
                    settled = False
                    logger.warning("실행 태스크 %d개가 %.0fs 내 정리되지 않아 백그라운드로 남김",
                                   len(run_alive), _RUN_TASK_CLEANUP_SECONDS)
                for t in alive:
                    t.add_done_callback(_swallow_result)
            if settled:
                session.release()
            if session.user_skills is not None:
                session.user_skills.release(skills_settled)
            if settled:
                self.registry.detach(session.id)
            else:
                logger.warning("실행 태스크 정리 미완 — CLI가 끝날 때까지 세션 산출물 회수와 세션 id 반환을 미룬다 (세션 %s)",
                               session.sdk_session_id or "-")
                _release_when_done(session, self.registry, run_alive)
