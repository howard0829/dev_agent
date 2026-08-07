"""위임형 SDK MCP 도구 (§5.2).

내장 워크스페이스 도구를 대체한다. 각 handler는 세션 bridge를 통해 클라이언트에
tool_request를 위임하고 tool_result를 기다린 뒤 결과를 SDK 루프로 반환한다.
서버 FS가 아니라 사용자 워크스페이스에서 실제 실행이 일어난다.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from typing import Any

from claude_agent_sdk import create_sdk_mcp_server, tool

from . import registry
from .. import config
from ..protocol import MessageType as MT
from ..ws.session import Session

logger = logging.getLogger(__name__)

# ── 서버 스풀(tool-results) 직접 읽기 ──────────────────────────────────────────
# Claude Code CLI는 큰 MCP 도구 결과를 **서버 디스크**에 떨어뜨리고 그 경로를 모델에게 노출한다:
#     <CLAUDE_CONFIG_DIR>/projects/<cwd 슬러그>/<SDK 세션id>/tool-results/…
# 모델이 이전 결과를 다시 보려고 그 경로를 read에 넘기면, read는 **클라이언트로 위임**되어
# Windows 클라가 절대 Linux 경로를 `c:\home\…`로 오판하고 "파일 없음"으로 끝난다.
# 이 파일은 서버에만 존재하므로 위임할 대상 자체가 없다 → 서버에서 직접 읽어 돌려준다.
_SPOOL_DIR_NAME = "tool-results"
# 스풀 본문 상한(문자). 결과 재참조용이라 통째로 주는 것이 원칙이지만, 상한 없이 넘기면
# 한 번의 read가 컨텍스트를 통째로 먹는다. 잘릴 때는 잘렸다고 **밝힌다**(조용한 절단 금지).
_SPOOL_MAX_CHARS = 200_000


def _text(text: str, is_error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": text}], "is_error": is_error}


def _is_server_spool_path(path: Any, session: Session) -> str | None:
    """서버 스풀 경로면 정규화된 절대경로를, 아니면 None을 돌려준다.

    ⚠ **이 세션이 본 SDK 세션 id 밑에 있는 것만** 인정한다. `projects/` 아래에는 이 서버에
      접속한 **모든 사용자**의 스풀이 함께 쌓이므로(AGENT_CWD가 고정 경로라 슬러그도 공유),
      경로 모양만 보고 열어주면 남의 도구 결과를 읽어주는 통로가 된다. 소유 판정 키는
      `Session.sdk_session_ids` — 메인·서브에이전트 id를 모두 담고 있어(§note_sdk_session)
      정상 재참조는 통과하고 남의 세션은 걸린다.
    """
    if not isinstance(path, str) or not path:
        return None
    root = config.CLAUDE_CONFIG_DIR
    if not root or not os.path.isabs(root):
        return None
    projects = os.path.join(root, "projects")
    # realpath로 심볼릭 링크·`..`를 먼저 접는다 — 문자열 prefix 검사만 하면
    # `…/tool-results/../../../etc/passwd` 같은 경로가 그대로 통과한다.
    real = os.path.realpath(path)
    try:
        rel = os.path.relpath(real, os.path.realpath(projects))
    except ValueError:                      # 드라이브가 다른 경우 등
        return None
    parts = rel.split(os.sep)
    # <슬러그>/<세션id>/tool-results/<...>  — 스풀 안에 하위 디렉토리가 더 있을 수 있다(pdf-* 등)
    if len(parts) < 4 or parts[0] == ".." or parts[2] != _SPOOL_DIR_NAME:
        return None
    sid = parts[1]
    if sid not in session.sdk_session_ids:
        logger.warning("⚠ 서버 스풀 접근 거부 — 이 세션이 소유하지 않은 SDK 세션 id: %s (%s)",
                       sid, real)
        return None
    return real


def _read_spool_file(real_path: str) -> tuple[str, bool]:
    """스풀 파일을 읽어 (본문, 잘렸는지)를 돌려준다. **동기 IO — to_thread로만 부를 것.**"""
    with open(real_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read(_SPOOL_MAX_CHARS + 1)
    if len(text) > _SPOOL_MAX_CHARS:
        return text[:_SPOOL_MAX_CHARS], True
    return text, False


async def _read_server_spool(session: Session, real_path: str) -> dict:
    """서버 스풀 파일을 위임 없이 서버에서 직접 읽어 반환한다."""
    try:
        # ⚠ 파일 IO는 반드시 offload — 단일 이벤트 루프에 여러 사용자 세션이 함께 탄다.
        text, truncated = await asyncio.to_thread(_read_spool_file, real_path)
    except FileNotFoundError:
        logger.warning("서버 스풀 파일 없음: %s", real_path)
        return _text(f"❌ 파일을 찾을 수 없습니다(서버 스풀): {real_path}", is_error=True)
    except OSError as e:
        logger.warning("서버 스풀 읽기 실패: %s (%s)", real_path, e)
        return _text(f"❌ 서버 스풀 읽기 실패: {e}", is_error=True)

    session.turn_tool_calls += 1        # 위임 경로와 같은 활동 계수(barren 판정의 근거)
    note = f"\n\n… (본문이 길어 {_SPOOL_MAX_CHARS}자에서 잘림)" if truncated else ""
    output = text + note
    logger.info("도구 완료 ← Read (서버 스풀 직접 읽기, %d자%s)", len(text), " · 잘림" if truncated else "")
    await session.send(MT.TOOL_CALL_UPDATE, {
        "tool_name": "Read",
        "arguments": {"file_path": real_path},
        "result_preview": output[:400],
        "duration": 0.0,
    })
    return _text(output)


def _normalize_path_args(args: dict[str, Any]) -> dict[str, Any]:
    """경로 인자의 백슬래시 → 슬래시 정규화.

    Windows 경로(`d:\\a\\b`)는 도구 호출 JSON에서 이스케이프 손상(\\u,\\t 등)을 일으킨다.
    Node fs는 Windows에서도 슬래시 경로(`d:/a/b`)를 허용하므로, 넘기기 전에 슬래시로 통일해
    해석 오류를 방어한다(Linux 경로엔 백슬래시가 없어 무해).
    """
    out = dict(args or {})
    for k in ("file_path", "path"):
        v = out.get(k)
        if isinstance(v, str) and "\\" in v:
            out[k] = v.replace("\\", "/")
    return out


# ── 없는 경로 반복 시도 감지 ──────────────────────────────────────────────────
# 실측(2026-08-07): 사용자 PC에 **존재하지 않는** 프로젝트 경로로 read→bash→bash…를 4회 연속
# 시도하며 턴 하나를 태웠다. 서버는 클라의 실패 문구를 그대로 돌려줄 뿐 "이 경로가 없다"는
# 사실을 알려주지 않아, 모델이 같은 경로를 계속 두드렸다. 반복을 세어 2회째부터 결과에
# **경로를 먼저 찾으라는 안내**를 붙인다(도구를 막지는 않는다 — 판단은 모델 몫).
#
# ⚠ 시그니처는 **입증된 것만** 넣는다. 특히 맨 "찾을 수 없습니다"를 넣지 말 것 —
#   클라 Edit의 `old_string을 찾을 수 없습니다`는 **파일은 있고 문자열이 없는** 경우라
#   경로 안내를 붙이면 모델을 엉뚱한 곳으로 보낸다.
_MISSING_HINTS = (
    "파일을 찾을 수 없습니다",        # 클라 tool-executor Read/Write/Edit — 대상 파일 자체가 없음
    "경로를 찾을 수 없습니다",
    "디렉터리를 찾을 수 없습니다",
    "no such file or directory",     # POSIX 셸/coreutils
    "no such directory",
    "cannot open",                   # head: cannot open 'x' for reading
    "cannot access",                 # ls: cannot access 'x'
    "does not exist",
    "cannot find the file specified",   # Windows(영문 로케일)
    "cannot find the path specified",
)

# 몇 회째 실패부터 안내를 붙일 것인가. 1회는 정상적인 탐색 과정(추측→확인)이라 그대로 두고,
# **같은 경로를 두 번째로 두드릴 때** 개입한다.
_MISSING_REPEAT_THRESHOLD = 2

# bash는 경로 인자가 없다 — 명령 맨 앞의 `cd <경로>`만 보수적으로 뽑는다(관측된 실패 형태:
# `cd <없는 경로> && <빌드/실행>`). 못 뽑으면 추적하지 않는다(추측 금지).
_BASH_CD = re.compile(r"^\s*cd\s+(\"[^\"]+\"|'[^']+'|[^\s;&|]+)")


def _looks_like_missing(output: str) -> bool:
    """도구 실패 본문이 '그 경로가 없다'는 뜻인가."""
    low = (output or "").lower()
    return any(h.lower() in low for h in _MISSING_HINTS)


def _path_key(mcp_name: str, args: dict[str, Any]) -> str | None:
    """이 호출이 두드린 경로(추적 키). 알 수 없으면 None."""
    for k in ("file_path", "path"):
        v = args.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip().rstrip("/")
    if mcp_name == "bash":
        m = _BASH_CD.match(args.get("command") or "")
        if m:
            return m.group(1).strip("\"'").replace("\\", "/").rstrip("/")
    return None


def _track_missing_path(session: Session, mcp_name: str, args: dict[str, Any],
                        output: str) -> str:
    """없는 경로 실패를 세고, 반복이면 모델에게 붙일 안내 문구를 돌려준다(아니면 빈 문자열)."""
    if not _looks_like_missing(output):
        return ""
    key = _path_key(mcp_name, args)
    if not key:
        return ""
    count = session.turn_failed_paths.get(key, 0) + 1
    session.turn_failed_paths[key] = count
    if count < _MISSING_REPEAT_THRESHOLD:
        return ""
    # 서버 로그에도 남긴다 — "도구 실패 6건"만 보이고 **왜 반복됐는지**는 안 보이던 지점이다.
    logger.warning("⚠ 없는 경로 반복 시도 %d회 — %s (도구=%s). 결과에 경로 확인 안내를 주입한다.",
                   count, key, mcp_name)
    return (
        f"\n\n⚠ [서버 안내] 이 경로는 이번 턴에 {count}회 실패했다: {key}\n"
        "사용자 PC에 존재하지 않을 가능성이 높다(삭제·이동됐거나 다른 머신의 경로). "
        "**같은 경로로 다시 시도하지 마라.**\n"
        "1) 상위 폴더를 mcp__deepassist__glob(pattern=\"**/<찾는 이름>*\", path=\"<상위 폴더>\")로 "
        "훑어 실제 위치를 찾아라.\n"
        "2) 상위 폴더도 모르면 path를 생략해 워크스페이스 루트에서 glob으로 찾아라.\n"
        "3) 그래도 없으면 다른 경로를 추측해 두드리지 말고, **경로가 존재하지 않는다는 사실을 "
        "사용자에게 알리고 정확한 위치를 물어라.**"
    )


async def _delegate(session: Session, mcp_name: str, args: dict[str, Any]) -> dict:
    """위임 공통 처리 — tool_request 전송 → tool_result 대기 → 부수효과 반영."""
    client_tool = config.CLIENT_TOOL_NAME.get(mcp_name, mcp_name)
    args = _normalize_path_args(args)      # 백슬래시 경로 → 슬래시 (Windows 방어)
    if mcp_name == "bash" and not args.get("timeout"):
        # 명령 실행 상한의 SSOT는 **서버 config**다. 클라 tool-executor는 `args.timeout`이
        # 없으면 자기 기본값으로 끊는데, 그 값이 서버 상한보다 짧던 시절(120s vs 300s)
        # **서버가 아직 180초를 더 기다려 줄 빌드·테스트가 클라 쪽에서 먼저 죽었다.**
        # 두 곳에 상수를 따로 적어 두면 조용히 어긋나므로 매 요청에 실어 보낸다
        # (클라는 받은 값을 1~1800s로 clamp한다).
        args["timeout"] = int(config.TOOL_TIMEOUT)
    if session.turn_done:
        # 턴이 끝난 뒤(agent_complete 발송 후)에도 위임 요청이 온다 = SDK가 aclose 이후에도
        # 살아서 도구를 부르고 있다는 뜻이다(실사용에서 관측됨). 그 결과를 볼 사람이 없고,
        # UI는 이미 다음 입력을 받는 상태다. 그런데도 실행하면 **사용자 PC에서 아무도 읽지 않을
        # 파일 탐색·빌드가 계속 돌고**, 그 부수효과가 다음 턴의 수정 목록에 섞여 들어간다.
        # → 클라로 보내지 않고 여기서 끊는다. 에이전트는 오류를 받고 멈춘다.
        logger.warning("⚠ 턴 종료 후 위임 도구 호출 차단 — %s %s "
                       "(SDK가 aclose 후에도 살아있음, §11)",
                       client_tool, {k: args[k] for k in ("file_path", "path") if k in args})
        return _text("턴이 이미 종료되었습니다. 이 요청은 실행되지 않았습니다 "
                     "(사용자에게 전달되지 않는 작업).", is_error=True)
    if mcp_name == "read":
        # CLI가 서버 디스크에 spool한 도구 결과를 모델이 다시 읽으려는 경우 —
        # 그 파일은 **서버에만** 있어 클라로 위임하면 반드시 실패한다(위 _is_server_spool_path 참조).
        spool = _is_server_spool_path(args.get("file_path"), session)
        if spool:
            logger.info("도구 위임 우회 → Read (서버 스풀): %s", spool)
            return await _read_server_spool(session, spool)
    logger.info("도구 위임 → %s %s", client_tool, {k: args[k] for k in ("file_path", "path") if k in args})
    # 도구별 "{tool} 실행" status_update는 보내지 않는다 — 확장이 이 메시지를 Output 채널에
    # 매번 logger.log 하고 채팅에도 라인으로 렌더해 중복 출력됐다. 도구 호출 기록은
    # 아래 tool_call_update가 이미 담당한다.
    try:
        result = await session.bridge.request(
            MT.TOOL_REQUEST,
            {"tool_name": client_tool, "arguments": args},
            timeout=config.TOOL_TIMEOUT,
            max_timeout=config.TOOL_MAX_TIMEOUT,   # heartbeat 무한 연장 방어(절대 상한)
        )
    except (TimeoutError, ConnectionError) as e:
        logger.warning("도구 위임 실패 ← %s: %s", client_tool, e)
        return _text(f"도구 위임 실패: {e}", is_error=True)
    except asyncio.CancelledError:
        # SDK 제너레이터 종료(aclose)·stop 요청으로 이 handler가 취소된 경우. **삼키지 않고
        # 재전파**해야 취소 semantics가 보존된다(ws-transport 교훈). 클라 통지(tool_cancel)와
        # 지각 결과 흡수는 bridge/handler가 담당하므로 여기선 원인만 남긴다.
        logger.warning("도구 위임 취소 ← %s (턴 종료/중지로 handler 취소) %s",
                       client_tool, {k: args[k] for k in ("file_path", "path") if k in args})
        raise

    session.turn_tool_calls += 1        # 턴 활동 계수(진단) — finish_turn 요약에 쓰인다
    output = result.get("output", "") or ""
    success = result.get("success", True)
    # glob 결과 경로는 Windows에서 백슬래시(path.join native)로 온다 → 모델이 그대로 read에
    # 넘기면 JSON 이스케이프 손상 재발. glob 출력은 순수 경로 목록이므로 슬래시로 정규화.
    if mcp_name == "glob" and "\\" in output:
        output = output.replace("\\", "/")
    logger.info("도구 완료 ← %s (success=%s)", client_tool, success)
    # 실패 시 원인 진단용 — 클라 tool-executor가 돌려준 에러 본문을 서버 로그에 노출.
    # (평시엔 success/실패 플래그만 남아 "폴더 리뷰 Read 실패" 같은 근본 원인을 못 봤다.)
    if not success:
        logger.warning("도구 실패 상세 ← %s %s: %s",
                       client_tool,
                       {k: args[k] for k in ("file_path", "path", "pattern") if k in args},
                       output[:500] or "(빈 응답)")
        # 같은 경로를 반복해서 두드리는 중이면 결과에 안내를 덧붙인다(위 _track_missing_path).
        output += _track_missing_path(session, mcp_name, args, output)
    # 부수효과 누적 + 수정 파일 diff 즉시 발송 (지각 결과 흡수와 같은 경로 — session이 SSOT)
    await session.apply_side_effects(result.get("side_effects") or {}, op=client_tool)

    await session.send(MT.TOOL_CALL_UPDATE, {
        "tool_name": client_tool,
        "arguments": args,
        "result_preview": output[:400],
        "duration": result.get("duration", 0.0),
    })
    return _text(output, is_error=not success)


def _make_delegated_tool(session: Session, spec: registry.DelegatedTool):
    """레지스트리 스펙 하나를 위임형 @tool 로 만든다(spec별 클로저 바인딩)."""
    async def _handler(args: dict[str, Any], _name: str = spec.mcp_name) -> dict:
        return await _delegate(session, _name, args)
    _handler.__name__ = spec.mcp_name   # 6개가 모두 '_handler'가 되지 않게
    return tool(spec.mcp_name, spec.description, spec.params)(_handler)


def build_delegated_server(session: Session):
    """세션 bridge에 바인딩된 위임형 MCP 서버를 생성한다.

    도구 목록·이름·설명·스키마는 tools/registry.DELEGATED(SSOT)에서 파생한다.
    """
    tools = [_make_delegated_tool(session, spec) for spec in registry.DELEGATED]
    return create_sdk_mcp_server(name="deepassist", version="0.1.0", tools=tools)
