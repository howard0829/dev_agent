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

from . import note_tool_output_size, registry
from .. import config
from ..protocol import MessageType as MT, tool_call_start, tool_call_update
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


async def _emit_tool_start(session: Session, tool: str, args: dict[str, Any]) -> str:
    """도구 실행 시작을 UI에 알리고 `call_id`를 돌려준다(설계안 D1).

    예전에는 완료 이벤트 하나뿐이라 **도구가 도는 동안 화면에 아무 것도 뜨지 않았다**
    (긴 bash·빌드에서는 그 침묵이 수십 초다). 시작을 먼저 보내 UI가 인자와 함께
    pending 카드를 세우고, 아래 `_emit_tool_end`가 같은 `call_id`로 결과를 채운다.
    """
    # ⚠ 텍스트 버퍼를 **먼저** 비운다. 델타 병합 창(최대 STREAM_COALESCE_SEC) 안에 텍스트가
    #   남아 있는 채로 도구 카드를 보내면, 도구 호출 **앞에** 있던 서술이 카드 **뒤에** 붙는다
    #   — 타임라인은 도착 순서대로 쌓이므로 순서가 뒤집혀 보인다.
    await session.text.flush()
    call_id = session.open_tool_call(tool)
    await session.send(MT.TOOL_CALL_START, tool_call_start(call_id, tool, args))
    return call_id


async def _emit_tool_end(session: Session, call_id: str, tool: str, args: dict[str, Any],
                         *, ok: bool, preview: str, duration: float = 0.0) -> None:
    """도구 실행 종료를 UI에 알린다 — **성공·실패·타임아웃·취소 전부 이 경로로.**

    ⚠ 실패 경로에서 이 통지를 빼면 pending 카드가 영원히 남는다(고아 pending). 예전엔
    타임아웃·연결끊김·취소가 UI에 흔적을 남기지 않아 사용자에게 "그냥 멈춘 것"으로 보였다.
    """
    session.close_tool_call(call_id)
    await session.send(MT.TOOL_CALL_UPDATE,
                       tool_call_update(call_id, tool, args, ok=ok,
                                        preview=preview, duration=duration))


def _emit_tool_end_cancelled(session: Session, call_id: str, tool: str,
                             args: dict[str, Any], *, preview: str) -> None:
    """취소 경로 전용 종료 통지 — **`await`를 쓰지 않는다.**

    ⚠ `CancelledError` 처리 중에는 `await`가 즉시 CancelledError로 되튕겨 일반
    `session.send()`가 **끝까지 가지 못한다**(그래서 브리지에 `send_soon`이라는 전용 창구가
    있고, `tool_cancel`도 그 경로로 나간다 — `docs/concepts/async-bridge-roundtrip.html` §취소).
    같은 함정을 여기서 반복하면 카드가 "실행 중"으로 남은 채 사용자만 기다린다.

    fire-and-forget이라 실패해도 취소 전파를 막지 않는다.
    """
    session.close_tool_call(call_id)
    session.bridge.send_soon(MT.TOOL_CALL_UPDATE,
                             tool_call_update(call_id, tool, args, ok=False, preview=preview))


async def _read_server_spool(session: Session, real_path: str, call_id: str) -> dict:
    """서버 스풀 파일을 위임 없이 서버에서 직접 읽어 반환한다."""
    args = {"file_path": real_path}
    try:
        # ⚠ 파일 IO는 반드시 offload — 단일 이벤트 루프에 여러 사용자 세션이 함께 탄다.
        text, truncated = await asyncio.to_thread(_read_spool_file, real_path)
    except FileNotFoundError:
        logger.warning("서버 스풀 파일 없음: %s", real_path)
        msg = f"❌ 파일을 찾을 수 없습니다(서버 스풀): {real_path}"
        await _emit_tool_end(session, call_id, "Read", args, ok=False, preview=msg)
        return _text(msg, is_error=True)
    except OSError as e:
        logger.warning("서버 스풀 읽기 실패: %s (%s)", real_path, e)
        msg = f"❌ 서버 스풀 읽기 실패: {e}"
        await _emit_tool_end(session, call_id, "Read", args, ok=False, preview=msg)
        return _text(msg, is_error=True)

    session.turn_tool_calls += 1        # 위임 경로와 같은 활동 계수(barren 판정의 근거)
    note = f"\n\n… (본문이 길어 {_SPOOL_MAX_CHARS}자에서 잘림)" if truncated else ""
    output = text + note
    logger.info("도구 완료 ← Read (서버 스풀 직접 읽기, %d자%s)", len(text), " · 잘림" if truncated else "")
    note_tool_output_size("Read(스풀)", len(output), real_path)
    await _emit_tool_end(session, call_id, "Read", args, ok=True, preview=output)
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


# ── Bash 실패 유형별 즉시 안내 ────────────────────────────────────────────────
# 실측(2026-08-10 서버 로그): 같은 종류의 Bash 실패가 한 턴에 반복됐다 — `python3: command not
# found`(exit 127), 300초 타임아웃, exit 128, 시그널 종료(code=null). 시스템 프롬프트에 안내를
# 실어도 모델이 그것을 **실패 시점에 떠올리지 못했다**. 없는 경로 반복(`_track_missing_path`)에서
# 검증된 것과 같은 근거로, **실패 결과 본문에 직접 안내를 덧붙인다** — 모델은 도구 결과를
# 반드시 읽으므로 고칠 기회가 바로 그 자리에 생긴다.
#
# ⚠ 이것은 **안내 주입일 뿐 실패를 성공으로 바꾸지 않는다.** 종료 코드 분류(성공/실패)는
#   클라 tool-executor의 책임이고, 여기서 뒤집으면 오류를 삼키는 것이 된다(CLAUDE.md 최우선 원칙).
_BASH_HINT_MARKER = "[서버 안내]"

# 안내를 이미 단 결과에 또 달지 않는다(중복 주입 방지).
# 매칭 문구는 **클라 tool-executor가 실제로 만드는 형태**에서 가져온다:
#   `⚠️ 종료 코드: ${code}` — code가 null이면 문자열 "null"이 그대로 박힌다(시그널 종료).
#   `❌ 명령 타임아웃 (${timeoutSec}초 초과): …`
# 영문 표기는 다른 셸/구버전 클라 대비 보조 시그니처다.

# 명령 이름 추출 — `/usr/bin/bash: line 1: python3: command not found`
_CMD_NOT_FOUND = re.compile(r"([\w.+-]+):\s*command not found", re.I)


def _bash_hint_127(output: str) -> str:
    """exit 127 / command not found — 그 명령이 **비대화형 셸의 PATH에 없다**."""
    m = _CMD_NOT_FOUND.search(output)
    missing = m.group(1) if m else ""
    probe = f"`command -v {missing}`" if missing else "`command -v <명령>`"
    what = f"`{missing}`" if missing else "그 명령"
    return (
        f"\n\n⚠ {_BASH_HINT_MARKER} 종료 코드 127 = {what}을(를) 셸이 찾지 못했다.\n"
        "bash 도구는 **비대화형 셸**(`bash -c`)로 돌아, pyenv·conda·`~/.local/bin`처럼 "
        "`.bashrc` 등 init 스크립트로만 PATH에 들어가는 것은 잡히지 않는다. "
        "**같은 명령을 그대로 재시도하지 마라.**\n"
        f"1) 먼저 {probe}(또는 `command -v python3 || command -v python`)로 실제 위치를 확인하고, "
        "나온 **절대경로**로 실행하라.\n"
        "2) 확인되지 않으면 그 런타임은 이 셸에 없다 — 다른 수단(mcp__deepassist__read/glob/grep, "
        "또는 사용자에게 경로 질문)으로 우회하고, **경로를 추측해 두드리지 마라.**"
    )


def _bash_hint_timeout(output: str) -> str:
    """타임아웃 — 상한(`config.TOOL_TIMEOUT`)을 넘겼다. 같은 명령 재시도는 같은 결과다."""
    return (
        f"\n\n⚠ {_BASH_HINT_MARKER} 이 명령은 서버 상한({int(config.TOOL_TIMEOUT)}초)을 넘겨 "
        "중단됐다. **같은 명령을 그대로 재시도하지 마라 — 같은 자리에서 다시 끊긴다.**\n"
        "1) 명령 자체에 더 짧은 상한을 붙여라: `timeout 60 <명령>`, `curl --max-time 30 …`.\n"
        "2) 작업을 쪼개라(전체 빌드/전체 테스트 → 대상 하나씩).\n"
        "3) 오래 걸리는 것이 정상이면 **백그라운드로 돌리고 나중에 확인**하라: "
        "`nohup <명령> > /tmp/out.log 2>&1 & echo $!`로 PID를 남긴 뒤, 별도 호출에서 "
        "로그 파일을 read/grep으로 확인한다."
    )


def _bash_hint_128(output: str) -> str:
    """exit 128 — 치명적 오류(잘못된 인자·저장소 밖 git 등). 재시도로 회복되지 않는다."""
    return (
        f"\n\n⚠ {_BASH_HINT_MARKER} 종료 코드 128 = 치명적 오류다(잘못된 인자, git 저장소 "
        "바깥에서의 git 명령 등). **재시도로 회복되지 않으니 같은 명령을 반복하지 마라.**\n"
        "1) stdout에 앞선 명령의 **부분 결과가 남아 있으면 그것을 활용하라** — 체인(`&&`·`;`·`|`) "
        "중 뒤쪽 명령만 실패한 경우다.\n"
        "2) git 명령이었다면 그 경로가 저장소 안인지 먼저 확인하라(`ls -a <경로>`로 `.git` 확인, "
        "또는 `git -C <경로> rev-parse --show-toplevel`).\n"
        "3) 체인을 **한 단계씩 분리 실행**해 어느 명령이 128을 냈는지 좁혀라."
    )


def _bash_hint_signal(output: str) -> str:
    """종료 코드 null — 셸이 **시그널로** 죽었다(정상 종료가 아니라 kill을 당한 것)."""
    return (
        f"\n\n⚠ {_BASH_HINT_MARKER} 종료 코드가 null = 셸이 정상 종료하지 못하고 "
        "**시그널로 죽었다**(SIGKILL/SIGTERM). 흔한 원인은 명령 안의 `kill`/`pkill`이 "
        "**자기 자신(도구가 띄운 bash) 또는 그 프로세스 그룹까지** 죽인 것이다.\n"
        "1) `pkill -P $$` · `kill -- -$$` · 대상이 넓은 `pkill <이름>`을 쓰지 마라 — "
        "도구 셸과 사용자 PC의 무관한 프로세스까지 함께 죽는다.\n"
        "2) 백그라운드 작업은 띄울 때 **PID를 남겨라**: `nohup <명령> & pid=$!` → 정리는 "
        "`kill $pid` 하나로.\n"
        "3) PID를 놓쳤으면 `pgrep -f '<그 작업만 맞는 고유 패턴>'`으로 **범위를 좁혀 확인한 뒤** "
        "그 PID만 죽여라.\n"
        "4) stdout에 결과가 남아 있으면 그 내용은 유효하다 — 활용하되, 죽은 명령을 그대로 "
        "재시도하지는 마라.\n"
        "(메모리 부족(OOM Killer)으로 죽었을 수도 있다. 그 경우엔 처리 단위를 줄여라.)"
    )


# 판정 순서 = 등록 순서. 위에서 걸리면 아래는 보지 않는다(안내는 **하나만** 붙인다).
# ⚠ 타임아웃을 127보다 먼저 본다 — 타임아웃 본문에는 잘린 명령이 실려 `command not found`가
#   우연히 섞일 수 있는데, 이 결과의 원인은 타임아웃이기 때문이다.
_BASH_HINTS: tuple[tuple[tuple[str, ...], Any], ...] = (
    (("명령 타임아웃", "timed out", "timeout exceeded"), _bash_hint_timeout),
    (("종료 코드: 127", "exit code 127", "command not found"), _bash_hint_127),
    (("종료 코드: 128", "exit code 128"), _bash_hint_128),
    (("종료 코드: null", "exit code null"), _bash_hint_signal),
)


def _maybe_bash_hint(output: str) -> str:
    """Bash 실패 본문을 보고 붙일 안내를 고른다. 해당 없으면 빈 문자열.

    ⚠ 호출부는 **bash 실패(success=False)일 때만** 부른다. 성공한 결과에 붙이면 정상 동작을
      실패처럼 읽히게 만든다.
    """
    text = output or ""
    if _BASH_HINT_MARKER in text:       # 이미 안내가 붙은 결과 — 중복 주입 금지
        return ""
    low = text.lower()
    for needles, build in _BASH_HINTS:
        if any(n.lower() in low for n in needles):
            return build(text)
    return ""


# ── 범위 인자 (ADR-0010) ──────────────────────────────────────────────────────
# 모델이 범위 인자를 줄 수 있게 되면서(`registry._READ_SCHEMA` 등) 상한이 함께 필요해졌다.
# 클라의 상한은 도구마다 다르고(`grep` 2000 · `glob` 50000) `read`의 `max_lines`에는 **아예 없다** —
# 모델이 큰 값을 넣으면 파일 전체가 올라와 컨텍스트 한도와 SDK stdout 프레임 상한을 차례로 건드린다.
_RANGE_INT_ARGS: dict[str, tuple[str, ...]] = {
    "read": ("start_line", "end_line", "max_lines"),
    "grep": ("max_matches",),
    "glob": ("limit",),
}


def _as_positive_int(value: Any) -> int | None:
    """모델이 준 값을 양의 정수로 읽는다. 읽을 수 없으면 None(그 인자는 버린다).

    로컬 모델은 숫자를 문자열(`"500"`)이나 실수(`500.0`)로 보내기도 한다. 그런 값을 그대로
    클라로 넘기면 클라의 `typeof === 'number'` 검사에 걸려 **조용히 기본값으로** 돈다.
    """
    if isinstance(value, bool):          # bool은 int의 하위형이다 — True를 1줄로 읽지 않는다
        return None
    try:
        number = int(float(value)) if isinstance(value, str) else int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number >= 1 else None


def _clamp_range_args(mcp_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """범위 인자를 정수로 정리하고 서버 상한(`config`)으로 줄인다. 새 dict를 돌려준다.

    - 읽을 수 없는 값(음수·문자·bool)은 **인자째 버린다** — 클라 기본값이 걸린다.
    - `read`는 `max_lines`를 **언제나 실어 보낸다**(bash `timeout`과 같은 패턴). 생략하면
      `config.READ_MAX_LINES`, 명시하면 그 값과 상한 중 작은 쪽. 한 번에 읽는 줄 수의 출처를
      서버 하나로 둔다.
    - `grep`·`glob`은 **명시했을 때만** 줄인다. 생략을 값으로 채우면 동작이 바뀐다
      (`glob`은 `limit`이 있으면 결과 전부를, 없으면 앞의 100개만 보여 준다).
    """
    names = _RANGE_INT_ARGS.get(mcp_name)
    if not names:
        return args
    out = dict(args)
    for name in names:
        if name not in out:
            continue
        number = _as_positive_int(out[name])
        if number is None:
            logger.info("범위 인자 무시 ← %s.%s=%r (양의 정수가 아님)", mcp_name, name, out[name])
            del out[name]
        else:
            out[name] = number
    caps = {"max_lines": config.READ_MAX_LINES, "max_matches": config.GREP_MAX_MATCHES,
            "limit": config.GLOB_MAX_LIMIT}
    for name in names:
        cap = caps.get(name)
        if cap is not None and name in out and out[name] > cap:
            logger.info("범위 인자 상한 적용 ← %s.%s %d → %d", mcp_name, name, out[name], cap)
            out[name] = cap
    if mcp_name == "read":
        out.setdefault("max_lines", config.READ_MAX_LINES)
        # 끝이 시작보다 앞이면 읽을 구간이 없다. 그대로 보내면 클라는 본문 없는 헤더
        # (`줄 900-800/…`)만 돌려준다 — 끝을 버리고 시작부터 읽게 한다. 실제로 읽힌 구간은
        # 결과 헤더에 그대로 나오므로 모델이 자기가 받은 것을 안다.
        if "start_line" in out and "end_line" in out and out["end_line"] < out["start_line"]:
            logger.info("범위 인자 무시 ← read.end_line=%d (start_line=%d보다 앞)",
                        out["end_line"], out["start_line"])
            del out["end_line"]
    return out


# `read` 결과 첫 줄 — **클라 tool-executor가 만드는 형태**다(`read()`의 `header`):
#   `📄 <경로> (줄 1-500/3000)`                       ≤5MB — 전체 줄 수를 안다
#   `📄 <경로> (줄 1-500, 대용량 ~12.3MB — …)`         >5MB — 전체 줄 수를 모른다
# ⚠ 클라가 이 포맷을 바꾸면 **같은 커밋에서** 여기도 고칠 것 — 어긋나면 안내가 조용히 사라진다
#   (`_BASH_HINTS`의 시그니처와 같은 처지다).
_READ_RANGE = re.compile(r"\(줄 (\d+)-(\d+)/(\d+)\)")
_READ_RANGE_LARGE = re.compile(r"\(줄 (\d+)-(\d+), 대용량")


def _read_continuation_hint(output: str) -> str:
    """`read`가 파일의 **일부만** 돌려줬을 때 이어 읽는 법을 결과에 덧붙인다. 아니면 빈 문자열.

    시스템 프롬프트에도 같은 지침이 있지만 턴 시작에 한 번 읽힐 뿐이고, 서브에이전트가 그것을
    받는지는 확인하지 못했다(§11 미검증). 도구 결과는 누가 불렀든 잘린 바로 그 순간에 읽힌다(`deepassist/tools/CLAUDE.md`
    "안내는 주입하되 판정은 뒤집지 않는다").
    ⚠ 헤더가 **첫 줄**에 있을 때만 본다 — 파일 본문에 같은 문구가 있어도 걸리지 않게.
    """
    first = (output or "").split("\n", 1)[0]
    m = _READ_RANGE.search(first)
    if m:
        start, end, total = (int(g) for g in m.groups())
        if end >= total or end < start:       # 다 읽었거나, 읽힌 구간이 없다(뒤집힌 구간)
            return ""
        if total - end == 1:
            # 클라는 줄 수를 `split('\n')`으로 센다 — 개행으로 끝나는 파일은 **끝에 빈 줄 하나가
            # 더 세어진다.** 정확히 500줄인 파일이 `(줄 1-500/501)`로 오는 이유다(실측 2026-09-27).
            # 남은 1줄이 진짜 내용인지는 서버가 알 수 없으므로 사실대로만 말한다.
            return (
                f"\n\n⚠ {_BASH_HINT_MARKER} 이 결과는 전체 {total}줄 중 {start}-{end}줄이다. "
                f"남은 것은 마지막 1줄뿐이고, 파일이 개행으로 끝나면 그 줄은 비어 있다. "
                f"꼭 확인해야 할 때만 `start_line={end + 1}`로 읽어라."
            )
        head = (f"이 결과는 전체 {total}줄 중 {start}-{end}줄이다. "
                f"아직 {total - end}줄을 읽지 않았다.")
    else:
        m = _READ_RANGE_LARGE.search(first)
        if not m:
            return ""
        end = int(m.group(2))
        head = (f"이 결과는 큰 파일의 {m.group(1)}-{end}줄이다. 뒤에 내용이 더 있을 수 있다"
                "(전체 줄 수는 알 수 없다).")
    return (
        f"\n\n⚠ {_BASH_HINT_MARKER} {head}\n"
        f"- 이어 읽으려면 같은 file_path에 `start_line={end + 1}`을 주어 다시 read하라.\n"
        "- 찾는 것이 정해져 있으면 나머지를 전부 읽지 말고, grep으로 줄 번호를 찾아 그 주변만"
        "(`start_line`/`end_line`) 읽어라 — 읽은 내용은 전부 컨텍스트에 쌓인다.\n"
        "- 읽지 않은 부분의 내용을 추측해 답하지 마라."
    )


async def _delegate(session: Session, mcp_name: str, args: dict[str, Any]) -> dict:
    """위임 공통 처리 — tool_request 전송 → tool_result 대기 → 부수효과 반영."""
    client_tool = config.CLIENT_TOOL_NAME.get(mcp_name, mcp_name)
    args = _normalize_path_args(args)      # 백슬래시 경로 → 슬래시 (Windows 방어)
    args = _clamp_range_args(mcp_name, args)   # 범위 인자 정리 + 서버 상한(ADR-0010)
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
            spool_call = await _emit_tool_start(session, "Read", {"file_path": spool})
            return await _read_server_spool(session, spool, spool_call)
    logger.info("도구 위임 → %s %s", client_tool, {k: args[k] for k in ("file_path", "path") if k in args})
    # 도구별 "{tool} 실행" status_update는 보내지 않는다 — 확장이 이 메시지를 Output 채널에
    # 매번 logger.log 하고 채팅에도 라인으로 렌더해 중복 출력됐다. 도구 호출 기록은
    # 아래 tool_call_update가 이미 담당한다.
    # 시작 통지 — 왕복 **직전**에 보낸다(설계안 D1). 이 지점이 "도구가 돌기 시작했다"는
    # 사실을 아는 가장 이른 곳이면서, 아래 종료 통지와 같은 함수 안이라 짝이 어긋나지 않는다.
    call_id = await _emit_tool_start(session, client_tool, args)
    try:
        result = await session.bridge.request(
            MT.TOOL_REQUEST,
            {"tool_name": client_tool, "arguments": args},
            timeout=config.TOOL_TIMEOUT,
            max_timeout=config.TOOL_MAX_TIMEOUT,   # heartbeat 무한 연장 방어(절대 상한)
        )
    except (TimeoutError, ConnectionError) as e:
        logger.warning("도구 위임 실패 ← %s: %s", client_tool, e)
        msg = f"도구 위임 실패: {e}"
        await _emit_tool_end(session, call_id, client_tool, args, ok=False, preview=f"❌ {msg}")
        return _text(msg, is_error=True)
    except asyncio.CancelledError:
        # SDK 제너레이터 종료(aclose)·stop 요청으로 이 handler가 취소된 경우. **삼키지 않고
        # 재전파**해야 취소 semantics가 보존된다(ws-transport 교훈). 클라 통지(tool_cancel)와
        # 지각 결과 흡수는 bridge/handler가 담당하므로 여기선 원인만 남긴다.
        logger.warning("도구 위임 취소 ← %s (턴 종료/중지로 handler 취소) %s",
                       client_tool, {k: args[k] for k in ("file_path", "path") if k in args})
        # 카드를 pending으로 남기지 않는다. ⚠ 여기서 await를 쓰면 통지가 나가지 못한다.
        _emit_tool_end_cancelled(session, call_id, client_tool, args,
                                 preview="⏹ 중지되었습니다(도구 실행 취소).")
        raise

    session.turn_tool_calls += 1        # 턴 활동 계수(진단) — finish_turn 요약에 쓰인다
    output = result.get("output", "") or ""
    success = result.get("success", True)
    # glob 결과 경로는 Windows에서 백슬래시(path.join native)로 온다 → 모델이 그대로 read에
    # 넘기면 JSON 이스케이프 손상 재발. glob 출력은 순수 경로 목록이므로 슬래시로 정규화.
    if mcp_name == "glob" and "\\" in output:
        output = output.replace("\\", "/")
    # ⚠ 크기를 함께 남긴다 — 도구 결과는 CLI stdout 프레임으로 되돌아오고, 그 프레임이
    #   SDK 누적 상한을 넘으면 턴 전체가 죽는다(2026-09-03). 예외에는 "어느 도구였나"가
    #   실려 오지 않으므로, 이 줄이 사후에 용의자를 지목하는 유일한 근거다.
    logger.info("도구 완료 ← %s (success=%s, 출력 %d자)", client_tool, success, len(output))
    # 실패 시 원인 진단용 — 클라 tool-executor가 돌려준 에러 본문을 서버 로그에 노출.
    # (평시엔 success/실패 플래그만 남아 "폴더 리뷰 Read 실패" 같은 근본 원인을 못 봤다.)
    if not success:
        logger.warning("도구 실패 상세 ← %s %s: %s",
                       client_tool,
                       {k: args[k] for k in ("file_path", "path", "pattern") if k in args},
                       output[:500] or "(빈 응답)")
        # 같은 경로를 반복해서 두드리는 중이면 결과에 안내를 덧붙인다(위 _track_missing_path).
        output += _track_missing_path(session, mcp_name, args, output)
        if mcp_name == "bash":
            # 실패 유형(127·타임아웃·128·시그널)별 즉시 안내. 성공/실패 판정은 바꾸지 않는다.
            hint = _maybe_bash_hint(output)
            if hint:
                logger.info("Bash 실패 안내 주입 ← %s (%s)", client_tool, output[:80].replace("\n", " "))
                output += hint
    elif mcp_name == "read":
        # 파일의 일부만 읽혔으면 이어 읽는 법을 그 자리에 붙인다. 성공/실패 판정은 바꾸지 않는다.
        output += _read_continuation_hint(output)
    # 부수효과 누적 + 수정 파일 diff 즉시 발송 (지각 결과 흡수와 같은 경로 — session이 SSOT)
    await session.apply_side_effects(result.get("side_effects") or {}, op=client_tool)

    await _emit_tool_end(session, call_id, client_tool, args,
                         ok=bool(success), preview=output,
                         duration=result.get("duration", 0.0))
    # 안내 문구까지 덧붙인 **최종** 길이로 관측한다 — SDK로 나가는 것이 이 문자열이다.
    note_tool_output_size(client_tool, len(output),
                          str({k: args[k] for k in ("file_path", "path", "pattern") if k in args}))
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
