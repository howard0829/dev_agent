"""위임형 SDK MCP 도구 (§5.2).

내장 워크스페이스 도구를 대체한다. 각 handler는 세션 bridge를 통해 클라이언트에
tool_request를 위임하고 tool_result를 기다린 뒤 결과를 SDK 루프로 반환한다.
서버 FS가 아니라 사용자 워크스페이스에서 실제 실행이 일어난다.

**이미지 결과**(`docs/design/image-input.html` D5 · D6 · D13). 확장의 `read`는 이미지 파일이면 `tool_result`에 `image`
필드(`media_type` · base64 `data` · `bytes` · `width?` · `height?`)를 더하고 `output`에는 사람이 읽는 헤더 한 줄만 둔다.
`_image_block`이 그것을 검사해 MCP 이미지 블록(`{"type": "image", "data", "mimeType"}`)으로 바꾸고, SDK가 그대로 CLI에
넘긴다. 이 턴의 모델이 `config.VISION_MODELS`에 없으면 이미지를 넘기지 않고 그 사실을 `output`에 덧붙인다 — `success`는
클라 값 그대로다. 서버는 이미지를 디코드하지 않는다(base64 앞부분만 풀어 형식을 본다 — 공유 이벤트 루프 비용).
⚠ 검증(§11): CLI는 MCP 이미지를 긴 변 2000px로 줄이고 큰 이미지는 JPEG로 다시 인코딩하며, 틀린 `media_type`을 실제 형식으로
  고치고, 이미지 뒤에 `[Image: source: <서버의 tool-results 경로>]` 한 줄을 붙여 원본을 그 경로에 저장한다(CLI 2.1.309 ·
  `tools/harness/image_phase0.py`). 모델이 그 경로를 다시 읽으면 `_read_server_spool`이 텍스트가 아니라 이미지로 돌려준다(D13).
"""

from __future__ import annotations

import asyncio
import json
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
# 이미지 형식 판별 — 매직 바이트(설계 D2). 클라 `src/util/image-sniff.ts`와 같은 규칙이다(이쪽은 서버 이중 확인용).
_IMAGE_MAGIC = ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"),
                (b"GIF87a", "image/gif"), (b"GIF89a", "image/gif"))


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
    real = os.path.realpath(path)
    try:
        rel = os.path.relpath(real, os.path.realpath(projects))
    except ValueError:
        return None
    parts = rel.split(os.sep)
    if len(parts) < 4 or parts[0] == ".." or parts[2] != _SPOOL_DIR_NAME:
        return None
    sid = parts[1]
    if sid not in session.sdk_session_ids:
        logger.warning("⚠ 서버 스풀 접근 거부 — 이 세션이 소유하지 않은 SDK 세션 id: %s (%s)",
                       sid, real)
        return None
    return real


def _sniff_image(head: bytes) -> str | None:
    """파일 앞부분 → 이미지 형식(`config.IMAGE_MEDIA_TYPES` 중 하나). 이미지가 아니면 None."""
    for magic, media_type in _IMAGE_MAGIC:
        if head.startswith(magic):
            return media_type
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return None


def _image_block(session: Session, image: Any) -> tuple[dict | None, str]:
    """클라가 보낸 `image` 필드 → (MCP 이미지 블록 | None, 모델에게 덧붙일 안내).

    순서: 모양 → 형식 → 크기 → 이 턴의 모델. 버리는 경우에는 이유를 안내로 돌려준다. 매직 바이트와 `media_type`이 어긋나면
    버리지 않고 매직 바이트의 형식으로 고쳐 넘긴다(설계 D6 개정 2 — CLI도 실제 형식으로 고친다).
    """
    if not isinstance(image, dict) or not isinstance(image.get("data"), str) or not image["data"]:
        logger.warning("이미지 결과의 형태가 어긋났다 — 이미지를 넘기지 않는다: %s", type(image).__name__)
        return None, "\n\n(이미지 데이터를 해석하지 못해 이미지를 전달하지 않았다.)"
    data = image["data"]
    if len(data) > (config.IMAGE_MAX_BYTES * 4 + 2) // 3 + 4:
        logger.warning("이미지가 서버 상한을 넘는다 — base64 %d자 (상한 원본 %d바이트)", len(data), config.IMAGE_MAX_BYTES)
        return None, f"\n\n(이미지가 상한 {config.IMAGE_MAX_BYTES // 1024}KB를 넘어 전달하지 않았다.)"
    import base64
    import binascii
    try:
        head = base64.b64decode(data[:24], validate=True)
    except (binascii.Error, ValueError):
        logger.warning("이미지 base64가 깨졌다 — 이미지를 넘기지 않는다")
        return None, "\n\n(이미지 데이터가 깨져 이미지를 전달하지 않았다.)"
    sniffed = _sniff_image(head)
    if sniffed is None:
        logger.warning("이미지 형식을 알아보지 못했다(선언 %s) — 이미지를 넘기지 않는다", image.get("media_type"))
        return None, "\n\n(지원하지 않는 이미지 형식이라 이미지를 전달하지 않았다 — PNG·JPEG·GIF·WebP만 볼 수 있다.)"
    if sniffed != image.get("media_type"):
        logger.info("이미지 형식 정정 — 선언 %s → 실제 %s", image.get("media_type"), sniffed)
    if not config.vision_allowed(session.turn_model):
        logger.warning("이 턴의 모델 %r은 이미지 입력 목록(DEEPASSIST_VISION_MODELS)에 없다 — 이미지를 넘기지 않는다",
                       session.turn_model)
        return None, ("\n\n(지금 모델은 이미지를 볼 수 없어 이미지를 전달하지 않았다 — 파일이 이미지라는 것만 안다. "
                      "사용자에게 이미지를 볼 수 있는 모델로 바꾸라고 알려라.)")
    session.turn_images += 1
    session.conversation_images += 1
    session.turn_image_bytes += _b64_bytes(data)
    return {"type": "image", "data": data, "mimeType": sniffed}, ""


def _b64_bytes(data: str) -> int:
    """base64 문자열이 담은 바이트 수(패딩 제외) — 디코드하지 않고 센다."""
    return len(data) * 3 // 4 - (len(data) - len(data.rstrip("=")))


def _read_spool_image(real_path: str) -> tuple[str, bytes] | None:
    """스풀 파일이 이미지면 (형식, 바이트) — 상한을 넘으면 바이트 없이. 이미지가 아니면 None. **동기 IO — to_thread로만.**"""
    with open(real_path, "rb") as f:
        head = f.read(16)
        media_type = _sniff_image(head)
        if media_type is None:
            return None
        if os.fstat(f.fileno()).st_size > config.IMAGE_MAX_BYTES:
            return media_type, b""
        return media_type, head + f.read()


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
        spooled_image = await asyncio.to_thread(_read_spool_image, real_path)
        if spooled_image is not None:
            return await _spool_image_result(session, real_path, call_id, *spooled_image)
        text, truncated = await asyncio.to_thread(_read_spool_file, real_path)
    except FileNotFoundError:
        logger.warning("서버 스풀 파일 없음: %s", real_path)
        msg = (f"❌ 파일을 찾을 수 없습니다(서버 스풀): {real_path}\n"
               "이 스풀은 더 이상 없다(연결이 바뀌면 회수된다) — 같은 경로를 다시 읽지 말고, "
               "원래 도구(read·grep·bash 등)를 다시 실행해 내용을 다시 얻어라.")
        await _emit_tool_end(session, call_id, "Read", args, ok=False, preview=msg)
        return _text(msg, is_error=True)
    except OSError as e:
        logger.warning("서버 스풀 읽기 실패: %s (%s)", real_path, e)
        msg = f"❌ 서버 스풀 읽기 실패: {e}"
        await _emit_tool_end(session, call_id, "Read", args, ok=False, preview=msg)
        return _text(msg, is_error=True)

    session.turn_tool_calls += 1
    note = f"\n\n… (본문이 길어 {_SPOOL_MAX_CHARS}자에서 잘림)" if truncated else ""
    output = text + note
    logger.info("도구 완료 ← Read (서버 스풀 직접 읽기, %d자%s)", len(text), " · 잘림" if truncated else "")
    note_tool_output_size("Read(스풀)", len(output), real_path)
    await _emit_tool_end(session, call_id, "Read", args, ok=True, preview=output)
    return _text(output)


async def _spool_image_result(session: Session, real_path: str, call_id: str, media_type: str, raw: bytes) -> dict:
    """서버 스풀의 이미지(CLI가 저장한 원본)를 텍스트로 읽지 않는다(설계 D13).

    CLI는 MCP 결과의 이미지 뒤에 `[Image: source: <이 경로>]`를 붙여 모델에 보낸다. 모델이 그 경로를 다시 읽으면 종전에는
    원본 JPEG를 UTF-8로 읽어 깨진 문자 20만 자를 컨텍스트에 넣었다(2MB JPEG 실측 · U+FFFD 45%). 이미지를 넘길 수 있으면
    이미지로, 아니면 "이미 받은 이미지다" 안내로 돌려준다.
    """
    import base64
    args = {"file_path": real_path}
    header = f"🖼 {real_path} (이미지 {media_type} · 서버 스풀 — 이 대화에서 이미 받은 이미지의 원본)"
    block = None
    note = ""
    if not raw:
        note = f"\n\n(이미지가 상한 {config.IMAGE_MAX_BYTES // 1024}KB를 넘어 다시 전달하지 않았다.)"
    else:
        block, note = _image_block(session, {"media_type": media_type, "data": base64.b64encode(raw).decode()})
    if block is None:
        note += "\n이 이미지는 이 대화에서 이미 받은 것이다 — 같은 경로를 다시 읽지 말고 앞서 본 이미지로 답하라."
    output = header + note
    session.turn_tool_calls += 1
    logger.info("도구 완료 ← Read (서버 스풀 이미지 %s · %d바이트 · %s)", media_type, len(raw),
                "이미지로 전달" if block else "안내만")
    note_tool_output_size("Read(스풀 이미지)", len(output), real_path)
    await _emit_tool_end(session, call_id, "Read", args, ok=True, preview=output)
    if block is None:
        return _text(output)
    return {"content": [{"type": "text", "text": output}, block], "is_error": False}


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
    if _BASH_HINT_MARKER in text:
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


# ── 내장 도구 인자명 별칭 ─────────────────────────────────────────────────────
# 실측(2026-10-05): 모델이 Claude Code **내장 Read의 인자명** `offset`/`limit`으로 위임 read를
# 불렀다. 스키마에 없는 인자인데 MCP 입력 검증은 `additionalProperties`를 막지 않아 그대로
# 통과했고(실제 SDK 0.1.50 + mcp 1.26으로 재현), 서버의 `_clamp_range_args`도 클라
# `tool-executor.read()`도 그 이름을 몰라 **매번 1~500줄**을 돌려줬다. 오류도 로그도 없었다 —
# 위임 로그는 `file_path`만 찍었다. 모델은 내장 도구의 인자명으로 학습돼 있으므로 "선언된 이름만
# 쓰라"는 지침은 지켜지지 않는다. 같은 뜻의 이름은 여기서 **정식 이름으로 접는다.**
#
# 의미 보존 확인:
#   read.offset  — 내장 Read의 "읽기 시작할 줄 번호"(1 기준, 0은 1로 취급) == start_line.
#                  0은 `_as_positive_int`가 버려 처음부터 읽는다 — 내장 동작과 같다.
#   read.limit   — 내장 Read의 "읽을 줄 수" == max_lines(서버 상한은 그대로 적용).
#   grep.glob    — 내장 Grep의 파일 필터 glob == include.
#   grep.head_limit — 내장 Grep의 결과 상한 == max_matches.
# ⚠ 뜻이 **같을 때만** 등재한다. 내장 Grep의 `-i`(대소문자 무시)·`output_mode`·`-A/-B/-C`는
#   클라 grep에 대응이 없어 접을 곳이 없다 — `_drop_unknown_args`가 버리고 **결과에 알린다**
#   (조용히 버리면 모델은 "대소문자 무시로 검색했는데 없다"고 믿는다).
_BUILTIN_ARG_ALIASES: dict[str, dict[str, str]] = {
    "read": {"offset": "start_line", "limit": "max_lines"},
    "grep": {"glob": "include", "head_limit": "max_matches"},
}

# 버려도 모델에게 알릴 필요가 없는 인자 — 내장 Bash의 `description`(UI 표시용 설명)처럼
# 실행 의미가 없는 것. 그 밖의 미선언 인자는 의미 손실일 수 있어 결과에 알린다.
_SILENT_EXTRA_ARGS: frozenset[str] = frozenset({"description"})

# 스키마에 선언돼 있지 않지만 **클라 tool-executor가 받는** 인자 — 버리면 안 된다(종전엔 그대로
# 클라에 닿아 동작했다 — 여기서 빠지면 **조용한 회귀**다. 출처는 `tool-executor.ts`의 각 handler
# 시그니처·`args.*` 읽기; 클라에 인자를 추가하면 여기도 같은 커밋에서).
#   bash.timeout       — 서버가 매 요청에 실어 보내고(`_delegate`), 모델이 명시한 값은 존중한다
#                        (`tests/test_missing_path_tracking.py::test_bash_keeps_explicit_timeout`).
#                        ⚠ 미확인 위험: 내장 Bash의 `timeout`은 **밀리초**다. 모델이 그 단위로 보내면
#                        클라가 1800초로 clamp한다. 실측 전이라 바꾸지 않는다 — 로그의 `timeout` 값으로
#                        관측되면 그때 단위를 정한다.
#   edit.replace_all   — 내장 Edit과 같은 뜻, 클라 `edit()`이 `args.replace_all`로 전체 치환한다.
#   web_search.max_results — 클라 `webSearch()`가 1~20으로 clamp해 쓴다(ADR-0010 "아직 선언하지 않았다").
_CLIENT_EXTRA_ARGS: dict[str, frozenset[str]] = {
    "bash": frozenset({"timeout"}),
    "edit": frozenset({"replace_all"}),
    "web_search": frozenset({"max_results"}),
}


def _short(value: Any, limit: int = 80) -> str:
    """로그용 값 요약. 모델이 엉뚱한 이름으로 큰 본문을 보내면(`write`의 `text=<10KB>`) 그 값을
    `%r`로 통째 찍는 한 줄이 로그를 밀어낸다 — 길면 자른다."""
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + f"…(+{len(text) - limit}자)"


def _declared_args(mcp_name: str) -> frozenset[str]:
    """레지스트리 스키마가 선언한 인자 이름. 단순 dict(`{"command": str}`)와 JSON Schema 모두."""
    spec = next((t for t in registry.DELEGATED if t.mcp_name == mcp_name), None)
    if spec is None:
        return frozenset()
    params = spec.params
    return frozenset(params.get("properties", params).keys())


def _fold_builtin_aliases(mcp_name: str, args: dict[str, Any]) -> dict[str, Any]:
    """내장 도구 인자명을 정식 이름으로 접는다. 새 dict를 돌려준다.

    정식 이름이 **함께** 왔으면 그쪽이 이긴다(별칭은 버린다) — 둘이 다를 때 어느 쪽이 모델의
    의도인지 알 수 없고, 선언된 이름이 더 신뢰할 수 있다.
    """
    aliases = _BUILTIN_ARG_ALIASES.get(mcp_name)
    if not aliases:
        return args
    out = dict(args)
    for alias, canonical in aliases.items():
        if alias not in out:
            continue
        value = out.pop(alias)
        if canonical in out:
            logger.info("내장 인자명 무시 ← %s.%s=%s (정식 인자 %s가 함께 옴)",
                        mcp_name, alias, _short(value), canonical)
            continue
        logger.info("내장 인자명 접음 ← %s.%s=%s → %s", mcp_name, alias, _short(value), canonical)
        out[canonical] = value
    return out


def _drop_unknown_args(mcp_name: str, args: dict[str, Any],
                       seen: set[str] | None = None) -> tuple[dict[str, Any], list[str]]:
    """스키마에 없는 인자를 버리고 (새 dict, 알려야 할 인자 이름들)을 돌려준다.

    클라 tool-executor는 모르는 인자를 어차피 무시한다 — 여기서 버리는 것은 동작을 바꾸지
    않고 **보이게** 만들 뿐이다: 서버 로그에 남고, `_SILENT_EXTRA_ARGS`가 아니면 호출부가
    결과 본문에 "이 인자는 무시됐다"를 덧붙여 모델이 의미 손실을 안다.
    스키마엔 없지만 클라가 받는 인자(`_CLIENT_EXTRA_ARGS`)는 그대로 둔다.

    로그 수위: 같은 (도구, 인자)는 **세션당 첫 번째만 WARNING**, 이후는 INFO(`seen`이 그 기억 —
    `Session.seen_unknown_args`, 연결 단위). 모델이 습관적으로 `output_mode`를 실어 보내면 사용자마다
    grep 호출 수만큼 같은 줄이 찍힌다 — 한 번은 보여야 하고(기본 로그 레벨이 WARNING이다), 반복은
    소음이다(`ws/access_log.py`의 억제와 같은 이유).
    """
    declared = _declared_args(mcp_name)
    if not declared:
        return args, []
    declared = declared | _CLIENT_EXTRA_ARGS.get(mcp_name, frozenset())
    out = dict(args)
    noisy: list[str] = []
    for name in list(out):
        if name in declared:
            continue
        value = out.pop(name)
        if name in _SILENT_EXTRA_ARGS:
            logger.info("미선언 인자 버림 ← %s.%s=%s", mcp_name, name, _short(value))
            continue
        key = f"{mcp_name}.{name}"
        first = seen is None or key not in seen
        if seen is not None:
            seen.add(key)
        (logger.warning if first else logger.info)(
            "⚠ 미선언 인자 버림 ← %s.%s=%s — 클라 도구에 대응 인자가 없다(의미 손실 가능)%s",
            mcp_name, name, _short(value), "" if first else " · 이 세션에서 반복")
        noisy.append(name)
    return out, noisy


def _unknown_args_hint(mcp_name: str, dropped: list[str]) -> str:
    """버린 미선언 인자를 모델에게 알리는 문구. 받는 인자 목록을 함께 준다 — 다음 수가 되게."""
    if not dropped:
        return ""
    accepted = ", ".join(sorted(_declared_args(mcp_name)))
    note = ""
    if mcp_name == "grep" and "-i" in dropped:
        note = (" 이 grep은 **대소문자를 구분한다** — 무시하려면 패턴에서 `[Ff]oo`처럼 "
                "직접 표현하라.")
    return (
        f"\n\n⚠ {_BASH_HINT_MARKER} 이 도구에 없는 인자를 무시했다: {', '.join(dropped)}. "
        f"결과는 그 인자 **없이** 실행된 것이다.{note}\n"
        f"이 도구가 받는 인자: {accepted}."
    )


def _as_positive_int(value: Any) -> int | None:
    """모델이 준 값을 양의 정수로 읽는다. 읽을 수 없으면 None(그 인자는 버린다).

    로컬 모델은 숫자를 문자열(`"500"`)이나 실수(`500.0`)로 보내기도 한다. 그런 값을 그대로
    클라로 넘기면 클라의 `typeof === 'number'` 검사에 걸려 **조용히 기본값으로** 돈다.
    """
    if isinstance(value, bool):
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
        if end >= total or end < start:
            return ""
        if total - end == 1:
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


# ── 같은 검색 반복 · 빈 검색 연속 감지 ───────────────────────────────────────
# 실사용 신고(2026-10-05): 모델이 grep을 패턴만 조금씩 바꾸며(또는 같은 인자로) 거듭 부르다 턴이
# 중단됐다. 서버에는 이를 보는 장치가 없었다 — 반복 감지는 "없는 경로"(`_track_missing_path`)와
# Bash 실패 유형(`_maybe_bash_hint`)뿐이고, grep은 결과가 0건이어도 `success=True`라 아무 안내도
# 붙지 않았다. 성공한 grep은 pattern조차 로그에 남지 않아(`_LOG_KEYS` 참조) 사후에 무엇을 반복
# 했는지도 볼 수 없었다. 같은 근거로(도구 결과는 그 순간에 읽힌다) 결과 본문에 안내를 붙인다.
# ⚠ 턴을 끊지 않는다 — 판단은 모델 몫이고, 끊으면 그것이 또 하나의 "조용한 중단"이 된다.
_SEARCH_TOOLS: frozenset[str] = frozenset({"grep", "glob"})
# 워크스페이스를 바꿀 수 있는 도구 — 이 뒤의 같은 검색은 **반복이 아니다**(결과가 달라질 수 있다).
_MUTATING_TOOLS: frozenset[str] = frozenset({"write", "edit", "bash"})
# 서버가 채워 넣는 인자 — 동일 호출 판정에서 뺀다(모델이 보낸 것이 아니다).
_SERVER_OWNED_ARGS: frozenset[str] = frozenset({"max_lines", "timeout"})
# 몇 번째 **동일 호출**부터 안내할 것인가. 2회째 = 첫 반복.
_REPEAT_CALL_THRESHOLD = 2
# 결과 없는 검색이 **연속** 몇 회면 안내할 것인가. 2~3회의 빈 검색은 정상적인 탐색이다.
_EMPTY_SEARCH_THRESHOLD = 3
# ⚠ 클라 tool-executor가 실제로 만드는 문구다(`grep()`·`globFiles()`의 0건 반환). 클라 포맷을
#   바꾸면 **같은 커밋에서** 여기도 고칠 것 — 어긋나면 빈 검색 감지가 조용히 사라진다.
_EMPTY_SEARCH_HINTS = ("일치하는 결과가 없습니다", "일치하는 파일이 없습니다")


def _call_key(mcp_name: str, args: dict[str, Any]) -> str:
    """동일 호출 판정 키 — 도구명 + 모델이 보낸 인자(정렬·정규화 뒤). 별칭은 이미 접혀 있다."""
    sent = {k: v for k, v in args.items() if k not in _SERVER_OWNED_ARGS}
    return f"{mcp_name}:{json.dumps(sent, sort_keys=True, ensure_ascii=False, default=str)}"


def _looks_like_empty_search(output: str) -> bool:
    first = (output or "").split("\n", 1)[0]
    return any(h in first for h in _EMPTY_SEARCH_HINTS)


def _track_search_repeat(session: Session, mcp_name: str, args: dict[str, Any],
                         output: str) -> str:
    """성공한 검색(grep/glob)의 반복·빈 결과 연속을 세고, 임계를 넘으면 안내 문구를 돌려준다.

    안내는 **하나만** 붙인다 — 동일 호출 반복이 더 구체적이므로 먼저 본다.
    """
    key = _call_key(mcp_name, args)
    repeats = session.turn_repeat_calls.get(key, 0) + 1
    session.turn_repeat_calls[key] = repeats
    empty = _looks_like_empty_search(output)
    session.turn_empty_searches = session.turn_empty_searches + 1 if empty else 0
    shown = {k: args[k] for k in ("pattern", "include", "path") if k in args}

    if repeats >= _REPEAT_CALL_THRESHOLD:
        logger.warning("⚠ 동일 검색 반복 %d회 — %s %s. 결과에 반복 중단 안내를 주입한다.",
                       repeats, mcp_name, shown)
        what = "비어 있다" if empty else "위에 있다"
        return (
            f"\n\n⚠ {_BASH_HINT_MARKER} 이번 턴에 **같은 인자의 검색이 {repeats}번째**다"
            f"(병렬 서브에이전트의 호출을 포함한다). 그 사이 파일을 바꾸지 않았으므로 결과는 같다 — "
            f"지금 받은 이 결과가 그것이다({what}). **같은 호출을 다시 하지 마라.**\n"
            "1) 결과가 비었으면 패턴을 바꾸지 말고 **전제를 바꿔라**: 그 이름이 정말 있는지 "
            "glob으로 파일부터 찾거나, 더 짧은 부분 문자열로 한 번만 검색하라.\n"
            "2) 결과가 있었으면 그것으로 다음 단계(read·edit·답변)로 넘어가라.\n"
            "3) 찾는 것이 없다는 결론에 이르렀으면 그 사실을 사용자에게 알려라 — 더 두드리는 것은 "
            "답이 아니다."
        )
    if empty and session.turn_empty_searches >= _EMPTY_SEARCH_THRESHOLD:
        logger.warning("⚠ 빈 검색 연속 %d회 — %s %s. 결과에 탐색 전환 안내를 주입한다.",
                       session.turn_empty_searches, mcp_name, shown)
        return (
            f"\n\n⚠ {_BASH_HINT_MARKER} 결과 없는 검색이 **연속 {session.turn_empty_searches}회**다. "
            "패턴을 조금씩 바꿔 계속 두드리지 마라.\n"
            "1) 이 grep은 **대소문자를 구분**하고 정규식이다 — 괄호·점·대괄호는 이스케이프해야 "
            "글자 그대로 맞는다. 가장 짧은 확실한 부분 문자열로 **한 번만** 더 검색하라.\n"
            "2) 대상 파일이 있는지부터 확인하라: mcp__deepassist__glob(pattern=\"**/<이름 일부>*\").\n"
            "3) 그래도 없으면 **존재하지 않는다는 것이 결론**이다 — 추측으로 채우지 말고 사용자에게 "
            "알리고 필요한 정보를 물어라."
        )
    return ""


def _forget_searches_after_mutation(session: Session, mcp_name: str) -> None:
    """워크스페이스를 바꿀 수 있는 도구(`_MUTATING_TOOLS`)가 **나간 뒤**에는 검색 계수를 비운다.

    결과를 받았는가와 무관하다 — 위임이 타임아웃·연결 오류로 끝나도 명령은 클라에서 이미 돌았을 수
    있다. 받은 경우에만 비우면 그 뒤의 같은 검색에 "그 사이 파일을 바꾸지 않았으므로 결과는 같다"는
    거짓 안내가 붙는다(`tests/test_search_repeat_tracking.py`).
    """
    if mcp_name in _MUTATING_TOOLS:
        session.turn_repeat_calls.clear()
        session.turn_empty_searches = 0


# 위임 로그에 남길 인자 — 경로만 찍던 시절엔 grep/glob이 **무엇을** 검색했는지, read가 **어느
# 구간**을 요청했는지 사후에 볼 수 없었다(2026-10-05 신고 두 건 모두 로그로는 보이지 않았다).
_LOG_KEYS = ("file_path", "path", "pattern", "include", "start_line", "end_line")


def _log_args(args: dict[str, Any]) -> dict[str, Any]:
    return {k: args[k] for k in _LOG_KEYS if k in args}


async def _delegate(session: Session, mcp_name: str, args: dict[str, Any]) -> dict:
    """위임 공통 처리 — tool_request 전송 → tool_result 대기 → 부수효과 반영."""
    client_tool = config.CLIENT_TOOL_NAME.get(mcp_name, mcp_name)
    args = _normalize_path_args(args)
    args = _fold_builtin_aliases(mcp_name, args)
    args, dropped_args = _drop_unknown_args(mcp_name, args, session.seen_unknown_args)
    args = _clamp_range_args(mcp_name, args)
    if mcp_name == "bash" and not args.get("timeout"):
        args["timeout"] = int(config.TOOL_TIMEOUT)
    if session.turn_done:
        logger.warning("⚠ 턴 종료 후 위임 도구 호출 차단 — %s %s "
                       "(SDK가 aclose 후에도 살아있음, §11)", client_tool, _log_args(args))
        return _text("턴이 이미 종료되었습니다. 이 요청은 실행되지 않았습니다 "
                     "(사용자에게 전달되지 않는 작업).", is_error=True)
    if mcp_name == "read":
        spool = _is_server_spool_path(args.get("file_path"), session)
        if spool:
            logger.info("도구 위임 우회 → Read (서버 스풀): %s", spool)
            spool_call = await _emit_tool_start(session, "Read", {"file_path": spool})
            return await _read_server_spool(session, spool, spool_call)
    logger.info("도구 위임 → %s %s", client_tool, _log_args(args))
    call_id = await _emit_tool_start(session, client_tool, args)
    try:
        result = await session.bridge.request(
            MT.TOOL_REQUEST,
            {"tool_name": client_tool, "arguments": args},
            timeout=config.TOOL_TIMEOUT,
            max_timeout=config.TOOL_MAX_TIMEOUT,
        )
    except (TimeoutError, ConnectionError) as e:
        logger.warning("도구 위임 실패 ← %s: %s", client_tool, e)
        _forget_searches_after_mutation(session, mcp_name)
        msg = f"도구 위임 실패: {e}"
        await _emit_tool_end(session, call_id, client_tool, args, ok=False, preview=f"❌ {msg}")
        return _text(msg, is_error=True)
    except asyncio.CancelledError:
        logger.warning("도구 위임 취소 ← %s (턴 종료/중지로 handler 취소) %s",
                       client_tool, _log_args(args))
        _emit_tool_end_cancelled(session, call_id, client_tool, args,
                                 preview="⏹ 중지되었습니다(도구 실행 취소).")
        raise

    session.turn_tool_calls += 1
    output = result.get("output", "") or ""
    success = result.get("success", True)
    if mcp_name == "glob" and "\\" in output:
        output = output.replace("\\", "/")
    logger.info("도구 완료 ← %s (success=%s, 출력 %d자)", client_tool, success, len(output))
    if not success:
        logger.warning("도구 실패 상세 ← %s %s: %s",
                       client_tool, _log_args(args), output[:500] or "(빈 응답)")
        output += _track_missing_path(session, mcp_name, args, output)
        if mcp_name == "bash":
            hint = _maybe_bash_hint(output)
            if hint:
                logger.info("Bash 실패 안내 주입 ← %s (%s)", client_tool, output[:80].replace("\n", " "))
                output += hint
    elif mcp_name == "read":
        output += _read_continuation_hint(output)
    image_block = None
    if mcp_name == "read" and success and result.get("image") is not None:
        image_block, image_note = _image_block(session, result.get("image"))
        output += image_note
    if mcp_name in _SEARCH_TOOLS and success:
        output += _track_search_repeat(session, mcp_name, args, output)
    _forget_searches_after_mutation(session, mcp_name)
    output += _unknown_args_hint(mcp_name, dropped_args)
    await session.apply_side_effects(result.get("side_effects") or {}, op=client_tool)

    await _emit_tool_end(session, call_id, client_tool, args,
                         ok=bool(success), preview=output,
                         duration=result.get("duration", 0.0))
    note_tool_output_size(client_tool, len(output),
                          str({k: args[k] for k in ("file_path", "path", "pattern") if k in args}))
    if image_block is not None:
        logger.info("이미지 전달 ← Read %s (%s · %d바이트)", _log_args(args), image_block["mimeType"],
                    _b64_bytes(image_block["data"]))
        return {"content": [{"type": "text", "text": output}, image_block], "is_error": False}
    return _text(output, is_error=not success)


def _make_delegated_tool(session: Session, spec: registry.DelegatedTool):
    """레지스트리 스펙 하나를 위임형 @tool 로 만든다(spec별 클로저 바인딩)."""
    async def _handler(args: dict[str, Any], _name: str = spec.mcp_name) -> dict:
        return await _delegate(session, _name, args)
    _handler.__name__ = spec.mcp_name
    return tool(spec.mcp_name, spec.description, spec.params)(_handler)


def build_delegated_server(session: Session):
    """세션 bridge에 바인딩된 위임형 MCP 서버를 생성한다.

    도구 목록·이름·설명·스키마는 tools/registry.DELEGATED(SSOT)에서 파생한다.
    """
    tools = [_make_delegated_tool(session, spec) for spec in registry.DELEGATED]
    return create_sdk_mcp_server(name="deepassist", version="0.1.0", tools=tools)
