"""서브에이전트(SDK `Agent`/`Task`) 관련 상수 — 이름 목록과 시간 예산.

`orchestrator`에서 떼어낸 이유: 이 값들은 **서브에이전트라는 한 주제**에 속하는데
1600줄짜리 파일 상단에 다른 상수들과 섞여 있었다. 스폰·회수·ack·수집 예산은
**한 세트로 이해해야** 하고(하나만 바꾸면 다른 쪽이 조용히 어긋난다), 그래서 한 곳에 모은다.
배경: `docs/concepts/subagent-spawn-vs-harvest.html`

⚠ **식별자에서 밑줄 접두사를 떼지 않았다.** 스타일로는 공개 이름이 맞지만, 이 이름들은
  `CLAUDE.md` 확산 표 · `.env.sample` · 트러블슈팅 · 개념 문서 · 관측 문서가 **키로 참조**한다.
  리네임은 동작을 하나도 바꾸지 않으면서 문서 6곳을 건드리고, 리비전 기록(그 시점의 이름을
  적은 것)을 미묘하게 틀리게 만든다. **이름을 유지하는 쪽이 드리프트가 적다.**
"""

from __future__ import annotations

import json
import logging
import time

from .protocol import MessageType as MT
from .ws.session import Session

logger = logging.getLogger(__name__)

# 서브에이전트 스폰 도구명. v2.1.63에서 Task → Agent로 개명됐다(§11 미검증) — 두 이름을
# 모두 사전승인·감시해 SDK 버전에 관계없이 동작하게 한다.
_SUBAGENT_TOOL_NAMES = ("Agent", "Task")

# ⚠ 스폰 도구만 승인하면 **결과를 회수할 수 없다.** SDK는 서브에이전트를 백그라운드로 띄우고
# ToolResult로 ack만 준다 — 실제 산출물은 모델이 아래 회수 도구로 읽어야 한다. 이걸 사전승인하지
# 않아 모델이 "결과가 모이는 대로 정리하겠다"로 끝내는 사고가 반복됐다(스폰만 열고 회수를 닫은 것).
# 도구명은 SDK 버전에 따라 Task*/Agent* 두 계열이 있으므로(§11 미검증) 양쪽을 모두 승인한다 —
# 존재하지 않는 이름은 무해하게 무시된다.
# 실환경 확인(2026-07-30, 에이전트에게 도구 목록을 직접 물어 얻음): `Agent`(스폰)와
# `Task*` 6종(TaskCreate/TaskGet/TaskList/TaskOutput/TaskStop/TaskUpdate)이 함께 제공된다.
# **`TaskList`가 핵심**이다 — id를 몰라도 자기 작업을 열거할 수 있다. `Agent` 호출의 ToolResult가
# 오지 않아 task id를 얻지 못하던 것이 회수 실패의 직접 원인이었으므로, 열거 경로를 반드시 열어둔다.
_SUBAGENT_HARVEST_TOOLS = ("TaskList", "TaskOutput", "TaskGet", "TaskStop",
                           "TaskCreate", "TaskUpdate", "SendMessage",
                           # 구/신 명칭 변형 대비(없는 이름은 무해하게 무시)
                           "AgentOutput", "AgentList", "AgentStop")
# 그중 **실제로 산출물을 읽는** 도구. 상태 조회(TaskList)를 회수로 세면 "회수했다"는 거짓 로그가
# 나온다 — 실제로 폴링만 하고 끝난 사례가 있었다(2026-07-30). 반드시 구분한다.
_SUBAGENT_READ_TOOLS = ("TaskOutput", "TaskGet", "AgentOutput")
# 턴 요약의 "산출물 없이 종료" 판정에서 **활동으로 세지 않는** 도구들. 서브에이전트 스폰·상태
# 조회·회수는 그 자체가 산출물이 아니라 산출물을 만들려는 시도이고(성패는 turn_harvests·
# turn_agents로 따로 반영된다), TodoWrite는 모델 자신의 메모다. 이것들을 활동으로 세면
# "띄우고 예고만 하고 끝낸 턴"이 스스로 알리바이를 만들어 경고가 침묵한다.
_NON_PRODUCTIVE_TOOLS = frozenset(_SUBAGENT_TOOL_NAMES) | frozenset(_SUBAGENT_HARVEST_TOOLS) \
    | frozenset(_SUBAGENT_READ_TOOLS) | {"TodoWrite"}
# (폐기) 백그라운드 서브에이전트 무활동 창 — 터미널 ResultMessage 이후에는 아예 기다리지
# 않으므로 더 이상 쓰이지 않는다(_end_gate 주석 참조). 이력 보존용으로만 남긴다.
# [구] 백그라운드 서브에이전트가 남아 있을 때 "이제 정말 조용하다"고 볼 무활동 창(초).
# 백그라운드 스폰은 완료를 ToolResult로 보고하지 않으므로(§11) 종료 신호를 기다릴 수 없다.
#
# ⚠ 무활동의 근거는 **SDK 스트림 + 위임 왕복 둘 다**여야 한다. 위임 왕복만 보면, 서브에이전트가
#   LLM 추론 중일 때(도구를 안 부르는 구간) 브리지가 조용하다는 이유로 **살아있는 에이전트를
#   죽은 것으로 오판**한다. 실제로 그래서 턴이 조기 종료되고, 그 뒤에 에이전트가 깨어나
#   작업하는 사고가 났다("완료됐는데 잠시 후 서브에이전트가 수행됨").
# 또한 창이 짧으면 안 된다 — LLM 한 턴이 30초를 넘는 것은 흔하다. 이 값은 '종료를 영영 보고하지
#   않는' 병리 케이스의 안전망일 뿐이므로 넉넉히 잡는다.
_SUBAGENT_QUIET_SECONDS = 180.0
# 서브에이전트 ToolResult가 이 시간 안에 돌아오면 **완료가 아니라 스폰 ack**로 본다.
# 실제 검토는 최소 수 초가 걸린다 — 0.0s로 끝나는 것은 "started in background"뿐이다.
# ⚠ 요청 인자(run_in_background)로 판정하면 안 된다: 모델이 인자를 생략하면 SDK 기본값
#   (백그라운드)로 뜨는데 우리는 False(동기)로 읽어 ack를 완료로 오인한다 — 2026-07-29
#   P0-C가 바로 이 실수를 했고, 그래서 같은 증상이 계속 재발했다. **관측된 소요시간**으로 판정한다.
_SUBAGENT_ACK_SECONDS = 1.0

# 모델이 서브에이전트를 띄우고 **회수하지 않은 채** 턴을 끝냈을 때, 서버가 대신 산출물을 모으는
# 최대 시간(초). 근거: 서브에이전트 결과는 터미널 ResultMessage 이후에도 스트림으로 도착한다
# (실측 192초 뒤 5개 도착, §13). 모델은 기다리지 않지만 **DeepAssist는 받을 수 있다** —
# 프롬프트로 세 번 유도해 세 번 실패했으므로, 모델 행동에 의존하지 않는 경로를 둔다.
#
# ⚠ 이 값은 "마지막 활동 이후" 창이지 총 예산이 아니다 — 산출물이 하나 들어올 때마다 아래
#   연장 로직이 다시 이만큼 늘린다. 300s 고정이던 시절, 서브에이전트 6개가 순차로 끝나는
#   동안 첫 예산이 만료돼 **뒤쪽 작업이 통째로 버려졌다.** 대형 병렬 작업 여유로 30분.
_SUBAGENT_COLLECT_SECONDS = 1800.0
# 연장의 절대 상한(초). 활동이 계속되면 무한정 늘어나 턴이 영영 안 끝나는 것을 막는다 —
# `AsyncBridge`의 `hard_deadline`과 같은 사상(연장은 하되 상한으로 클램프).
_SUBAGENT_COLLECT_MAX_SECONDS = 3600.0


# ── 라이프사이클 (흐름제어 관측 — 정의·통제는 SDK 몫) ──
#
# ⚠ 여기 있는 함수는 **관측과 표시**만 한다. 스폰 여부·언제 끝내는지는 SDK/모델이 정하고,
#   우리는 그것을 보고 UI에 알리고 카운터를 올릴 뿐이다(루트 CLAUDE.md "중복 제어 금지").

def _stringify_tool_result(content) -> str:
    """ToolResult의 `content`(형태가 SDK 버전마다 다름, §11)를 사람이 읽는 텍스트로 직렬화.

    관측된 형태: `str` / `[{"type":"text","text":...}, ...]` / SDK 블록 객체 리스트 / `dict` / `None`.
    **어떤 형태가 와도 예외를 내지 않는다** — 여기서 터지면 산출물 회수 전체가 무너진다.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, (list, tuple)):
        parts = [_stringify_tool_result(item) for item in content]
        return "\n".join(p for p in parts if p).strip()
    if isinstance(content, dict):
        if content.get("type") in (None, "text") and content.get("text") is not None:
            return str(content["text"]).strip()
        try:
            return json.dumps(content, ensure_ascii=False).strip()
        except (TypeError, ValueError):
            return str(content).strip()
    # SDK 블록 객체(TextBlock 등) — 속성 접근으로 한 번 더 시도한다.
    # ⚠ `getattr(..., None)`의 **참/거짓**으로 갈리면 안 된다: 빈 TextBlock이 falsy라
    #   repr 폴백으로 새어나가 `<TextBlock object at 0x…>`가 사용자 답변에 실린다.
    #   속성의 **존재**로 판정한다.
    if hasattr(content, "text"):
        return str(getattr(content, "text") or "").strip()
    if hasattr(content, "thinking"):
        return ""                     # 사고 과정은 산출물이 아니다 — 답변에 싣지 않는다
    return str(content).strip()


# ── 서브에이전트 라이프사이클 (흐름제어 관측 — 정의·통제는 SDK 몫) ──
def subagent_label(block) -> str:
    """Agent ToolUseBlock에서 표시용 이름을 뽑는다(§11: input 스키마 미검증 → 방어적)."""
    inp = getattr(block, "input", None) or {}
    if isinstance(inp, dict):
        for k in ("subagent_type", "agent", "name", "description"):
            v = inp.get(k)
            if v:
                return str(v).strip().splitlines()[0][:60]
    return "subagent"

async def begin_subagent(session: Session, block) -> None:
    """메인 세션의 Agent/Task ToolUseBlock → 서브에이전트 시작으로 기록·노출."""
    aid = getattr(block, "id", None) or getattr(block, "tool_use_id", None)
    if not aid:
        logger.debug("Agent ToolUseBlock에 id 없음 — 서브에이전트 추적 생략(§11)")
        return
    if aid in session.active_agents:
        return                                            # 멱등
    if session.turn_done:
        # 턴 종료 통지 후에 스폰이 관측되면 turn 경계가 깨진 것이다(§11). 위 _delegate의
        # 경고와 짝 — 둘 다 없으면 "결과 출력 후 서브에이전트 실행"은 UI 착시(모델이
        # 중간 요약을 agent_text로 흘린 뒤 계속 작업)로 판정할 수 있다.
        logger.warning("⚠ 턴 종료 후 서브에이전트 스폰 관측 (§11)")
    label = subagent_label(block)
    inp = getattr(block, "input", None) or {}
    # ⚠ 요청 인자(run_in_background)는 신뢰하지 않는다 — 생략 시 SDK 기본값이 백그라운드인데
    #   False로 읽혀 ack를 완료로 오인한다. background 여부는 **ToolResult 소요시간**으로
    #   end_subagent가 판정한다(_SUBAGENT_ACK_SECONDS).
    # 생략(None)과 명시 False를 **구분**해서 남긴다. 둘 다 "False"로 찍으면
    # "모델이 False를 줬는데 SDK가 무시했다"인지 "모델이 인자를 안 줬다"인지 알 수 없다.
    requested_bg = inp.get("run_in_background", "(생략)") if isinstance(inp, dict) else "(?)"
    session.active_agents[aid] = {"name": label, "start": time.monotonic(),
                                  "tool_count": 0, "background": False, "acked": False}
    detail = ""
    if isinstance(inp, dict):
        detail = str(inp.get("description") or inp.get("prompt") or "").strip().replace("\n", " ")[:120]
    session.turn_agents_spawned += 1
    logger.info("서브에이전트 시작: %s (id=%s, 요청 run_in_background=%s)",
                label, aid, requested_bg)
    await session.send(MT.AGENT_ACTIVITY, {
        "event": "start", "agent_id": aid, "name": label,
        "status": "running", "detail": detail,
    })

async def note_background_ack(session: Session, aid: str) -> None:
    """백그라운드 스폰 확인 ToolResult — 완료가 아니라 '띄웠다'는 신호. 1회만 노출."""
    info = session.active_agents.get(aid)
    if info is None or info.get("acked"):
        return
    info["acked"] = True
    logger.info("서브에이전트 백그라운드 스폰 확인: %s (id=%s) — 완료 아님, 계속 관측",
                info["name"], aid)
    await session.send(MT.AGENT_ACTIVITY, {
        "event": "progress", "agent_id": aid, "name": info["name"],
        "status": "running", "detail": "백그라운드 실행 중",
        "tool_count": info.get("tool_count", 0), "background": True,
    })

async def end_subagent(session: Session, aid: str, result_block=None,
                        incomplete: bool = False) -> None:
    """Agent ToolResult(또는 턴 종료 flush) → 서브에이전트 종료로 기록·노출."""
    info = session.active_agents.pop(aid, None)
    if info is None:
        return
    dur = round(time.monotonic() - info["start"], 1)
    is_err = bool(getattr(result_block, "is_error", False)) if result_block is not None else False
    # 즉시 돌아온 성공 결과 = 완료가 아니라 **백그라운드 스폰 ack**다. 이걸 done으로 세면
    # "서브에이전트 4개(done=4)인데 응답은 예고문"이라는 모순된 로그가 나오고, 실제로는
    # 검토 결과가 모델 컨텍스트에 들어오지 않은 채 턴이 끝난다.
    is_ack = (result_block is not None and not is_err and not incomplete
              and dur < _SUBAGENT_ACK_SECONDS)
    status = ("error" if is_err else "background-ack" if is_ack
              else "incomplete" if incomplete else "done")
    session.turn_agents[status] = session.turn_agents.get(status, 0) + 1
    if status == "done":
        # ★ 산출물 본문을 **버리지 않는다.** 서브에이전트가 자연 완료하면 SDK가 산출물을
        #   메인 스트림의 ToolResult.content로 실어 보낸다. 예전 코드는 이 본문을 읽지 않고
        #   activity 이벤트만 냈고, 서버 수집 안전망은 ResultMessage.response만 보고 있어
        #   이 형태를 통째로 놓쳤다(스폰 6개 → 수집 0건). ack/에러/incomplete는 제외 —
        #   본문이 없거나 실패 메시지라 답변에 실으면 안 된다.
        body = _stringify_tool_result(getattr(result_block, "content", None))
        if body:
            session.collected_outputs.append(body)
            logger.info("서브에이전트 산출물 확보: %s (id=%s, %d자) — 서버 수집분 %d건",
                        info["name"], aid, len(body), len(session.collected_outputs))
        else:
            logger.warning("서브에이전트가 완료했으나 ToolResult 본문이 비었다: %s (id=%s) — "
                           "산출물은 트랜스크립트 폴백으로만 회수 가능(§11)", info["name"], aid)
    if is_err:
        # 실패는 INFO에 묻히면 안 된다 — 서브에이전트가 전부 실패하고 모델이 "결과가 모이면
        # 정리하겠다"로 끝내는 사고의 **유일한 단서**가 이 줄이다. 실패 본문까지 남긴다.
        detail = getattr(result_block, "content", "") if result_block is not None else ""
        logger.warning("서브에이전트 실패: %s (id=%s, %.1fs) — %s",
                       info["name"], aid, dur, str(detail)[:300] or "(내용 없음)")
    elif is_ack:
        logger.warning("서브에이전트가 %.1fs만에 '성공' 반환 — 완료가 아니라 백그라운드 스폰 "
                       "ack다: %s (id=%s). 검토 결과는 이 턴에 오지 않는다 "
                       "(DEEPASSIST_ALLOW_SUBAGENTS 참조)", dur, info["name"], aid)
    else:
        logger.info("서브에이전트 종료: %s (id=%s, %.1fs, status=%s)", info["name"], aid, dur, status)
    await session.send(MT.AGENT_ACTIVITY, {
        "event": "end", "agent_id": aid, "name": info["name"],
        "status": status, "duration": dur, "tool_count": info.get("tool_count", 0),
    })

async def emit_subagent_progress(session: Session, parent_id: str, blocks) -> None:
    """서브에이전트 내부 활동(도구 실행/텍스트)을 진행 신호로 노출. 시작을 못 본 부모는 무시."""
    info = session.active_agents.get(parent_id)
    if info is None:
        return
    detail = ""
    for block in (blocks or []):
        bname = type(block).__name__
        if bname == "ToolUseBlock" or getattr(block, "type", None) == "tool_use":
            detail = f"{getattr(block, 'name', '') or '도구'} 실행"
            info["tool_count"] = info.get("tool_count", 0) + 1
            break
        if bname == "TextBlock" or getattr(block, "type", None) == "text":
            t = (getattr(block, "text", "") or "").strip().replace("\n", " ")
            if t:
                detail = t[:80]
                break
    if not detail:
        return
    await session.send(MT.AGENT_ACTIVITY, {
        "event": "progress", "agent_id": parent_id, "name": info["name"],
        "status": "running", "detail": detail, "tool_count": info.get("tool_count", 0),
    })
