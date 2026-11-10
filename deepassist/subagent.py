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

import importlib.metadata
import json
import logging
import re
import time

from .protocol import MessageType as MT
from .ws.session import Session

logger = logging.getLogger(__name__)

# ── SDK 버전 전제 ─────────────────────────────────────────────────────────────
# 백그라운드 서브에이전트의 완료는 **같은 CLI 프로세스 안에서** `task_notification`으로 돌아온다.
# 그 전제는 "SDK가 첫 ResultMessage 뒤에도 stdin을 열어 둔다"인데, 이것은 SDK **0.2.127**부터다
# (CHANGELOG: "no longer closes stdin on the first result frame when background tasks are in
# flight"). 0.2.160이 "서브에이전트가 결과 직전에 끝난 경우"를 한 번 더 보강했다. 그 아래 버전
# (0.1.50 실측 `wait_for_result_and_end_input`: 첫 result에서 `end_input()`)은 위임 MCP 서버가
# 있으면 첫 결과에서 stdin을 닫고, CLI는 턴이 끝나면 종료되어 **에이전트가 죽고 알림은 영영 오지
# 않는다** — 2026-09-16에 고친 증상이 코드가 맞아도 서버 설치본 하나로 통째로 재발한다.
# 그래서 하한을 `requirements.txt`에 두고(`tests/test_sdk_version_gate.py`가 대조), 기동 시 설치
# 버전을 로그와 `/api/health`에 남긴다 — "붙어 있는 서버가 그 전제를 만족하는가"를 보기 위함.
_SDK_DIST_NAME = "claude-agent-sdk"
_SDK_MIN_FOR_BG_NOTIFICATIONS = (0, 2, 127)
_SDK_RECOMMENDED = (0, 2, 160)
_VERSION_RE = re.compile(r"^\s*v?(\d+)\.(\d+)(?:\.(\d+))?")


def installed_sdk_version() -> str:
    """설치된 SDK 배포판 버전 문자열. 미설치·판정 불가면 빈 문자열(SDK를 import하지 않는다)."""
    try:
        return importlib.metadata.version(_SDK_DIST_NAME)
    except Exception:  # noqa: BLE001 — 미설치(PackageNotFoundError) 포함, 부팅을 막지 않는다
        return ""


def parse_version(text: str | None) -> tuple[int, int, int] | None:
    """`0.2.127` → (0, 2, 127). 해석 불가면 None."""
    m = _VERSION_RE.match(text or "")
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)


def sdk_version_warning(version: str | None) -> str:
    """설치 SDK가 완료 알림 경로의 전제를 만족하지 않으면 경고 문구, 만족하면 빈 문자열.

    - 미설치/해석 불가 → 경고(전제를 확인할 수 없다 — "없다"와 "모른다"는 다르지만 둘 다 알린다).
    - `_SDK_MIN_FOR_BG_NOTIFICATIONS` 미만 → 경고(증상 재발 확정).
    - 그 이상 `_SDK_RECOMMENDED` 미만 → 경고(권고 미만 — 결과 직전 종료 경합이 남아 있다).
    """
    parsed = parse_version(version)
    if parsed is None:
        return (f"⚠ claude-agent-sdk 버전을 확인할 수 없다(설치 '{version or '없음'}'). 백그라운드 "
                f"서브에이전트 완료 알림은 SDK {'.'.join(map(str, _SDK_MIN_FOR_BG_NOTIFICATIONS))}+ 를 "
                "전제로 한다 — `pip install -r requirements.txt`로 맞출 것.")
    if parsed < _SDK_MIN_FOR_BG_NOTIFICATIONS:
        return (f"⚠ claude-agent-sdk {version}는 첫 ResultMessage에서 stdin을 닫는다 — 백그라운드 "
                f"서브에이전트가 턴 종료와 함께 죽고 완료 알림이 오지 않는다(2026-09-16 증상 재발). "
                f"{'.'.join(map(str, _SDK_RECOMMENDED))}+ 로 올릴 것(`pip install -r requirements.txt`).")
    if parsed < _SDK_RECOMMENDED:
        return (f"⚠ claude-agent-sdk {version}는 완료 알림 경로는 되지만 권고 "
                f"{'.'.join(map(str, _SDK_RECOMMENDED))} 미만이다 — 서브에이전트가 결과 직전에 끝나면 "
                "후속 턴이 'Stream closed'로 실패할 수 있다(SDK CHANGELOG 0.2.160).")
    return ""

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
# ⚠ 소요시간 **하나로만** 판정하지 않는다(2026-10-05 검증에서 재현). ack ToolResult가 1.0s를 넘겨
#   도착하면(서버 이벤트 루프 지연·다중 사용자 부하·CLI 지연) 그것이 "완료"로 세어져 ack 문구가
#   산출물로 저장되고 게이트가 풀린다 — 에이전트가 돌고 있는데 턴이 닫히고 aclose로 죽는, 바로 그
#   원래 증상이다. 그래서 `is_background_ack`는 셋을 본다: ① `task_started`가 이미 이 호출을
#   백그라운드 태스크로 묶었는가 ② 본문이 CLI의 스폰 확인 문구인가 ③ 소요시간. 하나라도 맞으면 ack.
# CLI가 백그라운드 스폰 ToolResult에 싣는 문구(실측 2026-09-16 "Async agent launched successfully…
# You will be notified when it completes"; 옛 형태 "Agent … started in background"). ⚠ 검증(§11) —
# 문구가 바뀌면 ①③이 받는다.
# ⚠ **CLI 고유 표현만** 넣는다. "launched successfully"·"running in the background" 같은 일반 어구는
#   서버를 띄우라고 맡긴 동기 서브에이전트의 **진짜 보고**("Server launched successfully")에도 나온다 —
#   그걸 ack로 보면 그 에이전트가 영원히 살아 게이트가 안 풀린다(검증 중 발견, 2026-10-05). 같은 이유로
#   본문 길이 상한을 둔다: ack는 한두 문장이고 실제 보고는 길다.
_BG_ACK_HINTS = ("async agent launched", "agent launched successfully",
                 "you will be notified", "started in background")
_BG_ACK_MAX_CHARS = 400
# CLI가 ack 본문의 **맨 앞**에 두는 고정 문장. 이것으로 시작하면 길이와 무관하게 ack다.
# ⚠ CLI 2.1.310(SDK 0.2.174)의 ack는 1044자다 — "Async agent launched successfully. (This tool result is internal
#   metadata …)" 뒤에 agentId·output_file·주의 문단이 붙어 `_BG_ACK_MAX_CHARS`를 넘으므로 위 문구 판정(②)이
#   **한 번도 맞지 않았다**(2026-11-09 실측, `tools/harness/subagent_parallel.py`). 그 사이 ack 판정은 ①(task_started
#   바인딩) 하나에 기대고 있었다. 접두는 서브에이전트의 진짜 보고가 시작할 수 없는 CLI 고유 문장만 둔다.
_BG_ACK_PREFIXES = ("async agent launched",)

# (폐기 2026-09-16) 옛 "서버 수집 모드"의 무활동 창. 터미널 ResultMessage 뒤에 오는 ResultMessage를
# "서브에이전트 산출물"로 보고 모으던 경로였는데, 실측(CLI 2.1.272)으로 그것은 **완료 알림에 깨어난
# 메인 모델의 후속 답변**임이 확인돼 수집 모드를 없앴다(`docs/concepts/subagent-spawn-vs-harvest.html`
# §history). 값은 이력·문서 참조 보존용으로만 남긴다 — 코드에서 읽지 않는다.
_SUBAGENT_COLLECT_SECONDS = 1800.0
# (폐기 2026-11-10) 터미널 ResultMessage 이후 서브에이전트 완료를 기다리던 **벽시계 절대 상한**(초). drain 예산(무활동 창)을
# 연장하되 이 값으로 클램프했는데, 진행을 계속 보고하며 일하던 에이전트까지 1시간에 일괄 `incomplete`로 버려 "완료 알림 없이
# 멈추고 턴이 끝남"을 만들었다(`orchestrator._DRAIN_BUDGET_SECONDS` 머리말 · `memory/trouble_shootings/orchestration.md`
# 2026-11-10). 값은 이력·문서 참조 보존용으로만 남긴다 — 코드에서 읽지 않는다.
_SUBAGENT_COLLECT_MAX_SECONDS = 3600.0

# ── 백그라운드 태스크 라이프사이클(CLI `system` 서브타입) ──
# 실측(2026-09-16, CLI 2.1.272): 백그라운드 `Agent`의 완료는 **Agent ToolResult로 오지 않는다.**
# ToolResult는 0.1s ack("Async agent launched successfully… You will be notified")이고, 완료는
#   `task_started`(tool_use_id↔task_id 매핑) → `task_progress` → `task_updated{status}` +
#   `task_notification{status, summary}` → `background_tasks_changed{tasks}`
# 로 온다. `summary`가 서브에이전트의 **최종 발화**다. 이 알림은 CLI 프로세스 안에서 모델을 다시
# 깨워 후속 턴(→ 또 하나의 ResultMessage)을 만들며, 프로세스를 닫으면 경로가 통째로 사라진다 —
# 그래서 orchestrator의 종료 게이트(`_end_gate`)는 진행 중인 서브에이전트가 남아 있는 동안 입력을 닫지 않고, CLI는 SDK가 끝낸다.
# 알림 status → 우리 종료 status. 모르는 값은 `incomplete`(결과를 알 수 없음)로 둔다.
_BG_TASK_TERMINAL = {"completed": "done", "failed": "error", "stopped": "stopped", "killed": "stopped"}
# 관심 태스크 종류. 메인 모델이 띄운 에이전트만 본다 — `local_bash`(내장 Bash는 꺼져 있다)와
# `owned_by_subagent`(서브에이전트 자신의 백그라운드 작업)는 CLI가 서브에이전트 종료 시점에 정리한다.
_AGENT_TASK_TYPES = ("local_agent", "remote_agent")
# `background_tasks_changed`의 live 목록에서 사라졌는데 종료 알림이 오지 않은 서브에이전트를
# `incomplete`로 마감하기 전 유예(초). 실측 순서는 changed → updated → notification(0.1s 간격)이라
# changed 시점에 바로 마감하면 알림에 실린 summary(산출물)를 놓친다.
_BG_RECONCILE_GRACE_SECONDS = 5.0
# 완료 알림 뒤 모델의 **후속 턴**(알림을 읽고 쓰는 답변 → ResultMessage)을 기다리는 무활동 상한(초).
# 마지막 서브에이전트가 끝난 직후 게이트를 열면 그 후속 답변이 오기 **전에** 프로세스를 닫아
# 사용자는 예고문만 받는다(첫 구현의 테스트가 정확히 이렇게 실패했다). 메인 스트림에 메시지가
# 오는 동안은 계속 연장되므로 이 값은 "깨어났는데 아무 말도 없는" 병리 케이스의 상한이다.
_NOTIFICATION_FOLLOWUP_SECONDS = 180.0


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
    if hasattr(content, "text"):
        return str(getattr(content, "text") or "").strip()
    if hasattr(content, "thinking"):
        return ""
    return str(content).strip()


def is_background_ack(info: dict, result_block, dur: float) -> bool:
    """이 Agent ToolResult가 **완료가 아니라 백그라운드 스폰 ack**인가.

    셋 중 하나면 ack다(위 `_BG_ACK_HINTS` 주석):
    ① `task_started`가 이 호출을 **백그라운드** 태스크로 묶어 두었다(`task_id`·`background`) —
       완료는 그 태스크의 알림으로 온다. ⚠ `background=False`(포그라운드 태스크)는 제외한다 —
       동기 실행의 진짜 완료 ToolResult를 ack로 오판하면 그 에이전트가 영원히 살아 있게 된다.
    ② 본문이 CLI 고유 접두(`_BG_ACK_PREFIXES`)로 **시작**하거나, **짧고**(`_BG_ACK_MAX_CHARS`) CLI의 스폰 확인
       문구(`_BG_ACK_HINTS`)를 담았다 — 접두가 없는 긴 본문은 일반 어구가 우연히 섞인 진짜 보고일 수 있어 보지 않는다.
    ③ 소요시간이 `_SUBAGENT_ACK_SECONDS` 미만이다(종전 판정 — ①②가 없는 옛 CLI용 폴백).
    실패(is_error)는 어느 경우에도 ack가 아니다.
    """
    if result_block is None or bool(getattr(result_block, "is_error", False)):
        return False
    if info.get("task_id") and info.get("background"):
        return True
    text = _stringify_tool_result(getattr(result_block, "content", None)).lower()
    if text.startswith(_BG_ACK_PREFIXES):
        return True
    if text and len(text) <= _BG_ACK_MAX_CHARS and any(h in text for h in _BG_ACK_HINTS):
        return True
    return dur < _SUBAGENT_ACK_SECONDS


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
        return
    if session.turn_done:
        logger.warning("⚠ 턴 종료 후 서브에이전트 스폰 관측 (§11)")
    label = subagent_label(block)
    inp = getattr(block, "input", None) or {}
    requested_bg = inp.get("run_in_background", "(생략)") if isinstance(inp, dict) else "(?)"
    session.active_agents[aid] = {"name": label, "start": time.monotonic(),
                                  "tool_count": 0, "background": False, "acked": False,
                                  "task_id": None, "missing_since": None,
                                  "terminal_seen_at": None, "terminal_status": None}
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
                        incomplete: bool = False, *, notified: str | None = None,
                        summary: str = "", reason: str = "") -> None:
    """서브에이전트 종료로 기록·노출.

    종료 신호는 셋이다 — ① Agent ToolResult(동기 실행·옛 CLI의 자연 완료), ② 백그라운드 태스크
    완료 알림(`notified`=CLI status, `summary`=최종 발화; 현행 CLI의 정상 경로),
    ③ 턴 종료 flush(`incomplete=True`; 예산 초과·중지·목록에서 사라짐 등 결과를 알 수 없는 경우).
    """
    info = session.active_agents.pop(aid, None)
    if info is None:
        return
    dur = round(time.monotonic() - info["start"], 1)
    is_err = bool(getattr(result_block, "is_error", False)) if result_block is not None else False
    is_ack = (result_block is not None and not incomplete and notified is None
              and is_background_ack(info, result_block, dur))
    if notified is not None:
        status = _BG_TASK_TERMINAL.get(str(notified), "incomplete")
        session.turn_notifications += 1
        session.last_notification_at = time.monotonic()
    else:
        status = ("error" if is_err else "background-ack" if is_ack
                  else "incomplete" if incomplete else "done")
    session.turn_agents[status] = session.turn_agents.get(status, 0) + 1
    if status == "done":
        body = (summary or "").strip() if notified is not None \
            else _stringify_tool_result(getattr(result_block, "content", None))
        if body:
            session.collected_outputs.append(body)
            logger.info("서브에이전트 산출물 확보: %s (id=%s, %d자) — 서버 수집분 %d건",
                        info["name"], aid, len(body), len(session.collected_outputs))
        else:
            logger.warning("서브에이전트가 완료했으나 ToolResult 본문이 비었다: %s (id=%s) — "
                           "산출물은 트랜스크립트 폴백으로만 회수 가능(§11)", info["name"], aid)
    if notified is not None and status != "done":
        logger.warning("서브에이전트 %s (알림 status=%s): %s (id=%s, task=%s, %.1fs) — %s",
                       status, notified, info["name"], aid, info.get("task_id"), dur,
                       (summary or "").strip()[:300] or "(요약 없음)")
    elif is_err:
        detail = getattr(result_block, "content", "") if result_block is not None else ""
        logger.warning("서브에이전트 실패: %s (id=%s, %.1fs) — %s",
                       info["name"], aid, dur, str(detail)[:300] or "(내용 없음)")
    elif incomplete:
        logger.warning("서브에이전트 미완 마감: %s (id=%s, task=%s, %.1fs) — %s",
                       info["name"], aid, info.get("task_id"), dur, reason or "턴 종료 flush")
    elif is_ack:
        logger.warning("서브에이전트가 %.1fs만에 '성공' 반환 — 완료가 아니라 백그라운드 스폰 "
                       "ack다: %s (id=%s). 완료는 task_notification으로 온다", dur, info["name"], aid)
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


# ── 백그라운드 태스크 이벤트(CLI system 서브타입) 관측 ──

def _find_agent(session: Session, *, tool_use_id=None, task_id=None) -> str | None:
    """tool_use_id 또는 task_id로 살아있는 서브에이전트 키(Agent tool_use id)를 찾는다."""
    if tool_use_id and tool_use_id in session.active_agents:
        return str(tool_use_id)
    if task_id:
        for aid, info in session.active_agents.items():
            if info.get("task_id") == task_id:
                return aid
    return None


async def note_task_started(session: Session, data: dict) -> None:
    """`task_started` — 태스크가 떴다. tool_use_id↔task_id를 묶는다.

    ⚠ 포그라운드 태스크(`is_backgrounded: false` — `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1`이나
    `run_in_background: false`)도 이 이벤트가 온다(2026-10-23 실측, CLI 2.1.309). 그때는 스폰 ack를 알리지
    않는다 — 종전에는 값을 저장만 하고 "백그라운드 스폰 확인" 로그와 `background: true` 진행 표시를 냈다.

    스폰 도구(`Agent`)의 tool_use_id면 기존 항목에 task_id를 붙이고, **모르는 tool_use_id**면
    새 항목을 만든다 — 모델이 `SendMessage`로 지난 턴의 에이전트를 재개시킨 경우가 그렇다
    (실측: 그때 task_started의 tool_use_id는 SendMessage 호출의 id다). 이걸 만들지 않으면
    `_end_gate`가 그 에이전트를 모르고 턴을 닫아 **재개한 에이전트가 다시 죽는다.**
    """
    if not isinstance(data, dict):
        return
    if data.get("owned_by_subagent"):
        return
    task_type = str(data.get("task_type") or "")
    tuid = data.get("tool_use_id")
    task_id = data.get("task_id")
    aid = _find_agent(session, tool_use_id=tuid)
    if aid is None and task_type not in _AGENT_TASK_TYPES:
        return
    if aid is None:
        if not tuid:
            logger.debug("task_started에 tool_use_id 없음 — 추적 생략(§11): %s", task_id)
            return
        aid = str(tuid)
        label = str(data.get("description") or data.get("subagent_type") or "subagent") \
            .strip().splitlines()[0][:60]
        session.active_agents[aid] = {"name": label, "start": time.monotonic(), "tool_count": 0,
                                      "background": True, "acked": True, "task_id": task_id,
                                      "missing_since": None,
                                      "terminal_seen_at": None, "terminal_status": None}
        session.turn_agents_spawned += 1
        logger.info("서브에이전트 시작(task_started, 스폰 호출 미관측 — 재개/외부 스폰): %s "
                    "(id=%s, task=%s, type=%s)", label, aid, task_id, task_type)
        await session.send(MT.AGENT_ACTIVITY, {
            "event": "start", "agent_id": aid, "name": label, "status": "running",
            "detail": str(data.get("prompt") or "").strip().replace("\n", " ")[:120],
        })
    info = session.active_agents[aid]
    info["task_id"] = task_id or info.get("task_id")
    if task_id:
        session.turn_task_ids.add(str(task_id))
    info["background"] = bool(data.get("is_backgrounded", True))
    info["missing_since"] = None
    if not info["background"]:
        logger.info("서브에이전트 포그라운드 태스크 확인: %s (id=%s, task=%s) — 완료는 ToolResult로 온다",
                    info["name"], aid, task_id)
    elif not info.get("acked"):
        await note_background_ack(session, aid)
    else:
        logger.info("서브에이전트 백그라운드 태스크 확인: %s (id=%s, task=%s)",
                    info["name"], aid, task_id)


async def note_task_progress(session: Session, data: dict) -> None:
    """`task_progress` — CLI가 요약한 진행 상황(description)을 UI 진행 신호로 노출."""
    if not isinstance(data, dict):
        return
    aid = _find_agent(session, tool_use_id=data.get("tool_use_id"), task_id=data.get("task_id"))
    if aid is None:
        return
    info = session.active_agents[aid]
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    tools = usage.get("tool_uses")
    if isinstance(tools, int) and tools > info.get("tool_count", 0):
        info["tool_count"] = tools
    detail = str(data.get("description") or "").strip().replace("\n", " ")[:80]
    if not detail:
        return
    await session.send(MT.AGENT_ACTIVITY, {
        "event": "progress", "agent_id": aid, "name": info["name"],
        "status": "running", "detail": detail, "tool_count": info.get("tool_count", 0),
        "background": bool(info.get("background", True)),
    })


async def note_task_terminal(session: Session, data: dict, *, source: str) -> None:
    """`task_notification` / 터미널 `task_updated` — 서브에이전트가 끝났다.

    둘 다 오면(실측: updated 직후 notification) 먼저 온 쪽이 마감하고 뒤는 무시된다(pop 멱등).
    ⚠ `task_updated`는 summary가 없다 — notification이 뒤따르는 것이 정상 순서이므로, updated는
       **status가 터미널이어도 즉시 마감하지 않고** notification을 기다린다. 다만 **영원히는
       아니다**: `terminal_seen_at`을 찍어 `reconcile_missing_agents`가 유예(`_BG_RECONCILE_GRACE_SECONDS`)
       뒤 `incomplete`로 마감한다. 예전엔 `background_tasks_changed` 대조에만 의존해, 둘 다 오지 않으면
       drain 무활동 예산(1800s)까지 턴이 열려 있었다(2026-10-05 검증에서 재현). SDK CHANGELOG 0.2.101이
       "알림 없이 task_updated로 끝나는 경우"를 명시한다 — 가정 밖이 아니라 알려진 경로다.
    """
    if not isinstance(data, dict):
        return
    if source == "task_updated":
        patch = data.get("patch") if isinstance(data.get("patch"), dict) else {}
        status = data.get("status") or patch.get("status")
        if str(status) not in _BG_TASK_TERMINAL:
            return
        aid = _find_agent(session, tool_use_id=data.get("tool_use_id"), task_id=data.get("task_id"))
        if aid is None:
            return
        info = session.active_agents[aid]
        if info.get("terminal_seen_at") is None:
            info["terminal_seen_at"] = time.monotonic()
            info["terminal_status"] = str(status)
            logger.info("서브에이전트 task_updated 터미널(status=%s): %s (id=%s, task=%s) — 완료 알림을 "
                        "%.0fs 기다린 뒤 없으면 미완 마감", status, info["name"], aid,
                        info.get("task_id"), _BG_RECONCILE_GRACE_SECONDS)
        return
    status = data.get("status")
    aid = _find_agent(session, tool_use_id=data.get("tool_use_id"), task_id=data.get("task_id"))
    if aid is None:
        logger.info("추적 밖 태스크 종료 알림: task=%s status=%s — %s",
                    data.get("task_id"), status, str(data.get("summary") or "")[:160])
        return
    await end_subagent(session, aid, notified=str(status or ""),
                       summary=str(data.get("summary") or ""))


def note_background_tasks(session: Session, data: dict) -> None:
    """`background_tasks_changed` — 살아있는 태스크의 **전체 집합**(level 신호).

    종료 알림을 놓친 서브에이전트를 가려내는 대조 자료다. 여기서 바로 마감하지 않는다 —
    실측 순서가 changed → notification이라 summary를 잃는다. `missing_since`만 찍고
    `reconcile_missing_agents`가 유예 뒤 마감한다.
    """
    if not isinstance(data, dict):
        return
    tasks = data.get("tasks")
    if not isinstance(tasks, list):
        return
    live = {t.get("task_id") for t in tasks if isinstance(t, dict) and t.get("task_id")}
    session.bg_live_tasks = live
    now = time.monotonic()
    for info in session.active_agents.values():
        tid = info.get("task_id")
        if tid is None:
            continue
        if tid in live:
            info["missing_since"] = None
        elif info.get("missing_since") is None:
            info["missing_since"] = now


async def reconcile_missing_agents(session: Session) -> int:
    """알림이 안 온 서브에이전트를 유예 뒤 `incomplete`로 마감. 근거는 둘 중 하나다.

    - live 목록(`background_tasks_changed`)에서 유예 시간 넘게 빠져 있다(`missing_since`).
    - 터미널 `task_updated`를 봤는데 유예 시간 안에 `task_notification`이 오지 않았다
      (`terminal_seen_at`). 둘은 독립 신호다 — live 목록이 다시 그 태스크를 보여 `missing_since`가
      지워져도 터미널 updated는 되돌아가지 않는다.
    `_end_gate` 폴링에서 부른다. 반환값은 마감한 수(로그·테스트용).
    """
    now = time.monotonic()
    ended = 0
    for aid, info in list(session.active_agents.items()):
        ms = info.get("missing_since")
        ts = info.get("terminal_seen_at")
        if ms is not None and now - ms >= _BG_RECONCILE_GRACE_SECONDS:
            reason = "background_tasks_changed 목록에서 사라졌으나 종료 알림 없음"
        elif ts is not None and now - ts >= _BG_RECONCILE_GRACE_SECONDS:
            reason = (f"task_updated(status={info.get('terminal_status')}) 뒤 "
                      f"{_BG_RECONCILE_GRACE_SECONDS:.0f}s 안에 완료 알림 없음")
        else:
            continue
        await end_subagent(session, aid, incomplete=True, reason=reason)
        ended += 1
    return ended


def notifications_integrated(session: Session) -> bool:
    """모델이 마지막 완료 알림을 **채택된 답변으로** 반영했는가 — run()의 서버 수집분 보강 여부와 턴 요약이 같은 식을 쓴다.

    `last_answer_at ≥ last_notification_at`만으로는 부족하다. 서브에이전트가 메인의 예고문보다 먼저 끝나면 예고문이 "알림 뒤 답변"으로
    보이는데, CLI는 그 알림으로 **따로** 후속 턴을 돌린다. 그 후속이 오류·빈 결과·모델 실행 없는 결과로 끝나면(`last_unadopted_at`)
    채택된 답변은 알림을 반영하지 못한 예고문이다 — 그 경우 보강한다(2026-11-09 리뷰 E1). 채택 뒤에 다시 실패한 후속이 있어야만
    "미반영"이라, 정상 흐름(빈 결과 → 실제 답변)은 반영으로 남는다.

    ⚠ 한계: 알림이 **메인 턴 도중**(예고문을 쓰는 요청에 함께) 전달되면 CLI는 후속 턴을 돌리지 않는다. 그 답변이 알림을 반영했는지는
    내용에 달렸고 시각으로는 가릴 수 없다 — 모델이 알림을 못 본 채 "기다리는 중"으로 답해도 여기서는 참이다(2026-11-10). 그래서 알림은
    모델이 읽는 형태로 가야 하고(`llm/env.py` `MODEL_CAPABILITIES`), `run()`은 그런 턴의 답변이 예고문 길이면 WARNING을 남긴다.
    """
    return (session.last_answer_at >= session.last_notification_at
            and session.last_answer_at > session.last_unadopted_at)
