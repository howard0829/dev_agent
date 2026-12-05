"""Orchestrator — DeepAssist 핵심 계층.

세션별로 Claude Agent SDK의 query() 옵션(위임 MCP + RAG MCP + skills + 시스템
프롬프트 + permission)을 조립하고, query()가 yield하는 메시지를 UI 프로토콜로
번역한다.

⚠ SDK 메시지 클래스/필드의 정확한 형태는 구현 초기 검증 대상(§11). 미설치·클래스명
변경에도 모듈 import가 깨지지 않도록 방어적으로 처리한다.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import re
import time
import uuid

from . import config
from .llm import registry as llm_registry
from .llm.env import AgentEnvSpec, MissingCredential, build_agent_env, context_window_of, redact_env
from . import env_notes
from . import sdk_cli
from .env_notes import session_context_note
from .transcript_restore import INTERRUPTED_TURN_NOTE
from .hooks import build_hooks
from .steer import STEER_IDLE_SECONDS, build_tap_transport
from . import spawn_gate
from . import skills as _skills
from .subagent import (
    _SUBAGENT_HARVEST_TOOLS, _SUBAGENT_READ_TOOLS, _SUBAGENT_TOOL_NAMES,
    _NOTIFICATION_FOLLOWUP_SECONDS,
    begin_subagent, emit_subagent_progress, end_subagent, is_background_ack, note_background_ack,
    note_background_tasks, note_task_progress, note_task_started, note_task_terminal,
    notifications_integrated, reconcile_missing_agents,
)
from .transcript import _dedupe_outputs, harvest_from_transcripts
from .turn_summary import _PLACEHOLDER_MAX_CHARS, log_turn_summary
from .prompts import DEEPASSIST_IDENTITY, DEEPASSIST_TOOL_GUIDE, change_feedback_note, image_guide
from .protocol import MessageType as MT, tool_call_update
from .tools.registry import DELEGATED_ACCESS
from .ws.session import Session

logger = logging.getLogger(__name__)

try:  # SDK는 런타임 의존 — 미설치 환경에서도 서버 import는 가능해야 함
    from claude_agent_sdk import ClaudeAgentOptions, query
    _SDK_OK, _SDK_ERR = True, ""
except Exception as e:  # noqa: BLE001
    _SDK_OK, _SDK_ERR = False, str(e)

# `_sdk_query`가 CLI 종료를 기다리는 데 쓰는 SDK 내부 클라이언트 — ⚠ 검증(§11): private 경로
# `claude_agent_sdk._internal.client.InternalClient.process_query`(0.2.165·0.2.173 소스 기준).
# 없으면 공개 `query()`로 폴백하고 기동 때 한 번 경고한다(종료 순서 결함이 되살아난다).
_SDK_QUERY = query if _SDK_OK else None
try:
    from claude_agent_sdk._internal.client import InternalClient as _InternalClient
except Exception as e:  # noqa: BLE001
    _InternalClient = None
    if _SDK_OK:
        logger.warning(
            "SDK 내부 InternalClient를 찾지 못했다(%s) — 공개 query()로 폴백한다. 턴 종료 통지가 CLI 종료보다 "
            "먼저 나가 회수 뒤 CLI가 기록 파일을 다시 쓸 수 있다(§11, _sdk_query)", e)


async def _sdk_query(*, prompt, options, transport=None):
    """SDK `query()`와 같은 메시지를 내되, **닫히면 CLI 프로세스가 끝날 때까지 기다린다**. ⚠ 검증(§11)

    ## 왜 공개 `query()`를 그대로 쓰지 않는가

    SDK의 `query()`는 `async for m in InternalClient().process_query(...): yield m` 한 겹이고, 바깥이 `aclose()`될 때
    안쪽 제너레이터를 닫지 않는다(PEP 533 — `async for`는 반복자를 닫지 않는다. SDK 자신도 `InternalClient`의 다른
    층에서는 이 점을 알고 안쪽을 명시적으로 닫는다). 그래서 `run()`의 `aclose()`는 CLI를 닫는 `Query.close()` →
    `transport.close()`(프로세스 종료 대기)를 부르지 못하고, 그 정리는 안쪽 제너레이터가 GC될 때 asyncio가 따로
    예약한 태스크에서 돈다. 그 사이에 `finish_turn`이 `agent_complete`를 보내고, 클라가 곧바로 끊으면
    `Session.release()`가 아직 종료 중인 CLI보다 **먼저** 기록을 지운다. CLI는 종료하면서 메타데이터 3줄
    (`last-prompt`(사용자 프롬프트 원문) · `atis-latch` · `cost-state`)을 같은 경로에 다시 써서 서버에 남는다.

    실측(2026-10-23, SDK 0.2.165/CLI 2.1.294 · 0.2.173/2.1.309 동일): 턴 직후 즉시 끊기 10회 중 10회 잔존 →
    안쪽을 닫는 이 래퍼로 0회. 순서가 "agent_complete → release → CLI 종료"에서 "CLI 종료 → agent_complete →
    release"로 돌아오고, 늘어난 지연은 CLI 종료 대기(≈10ms~)뿐이다. 경위: `memory/trouble_shootings/core-infra.md`.

    ## 대안으로 기각한 것

    transport를 언제나 직접 만들어 `close()`를 부르는 안 — SDK는 자체 transport를 만들기 전에 옵션을 손본다
    (`_configure_can_use_tool`: 승인 콜백이 있으면 `permission_prompt_tool_name="stdio"`). 직접 만든 transport에는
    그 조정이 빠져 승인 게이트가 깨진다.

    ## 범위

    `query`가 SDK 원본(`_SDK_QUERY`)일 때만 안쪽을 직접 연다. 다른 것으로 바뀌어 있으면(테스트 대역) 그것을
    그대로 위임한다 — 이 래퍼가 고치는 것은 SDK 원본 `query()`의 결함이다. 안쪽 `aclose()`는 SDK가 상한을 둔
    `transport.close()`(최악 ~20s)를 기다리므로, 취소 경로에서는 handler의 정리 대기(`_RUN_TASK_CLEANUP_SECONDS`)가
    그 시간을 받는다.
    """
    if _InternalClient is None or query is not _SDK_QUERY:
        kw = {"transport": transport} if transport is not None else {}
        async for message in query(prompt=prompt, options=options, **kw):
            yield message
        return
    inner = _InternalClient().process_query(prompt=prompt, options=options, transport=transport)
    try:
        async for message in inner:
            yield message
    finally:
        await inner.aclose()

# [L-1] 알려진 종료형 ResultMessage subtype. 예상 밖 subtype이 와도 그 결과를 터미널로 다루고(`saw_result`) 경고만 남긴다 —
# 조기 종료 회귀 감시용이다. 터미널 판정을 subtype으로 게이팅하지 않는 이유: 비종료 subtype을 터미널로 보지 않으면 a10ba9a가 고친
# '턴 미종료 freeze'가 재발할 수 있다(§11). 터미널 뒤에도 run()은 끊지 않고 SDK가 스트림을 닫을 때까지 읽는다(`_SETTLE_STREAM_SECONDS` 머리말).
_TERMINAL_RESULT_SUBTYPES = {"success", "error_max_turns", "error_during_execution"}

# 프롬프트 본문에 "경로처럼 보이는 문자열"이 있는가 — `_augment_prompt`가 경로 확인 규칙을
# 덧붙일지 판단한다. **보수적으로** 절대경로 형태만 본다(Windows 드라이브 · POSIX 절대경로 ·
# `~/`). `src/main.c` 같은 상대경로까지 잡으면 거의 모든 프롬프트에 규칙이 붙어 잔소리가 된다.
_TEXT_PATH = re.compile(
    r"[A-Za-z]:[\\/][^\s\"'<>|]+"                # C:\proj\… · D:/proj/…
    r"|~/[^\s\"'<>|]+"                           # ~/Project/…
    r"|(?<![\w.:/])/[\w.\-]+(?:/[\w.\-]+)+"      # /home/user/… (2단계 이상)
)                                                # 앞의 (?<!…)가 URL(`https://…/a/b`)을 제외한다




# ── 서브에이전트 흐름제어 정책 ──
# DeepAssist는 서브에이전트를 **정의·통제하지 않는다**. 무엇을 어떻게 스폰할지는 Claude Agent
# SDK/모델이 결정한다(agents= 미지정 → SDK 기본 general-purpose 서브에이전트). DeepAssist의
# 역할은 오직 **흐름제어**다: (1) 메시지 스트림에서 서브에이전트 라이프사이클을 관측해 UI에
# 노출하고, (2) SDK가 서브에이전트를 백그라운드로 돌려 최종 ResultMessage가 먼저 나오더라도
# 남은 서브에이전트가 끝날 때까지 턴 종료(AGENT_COMPLETE)를 미룬다(drain).
#
# ★ 왜 기다려야 하는가(실측 2026-09-16, CLI 2.1.272): 백그라운드 서브에이전트의 완료는 **같은 CLI
#   프로세스 안에서** `task_notification`으로 모델을 다시 깨우는 방식으로만 돌아온다. 첫 ResultMessage
#   에서 `aclose()`하면 그 경로가 통째로 사라지고, 다음 턴의 `resume` 프로세스는 그 에이전트를
#   "이전 세션에서 끝나지 못함"으로만 알아 모델이 "아직 실행 중, 알림을 기다린다"를 **영원히 반복**한다
#   (TaskList/TaskOutput은 에이전트를 보지 못한다). 그래서 종료 게이트는 진행 중인 서브에이전트도
#   기다린다 — `docs/concepts/subagent-spawn-vs-harvest.html` §gate · §history(변천).
# 아래 예산은 **무활동 창**이다(SDK 스트림에 메시지가 올 때마다 연장). 서브에이전트가 종료를 영영 보고하지 않는 병리적
# 경우에만 발동하는 안전망이다. 이것으로 끊은 턴은 사용자에게 `turn_truncated` 오류로 알린다(`_truncation_notice`).
# ⚠ **벽시계 절대 상한을 두지 않는다**(2026-11-10 제거). 종전에는 첫 터미널 결과부터 3600s(`subagent._SUBAGENT_COLLECT_MAX_SECONDS`)로
#   클램프해, 진행을 계속 보고하며 **일하던** 병렬 서브에이전트 10개를 1시간에 일괄 `incomplete`로 버리고 예고문으로 턴을 끝냈다
#   (`tools/harness/subagent_parallel.py` 실측, 오류 프레임 없이 조용히). 멈춘 에이전트는 CLI의 stall watchdog(무진행 600s →
#   `failed` 알림, CLI 2.1.310)과 이 무활동 창이 끊고, 일하는 에이전트를 끝낼 권한은 사용자의 중지에만 있다.
_DRAIN_BUDGET_SECONDS = 1800.0   # 터미널 ResultMessage 이후 무활동 허용(초)

# CLI가 `session_state_changed: running`이라고 말하는 동안 턴을 열어 두는 **무활동 상한**(초). CLI는 진행 중 턴·살아 있는
# 서브에이전트·밀린 완료 알림이 하나라도 있으면 `running`을 유지하고 다 끝나야 `idle`을 낸다(실측 2026-11-09, CLI 2.1.310 —
# 병렬 3개가 한꺼번에 끝나도 `idle`은 후속 답변 ResultMessage **뒤에** 온다). 이 상한은 `idle`을 끝내 내지 않는 CLI 결함에
# 대한 안전망이다. 값은 SDK가 같은 질문("결과 뒤 running이 얼마나 이어지면 끝난 것으로 볼까")에 쓰는 기본값과 같게 둔다
# (`CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS` 기본 600000ms, SDK 0.2.174 `DEFAULT_RUN_END_CEILING_MS`).
_CLI_RUNNING_IDLE_SECONDS = 600.0

# ★ 턴을 끝내는 것은 SDK다 — 우리 게이트는 **입력을 닫을 시점**만 정한다(2026-11-09 재설계).
#   `_end_gate`가 "남은 일 없음"이라 해도 `aclose()`로 CLI를 죽이지 않는다. 추가 지시 입력을 닫고(`steer.close` — 문자열·승인
#   경로는 이미 닫혀 있다) **SDK가 스트림을 끝낼 때까지** 계속 읽는다. SDK는 입력이 끝나면 `wait_for_result_and_end_input`으로 CLI의
#   실행 종료(`session_state_changed: idle`, 상태를 안 내는 CLI면 자체 태스크 장부)를 기다린 뒤 stdin을 닫고, CLI는 스스로 끝난다
#   (SDK 0.2.174 `Query.stream_input`). SDK와 CLI는 한 패키지로 고정돼 함께 바뀌므로(`sdk_cli.py`) 그 판정은 늘 짝이 맞는다.
#   그래서 우리 판정(`_end_gate`의 장부·상태 해석·빈 결과 분류)이 CLI 변화로 틀려도 **결과는 잃지 않는다** — 늦게 온 후속 답변도
#   계속 읽어 최종 답변을 갱신하고, 틀린 판정의 대가는 "추가 지시 창이 일찍 닫힘" 하나로 줄어든다. 그 전에는 게이트가 곧 CLI의
#   사형 선고였고, CLI가 알림을 묶는 방식을 바꾸자 후속 답변이 죽었다(`tools/harness/subagent_parallel.py --fault`로 재현·고정).
#   우리가 CLI를 끊는 것은 넷뿐이다 — 사용자의 중지·끊김(handler 취소), drain 예산(`_DRAIN_BUDGET_SECONDS`·절대 상한), 입력을 닫은
#   뒤 SDK가 무활동 `_SETTLE_STREAM_SECONDS` 동안 스트림을 닫지 않을 때(SDK 결함 안전망 — 값은 SDK 기본 run-end ceiling과 같다), 그리고
#   **미종결 추가 지시의 무활동 상한**(`STEER_IDLE_SECONDS`, `steer_timeout`). 마지막 것이 입력 닫기로 끝나지 않는 이유: SDK는 입력 스트림에서
#   메시지를 하나 쓸 때마다 실행을 다시 열고(`_reopen_run` · `_result_received=False`) 그 메시지의 result가 와야만 다시 끝낼 수 있다. CLI가
#   추가 지시를 결과 없이 `queued`에 둔 채 멈추면 `idle`로도 끝나지 않아 입력만 닫으면 SDK ceiling(600s)까지 붙잡힌다 — 그래서 미종결 추가
#   지시가 있을 때만 종전처럼 180s에 끊는다(2026-11-09 리뷰 #1, SDK 0.2.174 `Query.stream_input`·`_on_session_state`). ⚠ 한계: CLI가 추가 지시를
#   `discarded`로 끝내면 항목이 종결돼 게이트 사유 `steer`가 서지 않으므로 이 경로가 아니라 `settle_timeout`(600s)으로 끝난다. CLI가 `discarded`
#   뒤 result나 `idle`을 내는지는 실측하지 않았다(미확인).
#   ⚠ 턴이 **끝나는 시점**은 어느 입력 형태든 SDK가 정한다(문자열 프롬프트도 `wait_for_result_and_end_input`을 띄운다) — `idle`을 끝내 내지 않는
#   CLI면 평범한 턴도 SDK ceiling까지 열린다. 그것은 SDK·CLI 고정의 대가이고, 아래 `_end_gate`의 "백그라운드 일이 있을 때만 상태를 본다"는
#   **우리 게이트가 거기에 더 얹지 않는다**는 뜻일 뿐 SDK의 대기를 없애지 못한다.
_SETTLE_STREAM_SECONDS = _CLI_RUNNING_IDLE_SECONDS

# [P0-B] aclose() 전에 진행 중인 **위임 왕복**을 정산할 유예(초). SDK 제너레이터를 닫으면
# task group teardown으로 도구 handler가 취소되어, 사용자 PC에서 실행 중이던 read/bash가
# CancelledError로 죽고 그 결과가 주인 없는 tool_result가 된다. 닫기 전에 기다려 준다.
_SETTLE_GRACE_SECONDS = 60.0




# 수집한 산출물을 모델에게 되먹여 **종합**시킬 때의 예산(초). 실패하면 원문 이어붙이기로 폴백한다.
_SYNTHESIS_BUDGET_SECONDS = 180.0
# drain 중 종료 게이트 재평가 주기(초). 스트림을 취소하지 않고 폴링하기 위한 창.
_DRAIN_POLL_SECONDS = 0.5

# run() 메시지 루프의 종료 사유 라벨. **"잡은 턴"과 "놓친 턴"을 로그 한 줄로 가르기 위한 것**이다.
# 예전엔 진입 로그("…drain 대기")만 있고 어떻게 끝났는지가 없어, 수집 안전망이 산출물을 확보하고
# 정상 종료한 턴인지 예산이 만료돼 뒤쪽 작업을 버린 턴인지를 사후에 판별할 수 없었다.
_LOOP_EXIT_LABELS = {
    "stream_end": "SDK 스트림 자연 종료",
    "drain_budget": "drain 예산 초과",
    "settle_timeout": "게이트 해제 뒤 SDK가 스트림을 닫지 않음",
    "steer_timeout": "미종결 추가 지시 무활동 상한",
}
# 예산이 끊은 종료 — 이 사유는 **작업을 버렸을 수 있다**는 뜻이라 WARNING으로 올리고 사용자에게도 알린다(`_truncation_notice`).
_LOOP_EXIT_TRUNCATED = ("drain_budget", "settle_timeout", "steer_timeout")


def _subject(word: str) -> str:
    """주격 조사를 붙인다 — 마지막 글자에 받침이 있으면 "이", 없으면 "가"(한글이 아니면 "이(가)")."""
    last = word[-1:] or " "
    if not "가" <= last <= "힣":
        return f"{word}이(가)"
    return f"{word}{'이' if (ord(last) - 0xAC00) % 28 else '가'}"


def _span(seconds: float) -> str:
    """사람이 읽는 기간 — 2분 미만은 초로(분으로 반올림하면 "0분"이 된다), 그 이상은 분과 남은 초로(150 → "2분 30초")."""
    total = int(round(seconds))
    if total < 120:
        return f"{total}초"
    mins, secs = divmod(total, 60)
    return f"{mins}분 {secs}초" if secs else f"{mins}분"


def _truncation_notice(exit_reason: str, n_agents: int, n_pending: int, *, recovered: int = 0) -> str | None:
    """예산이 끊은 턴을 사용자에게 알릴 문구. 끊은 턴이 아니면 None.

    로그 WARNING만 남기면 사용자는 예고문("결과가 아직 오지 않아 기다린다")만 받고 턴이 정상 완료로 끝난다 — 남은 서브에이전트는
    `finish_turn`이 `incomplete`로 닫아 "완료 알림 없이 멈춤"으로 보이고, 왜 끝났는지는 어디에도 없다(2026-11-10 재현,
    `tools/harness/subagent_parallel.py`). 루트 불변식 "오류는 사용자에게 도달해야 한다"를 따른다.
    `settle_timeout`·`steer_timeout`은 남은 서브에이전트·위임이 있을 때만 알린다 — 둘은 게이트가 "남은 일 없음"으로 판정한 뒤라 대개
    잃은 것이 없고(답변은 이미 받았다), 버려진 추가 지시는 `steer_status`가 칩으로 따로 알린다.
    `recovered`는 서버가 대신 회수해 답변에 쓸 **끝난** 에이전트의 결과 수다 — 있으면 "받지 못했다"로 끝내지 않고 그것으로 정리했다고
    밝힌다(잘린 에이전트의 결과는 회수 대상이 아니다, `transcript.harvest_from_transcripts` ③). 그래서 호출부는 회수가 끝난 뒤, 종합(최대
    `_SYNTHESIS_BUDGET_SECONDS`) 전에 부른다 — 회수 전에 보내면 "못 받았다" 카드 뒤에 회수한 결과로 쓴 답변이 이어졌다(2026-11-10 리뷰).
    `n_pending`은 루프를 끊은 시점의 위임 왕복 수다(정산 유예 뒤 남은 수가 아니다).
    """
    if exit_reason not in _LOOP_EXIT_TRUNCATED:
        return None
    left = [f"서브에이전트 {n_agents}개"] if n_agents else []
    left += [f"위임 도구 {n_pending}건"] if n_pending else []
    who = " · ".join(left)
    tail = (f"그 작업의 결과는 받지 못했고, 먼저 끝난 에이전트의 결과 {recovered}건으로 답변을 정리했습니다 — "
            f"빠진 범위가 필요하면 다시 요청하세요." if recovered else
            "그 작업의 결과는 받지 못했습니다 — 필요하면 범위를 나눠 다시 요청하세요.")
    if exit_reason == "drain_budget":
        return f"{_subject(who or '에이전트')} {_span(_DRAIN_BUDGET_SECONDS)} 동안 아무 진행도 보고하지 않아 턴을 끝냈습니다. {tail}"
    if not who:
        return None
    return f"{_subject(who)} 끝나지 않은 채 턴을 끝냈습니다({_LOOP_EXIT_LABELS[exit_reason]}). {tail}"

# 백그라운드 태스크 라이프사이클을 실어 오는 `system` 서브타입(SDK 0.2.x는 전용 클래스
# TaskStartedMessage 등으로도 준다 — 클래스명이 아니라 subtype으로 분기해 양쪽을 받는다).
_TASK_EVENT_SUBTYPES = frozenset((
    "task_started", "task_progress", "task_notification", "task_updated",
    "background_tasks_changed"))

# 한 턴에 기억할 메인 세션 tool_use id→도구명 매핑의 상한. 도구 실패(is_error) 로그에 **어떤
# 도구가** 실패했는지 붙이기 위한 것 — 특히 회수 도구(TaskOutput 등)가 승인 누락으로 거부되는
# 경우가 지금까지 본문만 남고 이름이 없어 원인을 못 갈랐다. 무한 증가를 막으려 상한을 둔다.
_TURN_TOOL_USE_CAP = 512








def _resolve_target(session: Session):
    """실행에 쓸 (프로바이더, 접속 정보). 클라 provider_config가 최우선.

    폴백 규칙(클라 입력 > 서버 `.env`)은 `llm/base.py`의 `resolve()` **한 곳**에 있고
    연결 테스트도 같은 함수를 지난다 — 테스트는 통과하는데 실행은 다른 곳으로 나가는
    오탐이 구조적으로 생길 수 없다(ADR-0003).

    모델만 마지막 폴백이 하나 더 있다: 클라도 프로바이더 `.env`도 비었으면
    `DEEPASSIST_MODEL`(LiteLLM `model_name`)을 쓴다.

    ⚠ **그 최종 폴백도 비어 있을 수 있다** — `config.DEEPASSIST_MODEL`에는 하드코딩
      기본값이 없다(빈 값은 빈 값으로 둔다). 그때 `ANTHROPIC_MODEL=""`이 SDK로 나가고
      CLI가 자기 기본 Anthropic 모델명을 요청해 **LiteLLM에서 404**가 난다. 여기서
      임의의 모델명을 채워 넣지 말 것 — 그건 오설정을 "모르는 모델로 도는" 상태로
      바꿔 감추는 것이다. 대신 사실을 경고로 남겨 `.env`/설정 패널을 보게 만든다.
    """
    provider, target = llm_registry.resolve(session.provider_config)
    if not target.model:
        target = dataclasses.replace(target, model=config.DEEPASSIST_MODEL)
    if not target.model:
        logger.warning("실행 모델이 비었다 — 클라 설정·프로바이더 .env·DEEPASSIST_MODEL이 "
                       "모두 비어 있다(provider=%s). SDK가 기본 Anthropic 모델명을 요청해 "
                       "LiteLLM에서 404가 날 것이다 — 설정 패널의 모델 또는 .env를 채울 것",
                       provider.id)
    return provider, target


# 실행 오류 분류 — **원인이 확정되는 것만** 사람 말로 바꾼다(추측 금지).
# 순서가 곧 우선순위다: quota 오류는 보통 429로도 오므로 rate limit보다 앞에 둔다.
#
# ⚠ Claude Code는 업스트림 오류 **문구를 매칭해** 자동 재시도·기능 비활성을 수행한다.
#   여기서 하는 것은 UI 안내를 덧붙이는 것뿐이고 SDK가 받는 응답 본문은 건드리지 않는다.
#   그리고 예외 원문은 **지우지 않는다** — 분류가 틀렸을 때 유일한 진단 수단이다.
# ⚠ **HTTP 상태 코드는 맨 substring으로 넣지 않는다 — `_status()`로 넣는다.** 오류 원문에는 숫자가 많다(게이트웨이 주소의 포트 ·
#   토큰 수 · 요청 id · 소요 시간). 맨 "429"가 `127.0.0.1:42915`에 걸려 HTTP 500을 "요청 제한(429)"으로 안내했다(2026-11-10 실제
#   VSCode 확인 중 — 같은 500이 포트 36393에서는 agent_error). 맨 "401"은 토큰 수 "140100"에 걸렸다(아래 순서 주석의 원인).
def _status(code: int) -> "re.Pattern[str]":
    """HTTP 상태 코드를 **홀로 선 숫자**로만 찾는 패턴 — 앞뒤에 글자·숫자가 붙거나 앞이 `.`·`:`·`/`·`-`(주소·포트·소수·id 조각)면 아니다.

    맞는 것: "API Error: 429" · "Error code: 429 -" · "HTTP 401 unauthorized" · "status_code=401" · "(429)".
    아닌 것: "127.0.0.1:42915" · "…:429" · "40100 tokens" · "req_9f404ab" · "1.429s".
    """
    return re.compile(rf"(?<![\w.:/-]){code}(?![\w.])")


def _hint_matches(hint, lowered: str) -> bool:
    return bool(hint.search(lowered)) if isinstance(hint, re.Pattern) else hint in lowered


_ERROR_HINTS: tuple[tuple[str, tuple, str], ...] = (
    # ⚠ **맨 앞에 둔다.** 이건 LLM 응답 오류가 아니라 **SDK↔CLI 스트림 자체가 끊긴 것**이라
    #   아래 항목들과 성격이 다르고, 문구도 겹치지 않는다(예산·컨텍스트·401/404 어디에도
    #   걸리지 않는다). 2026-09-03 대규모 코드 리뷰 중 실제로 발생했고, 그때는 이 항목이
    #   없어 code=agent_error·안내 문구 없음으로 나갔다 — 사용자는 영문 예외 원문만 봤다.
    #   판정·조치는 `docs/observability/sdk-stream-broken.html`.
    ("sdk_stream_broken",
     ("maximum buffer size", "failed to decode json", "jsondecodeerror"),
     "에이전트 스트림이 끊겨 턴이 중단됐습니다 — 한 번에 오간 출력이 너무 컸거나(SDK stdout "
     "프레임 상한) 스트림이 깨진 경우입니다. 읽는 범위를 좁혀 다시 시도하고"
     "(read는 파일 일부만 · grep은 include로 범위 축소 · glob은 하위 폴더로), "
     "**새 대화로 시작하세요** — 같은 대화를 이어가면 직전 히스토리를 매 턴 다시 보냅니다."),
    # 복원(Phase 2)·연결 간 resume에서 서버에 그 세션 기록이 없다 — CLI가 resume을 거절한다.
    # 실측 원문(설계 §12 S4 음성 대조, CLI 2.1.294): "No conversation found with session ID: <sid>".
    # run()이 이 코드를 보면 resume 대상을 비워 다음 메시지가 새 대화로 시작한다.
    ("resume_not_found",
     ("no conversation found",),
     "이전 대화 기록을 서버에서 찾지 못해 이어가지 못했습니다 — 이 메시지부터 새 대화로 처리합니다. "
     "같은 요청을 다시 보내 주세요."),
    ("llm_budget_exceeded",
     ("insufficient_quota", "exceeded your current quota", "billing", "budget"),
     "예산·쿼터가 소진되었습니다 — 사용 중인 API Key의 잔액/한도를 확인하세요."),
    # auth보다 앞에 둔다. 종전에는 auth 항목의 맨 substring "401"이 컨텍스트 초과 메시지의 토큰 수("… resulted in 140100
    #   tokens …")에 걸려 "API Key를 확인하세요"가 나갔고, 이 순서가 그 우회였다. 원인(맨 substring)은 `_status()`로 없앴다 —
    #   순서는 더 구체적인 원인이 먼저라는 이유로 그대로 둔다.
    # 문구가 백엔드마다 다르므로 관측된 형태를 모두 싣는다: Anthropic 포맷("prompt is too
    # long")·OpenAI/vLLM("maximum context length"·"context_length_exceeded")·LiteLLM
    # (ContextWindowExceededError)·CLI 자체 판정("context window"·"input is too long for
    # requested model" — claude cli 2.1.251의 판별 함수와 같은 문자열).
    ("llm_context_length_exceeded",
     ("prompt is too long", "input is too long for requested model", "context window",
      "context length", "context_length_exceeded", "contextwindowexceeded",
      "maximum context", "too many tokens", "reduce the length of the messages"),
     "대화가 길어져 모델의 컨텍스트 한도를 넘었습니다 — 채팅 새로고침(새 대화)으로 히스토리를 "
     "비우고 다시 시도하세요. 같은 요청에서 반복되면 한 번에 읽는 범위를 좁히세요"
     "(read의 start_line/end_line · grep의 max_matches · glob의 limit)."),
    ("llm_auth_failed",
     (_status(401), "unauthorized", "invalid api key", "invalid_api_key", "authentication_error"),
     "LLM 인증에 실패했습니다 — 설정 패널의 API Key를 확인하세요."),
    ("llm_rate_limited",
     (_status(429), "rate limit", "rate_limit"),
     "요청이 일시적으로 제한되었습니다(429) — 잠시 후 다시 시도하세요."),
    # CLI는 백엔드 404를 결과 텍스트로 바꿔 돌려준다(CLI 2.1.29x 원문: "There's an issue with the selected model
    # (claude-opus-5-5). It may not exist …", 2026-10-26). 괄호의 이름이 claude-…이면 실행 모델이 비어 CLI 기본값이 나간 것이다.
    ("llm_model_not_found",
     (_status(404), "model not found", "does not exist", "issue with the selected model"),
     "모델을 찾을 수 없습니다 — LiteLLM의 model_name과 선택한 모델이 일치하는지 확인하세요. "
     "오류의 모델명이 claude-로 시작하면 실행 모델이 비어 CLI 기본 모델이 요청된 것입니다 — "
     "설정 패널에서 모델을 고르거나 서버 .env의 DEEPASSIST_MODEL을 채우세요."),
)


# 오류가 **예외로 올라오지 않고** 터미널 ResultMessage로 오는 경로의 문구. subtype만으로는
# 사용자가 무엇을 해야 할지 알 수 없다("error_during_execution"을 보여줘 봐야 소용없다).
_RESULT_ERROR_HINTS = {
    "error_max_turns": "턴 한도에 도달해 중단됐습니다 — 요청을 더 작게 나눠 다시 시도하세요.",
    "error_during_execution": "에이전트 실행 중 오류로 턴이 끝났습니다.",
}


def _classify_error_text(text: str) -> tuple[str, str]:
    """(에러 코드, 안내 문구). 확정할 수 없으면 ("agent_error", "").

    예외 경로와 터미널 ResultMessage 경로가 **같은 표를 공유**한다 — 갈라 두면 한쪽에만
    분류를 추가하는 드리프트가 난다(컨텍스트 초과가 실제로 두 경로 모두로 온다).
    """
    lowered = text.lower()
    for code, hints, message in _ERROR_HINTS:
        if any(_hint_matches(hint, lowered) for hint in hints):
            return code, message
    return "agent_error", ""


def _log_cli_stderr_tail(session: Session, reason: str) -> None:
    """턴이 오류로 끝났을 때 **CLI 서브프로세스 stderr의 꼬리**를 남긴다.

    SDK 예외 문구만으로는 원인이 갈리지 않는다. 특히 stdout 프레임 상한(1MB) 초과는
    "누가 그렇게 큰 프레임을 만들었나"가 예외에 실려 오지 않는다 — 상한을 넘긴 버퍼는
    SDK가 그 자리에서 버리고 길이만 알려주기 때문이다. CLI가 stderr로 흘린 마지막 줄들이
    그 시점 CLI가 무엇을 하고 있었는지 보여주는 유일한 창이다.

    ⚠ **진단이 예외를 내면 안 된다** — 여기서 새면 아래 finish_turn(종료 통지 1회)이 통째로
    날아가고 UI가 '실행 중'에 잠긴다. 그래서 통째로 감싼다.
    """
    try:
        tail = session.cli_stderr_tail()
        if not tail:
            logger.warning("CLI stderr 없음 (원인=%s) — 콜백이 이번 턴에 한 줄도 받지 못했다. "
                           "SDK가 stderr 콜백을 지원하지 않거나 CLI가 조용히 죽은 경우다(§11)",
                           reason)
            return
        logger.warning("CLI stderr 마지막 %d줄 (원인=%s):\n%s",
                       len(tail), reason, "\n".join(tail))
    except Exception:                           # noqa: BLE001 — 진단이 종료 통지를 막지 않는다
        logger.exception("CLI stderr 꼬리 로깅 실패 — 오류 통지는 계속 진행한다")


def _classify_agent_error(exc: BaseException) -> tuple[str, str]:
    """(에러 코드, 안내 문구). 예외 타입명까지 포함해 판정한다."""
    return _classify_error_text(f"{type(exc).__name__}: {exc}")


_IMAGE_REJECT_HINTS = (_status(400), "image", "multimodal", "vision")


def _image_model_error(session: Session, code: str, text: str) -> tuple[str, str] | None:
    """이미지가 실린 대화에서 비전을 못 보는 모델로 바꾼 턴이 업스트림에서 거절됐는가 → (코드, 안내). 아니면 None.

    CLI는 기록의 이미지를 매 요청 다시 싣는다. 그래서 비전 모델로 이미지를 읽은 대화에서 `VISION_MODELS` 밖의 모델로 바꾸면 그 모델을
    쓰는 한 매 턴 업스트림이 거절한다(설계 Q3, 2026-11-17 `tools/harness/image_e2e.py` S1 — 비전 모델로 되돌리면 같은 대화가 이어진다).
    판정은 업스트림 문구가 아니라 **서버가 아는 사실**로 한다 — 운영 vLLM·LiteLLM의 문구는 아직 재지 않았다(설계 D12):
    ① 표(`_ERROR_HINTS`)의 다른 원인으로 분류되지 않았다 ② 이 대화에 이미지를 넘겼다(`Session.conversation_images` — 복원한 기록의 이미지
    포함) ③ 이 턴의 모델은 `VISION_MODELS` 밖이다 ④ 오류가 400이거나 이미지·멀티모달·비전을 말한다.
    ⚠ 압축으로 기록에서 이미지가 빠진 대화도 ②는 남는다 — ④가 함께 맞아야 하므로 다른 400을 이 안내로 덮는 일은 드물고, 원문은 안내 뒤에 남는다.
    """
    if code != "agent_error" or session.conversation_images <= 0 or not config.image_input_enabled():
        return None
    if config.vision_allowed(session.turn_model):
        return None
    lowered = text.lower()
    if not any(_hint_matches(h, lowered) for h in _IMAGE_REJECT_HINTS):
        return None
    names = [m for m in config.VISION_MODELS if m != "*"][:5]
    choices = f"({', '.join(names)})" if names else ""
    logger.warning("이미지가 실린 대화에서 비전을 못 보는 모델 %r로 보낸 턴이 거절됐다 — 대화의 이미지 %d장",
                   session.turn_model, session.conversation_images)
    return "llm_image_unsupported", (
        f"이 대화에는 이미지가 들어 있는데 지금 모델({session.turn_model or '기본 모델'})은 이미지를 볼 수 없어 요청이 거절됐습니다 — "
        f"이 대화를 이어가려면 설정 패널에서 이미지를 볼 수 있는 모델{choices}로 바꾸고, 지금 모델을 계속 쓰려면 채팅 새로고침(새 대화)으로 "
        f"세션을 초기화한 뒤 다시 보내세요. 이 대화에서 지금 모델로는 매 턴 같은 오류가 납니다.")


def _unserializable_keys(payload: dict) -> list[str]:
    """페이로드에서 **JSON으로 나갈 수 없는 최상위 키**를 골라낸다(진단 전용).

    실패했을 때 "무엇이 문제였나"를 로그 한 줄로 끝내기 위한 것이다. 이것이 없으면 다음
    사람은 `TypeError: Object of type X is not JSON serializable`만 보고 페이로드 전체를
    뒤져야 한다. ⚠ 서버 직렬화와 **같은 조건**으로 검사한다: Starlette `WebSocket.send_json`은
    `json.dumps(data, separators=..., ensure_ascii=False)`이고 `allow_nan`을 끄지 않는다 —
    즉 NaN/Infinity는 여기서 통과하지만 클라 `JSON.parse`가 거부한다. 그 경우도 잡히도록
    `allow_nan=False`로 **더 좁게** 본다(진단이므로 과검출이 미검출보다 낫다).
    """
    bad = []
    for key, value in (payload or {}).items():
        try:
            json.dumps(value, ensure_ascii=False, allow_nan=False)
        except Exception:                       # noqa: BLE001 — 진단이 예외를 내면 안 된다
            bad.append(key)
    return bad


# CLI `init`의 스킬 목록 로그에 싣는 이름 수 상한 — 내장 스킬만 16개(CLI 2.1.294 실측)라 보통 다 들어간다.
_CLI_SKILLS_LOG_MAX = 60


def _log_cli_skills(data) -> None:
    """이 턴에 CLI가 로드한 스킬·슬래시 명령·플러그인을 INFO 한 줄로 남긴다(턴당 1회 — 호출부가 가드).

    Skills UI 설계(`docs/design/skills-ui.html` §12 0단계)의 판별 수단이다. 스킬 기능은 "CLI가 무엇을
    로드했는가"에 기대는데 그것은 SDK·CLI 버전과 서버 설정(`setting_sources`·`plugins`)이 정한다 —
    한 번 재고 버리는 대신 매 턴 남겨 상향 때마다 드러나게 한다. 2026-10-11 실측에서 설계의 전제
    ("지금 스킬 0개")가 틀렸던 것(내장 16개)도 이 정보로 갈렸다.
    ⚠ 검증(§11): `init` data의 키(`skills`·`slash_commands`·`plugins`)와 형태는 SDK 0.2.165 · CLI 2.1.294
      실측이다. 형태가 다르면 조용히 비우지 않고 그 사실을 남긴다. `claude_code_version`(이 턴에 실제로 돈 CLI)은
      CLI 2.1.303·2.1.310 실측(2026-10-26) — 버전 고정(`sdk_cli`)이 지켜지는지 턴마다 보는 자리다.
    """
    if not isinstance(data, dict):
        logger.info("CLI init — data 없음(%s) · 스킬 목록을 읽지 못했다", type(data).__name__)
        return

    def names(key: str) -> list[str] | None:
        v = data.get(key)
        if not isinstance(v, list):
            return None
        out = []
        for x in v:
            if isinstance(x, str):
                out.append(x)
            elif isinstance(x, dict) and isinstance(x.get("name"), str):
                out.append(x["name"])
        return out

    skills, slash, plugins = names("skills"), names("slash_commands"), names("plugins")

    def fmt(v: list[str] | None) -> str:
        if v is None:
            return "필드 없음"
        shown = ", ".join(v[:_CLI_SKILLS_LOG_MAX])
        more = f" 외 {len(v) - _CLI_SKILLS_LOG_MAX}개" if len(v) > _CLI_SKILLS_LOG_MAX else ""
        return f"{len(v)}개 [{shown}{more}]"

    logger.info("CLI init — CLI %s · 스킬 %s · 슬래시 명령 %s · 플러그인 %s",
                data.get("claude_code_version") or "?",
                fmt(skills), "필드 없음" if slash is None else f"{len(slash)}개", fmt(plugins))


def _warn_tool_search(data) -> None:
    """CLI가 이번 턴에 MCP 도구를 지연 로딩(ToolSearch 모드)하면 WARNING을 남긴다.

    `build_agent_env`가 `ENABLE_TOOL_SEARCH=false`로 끄므로 정상이면 불리지 않는다. 그 노브를 CLI가 바꾸거나
    무시하면 대화 첫 턴에 우리 도구가 tools에서 빠져 "예고만 하고 도구 0으로 종료"가 재발한다 — 그 턴은
    barren 판정상 대화 턴(INFO)이라 이 줄이 없으면 아무 경고도 남지 않는다.
    ⚠ 검증(§11): `init.tools`에 `ToolSearch`가 있는 것은 지연 로딩이 켜졌을 때뿐이다(CLI 2.1.303·2.1.310 ·
      노브 켬/끔 실측, 2026-10-26 `tools/harness/tool_search_probe.py`).
    """
    tools = data.get("tools") if isinstance(data, dict) else None
    if isinstance(tools, list) and "ToolSearch" in tools:
        logger.warning("CLI가 MCP 도구를 지연 로딩한다(init.tools에 ToolSearch) — 첫 요청에 워크스페이스 도구가 "
                       "실리지 않아 모델이 도구 없이 예고만 하고 끝날 수 있다. ENABLE_TOOL_SEARCH=false가 먹지 않았다"
                       "(/api/health의 sdk_version·cli로 실행 CLI가 requirements.txt 고정 버전의 동봉 CLI인지 확인)")


# 스킬 id 형식 — `<네임스페이스>:<디렉토리 이름>`. deepassist = 운영자 기본 스킬, mine = 사용자 스킬(2단계).
# CLI 내장 스킬(`code-review` 등)은 이 형식이 아니다 — 칩 경로로는 실행할 수 없다(설계 D14).
_SKILL_ID_RE = re.compile(r"^(deepassist|mine):[a-z0-9][a-z0-9-]{0,47}$")


def _turn_prompt_context(session) -> str | None:
    """스킬 턴에서 `UserPromptSubmit` 훅으로 실을 이번 턴의 추가 맥락 — 복원 뒤 중단 안내 · 되돌리기 피드백.

    스킬 턴은 슬래시가 프롬프트 0번 위치여야 디스패치되므로 프롬프트 앞에 붙일 수 없다(`hooks.py` 머리말). 일반 턴은 같은 글을
    `_augment_prompt`가 프롬프트 앞에 붙인다. 두 경로가 **같은 상태**를 읽는다 — `_build_options`(이 함수)가 먼저 돌고
    `_augment_prompt`가 곧바로 이어서 상태를 비운다(사이에 await가 없다). 비운 뒤의 `_synthesize`는 다시 싣지 않는다.
    """
    if not session.turn_skill_plugin:
        return None
    notes = [INTERRUPTED_TURN_NOTE if session.restored_interrupted else None,
             change_feedback_note(session.change_feedback)]
    return "\n\n".join(n for n in notes if n) or None


def _plugins_option(session) -> list[dict] | None:
    """이 턴에 SDK로 넘길 `plugins`. 스킬 턴이 아니면 None — 그때 `opts`에 키를 넣지 않는다(설계 D2).

    SDK 없이 도는 순수 함수다(`llm/env.py`를 뗀 이유와 같다 — `_build_options`는 SDK 없이 부를 수 없다).
    값은 `run()`이 검증을 통과시킨 그 턴에만 있다(`Session.turn_skill_plugin`, `begin_turn`이 비운다).
    """
    path = getattr(session, "turn_skill_plugin", None)
    return [{"type": "local", "path": path}] if path else None


def _skill_rejection(session) -> str | None:
    """이 턴의 스킬을 쓸 수 없으면 사용자에게 보일 사유, 쓸 수 있으면 None(그리고 플러그인 경로를 정한다).

    캐시만 본다(재스캔하지 않는다 — 루프 IO). 카탈로그는 접속 때 다시 훑은 것이다.
    """
    sid = session.turn_skill
    shown = sid if len(sid) <= 80 else sid[:77] + "…"
    if not _SKILL_ID_RE.match(sid):
        return f"스킬 이름 형식이 맞지 않습니다: {shown}"
    catalog = getattr(session, "skill_catalog", None)
    if catalog is None or not catalog.enabled:
        return "이 서버에서는 스킬 기능이 꺼져 있습니다."
    if sid.startswith("mine:"):
        us = getattr(session, "user_skills", None)
        if us is None:
            return "이 서버는 내 스킬을 받지 않습니다."
        if us.dir is None:
            return "내 스킬 동기화가 아직 끝나지 않았습니다 — 잠시 뒤 다시 보내세요."
        if not us.has(sid):
            return (f"내 스킬에 없는 스킬입니다: /{shown} — 폴더에서 지웠거나 서버가 거부했습니다"
                    f"(설정 패널의 내 스킬 목록 참조).")
        session.turn_skill_plugin = us.pin()
        return None
    path = catalog.plugin_path()
    if not catalog.has(sid) or path is None:
        return (f"서버에 없는 스킬입니다: /{shown} — 운영자가 바꿨을 수 있습니다. "
                f"다시 연결하면 목록이 새로 고쳐집니다.")
    session.turn_skill_plugin = path
    return None


_APPROVAL_INPUT_PREVIEW = 2000


def approval_request_payload(rid: str, tool_name: str, input_data, timeout: float) -> dict:
    """승인 게이트 요청 payload — webview 승인 카드(`handleApprovalRequest`)와의 계약.

    `id`는 브리지가 응답을 짝짓는 키, `request_id`는 카드가 자신을 찾는 키다(같은 값). 카드는 원래 Plan Mode 승인용으로
    만들어져 `title`·`summary`를 그린다 — 도구 이름과 인자를 여기에 담는다. 무응답 처리는 `on_timeout`(거부)으로 알린다.
    `access`(위임 도구만 — `tools.registry.DELEGATED_ACCESS`: read · write · exec · web)는 카드가 파일 줄 · 거부 문구를 도구의 성격에 맞게 고르는 근거다
    (2026-11-28 — 읽기 도구에도 "예상 수정 파일" · "중단"이 보였다). 필드 추가만 — 구버전 확장은 무시하고 종전 문구를 그린다.
    """
    try:
        shown = json.dumps(input_data, ensure_ascii=False, indent=2, default=str)
    except (TypeError, ValueError):
        shown = repr(input_data)
    if len(shown) > _APPROVAL_INPUT_PREVIEW:
        shown = shown[:_APPROVAL_INPUT_PREVIEW] + "\n…(생략)"
    bare = str(tool_name).split("__")[-1]
    files = [input_data[k] for k in ("file_path", "path") if isinstance(input_data, dict) and isinstance(input_data.get(k), str)]
    extra = {"access": DELEGATED_ACCESS[bare]} if bare in DELEGATED_ACCESS else {}
    return {
        **extra,
        "id": rid, "request_id": rid,
        "tool_name": tool_name, "input": input_data,
        "title": f"도구 실행 승인 — {bare}",
        "summary": f"`{tool_name}`\n\n```json\n{shown}\n```",
        "estimated_files": files,
        "timeout_seconds": int(timeout),
        "on_timeout": "reject",
    }


_AUTH_STATUSES = frozenset((401, 403))


def _is_reported_result_error(exc: BaseException, last_failed: bool) -> bool:
    """SDK가 스트림 끝에 던진 예외가 **이미 받은 오류 결과의 부산물**인가. ⚠ 검증(§11)

    CLI는 실패한 실행을 `is_error` ResultMessage로 알린 뒤 0이 아닌 코드로 끝나고, SDK(0.2.174+)는 그 종료를 `ResultError`
    (`ProcessError` 하위, 같은 결과를 싣는다)로 던진다. 그 결과는 `_translate`가 이미 `MT.ERROR`로 전했으므로 다시 오류로 다루면
    같은 실패가 두 번 보인다. 이전 설계는 게이트 해제 즉시 `aclose()`해 이 예외를 보지 못했다 — 스트림을 자연 종료까지 읽게 되며
    정상 경로가 됐다(2026-11-09). 클래스 이름으로 판정한다(SDK 미설치에서도 import 없이). 마지막 결과가 실패가 **아니면** 진짜
    충돌이므로 그대로 올린다.
    맨 `ProcessError`(종료 코드 1)도 같은 부산물로 본다 — SDK는 오류 결과 뒤에 **다른 프레임이 끼면** `ResultError`로 바꾸지 못하고
    맨 예외를 낸다(SDK 0.2.174 `Query._read_messages`의 `_last_error_result` 초기화). 추가 지시 tap이 lifecycle 프레임을 흘리던 때
    정확히 그렇게 됐다(`steer.is_lifecycle_frame`). 그 frame 규칙은 SDK·CLI가 바꿀 수 있으므로 타입이 아니라 "이미 전한 오류 결과
    뒤의 종료 코드 1"로도 받는다.
    """
    if not last_failed:
        return False
    name = type(exc).__name__
    return name == "ResultError" or (name == "ProcessError" and getattr(exc, "exit_code", None) == 1)


def _result_origin(msg) -> str:
    """ResultMessage가 어떤 입력에서 나왔는가(`origin.kind`) — 관측용. ⚠ 검증(§11)

    SDK 0.2.174 `ResultMessage.origin`: 사용자 프롬프트면 `None`, 완료 알림이 깨운 턴이면 `{"kind": "task-notification", …}`.
    판정에 쓰지 않는다(필드가 없는 SDK에서도 같은 판정이 나와야 한다) — 로그에 "어느 알림의 결과인가"를 남길 뿐이다.
    """
    origin = getattr(msg, "origin", None)
    if isinstance(origin, dict):
        return str(origin.get("kind") or "")
    kind = getattr(origin, "kind", None)
    return str(kind) if kind else ""


def _note_cli_state(session: Session, data) -> None:
    """`system/session_state_changed` — CLI 자신의 실행 상태(`running`·`idle`·`requires_action`). ⚠ 검증(§11)

    `llm/env.py`가 `CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS=1`로 받기로 한 프레임이다(SDK 0.2.174 · CLI 2.1.310 실측:
    `data.state`). `_end_gate`의 `cli_running` 근거. 상태 문자열이 아니면 무시한다 — 모르는 형태를 `running`으로 오해해
    턴을 붙잡지 않도록(상태 미보고와 같게 장부 판정으로 떨어진다).
    """
    state = data.get("state") if isinstance(data, dict) else None
    if not isinstance(state, str) or not state:
        return
    if state != session.cli_state:
        logger.debug("CLI 상태 %s → %s", session.cli_state or "-", state)
    session.cli_state = state


async def _relay_api_retry(session: Session, data) -> None:
    """CLI의 LLM 재시도(`system/api_retry`)를 사용자와 운영 로그에 알린다 — **오류 상태별 턴당 1회**.

    CLI는 업스트림 오류에 스스로 재시도한다(재시도 결정은 CLI 몫 — 여기서 바꾸지 않는다). 그동안 스트림에는
    `api_retry`만 오는데, 이것을 "미처리 subtype" INFO로만 남기던 때는 401 하나에 **턴이 약 3분** 아무 표시 없이
    돌았다(2026-11-04 `tools/harness/server_stability.py` 실측: CLI 2.1.310 · 401에 192초). 사용자에게는 무응답이고
    다시 보내면 `busy`이며, 기본 로그 레벨(WARNING)에서는 마지막 오류 전까지 서버 로그에도 흔적이 없었다.

    - 채팅에는 `status_update` 한 줄(구버전 클라도 그리는 기존 타입) · 서버에는 WARNING 한 줄. 같은 상태의 반복 시도는
      다시 알리지 않는다(시도마다 한 줄이면 대화가 덮인다). 최종 오류는 종전대로 `ResultMessage` → `MT.ERROR`가 맡는다.
    - 문구는 누가 재시도하든 참이다 — 서브에이전트의 재시도가 섞여도 "LLM 요청을 재시도 중"은 거짓이 아니다.
    ⚠ 검증(§11): 필드(`attempt`·`max_retries`·`retry_delay_ms`·`error_status`·`error`)는 CLI 2.1.310 번들에서 읽었다.
      형태가 다르면 아는 것만 싣는다.
    """
    if not isinstance(data, dict):
        data = {}
    status = data.get("error_status")
    key = str(status)
    if key in session.turn_api_retry_statuses:
        return
    session.turn_api_retry_statuses.add(key)
    attempt, max_retries = data.get("attempt"), data.get("max_retries")
    logger.warning("LLM 요청 실패 — CLI가 재시도한다 (HTTP %s · 시도 %s/%s · 다음 %sms 뒤): %s",
                   status, attempt, max_retries, data.get("retry_delay_ms"), str(data.get("error") or "")[:300])
    label = f"HTTP {status}" if isinstance(status, int) and not isinstance(status, bool) else "응답 없음"
    limit = f" · 최대 {max_retries}회" if isinstance(max_retries, int) and not isinstance(max_retries, bool) else ""
    hint = (" 인증 오류라 재시도로 풀리지 않을 수 있습니다 — 중지한 뒤 API 키·LiteLLM 설정을 확인하세요."
            if status in _AUTH_STATUSES else " 오래 걸리면 중지할 수 있습니다.")
    await session.send(MT.STATUS_UPDATE, {
        "message": f"LLM 요청이 실패해 자동으로 재시도하는 중입니다 ({label}{limit}).{hint}"})


_CONTEXT_INPUT_FIELDS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
_QUIET_CLI_STATUSES = (None, "requesting")


def _request_input_tokens(usage) -> int:
    """한 LLM 요청의 `usage` → 그 요청이 컨텍스트 창에서 차지한 입력 토큰. 읽지 못하면 0.

    캐시 필드를 더하는 이유는 `turn_summary.format_usage`와 같다 — 캐시된 토큰은 `input_tokens`에서 빠지지만 창은
    그대로 차지한다. dict와 객체 어느 형태로 와도 읽고, 정수가 아닌 값은 버린다(⚠ 검증(§11)).
    """
    total = 0
    for key in _CONTEXT_INPUT_FIELDS:
        value = usage.get(key) if isinstance(usage, dict) else getattr(usage, key, None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            total += value
    return total


async def _note_context_usage(session: Session, usage) -> None:
    """메인 대화의 요청 하나가 쓴 입력 토큰을 기록하고, 창의 `CONTEXT_WARN_PERCENT`% 이상이면 채팅에 알린다 — **턴당 1회**.

    한도를 넘으면 그 턴은 오류로 끝난다(CLI의 반응형 압축이 받아내지 못하면 이후 매 턴 같은 자리에서 실패한다). 그 전에
    사용자가 범위를 좁히거나 새 대화로 옮길 수 있게 하는 사전 안내다(2026-11-17 사용자 지시). 압축·재시도는 CLI가 한다 —
    여기서는 관측과 표시만 한다.

    - **요청 단위 usage만 읽는다.** 출처는 스트림 이벤트 `message_start.message.usage` · `message_delta.usage`와
      `AssistantMessage.usage`다. 같은 요청의 값이 여러 번 오므로 최댓값만 남는다. `ResultMessage.usage`는 쓰지 않는다 —
      턴 전체 누적일 수 있어 점유를 과대평가한다(`turn_summary` 머리말).
    - **창을 아는 턴에서만 알린다.** 창은 이 턴의 프로바이더 노브다(`session.context_window`, `_build_options`가 채운다).
      노브가 비면 서버는 실제 서빙 길이를 모르고, CLI가 가정한 200,000으로 비율을 말하면 거짓이 된다.
    - **메인 대화만 본다.** 호출부(`_translate`)가 `parent_tool_use_id`가 있는 메시지를 넘기지 않는다. 서브에이전트는
      자기 컨텍스트가 따로 있어, 그 점유를 "이 대화"의 비율로 말하면 거짓이다.
    ⚠ 검증(§11): 게이트웨이에 따라 `message_start`의 `input_tokens`가 0이고 `message_delta`에만 실린다. 스트림 이벤트는
      `DEEPASSIST_STREAM_PARTIAL=1`(기본)일 때만 온다 — 끈 서버에서 게이트웨이가 `AssistantMessage.usage`에도 입력 토큰을
      싣지 않으면 이 안내는 나가지 않는다(턴 요약의 `컨텍스트` 조각이 비는 것으로 드러난다).
      실측: `tools/harness/context_overflow.py`(`--usage-at delta` 포함). 고정: `tests/test_context_window.py`.
    ⚠ 한 번에 큰 내용이 들어와 기준 아래에서 곧바로 한도를 넘는 경우에는 앞선 요청이 없어 이 안내가 먼저 나갈 수 없다.
    """
    tokens = _request_input_tokens(usage)
    if tokens <= 0:
        return
    session.turn_context_tokens = tokens
    session.turn_context_peak = max(session.turn_context_peak, tokens)
    window, percent = session.context_window, config.CONTEXT_WARN_PERCENT
    if window <= 0 or percent <= 0 or session.turn_context_warned or tokens * 100 < window * percent:
        return
    session.turn_context_warned = True
    used = tokens * 100 // window
    logger.warning("컨텍스트 점유 %d%% — 요청 입력 %d / 창 %d 토큰(경고 기준 %d%%). 한도를 넘으면 턴이 오류로 끝난다",
                   used, tokens, window, percent)
    await session.send(MT.STATUS_UPDATE, {
        "message": f"컨텍스트 사용량이 한도의 {used}%입니다 ({tokens:,} / {window:,} 토큰). 한도에 가까워지면 대화 앞부분이 "
                   f"자동으로 요약되고, 그래도 넘으면 오류로 끝날 수 있습니다 — 한 번에 읽는 범위를 좁히거나, 여기까지의 "
                   f"결과를 정리해 새 대화에서 이어가세요."})


async def _relay_cli_status(session: Session, data) -> None:
    """CLI의 진행 상태(`system/status`)에서 "압축 중"만 채팅에 알린다 — 압축 한 번에 한 줄, 일시 표시.

    요약 요청은 수 초~수십 초 걸리고 그동안 스트림에는 아무것도 오지 않는다. `transient`라 타임라인에 남지 않고, 끝나면
    `_relay_compaction`의 한 줄이 남는다. 문구는 누구의 대화인지 말하지 않는다 — 서브에이전트의 압축이 같은 스트림으로
    올 수 있다(미확인, 루트 `CLAUDE.md` "멀티 에이전트").
    ⚠ 검증(§11): CLI 2.1.309 실측(`tools/harness/context_overflow.py`) — 값은 `requesting`(LLM 요청마다) · `compacting` ·
      `null`(압축 종료, `compact_result`와 함께) 셋이었다. 앞뒤 둘은 알릴 것이 없어 지나치고, 모르는 값은 종류만 한 번 기록한다.
    """
    status = data.get("status") if isinstance(data, dict) else None
    if status != "compacting":
        if status not in _QUIET_CLI_STATUSES and session.note_unclassified("system_status", str(status)):
            logger.info("미처리 CLI status: %s — §11 관측", status)
        return
    if session.turn_compacting:
        return
    session.turn_compacting = True
    await session.send(MT.STATUS_UPDATE, {"message": "대화가 길어 앞부분을 요약하는 중입니다…", "transient": True})


async def _relay_compaction(session: Session, data) -> None:
    """CLI가 대화를 압축했다(`system/compact_boundary`)는 사실을 채팅 타임라인에 남긴다(ADR-0009 · 설계 C).

    압축은 CLI가 정하고 CLI가 한다 — 서버는 히스토리를 자르지도 요약을 다시 만들지도 않는다(중복 제어 금지). 압축이
    성공해도 사용자는 모델이 앞부분을 요약본으로만 기억한다는 것을 알 길이 없었다(종전에는 "미처리 SystemMessage"
    INFO 한 줄). 기존 타입 `status_update`를 쓰므로 와이어·클라 변경이 없고, 구버전 클라도 그대로 그린다.
    문구는 누구의 대화인지 말하지 않는다(`_relay_cli_status`와 같은 이유).
    ⚠ 검증(§11): `data.compact_metadata`의 `trigger` · `pre_tokens` · `post_tokens` · `duration_ms`는 CLI 2.1.309 실측이다.
      형태가 다르면 숫자 없이 사실만 알린다.
    """
    meta = data.get("compact_metadata") if isinstance(data, dict) else None
    if not isinstance(meta, dict):
        meta = {}
    session.turn_compactions += 1
    session.turn_compacting = False

    def count(key: str) -> int | None:
        value = meta.get(key)
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None

    pre, post = count("pre_tokens"), count("post_tokens")
    logger.info("대화 압축 — trigger=%s · %s → %s 토큰 · %sms (이 턴 %d번째)", meta.get("trigger"),
                pre if pre is not None else "?", post if post is not None else "?",
                meta.get("duration_ms", "?"), session.turn_compactions)
    if pre is not None and post is not None:
        detail = f" ({pre:,} → {post:,} 토큰)"
    elif pre is not None:
        detail = f" (요약 전 {pre:,} 토큰)"
    else:
        detail = ""
    await session.send(MT.STATUS_UPDATE, {
        "message": f"대화가 길어 앞부분을 요약했습니다{detail} — 이어서 진행합니다."})


class Orchestrator:
    def _build_options(self, session: Session):
        from .tools.delegated import build_delegated_server
        from .tools.knowledge import build_knowledge_server

        gated = {t for t in config.DELEGATED_TOOLS if t in config.APPROVAL_TOOLS}
        allowed = [f"{config.DELEGATED_PREFIX}{t}" for t in config.DELEGATED_TOOLS if t not in gated]
        allowed += [f"mcp__knowledge__{t}" for t in config.KNOWLEDGE_TOOL_NAMES]

        mcp_servers = {
            "deepassist": build_delegated_server(session),
            "knowledge": build_knowledge_server(session),
        }
        mcp_servers.update(config.MCP_SERVERS)
        allowed += [f"mcp__{name}__*" for name in config.MCP_SERVERS]

        disabled_builtins = list(config.DISABLED_BUILTINS)
        if config.ALLOW_SUBAGENTS:
            allowed += list(_SUBAGENT_TOOL_NAMES) + list(_SUBAGENT_HARVEST_TOOLS)
        else:
            disabled_builtins += list(_SUBAGENT_TOOL_NAMES) + list(_SUBAGENT_HARVEST_TOOLS)

        provider, target = _resolve_target(session)
        agent_env = build_agent_env(provider, target, AgentEnvSpec.from_config())
        session.context_window = context_window_of(agent_env)
        session.turn_model = target.model
        model = target.model
        client_os = session.client_os()
        meta = session.workspace_meta or {}
        shell = meta.get("shell", "")
        rules = env_notes.project_rules_note(meta.get("deepassist_md"))
        logger.info("클라이언트 OS 인식: %s (shell=%s, runtimes=%s, DeepAssist.md=%s)", client_os, shell or "-",
                    env_notes.format_interpreters(meta.get("interpreters")) or "-", f"{len(rules)}자" if rules else "-")
        note = session_context_note(client_os, session.workspace, shell, meta.get("interpreters"))
        guide = "\n\n".join(p for p in (DEEPASSIST_IDENTITY, DEEPASSIST_TOOL_GUIDE, image_guide(session.turn_model), note, rules)
                            if p)
        opts = dict(
            model=model,
            system_prompt={
                "type": "preset", "preset": "claude_code",
                "append": guide,
            },
            disallowed_tools=disabled_builtins,
            allowed_tools=allowed,
            mcp_servers=mcp_servers,
            permission_mode=config.PERMISSION_MODE,
            skills=config.skills_option(),
            include_partial_messages=config.STREAM_PARTIAL,
            max_buffer_size=config.SDK_MAX_BUFFER_BYTES,
            stderr=session.note_cli_stderr,
            setting_sources=[],
            env=agent_env,
        )
        opts["cwd"] = session.ensure_agent_cwd()
        bundled = sdk_cli.bundled_cli()
        if bundled:
            opts["cli_path"] = bundled.path
        if session.sdk_session_id:
            opts["resume"] = session.sdk_session_id
        else:
            opts["session_id"] = session.reserve_sdk_session()
        plugins = _plugins_option(session)
        if plugins is not None:
            opts["plugins"] = plugins
        if config.APPROVAL_TOOLS:
            opts["can_use_tool"] = self._make_can_use_tool(session)
        hooks = build_hooks(approval_gate=bool(config.APPROVAL_TOOLS), prompt_context=_turn_prompt_context(session))
        if hooks is not None:
            opts["hooks"] = hooks
        return ClaudeAgentOptions(**opts)

    # ── 승인 게이트 헬퍼 (§11-미검증) — keep-alive 훅은 hooks.py ──

    @staticmethod
    async def _as_user_stream(text: str):
        """문자열 프롬프트 → SDK 스트리밍 입력(async generator). 승인 게이트 활성 시에만 사용."""
        yield {"type": "user", "message": {"role": "user", "content": text}}

    def _make_can_use_tool(self, session: Session):
        """APPROVAL_TOOLS에 든 도구는 클라에 approval_request를 보내 사용자 결정을 기다린다.

        반환은 SDK의 PermissionResultAllow/Deny. 클라 approval_response payload는 {id, decision,
        feedback}(decision "approve"/"reject" 등). §11-미검증: SDK 콜백 시그니처·반환 타입 의존.
        ⚠ 요청 payload는 webview 승인 카드의 계약이다(`approval_request_payload`) — 카드는 `request_id`로
          찾고, 마감·무응답 처리 문구를 `timeout_seconds`·`on_timeout`에서 읽는다. 무응답은 **거부**다(게이트의
          뜻) — 시간이 지나면 `approval_resolved`로 카드를 닫는다. 응답은 브리지 관례대로 `id`로 돌아온다.
        """
        from claude_agent_sdk.types import PermissionResultAllow, PermissionResultDeny

        approve_vals = {"approve", "allow", "yes", "accept", "ok"}

        async def _can_use_tool(tool_name, input_data, context):
            bare = str(tool_name).split("__")[-1]
            if tool_name not in config.APPROVAL_TOOLS and bare not in config.APPROVAL_TOOLS:
                return PermissionResultAllow(updated_input=input_data)
            rid = uuid.uuid4().hex
            try:
                resp = await session.bridge.request(
                    MT.APPROVAL_REQUEST,
                    approval_request_payload(rid, tool_name, input_data, config.TOOL_MAX_TIMEOUT),
                    timeout=config.TOOL_MAX_TIMEOUT)
            except TimeoutError as e:
                with contextlib.suppress(Exception):
                    await session.send(MT.APPROVAL_RESOLVED, {
                        "request_id": rid, "decision": "reject", "auto": True, "reason": "응답 시간 초과"})
                return PermissionResultDeny(message=f"승인 대기 실패/거부: {e}")
            except ConnectionError as e:
                return PermissionResultDeny(message=f"승인 대기 실패/거부: {e}")
            decision = str(resp.get("decision", "")).lower()
            if decision in approve_vals:
                return PermissionResultAllow(updated_input=input_data)
            return PermissionResultDeny(message=resp.get("feedback") or "사용자가 승인을 거부했습니다")

        return _can_use_tool

    def _augment_prompt(self, session: Session, prompt: str) -> str:
        """UI 첨부 컨텍스트를 프롬프트에 주입.

        - attached_snippets: 선택 코드 본문을 인라인 임베드(파일:라인 헤더 포함).
        - attached_paths: 클라 절대경로 목록을 제시 — 에이전트가 위임 도구
          (mcp__deepassist__read/glob/grep)로 직접 열람하도록 유도.
        - 되돌리기 피드백(`Session.change_feedback`, `prompts.change_feedback_note`): 일반 턴은 여기서 앞에 붙이고,
          스킬 턴은 `_turn_prompt_context`가 훅으로 싣는다. 어느 쪽이든 **여기서 비운다**(전한 것으로 친다).
        """
        parts: list[str] = []

        snippets = session.attached_snippets or []
        if snippets:
            parts.append("## 첨부된 코드")
            for s in snippets:
                f = s.get("file", "")
                a, b = s.get("start_line", ""), s.get("end_line", "")
                text = s.get("text", "")
                parts.append(f"### {f} ({a}-{b})\n```\n{text}\n```")

        paths = session.attached_paths or []
        if paths:
            parts.append("## 첨부된 파일/폴더 (경로는 아래 슬래시 표기 그대로 사용)\n"
                         "폴더면 read하지 말고 glob(pattern=\"**/*\", path=\"<폴더>\")로 파일을 나열한 뒤 "
                         "각 파일을 read하라."
                         + (" 이미지 파일(png·jpg·gif·webp)은 read하면 이미지로 보인다 — 답하기 전에 먼저 read하라."
                            if config.vision_allowed(session.turn_model) else ""))
            parts.extend(f"- {p.replace(chr(92), '/')}" for p in paths)

        if _TEXT_PATH.search(prompt or ""):
            parts.append("[경로 확인 규칙] 아래 요청에 적힌 경로는 **아직 확인되지 않은 문자열**이다"
                         "(사용자가 손으로 적었을 수 있다). 그 경로가 없다는 결과가 나오면 같은 "
                         "경로를 다시 두드리지 말고 mcp__deepassist__glob으로 실제 위치를 먼저 "
                         "찾아라(path 생략 시 워크스페이스 루트에서 검색). 찾지 못하면 다른 경로를 "
                         "추측하지 말고 존재하지 않는다는 사실을 사용자에게 알려라.")

        feedback = change_feedback_note(session.change_feedback)
        if feedback and not session.turn_skill_plugin:
            parts.insert(0, feedback)
        session.change_feedback = {}

        if session.restored_interrupted:
            if not session.turn_skill_plugin:
                parts.insert(0, INTERRUPTED_TURN_NOTE)
            session.restored_interrupted = False

        parts.append(prompt)
        text = "\n\n".join(p for p in parts if p)
        if session.turn_skill_plugin:
            return f"/{session.turn_skill} {text}" if text else f"/{session.turn_skill}"
        return text

    async def run(self, session: Session, prompt: str, steer=None) -> None:
        """턴 하나. `steer`(steer.SteerChannel)가 있으면 SDK 입력을 턴 수명 동안 열어 두고 추가 지시를 흘린다
        (docs/design/mid-turn-steering.html) — 없으면 종전과 같다."""
        if not _SDK_OK:
            await session.send(MT.ERROR, {
                "code": "sdk_missing",
                "message": f"claude-agent-sdk 미설치/로드 실패: {_SDK_ERR}"})
            session.begin_turn()
            await self.finish_turn(session)
            return

        session.begin_turn()
        result_payload = None
        saw_result = False
        try:
            if session.turn_skill is not None:
                reason = _skill_rejection(session)
                if reason is not None:
                    logger.warning("스킬 거절 — %s", reason)
                    await session.send(MT.ERROR, {"code": "skill_unknown", "message": reason})
                    await self.finish_turn(session, result_payload)
                    return
            options = self._build_options(session)
            logger.info("query 시작 — %s, auth=%s, 서브에이전트=%s, 스킬=%s",
                        redact_env(getattr(options, "env", {}) or {}), config.AUTH_MODE,
                        "허용" if config.ALLOW_SUBAGENTS else "차단(DEEPASSIST_ALLOW_SUBAGENTS=0)",
                        session.turn_skill if session.turn_skill_plugin else "-")
            full_prompt = self._augment_prompt(session, prompt)
            query_kw: dict = {}
            if steer is not None:
                prompt_arg = steer.stream(steer.first_message(full_prompt))
                query_kw["transport"] = spawn_gate.gated(
                    build_tap_transport(prompt_arg, options, steer.on_lifecycle), session.spawn_gate)
            else:
                prompt_arg = self._as_user_stream(full_prompt) if config.APPROVAL_TOOLS else full_prompt
                if session.spawn_gate is not None:
                    query_kw["transport"] = spawn_gate.gated(spawn_gate.plain_transport(prompt_arg, options), session.spawn_gate)
            agen = _sdk_query(prompt=prompt_arg, options=options, **query_kw)
            ait = agen.__aiter__() if hasattr(agen, "__aiter__") else agen
            drain_deadline = 0.0
            n_results = 0
            anext_task: asyncio.Task | None = None
            stopping = False
            exit_reason = "stream_end"
            settling_since: float | None = None
            last_failed = False

            last_msg_at = time.monotonic()

            def _extend_drain() -> None:
                nonlocal drain_deadline
                drain_deadline = time.monotonic() + _DRAIN_BUDGET_SECONDS

            try:
                while True:
                    if saw_result and settling_since is None:
                        gate = await self._end_gate(session,
                                                    idle_seconds=time.monotonic() - last_msg_at)
                        if gate is None and steer is not None and steer.has_unfinished():
                            gate = "steer"
                        if (gate == "steer" and time.monotonic() - last_msg_at >= STEER_IDLE_SECONDS):
                            logger.warning("추가 지시 대기 무활동 %.0fs 초과 — 미종결 %d건을 유실로 마감하고 턴을 끝낸다"
                                           "(SDK는 결과 없는 추가 지시로 다시 열린 실행을 스스로 끝내지 못한다)",
                                           STEER_IDLE_SECONDS,
                                           sum(1 for i in steer.items.values() if not i.terminal))
                            exit_reason = "steer_timeout"
                            break
                        if gate is None:
                            if steer is not None:
                                steer.close("turn_ending")
                            settling_since = time.monotonic()
                            logger.info("종료 게이트 해제 — 입력을 닫고 SDK가 실행 종료를 판정해 스트림을 닫기를 기다린다"
                                        "(CLI 상태=%s · 서브에이전트 잔여 %d개)", session.cli_state or "미보고",
                                        len(session.active_agents))
                    if settling_since is not None and time.monotonic() - last_msg_at >= _SETTLE_STREAM_SECONDS:
                        logger.warning("게이트 해제 뒤 SDK가 무활동 %.0fs 동안 스트림을 닫지 않았다 — aclose로 끝낸다"
                                       "(CLI 상태=%s · 서브에이전트 잔여 %d개, §11)", _SETTLE_STREAM_SECONDS,
                                       session.cli_state or "미보고", len(session.active_agents))
                        exit_reason = "settle_timeout"
                        break
                    if saw_result:
                        if time.monotonic() >= drain_deadline:
                            logger.warning("drain 예산 초과(무활동 %.0fs ≥ 예산 %.0fs, 사유=%s) — 서브에이전트 %d개 / "
                                           "위임 %d건 미완료로 턴 종료. 남은 서브에이전트의 작업은 "
                                           "aclose로 함께 끝난다(§11)",
                                           time.monotonic() - last_msg_at, _DRAIN_BUDGET_SECONDS,
                                           "settling" if settling_since is not None else gate, len(session.active_agents),
                                           len(session.bridge.pending_ids))
                            exit_reason = "drain_budget"
                            break
                    try:
                        if saw_result:
                            if anext_task is None:
                                anext_task = asyncio.ensure_future(ait.__anext__())
                            done, _ = await asyncio.wait({anext_task},
                                                         timeout=_DRAIN_POLL_SECONDS)
                            if not done:
                                continue
                            finished, anext_task = anext_task, None
                            msg = finished.result()
                        else:
                            msg = await ait.__anext__()
                    except StopAsyncIteration:
                        exit_reason = "stream_end"
                        break
                    except Exception as e:
                        if not _is_reported_result_error(e, last_failed):
                            raise
                        logger.info("SDK가 오류 결과 뒤 CLI 종료를 %s로 알렸다 — 이미 전한 오류 결과의 부산물이라 정상 종료로 본다",
                                    type(e).__name__)
                        _log_cli_stderr_tail(session, type(e).__name__)
                        exit_reason = "stream_end"
                        break
                    logger.debug("SDK 메시지 수신: %s", type(msg).__name__)
                    last_msg_at = time.monotonic()
                    if (steer is not None and not steer.first_started and not steer.unsupported
                            and type(msg).__name__ == "AssistantMessage"
                            and not getattr(msg, "parent_tool_use_id", None)):
                        steer.mark_unsupported("첫 메시지의 lifecycle started가 첫 AssistantMessage까지 오지 않음")
                    rp = await self._translate(session, msg)
                    if saw_result:
                        _extend_drain()
                    if rp is not None:
                        n_results += 1
                        if not rp.get("bookkeeping"):
                            last_failed = bool(rp.get("failed"))
                        if saw_result and rp.get("bookkeeping"):
                            session.last_unadopted_at = time.monotonic()
                            logger.info("후속 ResultMessage %d번째는 모델 실행이 없는 빈 결과(num_turns=0, origin=%s) — "
                                        "알림 병합의 부산물, 후속 답변으로 세지 않는다(CLI 상태=%s · 완료 알림 누적 %d건)",
                                        n_results, rp.get("origin") or "-", session.cli_state or "미보고",
                                        session.turn_notifications)
                            continue
                        session.last_result_at = time.monotonic()
                        if saw_result:
                            prev = len((result_payload or {}).get("response", "") or "")
                            if rp.get("failed") or not (rp.get("response") or "").strip():
                                session.last_unadopted_at = session.last_result_at
                                logger.info("후속 ResultMessage %d번째가 오류·빈 응답 — 직전 답변(%d자) 유지",
                                            n_results, prev)
                                continue
                            result_payload = rp
                            session.last_answer_at = session.last_result_at
                            logger.info("후속 ResultMessage %d번째 — 최종 답변 갱신(%d자 → %d자), "
                                        "완료 알림 누적 %d건, 서브에이전트 잔여 %d개",
                                        n_results, prev, len(rp.get("response", "") or ""),
                                        session.turn_notifications, len(session.active_agents))
                            continue
                        result_payload, saw_result = rp, True
                        session.last_answer_at = session.last_result_at
                        _extend_drain()
                        pending = session.bridge.pending_ids
                        n_steer = sum(1 for i in steer.items.values() if not i.terminal) if steer is not None else 0
                        if n_steer:
                            logger.info("터미널 ResultMessage 수신 — 미종결 추가 지시 %d건, 큐의 후속 턴을 기다린다(상한 %.0fs)",
                                        n_steer, STEER_IDLE_SECONDS)
                        if session.active_agents or pending:
                            logger.info("터미널 ResultMessage 수신 — 서브에이전트 %d개 / 위임 왕복 %d건 "
                                        "진행 중, 완료 알림까지 턴 종료 보류(무활동 상한 %.0fs)",
                                        len(session.active_agents), len(pending), _DRAIN_BUDGET_SECONDS)
                            if session.active_agents:
                                await session.send(MT.STATUS_UPDATE, {
                                    "message": f"서브에이전트 {len(session.active_agents)}개의 완료를 "
                                               f"기다리는 중입니다…", "transient": True})
                level = (logger.warning if exit_reason in _LOOP_EXIT_TRUNCATED
                         else logger.info)
                level("메시지 루프 종료 — 사유=%s(%s%s) · ResultMessage %d개 · 완료 알림 %d건 · "
                      "서버수집 %d건 · 서브에이전트 잔여 %d개 · 위임 잔여 %d건",
                      exit_reason, _LOOP_EXIT_LABELS.get(exit_reason, "?"),
                      f" · 게이트 해제 뒤 {time.monotonic() - settling_since:.1f}s" if settling_since is not None else "",
                      n_results, session.turn_notifications, len(session.collected_outputs),
                      len(session.active_agents), len(session.bridge.pending_ids))
            except asyncio.CancelledError:
                stopping = True
                raise
            finally:
                if steer is not None:
                    steer.close("stopped" if stopping else exit_reason)
                grace = 0.0 if stopping else _SETTLE_GRACE_SECONDS
                pending_at_exit = len(session.bridge.pending_ids)
                leftover = await session.bridge.wait_settled(grace)
                if leftover:
                    logger.warning("위임 왕복 정산 유예(%.0fs) 초과 — %d건을 취소한다 (id=%s)",
                                   _SETTLE_GRACE_SECONDS, len(leftover), leftover)
                if anext_task is not None and not anext_task.done():
                    anext_task.cancel()
                    with contextlib.suppress(BaseException):
                        await anext_task
                aclose = getattr(agen, "aclose", None)
                if aclose is not None:
                    try:
                        await aclose()
                    except Exception as e:  # noqa: BLE001 — 종료 정리는 best-effort
                        logger.warning("SDK 제너레이터 종료(aclose) 실패 — %s: %s "
                                       "(SDK가 살아남아 턴 종료 후에도 작업할 수 있다, §11)",
                                       type(e).__name__, e)
        except MissingCredential as e:
            logger.warning("자격증명 없음 — 턴 미시작: %s", e)
            await session.send(MT.ERROR, {
                "code": "missing_credential", "message": str(e)})
            await self.finish_turn(session, result_payload)
            return
        except asyncio.CancelledError:
            await self.finish_turn(session, result_payload, stopped=True)
            raise
        except Exception as e:  # noqa: BLE001
            logger.exception("에이전트 실행 오류")
            _log_cli_stderr_tail(session, type(e).__name__)
            code, hint = _classify_agent_error(e)
            code, hint = _image_model_error(session, code, f"{type(e).__name__}: {e}") or (code, hint)
            if code == "resume_not_found":
                session.sdk_session_id = None
                session.restored_interrupted = False
                session.conversation_images = 0
            detail = f"{type(e).__name__}: {e}"
            await session.send(MT.ERROR, {
                "code": code,
                "message": f"{hint}\n({detail})" if hint else detail})
            await self.finish_turn(session, result_payload)
            return

        if not saw_result:
            logger.warning("ResultMessage 없이 종료 (SDK 메시지 형태 확인 필요, §11)")
        original = ((result_payload or {}).get("response", "") or "").strip()
        if session.turn_notifications:
            model_integrated = notifications_integrated(session)
        else:
            model_integrated = session.turn_harvests > 0
        harvested: list[str] = []
        if session.turn_agents_spawned and not model_integrated:
            harvested = _dedupe_outputs(session.collected_outputs)
            if not harvested:
                logger.warning("서브에이전트 %d개를 띄웠으나 모델이 산출물을 반영하지 못했고(응답 %d자) "
                               "스트림에서 건진 산출물 0건 — 트랜스크립트 디스크 폴백을 시도한다",
                               session.turn_agents_spawned, len(original))
                harvested = await harvest_from_transcripts(session)
                session.collected_outputs.extend(harvested)
            if harvested and not model_integrated:
                logger.warning("모델이 마지막 완료 알림 뒤에 답변을 갱신하지 못했다(알림 %d건, "
                               "루프 종료 사유 참조) — 서버 수집분 %d건으로 답변을 보강한다",
                               session.turn_notifications, len(harvested))
        elif session.collected_outputs:
            logger.info("서버 수집분 %d건은 사용하지 않는다 — 모델이 완료 알림 %d건을 본 뒤 "
                        "답변(%d자)을 갱신했다", len(session.collected_outputs),
                        session.turn_notifications, len(original))
            if session.turn_notifications and len(original) < _PLACEHOLDER_MAX_CHARS:
                logger.warning("완료 알림 %d건 뒤의 최종 답변이 %d자(예고문 길이)다 — 결과를 짧게 정리한 답변이 아니라 "
                               "\"기다리는 중\"이라면 알림이 모델에 보이지 않은 것이다(알림의 전달 형태 · LLM 게이트웨이 변환을 "
                               "확인하라, `llm/env.py` MODEL_CAPABILITIES). 서버 수집분 %d건은 답변에 쓰지 않았다(§11)",
                               session.turn_notifications, len(original), len(session.collected_outputs))

        notice = _truncation_notice(exit_reason, len(session.active_agents), pending_at_exit, recovered=len(harvested))
        if notice:
            await session.send(MT.ERROR, {"code": "turn_truncated", "message": notice})

        if harvested:
            for aid in list(session.active_agents):
                await end_subagent(session, aid, incomplete=True, reason="턴 종료 — 종합 전에 마감")
            synthesized = await self._synthesize(session, harvested, original)
            if synthesized:
                result_payload = dict(result_payload or {})
                result_payload["response"] = synthesized
                await self.finish_turn(session, result_payload)
                return
            body = "\n\n---\n\n".join(harvested)
            block = (f"### 서브에이전트 산출물 {len(harvested)}건\n"
                     f"> 메인 에이전트가 종합하지 못해 서버가 대신 수집했습니다. 종합 정리는 "
                     f"되어 있지 않으니 필요하면 이어서 요청하세요.\n\n{body}")
            if len(original) >= _PLACEHOLDER_MAX_CHARS:
                merged = f"{original}\n\n---\n\n{block}"
                logger.info("메인 응답 %d자 유지 + 산출물 %d건 덧붙임", len(original), len(harvested))
            else:
                merged = block
                logger.info("메인 응답 %d자는 예고문으로 판단해 제외 — 산출물 %d건으로 답변 구성",
                            len(original), len(harvested))
            result_payload = dict(result_payload or {})
            result_payload["response"] = merged
        await self.finish_turn(session, result_payload)



    async def _synthesize(self, session: Session, collected: list[str],
                          original: str) -> str | None:
        """수집한 서브에이전트 산출물을 **모델에게 되먹여 종합**시킨다. 실패 시 None.

        모델이 회수하지 않고 턴을 끝냈으므로 그 산출물은 모델 컨텍스트에 없다. `resume`으로
        같은 SDK 세션을 이어받아(직전 대화 맥락 유지) 원문을 넘기고 정리를 시킨다.
        이것이 없으면 사용자는 정돈되지 않은 원문 나열만 받는다.

        ⚠ 실패해도 턴을 깨지 않는다 — 호출부가 원문 이어붙이기로 폴백한다.
        ⚠ "종합하는 중" 안내는 `transient`(상태 줄에만)이고, 호출부는 그 전에 **남은 서브에이전트를 미완으로 마감한다**. 상태 줄은 서브에이전트
          수를 안내보다 먼저 말하므로, 잘린 턴에서 마감을 `finish_turn`까지 미루면 종합(최대 `_SYNTHESIS_BUDGET_SECONDS`) 동안 이미 끊긴
          에이전트를 "N개 실행 중"으로 보였다. 타임라인에 남기면 회수한 답변이 위쪽 답변 말풍선에 들어가 안내가 답변 **아래**에 남는다
          (2026-11-10 실제 VSCode 확인 · 독립 리뷰).
        """
        if not session.sdk_session_id:
            logger.info("종합 생략 — resume 대상 세션 id 없음")
            return None
        joined = "\n\n---\n\n".join(collected)
        prompt = (
            "직전 턴에서 네가 띄운 서브에이전트들의 산출물이 아래에 있다. 완료 알림이 네게 닿기 전에 "
            "턴이 끝나 서버가 대신 받았다. 지금 이 내용을 **종합해 최종 답변을 완성하라.**\n"
            "- 도구를 호출하지 말고 아래 내용과 직전 대화만으로 정리하라.\n"
            "- 중복은 합치고 영역별로 구조화하라. 발견사항·근거·권고를 분명히 하라.\n"
            "- 예고문('나중에 전달하겠습니다')은 절대 쓰지 마라. 지금이 마지막 기회다.\n\n"
            f"[직전에 네가 낸 답변]\n{original or '(없음)'}\n\n"
            f"[서브에이전트 산출물 {len(collected)}건]\n{joined}")
        try:
            options = self._build_options(session)
        except Exception as e:  # noqa: BLE001
            logger.warning("종합 옵션 조립 실패 — %s: %s", type(e).__name__, e)
            return None
        logger.info("서브에이전트 산출물 %d건 종합 시작 (resume=%s)",
                    len(collected), session.sdk_session_id)
        await session.send(MT.STATUS_UPDATE, {"message": "수집한 결과를 종합하는 중입니다…", "transient": True})

        async def _run() -> str:
            out = ""
            kw = ({"transport": spawn_gate.gated(spawn_gate.plain_transport(prompt, options), session.spawn_gate)}
                  if session.spawn_gate is not None else {})
            agen = _sdk_query(prompt=prompt, options=options, **kw)
            try:
                async for m in agen:
                    msid = getattr(m, "session_id", None)
                    if msid:
                        session.note_sdk_session(msid)
                    if type(m).__name__ == "ResultMessage" and not getattr(
                            m, "parent_tool_use_id", None):
                        out = getattr(m, "result", "") or ""
                        break
            finally:
                aclose = getattr(agen, "aclose", None)
                if aclose is not None:
                    with contextlib.suppress(Exception):
                        await aclose()
            return out

        try:
            text = await asyncio.wait_for(_run(), timeout=_SYNTHESIS_BUDGET_SECONDS)
        except asyncio.TimeoutError:
            logger.warning("종합 예산(%.0fs) 초과 — 원문 이어붙이기로 폴백",
                           _SYNTHESIS_BUDGET_SECONDS)
            return None
        except Exception as e:  # noqa: BLE001
            logger.warning("종합 실패 — %s: %s (원문 이어붙이기로 폴백)", type(e).__name__, e)
            return None
        text = (text or "").strip()
        if len(text) < _PLACEHOLDER_MAX_CHARS:
            logger.warning("종합 결과가 %d자로 부실 — 원문 이어붙이기로 폴백", len(text))
            return None
        logger.info("종합 완료 — %d자", len(text))
        return text

    async def finish_turn(self, session: Session, result_payload: dict | None = None,
                          *, stopped: bool = False) -> None:
        """턴 종료 통지 — **어떤 경로로 끝나든 정확히 1회**(정상·중지·오류·연결종료).

        UI는 `agent_complete`를 받아야만 입력창을 되살린다(webview `handleAgentComplete`).
        예전엔 중지 시 `status_update("중지됨")`만 보내고 이 프레임을 보내지 않아, 중지를
        눌러도 UI가 계속 '실행 중'에 머물렀다 — 사용자에게는 "종료되지 않음"으로 보였다.
        `session.turn_done`으로 멱등성을 보장하므로 handler(즉시 통지)와 run()(정리 후)
        양쪽에서 안전하게 부를 수 있다.
        """
        if session.turn_done:
            return
        session.turn_done = True
        try:
            await session.text.finish()
        except Exception:                       # noqa: BLE001 — 종료 통지를 막지 않는다
            logger.exception("잔여 텍스트 flush 실패 — agent_complete는 계속 진행한다")
        log_turn_summary(session, result_payload, stopped=stopped)
        if stopped:
            await session.send(MT.STATUS_UPDATE, {"message": "중지됨"})
        for aid in list(session.active_agents.keys()):
            await end_subagent(session, aid, incomplete=True)
        try:
            for call_id, info in list(session.open_tool_calls.items()):
                session.close_tool_call(call_id)
                elapsed = time.monotonic() - info.get("start", time.monotonic())
                logger.warning("턴 종료 시점에 미완 도구 pending: %s (%.1fs) — 카드를 미완으로 마감",
                               info.get("tool", "(이름 미상)"), elapsed)
                await session.send(MT.TOOL_CALL_UPDATE, tool_call_update(
                    call_id, info.get("tool", ""), {}, ok=False, duration=elapsed,
                    preview="⏹ 턴이 종료되어 결과를 받지 못했습니다."))
        except Exception:                       # noqa: BLE001 — 종료 통지를 막지 않는다
            logger.exception("미완 pending 마감 실패 — agent_complete는 계속 진행한다")
        final = result_payload or {}
        src_metrics = final.get("metrics") or {}
        wire_metrics = {"num_turns": src_metrics["num_turns"]} if "num_turns" in src_metrics else {}
        steers = None
        channel = getattr(session, "active_steer", None)
        if channel is not None:
            try:
                steers = channel.summary() or None
            except Exception:                   # noqa: BLE001 — 종료 통지를 막지 않는다
                logger.exception("추가 지시 요약 실패 — agent_complete는 steers 없이 나간다")
                steers = None
        payload = {
            "response": final.get("response", ""),
            "modified_files": sorted(session.modified_files),
            "diffs": session.diffs,
            "metrics": wire_metrics,
            "stopped": stopped,
        }
        if steers:
            payload["steers"] = steers
        try:
            await session.send(MT.AGENT_COMPLETE, payload)
        except Exception:                       # noqa: BLE001 — 종료 통지 1회 불변식이 우선
            bad = _unserializable_keys(payload)
            logger.exception("agent_complete 전송 실패 — 직렬화 불가 필드=%s. "
                             "최소 페이로드로 재시도한다(UI 잠금 해제 우선)",
                             bad or "(직렬화 외 원인)")
            try:
                await session.send(MT.AGENT_COMPLETE, {
                    "response": str(final.get("response", "") or ""),
                    "modified_files": [], "diffs": {}, "metrics": {},
                    "stopped": stopped,
                })
            except Exception:                   # noqa: BLE001
                logger.exception("agent_complete 최소 페이로드 재시도도 실패 — "
                                 "UI가 '실행 중'에 잠긴 채 남는다(재접속으로만 해제)")

    @staticmethod
    async def _end_gate(session: Session, *, idle_seconds: float = 0.0) -> str | None:
        """터미널 ResultMessage 이후 턴을 끝내도 되는지 판정. None이면 종료 가능.

        기다리는 것은 셋이다.
        - `pending` **진행 중인 위임 왕복**(P0-B): 사용자 PC에서 이미 실행 중인 read/write/bash의
          결과와 부수효과(수정 파일·diff)를 잃지 않기 위해서다.
        - `agents` **진행 중인 서브에이전트**: 그 완료 알림(task_notification)은 이 CLI 프로세스
          안에서만 모델에게 닿는다. 여기서 닫으면 알림 경로가 사라지고 다음 턴의 모델은 "아직
          실행 중"만 반복한다(실측 2026-09-16). 옛 판정("터미널 뒤엔 결과가 올 경로가 없다 —
          기다리지 않는다")은 첫 result에서 stdin을 닫던 옛 SDK 동작에 근거했고, 지금은 SDK도
          in-flight 태스크가 없을 때까지 stdin을 열어 둔다(claude-agent-sdk #1088).
        - `followup` **알림 뒤 모델의 후속 턴**: 마지막 알림보다 늦은 ResultMessage가 아직 없으면
          모델이 그 알림을 읽고 쓰는 답변이 오는 중이다. 서브에이전트가 다 끝났다고 여기서 닫으면
          그 답변을 잃고 예고문만 남는다. `idle_seconds`(마지막 SDK 메시지 이후 경과)가
          `_NOTIFICATION_FOLLOWUP_SECONDS`를 넘으면 후속 턴이 없는 것으로 보고 놓아준다.
        - `cli_running` **CLI가 아직 일이 있다고 말한다**(`session_state_changed: running`, `llm/env.py`의 opt-in).
          CLI는 밀린 완료 알림·후속 턴·살아 있는 서브에이전트가 있으면 `idle`을 내지 않는다. 상태를 한 번이라도
          보고한 CLI에서는 이것이 `followup`보다 우선하는 근거다 — `followup`은 "알림보다 늦은 ResultMessage가 있는가"를
          시각으로 추정하는 **우리 장부**이고, CLI의 일을 다시 계산하는 것이라 CLI 동작이 바뀌면 틀린다. 실제로 틀렸다:
          병렬 서브에이전트의 알림이 한꺼번에 도착하면 CLI는 알림을 한 번의 모델 호출로 묶고, 묶인 알림마다 빈
          `ResultMessage(num_turns=0, origin=task-notification)`를 **후속 답변보다 먼저** 낸다. 그 빈 결과가
          `last_result_at`을 밀어 `followup`이 풀렸고, `aclose()`가 막 시작한 후속 답변을 죽여 사용자는 예고문
          ("결과가 아직 오지 않아 기다린다")만 받았다(2026-11-09 재현 3/3, `tools/harness/subagent_parallel.py`).
          빈 결과는 이제 run()이 후속 답변으로 세지 않고(`bookkeeping`), 상태를 보고하는 CLI에서는 `idle` 전까지 연다.
          무활동이 `_CLI_RUNNING_IDLE_SECONDS`를 넘으면 상태 신호를 믿지 않고 놓아준다(WARNING).
          ⚠ `idle`과 마지막 ResultMessage의 순서는 가정하지 않는다 — 실측(CLI 2.1.310)은 결과 **뒤**지만 SDK 소스는 "결과
          직전에 보내는 호스트도 있다"고 적는다. 그래서 `idle`이어도 메인 AssistantMessage 뒤 그 ResultMessage가 아직
          없으면(`answer_open`) `followup`으로 기다린다 — 그대로 닫으면 최종 답변 프레임을 버린다.
          `cli_running`은 **이 턴에 백그라운드 일이 있었을 때**(서브에이전트 스폰·완료 알림)만, 상태가 정확히 `running`일 때만 세운다 —
          평범한 턴의 추가 지시 창까지 상태 신호에 묶지 않기 위해서다(2026-11-09 리뷰). 모르는 상태 문자열(`requires_action`·미래의 값)은
          `idle`과 같게 다룬다. ⚠ 이것은 게이트(입력 닫기)의 조건이고 턴이 끝나는 시점은 SDK가 정한다 — `idle`을 안 내는 CLI면 평범한
          턴도 SDK ceiling까지 열린다(`_SETTLE_STREAM_SECONDS` 머리말).
        ⚠ 이 게이트가 정하는 것은 **입력(추가 지시)을 닫을 시점**뿐이다 — None이어도 run()은 CLI를 죽이지 않고 SDK가 스트림을 닫을
        때까지 읽는다(`_SETTLE_STREAM_SECONDS` 머리말). 그래서 여기 판정이 틀려도 잃는 것은 추가 지시 창이고 결과가 아니다.
        상태를 보고하지 않는 CLI(`cli_state is None`)는 종전대로 `followup`으로 판정한다. `idle`인데 장부에 서브에이전트가
        남아 있으면 장부를 따른다(그 항목은 `reconcile_missing_agents`가 마감한다 — 알림 누락의 관측을 잃지 않으려고).
        drain 예산(무활동 창·절대 상한)은 run() 루프가 관리한다. 종료 알림을 놓친 항목은
        `background_tasks_changed` 대조로 유예 뒤 마감한다(reconcile_missing_agents).
        """
        if session.bridge.pending_ids:
            return "pending"
        if session.active_agents:
            await reconcile_missing_agents(session)
            if session.active_agents:
                return "agents"
        background = bool(session.turn_agents_spawned or session.turn_notifications)
        if session.cli_state is not None and background:
            if session.cli_state != "running":
                if session.answer_open and idle_seconds < _NOTIFICATION_FOLLOWUP_SECONDS:
                    return "followup"
                return None
            if idle_seconds < _CLI_RUNNING_IDLE_SECONDS:
                return "cli_running"
            logger.warning("CLI가 %s 상태인데 무활동 %.0fs — idle을 끝내 보고하지 않아 상태 신호를 믿지 않고 턴을 닫는다"
                           "(완료 알림 %d건 · 마지막 알림 뒤 답변 %s, §11)", session.cli_state, idle_seconds,
                           session.turn_notifications,
                           "있음" if session.last_answer_at >= session.last_notification_at else "없음")
            return None
        if (session.last_notification_at > session.last_result_at
                and idle_seconds < _NOTIFICATION_FOLLOWUP_SECONDS):
            return "followup"
        return None

    async def _translate(self, session: Session, msg):
        """SDK 메시지 → UI 프로토콜 (방어적).

        ResultMessage면 완료 payload(dict)를 반환한다(여기서 agent_complete를 보내지
        않는다 — 조기 종료 방지를 위해 run()이 루프 종료 후 1회만 전송). 그 외 None.

        ⚠ 세션 id는 **init `SystemMessage`의 `data["session_id"]`에서도** 읽는다(⚠ 검증(§11) — SDK 0.2.174
          `SystemMessage`에는 `session_id` 속성이 없고 `data`에만 있다). 속성만 보던 때는 첫 `StreamEvent`가 오기
          전(LLM 첫 토큰 대기)에 중지·끊김이 나면 id를 끝내 몰라 `Session.release()`가 그 대화의 기록(사용자
          프롬프트 원문 포함)을 서버에 남겼다(2026-11-04 `tools/harness/server_stability.py` 실측). init은 메인
          세션의 것이므로 resume 대상이 **비어 있을 때만** 채운다 — 이미 있으면 회수 집합에만 넣고 resume 판단은
          종전대로 뒤따르는 메시지에 맡긴다.
        """
        name = type(msg).__name__
        parent = getattr(msg, "parent_tool_use_id", None)

        sid = getattr(msg, "session_id", None)
        if sid:
            session.note_sdk_session(sid, resume_candidate=not parent)
        elif name == "SystemMessage" and getattr(msg, "subtype", None) == "init":
            data = getattr(msg, "data", None)
            init_sid = data.get("session_id") if isinstance(data, dict) else None
            if isinstance(init_sid, str) and init_sid:
                if session.sdk_session_id:
                    session.sdk_session_ids.add(init_sid)
                else:
                    session.note_sdk_session(init_sid)

        if name in ("StreamEvent", "PartialAssistantMessage"):
            if parent:
                return None
            ev = getattr(msg, "event", None)
            if not isinstance(ev, dict):
                ev = getattr(msg, "raw", None)
            if not isinstance(ev, dict):
                if session.note_unclassified("stream", name):
                    logger.info("StreamEvent 형태 미상(event/raw 없음): %s — §11 관측", name)
                return None
            etype = ev.get("type")
            index = ev.get("index", 0)
            if etype == "content_block_delta":
                delta = ev.get("delta") or {}
                dtype = delta.get("type") if isinstance(delta, dict) else None
                if dtype == "text_delta":
                    await session.text.stream_delta(index, delta.get("text") or "")
                elif session.note_unclassified("delta", str(dtype)):
                    logger.info("미분류 델타 종류: %s — §11 관측", dtype)
            elif etype == "content_block_stop":
                await session.text.block_stopped(index)
            elif etype in ("message_stop", "message_delta"):
                if etype == "message_delta":
                    delta = ev.get("delta") or {}
                    stop_reason = delta.get("stop_reason") if isinstance(delta, dict) else None
                    if stop_reason and len(session.turn_stop_reasons) < _TURN_TOOL_USE_CAP:
                        session.turn_stop_reasons.append(str(stop_reason))
                    await _note_context_usage(session, ev.get("usage"))
                await session.text.flush()
            elif etype == "message_start":
                started = ev.get("message")
                await _note_context_usage(session, started.get("usage") if isinstance(started, dict) else None)
            elif etype not in ("content_block_start", "ping"):
                if session.note_unclassified("stream_event", str(etype)):
                    logger.info("미분류 StreamEvent 종류: %s — §11 관측", etype)
            return None

        if name == "AssistantMessage":
            blocks = getattr(msg, "content", None) or []
            if parent:
                await emit_subagent_progress(session, parent, blocks)
                return None
            session.turn_saw_assistant = True
            session.answer_open = True
            await _note_context_usage(session, getattr(msg, "usage", None))
            text_seq = 0
            for block in blocks:
                bname = type(block).__name__
                if bname == "ToolUseBlock" or getattr(block, "type", None) == "tool_use":
                    tool = getattr(block, "name", "") or ""
                    logger.info("모델 도구 호출: %s", tool or "(이름 없음)")
                    tuid = getattr(block, "id", None) or getattr(block, "tool_use_id", None)
                    if tuid and len(session.turn_tool_uses) < _TURN_TOOL_USE_CAP:
                        session.turn_tool_uses[str(tuid)] = tool or "(이름 없음)"
                    if tool in _SUBAGENT_READ_TOOLS:
                        session.turn_harvests += 1
                    elif tool in _SUBAGENT_HARVEST_TOOLS:
                        session.turn_polls += 1
                    if tool in _SUBAGENT_TOOL_NAMES:
                        await begin_subagent(session, block)
                    continue
                if bname == "TextBlock" or getattr(block, "type", None) == "text":
                    await session.text.emit_block(getattr(block, "text", "") or "", text_seq)
                    text_seq += 1
                    continue
                if session.note_unclassified("block", bname):
                    logger.info("미분류 SDK 블록: %s(type=%s) — §11 관측. 새 타입이면 "
                                "_translate()의 블록 분기에 추가할지 검토할 것",
                                bname, getattr(block, "type", None))
            await session.text.message_done()
            return None

        if name == "ResultMessage":
            if parent:
                logger.debug("서브에이전트 ResultMessage(parent=%s) — 메인 종료 아님, 무시", parent)
                return None
            session.answer_open = False
            if session.active_agents:
                logger.info("ResultMessage 수신 시점에 서브에이전트 %d개 진행 중 — 완료 알림까지 "
                            "턴 종료 보류: %s", len(session.active_agents),
                            [i["name"] for i in session.active_agents.values()])
            usage = getattr(msg, "usage", None) or {}
            subtype = getattr(msg, "subtype", None)
            num_turns = getattr(msg, "num_turns", None)
            logger.info("ResultMessage 수신 (subtype=%s, num_turns=%s)", subtype, num_turns)
            if (subtype == "success" and num_turns == 0 and not session.turn_saw_assistant
                    and not (getattr(msg, "result", "") or "").strip()
                    and not getattr(msg, "is_error", False)):
                logger.info("빈 ResultMessage(num_turns=0, 본문 없음) — 모델 발화 전 프리앰블로 판단, "
                            "턴 종료로 보지 않는다(§11)")
                return None
            if subtype not in _TERMINAL_RESULT_SUBTYPES:
                logger.warning("ResultMessage subtype 예상 밖: %s — 턴 종료로 처리(§11 회귀 감시)",
                               subtype)
            if subtype == "error_max_turns":
                logger.warning("턴 한도(max_turns) 도달로 중단 — num_turns=%s. 모델이 회수 절차를 "
                               "끝내지 못했을 수 있다(서버 수집 안전망이 이어받는다)", num_turns)
            is_error = bool(getattr(msg, "is_error", False))
            if is_error or (subtype is not None and subtype != "success"):
                raw = str(getattr(msg, "result", "") or "")
                code, hint = _classify_error_text(f"{subtype} {raw}")
                errors = getattr(msg, "errors", None)
                if isinstance(errors, (list, tuple)) and errors:
                    extra = " | ".join(str(x) for x in errors[:5])
                    if code == "agent_error":
                        rcode, rhint = _classify_error_text(extra)
                        if rcode == "resume_not_found":
                            code, hint = rcode, rhint
                    raw = f"{raw} | {extra}" if raw else extra
                code, hint = _image_model_error(session, code, f"{subtype} {raw}") or (code, hint)
                if code == "resume_not_found":
                    session.sdk_session_id = None
                    session.restored_interrupted = False
                    session.conversation_images = 0
                if not hint:
                    hint = _RESULT_ERROR_HINTS.get(str(subtype), "")
                detail = f"ResultMessage(subtype={subtype}): {raw[:500] or '(본문 없음)'}"
                logger.warning("오류로 끝난 턴 — code=%s subtype=%s is_error=%s: %s",
                               code, subtype, is_error, raw[:200] or "(본문 없음)")
                try:
                    await session.send(MT.ERROR, {
                        "code": code,
                        "message": f"{hint}\n({detail})" if hint else detail})
                except Exception:       # noqa: BLE001 — 안내가 결과 반환을 막으면 안 된다
                    logger.exception("오류 안내 전송 실패 — 턴 결과 반환은 계속 진행한다")
            session.lock_sdk_session()
            metrics: dict = {}
            if usage:
                metrics["usage"] = usage
            if num_turns is not None:
                metrics["num_turns"] = num_turns
            failed = bool(is_error or (subtype is not None and subtype != "success"))
            response = getattr(msg, "result", "") or ""
            return {
                "response": response,
                "metrics": metrics,
                "failed": failed,
                "bookkeeping": bool(not failed and num_turns == 0 and not str(response).strip()),
                "origin": _result_origin(msg),
            }

        subtype = getattr(msg, "subtype", None)
        if subtype in _TASK_EVENT_SUBTYPES:
            data = getattr(msg, "data", None)
            if not isinstance(data, dict):
                data = {k: getattr(msg, k, None)
                        for k in ("task_id", "tool_use_id", "status", "summary", "description",
                                  "usage", "task_type", "patch", "tasks", "owned_by_subagent",
                                  "is_backgrounded", "subagent_type", "prompt")}
            if subtype == "task_started":
                await note_task_started(session, data)
            elif subtype == "task_progress":
                await note_task_progress(session, data)
            elif subtype == "task_notification":
                await note_task_terminal(session, data, source=subtype)
            elif subtype == "task_updated":
                await note_task_terminal(session, data, source=subtype)
            elif subtype == "background_tasks_changed":
                note_background_tasks(session, data)
            return None

        if name == "SystemMessage":
            if subtype == "session_state_changed":
                _note_cli_state(session, getattr(msg, "data", None))
                return None
            if subtype == "init" and not session.turn_logged_cli_skills:
                session.turn_logged_cli_skills = True
                data = getattr(msg, "data", None)
                _log_cli_skills(data)
                _warn_tool_search(data)
                loaded = data.get("skills") if isinstance(data, dict) else None
                if session.turn_skill_plugin and isinstance(loaded, list) and session.turn_skill not in loaded:
                    logger.warning("고른 스킬 %s를 CLI가 로드하지 않았다 — 슬래시가 평문으로 갈 수 있다 "
                                   "(플러그인 %s · CLI 스킬 %d개)", session.turn_skill,
                                   session.turn_skill_plugin, len(loaded))
            elif subtype == "api_retry":
                await _relay_api_retry(session, getattr(msg, "data", None))
            elif subtype == "compact_boundary":
                await _relay_compaction(session, getattr(msg, "data", None))
            elif subtype == "status":
                await _relay_cli_status(session, getattr(msg, "data", None))
            elif subtype != "init" and session.note_unclassified("system", str(subtype)):
                logger.info("미처리 SystemMessage subtype: %s — §11 관측", subtype)
            return None

        if name == "UserMessage":
            blocks = getattr(msg, "content", None)
            if isinstance(blocks, list):
                for block in blocks:
                    is_result = (type(block).__name__ == "ToolResultBlock"
                                 or getattr(block, "type", None) == "tool_result")
                    if not is_result:
                        continue
                    tuid = getattr(block, "tool_use_id", None) or getattr(block, "id", None)
                    if getattr(block, "is_error", False) and not parent:
                        failed = session.turn_tool_uses.get(str(tuid or ""), "(이름 미상)")
                        if tuid:
                            session.turn_failed_tool_ids.add(str(tuid))
                        detail = str(getattr(block, "content", ""))[:300] or "(내용 없음)"
                        if failed in _SUBAGENT_HARVEST_TOOLS or failed in _SUBAGENT_TOOL_NAMES:
                            logger.warning("서브에이전트 도구 실패(메인): %s — %s. 사전승인 목록"
                                           "(_SUBAGENT_TOOL_NAMES/_SUBAGENT_HARVEST_TOOLS)과 SDK "
                                           "실제 도구명을 확인하라(§11)", failed, detail)
                        else:
                            logger.warning("모델 도구 실패(메인): %s — %s", failed, detail)
                    if not (tuid and tuid in session.active_agents):
                        continue
                    info = session.active_agents[tuid]
                    dur = time.monotonic() - info["start"]
                    if is_background_ack(info, block, dur):
                        await note_background_ack(session, tuid)
                        continue
                    await end_subagent(session, tuid, result_block=block)
            if parent:
                await emit_subagent_progress(
                    session, parent, blocks if isinstance(blocks, list) else [])
            return None

        if session.note_unclassified("msg", name):
            logger.info("미처리 SDK 메시지 타입: %s (§11 감시 — 클래스명 변경·신규 이벤트)", name)
        return None
