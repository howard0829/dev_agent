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
from .llm.env import AgentEnvSpec, MissingCredential, build_agent_env, redact_env
from . import env_notes
from .env_notes import session_context_note
from .transcript_restore import INTERRUPTED_TURN_NOTE
from .hooks import build_hooks
from .steer import STEER_IDLE_SECONDS, build_tap_transport
from . import skills as _skills
from .subagent import (
    _SUBAGENT_COLLECT_MAX_SECONDS,
    _SUBAGENT_HARVEST_TOOLS, _SUBAGENT_READ_TOOLS, _SUBAGENT_TOOL_NAMES,
    _NOTIFICATION_FOLLOWUP_SECONDS,
    begin_subagent, emit_subagent_progress, end_subagent, is_background_ack, note_background_ack,
    note_background_tasks, note_task_progress, note_task_started, note_task_terminal,
    reconcile_missing_agents,
)
from .transcript import _dedupe_outputs, harvest_from_transcripts
from .turn_summary import _PLACEHOLDER_MAX_CHARS, log_turn_summary
from .prompts import DEEPASSIST_IDENTITY, DEEPASSIST_TOOL_GUIDE
from .protocol import MessageType as MT, tool_call_update
from .ws.session import Session

logger = logging.getLogger(__name__)

try:  # SDK는 런타임 의존 — 미설치 환경에서도 서버 import는 가능해야 함
    from claude_agent_sdk import ClaudeAgentOptions, query
    _SDK_OK, _SDK_ERR = True, ""
except Exception as e:  # noqa: BLE001
    _SDK_OK, _SDK_ERR = False, str(e)

# [L-1] ResultMessage는 SDK 계약상 턴의 최종 메시지라 run()이 여기서 break한다. 아래는 알려진
# 종료형 subtype — 예상 밖 subtype이 오면 조기종료 회귀 감시를 위해 경고만 남기고(제어흐름은
# 그대로 break) 넘어간다. break를 subtype으로 게이팅하지 않는 이유: 비종료 subtype을 안 끊으면
# a10ba9a가 고친 '턴 미종료 freeze'가 재발할 수 있어서다(§11).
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
#   기다린다 — `docs/concepts/subagent-spawn-vs-harvest.html` 정정 절.
# 아래 예산은 **무활동 창**이다(메인 스트림에 메시지가 올 때마다 연장, `_SUBAGENT_COLLECT_MAX_SECONDS`로
# 클램프). 서브에이전트가 종료를 영영 보고하지 않는 병리적 경우에만 발동하는 안전망이다.
_DRAIN_BUDGET_SECONDS = 1800.0   # 터미널 ResultMessage 이후 무활동 허용(초)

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
    "gate_clear": "남은 일 없음(즉시 종료)",
    "drain_budget": "drain 예산 초과",
}
# 예산이 끊은 종료 — 이 사유는 **작업을 버렸을 수 있다**는 뜻이라 WARNING으로 올린다.
_LOOP_EXIT_TRUNCATED = ("drain_budget",)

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
_ERROR_HINTS: tuple[tuple[str, tuple[str, ...], str], ...] = (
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
    # ⚠ **auth보다 앞에 둔다.** 아래 auth 항목은 맨 substring "401"에 걸리는데, 컨텍스트 초과
    #   메시지에는 토큰 수가 그대로 실린다("… resulted in 140100 tokens …") — 뒤에 두면 숫자에
    #   401이 우연히 섞인 순간 "API Key를 확인하세요"라는 **완전히 틀린 안내**가 나간다.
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
     ("401", "unauthorized", "invalid api key", "invalid_api_key", "authentication_error"),
     "LLM 인증에 실패했습니다 — 설정 패널의 API Key를 확인하세요."),
    ("llm_rate_limited",
     ("429", "rate limit", "rate_limit"),
     "요청이 일시적으로 제한되었습니다(429) — 잠시 후 다시 시도하세요."),
    ("llm_model_not_found",
     ("404", "model not found", "does not exist"),
     "모델을 찾을 수 없습니다 — LiteLLM의 model_name과 선택한 모델이 일치하는지 확인하세요."),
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
        if any(hint in lowered for hint in hints):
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
      실측이다. 형태가 다르면 조용히 비우지 않고 그 사실을 남긴다.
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
                out.append(x["name"])           # plugins는 {name, path, source}
        return out

    skills, slash, plugins = names("skills"), names("slash_commands"), names("plugins")

    def fmt(v: list[str] | None) -> str:
        if v is None:
            return "필드 없음"
        shown = ", ".join(v[:_CLI_SKILLS_LOG_MAX])
        more = f" 외 {len(v) - _CLI_SKILLS_LOG_MAX}개" if len(v) > _CLI_SKILLS_LOG_MAX else ""
        return f"{len(v)}개 [{shown}{more}]"

    logger.info("CLI init — 스킬 %s · 슬래시 명령 %s · 플러그인 %s",
                fmt(skills), "필드 없음" if slash is None else f"{len(slash)}개", fmt(plugins))


# 스킬 id 형식 — `<네임스페이스>:<디렉토리 이름>`. deepassist = 운영자 기본 스킬, mine = 사용자 스킬(2단계).
# CLI 내장 스킬(`code-review` 등)은 이 형식이 아니다 — 칩 경로로는 실행할 수 없다(설계 D14).
_SKILL_ID_RE = re.compile(r"^(deepassist|mine):[a-z0-9][a-z0-9-]{0,47}$")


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
        # 내 스킬 — 이 연결의 세션 사본(ws/skills_sync.UserSkills)만 본다. 통과하면 그 순간의 버전을 이 턴에 고정한다
        # (턴 도중 동기화가 와도 이 턴은 옛 버전으로 끝나고, 회전이 그 버전을 지우지 않는다 — V12).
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
    """
    try:
        shown = json.dumps(input_data, ensure_ascii=False, indent=2, default=str)
    except (TypeError, ValueError):
        shown = repr(input_data)
    if len(shown) > _APPROVAL_INPUT_PREVIEW:
        shown = shown[:_APPROVAL_INPUT_PREVIEW] + "\n…(생략)"
    bare = str(tool_name).split("__")[-1]
    files = [input_data[k] for k in ("file_path", "path") if isinstance(input_data, dict) and isinstance(input_data.get(k), str)]
    return {
        "id": rid, "request_id": rid,
        "tool_name": tool_name, "input": input_data,
        "title": f"도구 실행 승인 — {bare}",
        "summary": f"`{tool_name}`\n\n```json\n{shown}\n```",
        "estimated_files": files,
        "timeout_seconds": int(timeout),
        "on_timeout": "reject",
    }


class Orchestrator:
    def _build_options(self, session: Session):
        # SDK 의존 모듈은 지연 import — SDK 미설치 시 서버 import가 깨지지 않게.
        from .tools.delegated import build_delegated_server
        from .tools.knowledge import build_knowledge_server

        # 승인 게이트(§11-미검증). APPROVAL_TOOLS에 든 위임 도구는 allowed_tools에서 빼야
        # SDK가 can_use_tool 콜백으로 라우팅한다(사전승인=allowed면 콜백을 스킵함). APPROVAL_TOOLS가
        # 비어 있으면(기본) gated는 공집합이라 아래 목록은 종전과 완전히 동일 → 기본 동작 무변경.
        gated = {t for t in config.DELEGATED_TOOLS if t in config.APPROVAL_TOOLS}
        allowed = [f"{config.DELEGATED_PREFIX}{t}" for t in config.DELEGATED_TOOLS if t not in gated]
        allowed += [f"mcp__knowledge__{t}" for t in config.KNOWLEDGE_TOOL_NAMES]

        # in-process MCP(위임·knowledge) + .env로 등록한 외부 MCP 병합.
        mcp_servers = {
            "deepassist": build_delegated_server(session),
            "knowledge": build_knowledge_server(),
        }
        mcp_servers.update(config.MCP_SERVERS)   # 외부 MCP (.env DEEPASSIST_MCP_SERVERS)
        # [H-2] .env로 등록한 외부 MCP 서버의 도구를 사전승인한다. 서버명만 알고 도구 목록은
        # 몰라도, SDK는 'mcp__<server>__*' glob(리터럴 mcp__<server>__ 프리픽스 뒤 와일드카드)로
        # 서버 전체를 통째 허용한다(introspection 불필요). 프리픽스만('mcp__<server>')은 무시되므로
        # 반드시 '__*'가 필요. 등록 자체가 사용자 opt-in이라 안전 — 없으면(기본) 아무 것도 추가 안 함.
        allowed += [f"mcp__{name}__*" for name in config.MCP_SERVERS]

        # ── 서브에이전트: 스폰 + **결과 회수**를 한 세트로 승인 ──
        # 스폰(Agent/Task)만 열고 회수(TaskOutput 등)를 닫아두면, 모델은 에이전트를 띄우고
        # ack만 받은 뒤 결과를 읽을 수단이 없어 "결과가 모이는 대로 정리하겠다"로 끝낸다.
        # 이것이 같은 증상이 리비전마다 재발한 근본 원인이었다 — 반드시 둘을 함께 승인한다.
        disabled_builtins = list(config.DISABLED_BUILTINS)
        if config.ALLOW_SUBAGENTS:
            allowed += list(_SUBAGENT_TOOL_NAMES) + list(_SUBAGENT_HARVEST_TOOLS)
        else:
            disabled_builtins += list(_SUBAGENT_TOOL_NAMES) + list(_SUBAGENT_HARVEST_TOOLS)

        # 프로바이더·접속정보 해석 → SDK 서브프로세스 환경변수 조립.
        # env 조립은 SDK를 모르는 순수 함수(llm/env.py)에 있다 — 여기서 결정되는 것이
        # "어떤 자격증명이 어느 백엔드로 나가는가"라 테스트 가능해야 하기 때문이다.
        # 키가 필요한데 없으면 MissingCredential이 올라간다(run()이 잡아 안내).
        provider, target = _resolve_target(session)
        agent_env = build_agent_env(provider, target, AgentEnvSpec.from_config())
        model = target.model
        # 클라이언트 OS 자동 인식(명시값 → 경로 형식) 후 OS별 지시문 주입 — 모델이 대상 OS를
        # 명확히 인지해 서버(Linux) 기준으로 파일 접근을 거부하지 않게 한다.
        # 문구 조립은 env_notes가 담당한다(SDK·세션을 모르는 순수 문자열 조립).
        client_os = session.client_os()
        meta = session.workspace_meta or {}
        shell = meta.get("shell", "")
        logger.info("클라이언트 OS 인식: %s (shell=%s, runtimes=%s)", client_os, shell or "-",
                    env_notes.format_interpreters(meta.get("interpreters")) or "-")
        note = session_context_note(client_os, session.workspace, shell, meta.get("interpreters"))
        # 정체성 문구를 **맨 앞**에 둔다 — 뒤쪽 긴 도구 지침에 묻히지 않게. preset은
        # 그대로 두고 append로만 덮는다(preset을 갈아치우면 claude_code의 작업 지침이
        # 통째로 사라져 성능이 떨어진다).
        guide = f"{DEEPASSIST_IDENTITY}\n\n{DEEPASSIST_TOOL_GUIDE}\n\n{note}"
        # ⚠ 이 append는 **세션 첫 턴의 것만** 모델에 닿는다 — CLI는 이어가는 세션에서 첫 턴의 시스템 프롬프트를 기록
        #   파일에서 다시 쓴다(2.1.294 실측, hooks.py 머리말). 턴마다 달라야 하는 글은 여기에 두지 말 것.
        opts = dict(
            model=model,
            system_prompt={
                "type": "preset", "preset": "claude_code",
                "append": guide,       # §9.1 도구 지침 + 클라 OS 컨텍스트
            },
            disallowed_tools=disabled_builtins,                # 내장 워크스페이스 도구(+서브에이전트) 제거
            allowed_tools=allowed,                             # 위임/서버직접 사전 승인
            mcp_servers=mcp_servers,
            permission_mode=config.PERMISSION_MODE,
            skills=config.skills_option(),
            # 토큰 델타 구독. 기본 on(2026-08-15 운영자 결정으로 승격). ⚠ 다중 클라 tick 지연 실측은 아직 미완
            # — 값·이유의 SSOT는 config.STREAM_PARTIAL 주석. 켜면 _translate이 받는 메시지
            # 종류가 늘어나므로 방어 패턴(클래스명+getattr)을 그대로 유지한 채 확장했다.
            include_partial_messages=config.STREAM_PARTIAL,
            # ── SDK stdout 프레임 상한(2026-09-03 사고) ──
            # 기본 1MB를 넘는 프레임 하나가 리더 태스크를 죽여 턴 전체가 끝난다(재동기화 없음).
            # 값·근거·남은 근본 원인은 config.SDK_MAX_BUFFER_BYTES 주석이 SSOT.
            # ⚠ 이건 완화다 — 함께 들어간 계측(도구 출력 크기 · CLI stderr 꼬리)이 본체다.
            max_buffer_size=config.SDK_MAX_BUFFER_BYTES,
            # CLI 서브프로세스의 stderr. 예전엔 콜백이 없어 통째로 버려졌고, 스트림이 끊긴
            # 턴에서 CLI측 단서가 0줄이었다. 세션 링버퍼에 담아 두었다가 오류 경로에서 남긴다.
            # ⚠ 콜백은 이벤트 루프에서 동기로 불린다 — Session.note_cli_stderr 주석 참조.
            stderr=session.note_cli_stderr,
            # ⚠ CLI settings 파일을 하나도 로드하지 않는다 — **지우지 말 것.**
            # SDK(0.1.70+)는 위 `skills`가 지정되면 setting_sources를 ["user","project"]로
            # **자동 설정**한다(스킬 탐색용). 그러면 CLI가 `~/.claude/settings.json`을 읽는데,
            # settings의 `env` 블록은 아래 env(상속 환경)보다 **뒤에** 적용돼 덮어쓴다 —
            # 서버 계정으로 대화형 Claude Code도 쓰면 그쪽 ANTHROPIC_* 가 이겨서 에이전트가
            # 남의 엔드포인트로 나간다(실측 2026-08-01).
            # 대가: `~/.claude/skills`·프로젝트 스킬은 탐색되지 않는다(내장 스킬만).
            setting_sources=[],
            # 전체 부모 환경(PATH·HOME 등) + Anthropic 오버라이드. 조립은 llm/env.py 참조
            # (인증 모드·키 누출 방지·small 모델 고정이 모두 거기 있다).
            # ⚠ 이 env만으로는 접속이 보장되지 않는다 — 위 setting_sources와 한 세트다.
            env=agent_env,
        )
        # cwd는 클라이언트(다른 OS) 경로가 아니라 서버의 유효 디렉토리로 지정한다.
        # session.workspace(예: d:\KDK\...)를 cwd로 쓰면 SDK 서브프로세스가
        # 'Working directory does not exist'로 실패(멀티 OS 불변식). 실제 파일 접근은
        # 위임 도구가 클라에서 수행하므로 SDK cwd는 무관 — spawn에 필요한 자리 표시자일 뿐이다.
        # [L-3 정정] 예전엔 세션별로 cwd를 쪼갰다("SDK 세션/임시 파일 간섭" 우려). 실서버 관찰로
        # 그 전제가 틀린 것이 확인됐다 — cwd에는 **아무것도 쓰이지 않는다**. 세션 상태는
        # <CLAUDE_CONFIG_DIR>/projects/<cwd 슬러그>/<세션id>.jsonl 에 쌓이므로, cwd를 쪼개면
        # 오히려 접속 1회당 프로젝트 디렉토리가 하나씩 영구히 생겼다. 고정 경로로 되돌리고
        # 세션 구분은 SDK의 파일명(세션id)에 맡긴다. 자세한 근거는 Session.agent_cwd 참조.
        # [L-4 정정] "cwd에는 아무것도 쓰이지 않는다"는 여전히 맞지만, **projects 디렉토리에는
        # `<세션id>.jsonl` 말고도 쌓이는 것이 있다**: CLI가 큰 도구 결과를
        # `<CLAUDE_CONFIG_DIR>/projects/<슬러그>/<세션id>/tool-results/`에 spool하고 그 **서버
        # 경로를 모델에게 노출**한다. 모델이 그 경로를 read에 넘기면 위임된 클라(Windows)가
        # 절대 Linux 경로를 `c:\home\…`로 오판해 실패했다 → `tools/delegated.py`의
        # `_is_server_spool_path`가 그 경우만 위임을 우회해 서버에서 직접 읽는다.
        # ⚠ 이 스풀 디렉토리도 `Session.release()`의 회수 대상이다(트랜스크립트 `*.jsonl`과 한 쌍).
        #   회수하지 않던 시절엔 접속마다 무기한 누적됐다 — `Session.spool_dirs()` 참조.
        opts["cwd"] = session.ensure_agent_cwd()
        if session.sdk_session_id:
            opts["resume"] = session.sdk_session_id  # 멀티턴 연속성
        # 스킬 턴에만 플러그인을 싣는다(skills-ui.html D2) — 스킬을 고르지 않은 턴은 opts가 종전과 같다.
        # ⚠ 검증(§11): `plugins` kwarg·`{"type": "local", "path"}` 형태는 SDK 0.2.165 실측(`--plugin-dir`).
        #   기동 때 필드 존재를 확인하고 없으면 스킬 기능을 끈다(skills.build_catalog) — 여기까지 오지 않는다.
        plugins = _plugins_option(session)
        if plugins is not None:
            opts["plugins"] = plugins
        # ── 승인 게이트 배선 (§11-미검증) — APPROVAL_TOOLS 설정 시에만 활성 ──
        # SDK가 can_use_tool을 호출하려면 세 조건이 함께 필요: (1) 스트리밍 입력(run()에서 처리)
        # (2) PreToolUse keep-alive 훅 (3) 대상 도구를 allowed에서 제외(위 gated). 실사용 전
        # SDK 스모크 테스트로 검증할 것. APPROVAL_TOOLS가 비면 아래는 건너뛰어 기본 경로 무변경.
        if config.APPROVAL_TOOLS:
            opts["can_use_tool"] = self._make_can_use_tool(session)
        # 훅은 hooks.build_hooks 한 곳에서 만든다 — 승인 게이트의 keep-alive와 이번 턴의 추가 맥락.
        # 복원 뒤 첫 턴이 스킬 턴이면 중단 안내를 UserPromptSubmit 훅으로 싣는다: 프롬프트 앞이면 슬래시가 0번 위치가
        # 아니어서 디스패치되지 않고, 시스템 프롬프트는 이어가는 세션에서 버려진다(hooks.py 머리말). 플래그는
        # `_augment_prompt`가 내린다 — 같은 턴의 산출물 종합 쿼리(`_build_options` 재호출)에는 다시 싣지 않는다.
        turn_note = INTERRUPTED_TURN_NOTE if (session.turn_skill_plugin and session.restored_interrupted) else None
        hooks = build_hooks(approval_gate=bool(config.APPROVAL_TOOLS), prompt_context=turn_note)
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
                return PermissionResultAllow(updated_input=input_data)   # 게이트 대상 아님
            rid = uuid.uuid4().hex
            try:
                resp = await session.bridge.request(
                    MT.APPROVAL_REQUEST,
                    approval_request_payload(rid, tool_name, input_data, config.TOOL_MAX_TIMEOUT),
                    timeout=config.TOOL_MAX_TIMEOUT)
            except TimeoutError as e:
                # 무응답 — 거부로 끝내고 카드를 닫는다(안 닫으면 버튼이 살아 있는 좀비 카드가 남는다).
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
                         "각 파일을 read하라.")
            parts.extend(f"- {p.replace(chr(92), '/')}" for p in paths)   # 백슬래시 → 슬래시

        # 프롬프트 **본문에 적힌** 경로는 아무도 검증하지 않았다 — 첨부(attached_paths)는 클라가
        # 존재를 확인하고 보내지만(chat-controller.attachPaths), 사용자가 타이핑한 경로는 오타·
        # 지난 머신의 경로·삭제된 폴더일 수 있다. 실측(2026-08-07)에서 모델이 존재하지 않는
        # 경로를 사실로 믿고 read→bash를 4회 반복해 턴 하나를 통째로 태웠다.
        if _TEXT_PATH.search(prompt or ""):
            parts.append("[경로 확인 규칙] 아래 요청에 적힌 경로는 **아직 확인되지 않은 문자열**이다"
                         "(사용자가 손으로 적었을 수 있다). 그 경로가 없다는 결과가 나오면 같은 "
                         "경로를 다시 두드리지 말고 mcp__deepassist__glob으로 실제 위치를 먼저 "
                         "찾아라(path 생략 시 워크스페이스 루트에서 검색). 찾지 못하면 다른 경로를 "
                         "추측하지 말고 존재하지 않는다는 사실을 사용자에게 알려라.")

        # 복원한 기록이 중단된 턴을 포함한다 — 복원 뒤 첫 턴에 **한 번** 알린다(설계 D14).
        # 자동 이어가기든 사용자가 직접 보낸 메시지든 같다. 모델이 상태를 확인하지 않고 같은
        # 수정을 다시 적용하는 것을 막는 유일한 장치다(위임 도구는 멱등하지 않다 — ADR-0007).
        if session.restored_interrupted:
            # 스킬 턴이면 `_build_options`가 UserPromptSubmit 훅으로 실었다 — 슬래시 앞에 두면 디스패치되지 않는다.
            if not session.turn_skill_plugin:
                parts.insert(0, INTERRUPTED_TURN_NOTE)
            session.restored_interrupted = False

        parts.append(prompt)
        text = "\n\n".join(p for p in parts if p)
        if session.turn_skill_plugin:
            # 스킬 턴 — 슬래시가 **0번 위치**여야 CLI가 디스패치한다. 첨부·경로 규칙·본문은 모두 `$ARGUMENTS`가
            # 된다(줄바꿈 포함, 문자열·스트리밍 입력 모두 — 2026-10-11 실측).
            return f"/{session.turn_skill} {text}" if text else f"/{session.turn_skill}"
        return text

    async def run(self, session: Session, prompt: str, steer=None) -> None:
        """턴 하나. `steer`(steer.SteerChannel)가 있으면 SDK 입력을 턴 수명 동안 열어 두고 추가 지시를 흘린다
        (docs/design/mid-turn-steering.html) — 없으면 종전과 같다."""
        if not _SDK_OK:
            await session.send(MT.ERROR, {
                "code": "sdk_missing",
                "message": f"claude-agent-sdk 미설치/로드 실패: {_SDK_ERR}"})
            # 오류로 끝나도 턴 종료 통지는 나가야 한다 — 안 보내면 UI가 '실행 중'에 갇혀
            # 사용자가 다시 입력할 수 없다(에러 토스트만 뜨고 입력창이 죽는다).
            session.begin_turn()          # turn_done 초기화 후 통지 1회
            await self.finish_turn(session)
            return

        session.begin_turn()
        result_payload = None
        saw_result = False
        try:
            # 스킬 검증 — `try` **안**이어야 한다: 밖이면 여기서 난 예외가 종료 통지 없이 태스크를 죽이고 handler가
            # 그 예외를 회수해 UI만 '실행 중'으로 잠긴다. 거절은 빈 턴을 한 번 닫는다(sdk_missing·자격증명과 같은 모양,
            # skills-ui.html D10) — 클라는 보내기 전에 턴을 열었으므로 agent_complete가 반드시 가야 한다.
            if session.turn_skill is not None:
                reason = _skill_rejection(session)
                if reason is not None:
                    logger.warning("스킬 거절 — %s", reason)
                    await session.send(MT.ERROR, {"code": "skill_unknown", "message": reason})
                    await self.finish_turn(session, result_payload)
                    return
            options = self._build_options(session)
            # 서브에이전트 허용 여부와 **실제로 나가는 접속 설정**을 매 턴 남긴다.
            # 연결 테스트는 서버 프로세스가 하고 에이전트는 SDK 서브프로세스가 하므로,
            # env 주입이 어긋나는 사고(예: ~/.claude/settings.json이 덮어쓴 2026-08-01 건)는
            # 테스트로 잡히지 않는다 — 이 한 줄이 "에이전트가 어디로 나갔는가"의 유일한
            # 관측 지점이다. 자격증명은 redact_env가 마스킹한다(원문 로깅 금지).
            logger.info("query 시작 — %s, auth=%s, 서브에이전트=%s, 스킬=%s",
                        redact_env(getattr(options, "env", {}) or {}), config.AUTH_MODE,
                        "허용" if config.ALLOW_SUBAGENTS else "차단(DEEPASSIST_ALLOW_SUBAGENTS=0)",
                        session.turn_skill if session.turn_skill_plugin else "-")
            full_prompt = self._augment_prompt(session, prompt)
            # 승인 게이트 활성 시 can_use_tool 콜백이 동작하려면 스트리밍 입력이 필요하다(§11-미검증).
            # 비활성(기본)이면 종전처럼 문자열 프롬프트 → 기본 경로 무변경.
            query_kw: dict = {}
            if steer is not None:
                # 실행 중 추가 지시(D2·D15) — 턴 수명 동안 열린 입력 스트림 + lifecycle을 파서 앞에서 받는 transport.
                # 승인 게이트의 스트리밍 요건도 이 스트림이 충족한다. 종합 쿼리(_synthesize)는 이 경로가 아니다.
                prompt_arg = steer.stream(steer.first_message(full_prompt))
                query_kw["transport"] = build_tap_transport(prompt_arg, options, steer.on_lifecycle)
            else:
                prompt_arg = self._as_user_stream(full_prompt) if config.APPROVAL_TOOLS else full_prompt
            # query()는 async generator. 아래 finally에서 aclose()로 명시적으로 닫아
            # SDK 서브프로세스를 확실히 종료한다(미종료 시 keepalive tool_progress 누수).
            agen = query(prompt=prompt_arg, options=options, **query_kw)
            # async for와 동일 의미로 이터레이터를 확보(직접 __anext__ 호출 위함). 대다수 async
            # generator는 __aiter__가 self라 agen 그대로지만, 방어적으로 해석한다.
            ait = agen.__aiter__() if hasattr(agen, "__aiter__") else agen
            drain_deadline = 0.0             # 무활동 창 마감(메인 스트림 활동마다 연장)
            drain_hard_deadline = 0.0        # 연장의 절대 상한
            n_results = 0                    # 메인 ResultMessage 수 — 2개 이상이면 알림에 깨어난 후속 턴
            anext_task: asyncio.Task | None = None
            stopping = False        # 사용자 중지/취소 — 정산을 기다리지 않고 즉시 정리한다
            exit_reason = "stream_end"       # 루프 종료 사유(_LOOP_EXIT_LABELS) — 종료 직후 1줄 확정

            last_msg_at = time.monotonic()   # 마지막 SDK 메시지 시각 — 게이트의 무활동 판정 근거

            def _extend_drain() -> None:
                nonlocal drain_deadline
                drain_deadline = min(time.monotonic() + _DRAIN_BUDGET_SECONDS, drain_hard_deadline)

            try:
                # 수동 반복 — 서브에이전트 drain(흐름제어)을 위해 async for 대신 __anext__을 쓴다.
                while True:
                    # ★ 정상 종료: 터미널 ResultMessage를 봤고 남은 일이 없음.
                    #   "남은 일" = **진행 중인 위임 왕복**(P0-B) + **진행 중인 서브에이전트**.
                    #   (남은 게 없으면 여기서 곧장 끝나 종전 동작 유지 — a10ba9a의 'ResultMessage 후
                    #    도구 지속' 회귀 방어도 그대로.)
                    if saw_result:
                        gate = await self._end_gate(session,
                                                    idle_seconds=time.monotonic() - last_msg_at)
                        # ── 추가 지시 게이트(D6·D7) — `_end_gate`(await 포함) **뒤**, 아래 close와 같은 동기 구간 ──
                        # 받았지만 종결되지 않은 추가 지시가 있으면 닫지 않는다(최종 답을 쓰던 중 들어온 것은 첫 result 뒤
                        # 새 모델 턴으로 처리된다 — 경우 B). 판정과 창 닫기 사이에 await가 없어야 그 사이에 수신 루프가
                        # 끼어들어 넣은 메시지가 aclose와 함께 사라지지 않는다.
                        if gate is None and steer is not None and steer.has_unfinished():
                            gate = "steer"
                        if gate is None:
                            if steer is not None:
                                steer.close("turn_ending")        # await 없음 — 이후 도착분은 rejected: turn_ending
                            exit_reason = "gate_clear"
                            break
                        if (gate == "steer" and time.monotonic() - last_msg_at >= STEER_IDLE_SECONDS):
                            # 추가 지시만 붙드는 게이트의 별도 상한(D12 ②) — 서브에이전트 예산(30/60분)을 쓰지 않는다.
                            logger.warning("추가 지시 대기 무활동 %.0fs 초과 — 미종결 %d건을 유실로 마감하고 턴을 끝낸다",
                                           STEER_IDLE_SECONDS,
                                           sum(1 for i in steer.items.values() if not i.terminal))
                            exit_reason = "drain_budget"
                            break
                        if time.monotonic() >= drain_deadline:
                            logger.warning("drain 예산 초과(무활동 %.0fs%s, 사유=%s) — 서브에이전트 %d개 / "
                                           "위임 %d건 미완료로 턴 종료. 남은 서브에이전트의 작업은 "
                                           "aclose로 함께 끝난다(§11)",
                                           _DRAIN_BUDGET_SECONDS,
                                           ", 절대 상한 도달" if time.monotonic() >= drain_hard_deadline else "",
                                           gate, len(session.active_agents),
                                           len(session.bridge.pending_ids))
                            exit_reason = "drain_budget"
                            break
                    try:
                        if saw_result:
                            # drain 모드 — 게이트를 주기적으로 재평가해야 하는데, `wait_for`는
                            # 타임아웃 시 `__anext__`을 **취소**해 async generator를 손상시킨다
                            # (재진입 불가). 그래서 Task로 감싸 `asyncio.wait`로 폴링한다 —
                            # 타임아웃이 나도 Task는 그대로 살아 다음 폴에서 이어 대기한다.
                            if anext_task is None:
                                anext_task = asyncio.ensure_future(ait.__anext__())
                            done, _ = await asyncio.wait({anext_task},
                                                         timeout=_DRAIN_POLL_SECONDS)
                            if not done:
                                continue                      # 게이트 재평가 (스트림은 무손상)
                            finished, anext_task = anext_task, None
                            msg = finished.result()
                        else:
                            msg = await ait.__anext__()
                    except StopAsyncIteration:
                        exit_reason = "stream_end"
                        break                                 # 제너레이터 자연 종료
                    logger.debug("SDK 메시지 수신: %s", type(msg).__name__)
                    last_msg_at = time.monotonic()
                    if (steer is not None and not steer.first_started and not steer.unsupported
                            and type(msg).__name__ == "AssistantMessage"
                            and not getattr(msg, "parent_tool_use_id", None)):
                        # D11 감시선 — 첫 메시지의 lifecycle `started`는 첫 AssistantMessage보다 먼저 온다(0단계 실측).
                        # 안 왔으면 lifecycle 경로가 죽은 것이다: 추정으로 게이트를 돌리지 않고 이 턴의 추가 지시를 끈다.
                        steer.mark_unsupported("첫 메시지의 lifecycle started가 첫 AssistantMessage까지 오지 않음")
                    rp = await self._translate(session, msg)
                    if saw_result:
                        _extend_drain()          # 무엇이든 도착했다 = CLI·서브에이전트가 살아 있다
                    if rp is not None:                        # 메인 세션 ResultMessage payload
                        n_results += 1
                        session.last_result_at = time.monotonic()
                        if saw_result:
                            # 터미널 이후의 ResultMessage는 **완료 알림에 깨어난 메인 모델의 후속 턴**이다
                            # (실측: 알림마다 system/init → 후속 답변 → ResultMessage가 하나씩 더 온다).
                            # 옛 코드는 이를 "서브에이전트 산출물"로 오인해 따로 모았다 — 실제로는
                            # 모델이 산출물을 이미 종합한 답변이므로 **최종 답변을 이것으로 갱신**한다.
                            # 텍스트는 AssistantMessage 경로로 이미 UI에 스트리밍됐고, 클라는
                            # agent_complete.response가 마지막 발화와 같으면 중복 표시하지 않는다.
                            prev = len((result_payload or {}).get("response", "") or "")
                            if rp.get("failed") or not (rp.get("response") or "").strip():
                                # D13 — 오류·빈 후속 결과는 직전 답을 덮지 않는다(오류 안내는 _translate가 이미 보냈다).
                                logger.info("후속 ResultMessage %d번째가 오류·빈 응답 — 직전 답변(%d자) 유지",
                                            n_results, prev)
                                continue
                            result_payload = rp
                            logger.info("후속 ResultMessage %d번째 — 최종 답변 갱신(%d자 → %d자), "
                                        "완료 알림 누적 %d건, 서브에이전트 잔여 %d개",
                                        n_results, prev, len(rp.get("response", "") or ""),
                                        session.turn_notifications, len(session.active_agents))
                            continue
                        result_payload, saw_result = rp, True
                        drain_hard_deadline = time.monotonic() + _SUBAGENT_COLLECT_MAX_SECONDS
                        _extend_drain()
                        pending = session.bridge.pending_ids
                        n_steer = sum(1 for i in steer.items.values() if not i.terminal) if steer is not None else 0
                        if n_steer:
                            # 추가 지시만 붙드는 경우 B — 서브에이전트·위임 조건 밖이라 따로 남긴다(개정 1 대조 항목).
                            logger.info("터미널 ResultMessage 수신 — 미종결 추가 지시 %d건, 큐의 후속 턴을 기다린다(상한 %.0fs)",
                                        n_steer, STEER_IDLE_SECONDS)
                        if session.active_agents or pending:
                            # SDK가 서브에이전트를 백그라운드로 돌려 최종 ResultMessage가 먼저 나온 경우 —
                            # DeepAssist는 서브에이전트를 통제하지 않고, 남은 것들이 끝날 때까지 턴 종료만
                            # 미룬다(흐름제어). 남은 게 없으면 active·pending이 비어 다음 top에서 곧장 break.
                            logger.info("터미널 ResultMessage 수신 — 서브에이전트 %d개 / 위임 왕복 %d건 "
                                        "진행 중, 완료 알림까지 턴 종료 보류(무활동 %.0fs · 상한 %.0fs)",
                                        len(session.active_agents), len(pending),
                                        _DRAIN_BUDGET_SECONDS, _SUBAGENT_COLLECT_MAX_SECONDS)
                            if session.active_agents:
                                await session.send(MT.STATUS_UPDATE, {
                                    "message": f"서브에이전트 {len(session.active_agents)}개의 완료를 "
                                               f"기다리는 중입니다…"})
                # ★ 루프가 **어떻게** 끝났는지 한 줄로 확정한다. drain 진입 로그는 있었지만
                #   종료 로그가 없어, 산출물을 확보하고 정상 종료한 턴과 예산 만료로 뒤쪽 작업을
                #   버린 턴을 사후에 구분할 수 없었다(안전망의 성패가 안 보였다).
                level = (logger.warning if exit_reason in _LOOP_EXIT_TRUNCATED
                         else logger.info)
                level("메시지 루프 종료 — 사유=%s(%s) · ResultMessage %d개 · 완료 알림 %d건 · "
                      "서버수집 %d건 · 서브에이전트 잔여 %d개 · 위임 잔여 %d건",
                      exit_reason, _LOOP_EXIT_LABELS.get(exit_reason, "?"),
                      n_results, session.turn_notifications, len(session.collected_outputs),
                      len(session.active_agents), len(session.bridge.pending_ids))
            except asyncio.CancelledError:
                stopping = True                               # 중지 요청 — 정산 생략(즉시 응답)
                raise
            finally:
                # [P0-B] aclose()는 SDK task group을 무너뜨려 실행 중인 위임 도구 handler를
                # 취소한다. 닫기 전에 진행 중인 왕복을 유예시간만큼 정산해, 사용자 PC에서 이미
                # 돌고 있는 작업의 결과를 살린다. 유예를 넘긴 것은 bridge가 tool_cancel로 통지.
                # (정산 → __anext__ 정리 → aclose 순서: SDK를 최대한 살려둔 채 정산한다.)
                # 단 사용자가 중지를 눌렀다면 기다리지 않는다 — 중지는 즉시 반응해야 한다.
                if steer is not None:
                    # 창 닫기 — 정상 경로에선 위 게이트의 close와 중복(멱등)이고, 예산 초과·스트림 종료·예외·취소를 덮는다.
                    # 동기 호출이라 취소 처리 중에도 안전하다. SDK 쪽도 aclose가 stream_input 태스크를 취소한다(F11).
                    steer.close("stopped" if stopping else exit_reason)
                grace = 0.0 if stopping else _SETTLE_GRACE_SECONDS
                leftover = await session.bridge.wait_settled(grace)
                if leftover:
                    logger.warning("위임 왕복 정산 유예(%.0fs) 초과 — %d건을 취소한다 (id=%s)",
                                   _SETTLE_GRACE_SECONDS, len(leftover), leftover)
                if anext_task is not None and not anext_task.done():
                    anext_task.cancel()                       # 어차피 닫으므로 여기선 안전
                    with contextlib.suppress(BaseException):
                        await anext_task
                aclose = getattr(agen, "aclose", None)
                if aclose is not None:
                    try:
                        await aclose()
                    except Exception as e:  # noqa: BLE001 — 종료 정리는 best-effort
                        # ⚠ 삼키면 안 된다. aclose 실패 = SDK가 살아남았다는 뜻이고,
                        #   그 뒤 서브에이전트가 계속 도는 사고의 직접 원인이 된다.
                        logger.warning("SDK 제너레이터 종료(aclose) 실패 — %s: %s "
                                       "(SDK가 살아남아 턴 종료 후에도 작업할 수 있다, §11)",
                                       type(e).__name__, e)
        except MissingCredential as e:
            # SDK를 띄웠다가 401로 죽으면 사용자는 원인을 알 수 없다 — **턴을 시작하기 전에**
            # 거부하고 무엇을 해야 하는지 알린다. 종료 통지는 여기서도 반드시 나가야 한다.
            logger.warning("자격증명 없음 — 턴 미시작: %s", e)
            await session.send(MT.ERROR, {
                "code": "missing_credential", "message": str(e)})
            await self.finish_turn(session, result_payload)
            return
        except asyncio.CancelledError:
            # 중지/리셋/연결종료. 통지는 이미 handler가 즉시 보냈을 수 있으므로 멱등 호출.
            await self.finish_turn(session, result_payload, stopped=True)
            raise
        except Exception as e:  # noqa: BLE001
            logger.exception("에이전트 실행 오류")
            # CLI측 단서를 함께 남긴다 — 예외 한 줄만으로는 "어느 프레임이 스트림을 끊었나"를
            # 가릴 수 없다(2026-09-03). 이 두 줄이 다음 재발 때의 유일한 판별 수단이다.
            _log_cli_stderr_tail(session, type(e).__name__)
            # 확정 가능한 원인만 사람 말로 덧붙인다. 예외 원문(타입명 포함)은 **지우지 않는다** —
            # 분류가 틀렸거나 미분류일 때 유일한 진단 단서다.
            code, hint = _classify_agent_error(e)
            if code == "resume_not_found":
                # 그 세션 id로는 다시 이어갈 수 없다 — 다음 메시지는 새 대화로(설계 §07).
                session.sdk_session_id = None
                session.restored_interrupted = False
            detail = f"{type(e).__name__}: {e}"
            await session.send(MT.ERROR, {
                "code": code,
                "message": f"{hint}\n({detail})" if hint else detail})
            # 오류로 끝나도 턴은 끝난 것이다. 이걸 안 보내면 UI가 영영 '실행 중'에 머문다.
            await self.finish_turn(session, result_payload)
            return

        if not saw_result:
            logger.warning("ResultMessage 없이 종료 (SDK 메시지 형태 확인 필요, §11)")

        # ── 서브에이전트 산출물 정산 ──
        # 현행 CLI의 정상 경로에서는 할 일이 없다: 완료 알림이 모델을 깨워 후속 ResultMessage로
        # 종합된 답변이 왔고(위 루프가 최종 답변으로 갱신), 그 시각은 마지막 알림보다 늦다.
        # 폴백은 **모델이 알림을 보지 못한 채** 루프가 끝난 경우에만 — drain 예산 초과·스트림
        # 파손·옛 SDK(첫 result에서 stdin을 닫아 후속 턴이 없는 경우). 그때 서버가 쥔 것은:
        #   ① 알림 summary / 동기 실행 ToolResult 본문   → `session.collected_outputs`
        #   ② ①이 비었을 때 디스크 트랜스크립트          → `transcript.harvest_from_transcripts`
        # ⚠ 모델이 알림을 본 뒤 답을 다시 썼으면(last_result_at ≥ last_notification_at) 서버 수집분은
        #   **쓰지 않는다** — 이미 답변에 반영돼 있어 덧붙이면 중복이다. 답이 예고문(300자 미만)이면
        #   본 것과 무관하게 산출물을 살린다(예고문만 받는 것보다 낫다).
        original = ((result_payload or {}).get("response", "") or "").strip()
        # 모델이 산출물을 답변에 반영했는가 — 반영했으면 서버 수집분을 덧붙이지 않는다(SDK가 core
        # agent다, 중복 제어 금지). 판정은 CLI 경로에 따라 다르다:
        #   · 완료 알림이 온 현행 CLI → 모델이 **마지막 알림보다 늦게** 답을 썼는가.
        #   · 알림이 없던 옛 CLI/동기 실행 → 모델이 **회수 도구를 실제로 불렀는가**(turn_harvests).
        # 이 분기가 옛 안전망(스폰했는데 회수 0회면 서버가 대신 건짐)을 그대로 보존한다.
        if session.turn_notifications:
            model_integrated = session.last_result_at >= session.last_notification_at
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
                # 턴 요약·barren 판정이 폴백 성과를 보게 한다(이 분기는 직전에 0건이었으므로
                # 중복 걱정이 없다). 안 넣으면 살려낸 턴이 "산출물 없이 종료"로 찍힌다.
                session.collected_outputs.extend(harvested)
            if harvested and not model_integrated:
                logger.warning("모델이 마지막 완료 알림 뒤에 답변을 갱신하지 못했다(알림 %d건, "
                               "루프 종료 사유 참조) — 서버 수집분 %d건으로 답변을 보강한다",
                               session.turn_notifications, len(harvested))
        elif session.collected_outputs:
            logger.info("서버 수집분 %d건은 사용하지 않는다 — 모델이 완료 알림 %d건을 본 뒤 "
                        "답변(%d자)을 갱신했다", len(session.collected_outputs),
                        session.turn_notifications, len(original))

        if harvested:
            # 모델이 종합하지 못한 서브에이전트 산출물을 살려 최종 답변에 넣는다.
            #
            # 배치 규칙: 메인 응답이 **실질적이면 그대로 머리에 두고** 산출물을 아래에 덧붙인다.
            # 예고문(짧은 "곧 전달하겠습니다"류)이면 그것을 머리에 두면 안 되므로 버리고
            # 산출물을 본문으로 올린다. 실측 사례: 74자 예고문 / 7923자 실답변 둘 다 존재.
            # ① 먼저 모델에게 종합을 맡긴다(resume으로 직전 맥락 유지). 성공하면 그것이 최종 답변.
            synthesized = await self._synthesize(session, harvested, original)
            if synthesized:
                result_payload = dict(result_payload or {})
                result_payload["response"] = synthesized
                await self.finish_turn(session, result_payload)
                return
            # ② 종합 실패 시 폴백 — 원문이라도 전달한다(아래).
            body = "\n\n---\n\n".join(harvested)
            block = (f"### 서브에이전트 산출물 {len(harvested)}건\n"
                     f"> 메인 에이전트가 종합하지 못해 서버가 대신 수집했습니다. 종합 정리는 "
                     f"되어 있지 않으니 필요하면 이어서 요청하세요.\n\n{body}")
            if len(original) >= _PLACEHOLDER_MAX_CHARS:
                merged = f"{original}\n\n---\n\n{block}"      # 실질 답변 우선
                logger.info("메인 응답 %d자 유지 + 산출물 %d건 덧붙임", len(original), len(harvested))
            else:
                merged = block                                  # 예고문은 버린다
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
            options = self._build_options(session)   # resume=sdk_session_id 포함
        except Exception as e:  # noqa: BLE001
            logger.warning("종합 옵션 조립 실패 — %s: %s", type(e).__name__, e)
            return None
        logger.info("서브에이전트 산출물 %d건 종합 시작 (resume=%s)",
                    len(collected), session.sdk_session_id)
        await session.send(MT.STATUS_UPDATE, {"message": "수집한 결과를 종합하는 중입니다…"})

        async def _run() -> str:
            out = ""
            agen = query(prompt=prompt, options=options)
            try:
                async for m in agen:
                    # 종합 쿼리도 **서버가 만든 SDK 세션**이다 — id를 안 모으면 그 트랜스크립트가
                    # release() 회수 대상에서 빠져 서버에 영구히 남는다(회수 범위 불변식).
                    # 이 시점엔 이미 lock_sdk_session 상태라 resume 대상은 바뀌지 않는다.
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
        # 버퍼에 남은 델타를 **먼저** 내보낸다. agent_complete 뒤에 도착하면 클라는 이미
        # 턴을 닫은 뒤라 그 텍스트를 버린다 — 병합 창이 삼킨 것처럼 보이게 된다.
        try:
            await session.text.finish()
        except Exception:                       # noqa: BLE001 — 종료 통지를 막지 않는다
            logger.exception("잔여 텍스트 flush 실패 — agent_complete는 계속 진행한다")
        log_turn_summary(session, result_payload, stopped=stopped)
        if stopped:
            await session.send(MT.STATUS_UPDATE, {"message": "중지됨"})
        # 남은 서브에이전트가 있으면(중지·drain 예산 초과 등) UI 라이브 타이머가 좀비로
        # 남지 않게 end로 정리한다. 정상 경로에선 이미 비어 있어 no-op.
        for aid in list(session.active_agents.keys()):
            await end_subagent(session, aid, incomplete=True)
        # 남은 위임 도구 pending도 마감한다. 없으면 UI 카드가 **영원히 도는 상태**로 남는다
        # (SDK가 aclose 이후에도 handler를 부르다 취소되는 경로가 실재한다 — delegated.py
        # turn_done 가드 참조). 결과는 모르므로 실패로 단정하지 않고 미완으로 표기한다.
        # ⚠ 이 정리는 **agent_complete를 막을 수 없어야 한다.** 전송 실패(끊긴 연결이 아닌
        #   미분류 예외)가 여기서 올라오면 아래 종료 통지가 통째로 누락되고, UI는 입력창이
        #   잠긴 채 "실행 중"에 머문다 — 턴 종료 통지 1회 불변식이 깨진다.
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
        # ⚠ **와이어로 나가는 metrics는 열거해서 만든다 — `final["metrics"]`를 그대로 넘기지 말 것.**
        #   그 dict에는 `usage`(SDK ResultMessage가 준 값)가 들어 있는데, 형태를 보장할 수 없고
        #   (§11 미검증 — `turn_summary._usage_get`이 이미 dict/객체 양쪽을 방어한다) **클라
        #   어디에서도 읽지 않는다**(webview는 response·modified_files·diffs만 본다). 나갔다가
        #   직렬화에 실패하면 아래 안전망이 받아내지만, 애초에 싣지 않는 것이 옳다.
        #   ⚠ **소스(`_translate`)에서 빼면 안 된다** — 바로 위 `log_turn_summary`가 같은 dict의
        #   `usage`로 토큰 계측을 찍는다(컨텍스트 초과 곡선 관측). 로그가 먼저, 전송이 나중이라
        #   여기서만 걸러내면 관측은 그대로 살아 있다.
        #   ⚠ 화이트리스트인 이유: `usage`만 지우면 `metrics`에 다음 값을 넣을 때 같은 일이
        #   반복된다. **나가는 것을 열거**하면 그 부류가 닫힌다.
        src_metrics = final.get("metrics") or {}
        wire_metrics = {"num_turns": src_metrics["num_turns"]} if "num_turns" in src_metrics else {}
        # 추가 지시 요약(§06 `steers`) — **리터럴 앞에서** 받는다. 리터럴 안에서 예외가 나면 `turn_done=True` 뒤 try 밖으로
        # 새어 agent_complete가 통째로 빠진다(개정 1 대조). 항목이 있을 때만 싣고, 최소 payload 재시도에는 싣지 않는다.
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
        # ⚠ **이 전송이 실패해도 agent_complete는 나가야 한다.** 여기서 예외가 새면 세 가지가
        #   겹쳐 완벽한 무음이 된다: ① `turn_done`은 이 메서드 맨 위에서 이미 True라 재시도가
        #   멱등 가드에 막히고, ② run()의 마지막 finish_turn 호출은 try 블록 **밖**이라 예외가
        #   태스크로 탈출하며, ③ 그 태스크 예외는 handler가 `contextlib.suppress`로 회수한다
        #   (GC 트레이스백 소음 제거 목적). 결과: 서버 로그 0줄 + UI는 재접속 전까지 '실행 중'.
        #   직전 턴 요약이 정상으로 찍히기 때문에 오진까지 유발한다.
        #   그래서 여기서 **잡고, 남기고, 최소 페이로드로 한 번 더 시도**한다. (끊긴 연결은
        #   bridge._send_on_owner가 이미 흡수하므로 여기 오는 예외는 그것이 아니다.)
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
                # 여기까지 실패하면 UI는 잠긴 채 남는다. **조용히 넘기지 않는다** —
                # 이 트레이스백이 유일한 단서다(위 ①~③ 때문에 상류엔 아무것도 안 남는다).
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
        drain 예산(무활동 창·절대 상한)은 run() 루프가 관리한다. 종료 알림을 놓친 항목은
        `background_tasks_changed` 대조로 유예 뒤 마감한다(reconcile_missing_agents).
        """
        if session.bridge.pending_ids:
            return "pending"
        if session.active_agents:
            await reconcile_missing_agents(session)
            if session.active_agents:
                return "agents"
        if (session.last_notification_at > session.last_result_at
                and idle_seconds < _NOTIFICATION_FOLLOWUP_SECONDS):
            return "followup"
        return None

    async def _translate(self, session: Session, msg):
        """SDK 메시지 → UI 프로토콜 (방어적).

        ResultMessage면 완료 payload(dict)를 반환한다(여기서 agent_complete를 보내지
        않는다 — 조기 종료 방지를 위해 run()이 루프 종료 후 1회만 전송). 그 외 None.
        """
        name = type(msg).__name__
        # 서브에이전트 귀속 — 값이 있으면 이 메시지는 서브에이전트 실행 컨텍스트에서 나온 것.
        # (§11 미검증: 필드명 parent_tool_use_id. 방어적으로 getattr.)
        parent = getattr(msg, "parent_tool_use_id", None)

        # ── 세션 id 기록은 **분기보다 먼저** 한다 ──
        # 예전엔 SystemMessage/ResultMessage 두 분기에서만 기록했고, 그나마 ResultMessage는
        # `if parent: return None` 뒤에 있어 **서브에이전트 id가 아예 기록되지 않았다.**
        # 그 결과 ① 서브에이전트 트랜스크립트가 release() 회수 대상에서 빠져 서버에 무기한 남고
        # ② 산출물 디스크 폴백이 읽을 파일을 찾지 못했다. 어느 메시지로 오든 여기서 한 번 잡는다.
        # ⚠ 서브에이전트(parent 有) id는 회수·폴백 대상일 뿐 **resume 대상이 되면 안 된다** —
        #   덮어쓰면 다음 턴이 서브에이전트 세션을 이어받아 대화 맥락이 끊긴다.
        sid = getattr(msg, "session_id", None)
        if sid:
            session.note_sdk_session(sid, resume_candidate=not parent)

        # ── 토큰 델타(StreamEvent) — config.STREAM_PARTIAL을 켰을 때만 도착한다 ──
        # ⚠ 구조는 §11 미검증이라 dict 접근도 전부 방어적으로 한다. 모르는 형태면
        #   아래 미분류 관측(D7)에 걸려 로그로 드러나고, 턴은 계속 진행된다.
        if name in ("StreamEvent", "PartialAssistantMessage"):
            if parent:
                return None            # 서브에이전트 내부 델타 — 메인 답변에 섞지 않는다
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
                    # thinking_delta·input_json_delta 등. **버리지 않고 관측한다** —
                    # ThinkingBlock 수신 여부(설계안 §12)가 여기서도 드러난다.
                    logger.info("미분류 델타 종류: %s — §11 관측", dtype)
            elif etype == "content_block_stop":
                await session.text.block_stopped(index)
            elif etype in ("message_stop", "message_delta"):
                await session.text.flush()
            elif etype not in ("content_block_start", "message_start", "ping"):
                if session.note_unclassified("stream_event", str(etype)):
                    logger.info("미분류 StreamEvent 종류: %s — §11 관측", etype)
            return None

        if name == "AssistantMessage":
            blocks = getattr(msg, "content", None) or []
            if parent:
                # 서브에이전트 내부 산출 — 메인 답변(agent_text)으로 흘리지 않고 활동만 요약해 노출.
                await emit_subagent_progress(session, parent, blocks)
                return None
            session.turn_saw_assistant = True
            text_seq = 0          # 이 메시지에서 몇 번째 텍스트 블록인가(중복 억제의 키)
            for block in blocks:
                bname = type(block).__name__
                if bname == "ToolUseBlock" or getattr(block, "type", None) == "tool_use":
                    tool = getattr(block, "name", "") or ""
                    # 메인 세션이 시도한 도구를 모두 남긴다 — 회수 도구(TaskOutput 등)가 승인
                    # 누락으로 거부되면 지금까지 **아무 로그도 없어** 원인을 못 찾았다.
                    logger.info("모델 도구 호출: %s", tool or "(이름 없음)")
                    # id→이름을 기억해 둔다. 실패 ToolResult에는 이름이 없어(tool_use_id만) 이
                    # 매핑 없이는 "무엇이 거부됐는지"를 로그로 가릴 수 없다.
                    tuid = getattr(block, "id", None) or getattr(block, "tool_use_id", None)
                    if tuid and len(session.turn_tool_uses) < _TURN_TOOL_USE_CAP:
                        session.turn_tool_uses[str(tuid)] = tool or "(이름 없음)"
                    if tool in _SUBAGENT_READ_TOOLS:
                        session.turn_harvests += 1     # 실제 산출물 읽기
                    elif tool in _SUBAGENT_HARVEST_TOOLS:
                        session.turn_polls += 1        # 상태 조회 등(회수 아님)
                    if tool in _SUBAGENT_TOOL_NAMES:
                        await begin_subagent(session, block)   # 서브에이전트 스폰 감지
                    continue
                if bname == "TextBlock" or getattr(block, "type", None) == "text":
                    # 발송은 session.text 하나로 모은다 — 델타로 이미 나간 블록을 여기서
                    # 다시 보내지 않기 위한 **중복 억제**가 그 안에 있다(textstream 참조).
                    # `text_seq`는 이 메시지에서 몇 번째 텍스트 블록인가(델타와 순서가 같다).
                    await session.text.emit_block(getattr(block, "text", "") or "", text_seq)
                    text_seq += 1
                    continue
                # 어느 분기에도 걸리지 않은 블록 — **조용히 넘어가지 않는다**(설계안 D7).
                # 사고 과정이 ThinkingBlock으로 오는지 <think> 인라인으로 오는지를 지금까지
                # 로그로 확인할 수 없었던 것이 여기에 else가 없었기 때문이다.
                if session.note_unclassified("block", bname):
                    logger.info("미분류 SDK 블록: %s(type=%s) — §11 관측. 새 타입이면 "
                                "docs/design/progress-streaming.html §12를 볼 것",
                                bname, getattr(block, "type", None))
            # 메시지 경계 — 보류된 델타 꼬리를 확정해 내보내고 블록 상태를 초기화한다.
            await session.text.message_done()
            return None

        if name == "ResultMessage":
            if parent:
                # 서브에이전트 자체의 ResultMessage — 메인 턴 종료로 오인하면 조기 종료된다.
                # 종료 신호는 Agent ToolResult(아래 UserMessage)가 담당하므로 여기선 진행으로만.
                logger.debug("서브에이전트 ResultMessage(parent=%s) — 메인 종료 아님, 무시", parent)
                return None
            # [P3] ⚠ 위 parent 가드는 **거의 발동하지 않는다**: SDK의 ResultMessage에는
            # AssistantMessage/UserMessage와 달리 parent_tool_use_id 필드가 없다(§11 미검증).
            # 서브에이전트발 ResultMessage가 섞여 오면 메인 종료로 오인될 수 있다. 가드는
            # 방어적으로 남기되, 실제 안전망은 `_end_gate`다 — 살아있는 서브에이전트나 진행 중인
            # 위임 왕복이 있으면 이 payload를 받고도 턴을 끝내지 않는다. 오인 가능성 자체는
            # 아래 경고로 관측한다(정상 동기 실행이면 이 시점에 active_agents는 이미 비어 있다).
            if session.active_agents:
                # 남은 서브에이전트가 있으면 run() 루프의 _end_gate가 턴 종료를 보류하고, 완료
                # 알림에 깨어난 모델의 후속 ResultMessage가 최종 답변이 된다(2026-09-16 정정 —
                # 이전 문구 "버려진다"는 첫 result에서 stdin을 닫던 옛 SDK 전제였다).
                logger.info("ResultMessage 수신 시점에 서브에이전트 %d개 진행 중 — 완료 알림까지 "
                            "턴 종료 보류: %s", len(session.active_agents),
                            [i["name"] for i in session.active_agents.values()])
            # (세션 id 기록은 이 메서드 상단에서 이미 처리 — 여기서 중복 호출하지 않는다.)
            usage = getattr(msg, "usage", None) or {}
            subtype = getattr(msg, "subtype", None)
            num_turns = getattr(msg, "num_turns", None)
            logger.info("ResultMessage 수신 (subtype=%s, num_turns=%s)", subtype, num_turns)
            if (subtype == "success" and num_turns == 0 and not session.turn_saw_assistant
                    and not (getattr(msg, "result", "") or "").strip()
                    and not getattr(msg, "is_error", False)):
                # resume 프리앰블(실측 2026-09-16, CLI 2.1.272): 지난 세션의 미완 에이전트를 stopped로
                # 통지한 직후 CLI가 **모델을 돌리기 전에** 빈 ResultMessage(num_turns=0)를 먼저
                # 내놓는다. 이걸 터미널로 받으면 모델이 한 마디도 하기 전에 턴이 0자 응답으로 끝난다.
                # 모델의 답변(AssistantMessage)을 하나도 보지 못한 빈 성공 결과만 무시한다 —
                # 실패(is_error/subtype≠success)와 실제 빈 답변(num_turns≥1)은 종전대로 터미널이다.
                logger.info("빈 ResultMessage(num_turns=0, 본문 없음) — 모델 발화 전 프리앰블로 판단, "
                            "턴 종료로 보지 않는다(§11)")
                return None
            if subtype not in _TERMINAL_RESULT_SUBTYPES:   # [L-1] 예상 밖 subtype 감시
                logger.warning("ResultMessage subtype 예상 밖: %s — 턴 종료로 처리(§11 회귀 감시)",
                               subtype)
            if subtype == "error_max_turns":
                # 턴 한도로 **모델이 하려던 일이 잘렸다.** 회수 절차(TaskList→TaskOutput) 도중에
                # 잘리면 산출물이 없는 채로 끝난다 — INFO에 묻히면 "모델이 안 기다렸다"로 오진한다.
                # 이 줄이 반복되면 그때 max_turns 상향(옵션)을 검토할 것. 지금은 SDK 기본값이다.
                logger.warning("턴 한도(max_turns) 도달로 중단 — num_turns=%s. 모델이 회수 절차를 "
                               "끝내지 못했을 수 있다(서버 수집 안전망이 이어받는다)", num_turns)
            # ── 오류로 끝난 터미널 결과를 **사용자에게 알린다** ──
            # 예전엔 error_during_execution도 _TERMINAL_RESULT_SUBTYPES에 들어 있어 정상 종료로
            # 처리했는데, 그 경우 `result`가 대개 비어 있어 **오류 표시 없이 빈 답변**이 나갔다
            # (사용자에게는 '완료'로 보인다). 컨텍스트 한도 초과가 이 경로로 오면 원인을 알
            # 방법이 아예 없었다 — 서버 로그에도 subtype 한 줄만 INFO로 남는다.
            # ⚠ 조건에서 `subtype is None`을 제외한다: 필드명이 바뀌면(§11) subtype이 None이
            #   되는데, 그때 오류 프레임을 쏘면 **정상 턴 전부**에 오류 토스트가 뜬다. 그 회귀는
            #   위의 "subtype 예상 밖" 경고가 이미 잡는다.
            # ⚠ 분류표는 예외 경로(run()의 except)와 **공유**하고, 원문(`result`)은 지우지 않는다.
            is_error = bool(getattr(msg, "is_error", False))
            if is_error or (subtype is not None and subtype != "success"):
                raw = str(getattr(msg, "result", "") or "")
                code, hint = _classify_error_text(f"{subtype} {raw}")
                # CLI는 실행 오류 원문을 `result`가 아니라 `errors` 배열에 싣기도 한다(CLI 2.1.283 실측:
                # resume 실패 "No conversation found…"). ⚠ 그 배열은 **resume 실패를 가리는 데만** 쓴다 — 표 전체에
                # 대면 도구·MCP 오류 문구의 "404"·"401"이 모델·인증 실패로 오분류된다(2026-10-11 검증). 원문은 detail에 남긴다.
                errors = getattr(msg, "errors", None)
                if isinstance(errors, (list, tuple)) and errors:
                    extra = " | ".join(str(x) for x in errors[:5])
                    if code == "agent_error":
                        rcode, rhint = _classify_error_text(extra)
                        if rcode == "resume_not_found":
                            code, hint = rcode, rhint
                    raw = f"{raw} | {extra}" if raw else extra
                if code == "resume_not_found":        # 예외 경로와 같은 처리 — 다음 메시지는 새 대화로
                    session.sdk_session_id = None
                    session.restored_interrupted = False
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
                    # ⚠ 여기서 예외가 새면 이 payload가 run()의 except로 흘러 **모델의 답변이
                    #   통째로 사라진다**(부가 안내가 본체를 잡아먹는 형태). 사실은 남기되
                    #   (트레이스백 유지) 턴 종료 경로는 그대로 진행시킨다.
                    logger.exception("오류 안내 전송 실패 — 턴 결과 반환은 계속 진행한다")
            session.lock_sdk_session()   # 이후 서브에이전트 id가 resume 대상을 덮지 않게
            metrics: dict = {}
            if usage:
                metrics["usage"] = usage
            if num_turns is not None:
                # 턴 요약 로그가 이 값을 함께 찍는다 — "num_turns가 몇까지 갔나"를 요약 한 줄로
                # 확인하기 위함(회수 시도 중 한도에 걸렸는지 판별).
                metrics["num_turns"] = num_turns
            return {
                "response": getattr(msg, "result", "") or "",
                "metrics": metrics,
                # 오류로 끝난 결과인가 — 후속 ResultMessage가 직전 답을 덮을지 run()이 가린다(D13). 와이어엔 나가지 않는다
                # (finish_turn이 키를 열거한다).
                "failed": bool(is_error or (subtype is not None and subtype != "success")),
            }

        # ── 백그라운드 태스크 라이프사이클(`system` 서브타입 / SDK 0.2.x 전용 클래스) ──
        # 서브에이전트의 **실제 종료 신호**가 여기다(Agent ToolResult는 ack일 뿐). 클래스명이
        # SystemMessage든 TaskNotificationMessage든 subtype으로 분기한다(§11 — 두 형태 모두 실측).
        subtype = getattr(msg, "subtype", None)
        if subtype in _TASK_EVENT_SUBTYPES:
            data = getattr(msg, "data", None)
            if not isinstance(data, dict):
                # 전용 클래스가 data를 안 주는 SDK 버전 대비 — 필드에서 직접 긁는다(방어적).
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
            if subtype == "init" and not session.turn_logged_cli_skills:
                session.turn_logged_cli_skills = True
                data = getattr(msg, "data", None)
                _log_cli_skills(data)
                # 고른 스킬을 CLI가 실제로 로드했는가 — "파일은 있는데 CLI가 안 읽었다"를 잡는 대조 지점(§04).
                # 로드하지 않았으면 슬래시는 평문으로 모델에게 간다(오류 없음 — 실측). 내장 목록과는 비교하지 않는다(D14).
                loaded = data.get("skills") if isinstance(data, dict) else None
                if session.turn_skill_plugin and isinstance(loaded, list) and session.turn_skill not in loaded:
                    logger.warning("고른 스킬 %s를 CLI가 로드하지 않았다 — 슬래시가 평문으로 갈 수 있다 "
                                   "(플러그인 %s · CLI 스킬 %d개)", session.turn_skill,
                                   session.turn_skill_plugin, len(loaded))
            elif subtype != "init" and session.note_unclassified("system", str(subtype)):
                # 예전엔 init 외 subtype을 조용히 버려 어떤 프레임이 오는지조차 로그로 알 수 없었다(설계 D11 선행 조건).
                # ⚠ 최상위 type이 다른 프레임(`command_lifecycle`)은 SDK 파서가 버려 여기까지 오지 않는다 — steer.py의 tap.
                logger.info("미처리 SystemMessage subtype: %s — §11 관측", subtype)
            return None                         # 세션 id는 상단에서 이미 기록했다

        if name == "UserMessage":
            # [L-2] 도구 결과(tool_result) 재주입 메시지. 일반 도구 결과는 UI 번역 대상이 아니지만,
            # ToolResultBlock의 tool_use_id가 살아있는 서브에이전트(Agent 도구)면 그 서브에이전트의
            # **종료 신호**다(SDK가 백그라운드로 돌렸어도 여기서 결과가 메인 세션에 실려 온다).
            blocks = getattr(msg, "content", None)
            if isinstance(blocks, list):
                for block in blocks:
                    is_result = (type(block).__name__ == "ToolResultBlock"
                                 or getattr(block, "type", None) == "tool_result")
                    if not is_result:
                        continue
                    tuid = getattr(block, "tool_use_id", None) or getattr(block, "id", None)
                    if getattr(block, "is_error", False) and not parent:
                        # 메인 세션 도구 실패 — 승인 누락·인자 오류가 여기서만 드러난다.
                        # **어떤 도구가** 실패했는지 함께 남긴다(위 turn_tool_uses 매핑).
                        failed = session.turn_tool_uses.get(str(tuid or ""), "(이름 미상)")
                        # 턴 요약의 barren 판정이 이 집합을 빼고 센다 — 실패한 도구 시도가
                        # "활동"으로 위장해 빈 턴 경고를 침묵시키던 구멍(turn_summary.log_turn_summary).
                        if tuid:
                            session.turn_failed_tool_ids.add(str(tuid))
                        detail = str(getattr(block, "content", ""))[:300] or "(내용 없음)"
                        if failed in _SUBAGENT_HARVEST_TOOLS or failed in _SUBAGENT_TOOL_NAMES:
                            # 회수/스폰 도구의 실패는 성격이 다르다 — 모델 행동이 아니라 **승인
                            # 누락(allowed_tools)이나 도구명 드리프트**일 수 있다. 별도로 외친다.
                            logger.warning("서브에이전트 도구 실패(메인): %s — %s. 사전승인 목록"
                                           "(_SUBAGENT_TOOL_NAMES/_SUBAGENT_HARVEST_TOOLS)과 SDK "
                                           "실제 도구명을 확인하라(§11)", failed, detail)
                        else:
                            logger.warning("모델 도구 실패(메인): %s — %s", failed, detail)
                    if not (tuid and tuid in session.active_agents):
                        continue
                    # 백그라운드 스폰 ack는 완료가 아니다. 종료로 세면 active_agents가 비어 턴이
                    # 끝나고(aclose로 에이전트가 죽는다), 모델이 결과를 회수할 기회를 잃는다
                    # → 살려두어 _end_gate가 턴을 붙잡게 한다. 판정은 소요시간 하나가 아니라
                    # task_started 바인딩·ack 문구·소요시간 셋이다(`subagent.is_background_ack`).
                    info = session.active_agents[tuid]
                    dur = time.monotonic() - info["start"]
                    if is_background_ack(info, block, dur):
                        await note_background_ack(session, tuid)
                        continue
                    await end_subagent(session, tuid, result_block=block)
            if parent:
                # 서브에이전트 내부 도구 결과 — 진행 신호로만.
                await emit_subagent_progress(
                    session, parent, blocks if isinstance(blocks, list) else [])
            return None

        # 미처리 메시지 타입도 턴당 1회 INFO로 남긴다(설계안 D7). debug로만 두던 시절엔
        # 운영 로그 레벨에서 보이지 않아, 토큰 스트리밍을 켜면 무엇이 늘어나는지(StreamEvent
        # 계열)를 착수 전에 알 방법이 없었다 — 그 관측을 여기서 얻는다.
        if session.note_unclassified("msg", name):
            logger.info("미처리 SDK 메시지 타입: %s (§11 감시 — 클래스명 변경·신규 이벤트)", name)
        return None
