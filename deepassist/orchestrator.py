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
import os
import re
import time

from . import config
from .llm import registry as llm_registry
from .llm.env import AgentEnvSpec, MissingCredential, build_agent_env, redact_env
from .prompts import DEEPASSIST_TOOL_GUIDE
from .protocol import MessageType as MT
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
# 위임 도구가 모델에 노출되는 이름의 접두사. allowed_tools 조립과 턴 요약의 "실패한 위임 왕복"
# 판별이 같은 값을 봐야 하므로 상수 하나로 둔다(registry가 SSOT인 도구명과 짝).
_DELEGATED_PREFIX = "mcp__deepassist__"

# ── 서브에이전트 흐름제어 정책 ──
# DeepAssist는 서브에이전트를 **정의·통제하지 않는다**. 무엇을 어떻게 스폰할지는 Claude Agent
# SDK/모델이 결정한다(agents= 미지정 → SDK 기본 general-purpose 서브에이전트). DeepAssist의
# 역할은 오직 **흐름제어**다: (1) 메시지 스트림에서 서브에이전트 라이프사이클을 관측해 UI에
# 노출하고, (2) SDK가 서브에이전트를 백그라운드로 돌려 최종 ResultMessage가 먼저 나오더라도
# 남은 서브에이전트가 끝날 때까지 턴 종료(AGENT_COMPLETE)를 미룬다(drain). 아래 두 상수가
# drain의 유한 예산 — 서브에이전트가 종료를 보고하지 않아도 턴이 영구 freeze되지 않게 한다(§11).
# 정상 경로에선 서브에이전트가 끝나며 Agent ToolResult가 스트림에 실려 즉시 drain이 풀리므로,
# 이 예산은 '종료를 영영 보고하지 않는' 병리적 경우의 안전망일 뿐이다(대형 빌드 여유로 30분).
_DRAIN_BUDGET_SECONDS = 1800.0   # 터미널 ResultMessage 이후 서브에이전트 종료 최대 대기(초)

# [P0-B] aclose() 전에 진행 중인 **위임 왕복**을 정산할 유예(초). SDK 제너레이터를 닫으면
# task group teardown으로 도구 handler가 취소되어, 사용자 PC에서 실행 중이던 read/bash가
# CancelledError로 죽고 그 결과가 주인 없는 tool_result가 된다. 닫기 전에 기다려 준다.
_SETTLE_GRACE_SECONDS = 60.0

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
# 이 길이 미만의 메인 응답은 "완료되는 대로 전달하겠습니다"류 예고문으로 보고, 서버가 수집한
# 산출물로 최종 답변을 구성할 때 **머리에 두지 않는다**(실측 사례: 74자 예고문).
_PLACEHOLDER_MAX_CHARS = 300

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
    "collect_budget": "수집 예산 만료",
    "drain_budget": "drain 예산 초과",
}
# 예산이 끊은 종료 — 이 사유는 **작업을 버렸을 수 있다**는 뜻이라 WARNING으로 올린다.
_LOOP_EXIT_TRUNCATED = ("collect_budget", "drain_budget")

# 한 턴에 기억할 메인 세션 tool_use id→도구명 매핑의 상한. 도구 실패(is_error) 로그에 **어떤
# 도구가** 실패했는지 붙이기 위한 것 — 특히 회수 도구(TaskOutput 등)가 승인 누락으로 거부되는
# 경우가 지금까지 본문만 남고 이름이 없어 원인을 못 갈랐다. 무한 증가를 막으려 상한을 둔다.
_TURN_TOOL_USE_CAP = 512

# 산출물 1건의 상한(자). 트랜스크립트 폴백은 파일 전체를 담을 수 있어 반드시 자른다 —
# 종합(_synthesize) 프롬프트가 컨텍스트를 넘기면 회수 자체가 실패한다.
_HARVEST_MAX_CHARS = 20000
# 트랜스크립트 폴백이 읽을 파일 수 상한. 서브에이전트 수만큼만 있으면 되고, 그 이상이면
# 대상 산정(turn_sdk_session_ids)이 잘못된 것이므로 무한정 읽지 않는다.
_HARVEST_MAX_FILES = 32
# 보강 sid(⓪)의 "이번 턴 파일인가" 판정에 주는 여유(초). 파일 mtime과 턴 시작 시각을 비교하는데,
# 파일시스템 mtime 해상도·시계 오차로 경계에서 놓치는 것을 막는다(넉넉해도 지난 턴과는 분 단위로
# 벌어지므로 오염 위험이 없다).
_HARVEST_MTIME_SLACK_SECONDS = 5.0


# 클라가 실측해 보고하는 인터프리터. 여기 없는 키는 프롬프트에 싣지 않는다.
_INTERPRETER_KEYS = ("python3", "python", "node")
# 경로 하나의 길이 상한. Windows 전통 MAX_PATH(260)보다 넉넉히 잡는다 — 실제 경로가 여기
# 걸리면 안 된다. 이 값의 목적은 경로 절단이 아니라 **프롬프트 비대화 방지**다.
_INTERPRETER_VALUE_MAX = 512


def _format_interpreters(raw: object) -> str:
    """클라가 **실측해** 보낸 인터프리터 경로를 시스템 프롬프트용 한 줄로 정제한다.

    빈 문자열이면 호출부는 아무 안내도 덧붙이지 않는다 — 목록이 없을 때 지어내면
    "python3가 있다"는 추측이 원인이던 exit 127 실패를 이름만 바꿔 반복하게 된다.

    ⚠ 값은 **클라가 보낸 것**이다. 그대로 시스템 프롬프트에 이어 붙이면 프롬프트 주입
      경로가 된다(다중 사용자 서버에 여러 클라가 붙는다). 알려진 키만 취하고, 줄바꿈·
      제어문자를 제거한다. **이 정제가 주입 방어의 본체**다.
    ⚠ 길이 상한을 넘으면 **자르지 말고 통째로 버린다.** 잘린 경로는
      `C:\\...\\python.ex`처럼 **틀린 경로가 "실측값"의 얼굴로** 프롬프트에 올라가고, 모델은
      그걸 믿고 쓰다 실패한다 — 이 함수가 없애려던 실패(추측한 경로로 실행)를 형태만 바꿔
      되살리는 것이다. 길이 상한의 목적은 경로 절단이 아니라 프롬프트 비대화 방지이고,
      정상 경로는 여기 걸리지 않는다(`_INTERPRETER_VALUE_MAX` 참조).
    ⚠ 경로를 파싱·정규화하지 않는다 — Windows `C:\\...`와 POSIX `/usr/bin/...`이 함께 온다
      (멀티 OS 불변식). 불투명 라벨로 그대로 전달한다.
    """
    if not isinstance(raw, dict):
        return ""
    parts: list[str] = []
    for key in _INTERPRETER_KEYS:
        value = raw.get(key)
        if not isinstance(value, str):
            continue
        cleaned = "".join(ch for ch in value if ch.isprintable()).strip()
        if cleaned and len(cleaned) <= _INTERPRETER_VALUE_MAX:
            parts.append(f"{key}: {cleaned}")
    return " · ".join(parts)


def _interpreter_probe_failed_note() -> str:
    """클라가 실측을 시도했으나 등록 런타임을 **하나도** 잡지 못했을 때의 안내 문단.

    침묵하면 모델이 "리눅스니 python3는 있겠지"로 채워 exit 127을 낸다. 그렇다고 "없다"고
    단정할 수도 없다 — 비대화형 셸에서 안 잡혔을 뿐 대화형 셸엔 있을 수 있다(pyenv·conda).
    사실 그대로 **"모른다"** 를 말하고, 필요하면 **직접 확인하라**고 시킨다.
    """
    probed = " · ".join(_INTERPRETER_KEYS)
    # 확인 명령도 레지스트리에서 파생한다 — 대상을 늘렸을 때 안내만 낡는 드리프트 방지.
    probe_cmd = " || ".join(f"command -v {k}" for k in _INTERPRETER_KEYS[:2])
    return (
        f"\n사용자 PC 셸에서 런타임을 실측했으나 **{probed} 중 아무것도 잡지 못했다**."
        " bash 도구는 비대화형 셸로 실행되어 pyenv·conda·`~/.local/bin`처럼 init 스크립트로만"
        " PATH에 들어가는 것은 잡히지 않는다 — 즉 **셸에 있는지 없는지 모르는 상태**이지"
        " 없다고 확정된 것이 아니다."
        " **있다고 가정하고 명령을 짜지 마라(exit 127로 끝난다).**"
        f" 파이썬·노드가 필요하면 먼저 `{probe_cmd}`로 실제 위치를"
        " 확인하고, 나온 경로로 실행하라. 확인되지 않으면 read/glob/grep으로 대체하라."
        " **그 밖의 명령(git·npm·cargo 등)은 실측 대상이 아니므로 종전대로 시도하라.**"
    )


def _interpreter_note(raw: object) -> str:
    """실측 런타임 안내 문단. 실측 자체가 없었으면 빈 문자열(호출부가 아무것도 덧붙이지 않는다).

    ⚠ **실측 범위를 반드시 함께 밝힌다.** "목록에 없으면 없다고 보라"만 쓰면 모델이 그것을
      일반화해 `git`·`npm`·`cargo`처럼 **실측한 적도 없는 명령까지 "없다"로 읽고 회피**한다.
      추측을 없애려던 지시가 반대편 과잉을 만드는 것이다(로컬 모델일수록 위험하다).
      범위 문구는 `_INTERPRETER_KEYS`에서 파생시킨다 — 대상을 늘렸을 때 안내만 낡는 드리프트를
      구조적으로 막는다.

    ⚠ **"실측했는데 하나도 없었다"와 "실측 자체가 없다"는 다른 사건이다**(2026-08-10 실측).
      둘 다 빈 문자열로 뭉개던 시절, Linux 클라에서 셋 다 못 잡힌 세션이 "메타 없음"으로
      붕괴해 **아무 안내도 붙지 않았고**, 모델의 "리눅스니 python3는 있겠지"가 그대로 살아
      exit 127이 됐다. 클라는 프로브가 돌았지만 소득이 없으면 **빈 dict**를, 실측 수단
      자체가 없으면(cmd 폴백·spawn 실패) **null**을 보낸다(`workspace-metadata.ts`).
      여기서 그 둘을 갈라 각각 다른 안내를 낸다.
    """
    runtimes = _format_interpreters(raw)
    if not runtimes:
        # dict가 왔다 = 클라가 프로브를 돌렸다. 정제 결과가 비었으면 **셋 다 못 잡은 것**이다.
        # (null/비-dict = 실측 수단이 없었다 → 종전대로 침묵. 없는 사실을 지어내지 않는다.)
        if isinstance(raw, dict):
            return _interpreter_probe_failed_note()
        return ""
    probed = " · ".join(_INTERPRETER_KEYS)
    return (
        f"\n사용자 PC 셸에서 **실측된** 사용 가능 런타임 — {runtimes}."
        f" (실측 대상은 {probed} 뿐이다.)"
        " 이 셋 중 위 목록에 없는 것은 **있다고 가정하지 말 것**: bash 도구는 비대화형 셸로"
        " 실행되어 pyenv·conda·`~/.local/bin`처럼 init 스크립트로만 PATH에 들어가는 것은"
        " 잡히지 않는다(exit 127). 없는 런타임으로 스크립트를 짜지 말고 read/glob/grep으로"
        " 대체하라."
        " **그 밖의 명령(git·npm·cargo 등)은 실측 대상이 아니므로 종전대로 시도하라** —"
        " 위 목록에 없다는 것이 없다는 뜻이 아니다."
    )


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


def _read_transcript_outputs(path: str, *, sidechain_only: bool = False) -> list[str]:
    """트랜스크립트 jsonl 1개에서 **assistant 최종 발화**를 뽑는다.

    포맷(실측 확인, 2026-07-30): 한 줄 = 한 레코드.
      `{"type":"assistant","isSidechain":bool,"sessionId":...,"message":{"role":"assistant",
        "content":[{"type":"text"|"thinking"|"tool_use", ...}]}}`
    `thinking`/`tool_use` 블록은 건너뛰고 `text`만 취한다.

    **두 레이아웃을 모두 지원한다** — 어느 쪽인지가 §11 미검증이기 때문이다:
      - `sidechain_only=False`: 서브에이전트가 **자기 세션 파일**을 갖는 경우. 그 파일의 마지막
        assistant 발화 1건 = 그 서브에이전트의 최종 보고.
      - `sidechain_only=True`: 서브에이전트가 부모 파일 안에 `isSidechain: true`로 섞이는 경우.
        연속된 sidechain 구간(run) 하나가 서브에이전트 하나이므로, **구간별 마지막 발화**를 낸다.

    전문을 이어붙이지 않고 마지막 발화만 쓰는 이유: 중간 사고 과정까지 넣으면 종합 프롬프트가
    컨텍스트를 넘기고, 사용자에게도 결론이 아니라 로그가 전달된다.
    ⚠ 포맷이 바뀌면 **조용히 빈 리스트**로 떨어진다(턴은 안 깨진다). 은폐는 아니다 —
      호출부가 0건을 WARNING으로 남긴다.
    """
    outs: list[str] = []
    run: str = ""                     # 현재 sidechain 구간의 마지막 발화
    last: str = ""                    # 비-sidechain(본 세션)의 마지막 발화
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except (ValueError, TypeError):
                continue                      # 잘린 마지막 줄 등 — 무시하고 계속
            if not isinstance(rec, dict):
                continue
            is_side = bool(rec.get("isSidechain"))
            if sidechain_only and not is_side:
                if run:
                    outs.append(run)          # 구간 종료 — 직전 서브에이전트의 최종 보고 확정
                    run = ""
                continue
            if not sidechain_only and is_side:
                continue
            if rec.get("type") not in (None, "assistant"):
                continue                      # user/tool_result/system/mode 등 제외
            msg = rec.get("message")
            if not isinstance(msg, dict) or msg.get("role") not in (None, "assistant"):
                continue
            content = msg.get("content")
            texts: list[str] = []
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "text" and b.get("text"):
                        texts.append(str(b["text"]))
            if not texts:
                continue                      # thinking/tool_use만 있는 줄
            joined = "\n".join(texts).strip()
            if sidechain_only:
                run = joined                  # 뒤에 오는 것이 이긴다
            else:
                last = joined
    if sidechain_only:
        if run:
            outs.append(run)                  # EOF로 끝난 마지막 구간
    elif last:
        outs.append(last)
    return [o[:_HARVEST_MAX_CHARS] for o in outs if o]


# 트랜스크립트에서 SDK 세션 id가 실려 오는 키 이름(표기 흔들림 대비, §11 미검증).
_SID_KEYS = frozenset(("sessionId", "session_id", "agentSessionId", "agent_session_id"))
# 중첩 스캔 깊이 상한 — 한 레코드가 깊어도 폭주하지 않게.
_SID_SCAN_MAX_DEPTH = 8


def _looks_like_sid(value: str) -> bool:
    """세션 id로 볼 만한 문자열인가(uuid류 가정 없이 최소한의 형태만 본다).

    엄격히 uuid를 요구하지 않는 이유: id 형식은 §11 미검증이라 규칙을 좁히면 조용히 놓친다.
    반대로 아무 문자열이나 받으면 회수 대상·로그에 잡음이 섞이므로 최소 형태만 거른다.
    """
    v = value.strip()
    return 8 <= len(v) <= 128 and not any(c.isspace() or c in "/\\" for c in v)


def _scan_transcript_session_ids(path: str) -> set[str]:
    """트랜스크립트 jsonl 1개에서 **언급된 SDK 세션 id를 전부** 긁는다.

    존재 이유: 산출물 디스크 폴백의 대상(`turn_sdk_session_ids`)은 **스트림에서 세션 id를
    관측했을 때만** 채워진다. 서브에이전트가 끝까지 백그라운드로만 돌아 메인 스트림에 메시지를
    한 번도 섞지 않으면 그 id가 기록되지 않고, **마지막 안전망인 폴백이 통째로 무력화**된다.
    메인 트랜스크립트에는 그 왕복이 남아 있으므로 여기서 id 단서를 보강한다.

    ⚠ **우리 세션이 소유한 파일만** 스캔한다(메인 트랜스크립트). 디렉토리를 훑어 시간순으로
      줍는 방식은 절대 쓰지 않는다 — `AGENT_CWD`가 고정이라 `projects/<슬러그>/`에는 **다른
      사용자 세션의 트랜스크립트가 함께** 쌓이고, 그러면 남의 대화를 산출물로 실어 나른다.
      우리 파일 안에서 참조된 id는 정의상 우리 세션(또는 그 서브에이전트)의 것이다.
    """
    sids: set[str] = set()

    def _walk(node, depth: int) -> None:
        # 최상위에만 있으리라 가정하지 않는다 — 서브에이전트 id는 `toolUseResult` 같은
        # **중첩 구조 안**에 실려 올 수 있다(§11 미검증). 깊이 상한으로 폭주만 막는다.
        if depth > _SID_SCAN_MAX_DEPTH:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                if k in _SID_KEYS and isinstance(v, str) and _looks_like_sid(v):
                    sids.add(v)
                elif isinstance(v, (dict, list)):
                    _walk(v, depth + 1)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    _walk(item, depth + 1)

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except (ValueError, TypeError):
                continue                      # 잘린 마지막 줄 등 — 무시하고 계속
            if isinstance(rec, (dict, list)):
                _walk(rec, 0)
    return sids


def _dedupe_outputs(items: list[str]) -> list[str]:
    """산출물 중복 제거. 같은 서브에이전트 결과가 ToolResult와 ResultMessage 양쪽으로 오면
    최종 답변에 두 번 실린다 — 실제로 두 경로가 공존할 수 있으므로(§11) 여기서 거른다."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        text = (raw or "").strip()[:_HARVEST_MAX_CHARS]
        key = " ".join(text.split())          # 공백 정규화 후 비교
        if not text or key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def _resolve_target(session: Session):
    """실행에 쓸 (프로바이더, 접속 정보). 클라 provider_config가 최우선.

    폴백 규칙(클라 입력 > 서버 `.env`)은 `llm/base.py`의 `resolve()` **한 곳**에 있고
    연결 테스트도 같은 함수를 지난다 — 테스트는 통과하는데 실행은 다른 곳으로 나가는
    오탐이 구조적으로 생길 수 없다(ADR-0003).

    모델만 마지막 폴백이 하나 더 있다: 클라도 프로바이더 `.env`도 비었으면
    `DEEPASSIST_MODEL`(LiteLLM `model_name`)을 쓴다. 모델이 비면 SDK가 기본 Anthropic
    모델명을 요청해 LiteLLM에서 404가 나기 때문이다.
    """
    provider, target = llm_registry.resolve(session.provider_config)
    if not target.model:
        target = dataclasses.replace(target, model=config.DEEPASSIST_MODEL)
    return provider, target


# 실행 오류 분류 — **원인이 확정되는 것만** 사람 말로 바꾼다(추측 금지).
# 순서가 곧 우선순위다: quota 오류는 보통 429로도 오므로 rate limit보다 앞에 둔다.
#
# ⚠ Claude Code는 업스트림 오류 **문구를 매칭해** 자동 재시도·기능 비활성을 수행한다.
#   여기서 하는 것은 UI 안내를 덧붙이는 것뿐이고 SDK가 받는 응답 본문은 건드리지 않는다.
#   그리고 예외 원문은 **지우지 않는다** — 분류가 틀렸을 때 유일한 진단 수단이다.
_ERROR_HINTS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("llm_budget_exceeded",
     ("insufficient_quota", "exceeded your current quota", "billing", "budget"),
     "예산·쿼터가 소진되었습니다 — 사용 중인 API Key의 잔액/한도를 확인하세요."),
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


def _classify_agent_error(exc: BaseException) -> tuple[str, str]:
    """(에러 코드, 안내 문구). 확정할 수 없으면 ("agent_error", "")."""
    text = f"{type(exc).__name__}: {exc}".lower()
    for code, hints, message in _ERROR_HINTS:
        if any(hint in text for hint in hints):
            return code, message
    return "agent_error", ""


class Orchestrator:
    def _build_options(self, session: Session):
        # SDK 의존 모듈은 지연 import — SDK 미설치 시 서버 import가 깨지지 않게.
        from .tools.delegated import build_delegated_server
        from .tools.knowledge import build_knowledge_server

        # 승인 게이트(§11-미검증). APPROVAL_TOOLS에 든 위임 도구는 allowed_tools에서 빼야
        # SDK가 can_use_tool 콜백으로 라우팅한다(사전승인=allowed면 콜백을 스킵함). APPROVAL_TOOLS가
        # 비어 있으면(기본) gated는 공집합이라 아래 목록은 종전과 완전히 동일 → 기본 동작 무변경.
        gated = {t for t in config.DELEGATED_TOOLS if t in config.APPROVAL_TOOLS}
        allowed = [f"{_DELEGATED_PREFIX}{t}" for t in config.DELEGATED_TOOLS if t not in gated]
        allowed += [f"mcp__knowledge__{t}" for t in config.KNOWLEDGE_TOOL_NAMES]

        # in-process MCP(위임·knowledge) + .env로 등록한 외부 MCP 병합.
        mcp_servers = {
            "deepassist": build_delegated_server(session),
            "knowledge": build_knowledge_server(session),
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
        # 명확히 인지해 서버(Linux) 기준으로 파일 접근을 거부하지 않게 한다. Windows/Linux 자동 대응.
        client_os = session.client_os()
        os_label = {"windows": "Windows", "linux": "Linux", "macos": "macOS"}.get(client_os, "unknown")
        shell = (session.workspace_meta or {}).get("shell", "")
        runtimes = _format_interpreters((session.workspace_meta or {}).get("interpreters"))
        workspace = session.workspace or "(미지정)"
        logger.info("클라이언트 OS 인식: %s (shell=%s, runtimes=%s)",
                    client_os, shell or "-", runtimes or "-")
        note = f"[현재 세션] 사용자 PC OS: {os_label} · 워크스페이스: {workspace}"
        if client_os == "windows":
            note += (f"\n사용자 PC는 Windows다. 경로는 `C:\\...`/`D:\\...` 형식이며 위임 도구에 그대로 "
                     f"넘겨 접근하라. bash는 Windows 셸({shell or 'cmd/powershell'})에서 실행되니 OS 종속 "
                     f"명령을 피하고 파일 열람·탐색은 read/glob/grep을 우선 사용하라.")
        elif client_os in ("linux", "macos"):
            note += "\n사용자 PC는 POSIX(경로 `/...`)다. 위임 도구로 접근하라."
        # 인터프리터는 **클라가 자기 셸에서 실측한 것만** 알린다. 서버는 사용자 PC에 무엇이
        # 깔렸는지 알 수 없고(멀티 오에스 불변식), 모델의 "리눅스니 python3는 있겠지"라는 추측이
        # 곧 bash 도구의 exit 127이었다. 실측값이 없으면 **아무것도 덧붙이지 않는다** —
        # 없는 목록을 지어내면 같은 실패를 이름만 바꿔 반복한다.
        note += _interpreter_note((session.workspace_meta or {}).get("interpreters"))
        guide = f"{DEEPASSIST_TOOL_GUIDE}\n\n{note}"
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
            # 토큰 델타 구독. 기본 off이며 **실측(다중 클라 tick 지연) 후 기본 on으로 승격**한다
            # — 값·이유의 SSOT는 config.STREAM_PARTIAL 주석. 켜면 _translate이 받는 메시지
            # 종류가 늘어나므로 방어 패턴(클래스명+getattr)을 그대로 유지한 채 확장했다.
            include_partial_messages=config.STREAM_PARTIAL,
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
        # ── 승인 게이트 배선 (§11-미검증) — APPROVAL_TOOLS 설정 시에만 활성 ──
        # SDK가 can_use_tool을 호출하려면 세 조건이 함께 필요: (1) 스트리밍 입력(run()에서 처리)
        # (2) PreToolUse keep-alive 훅 (3) 대상 도구를 allowed에서 제외(위 gated). 실사용 전
        # SDK 스모크 테스트로 검증할 것. APPROVAL_TOOLS가 비면 아래는 건너뛰어 기본 경로 무변경.
        if config.APPROVAL_TOOLS:
            from claude_agent_sdk import HookMatcher
            opts["can_use_tool"] = self._make_can_use_tool(session)
            opts["hooks"] = {"PreToolUse": [HookMatcher(matcher=None, hooks=[self._keepalive_hook])]}
        return ClaudeAgentOptions(**opts)

    # ── 승인 게이트 헬퍼 (§11-미검증) ──
    @staticmethod
    async def _keepalive_hook(input_data, tool_use_id, context):
        """스트리밍 입력을 열어두기 위한 PreToolUse no-op 훅(can_use_tool 동작 요건)."""
        return {"continue_": True}

    @staticmethod
    async def _as_user_stream(text: str):
        """문자열 프롬프트 → SDK 스트리밍 입력(async generator). 승인 게이트 활성 시에만 사용."""
        yield {"type": "user", "message": {"role": "user", "content": text}}

    def _make_can_use_tool(self, session: Session):
        """APPROVAL_TOOLS에 든 도구는 클라에 approval_request를 보내 사용자 결정을 기다린다.

        반환은 SDK의 PermissionResultAllow/Deny. 클라 approval_response payload는 {decision,
        feedback}(decision "approve"/"reject" 등). §11-미검증: SDK 콜백 시그니처·반환 타입 의존.
        """
        from claude_agent_sdk.types import PermissionResultAllow, PermissionResultDeny

        approve_vals = {"approve", "allow", "yes", "accept", "ok"}

        async def _can_use_tool(tool_name, input_data, context):
            bare = str(tool_name).split("__")[-1]
            if tool_name not in config.APPROVAL_TOOLS and bare not in config.APPROVAL_TOOLS:
                return PermissionResultAllow(updated_input=input_data)   # 게이트 대상 아님
            try:
                resp = await session.bridge.request(
                    MT.APPROVAL_REQUEST,
                    {"tool_name": tool_name, "input": input_data},
                    timeout=config.TOOL_MAX_TIMEOUT)
            except (TimeoutError, ConnectionError) as e:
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

        parts.append(prompt)
        return "\n\n".join(p for p in parts if p)

    async def run(self, session: Session, prompt: str) -> None:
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
            options = self._build_options(session)
            # 서브에이전트 허용 여부와 **실제로 나가는 접속 설정**을 매 턴 남긴다.
            # 연결 테스트는 서버 프로세스가 하고 에이전트는 SDK 서브프로세스가 하므로,
            # env 주입이 어긋나는 사고(예: ~/.claude/settings.json이 덮어쓴 2026-08-01 건)는
            # 테스트로 잡히지 않는다 — 이 한 줄이 "에이전트가 어디로 나갔는가"의 유일한
            # 관측 지점이다. 자격증명은 redact_env가 마스킹한다(원문 로깅 금지).
            logger.info("query 시작 — %s, auth=%s, 서브에이전트=%s",
                        redact_env(getattr(options, "env", {}) or {}), config.AUTH_MODE,
                        "허용" if config.ALLOW_SUBAGENTS else "차단(DEEPASSIST_ALLOW_SUBAGENTS=0)")
            full_prompt = self._augment_prompt(session, prompt)
            # 승인 게이트 활성 시 can_use_tool 콜백이 동작하려면 스트리밍 입력이 필요하다(§11-미검증).
            # 비활성(기본)이면 종전처럼 문자열 프롬프트 → 기본 경로 무변경.
            prompt_arg = self._as_user_stream(full_prompt) if config.APPROVAL_TOOLS else full_prompt
            # query()는 async generator. 아래 finally에서 aclose()로 명시적으로 닫아
            # SDK 서브프로세스를 확실히 종료한다(미종료 시 keepalive tool_progress 누수).
            agen = query(prompt=prompt_arg, options=options)
            # async for와 동일 의미로 이터레이터를 확보(직접 __anext__ 호출 위함). 대다수 async
            # generator는 __aiter__가 self라 agen 그대로지만, 방어적으로 해석한다.
            ait = agen.__aiter__() if hasattr(agen, "__aiter__") else agen
            drain_deadline = 0.0
            collecting = False               # 모델 미회수 → 서버가 산출물을 대신 모으는 중
            collect_deadline = 0.0
            collect_hard_deadline = 0.0      # 활동 기반 연장의 절대 상한
            collected_seen = 0               # 마지막으로 관측한 산출물 누적 건수(연장 트리거)
            collected: list[str] = []        # 수집한 서브에이전트 산출물
            anext_task: asyncio.Task | None = None
            stopping = False        # 사용자 중지/취소 — 정산을 기다리지 않고 즉시 정리한다
            exit_reason = "stream_end"       # 루프 종료 사유(_LOOP_EXIT_LABELS) — 종료 직후 1줄 확정
            try:
                # 수동 반복 — 서브에이전트 drain(흐름제어)을 위해 async for 대신 __anext__을 쓴다.
                while True:
                    # ★ 정상 종료: 터미널 ResultMessage를 봤고 남은 일이 없음.
                    #   "남은 일"은 서브에이전트뿐이 아니다 — **진행 중인 위임 왕복**도 포함한다(P0-B).
                    #   (남은 게 없으면 여기서 곧장 끝나 종전 동작 유지 — a10ba9a의 'ResultMessage 후
                    #    도구 지속' 회귀 방어도 그대로.)
                    if saw_result:
                        gate = self._end_gate(session)
                        if gate is None and collecting:
                            # 모델이 회수하지 않고 끝냈다 — 서버가 대신 모은다(모델 행동 무의존).
                            #
                            # 활동 기반 연장: 산출물이 하나 들어올 때마다 창을 다시 연다. 예산을
                            # 고정하면 서브에이전트가 **순차로** 끝나는 동안(6개 × 수분) 앞쪽만
                            # 받고 뒤쪽은 버려진다 — 실제로 그렇게 잃었다. 무한 연장은
                            # `collect_hard_deadline`으로 클램프한다(브리지 heartbeat와 같은 사상).
                            got = len(collected) + len(session.collected_outputs)
                            if got > collected_seen:
                                collected_seen = got
                                collect_deadline = min(
                                    time.monotonic() + _SUBAGENT_COLLECT_SECONDS,
                                    collect_hard_deadline)
                                drain_deadline = max(drain_deadline,
                                                     collect_deadline + _DRAIN_POLL_SECONDS)
                                logger.info("산출물 %d건째 수신 — 수집 예산을 %.0fs 연장"
                                            "(상한까지 %.0fs 남음)", got,
                                            _SUBAGENT_COLLECT_SECONDS,
                                            max(0.0, collect_hard_deadline - time.monotonic()))
                            now = time.monotonic()
                            if now >= collect_deadline:
                                logger.warning("서브에이전트 산출물 수집 예산 만료(무활동 %.0fs%s) — "
                                               "%d건 수집하고 종료",
                                               _SUBAGENT_COLLECT_SECONDS,
                                               ", 상한 도달" if now >= collect_hard_deadline else "",
                                               got)
                                exit_reason = "collect_budget"
                                break
                            gate = "collect"
                        if gate is None:
                            exit_reason = "gate_clear"
                            break
                        if time.monotonic() >= drain_deadline:
                            logger.warning("drain 예산(%.0fs) 초과(사유=%s) — 서브에이전트 %d개 / "
                                           "위임 %d건 미완료로 턴 종료(§11)",
                                           _DRAIN_BUDGET_SECONDS, gate, len(session.active_agents),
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
                    rp = await self._translate(session, msg)
                    if rp is not None:                        # 메인 세션 ResultMessage payload
                        if saw_result:
                            # 이미 터미널 결과를 받았다. 이후 오는 ResultMessage는 서브에이전트
                            # 것으로 관측됐다(parent_tool_use_id가 없어 구분이 안 된다, §11).
                            # **덮어쓰면 최종 답변이 서브에이전트 결과로 갈아치워진다** —
                            # 실제로 5개가 연달아 도착한 사례가 있다. 첫 터미널 결과를 유지한다.
                            # ⚠ 이 메시지가 서브에이전트의 **산출물을 담고 있는지**가 관건이다.
                            #   담고 있다면 후속 턴으로 모델에 되먹여 종합할 수 있고, 비어 있다면
                            #   이 SDK 버전에서 백그라운드 서브에이전트는 회수 불가다(§11 판정 근거).
                            extra = (rp.get("response", "") or "").strip()
                            if extra:
                                collected.append(extra)
                            logger.warning("서브에이전트 산출물 수신 %d건째 — %d자 (기존 응답 %d자 "
                                           "유지, 최종 답변에 덧붙인다)",
                                           len(collected), len(extra),
                                           len((result_payload or {}).get("response", "") or ""))
                            continue
                        result_payload, saw_result = rp, True
                        # 스폰했는데 한 번도 읽지 않았다 = 모델이 결과를 버리고 끝낸 것.
                        # 그 산출물은 이후 스트림으로 오므로 서버가 대신 모은다.
                        if session.turn_agents_spawned and session.turn_harvests == 0:
                            collecting = True
                            now = time.monotonic()
                            collect_hard_deadline = now + _SUBAGENT_COLLECT_MAX_SECONDS
                            collect_deadline = min(now + _SUBAGENT_COLLECT_SECONDS,
                                                   collect_hard_deadline)
                            # 이미 확보한 산출물은 연장 트리거로 세지 않는다 — 이 시점의 누적을
                            # 기준선으로 잡아야 "새로 들어온 것"에만 반응한다.
                            collected_seen = len(collected) + len(session.collected_outputs)
                            # 수집 모드에서도 일반 drain 예산이 루프를 끊지 않게 함께 연장한다.
                            drain_deadline = max(drain_deadline,
                                                 collect_deadline + _DRAIN_POLL_SECONDS)
                            logger.warning("모델이 서브에이전트 %d개를 회수하지 않고 종료 — 서버가 "
                                           "산출물을 대신 수집한다(무활동 %.0fs / 상한 %.0fs, "
                                           "이미 확보 %d건)",
                                           session.turn_agents_spawned, _SUBAGENT_COLLECT_SECONDS,
                                           _SUBAGENT_COLLECT_MAX_SECONDS, collected_seen)
                            await session.send(MT.STATUS_UPDATE, {
                                "message": f"서브에이전트 {session.turn_agents_spawned}개의 결과를 "
                                           f"수집하는 중입니다…"})
                        pending = session.bridge.pending_ids
                        if session.active_agents or pending:
                            # SDK가 서브에이전트를 백그라운드로 돌려 최종 ResultMessage가 먼저 나온 경우 —
                            # DeepAssist는 서브에이전트를 통제하지 않고, 남은 것들이 끝날 때까지 턴 종료만
                            # 미룬다(흐름제어). 남은 게 없으면 active·pending이 비어 다음 top에서 곧장 break.
                            drain_deadline = time.monotonic() + _DRAIN_BUDGET_SECONDS
                            logger.info("터미널 ResultMessage 수신 — 서브에이전트 %d개 / 위임 왕복 %d건 "
                                        "진행 중, 종료까지 drain 대기",
                                        len(session.active_agents), len(pending))
                # ★ 루프가 **어떻게** 끝났는지 한 줄로 확정한다. drain/collect 진입 로그는 있었지만
                #   종료 로그가 없어, 산출물을 확보하고 정상 종료한 턴과 예산 만료로 뒤쪽 작업을
                #   버린 턴을 사후에 구분할 수 없었다(안전망의 성패가 안 보였다).
                got = len(collected) + len(session.collected_outputs)
                level = (logger.warning if exit_reason in _LOOP_EXIT_TRUNCATED
                         else logger.info)
                level("메시지 루프 종료 — 사유=%s(%s) · 수집모드=%s · 서버수집 %d건 · "
                      "서브에이전트 잔여 %d개 · 위임 잔여 %d건",
                      exit_reason, _LOOP_EXIT_LABELS.get(exit_reason, "?"),
                      "on" if collecting else "off", got,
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
            # 확정 가능한 원인만 사람 말로 덧붙인다. 예외 원문(타입명 포함)은 **지우지 않는다** —
            # 분류가 틀렸거나 미분류일 때 유일한 진단 단서다.
            code, hint = _classify_agent_error(e)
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
        # 산출물은 **세 경로**로 들어온다. 하나만 보면 나머지 형태에서 0건이 된다(실측 사고).
        #   ① 터미널 이후 도착한 ResultMessage.response      → `collected`
        #   ② 자연 완료한 서브에이전트의 ToolResult.content  → `session.collected_outputs`
        #   ③ 둘 다 비었을 때 디스크 트랜스크립트           → `_harvest_from_transcripts`
        # ⚠ 모델이 제대로 회수했으면(turn_harvests>0) 서버 수집분은 **쓰지 않는다** — 이미 모델
        #   답변에 반영돼 있어 덧붙이면 중복이 된다. 정상 경로는 종전과 완전히 동일하게 둔다.
        harvested: list[str] = []
        if session.turn_harvests:
            spare = len(collected) + len(session.collected_outputs)
            if spare:
                logger.info("모델이 산출물을 %d회 회수했다 — 서버 수집분 %d건은 사용하지 않는다",
                            session.turn_harvests, spare)
        else:
            harvested = _dedupe_outputs(collected + session.collected_outputs)
            if not harvested and session.turn_agents_spawned:
                logger.warning("서브에이전트 %d개를 띄웠으나 스트림에서 산출물 0건 — "
                               "트랜스크립트 디스크 폴백을 시도한다",
                               session.turn_agents_spawned)
                harvested = await self._harvest_from_transcripts(session)
                # 턴 요약·barren 판정이 폴백 성과를 보게 한다(이 분기는 직전에 0건이었으므로
                # 중복 걱정이 없다). 안 넣으면 살려낸 턴이 "산출물 없이 종료"로 찍힌다.
                session.collected_outputs.extend(harvested)

        if harvested:
            # 모델이 회수하지 않은 서브에이전트 산출물을 살려 최종 답변에 넣는다. 종합(synthesis)은
            # 못 하지만 **원문이라도 전달**한다 — "잠시만 기다려 주세요"만 받는 것보다 낫다.
            #
            # 배치 규칙: 메인 응답이 **실질적이면 그대로 머리에 두고** 산출물을 아래에 덧붙인다.
            # 예고문(짧은 "곧 전달하겠습니다"류)이면 그것을 머리에 두면 안 되므로 버리고
            # 산출물을 본문으로 올린다. 실측 사례: 74자 예고문 / 7923자 실답변 둘 다 존재.
            original = ((result_payload or {}).get("response", "") or "").strip()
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
                     f"> 메인 에이전트가 회수하지 않아 서버가 대신 수집했습니다. 종합 정리는 "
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

    async def _harvest_from_transcripts(self, session: Session) -> list[str]:
        """최후 폴백 — 스트림으로 아무것도 못 받았을 때 **디스크 트랜스크립트**에서 회수한다.

        서브에이전트는 자기 SDK 세션을 가지며 `<CLAUDE_CONFIG_DIR>/projects/*/<세션id>.jsonl`에
        기록을 남긴다. 스트림 경로(ToolResult 본문 / 터미널 이후 ResultMessage)가 둘 다 비어도
        **작업 결과 자체는 이 파일에 남아 있다.** 예전엔 이걸 읽는 경로가 아예 없어서 6개를 돌리고
        0건으로 끝났다.

        대상은 **이번 턴에 본 id 중 메인(resume 대상)을 뺀 것**이다. 연결 전체를 쓰면 지난 턴
        산출물이 섞이고, 메인을 안 빼면 모델 자신의 예고문을 산출물로 되먹인다.
        ⚠ 그 id는 **스트림에서 관측됐을 때만** 채워진다 — 끝까지 백그라운드로만 돈 서브에이전트는
          기록될 기회가 없어 이 마지막 안전망이 통째로 죽는다. 그래서 대상 산정 전에
          `_scan_transcript_session_ids()`로 **메인 트랜스크립트가 언급하는 id**를 보강한다(⓪).

        ⚠ 호출 시점: SDK `aclose()` **이후**여야 기록이 디스크에 flush돼 있다. `release()`는 연결
          종료 시에만 지우므로 이 시점엔 파일이 살아 있다.
        ⚠ 블로킹 IO(glob+파일 읽기)는 `asyncio.to_thread`로 offload한다 — 이벤트 루프를 막으면
          **다른 사용자 세션의** 위임 왕복·heartbeat·중지 요청이 함께 멈춘다(서버 불변식).
        실패해도 턴을 깨지 않는다(0건 반환). 다만 **조용히 넘기지는 않는다** — 0건이면 경고.
        """
        main_sid = session.sdk_session_id or ""
        sub_sids = set(session.turn_sdk_session_ids) - {main_sid}
        if not sub_sids and not main_sid:
            logger.warning("트랜스크립트 폴백 대상 없음 — 이번 턴에 SDK 세션 id를 한 번도 "
                           "관측하지 못했다(§11 session_id 필드 확인)")
            return []

        def _read_all() -> tuple[list[str], set[str]]:
            out: list[str] = []
            mains = (sorted(session.transcript_paths({main_sid}))[:_HARVEST_MAX_FILES]
                     if main_sid else [])
            # ⓪ **sid 관측 의존성 완화** — 스트림에서 서브에이전트 세션 id를 한 번도 못 봤으면
            #    ①의 대상 집합이 비어 폴백이 통째로 무력화된다(백그라운드 전용 서브에이전트).
            #    메인 트랜스크립트가 언급하는 id를 긁어 대상을 보강한다(우리 파일 안의 id만).
            discovered: set[str] = set()
            for path in mains:
                try:
                    discovered |= _scan_transcript_session_ids(path)
                except OSError as e:
                    logger.warning("트랜스크립트 세션 id 스캔 실패: %s (%s)", path, e)
            # 메인 계열 id는 제외한다 — 이번 턴 것뿐 아니라 **지난 턴의 메인 id**도 뺀다.
            # resume로 이어온 트랜스크립트에는 지난 턴 id가 남아 있어, 안 빼면 모델 자신의
            # 지난 답변을 "서브에이전트 산출물"로 되먹인다.
            known_main = set(session.sdk_session_ids) - set(session.subagent_sdk_session_ids)
            discovered -= (sub_sids | known_main | {main_sid})
            # ⚠ 보강 id는 **이번 턴에 갱신된 파일**만 회수한다. 같은 트랜스크립트에 지난 턴의
            #   서브에이전트 id도 남아 있어, 거르지 않으면 지난 턴 산출물이 이번 답변에 섞인다
            #   (`turn_sdk_session_ids`로 턴을 가르는 것과 같은 이유). 파일 mtime이 그 경계다.
            cutoff = session.turn_started_at - _HARVEST_MTIME_SLACK_SECONDS
            fresh: set[str] = set()
            for sid in discovered:
                for p in session.transcript_paths({sid}):
                    try:
                        if os.path.getmtime(p) >= cutoff:
                            fresh.add(sid)
                            break
                    except OSError:
                        continue
            if discovered:
                logger.info("트랜스크립트 폴백 ⓪sid 보강 — 스트림 미관측 세션 %d개 발견"
                            "(이번 턴 갱신 %d개만 회수, 지난 턴 %d개 제외): %s",
                            len(discovered), len(fresh), len(discovered - fresh), sorted(fresh))
            targets = sub_sids | fresh
            # ① 서브에이전트가 **자기 세션 파일**을 갖는 레이아웃.
            paths = sorted(session.transcript_paths(targets))[:_HARVEST_MAX_FILES] if targets else []
            for path in paths:
                try:
                    out.extend(_read_transcript_outputs(path))
                except OSError as e:
                    logger.warning("트랜스크립트 읽기 실패: %s (%s)", path, e)
            logger.info("트랜스크립트 폴백 ①별도세션 — 세션 %d개(관측 %d + 보강 %d) / 파일 %d개 / "
                        "산출물 %d건", len(targets), len(sub_sids), len(discovered),
                        len(paths), len(out))
            if out or not main_sid:
                return out, discovered
            # ② 서브에이전트가 부모 파일에 `isSidechain: true`로 섞이는 레이아웃.
            #    ①이 0건일 때만 본다 — 둘 다 읽으면 같은 산출물을 두 번 실을 수 있다.
            for path in mains:
                try:
                    out.extend(_read_transcript_outputs(path, sidechain_only=True))
                except OSError as e:
                    logger.warning("트랜스크립트 읽기 실패: %s (%s)", path, e)
            logger.info("트랜스크립트 폴백 ②sidechain — 파일 %d개 / 산출물 %d건", len(mains), len(out))
            return out, discovered

        try:
            results, discovered = await asyncio.to_thread(_read_all)
        except Exception as e:  # noqa: BLE001 — 폴백 실패가 턴을 깨면 안 된다
            logger.warning("트랜스크립트 폴백 실패 — %s: %s", type(e).__name__, e)
            return []
        # 보강으로 알아낸 세션 id는 **회수 대상에도 등록**한다. 안 하면 그 서브에이전트
        # 트랜스크립트가 `release()`를 빠져나가 사용자 대화가 서버에 무기한 남는다(회수 불변식).
        # ⚠ 세션 상태 변경은 스레드가 아니라 여기(이벤트 루프)에서 한다.
        for sid in discovered:
            session.note_sdk_session(sid, resume_candidate=False)
        if not results:
            logger.warning("트랜스크립트 폴백 0건 — 파일이 없거나 jsonl 포맷 가정이 틀렸다"
                           "(§11 미검증: {\"type\":\"assistant\",\"message\":{\"content\":[...]}})")
        return _dedupe_outputs(results)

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
            "직전 턴에서 네가 띄운 서브에이전트들의 산출물이 아래에 있다. 너는 이것을 회수하지 "
            "못한 채 답변을 마쳤다. 지금 이 내용을 **종합해 최종 답변을 완성하라.**\n"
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
        self._log_turn_summary(session, result_payload, stopped=stopped)
        if stopped:
            await session.send(MT.STATUS_UPDATE, {"message": "중지됨"})
        # 남은 서브에이전트가 있으면(중지·drain 예산 초과 등) UI 라이브 타이머가 좀비로
        # 남지 않게 end로 정리한다. 정상 경로에선 이미 비어 있어 no-op.
        for aid in list(session.active_agents.keys()):
            await self._end_subagent(session, aid, incomplete=True)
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
                await session.send(MT.TOOL_CALL_UPDATE, {
                    "call_id": call_id,
                    "tool_name": info.get("tool", ""),
                    "arguments": {},
                    "result_preview": "⏹ 턴이 종료되어 결과를 받지 못했습니다.",
                    "duration": elapsed,
                    "ok": False,
                })
        except Exception:                       # noqa: BLE001 — 종료 통지를 막지 않는다
            logger.exception("미완 pending 마감 실패 — agent_complete는 계속 진행한다")
        final = result_payload or {}
        await session.send(MT.AGENT_COMPLETE, {
            "response": final.get("response", ""),
            "modified_files": sorted(session.modified_files),
            "diffs": session.diffs,
            "metrics": final.get("metrics", {}),
            "stopped": stopped,
        })

    @staticmethod
    def _log_turn_summary(session: Session, result_payload: dict | None,
                          *, stopped: bool) -> None:
        """턴이 **실제로 무엇을 했는지** 한 줄로 남긴다 — 이 로그가 없어 원인을 못 갈랐다.

        "모델이 예고만 하고 끝났다"는 신고가 반복됐는데, 서버 로그로는 세 경우를 구분할 수
        없었다: ① 도구를 아예 안 썼다 ② 서브에이전트가 전부 실패했다 ③ 다 했는데 모델이
        말로만 미뤘다. 셋의 대응이 완전히 다르므로(프롬프트/인자 오류/모델 행동) 반드시 가른다.

        산출물이 하나도 없으면 WARNING으로 올린다 — 사용자에게는 '완료'로 보이는 턴이므로,
        서버 로그만이 그것이 빈 턴이었음을 알 수 있는 유일한 창구다.
        """
        agents = session.turn_agents
        n_spawned = session.turn_agents_spawned
        response = (result_payload or {}).get("response", "") or ""
        # ── "산출물 없이 종료" 판정 ──
        # ⚠ 산출물에는 **모델의 답변 자체**가 포함된다. 예전 판정식은 도구 부수효과만 봐서,
        #   도구 없이 대화로 답한 턴이 예고문만 남긴 빈 턴과 **입력이 완전히 같아** 구분되지
        #   않았다(도구 왕복이 0이면 SDK 루프가 첫 응답에서 끝나 num_turns=1 → 조건이 자동
        #   충족). 실측으로 1,842자 답변과 50자 예고문이 같은 WARNING을 냈다 — 정상 턴에
        #   경고가 도배되면 진짜 빈 턴이 묻힌다(아래 회수 경고에 적용한 "경고 강도는 산출물의
        #   생사로 가른다"와 같은 원칙). 예고문 기준은 _synthesize와 같은 상수를 공유한다.
        substantive = len(response.strip()) >= _PLACEHOLDER_MAX_CHARS
        # 위임 외 도구(knowledge RAG·외부 MCP)는 turn_tool_calls를 올리지 않는다 — 계수 지점이
        # tools/delegated._delegate 하나뿐이기 때문이다. 메인 세션이 **시도한 모든 도구**가
        # 담기는 turn_tool_uses를 함께 본다(begin_turn에서 리셋되므로 턴 경계도 정확하다).
        # ⚠ 단 서브에이전트 스폰·관리 도구는 **활동으로 세지 않는다**. 스폰만 하고 산출물 없이
        #   끝내는 것이 바로 이 경고가 잡아야 할 사고이므로, 그 호출 자체를 알리바이로 삼으면
        #   경고가 자기를 무력화한다(회수 성공은 turn_harvests·done으로 따로 반영된다).
        # ⚠ **실패한 도구 시도는 산출물이 아니다.** 도구를 불렀다는 사실만 세면, WebSearch가
        #   503으로 실패한 뒤 예고문만 남기고 끝난 턴이 "도구를 썼으니 정상"으로 분류된다
        #   (실측 로그: 위임 1회·전부 실패·응답 85자). 위임 왕복 0회 케이스는 지금도 잡히지만
        #   1회+전부 실패는 그대로 빠져나갔다 — 실패한 tool_use id를 빼고 센다.
        failed_ids = session.turn_failed_tool_ids
        failed_names = sorted({session.turn_tool_uses.get(i, "(이름 미상)") for i in failed_ids})
        # turn_tool_calls는 **위임 왕복만** 세므로 뺄 것도 위임 도구 실패분뿐이다. 다른 도구
        # (RAG·Task*) 실패까지 빼면 과잉 차감돼 정상 턴이 빈 턴으로 뒤집힌다.
        failed_delegated = sum(1 for i in failed_ids
                               if session.turn_tool_uses.get(i, "").startswith(_DELEGATED_PREFIX))
        successful_tool_calls = max(0, session.turn_tool_calls - failed_delegated)
        any_tool = bool(successful_tool_calls) or any(
            name not in _NON_PRODUCTIVE_TOOLS
            for tuid, name in session.turn_tool_uses.items() if tuid not in failed_ids)
        # 산출물로 인정되는 서브에이전트는 `done`뿐이다. `incomplete`(버려짐)·
        # `background-ack`(띄우기만 함)는 _end_subagent 주석대로 **완료가 아니다** — 이것들을
        # 세면 이 경고가 원래 잡으려던 사고(스폰만 하고 끝난 턴)에서 되레 침묵한다.
        productive_agents = agents.get("done", 0)
        barren = (not substantive and not any_tool and not session.modified_files
                  and session.turn_harvests == 0
                  and not session.collected_outputs      # 서버가 대신 건진 것도 산출물이다
                  and productive_agents <= 0)
        # 서브에이전트 세션 id 관측 수 — 0이면 "sid가 기록되지 않는" 회귀이고, 그 즉시
        # 트랜스크립트 회수·산출물 디스크 폴백이 둘 다 무력화된다. 요약에 상시 노출한다.
        n_sub_sids = len(set(session.turn_sdk_session_ids) - {session.sdk_session_id or ""})
        n_collected = len(session.collected_outputs)
        num_turns = ((result_payload or {}).get("metrics") or {}).get("num_turns")
        summary = ("턴 종료 요약 — 위임도구 %d회(도구 실패 %d건) · 서브에이전트 %d개 스폰%s · "
                   "산출물 회수 %d회(상태조회 %d회, 서버수집 %d건, 서브세션id %d개) · "
                   "수정파일 %d개 · 응답 %d자 · num_turns=%s%s")
        args = (session.turn_tool_calls, len(failed_ids), n_spawned,
                f"({', '.join(f'{k}={v}' for k, v in sorted(agents.items()))})" if agents else "",
                session.turn_harvests, session.turn_polls,
                n_collected, n_sub_sids,
                len(session.modified_files), len(response),
                num_turns if num_turns is not None else "?",
                " · 중지됨" if stopped else "")
        if n_spawned and session.turn_harvests == 0 and not stopped:
            # ⚠ 경고의 강도는 **산출물이 실제로 살았는지**로 가른다. 안전망이 전부 건져낸 턴까지
            #   WARNING으로 찍으면 정상 동작에 경고가 묻혀 진짜 회귀(0건)를 놓친다.
            #   모델이 회수하지 않았다는 사실 자체는 어느 쪽이든 남긴다(회귀 감시 유지).
            if n_collected:
                logger.info("서브에이전트 %d개를 모델이 회수하지 않았지만(상태조회 %d회) 서버 "
                            "안전망이 %d건을 건져 답변에 반영했다 — 데이터 유실 없음. 모델 회수 "
                            "경로 자체는 여전히 실패 중이다(회귀 감시)",
                            n_spawned, session.turn_polls, n_collected)
            elif session.turn_polls:
                # 가장 흔한 실패 형태: TaskList로 "아직 실행 중"만 확인하고 기다리지 않고 끝낸다.
                logger.warning("서브에이전트 %d개 스폰 · 상태조회 %d회 — 그런데 **산출물을 한 번도 "
                               "읽지 않고 종료**했고 서버 수집도 0건이다. 모델이 '아직 실행 중'을 "
                               "보고 기다리지 않은 것이다. 그 작업은 전부 버려진다"
                               "(§11 prompts 폴링 지시 확인)", n_spawned, session.turn_polls)
            else:
                logger.warning("서브에이전트 %d개를 띄웠으나 **회수를 시도조차 하지 않았고** 서버 "
                               "수집도 0건이다 — 그 작업은 버려진다. 회수 도구 승인/사용을 "
                               "확인하라(§11)", n_spawned)
        # ── 경고 게이트: **산출물을 기대받은 턴만** 비난할 수 있다 ──
        # barren은 "이 턴이 남긴 게 없다"는 사실일 뿐 그 자체로 사고가 아니다. 사용자가 "hi"라고
        # 인사한 턴은 남길 것이 없는 게 정상이다. 실측: 인사 응답 18자와 예고문 25자가 **완전히
        # 같은 WARNING**을 냈다 — 길이 임계로는 영영 못 가른다(두 분포가 겹친다).
        # 가르는 축은 길이가 아니라 **모델이 일을 시작했는가**다. barren 분기 안에서
        # turn_tool_uses가 비어있지 않다는 것은 "도구를 시도했지만 전부 실패했거나 제외
        # 대상(Agent·TaskList·TodoWrite)이었다"는 뜻이다 — 성공한 생산적 도구가 하나라도
        # 있었으면 any_tool이 참이라 애초에 barren이 아니다.
        # ⚠ 이 게이트가 **놓치는 것**: 도구를 하나도 안 쓰고 말로만 끝낸 턴은 INFO로 내려간다.
        #   응답 문구로 예고를 판별하는 안(정규식)은 기각했다 — 기록된 실제 사고 3건이 모두
        #   attempted=True였고(2026-07-29 스폰·2026-07-30 폴링·2026-08-05 도구 실패), 말버릇과
        #   언어(한/영)에 거는 판정은 모델이 바뀌면 **조용히 낡는다.** 미탐이 실측되면 그때
        #   사용자의 명시 첨부(`attached_paths`) 같은 **구조 신호**부터 검토할 것 — 텍스트 매칭 금지.
        attempted = bool(session.turn_agents_spawned or session.turn_tool_uses)
        if barren and not stopped and attempted:
            # 대응이 완전히 다르므로 문구를 가른다 — 도구가 실패해서 포기한 턴은 도구/네트워크를
            # 고쳐야 하고, 실패가 하나도 없는 턴은 프롬프트/모델 행동 문제다. 한 문구에 묻으면
            # 이 경고를 보고도 어느 쪽인지 알 수 없어(실제로 그랬다) 원인을 못 가른다.
            if failed_names:
                logger.warning(summary + " ← **산출물 없이 종료** (도구 실패 %d건 후 포기: %s)."
                               " 도구/네트워크 원인이다 — 위 '모델 도구 실패(메인)' 상세를 먼저"
                               " 보라(§11)", *args, len(failed_ids), ", ".join(failed_names[:5]))
            else:
                logger.warning(summary + " ← **산출물 없이 종료**. 실패한 도구가 하나도 없으므로"
                               " 모델이 시작만 하고 끝낸 것이다 — 프롬프트/모델 행동을 보라(§11)",
                               *args)
        elif barren and not stopped:
            # 도구도 서브에이전트도 없는 빈 턴 — 인사·잡담이면 정상이다. 경고로 올리지 않되
            # **사실은 남긴다**(꼬리말로 전수 조사 가능). 위 게이트가 놓치는 클래스가 여기 섞인다.
            logger.info(summary + " ← 산출물 없음 (대화 턴 — 시작한 작업 없음)", *args)
        else:
            logger.info(summary, *args)

    # ── 턴 종료 게이트 (흐름제어) ──
    @staticmethod
    def _end_gate(session: Session) -> str | None:
        """터미널 ResultMessage 이후 턴을 끝내도 되는지 판정. None이면 종료 가능.

        **서브에이전트는 더 이상 기다리지 않는다.** 실서버 관찰(2026-07-30):
        터미널 ResultMessage가 나오면 CLI 서브프로세스가 정리에 들어가 도구 결과를 받지 못한다
        (`ProcessTransport is not ready for writing`). 즉 그 시점 이후 서브에이전트가 무엇을 하든
        **모델에게 전달될 경로가 없다** — 5개를 210~239초 기다렸다가 전부 `incomplete`로 버린
        사례가 있었다(사용자 대기 시간만 3분 늘었다). 서브에이전트 산출물은 모델이 **턴 안에서**
        회수해야 하며(prompts.py), 못 했으면 그 작업은 이미 잃은 것이다 — 기다려도 돌아오지 않는다.

        유일하게 기다릴 것은 **진행 중인 위임 왕복**이다: 사용자 PC에서 이미 실행 중인
        read/write/bash의 결과와 부수효과(수정 파일·diff)를 잃지 않기 위해서다(P0-B).
        """
        if session.bridge.pending_ids:
            return "pending"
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
                await self._emit_subagent_progress(session, parent, blocks)
                return None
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
                        await self._begin_subagent(session, block)   # 서브에이전트 스폰 감지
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
                # ⚠ 예전 문구는 "_end_gate가 종료를 보류한다"였으나 그것은 **거짓**이 됐다 —
                #   터미널 이후 CLI가 도구 결과를 받지 못하므로 서브에이전트 대기는 폐지했다(§13).
                #   지금 이 시점에 남은 서브에이전트는 **회수되지 못한 채 버려진다**.
                logger.warning("ResultMessage 수신 시점에 서브에이전트 %d개가 아직 미회수 — "
                               "턴은 여기서 끝나고 그 작업은 **버려진다**(대기해도 결과가 오는 "
                               "경로가 없다, §13): %s",
                               len(session.active_agents),
                               [i["name"] for i in session.active_agents.values()])
            # (세션 id 기록은 이 메서드 상단에서 이미 처리 — 여기서 중복 호출하지 않는다.)
            usage = getattr(msg, "usage", None) or {}
            subtype = getattr(msg, "subtype", None)
            num_turns = getattr(msg, "num_turns", None)
            logger.info("ResultMessage 수신 (subtype=%s, num_turns=%s)", subtype, num_turns)
            if subtype not in _TERMINAL_RESULT_SUBTYPES:   # [L-1] 예상 밖 subtype 감시
                logger.warning("ResultMessage subtype 예상 밖: %s — 턴 종료로 처리(§11 회귀 감시)",
                               subtype)
            if subtype == "error_max_turns":
                # 턴 한도로 **모델이 하려던 일이 잘렸다.** 회수 절차(TaskList→TaskOutput) 도중에
                # 잘리면 산출물이 없는 채로 끝난다 — INFO에 묻히면 "모델이 안 기다렸다"로 오진한다.
                # 이 줄이 반복되면 그때 max_turns 상향(옵션)을 검토할 것. 지금은 SDK 기본값이다.
                logger.warning("턴 한도(max_turns) 도달로 중단 — num_turns=%s. 모델이 회수 절차를 "
                               "끝내지 못했을 수 있다(서버 수집 안전망이 이어받는다)", num_turns)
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
            }

        if name == "SystemMessage":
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
                        # "활동"으로 위장해 빈 턴 경고를 침묵시키던 구멍(_log_turn_summary).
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
                    # 즉시(<_SUBAGENT_ACK_SECONDS) 돌아온 성공은 완료가 아니라 백그라운드 스폰
                    # ack다. 종료로 세면 active_agents가 비어 턴이 끝나고, 모델이 결과를 회수할
                    # 기회를 잃는다 → 살려두어 _end_gate가 턴을 붙잡게 한다.
                    info = session.active_agents[tuid]
                    dur = time.monotonic() - info["start"]
                    is_err = bool(getattr(block, "is_error", False))
                    if not is_err and dur < _SUBAGENT_ACK_SECONDS:
                        await self._note_background_ack(session, tuid)
                        continue
                    await self._end_subagent(session, tuid, result_block=block)
            if parent:
                # 서브에이전트 내부 도구 결과 — 진행 신호로만.
                await self._emit_subagent_progress(
                    session, parent, blocks if isinstance(blocks, list) else [])
            return None

        # 미처리 메시지 타입도 턴당 1회 INFO로 남긴다(설계안 D7). debug로만 두던 시절엔
        # 운영 로그 레벨에서 보이지 않아, 토큰 스트리밍을 켜면 무엇이 늘어나는지(StreamEvent
        # 계열)를 착수 전에 알 방법이 없었다 — 그 관측을 여기서 얻는다.
        if session.note_unclassified("msg", name):
            logger.info("미처리 SDK 메시지 타입: %s (§11 감시 — 클래스명 변경·신규 이벤트)", name)
        return None

    # ── 서브에이전트 라이프사이클 (흐름제어 관측 — 정의·통제는 SDK 몫) ──
    @staticmethod
    def _subagent_label(block) -> str:
        """Agent ToolUseBlock에서 표시용 이름을 뽑는다(§11: input 스키마 미검증 → 방어적)."""
        inp = getattr(block, "input", None) or {}
        if isinstance(inp, dict):
            for k in ("subagent_type", "agent", "name", "description"):
                v = inp.get(k)
                if v:
                    return str(v).strip().splitlines()[0][:60]
        return "subagent"

    async def _begin_subagent(self, session: Session, block) -> None:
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
        label = self._subagent_label(block)
        inp = getattr(block, "input", None) or {}
        # ⚠ 요청 인자(run_in_background)는 신뢰하지 않는다 — 생략 시 SDK 기본값이 백그라운드인데
        #   False로 읽혀 ack를 완료로 오인한다. background 여부는 **ToolResult 소요시간**으로
        #   _end_subagent가 판정한다(_SUBAGENT_ACK_SECONDS).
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

    async def _note_background_ack(self, session: Session, aid: str) -> None:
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

    async def _end_subagent(self, session: Session, aid: str, result_block=None,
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

    async def _emit_subagent_progress(self, session: Session, parent_id: str, blocks) -> None:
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
