"""턴 종료 요약 한 줄과 **"산출물 없이 종료"(barren) 판정**.

이 로그는 사용자 눈에 '완료'로 보이는 턴이 실제로는 빈 턴이었음을 알리는 **유일한 창구**다.
판정식은 여섯 조건의 AND이고, 각 조건이 왜 필요한지·틀리면 어떻게 되는지는 관측 문서에 있다:
`docs/observability/turn-summary-barren.html`

`orchestrator`에서 떼어낸 이유: 판정식이 116줄로 커졌고 **전용 테스트**
(`tests/test_turn_summary.py`)가 이미 있어, 옮긴 뒤 통과 여부로 안전을 확인할 수 있다.
관측은 흐름 제어가 아니라 **로그 레벨만 바꾸는 것**이라 orchestrator의 실행 경로와 분리해도
아무 결합이 끊기지 않는다.

⚠ 이 판정을 고칠 때의 규칙(정상 턴 먼저 통과 · 음성 대조 · 조건은 빼지 말고 더하기)은
  관측 문서 §11에 있다. 여기만 보고 고치지 말 것.
"""

from __future__ import annotations

import logging

from . import config
from .subagent import _NON_PRODUCTIVE_TOOLS, notifications_integrated
from .ws.session import Session

logger = logging.getLogger(__name__)

# 이 길이 미만의 메인 응답은 "완료되는 대로 전달하겠습니다"류 예고문으로 보고, 서버가 수집한
# 산출물로 최종 답변을 구성할 때 **머리에 두지 않는다**(실측 사례: 74자 예고문).
_PLACEHOLDER_MAX_CHARS = 300

# ── 컨텍스트 점유 관측 ──
# 요약 줄에는 출처가 다른 두 숫자가 실린다. 섞어 읽지 말 것.
#
# ① `토큰 in= … 입력합=` — `ResultMessage.usage`. ⚠ **"마지막 요청의 입력"인지 "턴 전체 누적"인지 확정되지 않았다**(§11 미검증).
#   둘은 해석이 정반대다(누적이면 창 점유를 과대평가한다). 판별법: 도구 왕복이 많은 턴에서 num_turns에 비례해 부풀면 누적이다.
#   그래서 이 값에는 임계 경고를 달지 않는다.
# ② `컨텍스트 최대 …` — 이 턴에 메인 대화가 보낸 **요청 하나**의 입력 토큰 중 최댓값(`orchestrator._note_context_usage`가
#   스트림 이벤트와 `AssistantMessage.usage`에서 모은다). 창 점유를 말하는 숫자는 이쪽이고, 창의 `CONTEXT_WARN_PERCENT`% 이상이면
#   그 자리에서 채팅에 알린다. 창은 이 턴의 프로바이더 노브(`VLLM_MAX_CONTEXT_TOKENS` · `OPENAI_MAX_CONTEXT_TOKENS`)다. 노브가 비면
#   `창 미지정`으로 찍고 비율을 말하지 않는다 — CLI는 `claude-`로 시작하지 않는 모델명의 창을 200,000으로 가정하지만 실제 서빙
#   길이는 서버가 모른다(ADR-0009 · `docs/design/context-window.html`).
# `압축 N회`는 이 턴에 CLI가 대화를 요약한 횟수다(`system/compact_boundary`). 서브에이전트의 압축은 스트림에 오지 않아 세지 않는다
# (CLI 2.1.309 실측 `tools/harness/context_overflow.py`).
_USAGE_FIELDS = ("input_tokens", "output_tokens",
                 "cache_read_input_tokens", "cache_creation_input_tokens")


def _usage_get(usage: object, key: str) -> int:
    """dict·객체 어느 형태로 와도 정수 하나를 꺼낸다 (§11 미검증 — 형태 방어)."""
    value = usage.get(key) if isinstance(usage, dict) else getattr(usage, key, None)
    try:
        return max(0, int(value))          # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def format_usage(usage: object) -> str:
    """`ResultMessage.usage` → 요약 로그 조각. 값이 없으면 **빈 문자열**(요약 문구 무변경).

    `입력합`은 세 값(`input_tokens` + 캐시 read + 캐시 write)의 합이다. 캐시 히트분을 빼면
    안 되는 이유: 캐시된 토큰은 `input_tokens`에서 빠지지만 **모델의 컨텍스트 창은 그대로
    차지한다**. read/write를 빼고 보면 40k짜리 대화가 1k로 보여서, 그 숫자로는 한도 초과를
    영영 예측할 수 없다. (LiteLLM→vLLM 경로에서는 캐시 필드가 아예 오지 않을 수 있다 —
    그때는 입력합 == input_tokens다.)
    """
    if not usage:
        return ""
    vals = {k: _usage_get(usage, k) for k in _USAGE_FIELDS}
    if not any(vals.values()):
        return " · 토큰 usage 해석 실패(필드명 변경? §11)"
    cache = vals["cache_read_input_tokens"] + vals["cache_creation_input_tokens"]
    total_in = vals["input_tokens"] + cache
    part = (f" · 토큰 in={vals['input_tokens']:,} out={vals['output_tokens']:,}")
    if cache:
        part += (f" 캐시(read {vals['cache_read_input_tokens']:,}"
                 f"/write {vals['cache_creation_input_tokens']:,})")
    return part + f" 입력합={total_in:,}"


def context_note(session: Session) -> str:
    """이 턴의 컨텍스트 점유(요청 하나의 입력 최댓값)와 압축 횟수 — 관측된 것이 있을 때만 요약 줄에 붙는다."""
    part = ""
    peak = getattr(session, "turn_context_peak", 0)
    window = getattr(session, "context_window", 0)
    if peak and window:
        part += f" · 컨텍스트 최대 {peak:,}/{window:,}({peak * 100 // window}%)"
    elif peak:
        part += f" · 컨텍스트 최대 {peak:,}(창 미지정)"
    compactions = getattr(session, "turn_compactions", 0)
    if compactions:
        part += f" · 압축 {compactions}회"
    images = getattr(session, "turn_images", 0)
    if images:
        part += f" · 이미지 {images}장({getattr(session, 'turn_image_bytes', 0) // 1024}KB)"
    return part


def steer_note(session: Session) -> str:
    """실행 중 추가 지시 집계 — 받은 것이 있을 때만 요약 줄에 붙는다. "왜 반영되지 않았나"를 사후에 가리는 유일한 수단이다.

    중지 경로에서도 닫힌 채널을 읽는다 — handler가 `_cancel_once` 직후 동기로 닫는다(설계 D14).
    """
    ch = getattr(session, "active_steer", None)
    if ch is None:
        return ""
    try:
        accepted, started, dropped = ch.counts()
    except Exception:  # noqa: BLE001 — 요약이 종료 통지를 막으면 안 된다
        logger.exception("추가 지시 집계 실패 — 요약 줄에서 뺀다")
        return ""
    if not accepted:
        return ""
    return f" · 추가지시 {accepted}건(전달 {started} · 유실 {dropped})"


def _warn_on_stop_reason(last_stop: str | None, session, response: str) -> None:
    """마지막 모델 응답의 `stop_reason`으로 "예고만 하고 종료"의 원인을 가른다.

    "~을 먼저 확인하겠습니다"만 남기고 턴이 끝나는 신고(2026-07-26 · 07-29 · 10-23)는 서버 로그로는
    세 원인이 똑같이 보였다 — 대응은 전부 다르다:

    - `tool_use`인데 tool_use 블록이 0개 → 모델은 도구를 부르려 했고 **게이트웨이(LiteLLM↔vLLM 도구 호출
      변환·파서)가 블록을 떨어뜨린 것**. 모델·프롬프트가 아니라 리포 밖 설정을 본다.
    - `max_tokens` → 출력 상한에 잘렸다(추론 토큰이 상한을 먹는 모델에서 짧은 본문 뒤에 끊긴다). 상한 설정.
    - `end_turn` + 도구 0 → 모델이 스스로 멈췄다. 프롬프트/모델 행동(`prompts.py` "작업 나누기" 등).

    `stop_reason`은 SDK 메시지 객체에 없고 `message_delta` 스트림 이벤트에만 실려 온다 — 그래서
    `DEEPASSIST_STREAM_PARTIAL=0`이면 `stop=?`로 찍히고 이 경고도 나오지 않는다(요약의 `stop=` 조각으로 구분).
    """
    if last_stop == "tool_use" and not session.turn_tool_uses:
        logger.warning("stop_reason=tool_use인데 이 턴에 tool_use 블록이 하나도 오지 않았다 — 모델은 도구를 "
                       "부르려 했고 게이트웨이(LiteLLM↔vLLM 도구 호출 변환·tool-call-parser)가 블록을 "
                       "떨어뜨린 것이다. 모델·프롬프트가 아니라 리포 밖 설정을 보라(응답 %d자)", len(response))
    elif last_stop == "max_tokens":
        logger.warning("stop_reason=max_tokens — 출력 토큰 상한에 걸려 응답이 잘렸다(응답 %d자 · 도구 %d개). "
                       "추론 토큰이 상한을 먹는 모델이면 짧은 예고문 뒤에서 끊긴다 — LiteLLM/vLLM max_tokens를 보라",
                       len(response), len(session.turn_tool_uses))


def log_turn_summary(session: Session, result_payload: dict | None,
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
    substantive = len(response.strip()) >= _PLACEHOLDER_MAX_CHARS
    failed_ids = session.turn_failed_tool_ids
    failed_names = sorted({session.turn_tool_uses.get(i, "(이름 미상)") for i in failed_ids})
    failed_delegated = sum(1 for i in failed_ids
                           if session.turn_tool_uses.get(i, "").startswith(config.DELEGATED_PREFIX))
    successful_tool_calls = max(0, session.turn_tool_calls - failed_delegated)
    any_tool = bool(successful_tool_calls) or any(
        name not in _NON_PRODUCTIVE_TOOLS
        for tuid, name in session.turn_tool_uses.items() if tuid not in failed_ids)
    productive_agents = agents.get("done", 0)
    barren = (not substantive and not any_tool and not session.modified_files
              and session.turn_harvests == 0
              and not session.collected_outputs
              and productive_agents <= 0)
    n_sub_sids = len(set(session.turn_sdk_session_ids) - {session.sdk_session_id or ""})
    n_collected = len(session.collected_outputs)
    metrics = (result_payload or {}).get("metrics") or {}
    num_turns = metrics.get("num_turns")
    last_stop = session.turn_stop_reasons[-1] if session.turn_stop_reasons else None
    summary = ("턴 종료 요약 — 위임도구 %d회(도구 실패 %d건) · 서브에이전트 %d개 스폰%s · "
               "완료알림 %d건 · 산출물 회수 %d회(상태조회 %d회, 서버수집 %d건, 서브세션id %d개) · "
               "수정파일 %d개 · 응답 %d자 · num_turns=%s · stop=%s%s%s%s%s")
    args = (session.turn_tool_calls, len(failed_ids), n_spawned,
            f"({', '.join(f'{k}={v}' for k, v in sorted(agents.items()))})" if agents else "",
            session.turn_notifications, session.turn_harvests, session.turn_polls,
            n_collected, n_sub_sids,
            len(session.modified_files), len(response),
            num_turns if num_turns is not None else "?",
            last_stop or "?",
            format_usage(metrics.get("usage")),
            context_note(session),
            steer_note(session),
            " · 중지됨" if stopped else "")
    if n_spawned and session.turn_notifications and not stopped:
        integrated = notifications_integrated(session)
        (logger.info if integrated else logger.warning)(
            "서브에이전트 %d개 · 완료 알림 %d건 — 모델이 알림 뒤 답변을 %s(서버수집 %d건%s)",
            n_spawned, session.turn_notifications,
            "갱신했다" if integrated else "**갱신하지 못했다**(예산 초과·스트림 파손 의심, 루프 종료 사유 확인)",
            n_collected, ", 답변에 보강" if (n_collected and not integrated) else "")
    elif n_spawned and session.turn_harvests == 0 and not stopped:
        if n_collected:
            logger.info("서브에이전트 %d개를 모델이 회수하지 않았지만(상태조회 %d회) 서버 "
                        "안전망이 %d건을 건져 답변에 반영했다 — 데이터 유실 없음. 모델 회수 "
                        "경로 자체는 여전히 실패 중이다(회귀 감시)",
                        n_spawned, session.turn_polls, n_collected)
        elif session.turn_polls:
            logger.warning("서브에이전트 %d개 스폰 · 상태조회 %d회 — 완료 알림도 산출물 읽기도 "
                           "없이 종료했고 서버 수집도 0건이다(TaskList는 에이전트를 보지 못한다). "
                           "그 작업은 버려졌다 — 루프 종료 사유(drain_budget/스트림 파손)를 확인하라",
                           n_spawned, session.turn_polls)
        else:
            logger.warning("서브에이전트 %d개를 띄웠으나 완료 알림이 한 건도 오지 않았고 서버 "
                           "수집도 0건이다 — 그 작업은 버려졌다. 루프 종료 사유·CLI stderr를 "
                           "확인하라(§11)", n_spawned)
    if not stopped:
        _warn_on_stop_reason(last_stop, session, response)
    attempted = bool(session.turn_agents_spawned or session.turn_tool_uses)
    if barren and not stopped and attempted:
        if failed_names:
            logger.warning(summary + " ← **산출물 없이 종료** (도구 실패 %d건 후 포기: %s)."
                           " 도구/네트워크 원인이다 — 위 '모델 도구 실패(메인)' 상세를 먼저"
                           " 보라(§11)", *args, len(failed_ids), ", ".join(failed_names[:5]))
        else:
            logger.warning(summary + " ← **산출물 없이 종료**. 실패한 도구가 하나도 없으므로"
                           " 모델이 시작만 하고 끝낸 것이다 — 프롬프트/모델 행동을 보라(§11)",
                           *args)
    elif barren and not stopped:
        logger.info(summary + " ← 산출물 없음 (대화 턴 — 시작한 작업 없음)", *args)
    else:
        logger.info(summary, *args)

# ── 턴 종료 게이트 (흐름제어) ──
