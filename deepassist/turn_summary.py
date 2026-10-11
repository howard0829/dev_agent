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
from .subagent import _NON_PRODUCTIVE_TOOLS
from .ws.session import Session

logger = logging.getLogger(__name__)

# 이 길이 미만의 메인 응답은 "완료되는 대로 전달하겠습니다"류 예고문으로 보고, 서버가 수집한
# 산출물로 최종 답변을 구성할 때 **머리에 두지 않는다**(실측 사례: 74자 예고문).
_PLACEHOLDER_MAX_CHARS = 300

# ── 컨텍스트 점유 관측 (SDK usage) ──
# ⚠ 여기 있는 것은 **판정이 아니라 관측**이다. 임계 경고(예: "창의 90%")를 달지 않은 이유는
#   서버가 모델의 **실제 컨텍스트 창을 모르기 때문**이다. CLI는 `claude-`로 시작하지 않는
#   모델명(우리는 전부 그렇다)을 "모르는 모델"로 보고 기본 200,000토큰을 가정한다
#   (claude cli 2.1.251 실측 — 창 결정 함수의 폴백 상수가 200000, 그 위 우선순위 노브가
#   CLAUDE_CODE_MAX_CONTEXT_TOKENS). 실제 vLLM --max-model-len이 그보다 작으면 SDK의 자동
#   압축이 걸리기 **전에** 업스트림 400이 먼저 터진다. 실제 창을 서버가 알게 된 뒤에야
#   임계를 붙일 수 있다 — 그 전까지는 숫자만 남긴다.
#
# ⚠ **이 값이 "마지막 요청의 입력"인지 "턴 전체 누적"인지는 아직 확정되지 않았다**(§11 미검증).
#   둘은 해석이 정반대다(누적이면 창 점유를 과대평가한다). 판별법: 도구 왕복이 많은 턴에서
#   num_turns에 비례해 부풀면 누적이다. 임계 경고는 이것이 확정된 뒤에 붙일 것.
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
        # 형태가 예상과 다르면 **조용히 사라지지 않게** 사실을 남긴다 — 이 관측이 통째로
        # 0이 되는 회귀(필드명 변경)를 요약 한 줄에서 바로 알아채기 위함이다.
        return " · 토큰 usage 해석 실패(필드명 변경? §11)"
    cache = vals["cache_read_input_tokens"] + vals["cache_creation_input_tokens"]
    total_in = vals["input_tokens"] + cache
    part = (f" · 토큰 in={vals['input_tokens']:,} out={vals['output_tokens']:,}")
    if cache:
        part += (f" 캐시(read {vals['cache_read_input_tokens']:,}"
                 f"/write {vals['cache_creation_input_tokens']:,})")
    return part + f" 입력합={total_in:,}"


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
                           if session.turn_tool_uses.get(i, "").startswith(config.DELEGATED_PREFIX))
    successful_tool_calls = max(0, session.turn_tool_calls - failed_delegated)
    any_tool = bool(successful_tool_calls) or any(
        name not in _NON_PRODUCTIVE_TOOLS
        for tuid, name in session.turn_tool_uses.items() if tuid not in failed_ids)
    # 산출물로 인정되는 서브에이전트는 `done`뿐이다. `incomplete`(버려짐)·
    # `background-ack`(띄우기만 함)는 subagent.end_subagent 주석대로 **완료가 아니다** — 이것들을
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
    metrics = (result_payload or {}).get("metrics") or {}
    num_turns = metrics.get("num_turns")
    summary = ("턴 종료 요약 — 위임도구 %d회(도구 실패 %d건) · 서브에이전트 %d개 스폰%s · "
               "완료알림 %d건 · 산출물 회수 %d회(상태조회 %d회, 서버수집 %d건, 서브세션id %d개) · "
               "수정파일 %d개 · 응답 %d자 · num_turns=%s%s%s%s")
    args = (session.turn_tool_calls, len(failed_ids), n_spawned,
            f"({', '.join(f'{k}={v}' for k, v in sorted(agents.items()))})" if agents else "",
            session.turn_notifications, session.turn_harvests, session.turn_polls,
            n_collected, n_sub_sids,
            len(session.modified_files), len(response),
            num_turns if num_turns is not None else "?",
            format_usage(metrics.get("usage")),
            steer_note(session),
            " · 중지됨" if stopped else "")
    if n_spawned and session.turn_notifications and not stopped:
        # 현행 CLI의 정상 회수 경로 — 완료 알림이 모델을 깨워 후속 답변을 쓴다(TaskOutput이 아니다).
        # 모델이 마지막 알림 뒤에 답을 갱신했는지가 성패다(orchestrator 정산과 같은 판정식).
        integrated = session.last_result_at >= session.last_notification_at
        (logger.info if integrated else logger.warning)(
            "서브에이전트 %d개 · 완료 알림 %d건 — 모델이 알림 뒤 답변을 %s(서버수집 %d건%s)",
            n_spawned, session.turn_notifications,
            "갱신했다" if integrated else "**갱신하지 못했다**(예산 초과·스트림 파손 의심, 루프 종료 사유 확인)",
            n_collected, ", 답변에 보강" if (n_collected and not integrated) else "")
    elif n_spawned and session.turn_harvests == 0 and not stopped:
        # 알림이 한 건도 없이 끝난 턴 — 옛 CLI(동기 실행·ToolResult 완료) 또는 알림 전에 끊긴 턴.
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
            logger.warning("서브에이전트 %d개 스폰 · 상태조회 %d회 — 완료 알림도 산출물 읽기도 "
                           "없이 종료했고 서버 수집도 0건이다(TaskList는 에이전트를 보지 못한다). "
                           "그 작업은 버려졌다 — 루프 종료 사유(drain_budget/스트림 파손)를 확인하라",
                           n_spawned, session.turn_polls)
        else:
            logger.warning("서브에이전트 %d개를 띄웠으나 완료 알림이 한 건도 오지 않았고 서버 "
                           "수집도 0건이다 — 그 작업은 버려졌다. 루프 종료 사유·CLI stderr를 "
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
