"""WebSocket 프로토콜 — 메시지 타입.

확장 `deepassist-vscode/src/connection/ws-client.ts`의 메시지 타입과 필드명이
**동일**해야 한다. 와이어 포맷: {"type": <str>, "payload": <dict>}.
"""

from __future__ import annotations

from typing import Any


class MessageType:
    # Client → Server
    USER_MESSAGE = "user_message"
    TOOL_RESULT = "tool_result"
    TOOL_PROGRESS = "tool_progress"          # 장시간 도구 heartbeat
    STOP_REQUEST = "stop_request"
    APPROVAL_RESPONSE = "approval_response"
    WORKSPACE_METADATA = "workspace_metadata"
    SESSION_RESET = "session_reset"
    # 세션 기록 동기화의 확인응답(docs/design/client-owned-transcript.html §06). 서버가 보낸
    # `sdk_transcript_append`의 id로 짝을 맞춘다. 위임 왕복(bridge.request)과 대기표가 따로다(D5).
    SDK_TRANSCRIPT_ACK = "sdk_transcript_ack"
    # 세션 기록 복원(Phase 2) — 재접속한 클라가 보존본을 올린다: begin → chunk×N → end.
    SDK_TRANSCRIPT_RESTORE_BEGIN = "sdk_transcript_restore_begin"
    SDK_TRANSCRIPT_RESTORE_CHUNK = "sdk_transcript_restore_chunk"
    SDK_TRANSCRIPT_RESTORE_END = "sdk_transcript_restore_end"
    # 클라가 복원 결과를 기다리다 포기했다 — 진행 중이면 멈추고, 이미 끝났으면 되돌린다(클라는 "새 대화"라고 알렸다).
    SDK_TRANSCRIPT_RESTORE_ABORT = "sdk_transcript_restore_abort"
    # 설정 패널 모델 목록. 출처는 LiteLLM(`model_name`)이며 payload.provider로 그룹을 고른다.
    FETCH_MODELS = "fetch_models"
    # 구 이름 — 프로바이더별 직접 조회 시절의 잔재. 구버전 vsix 호환을 위해 계속 처리한다.
    FETCH_VLLM_MODELS = "fetch_vllm_models"
    TEST_LLM_CONNECTION = "test_llm_connection"  # 설정 패널 — 연결 테스트
    # 내 스킬 동기화(skills-ui.html §08) — PC 폴더의 SKILL.md 전체 집합 {seq, skills:[{name, content}]}.
    # ⚠ 신규 타입이다 — 클라는 `session_init.config.user_skills`가 참일 때만 보낸다(구 서버는 모르는 타입을 버린다).
    SKILLS_SYNC = "skills_sync"
    # 실행 중 추가 지시 {id, prompt} — 진행 중인 턴에 전달한다(docs/design/mid-turn-steering.html §06).
    # ⚠ 신규 타입이다 — 클라는 `session_init.config.steer`가 참일 때만 보낸다. `user_message`에 플래그를 얹지 않는다(D3):
    #   구버전 서버가 그것을 새 턴·busy로 해석한다. `client_turn`을 소비하지 않는다.
    USER_STEER = "user_steer"
    # 수정 파일 카드의 "되돌리기" {files, reason, timestamp} — 서버는 다음 턴에 모델에게 전한다(`Session.note_change_feedback`).
    # 클라(전신 G-TAS 코드)는 처음부터 보냈지만 2026-11-05까지 서버에 받는 곳이 없어 조용히 버려졌다.
    USER_REJECT_CHANGE = "user_reject_change"
    # "되돌리기 취소" {files, timestamp} — 아직 전하지 않은 되돌리기와 상쇄한다. ⚠ 신규 타입(클라 v1.2.7~) — 구 서버는 버린다.
    USER_UNREJECT_CHANGE = "user_unreject_change"
    # 앱 ping {seq?} — 클라 ws-client.ts. `seq`(정수)는 v1.3.2~ 클라가 싣고 서버가 pong에 그대로 돌려준다(없으면 안 싣는다).
    PING = "ping"

    # Server → Client
    SESSION_INIT = "session_init"
    FETCH_MODELS_RESULT = "fetch_models_result"
    FETCH_VLLM_MODELS_RESULT = "fetch_vllm_models_result"   # 구 이름(구버전 vsix 호환)
    TEST_LLM_CONNECTION_RESULT = "test_llm_connection_result"
    AGENT_TEXT = "agent_text"
    AGENT_COMPLETE = "agent_complete"
    AGENT_ACTIVITY = "agent_activity"        # 서브에이전트(Agent 도구) 라이프사이클 — 라이브 패널
    TOOL_REQUEST = "tool_request"            # 워크스페이스 도구 위임
    # 서버가 위임 왕복을 포기(취소·정산 유예 초과)했음을 클라에 알린다. 클라는 해당 id의
    # 실행을 중단(abort)해 사용자 PC 자원 낭비를 막는다. 결과는 그래도 되돌려 보내면
    # 서버가 부수효과(수정 파일/diff)만 흡수한다(ws/handler.py 지각 결과 처리).
    TOOL_CANCEL = "tool_cancel"
    # 도구 실행 **시작** 통지(위임 도구 한정 — `tools/delegated.py`가 왕복 직전에 발송).
    # ⚠ 신규 타입이다. 구버전 확장은 미등록 타입을 무시하므로(ws-client `handleMessage`)
    #    보내도 종전 동작이 유지된다 — 설계안 `docs/design/progress-streaming.html` §05.
    TOOL_CALL_START = "tool_call_start"
    # 도구 실행 **종료** 통지. `call_id`로 위 start와 짝을 이루고, `ok=false`면 실패다.
    # 성공 경로에만 보내던 시절엔 타임아웃·연결끊김·취소가 UI에 흔적을 남기지 않아
    # 사용자에게는 "그냥 멈춘 것"으로 보였다 — **모든 종료 경로에서 보낸다**.
    TOOL_CALL_UPDATE = "tool_call_update"
    # `{message, ui_visible?, transient?}`. `ui_visible: false`는 화면에 그리지 않는다. `transient: true`는 **지금 상태**라 입력창 위
    # 상태 줄에만 보이고 대화 타임라인에 남지 않는다 — "서브에이전트 N개의 완료를 기다리는 중"·"수집한 결과를 종합하는 중"에 싣는다.
    # 남기면 상태가 끝난 뒤에도 최종 답변 **아래**에 거짓으로 남았다(2026-11-10). 없으면 종전대로 타임라인에도 한 줄(재시도 안내처럼
    # 일어난 일). 상태 줄은 서브에이전트 수를 안내보다 먼저 말하므로, 종합 안내를 보이려고 서버는 종합 전에 남은 서브에이전트를 마감한다
    # (`orchestrator._synthesize`). ⚠ 필드 추가다 — 구버전 확장은 무시하고 종전처럼 그린다.
    STATUS_UPDATE = "status_update"
    MODIFIED_FILE_DIFF = "modified_file_diff"
    APPROVAL_REQUEST = "approval_request"
    APPROVAL_RESOLVED = "approval_resolved"   # 승인 대기가 사용자 응답 없이 끝났다(시간 초과) — 카드를 닫는다
    ERROR = "error"
    # pong {turn_running, seq?} — `turn_running`: 이 연결에 실행 중인 턴이 있는가(v1.3.2~). 필드는 추가만 — 구버전 클라는 무시하고,
    # 구 서버는 싣지 않으므로 신 클라는 "필드 없음 = 모름"으로 둔다. ws/handler.py `pong_payload`.
    PONG = "pong"
    # 세션 기록의 한 조각(바이트 오프셋 · 불투명 줄들) / 턴 경계. ⚠ 신규 타입이다 — 클라가
    # `workspace_metadata.transcript.sync`로 지원을 알린 연결에만 보낸다(구버전은 미등록 타입을
    # 무시하지만, 확인응답을 기다리며 시간을 허비하지 않도록 광고를 확인한다 — 설계 §18 P1).
    SDK_TRANSCRIPT_APPEND = "sdk_transcript_append"
    SDK_TRANSCRIPT_COMMIT = "sdk_transcript_commit"
    SDK_TRANSCRIPT_RESTORE_RESULT = "sdk_transcript_restore_result"
    # 내 스킬 동기화 결과 {seq, ok, skills(기본 + 내 스킬 카탈로그), errors:[{name, reason}]}.
    SKILLS_SYNC_RESULT = "skills_sync_result"
    # 추가 지시의 상태 {id, state, reason?} — accepted · queued · started · completed · dropped · rejected(§09).
    # ⚠ `accepted`는 "반영됨"이 아니다 — 모델 맥락에 들어간 시점은 `started`다. 신규 타입(구버전 클라는 버린다).
    STEER_STATUS = "steer_status"


# 추가 지시 거절·유실 사유(§06). 클라 문구의 키다 — 바꾸면 webview와 한 세트.
STEER_REASONS = frozenset(("not_running", "turn_ending", "too_long", "too_many", "bad_id", "unsupported",
                           "cancelled", "discarded", "refused", "stopped", "disconnected"))


# ── payload 빌더 ───────────────────────────────────────────────────────────────
# 같은 메시지를 여러 곳에서 손으로 조립하면 **필드 하나를 추가할 때 한 곳을 빠뜨린다**
# (그 경로만 조용히 다른 payload를 보낸다). 발송 지점이 둘 이상인 메시지는 여기서 만든다.

# 결과 미리보기 상한 — UI 카드에 실리는 길이. 도구 출력 전문은 모델에게만 간다.
TOOL_PREVIEW_MAX_CHARS = 400


def tool_call_start(call_id: str, tool_name: str, arguments: dict) -> dict:
    """도구 실행 **시작** payload. 발송은 `tools/delegated.py` 한 곳(설계안 D1)."""
    return {"call_id": call_id, "tool_name": tool_name, "arguments": arguments}


def tool_call_update(call_id: str, tool_name: str, arguments: dict, *,
                     ok: bool, preview: str = "", duration: float = 0.0) -> dict:
    """도구 실행 **종료** payload — 성공·실패·타임아웃·취소·턴종료 마감이 모두 이 형태다.

    발송 지점이 셋(위임 완료 · 취소 fire-and-forget · 턴 종료 미완 마감)이라 조립을 여기
    하나로 모은다. `ok=False`면 UI가 실패 카드로 그린다.
    """
    return {
        "call_id": call_id,
        "tool_name": tool_name,
        "arguments": arguments,
        "result_preview": (preview or "")[:TOOL_PREVIEW_MAX_CHARS],
        "duration": duration,
        "ok": ok,
    }


def steer_status(sid: str, state: str, reason: str | None = None, message: str | None = None) -> dict:
    """추가 지시 상태 payload. 발송 지점이 둘(handler의 수락/거절 · 채널의 lifecycle 전이)이라 여기 하나로 모은다."""
    d: dict = {"id": sid, "state": state}
    if reason:
        d["reason"] = reason
    if message:
        d["message"] = message
    return d


def encode(msg_type: str, payload: Any) -> dict:
    """{"type", "payload"} 봉투로 직렬화."""
    if not isinstance(payload, dict):
        payload = {}
    return {"type": msg_type, "payload": payload}


def decode(data: Any) -> tuple[str, dict]:
    """수신 dict를 (타입, payload)로 분해.

    ⚠ 형태가 다른 프레임(배열·문자열 · `type`/`payload`가 비문자열·비dict)은 `("", {})` 또는 빈 payload로 접는다 —
      handler 분기는 `payload.get(...)`을 전제하므로, 여기서 새면 수신 루프가 `AttributeError`로 끝나 그 연결의
      진행 중인 턴까지 잃는다(2026-11-04 `tools/harness/server_stability.py` 실측). 버린 사실은 handler가 남긴다.
    """
    if not isinstance(data, dict):
        return "", {}
    mtype = data.get("type", "")
    payload = data.get("payload", {}) or {}
    return (mtype if isinstance(mtype, str) else ""), (payload if isinstance(payload, dict) else {})
