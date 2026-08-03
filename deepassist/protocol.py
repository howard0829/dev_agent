"""WebSocket 프로토콜 — 메시지 타입.

기존 VSCode 확장을 재사용하므로, 확장이 기대하는 `dev_agent_client`의
protocol.py 필드명과 **동일**해야 한다. 여기서는 DeepAssist가 실제로 쓰는
부분집합만 정의한다. 와이어 포맷: {"type": <str>, "payload": <dict>}.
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
    # 설정 패널 모델 목록. 출처는 LiteLLM(`model_name`)이며 payload.provider로 그룹을 고른다.
    FETCH_MODELS = "fetch_models"
    # 구 이름 — 프로바이더별 직접 조회 시절의 잔재. 구버전 vsix 호환을 위해 계속 처리한다.
    FETCH_VLLM_MODELS = "fetch_vllm_models"
    TEST_LLM_CONNECTION = "test_llm_connection"  # 설정 패널 — 연결 확인(무료, LiteLLM 등록 조회)
    # 설정 패널 — 생성 테스트(**과금**). max_tokens=1 실제 호출로 실행 경로 전체를 검증한다
    # (프록시 인증 → BYOK 전달 → 업스트림 인증 → 예산 → 백엔드 생존). ADR-0004 §4.
    TEST_LLM_GENERATION = "test_llm_generation"
    PING = "ping"

    # Server → Client
    SESSION_INIT = "session_init"
    FETCH_MODELS_RESULT = "fetch_models_result"
    FETCH_VLLM_MODELS_RESULT = "fetch_vllm_models_result"   # 구 이름(구버전 vsix 호환)
    TEST_LLM_CONNECTION_RESULT = "test_llm_connection_result"
    TEST_LLM_GENERATION_RESULT = "test_llm_generation_result"
    AGENT_TEXT = "agent_text"
    AGENT_COMPLETE = "agent_complete"
    AGENT_ACTIVITY = "agent_activity"        # 서브에이전트(Agent 도구) 라이프사이클 — 라이브 패널
    TOOL_REQUEST = "tool_request"            # 워크스페이스 도구 위임
    # 서버가 위임 왕복을 포기(취소·정산 유예 초과)했음을 클라에 알린다. 클라는 해당 id의
    # 실행을 중단(abort)해 사용자 PC 자원 낭비를 막는다. 결과는 그래도 되돌려 보내면
    # 서버가 부수효과(수정 파일/diff)만 흡수한다(ws/handler.py 지각 결과 처리).
    TOOL_CANCEL = "tool_cancel"
    TOOL_CALL_UPDATE = "tool_call_update"
    STATUS_UPDATE = "status_update"
    MODIFIED_FILE_DIFF = "modified_file_diff"
    APPROVAL_REQUEST = "approval_request"
    ERROR = "error"
    PONG = "pong"


def encode(msg_type: str, payload: Any) -> dict:
    """{"type", "payload"} 봉투로 직렬화."""
    if not isinstance(payload, dict):
        payload = {}
    return {"type": msg_type, "payload": payload}


def decode(data: dict) -> tuple[str, dict]:
    """수신 dict를 (타입, payload)로 분해."""
    return data.get("type", ""), data.get("payload", {}) or {}
