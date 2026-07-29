"""WSHandler — 연결 수명주기 + 메시지 라우팅.

수신 루프가 클라 메시지를 분기한다:
  - user_message      → 오케스트레이터 실행 태스크 시작
  - tool_result       → bridge.resolve (위임 왕복 완료)
  - tool_progress     → bridge.heartbeat (timeout 연장)
  - approval_response → bridge.resolve (승인 게이트 해소)
  - stop_request      → 실행 태스크 취소
  - session_reset     → 세션 상태 초기화 + 실행 취소
"""

from __future__ import annotations

import asyncio
import contextlib
import logging

from fastapi import WebSocket, WebSocketDisconnect

from .. import config
from ..orchestrator import Orchestrator
from ..protocol import MessageType as MT
from ..protocol import decode
from .bridge import AsyncBridge, is_disconnect
from .session import Session

logger = logging.getLogger(__name__)

# 연결 종료 후 실행 태스크(orchestrator.run)가 정리될 때까지 기다릴 시간(초).
# SDK 제너레이터 aclose(서브프로세스 종료)까지 포함해 여유를 둔다.
_RUN_TASK_CLEANUP_SECONDS = 10.0


class WSHandler:
    def __init__(self, websocket: WebSocket):
        self.ws = websocket

    async def handle(self) -> None:
        await self.ws.accept()
        bridge = AsyncBridge(self.ws)
        session = Session(bridge)
        orchestrator = Orchestrator()
        run_task: asyncio.Task | None = None

        await bridge.send(MT.SESSION_INIT, {
            "config": {
                "model": config.DEEPASSIST_MODEL,
                "permission_mode": config.PERMISSION_MODE,
                # 설정 패널 초기화 — 서버 .env가 프로바이더 목록·기본 활성 프로바이더의 SSOT.
                "providers": config.llm_providers(),
                "default_provider": config.DEFAULT_PROVIDER,
            },
        })

        try:
            while True:
                data = await self.ws.receive_json()
                mtype, payload = decode(data)

                if mtype == MT.USER_MESSAGE:
                    if run_task and not run_task.done():
                        await bridge.send(MT.ERROR, {
                            "code": "busy", "message": "이미 실행 중입니다"})
                        continue
                    session.update_from_user_message(payload)
                    prompt = payload.get("prompt", "")
                    run_task = asyncio.create_task(
                        orchestrator.run(session, prompt))

                elif mtype == MT.TOOL_RESULT:
                    rid = payload.get("id", "")
                    logger.log(
                        logging.INFO if config.BRIDGE_DIAG else logging.DEBUG,
                        "WS 수신 tool_result id=%s pending=%s", rid, bridge.pending_ids)
                    # [P2] 주인 없는 결과(취소·타임아웃 후 지각)라도 클라가 사용자 PC에서
                    # 실제로 한 파일 수정은 유실시키지 않는다 — 부수효과만 흡수.
                    if not bridge.resolve(rid, payload):
                        await session.absorb_late_result(rid, payload)

                elif mtype == MT.TOOL_PROGRESS:
                    rid = payload.get("id", "")
                    logger.debug("WS 수신 tool_progress id=%s pending=%s", rid, bridge.pending_ids)
                    bridge.heartbeat(rid)

                elif mtype == MT.APPROVAL_RESPONSE:
                    bridge.resolve(payload.get("id", ""), payload)

                elif mtype == MT.STOP_REQUEST:
                    if run_task and not run_task.done():
                        run_task.cancel()

                elif mtype == MT.FETCH_VLLM_MODELS:
                    # dev_agent_client 방식 — 서버 망에서 vLLM 서빙 모델명 조회.
                    from ..llm import fetch_vllm_models
                    models, error = await fetch_vllm_models(payload.get("vllm_url", ""))
                    await bridge.send(MT.FETCH_VLLM_MODELS_RESULT, {
                        "id": payload.get("id", ""), "models": models, "error": error})

                elif mtype == MT.TEST_LLM_CONNECTION:
                    # 설정 패널 연결 테스트 — 서버 망에서 프로바이더 엔드포인트 검증.
                    from ..llm import test_llm_connection
                    ok, message = await test_llm_connection(
                        provider=payload.get("provider", ""),
                        vllm_url=payload.get("vllm_url", ""),
                        openai_base_url=payload.get("openai_base_url", ""),
                        api_key=payload.get("api_key", ""),
                        model=payload.get("model", ""),
                    )
                    await bridge.send(MT.TEST_LLM_CONNECTION_RESULT, {
                        "id": payload.get("id", ""), "ok": ok, "message": message})

                elif mtype == MT.WORKSPACE_METADATA:
                    session.workspace_meta = payload

                elif mtype == MT.SESSION_RESET:
                    if run_task and not run_task.done():
                        run_task.cancel()
                    session.reset()

                elif mtype == MT.PING:
                    await bridge.send(MT.PONG, {})

        except WebSocketDisconnect:
            logger.info("클라이언트 연결 종료")
        except asyncio.CancelledError:
            logger.info("WS 핸들러 취소됨 (서버 종료) — 정리 후 전파")
            raise
        except Exception as e:  # noqa: BLE001
            # 사용자가 재연결/창닫기를 하면 백엔드에 따라 WebSocketDisconnect가 아니라
            # ConnectionResetError나 starlette 상태 RuntimeError로 올라온다. 이걸
            # logger.exception으로 찍으면 정상 종료인데도 터미널에 트레이스백이 남아
            # 진짜 버그와 구분되지 않는다 — 절단이면 info 한 줄로 끝낸다.
            if is_disconnect(e):
                logger.info("클라이언트 연결 종료 (%s: %s)", type(e).__name__, e)
            else:
                logger.exception("WS 핸들러 오류: %s", e)
        finally:
            if run_task and not run_task.done():
                run_task.cancel()
            bridge.close()
            if run_task is not None:
                # 취소한 태스크의 결과를 **의도적으로 회수**한다. 방치하면 GC 시점에
                # asyncio가 "Task exception was never retrieved" 트레이스백을 뱉는다.
                # (wait는 타임아웃이 나도 태스크를 취소하지 않으므로 정리를 방해하지 않는다.)
                done, _ = await asyncio.wait({run_task}, timeout=_RUN_TASK_CLEANUP_SECONDS)
                if done:
                    with contextlib.suppress(BaseException):
                        run_task.result()
                else:
                    logger.warning("실행 태스크가 %.0fs 내 정리되지 않아 백그라운드로 남김",
                                   _RUN_TASK_CLEANUP_SECONDS)
