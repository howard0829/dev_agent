"""DeepAssist 서버 — FastAPI + WebSocket 엔트리포인트.

기동:  python -m deepassist.main   (또는 start.sh)
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware

from . import __version__, config
from .ws.handler import WSHandler
from .ws.session import prune_agent_cwd

logger = logging.getLogger(__name__)

# Agent SDK 서브프로세스가 프로세스 환경도 참조할 수 있으므로 fallback 주입.
os.environ.setdefault("ANTHROPIC_BASE_URL", config.ANTHROPIC_BASE_URL)
os.environ.setdefault("ANTHROPIC_AUTH_TOKEN", config.ANTHROPIC_AUTH_TOKEN)
os.environ.setdefault("ANTHROPIC_API_KEY", config.ANTHROPIC_AUTH_TOKEN)
os.environ.setdefault("ANTHROPIC_SMALL_FAST_MODEL", config.SMALL_MODEL)
os.environ.setdefault("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", config.DISABLE_NONESSENTIAL_TRAFFIC)
# ⚠ CLAUDE_CONFIG_DIR는 여기에 **추가하지 말 것**. 주는 순간 CLI 설정 파일이
# <home>/.claude.json → <home>/.claude/.claude.json 로 옮겨가 기존 설정과 단절된다.
# config._pin_claude_config_dir()가 import 시점에 상속값을 제거해 이미 고정해 뒀다.


# SDK 내부 태스크(Query._handle_control_request 등)가 남기는 transport 오류. 터미널
# ResultMessage 이후 CLI 서브프로세스가 정리에 들어가면 도구 결과를 되돌려 쓸 수 없어
# CLIConnectionError("ProcessTransport is not ready for writing")가 난다. 우리가 await할 수
# 없는 태스크라 asyncio가 GC 시점에 **전체 트레이스백**을 뱉는데, 이는 정상 teardown의
# 부산물이므로 한 줄로 낮춘다. ⚠ 그 밖의 예외는 기본 핸들러로 넘겨 트레이스백을 유지한다.
_SDK_TEARDOWN_HINTS = ("not ready for writing", "ProcessTransport", "CLIConnectionError")


def _loop_exception_handler(loop, context) -> None:
    exc = context.get("exception")
    text = f"{type(exc).__name__}: {exc}" if exc else str(context.get("message", ""))
    if any(h in text for h in _SDK_TEARDOWN_HINTS) or any(
            h in str(context.get("message", "")) for h in _SDK_TEARDOWN_HINTS):
        logger.info("SDK teardown 부산물(무해) — %s", text[:160])
        return
    loop.default_exception_handler(context)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        f"DeepAssist 시작 (port={config.DEEPASSIST_PORT}, model={config.DEEPASSIST_MODEL}, "
        f"base_url={config.ANTHROPIC_BASE_URL})")
    # 이전 실행이 비정상 종료했거나 회수를 보류한 세션 작업 디렉토리 정리.
    # 기동 시점엔 살아있는 세션이 없으므로 남은 것은 전부 잔여물이다(단일 인스턴스 전제).
    prune_agent_cwd()
    asyncio.get_running_loop().set_exception_handler(_loop_exception_handler)
    yield
    logger.info("DeepAssist 종료")


app = FastAPI(title="DeepAssist Server", version=__version__, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await WSHandler(websocket).handle()


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "service": "DeepAssist",
        "version": __version__,
        "model": config.DEEPASSIST_MODEL,
        "anthropic_base_url": config.ANTHROPIC_BASE_URL,
    }


def main() -> None:
    import uvicorn
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL, logging.INFO),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    uvicorn.run(app, host=config.DEEPASSIST_HOST, port=config.DEEPASSIST_PORT)


if __name__ == "__main__":
    main()
