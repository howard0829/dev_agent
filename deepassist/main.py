"""DeepAssist 서버 — FastAPI + WebSocket 엔트리포인트.

기동:  python -m deepassist.main   (또는 start.sh)
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from . import __version__, client_dist, config, sdk_cli, transcript_restore
from .subagent import installed_sdk_version, sdk_version_warning
from .serverload import ServerLoad
from .skills import build_catalog
from .ws.access_log import RepeatSuppressor
from .ws.handler import WSHandler
from .ws.registry import SessionRegistry
from .spawn_gate import SpawnGate
from .cli_cache import LogReclaimer
from .ws.session import prune_agent_cwd
from .llm import registry as llm_registry

logger = logging.getLogger(__name__)

# Agent SDK 서브프로세스가 프로세스 환경도 참조할 수 있으므로 fallback 주입.
# ⚠ **권위 있는 값은 여기가 아니라 `llm/env.py`의 `build_agent_env()`다** — 실행마다 세션별로
#   조립해 `options.env`로 넘긴다(인증 모드·키 누출 방지 포함). 아래는 그 경로를 타지 않는
#   호출에 대한 안전망일 뿐이므로, 값 규칙을 여기에 복제하지 말 것.
#   ⚠ SDK는 자식 env를 `{**os.environ, **options.env}`로 합친다 — 여기 심은 값은 `options.env`가 같은 키를
#   **값으로** 덮을 때만 사라진다(`pop`으로는 지워지지 않는다). 그래서 build_agent_env는 인증 키를 지우지 않고
#   모드마다 명시한다(2026-10-11 실측 — 예전 byok 코드는 지웠다고 믿었지만 이 값이 늘 실렸다).
os.environ.setdefault("ANTHROPIC_BASE_URL", config.ANTHROPIC_BASE_URL)
os.environ.setdefault("ANTHROPIC_AUTH_TOKEN", config.LITELLM_PROXY_KEY)
os.environ.setdefault("ANTHROPIC_API_KEY", config.LITELLM_PROXY_KEY)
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


async def _loop_lag_monitor(interval: float, warn: float) -> None:
    """이벤트 루프 정체를 **실측**해 경고한다.

    `asyncio.sleep(interval)`이 실제로 얼마나 늦게 깨어나는지가 곧 루프가 막힌 시간이다.
    막히는 동안에는 *모든* 클라의 위임 왕복·heartbeat·중지 요청이 함께 멈추고, uvicorn이
    프로토콜 PONG을 처리하지 못해 연결까지 끊긴다(`config.WS_PING_TIMEOUT` 참조).

    ⚠ 이 태스크는 **원인을 고치지 않는다.** 다중 클라 문제는 단일 클라 테스트를 100%
      통과하므로, 판별 수단이 없으면 다음 사고에서도 또 추측만 하게 된다 — 그걸 막는 계측이다.
    """
    loop = asyncio.get_running_loop()
    worst = 0.0
    while True:
        t0 = loop.time()
        await asyncio.sleep(interval)
        lag = loop.time() - t0 - interval
        if lag <= warn:
            continue
        if lag > worst:
            worst = lag
            logger.warning(
                "이벤트 루프 정체 %.2fs (임계 %.2fs, 최악 갱신) — 이 동안 모든 세션의 "
                "위임 왕복·heartbeat·중지가 멈춘다. 동기 CPU/IO나 무거운 지연 import를 "
                "asyncio.to_thread로 옮길 것.", lag, warn)
        else:
            logger.info("이벤트 루프 정체 %.2fs (임계 %.2fs)", lag, warn)


async def _prepare_instance(app: FastAPI) -> None:
    """인스턴스 잠금 → 고아 CLI 회수 → 세션 기록 정리(`transcript_restore.prepare_at_startup`). 끝나면 접속을 연다.

    lifespan 기동에서 기다리지 않고 태스크로 돌린다 — 잠금 대기(`config.INSTANCE_LOCK_WAIT`) 동안 포트가 닫혀 있으면 클라의
    자동 재연결(3회, 약 7초)이 먼저 멈춘다. 대신 접속은 받고 `WSHandler`가 `session_init` 전에 `startup_ready`를 기다린다.
    """
    try:
        app.state.instance_lock = await transcript_restore.prepare_at_startup(installed_sdk_version() or "없음")
    finally:
        app.state.startup_ready.set()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        f"DeepAssist 시작 (port={config.DEEPASSIST_PORT}, model={config.DEEPASSIST_MODEL}, "
        f"base_url={config.ANTHROPIC_BASE_URL})")
    app.state.sdk_version = installed_sdk_version()
    sdk_warning = sdk_version_warning(app.state.sdk_version)
    if sdk_warning:
        logger.warning("%s", sdk_warning)
    else:
        logger.info("claude-agent-sdk %s (서브에이전트 완료 알림 경로 전제 충족)", app.state.sdk_version)
    for warning in llm_registry.model_fallback_warnings():
        logger.warning("%s", warning)
    app.state.cli = sdk_cli.describe()
    if app.state.cli["bundled"]:
        logger.info("Claude Code CLI %s — SDK에 함께 든 것 (%s)", app.state.cli["version"] or "?", app.state.cli["path"])
    elif app.state.sdk_version:
        logger.error("SDK %s에 함께 든 CLI가 없다 — PATH의 claude(%s)로 돈다. 그 CLI는 자동 업데이트로 바뀌어 버전이 "
                     "고정되지 않는다. 플랫폼 wheel로 다시 설치할 것(pip install --force-reinstall -r requirements.txt)",
                     app.state.sdk_version, app.state.cli["path"] or "없음")
    prune_agent_cwd()
    app.state.load = ServerLoad()
    app.state.access_log = RepeatSuppressor()
    app.state.registry = SessionRegistry()
    app.state.spawn_gate = SpawnGate()
    app.state.log_reclaimer = LogReclaimer()
    app.state.instance_lock = None
    app.state.startup_ready = asyncio.Event()
    prepare_task = asyncio.create_task(_prepare_instance(app))
    app.state.skill_catalog = await build_catalog()
    asyncio.get_running_loop().set_exception_handler(_loop_exception_handler)
    lag_task: asyncio.Task | None = None
    if config.LOOP_LAG_INTERVAL > 0 and config.LOOP_LAG_WARN > 0:
        lag_task = asyncio.create_task(
            _loop_lag_monitor(config.LOOP_LAG_INTERVAL, config.LOOP_LAG_WARN))
    try:
        yield
    finally:
        if lag_task is not None:
            lag_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await lag_task
        if not prepare_task.done():
            prepare_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await prepare_task
        if app.state.instance_lock is not None:
            with contextlib.suppress(OSError):
                app.state.instance_lock.close()
        app.state.skill_catalog.close()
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
    await WSHandler(websocket, websocket.app.state.load,
                    websocket.app.state.access_log, websocket.app.state.registry,
                    websocket.app.state.skill_catalog, websocket.app.state.startup_ready,
                    websocket.app.state.spawn_gate, websocket.app.state.log_reclaimer).handle()


def _context_window_health() -> dict:
    """프로바이더별 컨텍스트 창의 실효값과 출처 — `env`(노브가 CLI에 주입된다) · `cli-default`(노브가 비어 CLI가 200k를 가정한다).

    `warn_percent`는 점유 안내 기준이다(0 = 끔). 창을 모르는 프로바이더에서는 기준이 있어도 안내가 나가지 않는다.
    """
    from .llm import registry as llm_registry
    providers = {pid: {"tokens": tokens or None, "source": "env" if tokens else "cli-default"}
                 for pid, tokens in llm_registry.max_context_tokens().items()}
    return {"providers": providers, "warn_percent": config.CONTEXT_WARN_PERCENT}


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "service": "DeepAssist",
        "version": __version__,
        "sdk_version": getattr(app.state, "sdk_version", ""),
        "cli": getattr(app.state, "cli", {}),
        "model": config.DEEPASSIST_MODEL,
        "anthropic_base_url": config.ANTHROPIC_BASE_URL,
        "auth_mode": config.AUTH_MODE,
        "context_window": _context_window_health(),
        "ws_ping_interval": config.WS_PING_INTERVAL,
        "ws_ping_timeout": config.WS_PING_TIMEOUT,
        "load": app.state.load.snapshot(),
        "spawn_gate": app.state.spawn_gate.snapshot(),
        "mcp_log_reclaim": app.state.log_reclaimer.snapshot(),
        "instance_ready": app.state.startup_ready.is_set(),
        "skills": app.state.skill_catalog.health(),
    }


# ── 클라이언트 vsix 배포 (확장 자동 업데이트) ─────────────────────────────────
# 폐쇄망이라 마켓플레이스가 없고, 확장은 이미 이 서버에 붙어 있다. 배포 채널을 서버 자신으로
# 두면 주소 노브(GTAS_SERVER_URL) 하나를 그대로 재사용할 수 있다 — ADR-0008.
# ⚠ 파일 IO는 to_thread로 offload한다(다중 클라 · 단일 이벤트 루프).

@app.get("/api/client/latest")
async def client_latest():
    """최신 확장 빌드의 매니페스트. 배포본이 없으면 404(정상 상태 — 아직 안 올린 것)."""
    manifest = await asyncio.to_thread(client_dist.read_manifest, config.CLIENT_DIST_DIR)
    if not manifest:
        raise HTTPException(status_code=404, detail="배포된 클라이언트 빌드가 없습니다")
    return client_dist.update_payload(manifest)


@app.get("/api/client/download")
async def client_download():
    """최신 vsix 바이트. 응답 조립을 FileResponse에 맡겨 루프를 막지 않는다."""
    manifest = await asyncio.to_thread(client_dist.read_manifest, config.CLIENT_DIST_DIR)
    if not manifest:
        raise HTTPException(status_code=404, detail="배포된 클라이언트 빌드가 없습니다")
    return FileResponse(
        client_dist.vsix_path(config.CLIENT_DIST_DIR, manifest),
        media_type="application/octet-stream",
        filename=manifest["filename"],
    )


def main() -> None:
    import uvicorn
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL, logging.WARNING),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    logging.getLogger("deepassist.ws.access").setLevel(logging.INFO)
    uvicorn.run(
        app,
        host=config.DEEPASSIST_HOST,
        port=config.DEEPASSIST_PORT,
        ws_ping_interval=config.WS_PING_INTERVAL or None,
        ws_ping_timeout=config.WS_PING_TIMEOUT or None,
        ws_max_size=config.WS_MAX_SIZE,
    )


if __name__ == "__main__":
    main()
