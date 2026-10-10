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

from . import __version__, client_dist, config, transcript_restore
from .subagent import installed_sdk_version, sdk_version_warning
from .serverload import ServerLoad
from .ws.access_log import RepeatSuppressor
from .ws.handler import WSHandler
from .ws.registry import SessionRegistry
from .ws.session import prune_agent_cwd

logger = logging.getLogger(__name__)

# Agent SDK 서브프로세스가 프로세스 환경도 참조할 수 있으므로 fallback 주입.
# ⚠ **권위 있는 값은 여기가 아니라 `llm/env.py`의 `build_agent_env()`다** — 실행마다 세션별로
#   조립해 `options.env`로 넘긴다(인증 모드·키 누출 방지 포함). 아래는 그 경로를 타지 않는
#   호출에 대한 안전망일 뿐이므로, 값 규칙을 여기에 복제하지 말 것.
#   특히 byok 모드에서는 build_agent_env가 자식 env에서 ANTHROPIC_AUTH_TOKEN을 **제거**한다
#   (남아 있으면 LiteLLM이 그 토큰으로 인증해 x-litellm-api-key 경로가 무력화된다).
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
        # 최악값을 갱신할 때만 경고 수위를 올린다 — 같은 정체가 매 tick 반복돼도 시끄럽지 않게.
        if lag > worst:
            worst = lag
            logger.warning(
                "이벤트 루프 정체 %.2fs (임계 %.2fs, 최악 갱신) — 이 동안 모든 세션의 "
                "위임 왕복·heartbeat·중지가 멈춘다. 동기 CPU/IO나 무거운 지연 import를 "
                "asyncio.to_thread로 옮길 것.", lag, warn)
        else:
            logger.info("이벤트 루프 정체 %.2fs (임계 %.2fs)", lag, warn)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        f"DeepAssist 시작 (port={config.DEEPASSIST_PORT}, model={config.DEEPASSIST_MODEL}, "
        f"base_url={config.ANTHROPIC_BASE_URL})")
    # 설치된 SDK 버전은 **백그라운드 서브에이전트 완료 경로의 전제**다(`subagent.py` "SDK 버전 전제").
    # 코드가 맞아도 설치본이 0.2.127 미만이면 2026-09-16 증상이 그대로 재발하므로, 기동 때 한 번
    # 남기고 전제 미달이면 WARNING으로 올린다. 값은 app.state에 두어 /api/health가 그대로 돌려준다
    # (SDK를 import하지 않고 배포판 메타데이터만 읽는다 — 미설치여도 부팅은 계속된다).
    app.state.sdk_version = installed_sdk_version()
    sdk_warning = sdk_version_warning(app.state.sdk_version)
    if sdk_warning:
        logger.warning("%s", sdk_warning)
    else:
        logger.info("claude-agent-sdk %s (서브에이전트 완료 알림 경로 전제 충족)", app.state.sdk_version)
    # 이전 실행이 비정상 종료했거나 회수를 보류한 세션 작업 디렉토리 정리.
    # 기동 시점엔 살아있는 세션이 없으므로 남은 것은 전부 잔여물이다(단일 인스턴스 전제).
    prune_agent_cwd()
    # 부하 게이지는 **프로세스 1개당 1개**이고 app.state가 소유한다 — 모듈 수준 가변 상태를
    # 만들지 않기 위함(`deepassist/CLAUDE.md`). WSHandler는 생성자로 받아 쓴다.
    app.state.load = ServerLoad()
    # 접속 로그 반복 억제기도 같은 취급 — 접속을 가로질러 세므로 세션에 둘 수 없다.
    app.state.access_log = RepeatSuppressor()
    # 세션 id의 소유 연결 — 복원이 옛 연결을 퇴거하고 정리를 기다리는 근거(세션 기록 설계 D6).
    app.state.registry = SessionRegistry()
    # 비정상 종료로 남은 세션 기록·복원 임시 파일 정리(설계 O5). 복원이 켜진 배포에서만 —
    # 같은 AGENT_CWD를 쓰는 인스턴스는 하나라는 전제를 .env.sample에 적었다. SDK import가 있어 스레드에서.
    app.state.instance_lock = None
    restore_on = config.TRANSCRIPT_SYNC and config.TRANSCRIPT_RESTORE
    if restore_on and not transcript_restore.restore_available():
        # 켰는데 SDK가 하한 미만이면 광고하지 않는다 — 운영자가 왜 안 되는지 알 수 있게 남긴다.
        logger.warning("DEEPASSIST_TRANSCRIPT_RESTORE=1이지만 claude-agent-sdk가 %s 미만이라 복원을 "
                       "광고하지 않는다(설치본 %s) — requirements.txt 하한으로 올릴 것",
                       ".".join(map(str, transcript_restore._SDK_MIN_FOR_RESTORE)),
                       installed_sdk_version() or "없음")
    elif restore_on:
        # 기동 정리는 이 디렉토리의 **유일한** 인스턴스일 때만 — 잠금을 못 얻으면 다른 인스턴스의 살아
        # 있는 세션 기록을 지울 수 있다(2026-10-10 검증). 정리를 건너뛸 뿐 복원은 그대로 동작한다.
        try:
            app.state.instance_lock = await asyncio.to_thread(transcript_restore.acquire_instance_lock)
            if app.state.instance_lock is None:
                logger.warning("같은 AGENT_CWD를 쓰는 다른 DeepAssist 인스턴스가 잠금을 쥐고 있어 기동 시 "
                               "세션 기록 정리를 건너뛴다 — 인스턴스마다 DEEPASSIST_AGENT_CWD를 따로 둘 것")
            else:
                # 잠금을 쥐었다 = 이 디렉토리의 유일한 인스턴스다 — 남은 파일은 모두 죽은 이전 인스턴스의 것이다.
                # 나이 조건(다른 인스턴스의 막 생긴 파일 보호)이 필요 없다. 두면 재시작 직전 턴 도중이던 세션의
                # 파일이 남아, 몇 초 뒤 재접속한 클라의 복원이 `exists`로 실패했다(2026-10-11 검증).
                await asyncio.to_thread(transcript_restore.sweep_orphans, 0)
        except Exception:  # noqa: BLE001 — 정리는 부가 기능이다. 기동을 막지 않는다
            logger.exception("기동 시 세션 기록 정리 실패")
    asyncio.get_running_loop().set_exception_handler(_loop_exception_handler)
    lag_task: asyncio.Task | None = None
    if config.LOOP_LAG_INTERVAL > 0 and config.LOOP_LAG_WARN > 0:
        lag_task = asyncio.create_task(
            _loop_lag_monitor(config.LOOP_LAG_INTERVAL, config.LOOP_LAG_WARN))
    try:
        yield
    finally:
        # ⚠ 감시 태스크가 종료를 막지 않게 확실히 회수한다 — 방치하면 GC가 트레이스백을 뱉는다.
        if lag_task is not None:
            lag_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await lag_task
        if app.state.instance_lock is not None:      # 프로세스 종료로도 풀리지만 명시적으로 놓는다
            with contextlib.suppress(OSError):
                app.state.instance_lock.close()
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
                    websocket.app.state.access_log, websocket.app.state.registry).handle()


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "service": "DeepAssist",
        "version": __version__,
        # 설치 SDK 버전 — 서브에이전트 완료 알림 경로의 전제(0.2.127+)를 서버에 붙지 않고 확인한다.
        # 미설치면 빈 문자열. ⚠ 필드 추가만(구버전 클라는 모르는 필드를 무시한다).
        "sdk_version": getattr(app.state, "sdk_version", ""),
        "model": config.DEEPASSIST_MODEL,
        "anthropic_base_url": config.ANTHROPIC_BASE_URL,
        # 인증 모드는 진단에 유용하다(어느 경로로 나가는지). ⚠ 키 자체는 절대 노출하지 말 것.
        "auth_mode": config.AUTH_MODE,
        # 끊김 진단용 — 어느 keepalive 계층이 무슨 값으로 도는지 서버에 붙지 않고도 확인한다.
        "ws_ping_interval": config.WS_PING_INTERVAL,
        "ws_ping_timeout": config.WS_PING_TIMEOUT,
        # 부하 — 위 값들이 **설정**이라면 이쪽은 **실측**이다. 워크스테이션 1대에 모든
        # 사용자가 타므로 "몇 명까지 초대해도 되는가"의 근거가 여기서 나온다.
        # ⚠ 재기동하면 0으로 돌아간다. 영속 통계는 auth-and-analytics.md 티어 1 소관.
        "load": app.state.load.snapshot(),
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
        # ⚠ 폴백은 config의 기본값과 같아야 한다 — 오타(`WARN` 등)로 여기 떨어졌을 때
        #   의도보다 시끄러워지면 "기본이 WARNING"이라는 문서가 거짓말이 된다.
        level=getattr(logging, config.LOG_LEVEL, logging.WARNING),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    # 접속 한 줄(누가 붙었나)만 기본 레벨과 무관하게 보이게 한다.
    # ⚠ 이 한 줄이 없으면 **아무것도 안 보인다**: 기본 LOG_LEVEL이 WARNING이라 `deepassist.*`의
    #   INFO는 억제되는데, uvicorn은 자기 log_config로 INFO를 켜 두기 때문에 `connection open`만
    #   보인다. 전체를 INFO로 올리지 않는 이유는 그러면 진짜 경고가 묻히기 때문이다
    #   (`ws/handler.py`의 `_log_client_version` 주석과 같은 판단).
    # ⚠ 접속 로그를 끄고 싶으면 이 레벨을 올리는 것이 아니라 클라가 헤더를 안 보내게 해야 한다
    #   (`.env`의 `GTAS_DIRECTORY_URL`을 비우면 이름·부서 없이 사번만 남는다).
    logging.getLogger("deepassist.ws.access").setLevel(logging.INFO)
    # ⚠ ws_ping_* 를 **명시**한다. uvicorn 기본값(20s/20s)은 코드 어디에도 보이지 않아,
    #   "턴 중간에 끊긴다"의 원인이 이 계층인지 아무도 의심하지 못했다(config 주석 참조).
    #   0이면 None으로 넘겨 해당 계층을 끈다(진단 전용).
    uvicorn.run(
        app,
        host=config.DEEPASSIST_HOST,
        port=config.DEEPASSIST_PORT,
        ws_ping_interval=config.WS_PING_INTERVAL or None,
        ws_ping_timeout=config.WS_PING_TIMEOUT or None,
        # 수신 프레임 상한 — 프레임워크 기본값(16MB)을 명시만 한다(세션 기록 동기화 설계 §07).
        ws_max_size=config.WS_MAX_SIZE,
    )


if __name__ == "__main__":
    main()
