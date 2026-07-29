"""환경변수 기반 서버 설정 (SSOT).

start.sh가 .env를 셸 환경으로 로드하지만, 직접 실행(`python -m deepassist.main`)도
지원하도록 여기서도 .env를 로드한다.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:  # dotenv 미설치여도 셸 환경변수로 동작
    pass


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


# ── 포트/호스트 ──
DEEPASSIST_HOST = os.getenv("DEEPASSIST_HOST", "0.0.0.0")
DEEPASSIST_PORT = int(os.getenv("DEEPASSIST_PORT", "8000"))
# vLLM은 외부에서 서빙 중. 모델명은 /v1/models로 읽어 사용(dev_agent_client 방식).
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8080").rstrip("/")

# ── LLM 프로바이더 기본값 (설정 패널 초기화 — 서버 SSOT) ──
# session_init으로 클라 설정 패널에 전달되어 "미선택 시 기본 활성 프로바이더"가 된다.
# 사용자가 패널에서 명시적으로 고르면 그 값이 우선(클라 seed 로직 참조).
DEFAULT_PROVIDER = os.getenv("DEEPASSIST_DEFAULT_PROVIDER", "vLLM").strip() or "vLLM"
# OpenAI 백엔드(선택). 클라가 빈값을 보내면 이 .env 값으로 폴백(vLLM URL과 동일 패턴).
# 설정 패널의 초기 채움값으로도 쓰인다(비밀인 KEY 제외 — KEY는 서버측 폴백만).
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "").strip() or "https://api.openai.com/v1"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()

# ── 외부 LiteLLM 연결 (Agent SDK → LiteLLM, Anthropic 포맷) ──
# vLLM·LiteLLM은 이 리포 밖에서 별도 실행. ANTHROPIC_BASE_URL 로 외부 LiteLLM 에 접속.
ANTHROPIC_BASE_URL = os.getenv("ANTHROPIC_BASE_URL", "").strip() or "http://127.0.0.1:4000"
# 외부 LiteLLM의 인증 토큰. master_key 미사용이면 아무 값이나 가능(잘 되는 CLI는 "dummy" 사용).
ANTHROPIC_AUTH_TOKEN = os.getenv("ANTHROPIC_AUTH_TOKEN", "").strip() or "dummy"
# Agent SDK가 요청할 모델명 = 외부 LiteLLM의 model_name 과 반드시 일치해야 한다.
DEEPASSIST_MODEL = os.getenv("DEEPASSIST_MODEL", "deepassist")
# Claude Code는 백그라운드 작업에 small/fast 모델을 별도로 호출한다. 로컬 모델 환경에선
# 이것도 같은 LiteLLM 모델로 지정하지 않으면 기본 Haiku 모델명으로 호출해 실패한다.
SMALL_MODEL = os.getenv("DEEPASSIST_SMALL_MODEL", "").strip() or DEEPASSIST_MODEL
# 로컬/오프라인 모델 환경 필수 — 텔레메트리·자동업데이트·비필수 백그라운드 호출을 끈다.
# 미설정 시 Claude Code가 api.anthropic.com·small모델 등 비필수 요청으로 실패/행. 잘 되는 CLI가 사용.
DISABLE_NONESSENTIAL_TRAFFIC = os.getenv("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")

# ── 에이전트 동작 ──
PERMISSION_MODE = os.getenv("DEEPASSIST_PERMISSION_MODE", "acceptEdits")
APPROVAL_TOOLS = [t.strip() for t in os.getenv("DEEPASSIST_APPROVAL_TOOLS", "").split(",") if t.strip()]
SKILLS = os.getenv("DEEPASSIST_SKILLS", "all").strip()   # "all" | "a,b" | ""
TOOL_TIMEOUT = float(os.getenv("DEEPASSIST_TOOL_TIMEOUT", "300"))
# heartbeat(클라 25s tool_progress)는 위 deadline을 계속 연장한다. 정상 빌드엔 필요하지만,
# 행(hang) 걸린 클라 도구가 heartbeat만 계속 보내면 서버가 무한 대기한다 → 절대 상한으로 차단.
# 이 시간을 넘으면 heartbeat가 와도 강제 타임아웃. 대형 빌드 여유를 위해 기본 30분.
TOOL_MAX_TIMEOUT = float(os.getenv("DEEPASSIST_TOOL_MAX_TIMEOUT", "1800"))
CORS_ORIGINS = [o.strip() for o in os.getenv("DEEPASSIST_CORS_ORIGINS", "*").split(",")]
# 문제 진단 시 DEBUG로 올리면 SDK 메시지 타입·상세 로그가 노출된다.
LOG_LEVEL = os.getenv("DEEPASSIST_LOG_LEVEL", "INFO").upper()
# 위임 브리지 왕복 진단 로그. 켜면 request 진입·tool_result 수신을 INFO로 노출(왕복 추적),
# 끄면 debug로 낮춰 볼륨을 억제한다(위임 호출마다 1줄이라 폴더 리뷰 시 과다). 기본 off.
# 전체 DEBUG(LOG_LEVEL) 없이도 브리지 경로만 관측하고 싶을 때 사용.
BRIDGE_DIAG = _bool("DEEPASSIST_BRIDGE_DIAG", False)
# Agent SDK 서브프로세스의 작업 디렉토리(서버측). session.workspace(클라 경로)를 쓰면
# SDK가 'Working directory does not exist'로 실패한다(멀티 OS 불변식). 빈 서버 디렉토리 사용.
AGENT_CWD = os.path.expanduser(os.getenv("DEEPASSIST_AGENT_CWD", "~/.deepassist/agent"))
# Claude Code(SDK)의 설정/기록 디렉토리. **우리가 만든 변수가 아니라 SDK가 읽는 것**이라
# 이름을 그대로 쓴다(env로 주면 서브프로세스도 같은 값을 본다). 대화 트랜스크립트가
# <여기>/projects/<cwd 슬러그>/<세션id>.jsonl 로 쌓이며, 연결 종료 시 회수 대상이다.
CLAUDE_CONFIG_DIR = os.path.expanduser(os.getenv("CLAUDE_CONFIG_DIR", "~/.claude"))

# 외부 MCP 서버 (.env로 등록). JSON dict:
#   stdio : {"name": {"command": "python", "args": ["path/to/server.py"]}}
#   http  : {"name": {"type": "http", "url": "https://..."}}
# Agent SDK의 mcp_servers 옵션에 그대로 병합된다.
try:
    MCP_SERVERS = json.loads(os.getenv("DEEPASSIST_MCP_SERVERS", "").strip() or "{}")
    if not isinstance(MCP_SERVERS, dict):
        MCP_SERVERS = {}
except Exception:  # noqa: BLE001 — 잘못된 JSON이어도 서버는 떠야 함
    MCP_SERVERS = {}

# ── 도구 분류 (§5) — 단일 출처: tools/registry.py ──
# 도구 이름·클라이언트명·비활성 내장은 모두 레지스트리에서 파생한다(과거엔 4곳에 흩어져
# 드리프트했다). 도구 추가/변경은 tools/registry.py 한 곳만 고친다. registry는 SDK를 import
# 하지 않으므로 여기서 안전하게 가져올 수 있다(config는 SDK 미설치에도 import되어야 함).
from .tools import registry as _registry   # noqa: E402

# 클라 위임 도구: 모델에는 mcp__deepassist__<name> 으로 노출. 서버 FS 오염을 막기
# 위해 SDK 내장 동종 도구(DISABLED_BUILTINS)는 disallowed_tools로 제거한다.
DELEGATED_TOOLS = _registry.DELEGATED_NAMES
DISABLED_BUILTINS = _registry.DISABLED_BUILTINS

# ── 서브에이전트(Agent/Task) 허용 여부 — 기본 OFF ──
# SDK의 Agent 도구는 **기본이 백그라운드 스폰**이라, ToolResult로 검토 결과가 아니라
# "started in background" ack(0.0s, 성공)를 즉시 돌려준다. 모델은 그 ack만 보고
# "결과가 모이는 대로 정리하겠다"는 예고문으로 턴을 끝낸다 — 그리고 DeepAssist에는
# 턴을 넘겨 그 결과를 받을 수단이 없다(연결 단위 Session, 연결 간 resume 없음).
# 즉 **백그라운드 스폰은 이 아키텍처와 근본적으로 맞지 않는다.** 프롬프트로 동기 실행을
# 요구해 봤지만(2026-07-29 P0-A) 실사용에서 지켜지지 않았다.
# → 기본적으로 끈다. 모델은 메인 루프에서 위임 도구로 직접 작업한다(실측: 한 턴에 47회 정상 수행).
# 서브에이전트를 실험할 때만 1로 켠다.
ALLOW_SUBAGENTS = _bool("DEEPASSIST_ALLOW_SUBAGENTS", False)
# 위임 시 tool_request.tool_name 으로 보낼 클라이언트측 도구명 매핑.
# ⚠ 검증(§11): 재사용하는 VSCode tool-executor가 기대하는 이름과 일치해야 한다.
CLIENT_TOOL_NAME = _registry.CLIENT_TOOL_NAME
# 서버직접 지식(RAG) 도구 이름 — orchestrator allow 목록이 참조(과거 하드코딩 튜플 제거).
KNOWLEDGE_TOOL_NAMES = _registry.KNOWLEDGE_TOOL_NAMES


def skills_option():
    """SKILLS 문자열을 Agent SDK skills 옵션 형태로 변환."""
    if not SKILLS:
        return []
    if SKILLS == "all":
        return "all"
    return [s.strip() for s in SKILLS.split(",") if s.strip()]


def llm_providers() -> list[dict]:
    """설정 패널(클라 webview)에 보낼 프로바이더 메타 — 서버 .env 기반 SSOT.

    default_url/default_model은 UI 초기 채움값이다(사용자 입력이 항상 우선).
    비밀값인 API Key는 여기 담지 않는다 — OpenAI Key는 서버측(llm.py)에서만
    .env로 폴백한다(비밀을 webview로 내보내지 않음). session_init.config.providers로 전달.
    """
    return [
        {"id": "vLLM", "visible": True, "enabled": True,
         "default_url": VLLM_BASE_URL, "default_model": ""},
        {"id": "OpenAI", "visible": True, "enabled": True,
         "default_url": OPENAI_BASE_URL, "default_model": OPENAI_MODEL},
    ]
