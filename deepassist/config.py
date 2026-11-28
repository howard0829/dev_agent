"""환경변수 기반 서버 설정 (SSOT).

start.sh가 .env를 셸 환경으로 로드하지만, 직접 실행(`python -m deepassist.main`)도
지원하도록 여기서도 .env를 로드한다.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:  # dotenv 미설치여도 셸 환경변수로 동작
    pass


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _positive_int(name: str, default: int) -> int:
    """양의 정수 노브. **비었거나 숫자가 아니거나 1 미만이면 기본값**으로 떨어진다.

    `os.getenv(name, default)`의 default는 변수가 *없을 때만* 쓰인다 — `start.sh`가 `.env`를
    `source`하면 `KEY=`는 빈 문자열로 존재하고 `int("")`가 부팅을 깨뜨린다
    (`tests/test_config_blank_env.py`의 전례).
    """
    raw = (os.getenv(name) or "").strip()
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value >= 1 else default


def _nonneg_float(name: str, default: float) -> float:
    """0 이상의 실수 노브. 비었거나 숫자가 아니거나 음수면 기본값(`_positive_int`와 같은 이유)."""
    raw = (os.getenv(name) or "").strip()
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value >= 0 else default


def _context_tokens(name: str) -> int:
    """컨텍스트 창 노브(토큰). **비면 0(주입 안 함)** · 양의 정수가 아니면 ERROR 한 줄 + 0.

    `_positive_int`를 쓰지 않는 이유: 그 함수는 빈 값과 오류를 모두 기본값으로 덮는다. 이 노브는 둘을 갈라야 한다 —
    빈 값은 "CLI 기본(200k 가정) 그대로"라는 선언이고, 틀린 값은 운영자가 알아야 할 오설정이다. 범위를 조용히 보정하지
    않는다: 보정된 값이 실제 서빙 길이보다 크면 압축 전에 업스트림 400이 난다(설계 `docs/design/context-window.html` D4 · D6).
    """
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return 0
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        logging.getLogger(__name__).error(
            "%s=%r 는 양의 정수가 아니다 — 컨텍스트 창을 주입하지 않는다(CLI 기본 200k 가정으로 돈다). "
            "vLLM --max-model-len과 같은 토큰 수를 적을 것", name, raw)
        return 0
    return value


def _percent(name: str, default: int) -> int:
    """0~100의 정수 노브. 비면 기본값 · 범위 밖이거나 숫자가 아니면 ERROR 한 줄 + 기본값. 0은 "끔"으로 유효하다."""
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if not 0 <= value <= 100:
        logging.getLogger(__name__).error("%s=%r 는 0~100의 정수가 아니다 — 기본값 %d로 진행한다", name, raw, default)
        return default
    return value


def _model_list(name: str) -> list[str]:
    """모델 목록 노브 → 순서를 지킨 문자열 리스트. 비었으면 빈 리스트.

    받는 형태(모두 같은 결과): `["a", "b"]` · `["a", "b",]`(뒤 콤마) · `a, b`.

    ⚠ **`.env`에는 값 전체를 홑따옴표로 감싸 적을 것** — `start.sh`가 `source ./.env`로
      **셸에 실행시키기 때문**에 따옴표 없는 공백은 단어 분리를 일으켜 값이 잘린다
      (2026-08-21 실측: 변수가 아예 비어 드롭다운이 사라졌다 —
      `memory/trouble_shootings/core-infra.md`). 셸도 dotenv도 바깥 따옴표를 벗기지만,
      **어느 로더를 지나왔든 같은 결과가 되도록** 여기서도 한 겹 벗긴다.

    ⚠ **`json.loads`를 쓰지 않는 이유** — 뒤 콤마 하나(사람이 흔히 적는다)에 예외가 나고,
      그 자리에서 빈 리스트로 떨어지면 **드롭다운이 조용히 사라진다.** 설정을 조용히
      무시하는 대신 관대하게 읽는다. 대괄호·따옴표는 장식으로 보고 벗긴다.
    """
    raw = os.getenv(name, "").strip()
    if not raw:
        return []
    for quote in ("'", '"'):
        if len(raw) >= 2 and raw.startswith(quote) and raw.endswith(quote):
            raw = raw[1:-1].strip()
            break
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    out: list[str] = []
    for item in raw.split(","):
        model = item.strip().strip('"').strip("'").strip()
        if model and model not in out:
            out.append(model)
    return out


# ── 포트/호스트 ──
DEEPASSIST_HOST = os.getenv("DEEPASSIST_HOST", "0.0.0.0")
DEEPASSIST_PORT = int(os.getenv("DEEPASSIST_PORT", "8000"))

# ── WebSocket keepalive (uvicorn) ──
# ⚠ **기본값에 의존하지 말 것.** uvicorn은 websockets 백엔드에서 20초마다 **프로토콜 PING**을
#   보내고 PONG이 `ws_ping_timeout`(uvicorn 기본 20초) 안에 오지 않으면 **스스로 연결을 끊는다.**
#   이 계층은 클라의 앱 레벨 ping(`ws-client.ts`)과 완전히 별개이고 훨씬 촘촘해서, 프록시 지연이나
#   클라 확장 호스트의 이벤트 루프 정체가 조금만 겹쳐도 **턴 중간에 연결이 죽는다**
#   (2026-08-27 사내 HCP 환경 사고 — 로컬에서는 왕복이 즉시라 드러나지 않았다).
#   기본값이 코드에 보이지 않으면 아무도 이 계층을 의심하지 못하므로 여기서 명시한다.
#   PONG 응답 유예는 기본 60초로 넉넉히 둔다 — half-open은 어차피 이 계층이 아니라
#   클라 liveness 검사와 도구 deadline이 걸러낸다.
#   0이면 해당 계층을 끈다(**진단 전용** — 상시 사용하면 끊긴 소켓이 서버에 남는다).
#   ⚠ 음수는 0으로 접는다 — websockets의 keepalive는 `await asyncio.sleep(interval)`이라
#     음수를 주면 **즉시 깨어나는 바쁜 루프**가 되어 서버를 통째로 잡아먹는다. 오타 하나로
#     그렇게 되는 노브를 남겨 두지 않는다.
WS_PING_INTERVAL = max(0.0, float(os.getenv("DEEPASSIST_WS_PING_INTERVAL", "20")))
WS_PING_TIMEOUT = max(0.0, float(os.getenv("DEEPASSIST_WS_PING_TIMEOUT", "60")))

# ── 이벤트 루프 정체 감시 ──
# 단일 프로세스·단일 루프에 여러 사용자 세션이 함께 탄다(리포 불변식). 루프가 막히면 내 세션이
# 아니라 **모든 세션**의 위임 왕복·heartbeat·중지가 함께 멈추고, 우버콘 PONG 처리까지 밀려
# 연결이 끊긴다. "막혔는가"는 추측이 아니라 실측으로만 알 수 있어 여기에 계측을 둔다.
# 0이면 감시를 끈다.
# ⚠ 여기도 음수는 0으로 접는다 — 감시 루프가 `sleep(interval)`이라 같은 바쁜 루프가 된다.
LOOP_LAG_INTERVAL = max(0.0, float(os.getenv("DEEPASSIST_LOOP_LAG_INTERVAL", "1")))
LOOP_LAG_WARN = max(0.0, float(os.getenv("DEEPASSIST_LOOP_LAG_WARN", "1.0")))
# vLLM은 외부에서 서빙 중. 모델명은 /v1/models로 읽어 사용(dev_agent_client 방식).
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8080").rstrip("/")
# vLLM 선택 시 설정 패널이 **드롭다운으로 보여줄 모델 목록**. 예: VLLM_MODELS=["<model_name>"]
# 비우면 종전대로 텍스트 입력이 뜬다(목록이 UI를 만드는 유일한 근거 — 별도 스위치 없음).
# ⚠ 이름은 LiteLLM `model_name` 네임스페이스다(ADR-0004) — vLLM이 서빙하는 id가 아니다.
VLLM_MODELS = _model_list("VLLM_MODELS")

# ── LLM 프로바이더 기본값 (설정 패널 초기화 — 서버 SSOT) ──
# session_init으로 클라 설정 패널에 전달되어 "미선택 시 기본 활성 프로바이더"가 된다.
# 사용자가 패널에서 명시적으로 고르면 그 값이 우선(클라 seed 로직 참조).
DEFAULT_PROVIDER = os.getenv("DEEPASSIST_DEFAULT_PROVIDER", "OpenAI").strip() or "OpenAI"
# OpenAI 백엔드. 클라가 빈값을 보내면 이 .env 값으로 폴백하고, 설정 패널 초기 채움값이 된다.
# ⚠ 미설정 시 **빈 문자열을 그대로 유지**한다 — 하드코딩 기본값을 두면 ".env가 비면 UI도
#   빈칸"이 성립하지 않는다. 권장값은 코드가 아니라 .env.sample에 적어 둔다.
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "").strip()
# 단일 모델 노브(구형). 아래 목록이 비었을 때만 쓰인다 — 목록이 있으면 그 첫 항목이 기본이다.
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "").strip()
# OpenAI 선택 시 설정 패널이 **드롭다운으로 보여줄 모델 목록**. 예: OPENAI_MODELS=["<model_name>", ...]
# 목록의 **첫 항목이 기본 모델**이 된다(= `default_model`). 비우면 OPENAI_MODEL 한 값으로
# 종전처럼 텍스트 입력이 뜬다. 파생 규칙은 `llm/providers.py`의 `env_models()` 한 곳.
OPENAI_MODELS = _model_list("OPENAI_MODELS")
# ⚠ 비밀이지만 설정 패널 초기값으로 webview에 전달된다(llm/base.py `ui_meta`).
#   **다중 사용자 서버에서는 반드시 비워 둘 것.** 채워 두면 접속한 모든 클라이언트에 소유자
#   키가 내려가고, 아무도 바꾸지 않으면 전원이 소유자 예산을 소진한다. 단독 개발 환경의
#   편의 기능으로만 쓴다 → README "LLM 프로바이더 · 키 운영".
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()

# ── 외부 LiteLLM 연결 (Agent SDK → LiteLLM, Anthropic 포맷) ──
# vLLM·LiteLLM은 이 리포 밖에서 별도 실행. ANTHROPIC_BASE_URL 로 외부 LiteLLM 에 접속.
ANTHROPIC_BASE_URL = os.getenv("ANTHROPIC_BASE_URL", "").strip() or "http://127.0.0.1:4000"
# 외부 LiteLLM의 인증 토큰. master_key 미사용이면 아무 값이나 가능(잘 되는 CLI는 "dummy" 사용).
ANTHROPIC_AUTH_TOKEN = os.getenv("ANTHROPIC_AUTH_TOKEN", "").strip() or "dummy"
# LiteLLM **프록시 인증** 키 — 위 토큰의 새 이름. 인증 모드(byok = Bring Your Own Key,
# 사용자가 가져온 자기 벤더 키로 실행)에서는 이 값이
# Authorization이 아니라 x-litellm-api-key 헤더로 나가므로, 이름을 목적에 맞게 바꿨다.
# 구 ANTHROPIC_AUTH_TOKEN도 계속 받아들인다(기존 배포 호환).
# ⚠ 소비자가 둘이다 — LLM 실행(`llm/env.py` `build_agent_env`)과 **문서 RAG의 임베딩·리랭커 폴백**
#   (`tools/knowledge.py` `_rag_api_key`, ADR-0016 — 설정 패널 키가 있으면 그 키, 없으면 이 값).
#   ⚠ 비어 있으면 "dummy"가 된다 — 게이트웨이가 키를 검사하면 "키 누락"이 아니라 임베딩 401로 나타난다.
LITELLM_PROXY_KEY = os.getenv("DEEPASSIST_LITELLM_KEY", "").strip() or ANTHROPIC_AUTH_TOKEN


def _auth_mode() -> str:
    """인증 모드 검증 — 잘못된 값은 조용히 넘기지 않고 경고 후 기본 모드로 떨어뜨린다.

    ⚠ 기본값은 **byok**다(2026-08-02 전환). LiteLLM
      `forward_llm_provider_auth_headers: true`(v1.82+)가 전제이므로, 그 설정이 없는
      LiteLLM에 붙으면 업스트림 인증이 실패한다 — 그때는 `.env`에 `legacy`를 명시해
      되돌린다(docs/adr/0002-byok-auth-split.html §검증 ②).
    """
    from .llm.env import AUTH_MODE_DEFAULT, AUTH_MODES
    raw = os.getenv("DEEPASSIST_AUTH_MODE", AUTH_MODE_DEFAULT).strip().lower()
    if raw not in AUTH_MODES:
        logging.getLogger(__name__).warning(
            "DEEPASSIST_AUTH_MODE=%r 는 알 수 없는 값이다 — %s 로 진행한다 (가능: %s)",
            raw, AUTH_MODE_DEFAULT, ", ".join(AUTH_MODES))
        return AUTH_MODE_DEFAULT
    return raw


AUTH_MODE = _auth_mode()
# Agent SDK가 요청할 모델명 = 외부 LiteLLM의 model_name 과 반드시 일치해야 한다.
# ⚠ **하드코딩 기본값을 두지 않는다 — 비면 빈 문자열이 그대로 실행까지 간다.**
#   예전엔 특정 배포의 모델명이 기본값으로 박혀 있었다. 그 이름을 서빙하지
#   않는 LiteLLM에 붙으면 "설정한 적 없는 모델"로 404가 나는데, 어디서 온 이름인지 알 수
#   없어 원인 추적이 `.env`가 아니라 소스 코드까지 내려가야 했다. 빈 값은 빈 값으로 두는
#   편이 **오설정이 즉시 드러나서** 낫다(`OPENAI_*`가 이미 같은 규칙이다).
#   비어 있을 때 실제로 무슨 일이 일어나는지는 `orchestrator._resolve_target` 참조.
DEEPASSIST_MODEL = os.getenv("DEEPASSIST_MODEL", "").strip()
# Claude Code는 백그라운드 작업에 small/fast 모델을 별도로 호출한다. 로컬 모델 환경에선
# 이것도 같은 LiteLLM 모델로 지정하지 않으면 기본 Haiku 모델명으로 호출해 실패한다.
SMALL_MODEL = os.getenv("DEEPASSIST_SMALL_MODEL", "").strip() or DEEPASSIST_MODEL
# 로컬/오프라인 모델 환경 필수 — 텔레메트리·자동업데이트·비필수 백그라운드 호출을 끈다.
# 미설정 시 Claude Code가 api.anthropic.com·small모델 등 비필수 요청으로 실패/행. 잘 되는 CLI가 사용.
DISABLE_NONESSENTIAL_TRAFFIC = os.getenv("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")

# ── 컨텍스트 창 (ADR-0009 · docs/design/context-window.html) ──
# 프로바이더가 **실제로 서빙 중인** 컨텍스트 길이(토큰) — vLLM `--max-model-len`과 같은 값. 모델이 지원하는 최대치가 아니다.
# `llm/env.py` `build_agent_env`가 이 턴의 프로바이더 값을 `CLAUDE_CODE_MAX_CONTEXT_TOKENS`로 싣고, CLI는 그 값보다 약 33k
# 앞에서 대화를 자동 압축한다(CLI 2.1.310 실측 — 창 120k → 약 87k · 262,144 → 약 229k). 비우면 주입하지 않는다 = CLI가
# 모르는 모델명에 가정하는 200,000(약 167k에서 압축) 그대로. 프로바이더별로 둔 이유: CLI env는 그 프로세스의 모든 요청에
# 걸리므로 값 하나면 다른 프로바이더 모델에도 같은 창이 간다. 프로바이더와 노브의 짝은 `llm/providers.py`의
# `env_max_context_tokens()`.
# ⚠ 서빙 길이보다 크게 적으면 압축 전에 업스트림 400이 난다. 모델 조회 때 `/v1/models`의 `max_model_len`과 대조해
#   WARNING을 남긴다(`OpenAICompatProvider.list_models`).
# ⚠ 이 값은 잠금해제가 아니라 다이얼이다 — 창을 키우면 압축이 늦어져 매 호출의 입력 토큰과 지연이 는다(다중 사용자
#   서버에서는 남의 세션 응답 시간이다). 줄이려면 서빙 길이보다 작은 값을 적는다(여유폭 노브를 따로 두지 않는다).
VLLM_MAX_CONTEXT_TOKENS = _context_tokens("VLLM_MAX_CONTEXT_TOKENS")
OPENAI_MAX_CONTEXT_TOKENS = _context_tokens("OPENAI_MAX_CONTEXT_TOKENS")
# 메인 대화의 한 요청이 창의 이 비율(%) 이상을 쓰면 채팅에 알린다(턴당 1회, `orchestrator._warn_context_usage`).
# 오류로 끝나기 전에 사용자가 범위를 좁히거나 새 대화로 옮길 수 있게 하는 사전 안내다. 0이면 끈다.
# 기본 85인 이유: CLI는 창 − 약 33k에서 대화를 압축한다(262,144에서 약 87%). 그보다 낮아야 꾸준히 자라는 대화에서 압축
# 앞에 안내가 나간다(2026-11-17 사용자 지시 — 90에서 내렸다). 창이 작으면(131,072 → 약 75%에서 압축) 압축이 먼저다.
# ⚠ 창을 아는 프로바이더(위 노브가 채워진 프로바이더)에서만 동작한다 — 창을 모르면 비율이 거짓이 된다.
CONTEXT_WARN_PERCENT = _percent("DEEPASSIST_CONTEXT_WARN_PERCENT", 85)


def _drop_inherited_context_window() -> None:
    """상속된 `CLAUDE_CODE_MAX_CONTEXT_TOKENS`를 프로세스 환경에서 지운다 — 창의 출처를 위 노브 하나로 둔다.

    SDK는 CLI를 띄울 때 `os.environ`과 `options.env`를 합친다. 그래서 노브가 빈 프로바이더의 턴에서 `build_agent_env`가
    이 키를 넣지 않아도, 부모 셸이나 `.env`에 같은 이름이 있으면 CLI에 그대로 간다(`pop`한 키가 부모 환경으로 되살아난
    2026-10-11 전례와 같은 경로). 그 값은 프로바이더를 가리지 않으므로 다른 프로바이더 모델에도 같은 창이 걸린다.
    `_pin_claude_config_dir`와 같은 이유로 import 시점에 한 번 지운다.
    """
    from .llm.env import CONTEXT_WINDOW_ENV
    stale = os.environ.pop(CONTEXT_WINDOW_ENV, None)
    if stale is not None:
        logging.getLogger(__name__).warning(
            "상속된 %s=%r 를 무시한다 — 컨텍스트 창은 프로바이더별 노브(VLLM_MAX_CONTEXT_TOKENS · "
            "OPENAI_MAX_CONTEXT_TOKENS)로만 정한다", CONTEXT_WINDOW_ENV, stale)


_drop_inherited_context_window()

# ── 에이전트 동작 ──
PERMISSION_MODE = os.getenv("DEEPASSIST_PERMISSION_MODE", "acceptEdits")
APPROVAL_TOOLS = [t.strip() for t in os.getenv("DEEPASSIST_APPROVAL_TOOLS", "").split(",") if t.strip()]
SKILLS = os.getenv("DEEPASSIST_SKILLS", "all").strip()   # "all" | "a,b" | ""
# 운영자 기본 스킬 폴더(플러그인 레이아웃: .claude-plugin/plugin.json + skills/<이름>/SKILL.md).
# 스킬 턴에만 SDK `plugins`로 넘긴다(설계 skills-ui.html D2) — 스킬을 고르지 않은 턴의 옵션은 바뀌지 않는다.
# 카탈로그·점검은 deepassist/skills.py가 SSOT. 출고 폴더(리포 skills/)에는 karpathy-guidelines 1개가 있다(리포 밖 경로를 쓰면 실리지 않는다).
# ⚠ 빈 값도 "미설정"으로 다룬다(start.sh가 빈 줄도 export한다 — CLIENT_DIST_DIR과 같은 관용구). 기본 스킬을
#   없애려면 폴더의 스킬을 지운다. 바꾸면 재기동(경로는 기동 시 정해진다 — 폴더 안의 변경은 접속마다 반영).
SKILLS_DIR = os.path.expanduser(
    os.getenv("DEEPASSIST_SKILLS_DIR", "").strip()
    or str(Path(__file__).resolve().parent.parent / "skills"))
TOOL_TIMEOUT = float(os.getenv("DEEPASSIST_TOOL_TIMEOUT", "300"))
# heartbeat(클라 25s tool_progress)는 위 deadline을 계속 연장한다. 정상 빌드엔 필요하지만,
# 행(hang) 걸린 클라 도구가 heartbeat만 계속 보내면 서버가 무한 대기한다 → 절대 상한으로 차단.
# 이 시간을 넘으면 heartbeat가 와도 강제 타임아웃. 대형 빌드 여유를 위해 기본 30분.
TOOL_MAX_TIMEOUT = float(os.getenv("DEEPASSIST_TOOL_MAX_TIMEOUT", "1800"))

# ── SDK stdout 프레임 상한 · 스트림 파손 관측 (2026-09-03 사고) ──
# SDK는 CLI 서브프로세스의 stdout NDJSON을 누적해 파싱하고, 누적분이 상한을 넘으면
# **리더 태스크가 죽는다 — 재동기화가 없어 그 턴의 스트림 전체가 끝난다**
# (`claude_agent_sdk/_internal/transport/subprocess_cli.py`의 `_DEFAULT_MAX_BUFFER_SIZE`, 1MB).
# 실제로 대규모 코드 리뷰 도중 여기에 걸려 턴이 통째로 죽었다:
#   `Exception: Failed to decode JSON: JSON message exceeded maximum buffer size of 1048576 bytes…`
#
# ⚠ **이 노브는 완화이지 수정이 아니다.** 남은 근본 원인이 둘이고 어느 쪽인지는 로그로만 갈린다
#   → `docs/observability/sdk-stream-broken.html`
#     ① 프레임 하나가 정말로 크다(도구 출력 · 서브에이전트 결과 · 첨부가 큰 프롬프트)
#     ② 0.1.6x 파서의 누적 desync — 파싱 불가 줄 하나 뒤로 모든 메시지가 한 버퍼에 쌓인다
#   그래서 상한을 올리는 것과 **함께** 출력 크기를 계측한다(아래 TOOL_OUTPUT_WARN_CHARS).
# ⚠ 검증(§11): `ClaudeAgentOptions.max_buffer_size`는 옛 하한(0.1.60)·현 하한(0.2.160,
#   2026-10-05 상향 — `requirements.txt`)·최신(0.2.163) SDK 소스 모두에 존재함을 확인했다. 이름이 사라지면 `_build_options`가 TypeError로 즉시 드러난다
#   (조용히 무시되지 않는다 — dataclass 생성자라 오탈자가 곧바로 터진다).
SDK_MAX_BUFFER_BYTES = max(
    1024 * 1024,        # SDK 기본값 아래로는 내리지 않는다 — 내리면 더 자주 끊긴다
    int(os.getenv("DEEPASSIST_SDK_MAX_BUFFER_BYTES", str(8 * 1024 * 1024))))
# 위임 도구 출력이 이 길이를 넘으면 WARNING으로 남긴다 — "어느 프레임이 상한을 넘겼나"의 단서.
# ⚠ **자르지 않는다.** 여기서 하는 것은 관측뿐이다(자르기는 별건 — 자르면 모델이 못 본 것을
#   모른 채 답하므로, 자를 때는 잘렸다는 사실을 본문에 함께 실어야 한다).
TOOL_OUTPUT_WARN_CHARS = int(os.getenv("DEEPASSIST_TOOL_OUTPUT_WARN_CHARS", "262144"))
# ── 위임 도구 범위 인자의 **상한** (ADR-0010) ──
# 모델이 범위 인자를 명시했을 때 넘을 수 없는 값이다.
# - `grep`·`glob`은 **기본값이 아니다** — 인자를 생략하면 클라 기본값(grep 200건 · glob 100개
#   노출)이 그대로 걸린다.
# - `read`만 다르다: `READ_MAX_LINES`는 **한 번에 읽는 줄 수 그 자체**다. 생략해도 서버가 이 값을
#   실어 보내므로 기본값이자 상한이다(클라 기본과 같은 500이라 실효 동작은 종전과 같다).
# 상한의 SSOT를 서버에 두는 이유는 bash `timeout`과 같다(`delegated._delegate`): 클라에만 두면
# 두 곳의 상수가 조용히 어긋나고, `read`의 `max_lines`는 **클라측 상한이 아예 없다.**
# ⚠ 올리면 한 번의 도구 결과가 커진다 — 컨텍스트 한도 초과와 SDK stdout 프레임 상한
#   (`SDK_MAX_BUFFER_BYTES`)을 함께 건드린다. 읽는 양을 늘리는 방법은 상한이 아니라 **나눠 읽기**다.
READ_MAX_LINES = _positive_int("DEEPASSIST_READ_MAX_LINES", 500)
GREP_MAX_MATCHES = _positive_int("DEEPASSIST_GREP_MAX_MATCHES", 500)
GLOB_MAX_LIMIT = _positive_int("DEEPASSIST_GLOB_MAX_LIMIT", 1000)
# CLI 서브프로세스 stderr의 마지막 N줄을 세션이 들고 있다가, 턴이 오류로 끝날 때 함께 남긴다.
# 지금까지 CLI stderr는 통째로 버려졌다 — 스트림이 끊긴 턴에서 CLI측 단서가 0줄이었다.
CLI_STDERR_TAIL_LINES = int(os.getenv("DEEPASSIST_CLI_STDERR_TAIL_LINES", "40"))
# 토큰 단위 스트리밍(SDK `include_partial_messages`). 켜면 답변이 타이핑되듯 흐르고
# 도구 사이 무음 구간이 사라진다.
#
# 기본 **on**(2026-08-15, 운영자 결정으로 승격 — 그전까지는 미검증을 이유로 off였다).
#
# 다중 클라 부하는 운영에서 검증됐다(운영자 확인, 2026-11-17 기록). ⚠ 그래도 델타를 켜면 WS 메시지 수가 수십 배로 늘고,
#   이 서버는 단일 프로세스·단일 이벤트 루프에 여러 사용자 세션을 함께 태운다 — 과부하는
#   내 세션이 아니라 **남의 세션**의 위임 왕복·heartbeat·중지를 멈춘다.
#   그래서 켜 두되 **관측과 되돌리기 경로를 함께** 남긴다:
#     · 이상 징후: 위임 도구 타임아웃 증가 · heartbeat 지연 · 중지 버튼 반응 지연
#       (특히 여러 명이 동시에 붙어 있을 때만 나타난다면 이것을 의심할 것)
#     · 1차 완화: STREAM_COALESCE_SEC를 키운다(0.04 → 0.1). 프레임 수가 그만큼 준다.
#     · 되돌리기: DEEPASSIST_STREAM_PARTIAL=0 → 완결 블록 단위 전송으로 즉시 복귀.
#       기능이 사라질 뿐 답변은 그대로 나온다(중복 억제 규칙이 양쪽에서 옳다).
#   실측 방법·기준은 설계안 docs/design/progress-streaming.html §10.
STREAM_PARTIAL = _bool("DEEPASSIST_STREAM_PARTIAL", True)
# 델타 병합 창(초). 토큰 하나마다 WS 프레임을 보내지 않고 이 시간만큼 모아 보낸다.
# 0이면 병합하지 않는다(디버깅용). 메시지 경계·턴 종료에서는 창과 무관하게 flush한다.
STREAM_COALESCE_SEC = float(os.getenv("DEEPASSIST_STREAM_COALESCE_SEC", "0.04"))
# ── 세션 기록(트랜스크립트)의 클라 동기화 ── docs/design/client-owned-transcript.html (Phase 1~4)
# 세션 기록의 보존본을 사용자 PC로 옮긴다. 서버 파일은 지금처럼 연결 종료 시 지워지고(release),
# 클라가 턴 도중·턴 종료마다 늘어난 줄을 받아 둔다.
# 기본 켬(2026-10-11, 운영자 결정 — 설계 §27). 0이면 session_init에 `transcript`가 실리지 않고 서버 동작은 Phase 0
# 이전과 같다(G4) — 끄는 것이 곧 롤백이다(재시작 필요). 클라 쪽 변화(재접속 카드·전송 차단)는 남는다.
# ⚠ 운영 실측(설계 §12 S1·S8·S13, S9~S11 운영 재측정)은 켠 채로 관찰한다 — 자동 이어가기도 함께 켜진다.
TRANSCRIPT_SYNC = _bool("DEEPASSIST_TRANSCRIPT_SYNC", True)
# 조각 목표 크기(바이트). 한 줄이 이보다 크면 그 줄 하나가 한 조각이다.
TRANSCRIPT_CHUNK_BYTES = _positive_int("DEEPASSIST_TRANSCRIPT_CHUNK_BYTES", 512 * 1024)
# 한 줄 상한. 넘으면 그 파일의 동기화를 멈춘다(줄을 건너뛰지 않는다 — 기록의 줄은 서로를 가리킨다).
# WS_MAX_SIZE보다 충분히 작아야 한다(JSON 이스케이프로 늘어나는 몫).
TRANSCRIPT_MAX_LINE_BYTES = _positive_int("DEEPASSIST_TRANSCRIPT_MAX_LINE_BYTES", 4 * 1024 * 1024)
# 복원 상한(바이트). Phase 1에서는 commit의 `restorable` 판정에만 쓴다.
TRANSCRIPT_RESTORE_MAX_BYTES = _positive_int("DEEPASSIST_TRANSCRIPT_RESTORE_MAX_BYTES", 32 * 1024 * 1024)
# 복원 상한 안내 기준(%) — 메인 세션 기록이 복원 상한의 이 비율 이상이 되면 턴이 끝날 때 채팅에 한 번 알리고, 상한을 넘으면 한 번 더
# 알린다(`transcript_sync._note_restore_budget`, 2026-11-17 사용자 지시). 0이면 끈다. 이미지 한 장이 기록을 0.4~1.3MB 키운다(실측).
TRANSCRIPT_RESTORE_WARN_PERCENT = _percent("DEEPASSIST_TRANSCRIPT_RESTORE_WARN_PERCENT", 80)
# 조각 하나의 확인응답 대기(초). 넘기면 오프셋을 두고 이번 동기화를 끝낸다 — 다음 동기화가 같은 자리에서.
TRANSCRIPT_ACK_TIMEOUT = _nonneg_float("DEEPASSIST_TRANSCRIPT_ACK_TIMEOUT", 10.0) or 10.0
# 턴 도중 동기화 간격(초, D13). 0이면 턴 종료 때만 보낸다. 실측(S12): CLI는 턴 도중 메시지 단위로 쓴다.
TRANSCRIPT_LIVE_INTERVAL = _nonneg_float("DEEPASSIST_TRANSCRIPT_LIVE_INTERVAL", 5.0)
# 복원(Phase 2) — 재접속한 클라가 올린 보존본으로 서버 파일을 다시 만들고 resume한다.
# 기본 켬(2026-10-11, 설계 §27). SYNC=0이면 의미 없다(클라가 보존본을 갖지 못한다). SDK가 하한(0.2.160) 미만이면
# 광고하지 않는다(`transcript_restore.restore_available`). 켜져 있으면 기동 시 이 AGENT_CWD의 고아 세션 파일을
# 정리한다 — 같은 AGENT_CWD를 쓰는 인스턴스는 하나라는 전제(v1.0.36 이상은 노브와 무관하게 잠금을 쥐고 잠금을 쥔
# 인스턴스만 정리한다 — `transcript_restore.prepare_at_startup`).
TRANSCRIPT_RESTORE = _bool("DEEPASSIST_TRANSCRIPT_RESTORE", True)
# 기동 때 AGENT_CWD 인스턴스 잠금을 다른 인스턴스가 쥐고 있으면 놓을 때까지 기다리는 상한(초). 0이면 기다리지 않는다(종전).
# SIGTERM을 받은 uvicorn은 포트부터 놓고 턴을 정리하므로 새 인스턴스가 옛 인스턴스와 몇 초 겹친다 — 기다리지 않으면
# 정리를 건너뛰고 복원이 옛 인스턴스의 파일에 막혀 exists로 거절됐다(2026-10-26 실측 0/3). 옛 인스턴스의 정리 예산
# (handler._RUN_TASK_CLEANUP_SECONDS 10초) + 회수보다 커야 한다. 기다리는 동안 연결은 받되 session_init을 미룬다.
INSTANCE_LOCK_WAIT = _nonneg_float("DEEPASSIST_INSTANCE_LOCK_WAIT", 30.0)
# 같은 세션 id를 쥔 옛 연결(대개 half-open)을 닫고 정리가 끝나기를 기다리는 상한(초).
# _RUN_TASK_CLEANUP_SECONDS(10) + release 시간보다 커야 한다(설계 §18 L4). 퇴거가 옛 핸들러를 직접 취소하므로
# close 핸드셰이크 대기는 경로에 없다(2026-10-11 실측 — 얼어붙은 클라 0.5초). 실제 SDK aclose는 운영에서 미측정.
TRANSCRIPT_EVICT_TIMEOUT = _nonneg_float("DEEPASSIST_TRANSCRIPT_EVICT_TIMEOUT", 25.0) or 25.0
# 복원 직후 중단된 작업의 자동 이어가기 — 운영자 스위치(설계 D17 ⑤). 0이면 전원이 제안만 받는다.
TRANSCRIPT_AUTO_CONTINUE = _bool("DEEPASSIST_TRANSCRIPT_AUTO_CONTINUE", True)
# WS 수신 프레임 상한(바이트) — uvicorn(websockets) 기본값 16MB를 **명시만** 한다. 동작에 영향을
# 주는 프레임워크 기본값은 코드에 보여야 한다(keepalive 기본값을 못 봐 원인 후보에서 빠졌던 전례).
WS_MAX_SIZE = _positive_int("DEEPASSIST_WS_MAX_SIZE", 16 * 1024 * 1024)


def _fit_restore_frames(chunk: int, max_line: int, ws_max: int) -> tuple[int, int]:
    """복원 조각 프레임이 WS 수신 상한 안에 드는가. 줄은 JSON 문자열로 다시 이스케이프되어 실려 최대 2배가 된다
    (따옴표·역슬래시 — 원시 제어 문자는 복원 검사가 이미 거절한다). 클라의 조각은 `max(조각, 한 줄)`까지 커진다.
    넘으면 uvicorn이 1009로 연결을 닫고, 클라는 그것을 끊김으로 보고 재접속마다 같은 복원을 다시 올려 **끝없이
    반복한다**(2026-10-11 검증). 그래서 둘을 상한에 맞춰 낮추고 크게 알린다 — 조용히 고치지 않는다.
    """
    margin = 64 * 1024
    limit = max(1, (ws_max - margin) // 2)
    if max(chunk, max_line) <= limit:
        return chunk, max_line
    logging.getLogger(__name__).error(
        "세션 기록 조각(%d)·한 줄 상한(%d)이 WS 수신 상한(%d)의 절반을 넘어 복원 프레임이 거절된다 — 둘을 %d로 낮춘다. "
        "DEEPASSIST_TRANSCRIPT_CHUNK_BYTES·MAX_LINE_BYTES 또는 DEEPASSIST_WS_MAX_SIZE를 고칠 것",
        chunk, max_line, ws_max, limit)
    return min(chunk, limit), min(max_line, limit)


TRANSCRIPT_CHUNK_BYTES, TRANSCRIPT_MAX_LINE_BYTES = _fit_restore_frames(
    TRANSCRIPT_CHUNK_BYTES, TRANSCRIPT_MAX_LINE_BYTES, WS_MAX_SIZE)

# ── 이미지 입력 (docs/design/image-input.html) ──
# 이미지를 모델에 넘겨도 되는 모델 목록(LiteLLM `model_name`). `*`는 전체 모델이다. **비면 기능이 꺼진다** — 서버가
# `session_init`에 광고하지 않고, 확장은 종전대로 이미지 파일을 "바이너리"로 거부한다. 형식은 `OPENAI_MODELS`와 같다.
# 모델 단위인 이유(설계 D3): 비전을 못 보는 모델에 이미지가 가면 업스트림이 400을 내고, 이미지가 대화 기록에 남아 그
# 대화의 이후 모든 턴이 같은 오류로 끝난다. 모델은 턴마다 클라 설정으로 바뀌므로 연결 단위 스위치로는 막을 수 없다.
VISION_MODELS = _model_list("DEEPASSIST_VISION_MODELS")
# 확장이 이미지로 돌려줄 수 있는 형식 — CLI가 받는 네 가지(설계 F2). 판별은 클라가 파일 앞부분의 바이트로 한다.
IMAGE_MEDIA_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")
# 붙여넣기 이미지를 webview가 줄일 긴 변(px). CLI가 모델에 넘기기 전에 긴 변을 2000px로 줄이므로(0단계 실측 T2) 그보다 크게
# 보내는 것은 전송 낭비다. 와이어 계약값(`image_limits.max_edge`)이지 노브가 아니다.
IMAGE_MAX_EDGE = 2000
# 확장이 도구 결과의 `output`을 자르는 상한(`deepassist-vscode/src/util/tool-result-cap.ts` `TOOL_RESULT_MAX_BYTES`) — 그 파일과 한 세트다.
CLIENT_OUTPUT_CAP_BYTES = 4 * 1024 * 1024


def _fit_image_bytes(raw: int, ws_max: int) -> int:
    """이미지 원본 상한을 WS 수신 상한 안에 맞춘다. 넘으면 낮추고 ERROR 한 줄 — 조용히 고치지 않는다.

    원본은 base64(4/3배)로 `tool_result` 프레임에 실려 클라 → 서버로 온다. 같은 프레임에는 `output`(확장이 4MiB에서 자른다)과
    JSON 여유분이 함께 실린다. 넘으면 uvicorn이 1009로 연결을 닫고 그 턴이 취소된다(2026-11-17 재현 — 루트 CLAUDE.md
    "도구 결과 크기"). 세션 기록 한 줄 · SDK stdout 상한은 따지지 않는다: CLI가 큰 이미지를 약 0.5MB JPEG로 다시 인코딩하므로
    기록 한 줄은 원본 크기와 무관하게 약 1.4MB에서 멈춘다(0단계 실측 T3 · T9 · 재인코딩 경계 측정).
    """
    limit = max(1, (ws_max - CLIENT_OUTPUT_CAP_BYTES - 256 * 1024) * 3 // 4)
    if raw <= limit:
        return raw
    logging.getLogger(__name__).error(
        "DEEPASSIST_IMAGE_MAX_BYTES(%d)가 WS 수신 상한(%d)에 들지 않는다 — %d로 낮춘다. DEEPASSIST_IMAGE_MAX_BYTES 또는 "
        "DEEPASSIST_WS_MAX_SIZE를 고칠 것", raw, ws_max, limit)
    return limit


# 이미지 원본 바이트 상한. 기본 5MiB — 4K 화면의 스크린샷 PNG(보통 2~6MB)를 받으면서 WS 상한(16MiB)에는 여유를 둔다.
# 확장이 이 값을 넘는 파일은 읽지 않고 이유를 돌려주고, 서버도 같은 값으로 한 번 더 본다.
IMAGE_MAX_BYTES = _fit_image_bytes(_positive_int("DEEPASSIST_IMAGE_MAX_BYTES", 5 * 1024 * 1024), WS_MAX_SIZE)


def image_input_enabled() -> bool:
    """이미지 입력을 광고하는가 — `session_init` 광고와 도구 결과 처리가 같은 판정값을 쓴다."""
    return bool(VISION_MODELS)


def vision_allowed(model: str) -> bool:
    """이 모델에 이미지를 넘겨도 되는가. 목록이 비면 언제나 거짓이다."""
    return bool(VISION_MODELS) and ("*" in VISION_MODELS or (model or "") in VISION_MODELS)


def image_limits() -> dict:
    """`session_init.config.image_limits` — 확장이 읽기 · 붙여넣기에 쓰는 상한."""
    return {"max_bytes": IMAGE_MAX_BYTES, "max_edge": IMAGE_MAX_EDGE, "media_types": list(IMAGE_MEDIA_TYPES)}

# ── 내 스킬(사용자 PC 원본의 세션 사본, 설계 skills-ui.html §06·§09) ──
# 세션 사본 루트. `<root>/<연결 id>/v<n>/`에 클라가 보낸 SKILL.md를 플러그인 레이아웃으로 쓰고 연결이 끝나면 지운다.
# **비면 내 스킬 꺼짐**(기본) — `session_init.config.user_skills=false`. 켜는 것은 운영자의 명시적 선택이다.
# ⚠ 클라 설정 패널의 "내 스킬" 폴더(사용자 PC의 `gtas.skillsDir` — 원본)와 다른 폴더다. 이것은 서버의 임시 사본 자리다.
# ⚠ SKILLS_DIR·AGENT_CWD·HOME·~/.claude·`/`와 같거나 그 조상이면 기동 때 WARNING과 함께 끈다(회수·sweep이
#   그 아래를 지운다 — `skills.user_root_problem`). 꺼진 이유는 `/api/health`의 `skills.user_skills_off_reason`.
SESSION_SKILLS_ROOT = os.path.expanduser(os.getenv("DEEPASSIST_SESSION_SKILLS_ROOT", "").strip())
# 동기화 상한 — 한 스킬의 SKILL.md 크기(UTF-8 바이트)와 개수. 넘는 항목은 거부 사유와 함께 돌려준다(자르지 않는다).
USER_SKILL_MAX_BYTES = _positive_int("DEEPASSIST_USER_SKILL_MAX_BYTES", 64 * 1024)
USER_SKILL_MAX_COUNT = _positive_int("DEEPASSIST_USER_SKILL_MAX_COUNT", 50)


def _fit_user_skill_frame(max_bytes: int, max_count: int, ws_max: int) -> int:
    """`skills_sync` 한 프레임(개수 × 크기 × 이스케이프 2배 + 여유)이 WS 수신 상한 안에 드는가. 넘으면 크기 상한을 낮춘다.

    제어 문자(탭·CR·LF 밖)는 서버·클라 모두 거부하므로 JSON 이스케이프는 최대 2배다(따옴표·역슬래시·줄바꿈).
    넘으면 uvicorn이 1009로 닫고, 클라는 재접속마다 같은 동기화를 다시 보내 **끝없이 반복한다**
    (`_fit_restore_frames`와 같은 교훈). 값은 `session_init.config.user_skill_limits`로 클라에 알린다.
    """
    margin = 64 * 1024
    if max_count * max_bytes * 2 + margin <= ws_max:
        return max_bytes
    fitted = max(1, (ws_max - margin) // (2 * max_count))
    logging.getLogger(__name__).error(
        "내 스킬 동기화 상한(%d개 × %dB)이 WS 수신 상한(%d)을 넘어 프레임이 거절된다 — 크기 상한을 %dB로 낮춘다. "
        "DEEPASSIST_USER_SKILL_MAX_BYTES·MAX_COUNT 또는 DEEPASSIST_WS_MAX_SIZE를 고칠 것",
        max_count, max_bytes, ws_max, fitted)
    return fitted


USER_SKILL_MAX_BYTES = _fit_user_skill_frame(USER_SKILL_MAX_BYTES, USER_SKILL_MAX_COUNT, WS_MAX_SIZE)


def _http_url(name: str) -> str:
    """http(s) 절대 URL 노브. 비면 빈 문자열, 형식이 틀리면 ERROR 한 줄과 함께 빈 문자열(기동은 계속된다).

    값은 클라 webview에 링크로 그려지므로 `javascript:`·`file:` 같은 스킴과 호스트 없는 값을 여기서 막는다.
    """
    from urllib.parse import urlsplit
    raw = os.getenv(name, "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
    except ValueError:
        parts = None
    if parts is None or parts.scheme.lower() not in ("http", "https") or not parts.netloc or any(c.isspace() for c in raw):
        logging.getLogger(__name__).error("%s=%r 는 http(s) 절대 URL이 아니다 — 무시한다", name, raw)
        return ""
    return raw


# 사내 스킬 마켓 주소 — 설정 패널 Skills 제목 아래에 "Skill market: <링크>"로 보인다(`session_init.config.skill_market_url`,
# 값이 있을 때만 싣는다). 비면 줄 자체를 그리지 않는다. 클릭하면 클라 PC의 기본 브라우저로 연다.
SKILL_MARKET_URL = _http_url("DEEPASSIST_SKILL_MARKET_URL")
CORS_ORIGINS = [o.strip() for o in os.getenv("DEEPASSIST_CORS_ORIGINS", "*").split(",")]
# 로그 레벨. 기본 WARNING — **다중 사용자 서버의 로그는 전원의 것이 한 스트림에 섞인다.**
# INFO로 두면 턴마다 수십 줄이 교차해 정작 봐야 할 경고가 묻힌다.
# 올려서 볼 것: INFO = 턴 라이프사이클(OS 인식·루프 종료 사유·수집 결과),
#              DEBUG = SDK 메시지 타입까지.
# ⚠ 판정에 쓰이는 신호(자격증명 없음·barren 판정·예산 만료로 잘린 턴)는 모두 WARNING 이상이라
#   기본값에서도 보인다. 새 진단 신호를 INFO로 넣으면 기본 배포에서 보이지 않는다는 뜻이니,
#   "문제를 알리는" 로그는 WARNING으로 둘 것.
LOG_LEVEL = os.getenv("DEEPASSIST_LOG_LEVEL", "WARNING").upper()

# 접속 게이트 — **사번(`x-gtas-employee-no`)이 없는 접속을 거부한다**(2026-09-28 결정).
# accept 후 `error` 프레임(code=identity_required) + close(4401)로 거절하고, 클라는 4401을 받으면
# 자동 재연결을 예약하지 않는다.
# ⚠ 사번은 클라가 OS 계정명에서 만든 헤더라 **인증이 아니라 출입 통제**다 — 구버전 확장·계정명 미확인
#   PC를 걸러내는 용도이지 위조를 막지 못한다.
# 0이면 종전대로 사번 없는 접속도 받는다(로컬 개발·진단용).
REQUIRE_IDENTITY = _bool("DEEPASSIST_REQUIRE_IDENTITY", True)
# 위임 브리지 왕복 진단 로그. 켜면 request 진입·tool_result 수신을 INFO로 노출(왕복 추적),
# 끄면 debug로 낮춰 볼륨을 억제한다(위임 호출마다 1줄이라 폴더 리뷰 시 과다). 기본 off.
# 전체 DEBUG(LOG_LEVEL) 없이도 브리지 경로만 관측하고 싶을 때 사용.
# ⚠ LOG_LEVEL 기본이 WARNING이므로 이 노브만 켜면 아무것도 보이지 않는다 —
#   BRIDGE_DIAG=1은 DEEPASSIST_LOG_LEVEL=INFO와 **함께** 써야 한다.
BRIDGE_DIAG = _bool("DEEPASSIST_BRIDGE_DIAG", False)
# Agent SDK 서브프로세스의 작업 디렉토리(서버측). session.workspace(클라 경로)를 쓰면
# SDK가 'Working directory does not exist'로 실패한다(멀티 OS 불변식). 빈 서버 디렉토리 사용.
AGENT_CWD = os.path.expanduser(os.getenv("DEEPASSIST_AGENT_CWD", "~/.deepassist/agent"))
# ── 클라이언트 vsix 배포 (확장 자동 업데이트) ──
# `build_client.sh`(게시가 기본 동작)가 vsix와 latest.json을 여기에 놓고, 서버가 /api/client/* 로
# 서빙한다. 확장은 접속할 때마다 session_init.client_update로 새 버전을 알게 된다.
# ⚠ 이 디렉토리는 **읽기 전용 자원**이다 — 서버가 쓰지 않는다(빌드 스크립트만 쓴다).
# ⚠ `.env`가 `DEEPASSIST_CLIENT_DIST_DIR=`(빈 값)로 나가고 start.sh가 그것을 export하므로
#   os.getenv의 default 인자로는 폴백이 걸리지 않는다(변수가 **없을 때만** 쓰인다).
#   빈 값도 "미설정"으로 다뤄야 한다 — 안 그러면 상대경로 './latest.json'을 보게 되어
#   게시본이 있어도 서버가 영영 '배포본 없음'이 된다. 다른 빈 노브와 같은 관용구.
CLIENT_DIST_DIR = os.path.expanduser(
    os.getenv("DEEPASSIST_CLIENT_DIST_DIR", "").strip()
    or str(Path(__file__).resolve().parent.parent / "dist" / "client"))
# Claude Code(SDK)의 설정/기록 디렉토리. 대화 트랜스크립트가
# <여기>/projects/<cwd 슬러그>/<세션id>.jsonl 로 쌓이며, 연결 종료 시 회수 대상이다.
#
# ⚠ env 노브를 두지 않는다. CLAUDE_CONFIG_DIR는 우리 변수가 아니라 CLI가 읽는 것인데,
#   **주면 설정 파일 위치까지 함께 옮겨간다**:
#       설정 디렉토리 = $CLAUDE_CONFIG_DIR ?? <home>/.claude        ← 트랜스크립트는 여기 밑
#       설정 파일     = ($CLAUDE_CONFIG_DIR ?? <home>)/.claude.json ← 주면 디렉토리 **안**으로 이동
#   즉 값을 넘겨도 트랜스크립트 위치는 그대로인데 CLI는 표준 `~/.claude.json` 대신
#   `~/.claude/.claude.json`을 보게 되어 기존 설정과 단절된다("Claude configuration file not
#   found at:" 경고 후 기본값 기동). 게다가 .env에 `~/.claude`로 적으면 여기서는 expanduser로
#   펴지지만 os.environ에는 틸드가 남아 CLI가 리터럴 상대경로를 잡는다.
#   → 아래 _pin_claude_config_dir()로 **변수를 제거**해 CLI 기본값을 쓰게 하고, 그 기본값과
#     같은 절대경로를 코드가 직접 계산해 이 상수로 고정한다(회수 로직이 참조).
#   ⚠ 검증(§11): CLI 기본값(`join(homedir(), ".claude")`)에 의존한다. CLI가 이 규칙을 바꾸면
#     트랜스크립트 회수가 조용히 빗나가므로, 회수 0건이 이어지면 여기부터 의심할 것.
#   Path.home()은 $HOME이 없어도 pwd 엔트리로 폴백하므로 항상 절대경로다.
CLAUDE_CONFIG_DIR = str(Path.home() / ".claude")


def _pin_claude_config_dir() -> None:
    """상속된 CLAUDE_CONFIG_DIR를 제거해 CLI 기본 경로로 고정한다.

    셸·부모 프로세스(중첩 실행 등)에서 새어 들어온 값이 남아 있으면 SDK 서브프로세스가
    그것을 상속해 위 상수와 어긋난다. **모든 진입점이 config를 import하므로 여기서 한 번만**
    정규화한다(orchestrator의 `env={**os.environ, ...}`도 자동으로 깨끗해진다).
    """
    stale = os.environ.pop("CLAUDE_CONFIG_DIR", None)
    if stale is not None and os.path.expanduser(stale) != CLAUDE_CONFIG_DIR:
        logging.getLogger(__name__).warning(
            "상속된 CLAUDE_CONFIG_DIR=%r를 무시하고 %s로 고정한다 "
            "(CLI 설정 파일은 표준 위치 <home>/.claude.json 사용)", stale, CLAUDE_CONFIG_DIR)


_pin_claude_config_dir()

SDK_SKIP_VERSION_CHECK_ENV = "CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK"


def _skip_sdk_version_probe() -> None:
    """SDK가 턴마다 CLI를 띄우기 전에 하는 버전 확인(`claude -v` 프로세스 하나 + 출력 최대 2초 대기)을 끈다.

    SDK는 이 값을 **서버 프로세스 환경**에서 읽는다(`os.environ`, `options.env`가 아니다). 끄는 이유 둘:
    ① `spawn_gate`가 transport의 `connect()`를 직렬화하는데, 그 안의 이 기다림까지 직렬화되면 동시에 시작한 턴의 시작이 생성 수 × 최대 2초 늦는다.
    ② SDK · CLI는 정확히 고정이고 실행 CLI는 함께 든 것이다(`sdk_cli.py` — 버전은 `/api/health`의 `cli`와 턴마다 "CLI init" INFO에 남는다).
       확인이 알려 줄 수 있는 "CLI가 SDK 최소 버전보다 낮다"는 이 배포에서 일어날 수 없고, 턴마다 node 프로세스 하나를 더 띄울 뿐이다.
    운영자가 명시한 값이 있으면 그대로 둔다(`setdefault`).
    """
    os.environ.setdefault(SDK_SKIP_VERSION_CHECK_ENV, "1")


_skip_sdk_version_probe()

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

# 위임 도구가 모델에 노출되는 이름의 접두사. allowed_tools 조립과 턴 요약의 "실패한 위임 왕복"
# 판별이 같은 값을 봐야 하므로 상수 하나로 둔다(registry가 SSOT인 도구명과 짝).
DELEGATED_PREFIX = "mcp__deepassist__"
# 클라 위임 도구: 모델에는 mcp__deepassist__<name> 으로 노출. 서버 FS 오염을 막기
# 위해 SDK 내장 동종 도구(DISABLED_BUILTINS)는 disallowed_tools로 제거한다.
DELEGATED_TOOLS = _registry.DELEGATED_NAMES
DISABLED_BUILTINS = _registry.DISABLED_BUILTINS

# ── 서브에이전트(Agent/Task) 허용 여부 — 기본 ON ──
# SDK Agent는 기본이 백그라운드 스폰이라 ToolResult로 "started in background" ack(0.0s)만 준다.
# **실제 산출물은 모델이 회수 도구(TaskOutput 등)로 읽어야 한다.** 2026-07-29에 스폰만 사전승인하고
# 회수 도구를 승인하지 않아, 모델이 에이전트를 띄운 뒤 결과를 읽을 수단이 없어 "결과가 모이는 대로
# 정리하겠다"로 턴을 끝내는 사고가 반복됐다(스폰만 열고 회수를 닫음).
# → 회수 도구를 함께 승인해 근본 원인을 제거했다(orchestrator._SUBAGENT_HARVEST_TOOLS).
# 이 스위치는 문제 격리용 kill switch로만 남긴다(0으로 끄면 모델이 메인 루프에서 순차 처리).
ALLOW_SUBAGENTS = _bool("DEEPASSIST_ALLOW_SUBAGENTS", True)

# ── 실행 중 추가 지시(mid-turn steering, docs/design/mid-turn-steering.html) ──
# 기본 켬(2026-10-23, 실제 VSCode 검증 뒤 전환). 설치 SDK가 `steer._SDK_MIN_FOR_STEER` 이상일 때만 `session_init.config.steer`를
# 광고하고 `user_steer`를 받는다. `0`이 롤백 — 끄면 SDK 옵션·와이어 payload가 종전과 같다.
STEER = _bool("DEEPASSIST_STEER", True)
# 추가 지시 1건의 글자 상한. WS 수신 상한(WS_MAX_SIZE)과 자릿수가 달라 실제로 걸릴 일은 없다.
STEER_MAX_CHARS = _positive_int("DEEPASSIST_STEER_MAX_CHARS", 8000)
# 한 턴의 추가 지시 수(넘으면 `too_many`로 거절).
STEER_MAX_PER_TURN = _positive_int("DEEPASSIST_STEER_MAX_PER_TURN", 10)
# accepted → queued(CLI lifecycle) 대기 상한(초, D12 ①). 넘기면 그 턴의 추가 지시를 `unsupported`로 닫는다.
STEER_QUEUE_TIMEOUT = _nonneg_float("DEEPASSIST_STEER_QUEUE_TIMEOUT", 10.0)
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
    """설정 패널(클라 webview)에 보낼 프로바이더 메타 — `llm/registry.py`가 SSOT.

    `default_*`는 UI 초기 채움값이며 `.env`가 비면 빈 문자열로 나간다(사용자 입력이 항상 우선).
    `capabilities`로 어떤 입력란을 보일지까지 서버가 지시하므로, 프로바이더를 추가해도
    클라(vsix)를 다시 배포할 필요가 없다 — 상세는 `llm/base.py` 참조.
    ⚠ `default_api_key`는 비밀을 webview로 내보낸다. 운영 주의사항은 OPENAI_API_KEY 정의부 참조.

    지연 import — `llm` 패키지가 `.env` 값을 이 모듈에서 읽으므로 순환을 피한다.
    """
    from .llm import registry as _llm_registry
    return _llm_registry.ui_meta()
