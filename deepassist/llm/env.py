"""Agent SDK 서브프로세스에 주입할 환경변수 조립 — 순수 함수 (ADR-0002 / Phase 2).

**왜 orchestrator가 아니라 여기인가.** `_build_options()`는 `ClaudeAgentOptions(**opts)`를
만들므로 claude-agent-sdk가 있어야 호출된다. 개발 환경의 SDK는 0.1.50이라 `skills` 필드가 없어
(리포 하한 0.1.60) **테스트에서 부를 수 없다.** 그런데 여기서 결정하는 것이 하필 가장 위험한
것이다 — *어떤 자격증명이 어느 백엔드로 나가는가*. 그래서 SDK를 모르는 순수 함수로 분리해
테스트 가능하게 만들었다. `_build_options()`는 이 결과를 `env=`에 넣기만 한다.

⚠ 여기서 실수하면 사내 vLLM 엔드포인트로 외부 벤더 키가 샌다. `tests/test_llm_env.py`의
  누출 방지 테스트를 지우거나 약화시키지 말 것.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .base import LLMProvider, ResolvedTarget

# 인증 모드 — 마이그레이션 스위치.
#   legacy: 현행. 프록시 인증을 ANTHROPIC_AUTH_TOKEN으로 하고 사용자 키는 실행에 쓰지 않는다.
#   byok  : Bring Your Own Key("자기 키를 가져와 쓴다") — 서버 소유 공용 키가 아니라 사용자가
#           설정 패널에 넣은 자기 벤더 키로 실행해 **각자 계정에서 과금**되게 한다.
#           프록시 인증은 x-litellm-api-key(커스텀 헤더), 사용자 키는 x-api-key로 업스트림 전달.
#
# ⚠ byok는 LiteLLM `forward_llm_provider_auth_headers: true`(v1.82+)를 전제로 한다.
#   2026-08-02부터 **기본값이 byok**다(사용자 판단 — 검증은 실서버에서 수행). 전제가 갖춰지지
#   않은 LiteLLM에 붙으면 업스트림 인증이 실패하므로, 되돌릴 때는 .env에 legacy를 명시한다.
#   안정화된 뒤 이 스위치와 legacy 분기를 제거할 것.
AUTH_MODE_LEGACY = "legacy"
AUTH_MODE_BYOK = "byok"
AUTH_MODES = (AUTH_MODE_LEGACY, AUTH_MODE_BYOK)
# .env 미지정·오타 시 쓰는 모드 — config._auth_mode()가 참조하는 SSOT.
# ⚠ 폴백을 legacy로 두지 않는 이유: 오타 하나로 **조용히** 서버 공용 키 과금으로 되돌아간다.
#   byok로 떨어지면 키 없는 사용자가 MissingCredential로 즉시 막혀 오설정이 드러난다.
AUTH_MODE_DEFAULT = AUTH_MODE_BYOK

# 프록시 인증용 커스텀 헤더 이름(LiteLLM BYOK 규약).
LITELLM_KEY_HEADER = "x-litellm-api-key"
# 사용자 벤더 키를 업스트림으로 전달하는 헤더(Anthropic 포맷 규약).
USER_KEY_HEADER = "x-api-key"
# LiteLLM `/v1/messages`(Anthropic 포맷)가 요구하는 버전 헤더.
ANTHROPIC_VERSION = "2023-06-01"


class MissingCredential(Exception):
    """실행에 필요한 자격증명이 없다. 턴을 시작하지 않고 사용자에게 안내한다."""


@dataclass(frozen=True)
class AgentEnvSpec:
    """서버측 고정 값 — `config`에서 채워 넘긴다(테스트는 직접 구성).

    프로바이더·세션에 따라 달라지는 값(모델·키)은 `ResolvedTarget`이 들고 온다.
    """
    base_url: str                 # LiteLLM 주소 (ANTHROPIC_BASE_URL)
    litellm_key: str              # LiteLLM 프록시 인증 키
    small_model: str              # 백그라운드/small 모델
    disable_nonessential: str     # CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC
    mode: str = AUTH_MODE_DEFAULT

    @classmethod
    def from_config(cls) -> "AgentEnvSpec":
        from .. import config
        return cls(
            base_url=config.ANTHROPIC_BASE_URL,
            litellm_key=config.LITELLM_PROXY_KEY,
            small_model=config.SMALL_MODEL,
            disable_nonessential=config.DISABLE_NONESSENTIAL_TRAFFIC,
            mode=config.AUTH_MODE,
        )


def require_credential(provider: LLMProvider, target: ResolvedTarget) -> None:
    """키가 필요한 프로바이더인데 키가 없으면 즉시 막는다.

    Raises:
        MissingCredential: 세션에도 `.env`에도 키가 없을 때. (`resolve()`가 이미 `.env`
            폴백을 마쳤으므로, 여기서 비었다는 것은 정말 없다는 뜻이다.)
    """
    if provider.capabilities.needs_api_key and not target.api_key:
        raise MissingCredential(
            f"{provider.label} API Key가 설정되지 않았습니다 — 설정 패널에 입력하세요")


def build_gateway_headers(
    provider: LLMProvider,
    target: ResolvedTarget,
    spec: AgentEnvSpec,
) -> dict:
    """LiteLLM에 **직접** 붙을 때 쓸 HTTP 헤더 — 인증 결정의 SSOT.

    ⚠ 이 함수가 "어떤 자격증명이 어느 백엔드로 나가는가"의 유일한 판단자이고,
      `build_agent_env()`는 그 결과를 **환경변수로 번역만** 한다. 두 경로(SDK 실행 /
      서버 직접 호출)가 각자 판단하면 반드시 갈라지고, 갈라지는 순간
      "연결 테스트는 통과하는데 실행은 실패"가 생긴다(ADR-0003 §연결 테스트).

    Raises:
        MissingCredential: `require_credential()` 참조.
    """
    require_credential(provider, target)
    headers = {
        "content-type": "application/json",
        "anthropic-version": ANTHROPIC_VERSION,
    }
    if spec.mode == AUTH_MODE_BYOK:
        # 프록시 인증은 커스텀 헤더로 옮긴다. Authorization은 LiteLLM이 소비하고
        # 업스트림에 전달하지 않으므로, 사용자 키를 거기 실으면 벤더에 도달하지 못한다.
        headers[LITELLM_KEY_HEADER] = spec.litellm_key
        if provider.capabilities.needs_api_key:
            # 사용자 키 → x-api-key → (forward_llm_provider_auth_headers) 업스트림.
            headers[USER_KEY_HEADER] = target.api_key
        # ⚠ else에서 키를 싣지 않는 것이 누출 방지의 핵심이다. vLLM처럼 키를 쓰지 않는
        #   백엔드에 키를 실으면, BYOK 전달이 켜진 상태에서 사내 엔드포인트로 외부 벤더
        #   자격증명이 나간다.
    else:
        # legacy — 현행 동작 그대로. 프록시 인증을 두 헤더 모두로 보낸다.
        headers["Authorization"] = f"Bearer {spec.litellm_key}"
        headers[USER_KEY_HEADER] = spec.litellm_key
    return headers


def build_agent_env(
    provider: LLMProvider,
    target: ResolvedTarget,
    spec: AgentEnvSpec,
    base_env: dict | None = None,
) -> dict:
    """SDK 서브프로세스 환경변수를 조립한다.

    ⚠ 인증 판단은 하지 않는다 — `build_gateway_headers()`의 결과를 **번역**할 뿐이다.
      (Claude Code CLI는 `ANTHROPIC_API_KEY`를 `x-api-key`로, `ANTHROPIC_AUTH_TOKEN`을
      `Authorization: Bearer`로, `ANTHROPIC_CUSTOM_HEADERS`를 그대로 헤더로 보낸다.)
      여기에 `if mode == ...` 분기를 다시 넣지 말 것 — 그 순간 두 경로가 갈라진다.

    Raises:
        MissingCredential: 키가 필요한 프로바이더인데 세션에도 `.env`에도 키가 없을 때.
    """
    headers = build_gateway_headers(provider, target, spec)
    env = dict(os.environ if base_env is None else base_env)

    env["ANTHROPIC_BASE_URL"] = spec.base_url
    env["ANTHROPIC_MODEL"] = target.model
    env["ANTHROPIC_SMALL_FAST_MODEL"] = spec.small_model
    # 로컬/폐쇄망 필수 — 텔레메트리·자동업데이트·비필수 백그라운드 호출 차단.
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = spec.disable_nonessential

    # 헤더 → 환경변수 번역. **없는 헤더는 반드시 pop**한다 — 상속된 값이 남으면
    # (main.py가 os.environ에 setdefault로 심는다) 결정이 조용히 뒤집힌다.
    proxy_header = headers.get(LITELLM_KEY_HEADER)
    if proxy_header:
        env["ANTHROPIC_CUSTOM_HEADERS"] = f"{LITELLM_KEY_HEADER}: {proxy_header}"
    else:
        env.pop("ANTHROPIC_CUSTOM_HEADERS", None)

    authorization = headers.get("Authorization", "")
    if authorization:
        env["ANTHROPIC_AUTH_TOKEN"] = authorization.removeprefix("Bearer ")
    else:
        env.pop("ANTHROPIC_AUTH_TOKEN", None)

    user_key = headers.get(USER_KEY_HEADER)
    if user_key:
        env["ANTHROPIC_API_KEY"] = user_key
    else:
        env.pop("ANTHROPIC_API_KEY", None)

    # ⚠ CLAUDE_CONFIG_DIR는 넣지 않는다 — 주면 CLI 설정 파일이 디렉토리 안으로 옮겨가
    #   기존 설정과 단절된다. config가 import 시점에 제거하므로 base_env에도 없다.
    return env


def redact_env(env: dict) -> dict:
    """로그용 — 자격증명을 마스킹한 진단 요약. 원문은 절대 남기지 않는다."""
    def mask(value: str) -> str:
        return f"***{value[-4:]}" if value else ""

    headers = env.get("ANTHROPIC_CUSTOM_HEADERS", "")
    return {
        "base_url": env.get("ANTHROPIC_BASE_URL", ""),
        "model": env.get("ANTHROPIC_MODEL", ""),
        "small_model": env.get("ANTHROPIC_SMALL_FAST_MODEL", ""),
        "auth_token": mask(env.get("ANTHROPIC_AUTH_TOKEN", "")),
        "api_key": mask(env.get("ANTHROPIC_API_KEY", "")),
        # 헤더는 "이름만" 남긴다 — 값에 프록시 키가 들어 있다.
        "custom_headers": headers.split(":")[0] if headers else "",
    }
