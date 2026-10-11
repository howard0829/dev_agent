"""Agent SDK 서브프로세스에 주입할 환경변수 조립 — 순수 함수 (ADR-0002 / Phase 2).

**왜 orchestrator가 아니라 여기인가.** `_build_options()`는 `ClaudeAgentOptions(**opts)`를
만들므로 claude-agent-sdk가 있어야 호출된다. 테스트는 SDK 없이 돈다(`tests/conftest.py`가
스텁을 넣는다 — 분리 당시에는 개발 환경 SDK가 `skills` 필드조차 없는 구버전이었다). 그런데
여기서 결정하는 것이 하필 가장 위험한 것이다 — *어떤 자격증명이 어느 백엔드로 나가는가*.
그래서 SDK를 모르는 순수 함수로 분리해 테스트 가능하게 만들었다. `_build_options()`는 이
결과를 `env=`에 넣기만 한다.

⚠ 여기서 실수하면 사내 vLLM 엔드포인트로 외부 벤더 키가 샌다. `tests/test_agent_env.py`의
  누출 방지 테스트(`test_byok_never_injects_key_for_vllm` 등)를 지우거나 약화시키지 말 것.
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


def build_agent_env(
    provider: LLMProvider,
    target: ResolvedTarget,
    spec: AgentEnvSpec,
    base_env: dict | None = None,
) -> dict:
    """SDK 서브프로세스 환경변수를 조립한다.

    Raises:
        MissingCredential: 키가 필요한 프로바이더인데 세션에도 `.env`에도 키가 없을 때.
            (`resolve()`가 이미 `.env` 폴백을 마쳤으므로, 여기서 비었다는 것은 정말 없다는 뜻이다.)
    """
    env = dict(os.environ if base_env is None else base_env)

    needs_key = provider.capabilities.needs_api_key
    if needs_key and not target.api_key:
        # ⚠ "키가 없다"만 말하면 안 된다. `resolve()`가 `클라 입력 or .env`로 병합하므로
        #   결과가 비었다는 것은 **양쪽 모두 비었다**는 확정 사실이고, 그 둘을 갈라 말해야
        #   다음 행동이 정해진다(사용자가 입력을 안 한 것인지, 입력했지만 서버까지 오지
        #   못한 것인지). 이 정보가 없어서 "키를 입력해도 안 된다"는 신고의 원인을
        #   좁히지 못한 적이 있다 — 문구를 다시 한 줄로 줄이지 말 것.
        raise MissingCredential(
            f"{provider.label} API Key가 없습니다 "
            f"(클라이언트가 보낸 값: 없음 / 서버 .env: 없음) — "
            f"설정 패널에 키를 입력하세요. 입력은 자동 저장되며 패널에 '저장됨'이 표시됩니다. "
            f"표시가 없거나 저장 실패 경고가 뜨면 키가 서버까지 전달되지 않은 것입니다.")

    env["ANTHROPIC_BASE_URL"] = spec.base_url
    env["ANTHROPIC_MODEL"] = target.model
    env["ANTHROPIC_SMALL_FAST_MODEL"] = spec.small_model
    # 로컬/폐쇄망 필수 — 텔레메트리·자동업데이트·비필수 백그라운드 호출 차단.
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = spec.disable_nonessential

    if spec.mode == AUTH_MODE_BYOK:
        # 프록시 인증은 커스텀 헤더로 옮긴다. Authorization은 LiteLLM이 소비하고
        # 업스트림에 전달하지 않으므로, 사용자 키를 거기 실으면 벤더에 도달하지 못한다.
        env["ANTHROPIC_CUSTOM_HEADERS"] = f"{LITELLM_KEY_HEADER}: {spec.litellm_key}"
        # ⚠ 이 둘은 **지울 수 없다 — 명시적으로 정한다**(2026-10-11 실측, CLI 2.1.x · SDK 0.2.165).
        #   ① SDK는 자식 env를 `{**os.environ, **options.env}`로 만든다 — 여기서 `pop`한 키는 main.py가
        #      `os.environ`에 심은 게이트웨이 키로 되살아난다. 예전 코드는 pop했지만 실제로는 언제나 이 값이 실렸다.
        #   ② 둘 다 비우면 CLI가 "Not logged in · Please run /login"으로 요청을 거절한다(로그인 없는 계정) —
        #      로그인한 계정이면 그 OAuth 토큰을 대신 싣는다. 자격증명이 하나는 있어야 한다.
        #   그래서 운영에서 실제로 나가던 값을 그대로 명시한다: Authorization = 게이트웨이 키(LiteLLM이 소비 —
        #   x-litellm-api-key와 같은 값이라 프록시 인증이 갈리지 않는다).
        env["ANTHROPIC_AUTH_TOKEN"] = spec.litellm_key
        if needs_key:
            # 사용자 키 → x-api-key → (forward_llm_provider_auth_headers) 업스트림.
            env["ANTHROPIC_API_KEY"] = target.api_key
        else:
            # ⚠ 누출 방지의 핵심 — 사용자 벤더 키(세션에 남은 OpenAI 키 등)는 vLLM 요청에 싣지 않는다. 자리는
            #   서버 소유 게이트웨이 키로 채운다(①②: 비울 수 없다). LiteLLM은 x-api-key를 OpenAI 프로바이더에서만
            #   업스트림으로 넘긴다(ADR-0002) — 게이트웨이 키는 vLLM으로 가지 않고, 가더라도 벤더 자격증명이 아니다.
            env["ANTHROPIC_API_KEY"] = spec.litellm_key
    else:
        # legacy — 현행 동작 그대로. 프록시 인증을 두 헤더 모두로 보낸다.
        env["ANTHROPIC_AUTH_TOKEN"] = spec.litellm_key
        env["ANTHROPIC_API_KEY"] = spec.litellm_key
        # 지우지 않고 비운다 — pop은 부모 os.environ의 값으로 되살아난다(위 byok ①).
        env["ANTHROPIC_CUSTOM_HEADERS"] = ""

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
