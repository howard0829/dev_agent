"""Agent SDK 서브프로세스에 주입할 환경변수 조립 — 순수 함수 (ADR-0002 / Phase 2).

**왜 orchestrator가 아니라 여기인가.** `_build_options()`는 `ClaudeAgentOptions(**opts)`를
만들므로 claude-agent-sdk가 있어야 호출된다. 테스트는 SDK 없이 돈다(`tests/conftest.py`가
스텁을 넣는다 — 분리 당시에는 개발 환경 SDK가 `skills` 필드조차 없는 구버전이었다). 그런데
여기서 결정하는 것이 하필 가장 위험한 것이다 — *어떤 자격증명이 어느 백엔드로 나가는가*.
그래서 SDK를 모르는 순수 함수로 분리해 테스트 가능하게 만들었다. `_build_options()`는 이
결과를 `env=`에 넣기만 한다.

⚠ 여기서 실수하면 사내 vLLM 엔드포인트로 외부 벤더 키가 샌다. `tests/test_agent_env.py`의
  누출 방지 테스트(`test_byok_never_injects_key_for_vllm` 등)를 지우거나 약화시키지 말 것.

⚠ `ENABLE_TOOL_SEARCH=false`는 **언제나** 싣는다(부모 환경 값도 덮는다). CLI 2.1.304+는 GLM 같은 모르는 모델명에도
  MCP 도구를 지연 로딩한다 — 첫 요청의 tools에는 `ToolSearch`만 가고 우리 워크스페이스 도구(전부 MCP)는 이름만 텍스트로
  나온다. 불러오는 경로(`tool_reference` 블록 · `defer_loading`)는 Anthropic API 전용이라 LiteLLM 뒤의 오픈웨이트 백엔드를
  전제로 하지 않는다. 그래서 대화 첫 1~2턴에 모델이 "확인하겠습니다"만 쓰고 도구 0으로 끝났다(2026-10-26 운영 기록에서
  확인, `memory/trouble_shootings/orchestration.md`). 실측 하네스: `tools/harness/tool_search_probe.py`.

⚠ `CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS=1`도 **언제나** 싣는다. CLI가 `system/session_state_changed`(`running`·`idle`·
  `requires_action`)를 **호출자 스트림에** 내게 하는 opt-in이다 — SDK는 같은 프레임을 `sdk_host_only`로 따로 받아
  자기 stdin 종료 판정에만 쓰고 우리에게는 숨긴다(SDK 0.2.174 `Query._read_messages`). `idle`은 "이 CLI가 더 할 일이
  없다(진행 중 턴·살아 있는 서브에이전트·밀린 완료 알림이 모두 없다)"는 **CLI 자신의 판정**이라 `orchestrator._end_gate`가
  종료 게이트의 1차 근거로 쓴다. 빼면 게이트가 자체 장부로만 판정하고, 병렬 서브에이전트의 알림이 한꺼번에 도착할 때
  CLI가 내는 빈 `ResultMessage(num_turns=0)`에 속아 후속 답변 도중에 프로세스를 닫는다(2026-11-09,
  `tools/harness/subagent_parallel.py`). 고정: `tests/test_cli_session_state.py`.

⚠ 모델 별칭 4개(`ANTHROPIC_DEFAULT_{FABLE,OPUS,SONNET,HAIKU}_MODEL`)를 **언제나 이 턴의 모델로** 싣는다. 모델은
  `Agent` 도구의 `model`(`sonnet`·`opus`·`haiku`·`fable`)이나 에이전트 정의의 `model`로 별칭을 고를 수 있는데, CLI는
  비어 있는 별칭을 **내장 Anthropic 모델 id**(CLI 2.1.310: `claude-haiku-5-5` 등)로 푼다. 게이트웨이(LiteLLM)에는 그
  이름의 배포가 없어 서브에이전트가 전부 400으로 즉시 실패했다(2026-11-10 운영 — GLM 메인이 `model: "haiku"`로 20개를
  띄웠다). 별칭이 가리킬 수 있는 이름은 게이트웨이가 아는 `model_name`뿐이고(ADR-0004), 메인과 같은 프로바이더·키로
  나가는 이름은 `target.model` 하나다(`small_model`은 다른 프로바이더일 수 있다 — 키 누출 방지와 같은 이유).
  `CLAUDE_CODE_SUBAGENT_MODEL=inherit`도 같은 이유로 싣는다 — 부모 환경 값이 서브에이전트 기본 모델을 바꾸지 못하게
  (SDK는 `{**os.environ, **env}`로 합쳐 `pop`이 무력하다). 실측: `tools/harness/subagent_parallel.py`의 `strict=1`
  (게이트웨이처럼 모르는 모델을 400으로 거절). 고정: `tests/test_agent_env.py`.

⚠ `CLAUDE_CODE_MODEL_CAPABILITIES=-mid_conv_system`을 **언제나** 싣는다(부모 환경 값도 덮는다). CLI(2.1.294 · 2.1.310 확인)는
  모르는 모델명에 "대화 중간 `role: "system"` 메시지"를 기본으로 켜고, 턴 도중에 생긴 시스템 안내 — **메인이 일하는 도중 끝난
  서브에이전트의 완료 알림**과 첫 턴의 `# Environment` 안내 — 를 그 형태로 싣는다. Anthropic API 전용 형태이고, 서버가 400/422로
  거절할 때만 CLI가 끄고 다시 보낸다 — LiteLLM·vLLM은 200으로 받으므로 폴백이 없다. 그 메시지가 모델에 보이지 않는 백엔드에서는
  모델이 알림을 못 본 채 "완료를 기다리는 중"으로 답하고, CLI는 알림을 전달했다고 보아 `idle`이 되어 턴이 예고문으로 끝난다
  (2026-11-10 운영 신고 2건 · 재현 `tools/harness/subagent_parallel.py` `waves=… extra=1 sysblind=1`). `-`를 붙이면 그 기능이
  꺼져 같은 안내가 종전 형태(`user` 메시지의 `<system-reminder>`)로 간다 — 운영 GLM이 실제로 읽은 것이 확인된 형태다.
  바뀌는 것은 그 메시지의 자리와 `anthropic-beta`의 `mid-conversation-tool-changes` 하나뿐이다(요청 전후 비교 실측).
  고정: `tests/test_agent_env.py`. CLI를 올리면 위 하네스 각본을 다시 돌린다(기능 이름·기본값은 CLI 내부 계약, §11).

⚠ `CLAUDE_CODE_DISABLE_CRON=1`을 **언제나** 싣는다(부모 환경 값도 덮는다). CLI의 예약 기능(`CronCreate` · `durable: true`)은
  작업 폴더의 `.claude/scheduled_tasks.json`에 예약을 적고, 그 폴더에서 도는 **어느 CLI든** 때가 된 예약을 사용자 메시지로 넣는다.
  작업 폴더(`config.AGENT_CWD`)는 모든 접속이 함께 쓰므로, 한 대화의 모델이 만든 예약이 그 뒤에 접속한 다른 사용자의 대화에
  들어갔다(2026-11-15 실측 — 만든 대화에서는 터지지 않고 다음 대화의 첫 턴에 터졌다). 이 노브는 예약 도구를 도구 목록에서 빼고,
  **이미 남아 있는 예약 파일도 읽지 않게** 한다. 도구만 금지(`tools/registry.SERVER_SIDE_BUILTINS`)해서는 남은 파일이 계속 터진다.
  실측: `tools/harness/server_builtins_probe.py`(음성 대조 포함). 고정: `tests/test_server_side_builtins.py`.
  CLI를 올리면 하네스를 다시 돌린다(노브 이름과 예약의 동작은 CLI 내부 계약, §11).

⚠ `CLAUDE_CODE_MAX_CONTEXT_TOKENS`는 **이 턴의 프로바이더에 창 노브가 있을 때만** 싣는다(ADR-0009 ·
  `docs/design/context-window.html`). CLI는 `claude-`로 시작하지 않는 모델명의 컨텍스트 창을 200,000으로 가정하고 그보다
  약 33k 앞에서 대화를 압축한다. 실제 서빙 길이가 더 짧으면 압축 전에 업스트림이 400을 내고, 더 길면 창의 일부만 쓴다.
  이 env는 그 가정을 프로바이더의 실제 서빙 길이(`VLLM_MAX_CONTEXT_TOKENS` · `OPENAI_MAX_CONTEXT_TOKENS`)로 바꾼다.
  `CLAUDE_CODE_AUTO_COMPACT_WINDOW`를 쓰지 않는 이유: 그 값은 `min(모델 창, 값)`이라 창을 내리기만 한다.
  노브가 비면 키를 넣지 않고, `base_env`에 있던 값도 지운다 — 다른 프로바이더용 값이 이 턴에 걸리지 않게. 다만 SDK가
  `os.environ`을 다시 합치므로 **프로세스 환경에 남은 값은 여기서 지워도 되살아난다.** 그쪽은 `config._drop_inherited_context_window`가
  import 시점에 지운다. 실측: `tools/harness/context_overflow.py`. 고정: `tests/test_agent_env.py` · `tests/test_context_window.py`.
  CLI를 올리면 하네스를 다시 돌린다(env 이름과 압축 임계는 CLI 내부 계약, §11).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from .base import LLMProvider, ResolvedTarget

MODEL_CAPABILITIES = "-mid_conv_system"

CONTEXT_WINDOW_ENV = "CLAUDE_CODE_MAX_CONTEXT_TOKENS"

MODEL_ALIAS_ENV = ("ANTHROPIC_DEFAULT_FABLE_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
                   "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL")

# 인증 모드 — 마이그레이션 스위치.
#   legacy: 현행. 프록시 인증을 ANTHROPIC_AUTH_TOKEN으로 하고 사용자 키는 실행에 쓰지 않는다.
#   byok  : Bring Your Own Key("자기 키를 가져와 쓴다") — 서버 소유 공용 키가 아니라 사용자가
#           설정 패널에 넣은 자기 벤더 키로 실행해 **각자 계정에서 과금**되게 한다.
#           프록시 인증은 x-litellm-api-key(커스텀 헤더), 사용자 키는 x-api-key로 업스트림 전달.
#
# ⚠ byok는 LiteLLM `forward_llm_provider_auth_headers: true`(v1.82+)를 전제로 한다.
#   2026-08-02부터 **기본값이 byok**다. 실서버 검증(ADR-0002 §검증 ②)은 운영에서 확인됐다(2026-11-17 기록). 전제가 갖춰지지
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
    # 프로바이더 id → 실제 서빙 중인 컨텍스트 길이(토큰). 없거나 0이면 그 프로바이더의 턴에는 창을 주입하지 않는다.
    max_context_tokens: dict = field(default_factory=dict)

    @classmethod
    def from_config(cls) -> "AgentEnvSpec":
        from .. import config
        from . import registry
        return cls(
            base_url=config.ANTHROPIC_BASE_URL,
            litellm_key=config.LITELLM_PROXY_KEY,
            small_model=config.SMALL_MODEL,
            disable_nonessential=config.DISABLE_NONESSENTIAL_TRAFFIC,
            mode=config.AUTH_MODE,
            max_context_tokens=registry.max_context_tokens(),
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
        raise MissingCredential(
            f"{provider.label} API Key가 없습니다 "
            f"(클라이언트가 보낸 값: 없음 / 서버 .env: 없음) — "
            f"설정 패널에 키를 입력하세요. 입력은 자동 저장되며 패널에 '저장됨'이 표시됩니다. "
            f"표시가 없거나 저장 실패 경고가 뜨면 키가 서버까지 전달되지 않은 것입니다.")

    env["ANTHROPIC_BASE_URL"] = spec.base_url
    env["ANTHROPIC_MODEL"] = target.model
    env["ANTHROPIC_SMALL_FAST_MODEL"] = spec.small_model
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = spec.disable_nonessential
    env["ENABLE_TOOL_SEARCH"] = "false"
    env["CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS"] = "1"
    for var in MODEL_ALIAS_ENV:
        env[var] = target.model
    env["CLAUDE_CODE_SUBAGENT_MODEL"] = "inherit"
    env["CLAUDE_CODE_MODEL_CAPABILITIES"] = MODEL_CAPABILITIES
    env["CLAUDE_CODE_DISABLE_CRON"] = "1"
    window = context_window_for(spec, target.provider)
    if window:
        env[CONTEXT_WINDOW_ENV] = str(window)
    else:
        env.pop(CONTEXT_WINDOW_ENV, None)

    if spec.mode == AUTH_MODE_BYOK:
        env["ANTHROPIC_CUSTOM_HEADERS"] = f"{LITELLM_KEY_HEADER}: {spec.litellm_key}"
        env["ANTHROPIC_AUTH_TOKEN"] = spec.litellm_key
        if needs_key:
            env["ANTHROPIC_API_KEY"] = target.api_key
        else:
            env["ANTHROPIC_API_KEY"] = spec.litellm_key
    else:
        env["ANTHROPIC_AUTH_TOKEN"] = spec.litellm_key
        env["ANTHROPIC_API_KEY"] = spec.litellm_key
        env["ANTHROPIC_CUSTOM_HEADERS"] = ""

    return env


def context_window_for(spec: AgentEnvSpec, provider_id: str) -> int:
    """이 프로바이더의 턴에 주입할 컨텍스트 창(토큰). 모르면 0. 형태가 어긋난 값(양의 정수가 아닌 것)도 0으로 본다."""
    value = (spec.max_context_tokens or {}).get(provider_id)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return 0
    return value


def context_window_of(env: dict) -> int:
    """조립된 env에서 이 턴의 컨텍스트 창을 읽는다. 주입하지 않았으면 0(= CLI가 200k를 가정하고, 서버는 창을 모른다)."""
    raw = str((env or {}).get(CONTEXT_WINDOW_ENV) or "").strip()
    return int(raw) if raw.isdigit() and int(raw) > 0 else 0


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
        "custom_headers": headers.split(":")[0] if headers else "",
        "context_window": context_window_of(env) or "cli-default",
    }
