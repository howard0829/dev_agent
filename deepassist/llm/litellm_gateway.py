"""LiteLLM 게이트웨이 조회 — 모델 목록의 단일 출처 (ADR-0004).

**문제.** 설정 패널이 보여주던 모델 목록은 vLLM `/v1/models`의 *서빙 모델 id*였고, 실행이
요구하는 것은 LiteLLM `config.yaml`의 *`model_name`* 이었다. 두 이름이 일치할 의무가 없어
고른 값을 보내면 LiteLLM에서 404가 났고, 그래서 클라이언트가 vLLM 선택 시 모델을 **항상 비워
보내는** 회피 코드가 생겼다 — 결과적으로 셀렉트박스가 장식이 됐다.

**해결.** 목록을 LiteLLM에서 가져온다. 사용자가 고른 값이 곧 `ANTHROPIC_MODEL`이 되므로
네임스페이스가 하나가 되고 회피가 필요 없어진다.

⚠ 검증(ADR-0004 §검증 ③): 실서버 LiteLLM이 `/v1/models`로 `model_name` 목록을 돌려주는지는
  이 저장소에서 확인할 수 없다. 실패·빈 응답이면 호출부가 프로바이더 직접 조회로 폴백한다.
"""

from __future__ import annotations

import json

from .base import (DEFAULT_TIMEOUT, Fetcher, LLMProvider, PostFetcher, ResolvedTarget,
                   urllib_fetch, urllib_post)
from .env import (ANTHROPIC_VERSION, AgentEnvSpec, build_gateway_headers, build_proxy_headers)

# 생성 테스트의 타임아웃(초). 목록 조회보다 길게 준다 — 콜드 스타트한 백엔드는 첫 토큰까지
# 수십 초가 걸릴 수 있고, 그걸 "연결 실패"로 보고하면 오진이다.
GENERATION_TIMEOUT = 60.0


async def list_models(spec: AgentEnvSpec, *, fetch: Fetcher | None = None,
                      timeout: float = DEFAULT_TIMEOUT) -> tuple[list[str], str]:
    """LiteLLM에 등록된 `model_name` 목록 → (목록, 에러문자열).

    ⚠ 프록시 인증 헤더는 **에이전트 실행과 같은 곳**(`env.build_proxy_headers`)에서 온다.
      예전에는 인증 모드와 무관하게 `Authorization`을 썼는데, byok 실행은
      `x-litellm-api-key`로 나가므로 **조회와 실행이 서로 다른 자격증명으로 붙는** 상태였다.
      한쪽만 통과하는 LiteLLM 구성에서는 "연결 테스트는 되는데 실행은 안 된다"가 된다.
      여기에 헤더를 직접 조립하지 말 것.
    """
    base = (spec.base_url or "").rstrip("/")
    if not base:
        return [], "ANTHROPIC_BASE_URL(LiteLLM 주소)이 비어 있습니다"

    headers = {"Accept": "application/json", **build_proxy_headers(spec)}

    status, body, error = await (fetch or urllib_fetch)(f"{base}/v1/models", headers, timeout)
    if error:
        return [], error
    if status >= 400:
        detail = body.decode("utf-8", "replace")[:200]
        return [], f"HTTP {status}: {detail}" if detail else f"HTTP {status}"
    try:
        data = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        return [], f"응답 파싱 실패: {e}"

    items = data.get("data") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return [], "응답에 data 배열이 없습니다"
    return [m.get("id", "") for m in items if isinstance(m, dict) and m.get("id")], ""


def group_by_provider(models: list[str], provider_ids: list[str]) -> dict[str, list[str]]:
    """`model_name` 접두사로 프로바이더 그룹을 나눈다.

    `vllm/qwen3-32b` → vLLM, `openai/gpt-4o-mini` → OpenAI (대소문자 무시).

    **접두사가 없는 이름은 모든 그룹에 넣는다.** LiteLLM `config.yaml`의 명명 규칙을 이 리포가
    강제할 수 없기 때문이다 — 기존 배포의 `minimax-m2.5` 같은 이름이 어느 프로바이더를 골라도
    사라지지 않아야 한다(규칙을 도입하면 자연스럽게 그룹이 갈린다).
    """
    lowered = {pid.lower(): pid for pid in provider_ids}
    grouped: dict[str, list[str]] = {pid: [] for pid in provider_ids}
    for name in models:
        prefix, sep, _ = name.partition("/")
        owner = lowered.get(prefix.lower()) if sep else None
        for pid in (owner,) if owner else provider_ids:
            grouped[pid].append(name)
    return grouped



def belongs_to_provider(model: str, provider_id: str, provider_ids: list[str]) -> bool:
    """`model_name`이 그 프로바이더의 것인가 — 접두사로만 판단한다 (ADR-0004 §1).

    **판단할 수 있는 것만 판단한다.** 접두사가 등록된 프로바이더 id와 일치하면 그 그룹의
    것이고, 다른 프로바이더 id면 아니다. 접두사가 없거나(예: `minimax-m2.5`) 모델명의 일부인
    경우(예: `hosted_vllm/...`)는 **분류 불가라 참으로 본다** — 근거 없이 막으면 정상 구성이
    돌지 않는다.

    ⚠ 그래서 이 검증이 실효를 가지려면 LiteLLM `config.yaml`의 `model_name`에 접두사가
      있어야 한다(`vllm/…`·`openai/…`). 접두사가 없으면 서버는 어느 프로바이더의 이름인지
      알 방법이 없고, 실제로 그 상태에서 "vLLM을 골랐는데 OpenAI 모델이 도는" 일이 났다
      (실측 2026-08-03).
    """
    prefix, sep, _ = (model or "").partition("/")
    if not sep:
        return True                                  # 접두사 없음 → 분류 불가
    lowered = {pid.lower() for pid in provider_ids}
    if prefix.lower() not in lowered:
        return True                                  # 우리 프로바이더 id가 아닌 접두사
    return prefix.lower() == provider_id.lower()


async def probe_generation(
    provider: LLMProvider,
    target: ResolvedTarget,
    spec: AgentEnvSpec,
    *,
    post: PostFetcher | None = None,
    timeout: float = GENERATION_TIMEOUT,
) -> tuple[bool, str]:
    """`max_tokens=1` 실제 생성 — **연결 테스트의 본체** (ADR-0004 §4).

    등록 목록 조회만으로는 `config.yaml`에 이름이 적혀 있는지밖에 알 수 없다. 실제 생성은
    프록시 인증 → BYOK 전달 → **업스트림 인증(사용자 키)** → 예산 → 백엔드 생존까지 한 번에
    건다. 목록 조회로는 **잘못된 API Key가 통과**하고 죽은 백엔드도 정상으로 보인다
    (실측 2026-08-03 — 그래서 이 경로를 되살렸다).

    ⚠ OpenAI를 고르면 이 호출은 사용자 예산에서 차감된다(1토큰이라 사실상 0원이지만 UI에
      명시할 것). vLLM은 예산 개념이 없어 무과금이다.

    헤더는 `build_gateway_headers()`에서 온다 — 실행(`build_agent_env`)과 **같은 판단**이라
    "테스트는 통과하는데 실행은 실패"가 구조적으로 생길 수 없다.
    """
    base = (spec.base_url or "").rstrip("/")
    if not base:
        return False, "ANTHROPIC_BASE_URL(LiteLLM 주소)이 비어 있습니다"

    headers = {
        "content-type": "application/json",
        "anthropic-version": ANTHROPIC_VERSION,
        **build_gateway_headers(provider, target, spec),
    }
    body = json.dumps({
        "model": target.model,
        "max_tokens": 1,
        "messages": [{"role": "user", "content": "hi"}],
    }).encode("utf-8")

    status, raw, error = await (post or urllib_post)(
        f"{base}/v1/messages", headers, body, timeout)
    if error:
        return False, f"LiteLLM에 연결하지 못했습니다: {error}"
    if status >= 400:
        detail = raw.decode("utf-8", "replace")[:300]
        # 상태코드별 원인은 **확정되는 것만** 덧붙인다(오분류가 침묵보다 나쁘다).
        hint = {
            401: " — 인증 실패(API Key 또는 LiteLLM 프록시 키를 확인하세요)",
            403: " — 권한 거부(키의 모델 접근 범위 확인)",
            404: f" — LiteLLM에 '{target.model}' model_name이 없습니다",
            429: " — 요청 한도 초과",
        }.get(status, "")
        return False, f"HTTP {status}{hint}: {detail}"
    return True, f"{provider.label} 연결 OK — '{target.model}' 1토큰 생성 성공"
