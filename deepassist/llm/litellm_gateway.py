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

from .base import DEFAULT_TIMEOUT, Fetcher, urllib_fetch
from .env import AgentEnvSpec, build_proxy_headers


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

