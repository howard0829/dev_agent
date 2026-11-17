"""LLM 프로바이더 추상화 — 계약 정의 (ADR-0003).

프로바이더별 지식(엔드포인트 형식·API Key 필요 여부·모델 조회 가능 여부)을 이 계약 뒤로
감춘다. 이전에는 그 지식이 **3곳**에 흩어져 있었다: `llm.py`의 `if p == "vllm"/elif "openai"`,
`config.llm_providers()`의 리터럴 리스트, 클라 `webview/settings/main.js`의 `isVllm/isOpenAI`
분기. 프로바이더 하나를 추가하려면 서버 2곳 + 클라 1곳(= vsix 재배포)을 함께 고쳐야 했다.

지금은 **프로바이더 = LLMProvider 서브클래스 1개 + registry 등록 1줄**이고, UI는
`capabilities`를 보고 입력란을 렌더링하므로 클라는 프로바이더 이름을 모른다.

⚠ 이 모듈은 SDK도 FastAPI도 import하지 않는다 — config가 SDK 미설치 환경에서도 import되어야
하고, 순수 계약이라 테스트에서 단독으로 다룰 수 있어야 한다.

HTTP는 stdlib urllib을 `asyncio.to_thread`로 offload해 쓴다(추가 의존성 없음). 실제 통신은
`Fetcher`로 주입 가능하므로, 테스트는 네트워크도 로컬 서버도 없이 스텁만 넘기면 된다.
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Awaitable, Callable, ClassVar

# (status, body, error). error가 비어 있으면 통신 성공(HTTP 4xx/5xx도 status로 전달).
FetchResult = tuple[int, bytes, str]
Fetcher = Callable[[str, dict, float], Awaitable[FetchResult]]

DEFAULT_TIMEOUT = 10.0


async def urllib_fetch(url: str, headers: dict, timeout: float) -> FetchResult:
    """기본 Fetcher — stdlib urllib. 블로킹이므로 반드시 스레드로 offload한다.

    ⚠ 이벤트 루프를 막으면 *모든* 클라이언트의 위임 왕복·heartbeat·중지 요청이 함께 멈춘다
    (리포 불변식). 동기 호출은 예외 없이 `asyncio.to_thread` 안에 둔다.
    """
    def _get() -> FetchResult:
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return int(resp.status), resp.read(), ""
        except urllib.error.HTTPError as e:
            return int(e.code), e.read() or b"", ""
        except Exception as e:                   # noqa: BLE001 — DNS·타임아웃·거부 등
            return 0, b"", str(e)

    return await asyncio.to_thread(_get)


@dataclass(frozen=True)
class Capabilities:
    """UI 렌더링 규칙 — 설정 패널이 프로바이더 이름 대신 이 플래그를 본다.

    `session_init.config.providers[].capabilities`로 클라에 그대로 내려간다.

    ⚠ `needs_api_key`는 UI 표시뿐 아니라 **실행 시 `ANTHROPIC_API_KEY` 주입 여부**도 결정할
      예정이다(Phase 2 / ADR-0002). 두 판단이 갈라지면 vLLM 요청에 OpenAI 키가 실려 사내
      엔드포인트로 외부 자격증명이 샌다 — 반드시 이 한 값에서 파생시킬 것.

    ⚠ 여기 남는 플래그는 **프로바이더마다 실제로 다른 것**뿐이다(ADR-0005). 전과 달리
      Base URL은 항상 서버 `.env`가 유일한 출처이고 모델은 항상 텍스트 입력이므로,
      `editable_base_url`·`supports_model_listing`은 폐기했다. 모든 프로바이더가 같은 값을
      갖는 플래그를 되살리지 말 것 — 분기 없는 분기는 UI와 서버를 함께 흔들 뿐이다.
    """
    needs_api_key: bool = False           # API Key 입력란을 보일지
    exposes_endpoint: bool = False        # 엔드포인트 주소를 클라에 알려도 되는지

    def as_dict(self) -> dict:
        return {
            "needs_api_key": self.needs_api_key,
            "exposes_endpoint": self.exposes_endpoint,
        }


@dataclass(frozen=True)
class ResolvedTarget:
    """실제 호출에 쓸 접속 정보 — 서버 `.env`(엔드포인트) + 클라 입력(모델·키)의 병합 결과.

    `base_url`은 **OpenAI 호환 루트(`.../v1`)로 정규화**된 값이다. `.env`의 vLLM URL은
    `http://host:8080`처럼 `/v1` 없이, OpenAI는 `https://api.openai.com/v1`처럼 포함해
    적히는데 그 불일치를 여기서 흡수한다(호출부는 항상 `{base_url}/models`로 붙이면 된다).
    """
    provider: str
    base_url: str
    api_key: str
    model: str
    # 키가 **어디서 왔는가** — "client" | "env" | ""(양쪽 다 없음). 진단 전용이며 실행 동작을
    # 바꾸지 않는다. 존재 이유: 키가 비어 실패했을 때 "사용자가 입력을 안 한 것"과 "입력했지만
    # 클라에서 서버까지 오지 못한 것"을 구분할 수단이 없었다. `.env` 폴백이 있는 동안에는 그
    # 구분이 필요 없었지만(어느 쪽이 비어도 `.env`가 받아냈다), 폴백을 비우는 순간 이것이
    # 유일한 판별 정보가 된다.
    api_key_source: str = ""

    def redacted(self) -> dict:
        """로그·진단용 — API Key는 절대 원문으로 남기지 않는다."""
        return {
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "api_key": f"***{self.api_key[-4:]}" if self.api_key else "",
            "api_key_source": self.api_key_source or "(none)",
        }


def normalize_base_url(url: str) -> str:
    """OpenAI 호환 루트로 정규화 — 끝의 `/` 제거 후 `/v1`이 없으면 붙인다.

    빈 문자열은 빈 문자열 그대로 둔다 — `.env` 미설정을 "빈칸"으로 유지하기 위함이며,
    호출부가 `if not base_url`로 미설정을 판별할 수 있어야 한다.
    """
    u = (url or "").strip().rstrip("/")
    if not u:
        return ""
    return u if u.endswith("/v1") else f"{u}/v1"


class LLMProvider(ABC):
    """프로바이더 계약. 서브클래스는 `.env` 기본값 조회와 capabilities만 선언하면 된다."""

    id: ClassVar[str] = ""
    label: ClassVar[str] = ""
    capabilities: ClassVar[Capabilities] = Capabilities()

    def __init__(self, fetch: Fetcher | None = None):
        self._fetch: Fetcher = fetch or urllib_fetch

    # ── `.env` 기본값 (config가 SSOT — 서브클래스는 읽기만 한다) ──

    @abstractmethod
    def env_base_url(self) -> str:
        """이 프로바이더의 엔드포인트. **유일한 출처**다(ADR-0005).

        클라 입력으로 덮어쓸 수 없다 — 설정 패널에는 읽기 전용 표시로만 내려간다.
        """

    def env_models(self) -> list[str]:
        """설정 패널에 **선택지로 내려보낼** 모델 목록. 비면 UI는 텍스트 입력을 쓴다.

        출처는 서버 `.env`뿐이다 — 조회(LiteLLM `/v1/models`)를 되살리지 말 것. 목록과
        연결 테스트가 서로 다른 백엔드를 보고 **다른 말을 하던 것**이 옛 힌트를 폐기한
        이유였다(ADR-0005 §3). `.env` 목록은 조회가 아니라 **운영자의 선언**이라
        네트워크 실패로 선택 자체가 불가능해지는 경로가 없다(ADR-0006).
        """
        return []

    def env_model(self) -> str:
        """기본 모델 = 목록의 첫 항목. 목록이 없는 프로바이더는 서브클래스가 재정의한다."""
        models = self.env_models()
        return models[0] if models else ""

    def env_api_key(self) -> str:
        return ""

    def env_max_context_tokens(self) -> int:
        """이 프로바이더가 실제로 서빙 중인 컨텍스트 길이(토큰). 0이면 모른다 = CLI에 창을 주입하지 않는다.

        프로바이더와 `.env` 노브의 짝은 서브클래스가 선언한다. 선언하지 않은 프로바이더는 주입 없이 CLI 기본
        (200k 가정)으로 돈다 — 지금 동작 그대로다(ADR-0009).
        """
        return 0

    # ── 해석 ──

    def resolve(self, cfg: dict | None = None) -> ResolvedTarget:
        """클라 provider_config + `.env` → 실제 접속 정보.

        규칙이 항목마다 다르다(ADR-0005):

        - **base_url**: 언제나 서버 `.env`. 클라가 무엇을 보내든 무시한다 — 엔드포인트는
          서버 사내망 사실이고 클라가 알 수도, 바꿀 이유도 없다. (구버전 vsix가 아직
          `base_url`·`vllm_url`·`openai_base_url`을 보내지만 여기서 조용히 버려지고,
          그 결과 stale 값이 서버 `.env`를 이기던 회귀가 구조적으로 사라진다.)
        - **model·api_key**: 클라가 값을 주면 그 값, 비었으면 `.env`.

        연결 테스트와 실행이 이 함수를 공유하므로 "테스트는 통과하는데 실행은 다른 데로
        나간다"가 구조적으로 생길 수 없다.
        """
        cfg = cfg or {}
        client_key = (cfg.get("api_key") or "").strip()
        env_key = self.env_api_key()
        return ResolvedTarget(
            provider=self.id,
            base_url=normalize_base_url(self.env_base_url()),
            api_key=client_key or env_key,
            model=(cfg.get("model") or "").strip() or self.env_model(),
            api_key_source="client" if client_key else ("env" if env_key else ""),
        )

    def ui_meta(self) -> dict:
        """설정 패널에 내려보낼 메타. `.env`가 비면 default_*도 빈 문자열로 나가고,
        클라는 그대로 빈칸을 보인다.

        `default_url`은 **읽기 전용 표시용**이고, `capabilities.exposes_endpoint`가 False인
        프로바이더에서는 **아예 내려보내지 않는다**(빈 문자열). UI에서 숨기기만 하면 주소는
        여전히 webview에 도달하므로(개발자 도구에서 그대로 보인다), 감출 값이라면 **보내지
        않는 것**이 유일하게 의미 있는 조치다. 사내망 vLLM 주소가 그 대상이다.

        ⚠ 그 결과 클라는 "미설정"과 "비공개"를 구분할 수 없다 — 의도한 바다. 엔드포인트
          미설정은 UI 문구가 아니라 **연결 테스트**가 알려야 할 사실이고(`list_models`가
          "Base URL이 비어 있습니다"를 반환), 진단 경로를 두 곳으로 늘리지 않는다.

        `default_model`은 **재연결 때마다 UI 모델 칸을 되돌리는 기준값**이기도 하다.
        그래서 프로바이더 `.env`가 비어 있으면 `DEEPASSIST_MODEL`(실행이 실제로 쓰는 최종
        폴백)을 보여준다 — 빈칸을 보여주면 "무엇으로 도는지 모르는" 상태가 된다.
        ⚠ 단 `DEEPASSIST_MODEL`에도 하드코딩 기본값은 없다. 셋 다 비면 `default_model`은
        **빈 문자열**이고 UI도 빈칸이다 — 그게 사실이기 때문이다(실행도 비어 있다).
        여기서 그럴듯한 이름을 채워 넣으면 UI가 보여주는 모델과 실행 모델이 갈린다.

        `models`는 **선택지 목록**이다(ADR-0006). 비어 있지 않으면 클라가 드롭다운을,
        비어 있으면 종전대로 텍스트 입력을 그린다 — 별도 capability 플래그를 두지 않는
        이유는 "목록이 있는가"가 이미 프로바이더마다 다른 **데이터**이고, 같은 사실을
        플래그로 한 번 더 말하면 둘이 어긋날 수 있기 때문이다(ADR-0005 §5).
        ⚠ `default_model`은 언제나 이 목록 안에 있어야 한다 — 목록 밖 값을 기본으로
        내려보내면 클라 드롭다운이 그것을 표시할 수 없어 **UI가 보여주는 모델과 실행
        모델이 갈린다.** `env_model()`이 목록의 첫 항목을 쓰는 것이 그 보장이다.

        ⚠ `default_api_key`는 **비밀을 webview로 내보낸다.** 다중 사용자 서버에서는
          `.env OPENAI_API_KEY`를 비워 두고 각 사용자가 자기 키를 입력하게 할 것 —
          채워 두면 접속한 모든 클라이언트에 소유자 키가 전달되고, 아무도 바꾸지 않으면
          전원이 소유자 예산을 쓴다(운영 지침은 README·.env.sample 참조).
        """
        from .. import config
        return {
            "id": self.id,
            "label": self.label,
            "visible": True,
            "enabled": True,
            "default_url": self.env_base_url() if self.capabilities.exposes_endpoint else "",
            "default_model": self.env_model() or config.DEEPASSIST_MODEL,
            "models": list(self.env_models()),
            "default_api_key": self.env_api_key(),
            "has_env_api_key": bool(self.env_api_key()),
            "capabilities": self.capabilities.as_dict(),
        }

    # ── 조회 ──

    async def _get_json(self, url: str, target: ResolvedTarget,
                        timeout: float = DEFAULT_TIMEOUT) -> tuple[dict | None, str]:
        """GET → (parsed, error). error가 빈 문자열이면 성공."""
        headers = {"Accept": "application/json"}
        if target.api_key:
            headers["Authorization"] = f"Bearer {target.api_key}"
        status, body, error = await self._fetch(url, headers, timeout)
        if error:
            return None, error
        if status >= 400:
            detail = body.decode("utf-8", "replace")[:200]
            return None, f"HTTP {status}: {detail}" if detail else f"HTTP {status}"
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            return None, f"응답 파싱 실패: {e}"
        return (parsed if isinstance(parsed, dict) else None), ""

    @abstractmethod
    async def list_models(self, target: ResolvedTarget) -> tuple[list[str], str]:
        """(모델 id 목록, 에러문자열). error가 빈 문자열이면 성공."""

    @abstractmethod
    async def test_connection(self, target: ResolvedTarget) -> tuple[bool, str]:
        """(ok, 사용자에게 보일 메시지)."""
