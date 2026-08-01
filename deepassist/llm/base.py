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
        except urllib.error.HTTPError as e:      # 4xx/5xx는 통신 성공 — 본문을 살려 전달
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
    """
    needs_api_key: bool = False           # API Key 입력란을 보일지
    supports_model_listing: bool = False  # 라이브 모델 조회(셀렉트) vs 모델명 직접 입력
    editable_base_url: bool = True        # Base URL 입력란을 보일지

    def as_dict(self) -> dict:
        return {
            "needs_api_key": self.needs_api_key,
            "supports_model_listing": self.supports_model_listing,
            "editable_base_url": self.editable_base_url,
        }


@dataclass(frozen=True)
class ResolvedTarget:
    """실제 호출에 쓸 접속 정보 — 클라 입력과 서버 `.env`를 병합한 결과.

    `base_url`은 **OpenAI 호환 루트(`.../v1`)로 정규화**된 값이다. `.env`의 vLLM URL은
    `http://host:8080`처럼 `/v1` 없이, OpenAI는 `https://api.openai.com/v1`처럼 포함해
    적히는데 그 불일치를 여기서 흡수한다(호출부는 항상 `{base_url}/models`로 붙이면 된다).
    """
    provider: str
    base_url: str
    api_key: str
    model: str

    def redacted(self) -> dict:
        """로그·진단용 — API Key는 절대 원문으로 남기지 않는다."""
        return {
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "api_key": f"***{self.api_key[-4:]}" if self.api_key else "",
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
    # 클라 provider_config에서 Base URL을 찾을 키 이름(우선순위 순).
    # ⚠ 현재 확장은 프로바이더마다 다른 키(`vllm_url`·`openai_base_url`)를 보낸다.
    #    `base_url`로의 통일은 Phase 3(클라 변경)이며, 그때까지 양쪽을 모두 받아들인다.
    client_url_keys: ClassVar[tuple[str, ...]] = ("base_url",)

    def __init__(self, fetch: Fetcher | None = None):
        # 테스트에서 네트워크 없이 스텁을 주입하기 위한 seam. 전역 상태를 두지 않으려고
        # 모듈 훅이 아니라 생성자 인자로 받는다.
        self._fetch: Fetcher = fetch or urllib_fetch

    # ── `.env` 기본값 (config가 SSOT — 서브클래스는 읽기만 한다) ──

    @abstractmethod
    def env_base_url(self) -> str:
        """설정 패널 초기 채움값이자 클라가 URL을 비워 보냈을 때의 폴백(원문)."""

    def env_model(self) -> str:
        return ""

    def env_api_key(self) -> str:
        return ""

    # ── 해석 ──

    def resolve(self, cfg: dict | None = None) -> ResolvedTarget:
        """클라 provider_config + `.env` → 실제 접속 정보.

        규칙은 하나다: **클라가 값을 주면 그 값, 비었으면 `.env`.** URL·Key·모델 셋 다 같은
        규칙을 따르므로, 연결 테스트와 실행이 이 함수를 공유하는 한 "테스트는 통과하는데
        실행은 다른 데로 나간다"가 구조적으로 생길 수 없다.
        """
        cfg = cfg or {}
        raw_url = ""
        for key in self.client_url_keys:
            raw_url = (cfg.get(key) or "").strip()
            if raw_url:
                break
        return ResolvedTarget(
            provider=self.id,
            base_url=normalize_base_url(raw_url or self.env_base_url()),
            api_key=(cfg.get("api_key") or "").strip() or self.env_api_key(),
            model=(cfg.get("model") or "").strip() or self.env_model(),
        )

    def ui_meta(self) -> dict:
        """설정 패널에 내려보낼 메타. `.env`가 비면 default_*도 빈 문자열로 나가고,
        클라는 그대로 빈칸을 보인다.

        ⚠ `default_api_key`는 **비밀을 webview로 내보낸다.** 다중 사용자 서버에서는
          `.env OPENAI_API_KEY`를 비워 두고 각 사용자가 자기 키를 입력하게 할 것 —
          채워 두면 접속한 모든 클라이언트에 소유자 키가 전달되고, 아무도 바꾸지 않으면
          전원이 소유자 예산을 쓴다(운영 지침은 README·.env.sample 참조).
        """
        return {
            "id": self.id,
            "label": self.label,
            "visible": True,
            "enabled": True,
            "default_url": self.env_base_url(),
            "default_model": self.env_model(),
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
