"""도구 계층 — 위임형(클라) / 서버직접 SDK MCP 도구."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def note_tool_output_size(tool: str, size: int, detail: str = "") -> None:
    """도구 결과 크기를 남긴다 — **모든 도구 결과가 지나는 한 곳**(2026-09-03 사고).

    ## 왜 필요한가

    도구 결과는 SDK stdin → CLI → **CLI stdout의 NDJSON 프레임**으로 되돌아온다. 그 프레임이
    SDK 전송 계층의 누적 상한(`config.SDK_MAX_BUFFER_BYTES`, SDK 기본 1MB)을 넘으면 리더
    태스크가 죽고 **재동기화 없이 그 턴의 스트림 전체가 끝난다.** 2026-09-03 대규모 코드 리뷰
    중 실제로 그랬는데, 예외에는 길이만 실려 오고 **어떤 도구의 결과였는지가 남지 않아**
    원인을 확정할 수 없었다(상한을 넘긴 버퍼는 SDK가 그 자리에서 버린다).

    그래서 결과를 돌려주기 **직전에** 크기를 남긴다. 이 한 줄이 다음 재발 때
    "① 프레임 하나가 컸다" 와 "② 파서 누적 desync" 를 가르는 판별 수단이다
    (판정 절차: `docs/observability/sdk-stream-broken.html`).

    ⚠ **자르지 않는다.** 관측만 한다 — 자르는 것은 별건이고, 자를 때는 잘렸다는 사실을 결과
      본문에 함께 실어야 한다(모델이 못 본 것을 모른 채 답하면 더 나쁘다).
    ⚠ 임계 초과는 **WARNING**이다. 기본 로그 레벨이 WARNING이라, INFO로 두면 정작 사고가 난
      배포에서 보이지 않는다.
    ⚠ **config는 함수 안에서 import한다 — 최상단으로 끌어올리지 말 것.** `config.py`가 도구
      분류의 SSOT로 `from .tools import registry`를 하므로, 이 패키지가 최상단에서 config를
      import하면 순환이 된다(부분 초기화된 모듈을 붙잡게 되어, 나중에 상수 하나만 위치를
      옮겨도 ImportError로 서버가 안 뜬다).
    """
    from .. import config

    if size >= config.TOOL_OUTPUT_WARN_CHARS:
        logger.warning(
            "도구 출력이 크다 ← %s%s: %d자 — SDK stdout 프레임 상한(%d바이트)에 근접/초과할 수 "
            "있다. 스트림이 끊기면(sdk_stream_broken) 이 줄이 첫 용의자다",
            tool, f" {detail}" if detail else "", size, config.SDK_MAX_BUFFER_BYTES)
