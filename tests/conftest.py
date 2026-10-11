"""테스트 공통 설정.

## fastapi 스텁 — 왜 여기 있나

`deepassist/ws/bridge.py`가 `from fastapi import WebSocket`을 **타입 힌트 용도로만** import한다.
그런데 `deepassist.orchestrator` → `ws.session` → `ws.bridge` 사슬 때문에, 순수 로직
(`_classify_agent_error`·`_log_turn_summary` 등)을 검증하는 테스트조차 fastapi가 없으면
`ModuleNotFoundError`로 죽는다. 서버 실행 환경에는 항상 설치돼 있지만(`requirements.txt`),
`requirements-dev.txt`만 깔린 개발 환경에서는 없을 수 있다.

`setdefault`이므로 **실제 fastapi가 설치돼 있으면 그쪽이 그대로 쓰인다** — 스텁이 진짜를
가리지 않는다.

⚠ 이 스텁은 **import를 통과시키기 위한 것일 뿐**이다. WebSocket 동작(수신 루프·절단·
heartbeat)을 검증하는 테스트를 여기에 기대어 쓰지 말 것 — 그건 가짜 통과가 된다.
ws-transport 경로는 실제 `AsyncBridge`를 구동하는 하네스로 확인한다(`ws/CLAUDE.md`).
"""

from __future__ import annotations

import sys
import types

_fastapi_stub = types.ModuleType("fastapi")
_fastapi_stub.WebSocket = type("WebSocket", (), {})
_fastapi_stub.WebSocketDisconnect = type("WebSocketDisconnect", (Exception,), {})
sys.modules.setdefault("fastapi", _fastapi_stub)

# ── claude_agent_sdk 스텁 ─────────────────────────────────────────────────────
# `deepassist/tools/delegated.py`가 `from claude_agent_sdk import create_sdk_mcp_server, tool`을
# **모듈 최상단**에서 한다(위임 @tool 정의에 필요). 그런데 SDK는 서버 실행 환경에만 설치돼 있어
# (`requirements.txt`), 순수 로직(스풀 경로 판정 등)을 검증하는 테스트가 import에서 죽는다.
#
# `setdefault`이므로 **실제 SDK가 설치돼 있으면 그쪽이 그대로 쓰인다** — 스텁이 진짜를 가리지 않는다.
#
# ⚠ 이 스텁은 **import를 통과시키기 위한 것일 뿐**이다. `@tool` 스키마·`create_sdk_mcp_server`의
#   실제 계약(§11 미검증)을 여기에 기대어 검증하지 말 것 — 그건 가짜 통과가 된다.
#   SDK 연동은 실제 SDK를 깐 환경의 스모크 테스트로 확인한다.
_sdk_stub = types.ModuleType("claude_agent_sdk")
_sdk_stub.create_sdk_mcp_server = lambda **kw: kw
_sdk_stub.tool = lambda *a, **kw: (lambda fn: fn)
# `deepassist/hooks.py`가 훅을 조립할 때 쓴다. 필드는 SDK의 dataclass와 같은 이름(matcher · hooks)만 —
# 훅 이벤트·콜백 반환 형태의 실제 계약은 실 SDK·CLI로 확인한다(hooks.py 머리말 · 2026-10-11 실검증).
_sdk_stub.HookMatcher = type("HookMatcher", (), {
    "__init__": lambda self, matcher=None, hooks=None, timeout=None: self.__dict__.update(
        matcher=matcher, hooks=list(hooks or []), timeout=timeout)})
sys.modules.setdefault("claude_agent_sdk", _sdk_stub)
