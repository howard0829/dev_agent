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
