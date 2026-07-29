"""서버직접 SDK MCP 도구 — 문서 RAG/knowledge (§4.2, §10).

서버에서 직접 실행되며 클라 위임하지 않는다. 리포 루트 `rag/` 모듈(dev_agent_client
재사용)의 검색 API에 연결한다. 벡터 DB는 서버의 `KNOWLEDGE_BASE_DIR`(기본
`~/.deepassist/knowledge`)를 그대로 검색한다. 코드 RAG는 폐기되어 마크다운 문서 검색만 제공한다.

rag 의존성(langchain·faiss·sentence-transformers 등) 미설치 시에도 서버가
죽지 않도록 지연 import + graceful 메시지로 처리한다.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

from claude_agent_sdk import create_sdk_mcp_server, tool

from . import registry

logger = logging.getLogger(__name__)

# ── 동시 접속 안전장치 (서버는 단일 이벤트 루프에 다수 클라이언트를 태운다) ──
# rag 검색은 **동기 CPU 작업**이다(FAISS 조회 + CrossEncoder 리랭킹, 첫 호출은 모델 로드까지).
# 이벤트 루프에서 그대로 부르면 그 시간 동안 **모든 클라이언트**의 WS 수신 루프·위임 왕복·
# heartbeat·중지 요청이 함께 멈춘다(측정: 2s 검색 = 루프 지연 2.05s). 그래서 스레드로 offload한다.
#
# 게다가 `rag/`는 **락 없는 모듈 전역 상태**를 쓴다 — `rag.search._rag_cache`(DB 캐시)와
# `rag.base._reranker_model`(리랭커). 여러 스레드가 동시에 캐시 미스를 내면 같은 인덱스/모델을
# 중복 로드하고 딕셔너리를 동시에 갱신한다. `rag/`는 재사용 코드라 손대지 않고, 이쪽에서
# 동시 실행을 1건으로 직렬화해 막는다. (검색은 큐잉되지만 이벤트 루프는 계속 돈다.)
#
# 직렬화는 **스레드 락**으로 한다(asyncio.Semaphore 아님) — SDK가 in-process MCP handler를
# WSHandler와 **다른 이벤트 루프/스레드**에서 호출할 수 있기 때문(ws/bridge.py 참조).
# 루프에 묶인 동기화 객체는 그 경우 깨진다. threading.Lock은 루프에 무관하다.
_rag_lock = threading.Lock()


def _rag():
    """rag.search 모듈 지연 import. Returns (module, err). 실패 시 (None, 사유)."""
    try:
        from rag import search as rag_search  # 리포 루트 rag/ (sys.path=repo root)
        return rag_search, ""
    except Exception as e:  # noqa: BLE001
        return None, str(e)


def _text(text: str) -> dict:
    return {"content": [{"type": "text", "text": text}]}


def _call_sync(fn_name: str, **kwargs) -> dict:
    """스레드에서 실행되는 실제 rag 호출.

    락 범위를 **rag 호출에만** 좁힌다. 지연 import(langchain·faiss·sentence-transformers
    로딩)는 무겁지만 파이썬 자체 import 락으로 이미 스레드 안전하므로, 여기까지 우리 락으로
    묶으면 첫 호출이 끝날 때까지 뒤따르는 요청이 불필요하게 줄서게 된다.
    보호가 필요한 건 `rag/`의 락 없는 전역 상태(`_rag_cache`·`_reranker_model`)뿐이다.
    """
    mod, err = _rag()                       # ← 락 밖 (import는 파이썬이 직렬화한다)
    if mod is None:
        return _text(f"[knowledge] RAG 사용 불가 (의존성 미설치?): {err}")
    fn = getattr(mod, fn_name, None)
    if fn is None:
        return _text(f"[knowledge] rag.search.{fn_name} 없음")
    try:
        with _rag_lock:                     # ← 전역 캐시/모델을 만지는 구간만 직렬화
            return _text(fn(**kwargs))
    except Exception as e:  # noqa: BLE001
        logger.warning("knowledge.%s 오류: %s", fn_name, e)
        return _text(f"[knowledge] {fn_name} 오류: {e}")


async def _call(fn_name: str, **kwargs) -> dict:
    """이벤트 루프를 막지 않고 rag를 호출한다(스레드 offload).

    ⚠ 이벤트 루프에서 동기로 부르지 말 것 — 다중 클라이언트 전체가 멈춘다(위 주석 참조).
    """
    return await asyncio.to_thread(_call_sync, fn_name, **kwargs)


def _make_knowledge_tool(spec: registry.KnowledgeTool):
    """레지스트리 스펙 하나를 서버직접 @tool 로 만든다.

    도구는 단일 인자를 받아 그 값을 rag.search의 해당 함수에 같은 이름으로 전달한다
    (rag_search만 top_k=6 등 extra_kwargs 추가). 기존 개별 정의와 동작 동일.
    """
    param = next(iter(spec.params))   # 단일 인자명 (query/symbol/file_path/function_name)

    async def _handler(args: dict[str, Any], _spec: registry.KnowledgeTool = spec,
                       _param: str = param) -> dict:
        return await _call(_spec.rag_fn, **{_param: args.get(_param, ""), **_spec.extra_kwargs})
    _handler.__name__ = spec.name
    return tool(spec.name, spec.description, spec.params)(_handler)


def build_knowledge_server(session=None):
    """지식(RAG) 도구 목록은 tools/registry.KNOWLEDGE(SSOT)에서 파생한다."""
    tools = [_make_knowledge_tool(spec) for spec in registry.KNOWLEDGE]
    return create_sdk_mcp_server(name="knowledge", version="0.1.0", tools=tools)
