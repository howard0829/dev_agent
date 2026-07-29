"""서버직접 SDK MCP 도구 — 문서 RAG/knowledge (§4.2, §10).

서버에서 직접 실행되며 클라 위임하지 않는다. 리포 루트 `rag/` 모듈(dev_agent_client
재사용)의 검색 API에 연결한다. 벡터 DB는 서버의 `KNOWLEDGE_BASE_DIR`(기본
`~/.deepassist/knowledge`)를 그대로 검색한다. 코드 RAG는 폐기되어 마크다운 문서 검색만 제공한다.

rag 의존성(langchain·faiss·sentence-transformers 등) 미설치 시에도 서버가
죽지 않도록 지연 import + graceful 메시지로 처리한다.
"""

from __future__ import annotations

import logging
from typing import Any

from claude_agent_sdk import create_sdk_mcp_server, tool

from . import registry

logger = logging.getLogger(__name__)


def _rag():
    """rag.search 모듈 지연 import. Returns (module, err). 실패 시 (None, 사유)."""
    try:
        from rag import search as rag_search  # 리포 루트 rag/ (sys.path=repo root)
        return rag_search, ""
    except Exception as e:  # noqa: BLE001
        return None, str(e)


def _text(text: str) -> dict:
    return {"content": [{"type": "text", "text": text}]}


def _call(fn_name: str, **kwargs) -> dict:
    mod, err = _rag()
    if mod is None:
        return _text(f"[knowledge] RAG 사용 불가 (의존성 미설치?): {err}")
    fn = getattr(mod, fn_name, None)
    if fn is None:
        return _text(f"[knowledge] rag.search.{fn_name} 없음")
    try:
        return _text(fn(**kwargs))
    except Exception as e:  # noqa: BLE001
        logger.warning("knowledge.%s 오류: %s", fn_name, e)
        return _text(f"[knowledge] {fn_name} 오류: {e}")


def _make_knowledge_tool(spec: registry.KnowledgeTool):
    """레지스트리 스펙 하나를 서버직접 @tool 로 만든다.

    도구는 단일 인자를 받아 그 값을 rag.search의 해당 함수에 같은 이름으로 전달한다
    (rag_search만 top_k=6 등 extra_kwargs 추가). 기존 개별 정의와 동작 동일.
    """
    param = next(iter(spec.params))   # 단일 인자명 (query/symbol/file_path/function_name)

    async def _handler(args: dict[str, Any], _spec: registry.KnowledgeTool = spec,
                       _param: str = param) -> dict:
        return _call(_spec.rag_fn, **{_param: args.get(_param, ""), **_spec.extra_kwargs})
    _handler.__name__ = spec.name
    return tool(spec.name, spec.description, spec.params)(_handler)


def build_knowledge_server(session=None):
    """지식(RAG) 도구 목록은 tools/registry.KNOWLEDGE(SSOT)에서 파생한다."""
    tools = [_make_knowledge_tool(spec) for spec in registry.KNOWLEDGE]
    return create_sdk_mcp_server(name="knowledge", version="0.1.0", tools=tools)
