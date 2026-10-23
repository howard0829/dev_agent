"""서버직접 SDK MCP 도구 — 문서 RAG/knowledge (§4.2, §10).

서버에서 직접 실행되며 클라 위임하지 않는다. 리포 루트 `rag/` 모듈(dev_agent_client
재사용)의 검색 API에 연결한다. 벡터 DB는 서버의 `KNOWLEDGE_BASE_DIR`(기본
`~/.deepassist/knowledge`)를 그대로 검색한다. 코드 RAG는 폐기되어 마크다운 문서 검색만 제공한다.

rag 의존성(langchain·faiss·langchain-openai 등) 미설치 시에도 서버가
죽지 않도록 지연 import + graceful 메시지로 처리한다.

임베딩·리랭커는 **OpenAI 호환 원격 엔드포인트**(LiteLLM 게이트웨이)를 쓴다. 그 API Key는
**사용자가 설정 패널에 저장한 키(현재 프로바이더와 무관, `provider_config.rag_api_key`)가 있으면 그 키,
없으면 서버 게이트웨이 키**(`config.LITELLM_PROXY_KEY`)다(`_rag_api_key`, ADR-0016 — ADR-0012를 대체).
실운영 게이트웨이가 공용 키 `DEEPASSIST_LITELLM_KEY`를 거부해(401) 사용자 키만이 통과했고, vLLM처럼
키 입력란이 없는 프로바이더를 골라도 다른 칸에 저장한 키는 유효하므로 클라가 따로 실어 보낸다. rag 자체는 폴백 키를
두지 않으므로(키의 출처는 호출자가 정한다) 둘 다 비면 안내 문자열이 돌아온다.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

from claude_agent_sdk import create_sdk_mcp_server, tool

from . import note_tool_output_size, registry

logger = logging.getLogger(__name__)

# ── 동시 접속 안전장치 (서버는 단일 이벤트 루프에 다수 클라이언트를 태운다) ──
# rag 검색은 **동기 블로킹 작업**이다(FAISS 조회 + 임베딩·리랭커 HTTP 왕복).
# 이벤트 루프에서 그대로 부르면 그 시간 동안 **모든 클라이언트**의 WS 수신 루프·위임 왕복·
# heartbeat·중지 요청이 함께 멈춘다(측정: 2s 검색 = 루프 지연 2.05s). 그래서 스레드로 offload한다.
#
# 게다가 `rag/`는 **락 없는 모듈 전역 상태**를 쓴다 — `rag.search._rag_cache`(DB 캐시).
# 여러 스레드가 동시에 캐시 미스를 내면 같은 인덱스를 중복 로드하고 딕셔너리를 동시에
# 갱신한다. `rag/`는 재사용 코드라 손대지 않고, 이쪽에서 동시 실행을 1건으로 직렬화해 막는다.
# (검색은 큐잉되지만 이벤트 루프는 계속 돈다.)
#
# ⚠ 자격증명은 이 캐시에 **들어 있지 않다** — 임베딩 프록시가 호출 시점의 활성 Config에서
#   키를 얻는다(`rag/base.py`의 `_RuntimeEmbeddings`). 지금은 모든 세션이 같은 게이트웨이
#   키를 쓰지만, `rag/`는 재사용 패키지라 호출 단위 격리를 그대로 유지한다(사용자별 키를
#   넘기는 호출자가 다시 생겨도 캐시가 키를 섞지 않는다).
#
# 직렬화는 **스레드 락**으로 한다(asyncio.Semaphore 아님) — SDK가 in-process MCP handler를
# WSHandler와 **다른 이벤트 루프/스레드**에서 호출할 수 있기 때문(ws/bridge.py 참조).
# 루프에 묶인 동기화 객체는 그 경우 깨진다. threading.Lock은 루프에 무관하다.
_rag_lock = threading.Lock()


def _rag():
    """rag.search 모듈 지연 import. Returns (module, err). 실패 시 (None, 사유)."""
    try:
        from rag import search as rag_search
        return rag_search, ""
    except Exception as e:  # noqa: BLE001
        return None, str(e)


def _text(text: str) -> dict:
    return {"content": [{"type": "text", "text": text}]}


def _call_sync(fn_name: str, key_source: str = "", **kwargs) -> dict:
    """스레드에서 실행되는 실제 rag 호출.

    락 범위를 **rag 호출에만** 좁힌다. 지연 import(langchain·faiss 로딩)는 무겁지만
    파이썬 자체 import 락으로 이미 스레드 안전하므로, 여기까지 우리 락으로 묶으면 첫
    호출이 끝날 때까지 뒤따르는 요청이 불필요하게 줄서게 된다.
    보호가 필요한 건 `rag/`의 락 없는 전역 상태(`_rag_cache`)뿐이다.

    `key_source`는 rag에 넘기지 않고 오류 로그에만 붙인다 — 임베딩 401이 났을 때 어느 키가
    나갔는지(`client`/`gateway`)가 로그에 없으면 설정 패널과 `.env` 중 어디를 고칠지 알 수 없다
    (2026-10-23 실운영 신고가 그랬다). 키 원문은 어디에도 남기지 않는다 — 오류 문구에 키가 섞여
    오면(게이트웨이가 받은 키를 되돌려 적는 경우) `_scrub`이 지운다.

    ## 실패는 두 경로로 온다

    1. rag 함수가 예외를 던진다 → `except`.
    2. rag 함수가 **문자열로** 실패를 돌려준다 — `rag.search.search_knowledge`는 예외를 던지지 않고 `❌ …` 안내를
       반환하며, 실패 사유는 반환값의 `error` 속성에 싣는다(`rag.search.SearchText`). 임베딩 401은 이 경로다.
       ⚠ 예전에는 1만 봤다 — 401이 2로 와서 키 출처 로그가 **한 번도** 남지 않았다(2026-10-23 실측, 운영 레벨
       WARNING에서는 401의 흔적이 서버 로그에 아예 없었다). `error`가 없는 반환(구버전 rag·정상 결과)은 종전과 같다.
    """
    mod, err = _rag()
    if mod is None:
        return _text(f"[knowledge] RAG 사용 불가 (의존성 미설치?): {err}")
    fn = getattr(mod, fn_name, None)
    if fn is None:
        return _text(f"[knowledge] rag.search.{fn_name} 없음")
    key = kwargs.get("api_key") or ""
    try:
        with _rag_lock:
            output = fn(**kwargs)
    except Exception as e:  # noqa: BLE001
        logger.warning("knowledge.%s 오류(키 출처=%s): %s", fn_name, key_source or "(없음)", _scrub(str(e), key))
        return _text(f"[knowledge] {fn_name} 오류: {e}")
    error = getattr(output, "error", None)
    if error:
        logger.warning("knowledge.%s 실패(키 출처=%s): %s", fn_name, key_source or "(없음)", _scrub(str(error), key))
    note_tool_output_size(f"rag.{fn_name}", len(output), str(kwargs.get("query", ""))[:80])
    return _text(str(output))


def _scrub(text: str, key: str) -> str:
    """로그에 남길 문구에서 키 원문을 지운다. 짧은 키(8자 미만)는 일반 단어와 겹칠 수 있어 지우지 않는다 — 그런 키는 실키가 아니다."""
    return text.replace(key, "***") if key and len(key) >= 8 else text


async def _call(fn_name: str, **kwargs) -> dict:
    """이벤트 루프를 막지 않고 rag를 호출한다(스레드 offload).

    ⚠ 이벤트 루프에서 동기로 부르지 말 것 — 다중 클라이언트 전체가 멈춘다(위 주석 참조).
    """
    return await asyncio.to_thread(_call_sync, fn_name, **kwargs)


RAG_KEY_SOURCE_CLIENT = "client"
RAG_KEY_SOURCE_GATEWAY = "gateway"


def _rag_api_key(session) -> tuple[str, str]:
    """rag 임베딩·리랭커에 쓸 (API Key, 출처). 출처는 로그용 라벨이다.

    ## 결정 순서 (ADR-0016)

    1. `provider_config["rag_api_key"]` — 클라가 **현재 프로바이더와 무관하게** 패널에 저장된 키 중 하나를
       실어 보낸다(`ws-client.ts` `ragApiKey`: 현재 프로바이더 키 → 없으면 저장된 키). vLLM처럼 입력란이
       없는 프로바이더를 골라도 OpenAI 칸에 저장해 둔 키가 여기로 온다. 클라 v1.2.2+.
    2. `provider_config["api_key"]` — 현재 프로바이더의 키. ①이 없는 **구버전 클라** 호환.
    3. `config.LITELLM_PROXY_KEY` — 서버 `.env`의 게이트웨이 키. 저장된 키가 하나도 없을 때.

    ①②는 출처 `client`, ③은 `gateway`.

    ## 왜 이 순서인가

    ADR-0012(2026-09-16)는 ③만 썼다 — vLLM 사용자가 "설정 패널에서 키를 입력하세요"라는 따를 수 없는
    안내만 받던 것을 고치기 위해서였다. 그런데 실운영(2026-10-23)에서는 게이트웨이가 공용 키
    `DEEPASSIST_LITELLM_KEY`를 거부해(임베딩 401) 문서 검색이 전원에게 죽었고, 사용자가 패널에 넣은 키로는
    통과했다 — 그 배포에서 사용자 키는 벤더 키가 아니라 **게이트웨이가 발급한 사용자별 키**다(각자 과금).
    그 키는 어느 프로바이더를 골랐든 유효하므로, 클라가 프로바이더 칸과 별개로 ①에 실어 보내고 서버는 그것을
    우선한다. ADR-0012가 기각했던 안이지만 기각 근거("벤더 키가 사내 게이트웨이로 샌다")는 사용자 키가 벤더
    키인 배포에만 성립한다 — 한계는 ADR-0016 "결과"에 적었다.

    - ①을 `api_key`에 섞지 않는 이유: 그 칸은 LLM 실행·연결 테스트(`llm/base.py`)가 **프로바이더 엔드포인트**로
      보내는 값이라 vLLM에 OpenAI 키가 실려 나간다(ADR-0002·0005). 이 함수 밖에서는 ①을 읽지 않는다.
    - `llm_registry.resolve()`를 쓰지 않는다 — 그 폴백은 `.env`의 **벤더 키**(`OPENAI_API_KEY`)라
      서버 운영자의 벤더 키가 게이트웨이로 나가게 된다.
    - **호출 시점에** 읽는다 — `provider_config`는 `user_message`마다 갱신되므로(`Session.update_from_user_message`)
      도구 생성 시점에 굳히면 턴 사이에 바꾼 키가 다음 턴에 반영되지 않는다.
    - 서브에이전트는 같은 세션의 handler를 부르므로 같은 사용자의 키를 본다(호출자 구분 불필요).
    """
    from .. import config
    cfg = getattr(session, "provider_config", None) or {}
    if isinstance(cfg, dict):
        for field in ("rag_api_key", "api_key"):
            client_key = (cfg.get(field) or "").strip() if isinstance(cfg.get(field), str) else ""
            if client_key:
                return client_key, RAG_KEY_SOURCE_CLIENT
    return config.LITELLM_PROXY_KEY, RAG_KEY_SOURCE_GATEWAY


def _make_knowledge_tool(spec: registry.KnowledgeTool, session):
    """레지스트리 스펙 하나를 서버직접 @tool 로 만든다.

    도구는 단일 인자를 받아 그 값을 rag.search의 해당 함수에 같은 이름으로 전달한다
    (rag_search만 top_k 등 extra_kwargs 추가). 여기에 API Key를 얹는다 — 세션 객체만 닫아 두고
    키는 **호출 시점에** `_rag_api_key(session)`로 읽는다(도구 생성 시점이 아니라).
    """
    param = next(iter(spec.params))

    async def _handler(args: dict[str, Any], _spec: registry.KnowledgeTool = spec,
                       _param: str = param) -> dict:
        api_key, source = _rag_api_key(session)
        return await _call(_spec.rag_fn, api_key=api_key, key_source=source,
                           **{_param: args.get(_param, ""), **_spec.extra_kwargs})
    _handler.__name__ = spec.name
    return tool(spec.name, spec.description, spec.params)(_handler)


def build_knowledge_server(session):
    """지식(RAG) 도구 목록은 tools/registry.KNOWLEDGE(SSOT)에서 파생한다.

    세션을 받는다 — 문서 검색 자격증명의 1순위가 그 세션 사용자의 설정 패널 키라서(ADR-0016).
    세션에서 읽는 것은 `provider_config`의 `rag_api_key`·`api_key` 둘뿐이고 보관하지 않는다(`_rag_api_key`).
    """
    tools = [_make_knowledge_tool(spec, session) for spec in registry.KNOWLEDGE]
    return create_sdk_mcp_server(name="knowledge", version="0.1.0", tools=tools)
