"""
rag/__main__.py — MarkdownRAG 테스트 실행

사용법:
    # 마크다운 문서로 DB 구축 (임베딩 호출에 API Key가 필요하다)
    python -m rag build /path/to/docs
    python -m rag build /path/to/spec.md --db /path/to/db --force

    # 구축된 DB에 바로 쿼리
    python -m rag query "검색할 내용"
    python -m rag query "TEL-3 설명" --db /path/to/db --top_k 4

    # 구축된 DB 목록 확인
    python -m rag list

    # 글자 단위로 색인된 BM25를 단어 단위로 다시 저장 (API Key 불필요)
    python -m rag migrate-bm25 --dry-run      # 대상만 확인
    python -m rag migrate-bm25                # KNOWLEDGE_BASE_DIR 아래 전부
    python -m rag migrate-bm25 --db /path/to/db

    # 인터랙티브 모드 (연속 쿼리)
    python -m rag interactive
    python -m rag interactive --db /path/to/db

    # TESTS 리스트 기반 테스트
    python -m rag             → 전체 테스트
    python -m rag markdown    → 마크다운 RAG만

⚠ API Key는 **실행할 때 따로 입력받는다**(getpass 프롬프트) — `list`·`migrate-bm25`는 임베딩을
  부르지 않아 예외다. `.env` 폴백은 없다. `--api-key`로 미리 줄 수도 있지만 셸 히스토리·`ps` 출력에
  남으므로 비대화형 실행(CI·파이프)에서만 쓸 것.
"""

import getpass
import logging
import os
import sys
from typing import List

from langchain_core.documents import Document

from rag.config import DEFAULT_TOP_K, KNOWLEDGE_BASE_DIR, auto_db_path, load_config, use_config
from rag.markdown import MarkdownRAG

# CLI 실행 시 로깅 출력 활성화
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)


_auto_db_path = auto_db_path   # 정의는 rag/config.py 하나(구축과 검색이 같은 디렉토리를 보게)


def _print_results(tag: str, query: str, docs: List[Document]) -> None:
    """검색 결과를 포맷팅하여 출력 (pinned/rerank_score 포함)"""
    pinned_count = sum(1 for d in docs if d.metadata.get("pinned"))
    print(f"\n{'='*60}")
    print(f"[{tag}] 🔍 쿼리: {query}")
    print(f"  📊 결과: {len(docs)}건 (pinned: {pinned_count}건)")
    print('='*60)
    for i, doc in enumerate(docs):
        meta = doc.metadata
        section = meta.get("section", "")
        page = meta.get("page", "")
        req_ids = meta.get("requirement_ids", [])
        req_info = f" | IDs: {', '.join(req_ids[:20])}" if req_ids else ""
        if len(req_ids) > 20:
            req_info += f" (+{len(req_ids)-20})"

        rag_tags = []
        if meta.get("pinned"):
            rag_tags.append("📌 pinned")
        rerank_score = meta.get("rerank_score")
        if rerank_score is not None:
            rag_tags.append(f"score: {rerank_score:.2f}")
        rag_info = f" [{', '.join(rag_tags)}]" if rag_tags else ""

        doc_name = meta.get("doc_name", "")
        doc_info = f" | 문서: {doc_name}" if doc_name else ""
        page_info = f" | 페이지: {page}" if page else ""
        section_info = f" | 섹션: {section}" if section else ""
        print(f"  결과 {i+1}{rag_info}{doc_info}{page_info}{section_info}{req_info}")

        content = doc.page_content
        if len(content) > 2000:
            content = content[:1000] + f"\n... (중략, 총 {len(content)}자) ...\n" + content[-500:]
        print(f"  내용:\n{content}")
        print(f"  {'-'*56}")


def _run_test_suite(rag, label: str, queries: List[dict]) -> None:
    """테스트 쿼리 목록을 순차 실행하고 결과 출력"""
    for i, q in enumerate(queries, 1):
        tag = f"{label} Test {i} - {q['tag']}"
        docs = rag.retrieve(q["query"], top_k=q.get("top_k", DEFAULT_TOP_K))
        _print_results(tag, q["query"], docs)


# ══════════════════════════════════════════════════════════════
# __main__ — MarkdownRAG 테스트 실행
# ══════════════════════════════════════════════════════════════

TESTS = [
    # ── 마크다운 RAG 테스트 예시 ──────────────────────────────
    # 아래 source/db_path 경로를 실제 환경에 맞게 변경하여 사용하세요.
    # {
    #     "type": "markdown",
    #     "label": "NVMe 2.3 Base Spec",
    #     "source": "/path/to/your/markdown/document.md",
    #     "db_path": "/path/to/knowledge/nvme23",
    #     "queries": [
    #         {"tag": "의미 검색",       "query": "큐(Queue)의 제출 및 완료 메커니즘은 어떻게 동작하나요?"},
    #         {"tag": "약어: RESERVS",  "query": "RESERVS"},
    #     ],
    # },
]

# ══════════════════════════════════════════════════════════════
# CLI 명령: build / query / list / interactive
# ══════════════════════════════════════════════════════════════

def _add_api_key_arg(parser) -> None:
    """`--api-key` 공통 인자(생략 시 실행할 때 입력받는다).

    ⚠ `.env` 폴백을 두지 않는다 — 서버 경로(설정 패널 입력값)와 규칙을 같게 유지하기
      위해서다. 공용 키를 `.env`에 깔아두면 다중 사용자 서버에서 전원이 소유자 예산을 쓴다.
    """
    parser.add_argument("--api-key", dest="api_key", default="",
                        help="임베딩·리랭커 API Key (생략하면 실행 시 입력받는다)")


def _require_api_key(api_key: str) -> str:
    """API Key를 확정한다. 인자로 안 주면 **따로 입력받는다.**

    기본을 대화형 입력으로 둔 이유: `--api-key sk-...`는 셸 히스토리와 `ps` 출력에 그대로
    남는다. `getpass`는 화면에도 찍지 않는다.
    ⚠ 비대화형(파이프·CI)에서는 입력을 받을 수 없으므로 그때는 `--api-key`를 쓸 것.
    """
    api_key = (api_key or "").strip()
    if api_key:
        return api_key
    try:
        api_key = getpass.getpass("API Key (임베딩·리랭커용): ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n취소됨.")
        sys.exit(1)
    if not api_key:
        print("❌ API Key가 필요합니다 (임베딩 호출에 쓰입니다). --api-key 로도 줄 수 있습니다.")
        sys.exit(1)
    return api_key


def _cmd_list() -> None:
    """구축된 모든 Knowledge DB 목록을 출력"""
    from rag.search import list_knowledge_dbs
    print(list_knowledge_dbs())


def _load_rag_from_db(db_path: str):
    """DB 경로에서 RAG 인스턴스를 로드"""
    db_path = os.path.abspath(os.path.expanduser(db_path))
    if not os.path.exists(db_path):
        print(f"❌ DB 경로가 존재하지 않습니다: {db_path}")
        sys.exit(1)
    if not os.path.exists(os.path.join(db_path, "faiss_index")):
        print(f"❌ 유효한 Knowledge DB가 아닙니다 (faiss_index 없음): {db_path}")
        sys.exit(1)

    from rag.search import _is_code_db
    if _is_code_db(db_path):
        print(f"❌ 폐기된 코드 RAG DB입니다 (코드 인덱싱은 더 이상 지원하지 않습니다): {db_path}")
        sys.exit(1)

    rag = MarkdownRAG(db_store_path=db_path)
    rag.load_db()
    return rag


def _resolve_db_path(db_arg: str) -> str:
    """DB 경로를 확인하고, 미지정 시 자동 선택"""
    if db_arg:
        return db_arg

    from rag.search import _list_all_dbs
    all_dbs = _list_all_dbs()
    if not all_dbs:
        print("❌ 구축된 Knowledge DB가 없습니다.")
        print("   python -m rag list  로 확인하거나 DB를 먼저 구축하세요.")
        sys.exit(1)

    if len(all_dbs) == 1:
        chosen = all_dbs[0]
        print(f"📂 DB 자동 선택: {chosen['name']} ({chosen['path']})")
        return chosen["path"]

    print(f"\n📚 구축된 Knowledge DB ({len(all_dbs)}개):")
    for i, db in enumerate(all_dbs, 1):
        db_type = db["type"].upper()
        print(f"  {i}. [{db_type}] {db['name']}  ({db['path']})")

    while True:
        try:
            choice = input(f"\n검색할 DB 번호를 선택하세요 (1-{len(all_dbs)}): ").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(all_dbs):
                return all_dbs[idx]["path"]
            print(f"  1~{len(all_dbs)} 사이 번호를 입력하세요.")
        except (ValueError, EOFError):
            print("  숫자를 입력하세요.")
        except KeyboardInterrupt:
            print("\n취소됨.")
            sys.exit(0)


def _cmd_build(args: list) -> None:
    """DB 구축: python -m rag build SOURCE [--db PATH] [--force]

    실제 구축은 `rag.search.build_knowledge_db()`가 한다 — 서버와 **같은 함수**를 지나야
    "CLI로는 되는데 서버에서는 안 된다"가 생기지 않는다(경로 자동 결정·`.md` 없는 소스
    거부·기존 DB 재사용 판정이 전부 거기 있다).
    """
    import argparse
    parser = argparse.ArgumentParser(prog="python -m rag build")
    parser.add_argument("source", help="마크다운 파일 또는 폴더 경로")
    parser.add_argument("--db", default="",
                        help="DB 저장 경로 (미지정 시 KNOWLEDGE_BASE_DIR 아래 자동 결정)")
    parser.add_argument("--force", action="store_true",
                        help="기존 DB가 있어도 재구축")
    _add_api_key_arg(parser)
    parsed = parser.parse_args(args)

    source = os.path.abspath(os.path.expanduser(parsed.source))
    if not os.path.exists(source):
        print(f"❌ 소스 경로가 존재하지 않습니다: {source}")
        sys.exit(1)

    api_key = _require_api_key(parsed.api_key)

    from rag.search import build_knowledge_db
    print(f"🚀 DB 구축 시작: {source}")
    result = build_knowledge_db(source, db_path=parsed.db,
                                force_rebuild=parsed.force, api_key=api_key)
    print(result)
    if result.startswith("❌"):
        sys.exit(1)


def _cmd_migrate_bm25(args: list) -> None:
    """BM25 단어 단위 변환: python -m rag migrate-bm25 [--db PATH] [--dry-run]

    2026-11-11 이전에 구축된 DB는 BM25가 글자 단위로 색인돼 있다(`rag.utils.bm25_preprocessor`
    docstring). 서버는 로드할 때 메모리에서 변환해 쓰지만 매 기동 반복되므로 여기서 한 번 저장한다.
    BM25 파일만 다시 쓴다 — FAISS·임베딩·API Key와 무관하다.
    """
    import argparse
    parser = argparse.ArgumentParser(prog="python -m rag migrate-bm25")
    parser.add_argument("--db", default="",
                        help="대상 DB 경로 (미지정 시 KNOWLEDGE_BASE_DIR 아래 전부)")
    parser.add_argument("--dry-run", dest="dry_run", action="store_true",
                        help="변환 대상만 출력하고 쓰지 않는다")
    parsed = parser.parse_args(args)

    from rag.search import _is_code_db, _list_all_dbs
    if parsed.db:
        db_paths = [os.path.abspath(os.path.expanduser(parsed.db))]
    else:
        db_paths = [db["path"] for db in _list_all_dbs()]
        if not db_paths:
            print(f"❌ 구축된 Knowledge DB가 없습니다 ({KNOWLEDGE_BASE_DIR}).")
            sys.exit(1)

    failed = 0
    for path in db_paths:
        rag = MarkdownRAG(db_store_path=path)
        if _is_code_db(path) or not rag.is_db_exists():
            print(f"  ⏭️  검색 가능한 DB가 아님 — 건너뜀: {path}")
            continue
        try:
            chunks = rag.migrate_bm25(dry_run=parsed.dry_run)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  ❌ 실패: {path} — {type(e).__name__}: {e}")
            continue
        if chunks is None:
            print(f"  ✅ 이미 단어 단위: {path}")
        elif parsed.dry_run:
            print(f"  🔎 변환 대상(글자 단위, 청크 {chunks}개): {path}")
        else:
            print(f"  🔁 변환 완료(청크 {chunks}개): {path}")
    if failed:
        sys.exit(1)


def _cmd_query(args: list) -> None:
    """단일 쿼리 실행: python -m rag query "검색어" [--db PATH] [--top_k N]"""
    import argparse
    parser = argparse.ArgumentParser(prog="python -m rag query")
    parser.add_argument("query", help="검색 쿼리")
    parser.add_argument("--db", default="", help="DB 경로 (미지정 시 자동 선택)")
    parser.add_argument("--top_k", type=int, default=DEFAULT_TOP_K,
                        help=f"반환 결과 수 (기본: {DEFAULT_TOP_K})")
    _add_api_key_arg(parser)
    parsed = parser.parse_args(args)
    api_key = _require_api_key(parsed.api_key)

    db_path = _resolve_db_path(parsed.db)
    rag = _load_rag_from_db(db_path)
    with use_config(load_config(api_key)):
        docs = rag.retrieve(parsed.query, top_k=parsed.top_k)
    _print_results("Query", parsed.query, docs)
    pinned_count = sum(1 for d in docs if d.metadata.get("pinned"))
    scored = [d for d in docs if d.metadata.get("rerank_score") is not None]
    max_score = max((d.metadata["rerank_score"] for d in scored), default=None)
    score_info = f" | max_score: {max_score:.2f}" if max_score is not None else ""
    print(f"\n📊 총 {len(docs)}개 결과 (top_k={parsed.top_k} | pinned: {pinned_count}{score_info})")


def _cmd_interactive(args: list) -> None:
    """인터랙티브 모드: 연속 쿼리 실행"""
    import argparse
    parser = argparse.ArgumentParser(prog="python -m rag interactive")
    parser.add_argument("--db", default="", help="DB 경로 (미지정 시 자동 선택)")
    parser.add_argument("--top_k", type=int, default=DEFAULT_TOP_K,
                        help=f"기본 반환 결과 수 (기본: {DEFAULT_TOP_K})")
    _add_api_key_arg(parser)
    parsed = parser.parse_args(args)
    api_key = _require_api_key(parsed.api_key)

    db_path = _resolve_db_path(parsed.db)
    rag = _load_rag_from_db(db_path)

    print(f"\n{'='*60}")
    print(f"🔍 RAG 인터랙티브 모드 (top_k={parsed.top_k})")
    print(f"   DB: {db_path}")
    print(f"   종료: quit / exit / Ctrl+C")
    print(f"   top_k 변경: /top_k 8")
    print(f"{'='*60}")

    top_k = parsed.top_k
    query_count = 0

    while True:
        try:
            query = input(f"\n🔎 쿼리 ({top_k}): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 종료합니다.")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("👋 종료합니다.")
            break
        if query.startswith("/top_k"):
            try:
                top_k = int(query.split()[1])
                print(f"   top_k → {top_k}")
            except (IndexError, ValueError):
                print(f"   현재 top_k: {top_k}. 변경: /top_k 8")
            continue

        query_count += 1
        with use_config(load_config(api_key)):
            docs = rag.retrieve(query, top_k=top_k)
        _print_results(f"Q{query_count}", query, docs)
        pinned_count = sum(1 for d in docs if d.metadata.get("pinned"))
        scored = [d for d in docs if d.metadata.get("rerank_score") is not None]
        max_score = max((d.metadata["rerank_score"] for d in scored), default=None)
        score_info = f" | max_score: {max_score:.2f}" if max_score is not None else ""
        print(f"📊 {len(docs)}개 결과 (top_k={top_k} | pinned: {pinned_count}{score_info})")


# ══════════════════════════════════════════════════════════════
# CLI 인자 파싱
# ══════════════════════════════════════════════════════════════

mode = sys.argv[1].lower() if len(sys.argv) > 1 else "all"

# 새 CLI 명령 분기
if mode == "build":
    _cmd_build(sys.argv[2:])
    sys.exit(0)
elif mode == "query":
    _cmd_query(sys.argv[2:])
    sys.exit(0)
elif mode == "list":
    _cmd_list()
    sys.exit(0)
elif mode == "interactive":
    _cmd_interactive(sys.argv[2:])
    sys.exit(0)
elif mode == "migrate-bm25":
    _cmd_migrate_bm25(sys.argv[2:])
    sys.exit(0)

# 기존 TESTS 기반 테스트 모드
valid_modes = {"all", "markdown"}
if mode not in valid_modes:
    print("사용법:")
    print("  python -m rag build SOURCE [--db PATH] [--force]       — 마크다운 → 벡터 DB 구축")
    print("  python -m rag query \"검색어\" [--db PATH] [--top_k N]   — 단일 쿼리")
    print("  python -m rag interactive [--db PATH] [--top_k N]      — 인터랙티브 모드")
    print("  python -m rag list                                     — 구축된 DB 목록")
    print("  python -m rag migrate-bm25 [--db PATH] [--dry-run]     — BM25 단어 단위 변환")
    print("  python -m rag [all|markdown]                           — TESTS 기반 테스트")
    print("")
    print("  API Key는 실행 시 입력받는다(list 제외). --api-key 로 미리 줄 수도 있다.")
    sys.exit(1)

filtered_tests = [t for t in TESTS if mode == "all" or t["type"] == mode]
if not filtered_tests:
    print(f"⚠️ '{mode}' 유형의 테스트 설정이 없습니다. TESTS 리스트에 항목을 추가하세요.")
    sys.exit(0)

# TESTS 모드도 임베딩을 부른다(구축·검색 모두) — 키를 따로 입력받는다.
_test_api_key = _require_api_key("")

try:
    with use_config(load_config(_test_api_key)):
        for test_cfg in filtered_tests:
            test_type = test_cfg["type"]
            label = test_cfg["label"]
            source = test_cfg["source"]
            db_path = test_cfg.get("db_path", "").strip() or _auto_db_path(test_cfg["source"])

            print(f"\n{'='*60}")
            print(f"🚀 [{test_type.upper()}] {label} RAG 구축/로드")
            print(f"{'='*60}")

            if test_type != "markdown":
                print(f"⚠️ 지원하지 않는 유형: {test_type} (마크다운 문서만 지원)")
                continue
            rag = MarkdownRAG(db_store_path=db_path)

            rag.build_or_load(source)
            _run_test_suite(rag, label, test_cfg["queries"])

        # ── DB 재로드 검증 ──
        md_tests = [t for t in filtered_tests if t["type"] == "markdown"]
        if md_tests:
            print(f"\n{'='*60}")
            print("[재로드 검증] 기존 DB를 디스크에서 재로드 후 검색")
            print(f"{'='*60}")
            reload_db_path = md_tests[0].get("db_path", "").strip() or _auto_db_path(md_tests[0]["source"])
            rag_reload = MarkdownRAG(db_store_path=reload_db_path)
            rag_reload.build_or_load(md_tests[0]["source"])
            _print_results(
                "재로드 검증",
                "Endurance Group 정의 및 용도",
                rag_reload.retrieve("Endurance Group 정의 및 용도", top_k=2),
            )

        print(f"\n✅ 전체 테스트 완료!")

except Exception as e:
    print(f"\n❌ 실행 중 오류 발생: {e}")
    import traceback
    traceback.print_exc()
    print("\n💡 팁:")
    print("  - EMBEDDING_URL·EMBEDDING_MODEL이 .env에 설정되어 있고, API Key가 주어져야 합니다.")
    print("  - 문서 RAG는 마크다운(.md)만 인덱싱합니다 (코드 RAG는 폐기).")
