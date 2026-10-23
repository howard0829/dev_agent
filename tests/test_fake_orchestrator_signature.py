"""테스트의 가짜 오케스트레이터는 실제 `Orchestrator.run`의 인자를 모두 받아야 한다.

handler는 `orchestrator.run(session, prompt, steer=channel)`처럼 **실제 시그니처**로 부른다. 가짜가 인자 하나를
빠뜨리면 그 인자를 넘기는 경로에서만 `TypeError`로 실행 태스크가 죽고, 테스트는 엉뚱한 단언(빈 `busy` 목록,
회수되지 않은 세션)으로 실패한다.

경위(2026-10-23): `DEEPASSIST_STEER` 기본값이 켬으로 바뀌자(b949c41) SDK 0.2.160+가 설치된 환경에서만 handler가
`steer=`를 넘겼고, `steer=`를 받지 않던 가짜 4곳 때문에 15건이 실패했다. 그 커밋은 SDK가 없는 박스에서 검증해
통과로 보였다 — 테스트 결과가 **설치된 SDK 버전에 따라 갈렸다**. 이 테스트는 SDK 설치 여부와 무관하게
시그니처 어긋남을 잡는다(가짜를 import하지 않고 소스를 정적으로 읽는다).

음성 대조: 가짜 하나의 `steer=None`을 지우면 `test_fakes_accept_every_run_parameter`가 그 파일·클래스를 지목해 실패한다.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

from deepassist.orchestrator import Orchestrator

TESTS = Path(__file__).resolve().parent


def _real_params() -> list[str]:
    return [p for p in inspect.signature(Orchestrator.run).parameters if p != "self"]


def _fake_runs():
    """`run(self, session, prompt, ...)` 모양의 메서드를 가진 테스트 클래스 — 오케스트레이터 가짜로 본다."""
    for path in sorted(TESTS.glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
            for fn in cls.body:
                if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or fn.name != "run":
                    continue
                names = [a.arg for a in fn.args.args]
                if names[:3] == ["self", "session", "prompt"]:
                    yield path.name, cls.name, fn


def test_fake_discovery_is_not_empty():
    """탐지가 비면 아래 테스트는 아무것도 검사하지 않고 통과한다 — 판별력을 먼저 확인한다."""
    assert len(list(_fake_runs())) >= 4


def test_fakes_accept_every_run_parameter():
    real = _real_params()
    broken = []
    for fname, cname, fn in _fake_runs():
        accepted = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
        if fn.args.kwarg is not None:
            continue
        missing = [p for p in real if p not in accepted]
        if missing:
            broken.append(f"{fname}::{cname}.run — 빠진 인자 {missing}")
    assert not broken, "실제 Orchestrator.run의 인자를 받지 않는 가짜:\n" + "\n".join(broken)
