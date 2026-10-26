"""SDK가 함께 담은 Claude Code CLI — 경로·버전 판정 SSOT.

**왜 있나.** CLI 동작은 버전마다 바뀌고 DeepAssist는 그 동작에 기댄다(2026-10-26: CLI 2.1.304+가 MCP 도구를 지연
로딩해 대화 첫 턴에 도구 0으로 끝났다 — `memory/trouble_shootings/orchestration.md`). 그런데 SDK는 CLI를
① 패키지에 함께 든 것(`claude_agent_sdk/_bundled/claude`) ② 없으면 PATH의 `claude` 순으로 찾고, ②는 백그라운드
자동 업데이트로 아무 배포 없이 바뀐다. 그래서
- 버전은 `requirements.txt`의 SDK **정확한 버전 고정**(`==`) 하나로 정한다 — SDK 버전이 곧 CLI 버전이다.
- `orchestrator._build_options`가 함께 든 CLI를 `cli_path`로 **직접** 넘긴다(②로 넘어가는 경로를 없앤다).
- 함께 든 CLI가 없으면(플랫폼 wheel이 아닌 설치) 기동 때 ERROR · `/api/health`의 `cli.bundled=false`로 드러낸다.
  턴은 막지 않는다 — SDK가 ②로 돌리지만 그 사실이 숨지 않는다.

SDK를 import하지 않는다(`importlib.util.find_spec`은 패키지를 실행하지 않는다) — 미설치에도 부팅해야 한다.
버전은 `_cli_version.py`의 `__cli_version__` 문자열을 읽는다(⚠ 검증(§11): SDK 0.2.160·0.2.165·0.2.173·0.2.174
sdist에서 그 파일·형식 확인, 2026-10-26).

올릴 때의 절차는 `deepassist/CLAUDE.md` "SDK·CLI 버전은 고정이다".
"""
from __future__ import annotations

import dataclasses
import importlib.util
import platform
import re
import shutil
from pathlib import Path

_SDK_PACKAGE = "claude_agent_sdk"
_CLI_VERSION_RE = re.compile(r"""__cli_version__\s*=\s*["']([^"']+)["']""")


@dataclasses.dataclass(frozen=True)
class BundledCli:
    path: str
    version: str


def _package_dir() -> Path | None:
    try:
        spec = importlib.util.find_spec(_SDK_PACKAGE)
    except (ImportError, ValueError):
        return None
    locations = list(spec.submodule_search_locations or []) if spec else []
    return Path(locations[0]) if locations else None


def bundled_cli(package_dir: Path | None = None) -> BundledCli | None:
    """SDK에 함께 든 CLI. 없으면 None(SDK 미설치 포함). 파일 stat·작은 읽기뿐이라 루프에서 불러도 된다."""
    root = package_dir if package_dir is not None else _package_dir()
    if root is None:
        return None
    name = "claude.exe" if platform.system() == "Windows" else "claude"
    path = root / "_bundled" / name
    if not path.is_file():
        return None
    try:
        m = _CLI_VERSION_RE.search((root / "_cli_version.py").read_text(encoding="utf-8"))
    except OSError:
        m = None
    return BundledCli(str(path), m.group(1) if m else "")


def describe(package_dir: Path | None = None) -> dict:
    """기동 로그·`/api/health`용 — 실제로 쓰일 CLI. 함께 든 것이 없으면 SDK가 고를 PATH 후보를 적는다."""
    cli = bundled_cli(package_dir)
    if cli:
        return {"bundled": True, "path": cli.path, "version": cli.version}
    return {"bundled": False, "path": shutil.which("claude") or "", "version": ""}
