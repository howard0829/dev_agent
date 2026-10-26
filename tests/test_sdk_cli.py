"""SDK가 함께 담은 CLI만 쓴다 — `deepassist/sdk_cli.py` · `orchestrator._log_cli_skills`의 CLI 버전.

## 왜 이 테스트가 있나

SDK는 함께 든 CLI가 없으면 PATH의 `claude`(자동 업데이트)로 넘어간다. 2026-10-26에 CLI가 2.1.304+로 바뀌며
MCP 도구 지연 로딩으로 첫 턴이 도구 0으로 끝났는데, 어떤 CLI가 돌았는지 서버 로그로 알 수 없었다.

고정하는 계약
  · 함께 든 CLI(`_bundled/claude`)가 있으면 경로와 `_cli_version.py`의 버전을 돌려준다. 없으면 None —
    `describe()`는 `bundled=False`와 PATH 후보를 적는다.
  · 버전 파일이 없거나 형식이 달라도 경로는 돌려준다(버전만 빈 문자열).
  · 턴마다 남기는 "CLI init" 줄에 init의 `claude_code_version`이 실린다.

## 음성 대조 (수정 전 코드로 이 파일을 돌려 실패를 확인했다, 2026-10-26)
  · `sdk_cli` 모듈이 없어 import에서 전부 실패한다. 로그 테스트는 CLI 버전 조각이 없어 실패한다.
"""
from __future__ import annotations

import logging
import platform

from deepassist import sdk_cli


def _pkg(tmp_path, *, binary=True, version_text='"""Bundled Claude Code CLI version."""\n\n__cli_version__ = "2.1.310"\n'):
    root = tmp_path / "claude_agent_sdk"
    (root / "_bundled").mkdir(parents=True)
    if binary:
        name = "claude.exe" if platform.system() == "Windows" else "claude"
        (root / "_bundled" / name).write_bytes(b"\x7fELF")
    if version_text is not None:
        (root / "_cli_version.py").write_text(version_text, encoding="utf-8")
    return root


def test_bundled_cli_reports_path_and_version(tmp_path):
    root = _pkg(tmp_path)
    cli = sdk_cli.bundled_cli(root)
    assert cli is not None and cli.version == "2.1.310"
    assert cli.path.endswith(("claude", "claude.exe")) and "_bundled" in cli.path
    assert sdk_cli.describe(root) == {"bundled": True, "path": cli.path, "version": "2.1.310"}


def test_missing_binary_is_not_bundled(tmp_path, monkeypatch):
    root = _pkg(tmp_path, binary=False)
    assert sdk_cli.bundled_cli(root) is None
    monkeypatch.setattr(sdk_cli.shutil, "which", lambda name: "/usr/local/bin/claude")
    assert sdk_cli.describe(root) == {"bundled": False, "path": "/usr/local/bin/claude", "version": ""}


def test_version_file_missing_or_odd_keeps_path(tmp_path):
    assert sdk_cli.bundled_cli(_pkg(tmp_path / "a", version_text=None)).version == ""
    assert sdk_cli.bundled_cli(_pkg(tmp_path / "b", version_text="VERSION = 1\n")).version == ""


def test_sdk_not_installed_is_none(monkeypatch):
    monkeypatch.setattr(sdk_cli.importlib.util, "find_spec", lambda name: None)
    assert sdk_cli.bundled_cli() is None


def test_cli_init_line_carries_cli_version(caplog):
    from deepassist.orchestrator import _log_cli_skills
    with caplog.at_level(logging.INFO, logger="deepassist.orchestrator"):
        _log_cli_skills({"claude_code_version": "2.1.310", "skills": [], "slash_commands": [], "plugins": []})
        _log_cli_skills({"skills": []})
    lines = [r.getMessage() for r in caplog.records if "CLI init" in r.getMessage()]
    assert "CLI 2.1.310 ·" in lines[0] and "CLI ? ·" in lines[1]
