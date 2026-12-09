"""기본 스킬 카탈로그(`deepassist/skills.py`) — 파싱 · 점검 등급 · 스냅샷 · 점검 명령.

## 왜 이 테스트가 있나

`/` 팝업 목록과 서버의 스킬 검증은 이 모듈의 스캔으로만 만든다(설계 skills-ui.html D11·D14). 카탈로그가
CLI와 다르게 읽으면 ① 목록에 있는데 CLI가 모르는 스킬(평문으로 새어 모델 턴을 태운다) ② CLI는 아는데
목록에 없는 스킬이 생긴다. 그래서 CLI의 실제 규칙(2026-10-11 실측 — id는 디렉토리 이름, BOM·CRLF 허용)과
운영 규칙(§05 점검 표)을 고정한다.

## 음성 대조
  · 모듈이 없던 시점에는 import부터 실패한다. 규칙별 판별력은 변이로 확인했다(2026-10-11): 이름 불일치를
    통과시킨 버전 · `filter_by_skills_option`이 그대로 돌려주는 버전 · `user-invocable`을 무시한 버전에서
    각각 해당 테스트 1건이 실패한다.
  · `plugin.json` `skills` 선언 경로 절(2026-12-09)은 선언 경로를 읽지 않던 스캐너(`skills/` 한 단계)에서
    형식 오류 · 밖 경로 · 이름 충돌 · 등록 안내 · 묶음 재스캔 테스트가 실패한다(`.`·`./`·빈 목록 등 CLI가 받는 형식은 통과).
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

from deepassist import skills as sk


def plugin(tmp: Path, name: str = "deepassist") -> Path:
    (tmp / ".claude-plugin").mkdir(parents=True, exist_ok=True)
    (tmp / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": name}), encoding="utf-8")
    (tmp / "skills").mkdir(exist_ok=True)
    return tmp


def skill(root: Path, dirname: str, text: str, *, newline: str | None = None) -> Path:
    d = root / "skills" / dirname
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "SKILL.md", "w", encoding="utf-8", newline=newline) as f:
        f.write(text)
    return d


GOOD = "---\nname: review\ndescription: 변경 파일을 점검한다\nargument-hint: [파일]\ndisable-model-invocation: true\n---\n본문 $ARGUMENTS\n"


# ── frontmatter ──

def test_frontmatter_basic_bom_crlf_and_quotes():
    fm, body = sk.parse_frontmatter("﻿---\r\nname: a\r\ndescription: \"따옴표 설명\"\r\n---\r\n본문\r\n")
    assert fm == {"name": "a", "description": "따옴표 설명"}
    assert body.startswith("본문")


def test_frontmatter_inline_comment_like_yaml():
    fm, _ = sk.parse_frontmatter("---\nname: review   # 디렉토리 이름과 같게\ndescription: \"#해시 포함\"\n"
                                 "argument-hint: [a#b]\n---\nx\n")
    assert fm == {"name": "review", "description": "#해시 포함", "argument-hint": "[a#b]"}


@pytest.mark.parametrize("text", ["본문만", "---\nname: a\n", "---\nname: a\n  nested: x\n---\n"])
def test_frontmatter_rejects_missing_or_unsupported(text):
    assert sk.parse_frontmatter(text) is None


# ── 스캔: 카탈로그에 들어가는 것 ──

def test_scan_good_skill_and_wire_shape(tmp_path):
    root = plugin(tmp_path)
    skill(root, "review", GOOD)
    r = sk.scan_plugin(str(root))
    assert r.plugin_ok and not r.errors and not r.warnings
    assert [m.wire() for m in r.metas] == [{"id": "deepassist:review", "name": "review",
                                             "description": "변경 파일을 점검한다", "argument_hint": "[파일]",
                                             "source": "default"}]


def test_windows_crlf_bom_file_is_read(tmp_path):
    root = plugin(tmp_path)
    skill(root, "win", "﻿---\r\nname: win\r\ndescription: CRLF\r\ndisable-model-invocation: true\r\n---\r\nx\r\n",
          newline="")
    assert [m.id for m in sk.scan_plugin(str(root)).metas] == ["deepassist:win"]


def test_missing_name_uses_directory_name(tmp_path):
    root = plugin(tmp_path)
    skill(root, "noname", "---\ndescription: d\ndisable-model-invocation: true\n---\nx\n")
    assert [m.id for m in sk.scan_plugin(str(root)).metas] == ["deepassist:noname"]


# ── 스캔: 오류는 카탈로그에서 뺀다 ──

def test_name_mismatch_is_error_and_excluded(tmp_path):
    root = plugin(tmp_path)
    skill(root, "dir-name", "---\nname: front-name\ndescription: d\n---\nx\n")
    r = sk.scan_plugin(str(root))
    assert r.metas == () and any("디렉토리 이름과 다르다" in e for e in r.errors)


@pytest.mark.parametrize("dirname", ["Upper", "under_score", "-lead", "x" * 49])
def test_bad_directory_name_is_error(tmp_path, dirname):
    root = plugin(tmp_path)
    skill(root, dirname, GOOD.replace("name: review", f"name: {dirname}"))
    r = sk.scan_plugin(str(root))
    assert r.metas == () and r.errors


def test_missing_skill_md_and_broken_frontmatter_are_errors(tmp_path):
    root = plugin(tmp_path)
    (root / "skills" / "empty").mkdir()
    skill(root, "broken", "frontmatter 없음\n")
    skill(root, "review", GOOD)
    r = sk.scan_plugin(str(root))
    assert [m.id for m in r.metas] == ["deepassist:review"]
    assert len(r.errors) == 2


@pytest.mark.parametrize("manifest", [None, "other"])
def test_plugin_json_missing_or_wrong_name_disables_plugin(tmp_path, manifest):
    if manifest:
        plugin(tmp_path, manifest)
    else:
        (tmp_path / "skills").mkdir()
    skill(tmp_path, "review", GOOD)
    r = sk.scan_plugin(str(tmp_path))
    assert not r.plugin_ok and r.errors
    cat = sk.SkillCatalog(str(tmp_path))
    cat.refresh()
    assert cat.snapshot() == () and cat.plugin_path() is None


def test_missing_folder_is_empty_not_error(tmp_path):
    r = sk.scan_plugin(str(tmp_path / "nope"))
    assert r == sk.ScanResult()


# ── 스캔: plugin.json `skills` 선언 경로 — CLI 2.1.310 실측 규칙(skills_phase0.py V4가 CLI와 대조) ──

def declare(root: Path, skills_field) -> None:
    (root / ".claude-plugin" / "plugin.json").write_text(
        json.dumps({"name": "deepassist", "skills": skills_field}), encoding="utf-8")


def at(root: Path, rel: str, name: str | None = None) -> Path:
    d = root / rel
    d.mkdir(parents=True, exist_ok=True)
    n = name or d.name
    (d / "SKILL.md").write_text(GOOD.replace("name: review", f"name: {n}"), encoding="utf-8")
    return d


def ids(r) -> list[str]:
    return [m.id for m in r.metas]


def test_declared_group_folder_loads_its_children_and_is_not_itself_an_error(tmp_path):
    root = plugin(tmp_path)
    at(root, "skills/flat")
    at(root, "skills/review/code-check")
    at(root, "skills/review/sec-check")
    declare(root, ["./skills/review"])
    r = sk.scan_plugin(str(root))
    assert r.plugin_ok and r.errors == ()
    assert ids(r) == ["deepassist:flat", "deepassist:code-check", "deepassist:sec-check"]


def test_declared_string_form_single_skill_path_and_path_outside_skills_dir(tmp_path):
    root = plugin(tmp_path)
    at(root, "custom/one")
    at(root, "custom/one/inner")
    at(root, "grouped/two")
    declare(root, "./custom/one")
    r = sk.scan_plugin(str(root))
    assert r.plugin_ok and r.errors == () and ids(r) == ["deepassist:one"]
    assert any("./custom/one: 동반 파일(inner)" in w for w in r.warnings)
    declare(root, ["./custom/one", "./grouped"])
    assert ids(sk.scan_plugin(str(root))) == ["deepassist:one", "deepassist:two"]


@pytest.mark.parametrize("field", [["skills/review"], ["../outside"], ["/abs/path"], [".\\skills\\review"],
                                   [""], [123], {}, True, None])
def test_declared_paths_outside_cli_schema_disable_whole_plugin(tmp_path, field):
    root = plugin(tmp_path)
    at(root, "skills/flat")
    declare(root, field)
    r = sk.scan_plugin(str(root))
    assert not r.plugin_ok and any("plugin.json의 skills" in e for e in r.errors)
    cat = sk.SkillCatalog(str(root))
    cat.refresh()
    assert cat.snapshot() == () and cat.plugin_path() is None


@pytest.mark.parametrize("field", [".", "./", [], ["./skills"], ["./skills/review", "./skills/review"]])
def test_declared_paths_cli_accepts_without_duplicate_errors(tmp_path, field):
    root = plugin(tmp_path)
    at(root, "skills/review/a")
    at(root, "skills/flat")
    declare(root, field)
    r = sk.scan_plugin(str(root))
    assert r.plugin_ok and not any("겹친다" in e for e in r.errors)
    assert "deepassist:flat" in ids(r)


def test_declared_paths_escaping_plugin_or_missing_are_errors_not_loaded(tmp_path):
    root = plugin(tmp_path / "p")
    at(tmp_path, "outside/ext")
    at(root, "skills/flat")
    os.symlink(tmp_path / "outside", root / "lnk")
    (root / "file.md").write_text("x", encoding="utf-8")
    declare(root, ["./../outside", "./lnk", "./nope", "./file.md"])
    r = sk.scan_plugin(str(root))
    assert r.plugin_ok and ids(r) == ["deepassist:flat"]
    assert sum("플러그인 폴더 밖" in e for e in r.errors) == 2
    assert sum("폴더가 없거나" in e for e in r.errors) == 2


def test_duplicate_names_first_read_wins_default_then_declared_order(tmp_path):
    root = plugin(tmp_path)
    at(root, "skills/a")
    at(root, "skills/review/a")
    at(root, "skills/review/dup")
    at(root, "skills/docs/dup")
    declare(root, ["./skills/docs", "./skills/review"])
    r = sk.scan_plugin(str(root))
    assert ids(r) == ["deepassist:a", "deepassist:dup"]
    assert any(e.startswith("review/a:") and "먼저 읽은 a를" in e for e in r.errors)
    assert any(e.startswith("review/dup:") and "먼저 읽은 docs/dup를" in e for e in r.errors)


def test_only_one_level_below_group_and_undeclared_group_gets_registration_hint(tmp_path):
    root = plugin(tmp_path)
    at(root, "skills/review/a")
    at(root, "skills/review/deep/x")
    at(root, "skills/undeclared/y")
    declare(root, ["./skills/review"])
    r = sk.scan_plugin(str(root))
    assert ids(r) == ["deepassist:a"]
    assert any(e.startswith("review/deep: SKILL.md가 없다") and "'./skills/review/deep'" in e for e in r.errors)
    assert any(e.startswith("undeclared: SKILL.md가 없다") and "'./skills/undeclared'" in e for e in r.errors)


def test_refresh_sees_changes_inside_declared_group(tmp_path):
    root = plugin(tmp_path)
    at(root, "groups/review/a")
    declare(root, ["./groups/review"])
    cat = sk.SkillCatalog(str(root))
    assert cat.refresh() is True and cat.has("deepassist:a")
    assert cat.refresh() is False
    at(root, "groups/review/b")
    assert cat.refresh() is True and cat.has("deepassist:b")
    (root / "groups" / "review" / "b" / "SKILL.md").write_text("깨짐", encoding="utf-8")
    assert cat.refresh() is True and not cat.has("deepassist:b")


# ── 스캔: 경고는 싣고 사유를 남긴다(§05 표) ──

def test_warnings(tmp_path):
    root = plugin(tmp_path)
    skill(root, "nodesc", "---\nname: nodesc\ndisable-model-invocation: true\n---\nx\n")
    skill(root, "longdesc", "---\nname: longdesc\ndescription: " + "가" * 250 + "\ndisable-model-invocation: true\n---\nx\n")
    skill(root, "auto", "---\nname: auto\ndescription: d\n---\nx\n")
    skill(root, "tools", "---\nname: tools\ndescription: d\nallowed-tools: Bash(git:*), Read, mcp__deepassist__read\n"
                         "disable-model-invocation: true\n---\nx\n")
    skill(root, "fork", "---\nname: fork\ndescription: d\ncontext: fork\nmodel: m\ndisable-model-invocation: true\n---\nx\n")
    d = skill(root, "companion", "---\nname: companion\ndescription: d\ndisable-model-invocation: true\n---\nx\n")
    (d / "helper.py").write_text("print(1)")
    skill(root, "big", "---\nname: big\ndescription: d\ndisable-model-invocation: true\n---\n" + "x" * (65 * 1024))
    r = sk.scan_plugin(str(root), disabled_builtins=("Bash", "Read"), allow_subagents=False)
    assert len(r.metas) == 7 and not r.errors
    text = "\n".join(r.warnings)
    for expected in ("nodesc: description이 없다", "longdesc: description이 200자를 넘어", "auto: disable-model-invocation",
                     "tools: allowed-tools의 Bash, Read", "fork: context: fork", "fork: model 지정",
                     "companion: 동반 파일(helper.py)", "big: SKILL.md가 65KB"):
        assert expected in text, expected
    long = next(m for m in r.metas if m.name == "longdesc")
    assert len(long.description) == sk.DESC_MAX and long.description.endswith("…")


# ── 카탈로그 ──

def test_user_invocable_false_is_not_shown(tmp_path):
    root = plugin(tmp_path)
    skill(root, "review", GOOD)
    skill(root, "hidden", "---\nname: hidden\ndescription: d\nuser-invocable: false\ndisable-model-invocation: true\n---\nx\n")
    cat = sk.SkillCatalog(str(root))
    cat.refresh()
    assert [m.id for m in cat.snapshot()] == ["deepassist:review"]
    assert cat.has("deepassist:review") and not cat.has("deepassist:hidden")


def test_skills_option_filters_catalog(tmp_path):
    root = plugin(tmp_path)
    skill(root, "review", GOOD)
    skill(root, "other", GOOD.replace("name: review", "name: other"))
    metas = sk.scan_plugin(str(root)).metas
    assert [m.name for m in sk.filter_by_skills_option(metas, "all")] == ["other", "review"]
    assert sk.filter_by_skills_option(metas, []) == ()
    assert [m.name for m in sk.filter_by_skills_option(metas, ["deepassist:review"])] == ["review"]
    assert [m.name for m in sk.filter_by_skills_option(metas, ["other"])] == ["other"]


def test_refresh_rescans_only_on_change_and_disabled_hides(tmp_path):
    root = plugin(tmp_path)
    skill(root, "review", GOOD)
    cat = sk.SkillCatalog(str(root))
    assert cat.refresh() is True
    assert cat.refresh() is False
    skill(root, "added", GOOD.replace("name: review", "name: added"))
    assert cat.refresh() is True
    assert [m.name for m in cat.snapshot()] == ["added", "review"]
    shutil_rm = __import__("shutil").rmtree
    shutil_rm(root / "skills" / "added")
    assert cat.refresh() is True and not cat.has("deepassist:added")
    off = sk.SkillCatalog(str(root), enabled=False)
    off.refresh()
    assert off.snapshot() == () and off.plugin_path() is None and off.health()["enabled"] is False


def test_concurrent_refresh_does_not_block(tmp_path):
    cat = sk.SkillCatalog(str(plugin(tmp_path)))
    cat._lock.acquire()
    try:
        done = threading.Event()
        threading.Thread(target=lambda: (cat.refresh(), done.set())).start()
        assert done.wait(1.0)
    finally:
        cat._lock.release()


def test_health_and_summary_carry_no_bodies(tmp_path):
    root = plugin(tmp_path)
    skill(root, "review", GOOD + "SECRET-BODY")
    skill(root, "bad", "x")
    cat = sk.SkillCatalog(str(root))
    cat.refresh()
    h = cat.health()
    assert h["default_count"] == 1 and h["plugin_ok"] and len(h["errors"]) == 1
    assert "SECRET-BODY" not in json.dumps(h) + cat.summary()


# ── 점검 명령 · SDK 확인 ──

def test_check_command_exit_codes(tmp_path, capsys):
    root = plugin(tmp_path)
    skill(root, "review", GOOD)
    assert sk.main(["check", str(root)]) == 0
    assert "/deepassist:review" in capsys.readouterr().out
    skill(root, "bad", "x")
    assert sk.main(["check", str(root)]) == 1
    assert sk.main([]) == 2


def test_sdk_supports_plugins_is_false_without_real_sdk():
    import claude_agent_sdk
    if hasattr(claude_agent_sdk, "ClaudeAgentOptions"):
        pytest.skip("실제 SDK가 설치된 환경")
    assert sk.sdk_supports_plugins() is False


def test_repo_default_plugin_ships_vetted_set():
    from deepassist import config
    root = Path(__file__).resolve().parent.parent / "skills"
    r = sk.scan_plugin(str(root))
    assert r.plugin_ok and r.errors == () and r.warnings == ()
    assert [m.id for m in r.metas] == ["deepassist:karpathy-guidelines"]
    assert all(m.disable_model_invocation for m in r.metas)
    if not os.getenv("DEEPASSIST_SKILLS_DIR", "").strip():
        assert os.path.realpath(config.SKILLS_DIR) == os.path.realpath(root)
