"""내 스킬 — 사용자 스킬 규칙 · 세션 사본(구체화 · 회전 · 회수 · sweep) · 루트 안전장치(`deepassist/skills.py`).

## 왜 이 테스트가 있나

내 스킬은 사용자 PC의 SKILL.md를 서버가 받아 `<root>/<연결 id>/v<n>/`에 플러그인으로 쓰고, 스킬 턴에 그 폴더를
CLI에 넘긴다(설계 skills-ui.html D7·D12·§09). 여기서 틀리면:
  · allowlist가 새면 사용자 파일 한 줄(`model:`·`context: fork`·`allowed-tools:`)로 모델 전환·서브에이전트 스폰·
    도구 사전 승인이 열린다(D12).
  · 제어 문자를 받으면 JSON 이스케이프가 6배가 되어 프레임 상한 계산이 깨지고 1009 → 재접속마다 같은 동기화가
    반복된다(S24).
  · 구체화가 원자적이지 않으면 턴 시작(SDK 스폰)과 겹칠 때 반쪽 집합을 읽는다(D7).
  · 회수·sweep이 표식·형식을 보지 않으면 운영자가 둔 파일이나 다른 인스턴스의 살아 있는 세션을 지운다(S23).
  · 루트가 홈·AGENT_CWD의 조상이면 연결 하나가 끝날 때 그 아래를 지운다.

## 음성 대조
  · 함수가 없던 시점(1단계 커밋 5c20bf5)에는 import부터 실패한다. 규칙별 판별력은 변이로 확인했다(2026-10-11):
    allowlist 검사를 뺀 버전 · `CTRL_RE`를 비운 버전 · sweep이 표식을 보지 않는 버전 · `user_root_problem`이
    조상 관계를 보지 않는 버전에서 각각 해당 테스트가 실패한다.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from deepassist import config
from deepassist import skills as sk

SID = "0123456789abcdef0123456789abcdef"
LIMIT = 64 * 1024


def md(name: str = "pr-summary", extra: str = "", body: str = "본문 $ARGUMENTS\n") -> str:
    return f"---\nname: {name}\ndescription: 요약한다\nargument-hint: [범위]\n{extra}---\n{body}"


# ── 규칙(validate_user_skill · validate_sync) ──

def test_valid_skill_becomes_user_meta():
    reason, meta = sk.validate_user_skill("pr-summary", md(extra="disable-model-invocation: true\n"), LIMIT)
    assert reason is None
    assert meta.id == "mine:pr-summary" and meta.source == "user" and meta.argument_hint == "[범위]"
    assert meta.disable_model_invocation is True and meta.wire()["source"] == "user"


@pytest.mark.parametrize("key", ["model", "context", "allowed-tools", "agent", "paths"])
def test_allowlist_rejects_other_frontmatter_keys(key):
    reason, meta = sk.validate_user_skill("x", md("x", f"{key}: v\n"), LIMIT)
    assert meta is None and reason == f"허용되지 않는 frontmatter 키: {key}"


@pytest.mark.parametrize("name", ["Upper", "-lead", "a" * 49, "a/b", "", None, 3])
def test_name_rule(name):
    reason, meta = sk.validate_user_skill(name, md("x"), LIMIT)
    assert meta is None and reason.startswith("이름은")


def test_control_chars_rejected_but_tab_cr_lf_and_bom_allowed():
    ok = "﻿" + md("w").replace("\n", "\r\n") + "\t탭\n"
    assert sk.validate_user_skill("w", ok, LIMIT)[0] is None
    reason, _ = sk.validate_user_skill("w", md("w", body="벨\x07"), LIMIT)
    assert reason == "SKILL.md에 제어 문자(U+0007)가 있습니다."


def test_size_is_utf8_bytes():
    body = "가" * 30
    content = md("s", body=body)
    n = len(content.encode("utf-8"))
    assert sk.validate_user_skill("s", content, n)[0] is None
    assert sk.validate_user_skill("s", content, n - 1)[0].startswith("SKILL.md가 너무 큽니다")


def test_frontmatter_missing_or_name_mismatch():
    assert sk.validate_user_skill("a", "그냥 본문", LIMIT)[0].startswith("frontmatter")
    assert "폴더 이름(a)" in sk.validate_user_skill("a", md("b"), LIMIT)[0]
    assert sk.validate_user_skill("a", "---\ndescription: d\n---\n", LIMIT)[0] is None


def test_sync_rejects_duplicates_and_over_count_with_reasons():
    items = [{"name": "a", "content": md("a")}, {"name": "a", "content": md("a")},
             {"name": "b", "content": md("b", "model: x\n")}, {"name": "c", "content": md("c")},
             {"name": "d", "content": md("d")}, "junk"]
    ok, errors = sk.validate_sync(items, LIMIT, 2)
    assert [m.id for m, _ in ok] == ["mine:a", "mine:c"]
    reasons = {(e["name"], e["reason"]) for e in errors}
    assert ("a", "같은 이름의 스킬이 이미 있습니다.") in reasons
    assert ("b", "허용되지 않는 frontmatter 키: model") in reasons
    assert ("d", "내 스킬은 2개까지입니다.") in reasons
    assert ("?", "형식이 맞지 않는 항목입니다.") in reasons
    assert sk.validate_sync("not a list", LIMIT, 2) == ([], [])


# ── 세션 사본(materialize · rotate · remove_session · sweep) ──

def test_materialize_writes_plugin_layout_byte_exact(tmp_path):
    content = "﻿" + md("w").replace("\n", "\r\n")
    ok, _ = sk.validate_sync([{"name": "w", "content": content}], LIMIT, 50)
    v1 = sk.materialize(str(tmp_path), SID, 1, ok)
    assert v1 == str(tmp_path / SID / "v1")
    assert json.loads((tmp_path / SID / "v1" / ".claude-plugin" / "plugin.json").read_text()) == {"name": "mine"}
    assert (tmp_path / SID / "v1" / "skills" / "w" / "SKILL.md").read_bytes() == content.encode("utf-8")
    assert (tmp_path / SID / sk.SESSION_MARKER).is_file()
    assert not (tmp_path / SID / "v1.part").exists()
    assert [m.id for m in sk.scan_plugin(v1, "mine").metas] == ["mine:w"]


def test_materialize_empty_set_and_bad_session_id(tmp_path):
    v = sk.materialize(str(tmp_path), SID, 3, [])
    assert os.path.isfile(os.path.join(v, ".claude-plugin", "plugin.json"))
    with pytest.raises(ValueError):
        sk.materialize(str(tmp_path), "../escape", 1, [])


def test_materialize_replaces_stale_part(tmp_path):
    (tmp_path / SID / "v2.part" / "junk").mkdir(parents=True)
    sk.materialize(str(tmp_path), SID, 2, [])
    assert not (tmp_path / SID / "v2" / "junk").exists()


def test_rotate_keeps_new_and_pinned_only(tmp_path):
    for v in (1, 2, 3):
        sk.materialize(str(tmp_path), SID, v, [])
    (tmp_path / SID / "v4.part").mkdir()
    sdir = tmp_path / SID
    n = sk.rotate(str(sdir), {str(sdir / "v3"), str(sdir / "v1")})
    assert n == 2 and sorted(os.listdir(sdir)) == sorted([sk.SESSION_MARKER, "v1", "v3"])


def test_remove_session_needs_marker_and_id(tmp_path):
    sk.materialize(str(tmp_path), SID, 1, [])
    assert sk.remove_session(str(tmp_path), SID) is True and not (tmp_path / SID).exists()
    other = tmp_path / ("f" * 32)
    other.mkdir()
    assert sk.remove_session(str(tmp_path), "f" * 32) is False and other.exists()
    assert sk.remove_session(str(tmp_path), "..") is False
    assert sk.remove_session("", SID) is False


def test_sweep_only_marked_session_dirs(tmp_path):
    sk.materialize(str(tmp_path), SID, 1, [])
    (tmp_path / ("a" * 32)).mkdir()
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / sk.SESSION_MARKER).write_text("x")
    assert sk.sweep(str(tmp_path)) == 1
    assert sorted(os.listdir(tmp_path)) == sorted(["a" * 32, "notes"])
    assert sk.sweep(str(tmp_path / "missing")) == 0


# ── 루트 안전장치 · 잠금 · 프레임 상한 ──

def test_user_root_problem(tmp_path):
    home, cwd, skills_dir = tmp_path / "home", tmp_path / "home" / "agent", tmp_path / "repo" / "skills"
    prot = {"HOME": str(home), "DEEPASSIST_AGENT_CWD": str(cwd), "DEEPASSIST_SKILLS_DIR": str(skills_dir)}
    assert sk.user_root_problem(str(tmp_path / "session-skills"), prot) is None
    assert "HOME" in sk.user_root_problem(str(home), prot)
    assert "HOME" in sk.user_root_problem(str(tmp_path), prot)
    assert "AGENT_CWD" in sk.user_root_problem(str(cwd), prot)
    assert sk.user_root_problem(str(skills_dir / "x"), prot).endswith("안이다")
    assert sk.user_root_problem("/", prot) == "파일 시스템 루트다"
    assert sk.user_root_problem(str(home / "agent2"), prot) is None
    assert sk.user_root_problem("", prot) is None


def test_root_lock_is_exclusive(tmp_path):
    a = sk.acquire_root_lock(str(tmp_path / "r"))
    try:
        assert a is not None and sk.acquire_root_lock(str(tmp_path / "r")) is None
    finally:
        a.close()
    b = sk.acquire_root_lock(str(tmp_path / "r"))
    assert b is not None
    b.close()


def test_frame_fit_lowers_size_cap():
    assert config._fit_user_skill_frame(64 * 1024, 50, 16 * 1024 * 1024) == 64 * 1024
    fitted = config._fit_user_skill_frame(64 * 1024, 50, 2 * 1024 * 1024)
    assert 50 * fitted * 2 + 64 * 1024 <= 2 * 1024 * 1024 and fitted < 64 * 1024


# ── 기동(build_catalog) ──

def _plugin(tmp: Path) -> str:
    (tmp / ".claude-plugin").mkdir(parents=True)
    (tmp / ".claude-plugin" / "plugin.json").write_text('{"name": "deepassist"}')
    return str(tmp)


@pytest.fixture
def boot(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SKILLS_DIR", _plugin(tmp_path / "default"))
    monkeypatch.setattr(config, "AGENT_CWD", str(tmp_path / "agent"))
    monkeypatch.setattr(sk, "sdk_supports_plugins", lambda: True)
    return tmp_path


def test_startup_user_root_off_by_default(boot, monkeypatch):
    monkeypatch.setattr(config, "SESSION_SKILLS_ROOT", "")
    cat = asyncio.run(sk.build_catalog())
    assert cat.user_skills is False and cat.health()["user_skills"] is False


def test_startup_sweeps_with_lock_and_second_instance_does_not(boot, monkeypatch, caplog):
    root = boot / "ss"
    monkeypatch.setattr(config, "SESSION_SKILLS_ROOT", str(root))
    sk.materialize(str(root), SID, 1, [])
    first = asyncio.run(sk.build_catalog())
    try:
        assert first.user_skills and not (root / SID).exists()
        sk.materialize(str(root), SID, 1, [])
        second = asyncio.run(sk.build_catalog())
        assert second.user_skills is True and (root / SID).exists()
        assert "다른 DeepAssist 인스턴스" in caplog.text
    finally:
        first.close()


def test_startup_refuses_dangerous_root(boot, monkeypatch, caplog):
    monkeypatch.setattr(config, "SESSION_SKILLS_ROOT", str(boot))
    cat = asyncio.run(sk.build_catalog())
    assert cat.user_skills is False and "내 스킬을 끈다" in caplog.text


def test_startup_user_root_off_when_skills_feature_off(boot, monkeypatch):
    monkeypatch.setattr(config, "SESSION_SKILLS_ROOT", str(boot / "ss"))
    monkeypatch.setattr(sk, "sdk_supports_plugins", lambda: False)
    assert asyncio.run(sk.build_catalog()).user_skills is False


def test_health_names_why_user_skills_are_off(boot, monkeypatch):
    """꺼진 이유를 `/api/health`에 싣는다(2026-11-06) — 클라는 "받지 않는다"만 알 수 있고, 루트를 채웠는데도 꺼진
    배포에서 운영자가 원인을 가릴 곳이 서버 로그(WARNING)밖에 없었다. 음성 대조: 이 필드 전 skills.py로 돌리면 KeyError.
    """
    monkeypatch.setattr(config, "SESSION_SKILLS_ROOT", "")
    h = asyncio.run(sk.build_catalog()).health()
    assert h["user_skills"] is False and "비어 있다" in h["user_skills_off_reason"]

    monkeypatch.setattr(config, "SESSION_SKILLS_ROOT", str(boot / "default" / "skills" / "ss"))
    h = asyncio.run(sk.build_catalog()).health()
    assert h["user_skills"] is False and "DEEPASSIST_SKILLS_DIR" in h["user_skills_off_reason"]

    def boom(_root):
        raise PermissionError("denied")
    monkeypatch.setattr(sk, "acquire_root_lock", boom)
    monkeypatch.setattr(config, "SESSION_SKILLS_ROOT", str(boot / "ss"))
    cat = asyncio.run(sk.build_catalog())
    assert cat.user_skills is False and "PermissionError: denied" in cat.health()["user_skills_off_reason"]
    assert "내 스킬 꺼짐 (세션 사본 루트" in cat.summary()

    monkeypatch.setattr(sk, "sdk_supports_plugins", lambda: False)
    assert asyncio.run(sk.build_catalog()).health()["user_skills_off_reason"] == "스킬 기능이 꺼져 있다"


def test_health_off_reason_is_empty_when_on(boot, monkeypatch):
    monkeypatch.setattr(config, "SESSION_SKILLS_ROOT", str(boot / "ss"))
    cat = asyncio.run(sk.build_catalog())
    try:
        assert cat.user_skills is True and cat.health()["user_skills_off_reason"] == ""
        assert "내 스킬 켬" in cat.summary()
    finally:
        cat.close()
