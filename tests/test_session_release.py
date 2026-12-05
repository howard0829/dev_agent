"""연결 종료 시 세션 산출물 회수 — 트랜스크립트 + 스풀 디렉토리.

CLI는 세션 하나당 **파일 1개와 디렉토리 1개**를 남긴다:

    projects/<슬러그>/<세션id>.jsonl     ← 대화 트랜스크립트
    projects/<슬러그>/<세션id>/          ← tool-results/ · subagents/ · workflows/

둘 다 연결이 끝나면 기능적으로 쓰이지 않는데(연결 간 resume 불가), 남겨두면 모든 사용자의
대화 전문과 **파일 내용**이 서버에 무기한 누적된다. 한동안 파일만 지우고 디렉토리는 남겨
두었다 — 같은 성격의 데이터를 절반만 회수하던 상태였다.

## ⚠ 이 테스트가 지키는 것

**삭제 범위**다. 디렉토리 삭제는 `rmtree`라 판정이 한 번 어긋나면 파일 하나가 아니라 트리가
날아간다. `TestSpoolDirSafety`의 세 케이스(uuid 형식·심볼릭 링크·projects 밖)는 그 실패를
막는 유일한 방어선이므로 지우거나 약화시키지 말 것. 실패 방향은 **"하나 남김"** 으로 고정한다
— 최악이 남의 것 삭제가 되면 안 된다.
"""

from __future__ import annotations

import os

import pytest

from deepassist import config
from deepassist.ws.session import Session


SID = "4eea7587-12ec-4773-b17c-c5abfb1844a1"
OTHER_SID = "cdfa9654-f894-4a54-b9fe-292ce1f7ab54"
SLUG = "-root-deepassist-agent"


def _make_session(*sids: str) -> Session:
    """release()/spool_dirs()는 bridge를 쓰지 않는다 — 회수 로직만 떼어 검증한다."""
    s = Session(bridge=None)        # type: ignore[arg-type]
    s.sdk_session_ids = set(sids)
    return s


@pytest.fixture
def projects(tmp_path, monkeypatch):
    """임시 CLAUDE_CONFIG_DIR에 실제 CLI 레이아웃을 만든다."""
    root = tmp_path / ".claude"
    proj = root / "projects" / SLUG
    proj.mkdir(parents=True)
    monkeypatch.setattr(config, "CLAUDE_CONFIG_DIR", str(root))
    return proj


def _seed(proj, sid: str):
    """세션 하나가 남기는 한 쌍(트랜스크립트 파일 + 부산물 디렉토리)을 만든다."""
    (proj / f"{sid}.jsonl").write_text("{}", encoding="utf-8")
    spool = proj / sid / "tool-results"
    spool.mkdir(parents=True)
    (spool / "out.txt").write_text("사용자 파일 본문", encoding="utf-8")
    (proj / sid / "subagents").mkdir()
    return proj / sid


class TestRelease:
    """정상 경로 — 한 쌍을 함께 회수한다."""

    def test_removes_transcript_and_spool_dir(self, projects):
        d = _seed(projects, SID)
        _make_session(SID).release()
        assert not (projects / f"{SID}.jsonl").exists()
        assert not d.exists()

    def test_removes_all_seen_sids(self, projects):
        a, b = _seed(projects, SID), _seed(projects, OTHER_SID)
        _make_session(SID, OTHER_SID).release()
        assert not a.exists() and not b.exists()

    def test_leaves_other_sessions_alone(self, projects):
        mine, theirs = _seed(projects, SID), _seed(projects, OTHER_SID)
        _make_session(SID).release()
        assert not mine.exists()
        assert theirs.exists()
        assert (projects / f"{OTHER_SID}.jsonl").exists()

    def test_no_sids_is_noop(self, projects):
        kept = _seed(projects, SID)
        _make_session().release()
        assert kept.exists()

    def test_missing_paths_do_not_raise(self, projects):
        _make_session(SID).release()


class TestSpoolDirSafety:
    """⚠ 삭제 범위 방어 — 이 셋이 무너지면 rmtree가 엉뚱한 트리로 번진다."""

    def test_rejects_non_uuid_dir_name(self, projects):
        bad = projects / "important-data"
        (bad / "keep").mkdir(parents=True)
        s = _make_session("important-data")
        assert s.spool_dirs() == []
        s.release()
        assert bad.exists()

    def test_rejects_glob_metacharacters(self, projects):
        kept = _seed(projects, SID)
        s = _make_session("*")
        assert s.spool_dirs() == []
        s.release()
        assert kept.exists()

    def test_rejects_symlink(self, tmp_path, projects):
        target = tmp_path / "real-data"
        target.mkdir()
        (target / "keep.txt").write_text("보존", encoding="utf-8")
        link = projects / SID
        try:
            link.symlink_to(target, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("이 환경에서는 심볼릭 링크를 만들 수 없다")
        s = _make_session(SID)
        assert s.spool_dirs() == []
        s.release()
        assert target.exists() and (target / "keep.txt").exists()

    def test_rejects_path_escaping_projects(self, tmp_path, projects, monkeypatch):
        outside = tmp_path / "outside"
        (outside / SID).mkdir(parents=True)
        alias = tmp_path / ".claude" / "projects" / "aliased"
        try:
            alias.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("이 환경에서는 심볼릭 링크를 만들 수 없다")
        s = _make_session(SID)
        assert s.spool_dirs() == []
        s.release()
        assert (outside / SID).exists()

    def test_rejects_relative_config_dir(self, projects, monkeypatch):
        kept = _seed(projects, SID)
        monkeypatch.setattr(config, "CLAUDE_CONFIG_DIR", ".claude")
        s = _make_session(SID)
        assert s.spool_dirs() == []
        s.release()
        assert kept.exists()


class TestSpoolDirsSelection:
    """무엇을 고르는가 — 디렉토리만, 그리고 트랜스크립트 파일은 이쪽 대상이 아니다."""

    def test_returns_only_directories(self, projects):
        _seed(projects, SID)
        dirs = _make_session(SID).spool_dirs()
        assert len(dirs) == 1
        assert os.path.isdir(dirs[0])
        assert dirs[0].endswith(SID)

    def test_transcript_file_is_not_a_spool_dir(self, projects):
        (projects / f"{SID}.jsonl").write_text("{}", encoding="utf-8")
        assert _make_session(SID).spool_dirs() == []


class TestReservedSessionId:
    """새 대화의 id를 서버가 미리 정한다 — CLI가 id를 보고하기 전에 끊겨도 그 기록을 회수한다(2026-12-05: 60회 중 6~11회 남음)."""

    def test_reserved_id_is_reclaimed_without_cli_report(self, projects):
        s = Session(bridge=None)        # type: ignore[arg-type]
        sid = s.reserve_sdk_session()
        _seed(projects, sid)
        assert s.sdk_session_id is None, "보고 전에는 resume 대상이 아니다"
        s.release()
        assert not (projects / f"{sid}.jsonl").exists()
        assert not (projects / sid).exists()

    def test_reserved_id_becomes_resume_target_only_when_cli_reports_it(self):
        s = Session(bridge=None)        # type: ignore[arg-type]
        sid = s.reserve_sdk_session()
        s.note_sdk_session(sid)
        assert s.sdk_session_id == sid
        assert s.sdk_session_ids == {sid}
