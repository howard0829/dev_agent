"""서버 스풀(tool-results) 직접 읽기 — 경로 판정과 읽기 경로 테스트.

## 왜 이 경로가 있나

Claude Code CLI는 큰 MCP 도구 결과를 **서버 디스크**에 떨어뜨리고 그 경로를 모델에게 노출한다:

    <CLAUDE_CONFIG_DIR>/projects/<cwd 슬러그>/<SDK 세션id>/tool-results/…

모델이 이전 결과를 다시 보려고 그 경로를 `read`에 넘기면, `read`는 **클라이언트로 위임**되어
Windows 클라가 절대 Linux 경로를 `c:\\home\\…`로 오판하고 "파일 없음"으로 끝난다. 그 파일은
서버에만 있으므로 위임할 대상 자체가 없다 → `_is_server_spool_path`가 그 경우만 걸러
서버에서 직접 읽는다.

## ⚠ 이 테스트가 지키는 것

**소유 판정**이다. `projects/` 아래에는 이 서버에 붙은 **모든 사용자**의 스풀이 함께 쌓인다
(`AGENT_CWD`가 고정 경로라 슬러그도 공유된다). 경로 **모양**만 보고 열어주면 남의 도구 결과를
읽어주는 통로가 되므로, 판정은 `Session.sdk_session_ids`(이 세션이 본 id 전부)로 한다.
`test_rejects_other_sessions_sid`·`test_rejects_traversal_escape`를 약화시키지 말 것.
"""

from __future__ import annotations

import asyncio
import os

import pytest

from deepassist import config
from deepassist.protocol import MessageType as MT
from deepassist.tools import delegated


OWN_SID = "4eea7587-12ec-4773-b17c-c5abfb1844a1"
OTHER_SID = "cdfa9654-f894-4a54-b9fe-292ce1f7ab54"
SLUG = "-root-deepassist-agent"


class FakeSession:
    """`_is_server_spool_path`/`_read_server_spool`가 실제로 쓰는 면(面)만 흉내낸다."""

    def __init__(self, sids: set[str] | None = None):
        self.sdk_session_ids = sids if sids is not None else {OWN_SID}
        self.turn_tool_calls = 0
        self.sent: list[tuple[str, dict]] = []
        self.open_tool_calls: dict[str, dict] = {}

    def close_tool_call(self, call_id):
        return self.open_tool_calls.pop(call_id, None)

    async def send(self, msg_type, payload):
        self.sent.append((msg_type, payload))


@pytest.fixture
def spool(tmp_path, monkeypatch):
    """임시 CLAUDE_CONFIG_DIR에 실제 스풀 트리를 만든다(경로 문자열만 흉내내지 않는다)."""
    root = tmp_path / ".claude"
    d = root / "projects" / SLUG / OWN_SID / "tool-results"
    d.mkdir(parents=True)
    (d / "out.txt").write_text("결과 본문\nsecond line\n", encoding="utf-8")
    # 하위 디렉토리도 실제로 생긴다(pdf-* 등) — 중첩 경로도 인정돼야 한다.
    (d / "pdf-abc").mkdir()
    (d / "pdf-abc" / "page-1.txt").write_text("nested", encoding="utf-8")
    monkeypatch.setattr(config, "CLAUDE_CONFIG_DIR", str(root))
    return d


class TestSpoolPathDetection:
    """스풀 경로 판정 — 인정할 것과 거부할 것."""

    def test_accepts_own_spool_file(self, spool):
        path = str(spool / "out.txt")
        assert delegated._is_server_spool_path(path, FakeSession()) == os.path.realpath(path)

    def test_accepts_nested_spool_file(self, spool):
        # tool-results 아래에 하위 디렉토리가 더 있어도 스풀이다(pdf-*/page-1.txt).
        path = str(spool / "pdf-abc" / "page-1.txt")
        assert delegated._is_server_spool_path(path, FakeSession()) == os.path.realpath(path)

    def test_rejects_other_sessions_sid(self, spool):
        # ⚠ 다중 사용자 서버 — 남의 세션 스풀은 모양이 같아도 열지 않는다.
        other = spool.parent.parent / OTHER_SID / "tool-results"
        other.mkdir(parents=True)
        (other / "out.txt").write_text("남의 결과", encoding="utf-8")
        assert delegated._is_server_spool_path(str(other / "out.txt"), FakeSession()) is None

    def test_rejects_transcript_path(self, spool):
        # 같은 projects/ 아래지만 tool-results가 아니다 → 위임 경로 그대로(= 클라 파일 취급).
        transcript = spool.parent.parent / f"{OWN_SID}.jsonl"
        transcript.write_text("{}", encoding="utf-8")
        assert delegated._is_server_spool_path(str(transcript), FakeSession()) is None

    def test_rejects_traversal_escape(self, spool):
        # ⚠ 문자열 prefix 검사만 하면 통과하는 경로. realpath로 접은 뒤 판정해야 한다.
        escaped = str(spool / ".." / ".." / ".." / ".." / "etc" / "passwd")
        assert delegated._is_server_spool_path(escaped, FakeSession()) is None

    def test_rejects_client_workspace_path(self, spool):
        # 평범한 클라 경로는 그대로 위임돼야 한다(우회가 번지면 안 된다).
        assert delegated._is_server_spool_path("d:/KDK/proj/main.c", FakeSession()) is None
        assert delegated._is_server_spool_path("/home/user/a.txt", FakeSession()) is None

    def test_rejects_non_string_and_empty(self, spool):
        assert delegated._is_server_spool_path(None, FakeSession()) is None
        assert delegated._is_server_spool_path("", FakeSession()) is None
        assert delegated._is_server_spool_path(123, FakeSession()) is None

    def test_rejects_when_config_dir_not_absolute(self, spool, monkeypatch):
        # 상대경로면 서버 프로세스 cwd 기준으로 해석돼 엉뚱한 파일을 열 수 있다(회수 로직과 같은 규칙).
        path = str(spool / "out.txt")
        monkeypatch.setattr(config, "CLAUDE_CONFIG_DIR", ".claude")
        assert delegated._is_server_spool_path(path, FakeSession()) is None


class TestSpoolRead:
    """읽기 경로 end-to-end — 본문·활동 계수·UI 통지."""

    def test_reads_content_and_reports_activity(self, spool):
        session = FakeSession()
        path = str(spool / "out.txt")
        res = asyncio.run(delegated._read_server_spool(session, path, "tc1"))
        assert res["is_error"] is False
        assert "결과 본문" in res["content"][0]["text"]
        # 위임 경로와 같은 활동 계수 — 빠지면 barren("산출물 없이 종료") 판정이 오탐한다.
        assert session.turn_tool_calls == 1
        assert session.sent and session.sent[0][0] == MT.TOOL_CALL_UPDATE
        assert session.sent[0][1]["tool_name"] == "Read"

    def test_missing_file_is_reported_as_error(self, spool):
        session = FakeSession()
        res = asyncio.run(delegated._read_server_spool(session, str(spool / "nope.txt"), "tc1"))
        assert res["is_error"] is True
        assert "찾을 수 없습니다" in res["content"][0]["text"]
        assert session.turn_tool_calls == 0

    def test_truncation_is_disclosed(self, spool, monkeypatch):
        # 잘렸으면 잘렸다고 밝힌다 — 조용한 절단은 "전부 읽었다"는 오해를 만든다.
        monkeypatch.setattr(delegated, "_SPOOL_MAX_CHARS", 10)
        session = FakeSession()
        res = asyncio.run(delegated._read_server_spool(session, str(spool / "out.txt"), "tc1"))
        text = res["content"][0]["text"]
        assert "잘림" in text
        assert res["is_error"] is False

    def test_full_content_has_no_truncation_note(self, spool):
        session = FakeSession()
        res = asyncio.run(delegated._read_server_spool(session, str(spool / "out.txt"), "tc1"))
        assert "잘림" not in res["content"][0]["text"]
