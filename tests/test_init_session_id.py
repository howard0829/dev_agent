"""세션 id는 CLI `init`에서도 읽는다 — 첫 토큰 전에 끊긴 대화의 기록도 회수돼야 한다.

## 왜 이 테스트가 있나

`_translate()`는 세션 id를 `getattr(msg, "session_id")`로만 읽었다. SDK `SystemMessage`(init)에는 그 속성이 없고
`data["session_id"]`에만 있다(SDK 0.2.174). 그래서 id는 첫 `StreamEvent`가 와야 알려졌고, **LLM 첫 토큰 대기 중에**
중지·끊김이 나면 끝내 몰랐다 — `Session.release()`가 그 대화의 기록(사용자 프롬프트 원문 · 요청 본문 전체)을
서버에 남겼다(2026-11-04 `tools/harness/server_stability.py` 실서버 실측: 중지·끊김 시나리오에서 jsonl 1~2개 잔류).

고정하는 계약
  · init의 `data.session_id`가 회수 집합(`sdk_session_ids`)에 들어가고, 그 id의 기록 파일을 `release()`가 지운다.
  · resume 대상이 비어 있으면 init id로 채운다(뒤따르는 메시지가 같은 id로 확정하는 종전 결과와 같다).
  · resume 대상이 이미 있으면 **바꾸지 않는다** — 회수 집합에만 넣는다.
  · data 형태가 다르면 조용히 넘어간다(예외 없음 · 번역 결과 None).

## 음성 대조 (수정 전 `orchestrator.py`로 이 파일을 돌려 실패를 확인했다, 2026-11-04)
  · 앞의 세 테스트가 실패한다 — 수정 전에는 init만 받은 세션의 `sdk_session_ids`가 비어 있다.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from deepassist import config
from deepassist.orchestrator import Orchestrator
from deepassist.ws.session import Session

from test_cli_skills_log import FakeBridge, SystemMessage

SID = "81e87f14-0947-4f7f-b427-575472bfe6f3"
OTHER = "0bf6dca9-11d4-4c4e-831f-2e16fd59e07e"


def _session() -> Session:
    s = Session(FakeBridge())  # type: ignore[arg-type]
    s.begin_turn()
    return s


def _init(s: Session, data):
    return asyncio.run(Orchestrator()._translate(s, SystemMessage("init", data)))


def test_init_session_id_is_collected_and_becomes_resume_target():
    s = _session()
    assert _init(s, {"type": "system", "subtype": "init", "session_id": SID, "skills": []}) is None
    assert SID in s.sdk_session_ids
    assert s.sdk_session_id == SID


def test_release_removes_transcript_of_turn_cut_before_first_token(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CLAUDE_CONFIG_DIR", str(tmp_path / ".claude"))
    proj = Path(config.CLAUDE_CONFIG_DIR) / "projects" / "-srv-agent"
    proj.mkdir(parents=True)
    path = proj / f"{SID}.jsonl"
    path.write_text('{"type":"user","sessionId":"%s"}\n' % SID, encoding="utf-8")
    s = _session()
    _init(s, {"subtype": "init", "session_id": SID})
    s.release()
    assert not path.exists(), "첫 토큰 전에 끊긴 대화의 기록이 서버에 남았다"


def test_init_does_not_replace_existing_resume_target():
    s = _session()
    s.note_sdk_session(OTHER)
    _init(s, {"subtype": "init", "session_id": SID})
    assert s.sdk_session_id == OTHER
    assert {SID, OTHER} <= s.sdk_session_ids


def test_malformed_init_data_is_ignored():
    for data in (None, "x", {"session_id": 7}, {"session_id": ""}, {"session_id": {"a": 1}}):
        s = _session()
        assert _init(s, data) is None
        assert not s.sdk_session_ids
        assert s.sdk_session_id is None
