"""트랜스크립트 폴백 ③(`<스풀>/subagents/agent-<id>.jsonl`)은 **이번 턴의 태스크 id로만** 고른다.

배경(2026-11-10, 실제 VSCode(code-server 4.145.2) + 실제 서버·CLI 2.1.310 확인 중 발견): 턴 1에서 병렬 서브에이전트 A·C가 결과를 냈고, 2초 뒤
시작한 턴 2의 에이전트 A·B는 응답 없이 무활동 예산에 잘렸다. 폴백이 수정 시각(턴 시작 − 5s)으로 파일을 골라 턴 1의 "SUB-A·SUB-C 결과"를
턴 2의 "서브에이전트 산출물 2건"으로 사용자에게 보여 줬다. 파일 이름의 `<id>`는 CLI `task_id`와 같다(같은 날 실측).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import datetime, timezone

from deepassist import config
from deepassist import subagent as sub_mod
from deepassist.transcript import harvest_from_transcripts
from deepassist.ws.session import Session

MAIN = "fc8f8fd8-11a7-412c-89fc-8e80d07329a7"
OLD, NEW = "a3bbd69c323974890", "ae220029baf01c99d"


class _Bridge:
    async def send(self, *a):
        pass

    def send_soon(self, *a):
        pass


def _iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _agent_file(spool, tid, text, *, at=None, mode="w"):
    """CLI 2.1.310 레코드 형태(실측) — `timestamp`는 ISO 8601 UTC. `at=False`면 timestamp 없이 쓴다."""
    os.makedirs(os.path.join(spool, "subagents"), exist_ok=True)
    rec = {"type": "assistant", "isSidechain": True, "agentId": tid,
           "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}
    if at is not False:
        rec["timestamp"] = _iso(time.time() if at is None else at)
    with open(os.path.join(spool, "subagents", f"agent-{tid}.jsonl"), mode, encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CLAUDE_CONFIG_DIR", str(tmp_path))
    proj = tmp_path / "projects" / "-agent-cwd"
    proj.mkdir(parents=True)
    (proj / f"{MAIN}.jsonl").write_text(json.dumps({"type": "user", "message": {"role": "user", "content": "검토"}}) + "\n")
    spool = str(proj / MAIN)
    _agent_file(spool, OLD, "SUB-A 결과: 지난 턴의 결과", at=time.time() - 2)
    s = Session(_Bridge())
    s.note_sdk_session(MAIN)
    s.begin_turn()
    return s, spool


def _harvest(s):
    return asyncio.run(harvest_from_transcripts(s))


def test_previous_turn_agent_file_is_not_this_turns_output(tmp_path, monkeypatch):
    """앞 턴의 파일이 방금 쓰였어도(수정 시각이 이번 턴 시작 5초 안) 이번 턴의 산출물이 아니다.

    음성 대조: 수정 시각으로 고르던 코드는 OLD의 "지난 턴의 결과"를 돌려준다.
    """
    s, spool = _setup(tmp_path, monkeypatch)
    _agent_file(spool, NEW, "SUB-B 결과: 이번 턴의 결과")
    s.turn_task_ids.add(NEW)
    now = time.time()
    os.utime(os.path.join(spool, "subagents", f"agent-{OLD}.jsonl"), (now, now))
    out = _harvest(s)
    assert out == ["SUB-B 결과: 이번 턴의 결과"]


def test_no_known_task_ids_harvests_nothing_from_subagents_dir(tmp_path, monkeypatch):
    """이번 턴의 태스크 id를 하나도 모르면 ③을 건너뛴다 — 시각으로 추정해 남의 결과를 내보내지 않는다."""
    s, _ = _setup(tmp_path, monkeypatch)
    assert _harvest(s) == []


def test_resumed_agent_cut_before_new_output_yields_nothing(tmp_path, monkeypatch):
    """`SendMessage`로 재개한 에이전트는 같은 task_id·같은 파일에 턴을 이어 쓴다(2026-11-10 실측). 새 말 없이 끝났으면 앞 턴 보고를 내지 않는다.

    음성 대조: 레코드 시각을 보지 않던 코드는 파일의 마지막 발화(앞 턴 보고)를 돌려준다.
    """
    s, spool = _setup(tmp_path, monkeypatch)
    s.turn_task_ids.add(OLD)
    assert _harvest(s) == []


def test_resumed_agent_that_finished_this_turn_yields_only_this_turns_report(tmp_path, monkeypatch):
    s, spool = _setup(tmp_path, monkeypatch)
    _agent_file(spool, OLD, "SUB-A 재개 결과: 이번 턴", mode="a")
    s.turn_task_ids.add(OLD)
    assert _harvest(s) == ["SUB-A 재개 결과: 이번 턴"]


def test_agent_still_running_at_harvest_is_excluded(tmp_path, monkeypatch):
    """잘려서 아직 장부에 남은 에이전트(곧 미완으로 닫힌다)의 일하던 중 문장은 산출물이 아니다(리뷰 지적 3)."""
    s, spool = _setup(tmp_path, monkeypatch)
    _agent_file(spool, NEW, "이제 big_B.log를 읽겠습니다")
    s.turn_task_ids.add(NEW)
    s.active_agents["t2"] = {"name": "파트 B", "task_id": NEW, "start": time.monotonic()}
    assert _harvest(s) == []


def test_records_without_timestamp_are_not_trusted(tmp_path, monkeypatch):
    s, spool = _setup(tmp_path, monkeypatch)
    _agent_file(spool, NEW, "시각 없는 기록", at=False)
    s.turn_task_ids.add(NEW)
    assert _harvest(s) == []


def test_malformed_task_id_never_reaches_the_path(tmp_path, monkeypatch):
    """CLI가 준 task_id는 경로에 넣기 전에 형식을 본다 — `x/../agent-<남의 id>`가 다른 에이전트 파일로 풀리면 안 된다(리뷰 지적 6).

    음성 대조: 형식을 보지 않던 코드는 `agent-x/../agent-<NEW>.jsonl`을 열어 남의 결과를 돌려준다.
    """
    s, spool = _setup(tmp_path, monkeypatch)
    _agent_file(spool, NEW, "남의 에이전트 결과")
    os.makedirs(os.path.join(spool, "subagents", "agent-x"), exist_ok=True)
    s.turn_task_ids.add(f"x/../agent-{NEW}")
    assert _harvest(s) == []


def test_task_started_records_this_turns_task_id_and_begin_turn_clears_it():
    """`task_started`가 이번 턴의 태스크 id를 남기고(에이전트 자신의 백그라운드 작업은 빼고) 다음 턴이 비운다."""
    s = Session(_Bridge())
    s.begin_turn()

    async def go():
        await sub_mod.note_task_started(s, {"task_id": NEW, "tool_use_id": "t1", "task_type": "local_agent",
                                            "description": "파트 B", "is_backgrounded": True})
        await sub_mod.note_task_started(s, {"task_id": "anested", "tool_use_id": "t2", "task_type": "local_agent",
                                            "owned_by_subagent": True})
    asyncio.run(go())
    assert s.turn_task_ids == {NEW}
    s.begin_turn()
    assert s.turn_task_ids == set()
