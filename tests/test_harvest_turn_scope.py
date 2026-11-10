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


def _agent_file(spool, tid, text):
    os.makedirs(os.path.join(spool, "subagents"), exist_ok=True)
    rec = {"type": "assistant", "isSidechain": True, "agentId": tid,
           "message": {"role": "assistant", "content": [{"type": "text", "text": text}]}}
    with open(os.path.join(spool, "subagents", f"agent-{tid}.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CLAUDE_CONFIG_DIR", str(tmp_path))
    proj = tmp_path / "projects" / "-agent-cwd"
    proj.mkdir(parents=True)
    (proj / f"{MAIN}.jsonl").write_text(json.dumps({"type": "user", "message": {"role": "user", "content": "검토"}}) + "\n")
    spool = str(proj / MAIN)
    _agent_file(spool, OLD, "SUB-A 결과: 지난 턴의 결과")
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
