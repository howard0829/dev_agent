"""수정 파일 카드의 되돌리기·되돌리기 취소 → 다음 턴에 모델에게 전한다.

배경(2026-11-05): 클라(전신 G-TAS 코드)는 처음부터 `user_reject_change`를 보냈지만 서버에 받는 곳이 없어 조용히 버려졌다.
클라 CLAUDE.md는 "다음 턴에 LLM 피드백으로 주입된다"고 적고 있었다 — 그 계약을 서버에 처음으로 구현한다.

고정하는 계약
  · handler가 두 메시지를 `Session.note_change_feedback`으로 넘긴다(배선).
  · 되돌렸다가 아직 전하기 전에 취소하면 상쇄된다 — 모델에게 알릴 것이 없다. 전한 뒤의 취소는 "다시 적용했다"로 전한다.
  · 일반 턴은 프롬프트 앞에, 스킬 턴은 `UserPromptSubmit` 훅으로(슬래시가 0번 위치여야 한다) — 어느 쪽이든 한 번 전하고 비운다.
  · 경로는 불투명 라벨 — Windows 경로를 정규화하지 않는다. 잘못된 형태는 무시한다. 새 대화(`reset`)는 비운다.

음성 대조(2026-11-05): handler 분기를 지우면 `test_handler_routes_reject_and_unreject_to_session`이, `_augment_prompt`의 주입을
지우면 `test_plain_turn_gets_note_once_then_clears`가, `_turn_prompt_context`의 피드백을 빼면 스킬 턴 훅 테스트가 실패한다.
"""
from __future__ import annotations

import asyncio

import pytest

from deepassist import config
from deepassist.orchestrator import Orchestrator, _skill_rejection, _turn_prompt_context
from deepassist.prompts import change_feedback_note
from deepassist.protocol import MessageType as MT
from deepassist.ws import handler

from test_skill_turn import catalog, opts_of, session_with  # noqa: F401  (fixtures)
from test_transcript_handler import FakeClient, FakeWS, _drive

WIN = "C:\\work\\proj\\main.py"
LINUX = "/home/kim/proj/util.py"


# ── 상태 ──

def test_reject_is_kept_verbatim_with_reason(catalog):
    s = session_with(catalog, {})
    assert s.note_change_feedback([WIN], reverted=True, reason="  들여쓰기가 깨졌다  ") == 1
    note = change_feedback_note(s.change_feedback)
    assert f"- {WIN} (사유: 들여쓰기가 깨졌다)" in note, "경로는 받은 그대로(불투명 라벨) · 사유는 다듬어 싣는다"
    assert "변경 전 내용으로 되돌렸다" in note and "현재 내용을 먼저 읽어라" in note


def test_unreject_before_delivery_cancels_out(catalog):
    s = session_with(catalog, {})
    s.note_change_feedback([WIN, LINUX], reverted=True)
    s.note_change_feedback([WIN], reverted=False)
    assert list(s.change_feedback) == [LINUX], "되돌렸다가 곧바로 취소한 파일은 모델에게 알릴 것이 없다"


def test_unreject_after_delivery_is_reported_as_restored(catalog):
    s = session_with(catalog, {})
    s.note_change_feedback([WIN], reverted=True)
    Orchestrator()._augment_prompt(s, "다음 요청")
    s.note_change_feedback([WIN], reverted=False)
    note = change_feedback_note(s.change_feedback)
    assert "다시 적용했다" in note and WIN in note and "되돌렸다." not in note


def test_malformed_payloads_are_ignored(catalog):
    s = session_with(catalog, {})
    assert s.note_change_feedback(None, reverted=True) == 0
    assert s.note_change_feedback("C:/a.py", reverted=True) == 0
    assert s.note_change_feedback([None, 3, "", "   "], reverted=True, reason=7) == 0
    assert s.change_feedback == {}
    s.note_change_feedback([f"/f{i}.py" for i in range(500)], reverted=True)
    assert len(s.change_feedback) == 50, "한 메시지의 파일 수에는 상한이 있다"


def test_new_conversation_drops_pending_feedback(catalog):
    s = session_with(catalog, {})
    s.note_change_feedback([WIN], reverted=True)
    s.begin_turn()
    assert s.change_feedback, "begin_turn은 비우지 않는다 — 턴 사이에 생긴 사실을 다음 턴에 전하는 값이다"
    s.reset()
    assert s.change_feedback == {}


# ── 주입 ──

def test_plain_turn_gets_note_once_then_clears(catalog):
    s = session_with(catalog, {})
    s.note_change_feedback([WIN], reverted=True)
    out = Orchestrator()._augment_prompt(s, "이어서 고쳐 줘")
    assert out.startswith("[사용자 피드백") and out.endswith("이어서 고쳐 줘") and WIN in out
    assert s.change_feedback == {}
    assert Orchestrator()._augment_prompt(s, "또") == "또", "한 번 전한 피드백을 다음 턴에 다시 싣지 않는다"


def test_no_feedback_leaves_prompt_unchanged(catalog):
    s = session_with(catalog, {})
    assert Orchestrator()._augment_prompt(s, "질문") == "질문"
    assert change_feedback_note({}) is None


def test_skill_turn_carries_note_in_hook_not_prompt(catalog, opts_of):  # noqa: F811
    s = session_with(catalog, {"skill": "deepassist:review"})
    _skill_rejection(s)
    s.note_change_feedback([WIN], reverted=True)
    opts = opts_of(s)
    (matcher,) = opts["hooks"]["UserPromptSubmit"]
    out = asyncio.run(matcher.hooks[0]({"prompt": "/deepassist:review"}, None, None))
    assert WIN in out["hookSpecificOutput"]["additionalContext"]
    prompt = Orchestrator()._augment_prompt(s, "본문")
    assert prompt.startswith("/deepassist:review") and WIN not in prompt, "슬래시는 0번 위치여야 디스패치된다"
    assert _turn_prompt_context(s) is None, "전한 뒤에 다시 조립한 옵션(_synthesize)에는 싣지 않는다"


# ── handler 배선 ──

class CapturingOrchestrator:
    seen: list[dict] = []

    def __init__(self):
        pass

    async def run(self, session, prompt, steer=None):
        CapturingOrchestrator.seen.append(dict(session.change_feedback))
        session.begin_turn()
        await session.bridge.send(MT.AGENT_COMPLETE, {"response": "ok"})

    async def finish_turn(self, session, stopped=False):
        await session.bridge.send(MT.AGENT_COMPLETE, {"response": ""})


@pytest.fixture
def capturing(monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_IDENTITY", False)
    monkeypatch.setattr(handler, "Orchestrator", CapturingOrchestrator)
    CapturingOrchestrator.seen = []


def test_handler_routes_reject_and_unreject_to_session(capturing):
    ws = FakeWS(FakeClient())

    async def script(ws):
        ws.inbox.put_nowait({"type": MT.USER_REJECT_CHANGE,
                             "payload": {"files": [WIN, LINUX], "reason": None, "timestamp": 1.0}})
        ws.inbox.put_nowait({"type": MT.USER_UNREJECT_CHANGE, "payload": {"files": [LINUX], "timestamp": 2.0}})
        ws.inbox.put_nowait({"type": MT.USER_MESSAGE, "payload": {"prompt": "다시 해 줘"}})
        for _ in range(100):
            await asyncio.sleep(0.02)
            if CapturingOrchestrator.seen:
                break

    asyncio.run(_drive(ws, script))
    assert CapturingOrchestrator.seen == [{WIN: {"action": "reverted", "reason": None}}]
