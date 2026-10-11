"""CLI `init`의 스킬 목록을 턴당 1회 로그로 남긴다(`orchestrator._log_cli_skills`).

## 왜 이 테스트가 있나

Skills UI 설계(`docs/design/skills-ui.html` §12 0단계)의 판별 수단이다. 스킬 기능은 "CLI가 이번 턴에
무엇을 로드했는가"에 기대고, 그것은 SDK·CLI 버전과 `setting_sources`·`plugins`가 정한다. 설계의 첫
전제("지금 스킬 0개")가 2026-10-11 실측에서 틀렸던 것(내장 16개)도 이 정보로 갈렸다 — 운영 서버에서
같은 질문에 다시 답하려면 로그에 남아 있어야 한다.

고정하는 계약
  · `init`이 오면 스킬 이름 · 슬래시 명령 수 · 플러그인 이름을 INFO 한 줄로 남긴다.
  · `init`은 완료 알림마다 다시 오므로 **턴당 1회**만 — 다음 턴(`begin_turn`)에는 다시 남긴다.
  · data 형태가 다르면 조용히 넘어가지 않고 "읽지 못했다"를 남긴다.
  · 번역 결과(None)는 바뀌지 않는다 — UI로 나가는 것이 없다.

## 음성 대조 (수정 전 `orchestrator.py`·`ws/session.py`로 이 파일을 돌려 실패를 확인했다, 2026-10-11)
  · 네 테스트가 모두 실패한다 — 수정 전에는 init에서 로그가 0줄이다(마지막 테스트는 "init만 1줄"을 함께 본다).
"""

from __future__ import annotations

import asyncio
import logging

from deepassist.orchestrator import Orchestrator
from deepassist.ws.session import Session

LOGGER = "deepassist.orchestrator"


class FakeBridge:
    def __init__(self):
        self.sent = []

    async def send(self, msg_type, payload):
        self.sent.append((msg_type, payload))

    def send_soon(self, msg_type, payload):
        self.sent.append((msg_type, payload))


class SystemMessage:                       # 클래스명으로 분기하므로 이름이 계약이다
    def __init__(self, subtype, data):
        self.subtype = subtype
        self.data = data


# CLI 2.1.294 실측 형태(값은 줄였다)
INIT = {
    "type": "system", "subtype": "init",
    "skills": ["code-review", "update-config", "deepassist:echo-args"],
    "slash_commands": ["code-review", "update-config", "deepassist:echo-args", "compact", "clear"],
    "plugins": [{"name": "deepassist", "path": "/srv/skills", "source": "deepassist@inline"},
                {"name": "cc-plugin-agents-md", "path": "builtin", "source": "x@builtin"}],
}


def _session() -> Session:
    s = Session(FakeBridge())  # type: ignore[arg-type]
    s.begin_turn()
    return s


def _lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == LOGGER and "CLI init" in r.getMessage()]


def _run(orc, s, msg):
    return asyncio.run(orc._translate(s, msg))


def test_init_logs_skills_slash_and_plugins(caplog):
    orc, s = Orchestrator(), _session()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        _run(orc, s, SystemMessage("init", INIT))
    lines = _lines(caplog)
    assert len(lines) == 1
    line = lines[0]
    assert "스킬 3개 [code-review, update-config, deepassist:echo-args]" in line
    assert "슬래시 명령 5개" in line
    assert "플러그인 2개 [deepassist, cc-plugin-agents-md]" in line


def test_once_per_turn_and_again_next_turn(caplog):
    orc, s = Orchestrator(), _session()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        _run(orc, s, SystemMessage("init", INIT))
        _run(orc, s, SystemMessage("init", INIT))      # 완료 알림 뒤 다시 온 init
        assert len(_lines(caplog)) == 1
        s.begin_turn()
        _run(orc, s, SystemMessage("init", INIT))
    assert len(_lines(caplog)) == 2


def test_unexpected_shape_is_reported_not_swallowed(caplog):
    orc, s = Orchestrator(), _session()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        _run(orc, s, SystemMessage("init", None))
    s.begin_turn()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        _run(orc, s, SystemMessage("init", {"skills": "not-a-list"}))
    lines = _lines(caplog)
    assert "data 없음" in lines[0]
    assert "스킬 필드 없음" in lines[1]


def test_translation_result_unchanged_and_non_init_ignored(caplog):
    orc, s = Orchestrator(), _session()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert _run(orc, s, SystemMessage("init", INIT)) is None
        assert _run(orc, s, SystemMessage("status", {"skills": ["x"]})) is None
    assert len(_lines(caplog)) == 1
    assert s.bridge.sent == []                          # UI로 나가는 것은 없다
