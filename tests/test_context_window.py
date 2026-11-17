"""컨텍스트 창 노브(A) · 압축 알림(C) · 점유 안내 — ADR-0009 · `docs/design/context-window.html`.

## 왜 이 테스트가 있나

CLI는 `claude-`로 시작하지 않는 모델명의 컨텍스트 창을 200,000으로 가정하고 그보다 약 33k 앞에서 대화를 압축한다. 실제
서빙 길이가 더 짧으면 압축 전에 업스트림이 400을 내고 그 대화는 이후 매 턴 같은 자리에서 실패한다. 압축이 성공해도
사용자는 몰랐다(`compact_boundary`가 "미처리 SystemMessage" INFO로만 남았다). 한도에 다가가는 것도 오류가 난 뒤에야 알았다.

고정하는 계약
  · 노브: 빈 값은 0(주입 안 함) · 양의 정수가 아니면 ERROR + 0(보정하지 않는다) · 프로바이더별로 따로.
  · `build_agent_env`: 이 턴 프로바이더의 값만 `CLAUDE_CODE_MAX_CONTEXT_TOKENS`로 싣고, 없으면 `base_env`의 값도 지운다.
    프로세스 환경에 남은 값은 `config._drop_inherited_context_window`가 지운다(SDK가 `os.environ`을 다시 합친다).
  · 대조: `/v1/models`의 `max_model_len`보다 노브가 크면 WARNING(값은 그대로 · 반환 계약 그대로).
  · `compact_boundary` → `status_update` 한 줄(토큰 수 포함) · `status: compacting` → 일시 표시 한 줄(압축 한 번에 한 번).
  · 메인 요청의 입력이 창의 기준 비율 이상이면 `status_update` + WARNING — 턴당 1회, 창을 아는 턴에서만, 메인 대화만.

프레임 형태는 CLI 2.1.309 실측이다(`tools/harness/context_overflow.py`).

## 음성 대조 (구현 전 `08fead6`의 `deepassist/`로 이 파일을 돌렸다, 2026-11-17)
  · 수집 단계에서 실패한다 — `CONTEXT_WINDOW_ENV`가 `llm/env.py`에 없다(ImportError). 구현 전에는 노브 · 주입 · 중계 ·
    안내가 모두 없었다.
"""

from __future__ import annotations

import asyncio
import json
import logging

import pytest

from deepassist import config
from deepassist.llm import registry
from deepassist.llm.base import ResolvedTarget
from deepassist.llm.env import (
    AUTH_MODE_BYOK,
    CONTEXT_WINDOW_ENV,
    AgentEnvSpec,
    build_agent_env,
    context_window_of,
    redact_env,
)
from deepassist.llm.providers import OpenAIProvider, VllmProvider, served_context_tokens
from deepassist.orchestrator import Orchestrator
from deepassist.protocol import MessageType as MT
from deepassist.turn_summary import context_note
from deepassist.ws.session import Session

from test_cli_skills_log import FakeBridge, SystemMessage

ORCH = "deepassist.orchestrator"
WINDOW = 262144

# CLI 2.1.309 실측(시나리오 M1) — 값은 그대로, uuid 묶음만 줄였다
BOUNDARY = {"type": "system", "subtype": "compact_boundary", "uuid": "a3d90343",
            "compact_metadata": {"trigger": "auto", "pre_tokens": 255444, "post_tokens": 62336,
                                 "cumulative_dropped_tokens": 193108, "duration_ms": 17,
                                 "preserved_segment": {"head_uuid": "ead694c5", "tail_uuid": "517b6b1a"}}}
COMPACTING = {"type": "system", "subtype": "status", "status": "compacting", "compact_output_chars": 0}
COMPACT_DONE = {"type": "system", "subtype": "status", "status": None, "compact_result": "success"}
REQUESTING = {"type": "system", "subtype": "status", "status": "requesting"}


class StreamEvent:
    def __init__(self, event, parent_tool_use_id=None):
        self.event = event
        self.parent_tool_use_id = parent_tool_use_id


class AssistantMessage:
    def __init__(self, usage, parent_tool_use_id=None):
        self.content = []
        self.usage = usage
        self.parent_tool_use_id = parent_tool_use_id


def _spec(windows: dict | None = None) -> AgentEnvSpec:
    return AgentEnvSpec(base_url="http://litellm:4000", litellm_key="sk-proxy", small_model="small",
                        disable_nonessential="1", mode=AUTH_MODE_BYOK, max_context_tokens=windows or {})


def _target(provider_id: str, api_key: str = "") -> ResolvedTarget:
    return ResolvedTarget(provider=provider_id, base_url="", api_key=api_key, model="m")


def _session(window: int = WINDOW) -> tuple[Session, FakeBridge]:
    b = FakeBridge()
    s = Session(b)  # type: ignore[arg-type]
    s.begin_turn()
    s.context_window = window
    return s, b


def _statuses(b: FakeBridge) -> list[dict]:
    return [p for t, p in b.sent if t == MT.STATUS_UPDATE]


def _feed(s, msgs):
    orc = Orchestrator()

    async def go():
        return [await orc._translate(s, m) for m in msgs]
    return asyncio.run(go())


def _start(tokens: int, parent=None):
    return StreamEvent({"type": "message_start",
                        "message": {"usage": {"input_tokens": tokens, "output_tokens": 0}}}, parent)


def _delta(usage: dict, parent=None):
    return StreamEvent({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": usage}, parent)


# ── 노브 파싱 ─────────────────────────────────────────────────────

@pytest.mark.parametrize("raw", ["", "   "])
def test_blank_knob_means_no_injection_and_no_error(monkeypatch, caplog, raw):
    monkeypatch.setenv("VLLM_MAX_CONTEXT_TOKENS", raw)
    with caplog.at_level(logging.WARNING, logger="deepassist.config"):
        assert config._context_tokens("VLLM_MAX_CONTEXT_TOKENS") == 0
    assert not caplog.records


def test_unset_knob_means_no_injection(monkeypatch):
    monkeypatch.delenv("VLLM_MAX_CONTEXT_TOKENS", raising=False)
    assert config._context_tokens("VLLM_MAX_CONTEXT_TOKENS") == 0


def test_valid_knob_is_read_as_is(monkeypatch):
    monkeypatch.setenv("VLLM_MAX_CONTEXT_TOKENS", " 262144 ")
    assert config._context_tokens("VLLM_MAX_CONTEXT_TOKENS") == 262144


@pytest.mark.parametrize("raw", ["256K", "0", "-1", "262144.0", "1e5"])
def test_malformed_knob_logs_error_and_is_not_corrected(monkeypatch, caplog, raw):
    """틀린 값을 그럴듯한 수로 보정하지 않는다 — 보정된 창이 서빙 길이보다 크면 압축 전에 400이 난다."""
    monkeypatch.setenv("VLLM_MAX_CONTEXT_TOKENS", raw)
    with caplog.at_level(logging.ERROR, logger="deepassist.config"):
        assert config._context_tokens("VLLM_MAX_CONTEXT_TOKENS") == 0
    assert any("VLLM_MAX_CONTEXT_TOKENS" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("raw,expected", [("", 85), ("0", 0), ("75", 75), ("100", 100), ("101", 85), ("-5", 85), ("x", 85)])
def test_warn_percent_parsing(monkeypatch, raw, expected):
    monkeypatch.setenv("DEEPASSIST_CONTEXT_WARN_PERCENT", raw)
    assert config._percent("DEEPASSIST_CONTEXT_WARN_PERCENT", 85) == expected


def test_inherited_cli_window_is_dropped_from_process_env(monkeypatch, caplog):
    """SDK는 `os.environ`을 `options.env`와 합친다 — 프로세스 환경에 남은 값은 `build_agent_env`가 지워도 CLI에 간다."""
    monkeypatch.setenv(CONTEXT_WINDOW_ENV, "999999")
    with caplog.at_level(logging.WARNING, logger="deepassist.config"):
        config._drop_inherited_context_window()
    import os
    assert CONTEXT_WINDOW_ENV not in os.environ
    assert any(CONTEXT_WINDOW_ENV in r.getMessage() for r in caplog.records)


def test_providers_read_their_own_knob(monkeypatch):
    monkeypatch.setattr(config, "VLLM_MAX_CONTEXT_TOKENS", 131072)
    monkeypatch.setattr(config, "OPENAI_MAX_CONTEXT_TOKENS", 0)
    assert registry.max_context_tokens() == {"vLLM": 131072, "OpenAI": 0}
    assert AgentEnvSpec.from_config().max_context_tokens == {"vLLM": 131072, "OpenAI": 0}


# ── env 주입 ──────────────────────────────────────────────────────

def test_window_is_injected_for_the_turn_provider():
    env = build_agent_env(VllmProvider(), _target("vLLM"), _spec({"vLLM": 262144, "OpenAI": 128000}), base_env={})
    assert env[CONTEXT_WINDOW_ENV] == "262144"
    assert context_window_of(env) == 262144


def test_other_providers_window_does_not_leak():
    """CLI env는 그 프로세스의 모든 요청에 걸린다 — vLLM의 창이 OpenAI 턴에 가면 안 된다."""
    env = build_agent_env(OpenAIProvider(), _target("OpenAI", api_key="sk-u"), _spec({"vLLM": 262144}), base_env={})
    assert CONTEXT_WINDOW_ENV not in env
    assert context_window_of(env) == 0


def test_no_knob_removes_window_inherited_through_base_env():
    env = build_agent_env(VllmProvider(), _target("vLLM"), _spec({}), base_env={CONTEXT_WINDOW_ENV: "999999"})
    assert CONTEXT_WINDOW_ENV not in env


@pytest.mark.parametrize("bad", [0, -1, None, "262144", 1.5, True])
def test_malformed_spec_value_is_not_injected(bad):
    env = build_agent_env(VllmProvider(), _target("vLLM"), _spec({"vLLM": bad}), base_env={})
    assert CONTEXT_WINDOW_ENV not in env


def test_redact_env_shows_the_effective_window():
    """"query 시작" INFO가 에이전트의 실효 창을 보이는 유일한 관측 지점이다."""
    with_knob = build_agent_env(VllmProvider(), _target("vLLM"), _spec({"vLLM": 262144}), base_env={})
    without = build_agent_env(VllmProvider(), _target("vLLM"), _spec({}), base_env={})
    assert redact_env(with_knob)["context_window"] == 262144
    assert redact_env(without)["context_window"] == "cli-default"


# ── 서빙 길이 대조 ────────────────────────────────────────────────

def _fetch(payload: dict):
    body = json.dumps(payload).encode()

    async def fetch(url, headers, timeout):
        return 200, body, ""
    return fetch


def _models(*lengths):
    return {"data": [{"id": f"m{i}", **({"max_model_len": n} if n is not None else {})}
                     for i, n in enumerate(lengths)]}


def test_served_context_is_the_smallest_reported_length():
    assert served_context_tokens(_models(262144, 131072)["data"]) == 131072
    assert served_context_tokens(_models(None, None)["data"]) == 0
    assert served_context_tokens([{"id": "m", "max_model_len": "131072"}, "junk", {"max_model_len": True}]) == 0


def test_knob_above_served_length_warns_and_keeps_contract(monkeypatch, caplog):
    monkeypatch.setattr(config, "VLLM_MAX_CONTEXT_TOKENS", 262144)
    monkeypatch.setattr(config, "VLLM_BASE_URL", "http://vllm:8080")
    provider = VllmProvider(fetch=_fetch(_models(131072)))
    with caplog.at_level(logging.WARNING, logger="deepassist.llm.providers"):
        models, error = asyncio.run(provider.list_models(provider.resolve({})))
    assert (models, error) == (["m0"], "")
    assert any("262144" in r.getMessage() and "131072" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("knob,served", [(131072, 131072), (100000, 131072), (0, 131072), (262144, None)])
def test_no_warning_when_knob_fits_or_nothing_to_compare(monkeypatch, caplog, knob, served):
    monkeypatch.setattr(config, "VLLM_MAX_CONTEXT_TOKENS", knob)
    monkeypatch.setattr(config, "VLLM_BASE_URL", "http://vllm:8080")
    provider = VllmProvider(fetch=_fetch(_models(served)))
    with caplog.at_level(logging.WARNING, logger="deepassist.llm.providers"):
        models, error = asyncio.run(provider.list_models(provider.resolve({})))
    assert (models, error) == (["m0"], "")
    assert not caplog.records


# ── 압축 알림 ─────────────────────────────────────────────────────

def test_compact_boundary_is_shown_with_token_counts(caplog):
    s, b = _session()
    with caplog.at_level(logging.INFO, logger=ORCH):
        out = _feed(s, [SystemMessage("compact_boundary", BOUNDARY)])
    assert out == [None]
    lines = _statuses(b)
    assert len(lines) == 1 and "transient" not in lines[0]
    assert "요약했습니다" in lines[0]["message"] and "255,444 → 62,336" in lines[0]["message"]
    assert s.turn_compactions == 1
    assert any("대화 압축" in r.getMessage() and "auto" in r.getMessage() for r in caplog.records)
    assert not any("미처리 SystemMessage" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("data", [None, {}, {"compact_metadata": "x"}, {"compact_metadata": {"pre_tokens": "많음"}},
                                  {"compact_metadata": {"pre_tokens": True, "post_tokens": -1}}])
def test_compact_boundary_with_unknown_shape_still_tells_the_fact(data):
    s, b = _session()
    _feed(s, [SystemMessage("compact_boundary", data)])
    lines = _statuses(b)
    assert len(lines) == 1 and "요약했습니다" in lines[0]["message"] and "→" not in lines[0]["message"]


def test_compacting_status_is_transient_and_shown_once_per_compaction():
    s, b = _session()
    _feed(s, [SystemMessage("status", REQUESTING), SystemMessage("status", COMPACTING),
              SystemMessage("status", COMPACTING), SystemMessage("status", COMPACT_DONE),
              SystemMessage("compact_boundary", BOUNDARY),
              SystemMessage("status", COMPACTING), SystemMessage("compact_boundary", BOUNDARY)])
    lines = _statuses(b)
    assert [bool(p.get("transient")) for p in lines] == [True, False, True, False]
    assert s.turn_compactions == 2


def test_routine_cli_statuses_are_silent(caplog):
    s, b = _session()
    with caplog.at_level(logging.INFO, logger=ORCH):
        _feed(s, [SystemMessage("status", REQUESTING), SystemMessage("status", COMPACT_DONE)])
    assert not _statuses(b)
    assert not caplog.records


def test_begin_turn_resets_compaction_state():
    s, b = _session()
    _feed(s, [SystemMessage("status", COMPACTING), SystemMessage("compact_boundary", BOUNDARY)])
    s.turn_compacting = True
    s.begin_turn()
    assert (s.turn_compactions, s.turn_compacting, s.turn_context_peak, s.turn_context_warned) == (0, False, 0, False)


# ── 점유 안내 ─────────────────────────────────────────────────────

def test_default_threshold_is_below_the_cli_compaction_point():
    """CLI는 창 − 약 33k(262,144에서 약 87%)에서 압축한다 — 기본 기준이 그보다 낮아야 압축 앞에 안내가 나간다."""
    assert config.CONTEXT_WARN_PERCENT == 85


def test_request_over_the_threshold_warns_once_per_turn(caplog):
    s, b = _session()
    with caplog.at_level(logging.WARNING, logger=ORCH):
        _feed(s, [_start(200000), _start(236000), AssistantMessage({"input_tokens": 236000}), _start(250000)])
    lines = _statuses(b)
    assert len(lines) == 1
    assert "90%" in lines[0]["message"] and "236,000 / 262,144" in lines[0]["message"]
    assert "자동으로 요약" in lines[0]["message"]
    assert "transient" not in lines[0]
    assert sum("컨텍스트 점유" in r.getMessage() for r in caplog.records) == 1
    assert s.turn_context_peak == 250000


def test_next_turn_warns_again():
    s, b = _session()
    _feed(s, [_start(240000)])
    s.begin_turn()
    _feed(s, [_start(240000)])
    assert len(_statuses(b)) == 2


def test_below_threshold_is_silent_but_recorded():
    s, b = _session()
    _feed(s, [_start(222000)])
    assert not _statuses(b)
    assert s.turn_context_peak == 222000


def test_threshold_is_inclusive():
    s, b = _session()
    _feed(s, [_start(222823)])
    assert len(_statuses(b)) == 1 and "85%" in _statuses(b)[0]["message"]


def test_cache_tokens_count_toward_the_window():
    """캐시된 토큰은 `input_tokens`에서 빠지지만 창은 그대로 차지한다."""
    s, b = _session()
    _feed(s, [AssistantMessage({"input_tokens": 1000, "cache_read_input_tokens": 200000,
                                "cache_creation_input_tokens": 40000})])
    assert len(_statuses(b)) == 1 and s.turn_context_peak == 241000


def test_usage_carried_only_by_message_delta_is_read():
    """게이트웨이에 따라 `message_start`의 입력 토큰이 0이고 `message_delta`에만 실린다."""
    s, b = _session()
    _feed(s, [_start(0), _delta({"input_tokens": 240000, "output_tokens": 50})])
    assert len(_statuses(b)) == 1 and s.turn_context_peak == 240000


def test_unknown_window_never_states_a_ratio():
    """노브가 빈 프로바이더 — 서버는 실제 서빙 길이를 모른다. CLI가 가정한 200k로 비율을 말하면 거짓이 된다."""
    s, b = _session(window=0)
    _feed(s, [_start(999999)])
    assert not _statuses(b)
    assert s.turn_context_peak == 999999


def test_zero_percent_turns_the_notice_off(monkeypatch):
    monkeypatch.setattr(config, "CONTEXT_WARN_PERCENT", 0)
    s, b = _session()
    _feed(s, [_start(262000)])
    assert not _statuses(b)


def test_subagent_usage_is_not_attributed_to_the_main_conversation():
    """서브에이전트는 자기 컨텍스트가 따로 있다 — 그 점유를 이 대화의 비율로 말하면 거짓이다."""
    s, b = _session()
    _feed(s, [_start(260000, parent="toolu_sub"), _delta({"input_tokens": 260000}, parent="toolu_sub"),
              AssistantMessage({"input_tokens": 260000}, parent_tool_use_id="toolu_sub")])
    assert not [p for p in _statuses(b) if "컨텍스트" in p.get("message", "")]
    assert s.turn_context_peak == 0


@pytest.mark.parametrize("usage", [None, {}, "x", {"input_tokens": "많음"}, {"input_tokens": True}, {"input_tokens": -5}])
def test_unreadable_usage_is_ignored(usage):
    s, b = _session()
    _feed(s, [AssistantMessage(usage), StreamEvent({"type": "message_start", "message": usage}),
              StreamEvent({"type": "message_delta", "delta": {}, "usage": usage})])
    assert not _statuses(b) and s.turn_context_peak == 0


# ── 턴 요약 ───────────────────────────────────────────────────────

def test_context_note_reports_peak_ratio_and_compactions():
    s, _ = _session()
    assert context_note(s) == ""
    s.turn_context_peak, s.turn_compactions = 131072, 2
    assert context_note(s) == " · 컨텍스트 최대 131,072/262,144(50%) · 압축 2회"
    s.context_window = 0
    assert context_note(s) == " · 컨텍스트 최대 131,072(창 미지정) · 압축 2회"
