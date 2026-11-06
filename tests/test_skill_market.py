"""사내 스킬 마켓 링크 — `.env` `DEEPASSIST_SKILL_MARKET_URL` → `config.SKILL_MARKET_URL` → `session_init.config.skill_market_url`.

고정하는 계약
  · 값이 있을 때만 필드를 **추가**한다(비면 키 자체가 없다 — 구 클라는 모르는 필드를 무시한다).
  · http(s) 절대 URL만 받는다 — 값은 클라 설정 패널의 링크와 `openExternal` 인자가 되므로 `javascript:`·`file:` 같은
    스킴과 호스트 없는 값은 기동 때 ERROR 한 줄과 함께 버린다(기동은 계속된다).

음성 대조(2026-11-06): 이 기능 전 config·handler로 돌리면 `_http_url`이 없어 import부터, 핸드셰이크 테스트는 키 부재로 실패한다.
"""
from __future__ import annotations

import logging

import pytest

from deepassist import config
from deepassist.skills import SkillCatalog

from test_skills_handshake import connect, make_plugin

MARKET = "https://skills.example.corp/market?team=ai"


@pytest.fixture(autouse=True)
def no_identity_gate(monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_IDENTITY", False)


def test_session_init_carries_market_url_only_when_set(tmp_path, monkeypatch):
    cat = SkillCatalog(str(make_plugin(tmp_path, "review")))
    monkeypatch.setattr(config, "SKILL_MARKET_URL", MARKET)
    assert connect(cat).init()["config"]["skill_market_url"] == MARKET
    monkeypatch.setattr(config, "SKILL_MARKET_URL", "")
    assert "skill_market_url" not in connect(cat).init()["config"]


@pytest.mark.parametrize("raw, expected", [
    ("", ""),
    ("   ", ""),
    (MARKET, MARKET),
    ("  http://10.0.0.5:8080/skills  ", "http://10.0.0.5:8080/skills"),
    ("HTTPS://Market.Corp/", "HTTPS://Market.Corp/"),
    ("javascript:alert(1)", ""),
    ("file:///etc/passwd", ""),
    ("command:workbench.action.reloadWindow", ""),
    ("market.corp/skills", ""),
    ("https://", ""),
    ("https://a b/", ""),
    ("http://[::1", ""),
])
def test_http_url_knob(monkeypatch, caplog, raw, expected):
    monkeypatch.setenv("DEEPASSIST_TEST_URL", raw)
    with caplog.at_level(logging.ERROR, logger="deepassist.config"):
        assert config._http_url("DEEPASSIST_TEST_URL") == expected
    assert ("http(s) 절대 URL이 아니다" in caplog.text) == bool(raw.strip() and not expected)


def test_env_sample_lists_the_knob():
    import pathlib
    text = (pathlib.Path(__file__).resolve().parent.parent / ".env.sample").read_text(encoding="utf-8")
    assert "\nDEEPASSIST_SKILL_MARKET_URL=" in text
