"""이미지 입력 1단계 — 위임 `read`의 이미지 결과 · 서버 스풀 이미지 · 광고 · 상한 (`docs/design/image-input.html`).

## 왜 이 테스트가 있나

이미지가 모델에 닿는 경로가 없었다. 확장의 `read`는 이미지를 "바이너리"로 거부했고, 서버 `_delegate`는 결과를 언제나 텍스트
한 덩어리로 돌려줬다. 1단계는 확장이 `tool_result.image`를 싣고 서버가 그것을 MCP 이미지 블록으로 바꾼다. 비전을 못 보는 모델에
이미지가 가면 업스트림 400이 나고 그 대화의 이후 모든 턴이 실패하므로, 넘길지는 이 턴의 모델로 서버가 정한다.

고정하는 계약
  · 이 턴의 모델이 `VISION_MODELS`(`*` = 전체)에 있으면 `content`가 [텍스트 헤더, 이미지 블록]이다. 없으면 텍스트만 + 이유.
  · 형식은 base64 앞부분의 매직 바이트로 본다. 선언과 어긋나면 버리지 않고 고친다(설계 D6 개정 2). 모르는 형식 · 깨진
    base64 · 상한 초과 · 모양이 틀린 필드는 이미지를 넘기지 않고 이유를 덧붙인다. `success`/`is_error`는 클라 값 그대로다.
  · `image`가 없는 결과는 종전과 바이트 하나 다르지 않다(텍스트 블록 하나).
  · 서버 스풀의 이미지(CLI가 저장한 원본)는 텍스트로 읽지 않는다(D13) — 2MB JPEG가 깨진 문자 20만 자로 컨텍스트에 들어갔다.
  · 광고(`session_init.config.image_input`)는 `VISION_MODELS`가 있을 때만 · 원본 상한은 WS 수신 상한에 맞춘다.

## 음성 대조 (구현 전 `8c8d9c5`의 `deepassist/`로 이 파일을 돌렸다, 2026-11-17)
  · 30건 중 29건이 실패·오류다(`image` 필드를 읽는 코드 · `config.vision_allowed` · `Session.turn_model`이 없다). 통과하는 1건은
    종전 동작을 기록한 `test_spool_image_is_not_read_as_text`다 — 구현 전에는 스풀 이미지가 텍스트로 읽혔다.
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import struct
import zlib

import pytest

from deepassist import config, prompts
from deepassist.tools import delegated
from deepassist.ws.session import Session


def _png(w: int = 4, h: int = 3) -> bytes:
    raw = b"".join(b"\x00" + b"\x10\x20\x30" * w for _ in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + b"\x00" * 64
GIF = b"GIF89a\x04\x00\x03\x00" + b"\x00" * 32
WEBP = b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 40


class Bridge:
    def __init__(self, result):
        self.result = result
        self.sent = []

    async def request(self, msg_type, payload, timeout=None, max_timeout=None):
        return self.result

    async def send(self, msg_type, payload):
        self.sent.append((msg_type, payload))

    def send_soon(self, msg_type, payload):
        self.sent.append((msg_type, payload))


def _session(result=None, model="vision-model") -> Session:
    s = Session(Bridge(result or {}))  # type: ignore[arg-type]
    s.begin_turn()
    s.turn_model = model
    return s


def _image(raw: bytes, media_type="image/png", **extra) -> dict:
    return {"media_type": media_type, "data": base64.b64encode(raw).decode(), "bytes": len(raw), **extra}


def _read(session: Session):
    return asyncio.run(delegated._delegate(session, "read", {"file_path": "D:/proj/arch.png"}))


@pytest.fixture
def vision(monkeypatch):
    monkeypatch.setattr(config, "VISION_MODELS", ["vision-model"])


# ── _delegate ─────────────────────────────────────────────────────

def test_vision_model_gets_header_and_image_block(vision):
    raw = _png()
    s = _session({"output": "🖼 D:/proj/arch.png (이미지 image/png · 4×3 · 1KB)", "success": True,
                  "image": _image(raw, width=4, height=3)})
    out = _read(s)
    assert out["is_error"] is False
    text, image = out["content"]
    assert text == {"type": "text", "text": "🖼 D:/proj/arch.png (이미지 image/png · 4×3 · 1KB)"}
    assert image == {"type": "image", "data": base64.b64encode(raw).decode(), "mimeType": "image/png"}
    assert (s.turn_images, s.turn_image_bytes) == (1, len(raw))


def test_star_means_every_model(monkeypatch):
    monkeypatch.setattr(config, "VISION_MODELS", ["*"])
    out = _read(_session({"output": "h", "success": True, "image": _image(_png())}, model="anything"))
    assert [b["type"] for b in out["content"]] == ["text", "image"]


def test_non_vision_model_gets_text_and_reason(vision):
    s = _session({"output": "🖼 h", "success": True, "image": _image(_png())}, model="text-only")
    out = _read(s)
    assert out["is_error"] is False
    assert [b["type"] for b in out["content"]] == ["text"]
    assert "이미지를 볼 수 없어" in out["content"][0]["text"]
    assert s.turn_images == 0


def test_feature_off_never_sends_images(monkeypatch):
    monkeypatch.setattr(config, "VISION_MODELS", [])
    out = _read(_session({"output": "🖼 h", "success": True, "image": _image(_png())}))
    assert [b["type"] for b in out["content"]] == ["text"]


@pytest.mark.parametrize("raw,declared,actual", [(JPEG, "image/png", "image/jpeg"), (_png(), "image/gif", "image/png"),
                                                 (GIF, "image/gif", "image/gif"), (WEBP, "image/webp", "image/webp")])
def test_media_type_comes_from_the_bytes(vision, raw, declared, actual):
    out = _read(_session({"output": "h", "success": True, "image": _image(raw, declared)}))
    assert out["content"][1]["mimeType"] == actual


@pytest.mark.parametrize("image,reason", [
    ({"media_type": "image/png", "data": base64.b64encode(b"BM" + b"\x00" * 40).decode()}, "지원하지 않는 이미지 형식"),
    ({"media_type": "image/png", "data": "@@@not base64@@@@@@@@@@@@@@"}, "깨져"),
    ({"media_type": "image/png", "data": ""}, "해석하지 못해"),
    ({"media_type": "image/png"}, "해석하지 못해"),
    ("not a dict", "해석하지 못해"),
])
def test_bad_images_are_dropped_with_a_reason(vision, image, reason):
    out = _read(_session({"output": "h", "success": True, "image": image}))
    assert [b["type"] for b in out["content"]] == ["text"]
    assert reason in out["content"][0]["text"]
    assert out["is_error"] is False


def test_image_over_the_server_limit_is_dropped(vision, monkeypatch):
    monkeypatch.setattr(config, "IMAGE_MAX_BYTES", 1000)
    out = _read(_session({"output": "h", "success": True, "image": _image(_png() + b"\x00" * 2000)}))
    assert [b["type"] for b in out["content"]] == ["text"]
    assert "상한" in out["content"][0]["text"]


def test_result_without_image_is_unchanged(vision):
    result = {"output": "📄 D:/proj/a.py (줄 1-2/2)\n1\tx\n2\ty", "success": True}
    assert _read(_session(result)) == delegated._text(result["output"])


def test_failed_read_ignores_image_field(vision):
    out = _read(_session({"output": "❌ 이미지가 상한을 넘습니다", "success": False, "image": _image(_png())}))
    assert out["is_error"] is True and [b["type"] for b in out["content"]] == ["text"]


# ── 서버 스풀의 이미지 (D13) ─────────────────────────────────────

def _spool(tmp_path, monkeypatch, name: str, raw: bytes) -> tuple[Session, str]:
    sid = "12345678-1234-1234-1234-123456789abc"
    home = tmp_path / ".claude"
    spool = home / "projects" / "-slug" / sid / "tool-results"
    spool.mkdir(parents=True)
    (spool / name).write_bytes(raw)
    monkeypatch.setattr(config, "CLAUDE_CONFIG_DIR", str(home))
    s = _session()
    s.sdk_session_ids.add(sid)
    return s, str(spool / name)


def _read_path(session: Session, path: str):
    return asyncio.run(delegated._delegate(session, "read", {"file_path": path}))


def test_spool_image_is_returned_as_an_image(vision, tmp_path, monkeypatch):
    raw = _png()
    s, path = _spool(tmp_path, monkeypatch, "mcp-deepassist-blob-1-abc.png", raw)
    out = _read_path(s, path)
    assert [b["type"] for b in out["content"]] == ["text", "image"]
    assert out["content"][1]["data"] == base64.b64encode(raw).decode()
    assert "이미 받은 이미지의 원본" in out["content"][0]["text"]


def test_spool_image_without_vision_is_a_note_not_bytes(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "VISION_MODELS", [])
    s, path = _spool(tmp_path, monkeypatch, "mcp-deepassist-blob-1-abc.jpg", JPEG * 4000)
    out = _read_path(s, path)
    text = out["content"][0]["text"]
    assert [b["type"] for b in out["content"]] == ["text"]
    assert "다시 읽지 말고" in text and len(text) < 600
    assert "\ufffd" not in text


def test_spool_image_over_the_limit_is_a_note(vision, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "IMAGE_MAX_BYTES", 100)
    s, path = _spool(tmp_path, monkeypatch, "big.png", _png() + b"\x00" * 500)
    out = _read_path(s, path)
    assert [b["type"] for b in out["content"]] == ["text"] and "상한" in out["content"][0]["text"]


def test_spool_text_is_read_as_before(vision, tmp_path, monkeypatch):
    s, path = _spool(tmp_path, monkeypatch, "toolu_1.txt", "결과 본문\n".encode())
    assert _read_path(s, path) == delegated._text("결과 본문\n")


def test_spool_image_is_not_read_as_text(monkeypatch, tmp_path):
    """종전 경로(텍스트 읽기)가 이미지를 어떻게 망쳤는지 — 이 경로로 다시 빠지면 위 테스트들이 실패한다."""
    s, path = _spool(tmp_path, monkeypatch, "x.jpg", JPEG * 4000)
    text, _ = delegated._read_spool_file(path)
    assert "\ufffd" in text


# ── 설정 · 광고 · 지침 ────────────────────────────────────────────

@pytest.mark.parametrize("models,model,ok", [([], "m", False), (["*"], "m", True), (["a", "m"], "m", True),
                                             (["a"], "m", False), (["*"], "", True)])
def test_vision_allowed(monkeypatch, models, model, ok):
    monkeypatch.setattr(config, "VISION_MODELS", models)
    assert config.vision_allowed(model) is ok
    assert config.image_input_enabled() is bool(models)


def test_image_limit_fits_inside_the_ws_frame(caplog):
    ws = 16 * 1024 * 1024
    assert config._fit_image_bytes(5 * 1024 * 1024, ws) == 5 * 1024 * 1024
    with caplog.at_level("ERROR", logger="deepassist.config"):
        fitted = config._fit_image_bytes(20 * 1024 * 1024, ws)
    assert fitted * 4 // 3 + config.CLIENT_OUTPUT_CAP_BYTES < ws
    assert any("DEEPASSIST_IMAGE_MAX_BYTES" in r.getMessage() for r in caplog.records)


def test_image_limits_wire_shape(monkeypatch):
    limits = config.image_limits()
    assert set(limits) == {"max_bytes", "max_edge", "media_types"}
    assert limits["media_types"] == ["image/png", "image/jpeg", "image/gif", "image/webp"]
    assert limits["max_edge"] == 2000


def test_image_guide_only_when_enabled(monkeypatch):
    monkeypatch.setattr(config, "VISION_MODELS", [])
    assert prompts.image_guide("vision-model") == ""
    monkeypatch.setattr(config, "VISION_MODELS", ["*"])
    assert "[Image: source:" in prompts.image_guide("anything")


def test_image_guide_only_for_a_model_that_can_see(monkeypatch):
    """켠 서버라도 이 턴의 모델이 목록 밖이면 "이미지로 보인다"는 거짓이다 — 서버가 이미지를 넘기지 않는다."""
    monkeypatch.setattr(config, "VISION_MODELS", ["vision-model"])
    assert "[Image: source:" in prompts.image_guide("vision-model")
    assert prompts.image_guide("text-only") == ""


def test_attachment_hint_mentions_images_only_when_enabled(monkeypatch):
    from deepassist.orchestrator import Orchestrator
    s = _session()
    s.attached_paths = ["D:/proj/shot.png"]
    monkeypatch.setattr(config, "VISION_MODELS", [])
    off = Orchestrator()._augment_prompt(s, "이 화면을 설명해")
    s.attached_paths = ["D:/proj/shot.png"]
    monkeypatch.setattr(config, "VISION_MODELS", ["*"])
    on = Orchestrator()._augment_prompt(s, "이 화면을 설명해")
    assert "이미지로 보인다" not in off and "이미지로 보인다" in on


def test_attachment_hint_follows_this_turns_model(monkeypatch):
    """첨부 절은 턴마다 붙으므로 이 턴의 모델로 다시 판정한다(시스템 프롬프트는 이어가는 대화에서 첫 턴 것만 닿는다)."""
    from deepassist.orchestrator import Orchestrator
    monkeypatch.setattr(config, "VISION_MODELS", ["vision-model"])
    seen = {}
    for model in ("vision-model", "text-only"):
        s = _session(model=model)
        s.attached_paths = ["D:/proj/shot.png"]
        seen[model] = Orchestrator()._augment_prompt(s, "이 화면을 설명해")
    assert "이미지로 보인다" in seen["vision-model"]
    assert "이미지로 보인다" not in seen["text-only"] and "D:/proj/shot.png" in seen["text-only"]


def test_read_description_is_true_for_every_model():
    from deepassist.tools.registry import DELEGATED
    desc = next(t for t in DELEGATED if t.mcp_name == "read").description
    assert "지금 모델이 이미지를 지원하면" in desc and "켰을 때 이미지로 보인다" not in desc


# ── 대화 도중 비전을 못 보는 모델로 바꾼 턴의 거절 (설계 Q3) ──

_REJECT = "success API Error: 400 text-only is not a multimodal model"


@pytest.fixture
def switched(monkeypatch):
    monkeypatch.setattr(config, "VISION_MODELS", ["vision-model"])
    s = _session(model="text-only")
    s.conversation_images = 2
    return s


def test_rejected_turn_after_switch_tells_how_to_recover(switched):
    from deepassist.orchestrator import _image_model_error
    code, hint = _image_model_error(switched, "agent_error", _REJECT)
    assert code == "llm_image_unsupported"
    assert "text-only" in hint and "(vision-model)" in hint
    assert "로 바꾸" in hint and "새로고침" in hint and "초기화" in hint


@pytest.mark.parametrize("text", [_REJECT, "API Error: 400 bad request", "Error: image input is not supported",
                                  "ResultMessage(subtype=error_during_execution): vision not enabled"])
def test_rejection_is_recognised_by_status_or_image_words(switched, text):
    from deepassist.orchestrator import _image_model_error
    assert _image_model_error(switched, "agent_error", text) is not None, text


def test_no_switch_hint_without_the_facts(switched, monkeypatch):
    """서버가 아는 사실 넷 중 하나라도 빠지면 덮지 않는다 — 원문 그대로(또는 다른 분류)가 나간다."""
    from deepassist.orchestrator import _image_model_error
    assert _image_model_error(switched, "llm_context_length_exceeded", _REJECT) is None
    assert _image_model_error(switched, "agent_error", "API Error: 500 upstream timeout") is None
    assert _image_model_error(switched, "agent_error", "API Error: 127.0.0.1:40042 refused") is None
    switched.conversation_images = 0
    assert _image_model_error(switched, "agent_error", _REJECT) is None
    switched.conversation_images = 1
    switched.turn_model = "vision-model"
    assert _image_model_error(switched, "agent_error", _REJECT) is None
    switched.turn_model = "text-only"
    monkeypatch.setattr(config, "VISION_MODELS", [])
    assert _image_model_error(switched, "agent_error", _REJECT) is None


def test_switch_hint_lists_no_names_for_star(monkeypatch):
    from deepassist.orchestrator import _image_model_error
    monkeypatch.setattr(config, "VISION_MODELS", ["*"])
    s = _session(model="text-only")
    s.conversation_images = 1
    assert _image_model_error(s, "agent_error", _REJECT) is None, "`*`면 모든 모델이 볼 수 있다 — 전환이 원인일 수 없다"


def test_switch_hint_reaches_the_user_through_the_result_path(monkeypatch):
    """실제 경로 — CLI가 400을 오류 `ResultMessage`로 돌려준다(S1 실측 원문). 안내가 오류 카드에 실리고 원문도 남는다."""
    from deepassist.orchestrator import Orchestrator
    from deepassist.protocol import MessageType as MT

    class Rec:
        def __init__(self):
            self.sent = []

        async def send(self, t, p):
            self.sent.append((t, p))
    monkeypatch.setattr(config, "VISION_MODELS", ["vision-model"])
    bridge = Rec()
    s = Session(bridge)  # type: ignore[arg-type]
    s.begin_turn()
    s.turn_model = "text-only"
    s.conversation_images = 1
    msg = type("ResultMessage", (), {})()
    for k, v in {"subtype": "success", "is_error": True, "num_turns": 1,
                 "result": "API Error: 400 text-only is not a multimodal model"}.items():
        setattr(msg, k, v)
    asyncio.run(Orchestrator()._translate(s, msg))
    errors = [p for t, p in bridge.sent if t == MT.ERROR]
    assert len(errors) == 1 and errors[0]["code"] == "llm_image_unsupported"
    assert "새로고침" in errors[0]["message"] and "not a multimodal model" in errors[0]["message"], "원문을 지우지 않는다"


def test_conversation_images_live_for_the_conversation(vision):
    """턴 단위(`turn_images`)와 달리 대화가 끝날 때(새로고침 · resume 대상을 잃음)만 비운다."""
    s = _session({"output": "🖼 D:/proj/arch.png", "success": True, "image": _image(_png())})
    _read(s)
    assert s.conversation_images == 1
    s.begin_turn()
    assert s.conversation_images == 1 and s.turn_images == 0
    s.reset()
    assert s.conversation_images == 0


def test_dropped_image_is_not_counted(monkeypatch):
    monkeypatch.setattr(config, "VISION_MODELS", ["vision-model"])
    s = _session({"output": "🖼 D:/proj/arch.png", "success": True, "image": _image(_png())}, model="text-only")
    _read(s)
    assert s.conversation_images == 0
