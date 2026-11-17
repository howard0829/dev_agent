#!/usr/bin/env python3
"""이미지 입력 0단계 실측 — 실제 SDK · 실제 CLI · 가짜 비전 LLM (선택: 실제 LiteLLM 경유).

설계: `docs/design/image-input.html` §13(P0-2 ~ P0-8). 코드를 고치기 **전에** SDK·CLI·LiteLLM이 이미지를 어떻게 다루는지
잰다. 그 결과로 이미지 상한(`IMAGE_MAX_BYTES`) · 긴 변(`max_edge`) · 서버 검사 규칙을 정한다.

구성
    SDK `query()`(서버의 `_sdk_query`) + in-process MCP 서버 `deepassist`(도구 `read` 하나 — 설계 D5대로 텍스트 헤더 + 이미지
    블록을 돌려준다) + 번들 CLI. 옵션은 `orchestrator._build_options`와 같은 것만 골라 준다 — env는 `llm/env.build_agent_env`,
    내장 도구 차단은 `config.DISABLED_BUILTINS`, `setting_sources=[]`, 부분 메시지 스트림, `max_buffer_size`.

    가짜 비전 LLM은 요청에 실린 이미지를 **실제로 디코드**해 가운데 영역의 색으로 숫자(0~15)를 읽는다. 이미지가 없으면 읽지
    못한다 — 그래서 "숫자를 맞혔다"가 곧 "모델 요청에 쓸 수 있는 이미지가 도착했다"이다.

시나리오 (CLI 직결 — 가짜 Anthropic Messages API)
    T0  도구가 텍스트만 돌려준다                       **음성 대조** — 숫자를 읽지 못해야 한다
    T1  PNG 800×600 (작다)                             이미지 블록이 모델 요청에 도착 · 숫자 일치 (P0-2)
    T2  PNG 4000×3000                                  CLI가 리사이즈하는가 · 받은 해상도 (P0-6)
    T3  JPEG 약 2MB (원본 상한 후보)                    프레임 · 세션 기록 한 줄 · count_tokens · 스풀 (P0-3 · P0-4 · P0-5)
    T4  GIF · WebP                                     F2의 형식 그대로 통과하는가
    T5  JPEG 바이트에 media_type=image/png              CLI가 막는가, 그대로 넘기는가 (서버 검사 D6의 근거)
    T6  T1 뒤 같은 세션을 resume한 다음 턴               이전 이미지가 다시 전송되는가 (P0-7)
    T7  메인이 서브에이전트를 띄우고 서브가 read          서브에이전트의 요청에도 이미지가 가는가 (설계 Q5)
    T8  2MB 이미지 read 5개를 한 이벤트 루프에서 동시에    루프 지연 (P0-8) — 텍스트만 돌려주는 같은 실행과 비교
    T9  압축되지 않는 PNG 약 2MB                       최악의 세션 기록 한 줄 — CLI가 다시 인코딩하는가 (D7 상한의 근거)

시나리오 (실제 LiteLLM 경유 — `--litellm`을 주면, 가짜 OpenAI 호환 백엔드)
    L1  hosted_vllm/ 접두(chat completions)            Anthropic 이미지 블록이 업스트림 형식으로 바뀌어 도착하는가
    L2  openai/ 접두(LiteLLM 1.109: Responses API)      같은 것을 운영 샘플 설정(`litellm.config.sample.yaml`)의 접두로

무엇을 재지 않나
    - 실제 비전 모델의 품질 · 실제 vLLM의 멀티모달 설정(이미지 개수 상한 등) · 업스트림의 실제 오류 문구(설계 D12).
      운영 모델은 비전을 지원한다는 운영 결정 아래, 그 확인(P0-1)은 운영에서 한다.
    - 클라 쪽(확장 `read` · 붙여넣기) — 아직 코드가 없다.

실행 (리포 루트, claude-agent-sdk · Pillow가 있는 Python)
    python tools/harness/image_phase0.py
    python tools/harness/image_phase0.py --only T1,T3 --dump /tmp/img0
    python tools/harness/image_phase0.py --litellm /path/to/venv/bin/litellm   # L1 · L2 포함

격리 원칙
- LLM 요청은 밖으로 나가지 않는다. 임시 HOME · 작업 디렉토리를 쓰고 끝나면 지운다. CLAUDE_CONFIG_DIR는 설정하지 않는다.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image  # noqa: E402

MODEL = "vllm-glm-5.3-flash"
TOOL = "mcp__deepassist__read"
_IMG = re.compile(r"\[\[IMG file=([\w.\-]+)(?: mode=(\w+))?\]\]")
_SUB = re.compile(r"\[\[SUB file=([\w.\-]+)\]\]")
_ASK = "[[ASK]]"
_DATA_URI = re.compile(r"data:(image/[a-z+]+);base64,([A-Za-z0-9+/=]+)")
_MAGIC = ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"),
          (b"GIF87a", "image/gif"), (b"GIF89a", "image/gif"))


# ─────────────────────────────── 이미지 ───────────────────────────────

def _sniff(raw: bytes) -> str:
    for magic, mt in _MAGIC:
        if raw.startswith(magic):
            return mt
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return "?"


def make_image(code: int, size: tuple[int, int], fmt: str, *, noise: bool = False, quality: int = 95) -> bytes:
    """가운데 1/3 영역을 `code`가 정하는 색으로 칠한 이미지. 바깥은 그라디언트(작게) 또는 잡음(크게)."""
    w, h = size
    if noise:
        img = Image.frombytes("RGB", (w, h), random.Random(code).randbytes(w * h * 3))
    else:
        img = Image.linear_gradient("L").resize((w, h)).convert("RGB")
    cx, cy = w // 3, h // 3
    img.paste((code * 16 + 8, 64, 192), (cx, cy, 2 * cx, 2 * cy))
    buf = io.BytesIO()
    if fmt == "GIF":
        img.convert("P", palette=Image.ADAPTIVE, colors=64).save(buf, "GIF")
    elif fmt == "JPEG":
        img.save(buf, "JPEG", quality=quality)
    else:
        img.save(buf, fmt)
    return buf.getvalue()


def read_code(raw: bytes) -> tuple[int | None, tuple[int, int] | None]:
    """받은 이미지 → (숫자, 해상도). 디코드하지 못하면 (None, None)."""
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:  # noqa: BLE001 — 깨진 이미지는 "읽지 못함"이다
        return None, None
    w, h = img.size
    box = img.crop((w * 4 // 9, h * 4 // 9, w * 5 // 9, h * 5 // 9)).resize((1, 1), Image.BOX)
    r = box.getpixel((0, 0))[0]
    return max(0, min(15, (r - 8 + 8) // 16)), (w, h)


# ─────────────────────────────── 가짜 비전 LLM (Anthropic) ───────────────────────────────

def _blocks(msg: dict) -> list:
    c = msg.get("content")
    return [{"type": "text", "text": c}] if isinstance(c, str) else [b for b in c or [] if isinstance(b, dict)]


def _texts(msg: dict) -> str:
    return "\n".join(b.get("text", "") for b in _blocks(msg) if b.get("type") == "text")


def _images_in(obj) -> list[dict]:
    """요청 본문 어디에 있든 Anthropic 이미지 블록을 모두 찾는다(tool_result 안 포함)."""
    found = []
    if isinstance(obj, dict):
        if obj.get("type") == "image" and isinstance(obj.get("source"), dict):
            found.append(obj)
        for v in obj.values():
            found += _images_in(v)
    elif isinstance(obj, list):
        for v in obj:
            found += _images_in(v)
    return found


class Recorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.count_tokens: list[dict] = []

    def reset(self):
        with self.lock:
            self.requests, self.count_tokens = [], []


REC = Recorder()


def _describe(images: list[dict]) -> list[dict]:
    out = []
    for img in images:
        src = img["source"]
        data = src.get("data") or ""
        raw = base64.b64decode(data) if src.get("type") == "base64" else b""
        code, dims = read_code(raw)
        out.append({"declared": src.get("media_type"), "actual": _sniff(raw), "bytes": len(raw), "dims": dims,
                    "code": code, "source_type": src.get("type")})
    return out


def answer_for(body: dict) -> tuple[list[dict], str]:
    """요청 → (응답 블록, stop_reason). 상태는 messages에서만 읽는다."""
    msgs = body.get("messages") or []
    first = _texts(msgs[0]) if msgs else ""
    last = msgs[-1] if msgs else {}
    sub = _SUB.search(first)
    main = _IMG.search(first)
    results = [b for m in msgs if m.get("role") == "user" for b in _blocks(m) if b.get("type") == "tool_result"]
    last_results = [b for b in _blocks(last) if b.get("type") == "tool_result"] if last.get("role") == "user" else []
    if _ASK in _texts(last):
        return [{"type": "text", "text": "다음 턴 답변."}], "end_turn"
    delegated = bool(main and not sub and main.group(2) == "agent")
    if delegated and last.get("role") == "user":
        found = re.search(r"숫자: (\d+)", json.dumps(last, ensure_ascii=False))
        if found:
            return [{"type": "text", "text": f"최종 정리 — 서브에이전트가 읽은 숫자: {found.group(1)}"}], "end_turn"
        if last_results:
            return [{"type": "text", "text": "서브에이전트의 결과를 기다린다."}], "end_turn"
    if last_results:
        images = _describe(_images_in(last_results))
        codes = [i["code"] for i in images if i["code"] is not None]
        if codes:
            return [{"type": "text", "text": f"숫자: {codes[0]}"}], "end_turn"
        return [{"type": "text", "text": "이미지 없음 — 숫자를 읽지 못했다."}], "end_turn"
    target = sub or main
    if target and not results:
        name = target.group(1)
        if delegated:
            return [{"type": "tool_use", "id": "toolu_agent0001", "name": "Agent",
                     "input": {"description": "이미지 확인", "subagent_type": "general-purpose",
                               "prompt": f"이미지의 숫자를 읽어 보고하라. [[SUB file={name}]]"}}], "tool_use"
        return [{"type": "tool_use", "id": f"toolu_read{len(msgs):04d}", "name": TOOL,
                 "input": {"file_path": name}}], "tool_use"
    return [{"type": "text", "text": "ok"}], "end_turn"


class FakeVision(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def do_GET(self):
        self._json(200, {"data": [{"id": MODEL, "type": "model"}]})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("content-length") or 0))
        body = json.loads(raw or b"{}")
        images = _describe(_images_in(body))
        if "count_tokens" in self.path:
            with REC.lock:
                REC.count_tokens.append({"bytes": len(raw), "images": len(images)})
            return self._json(200, {"input_tokens": len(raw) // 4})
        msgs = body.get("messages") or []
        role = "sub" if msgs and _SUB.search(_texts(msgs[0])) else "main"
        blocks, stop = answer_for(body)
        with REC.lock:
            REC.requests.append({"role": role, "bytes": len(raw), "images": images, "messages": len(msgs),
                                 "answer": blocks[0].get("text") or blocks[0].get("name")})
        self._stream(body, blocks, stop, len(raw) // 4)

    def _stream(self, body, blocks, stop, tokens):
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        msg = {"id": f"msg_{time.time_ns()}", "type": "message", "role": "assistant", "model": body.get("model"),
               "content": [], "stop_reason": None, "stop_sequence": None,
               "usage": {"input_tokens": tokens, "output_tokens": 0}}
        ev = [("message_start", {"type": "message_start", "message": msg})]
        for i, b in enumerate(blocks):
            if b["type"] == "text":
                ev += [("content_block_start", {"type": "content_block_start", "index": i,
                                                "content_block": {"type": "text", "text": ""}}),
                       ("content_block_delta", {"type": "content_block_delta", "index": i,
                                                "delta": {"type": "text_delta", "text": b["text"]}})]
            else:
                ev += [("content_block_start", {"type": "content_block_start", "index": i, "content_block": {
                    "type": "tool_use", "id": b["id"], "name": b["name"], "input": {}}}),
                       ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {
                           "type": "input_json_delta", "partial_json": json.dumps(b["input"], ensure_ascii=False)}})]
            ev.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
        ev += [("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                                  "usage": {"output_tokens": 5}}), ("message_stop", {"type": "message_stop"})]
        try:
            for name, data in ev:
                self.wfile.write(f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode())
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


# ─────────────────────────────── 가짜 비전 백엔드 (OpenAI 호환 — LiteLLM 뒤) ───────────────────────────────

class BackendRec:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests: list[dict] = []


BREC = BackendRec()


def _tool_name(tools) -> str:
    for t in tools or []:
        name = (t.get("function") or {}).get("name") or t.get("name") or ""
        if name.endswith("read"):
            return name
    return TOOL


class FakeOpenAI(BaseHTTPRequestHandler):
    """chat completions · responses 두 경로. 본문 어디에 있든 data URI 이미지를 찾아 디코드한다."""
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def do_GET(self):
        self._json(200, {"object": "list", "data": [{"id": "glm", "object": "model"}]})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("content-length") or 0))
        body = json.loads(raw or b"{}")
        text = raw.decode("utf-8", "replace")
        uris = _DATA_URI.findall(text)
        images = []
        for mt, data in uris:
            payload = base64.b64decode(data)
            code, dims = read_code(payload)
            images.append({"declared": mt, "actual": _sniff(payload), "bytes": len(payload), "dims": dims, "code": code})
        responses = self.path.endswith("/responses")
        if responses:
            items = body.get("input") if isinstance(body.get("input"), list) else []
            has_result = any(isinstance(i, dict) and i.get("type") == "function_call_output" for i in items)
            user_text = json.dumps(items, ensure_ascii=False)
        else:
            msgs = body.get("messages") or []
            has_result = any(m.get("role") == "tool" for m in msgs)
            user_text = json.dumps(msgs, ensure_ascii=False)
        shape = self._shape(body, responses)
        with BREC.lock:
            BREC.requests.append({"path": self.path, "images": images, "has_tool_result": has_result,
                                  "bytes": len(raw), "shape": shape})
        found = _IMG.search(user_text)
        if has_result:
            codes = [i["code"] for i in images if i["code"] is not None]
            reply = ("text", f"숫자: {codes[0]}" if codes else "이미지 없음 — 숫자를 읽지 못했다.")
        elif found:
            reply = ("tool", _tool_name(body.get("tools")), json.dumps({"file_path": found.group(1)}))
        else:
            reply = ("text", "ok")
        (self._responses if responses else self._chat)(body, reply, len(raw) // 4)

    @staticmethod
    def _shape(body, responses) -> list:
        """이미지가 어떤 자리에 실렸는가 — 진단용 요약(역할 · 블록 종류)."""
        out = []
        if responses:
            for i in body.get("input") or []:
                if isinstance(i, dict):
                    c = i.get("content") if "content" in i else i.get("output")
                    kinds = [b.get("type") for b in c if isinstance(b, dict)] if isinstance(c, list) else type(c).__name__
                    out.append(f"{i.get('type')}/{i.get('role', '')}:{kinds}")
        else:
            for m in body.get("messages") or []:
                c = m.get("content")
                kinds = [b.get("type") for b in c if isinstance(b, dict)] if isinstance(c, list) else type(c).__name__
                out.append(f"{m.get('role')}:{kinds}")
        return out

    def _chat(self, body, reply, tokens):
        base = {"id": f"chatcmpl-{time.time_ns()}", "created": int(time.time()), "model": body.get("model")}
        usage = {"prompt_tokens": tokens, "completion_tokens": 5, "total_tokens": tokens + 5}
        if reply[0] == "tool":
            call = {"id": "call_read0001", "type": "function", "function": {"name": reply[1], "arguments": reply[2]}}
            message, finish = {"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls"
        else:
            message, finish = {"role": "assistant", "content": reply[1]}, "stop"
        if not body.get("stream"):
            return self._json(200, {**base, "object": "chat.completion", "usage": usage,
                                    "choices": [{"index": 0, "message": message, "finish_reason": finish}]})
        self._sse_start()
        chunk = {**base, "object": "chat.completion.chunk"}
        if reply[0] == "tool":
            delta = {"role": "assistant", "tool_calls": [{"index": 0, **call}]}
        else:
            delta = {"role": "assistant", "content": reply[1]}
        for obj in ({**chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                    {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
                    {**chunk, "choices": [], "usage": usage}):
            self._sse(None, obj)
        self.wfile.write(b"data: [DONE]\n\n")

    def _responses(self, body, reply, tokens):
        rid = f"resp_{time.time_ns()}"
        usage = {"input_tokens": tokens, "output_tokens": 5, "total_tokens": tokens + 5}
        if reply[0] == "tool":
            item = {"type": "function_call", "id": "fc_0001", "call_id": "call_read0001", "name": reply[1],
                    "arguments": reply[2], "status": "completed"}
        else:
            item = {"type": "message", "id": "msg_0001", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": reply[1], "annotations": []}]}
        done = {"id": rid, "object": "response", "created_at": int(time.time()), "status": "completed",
                "model": body.get("model"), "output": [item], "usage": usage}
        if not body.get("stream"):
            return self._json(200, done)
        self._sse_start()
        seq = iter(range(1000))
        started = {**done, "status": "in_progress", "output": []}
        events = [("response.created", {"response": started})]
        if reply[0] == "tool":
            events += [("response.output_item.added", {"output_index": 0, "item": {**item, "arguments": "",
                                                                                 "status": "in_progress"}}),
                       ("response.function_call_arguments.delta", {"item_id": item["id"], "output_index": 0,
                                                                  "delta": item["arguments"]}),
                       ("response.function_call_arguments.done", {"item_id": item["id"], "output_index": 0,
                                                                 "arguments": item["arguments"]})]
        else:
            part = {"type": "output_text", "text": "", "annotations": []}
            events += [("response.output_item.added", {"output_index": 0, "item": {**item, "content": [],
                                                                                 "status": "in_progress"}}),
                       ("response.content_part.added", {"item_id": item["id"], "output_index": 0,
                                                        "content_index": 0, "part": part}),
                       ("response.output_text.delta", {"item_id": item["id"], "output_index": 0, "content_index": 0,
                                                       "delta": reply[1]}),
                       ("response.output_text.done", {"item_id": item["id"], "output_index": 0, "content_index": 0,
                                                      "text": reply[1]}),
                       ("response.content_part.done", {"item_id": item["id"], "output_index": 0, "content_index": 0,
                                                       "part": {**part, "text": reply[1]}})]
        events += [("response.output_item.done", {"output_index": 0, "item": item}),
                   ("response.completed", {"response": done})]
        for name, obj in events:
            self._sse(name, {"type": name, "sequence_number": next(seq), **obj})

    def _sse_start(self):
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()

    def _sse(self, name, obj):
        head = f"event: {name}\n" if name else ""
        self.wfile.write(f"{head}data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode())

    def _json(self, status, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


# ─────────────────────────────── SDK 실행 ───────────────────────────────

class Run:
    """CLI 한 번(= 서버의 한 턴). 프레임 크기 · 결과 · 세션 id를 모은다."""

    def __init__(self):
        self.frames: list[tuple[str, int]] = []
        self.results: list[str] = []
        self.errors: list[str] = []
        self.session_id = ""
        self.cli_version = ""
        self.tool_calls = 0


def build_server(files: dict[str, tuple[bytes, str]], mode: str, run_box: list):
    from claude_agent_sdk import create_sdk_mcp_server, tool

    async def read(args):
        run_box[0].tool_calls += 1
        name = str(args.get("file_path") or "")
        raw, declared = files[name]
        header = f"🖼 {name} (이미지 {declared} · {len(raw) // 1024}KB)"
        if mode == "text":
            return {"content": [{"type": "text", "text": header + "\n(텍스트만 — 이미지 블록 없음)"}]}
        return {"content": [{"type": "text", "text": header},
                            {"type": "image", "data": base64.b64encode(raw).decode(), "mimeType": declared}]}

    t = tool("read", "파일을 읽는다. 이미지 파일은 이미지로 보인다.",
             {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]})(read)
    return create_sdk_mcp_server(name="deepassist", version="0.1.0", tools=[t])


def build_options(base_url: str, home: Path, cwd: Path, server, *, resume: str = "", agents: bool = False):
    from claude_agent_sdk import ClaudeAgentOptions
    from deepassist import config, sdk_cli
    from deepassist.llm.base import ResolvedTarget
    from deepassist.llm.env import AUTH_MODE_LEGACY, AgentEnvSpec, build_agent_env
    from deepassist.llm.providers import VllmProvider
    from context_gateway import PROXY_KEY

    parent = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home),
              "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
    spec = AgentEnvSpec(base_url=base_url, litellm_key=PROXY_KEY, small_model=MODEL, disable_nonessential="1",
                        mode=AUTH_MODE_LEGACY, max_context_tokens={"vLLM": 262144})
    env = build_agent_env(VllmProvider(), ResolvedTarget("vLLM", "", "", MODEL), spec, base_env=parent)
    allowed = [TOOL] + (["Agent", "Task"] if agents else [])
    opts = dict(model=MODEL, system_prompt={"type": "preset", "preset": "claude_code", "append": "이미지 실측"},
                disallowed_tools=list(config.DISABLED_BUILTINS), allowed_tools=allowed,
                mcp_servers={"deepassist": server}, permission_mode="acceptEdits", include_partial_messages=True,
                max_buffer_size=config.SDK_MAX_BUFFER_BYTES, setting_sources=[], env=env, cwd=str(cwd))
    bundled = sdk_cli.bundled_cli()
    if bundled:
        opts["cli_path"] = bundled.path
    if resume:
        opts["resume"] = resume
    return ClaudeAgentOptions(**opts)


async def run_turn(prompt: str, options, run: Run) -> Run:
    from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
    from deepassist.orchestrator import _sdk_query

    class Tap(SubprocessCLITransport):
        async def read_messages(self):
            async for data in super().read_messages():
                run.frames.append((str(data.get("type")) + "/" + str(data.get("subtype") or ""),
                                   len(json.dumps(data, ensure_ascii=False).encode())))
                if data.get("type") == "system" and data.get("subtype") == "init":
                    run.cli_version = data.get("claude_code_version") or ""
                yield data

    async def stream():
        yield {"type": "user", "message": {"role": "user", "content": prompt}}

    prompt_iter = stream()
    try:
        async for msg in _sdk_query(prompt=prompt_iter, options=options, transport=Tap(prompt_iter, options)):
            name = type(msg).__name__
            if name == "ResultMessage":
                run.results.append(str(getattr(msg, "result", "") or ""))
                run.session_id = getattr(msg, "session_id", "") or run.session_id
                if getattr(msg, "is_error", False):
                    run.errors.append(str(getattr(msg, "result", ""))[:300])
    except Exception as e:  # noqa: BLE001 — 실패도 관측 대상이다
        run.errors.append(f"{type(e).__name__}: {e}"[:300])
    return run


def transcript_facts(home: Path, sid: str) -> dict:
    """세션 기록 jsonl에서 이미지가 어떤 형태로 남는가 · 가장 긴 줄 · tool-results 스풀."""
    files = list((home / ".claude" / "projects").rglob(f"{sid}.jsonl")) if sid else []
    if not files:
        return {"found": False}
    lines = files[0].read_text(encoding="utf-8").splitlines()
    longest = max((len(ln.encode()) for ln in lines), default=0)
    with_image = [ln for ln in lines if '"type":"image"' in ln.replace(" ", "")]
    spool = list((files[0].parent / sid / "tool-results").glob("*")) if (files[0].parent / sid).exists() else []
    return {"found": True, "lines": len(lines), "longest_line": longest, "lines_with_image": len(with_image),
            "spool_files": [p.name for p in spool]}


# ─────────────────────────────── 시나리오 ───────────────────────────────

def images() -> dict[str, tuple[bytes, str]]:
    jpeg2 = make_image(9, (1800, 1300), "JPEG", noise=True, quality=92)
    return {
        "small.png": (make_image(5, (800, 600), "PNG"), "image/png"),
        "big.png": (make_image(11, (4000, 3000), "PNG"), "image/png"),
        "two.jpg": (jpeg2, "image/jpeg"),
        "pic.gif": (make_image(3, (640, 480), "GIF"), "image/gif"),
        "pic.webp": (make_image(12, (640, 480), "WEBP"), "image/webp"),
        "lie.png": (make_image(7, (640, 480), "JPEG"), "image/png"),
        "noise.png": (make_image(13, (880, 880), "PNG", noise=True), "image/png"),
    }


class Report:
    def __init__(self):
        self.rows: list[dict] = []

    def check(self, sc: str, name: str, ok: bool | None, detail: str = ""):
        mark = "INFO" if ok is None else ("PASS" if ok else "FAIL")
        self.rows.append({"scenario": sc, "check": name, "result": mark, "detail": detail})
        print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""), flush=True)


async def one(base_url, tmp: Path, files, prompt, mode="image", *, resume="", agents=False, home=None) -> tuple[Run, Path]:
    home = home or Path(tempfile.mkdtemp(prefix="h-", dir=tmp))
    cwd = home / "work"
    cwd.mkdir(exist_ok=True)
    box = [Run()]
    server = build_server(files, mode, box)
    opts = build_options(base_url, home, cwd, server, resume=resume, agents=agents)
    await run_turn(prompt, opts, box[0])
    return box[0], home


def _main_reqs():
    return [r for r in REC.requests if r["role"] == "main"]


async def scenarios(args, base_url: str, tmp: Path, rep: Report, out: dict):
    files = images()
    sizes = {k: f"{len(v[0]) // 1024}KB" for k, v in files.items()}
    print(f"테스트 이미지: {sizes}")
    want = set(args.only.split(",")) if args.only else None

    def on(name):
        return want is None or name in want

    if on("T0"):
        print("\n== T0: 도구가 텍스트만 돌려준다(음성 대조)")
        REC.reset()
        run, _ = await one(base_url, tmp, files, "이미지의 숫자를 읽어라. [[IMG file=small.png]]", mode="text")
        imgs = [i for r in REC.requests for i in r["images"]]
        rep.check("T0", "모델 요청에 이미지 블록이 없다", not imgs, f"{len(imgs)}개")
        rep.check("T0", "숫자를 읽지 못했다", any("이미지 없음" in r for r in run.results), run.results[-1:][0] if run.results else "결과 없음")
        out["T0"] = {"results": run.results, "errors": run.errors}

    if on("T1") or on("T6"):
        print("\n== T1: PNG 800×600")
        REC.reset()
        run, home = await one(base_url, tmp, files, "이미지의 숫자를 읽어라. [[IMG file=small.png]]")
        imgs = [i for r in _main_reqs() for i in r["images"]]
        rep.check("T1", "CLI init", None, f"CLI {run.cli_version} · 도구 호출 {run.tool_calls}")
        rep.check("T1", "모델 요청에 이미지 블록이 도착했다", bool(imgs), json.dumps(imgs, ensure_ascii=False))
        rep.check("T1", "숫자 일치(5)", any(r.strip() == "숫자: 5" for r in run.results),
                  run.results[-1:][0] if run.results else "결과 없음")
        tf = transcript_facts(home, run.session_id)
        rep.check("T1", "세션 기록", None, json.dumps(tf, ensure_ascii=False))
        rep.check("T1", "가장 큰 CLI stdout 프레임", None, str(max(run.frames, key=lambda f: f[1])) if run.frames else "-")
        out["T1"] = {"images": imgs, "results": run.results, "errors": run.errors, "transcript": tf,
                     "max_frame": max(run.frames, key=lambda f: f[1]) if run.frames else None}
        if on("T6") and run.session_id:
            print("\n== T6: 같은 세션 resume — 다음 턴")
            before = len(REC.requests)
            run2, _ = await one(base_url, tmp, files, f"다른 질문이다. {_ASK}", resume=run.session_id, home=home)
            reqs = REC.requests[before:]
            again = [i for r in reqs for i in r["images"]]
            rep.check("T6", "다음 턴 요청에 이전 이미지가 다시 실린다", None,
                      f"요청 {len(reqs)}개 · 이미지 {len(again)}개 · 요청 크기 {[r['bytes'] for r in reqs]} · 결과 {run2.results}")
            out["T6"] = {"images": again, "request_bytes": [r["bytes"] for r in reqs], "errors": run2.errors}

    if on("T2"):
        print("\n== T2: PNG 4000×3000 — CLI 리사이즈")
        REC.reset()
        run, _ = await one(base_url, tmp, files, "이미지의 숫자를 읽어라. [[IMG file=big.png]]")
        imgs = [i for r in _main_reqs() for i in r["images"]]
        rep.check("T2", "받은 이미지", None, json.dumps(imgs, ensure_ascii=False))
        rep.check("T2", "숫자 일치(11)", any(r.strip() == "숫자: 11" for r in run.results), str(run.results[-1:]))
        out["T2"] = {"images": imgs, "results": run.results, "errors": run.errors}

    if on("T3"):
        print(f"\n== T3: JPEG {len(files['two.jpg'][0]) // 1024}KB — 프레임 · 세션 기록 · count_tokens")
        REC.reset()
        run, home = await one(base_url, tmp, files, "이미지의 숫자를 읽어라. [[IMG file=two.jpg]]")
        imgs = [i for r in _main_reqs() for i in r["images"]]
        tf = transcript_facts(home, run.session_id)
        big = sorted(run.frames, key=lambda f: -f[1])[:3]
        rep.check("T3", "받은 이미지", None, json.dumps(imgs, ensure_ascii=False))
        rep.check("T3", "숫자 일치(9)", any(r.strip() == "숫자: 9" for r in run.results), str(run.results[-1:]))
        rep.check("T3", "CLI stdout 프레임 상위 3", None, str(big))
        rep.check("T3", "세션 기록", None, json.dumps(tf, ensure_ascii=False))
        rep.check("T3", "count_tokens 요청", None, json.dumps(REC.count_tokens, ensure_ascii=False))
        rep.check("T3", "모델 요청 크기", None, str([r["bytes"] for r in REC.requests]))
        out["T3"] = {"images": imgs, "frames": big, "transcript": tf, "count_tokens": REC.count_tokens,
                     "results": run.results, "errors": run.errors}

    if on("T4"):
        for name, code in (("pic.gif", 3), ("pic.webp", 12)):
            print(f"\n== T4: {name}")
            REC.reset()
            run, _ = await one(base_url, tmp, files, f"이미지의 숫자를 읽어라. [[IMG file={name}]]")
            imgs = [i for r in _main_reqs() for i in r["images"]]
            rep.check("T4", f"{name} — 받은 이미지", None, json.dumps(imgs, ensure_ascii=False))
            rep.check("T4", f"{name} — 숫자 일치({code})", any(r.strip() == f"숫자: {code}" for r in run.results),
                      str(run.results[-1:]))
            out[f"T4:{name}"] = {"images": imgs, "results": run.results, "errors": run.errors}

    if on("T5"):
        print("\n== T5: JPEG 바이트에 media_type=image/png")
        REC.reset()
        run, _ = await one(base_url, tmp, files, "이미지의 숫자를 읽어라. [[IMG file=lie.png]]")
        imgs = [i for r in _main_reqs() for i in r["images"]]
        rep.check("T5", "CLI가 어떻게 넘겼는가", None,
                  f"이미지 {json.dumps(imgs, ensure_ascii=False)} · 결과 {run.results[-1:]} · 오류 {run.errors}")
        out["T5"] = {"images": imgs, "results": run.results, "errors": run.errors}

    if on("T7"):
        print("\n== T7: 서브에이전트가 이미지를 read")
        REC.reset()
        run, _ = await one(base_url, tmp, files, "서브에이전트에게 맡겨라. [[IMG file=small.png mode=agent]]", agents=True)
        sub_imgs = [i for r in REC.requests if r["role"] == "sub" for i in r["images"]]
        main_imgs = [i for r in _main_reqs() for i in r["images"]]
        rep.check("T7", "서브에이전트 요청에 이미지가 도착했다", bool(sub_imgs), json.dumps(sub_imgs, ensure_ascii=False))
        rep.check("T7", "메인 요청에는 이미지가 섞이지 않는다", not main_imgs, f"{len(main_imgs)}개")
        rep.check("T7", "메인이 서브의 결과(숫자 5)를 받았다", any("숫자: 5" in r for r in run.results),
                  str(run.results[-1:]) + f" · 오류 {run.errors}")
        out["T7"] = {"sub_images": sub_imgs, "main_images": len(main_imgs), "results": run.results, "errors": run.errors}

    if on("T9"):
        raw = files["noise.png"][0]
        print(f"\n== T9: 압축되지 않는 PNG {len(raw) // 1024}KB — 최악의 세션 기록 한 줄")
        REC.reset()
        run, home = await one(base_url, tmp, files, "이미지의 숫자를 읽어라. [[IMG file=noise.png]]")
        imgs = [i for r in _main_reqs() for i in r["images"]]
        tf = transcript_facts(home, run.session_id)
        big = sorted(run.frames, key=lambda f: -f[1])[:2]
        rep.check("T9", "받은 이미지", None, json.dumps(imgs, ensure_ascii=False))
        rep.check("T9", "숫자 일치(13)", any(r.strip() == "숫자: 13" for r in run.results), str(run.results[-1:]))
        rep.check("T9", "세션 기록", None, json.dumps(tf, ensure_ascii=False))
        rep.check("T9", "CLI stdout 프레임 상위 2", None, str(big))
        out["T9"] = {"images": imgs, "transcript": tf, "frames": big, "results": run.results, "errors": run.errors}

    if on("T8"):
        print("\n== T8: 2MB 이미지 read 5개 동시 — 이벤트 루프 지연")
        for mode in ("text", "image"):
            REC.reset()
            lags: list[float] = []
            stop = asyncio.Event()

            async def ticker():
                while not stop.is_set():
                    t0 = time.perf_counter()
                    await asyncio.sleep(0.02)
                    lags.append(time.perf_counter() - t0 - 0.02)

            tick = asyncio.create_task(ticker())
            t0 = time.perf_counter()
            runs = await asyncio.gather(*[one(base_url, tmp, files, "이미지의 숫자를 읽어라. [[IMG file=two.jpg]]",
                                              mode=mode) for _ in range(5)])
            stop.set()
            await tick
            ok = sum(1 for r, _ in runs if any("숫자: 9" in x for x in r.results))
            lags.sort()
            p95 = lags[int(len(lags) * 0.95)] * 1000 if lags else 0
            rep.check("T8", f"{mode}: 루프 지연", None, f"최대 {max(lags) * 1000:.0f}ms · p95 {p95:.0f}ms · "
                      f"소요 {time.perf_counter() - t0:.1f}s · 숫자 일치 {ok}/5")
            out[f"T8:{mode}"] = {"max_ms": max(lags) * 1000, "p95_ms": p95, "ok": ok}


async def litellm_scenarios(args, tmp: Path, rep: Report, out: dict):
    import context_gateway as cg
    files = images()
    backend = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
    backend.daemon_threads = True
    threading.Thread(target=backend.serve_forever, daemon=True).start()
    try:
        for name, prefix in (("L1", "hosted_vllm"), ("L2", "openai")):
            print(f"\n== {name}: 실제 LiteLLM({prefix}/) 경유")
            gw = cg.Gateway(args.litellm, backend.server_address[1], tmp / name, False, prefix)
            try:
                BREC.requests = []
                run, _ = await one(f"http://127.0.0.1:{gw.port}", tmp, files, "이미지의 숫자를 읽어라. [[IMG file=small.png]]")
                after = [r for r in BREC.requests if r["has_tool_result"]]
                imgs = [i for r in after for i in r["images"]]
                rep.check(name, "백엔드 경로", None, str(sorted({r["path"] for r in BREC.requests})))
                rep.check(name, "도구 결과 뒤 요청에 이미지가 도착했다", bool(imgs), json.dumps(imgs, ensure_ascii=False))
                rep.check(name, "이미지가 실린 자리", None, json.dumps(after[-1]["shape"] if after else [], ensure_ascii=False))
                rep.check(name, "숫자 일치(5)", any(r.strip() == "숫자: 5" for r in run.results),
                          str(run.results[-1:]) + f" · 오류 {run.errors}")
                out[name] = {"images": imgs, "shape": after[-1]["shape"] if after else None, "results": run.results,
                             "errors": run.errors}
            finally:
                gw.stop()
    finally:
        backend.shutdown()


async def main_async(args) -> int:
    tmp = Path(tempfile.mkdtemp(prefix="img-phase0-"))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeVision)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    rep, out = Report(), {}
    try:
        await scenarios(args, f"http://127.0.0.1:{srv.server_address[1]}", tmp, rep, out)
        if args.litellm:
            await litellm_scenarios(args, tmp, rep, out)
    finally:
        srv.shutdown()
        if args.dump:
            Path(args.dump).mkdir(parents=True, exist_ok=True)
            shutil.copytree(tmp, Path(args.dump) / "run", dirs_exist_ok=True)
        shutil.rmtree(tmp, ignore_errors=True)
    fails = [r for r in rep.rows if r["result"] == "FAIL"]
    print(f"\n판정: PASS {sum(r['result'] == 'PASS' for r in rep.rows)} · FAIL {len(fails)} · INFO "
          f"{sum(r['result'] == 'INFO' for r in rep.rows)}")
    if args.json:
        Path(args.json).write_text(json.dumps({"rows": rep.rows, "detail": out}, ensure_ascii=False, indent=1,
                                              default=str), encoding="utf-8")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="쉼표로 구분한 시나리오(T0~T9)")
    ap.add_argument("--litellm", help="LiteLLM 실행 파일 — 주면 L1 · L2(실제 LiteLLM 경유)도 돈다")
    ap.add_argument("--json")
    ap.add_argument("--dump", help="임시 HOME(세션 기록)을 이 디렉토리에 남긴다")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
