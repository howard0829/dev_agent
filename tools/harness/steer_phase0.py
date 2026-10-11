#!/usr/bin/env python3
"""실행 중 추가 지시(mid-turn steering) 설계 — 0단계 판별 하네스.

설계: docs/design/mid-turn-steering.html §03(F1~F12) · §12 0단계 · §13 P0-1~P0-13.
이 기능은 **우리가 소유하지 않은 계약**(CLI가 실행 중에 들어온 stdin 사용자 메시지를 언제·어떻게 모델에게
끼워 넣는가 · `command_lifecycle` 프레임이 오는가 · `priority`/`uuid`/`origin`을 어떻게 다루는가)에 기댄다.
SDK·CLI를 올릴 때마다 이 하네스로 다시 잰다. 통과하기 전에는 `DEEPASSIST_STEER`를 광고하지 않는다.

무엇을 재나 (설계 §13의 번호와 같다)
    P0-0  기록: SDK·CLI 버전 · 한 턴에서 관측된 system subtype(`session_state_changed`·`command_lifecycle` 유무)
    P0-1  도구 실행 중(`slow_step`) 들어온 `priority:"next"` 추가 지시가 **첫 result 전**의 API 요청에 실리는가 — N회 반복, 전달률
    P0-1N 음성 대조: priority를 생략하면 어디에 실리는가(F4 — 원격 플래그 없이는 `later`일 것)
    P0-2  uuid를 준 메시지에만 `command_lifecycle`(queued→started→completed)이 오는가 · 첫 메시지의 `started` 시점(D11 감시선)
    P0-3  도구 없이 긴 답을 쓰는 중(경우 B) 들어온 추가 지시 — result #1 → started → result #2, 세션 id 불변
    P0-5  `origin:{kind:"human"}` 유무에 따라 모델이 받는 틀이 달라지는가(요청 본문에서 추가 지시를 감싼 글을 기록)
    P0-7  `session_state_changed`가 SDK 소비자에게 보이는가(F2의 한계 해당 여부)
    P0-8  출력이 나오기 전에 보낸 후속 메시지가 턴을 끊지 않는가(`turn_preempted` 없음, F8)
    P0-9  입력 스트림이 `query()`와 같은 이벤트 루프에서 소비되는가(F12 — 회귀 감시)
    P0-10 추가 지시가 든 세션 기록(jsonl)이 `transcript_restore.line_ok`를 통과하고 `resume`이 되는가
    P0-11 입력 스트림을 열어 둔 채 취소 / 정상 종료 — CLI 자식 프로세스가 남지 않는가
    P0-12 문자열 프롬프트 ↔ uuid만 더한 스트림 첫 메시지: 첫 API 요청 본문이 같은가(F10 · K7)
    P0-13 `UserPromptSubmit` 훅의 additionalContext가 추가 지시에도 붙는가(hooks.py 접점)
    SKIP  P0-4(상충 지시에 대한 모델 판단) · P0-6(서브에이전트 실행 중) — 실제 모델이 필요하다. 이 하네스 밖.
          P0-14(accepted 정체 상한)는 서버 코드(SteerChannel)의 단위 테스트 몫.

실행 (리포 루트에서, 서버와 같은 venv)
    python tools/harness/steer_phase0.py
    python tools/harness/steer_phase0.py --reps 10 --json /tmp/steer_phase0.json --keep

격리 원칙 (skills_phase0.py와 같다)
- LLM은 **프로세스 안의 가짜 Anthropic Messages API**다 — 시나리오별로 응답을 각본화한다(도구 호출 → 텍스트,
  느린 텍스트 스트리밍). 모델의 "말"이 아니라 **CLI가 보낸 요청 본문**과 **stdout 프레임**으로 판정한다.
  실제 LiteLLM·벤더로는 아무것도 나가지 않는다.
- 임시 디렉토리 하나에 가짜 HOME·작업 디렉토리를 만든다. CLI 기록(jsonl)도 그 아래에 쌓이고 끝나면 지운다.
- 서버 `.env`는 config가 읽지만 이 하네스가 정하는 값이 이긴다. ⚠ CLAUDE_CONFIG_DIR는 설정하지 않는다.

종료 코드: 0 = 모두 통과 · 1 = 실패 있음 · 2 = 판별 불가(하네스 실행 실패 등).
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TURN_TIMEOUT = 120.0
MODEL = "steer-probe-model"
SLOW_TOOL = "mcp__probe__slow_step"
DEFAULT_SLOW = 4.0         # slow_step이 자는 시간(초) — 추가 지시를 밀어 넣을 창
STREAM_CHUNKS = 10         # 경우 B — 느린 텍스트 스트리밍 조각 수
STREAM_CHUNK_DELAY = 0.4   # 조각 사이 지연(초)
CLI_SETTLE = 2.0           # 턴 종료 뒤 자식 프로세스 정리를 기다리는 시간(초)
RESULT_IDLE_CLOSE = 3.0    # result 뒤 이만큼 조용하면 입력 스트림을 닫는다(경우 A는 result 1개, 경우 B는 2개)


# ─────────────────────────────── 가짜 API ───────────────────────────────

def _has_tool_result(body: dict) -> bool:
    for m in body.get("messages") or []:
        c = m.get("content")
        if isinstance(c, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c):
            return True
    return False


def script_tool_then_text(seconds: float):
    """도구 결과가 없으면 slow_step 호출, 있으면 텍스트로 끝낸다 — 경우 A·C."""
    def _s(body: dict, n: int) -> dict:
        if not _has_tool_result(body):
            return {"blocks": [{"type": "tool_use", "id": f"toolu_probe_{n}", "name": SLOW_TOOL,
                                "input": {"seconds": seconds}}], "stop_reason": "tool_use"}
        return {"blocks": [{"type": "text", "text": "DONE"}], "stop_reason": "end_turn"}
    return _s


def script_slow_text(chunks: int, delay: float):
    """도구 없이 긴 답을 천천히 흘린다 — 경우 B. 두 번째 요청(큐에서 꺼낸 추가 지시)은 짧게 끝낸다."""
    def _s(body: dict, n: int) -> dict:
        if n == 0:
            return {"blocks": [{"type": "text", "text": "".join(f"LINE-{i} " for i in range(chunks))}],
                    "stop_reason": "end_turn", "chunks": chunks, "delay": delay}
        return {"blocks": [{"type": "text", "text": "DONE-2"}], "stop_reason": "end_turn"}
    return _s


class FakeAPI:
    """CLI가 보내는 /v1/messages 요청을 기록하고 각본(`script`)대로 답한다(스트리밍·비스트리밍)."""

    def __init__(self):
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        self.script = script_tool_then_text(DEFAULT_SLOW)
        self._turn_count = 0
        api = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                n = int(self.headers.get("content-length") or 0)
                raw = self.rfile.read(n) if n else b""
                try:
                    body = json.loads(raw or b"{}")
                except ValueError:
                    body = {"_raw": raw[:200].decode("utf-8", "replace")}
                path = self.path.split("?")[0]
                if path.endswith("/count_tokens"):
                    return self._json({"input_tokens": 10})
                if not path.endswith("/v1/messages"):
                    self.send_response(404)
                    self.end_headers()
                    return
                idx = api._record(body)
                spec = api.script(body, idx)
                model = body.get("model", MODEL)
                if body.get("stream"):
                    return self._sse(model, spec)
                # ⚠ 메시지 id는 응답마다 달라야 한다 — 같으면 CLI가 최종 답변을 앞의 tool_use 메시지와 합쳐 기록해
                #   다음 턴(resume)의 프롬프트가 이전 턴의 마지막 사용자 메시지에 붙는다(2026-10-11 실 서버 검증에서 발견).
                return self._json({"id": f"msg_{uuid.uuid4().hex[:12]}", "type": "message", "role": "assistant", "model": model,
                                   "content": spec["blocks"], "stop_reason": spec["stop_reason"],
                                   "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1}})

            def _json(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _ev(self, name, obj):
                self.wfile.write(f"event: {name}\ndata: {json.dumps(obj)}\n\n".encode())
                self.wfile.flush()

            def _sse(self, model, spec):
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                self._ev("message_start", {"type": "message_start", "message": {
                    "id": f"msg_{uuid.uuid4().hex[:12]}", "type": "message", "role": "assistant", "model": model, "content": [],
                    "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 1}}})
                for i, blk in enumerate(spec["blocks"]):
                    if blk["type"] == "text":
                        self._ev("content_block_start", {"type": "content_block_start", "index": i,
                                                         "content_block": {"type": "text", "text": ""}})
                        chunks, delay = spec.get("chunks", 1), spec.get("delay", 0.0)
                        text = blk["text"]
                        step = max(1, len(text) // chunks)
                        for j in range(0, len(text), step):
                            self._ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                                             "delta": {"type": "text_delta",
                                                                       "text": text[j:j + step]}})
                            if delay:
                                time.sleep(delay)
                    else:
                        self._ev("content_block_start", {"type": "content_block_start", "index": i,
                                                         "content_block": {"type": "tool_use", "id": blk["id"],
                                                                           "name": blk["name"], "input": {}}})
                        self._ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                                         "delta": {"type": "input_json_delta",
                                                                   "partial_json": json.dumps(blk["input"])}})
                    self._ev("content_block_stop", {"type": "content_block_stop", "index": i})
                self._ev("message_delta", {"type": "message_delta",
                                           "delta": {"stop_reason": spec["stop_reason"], "stop_sequence": None},
                                           "usage": {"output_tokens": 1}})
                self._ev("message_stop", {"type": "message_stop"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def _record(self, body: dict) -> int:
        with self._lock:
            idx = self._turn_count
            self._turn_count += 1
            self.requests.append({"at": time.monotonic(), "body": body, "n": idx})
            return idx

    def begin_turn(self, script) -> int:
        """새 턴의 각본을 걸고 기록 위치를 돌려준다(이 턴의 요청 번호는 0부터)."""
        with self._lock:
            self.script = script
            self._turn_count = 0
            return len(self.requests)

    def since(self, mark: int) -> list[dict]:
        with self._lock:
            return list(self.requests[mark:])

    def close(self):
        self.server.shutdown()
        self.server.server_close()


# ─────────────────────────────── 요청 본문 판독 ───────────────────────────────

def text_blocks(body: dict) -> list[tuple[str, str]]:
    """요청 본문 messages의 (role, 텍스트) — user·system 역할 모두(도구 결과 안의 텍스트 포함).

    ⚠ CLI 2.1.x는 턴 도중 끼워 넣는 글(출처 없는 추가 지시 · 훅의 additionalContext)을 messages 배열 안의
    **`role: "system"` 메시지**로 보낼 수 있다. user만 보면 전달됐는데 "안 보인다"로 오판한다(첫 실행에서 실제로 그랬다).
    """
    out = []
    for m in body.get("messages") or []:
        role = m.get("role")
        if role not in ("user", "system"):
            continue
        c = m.get("content")
        if isinstance(c, str):
            out.append((role, c))
            continue
        for b in c or []:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text":
                out.append((role, b.get("text", "")))
            elif b.get("type") == "tool_result":
                cc = b.get("content")
                if isinstance(cc, str):
                    out.append((role, cc))
                elif isinstance(cc, list):
                    out.extend((role, x.get("text", "")) for x in cc if isinstance(x, dict) and x.get("type") == "text")
    return out


def user_blocks(body: dict) -> list[str]:
    return [t for _, t in text_blocks(body)]


def block_with(body: dict, marker: str) -> tuple[str, str] | None:
    """marker를 담은 (role, 텍스트) — 없으면 None."""
    for role, t in text_blocks(body):
        if marker in t:
            return role, t
    return None


def contains(body: dict, marker: str) -> bool:
    return marker in json.dumps(body, ensure_ascii=False)


# ─────────────────────────────── 입력 스트림 ───────────────────────────────

class SteerStream:
    """턴 수명 동안 열려 있는 SDK 입력 스트림의 하네스 판 — 첫 메시지 뒤 `push()`된 것을 흘린다(설계 D2)."""

    def __init__(self, first: dict):
        self.first = first
        self.q: asyncio.Queue = asyncio.Queue()
        self.consumer_loop: int | None = None
        self.pushed: list[dict] = []

    async def stream(self):
        self.consumer_loop = id(asyncio.get_running_loop())
        yield self.first
        while True:
            item = await self.q.get()
            if item is None:
                return
            yield item

    def push(self, msg: dict) -> None:
        self.pushed.append(msg)
        self.q.put_nowait(msg)

    def close(self) -> None:
        self.q.put_nowait(None)


def user_msg(text: str, *, uuid_: str | None = None, priority: str | None = None,
             origin: bool = False) -> dict:
    """stdin 사용자 메시지(설계 D5의 형태)."""
    m = {"type": "user", "message": {"role": "user", "content": text}, "parent_tool_use_id": None,
         "session_id": ""}
    if uuid_:
        m["uuid"] = uuid_
    if priority:
        m["priority"] = priority
    if origin:
        m["origin"] = {"kind": "human"}
    return m


# ─────────────────────────────── 격리 환경 ───────────────────────────────

def prepare(root: Path, api_port: int) -> dict:
    home, cwd = root / "home", root / "agent_cwd"
    for d in (home / ".claude", cwd):
        d.mkdir(parents=True, exist_ok=True)
    os.environ.update({
        "HOME": str(home),
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{api_port}",
        "DEEPASSIST_LITELLM_KEY": "probe-gateway-key",
        "DEEPASSIST_MODEL": MODEL,
        "DEEPASSIST_SMALL_MODEL": MODEL,
        "DEEPASSIST_DEFAULT_PROVIDER": "vLLM",
        "DEEPASSIST_AGENT_CWD": str(cwd),
        "DEEPASSIST_MCP_SERVERS": "{}",
        "DEEPASSIST_STREAM_PARTIAL": "0",
        "DEEPASSIST_APPROVAL_TOOLS": "",
        "DEEPASSIST_ALLOW_SUBAGENTS": "0",
        "DEEPASSIST_SKILLS_DIR": str(root / "no-skills"),
    })
    for k in ("CLAUDE_CONFIG_DIR", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        os.environ.pop(k, None)
    return {"home": home, "cwd": cwd}


def child_cli_count() -> int:
    """이 프로세스의 자식 중 CLI(`claude`) 프로세스 수 — P0-11의 고아 판정."""
    try:
        out = subprocess.run(["ps", "-ax", "-o", "pid=,ppid=,comm="], capture_output=True, text=True,
                             timeout=5).stdout
    except Exception:  # noqa: BLE001 — ps가 없으면 판정 불가
        return -1
    me, n = os.getpid(), 0
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[1].isdigit() and int(parts[1]) == me and "claude" in parts[2]:
            n += 1
    return n


# ─────────────────────────────── 실행 ───────────────────────────────

class Probe:
    def __init__(self, api: FakeAPI, slow_seconds: float):
        sys.path.insert(0, str(REPO))
        from deepassist.orchestrator import Orchestrator   # noqa: E402 — env를 정한 뒤에 import
        from deepassist.ws.session import Session          # noqa: E402
        self.Orchestrator, self.Session = Orchestrator, Session
        self.api, self.slow_seconds = api, slow_seconds
        self.tool_started = asyncio.Event()
        self.tool_loop: int | None = None
        self.harness_loop: int | None = None
        self.raw: list[dict] = []          # 파서 앞 원시 프레임(install_raw_tap)
        self.install_raw_tap()

    def install_raw_tap(self) -> None:
        """SDK 파서 **앞**의 원시 stdout 프레임을 본다 — 파서가 모르는 최상위 type을 버리면 소비자는 영영 모른다.

        `_internal.client.parse_message`를 감싼다(판정용 계측 — 운영 코드에 넣지 말 것).
        """
        from claude_agent_sdk._internal import client as sdk_client
        orig = sdk_client.parse_message
        probe = self

        def tapped(data):
            msg = orig(data)
            if isinstance(data, dict):
                probe.raw.append({"type": data.get("type"), "subtype": data.get("subtype"),
                                  "command_uuid": data.get("command_uuid"), "state": data.get("state"),
                                  "parsed": msg is not None, "at": time.monotonic()})
            return msg
        sdk_client.parse_message = tapped

    def _session(self):
        class Bridge:
            async def request(self, *a, **k):
                return {"output": "", "success": True}

            async def send(self, *a, **k):
                pass

            def send_soon(self, *a, **k):
                pass

        s = self.Session(Bridge())  # type: ignore[arg-type]
        s.workspace, s.os = "/home/probe/proj", "linux"
        return s

    def _probe_server(self):
        from claude_agent_sdk import create_sdk_mcp_server, tool
        probe = self

        async def slow_step(args: dict) -> dict:
            probe.tool_loop = id(asyncio.get_running_loop())
            probe.tool_started.set()
            await asyncio.sleep(float(args.get("seconds", probe.slow_seconds)))
            return {"content": [{"type": "text", "text": "slow_step done"}]}

        return create_sdk_mcp_server(name="probe", version="0.1.0",
                                     tools=[tool("slow_step", "느린 단계(초)", {"seconds": float})(slow_step)])

    def _options(self, overrides: dict | None = None, stderr: list | None = None):
        opts = self.Orchestrator()._build_options(self._session())
        servers = dict(opts.mcp_servers or {})
        servers["probe"] = self._probe_server()
        allowed = list(opts.allowed_tools or []) + [SLOW_TOOL]
        changes = {"mcp_servers": servers, "allowed_tools": allowed}
        if stderr is not None:
            changes["stderr"] = stderr.append
        changes.update(overrides or {})
        return dataclasses.replace(opts, **changes)

    async def turn(self, prompt: str | SteerStream, *, script, steers: list[dict] | None = None,
                   trigger: str = "tool", overrides: dict | None = None, cancel_after: float | None = None) -> dict:
        """턴 하나. `steers`는 `trigger`가 성립한 뒤 순서대로 push된다.

        trigger: "tool"(slow_step 시작) · "request"(첫 API 요청 도착 후 0.5s) · "immediate"(첫 메시지 직후).
        """
        from claude_agent_sdk import query
        self.harness_loop = id(asyncio.get_running_loop())
        self.tool_started = asyncio.Event()
        stderr: list[str] = []
        opts = self._options(overrides, stderr)
        mark = self.api.begin_turn(script)
        raw_mark = len(self.raw)
        out = {"messages": [], "results": [], "system": [], "lifecycle": [], "user_echo": [], "error": None,
               "cancelled": False, "started_at": time.monotonic()}
        stream = prompt if isinstance(prompt, SteerStream) else None

        async def pusher():
            if not steers or stream is None:
                return
            if trigger == "tool":
                await self.tool_started.wait()
            elif trigger == "request":
                while len(self.api.since(mark)) < 1:
                    await asyncio.sleep(0.05)
                await asyncio.sleep(0.5)
            for s in steers:
                s["_pushed_at"] = time.monotonic()
                stream.push(s)
                await asyncio.sleep(0.1)

        idle_closer: asyncio.Task | None = None

        async def close_after_idle():
            # result 뒤 조용하면 스트림을 닫는다 — 추가 지시가 같은 턴에서 소화되면 result는 1개뿐이고(경우 A),
            # 큐에서 새 턴으로 처리되면(경우 B) 2개다. 어느 쪽인지는 판정 대상이라 미리 알 수 없다.
            await asyncio.sleep(RESULT_IDLE_CLOSE)
            if stream is not None:
                stream.close()

        async def go():
            nonlocal idle_closer
            async for msg in query(prompt=stream.stream() if stream else prompt, options=opts):
                name, now = type(msg).__name__, time.monotonic()
                rec = {"name": name, "at": now}
                if idle_closer is not None and name != "ResultMessage":
                    idle_closer.cancel()          # 턴이 이어진다(후속 턴의 init·lifecycle 등)
                    idle_closer = None
                if name == "SystemMessage":
                    sub = getattr(msg, "subtype", "")
                    data = getattr(msg, "data", None) or {}
                    rec["subtype"] = sub
                    out["system"].append(sub)
                    if sub == "command_lifecycle" and isinstance(data, dict):
                        out["lifecycle"].append({"uuid": data.get("command_uuid"), "state": data.get("state"),
                                                 "at": now})
                    if sub == "init":
                        out["init"] = data
                elif name == "UserMessage":
                    # CLI가 큐에서 꺼낸 메시지를 되돌려 주는 replay echo(uuid·origin 포함)일 수 있다 — lifecycle이
                    # 없을 때의 대안 신호 후보라 본문·uuid를 기록한다.
                    c = getattr(msg, "content", None)
                    text = c if isinstance(c, str) else " ".join(
                        getattr(b, "text", "") for b in (c or []) if getattr(b, "text", None))
                    out["user_echo"].append({"uuid": getattr(msg, "uuid", None), "text": text[:200],
                                             "origin": str(getattr(msg, "origin", None)), "at": now,
                                             "parent": getattr(msg, "parent_tool_use_id", None)})
                elif name == "ResultMessage":
                    out["results"].append({"subtype": getattr(msg, "subtype", None),
                                           "session_id": getattr(msg, "session_id", None),
                                           "result": (getattr(msg, "result", None) or "")[:200], "at": now})
                    if stream is not None:
                        if idle_closer is not None:
                            idle_closer.cancel()
                        idle_closer = asyncio.ensure_future(close_after_idle())
                out["messages"].append(rec)

        task = asyncio.ensure_future(go())
        push_task = asyncio.ensure_future(pusher())
        try:
            if cancel_after is not None:
                await self.tool_started.wait()
                await asyncio.sleep(cancel_after)
                task.cancel()
                out["cancelled"] = True
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            else:
                await asyncio.wait_for(task, TURN_TIMEOUT)
        except Exception as e:  # noqa: BLE001 — 판정에 남긴다
            out["error"] = f"{type(e).__name__}: {e}"
            task.cancel()
        finally:
            push_task.cancel()
            if idle_closer is not None:
                idle_closer.cancel()
            if stream is not None:
                stream.close()
        await asyncio.sleep(0.3)
        out["raw"] = self.raw[raw_mark:]
        # 원시 프레임의 lifecycle — 파서가 버렸든 아니든 여기엔 남는다(P0-2의 확정 근거).
        out["raw_lifecycle"] = [{"uuid": r["command_uuid"], "state": r["state"], "at": r["at"], "parsed": r["parsed"]}
                                for r in out["raw"] if r["type"] == "command_lifecycle"
                                or (r["type"] == "system" and r["subtype"] == "command_lifecycle")]
        out["requests"] = self.api.since(mark)
        out["stderr_tail"] = stderr[-5:]
        out["consumer_loop"] = stream.consumer_loop if stream else None
        return out


# ─────────────────────────────── 판정 ───────────────────────────────

def first_result_at(o: dict) -> float | None:
    return o["results"][0]["at"] if o["results"] else None


def delivered_before_first_result(o: dict, marker: str) -> tuple[bool, int | None]:
    """추가 지시가 첫 result **전**의 API 요청에 실렸는가 · 실린 요청 번호."""
    r1 = first_result_at(o)
    for req in o["requests"]:
        if contains(req["body"], marker):
            return (r1 is None or req["at"] < r1), req["n"]
    return False, None


def lifecycle_of(o: dict, uuid_: str) -> list[str]:
    return [e["state"] for e in o["lifecycle"] if e["uuid"] == uuid_]


async def run_all(probe: Probe, reps: int) -> list[dict]:
    from deepassist.transcript_restore import line_ok
    checks: list[dict] = []

    def check(cid, verdict, detail, data=None):
        checks.append({"id": cid, "verdict": verdict, "detail": detail, "data": data or {}})

    def tool_script():
        return script_tool_then_text(probe.slow_seconds)

    def marker():
        return f"STEER-{uuid.uuid4().hex[:8]}"

    # ── P0-0 · P0-7 · P0-9 · P0-12 — 기준 턴 둘(문자열 / uuid만 더한 스트림) ──
    base = await probe.turn("기준 질문", script=tool_script())
    init = base.get("init") or {}
    ok = base["error"] is None and base["results"]
    raw_types = sorted({(r["type"], r["subtype"], r["parsed"]) for r in base["raw"]}, key=str)
    dropped = sorted({r["type"] for r in base["raw"] if not r["parsed"]})
    check("P0-0", "INFO" if ok else "FAIL",
          f"CLI {init.get('claude_code_version', '?')} · 요청 {len(base['requests'])}건 · result {len(base['results'])}개 · "
          f"system subtype={sorted(set(base['system']))} · 원시 프레임 type={sorted({r['type'] for r in base['raw']})} · "
          f"SDK 파서가 버린 type={dropped}"
          + ("" if ok else f" · 턴 실패: {base['error'] or base['stderr_tail']}"),
          {"system": base["system"], "raw_types": raw_types})
    if not ok:
        return checks

    first_uuid = uuid.uuid4().hex
    st = SteerStream(user_msg("기준 질문", uuid_=first_uuid))
    base_s = await probe.turn(st, script=tool_script())
    same_loop = base_s["consumer_loop"] == probe.harness_loop
    check("P0-9", "PASS" if same_loop else "FAIL",
          "입력 스트림이 query()와 같은 루프에서 소비된다(asyncio.Event 전제 성립)" if same_loop
          else f"다른 루프에서 소비됐다 — consumer={base_s['consumer_loop']} harness={probe.harness_loop}")

    def req0(o):
        b = o["requests"][0]["body"] if o["requests"] else {}
        return {k: b.get(k) for k in ("messages", "system", "tools", "model")}
    eq = req0(base) == req0(base_s)
    diff = [k for k in ("messages", "system", "tools", "model") if req0(base).get(k) != req0(base_s).get(k)]
    check("P0-12", "PASS" if eq else "FAIL",
          "문자열 프롬프트와 uuid만 더한 스트림 첫 메시지의 첫 API 요청 본문이 같다" if eq
          else f"첫 요청 본문이 다르다 — 다른 키: {diff}")

    lc_first = lifecycle_of(base_s, first_uuid)
    first_asst = next((m["at"] for m in base_s["messages"] if m["name"] == "AssistantMessage"), None)
    started_at = next((e["at"] for e in base_s["lifecycle"] if e["uuid"] == first_uuid and e["state"] == "started"),
                      None)
    saw_state = "session_state_changed" in base_s["system"]
    check("P0-7", "INFO", ("session_state_changed가 SDK 소비자에게 보인다" if saw_state
                           else "session_state_changed를 보지 못했다(SDK가 sdk_host_only로 삼키거나 CLI가 안 보낸다) — "
                                "F2의 한계 해당 여부는 lifecycle로 판정한다"))

    # ── P0-2 — uuid 유무와 lifecycle ──
    lc_none = [e for e in base["lifecycle"]]
    if lc_first and started_at is not None:
        check("P0-2", "PASS",
              f"uuid 메시지의 lifecycle={lc_first} · 첫 메시지 started는 첫 AssistantMessage보다 "
              f"{'앞' if first_asst is None or started_at <= first_asst else '뒤'}({started_at - base_s['started_at']:.2f}s) · "
              f"uuid 없는 턴의 lifecycle {len(lc_none)}건", {"lifecycle": base_s["lifecycle"]})
    else:
        raw_lc = [(r["state"], r["parsed"]) for r in base_s["raw_lifecycle"] if r["uuid"] == first_uuid]
        raw_none = [(r["state"], r["parsed"]) for r in base["raw_lifecycle"]]
        if raw_lc:
            check("P0-2", "FAIL",
                  f"CLI는 lifecycle을 보낸다(원시 프레임 uuid 턴={raw_lc} · uuid 없는 턴={raw_none}) — 그러나 **SDK 파서가 버린다**"
                  f"(최상위 type이 'command_lifecycle'이라 SystemMessage가 아니다). 설계 F6·F9·D6·D11을 고쳐야 한다: "
                  f"SDK 파서를 거치지 않는 경로(원시 프레임 tap 또는 SDK 상향)가 필요하다")
        else:
            check("P0-2", "FAIL", f"command_lifecycle이 원시 프레임에도 없다 — uuid 턴 system={sorted(set(base_s['system']))} · "
                                  f"원시 type={sorted({r['type'] for r in base_s['raw']})}. D11 감시선·게이트의 전제가 깨진다"
                                  "(설계 §14 K1) — 대안 신호는 P0-2E")

    def echo_of(o, mk):
        return [e for e in o["user_echo"] if mk in e["text"]]

    # ── P0-1 — 도구 실행 중 priority:"next" (N회) ──
    hits, details = 0, []
    for i in range(reps):
        mk, su = marker(), uuid.uuid4().hex
        st = SteerStream(user_msg(f"리뷰해 줘 {i}", uuid_=uuid.uuid4().hex))
        o = await probe.turn(st, script=tool_script(),
                             steers=[user_msg(f"추가 지시 {mk}", uuid_=su, priority="next", origin=True)])
        ok_before, n = delivered_before_first_result(o, mk)
        lc = lifecycle_of(o, su)
        hits += ok_before
        r1 = first_result_at(o)
        raw_lc = [(r["state"], r["parsed"], (r["at"] < r1) if r1 else None) for r in o["raw_lifecycle"] if r["uuid"] == su]
        details.append({"rep": i, "before_first_result": ok_before, "request_n": n, "lifecycle": lc, "raw_lifecycle": raw_lc,
                        "results": len(o["results"]), "error": o["error"], "echo": echo_of(o, mk)})
    rate = f"{hits}/{reps}"
    check("P0-1", "PASS" if hits == reps else ("FAIL" if hits == 0 else "FLAKY"),
          f"priority:next 추가 지시가 첫 result 전 요청에 실림 {rate} · 원시 lifecycle(state, 파서통과, result전)="
          f"{details[0]['raw_lifecycle'] if details else []}" +
          ("" if hits == reps else f" — 상세 {details}"), {"reps": details})
    echoes = [d["echo"] for d in details if d["echo"]]
    if echoes:
        e = echoes[0][0]
        before = e["at"] < first_result_at(o) if first_result_at(o) else None
        check("P0-2E", "INFO",
              f"큐에서 꺼낸 추가 지시가 UserMessage(replay echo)로 돌아온다 {len(echoes)}/{reps} — uuid={e['uuid']} · "
              f"origin={e['origin']} · parent={e['parent']} · 첫 result 전 {before}. lifecycle 대신 '전달됨' 신호로 쓸 수 있다")
    else:
        check("P0-2E", "INFO", f"추가 지시 본문을 담은 UserMessage(replay echo)는 오지 않았다 — 수신한 UserMessage "
                               f"{[ (x['uuid'], x['text'][:40]) for x in o['user_echo']]}")

    # ── P0-1N — priority 생략 ──
    mk, su = marker(), uuid.uuid4().hex
    st = SteerStream(user_msg("리뷰해 줘", uuid_=uuid.uuid4().hex))
    o = await probe.turn(st, script=tool_script(), steers=[user_msg(f"추가 지시 {mk}", uuid_=su, origin=True)])
    ok_before, n = delivered_before_first_result(o, mk)
    check("P0-1N", "INFO",
          ("priority 생략도 첫 result 전에 실렸다 — 이 CLI의 기본값이 next이거나 플래그가 켜져 있다(명시는 그래도 유지)"
           if ok_before else
           f"priority 생략은 첫 result 전에 실리지 않았다(요청 {n} · result {len(o['results'])}개 · lifecycle={lifecycle_of(o, su)}) "
           "— F4대로 later. P0-1의 판별력이 확인된다"))

    # ── P0-3 — 경우 B: 도구 없이 긴 답 중 ──
    mk, su = marker(), uuid.uuid4().hex
    st = SteerStream(user_msg("설명해 줘", uuid_=uuid.uuid4().hex))
    o = await probe.turn(st, script=script_slow_text(STREAM_CHUNKS, STREAM_CHUNK_DELAY), trigger="request",
                         steers=[user_msg(f"추가 지시 {mk}", uuid_=su, priority="next", origin=True)])
    res = o["results"]
    lc = lifecycle_of(o, su)
    second_has = any(contains(r["body"], mk) for r in o["requests"][1:])
    sids = {r["session_id"] for r in res}
    started_between = (len(res) >= 2 and any(e["uuid"] == su and e["state"] == "started"
                                              and res[0]["at"] <= e["at"] <= res[1]["at"] for e in o["lifecycle"]))
    ok3 = len(res) >= 2 and second_has and len(sids) == 1
    echo3 = echo_of(o, mk)
    check("P0-3", "PASS" if ok3 else "FAIL",
          f"result {len(res)}개 · 둘째 요청에 추가 지시 {'있음' if second_has else '없음'} · 세션 id {len(sids)}종 · "
          f"lifecycle={lc}(started가 result#1~#2 사이 {started_between}) · replay echo {len(echo3)}건"
          + (f"(result#1 뒤 {echo3[0]['at'] - res[0]['at']:.2f}s)" if echo3 and res else "")
          + (f" · error={o['error']}" if o["error"] else ""),
          {"results": res, "lifecycle": o["lifecycle"], "echo": echo3})

    # ── P0-5 — origin 유무에 따른 틀 ──
    frames = {}
    for label, origin in (("origin", True), ("no-origin", False)):
        mk, su = marker(), uuid.uuid4().hex
        st = SteerStream(user_msg("리뷰해 줘", uuid_=uuid.uuid4().hex))
        o = await probe.turn(st, script=tool_script(), steers=[user_msg(f"추가 지시 {mk}", uuid_=su, priority="next",
                                                                           origin=origin)])
        hit = next((block_with(r["body"], mk) for r in o["requests"] if block_with(r["body"], mk)), None)
        role, blk = hit if hit else (None, "")
        ok_before, n = delivered_before_first_result(o, mk)
        frames[label] = {"role": role, "frame": blk.replace(mk, "<MARK>")[:120], "delivered_before_result": ok_before,
                         "request_n": n, "echo": echo_of(o, mk)}
    same_text = frames["origin"]["frame"] == frames["no-origin"]["frame"]
    same_role = frames["origin"]["role"] == frames["no-origin"]["role"]
    check("P0-5", "INFO",
          f"origin 있음 → role={frames['origin']['role']} 전달={frames['origin']['delivered_before_result']}(요청 {frames['origin']['request_n']}) · "
          f"없음 → role={frames['no-origin']['role']} 전달={frames['no-origin']['delivered_before_result']}(요청 {frames['no-origin']['request_n']}) · "
          f"문구 {'같음' if same_text else '다름'} · 역할 {'같음' if same_role else '다름 — origin이 없으면 사용자 발화가 아니라 system 메시지로 들어간다(F3)'} · "
          f"틀: {frames['origin']['frame']!r}", frames)

    # ── P0-8 — 출력 전 즉시 후속 ──
    mk, su = marker(), uuid.uuid4().hex
    st = SteerStream(user_msg("리뷰해 줘", uuid_=uuid.uuid4().hex))
    o = await probe.turn(st, script=tool_script(), trigger="immediate",
                         steers=[user_msg(f"추가 지시 {mk}", uuid_=su, priority="next", origin=True)])
    preempted = "turn_preempted" in o["system"]
    first_ok = bool(o["results"]) and o["results"][0]["subtype"] == "success"
    check("P0-8", "PASS" if (not preempted and first_ok) else "FAIL",
          f"turn_preempted {'있음' if preempted else '없음'} · 첫 result subtype={o['results'][0]['subtype'] if o['results'] else None} · "
          f"추가 지시 전달 {delivered_before_first_result(o, mk)}")

    # ── P0-10 — 기록 파일 · resume ──
    mk, su = marker(), uuid.uuid4().hex
    st = SteerStream(user_msg("리뷰해 줘", uuid_=uuid.uuid4().hex))
    o = await probe.turn(st, script=tool_script(), steers=[user_msg(f"추가 지시 {mk}", uuid_=su, priority="next",
                                                                       origin=True)])
    sid = o["results"][0]["session_id"] if o["results"] else None
    jsonl = next(iter((Path(os.environ["HOME"]) / ".claude" / "projects").rglob(f"{sid}.jsonl")), None) if sid else None
    if jsonl is None:
        check("P0-10", "FAIL", f"세션 기록 파일을 찾지 못했다(session_id={sid})")
    else:
        lines = [ln for ln in jsonl.read_text(encoding="utf-8").split("\n") if ln]
        bad = [i for i, ln in enumerate(lines) if not line_ok(ln)]
        queued = [i for i, ln in enumerate(lines) if "queued_command" in ln and su in ln]
        resumed = await probe.turn("이어서", script=tool_script(), overrides={"resume": sid})
        res_ok = resumed["error"] is None and resumed["requests"] and contains(resumed["requests"][0]["body"], mk)
        ok10 = not bad and res_ok
        check("P0-10", "PASS" if ok10 else "FAIL",
              f"jsonl {len(lines)}줄 · line_ok 실패 {len(bad)}건 · queued_command(uuid) 줄 {len(queued)}건 · "
              f"resume {'성공(이전 추가 지시가 맥락에 있음)' if res_ok else '실패 ' + str(resumed['error'] or resumed['stderr_tail'])}")

    # ── P0-11 — 열린 스트림 + 취소 / 정상 종료 — 고아 CLI ──
    before = child_cli_count()
    st = SteerStream(user_msg("리뷰해 줘", uuid_=uuid.uuid4().hex))
    o = await probe.turn(st, script=tool_script(), cancel_after=0.5)
    await asyncio.sleep(CLI_SETTLE)
    after_cancel = child_cli_count()
    st = SteerStream(user_msg("리뷰해 줘", uuid_=uuid.uuid4().hex))
    await probe.turn(st, script=tool_script())
    await asyncio.sleep(CLI_SETTLE)
    after_normal = child_cli_count()
    if before < 0:
        check("P0-11", "INCONCLUSIVE", "ps를 쓸 수 없어 자식 프로세스를 셀 수 없다")
    else:
        ok11 = after_cancel <= before and after_normal <= before
        check("P0-11", "PASS" if ok11 else "FAIL",
              f"CLI 자식 프로세스 — 전 {before} · 취소 뒤 {after_cancel} · 정상 종료 뒤 {after_normal}"
              + (f" · 취소 턴 error={o['error']}" if o["error"] else ""))

    # ── P0-13 — UserPromptSubmit 훅의 additionalContext ──
    from deepassist.hooks import build_hooks
    note = f"HOOK-NOTE-{uuid.uuid4().hex[:6]}"
    mk, su = marker(), uuid.uuid4().hex
    st = SteerStream(user_msg("리뷰해 줘", uuid_=uuid.uuid4().hex))
    o = await probe.turn(st, script=tool_script(), overrides={"hooks": build_hooks(approval_gate=False, prompt_context=note)},
                         steers=[user_msg(f"추가 지시 {mk}", uuid_=su, priority="next", origin=True)])
    first_b = o["requests"][0]["body"] if o["requests"] else {}
    last = o["requests"][-1]["body"] if o["requests"] else {}
    n_first = sum(t.count(note) for _, t in text_blocks(first_b))
    n_last = sum(t.count(note) for _, t in text_blocks(last))
    hit = block_with(last, mk)
    attached = bool(hit) and note in hit[1]
    if n_first == 0:
        check("P0-13", "INCONCLUSIVE", "훅 안내가 첫 요청에 없다 — 훅이 발화하지 않아 판정할 수 없다"
                                        + (f" · error={o['error']}" if o["error"] else ""))
    else:
        check("P0-13", "INFO" if (not attached and n_last == n_first) else "WARN",
              f"훅 안내 — 첫 요청 {n_first}회 · 마지막 요청 {n_last}회 · 추가 지시 블록에 "
              f"{'붙었다 — 훅을 첫 발화 뒤 비활성화해야 한다(§07)' if attached else '안 붙었다'}"
              + (" · 추가 지시 뒤 요청에서 안내가 늘었다(UserPromptSubmit이 다시 발화)" if n_last > n_first else "")
              + (f" · error={o['error']}" if o["error"] else ""))

    for cid, why in (("P0-4", "상충 지시에 대한 모델 판단 — 실제 모델로 수동 실측"),
                     ("P0-6", "서브에이전트 실행 중 전달 — 실제 모델·Agent 도구로 수동 실측"),
                     ("P0-14", "accepted 정체 상한 — 서버 SteerChannel 단위 테스트 몫")):
        check(cid, "SKIP", why)
    return checks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reps", type=int, default=3, help="P0-1 반복 횟수(기본 3)")
    ap.add_argument("--slow", type=float, default=DEFAULT_SLOW, help="slow_step이 자는 초(기본 4)")
    ap.add_argument("--json", help="결과 JSON을 쓸 경로")
    ap.add_argument("--keep", action="store_true", help="임시 디렉토리를 남긴다(가짜 HOME의 CLI 기록 포함)")
    args = ap.parse_args()

    root = Path(tempfile.mkdtemp(prefix="steer-phase0-"))
    api = FakeAPI()
    try:
        prepare(root, api.port)
        try:
            import claude_agent_sdk
        except ImportError as e:
            print(f"claude-agent-sdk가 필요합니다(requirements.txt): {e}")
            return 2
        probe = Probe(api, args.slow)
        try:
            checks = asyncio.run(run_all(probe, args.reps))
        except Exception as e:  # noqa: BLE001 — 판정 불가로 끝낸다
            ver = getattr(claude_agent_sdk, "__version__", "?")
            print(f"하네스 실행 실패 — {type(e).__name__}: {e}\n"
                  f"  claude-agent-sdk {ver}. requirements.txt 하한(0.2.160+)을 설치한 venv에서 돌릴 것.")
            return 2
    finally:
        api.close()
        if args.keep:
            print(f"임시 디렉토리 남김: {root}")
        else:
            shutil.rmtree(root, ignore_errors=True)

    sdk_version = getattr(claude_agent_sdk, "__version__", "?")
    print(f"Steer 0단계 판별 — claude-agent-sdk {sdk_version} · {socket.gethostname()}")
    for c in checks:
        print(f"  [{c['verdict']:<12}] {c['id']:<6} {c['detail']}")
    if args.json:
        Path(args.json).write_text(json.dumps({"sdk_version": sdk_version, "checks": checks},
                                              ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    verdicts = {c["verdict"] for c in checks}
    code = 1 if ("FAIL" in verdicts or "FLAKY" in verdicts) else (2 if "INCONCLUSIVE" in verdicts else 0)
    print(f"종료 코드 {code} (0 통과 · 1 실패 있음 · 2 판별 불가)")
    return code


if __name__ == "__main__":
    sys.exit(main())
