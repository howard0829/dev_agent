#!/usr/bin/env python3
"""서버 안정성 실측 — 실제 서버 · 실제 SDK/CLI · 가짜 LLM · 다중 가짜 클라.

무엇을 재나
    `python -m deepassist.main`을 자식 프로세스로 띄우고(실행 엔진도 진짜 — SDK `query()`와 번들 CLI),
    LLM만 이 프로세스 안의 가짜 Anthropic Messages API로 바꾼다. 가짜 LLM은 프롬프트의 각본 표식
    `[[T tools=N chunks=K delay=S wait=W long=L mode=... tool=read]]`대로(`wait` — 도구 호출마다 W초 뒤에 답한다 · `long` — 목록과 코드가 든 절 L개를 더한다 · `angle=1` — 백틱 없는 제네릭과 HTML을 더한다) 위임 도구(기본 `mcp__deepassist__read`, `tool=write|edit|bash|glob|grep|web_search|web_fetch`)를 N번 부른 뒤 텍스트를
    K조각으로 흘린다. 가짜 클라는 확장처럼 `tool_request`에 답하고 `sdk_transcript_append`에 확인응답한다.

    시나리오마다 다음을 판정한다(루트 CLAUDE.md "서버 코드 불변식"·ws/CLAUDE.md "사용자의 중단 조작").
    - 턴마다 `agent_complete`가 **정확히 1회** · 위임 왕복 성공 · 텍스트 도달
    - 중지·끊김이 **즉시**(`agent_complete` 지연) · 이후 같은 세션의 다음 턴이 정상
    - 동시 접속 시 앱 ping 왕복(p50·p95·최대) — 단일 루프 정체의 사용자 체감 지표
    - 작업 도중의 컨텍스트 초과(`mode=ctx` — 도구를 다 돈 뒤 LLM이 초과 400)는 오류 카드로 끝나고 연결이 남는다 ·
      WS 수신 상한을 넘는 도구 결과는 서버가 1009로 닫는다(`overflow` 시나리오)
    - 끝난 뒤 누수: health `load`가 0 · CLI 자식 프로세스 0 · 세션 기록(jsonl) 회수 · fd·RSS 증가폭
    - 서버 로그의 Traceback · `exception was never retrieved` · 미분류 ERROR

격리 원칙
    - HOME을 임시 디렉토리로 바꾼다(`~/.claude`·`~/.deepassist`가 실제 사용자 것과 섞이지 않게). `.env`는 읽지 않는다
      (`DEEPASSIST_*`를 명시해 `.env.sample` 값과 같게 준다 — 바꾼 것은 포트·호스트·LLM 주소·도구 타임아웃뿐).
    - LLM 요청은 밖으로 나가지 않는다(부모 셸의 `ANTHROPIC_*`·프록시 변수를 지운다).

실행 (리포 루트, fastapi·uvicorn·websockets·claude-agent-sdk·psutil이 있는 Python)
    python tools/harness/server_stability.py                       # 전체
    python tools/harness/server_stability.py --clients 16 --turns 3 --only concurrency
    python tools/harness/server_stability.py --json /tmp/stability.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil
import websockets

ROOT = Path(__file__).resolve().parents[2]
MODEL = "vllm-glm-5.3-flash"
TOOL = "mcp__deepassist__read"
_MARK = re.compile(r"\[\[T([^\]]*)\]\]")
_CTX_OVERFLOW = ("This model's maximum context length is 262144 tokens. However, you requested 32000 output tokens "
                 "and your prompt contains at least 262159 input tokens, for a total of at least 294159 tokens. "
                 "Please reduce the length of the input prompt or the number of requested output tokens.")
_ERROR_TYPES = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
                429: "rate_limit_error", 500: "api_error", 529: "overloaded_error"}


# ─────────────────────────────── 가짜 LLM ───────────────────────────────

def _spec_of(text: str) -> dict:
    found = _MARK.findall(text)
    spec = {"tools": 1, "chunks": 8, "delay": 0.0, "mode": "ok", "id": "", "tool": "read"}
    if found:
        for kv in found[-1].split():
            k, _, v = kv.partition("=")
            spec[k] = v if k in ("mode", "id", "tool") else float(v) if "." in v else int(v)
    return spec


def _tool_call(tool: str, n: int, sid: str) -> tuple[str, dict]:
    """각본의 `tool=`(기본 read)이 부를 위임 도구와 인자. write는 `src/approval_<id>_<n>.txt`, bash는 그 파일을 만드는 셸 명령, edit는 `src/mod_<n>.py`의
    `print(<n>)` 줄 끝에 `# <id>`를 붙인다 — 실제 확장이 실행하면 워크스페이스에 흔적이 남아 "정말 돌았는가"를 파일로 잰다. 웹 도구는 example.com · 검색어 하나."""
    target = f"src/approval_{sid or 'x'}_{n}.txt"
    inputs = {
        "read": {"file_path": f"src/mod_{n}.py"},
        "write": {"file_path": target, "content": f"written by {sid}\n"},
        "edit": {"file_path": f"src/mod_{n}.py", "old_string": f"print({n})", "new_string": f"print({n})  # {sid}"},
        "bash": {"command": f"echo bash-{sid} > {target} && echo ran-{sid}"},
        "web_search": {"query": f"deepassist approval {sid}"},
        "web_fetch": {"url": "https://example.com/"},
        "glob": {"pattern": "**/*.py"},
        "grep": {"pattern": "print", "path": "src"},
    }
    return f"mcp__deepassist__{tool}", inputs.get(tool, inputs["read"])


def _user_texts(msg: dict) -> list[str]:
    c = msg.get("content")
    if isinstance(c, str):
        return [c]
    return [b.get("text", "") for b in c or [] if isinstance(b, dict) and b.get("type") == "text"]


def _tool_results(msg: dict) -> int:
    c = msg.get("content")
    if not isinstance(c, list):
        return 0
    return sum(1 for b in c if isinstance(b, dict) and b.get("type") == "tool_result")


class FakeLLM:
    """각본 표식을 읽어 답하는 Anthropic Messages API. 요청 수·모드별 집계만 남긴다.

    `contexts[id]`는 그 표식의 턴에서 마지막으로 받은 요청에 실린 사용자 텍스트 전부다 — 복원한 대화의 맥락이
    실제로 모델에 들어갔는지(이전 턴의 프롬프트가 있는가 · 다른 대화의 것이 섞이지 않았는가)를 하네스가 본다."""

    def __init__(self):
        self.lock = threading.Lock()
        self.calls = 0
        self.no_marker = 0
        self.inflight = 0
        self.inflight_peak = 0
        self.errors_sent: dict[str, int] = {}
        self.tool_results: list[dict] = []
        self.contexts: dict[str, list[str]] = {}
        api = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):
                pass

            def do_GET(self):
                self._json({"data": [{"id": MODEL, "type": "model"}]})

            def do_POST(self):
                n = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if "count_tokens" in self.path:
                    return self._json({"input_tokens": 10})
                with api.lock:
                    api.calls += 1
                    api.inflight += 1
                    api.inflight_peak = max(api.inflight_peak, api.inflight)
                try:
                    self._answer(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    with api.lock:
                        api.inflight -= 1

            def _answer(self, body: dict):
                msgs = body.get("messages") or []
                spec, done_tools = None, 0
                for i in range(len(msgs) - 1, -1, -1):
                    if msgs[i].get("role") != "user":
                        continue
                    joined = "\n".join(_user_texts(msgs[i]))
                    if _MARK.search(joined):
                        spec = _spec_of(joined)
                        done_tools = sum(_tool_results(m) for m in msgs[i + 1:])
                        with api.lock:
                            api.contexts[spec.get("id", "")] = [t for m in msgs if m.get("role") == "user" for t in _user_texts(m)]
                        if msgs and msgs[-1].get("role") == "user" and _tool_results(msgs[-1]):
                            with api.lock:
                                api.tool_results.extend({"id": spec.get("id", ""), "is_error": bool(b.get("is_error")),
                                                         "text": json.dumps(b.get("content"), ensure_ascii=False)[:400]}
                                                        for b in msgs[-1]["content"] if isinstance(b, dict) and b.get("type") == "tool_result")
                        break
                if spec is None:
                    with api.lock:
                        api.no_marker += 1
                    return self._reply(body, [{"type": "text", "text": "ok"}], "end_turn", 1, 0.0)
                mode = spec["mode"]
                if mode.startswith("http"):
                    with api.lock:
                        api.errors_sent[mode] = api.errors_sent.get(mode, 0) + 1
                    code = int(mode[4:])
                    return self._error(code, _ERROR_TYPES.get(code, "api_error"), f"harness: forced {code}")
                if mode == "ctx" and done_tools >= spec["tools"]:
                    with api.lock:
                        api.errors_sent[mode] = api.errors_sent.get(mode, 0) + 1
                    return self._error(400, "invalid_request_error", _CTX_OVERFLOW)
                if mode == "hang" and done_tools >= spec["tools"]:
                    time.sleep(spec.get("hold", 120))
                if done_tools < spec["tools"]:
                    if spec.get("wait"):
                        time.sleep(float(spec["wait"]))
                    name, args = _tool_call(spec["tool"], done_tools, spec["id"])
                    blk = {"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:16]}", "name": name, "input": args}
                    return self._reply(body, [blk], "tool_use", 1, 0.0)
                text = f"완료 {spec['id']} — 도구 {done_tools}회 확인. " + "본문 " * 40
                if spec.get("angle"):
                    text += "\n\n반환형은 vector<int> 이고 Map<String, List<Foo>> 를 쓴다. <T> 는 제네릭.\n#include <map>\n줄<br>바꿈 H<sub>2</sub>O <img src=x onerror=alert(1)>끝"
                if spec.get("long"):
                    text += "\n\n" + "\n\n".join(
                        f"## 절 {i}\n\n- 항목 **{i}** `code_{i}` 긴 답변의 렌더와 스크롤을 재기 위한 본문.\n\n"
                        f"```python\ndef f_{i}(x):\n    return x + {i}\n```" for i in range(int(spec["long"])))
                return self._reply(body, [{"type": "text", "text": text}], "end_turn",
                                   int(spec["chunks"]), float(spec["delay"]))

            def _error(self, code, etype, message):
                data = json.dumps({"type": "error", "error": {"type": etype, "message": message}}).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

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

            def _reply(self, body, blocks, stop, chunks, delay):
                model = body.get("model", MODEL)
                if not body.get("stream"):
                    return self._json({"id": f"msg_{uuid.uuid4().hex[:12]}", "type": "message", "role": "assistant",
                                       "model": model, "content": blocks, "stop_reason": stop,
                                       "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 5}})
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                self._ev("message_start", {"type": "message_start", "message": {
                    "id": f"msg_{uuid.uuid4().hex[:12]}", "type": "message", "role": "assistant", "model": model,
                    "content": [], "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 1}}})
                for i, blk in enumerate(blocks):
                    if blk["type"] == "text":
                        self._ev("content_block_start", {"type": "content_block_start", "index": i,
                                                         "content_block": {"type": "text", "text": ""}})
                        text = blk["text"]
                        step = max(1, len(text) // max(1, chunks))
                        for j in range(0, len(text), step):
                            self._ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                                             "delta": {"type": "text_delta", "text": text[j:j + step]}})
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
                                           "delta": {"stop_reason": stop, "stop_sequence": None},
                                           "usage": {"output_tokens": 5}})
                self._ev("message_stop", {"type": "message_stop"})

        ThreadingHTTPServer.daemon_threads = True
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


# ─────────────────────────────── 서버 ───────────────────────────────

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, llm_port: int, home: Path, tool_timeout: float, port: int | None = None, entry: list[str] | None = None,
                 extra_env: dict | None = None):
        self.port = port or _free_port()
        self.home = home
        self.log_path = home / "server.log"
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("ANTHROPIC_", "CLAUDE_", "DEEPASSIST_", "OPENAI_", "VLLM_"))
               and k.lower() not in ("http_proxy", "https_proxy", "all_proxy")}
        env.update({
            "HOME": str(home), "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
            "PYTHONUNBUFFERED": "1",
            "DEEPASSIST_HOST": "127.0.0.1", "DEEPASSIST_PORT": str(self.port),
            "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{llm_port}",
            "DEEPASSIST_LITELLM_KEY": "dummy", "DEEPASSIST_AUTH_MODE": "byok",
            "DEEPASSIST_MODEL": "GLM-5.3", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "VLLM_BASE_URL": "http://127.0.0.1:9", "VLLM_MODELS": json.dumps([MODEL]),
            "DEEPASSIST_DEFAULT_PROVIDER": "vLLM",
            "DEEPASSIST_PERMISSION_MODE": "acceptEdits",
            "DEEPASSIST_LOG_LEVEL": "INFO",
            "DEEPASSIST_REQUIRE_IDENTITY": "1",
            "DEEPASSIST_TOOL_TIMEOUT": str(tool_timeout),
            "DEEPASSIST_SKILLS_DIR": "", "DEEPASSIST_SESSION_SKILLS_ROOT": "",
            "DEEPASSIST_CLIENT_DIST_DIR": "",
        })
        env.update(extra_env or {})
        self.log = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen([sys.executable, *(entry or ["-m", "deepassist.main"])], cwd=str(ROOT), env=env,
                                     stdout=self.log, stderr=subprocess.STDOUT)
        self.ps = psutil.Process(self.proc.pid)
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                if self.health().get("status"):
                    return
            except OSError:
                time.sleep(0.3)
        raise RuntimeError(f"서버 기동 실패 — {self.log_path}")

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/ws"

    def health(self) -> dict:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/health", timeout=5) as r:
            return json.loads(r.read())

    def cli_children(self) -> list[psutil.Process]:
        out = []
        for p in self.ps.children(recursive=True):
            try:
                if "claude" in " ".join(p.cmdline()).lower():
                    out.append(p)
            except psutil.Error:
                pass
        return out

    def resources(self) -> dict:
        return {"rss_mb": round(self.ps.memory_info().rss / 2**20, 1), "fds": self.ps.num_fds(),
                "threads": self.ps.num_threads(), "cli": len(self.cli_children())}

    def transcripts(self) -> list[Path]:
        return list((self.home / ".claude" / "projects").rglob("*.jsonl"))

    def log_text(self) -> str:
        self.log.flush()
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


# ─────────────────────────────── 가짜 클라 ───────────────────────────────

class Client:
    """확장의 와이어 동작 중 서버 안정성에 걸리는 부분만 흉내 낸다."""

    def __init__(self, url: str, emp: str, *, tool_delay: float = 0.0, answer_tools: bool = True,
                 ping_every: float = 0.0):
        self.url, self.emp = url, emp
        self.tool_delay, self.answer_tools, self.ping_every = tool_delay, answer_tools, ping_every
        self.tool_bytes = 0
        self.ws = None
        self.init = asyncio.Event()
        self.turn_n = 0
        self.completes: list[float] = []
        self.complete_payloads: list[dict] = []
        self.errors: list[dict] = []
        self.texts: list[str] = []
        self.statuses: list[tuple[float, str]] = []
        self.tool_requests = 0
        self.tool_cancels = 0
        self.acks = 0
        self.rtts: list[float] = []
        self.closed_code = None
        self._pings: dict[int, float] = {}
        self._tasks: list[asyncio.Task] = []
        self._done = asyncio.Event()

    async def connect(self, headers: dict | None = None):
        h = {"x-gtas-employee-no": self.emp, "x-gtas-user-name": "harness", "x-gtas-department": "qa",
             "x-gtas-identity-status": "ok"} if headers is None else headers
        self.ws = await websockets.connect(self.url, additional_headers=h, max_size=None, open_timeout=30)
        self._tasks.append(asyncio.create_task(self._reader()))
        await asyncio.wait_for(self.init.wait(), 30)
        await self.send("workspace_metadata", {"client_version": "harness", "client_os": "linux",
                                               "transcript": {"sync": 1}})
        if self.ping_every:
            self._tasks.append(asyncio.create_task(self._pinger()))

    async def send(self, t: str, payload: dict):
        await self.ws.send(json.dumps({"type": t, "payload": payload}))

    async def _pinger(self):
        n = 0
        while True:
            await asyncio.sleep(self.ping_every)
            n += 1
            self._pings[n] = time.monotonic()
            try:
                await self.send("ping", {"seq": n})
            except websockets.ConnectionClosed:
                return

    async def _tool(self, p: dict):
        if self.tool_delay:
            await asyncio.sleep(self.tool_delay)
        path = (p.get("arguments") or {}).get("file_path", "?")
        out = "\n".join(f"{i:>6}\tline {i} of {path}" for i in range(1, 41))
        if self.tool_bytes:
            out = "x" * self.tool_bytes
        try:
            await self.send("tool_result", {"id": p.get("id"), "output": out, "success": True, "duration": 0.01})
        except websockets.ConnectionClosed:
            pass

    async def _reader(self):
        try:
            async for raw in self.ws:
                m = json.loads(raw)
                t, p = m.get("type"), m.get("payload") or {}
                if t == "session_init":
                    self.init.set()
                elif t == "tool_request":
                    self.tool_requests += 1
                    if self.answer_tools:
                        asyncio.create_task(self._tool(p))
                elif t == "tool_cancel":
                    self.tool_cancels += 1
                elif t == "sdk_transcript_append":
                    self.acks += 1
                    await self.send("sdk_transcript_ack", {"id": p.get("id"), "ok": True,
                                                           "synced_offset": p.get("next_offset")})
                elif t == "agent_text":
                    self.texts.append(p.get("text") or p.get("delta") or "")
                elif t == "agent_complete":
                    self.completes.append(time.monotonic())
                    self.complete_payloads.append(p)
                    self._done.set()
                elif t == "error":
                    self.errors.append(p)
                elif t == "status_update":
                    self.statuses.append((time.monotonic(), str(p.get("message") or "")))
                elif t == "pong":
                    if self._pings:
                        k = min(self._pings)
                        self.rtts.append(time.monotonic() - self._pings.pop(k))
        except websockets.ConnectionClosed as e:
            self.closed_code = e.rcvd.code if e.rcvd else None
        finally:
            self._done.set()

    async def start_turn(self, spec: str, prompt: str = "파일을 읽고 요약하라"):
        self.turn_n += 1
        self._done.clear()
        await self.send("user_message", {
            "prompt": f"{prompt} [[T {spec}]]", "workspace": "/home/u/proj", "os": "linux",
            "client_turn": self.turn_n, "provider_config": {"provider": "vLLM", "model": MODEL}})

    async def wait_complete(self, timeout: float) -> bool:
        try:
            await asyncio.wait_for(self._done.wait(), timeout)
        except asyncio.TimeoutError:
            return False
        return bool(self.completes)

    async def turn(self, spec: str, timeout: float = 90) -> dict:
        before = len(self.completes)
        t0 = time.monotonic()
        await self.start_turn(spec)
        deadline = t0 + timeout
        while len(self.completes) == before and time.monotonic() < deadline and self.closed_code is None:
            self._done.clear()
            if len(self.completes) != before:
                break
            await self.wait_complete(max(0.05, deadline - time.monotonic()))
        return {"ok": len(self.completes) > before, "secs": time.monotonic() - t0}

    async def close(self):
        for t in self._tasks[1:]:
            t.cancel()
        if self.ws is not None:
            await self.ws.close()
        if self._tasks:
            await asyncio.gather(self._tasks[0], return_exceptions=True)


# ─────────────────────────────── 판정 도우미 ───────────────────────────────

class Report:
    def __init__(self):
        self.rows: list[dict] = []

    def check(self, scenario: str, name: str, ok: bool, detail: str = "", data=None):
        self.rows.append({"scenario": scenario, "check": name, "ok": bool(ok), "detail": detail, "data": data})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


async def settle(server: Server, timeout: float = 30) -> dict:
    """접속이 모두 닫힌 뒤 게이지·자식 프로세스·기록 파일이 0으로 돌아오기를 기다린다."""
    deadline = time.time() + timeout
    while True:
        h = server.health()["load"]
        cli = server.cli_children()
        tr = server.transcripts()
        if (h["sessions"] == 0 and h["turns_active"] == 0 and not cli and not tr) or time.time() > deadline:
            return {"sessions": h["sessions"], "turns_active": h["turns_active"], "cli": len(cli),
                    "transcripts": len(tr)}
        await asyncio.sleep(0.25)


def check_settled(rep: Report, sc: str, s: dict):
    rep.check(sc, "정리 후 health load 0", s["sessions"] == 0 and s["turns_active"] == 0,
              f"sessions={s['sessions']} turns_active={s['turns_active']}")
    rep.check(sc, "정리 후 CLI 자식 0", s["cli"] == 0, f"cli={s['cli']}")
    rep.check(sc, "정리 후 세션 기록 회수", s["transcripts"] == 0, f"jsonl={s['transcripts']}")


# ─────────────────────────────── 시나리오 ───────────────────────────────

async def sc_smoke(server: Server, rep: Report, args):
    sc = "smoke"
    print(f"\n== {sc}: 1 클라 · 2턴(위임 왕복 2회 · resume)", flush=True)
    c = Client(server.url, "H0001")
    await c.connect()
    r1 = await c.turn("tools=2 id=s1")
    r2 = await c.turn("tools=1 id=s2")
    await asyncio.sleep(1.0)
    rep.check(sc, "두 턴 모두 agent_complete", r1["ok"] and r2["ok"], f"{r1['secs']:.1f}s / {r2['secs']:.1f}s")
    rep.check(sc, "agent_complete 정확히 2회", len(c.completes) == 2, f"{len(c.completes)}")
    rep.check(sc, "위임 왕복 3회", c.tool_requests == 3, f"tool_request={c.tool_requests}")
    text = "".join(c.texts)
    rep.check(sc, "두 턴의 텍스트 도달", "완료 s1" in text and "완료 s2" in text, f"{len(text)}자")
    rep.check(sc, "오류 프레임 없음", not c.errors, json.dumps(c.errors, ensure_ascii=False)[:200])
    rep.check(sc, "세션 기록 동기화 확인응답", c.acks > 0, f"ack={c.acks}")
    rep.check(sc, "연결 유지 중 CLI 자식 0(턴 끝나면 종료)", not server.cli_children(),
              f"cli={len(server.cli_children())}")
    await c.close()
    check_settled(rep, sc, await settle(server))


async def sc_concurrency(server: Server, rep: Report, args):
    sc = "concurrency"
    n, turns = args.clients, args.turns
    print(f"\n== {sc}: {n} 클라 동시 × {turns}턴(턴마다 위임 2회 · 텍스트 20조각×20ms) + ping 탐침", flush=True)
    res0 = server.resources()
    probe = Client(server.url, "H0999", ping_every=0.2)
    await probe.connect()
    await asyncio.sleep(1.0)
    idle_rtts = list(probe.rtts)
    probe.rtts.clear()
    clients = [Client(server.url, f"H1{i:03d}", tool_delay=0.05) for i in range(n)]
    await asyncio.gather(*(c.connect() for c in clients))
    peak = {"turns_active": 0, "cli": 0, "rss": 0.0}
    stop = asyncio.Event()

    async def sampler():
        while not stop.is_set():
            try:
                h = await asyncio.to_thread(server.health)
                r = await asyncio.to_thread(server.resources)
                peak["turns_active"] = max(peak["turns_active"], h["load"]["turns_active"])
                peak["cli"] = max(peak["cli"], r["cli"])
                peak["rss"] = max(peak["rss"], r["rss_mb"])
            except Exception:
                pass
            await asyncio.sleep(0.5)

    st = asyncio.create_task(sampler())

    async def run(c: Client, i: int):
        out = []
        for k in range(turns):
            out.append(await c.turn(f"tools=2 chunks=20 delay=0.02 id=c{i}t{k}", timeout=180))
        return out

    t0 = time.monotonic()
    results = await asyncio.gather(*(run(c, i) for i, c in enumerate(clients)))
    wall = time.monotonic() - t0
    stop.set()
    await st
    await asyncio.sleep(1.0)
    flat = [r for rs in results for r in rs]
    secs = [r["secs"] for r in flat]
    rep.check(sc, f"{n * turns}턴 전부 완료", all(r["ok"] for r in flat),
              f"{sum(r['ok'] for r in flat)}/{len(flat)} · 벽시계 {wall:.1f}s · 턴 p50 {pct(secs, .5):.1f}s "
              f"p95 {pct(secs, .95):.1f}s 최대 {max(secs):.1f}s")
    dup = [c.emp for c in clients if len(c.completes) != turns]
    rep.check(sc, "클라마다 agent_complete == 턴 수", not dup, f"어긋난 클라 {dup}")
    rep.check(sc, "위임 왕복 수 == 2×턴", sum(c.tool_requests for c in clients) == 2 * n * turns,
              f"{sum(c.tool_requests for c in clients)}")
    miss = [i for i, c in enumerate(clients) if not all(f"완료 c{i}t{k}" in "".join(c.texts) for k in range(turns))]
    rep.check(sc, "자기 턴 텍스트만 받음(세션 간 섞임 없음)",
              not miss and all(f"c{j}t" not in "".join(c.texts) for i, c in enumerate(clients)
                               for j in range(n) if j != i), f"누락 {miss}")
    errs = [e for c in clients for e in c.errors]
    rep.check(sc, "오류 프레임 없음", not errs, json.dumps(errs, ensure_ascii=False)[:300])
    r = probe.rtts
    rep.check(sc, "부하 중 앱 ping 왕복 p95 < 250ms", pct(r, .95) < 0.25,
              f"유휴 p50 {pct(idle_rtts, .5) * 1000:.0f}ms · 부하 n={len(r)} p50 {pct(r, .5) * 1000:.0f}ms "
              f"p95 {pct(r, .95) * 1000:.0f}ms 최대 {max(r) * 1000:.0f}ms",
              {"idle": idle_rtts, "load": r})
    rep.check(sc, "동시 턴·CLI 최고치", peak["turns_active"] >= min(n, 2),
              f"turns_active 최고 {peak['turns_active']} · CLI 최고 {peak['cli']} · RSS 최고 {peak['rss']}MB "
              f"(기동 {res0['rss_mb']}MB)", peak)
    for c in clients + [probe]:
        await c.close()
    check_settled(rep, sc, await settle(server, 60))


async def sc_stop(server: Server, rep: Report, args):
    sc = "stop"
    print(f"\n== {sc}: 턴 도중 stop_request — ① 도구 대기 중 ② 텍스트 스트리밍 중 ③ LLM 정체 중", flush=True)
    for label, spec, client_kw, wait_for in (
            ("도구 대기 중", "tools=1 id=x", {"answer_tools": False}, "tool"),
            ("스트리밍 중", "tools=0 chunks=200 delay=0.05 id=x", {}, "text"),
            ("LLM 정체 중", "tools=0 mode=hang hold=60 id=x", {}, "sleep")):
        c = Client(server.url, "H2001", **client_kw)
        await c.connect()
        await c.start_turn(spec)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 30:
            if (wait_for == "tool" and c.tool_requests) or (wait_for == "text" and len(c.texts) > 3) \
                    or (wait_for == "sleep" and time.monotonic() - t0 > 4):
                break
            await asyncio.sleep(0.05)
        ts = time.monotonic()
        await c.send("stop_request", {})
        ok = await c.wait_complete(10)
        lat = (c.completes[0] - ts) if c.completes else float("inf")
        rep.check(sc, f"{label}: 중지 → agent_complete < 1s", ok and lat < 1.0, f"{lat * 1000:.0f}ms")
        if wait_for == "tool":
            await asyncio.sleep(0.5)
            rep.check(sc, f"{label}: tool_cancel 발송", c.tool_cancels >= 1, f"tool_cancel={c.tool_cancels}")
        rep.check(sc, f"{label}: 오류 프레임 없음", not c.errors, json.dumps(c.errors, ensure_ascii=False)[:200])
        c.answer_tools = True
        r = await c.turn("tools=1 id=after")
        rep.check(sc, f"{label}: 중지 직후 보낸 다음 턴 정상", r["ok"] and "완료 after" in "".join(c.texts),
                  f"{r['secs']:.1f}s (앞 턴 CLI 정리를 기다리는 시간 포함)", {"next_turn_secs": r["secs"]})
        cli_deadline = time.monotonic() + 15
        while server.cli_children() and time.monotonic() < cli_deadline:
            await asyncio.sleep(0.2)
        rep.check(sc, f"{label}: CLI 회수", not server.cli_children(),
                  f"중지 뒤 {time.monotonic() - ts:.1f}s 시점 cli={len(server.cli_children())}")
        await asyncio.sleep(0.5)
        rep.check(sc, f"{label}: agent_complete 정확히 2회", len(c.completes) == 2, f"{len(c.completes)}")
        await c.close()
    check_settled(rep, sc, await settle(server))


async def sc_disconnect(server: Server, rep: Report, args):
    sc = "disconnect"
    print(f"\n== {sc}: 턴 도중 소켓 끊기(도구 대기 · 스트리밍 · LLM 정체) — 남은 세션은 영향 없음", flush=True)
    bystander = Client(server.url, "H3999", ping_every=0.2)
    await bystander.connect()
    for label, spec, kw, wait_for in (
            ("도구 대기 중", "tools=1 id=d", {"answer_tools": False}, "tool"),
            ("스트리밍 중", "tools=0 chunks=200 delay=0.05 id=d", {}, "text"),
            ("LLM 정체 중", "tools=0 mode=hang hold=60 id=d", {}, "sleep")):
        c = Client(server.url, "H3001", **kw)
        await c.connect()
        await c.start_turn(spec)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 30:
            if (wait_for == "tool" and c.tool_requests) or (wait_for == "text" and len(c.texts) > 3) \
                    or (wait_for == "sleep" and time.monotonic() - t0 > 4):
                break
            await asyncio.sleep(0.05)
        await c.close()
        ts = time.monotonic()
        s = await settle_except(server, keep=1, timeout=20)
        rep.check(sc, f"{label}: 끊김 후 CLI·게이지·기록 회수",
                  s["cli"] == 0 and s["sessions"] == 1 and s["turns_active"] == 0 and s["transcripts"] == 0,
                  f"{time.monotonic() - ts:.1f}s · {s}")
    r = await bystander.turn("tools=1 id=by")
    rep.check(sc, "곁의 세션 턴 정상", r["ok"] and not bystander.errors, f"{r['secs']:.1f}s")
    rep.check(sc, "곁의 세션 ping 최대 < 500ms", bystander.rtts and max(bystander.rtts) < 0.5,
              f"n={len(bystander.rtts)} 최대 {max(bystander.rtts) * 1000:.0f}ms")
    await bystander.close()
    check_settled(rep, sc, await settle(server))


async def settle_except(server: Server, keep: int, timeout: float) -> dict:
    deadline = time.time() + timeout
    while True:
        h = server.health()["load"]
        cli = server.cli_children()
        tr = [p for p in server.transcripts() if p.stat().st_size >= 0]
        idle_tr = len(tr) <= keep
        if (h["sessions"] == keep and h["turns_active"] == 0 and not cli and idle_tr) or time.time() > deadline:
            return {"sessions": h["sessions"], "turns_active": h["turns_active"], "cli": len(cli),
                    "transcripts": max(0, len(tr) - keep)}
        await asyncio.sleep(0.25)


async def sc_faults(server: Server, rep: Report, args):
    sc = "faults"
    print(f"\n== {sc}: LLM 오류·도구 무응답·busy·잘못된 프레임·신원 없음", flush=True)
    c = Client(server.url, "H4001")
    await c.connect()
    for mode in ("http400", "http401"):
        n0, e0, s0 = len(c.completes), len(c.errors), len(c.statuses)
        t0 = time.monotonic()
        r = await c.turn(f"tools=0 mode={mode} id=f", timeout=400)
        await asyncio.sleep(0.5)
        new_err = c.errors[e0:]
        rep.check(sc, f"LLM {mode}: 오류 프레임 + agent_complete 1회",
                  r["ok"] and len(c.completes) - n0 == 1 and bool(new_err),
                  f"{r['secs']:.1f}s · {json.dumps(new_err, ensure_ascii=False)[:160]}")
        if r["secs"] > 10:
            retry = [(at - t0, m) for at, m in c.statuses[s0:] if "재시도" in m]
            rep.check(sc, f"LLM {mode}: CLI 재시도 중 사용자 안내(10s 안에 1줄)",
                      len(retry) == 1 and retry[0][0] < 10,
                      f"턴 {r['secs']:.0f}s · 안내 {len(retry)}줄" + (f" · {retry[0][0]:.1f}s 시점: {retry[0][1][:80]}"
                                                                    if retry else ""))
    r = await c.turn("tools=1 id=recover")
    rep.check(sc, "LLM 오류 뒤 같은 세션 회복", r["ok"] and "완료 recover" in "".join(c.texts), f"{r['secs']:.1f}s")

    e0 = len(c.errors)
    await c.start_turn("tools=0 chunks=40 delay=0.05 id=busy1")
    await asyncio.sleep(1.5)
    await c.send("user_message", {"prompt": "또 [[T id=busy2]]", "client_turn": 99,
                                  "provider_config": {"provider": "vLLM", "model": MODEL}})
    await asyncio.sleep(0.5)
    busy = [e for e in c.errors[e0:] if e.get("code") == "busy"]
    rep.check(sc, "실행 중 새 요청 → busy 거절(client_turn 반환)",
              len(busy) == 1 and busy[0].get("client_turn") == 99, json.dumps(busy, ensure_ascii=False)[:160])
    n0 = len(c.completes)
    await c.wait_complete(30)
    while len(c.completes) == n0:
        c._done.clear()
        await c.wait_complete(30)
    rep.check(sc, "busy 뒤 원래 턴 완료", "완료 busy1" in "".join(c.texts))

    for raw in ("not json", json.dumps([1, 2]), json.dumps({"type": "nope", "payload": {}}),
                json.dumps({"type": "tool_result", "payload": {"id": "ghost", "output": "x"}}),
                json.dumps({"type": "user_steer", "payload": {"id": "s", "prompt": "x"}}),
                json.dumps({"type": "stop_request"}), json.dumps({"payload": None})):
        try:
            await c.ws.send(raw)
        except websockets.ConnectionClosed:
            break
        await asyncio.sleep(0.1)
    await asyncio.sleep(0.5)
    alive = c.closed_code is None
    rep.check(sc, "잘못된 프레임 7종 뒤 연결 유지", alive, f"close={c.closed_code}")
    if not alive:
        c = Client(server.url, "H4001")
        await c.connect()
    r = await c.turn("tools=1 id=aftergarbage")
    rep.check(sc, "잘못된 프레임 뒤 턴 정상", r["ok"], f"{r['secs']:.1f}s")
    await c.close()

    slow = Client(server.url, "H4002", answer_tools=False)
    await slow.connect()
    r = await slow.turn("tools=1 id=timeout", timeout=args.tool_timeout + 90)
    await asyncio.sleep(0.5)
    rep.check(sc, f"도구 무응답 → {args.tool_timeout:.0f}s 타임아웃 뒤 턴 종료",
              r["ok"] and len(slow.completes) == 1 and slow.tool_cancels >= 1,
              f"{r['secs']:.1f}s · tool_cancel={slow.tool_cancels}")
    await slow.close()

    anon = Client(server.url, "")
    try:
        await anon.connect(headers={})
        await asyncio.sleep(1)
    except Exception:
        pass
    await asyncio.sleep(0.5)
    rep.check(sc, "사번 없는 접속 → close 4401", anon.closed_code == 4401, f"close={anon.closed_code}")
    check_settled(rep, sc, await settle(server))


async def sc_overflow(server: Server, rep: Report, args):
    """작업 도중의 컨텍스트 초과와 너무 큰 도구 결과 — 어느 쪽이 연결을 끊는가(2026-11-17).

    "작업 도중 컨텍스트 한도를 넘으면 서버가 끊기고 복구가 돈다"는 신고의 원인을 가르려고 만들었다. 초과 400 자체는
    서버도 연결도 죽이지 않는다 — 오류 카드와 `agent_complete`로 끝나고 같은 연결의 다음 턴이 돈다. 연결을 끊는 것은
    **WS 수신 상한(`DEEPASSIST_WS_MAX_SIZE`, 기본 16MiB)을 넘는 `tool_result` 프레임**이다: uvicorn이 1009로 닫고 서버는
    그 턴을 취소한다. 확장은 도구 결과를 4MiB에서 자르므로(`src/util/tool-result-cap.ts`) 그 크기의 프레임을 보내지
    않는다 — 마지막 판정은 그 방벽이 없는 클라(구버전 확장)가 겪는 일을 서버 쪽에서 고정한 것이다.
    """
    sc = "overflow"
    print(f"\n== {sc}: 작업 도중 컨텍스트 초과 · 너무 큰 도구 결과", flush=True)
    c = Client(server.url, "H5001")
    await c.connect()
    for spec in ("tools=3 mode=ctx id=mid", "tools=0 mode=ctx id=first"):
        n0, e0 = len(c.completes), len(c.errors)
        r = await c.turn(spec, timeout=120)
        await asyncio.sleep(0.5)
        codes = [e.get("code") for e in c.errors[e0:]]
        rep.check(sc, f"컨텍스트 초과({spec.split()[0]}): 오류 카드 + agent_complete 1회 · 연결 유지",
                  r["ok"] and len(c.completes) - n0 == 1 and codes == ["llm_context_length_exceeded"]
                  and c.closed_code is None and server.proc.poll() is None,
                  f"{r['secs']:.1f}s · {codes} · close={c.closed_code}")
        r = await c.turn("tools=1 id=afterctx")
        rep.check(sc, "초과 뒤 같은 연결의 다음 턴 정상", r["ok"] and c.closed_code is None, f"{r['secs']:.1f}s")
    c.tool_bytes = 4 * 1024 * 1024
    r = await c.turn("tools=1 id=capped", timeout=120)
    rep.check(sc, "도구 결과 4MiB(확장의 상한) → 턴 정상 · 연결 유지", r["ok"] and c.closed_code is None,
              f"{r['secs']:.1f}s · close={c.closed_code}")
    await c.close()
    big = Client(server.url, "H5002")
    await big.connect()
    big.tool_bytes = 17 * 1024 * 1024
    r = await big.turn("tools=1 id=huge", timeout=60)
    await asyncio.sleep(1.0)
    rep.check(sc, "도구 결과 17MiB(수신 상한 초과) → 서버가 1009로 닫는다 · 서버 프로세스는 생존",
              big.closed_code == 1009 and not r["ok"] and server.proc.poll() is None,
              f"close={big.closed_code} · agent_complete={len(big.completes)}")
    after = Client(server.url, "H5002")
    await after.connect()
    r = await after.turn("tools=1 id=reconnected")
    rep.check(sc, "1009 뒤 새 접속의 턴 정상", r["ok"], f"{r['secs']:.1f}s")
    await after.close()
    check_settled(rep, sc, await settle(server))


async def sc_churn(server: Server, rep: Report, args):
    sc = "churn"
    rounds = args.churn
    print(f"\n== {sc}: 접속→턴→끊기 {rounds}회(5개씩 병렬, 일부는 턴 도중 끊기) — 누수 측정", flush=True)
    await settle(server)
    base = server.resources()
    r_mid = None
    ok = 0
    for b in range(0, rounds, 5):
        async def one(i):
            c = Client(server.url, f"H5{i:03d}")
            await c.connect()
            if i % 3 == 2:
                await c.start_turn("tools=0 chunks=100 delay=0.05 id=k")
                await asyncio.sleep(1.5)
                await c.close()
                return True
            r = await c.turn(f"tools=1 id=k{i}")
            await c.close()
            return r["ok"]
        ok += sum(await asyncio.gather(*(one(i) for i in range(b, min(rounds, b + 5)))))
        if b == rounds // 2 - (rounds // 2) % 5:
            await settle(server)
            r_mid = server.resources()
    s = await settle(server, 60)
    await asyncio.sleep(1.0)
    after = server.resources()
    rep.check(sc, f"{rounds}회 접속 전부 정상", ok == rounds, f"{ok}/{rounds}")
    check_settled(rep, sc, s)
    rep.check(sc, "fd 누수 없음(중간→끝 증가 ≤ 5)", after["fds"] - (r_mid or base)["fds"] <= 5,
              f"기준 {base['fds']} · 중간 {(r_mid or base)['fds']} · 끝 {after['fds']}")
    rep.check(sc, "스레드 누수 없음(중간→끝 증가 ≤ 4)", after["threads"] - (r_mid or base)["threads"] <= 4,
              f"기준 {base['threads']} · 중간 {(r_mid or base)['threads']} · 끝 {after['threads']}")
    rep.check(sc, "RSS 증가(정보)", True,
              f"기준 {base['rss_mb']}MB · 중간 {(r_mid or base)['rss_mb']}MB · 끝 {after['rss_mb']}MB")


SCENARIOS = {"smoke": sc_smoke, "concurrency": sc_concurrency, "stop": sc_stop, "disconnect": sc_disconnect,
             "faults": sc_faults, "overflow": sc_overflow, "churn": sc_churn}

_LOG_BAD = re.compile(r"Traceback|exception was never retrieved|Task was destroyed|ERROR|CRITICAL")


def scan_log(rep: Report, text: str) -> None:
    lines = text.splitlines()
    bad = [ln for ln in lines if _LOG_BAD.search(ln)]
    rep.check("log", "Traceback·미회수 예외·ERROR 없음", not bad, f"{len(bad)}줄", bad[:40])
    warns = [ln for ln in lines if " WARNING " in ln or "WARNING:" in ln]
    lag = [ln for ln in warns if "루프" in ln or "loop" in ln.lower()]
    rep.check("log", "이벤트 루프 지연 경고 없음", not lag, f"{len(lag)}줄", lag[:20])
    kinds: dict[str, int] = {}
    for ln in warns:
        key = re.sub(r"[0-9a-f]{8}-[0-9a-f-]{27}|\d+(\.\d+)?", "#", ln.split(" - ", 1)[-1])[:110]
        kinds[key] = kinds.get(key, 0) + 1
    rep.check("log", "WARNING 종류(정보)", True, f"{len(warns)}줄 · {len(kinds)}종", kinds)


async def main_async(args) -> int:
    home = Path(tempfile.mkdtemp(prefix="da-stab-"))
    llm = FakeLLM()
    server = Server(llm.port, home, args.tool_timeout)
    rep = Report()
    try:
        h = server.health()
        print(f"서버 기동: v{h.get('version')} · sdk {h.get('sdk_version')} · cli {h.get('cli')} · "
              f"pid {server.proc.pid} · HOME {home}", flush=True)
        for name in (args.only or list(SCENARIOS)):
            try:
                await SCENARIOS[name](server, rep, args)
            except Exception as e:  # noqa: BLE001
                rep.check(name, "시나리오 실행", False, f"{type(e).__name__}: {e}")
        print(f"\n가짜 LLM: 요청 {llm.calls} · 표식 없는 요청 {llm.no_marker} · 동시 최고 {llm.inflight_peak}")
        print(f"서버 자원(끝): {server.resources()}")
    finally:
        log = server.log_text()
        server.stop()
        llm.close()
    print("\n== log: 서버 로그 판독")
    scan_log(rep, log)
    fails = [r for r in rep.rows if not r["ok"]]
    print(f"\n결과: {len(rep.rows) - len(fails)}/{len(rep.rows)} PASS" + (f" · FAIL {len(fails)}" if fails else ""))
    if args.json:
        Path(args.json).write_text(json.dumps({"rows": rep.rows, "llm_calls": llm.calls}, ensure_ascii=False,
                                              indent=1, default=str), encoding="utf-8")
    if args.keep_log:
        shutil.copy(home / "server.log", args.keep_log)
    if args.keep_home:
        print(f"HOME 보존: {home}")
    else:
        shutil.rmtree(home, ignore_errors=True)
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--churn", type=int, default=30)
    ap.add_argument("--tool-timeout", type=float, default=8.0,
                    help="DEEPASSIST_TOOL_TIMEOUT(초) — 도구 무응답 시나리오를 짧게 돌리려고 줄인다(운영 기본 300)")
    ap.add_argument("--only", nargs="*", choices=list(SCENARIOS))
    ap.add_argument("--json")
    ap.add_argument("--keep-log")
    ap.add_argument("--keep-home", action="store_true", help="임시 HOME(세션 기록·로그)을 지우지 않는다")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
