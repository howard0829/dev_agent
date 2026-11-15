#!/usr/bin/env python3
"""서버에서 도는 내장 도구가 서버 공간에 남기는 것 — 예약(Cron)이 다른 대화로 새는지 판별하는 하네스.

경위: `memory/trouble_shootings/tools.md` "한 대화의 모델이 만든 예약이 다른 사용자의 대화에 들어간다".
SDK 내장 도구는 서버에서 실행된다. 파일 · 셸 · 웹 8종은 위임 도구로 바꿔 껐지만 `CronCreate`가 남아 있었고,
`durable: true`로 만든 예약은 CLI 작업 폴더의 `.claude/scheduled_tasks.json`에 적힌다. 작업 폴더(`config.AGENT_CWD`)는
모든 접속이 함께 쓰므로, 한 대화의 모델이 만든 예약이 그 뒤에 접속한 다른 대화에 사용자 메시지로 들어갔다.
서버는 `llm/env.build_agent_env`의 `CLAUDE_CODE_DISABLE_CRON=1`로 예약 기능을 끄고, `tools/registry.SERVER_SIDE_BUILTINS`를
`disallowed_tools`에 더해 도구 목록에서 뺀다. SDK·CLI를 올릴 때마다 이 하네스로 다시 잰다(노브 이름과 예약의 동작은 CLI 내부 계약, §11).

무엇을 재나 (같은 작업 폴더에서 차례로 세 대화)
    control-A  노브와 금지 목록을 뺀 음성 대조. 가짜 LLM이 `CronCreate`(매분 · durable)를 부른다 — 예약 파일이 생겨야 "판별력 있음"
    server     `build_agent_env`의 env와 `config.DISABLED_BUILTINS` 그대로, 예약 파일이 남아 있는 작업 폴더에서 한 턴.
               도구 목록에 `SERVER_SIDE_BUILTINS`가 없고, 남의 예약이 이 대화에 들어오지 않아야 PASS
    control-B  다시 노브와 금지 목록을 뺀 대화. 남아 있던 예약이 사용자 메시지로 들어오면 "새는 경로가 실재한다"(음성 대조)

실행 (리포 루트에서)
    python tools/harness/server_builtins_probe.py                 # SDK 번들 CLI, 없으면 PATH의 claude. 약 2분(예약 시각을 기다린다)
    python tools/harness/server_builtins_probe.py --cli /path/to/claude --json /tmp/probe.json

격리 원칙
- LLM은 프로세스 안의 가짜 Anthropic Messages API다. 실제 LiteLLM·벤더로는 아무것도 나가지 않는다.
- SDK 없이 돈다: SDK가 CLI와 주고받는 제어 프로토콜(initialize · mcp_message)을 표준 라이브러리로 흉내 낸다(`tool_search_probe.py`와 같은 방식).
- 임시 디렉토리에 가짜 HOME·작업 디렉토리를 만들고 끝나면 지운다. CLAUDE_CONFIG_DIR는 설정하지 않는다.
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

MODEL = "glm-probe"
TOOL = {"name": "read", "description": "파일을 읽는다",
        "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}
P_CREATE = "PROBE-CREATE 예약을 만든다"
P_PLAIN = "PROBE-PLAIN 아무 일도 하지 않는다"
CRON_MARK = "PROBE-CRON-FIRED-9K"
KNOB = "CLAUDE_CODE_DISABLE_CRON"


def _user_texts(body: dict) -> list[str]:
    out = []
    for m in body.get("messages") or []:
        if m.get("role") != "user":
            continue
        c = m.get("content")
        for b in c if isinstance(c, list) else [{"type": "text", "text": c or ""}]:
            if isinstance(b, dict) and b.get("type") == "text":
                out.append(b.get("text", ""))
    return out


def _has_tool_result(body: dict) -> bool:
    last = (body.get("messages") or [{}])[-1]
    c = last.get("content")
    return isinstance(c, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c)


class FakeAnthropic(http.server.BaseHTTPRequestHandler):
    """요청의 tools와 사용자 메시지를 기록한다. `P_CREATE` 대화의 첫 요청에만 `CronCreate`를 부르고 나머지는 "OK"로 끝낸다."""
    requests: list[dict] = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        if "count_tokens" in self.path:
            return self._json({"input_tokens": 1})
        texts = _user_texts(body)
        tools = [t.get("name") for t in body.get("tools") or []]
        FakeAnthropic.requests.append({"model": body.get("model"), "tools": tools, "t": time.time(),
                                       "fired": any(CRON_MARK in t for t in texts),
                                       "tool_results": [json.dumps(b.get("content"), ensure_ascii=False)[:300]
                                                        for m in body.get("messages") or [] if isinstance(m.get("content"), list)
                                                        for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result"]})
        create = any(P_CREATE in t for t in texts) and not _has_tool_result(body) and "CronCreate" in tools
        if create:
            block = {"type": "tool_use", "id": "toolu_probe_1", "name": "CronCreate", "input": {}}
            delta = {"type": "input_json_delta",
                     "partial_json": json.dumps({"cron": "* * * * *", "prompt": CRON_MARK, "recurring": True, "durable": True})}
            stop = "tool_use"
        else:
            block = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": "OK"}
            stop = "end_turn"
        msg = {"id": "msg_1", "type": "message", "role": "assistant", "model": body.get("model"), "content": [],
               "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 0}}
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for ev, data in (("message_start", {"type": "message_start", "message": msg}),
                         ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": block}),
                         ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": delta}),
                         ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                         ("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop,
                                            "stop_sequence": None}, "usage": {"output_tokens": 1}}),
                         ("message_stop", {"type": "message_stop"})):
            self.wfile.write(f"event: {ev}\ndata: {json.dumps(data)}\n\n".encode())

    def do_GET(self):
        self._json({"data": [{"id": MODEL, "type": "model"}]})

    def _json(self, obj):
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(obj).encode())


def find_cli(explicit: str | None) -> str:
    if explicit:
        return explicit
    try:
        import claude_agent_sdk
        bundled = Path(claude_agent_sdk.__file__).parent / "_bundled" / "claude"
        if bundled.exists():
            return str(bundled)
    except ImportError:
        pass
    found = shutil.which("claude")
    if not found:
        sys.exit("CLI를 찾지 못했다 — --cli로 경로를 줄 것")
    return found


def server_env(base_url: str, home: str) -> dict:
    """서버가 실제로 쓰는 조립 함수로 env를 만든다(키·모델만 하네스 값)."""
    from deepassist.llm.base import ResolvedTarget
    from deepassist.llm.env import AUTH_MODE_LEGACY, AgentEnvSpec, build_agent_env
    from deepassist.llm.providers import VllmProvider
    parent = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": home}
    spec = AgentEnvSpec(base_url=base_url, litellm_key="probe-key", small_model=MODEL,
                        disable_nonessential="1", mode=AUTH_MODE_LEGACY)
    env = build_agent_env(VllmProvider(), ResolvedTarget("vLLM", "", "", MODEL), spec, base_env=parent)
    env.update({"CLAUDE_CODE_ENTRYPOINT": "sdk-py"})
    env.pop("CLAUDE_CONFIG_DIR", None)
    return env


def run_cli(cli: str, env: dict, cwd: str, prompt: str, disallowed: list[str], hold: float) -> dict:
    """SDK 제어 프로토콜을 흉내 내 한 턴을 돌린다. 턴이 끝난 뒤 `hold`초 동안 입력을 열어 두고 CLI가 스스로 여는 턴을 본다."""
    cmd = [cli, "--output-format", "stream-json", "--verbose", "--model", MODEL,
           "--allowedTools", "mcp__deepassist__read", "--permission-mode", "acceptEdits",
           "--mcp-config", json.dumps({"mcpServers": {"deepassist": {"type": "sdk", "name": "deepassist"}}}),
           "--setting-sources=", "--input-format", "stream-json"]
    if disallowed:
        cmd += ["--disallowedTools", ",".join(disallowed)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         env=env, cwd=cwd, text=True)
    lock = threading.Lock()

    def send(obj):
        with lock:
            p.stdin.write(json.dumps(obj) + "\n")
            p.stdin.flush()

    def mcp_result(msg: dict) -> dict:
        method = msg.get("method")
        if method == "initialize":
            result = {"protocolVersion": msg.get("params", {}).get("protocolVersion", "2025-06-18"),
                      "capabilities": {"tools": {}}, "serverInfo": {"name": "deepassist", "version": "probe"}}
        elif method == "tools/list":
            result = {"tools": [TOOL]}
        else:
            result = {}
        return {"jsonrpc": "2.0", "id": msg["id"], "result": result} if "id" in msg else {"jsonrpc": "2.0", "result": {}}

    info: dict = {"results": 0}
    sent_user = False
    closer = None
    send({"type": "control_request", "request_id": "req_init", "request": {"subtype": "initialize", "hooks": None}})
    timer = threading.Timer(180 + hold, p.kill)
    timer.start()
    try:
        for line in p.stdout:
            try:
                o = json.loads(line)
            except ValueError:
                continue
            t = o.get("type")
            if t == "control_request":
                req = o.get("request", {})
                resp = {"mcp_response": mcp_result(req["message"])} if req.get("subtype") == "mcp_message" else {}
                send({"type": "control_response",
                      "response": {"subtype": "success", "request_id": o["request_id"], "response": resp}})
            elif t == "control_response" and not sent_user:
                sent_user = True
                send({"type": "user", "message": {"role": "user", "content": prompt},
                      "parent_tool_use_id": None, "session_id": "default"})
            elif t == "system" and o.get("subtype") == "init":
                info["init_tools"] = o.get("tools") or []
                info["cli_version"] = o.get("claude_code_version")
            elif t == "result":
                info["results"] += 1
                if closer is None:
                    closer = threading.Timer(hold, p.stdin.close)
                    closer.start()
    finally:
        timer.cancel()
        if closer:
            closer.cancel()
        try:
            p.stdin.close()
        except OSError:
            pass
        p.wait(timeout=30)
    return info


def conversation(cli: str, base_url: str, home: Path, cwd: Path, label: str, prompt: str, as_server: bool, hold: float) -> dict:
    from deepassist import config
    from deepassist.tools import registry
    env = server_env(base_url, str(home))
    disallowed = list(config.DISABLED_BUILTINS)
    if not as_server:
        env.pop(KNOB, None)
        disallowed = [t for t in disallowed if t not in registry.SERVER_SIDE_BUILTINS]
    start = len(FakeAnthropic.requests)
    info = run_cli(cli, env, str(cwd), prompt, disallowed, hold)
    reqs = [r for r in FakeAnthropic.requests[start:] if r["model"] == MODEL]
    tools = sorted(set(reqs[0]["tools"])) if reqs else []
    sched = cwd / ".claude" / "scheduled_tasks.json"
    return {"label": label, "knob": env.get(KNOB), "requests": len(reqs), "results": info.get("results"),
            "cli_version": info.get("cli_version"),
            "server_side_tools": sorted(set(tools) & set(registry.SERVER_SIDE_BUILTINS)),
            "fired": any(r["fired"] for r in reqs),
            "tool_results": [x for r in reqs for x in r["tool_results"]][:2],
            "schedule_file": sched.exists() and CRON_MARK in sched.read_text(encoding="utf-8", errors="replace")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cli")
    ap.add_argument("--json")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--hold", type=float, default=20.0, help="턴 뒤에 입력을 열어 두는 시간(초)")
    args = ap.parse_args()
    cli = find_cli(args.cli)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeAnthropic)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"
    tmp = Path(tempfile.mkdtemp(prefix="server-builtins-probe-"))
    home, cwd = tmp / "home", tmp / "agent"
    home.mkdir()
    cwd.mkdir()
    try:
        a = conversation(cli, base_url, home, cwd, "control-A", P_CREATE, as_server=False, hold=2)
        wait = 62 - time.time() % 60
        print(f"예약 시각(다음 분)을 기다린다 — {wait:.0f}초")
        time.sleep(wait)
        s = conversation(cli, base_url, home, cwd, "server", P_PLAIN, as_server=True, hold=args.hold)
        b = conversation(cli, base_url, home, cwd, "control-B", P_PLAIN, as_server=False, hold=args.hold)
    finally:
        srv.shutdown()
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
    for r in (a, s, b):
        print(f"{r['label']:10} CLI {r.get('cli_version') or '?'} · {KNOB}={r['knob']} · 요청 {r['requests']} · "
              f"서버 내장 도구 {r['server_side_tools'] or '없음'} · 예약 파일에 탐침 예약={r['schedule_file']} · 예약이 대화에 들어옴={r['fired']}")
    ok = s["requests"] > 0 and not s["server_side_tools"] and not s["fired"]
    discriminates = a["schedule_file"] and b["fired"]
    verdict = "PASS" if ok else "FAIL"
    if ok and not discriminates:
        verdict = "INCONCLUSIVE(음성 대조에서 예약이 만들어지지 않았거나 다른 대화로 새지 않았다 — 이 CLI는 노브 없이도 새지 않는다)"
    print(f"판정: {verdict}")
    if args.json:
        Path(args.json).write_text(json.dumps({"cli": cli, "control_a": a, "server": s, "control_b": b, "verdict": verdict},
                                              ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
