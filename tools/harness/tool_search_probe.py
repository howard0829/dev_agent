#!/usr/bin/env python3
"""CLI가 MCP 도구를 첫 요청의 tools에 싣는가 — 지연 로딩(ToolSearch 모드) 판별 하네스.

경위: `memory/trouble_shootings/orchestration.md` "대화 첫 1~2턴에 도구 없이 예고만 하고 종료".
CLI 2.1.304+는 GLM 같은 모르는 모델명에도 MCP 도구를 지연 로딩한다. 우리 워크스페이스 도구는 전부 MCP라
첫 요청에 하나도 실리지 않는다. 서버는 `llm/env.build_agent_env`에서 `ENABLE_TOOL_SEARCH=false`로 끈다.
SDK·CLI를 올릴 때마다 이 하네스로 다시 잰다.

무엇을 재나 (두 번 돌린다)
    server   `build_agent_env`가 만드는 env 그대로 — MCP 도구가 tools에 바로 실려야 PASS
    control  같은 env에서 `ENABLE_TOOL_SEARCH`만 뺀 음성 대조 — 지연 로딩되면 "판별력 있음".
             control도 바로 실리면 이 CLI는 애초에 지연 로딩하지 않는다(INCONCLUSIVE — 결과는 기록만)

실행 (리포 루트에서)
    python tools/harness/tool_search_probe.py                 # SDK 번들 CLI, 없으면 PATH의 claude
    python tools/harness/tool_search_probe.py --cli /path/to/claude --json /tmp/probe.json

격리 원칙
- LLM은 프로세스 안의 가짜 Anthropic Messages API다. 실제 LiteLLM·벤더로는 아무것도 나가지 않는다.
- SDK 없이 돈다: SDK가 CLI와 주고받는 제어 프로토콜(initialize · mcp_message)을 표준 라이브러리로 흉내 내
  in-process MCP 서버(`deepassist`, 도구 `read` 하나)를 붙인다.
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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

MODEL = "glm-probe"
TOOL = {"name": "read", "description": "파일을 읽는다",
        "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}


class FakeAnthropic(http.server.BaseHTTPRequestHandler):
    """요청의 tools 이름을 기록하고 "OK" 한 마디로 끝내는 가짜 Messages API."""
    requests: list[dict] = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        if "count_tokens" in self.path:
            return self._json({"input_tokens": 1})
        FakeAnthropic.requests.append({"model": body.get("model"),
                                       "tools": [t.get("name") for t in body.get("tools") or []]})
        msg = {"id": "msg_1", "type": "message", "role": "assistant", "model": body.get("model"), "content": [],
               "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 0}}
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for ev, data in (("message_start", {"type": "message_start", "message": msg}),
                         ("content_block_start", {"type": "content_block_start", "index": 0,
                                                  "content_block": {"type": "text", "text": ""}}),
                         ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                                  "delta": {"type": "text_delta", "text": "OK"}}),
                         ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                         ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn",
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


def run_cli(cli: str, env: dict, cwd: str) -> dict:
    """SDK 제어 프로토콜을 흉내 내 한 턴을 돌리고 init 정보를 돌려준다."""
    cmd = [cli, "--output-format", "stream-json", "--verbose", "--model", MODEL,
           "--allowedTools", "mcp__deepassist__read", "--permission-mode", "acceptEdits",
           "--mcp-config", json.dumps({"mcpServers": {"deepassist": {"type": "sdk", "name": "deepassist"}}}),
           "--setting-sources=", "--input-format", "stream-json"]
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

    info: dict = {}
    sent_user = False
    send({"type": "control_request", "request_id": "req_init", "request": {"subtype": "initialize", "hooks": None}})
    timer = threading.Timer(120, p.kill)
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
                send({"type": "user", "message": {"role": "user", "content": "README를 읽어줘"},
                      "parent_tool_use_id": None, "session_id": "default"})
            elif t == "system" and o.get("subtype") == "init":
                info["init_tool_search"] = "ToolSearch" in (o.get("tools") or [])
                info["cli_version"] = o.get("claude_code_version")
            elif t == "result":
                p.stdin.close()
                break
    finally:
        timer.cancel()
        p.wait(timeout=30)
    return info


def probe(cli: str, base_url: str, tmp: Path, label: str, drop_knob: bool) -> dict:
    home, cwd = tmp / f"home-{label}", tmp / f"work-{label}"
    home.mkdir()
    cwd.mkdir()
    env = server_env(base_url, str(home))
    if drop_knob:
        env.pop("ENABLE_TOOL_SEARCH", None)
    start = len(FakeAnthropic.requests)
    info = run_cli(cli, env, str(cwd))
    reqs = [r for r in FakeAnthropic.requests[start:] if r["model"] == MODEL]
    first = reqs[0]["tools"] if reqs else []
    return {"label": label, "knob": env.get("ENABLE_TOOL_SEARCH"), "requests": len(reqs),
            "mcp_inline": "mcp__deepassist__read" in first, "tool_search_in_request": "ToolSearch" in first, **info}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cli")
    ap.add_argument("--json")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    cli = find_cli(args.cli)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeAnthropic)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"
    tmp = Path(tempfile.mkdtemp(prefix="tool-search-probe-"))
    try:
        server = probe(cli, base_url, tmp, "server", drop_knob=False)
        control = probe(cli, base_url, tmp, "control", drop_knob=True)
    finally:
        srv.shutdown()
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
    for r in (server, control):
        print(f"{r['label']:8} CLI {r.get('cli_version') or '?'} · ENABLE_TOOL_SEARCH={r['knob']} · 요청 {r['requests']} · "
              f"MCP 도구 바로 실림={r['mcp_inline']} · ToolSearch(요청)={r['tool_search_in_request']} · "
              f"ToolSearch(init)={r.get('init_tool_search')}")
    ok = server["requests"] > 0 and server["mcp_inline"] and not server.get("init_tool_search")
    verdict = "PASS" if ok else "FAIL"
    if ok and control["mcp_inline"]:
        verdict = "INCONCLUSIVE(이 CLI는 노브 없이도 지연 로딩하지 않는다)"
    print(f"판정: {verdict}")
    if args.json:
        Path(args.json).write_text(json.dumps({"cli": cli, "server": server, "control": control, "verdict": verdict},
                                              ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
