#!/usr/bin/env python3
"""다음 지시 추천(prompt suggestion) — 0단계 판별 하네스.

CLI는 `--prompt-suggestions`(또는 initialize의 `promptSuggestions`)를 켜면 턴이 끝난 뒤 **별도 LLM 요청**으로 다음
사용자 지시를 예측해 `{"type":"prompt_suggestion","suggestion",…}` 프레임을 낸다(CLI 2.1.310 실측 문자열). 이 기능은
**우리가 소유하지 않은 계약**에 기대고, DeepAssist의 턴 수명과 부딪힐 수 있다 — `run()`은 터미널 ResultMessage에서
루프를 빠져나와 CLI를 닫는데, CLI 소스상 SDK 경로의 추천은 result **뒤에**(`afterResult`) 비동기로 만들어진다.
구현 방식(agent_complete 전에 기다릴지 · 포기할지)은 이 하네스의 결과로 정한다. SDK·CLI를 올릴 때마다 다시 잰다.

CLI 소스에서 읽은 생략 조건(이름은 CLI 로그 사유): `early_conversation`(대화의 assistant 메시지 2개 미만) ·
`last_response_error` · `rate_limit` · `plan_mode` · `pending_permission` · `cache_cold`(직전 응답의 캐시 상태 —
정확한 규칙은 미확인) · `shuttingDown()`. LiteLLM→vLLM 응답에 캐시 usage 필드가 없으면 `cache_cold`로 언제나
생략될 수 있어 P3이 결정적이다.

무엇을 재나 (가짜 API, 시나리오당 CLI 1회)
    P0  control      플래그 없음 — 추천 요청·프레임이 없어야 한다(음성 대조)
    P1  flag         `--prompt-suggestions` · 도구 1회 턴(assistant 2개) · 캐시 필드 있음 · result 뒤 기다림
                     → 프레임이 오는가 · result 뒤 몇 초 만에 오는가 · 추천 요청의 모델·max_tokens·tools 유무
    P2  plain        도구 없는 한 마디 턴(assistant 1개) — `early_conversation`으로 생략되는가
    P3  no-cache     P1과 같되 응답 usage에 캐시 필드가 없다(LiteLLM→vLLM 추정 형태) — `cache_cold`로 생략되는가
    P4  close        P1과 같되 result를 받자마자 stdin을 닫는다(DeepAssist의 지금 수명) — 그래도 프레임이 오는가
    P5  init-opt     플래그 대신 initialize의 `promptSuggestions: true` — SDK 옵션 경로로 켤 수 있는가

실측 모드 (`--live-base-url` · `--live-key` · `--live-model`)
    가짜 API 대신 실제 LiteLLM으로 P1·P4만 돈다 — 실제 지연 · 한국어 추천 문장 · 캐시 판정을 본다.
    ⚠ 실제 LLM 호출이 나간다(턴당 2~3회). 키는 인자로만 받고 결과 JSON에 남기지 않는다.

실행 (리포 루트에서, 서버와 같은 venv)
    python tools/harness/prompt_suggestion_probe.py
    python tools/harness/prompt_suggestion_probe.py --suggest-delay 3 --linger 20 --json /tmp/suggest.json
    python tools/harness/prompt_suggestion_probe.py --live-base-url http://localhost:4000 --live-key sk-… --live-model GLM-5.3

격리 원칙 (tool_search_probe.py와 같다)
- SDK 없이 돈다: 제어 프로토콜(initialize · mcp_message)을 표준 라이브러리로 흉내 내 in-process MCP 서버
  (`deepassist`, 도구 `read` 하나)를 붙인다. env는 서버의 `build_agent_env`가 만든다.
- 임시 디렉토리에 가짜 HOME·작업 디렉토리를 만들고 끝나면 지운다. CLAUDE_CONFIG_DIR는 설정하지 않는다.

스모크 실측(2026-10-27, 개발 박스의 CLI 2.1.311 — ⚠ 고정 버전 2.1.310이 아니다, 가짜 API·추천 지연 2초)
    P0 없음(음성 대조 통과) · P1 result 뒤 2.1s에 수신 · P2 없음(`early_conversation`) · P3 수신(캐시 필드가 없어도
    생략되지 않았다) · P4 수신 — **stdin을 닫아도 CLI는 추천을 만들고 나서 종료했다**(종료 result 뒤 2.1s) · P5 수신.
    추천 요청은 대화 전체(messages 6)·도구 전체·max_tokens 32000으로 나갔다 — 본 요청과 같은 프리필이다.
    → 그대로 켜면 `_sdk_query`가 CLI 종료를 기다리므로 `agent_complete`(입력창 해제)가 추천 생성 시간만큼 늦어진다.
    서버에서 고정 CLI와 `--live-*`로 다시 잴 것.

종료 코드: 0 = P1에서 프레임 수신 · 1 = 수신 못 함 · 2 = 판별 불가(하네스 실행 실패).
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
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

MODEL = "glm-probe"
TOOL = {"name": "read", "description": "파일을 읽는다",
        "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}
TOOL_PROMPT = "README.md를 read 도구로 읽고 한 줄로 요약해줘"
PLAIN_PROMPT = "안녕"
README_TEXT = "# 예제 프로젝트\n설치: pip install -r requirements.txt\n테스트: pytest"
FAKE_SUGGESTION = "테스트도 실행해서 결과를 알려줘"
TURN_TIMEOUT = 120.0


class FakeAPI:
    """CLI 요청을 기록하고 각본대로 답한다. 원래 프롬프트·도구 결과가 아닌 사용자 글로 끝나는 요청을 추천 요청으로 본다."""

    def __init__(self, suggest_delay: float):
        self.requests: list[dict] = []
        self.cache = True
        self.suggest_delay = suggest_delay
        self.prompts = {TOOL_PROMPT, PLAIN_PROMPT}
        api = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):
                pass

            def do_GET(self):
                self._json({"data": [{"id": MODEL, "type": "model"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
                if "count_tokens" in self.path:
                    return self._json({"input_tokens": 1})
                kind = api.classify(body)
                api.requests.append({"at": time.monotonic(), "kind": kind, "model": body.get("model"),
                                     "max_tokens": body.get("max_tokens"), "n_tools": len(body.get("tools") or []),
                                     "n_messages": len(body.get("messages") or []),
                                     "last_user": api.last_user_text(body)[:400],
                                     "shape": json.dumps([[m.get("role"), [(b.get("type"), str(b.get("text", ""))[:80]) for b in (m.get("content") if isinstance(m.get("content"), list) else [{"type": "str", "text": m.get("content")}])]] for m in body.get("messages") or []], ensure_ascii=False)})
                if kind == "suggestion":
                    time.sleep(api.suggest_delay)
                    blocks, stop = [{"type": "text", "text": FAKE_SUGGESTION}], "end_turn"
                elif kind == "tool_call":
                    blocks = [{"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:8]}",
                               "name": "mcp__deepassist__read", "input": {"path": "README.md"}}]
                    stop = "tool_use"
                else:
                    blocks, stop = [{"type": "text", "text": "설치는 pip, 테스트는 pytest로 합니다."}], "end_turn"
                self._sse(body.get("model") or MODEL, blocks, stop)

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

            def _sse(self, model, blocks, stop):
                usage = ({"input_tokens": 10, "output_tokens": 1, "cache_read_input_tokens": 5000,
                          "cache_creation_input_tokens": 0} if api.cache else {"input_tokens": 5000, "output_tokens": 1})
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                self._ev("message_start", {"type": "message_start", "message": {
                    "id": f"msg_{uuid.uuid4().hex[:12]}", "type": "message", "role": "assistant", "model": model,
                    "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}})
                for i, b in enumerate(blocks):
                    if b["type"] == "text":
                        self._ev("content_block_start", {"type": "content_block_start", "index": i,
                                                         "content_block": {"type": "text", "text": ""}})
                        self._ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                                         "delta": {"type": "text_delta", "text": b["text"]}})
                    else:
                        self._ev("content_block_start", {"type": "content_block_start", "index": i,
                                                         "content_block": {**b, "input": {}}})
                        self._ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                                         "delta": {"type": "input_json_delta",
                                                                   "partial_json": json.dumps(b["input"])}})
                    self._ev("content_block_stop", {"type": "content_block_stop", "index": i})
                self._ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                                           "usage": {"output_tokens": 1}})
                self._ev("message_stop", {"type": "message_stop"})

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    @staticmethod
    def last_user(body: dict) -> dict:
        """마지막 `user` 메시지. CLI 2.1.311은 그 뒤에 `system` 역할 메시지(환경 안내)를 붙인다 — 끝 항목을 보면 안 된다."""
        for m in reversed(body.get("messages") or []):
            if m.get("role") == "user":
                return m
        return {}

    @classmethod
    def last_user_text(cls, body: dict) -> str:
        c = cls.last_user(body).get("content")
        if isinstance(c, str):
            return c
        return "\n".join(b.get("text", "") for b in c or [] if isinstance(b, dict) and b.get("type") == "text")

    def classify(self, body: dict) -> str:
        content = self.last_user(body).get("content")
        has_result = isinstance(content, list) and any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in content)
        text = self.last_user_text(body).strip()
        if not has_result and text and not any(p in text for p in self.prompts):
            return "suggestion"
        if has_result:
            return "answer"
        return "tool_call" if TOOL_PROMPT in text else "answer"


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


def server_env(base_url: str, key: str, model: str, home: str) -> dict:
    """서버가 실제로 쓰는 조립 함수로 env를 만든다(주소·키·모델만 하네스 값)."""
    from deepassist.llm.base import ResolvedTarget
    from deepassist.llm.env import AUTH_MODE_LEGACY, AgentEnvSpec, build_agent_env
    from deepassist.llm.providers import VllmProvider
    parent = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": home}
    spec = AgentEnvSpec(base_url=base_url, litellm_key=key, small_model=model,
                        disable_nonessential="1", mode=AUTH_MODE_LEGACY)
    env = build_agent_env(VllmProvider(), ResolvedTarget("vLLM", "", "", model), spec, base_env=parent)
    env.update({"CLAUDE_CODE_ENTRYPOINT": "sdk-py"})
    env.pop("CLAUDE_CONFIG_DIR", None)
    return env


def run_turn(cli: str, env: dict, cwd: str, model: str, prompt: str, *, flag: bool, init_opt: bool,
             close_on_result: bool, linger: float) -> dict:
    """제어 프로토콜을 흉내 내 한 턴을 돌린다. 시각은 result 수신 기준 상대값(초)."""
    cmd = [cli, "--output-format", "stream-json", "--verbose", "--model", model,
           "--allowedTools", "mcp__deepassist__read", "--permission-mode", "acceptEdits",
           "--mcp-config", json.dumps({"mcpServers": {"deepassist": {"type": "sdk", "name": "deepassist"}}}),
           "--setting-sources=", "--input-format", "stream-json"]
    if flag:
        cmd.append("--prompt-suggestions")
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         env=env, cwd=cwd, text=True)
    lock = threading.Lock()
    out: dict = {"result_at": None, "suggestions": [], "frame_types": set(), "closed_at": None, "exit_at": None,
                 "cli_version": None, "result_subtype": None}
    t0 = time.monotonic()

    def send(obj):
        with lock:
            if p.stdin and not p.stdin.closed:
                p.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
                p.stdin.flush()

    def close_stdin():
        with lock:
            if p.stdin and not p.stdin.closed:
                p.stdin.close()
                out["closed_at"] = time.monotonic()

    def mcp_result(msg: dict) -> dict:
        method = msg.get("method")
        if method == "initialize":
            result = {"protocolVersion": msg.get("params", {}).get("protocolVersion", "2025-06-18"),
                      "capabilities": {"tools": {}}, "serverInfo": {"name": "deepassist", "version": "probe"}}
        elif method == "tools/list":
            result = {"tools": [TOOL]}
        elif method == "tools/call":
            result = {"content": [{"type": "text", "text": README_TEXT}]}
        else:
            result = {}
        return {"jsonrpc": "2.0", "id": msg["id"], "result": result} if "id" in msg else {"jsonrpc": "2.0", "result": {}}

    init = {"subtype": "initialize", "hooks": None}
    if init_opt:
        init["promptSuggestions"] = True
    send({"type": "control_request", "request_id": "req_init", "request": init})
    killer = threading.Timer(TURN_TIMEOUT + linger, p.kill)
    killer.start()
    linger_timer: threading.Timer | None = None
    sent_user = False
    try:
        for line in p.stdout:
            try:
                o = json.loads(line)
            except ValueError:
                continue
            t = o.get("type")
            out["frame_types"].add(t if t != "system" else f"system:{o.get('subtype')}")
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
                out["cli_version"] = o.get("claude_code_version")
            elif t == "result" and out["result_at"] is None:
                out["result_at"] = time.monotonic()
                out["result_subtype"] = o.get("subtype")
                if close_on_result:
                    close_stdin()
                else:
                    linger_timer = threading.Timer(linger, close_stdin)
                    linger_timer.start()
            elif t == "prompt_suggestion":
                out["suggestions"].append({"at": time.monotonic(), "text": o.get("suggestion")})
                if not close_on_result:
                    close_stdin()
    finally:
        killer.cancel()
        if linger_timer:
            linger_timer.cancel()
        close_stdin()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
        out["exit_at"] = time.monotonic()
        out["stderr_tail"] = (p.stderr.read() or "")[-400:] if p.stderr else ""

    base = out["result_at"]
    rel = (lambda x: round(x - base, 2) if (x is not None and base is not None) else None)
    return {"cli_version": out["cli_version"], "result_subtype": out["result_subtype"],
            "turn_seconds": round(base - t0, 2) if base is not None else None,
            "suggestions": [{"after_result_s": rel(s["at"]), "text": s["text"]} for s in out["suggestions"]],
            "stdin_closed_after_result_s": rel(out["closed_at"]), "exit_after_result_s": rel(out["exit_at"]),
            "frame_types": sorted(x for x in out["frame_types"] if x), "stderr_tail": out["stderr_tail"]}


SCENARIOS = [
    # id, 설명, prompt, flag, init_opt, cache, close_on_result
    ("P0", "control — 플래그 없음", TOOL_PROMPT, False, False, True, False),
    ("P1", "flag — 도구 턴 · 캐시 필드 있음 · result 뒤 기다림", TOOL_PROMPT, True, False, True, False),
    ("P2", "plain — 도구 없는 한 마디 턴", PLAIN_PROMPT, True, False, True, False),
    ("P3", "no-cache — 응답에 캐시 usage 없음(LiteLLM 추정)", TOOL_PROMPT, True, False, False, False),
    ("P4", "close — result 즉시 stdin 닫기(지금 수명)", TOOL_PROMPT, True, False, True, True),
    ("P5", "init-opt — initialize의 promptSuggestions", TOOL_PROMPT, False, True, True, False),
]
LIVE = {"P1", "P4"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cli")
    ap.add_argument("--json")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--only", help="쉼표로 구분한 시나리오 id(예: P1,P4)")
    ap.add_argument("--suggest-delay", type=float, default=2.0, help="가짜 API가 추천 요청에 답하기 전 지연(초)")
    ap.add_argument("--linger", type=float, default=20.0, help="result 뒤 프레임을 기다리는 상한(초)")
    ap.add_argument("--live-base-url")
    ap.add_argument("--live-key")
    ap.add_argument("--live-model")
    args = ap.parse_args()
    live = bool(args.live_base_url)
    if live and not (args.live_key and args.live_model):
        sys.exit("실측 모드에는 --live-key와 --live-model이 함께 필요하다")

    cli = find_cli(args.cli)
    api = None if live else FakeAPI(args.suggest_delay)
    base_url = args.live_base_url if live else api.base_url
    key = args.live_key if live else "probe-key"
    model = args.live_model if live else MODEL
    only = set(args.only.split(",")) if args.only else None
    tmp = Path(tempfile.mkdtemp(prefix="suggest-probe-"))
    results = []
    try:
        for sid, label, prompt, flag, init_opt, cache, close in SCENARIOS:
            if (only and sid not in only) or (live and sid not in LIVE):
                continue
            home, cwd = tmp / f"home-{sid}", tmp / f"work-{sid}"
            home.mkdir()
            cwd.mkdir()
            (cwd / "README.md").write_text(README_TEXT, encoding="utf-8")
            start = 0
            if api:
                api.cache = cache
                start = len(api.requests)
            try:
                r = run_turn(cli, server_env(base_url, key, model, str(home)), str(cwd), model, prompt,
                             flag=flag, init_opt=init_opt, close_on_result=close, linger=args.linger)
            except Exception as e:  # noqa: BLE001 — 시나리오 하나의 실패로 나머지를 버리지 않는다
                r = {"error": f"{type(e).__name__}: {e}"}
            if api:
                reqs = api.requests[start:]
                sreqs = [q for q in reqs if q["kind"] == "suggestion"]
                r["requests"] = len(reqs)
                r["request_kinds"] = [q["kind"] for q in reqs]
                r["first_request_shape"] = reqs[0]["shape"] if reqs else ""
                r["suggestion_requests"] = [{k: q[k] for k in ("model", "max_tokens", "n_tools", "n_messages",
                                                               "last_user")} for q in sreqs]
            results.append({"id": sid, "label": label, "live": live, **r})
    finally:
        if api:
            api.server.shutdown()
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)

    for r in results:
        if "error" in r:
            print(f"{r['id']} {r['label']}: 실행 실패 — {r['error']}")
            continue
        got = r["suggestions"]
        sreq = len(r.get("suggestion_requests") or []) if not live else "?"
        print(f"{r['id']} {r['label']}\n    CLI {r.get('cli_version') or '?'} · result={r.get('result_subtype')} · "
              f"추천 요청 {sreq} · 프레임 {len(got)}"
              + (f" · result 뒤 {got[0]['after_result_s']}s · \"{got[0]['text']}\"" if got else "")
              + f" · CLI 종료 result 뒤 {r.get('exit_after_result_s')}s")
        if r.get("suggestion_requests"):
            q = r["suggestion_requests"][0]
            print(f"    추천 요청: model={q['model']} max_tokens={q['max_tokens']} tools={q['n_tools']} "
                  f"messages={q['n_messages']}")
    by = {r["id"]: r for r in results if "error" not in r}
    p1 = by.get("P1")
    if p1 is None:
        print("판정: 판별 불가(P1을 돌리지 못했다)")
        code = 2
    else:
        code = 0 if p1["suggestions"] else 1
        print("판정: " + ("P1 수신 — 아래 P2~P5로 수명·생략 조건을 읽을 것" if code == 0
                          else "P1 미수신 — 이 CLI·env 조합에서는 추천이 나오지 않는다(stderr_tail · --keep으로 확인)"))
        if "P0" in by and by["P0"]["suggestions"]:
            print("⚠ P0(플래그 없음)에서도 프레임이 왔다 — 음성 대조 실패, 다른 경로로 켜져 있다")
    if args.json:
        Path(args.json).write_text(json.dumps({"cli": cli, "live": live, "results": results},
                                              ensure_ascii=False, indent=2), encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
