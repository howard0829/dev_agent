#!/usr/bin/env python3
"""컨텍스트 창 노브 · 압축 알림 · 점유 경고 실측 — 실제 CLI · 실제 `_translate` · 가짜 LLM.

설계: `docs/design/context-window.html`(ADR-0009). SDK·CLI를 올릴 때마다 다시 돌린다 — 창을 정하는 env 이름, 압축 임계
(창 − 약 33k), 초과 판정 문구, `system/compact_boundary`의 형태는 전부 CLI 내부 계약이다.

무엇을 재나
    가짜 LLM은 요청의 토큰 수를 (system + messages + tools JSON 글자 수) ÷ 4로 세고, 서빙 한도를 넘으면 400을 낸다.
    각본 표식 `[[C out=N]]`이 있는 사용자 메시지에는 N토큰짜리 응답을, 없는 요청(요약 요청)에는 짧은 응답을 돌려준다.
    한 CLI 프로세스에서 턴을 이어 보내 대화를 키우고, CLI가 낸 프레임을 SDK 파서(`parse_message`)와 실제
    `Orchestrator._translate`에 그대로 통과시켜 채팅으로 나갈 프레임을 모은다.

    시나리오(서빙 한도 · 노브 · 턴당 응답 크기 · 초과 문구)
    K1  262,144 · 노브 없음 · 30k            CLI 기본(200k 가정) — 약 167k에서 선제 압축
    M1  262,144 · 노브 262,144 · 30k         노브가 압축 시점을 뒤로 민다(약 229k) — A의 올리기. 압축 직전 요청(85%)에 점유 경고
    S1  131,072 · 노브 없음 · 30k            **음성 대조** — 압축 전에 400, 이후 매 턴 실패
    M2  131,072 · 노브 131,072 · 30k         노브가 압축 시점을 앞으로 당긴다(약 98k) — A의 내리기. 압축이 먼저라 경고 없음
    W1  262,144 · 노브 262,144 · 120k        압축 뒤에도 요청이 경고 기준(85%)을 넘는다 — 점유 경고
    J1  262,144 · 노브 262,144 · 150k · vLLM 원문    **음성 대조** — 큰 내용 한 번에, 400 뒤 회복 불가
    J2  J1 + 초과 문구가 `prompt is too long`   B(LiteLLM 콜백)가 걸린 것과 같은 조건 — 반응형 압축으로 회복
    P1  131,072 · 노브 없음 · 병렬 서브에이전트 2개(30k × 6회)   **음성 대조** — 서브에이전트가 압축 전에 400
    P2  131,072 · 노브 131,072 · 병렬 서브에이전트 2개           노브는 서브에이전트에도 걸린다 — 각자 압축하고 끝까지 간다

    J2의 초과 문구는 `tools/litellm/ptl_hook.rewrite`가 실제로 만드는 문구다(원문을 괄호 안에 남긴 형태).
    서브에이전트 각본: 메인은 `Agent` 도구를 한 번에 여러 개 부르고, 서브에이전트는 긴 글 + `Read`(없는 파일) 호출을
    되풀이해 자기 컨텍스트를 키운다. 요약 요청(CLI 2.1.309: 마지막 사용자 메시지에 `Respond with TEXT ONLY`)에는 남은
    횟수를 실은 표식을 돌려줘 압축 뒤에도 각본이 이어진다. 서브에이전트의 압축은 스트림에 `compact_boundary`를 내지 않는다
    (CLI 2.1.309 실측) — 그래서 이 두 시나리오는 압축 횟수 대신 "끝까지 갔는가"와 요청 크기로 판정한다.

    판정: 시나리오마다 기대한 초과 여부 · 압축 횟수 · `status_update` 문구(압축 알림 · 점유 경고) · Traceback 0.
    P1 · P2는 점유 경고 기준을 50%로 낮춰 돌린다 — 메인 요청은 작고 서브에이전트 요청만 크므로, 경고가 나가면
    서브에이전트의 점유가 메인 대화의 것으로 섞인 것이다.

무엇을 재지 않나
    - LiteLLM을 거치지 않는다. 초과 문구 변환(B, `tools/litellm/ptl_hook.py`)이 실제 LiteLLM에서 동작하는지는 이 하네스의
      범위가 아니다 — J2는 "CLI가 그 문구를 받으면 회복한다"까지만 확인한다.
    - 토큰 수는 글자 수 ÷ 4다. 한국어·코드에서 CLI 추정과 실제 토큰의 차이는 운영 실측(설계 §12 P2)으로 잰다.
    - 서브에이전트가 초과로 실패했을 때 서버가 그 결과를 어떻게 닫는지는 `tools/harness/subagent_parallel.py`(`failed`)가 잰다.

실행 (리포 루트에서, claude-agent-sdk가 있는 Python)
    python tools/harness/context_overflow.py                    # 전체
    python tools/harness/context_overflow.py --only M1,W1 --json /tmp/context.json
    python tools/harness/context_overflow.py --usage-at delta   # 입력 토큰을 message_delta에만 싣는 게이트웨이 흉내
    python tools/harness/context_overflow.py --dump /tmp/frames # 시나리오별 CLI 프레임 원문(jsonl)

격리 원칙
- LLM은 프로세스 안의 가짜 Anthropic Messages API다. 실제 LiteLLM·벤더로는 아무것도 나가지 않는다.
- CLI env는 서버의 조립 함수(`llm/env.build_agent_env`)로 만든다 — 노브도 그 경로로만 준다.
- 임시 디렉토리에 가짜 HOME·작업 디렉토리를 만들고 끝나면 지운다. CLAUDE_CONFIG_DIR는 설정하지 않는다.
"""
from __future__ import annotations

import argparse
import asyncio
import http.server
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "litellm"))

from ptl_hook import rewrite  # noqa: E402

MODEL = "glm-context-probe"
_MARK = re.compile(r"\[\[C out=(\d+)\]\]")
_MAIN = re.compile(r"\[\[P subs=(\d+) rounds=(\d+) out=(\d+)\]\]")
_SUB = re.compile(r"\[\[S id=(\w+) left=(\d+) out=(\d+)\]\]")
_COMPACT_PROMPT = "Respond with TEXT ONLY"
VLLM_TEXT = ("This model's maximum context length is {limit} tokens. However, you requested {out} output tokens "
             "and your prompt contains at least {n} input tokens, for a total of at least {total} tokens. "
             "Please reduce the length of the input prompt or the number of requested output tokens.")

SCENARIOS = {
    "K1": dict(limit=262144, knob=0, out=30000, turns=12, text="vllm", overflow=False, compact=True),
    "M1": dict(limit=262144, knob=262144, out=30000, turns=12, text="vllm", overflow=False, compact=True, warn=True),
    "S1": dict(limit=131072, knob=0, out=30000, turns=7, text="vllm", overflow=True, compact=False),
    "M2": dict(limit=131072, knob=131072, out=30000, turns=8, text="vllm", overflow=False, compact=True),
    "W1": dict(limit=262144, knob=262144, out=120000, turns=4, text="vllm", overflow=False, compact=True, warn=True),
    "J1": dict(limit=262144, knob=262144, out=150000, turns=4, text="vllm", overflow=True, compact=None),
    "J2": dict(limit=262144, knob=262144, out=150000, turns=4, text="ptl", overflow=False, compact=True),
    "P1": dict(limit=131072, knob=0, out=30000, turns=1, text="vllm", overflow=True, compact=None,
               subs=2, rounds=6, warn_percent=50),
    "P2": dict(limit=131072, knob=131072, out=30000, turns=1, text="vllm", overflow=False, compact=True,
               subs=2, rounds=6, warn_percent=50),
}


def _texts(msg: dict) -> list[str]:
    content = msg.get("content")
    if isinstance(content, str):
        return [content]
    return [b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text"]


def _results(msg: dict) -> int:
    content = msg.get("content")
    return sum(1 for b in content if isinstance(b, dict) and b.get("type") == "tool_result") \
        if isinstance(content, list) else 0


def _text_block(text: str) -> dict:
    return {"type": "text", "text": text}


class FakeLLM(http.server.BaseHTTPRequestHandler):
    """토큰을 세고 서빙 한도를 넘으면 400을 내는 가짜 Messages API. 상태는 클래스 속성(시나리오마다 다시 채운다)."""
    limit = 262144
    text = "vllm"
    usage_at = "start"
    requests: list[dict] = []

    def log_message(self, *a):
        pass

    @staticmethod
    def tokens(body: dict) -> int:
        blob = json.dumps({k: body.get(k) for k in ("system", "messages", "tools")}, ensure_ascii=False)
        return len(blob) // 4

    @staticmethod
    def script(body: dict) -> tuple[list[dict], str, bool]:
        """요청 → (응답 블록, stop_reason, 각본이 있는 요청인가). 표식이 없는 요청은 요약 요청으로 보고 짧게 답한다."""
        msgs = body.get("messages") or []
        last = msgs[-1] if msgs else {}
        users = [(i, "\n".join(_texts(m))) for i, m in enumerate(msgs) if m.get("role") == "user"]
        sub_at = next(((i, _SUB.findall(t)[-1]) for i, t in reversed(users) if _SUB.search(t)), None)
        if sub_at is not None:
            at, (sid, left, out) = sub_at
            left_now = max(0, int(left) - sum(_results(m) for m in msgs[at + 1:]))
            if last.get("role") == "user" and any(_COMPACT_PROMPT in t for t in _texts(last)):
                return [_text_block(f"요약: 서브에이전트 {sid}가 조사를 이어가는 중이다. "
                                    f"[[S id={sid} left={left_now} out={out}]]")], "end_turn", False
            if left_now > 0:
                return [_text_block("나" * 4 * int(out)),
                        {"type": "tool_use", "id": f"toolu_{sid}{left_now:02d}{len(msgs):04d}", "name": "Read",
                         "input": {"file_path": f"/nonexistent/{sid}-{left_now}.txt"}}], "tool_use", True
            return [_text_block(f"SUB-{sid} 결과: 조사를 마쳤다.")], "end_turn", True
        main = next((_MAIN.findall(t)[-1] for _, t in reversed(users) if _MAIN.search(t)), None)
        if main is not None:
            subs, rounds, out = (int(v) for v in main)
            done = sum(_results(m) for m in msgs)
            if not done:
                return [_text_block("서브에이전트로 나눠 조사한다.")] + [
                    {"type": "tool_use", "id": f"toolu_agent{k:02d}", "name": "Agent",
                     "input": {"description": f"조사 {chr(65 + k)}", "subagent_type": "general-purpose",
                               "run_in_background": False,
                               "prompt": f"조사하라. [[S id={chr(65 + k)} left={rounds} out={out}]]"}}
                    for k in range(subs)], "tool_use", True
            return [_text_block(f"최종 정리: 서브에이전트 결과 {done}건을 받았다.")], "end_turn", True
        found = _MARK.findall("\n".join(_texts(last))) if last.get("role") == "user" else []
        if found:
            return [_text_block("가" * 4 * int(found[-1]))], "end_turn", True
        return [_text_block("지금까지의 대화를 요약한다. 사용자는 긴 응답을 여러 번 요청했다.")], "end_turn", False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        cls = type(self)
        n = self.tokens(body)
        if "count_tokens" in self.path:
            return self._json(200, {"input_tokens": n})
        blocks, stop, scripted = self.script(body)
        record = {"tokens": n, "scripted": scripted, "status": 200,
                  "sub": bool(_SUB.search(json.dumps(body.get("messages") or [], ensure_ascii=False)))
                  and not _MAIN.search(json.dumps(body.get("messages") or [], ensure_ascii=False))}
        cls.requests.append(record)
        if n > cls.limit:
            record["status"] = 400
            max_out = int(body.get("max_tokens") or 0)
            message = VLLM_TEXT.format(limit=cls.limit, n=n, out=max_out, total=n + max_out)
            if cls.text == "ptl":
                message = rewrite(message)
            return self._json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": message}})
        out = max(1, sum(len(b.get("text", "")) for b in blocks) // 4)
        at_start = n if cls.usage_at == "start" else 0
        msg = {"id": f"msg_{len(cls.requests)}", "type": "message", "role": "assistant", "model": body.get("model"),
               "content": [], "stop_reason": None, "stop_sequence": None,
               "usage": {"input_tokens": at_start, "output_tokens": 0}}
        final_usage = {"output_tokens": out}
        if cls.usage_at == "delta":
            final_usage["input_tokens"] = n
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        events = [("message_start", {"type": "message_start", "message": msg})]
        step = 20000
        for index, block in enumerate(blocks):
            if block["type"] == "text":
                events.append(("content_block_start", {"type": "content_block_start", "index": index,
                                                       "content_block": {"type": "text", "text": ""}}))
                text = block["text"]
                for i in range(0, len(text), step):
                    events.append(("content_block_delta", {"type": "content_block_delta", "index": index,
                                                           "delta": {"type": "text_delta", "text": text[i:i + step]}}))
            else:
                events.append(("content_block_start", {"type": "content_block_start", "index": index,
                                                       "content_block": {"type": "tool_use", "id": block["id"],
                                                                         "name": block["name"], "input": {}}}))
                events.append(("content_block_delta", {"type": "content_block_delta", "index": index,
                                                       "delta": {"type": "input_json_delta", "partial_json":
                                                                 json.dumps(block["input"], ensure_ascii=False)}}))
            events.append(("content_block_stop", {"type": "content_block_stop", "index": index}))
        events += [("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop,
                                      "stop_sequence": None}, "usage": final_usage}),
                   ("message_stop", {"type": "message_stop"})]
        try:
            for ev, data in events:
                self.wfile.write(f"event: {ev}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode())
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        self._json(200, {"data": [{"id": MODEL, "type": "model", "max_model_len": type(self).limit}]})

    def _json(self, status: int, obj: dict):
        raw = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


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


def server_env(base_url: str, home: str, knob: int) -> dict:
    """서버가 실제로 쓰는 조립 함수로 env를 만든다. 노브는 `AgentEnvSpec.max_context_tokens`로만 준다."""
    from deepassist.llm.base import ResolvedTarget
    from deepassist.llm.env import AUTH_MODE_LEGACY, AgentEnvSpec, build_agent_env
    from deepassist.llm.providers import VllmProvider
    parent = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": home}
    spec = AgentEnvSpec(base_url=base_url, litellm_key="probe-key", small_model=MODEL, disable_nonessential="1",
                        mode=AUTH_MODE_LEGACY, max_context_tokens={"vLLM": knob})
    env = build_agent_env(VllmProvider(), ResolvedTarget("vLLM", "", "", MODEL), spec, base_env=parent)
    env.update({"CLAUDE_CODE_ENTRYPOINT": "sdk-py"})
    env.pop("CLAUDE_CONFIG_DIR", None)
    return env


def run_cli(cli: str, env: dict, cwd: str, prompts: list[str], timeout: float) -> list[dict]:
    """한 CLI 프로세스에서 턴을 이어 보내고, CLI가 낸 프레임을 순서대로 돌려준다."""
    cmd = [cli, "--output-format", "stream-json", "--verbose", "--include-partial-messages", "--model", MODEL,
           "--permission-mode", "acceptEdits", "--setting-sources=", "--input-format", "stream-json"]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         env=env, cwd=cwd, text=True)

    def send(obj):
        p.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
        p.stdin.flush()

    def user(text):
        send({"type": "user", "message": {"role": "user", "content": text},
              "parent_tool_use_id": None, "session_id": "default"})

    frames: list[dict] = []
    pending = list(prompts)
    started = False
    send({"type": "control_request", "request_id": "req_init", "request": {"subtype": "initialize", "hooks": None}})
    timer = threading.Timer(timeout, p.kill)
    timer.start()
    try:
        for line in p.stdout:
            try:
                o = json.loads(line)
            except ValueError:
                continue
            t = o.get("type")
            if t == "control_request":
                send({"type": "control_response",
                      "response": {"subtype": "success", "request_id": o["request_id"], "response": {}}})
                continue
            if t == "control_response":
                if not started:
                    started = True
                    user(pending.pop(0))
                continue
            frames.append(o)
            if t == "result":
                if not pending:
                    p.stdin.close()
                    break
                user(pending.pop(0))
    finally:
        timer.cancel()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
    return frames


class _Text:
    async def stream_delta(self, *a):
        pass

    async def block_stopped(self, *a):
        pass

    async def flush(self):
        pass

    async def emit_block(self, *a):
        pass

    async def message_done(self):
        pass


def replay(frames: list[dict], knob: int, warn_percent: int) -> dict:
    """CLI 프레임을 SDK 파서와 실제 `_translate`에 통과시킨다 — 채팅으로 나갈 프레임과 서버 로그를 모은다."""
    from claude_agent_sdk._internal.message_parser import parse_message
    from deepassist import config
    from deepassist.orchestrator import Orchestrator
    from deepassist.ws.session import Session

    sent: list[tuple[str, dict]] = []

    class Bridge:
        async def send(self, msg_type, payload):
            sent.append((msg_type, payload))

        def send_soon(self, msg_type, payload):
            sent.append((msg_type, payload))

    logs: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record):
            logs.append(f"{record.levelname} {record.getMessage()}")

    handler = Capture(level=logging.INFO)
    root = logging.getLogger("deepassist")
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    old_percent = config.CONTEXT_WARN_PERCENT
    config.CONTEXT_WARN_PERCENT = warn_percent
    turns: list[dict] = []
    crashes: list[str] = []

    async def go():
        session = Session(Bridge())
        session.text = _Text()
        orch = Orchestrator()
        session.begin_turn()
        session.context_window = knob
        for frame in frames:
            try:
                msg = parse_message(frame)
            except Exception as e:  # noqa: BLE001 — 파서가 모르는 프레임은 SDK도 버린다
                crashes.append(f"parse {frame.get('type')}/{frame.get('subtype')}: {type(e).__name__}: {e}")
                continue
            if msg is None:
                continue
            try:
                payload = await orch._translate(session, msg)
            except Exception as e:  # noqa: BLE001 — 번역이 터지면 그 자체가 판정 대상이다
                crashes.append(f"translate {type(msg).__name__}: {type(e).__name__}: {e}")
                continue
            if frame.get("type") == "result":
                turns.append({"failed": bool((payload or {}).get("failed")),
                              "compactions": session.turn_compactions,
                              "peak": session.turn_context_peak})
                session.begin_turn()
                session.context_window = knob

    try:
        asyncio.run(go())
    finally:
        config.CONTEXT_WARN_PERCENT = old_percent
        root.removeHandler(handler)
        root.setLevel(old_level)
    status = [p.get("message", "") for t, p in sent if t == "status_update"]
    return {"turns": turns, "status": status, "errors": [p for t, p in sent if t == "error"],
            "crashes": crashes, "logs": logs}


def scenario(cli: str, base_url: str, tmp: Path, name: str, spec: dict, args) -> dict:
    home, cwd = tmp / f"home-{name}", tmp / f"work-{name}"
    home.mkdir()
    cwd.mkdir()
    FakeLLM.limit, FakeLLM.text, FakeLLM.usage_at = spec["limit"], spec["text"], args.usage_at
    FakeLLM.requests = []
    env = server_env(base_url, str(home), spec["knob"])
    if spec.get("subs"):
        prompts = [f"병렬 서브에이전트로 조사하라. [[P subs={spec['subs']} rounds={spec['rounds']} out={spec['out']}]]"]
    else:
        prompts = [f"{i + 1}번째 요청이다. 길게 답하라. [[C out={spec['out']}]]" for i in range(spec["turns"])]
    frames = run_cli(cli, env, str(cwd), prompts, args.timeout)
    if args.dump:
        Path(args.dump).mkdir(parents=True, exist_ok=True)
        (Path(args.dump) / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(f, ensure_ascii=False) for f in frames), encoding="utf-8")
    reqs = list(FakeLLM.requests)
    over = [r for r in reqs if r["status"] == 400]
    boundaries = [f for f in frames if f.get("type") == "system" and f.get("subtype") == "compact_boundary"]
    results = [f for f in frames if f.get("type") == "result"]
    failed = [f for f in results if f.get("is_error") or f.get("subtype") != "success"]
    init = next((f for f in frames if f.get("type") == "system" and f.get("subtype") == "init"), {})
    windows = sorted({v.get("contextWindow") for f in results for v in (f.get("modelUsage") or {}).values()
                      if isinstance(v, dict) and v.get("contextWindow")})
    played = replay(frames, spec["knob"], spec.get("warn_percent", args.warn_percent))
    compact_lines = [m for m in played["status"] if "요약했습니다" in m]
    warn_lines = [m for m in played["status"] if "컨텍스트" in m and "%" in m]
    scripted_ok = [r["tokens"] for r in reqs if r["scripted"] and r["status"] == 200]
    sub_frames = [f for f in frames if f.get("parent_tool_use_id")]
    sub_done = sum(1 for f in frames if f.get("type") == "user" and not f.get("parent_tool_use_id")
                   for b in (f.get("message") or {}).get("content") or []
                   if isinstance(b, dict) and b.get("type") == "tool_result" and not b.get("is_error")
                   and "SUB-" in json.dumps(b.get("content"), ensure_ascii=False))
    checks = {
        "턴이 끝까지 돌았다": len(results) == spec["turns"],
        "초과(400) 기대와 일치": bool(over) == spec["overflow"] if spec["text"] == "vllm" else bool(failed) == spec["overflow"],
        "번역 중 예외 없음": not played["crashes"],
    }
    if spec.get("subs"):
        checks["서브에이전트 프레임이 부모 표식과 함께 왔다"] = bool(sub_frames)
        checks["끝까지 간 서브에이전트 수 기대와 일치"] = sub_done == (0 if spec["overflow"] else spec["subs"])
        checks["서브에이전트 점유가 메인 경고로 섞이지 않았다"] = not warn_lines
    else:
        checks["실패한 턴 기대와 일치"] = bool(failed) == spec["overflow"]
    if spec["compact"] is not None and not spec.get("subs"):
        checks["압축 발생 기대와 일치"] = bool(boundaries) == spec["compact"]
        checks["압축 알림이 압축 횟수만큼"] = len(compact_lines) == len(boundaries)
    if spec["knob"]:
        checks["CLI가 본 창이 노브와 같다"] = windows == [spec["knob"]]
    if spec.get("warn"):
        checks["점유 경고가 나갔다"] = bool(warn_lines)
    elif spec["knob"] and not spec["overflow"] and spec["out"] <= 30000 and not spec.get("subs"):
        checks["점유 경고가 나가지 않았다"] = not warn_lines
    return {"name": name, "spec": spec, "cli_version": init.get("claude_code_version"),
            "requests": len(reqs), "over_limit": len(over), "max_ok_request": max(scripted_ok, default=0),
            "sub_requests": sum(1 for r in reqs if r.get("sub")), "sub_done": sub_done,
            "sub_max_ok": max((r["tokens"] for r in reqs if r.get("sub") and r["status"] == 200), default=0),
            "compactions": len(boundaries),
            "compact_meta": [f.get("compact_metadata") or f.get("compactMetadata") for f in boundaries],
            "failed_turns": len(failed), "context_windows": windows,
            "status_lines": played["status"], "error_frames": len(played["errors"]),
            "crashes": played["crashes"], "checks": checks, "ok": all(checks.values())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cli")
    ap.add_argument("--only", help="쉼표로 구분한 시나리오 이름")
    ap.add_argument("--usage-at", choices=("start", "delta"), default="start",
                    help="입력 토큰을 싣는 스트림 이벤트. delta = message_start에는 0을 싣는 게이트웨이 흉내")
    ap.add_argument("--warn-percent", type=int, default=85)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--json")
    ap.add_argument("--dump", help="시나리오별 CLI 프레임 원문을 이 디렉토리에 남긴다")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    names = [n.strip() for n in args.only.split(",")] if args.only else list(SCENARIOS)
    unknown = [n for n in names if n not in SCENARIOS]
    if unknown:
        sys.exit(f"모르는 시나리오: {', '.join(unknown)} (가능: {', '.join(SCENARIOS)})")
    cli = find_cli(args.cli)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"
    tmp = Path(tempfile.mkdtemp(prefix="context-overflow-"))
    out = []
    try:
        for name in names:
            r = scenario(cli, base_url, tmp, name, SCENARIOS[name], args)
            out.append(r)
            s = r["spec"]
            if s.get("subs"):
                print(f"{name}  서브에이전트 {s['subs']}개 × {s['rounds']}회 · 서브 요청 {r['sub_requests']} · "
                      f"서브 최대 성공 요청 {r['sub_max_ok']:,} · 끝까지 간 서브에이전트 {r['sub_done']}")
            print(f"{name}  CLI {r['cli_version'] or '?'} · 한도 {s['limit']:,} · 노브 {s['knob'] or '-'} · 응답 {s['out']:,} × {s['turns']}"
                  f" · 요청 {r['requests']} · 초과 {r['over_limit']} · 최대 성공 요청 {r['max_ok_request']:,}"
                  f" · 압축 {r['compactions']} · 실패 턴 {r['failed_turns']} · 창 {r['context_windows'] or '?'}")
            for meta in r["compact_meta"]:
                print(f"      compact_metadata: {meta}")
            for line in r["status_lines"]:
                print(f"      status_update: {line}")
            for crash in r["crashes"]:
                print(f"      예외: {crash}")
            bad = [k for k, v in r["checks"].items() if not v]
            print(f"      판정: {'PASS' if r['ok'] else 'FAIL — ' + ' · '.join(bad)}")
    finally:
        srv.shutdown()
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
    if args.json:
        Path(args.json).write_text(json.dumps({"cli": cli, "usage_at": args.usage_at, "scenarios": out},
                                              ensure_ascii=False, indent=2), encoding="utf-8")
    ok = all(r["ok"] for r in out)
    print(f"전체 판정: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
