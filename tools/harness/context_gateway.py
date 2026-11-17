#!/usr/bin/env python3
"""컨텍스트 창 노브 · 압축 알림 · 점유 안내 · 초과 문구 변환 — 전 구간 실측.

    가짜 클라 ──WS──▶ 실제 DeepAssist 서버 ──▶ 실제 SDK · CLI ──▶ 실제 LiteLLM proxy ──▶ 가짜 vLLM(OpenAI 호환)

설계: `docs/design/context-window.html` §12(P3). `context_overflow.py`는 CLI에 가짜 Anthropic API를 직접 붙여 CLI의
동작을 재고, 이 하네스는 그 사이에 **실제 LiteLLM**을 끼워 운영과 같은 경로를 잰다 — usage가 게이트웨이를 지나 서버까지
오는가(점유 안내의 입력), LiteLLM이 감싼 초과 오류에 CLI가 어떻게 반응하는가, 콜백(`tools/litellm/ptl_hook.py`)을 걸면
회복하는가. LiteLLM 버전을 올리거나 모델 접두사를 바꾸면 다시 돌린다.

무엇을 재나 (서빙 한도 262,144 · 서버 노브 262,144 · 점유 안내 기준은 서버 기본값)
    G1  콜백 없음 · 턴당 응답 30k × 10     꾸준히 자라는 대화 — 압축 알림과 점유 안내가 채팅으로 오고 오류가 없다
    G2  콜백 없음 · 턴당 응답 150k × 4     **음성 대조** — 큰 내용이 한 번에 들어와 초과 400, 오류 카드로 끝난다
    G3  콜백 있음 · 턴당 응답 150k × 4     같은 조건에서 CLI가 요약하고 재시도해 오류 없이 끝난다

    시나리오마다 연결 유지 · 서버 프로세스 생존 · `agent_complete` 턴당 1회를 함께 본다. 끝에 서버 로그의 Traceback과
    `/api/health`의 `context_window`를 확인한다.

무엇을 재지 않나
    - 가짜 vLLM의 토큰 수는 글자 수 ÷ 4다. 실제 토크나이저와의 차이는 운영 실측(설계 §12 P2)으로 잰다.
    - LiteLLM 모델 접두사는 `hosted_vllm/`(chat completions 경로) 하나다. 다른 접두사는 `--prefix`로 바꿔 돌린다
      (가짜 vLLM은 chat completions만 말한다 — responses 경로를 타는 접두사는 여기서 돌지 않는다).
    - 실제 VSCode 화면은 보지 않는다. 가짜 클라가 받은 `status_update` 프레임까지다.

실행 (리포 루트. 서버용 Python에 fastapi·uvicorn·websockets·claude-agent-sdk·psutil, LiteLLM은 따로 설치돼 있어도 된다)
    python tools/harness/context_gateway.py --litellm /path/to/venv/bin/litellm
    python tools/harness/context_gateway.py --litellm litellm --only G1 --keep-log /tmp/ctx

격리 원칙
- LLM 요청은 밖으로 나가지 않는다. LiteLLM의 업스트림은 프로세스 안의 가짜 vLLM 하나다. LiteLLM은 master key 없이는
  뜨지 않으므로(1.109) 하네스용 키를 설정 파일과 서버 env(`DEEPASSIST_LITELLM_KEY`)에 같은 값으로 준다.
- 서버는 `server_stability.Server` 그대로다(HOME을 임시 디렉토리로, `.env`는 읽지 않는다). 노브는 서버 env로만 준다.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_stability as ss  # noqa: E402

LIMIT = 262144
PROXY_KEY = "sk-harness-0f3a9c5e7b1d4a6282c4e6f8a0b1c3d5"
_MARK = re.compile(r"\[\[C out=(\d+)\]\]")
VLLM_TEXT = ("This model's maximum context length is {limit} tokens. However, you requested {out} output tokens "
             "and your prompt contains at least {n} input tokens, for a total of at least {total} tokens. "
             "Please reduce the length of the input prompt or the number of requested output tokens.")
SCENARIOS = {
    "G1": dict(hook=False, out=30000, turns=10, errors=False, compact=True, warn=True),
    "G2": dict(hook=False, out=150000, turns=4, errors=True, compact=None, warn=None),
    "G3": dict(hook=True, out=150000, turns=4, errors=False, compact=True, warn=None),
}


def _text(msg: dict) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text")


class FakeVllm(BaseHTTPRequestHandler):
    """OpenAI 호환 chat completions. 토큰을 세고 서빙 한도를 넘으면 vLLM 원문으로 400을 낸다."""
    protocol_version = "HTTP/1.0"
    requests: list[dict] = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        self._json(200, {"object": "list", "data": [{"id": "glm", "object": "model", "max_model_len": LIMIT}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
        if "chat/completions" not in self.path:
            return self._json(404, {"error": {"message": f"harness: {self.path}는 지원하지 않는다", "code": 404}})
        msgs = body.get("messages") or []
        n = len(json.dumps({"messages": msgs, "tools": body.get("tools")}, ensure_ascii=False)) // 4
        last = msgs[-1] if msgs else {}
        found = _MARK.findall(_text(last)) if last.get("role") == "user" else []
        out = int(found[-1]) if found else 0
        record = {"tokens": n, "scripted": bool(out), "status": 200}
        type(self).requests.append(record)
        if n > LIMIT:
            record["status"] = 400
            max_out = int(body.get("max_tokens") or body.get("max_completion_tokens") or 0)
            message = VLLM_TEXT.format(limit=LIMIT, n=n, out=max_out, total=n + max_out)
            return self._json(400, {"error": {"message": message, "type": "BadRequestError", "param": None, "code": 400}})
        reply = ("가" * 4 * out) if out else "지금까지의 대화를 요약한다. 사용자는 긴 응답을 여러 번 요청했다."
        usage = {"prompt_tokens": n, "completion_tokens": max(1, out), "total_tokens": n + max(1, out)}
        base = {"id": f"chatcmpl-{len(type(self).requests)}", "created": int(time.time()), "model": body.get("model")}
        if not body.get("stream"):
            return self._json(200, {**base, "object": "chat.completion", "usage": usage, "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": reply}}]})
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        chunk = {**base, "object": "chat.completion.chunk"}
        step = 20000
        try:
            self._sse({**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                                             "finish_reason": None}]})
            for i in range(0, len(reply), step):
                self._sse({**chunk, "choices": [{"index": 0, "delta": {"content": reply[i:i + step]},
                                                 "finish_reason": None}]})
            self._sse({**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            self._sse({**chunk, "choices": [], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _sse(self, obj: dict):
        self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode())

    def _json(self, status: int, obj: dict):
        raw = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Gateway:
    """실제 LiteLLM proxy 하나. `hook=True`면 초과 문구 변환 콜백을 건다."""

    def __init__(self, litellm_bin: str, vllm_port: int, work: Path, hook: bool, prefix: str):
        self.port = _free_port()
        self.dir = work / ("litellm-hook" if hook else "litellm-plain")
        self.dir.mkdir(parents=True)
        models = "".join(
            f"  - model_name: {name}\n    litellm_params:\n      model: {prefix}/glm\n"
            f"      api_base: http://127.0.0.1:{vllm_port}/v1\n      api_key: none\n"
            for name in (ss.MODEL, "GLM-5.3"))
        settings = "litellm_settings:\n  drop_params: true\n"
        if hook:
            shutil.copy(ss.ROOT / "tools" / "litellm" / "ptl_hook.py", self.dir / "ptl_hook.py")
            settings += "  callbacks: ptl_hook.proxy_handler_instance\n"
        general = f"general_settings:\n  master_key: {PROXY_KEY}\n"
        (self.dir / "config.yaml").write_text(f"{general}model_list:\n{models}{settings}", encoding="utf-8")
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("ANTHROPIC_", "OPENAI_", "LITELLM_"))
               and k.lower() not in ("http_proxy", "https_proxy", "all_proxy")}
        env.update({"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"})
        self.log = open(self.dir / "proxy.log", "w", encoding="utf-8")
        self.proc = subprocess.Popen([litellm_bin, "--config", "config.yaml", "--port", str(self.port)],
                                     cwd=str(self.dir), env=env, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.time() + 120
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"LiteLLM이 바로 끝났다 — {self.dir / 'proxy.log'}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health/liveliness", timeout=3):
                    return
            except OSError:
                time.sleep(0.5)
        raise RuntimeError(f"LiteLLM 기동 실패 — {self.dir / 'proxy.log'}")

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def _litellm_version(litellm_bin: str) -> str:
    python = Path(litellm_bin).resolve().parent / "python"
    try:
        out = subprocess.run([str(python) if python.exists() else sys.executable, "-c",
                              "import importlib.metadata as m; print(m.version('litellm'))"],
                             capture_output=True, text=True, timeout=60)
        return out.stdout.strip() or "?"
    except Exception:  # noqa: BLE001 — 버전은 보고용일 뿐이다
        return "?"


async def run_scenario(name: str, spec: dict, server: ss.Server, rep: ss.Report, timeout: float) -> dict:
    print(f"\n== {name}: 콜백 {'있음' if spec['hook'] else '없음'} · 응답 {spec['out']:,} × {spec['turns']}", flush=True)
    FakeVllm.requests = []
    c = ss.Client(server.url, f"G{name}", ping_every=1.0)
    await c.connect()
    done = 0
    for i in range(spec["turns"]):
        before = len(c.completes)
        await c.start_turn(f"id={name}{i}", prompt=f"{i + 1}번째 요청이다. 길게 답하라. [[C out={spec['out']}]]")
        deadline = time.monotonic() + timeout
        while len(c.completes) == before and time.monotonic() < deadline and c.closed_code is None:
            c._done.clear()
            if len(c.completes) != before:
                break
            await c.wait_complete(max(0.05, deadline - time.monotonic()))
        if len(c.completes) == before:
            break
        done += 1
    await asyncio.sleep(0.5)
    statuses = [m for _, m in c.statuses]
    compact = [m for m in statuses if "요약했습니다" in m]
    warn = [m for m in statuses if "컨텍스트 사용량" in m]
    codes = [e.get("code") for e in c.errors]
    over = [r for r in FakeVllm.requests if r["status"] == 400]
    ok_max = max((r["tokens"] for r in FakeVllm.requests if r["status"] == 200), default=0)
    detail = (f"턴 {done}/{spec['turns']} · 요청 {len(FakeVllm.requests)} · 초과 {len(over)} · 최대 성공 요청 {ok_max:,} · "
              f"압축 알림 {len(compact)} · 점유 안내 {len(warn)} · 오류 {codes}")
    rep.check(name, "모든 턴이 agent_complete로 끝났다 · 연결 유지 · 서버 생존",
              done == spec["turns"] and len(c.completes) == spec["turns"] and c.closed_code is None
              and server.proc.poll() is None, f"{detail} · close={c.closed_code}")
    if spec["errors"]:
        rep.check(name, "초과가 오류 카드로 끝났다(llm_context_length_exceeded)",
                  bool(over) and "llm_context_length_exceeded" in codes, str(codes))
    else:
        rep.check(name, "오류 카드 없음", not codes, str(codes))
    if spec["compact"]:
        rep.check(name, "압축 알림이 채팅으로 왔다", bool(compact), compact[0][:90] if compact else "0줄")
    if spec["warn"]:
        rep.check(name, "점유 안내가 채팅으로 왔다", bool(warn), warn[0][:90] if warn else "0줄")
    if spec["hook"]:
        rep.check(name, "초과 뒤 회복했다(초과 요청이 있었고 턴은 성공)", bool(over) and not codes, f"초과 {len(over)}")
    for line in (compact + warn)[:6]:
        print(f"      status_update: {line[:150]}")
    await c.close()
    return {"name": name, "detail": detail, "statuses": statuses, "errors": c.errors}


async def main_async(args) -> int:
    names = args.only or list(SCENARIOS)
    work = Path(tempfile.mkdtemp(prefix="da-ctx-gw-"))
    ss.ThreadingHTTPServer.daemon_threads = True
    vllm = ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm)
    threading.Thread(target=vllm.serve_forever, daemon=True).start()
    extra = {"VLLM_MAX_CONTEXT_TOKENS": str(LIMIT), "DEEPASSIST_LITELLM_KEY": PROXY_KEY}
    extra.update(dict(kv.partition("=")[::2] for kv in args.env))
    popen = ss.subprocess.Popen

    def with_env(cmd, *pa, **pk):
        if "deepassist.main" in cmd:
            pk["env"] = {**(pk.get("env") or {}), **extra}
        return popen(cmd, *pa, **pk)
    ss.subprocess.Popen = with_env
    rep = ss.Report()
    logs: list[str] = []
    out = []
    shown = {k: v for k, v in extra.items() if k != "DEEPASSIST_LITELLM_KEY"}
    print(f"LiteLLM {_litellm_version(args.litellm)} · 접두사 {args.prefix} · 서빙 한도 {LIMIT:,} · 서버 노브 {shown}")
    try:
        for hook in (False, True):
            group = [n for n in names if SCENARIOS[n]["hook"] == hook]
            if not group:
                continue
            gateway = Gateway(args.litellm, vllm.server_address[1], work, hook, args.prefix)
            home = work / ("home-hook" if hook else "home-plain")
            home.mkdir()
            server = ss.Server(gateway.port, home, 30.0)
            try:
                health = server.health()
                window = (health.get("context_window") or {}).get("providers", {}).get("vLLM", {})
                rep.check("health", f"/api/health가 창과 출처를 보인다(콜백 {'있음' if hook else '없음'})",
                          window.get("tokens") == int(extra["VLLM_MAX_CONTEXT_TOKENS"]) and window.get("source") == "env",
                          json.dumps(health.get("context_window"), ensure_ascii=False))
                for name in group:
                    out.append(await run_scenario(name, SCENARIOS[name], server, rep, args.timeout))
            finally:
                logs.append(server.log_text())
                server.stop()
                gateway.stop()
                if args.keep_log:
                    Path(args.keep_log).mkdir(parents=True, exist_ok=True)
                    tag = "hook" if hook else "plain"
                    shutil.copy(home / "server.log", Path(args.keep_log) / f"server-{tag}.log")
                    shutil.copy(gateway.dir / "proxy.log", Path(args.keep_log) / f"litellm-{tag}.log")
    finally:
        vllm.shutdown()
    text = "\n".join(logs)
    bad = [ln for ln in text.splitlines() if "Traceback" in ln or "exception was never retrieved" in ln]
    rep.check("log", "서버 로그에 Traceback·미회수 예외 없음", not bad, f"{len(bad)}줄", bad[:20])
    started = [ln for ln in text.splitlines() if "query 시작" in ln]
    rep.check("log", "\"query 시작\" 로그가 주입한 창을 보인다",
              bool(started) and all(f"'context_window': {extra['VLLM_MAX_CONTEXT_TOKENS']}" in ln for ln in started),
              started[0][-160:] if started else "0줄")
    summaries = [ln for ln in text.splitlines() if "턴 종료 요약" in ln and "컨텍스트 최대" in ln]
    rep.check("log", "턴 요약에 요청 단위 점유가 찍힌다", bool(summaries), summaries[-1][-150:] if summaries else "0줄")
    fails = [r for r in rep.rows if not r["ok"]]
    print(f"\n결과: {len(rep.rows) - len(fails)}/{len(rep.rows)} PASS" + (f" · FAIL {len(fails)}" if fails else ""))
    if args.json:
        Path(args.json).write_text(json.dumps({"rows": rep.rows, "scenarios": out}, ensure_ascii=False, indent=1,
                                              default=str), encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--litellm", default="litellm", help="LiteLLM 실행 파일(다른 venv의 것이어도 된다)")
    ap.add_argument("--prefix", default="hosted_vllm", help="LiteLLM 모델 접두사")
    ap.add_argument("--only", nargs="*", choices=list(SCENARIOS))
    ap.add_argument("--env", action="append", default=[], help="서버 env 추가/덮어쓰기 KEY=VALUE (여러 번)")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--json")
    ap.add_argument("--keep-log")
    args = ap.parse_args()
    if not shutil.which(args.litellm) and not Path(args.litellm).exists():
        sys.exit(f"LiteLLM 실행 파일을 찾지 못했다: {args.litellm} — --litellm으로 경로를 줄 것")
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
