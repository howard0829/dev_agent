#!/usr/bin/env python3
"""세션 기록 동기화 — 다중 클라 부하 실측(설계 §12 S9 · S11).

실제 FastAPI/uvicorn 서버를 별도 프로세스로 띄우고 **실행 엔진만 가짜로** 바꾼다. 가짜 실행은
CLI처럼 턴 도중 세션 파일에 줄을 덧붙인다. 여러 클라를 동시에 붙여 동기화 조각에 확인응답을
보내게 하고, 다음을 잰다.

- 서버 이벤트 루프 지연: `asyncio.sleep(0.02)`가 늦게 깨어난 정도(p50·p95·최대). 단일 루프에
  모든 세션이 타므로 이것이 곧 "남의 세션"이 겪는 정체다(루트 CLAUDE.md 서버 불변식).
- `to_thread` 대기(S11): 기본 executor를 위임 도구·RAG와 공유한다 — 빈 작업을 넘겨 돌아오기까지.
- 앱 ping 왕복: 별도 탐침 클라가 200ms마다 `ping` → `pong`. 사용자 체감에 가장 가깝다.

같은 부하를 동기화 끔/켬으로 돌려 비교한다(음성 대조). 세션 파일은 임시 디렉토리에만 쓴다.

실행 (리포 루트, fastapi·uvicorn·websockets가 있는 Python)
    python tools/harness/transcript_load.py --clients 8 --turns 3
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


# ─────────────────────────────── 서버 쪽 (자식 프로세스) ───────────────────────────────

def serve(port: int, cfg_dir: str, lines: int, line_bytes: int, turn_seconds: float) -> None:
    sys.path.insert(0, str(ROOT))
    os.environ["DEEPASSIST_REQUIRE_IDENTITY"] = "0"
    from deepassist import config                       # noqa: E402
    from deepassist import main as dmain                # noqa: E402
    from deepassist.protocol import MessageType as MT   # noqa: E402
    from deepassist.ws import handler                   # noqa: E402
    import uvicorn                                      # noqa: E402

    config.CLAUDE_CONFIG_DIR = cfg_dir                  # 사용자 ~/.claude를 건드리지 않는다
    proj = Path(cfg_dir) / "projects" / "-harness"
    proj.mkdir(parents=True, exist_ok=True)
    pad = "x" * max(0, line_bytes - 64)

    class FakeOrchestrator:
        async def run(self, session, prompt):
            sid = session.sdk_session_id or str(uuid.uuid4())
            session.note_sdk_session(sid)
            path = proj / f"{sid}.jsonl"
            step = turn_seconds / max(1, lines)
            for i in range(lines):
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"type": "assistant", "i": i, "pad": pad}) + "\n")
                await asyncio.sleep(step)
            await session.bridge.send(MT.AGENT_COMPLETE, {"response": "ok"})

        async def finish_turn(self, session, stopped=False):
            await session.bridge.send(MT.AGENT_COMPLETE, {"response": ""})

    handler.Orchestrator = FakeOrchestrator
    lag: list[float] = []
    thread_wait: list[float] = []

    async def monitor():
        while True:
            t0 = time.perf_counter()
            await asyncio.sleep(0.02)
            lag.append((time.perf_counter() - t0 - 0.02) * 1000)
            t1 = time.perf_counter()
            await asyncio.to_thread(lambda: None)
            thread_wait.append((time.perf_counter() - t1) * 1000)

    app = dmain.app
    started: list[asyncio.Task] = []

    @app.get("/harness/stats")
    async def stats(reset: int = 0):
        # 앱이 lifespan을 쓰므로 on_event 시작 훅은 불리지 않는다 — 첫 요청에서 표본 수집을 띄운다.
        if not started:
            started.append(asyncio.get_running_loop().create_task(monitor()))
        out = {"lag_ms": _summary(lag), "to_thread_ms": _summary(thread_wait)}
        if reset:
            lag.clear()
            thread_wait.clear()
        return out

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning",
                ws_max_size=config.WS_MAX_SIZE)


def _summary(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    return {"n": len(s), "p50": round(statistics.median(s), 2),
            "p95": round(s[int(len(s) * 0.95) - 1], 2), "max": round(s[-1], 2)}


# ─────────────────────────────── 클라 쪽 ───────────────────────────────

async def client(url: str, turns: int, sync: bool, report: dict) -> None:
    import websockets
    files: dict[tuple, int] = {}
    got = 0
    commits = 0
    async with websockets.connect(url, max_size=None) as ws:
        meta = {"client_os": "linux", **({"transcript": {"sync": 1}} if sync else {})}
        await ws.send(json.dumps({"type": "workspace_metadata", "payload": meta}))
        for t in range(1, turns + 1):
            await ws.send(json.dumps({"type": "user_message",
                                      "payload": {"prompt": f"turn {t}", "client_turn": t}}))
            done = False
            while True:
                msg = json.loads(await ws.recv())
                typ, p = msg["type"], msg.get("payload") or {}
                if typ == "sdk_transcript_append":
                    key = (p["session_id"], p.get("subpath", ""))
                    end = files.get(key, 0)
                    if p["offset"] == end:
                        files[key] = p["next_offset"]
                        got += p["next_offset"] - p["offset"]
                        ack = {"ok": True, "synced_offset": p["next_offset"], "reason": ""}
                    elif p["offset"] < end:
                        ack = {"ok": True, "synced_offset": end, "reason": ""}
                    else:
                        ack = {"ok": False, "synced_offset": end, "reason": "gap"}
                    await ws.send(json.dumps({"type": "sdk_transcript_ack", "payload": {"id": p["id"], **ack}}))
                elif typ == "sdk_transcript_commit":
                    commits += 1
                    if done:
                        break
                elif typ == "agent_complete":
                    done = True
                    if not sync:
                        break
    report.setdefault("bytes", 0)
    report["bytes"] += got
    report.setdefault("commits", 0)
    report["commits"] += commits


async def ping_probe(url: str, stop: asyncio.Event, out: list[float]) -> None:
    import websockets
    async with websockets.connect(url) as ws:
        while not stop.is_set():
            t0 = time.perf_counter()
            await ws.send(json.dumps({"type": "ping", "payload": {}}))
            while True:
                m = json.loads(await ws.recv())
                if m["type"] == "pong":
                    break
            out.append((time.perf_counter() - t0) * 1000)
            await asyncio.sleep(0.2)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def scenario(name: str, env: dict, args) -> dict:
    port = free_port()
    cfg = tempfile.mkdtemp(prefix="dp-load-")
    child_env = {**os.environ, **env, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.Popen(
        [sys.executable, __file__, "--serve", str(port), "--cfg", cfg, "--lines", str(args.lines),
         "--line-bytes", str(args.line_bytes), "--turn-seconds", str(args.turn_seconds)],
        env=child_env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    url = f"ws://127.0.0.1:{port}/ws"
    import urllib.request
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/harness/stats?reset=1", timeout=0.5).read()
            break
        except Exception:
            await asyncio.sleep(0.1)
    stop = asyncio.Event()
    rtt: list[float] = []
    probe = asyncio.create_task(ping_probe(url, stop, rtt))
    report: dict = {}
    t0 = time.perf_counter()
    sync = env.get("DEEPASSIST_TRANSCRIPT_SYNC") == "1"
    await asyncio.gather(*(client(url, args.turns, sync, report) for _ in range(args.clients)))
    elapsed = time.perf_counter() - t0
    stop.set()
    await probe
    stats = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/harness/stats").read())
    proc.terminate()
    _, err = proc.communicate(timeout=10)
    warnings = [l for l in err.splitlines() if "루프" in l and ("정체" in l or "지연" in l)]
    import shutil
    shutil.rmtree(cfg, ignore_errors=True)
    return {"scenario": name, "elapsed_s": round(elapsed, 1), "server": stats,
            "ping_rtt_ms": _summary(rtt), "synced_bytes": report.get("bytes", 0),
            "commits": report.get("commits", 0), "loop_lag_warnings": len(warnings)}


async def main_async(args) -> list[dict]:
    base = {"DEEPASSIST_LOG_LEVEL": "WARNING"}
    plans = [
        ("동기화 끔(기준선)", {**base, "DEEPASSIST_TRANSCRIPT_SYNC": "0"}),
        ("동기화 켬 · 기본(5초 간격)", {**base, "DEEPASSIST_TRANSCRIPT_SYNC": "1",
                                        "DEEPASSIST_TRANSCRIPT_LIVE_INTERVAL": "5"}),
        ("동기화 켬 · 스트레스(0.5초 간격)", {**base, "DEEPASSIST_TRANSCRIPT_SYNC": "1",
                                              "DEEPASSIST_TRANSCRIPT_LIVE_INTERVAL": "0.5"}),
    ]
    out = []
    for name, env in plans:
        print(f"… {name}", flush=True)
        out.append(await scenario(name, env, args))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="세션 기록 동기화 다중 클라 부하 실측")
    ap.add_argument("--serve", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--cfg", help=argparse.SUPPRESS)
    ap.add_argument("--clients", type=int, default=8)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--lines", type=int, default=30, help="턴당 덧붙이는 줄 수")
    ap.add_argument("--line-bytes", type=int, default=32 * 1024, help="줄 하나의 크기")
    ap.add_argument("--turn-seconds", type=float, default=8.0, help="턴 하나의 길이")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.serve:
        serve(args.serve, args.cfg, args.lines, args.line_bytes, args.turn_seconds)
        return 0
    results = asyncio.run(main_async(args))
    text = json.dumps({"params": vars(args), "results": results}, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
