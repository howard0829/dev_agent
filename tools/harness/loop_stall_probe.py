#!/usr/bin/env python3
"""이벤트 루프 정체의 원인 판별 — 서버를 감싸 띄우고 메인 스레드를 표본 추출한다(하네스 전용, 서버 코드 무변경).

`python tools/harness/loop_stall_probe.py <trace.jsonl>`가 표본 스레드를 띄운 뒤 `deepassist.main`을 `__main__`으로 실행한다.
표본 스레드는 `--interval`(기본 10ms)마다 한 줄을 남긴다:
    t       단조 시각(초)
    run_ns  메인 스레드가 CPU에서 돈 누적 시간 — `/proc/self/task/<tid>/schedstat` 첫 칸
    wait_ns 메인 스레드가 **실행 대기열에서 기다린** 누적 시간 — 같은 파일 둘째 칸
    stack   메인 스레드의 맨 위 프레임 몇 개(`파일:함수:줄`)

판별: 정체 구간에서 run_ns가 자라면 **서버 자신의 동기 작업**(스택이 범인)이고, wait_ns가 자라면 **다른 프로세스에 CPU를 빼앗긴 것**(머신 포화)이다.
표본 스레드 자신도 같은 GIL을 쓰므로 메인 스레드가 GIL을 쥔 C 호출 안에 있으면 표본이 비는데, 그 빈 구간 역시 판별 정보다(`gap`).
분석: `python tools/harness/loop_stall_probe.py --analyze <trace.jsonl> --log <server.log>`
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import re
import runpy
import sys
import threading
import time


def _schedstat(tid: int) -> tuple[int, int]:
    with open(f"/proc/self/task/{tid}/schedstat") as f:
        a = f.read().split()
    return int(a[0]), int(a[1])


def _sampler(path: str, interval: float, main_tid: int, main_ident: int) -> None:
    out = open(path, "w", encoding="utf-8", buffering=1)
    out.write(json.dumps({"start_wall": time.time(), "start_mono": time.monotonic()}) + "\n")
    while True:
        time.sleep(interval)
        try:
            run_ns, wait_ns = _schedstat(main_tid)
        except OSError:
            return
        f = sys._current_frames().get(main_ident)
        stack = []
        while f is not None and len(stack) < 8:
            c = f.f_code
            stack.append(f"{os.path.basename(c.co_filename)}:{c.co_name}:{f.f_lineno}")
            f = f.f_back
        out.write(json.dumps({"t": time.monotonic(), "run": run_ns, "wait": wait_ns, "stack": stack}) + "\n")


def _time_spawns(path: str) -> None:
    """`anyio.open_process`(SDK가 CLI를 띄우는 곳) 한 번이 걸린 시간을 한 줄씩 남긴다.

    uvicorn은 uvloop가 있으면 그것으로 돈다 — 그때 생성은 libuv `uv_spawn`(C)이라 Python `subprocess`를 거치지 않는다. `uv_spawn`은
    fork 뒤 자식이 exec할 때까지 **루프 스레드에서** 기다리므로 이 코루틴의 소요 시간이 곧 루프를 막은 시간의 상한이다.
    """
    import anyio
    out = open(path + ".spawn", "w", encoding="utf-8", buffering=1)
    orig = anyio.open_process

    async def timed(command, *a, **kw):
        t0 = time.monotonic()
        try:
            return await orig(command, *a, **kw)
        finally:
            t1 = time.monotonic()
            argv = list(command) if isinstance(command, (list, tuple)) else [str(command)]
            out.write(json.dumps({"t0": t0, "t1": t1, "loop": type(__import__("asyncio").get_running_loop()).__module__,
                                  "argv": [os.path.basename(str(argv[0]))] + [str(x)[:20] for x in argv[1:3]]}) + "\n")

    anyio.open_process = timed


def run_server(path: str, interval: float) -> None:
    main_tid = threading.get_native_id()
    threading.Thread(target=_sampler, args=(path, interval, main_tid, threading.get_ident()), daemon=True).start()
    _time_spawns(path)
    sys.argv = ["deepassist.main"]
    sys.path.insert(0, os.getcwd())
    runpy.run_module("deepassist.main", run_name="__main__", alter_sys=True)


def analyze(path: str, log: str) -> None:
    rows = [json.loads(x) for x in open(path, encoding="utf-8")]
    head, rows = rows[0], rows[1:]
    to_mono = lambda wall: head["start_mono"] + (wall - head["start_wall"])
    pat = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) .*이벤트 루프 정체 ([\d.]+)s")
    for line in open(log, encoding="utf-8", errors="replace"):
        m = pat.match(line)
        if not m:
            continue
        end_wall = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f").timestamp()
        lag = float(m.group(2))
        end, start = to_mono(end_wall), to_mono(end_wall) - lag - 0.5
        win = [r for r in rows if start <= r["t"] <= end]
        if len(win) < 2:
            print(f"정체 {lag:.2f}s — 표본 없음")
            continue
        span = win[-1]["t"] - win[0]["t"]
        run = (win[-1]["run"] - win[0]["run"]) / 1e9
        wait = (win[-1]["wait"] - win[0]["wait"]) / 1e9
        gaps = [b["t"] - a["t"] for a, b in zip(win, win[1:])]
        tops = collections.Counter(" < ".join(r["stack"][:4]) for r in win)
        print(f"정체 {lag:.2f}s · 창 {span:.2f}s 표본 {len(win)}개 · 메인 스레드 CPU {run:.2f}s · 실행 대기 {wait:.2f}s · 표본 간격 최대 {max(gaps) * 1000:.0f}ms")
        for s, n in tops.most_common(8):
            print(f"   {n:>4}× {s}")
        if os.path.exists(path + ".spawn"):
            sp = [json.loads(x) for x in open(path + ".spawn", encoding="utf-8")]
            inwin = [x for x in sp if x["t1"] >= start and x["t0"] <= end]
            durs = sorted(x["t1"] - x["t0"] for x in inwin)
            if durs:
                kinds = collections.Counter(" ".join(x["argv"][1:2]) or "-" for x in inwin)
                print(f"   프로세스 생성 {len(durs)}회 · 루프 스레드를 막은 합 {sum(durs):.2f}s · 1회 중앙 {durs[len(durs) // 2] * 1000:.0f}ms 최대 {durs[-1] * 1000:.0f}ms"
                      f" · 인자별 {dict(kinds)} · 루프 {dict(collections.Counter(x['loop'] for x in inwin))}")
    if os.path.exists(path + ".spawn"):
        sp = [json.loads(x) for x in open(path + ".spawn", encoding="utf-8")]
        durs = sorted(x["t1"] - x["t0"] for x in sp)
        if durs:
            print(f"전체 프로세스 생성 {len(durs)}회 · 1회 중앙 {durs[len(durs) // 2] * 1000:.1f}ms p95 {durs[int(len(durs) * .95)] * 1000:.1f}ms 최대 {durs[-1] * 1000:.0f}ms")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--analyze":
        ap = argparse.ArgumentParser()
        ap.add_argument("--analyze", required=True)
        ap.add_argument("--log", required=True)
        a = ap.parse_args()
        analyze(a.analyze, a.log)
        return
    path = sys.argv[1]
    interval = float(os.environ.get("STALL_PROBE_INTERVAL", "0.01"))
    run_server(path, interval)


if __name__ == "__main__":
    main()
