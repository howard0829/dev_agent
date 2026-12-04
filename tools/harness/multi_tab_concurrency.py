#!/usr/bin/env python3
"""다중 탭 동시 접속 실측 — **실제 서버** 한 대 · 실제 SDK/CLI · 가짜 LLM · **실제 확장 코드**(node)를 여러 개 동시에.

설계 docs/design/multi-session-tabs.html §16. `multi_tab_e2e.py`가 확장 하나의 탭 셋을 쟀다면, 이 하네스는 루트 CLAUDE.md
"다중 클라이언트" 불변식을 탭 단위로 잰다 — 여러 사용자가 각자 여러 탭을 **동시에** 열고 돌리고 끊고 다시 띄운다.
구동기 하나(`multi_tab_concurrency_client.js`)가 확장 호스트 하나다.

- C1 연결 폭주 — 사용자 N명이 탭 M개씩 한꺼번에 연다(N×M 연결 + 같은 사번 두 창) → 전부 session_init · 걸린 시간
- C2 동시 턴 — 모든 탭이 동시에 턴(위임 2회 + 텍스트 스트리밍): 자기 답만 · 완료 수 · 오류 없음 · **모든 탭의 SDK 세션이 서로 다르다**
     그 사이 고장 주입: 사용자 0 — 한 탭 중지 · 사용자 1 — 실행 중인 탭을 닫는다 · 사용자 N−1 — 확장 호스트를 강제 종료(SIGKILL)
     → 나머지 사용자 · 탭은 영향 없음, 죽은 쪽의 연결 · CLI는 서버가 회수한다
- C3 같은 사번 · 같은 워크스페이스의 두 창(같은 기록 저장소) — 다른 창이 쓰는 대화는 "다른 창" · 열기 · 지우기 거절 · 닫은 뒤 넘겨받아 같은 SDK 세션으로 잇는다
- C4 재시작 폭주 — 살아 있는 모든 확장 호스트가 동시에 다시 떠서 모든 탭을 한꺼번에 복원 → 탭마다 같은 SDK 세션으로 한 턴 더
- 내내: 별도 탐침 연결의 앱 ping 왕복(유휴 · 부하) · health load · CLI 수 · RSS 최고치
- 끝: 연결 0 · CLI 자식 0 · 서버 로그 판독(Traceback · WARNING)

실행 (리포 루트, 서버 의존성 · node 20+)
    python tools/harness/multi_tab_concurrency.py                      # 사용자 4 × 탭 4 + 두 창(3+3) = 22 연결
    python tools/harness/multi_tab_concurrency.py --users 6 --tabs 5 --turns 2 --json /tmp/conc.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_stability as H  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DRIVER = Path(__file__).resolve().parent / "multi_tab_concurrency_client.js"


class Proc:
    def __init__(self, name: str, argv: list[str], q: queue.Queue):
        self.name = name
        self.p = subprocess.Popen(["node", str(DRIVER), *argv], cwd=str(ROOT / "deepassist-vscode"),
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.err: list[str] = []
        threading.Thread(target=self._read, args=(q,), daemon=True).start()
        threading.Thread(target=lambda: self.err.extend(self.p.stderr), daemon=True).start()

    def _read(self, q: queue.Queue):
        for line in self.p.stdout:
            try:
                q.put((self.name, json.loads(line)))
            except ValueError:
                pass
        q.put((self.name, {"eof": True}))


class Sampler:
    def __init__(self, server: H.Server):
        self.server = server
        self.peak = {"sessions": 0, "turns_active": 0, "cli": 0, "rss": 0.0}
        self.stop = threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self.stop.is_set():
            try:
                load = self.server.health().get("load", {})
                r = self.server.resources()
                self.peak["sessions"] = max(self.peak["sessions"], load.get("sessions", 0))
                self.peak["turns_active"] = max(self.peak["turns_active"], load.get("turns_active", 0))
                self.peak["cli"] = max(self.peak["cli"], r["cli"])
                self.peak["rss"] = max(self.peak["rss"], r["rss_mb"])
            except Exception:
                pass
            time.sleep(0.5)


async def probe_loop(url: str, stop: asyncio.Event, phases: dict, cur: list):
    c = H.Client(url, "H0999", ping_every=0.2)
    await c.connect()
    seen = 0
    while not stop.is_set():
        await asyncio.sleep(0.2)
        new = c.rtts[seen:]
        seen = len(c.rtts)
        phases.setdefault(cur[0], []).extend(new)
    await c.close()


def run(args, server: H.Server, rep: H.Report, work: Path) -> dict:
    sync = work / "sync"
    sync.mkdir(parents=True, exist_ok=True)
    q: queue.Queue = queue.Queue()
    procs: dict[str, Proc] = {}
    users = args.users
    faults = {0: "stop", 1: "close", users - 1: "kill"} if users >= 3 else {}
    for u in range(users):
        name = f"사용자{u}"
        argv = ["--url", server.url, "--work", str(work / f"u{u}"), "--sync", str(sync), "--role", "user",
                "--emp", f"H2{u:03d}", "--name", name, "--index", str(u), "--tabs", str(args.tabs), "--turns", str(args.turns)]
        if faults.get(u):
            argv += ["--fault", faults[u]]
        procs[name] = Proc(name, argv, q)
    store = work / "shared-store"
    for w in ("A", "B"):
        name = f"창{w}"
        procs[name] = Proc(name, ["--url", server.url, "--work", str(work / f"win{w}"), "--store", str(store), "--sync", str(sync),
                                  "--workspace", str(work / "shared-workspace"),
                                  "--role", "win", "--win", w, "--emp", "H3000", "--name", name, "--tabs", str(args.win_tabs),
                                  "--turns", str(args.turns)], q)
    killer = next((f"사용자{u}" for u, f in faults.items() if f == "kill"), None)
    total_tabs = users * args.tabs + 2 * args.win_tabs
    print(f"확장 호스트 {len(procs)}개 동시 기동 — 탭 {total_tabs}개(사용자 {users}×{args.tabs} + 같은 사번 두 창 {args.win_tabs}+{args.win_tabs})"
          f" · 고장: {', '.join(f'사용자{u}={f}' for u, f in faults.items())}", flush=True)
    marks: dict[str, dict[str, dict]] = {n: {} for n in procs}
    done: dict[str, dict] = {}
    eof: set[str] = set()
    killed_at = None
    sids_turns: dict[str, list[str]] = {}
    lat_first: list[float] = []
    lat_done: list[float] = []
    deadline = time.time() + args.timeout
    t_start = time.time()
    go1 = go2 = False
    kill_load = None

    def alive() -> list[str]:
        return [n for n in procs if not (n == killer and killed_at is not None) and n not in done and n not in eof]

    while len(eof) < len(procs) and time.time() < deadline:
        try:
            name, o = q.get(timeout=0.5)
        except queue.Empty:
            name, o = None, None
        if o is not None:
            if "check" in o:
                rep.check("client", o["check"], o["ok"], o.get("detail", ""))
                if not o["ok"]:
                    print(f"  FAIL {o['check']} — {o.get('detail', '')[:300]}", flush=True)
            elif "mark" in o:
                marks[name][o["mark"]] = o
                if o["mark"] == "latency":
                    lat_first.extend(o.get("firstText", []))
                    if not o.get("fault"):
                        lat_done.extend(o.get("done", []))
                if o["mark"] == "turns_done":
                    sids_turns[name] = o.get("sids", [])
                if o["mark"] in ("ready1", "restored"):
                    print(f"  · {name} {o['mark']}: 탭 {o.get('tabs')} · {o.get('ms')}ms", flush=True)
                if o["mark"] == "turns_started" and name == killer and killed_at is None:
                    time.sleep(1.5)
                    kill_load = server.health().get("load", {})
                    procs[name].p.send_signal(signal.SIGKILL)
                    killed_at = time.time()
                    print(f"  · {name} 확장 호스트 강제 종료(SIGKILL) — 직전 load {json.dumps(kill_load)}", flush=True)
            elif o.get("done"):
                done[name] = o
                if o.get("logs"):
                    print(f"  {name} 로그(끝):\n    " + "\n    ".join(o["logs"]), flush=True)
            elif o.get("eof"):
                eof.add(name)
        if not go1 and all("ready1" in marks[n] for n in procs):
            rep.check("C1", f"연결 폭주 — 탭 {total_tabs}개 전부 session_init", True,
                      f"{time.time() - t_start:.1f}s · 가장 늦은 창 {max(marks[n]['ready1']['ms'] for n in procs)}ms")
            phase[0] = "load"
            (sync / "go1").write_text("1")
            go1 = True
            print("  → go1: 모든 탭 동시 턴", flush=True)
        if go1 and not go2 and alive() and all("ready2" in marks[n] for n in alive()):
            phase[0] = "restart"
            (sync / "go2").write_text("1")
            go2 = True
            print("  → go2: 재시작 폭주", flush=True)
    for n, p in procs.items():
        if p.p.poll() is None:
            p.p.kill()
    for n in procs:
        if n == killer:
            continue
        if n not in done:
            rep.check("client", f"{n} 구동기가 끝까지 돌았다", False, "".join(procs[n].err)[-1500:])
        elif "beacon" in done[n]:
            rep.check("C3", f"{n} 창 간 잠금의 생존 표지가 열려 있었다", bool(done[n]["beacon"]),
                      "작업 경로가 길면(소켓 경로 100바이트 초과) 표지 없이 돈다 — --keep을 짧게")
    rep.check("C1", "연결 폭주 — 관문 1 통과", go1, json.dumps({n: list(m) for n, m in marks.items()}, ensure_ascii=False))
    rep.check("C4", "재시작 폭주 — 관문 2 통과", go2)
    if lat_first:
        q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(len(xs) * p))] / 1000
        rep.check("latency", f"첫 동시 턴 — 보낸 뒤 첫 글자(탭 {len(lat_first)}개, 정보)", True,
                  f"p50 {q(lat_first, .5):.2f}s p95 {q(lat_first, .95):.2f}s 최대 {max(lat_first) / 1000:.2f}s"
                  + (f" · 완료(고장 없는 확장 호스트) p50 {q(lat_done, .5):.2f}s p95 {q(lat_done, .95):.2f}s 최대 {max(lat_done) / 1000:.2f}s" if lat_done else ""),
                  {"first_text_ms": lat_first, "done_ms": lat_done})
    all_sids = [s for n, ss in sids_turns.items() for s in ss if n != killer]
    rep.check("C2", f"모든 확장 호스트 · 탭의 SDK 세션이 서로 다르다({len(all_sids)}개)", len(all_sids) == len(set(all_sids)) and all(all_sids),
              f"{len(all_sids)} / 고유 {len(set(all_sids))}")
    return {"killer": killer, "killed_at": killed_at, "kill_load": kill_load, "total_tabs": total_tabs}


phase = ["idle"]


async def main_async(args) -> int:
    home = Path(tempfile.mkdtemp(prefix="da-conc-"))
    work = Path(args.keep) if args.keep else Path(tempfile.mkdtemp(prefix="da-conc-cli-"))
    work.mkdir(parents=True, exist_ok=True)
    llm = H.FakeLLM()
    entry = [str(Path(__file__).resolve().parent / "loop_stall_probe.py"), str(Path(args.stall_trace).resolve())] if args.stall_trace else None
    server = H.Server(llm.port, home, 8.0, entry=entry, extra_env=dict(kv.split("=", 1) for kv in args.server_env))
    tracer = None
    if args.strace:
        tracer = subprocess.Popen(["strace", "-p", str(server.proc.pid), "-tt", "-T", "-o", str(Path(args.strace).resolve())],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1.0)
    rep = H.Report()
    rtts: dict[str, list[float]] = {}
    stop = asyncio.Event()
    sampler = Sampler(server)
    try:
        h = server.health()
        res0 = server.resources()
        print(f"서버 기동: v{h.get('version')} · sdk {h.get('sdk_version')} · RSS {res0['rss_mb']}MB", flush=True)
        probe = asyncio.create_task(probe_loop(server.url, stop, rtts, phase))
        await asyncio.sleep(2.0)
        info = await asyncio.to_thread(run, args, server, rep, work)
        phase[0] = "after"
        if info["killer"]:
            t0 = time.time()
            ok = False
            while time.time() - t0 < 60:
                load = server.health().get("load", {})
                if load.get("sessions") == 1 and not server.cli_children():
                    ok = True
                    break
                await asyncio.sleep(0.5)
            rep.check("C2", f"강제 종료한 확장 호스트({info['killer']})의 연결 · CLI를 서버가 회수했다", ok,
                      f"종료 직전 load {json.dumps(info['kill_load'])} · 끝난 뒤 load {json.dumps(server.health().get('load', {}))}")
        stop.set()
        await probe
        sampler.stop.set()
        for ph in ("idle", "load", "restart"):
            r = rtts.get(ph, [])
            if not r:
                rep.check("ping", f"{ph} 구간 ping 표본", False, "표본 없음")
                continue
            limit = 0.25 if ph != "idle" else 0.05
            rep.check("ping", f"{ph} 구간 앱 ping 왕복 p95 < {int(limit * 1000)}ms", H.pct(r, .95) < limit,
                      f"n={len(r)} p50 {H.pct(r, .5) * 1000:.0f}ms p95 {H.pct(r, .95) * 1000:.0f}ms 최대 {max(r) * 1000:.0f}ms")
        p = sampler.peak
        rep.check("load", f"최고치 — 동시 연결 ≥ 탭 수({info['total_tabs']})", p["sessions"] >= info["total_tabs"],
                  f"연결 최고 {p['sessions']}(탐침 포함) · 동시 턴 최고 {p['turns_active']} · CLI 최고 {p['cli']} · RSS 최고 {p['rss']}MB(기동 {res0['rss_mb']}MB)")
        s = await H.settle(server, 60)
        H.check_settled(rep, "end", s)
    finally:
        stop.set()
        sampler.stop.set()
        log = server.log_text()
        if tracer is not None:
            tracer.terminate()
            tracer.wait(timeout=10)
        server.stop()
        llm.close()
        if args.keep:
            (work / "server.log").write_text(log, encoding="utf-8")
    print("\n== log: 서버 로그 판독")
    H.scan_log(rep, log)
    fails = [r for r in rep.rows if not r["ok"]]
    for r in rep.rows:
        if r["scenario"] != "client":
            print(f"  {'PASS' if r['ok'] else 'FAIL'} [{r['scenario']}] {r['check']} — {r['detail'][:300]}")
    print(f"\n결과: {len(rep.rows) - len(fails)}/{len(rep.rows)} PASS" + (f" · FAIL {len(fails)}" if fails else ""))
    if args.json:
        Path(args.json).write_text(json.dumps(rep.rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(home, ignore_errors=True)
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--users", type=int, default=4)
    ap.add_argument("--tabs", type=int, default=4)
    ap.add_argument("--win-tabs", type=int, default=3)
    ap.add_argument("--turns", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=1200)
    ap.add_argument("--keep", help="작업 폴더(구동기 저장소 · 서버 로그)를 이 경로에 남긴다")
    ap.add_argument("--json")
    ap.add_argument("--server-env", action="append", default=[], metavar="K=V", help="서버 프로세스 환경에 더한다(실험용)")
    ap.add_argument("--strace", help="서버 **메인 스레드**의 시스템 호출을 이 파일에 시각 · 소요 시간과 함께 남긴다(strace -p, -f 없음 — 정체 원인 판별)")
    ap.add_argument("--stall-trace", help="서버를 loop_stall_probe.py로 감싸 메인 스레드 표본을 이 파일에 남긴다(정체 원인 판별)")
    args = ap.parse_args()
    if args.win_tabs < 2:
        ap.error("--win-tabs는 2 이상 — 창 A가 탭 하나를 닫아 넘겨주는데, 세션이 하나뿐이면 탭을 닫아도 끝내지 않는다(설계 §05 \"세션 둘 이상\")")
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
