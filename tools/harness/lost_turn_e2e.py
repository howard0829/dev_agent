#!/usr/bin/env python3
"""잃은 턴("생각하는 중"에서 멈춤) 종단 실측 — 실제 서버 · 실제 SDK/CLI · 실제 WSClient/ChatController · 실제 Chromium의 실제 webview.

    webview(실제 index.html · main.js · marked · DOMPurify — Chromium) ⇄ ChatController ⇄ WSClient(실제 ws)
        ──WS──▶ 손실 주입 프록시(메시지 삭제 · 좀비 연결 · pong 위조 · 필드 제거) ──WS──▶ 실제 DeepAssist 서버 ──▶ SDK · CLI ──▶ 가짜 LLM

경위: memory/trouble_shootings/vscode-client.md 2026-11-27 두 항목. VSCode 자체와 extension.ts는 없다 — extension.ts의 배선 중
이 검증에 걸린 줄(서버 프레임 → 컨트롤러 · agent_complete 후속 · 연결선 셋)을 `lost_turn_e2e_client.js`가 그대로 재현한다
(배선의 존재 자체는 `deepassist-vscode/test/lost-turn-e2e.test.js`가 소스로 고정). 서버 로그 레벨은 운영 기본 WARNING이다 —
증거는 그 레벨에서 보이는 줄로만 댄다.

시나리오 (음성 대조가 있는 것은 "수정 전 동작"을 같은 스택에서 먼저 재현한다)
    s0   기준선 — 도구 왕복이 있는 정상 턴
    s1   재발 — 보낸 메시지를 프록시가 삭제, 사용자 무조작 · 음성 대조(복구 장치 끔 → 50초 멈춤 · 중지 무효) · 수정 후 ≤ 22초에 풀림
    s2   1.3.1 경로 — 같은 유실 + 추가 지시 → not_running → 닫고 다음 메시지로 · 서버 WARNING 진단
    s3   webview 예외 — 실제 Chromium · 음성 대조(1.3.0의 main.js, `git show 296b092:…`)
    s4   서버 재시작 — 메시지와 겹친 SIGKILL · 좀비 연결(생존 판정 45초 + 재연결)
    s5   오탐 스트레스 — 동시 다중 클라 · ping 40ms 주기 · turn_lost 0 · 판정 입력 수
    s5c  스트레스의 판별력(양성 대조) — 프록시가 pong을 위조하면 turn_lost가 실제로 난다
    s6   `.env.sample`의 DEEPASSIST_SKILLS_DIR 값 그대로 실제 서버 기동(폴더 없음 · 있음)
    s7   버전 조합 — 구 서버(pong에 turn_running 없음) · 구 클라(ping에 seq 없음)

실행 (리포 루트 · 서버 의존성 · node 20+ · deepassist-vscode/node_modules · playwright(chromium))
    python tools/harness/lost_turn_e2e.py                     # 전체(약 10분)
    python tools/harness/lost_turn_e2e.py --only s1,s5 --n 8 --turns 50
"""
from __future__ import annotations
import argparse, json, os, queue, re, shutil, signal, subprocess, sys, tempfile, threading, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SCR = Path(tempfile.mkdtemp(prefix="lost-turn-e2e-"))
sys.path.insert(0, str(ROOT / "tools" / "harness"))
import server_stability as ss  # noqa: E402

LOG_LEVEL = {"v": "WARNING"}      # 운영 기본 — 증거는 이 레벨에서 보이는 줄로만 댄다
EXTRA_ENV: dict = {}
_orig_popen = subprocess.Popen


def _popen(cmd, **kw):
    if kw.get("env") is not None and isinstance(cmd, list) and "deepassist.main" in " ".join(map(str, cmd)):
        env = dict(kw["env"]); env["DEEPASSIST_LOG_LEVEL"] = LOG_LEVEL["v"]; env.update(EXTRA_ENV); kw["env"] = env
    return _orig_popen(cmd, **kw)


ss.subprocess.Popen = _popen
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)
    return bool(ok)


class Node:
    def __init__(self, upstream: str, n: int = 1, main_override: str | None = None):
        self.q: queue.Queue = queue.Queue()
        self.err = open(SCR / f"node-{int(time.time()*1000)%100000}.err", "w")
        self.p = _orig_popen(["node", str(HERE / "lost_turn_e2e_client.js"), json.dumps({"ext": str(ROOT / "deepassist-vscode"), "upstream": upstream, "mainOverride": main_override,
                              "workspace": str(ROOT), "model": ss.MODEL})], cwd=str(ROOT), stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=self.err, text=True, bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()
        self.n = 0
        self.wait(0, 30)
        r = self.call("init", n=n, timeout=120)
        self.proxy_port = r["proxyPort"]

    def _read(self):
        for line in self.p.stdout:
            try: self.q.put(json.loads(line))
            except ValueError: pass

    def wait(self, id_, timeout):
        end = time.time() + timeout
        while time.time() < end:
            try:
                m = self.q.get(timeout=0.2)
            except queue.Empty:
                if self.p.poll() is not None: raise RuntimeError("node 하네스가 죽었다")
                continue
            if m.get("id") == id_: return m
        raise TimeoutError(f"node 응답 없음 id={id_}")

    def call(self, cmd, timeout=60, **kw):
        self.n += 1
        self.p.stdin.write(json.dumps({"id": self.n, "cmd": cmd, **kw}) + "\n"); self.p.stdin.flush()
        r = self.wait(self.n, timeout)
        if not r.get("ok"): raise RuntimeError(f"{cmd} 실패: {r.get('error')}")
        return r

    def state(self, s=0): return self.call("state", s=s)
    def close(self):
        try: self.call("quit", timeout=10)
        except Exception: pass
        try: self.p.kill()
        except Exception: pass


def is_idle(st): return st["web"]["sendLabel"] == "전송" and not st["web"]["stopActive"]
def is_running(st): return st["web"]["sendLabel"] == "추가 지시" and st["web"]["stopActive"]


def wait_for(node, pred, timeout, s=0, every=0.4):
    t0 = time.time(); last = None
    while time.time() - t0 < timeout:
        last = node.state(s)
        if pred(last): return True, time.time() - t0, last
        time.sleep(every)
    return False, time.time() - t0, last


def log_text(server) -> str: return server.log_text()
def count(server, needle) -> int: return sum(1 for l in log_text(server).splitlines() if needle in l)
def turns_total(server) -> int: return server.health()["load"]["turns_total"]
def new_server(llm, tag): return ss.Server(llm.port, Path(tempfile.mkdtemp(prefix=f"e2e-{tag}-")), tool_timeout=30)


class Env:
    def __init__(self, tag, n=1, main_override=None):
        self.llm = ss.FakeLLM()
        self.server = new_server(self.llm, tag)
        self.node = Node(self.server.url, n, main_override)
        for i in range(n): self.node.call("connect", s=i, timeout=60)
    def close(self):
        self.node.close()
        try: self.server.stop()
        except Exception: pass


# ───────────────────────── 시나리오 ─────────────────────────
def s0_baseline():
    print("\n[S0] 기준선 — 정상 턴이 실제 스택에서 그대로 돈다(도구 왕복 포함)")
    e = Env("s0")
    try:
        e.node.call("say", text="안녕 [[T tools=2 chunks=3 delay=0.3]]")
        ok, dt, st = wait_for(e.node, lambda s: s["completes"] == 1 and is_idle(s), 90)
        check("S0 턴이 끝나고 입력·중지가 정상 상태", ok, f"{dt:.1f}s")
        w = st["web"]
        check("S0 답변 렌더 + 턴 끝 줄 '완료'", bool(w["lastAgent"]) and w["turnEnds"] == ["done"], f"lastAgent={w['lastAgent'][:30]!r} ends={w['turnEnds']}")
        check("S0 오류 카드·JS 예외 없음", not w["errorCards"] and not st["jsErrors"], f"cards={w['errorCards']} js={st['jsErrors']}")
        check("S0 서버가 턴을 받았다 — 접속 로그 '턴 수신' 1줄(WARNING 레벨)", count(e.server, "턴 수신") == 1 and turns_total(e.server) == 1)
        d = e.node.call("proxy")
        check("S0 정상 경로에 turn_lost 오류 카드 없음", not any("turn_lost" in c for c in w["errorCards"]), f"c2s={d['c2s']}")
    finally:
        e.close()


def s1_lost_message():
    print("\n[S1] 재발 시나리오 — 보낸 메시지가 서버에 닿지 않았다(프록시가 삭제), 사용자는 아무것도 하지 않는다")
    for control in (True, False):
        label = "음성 대조(복구 장치 끔 = 수정 전 동작)" if control else "수정 후(실제 15초 주기 ping)"
        print(f"  ── {label}")
        e = Env("s1c" if control else "s1")
        try:
            if control: e.node.call("healOff")
            e.node.call("proxy", dropNext={"user_message": 1})
            t0 = time.time()
            e.node.call("say", text="hi [[T tools=0 chunks=2]]")
            time.sleep(1.0)
            st = e.node.state()
            check(f"S1{'c' if control else ''} 사용자가 본 상태 = 실행 중('생각하는 중')", is_running(st), f"label={st['web']['sendLabel']}")
            if control:
                ok, dt, st = wait_for(e.node, lambda s: not is_running(s), 50)
                check("S1c 복구 장치가 없으면 50초가 지나도 그대로 멈춰 있다(결함 재현)", not ok and is_running(st), f"{dt:.0f}s 경과")
                e.node.call("stop"); time.sleep(1.5)
                st = e.node.state()
                check("S1c 중지 버튼도 효과가 없다(서버는 유휴라 no-op) — 막다른 길 재현", is_running(st))
                check("S1c 서버는 그 메시지를 받은 적이 없다('턴 수신' 0 · turns_total 0)", count(e.server, "턴 수신") == 0 and turns_total(e.server) == 0)
            else:
                ok, dt, st = wait_for(e.node, lambda s: is_idle(s), 45)
                check("S1 사용자 조작 없이 화면이 풀린다", ok, f"{dt + 1:.1f}s (ping 주기 15s + 생존 판정 틱 5s 이내여야 한다)")
                check("S1 풀리는 데 걸린 시간 ≤ 22초", ok and dt + 1 <= 22, f"{dt + 1:.1f}s")
                w = st["web"]
                card = " ".join(w["errorCards"])
                check("S1 오류 카드 turn_lost + 원문 'hi' 표시", "turn_lost" in card and "hi" in card, card[:120])
                check("S1 턴 끝 줄이 '오류'로 남는다(정상 완료처럼 보이지 않는다)", w["turnEnds"] == ["error"], str(w["turnEnds"]))
                lg = e.node.call("logs")["logs"]
                check("S1 확장 로그에 판별 줄", any("pong turn_running=false" in l and "완료 통지(agent_complete)를 받지 못한 것이다" in l for l in lg), f"{len(lg)}줄")
                check("S1 서버는 그 메시지를 받은 적이 없다(접속 로그 '턴 수신' 0)", count(e.server, "턴 수신") == 0 and turns_total(e.server) == 0)
                before = e.node.state()
                c0 = before["completes"]
                check("S1 재전송 전 서버 완료 통지는 0건(= 합성 완료와 서버 완료를 구분해 센다)", c0 == 0 and not before["web"]["lastAgent"], f"completes={c0} lastAgent={before['web']['lastAgent']!r}")
                tsend = time.time()
                e.node.call("say", text="hi again [[T tools=0 chunks=2]]")
                ok2, dt2, st2 = wait_for(e.node, lambda s: s["completes"] == c0 + 1 and is_idle(s) and "본문" in s["web"]["lastAgent"], 90, every=0.1)
                check("S1 풀린 뒤 다시 보낸 메시지가 서버의 실제 응답(agent_complete + 답변 본문)으로 정상 처리된다", ok2, f"{time.time() - tsend:.1f}s lastAgent={st2['web']['lastAgent'][:24]!r}")
                check("S1 이번에는 서버가 받았다('턴 수신' 1 · turns_total 1)", count(e.server, "턴 수신") == 1 and turns_total(e.server) == 1)
                check("S1 JS 예외·추가 지시 새어 나감 없음", not st2["jsErrors"] and e.node.call("proxy")["c2s"].get("user_steer", 0) == 0,
                      f"js={st2['jsErrors']} steer={e.node.call('proxy')['c2s'].get('user_steer', 0)}")
        finally:
            e.close()


def s2_steer_path():
    print("\n[S2] 1.3.1 경로 — 같은 유실 + 사용자가 추가 지시를 보낸다(복구 ping 장치는 끈다)")
    e = Env("s2")
    try:
        e.node.call("healOff")
        e.node.call("proxy", dropNext={"user_message": 1})
        e.node.call("say", text="첫 메시지 [[T tools=0 chunks=2]]")
        time.sleep(1.0)
        check("S2 멈춘 상태(실행 중 표시)", is_running(e.node.state()))
        e.node.call("say", text="왜 안 되지? [[T tools=0 chunks=2]]")
        ok, dt, st = wait_for(e.node, lambda s: s["completes"] >= 1 and is_idle(s) and s["web"]["lastAgent"], 90)
        check("S2 추가 지시가 not_running으로 거절되자 화면이 풀리고 그 지시가 다음 메시지로 처리됐다", ok, f"{dt:.1f}s")
        w = st["web"]
        check("S2 turn_lost 카드", any("turn_lost" in c for c in w["errorCards"]))
        lg = log_text(e.server)
        warn = [l for l in lg.splitlines() if "추가 지시 거절(not_running)" in l]
        check("S2 서버 WARNING(기본 레벨)에 not_running 진단이 남았다", len(warn) >= 1, (warn[0][-170:] if warn else "없음"))
        check("S2 진단에 '직전 턴 종료 통지 전송=False · 받은 적 없음'이 드러난다", bool(warn) and "직전 턴 종료 통지 전송=False" in warn[0], "")
        check("S2 서버는 resend된 한 건만 받았다('턴 수신' 1)", count(e.server, "턴 수신") == 1 and turns_total(e.server) == 1)
    finally:
        e.close()


def s3_render_exception():
    print("\n[S3] 실제 Chromium — agent_complete 처리 중 webview 예외가 나도 화면이 풀린다")
    for control in (True, False):
        print("  ── " + ("음성 대조(1.3.0의 main.js = 수정 전)" if control else "수정 후"))
        old = SCR / "main.old.js"
        if control and not old.exists():
            old.write_bytes(subprocess.run(["git", "show", "296b092:deepassist-vscode/webview/chat/main.js"], cwd=str(ROOT),
                                           capture_output=True, check=True).stdout)
        e = Env("s3c" if control else "s3", main_override=str(old) if control else None)
        try:
            e.node.call("say", text="길게 [[T tools=0 chunks=6 delay=1]]")
            ok, _, st = wait_for(e.node, lambda s: is_running(s) and s["openTurn"] is not None and s["web"]["lastAgent"], 30, every=0.2)
            check(f"S3{'c' if control else ''} 실행 중이고 답변 말풍선이 생겼다(예외 경로의 전제)", ok, f"lastAgent={st['web']['lastAgent'][:20]!r}")
            e.node.call("inject", type="agent_complete", payload={"response": "x", "modified_files": {"length": 1}, "diffs": {}, "stopped": False})
            time.sleep(1.0)
            st = e.node.state()
            if control:
                check("S3c 수정 전 main.js에서는 예외 뒤 화면이 풀리지 않는다(결함 재현 — 서버의 진짜 완료가 오기 전)", is_running(st) and e.node.call("state")["completes"] == 0,
                      f"label={st['web']['sendLabel']} stop={st['web']['stopActive']} 서버완료={st['completes']} js={st['jsErrors'][:1]}")
            else:
                check("S3 예외가 나도 입력·중지가 풀린다", is_idle(st), f"label={st['web']['sendLabel']} stop={st['web']['stopActive']}")
                lg = e.node.call("logs")["logs"]
                check("S3 예외가 확장 출력 채널에 올랐다('webview 예외')", any("webview 예외" in l for l in lg), next((l for l in lg if "webview 예외" in l), "")[:120])
                check("S3 턴 끝 줄이 서 있다", len(st["web"]["turnEnds"]) >= 1)
        finally:
            e.close()


def kill_hard(server):
    try: os.kill(server.proc.pid, signal.SIGKILL)
    except Exception: pass


def s4_restart():
    """(1) 겹친 강제 종료 — 새 서버를 먼저 띄우고 프록시를 새 서버로 돌린 뒤, 메시지를 보낸 직후 옛 서버를 SIGKILL한다.
    (2) 좀비 연결 — 프록시가 클라 소켓을 열어 둔 채 서버 쪽 프레임을 삼킨다(connection closed 없이 죽어 가는 서버)."""
    print("\n[S4] 서버 재시작 — 빠른 재시작 · 메시지와 겹친 강제 종료 · 좀비 연결")
    llm = ss.FakeLLM()
    a = new_server(llm, "s4a")
    node = Node(a.url, 1)
    try:
        node.call("connect", timeout=60)
        node.call("say", text="첫 [[T tools=0 chunks=2]]")
        ok, dt, st = wait_for(node, lambda s: s["completes"] == 1 and is_idle(s), 90)
        check("S4 재시작 전 정상 턴", ok)
        b = new_server(llm, "s4b")
        node.call("proxy", upstream=b.url)
        node.call("say", text="재시작과 겹친 메시지 [[T tools=0 chunks=2]]")
        kill_hard(a)
        ok, dt, st = wait_for(node, lambda s: s["connected"] and is_idle(s) and s["web"]["turnEnds"] and s["web"]["turnEnds"][-1] in ("interrupted", "error", "done"), 40)
        check("S4-1 서버가 죽는 순간에 보낸 메시지 — 화면이 멈추지 않고 재연결된다", ok, f"{dt:.1f}s ends={st['web']['turnEnds']} connected={st['connected']}")
        node.call("say", text="재시작 뒤 첫 메시지 [[T tools=0 chunks=2]]")
        ok2, dt2, st2 = wait_for(node, lambda s: s["web"]["lastAgent"] and is_idle(s) and s["completes"] >= 1, 90)
        check("S4-1 재시작 뒤 첫 메시지가 정상 처리된다", ok2, f"{dt2:.1f}s lastAgent={st2['web']['lastAgent'][:20]!r}")
        check("S4-1 새 서버가 그 메시지를 받았다('턴 수신' ≥ 1 · turns_total ≥ 1)", count(b, "턴 수신") >= 1 and turns_total(b) >= 1, f"turns_total={turns_total(b)}")
        node.call("logs")
        node.call("proxy", zombie=True)
        t0 = time.time()
        node.call("say", text="좀비 연결로 보낸 메시지 [[T tools=0 chunks=2]]")
        time.sleep(1.0)
        check("S4-2 좀비 연결에서 보낸 메시지 — 실행 중으로 보인다", is_running(node.state()))
        ok, dt, st = wait_for(node, lambda s: is_idle(s), 80, every=1.0)
        lg = node.call("logs")
        check("S4-2 사용자 조작 없이 화면이 풀린다(생존 판정 45초 + 재연결)", ok and dt + 1 <= 70, f"{dt + 1:.0f}s ends={st['web']['turnEnds'] if st else None}")
        node.call("proxy", zombie=False)
        node.call("say", text="좀비 뒤 정상 [[T tools=0 chunks=2]]")
        ok3, dt3, st3 = wait_for(node, lambda s: s["connected"] and is_idle(s) and s["web"]["lastAgent"], 90)
        check("S4-2 이후 재연결되어 정상 처리", ok3, f"{dt3:.1f}s")
    finally:
        node.close()
        for s in (a, locals().get("b")):
            try:
                if s: s.stop()
            except Exception: pass


def s5_stress(n=6, turns=12):
    print(f"\n[S5] 오탐 스트레스 — 실제 서버 · {n}클라 동시 · 클라마다 {turns}턴 · ping 40ms 주기(운영 15초의 375배)")
    e = Env("s5", n)
    try:
        for i in range(n): e.node.call("ping", s=i, interval=40, tick=20)
        t0 = time.time()
        sent = [0] * n
        done_prev = [0] * n
        deadline = time.time() + 600
        while time.time() < deadline and any(s < turns for s in sent):
            progressed = False
            for i in range(n):
                st = e.node.state(i)
                if sent[i] < turns and st["completes"] >= sent[i] and is_idle(st):
                    k = sent[i]
                    spec = ["tools=0 chunks=2", "tools=1 chunks=3 delay=0.05", "tools=2 chunks=2"][k % 3]
                    e.node.call("say", s=i, text=f"스트레스 {k} [[T {spec}]]")
                    sent[i] += 1; progressed = True
            time.sleep(0.05 if progressed else 0.3)
        ok_all = True
        for i in range(n):
            ok, _, st = wait_for(e.node, lambda s: s["completes"] >= turns and is_idle(s), 120, s=i)
            ok_all &= ok
        lost = 0; completes = 0; jserr = 0
        for i in range(n):
            st = e.node.state(i)
            completes += st["completes"]; lost += sum(1 for c in st["web"]["errorCards"] if "turn_lost" in c); jserr += len(st["jsErrors"])
        d = e.node.call("proxy")
        used_run = sum(e.node.state(i)["stats"]["running"] for i in range(n)); used_not = sum(e.node.state(i)["stats"]["notRunning"] for i in range(n))
        check("S5 표본이 충분하다 — 턴 도중 ping의 pong(판정 입력)이 턴당 수 건 이상", used_run >= 5 * n * turns, f"판정 입력 running=true {used_run}건 · false {used_not}건")
        check(f"S5 모든 턴이 끝났다({n}×{turns}={n*turns})", ok_all and completes == n * turns, f"completes={completes} {time.time()-t0:.0f}s")
        check("S5 오탐(turn_lost) 0건 — 정상 턴을 잃은 것으로 오판하지 않았다", lost == 0, f"turn_lost={lost} / pings={d['c2s'].get('ping')}")
        check("S5 JS 예외 0건", jserr == 0)
        check("S5 서버가 모든 턴을 받았다(turns_total == 전송 수)", turns_total(e.server) == n * turns, f"turns_total={turns_total(e.server)}")
        lg = log_text(e.server)
        check("S5 서버 로그에 이벤트 루프 정체·Traceback 없음", "이벤트 루프 정체" not in lg and "Traceback" not in lg, "")
        pongs = d["s2c"].get("pong", 0)
        check("S5 ping마다 pong이 돌아왔다(짝이 맞음, 유실 ≤ 1%)", pongs >= 0.99 * d["c2s"].get("ping", 1), f"ping={d['c2s'].get('ping')} pong={pongs}")
    finally:
        e.close()


def s5c_sensitivity():
    print("\n[S5c] 스트레스의 판별력 — 프록시가 pong을 turn_running=false로 위조하면 오탐이 실제로 잡히는가(양성 대조)")
    e = Env("s5c", 2)
    try:
        for i in range(2): e.node.call("ping", s=i, interval=40, tick=20)
        e.node.call("proxy", forcePongFalse=True)
        for k in range(3):
            for i in range(2):
                st = e.node.state(i)
                if is_idle(st):
                    e.node.call("say", s=i, text=f"위조 {k} [[T tools=1 chunks=3 delay=0.3]]")
            time.sleep(4)
        time.sleep(2)
        lost = sum(sum(1 for c in e.node.state(i)["web"]["errorCards"] if "turn_lost" in c) for i in range(2))
        check("S5c pong 위조 시 turn_lost가 실제로 발생한다(스트레스가 오탐을 볼 수 있다)", lost >= 2, f"turn_lost={lost}")
    finally:
        e.close()


def s6_skills_boot():
    print("\n[S6] .env.sample 값(DEEPASSIST_SKILLS_DIR=~/.deepassist/skills/)으로 실제 서버 기동")
    sample = {k: v for k, v in (l.split("=", 1) for l in (ROOT / ".env.sample").read_text().splitlines()
                                if l.startswith(("DEEPASSIST_SKILLS_DIR=", "DEEPASSIST_SESSION_SKILLS_ROOT=")))}
    check("S6 샘플의 실제 값", sample.get("DEEPASSIST_SKILLS_DIR") == "~/.deepassist/skills/", str(sample))
    for populated in (False, True):
        home = Path(tempfile.mkdtemp(prefix="e2e-s6-"))
        if populated:
            (home / ".deepassist").mkdir(); shutil.copytree(ROOT / "skills", home / ".deepassist" / "skills")
        EXTRA_ENV.clear()
        EXTRA_ENV.update({"DEEPASSIST_SKILLS_DIR": sample["DEEPASSIST_SKILLS_DIR"], "DEEPASSIST_SESSION_SKILLS_ROOT": sample["DEEPASSIST_SESSION_SKILLS_ROOT"]})
        llm = ss.FakeLLM()
        srv = ss.Server(llm.port, home, tool_timeout=30)
        try:
            h = srv.health(); sk = h.get("skills", {})
            tag = "폴더 있음" if populated else "폴더 없음"
            check(f"S6[{tag}] 서버가 기동하고 health ok", h.get("status") == "ok", f"version={h.get('version')}")
            print(f"       skills 블록: {json.dumps(sk, ensure_ascii=False)[:300]}")
            import asyncio, websockets
            async def init_skills():
                hdr = {"x-gtas-employee-no": "E1", "x-gtas-user-name": "p", "x-gtas-department": "qa", "x-gtas-identity-status": "ok"}
                async with websockets.connect(srv.url, additional_headers=hdr, max_size=None) as w:
                    m = json.loads(await asyncio.wait_for(w.recv(), 20))
                    return m["payload"].get("skills", None)
            names = [x.get("id") for x in (asyncio.run(init_skills()) or [])]
            print(f"       session_init.skills = {names}")
            if populated:
                check("S6[폴더 있음] 기본 스킬 1개가 health에 잡힌다(default_count=1 · plugin_ok)", sk.get("default_count") == 1 and sk.get("plugin_ok") is True, "")
                check("S6[폴더 있음] 사용자가 보는 / 목록(session_init.skills)에 deepassist:karpathy-guidelines", names == ["deepassist:karpathy-guidelines"], str(names))
            else:
                check("S6[폴더 없음] 기본 스킬 0개(default_count=0) · / 목록도 비어 있다 — 오류 없이", sk.get("default_count") == 0 and names == [], str(names))
            check(f"S6[{tag}] 내 스킬 루트가 기본 스킬 폴더와 충돌 없이 켜진다", sk.get("user_skills") is True, f"user_skills={sk.get('user_skills')} off={sk.get('user_skills_off_reason')}")
            lg = srv.log_text()
            check(f"S6[{tag}] 기동 중 Traceback 없음", "Traceback" not in lg, "")
            node = Node(srv.url, 1)
            try:
                node.call("connect", timeout=60)
            finally:
                node.close()
        finally:
            srv.stop(); EXTRA_ENV.clear()


def s7_compat():
    print("\n[S7] 버전 조합 호환 — 구 서버(pong에 turn_running 없음) · 구 클라(ping에 seq 없음) · 실제 스택")
    for mode, label in (("stripPong", "신 클라 + 구 서버"), ("stripPingSeq", "구 클라 + 신 서버")):
        e = Env("s7" + mode)
        try:
            e.node.call("ping", interval=300, tick=100)
            e.node.call("proxy", **{mode: True})
            e.node.call("say", text="정상 [[T tools=1 chunks=3 delay=0.3]]")
            ok, dt, st = wait_for(e.node, lambda s: s["completes"] == 1 and is_idle(s), 90)
            check(f"S7[{label}] 정상 턴이 정상 완료 · 오류 카드 없음", ok and not st["web"]["errorCards"], f"{dt:.1f}s cards={st['web']['errorCards']}")
            e.node.call("proxy", dropNext={"user_message": 1})
            e.node.call("say", text="유실 [[T tools=0 chunks=2]]")
            time.sleep(8)
            st = e.node.state()
            check(f"S7[{label}] 서버가 알려 주지 못하면 '모름'이라 아무것도 닫지 않는다(종전 동작 그대로 · 오탐 없음)", is_running(st) and not st["web"]["errorCards"],
                  f"label={st['web']['sendLabel']} stats={st['stats']}")
        finally:
            e.close()


SCEN = {"s7": s7_compat, "s0": s0_baseline, "s1": s1_lost_message, "s2": s2_steer_path, "s3": s3_render_exception, "s4": s4_restart, "s5": s5_stress, "s5c": s5c_sensitivity, "s6": s6_skills_boot}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=",".join(SCEN)); ap.add_argument("--n", type=int, default=6); ap.add_argument("--turns", type=int, default=12)
    a = ap.parse_args()
    for name in a.only.split(","):
        try:
            if name == "s5": s5_stress(a.n, a.turns)
            else: SCEN[name]()
        except Exception as ex:                                  # noqa: BLE001
            import traceback; traceback.print_exc()
            check(f"{name} 실행 중 예외", False, f"{type(ex).__name__}: {ex}")
    fails = [r for r in RESULTS if not r[1]]
    print(f"\n==== {len(RESULTS) - len(fails)}/{len(RESULTS)} PASS ====")
    for n, ok, d in fails: print(f"  FAIL {n} — {d}")
    sys.exit(1 if fails else 0)
