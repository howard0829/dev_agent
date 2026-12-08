#!/usr/bin/env python3
"""다중 대화 탭 0단계 실측(서버) — 같은 사번의 연결 N개 · 실제 서버 · 실제 SDK/CLI · 가짜 LLM.

설계 docs/design/multi-session-tabs.html §09 · §11. 확장이 채팅 탭마다 WS 연결을 하나씩 열 때 서버를 고치지 않아도 되는가를 잰다.
`server_stability.py`의 Server · FakeLLM · Client를 그대로 쓰고 모든 클라에 **같은 사번**을 준다(그 하네스는 클라마다 사번이 다르다).

- P1 탭 N개 동시 턴 — 전부 완료 · 탭 간 텍스트 섞임 없음 · 세션 id 분리 · 앱 ping 왕복
- P2 한 탭 끊김 + 한 탭 중지 — 나머지 탭의 턴 · 도구 · 연결이 그대로인가
- P3 닫은 대화를 새 연결에서 복원(다른 탭이 도는 중) — 복원 · resume · 무관한 탭 무영향
- P4 음성 대조 — 열려 있는 대화를 다른 연결이 복원하면 앞 연결이 4409로 닫힌다(클라가 탭 전환으로 막아야 하는 이유)

실행 (리포 루트, fastapi · uvicorn · websockets · claude-agent-sdk · psutil이 있는 Python)
    python tools/harness/multi_tab_phase0.py
    python tools/harness/multi_tab_phase0.py --tabs 10 --turns 2 --json /tmp/tabs.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path

import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_stability as H  # noqa: E402

EMP = "H7777"


class Tab(H.Client):
    """확장처럼 세션 기록 조각을 보존하고(메인 기록만) 복원을 올릴 수 있는 클라."""

    def __init__(self, url: str, **kw):
        super().__init__(url, EMP, **kw)
        self.files: dict[tuple[str, str], list[str]] = {}
        self.commits: list[dict] = []
        self.restore_results: list[dict] = []
        self._restore_ev = asyncio.Event()

    async def _reader(self):
        try:
            async for raw in self.ws:
                m = json.loads(raw)
                t, p = m.get("type"), m.get("payload") or {}
                if t == "session_init":
                    self.init_payload = p
                    self.init.set()
                elif t == "tool_request":
                    self.tool_requests += 1
                    if self.answer_tools:
                        asyncio.create_task(self._tool(p))
                elif t == "tool_cancel":
                    self.tool_cancels += 1
                elif t == "sdk_transcript_append":
                    self.acks += 1
                    key = (str(p.get("session_id")), str(p.get("subpath") or ""))
                    if p.get("replace"):
                        self.files[key] = []
                    self.files.setdefault(key, []).extend(p.get("lines") or [])
                    await self.send("sdk_transcript_ack", {"id": p.get("id"), "ok": True,
                                                           "synced_offset": p.get("next_offset")})
                elif t == "sdk_transcript_commit":
                    self.commits.append(p)
                elif t == "sdk_transcript_restore_result":
                    self.restore_results.append(p)
                    self._restore_ev.set()
                elif t == "agent_text":
                    self.texts.append(p.get("text") or p.get("delta") or "")
                elif t == "agent_complete":
                    self.completes.append(time.monotonic())
                    self.complete_payloads.append(p)
                    self._done.set()
                elif t == "error":
                    self.errors.append(p)
                elif t == "pong":
                    if self._pings:
                        k = min(self._pings)
                        self.rtts.append(time.monotonic() - self._pings.pop(k))
        except websockets.ConnectionClosed as e:
            self.closed_code = e.rcvd.code if e.rcvd else None
        finally:
            self._done.set()
            self._restore_ev.set()

    async def wait_commit(self, n: int, timeout: float = 20) -> bool:
        end = time.monotonic() + timeout
        while len(self.commits) < n and time.monotonic() < end:
            await asyncio.sleep(0.05)
        return len(self.commits) >= n

    async def restore(self, sid: str, lines: list[str], timeout: float = 40) -> dict:
        rid = f"rs-{uuid.uuid4()}"
        total = sum(len(ln.encode("utf-8")) + 1 for ln in lines)
        self._restore_ev.clear()
        await self.send("sdk_transcript_restore_begin", {"id": rid, "session_id": sid, "total_bytes": total,
                                                         "total_lines": len(lines), "partial": False})
        await self.send("sdk_transcript_restore_chunk", {"id": rid, "seq": 0, "lines": lines})
        await self.send("sdk_transcript_restore_end", {"id": rid, "chunks": 1})
        try:
            await asyncio.wait_for(self._restore_ev.wait(), timeout)
        except asyncio.TimeoutError:
            return {"ok": False, "reason": "probe_timeout"}
        return self.restore_results[-1] if self.restore_results else {"ok": False, "reason": "closed"}


async def p1(server, rep, n, turns):
    sc = "P1 동시"
    print(f"\n== {sc}: 사번 하나 · 탭 {n}개 × {turns}턴(턴마다 위임 2회 · 텍스트 20조각)", flush=True)
    probe = Tab(server.url, ping_every=0.2)
    await probe.connect()
    tabs = [Tab(server.url, tool_delay=0.05) for _ in range(n)]
    await asyncio.gather(*(t.connect() for t in tabs))
    h = await asyncio.to_thread(server.health)
    rep.check(sc, f"연결 {n + 1}개가 모두 살아 있다(같은 사번)", h["load"]["sessions"] == n + 1,
              f"health sessions={h['load']['sessions']}")

    async def run(t, i):
        return [await t.turn(f"tools=2 chunks=20 delay=0.02 id=c{i}t{k}", timeout=180) for k in range(turns)]

    t0 = time.monotonic()
    res = await asyncio.gather(*(run(t, i) for i, t in enumerate(tabs)))
    wall = time.monotonic() - t0
    flat = [r for rs in res for r in rs]
    secs = [r["secs"] for r in flat]
    rep.check(sc, f"{n * turns}턴 전부 완료", all(r["ok"] for r in flat),
              f"{sum(r['ok'] for r in flat)}/{len(flat)} · 벽시계 {wall:.1f}s · 턴 p50 {H.pct(secs, .5):.1f}s 최대 {max(secs):.1f}s")
    rep.check(sc, "탭마다 agent_complete == 턴 수", all(len(t.completes) == turns for t in tabs),
              str([len(t.completes) for t in tabs]))
    mixed = [i for i, t in enumerate(tabs) if any(f"c{j}t" in "".join(t.texts) for j in range(n) if j != i)]
    miss = [i for i, t in enumerate(tabs) if not all(f"완료 c{i}t{k}" in "".join(t.texts) for k in range(turns))]
    rep.check(sc, "자기 턴 텍스트만 받음(탭 간 섞임 없음)", not mixed and not miss, f"섞임 {mixed} · 누락 {miss}")
    rep.check(sc, "오류 프레임 없음 · 닫힌 연결 없음", not any(t.errors for t in tabs) and all(t.closed_code is None for t in tabs),
              f"errors={sum(len(t.errors) for t in tabs)} closed={[t.closed_code for t in tabs if t.closed_code]}")
    committed = await asyncio.gather(*(t.wait_commit(turns) for t in tabs))
    rep.check(sc, "탭마다 턴 수만큼 commit 도착(agent_complete 뒤 run_task 완료 콜백에서 온다)", all(committed),
              str([len(t.commits) for t in tabs]))
    sids = [t.commits[-1].get("resume_session_id") for t in tabs if t.commits]
    rep.check(sc, "탭마다 SDK 세션 id가 다르다", len(sids) == n and len(set(sids)) == n, f"{len(set(sids))}/{len(sids)}")
    r = probe.rtts
    rep.check(sc, "부하 중 앱 ping 왕복 p95 < 250ms", bool(r) and H.pct(r, .95) < 0.25,
              f"n={len(r)} p50 {H.pct(r, .5) * 1000:.0f}ms p95 {H.pct(r, .95) * 1000:.0f}ms 최대 {max(r) * 1000:.0f}ms")
    for t in tabs + [probe]:
        await t.close()
    H.check_settled(rep, sc, await H.settle(server, 60))


async def p2(server, rep, n):
    sc = "P2 격리"
    print(f"\n== {sc}: 탭 {n}개가 긴 턴을 도는 중 — 탭0 연결 끊김 · 탭1 중지 → 나머지는 그대로인가", flush=True)
    tabs = [Tab(server.url, tool_delay=0.02) for _ in range(n)]
    await asyncio.gather(*(t.connect() for t in tabs))
    for i, t in enumerate(tabs):
        await t.start_turn(f"tools=1 chunks=120 delay=0.05 id=q{i}")
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30 and not all(len(t.texts) > 3 for t in tabs):
        await asyncio.sleep(0.05)
    rep.check(sc, "모든 탭이 스트리밍에 들어갔다", all(len(t.texts) > 3 for t in tabs), str([len(t.texts) for t in tabs]))
    await tabs[0].close()
    ts = time.monotonic()
    await tabs[1].send("stop_request", {})
    ok1 = await tabs[1].wait_complete(10)
    lat = (tabs[1].completes[0] - ts) if tabs[1].completes else float("inf")
    rep.check(sc, "중지한 탭: agent_complete < 1s", ok1 and lat < 1.0, f"{lat * 1000:.0f}ms")
    rest = tabs[2:]
    end = time.monotonic() + 60
    while time.monotonic() < end and not all(t.completes for t in rest):
        await asyncio.sleep(0.1)
    rep.check(sc, f"나머지 {len(rest)}개 탭: 턴이 끝까지 돌았다", all(len(t.completes) == 1 for t in rest),
              str([len(t.completes) for t in rest]))
    full = [i + 2 for i, t in enumerate(rest) if f"완료 q{i + 2}" not in "".join(t.texts)]
    rep.check(sc, "나머지 탭: 자기 답변을 끝까지 받았다", not full, f"못 받은 탭 {full}")
    rep.check(sc, "나머지 탭: 오류·tool_cancel·연결 종료 없음",
              not any(t.errors or t.tool_cancels or t.closed_code for t in rest),
              f"errors={sum(len(t.errors) for t in rest)} cancels={sum(t.tool_cancels for t in rest)}")
    stopped = [bool(p.get("stopped")) for t in rest for p in t.complete_payloads]
    rep.check(sc, "나머지 탭: stopped 표시 없음", not any(stopped), str(stopped))
    r = await tabs[1].turn("tools=1 id=after")
    rep.check(sc, "중지한 탭: 다음 턴 정상", r["ok"] and "완료 after" in "".join(tabs[1].texts), f"{r['secs']:.1f}s")
    for t in tabs[1:]:
        await t.close()
    H.check_settled(rep, sc, await H.settle(server, 60))


async def p3(server, rep):
    sc = "P3 다시 열기"
    print(f"\n== {sc}: 대화 A를 끝내고 연결을 닫는다 → 다른 탭 C가 도는 중에 새 연결 B가 A를 복원해 이어간다", flush=True)
    a = Tab(server.url)
    await a.connect()
    r = await a.turn("tools=1 chunks=5 id=first")
    got = await a.wait_commit(1)
    sid = (a.commits[-1].get("resume_session_id") if a.commits else "") or ""
    lines = a.files.get((sid, ""), [])
    rep.check(sc, "A: 턴 완료 + commit + 메인 기록 보존", r["ok"] and got and bool(sid) and bool(lines),
              f"commit={a.commits[-1] if a.commits else None} · 줄 {len(lines)}")
    rep.check(sc, "A: commit이 restorable", bool(a.commits) and a.commits[-1].get("restorable") is True, "")
    await a.close()
    await H.settle(server, 30)
    left = [p for p in server.transcripts() if sid and sid in p.name]
    rep.check(sc, "A를 닫으면 서버 쪽 기록이 회수된다(다시 열기는 클라 사본에 달렸다)", not left, str(left))

    c = Tab(server.url, tool_delay=0.02)
    await c.connect()
    await c.start_turn("tools=1 chunks=160 delay=0.05 id=long")
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30 and len(c.texts) <= 3:
        await asyncio.sleep(0.05)
    b = Tab(server.url)
    await b.connect()
    res = await b.restore(sid, lines)
    rep.check(sc, "B: 복원 성공", res.get("ok") is True and res.get("resume_session_id") == sid, json.dumps(res, ensure_ascii=False))
    r2 = await b.turn("tools=1 chunks=5 id=second")
    rep.check(sc, "B: 복원한 대화로 다음 턴 완료", r2["ok"] and "완료 second" in "".join(b.texts) and not b.errors,
              f"{r2['secs']:.1f}s errors={b.errors}")
    await b.wait_commit(1)
    sid_b = (b.commits[-1].get("resume_session_id") if b.commits else "") or ""
    grown = len(b.files.get((sid_b, ""), []))
    rep.check(sc, "B: 같은 세션 id로 이어졌다(resume)", sid_b == sid, f"{sid_b} vs {sid} · B가 받은 줄 {grown}")
    end = time.monotonic() + 60
    while time.monotonic() < end and not c.completes:
        await asyncio.sleep(0.1)
    rep.check(sc, "C: 복원이 도는 동안에도 턴이 끝까지 돌았다(퇴거·오류 없음)",
              len(c.completes) == 1 and "완료 long" in "".join(c.texts) and not c.errors and c.closed_code is None,
              f"completes={len(c.completes)} errors={c.errors} closed={c.closed_code}")

    print(f"\n== P4 음성 대조: B가 쥔 대화를 또 다른 연결 D가 복원하면?", flush=True)
    lines_b = b.files.get((sid, ""), [])
    full = lines + lines_b
    d = Tab(server.url)
    await d.connect()
    res_d = await d.restore(sid, full)
    await asyncio.sleep(1.0)
    rep.check("P4 음성 대조", "같은 대화를 두 연결이 열면 앞 연결이 4409로 닫힌다(클라가 탭 전환으로 막아야 한다)",
              b.closed_code == 4409, f"B closed_code={b.closed_code} · D 복원 {json.dumps(res_d, ensure_ascii=False)[:160]}")
    rep.check("P4 음성 대조", "그때도 무관한 탭 C는 살아 있다", c.closed_code is None, f"C closed_code={c.closed_code}")
    for t in (b, c, d):
        await t.close()
    H.check_settled(rep, sc, await H.settle(server, 60))


async def main_async(args) -> int:
    home = Path(tempfile.mkdtemp(prefix="da-tabs-"))
    llm = H.FakeLLM()
    server = H.Server(llm.port, home, 8.0)
    rep = H.Report()
    try:
        h = server.health()
        print(f"서버 기동: v{h.get('version')} · sdk {h.get('sdk_version')} · cli {h.get('cli')} · pid {server.proc.pid}", flush=True)
        for fn in (lambda: p1(server, rep, args.tabs, args.turns), lambda: p2(server, rep, args.tabs),
                   lambda: p3(server, rep)):
            try:
                await fn()
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                rep.check("probe", "시나리오 실행", False, f"{type(e).__name__}: {e}")
        print(f"\n서버 자원(끝): {server.resources()}")
    finally:
        log = server.log_text()
        server.stop()
        llm.close()
    print("\n== log: 서버 로그 판독")
    H.scan_log(rep, log)
    if args.keep_log:
        Path(args.keep_log).write_text(log, encoding="utf-8")
    fails = [r for r in rep.rows if not r["ok"]]
    print(f"\n결과: {len(rep.rows) - len(fails)}/{len(rep.rows)} PASS" + (f" · FAIL {len(fails)}" if fails else ""))
    if args.json:
        Path(args.json).write_text(json.dumps(rep.rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    shutil.rmtree(home, ignore_errors=True)
    return 1 if fails else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tabs", type=int, default=10)
    ap.add_argument("--turns", type=int, default=2)
    ap.add_argument("--json")
    ap.add_argument("--keep-log")
    sys.exit(asyncio.run(main_async(ap.parse_args())))
