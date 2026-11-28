#!/usr/bin/env python3
"""승인 게이트 실측 — **실제 서버** · 실제 SDK/CLI · 가짜 LLM · 승인 도구를 켠 서버(`DEEPASSIST_APPROVAL_TOOLS=read,write,bash,edit,web_search,web_fetch`).

`tests/test_approval_gate.py`는 콜백 · payload까지만 덮는다. 이 하네스는 실제 CLI가 권한 요청을 SDK 제어 채널로 보내는가
(`--permission-prompt-tool stdio`, SDK `_configure_can_use_tool`) → 서버가 `approval_request`를 클라에 보내는가 → 클라 답이 도구 실행을
정하는가를 끝에서 끝까지 잰다. 추가 지시 켬(우리가 만든 tap transport) · 꺼짐(같은 옵션 조정을 거친 plain transport) 둘 다.

- A · WA · BA · EA · SA · FA 승인(read · write · bash · edit · web_search · web_fetch) — `approval_request`(도구 이름 · 성격 `access` · 파일 · 시간 상한 · 무응답=거부) → approve → 위임 `tool_request` 1회(클라 도구명 Read · Write · Bash · Edit · WebSearch · WebFetch) → 답 · 완료 1회
- R · WR · BR · ER · SR · FR 거절 — reject + 사유 → 위임 0회 · 모델이 받은 도구 결과가 거부(is_error)이고 사유를 담는다 · 완료 1회
- T 무응답(read) — 답하지 않으면 `DEEPASSIST_TOOL_MAX_TIMEOUT`에 거부 · `approval_resolved{decision: reject, auto: true}`로 카드를 닫는다 · 위임 0회 · 완료 1회
- N 승인 대상 아닌 도구(grep) — 승인 요청 없이 위임 1회
  (가짜 LLM의 각본 `tool=` — `server_stability._tool_call`. 이 하네스의 클라는 도구를 실제로 실행하지 않는다 — 실제 파일 · 셸은 `vscode_multi_tab_e2e.py --only V17`)
- 끝: 연결 0 · CLI 자식 0 · 서버 로그 판독

음성 대조(2026-11-28): 수정 전 커밋(`1dceb22`)에서 추가 지시 켬 경로는 tap transport를 날 옵션으로 만들어 CLI에 `--permission-prompt-tool stdio`가 빠졌다 —
이 하네스로 그 결과를 잰다(`memory/trouble_shootings/orchestration.md`).

실행 (리포 루트, 서버 의존성)
    python tools/harness/approval_e2e.py
    python tools/harness/approval_e2e.py --steer on --only A,R
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_stability as H  # noqa: E402

GATED = "read,write,bash,edit,web_search,web_fetch"
EXPECT = {  # 도구 → (access, 클라 도구명, 파일 목록을 만드는 함수)
    "read": ("read", "Read", lambda sid: ["src/mod_0.py"]),
    "write": ("write", "Write", lambda sid: [f"src/approval_{sid}_0.txt"]),
    "bash": ("exec", "Bash", lambda sid: []),
    "edit": ("write", "Edit", lambda sid: ["src/mod_0.py"]),
    "web_search": ("web", "WebSearch", lambda sid: []),
    "web_fetch": ("web", "WebFetch", lambda sid: []),
    "grep": ("read", "Grep", lambda sid: ["src"]),
}


class ApprovalClient(H.Client):
    """`approval_request`에 정책대로 답하는 클라. 그 밖은 `server_stability.Client`와 같다(도구 응답 · 기록 확인응답)."""

    def __init__(self, url: str, emp: str, policy: str, feedback: str = ""):
        super().__init__(url, emp)
        self.policy = policy
        self.feedback = feedback
        self.approvals: list[dict] = []
        self.resolved: list[dict] = []
        self.order: list[tuple[float, str]] = []
        self.steer_advertised = None
        self.tool_names: list[str] = []

    async def _reader(self):
        try:
            async for raw in self.ws:
                m = json.loads(raw)
                t, p = m.get("type"), m.get("payload") or {}
                self.order.append((time.monotonic(), t))
                if t == "approval_request":
                    self.approvals.append(p)
                    if self.policy in ("approve", "reject"):
                        asyncio.create_task(self.send("approval_response", {
                            "id": p.get("id"), "decision": self.policy, "feedback": self.feedback}))
                    continue
                if t == "approval_resolved":
                    self.resolved.append(p)
                    continue
                if t == "session_init":
                    self.steer_advertised = (p.get("config") or {}).get("steer")
                    self.init.set()
                elif t == "tool_request":
                    self.tool_requests += 1
                    self.tool_names.append(str(p.get("tool_name", "")))
                    asyncio.create_task(self._tool(p))
                elif t == "sdk_transcript_append":
                    self.acks += 1
                    await self.send("sdk_transcript_ack", {"id": p.get("id"), "ok": True, "synced_offset": p.get("next_offset")})
                elif t == "agent_text":
                    self.texts.append(p.get("text") or p.get("delta") or "")
                elif t == "agent_complete":
                    self.completes.append(time.monotonic())
                    self.complete_payloads.append(p)
                    self._done.set()
                elif t == "error":
                    self.errors.append(p)
        except websockets.ConnectionClosed as e:
            self.closed_code = e.rcvd.code if e.rcvd else None
        finally:
            self._done.set()


def _first(order, kind):
    return next((t for t, k in order if k == kind), None)


async def scenario(server: H.Server, llm: H.FakeLLM, rep: H.Report, label: str, sid: str, tool: str, policy: str, timeout: float) -> None:
    sc = f"{label} {sid}"
    c = ApprovalClient(server.url, "H5000", policy, feedback="이 파일은 열지 마세요" if policy == "reject" else "")
    await c.connect()
    want_steer = label == "steeron"
    rep.check(sc, f"경로 — 추가 지시 {'켬(tap transport)' if want_steer else '꺼짐(plain transport)'} · session_init.config.steer",
              bool(c.steer_advertised) == want_steer, repr(c.steer_advertised))
    before = len(llm.tool_results)
    fid = f"{sid}{label.replace(' ', '')}"
    access, client_name, files = EXPECT[tool]
    t0 = time.monotonic()
    r = await c.turn(f"tools=1 tool={tool} id={fid}", timeout=timeout)
    took = time.monotonic() - t0
    await asyncio.sleep(0.5)
    seen = llm.tool_results[before:]
    text = "".join(c.texts)
    done = (sc, "턴이 끝난다 — agent_complete 정확히 1회 · 답 텍스트 · 오류 프레임 없음",
            r["ok"] and len(c.completes) == 1 and f"완료 {sid}" in text and not c.errors,
            f"{took:.1f}s · complete {len(c.completes)} · errors {json.dumps(c.errors, ensure_ascii=False)[:200]}")
    if policy == "ungated":
        rep.check(sc, f"승인 대상이 아닌 {tool}은 묻지 않고 위임 1회({client_name})", not c.approvals and c.tool_names == [client_name],
                  json.dumps({"approvals": len(c.approvals), "tools": c.tool_names}, ensure_ascii=False))
        rep.check(*done)
        await c.close()
        return
    a = c.approvals[0] if c.approvals else {}
    rep.check(sc, f"{tool} 승인 요청이 클라에 왔다(도구 이름 · access={access} · 파일 {files(fid)} · 시간 상한 · 무응답=거부)",
              len(c.approvals) == 1 and str(a.get("tool_name", "")) == f"mcp__deepassist__{tool}" and a.get("access") == access
              and a.get("estimated_files") == files(fid) and a.get("on_timeout") == "reject" and a.get("id") == a.get("request_id")
              and int(a.get("timeout_seconds", 0)) > 0,
              json.dumps({k: a.get(k) for k in ("tool_name", "access", "estimated_files", "timeout_seconds", "on_timeout")}, ensure_ascii=False)
              + f" · 요청 {len(c.approvals)}건")
    req_t, tool_t = _first(c.order, "approval_request"), _first(c.order, "tool_request")
    if policy == "approve":
        rep.check(sc, f"승인하면 위임 {client_name}가 한 번 돈다 — 승인 요청 뒤에",
                  c.tool_names == [client_name] and req_t is not None and tool_t is not None and req_t < tool_t, json.dumps(c.tool_names))
        rep.check(sc, "모델이 받은 도구 결과는 정상(is_error 아님)", len(seen) == 1 and not seen[0]["is_error"], json.dumps(seen, ensure_ascii=False)[:300])
    else:
        rep.check(sc, "위임 도구가 돌지 않는다", c.tool_requests == 0, f"tool_request {c.tool_requests}")
        want = "이 파일은 열지 마세요" if policy == "reject" else "타임아웃"
        rep.check(sc, f"모델이 받은 도구 결과는 거부(is_error)이고 '{want}'를 담는다", len(seen) == 1 and seen[0]["is_error"] and want in seen[0]["text"],
                  json.dumps(seen, ensure_ascii=False)[:300])
    if policy == "ignore":
        res = c.resolved[0] if c.resolved else {}
        rep.check(sc, "무응답이면 approval_resolved(reject · auto)로 카드를 닫는다",
                  len(c.resolved) == 1 and res.get("request_id") == a.get("id") and res.get("decision") == "reject" and res.get("auto") is True,
                  json.dumps(c.resolved, ensure_ascii=False))
    else:
        rep.check(sc, "응답했으면 approval_resolved가 오지 않는다", not c.resolved, json.dumps(c.resolved, ensure_ascii=False))
    rep.check(*done)
    await c.close()


SCENARIOS = (("A", "read", "approve"), ("R", "read", "reject"), ("T", "read", "ignore"),
             ("WA", "write", "approve"), ("WR", "write", "reject"), ("BA", "bash", "approve"), ("BR", "bash", "reject"),
             ("EA", "edit", "approve"), ("ER", "edit", "reject"), ("SA", "web_search", "approve"), ("SR", "web_search", "reject"),
             ("FA", "web_fetch", "approve"), ("FR", "web_fetch", "reject"),
             ("N", "grep", "ungated"))


async def run_one(label: str, steer: bool, only: set[str], max_timeout: float, work: Path) -> tuple[H.Report, str, H.FakeLLM]:
    home = Path(tempfile.mkdtemp(prefix="da-approval-", dir=work))
    llm = H.FakeLLM()
    server = H.Server(llm.port, home, 8.0, extra_env={
        "DEEPASSIST_APPROVAL_TOOLS": GATED, "DEEPASSIST_STEER": "1" if steer else "0",
        "DEEPASSIST_TOOL_MAX_TIMEOUT": str(max_timeout)})
    rep = H.Report()
    try:
        h = server.health()
        print(f"\n== 추가 지시 {label}: 서버 v{h.get('version')} · 승인 도구 {GATED} · 무응답 상한 {max_timeout:g}s", flush=True)
        for sid, tool, policy in SCENARIOS:
            if only and sid not in only:
                continue
            await scenario(server, llm, rep, f"steer{label}", sid, tool, policy, max_timeout + 60 if policy == "ignore" else 90)
        s = await H.settle(server, 30)
        H.check_settled(rep, f"steer{label}", s)
    finally:
        log = server.log_text()
        server.stop()
        llm.close()
    return rep, log, llm


async def main_async(args) -> int:
    work = Path(tempfile.mkdtemp(prefix="da-approval-work-"))
    rows: list[dict] = []
    only = set(x for x in args.only.split(",") if x) if args.only else set()
    steers = {"on": [True], "off": [False], "both": [True, False]}[args.steer]
    try:
        for steer in steers:
            label = "on" if steer else "off"
            rep, log, _ = await run_one(label, steer, only, args.max_timeout, work)
            H.scan_log(rep, log)
            for r in rep.rows:
                r["scenario"] = r["scenario"] if r["scenario"] != "log" else f"steer{label} log"
            rows += rep.rows
    finally:
        shutil.rmtree(work, ignore_errors=True)
    fails = [r for r in rows if not r["ok"]]
    print("\n== 요약")
    for r in rows:
        print(f"  {'PASS' if r['ok'] else 'FAIL'} [{r['scenario']}] {r['check']} — {str(r['detail'])[:200]}")
    print(f"\n결과: {len(rows) - len(fails)}/{len(rows)} PASS" + (f" · FAIL {len(fails)}" if fails else ""))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steer", choices=["on", "off", "both"], default="both")
    ap.add_argument("--only", default="", help="A,R,T,WA,WR,BA,BR,EA,ER,SA,SR,FA,FR,N")
    ap.add_argument("--max-timeout", type=float, default=8.0, help="무응답 상한(DEEPASSIST_TOOL_MAX_TIMEOUT)")
    ap.add_argument("--json")
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
