#!/usr/bin/env python3
"""병렬 서브에이전트 관리 실측 — 실제 서버 · 실제 SDK/CLI · 각본 가짜 LLM · 가짜 클라.

무엇을 재나
    `python -m deepassist.main`을 자식 프로세스로 띄우고(`server_stability.py`의 `Server`를 그대로 쓴다), LLM만 각본대로
    답하는 가짜 Anthropic Messages API로 바꾼다. 각본은 첫 사용자 메시지의 표식으로 정한다.

    메인 `[[MAIN n=3 sleep=9 reads=2 hold=0 bg=1 sub=ok]]`
        첫 호출 → 텍스트 1개 + `Agent` tool_use n개(병렬, `run_in_background`=bg). 스폰 ack 뒤 호출 → `hold`초 뒤
        예고문("서브에이전트의 결과가 아직 오지 않아, 완료를 기다리는 중입니다.") · 완료 알림(`<task-notification>`)이
        든 호출 → "최종 정리: 수신 [A, B, …]"(지금까지 본 서브에이전트 결과 표지를 모은다).
    웨이브 `[[MAIN waves=1,4,7,8 sleep=0.5 mhold=3]]`
        한 턴 안에서 ack를 받을 때마다 다음 웨이브를 띄운다(서브 id `W<웨이브>A<번호>`, 도구 없이 즉시 끝난다). `mhold`는 메인
        호출마다의 지연(실제 LLM 지연 흉내)이다. 메인이 일하는 도중에 끝난 에이전트의 완료 알림을 CLI 2.1.310은 **대화 중간의
        `role: "system"` 메시지**로, 메인 답변이 끝난 뒤에 끝난 것은 `user` 메시지의 `<system-reminder>`로 싣는다(2026-11-10 실측).
        가짜 LLM은 기본으로 둘 다 읽고, `sysblind=1`이면 `system`을 읽지 않는 백엔드를 흉내 낸다(신고 증상: 마지막 웨이브만 반영).
        `extra=1`이면 마지막 웨이브 뒤 메인이 위임 `read`를 한 번 더 부른다 — 그 사이 전부 끝나 **모든** 알림이 턴 도중에 전달되고
        CLI는 후속 턴을 돌리지 않는다. `sysblind=1`과 함께면 턴이 예고문으로 끝난다(2026-11-10 신고의 재현 — `llm/env.py`가
        `CLAUDE_CODE_MODEL_CAPABILITIES=-mid_conv_system`을 싣기 전).
        `smodel=haiku`(Agent `model` 별칭) · `stype=Explore`(서브에이전트 종류) · `strict=1`(게이트웨이처럼 `vllm-glm-5.3-flash` 밖의
        모델을 400으로 거절 — 서브에이전트가 엉뚱한 모델을 부르면 카드가 `error`로 닫힌다, 2026-11-10 `claude-haiku-5-5` 사고) ·
        `mfail=529`(메인 호출을 늘 그 코드로 실패 — CLI가 다른 모델로 갈아타는지). 출력의 "LLM 호출 모델"이 모델별 호출 수다.
        `HARNESS_DUMP_MAIN=<경로>`이면 메인 호출의 messages·파라미터·`anthropic-beta`를 JSON Lines로 남긴다.
    서브 `[[SUB id=A sleep=9 reads=2 mode=ok]]`
        위임 `read`를 reads번 부른 뒤(사용자 PC 왕복 — 큰 파일을 나눠 읽는 흉내) "SUB-A 결과…"로 끝난다. 전체 소요 sleep초.
        `mode=http400`이면 첫 호출에 400을 돌려 서브에이전트를 실패시킨다.

    시나리오: coalesced(같은 길이 병렬 — 신고 조건) · staggered · early(예고문보다 먼저 끝남) · failed · foreground · stop · resume · multi(동시 접속) ·
    harvest*(보고 원문 회수 4종) · steer_wait(대기 중 추가 지시) · disconnect_wait(대기 중 끊김 — CLI·기록 회수, 곁 세션 무영향).
    시나리오마다 판정한다 — 턴마다 `agent_complete` 정확히 1회 · 최종 답변이 **모든 서브에이전트 결과를 반영**했는가(예고문으로
    끝나지 않았는가) · 서브에이전트 카드가 전부 종료로 닫혔는가 · 오류 프레임 · 끝난 뒤 CLI 자식 0 · 기록 회수.

    배경: 2026-11-09 "결과가 아직 오지 않아 완료를 기다리는 중입니다"로 턴이 끝나고, 다음 턴에 "서브에이전트가 실행 목록에
    없다"로 이어진 신고. 같은 길이로 나눈 병렬 서브에이전트가 한꺼번에 끝나면 CLI가 알림을 한 번의 모델 호출로 묶으며 빈
    `ResultMessage(num_turns=0)`를 먼저 내고, 종료 게이트가 그것을 후속 답변으로 세어 후속 답변 도중에 CLI를 닫았다
    (`coalesced` 3/3 실패 → 수정 뒤 통과). 경위: `memory/trouble_shootings/orchestration.md`.

실행 (리포 루트, fastapi·uvicorn·websockets·claude-agent-sdk·psutil이 있는 Python)
    python tools/harness/subagent_parallel.py                    # 전체
    python tools/harness/subagent_parallel.py --only coalesced --runs 5   # 불량률
    python tools/harness/subagent_parallel.py --env DEEPASSIST_STEER=0    # 서버 노브를 바꿔서
    python tools/harness/subagent_parallel.py --fault all                 # SDK·CLI 변화로 우리 판정이 다 틀려도 결과를 잃지 않는가
    python tools/harness/subagent_parallel.py --only custom --spec "[[MAIN n=10 sleep=120 reads=3]]" --llm-slots 3   # 규모·포화
    python tools/harness/subagent_parallel.py --only custom --spec "[[MAIN waves=1,4,7,8 sleep=0.5 mhold=3 hold=3]]"  # 웨이브(sysblind=1로 대조)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_stability as ss  # noqa: E402

PLACEHOLDER = "서브에이전트의 결과가 아직 오지 않아, 완료를 기다리는 중입니다."
_MAIN = re.compile(r"\[\[MAIN([^\]]*)\]\]")
_SUB = re.compile(r"\[\[SUB([^\]]*)\]\]")
_GOT = re.compile(r"SUB-(\w+) 결과")


def _kv(text: str) -> dict:
    return dict(t.partition("=")[::2] for t in text.split())


def _texts(msg: dict) -> list[str]:
    c = msg.get("content")
    if isinstance(c, str):
        return [c]
    out = []
    for b in c or []:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text":
            out.append(b.get("text", ""))
        elif b.get("type") == "tool_result":
            cc = b.get("content")
            out += [cc] if isinstance(cc, str) else [x.get("text", "") for x in cc or [] if isinstance(x, dict)]
    return out


def _tool_results(msgs: list[dict]) -> int:
    return sum(1 for m in msgs if isinstance(m.get("content"), list)
               for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result")


class ScriptedLLM:
    """각본 표식으로 메인·서브를 가려 답하는 Anthropic Messages API(스트리밍·비스트리밍)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.events: list[dict] = []
        self.tags: dict[str, str] = {}
        self.models: dict[str, int] = {}
        self.strict = False
        self.fail_main = 0
        api = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):
                pass

            def do_GET(self):
                self._json(200, {"data": [{"id": ss.MODEL, "type": "model"}]})

            def do_POST(self):
                n = int(self.headers.get("content-length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                body["__beta"] = self.headers.get("anthropic-beta")
                if "count_tokens" in self.path:
                    return self._json(200, {"input_tokens": 10})
                try:
                    out = api.decide(body)
                    if isinstance(out, int):
                        return self._json(out, {"type": "error", "error": {
                            "type": "invalid_request_error", "message": "harness: forced"}})
                    self._reply(body, *out)
                except (BrokenPipeError, ConnectionResetError):
                    api.note("client_gone")

            def _json(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _ev(self, name, obj):
                self.wfile.write(f"event: {name}\ndata: {json.dumps(obj)}\n\n".encode())
                self.wfile.flush()

            def _reply(self, body, blocks, stop):
                model = body.get("model", ss.MODEL)
                if not body.get("stream"):
                    return self._json(200, {"id": f"msg_{uuid.uuid4().hex[:12]}", "type": "message",
                                            "role": "assistant", "model": model, "content": blocks,
                                            "stop_reason": stop, "stop_sequence": None,
                                            "usage": {"input_tokens": 10, "output_tokens": 5}})
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                self._ev("message_start", {"type": "message_start", "message": {
                    "id": f"msg_{uuid.uuid4().hex[:12]}", "type": "message", "role": "assistant", "model": model,
                    "content": [], "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 1}}})
                for i, blk in enumerate(blocks):
                    if blk["type"] == "text":
                        self._ev("content_block_start", {"type": "content_block_start", "index": i,
                                                         "content_block": {"type": "text", "text": ""}})
                        self._ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                                         "delta": {"type": "text_delta", "text": blk["text"]}})
                    else:
                        self._ev("content_block_start", {"type": "content_block_start", "index": i,
                                                         "content_block": {"type": "tool_use", "id": blk["id"],
                                                                           "name": blk["name"], "input": {}}})
                        self._ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                                         "delta": {"type": "input_json_delta",
                                                                   "partial_json": json.dumps(blk["input"])}})
                    self._ev("content_block_stop", {"type": "content_block_stop", "index": i})
                self._ev("message_delta", {"type": "message_delta",
                                           "delta": {"stop_reason": stop, "stop_sequence": None},
                                           "usage": {"output_tokens": 5}})
                self._ev("message_stop", {"type": "message_stop"})

        ThreadingHTTPServer.daemon_threads = True
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def note(self, event: str, **kw):
        with self.lock:
            self.events.append({"event": event, "t": time.monotonic(), **kw})

    def decide(self, body: dict):
        model = body.get("model")
        with self.lock:
            self.models[model] = self.models.get(model, 0) + 1
        if self.strict and model != ss.MODEL:
            self.note("model_rejected", model=model)
            return 400
        msgs = body.get("messages") or []
        if self.fail_main and any(_MAIN.search("\n".join(_texts(m))) for m in msgs if m.get("role") == "user"):
            self.note("main_failed", model=model)
            return self.fail_main
        users = ["\n".join(_texts(m)) for m in msgs if m.get("role") == "user"]
        first = users[0] if users else ""
        sub, main = _SUB.search(first), _MAIN.search(first)
        if sub and not main:
            spec = _kv(sub.group(1))
            done, reads, sleep = _tool_results(msgs), int(spec.get("reads", "0")), float(spec.get("sleep", "5"))
            self.note("sub", id=spec.get("id"), done=done)
            if spec.get("mode", "ok").startswith("http"):
                return int(spec["mode"][4:])
            time.sleep(sleep / (reads + 1))
            if done < reads:
                return [{"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:16]}", "name": "mcp__deepassist__read",
                         "input": {"file_path": f"big_{spec.get('id')}.log", "offset": 1 + done * 500,
                                   "limit": 500}}], "tool_use"
            aid, tag, rlen = spec.get("id"), spec.get("tag", "-"), int(spec.get("rlen", "0"))
            body = f"SUB-{aid} 결과: 파트 {aid} 검토 완료 — 이슈 3건."
            if rlen:
                filler = (f"[{aid}] 로그 대조 항목 정상. " * (rlen // 18 + 1))[:rlen]
                body = f"{body} BEGIN-{aid}-{tag} {filler} END-{aid}-{tag}"
            return [{"type": "text", "text": body}], "end_turn"
        if not main:
            self.note("other")
            return [{"type": "text", "text": "ok"}], "end_turn"
        start = max(i for i, m in enumerate(msgs)
                    if m.get("role") == "user" and _MAIN.search("\n".join(_texts(m))))
        turn = msgs[start:]
        main = _MAIN.findall("\n".join(_texts(msgs[start])))[-1]
        spec = _kv(main)
        roles = ("user",) if spec.get("sysblind") == "1" else ("user", "system")
        users = ["\n".join(_texts(m)) for m in turn if m.get("role") in roles]
        n_assist = sum(1 for m in turn if m.get("role") == "assistant")
        tail_at = max((i for i, m in enumerate(turn) if m.get("role") == "assistant"), default=-1)
        notified = any("<task-notification>" in "\n".join(_texts(m))
                       for m in turn[tail_at + 1:] if m.get("role") in roles)
        joined = "\n".join(users)
        complete = sorted(a for a, t in self.tags.items()
                          if f"BEGIN-{a}-{t}" in joined and f"END-{a}-{t}" in joined)
        waves = [int(x) for x in spec.get("waves", "").split(",") if x]
        if os.environ.get("HARNESS_DUMP_MAIN"):
            with open(os.environ["HARNESS_DUMP_MAIN"], "a") as fh:
                fh.write(json.dumps({"n_assist": n_assist, "t": time.monotonic(), "messages": turn,
                                     "params": {k: v for k, v in body.items() if k not in ("messages", "system", "tools", "__beta")},
                                     "system": body.get("system"), "beta": body.get("__beta")}, ensure_ascii=False) + "\n")
        self.note("main", n_assist=n_assist, notified=notified, complete=complete,
                  seen=joined.count("<task-notification>"), got=sorted(set(_GOT.findall(joined))))
        if waves and n_assist < len(waves):
            time.sleep(float(spec.get("mhold", "0")))
            w, k0 = n_assist + 1, sum(waves[:n_assist])
            blocks = [{"type": "text", "text": f"웨이브 {w}: {waves[n_assist]}개를 띄웁니다."}]
            for k in range(waves[n_assist]):
                aid = f"W{w}A{k + 1}"
                inp = {"description": f"{aid} 한 줄", "subagent_type": spec.get("stype", "general-purpose"),
                       "run_in_background": True,
                       "prompt": f"[[SUB id={aid} sleep={spec.get('sleep', '0.5')} reads=0]] "
                                 f"도구 없이 한 줄만 출력하라 (#{k0 + k + 1})"}
                if spec.get("smodel"):
                    inp["model"] = spec["smodel"]
                blocks.append({"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:16]}", "name": "Agent",
                               "input": inp})
            return blocks, "tool_use"
        if waves and spec.get("extra") == "1" and n_assist == len(waves):
            time.sleep(float(spec.get("mhold", "0")))
            return [{"type": "text", "text": "전부 띄웠습니다. 진행 상황을 확인합니다."},
                    {"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:16]}", "name": "mcp__deepassist__read",
                     "input": {"file_path": "status.log", "offset": 1, "limit": 10}}], "tool_use"
        if n_assist == 0:
            n = int(spec.get("n", "2"))
            sleeps = spec.get("sleep", "8").split(",")
            sub_modes = spec.get("sub", "ok").split(",")
            blocks = [{"type": "text", "text": f"{n}개 파트로 나눠 병렬 검토합니다."}]
            with self.lock:
                self.tags = {chr(65 + k): uuid.uuid4().hex[:10] for k in range(n)}
            for k in range(n):
                aid = chr(65 + k)
                inp = {"description": f"part {aid} 검토", "subagent_type": "general-purpose",
                       "prompt": f"[[SUB id={aid} sleep={sleeps[min(k, len(sleeps) - 1)]} "
                                 f"reads={spec.get('reads', '0')} mode={sub_modes[min(k, len(sub_modes) - 1)]} "
                                 f"tag={self.tags[aid]} rlen={spec.get('rlen', '0')}]] "
                                 f"대용량 파일 파트 {aid}를 검토하라"}
                if spec.get("bg", "1") == "1":
                    inp["run_in_background"] = True
                blocks.append({"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:16]}", "name": "Agent",
                               "input": inp})
            return blocks, "tool_use"
        if notified or spec.get("bg", "1") != "1":
            if notified and spec.get("fup", "ok").startswith("http"):
                return int(spec["fup"][4:])
            time.sleep(float(spec.get("fhold", "0")) if notified else 0.0)
            got = sorted(set(_GOT.findall(joined)))
            tail = f" · 원문 완전 {complete}" if self.tags and spec.get("rlen", "0") != "0" else ""
            return [{"type": "text", "text": f"최종 정리: 수신 {got}{tail}"}], "end_turn"
        time.sleep(float(spec.get("hold", "0")))
        return [{"type": "text", "text": PLACEHOLDER}], "end_turn"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class Client(ss.Client):
    """`server_stability.Client`에 서브에이전트 카드 기록과 큰 read 결과를 더한다."""

    def __init__(self, *a, lines: int = 500, **k):
        super().__init__(*a, **k)
        self.lines = lines
        self.activity: list[dict] = []
        self.steers: list[tuple[str, str, object]] = []

    async def _tool(self, p: dict):
        if self.tool_delay:
            await asyncio.sleep(self.tool_delay)
        off = int((p.get("arguments") or {}).get("offset") or (p.get("arguments") or {}).get("start_line") or 1)
        out = "\n".join(f"{i:>6}\t" + "로그 " * 20 for i in range(off, off + self.lines))
        try:
            await self.send("tool_result", {"id": p.get("id"), "output": out, "success": True, "duration": 0.01})
        except Exception:  # noqa: BLE001 — 끊긴 뒤의 응답은 버린다
            pass

    async def _reader(self):
        try:
            async for raw in self.ws:
                m = json.loads(raw)
                t, p = m.get("type"), m.get("payload") or {}
                if t == "session_init":
                    self.init.set()
                elif t == "tool_request":
                    self.tool_requests += 1
                    asyncio.create_task(self._tool(p))
                elif t == "sdk_transcript_append":
                    self.acks += 1
                    await self.send("sdk_transcript_ack", {"id": p.get("id"), "ok": True,
                                                           "synced_offset": p.get("next_offset")})
                elif t == "agent_activity":
                    self.activity.append(p)
                elif t == "agent_complete":
                    self.completes.append(time.monotonic())
                    self.complete_payloads.append(p)
                    self._done.set()
                elif t == "error":
                    self.errors.append(p)
                elif t == "status_update":
                    self.statuses.append((time.monotonic(), str(p.get("message") or "")))
                elif t == "steer_status":
                    self.steers.append((str(p.get("id")), str(p.get("state")), p.get("reason")))
        except ss.websockets.ConnectionClosed as e:
            self.closed_code = e.rcvd.code if e.rcvd else None
        finally:
            self._done.set()

    async def start_turn(self, spec: str, prompt: str = "큰 로그 파일을 병렬로 검토해줘"):
        self.turn_n += 1
        self._done.clear()
        await self.send("user_message", {
            "prompt": f"{prompt} {spec}", "workspace": "/home/u/proj", "os": "linux",
            "client_turn": self.turn_n, "provider_config": {"provider": "vLLM", "model": ss.MODEL}})

    def ended(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for a in self.activity:
            if a.get("event") == "end":
                out[str(a.get("agent_id"))] = str(a.get("status"))
        return out

    def started(self) -> set[str]:
        return {str(a.get("agent_id")) for a in self.activity if a.get("event") == "start"}


def _letters(n: int) -> list[str]:
    return [chr(65 + k) for k in range(n)]


async def _turn(c: Client, spec: str, timeout: float) -> dict:
    before = len(c.completes)
    t0 = time.monotonic()
    await c.start_turn(spec)
    while len(c.completes) == before and time.monotonic() - t0 < timeout and c.closed_code is None:
        c._done.clear()
        if len(c.completes) != before:
            break
        await c.wait_complete(max(0.05, timeout - (time.monotonic() - t0)))
    resp = c.complete_payloads[-1].get("response", "") if len(c.completes) > before else None
    return {"ok": len(c.completes) > before, "secs": time.monotonic() - t0, "response": resp or ""}


def _check_turn(rep: ss.Report, sc: str, c: Client, r: dict, n: int, *, expect: list[str] | None = None):
    expect = _letters(n) if expect is None else expect
    rep.check(sc, "agent_complete 도달", r["ok"], f"{r['secs']:.1f}s")
    rep.check(sc, "예고문으로 끝나지 않음", PLACEHOLDER not in r["response"], r["response"][:80])
    rep.check(sc, f"최종 답변이 결과 {expect} 반영", f"수신 {expect}" in r["response"], r["response"][:80])
    ended, started = c.ended(), c.started()
    rep.check(sc, "서브에이전트 카드 전부 종료", started and set(ended) >= started,
              f"start={len(started)} end={sorted(ended.values())}")
    rep.check(sc, "오류 프레임 없음", not c.errors, json.dumps(c.errors, ensure_ascii=False)[:200])


async def sc_coalesced(server, rep, a):
    """같은 길이 n개 — 알림이 한꺼번에 도착해 CLI가 하나의 모델 호출로 묶는다(신고 증상의 재현 조건)."""
    sc = "coalesced"
    c = Client(server.url, "H2001", tool_delay=0.1)
    await c.connect()
    r = await _turn(c, f"[[MAIN n={a.n} sleep={a.sleep} reads=2]]", a.timeout)
    _check_turn(rep, sc, c, r, a.n)
    rep.check(sc, "agent_complete 정확히 1회", len(c.completes) == 1, f"{len(c.completes)}")
    await c.close()
    ss.check_settled(rep, sc, await ss.settle(server))


async def sc_staggered(server, rep, a):
    """서로 다른 길이 — 알림이 따로 와서 매번 후속 답변이 생긴다(종전에도 통과하던 경로의 회귀 방어)."""
    sc = "staggered"
    c = Client(server.url, "H2002", tool_delay=0.1)
    await c.connect()
    r = await _turn(c, "[[MAIN n=3 sleep=4,9,14 reads=1]]", a.timeout)
    _check_turn(rep, sc, c, r, 3)
    await c.close()
    ss.check_settled(rep, sc, await ss.settle(server))


async def sc_early(server, rep, a):
    """메인이 예고문을 쓰는 도중(hold)에 서브에이전트가 먼저 끝난다 — 알림이 첫 ResultMessage보다 먼저 온다."""
    sc = "early"
    c = Client(server.url, "H2003", tool_delay=0.05)
    await c.connect()
    r = await _turn(c, "[[MAIN n=2 sleep=2,2 reads=0 hold=6]]", a.timeout)
    _check_turn(rep, sc, c, r, 2)
    await c.close()
    ss.check_settled(rep, sc, await ss.settle(server))


async def sc_failed(server, rep, a):
    """하나는 LLM 400으로 실패 — 실패 알림도 알림이다. 나머지 결과로 답하고, 실패 카드가 닫힌다."""
    sc = "failed"
    c = Client(server.url, "H2004", tool_delay=0.05)
    await c.connect()
    r = await _turn(c, "[[MAIN n=3 sleep=6 reads=1 sub=ok,http400,ok]]", a.timeout)
    rep.check(sc, "agent_complete 도달", r["ok"], f"{r['secs']:.1f}s")
    rep.check(sc, "예고문으로 끝나지 않음", PLACEHOLDER not in r["response"], r["response"][:80])
    rep.check(sc, "성공한 둘의 결과 반영", "'A'" in r["response"] and "'C'" in r["response"], r["response"][:80])
    ended, started = c.ended(), c.started()
    rep.check(sc, "서브에이전트 카드 전부 종료", started and set(ended) >= started,
              f"start={len(started)} end={sorted(ended.values())}")
    await c.close()
    ss.check_settled(rep, sc, await ss.settle(server))


async def sc_foreground(server, rep, a):
    """`run_in_background` 생략 대신 False — 포그라운드 병렬. 완료는 Agent ToolResult로 온다."""
    sc = "foreground"
    c = Client(server.url, "H2005", tool_delay=0.05)
    await c.connect()
    r = await _turn(c, "[[MAIN n=2 sleep=4 reads=1 bg=0]]", a.timeout)
    _check_turn(rep, sc, c, r, 2)
    await c.close()
    ss.check_settled(rep, sc, await ss.settle(server))


async def sc_stop(server, rep, a):
    """서브에이전트를 기다리는 중 중지 — 즉시 agent_complete 1회, CLI·서브에이전트가 함께 정리된다."""
    sc = "stop"
    c = Client(server.url, "H2006", tool_delay=0.05)
    await c.connect()
    await c.start_turn("[[MAIN n=3 sleep=30 reads=1]]")
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30 and not any("기다리는 중" in m for _, m in c.statuses):
        await asyncio.sleep(0.1)
    rep.check(sc, "게이트 보류 상태 진입", any("기다리는 중" in m for _, m in c.statuses))
    ts = time.monotonic()
    await c.send("stop_request", {})
    ok = await c.wait_complete(15)
    rep.check(sc, "중지 후 agent_complete", ok and len(c.completes) == 1,
              f"{(c.completes[0] - ts) if c.completes else -1:.2f}s · {len(c.completes)}회")
    rep.check(sc, "stopped 표시", bool(c.complete_payloads and c.complete_payloads[0].get("stopped")))
    await asyncio.sleep(3)
    rep.check(sc, "중지 뒤 추가 agent_complete 없음", len(c.completes) == 1, f"{len(c.completes)}")
    await c.close()
    ss.check_settled(rep, sc, await ss.settle(server, 40))


async def sc_resume(server, rep, a):
    """병렬 턴 뒤 같은 세션에서 다음 턴 — resume이 정상이고 지난 결과를 잃지 않는다."""
    sc = "resume"
    c = Client(server.url, "H2007", tool_delay=0.05)
    await c.connect()
    r1 = await _turn(c, f"[[MAIN n=3 sleep={a.sleep} reads=1]]", a.timeout)
    _check_turn(rep, sc, c, r1, 3)
    r2 = await _turn(c, "[[MAIN n=2 sleep=3 reads=0]]", a.timeout)
    rep.check(sc, "둘째 턴 agent_complete", r2["ok"], f"{r2['secs']:.1f}s")
    rep.check(sc, "둘째 턴도 예고문으로 끝나지 않음", PLACEHOLDER not in r2["response"], r2["response"][:80])
    rep.check(sc, "agent_complete 정확히 2회", len(c.completes) == 2, f"{len(c.completes)}")
    await c.close()
    ss.check_settled(rep, sc, await ss.settle(server))


async def sc_multi(server, rep, a):
    """여러 사용자가 동시에 병렬 서브에이전트 턴 — 세션 간 섞임·한 세션의 게이트가 남을 닫지 않는가."""
    sc = "multi"
    cs = [Client(server.url, f"H21{i:02d}", tool_delay=0.05) for i in range(a.clients)]
    await asyncio.gather(*(c.connect() for c in cs))
    rs = await asyncio.gather(*(_turn(c, f"[[MAIN n=3 sleep={a.sleep} reads=2]]", a.timeout) for c in cs))
    good = sum(1 for c, r in zip(cs, rs) if r["ok"] and "수신 ['A', 'B', 'C']" in r["response"]
               and len(c.completes) == 1)
    rep.check(sc, f"{a.clients}명 모두 최종 답변 · agent_complete 1회", good == a.clients,
              f"{good}/{a.clients} · " + " | ".join(r["response"][:30] for r in rs))
    rep.check(sc, "카드 전부 종료", all(c.started() and set(c.ended()) >= c.started() for c in cs))
    for c in cs:
        await c.close()
    ss.check_settled(rep, sc, await ss.settle(server, 40))


def _main_events(llm, since: float) -> list[dict]:
    with llm.lock:
        return [e for e in llm.events if e["event"] == "main" and e["t"] >= since]


def _check_harvest(rep, sc, c, r, llm, t0, n, *, via_model: bool = True):
    ids = _letters(n)
    tags = dict(llm.tags)
    evs = _main_events(llm, t0)
    seen = sorted({a for e in evs if e["notified"] for a in e["complete"]})
    rep.check(sc, "agent_complete 도달", r["ok"], f"{r['secs']:.1f}s")
    rep.check(sc, "예고문으로 끝나지 않음", PLACEHOLDER not in r["response"], r["response"][:80])
    ended, started = c.ended(), c.started()
    rep.check(sc, f"서브에이전트 카드 {n}개 모두 done", len(started) == n and sorted(ended.values()) == ["done"] * n,
              f"start={len(started)} end={sorted(ended.values())}")
    if via_model:
        rep.check(sc, f"메인 모델이 알림으로 {n}개 보고 원문을 **잘림 없이** 받음", seen == ids,
                  f"완전 수신={seen} · 알림 후속 호출 {sum(1 for e in evs if e['notified'])}회")
        rep.check(sc, "최종 답변이 모든 보고를 반영", f"원문 완전 {ids}" in r["response"], r["response"][:120])
    else:
        missing = [a for a in ids if f"BEGIN-{a}-{tags[a]}" not in r["response"]
                   or f"END-{a}-{tags[a]}" not in r["response"]]
        rep.check(sc, "후속 답변 실패 → 서버 수집분으로 모든 보고 원문을 답변에 보강", not missing,
                  f"누락={missing} · 응답 {len(r['response'])}자")
    rep.check(sc, "오류 프레임 없음" if via_model else "오류 프레임은 후속 실패 사유만",
              not c.errors if via_model else all("400" in json.dumps(e) for e in c.errors),
              json.dumps(c.errors, ensure_ascii=False)[:160])


async def _harvest(server, rep, a, sc, emp, spec, n, *, via_model=True, llm=None):
    c = Client(server.url, emp, tool_delay=0.05)
    await c.connect()
    t0 = time.monotonic()
    r = await _turn(c, spec, a.timeout)
    _check_harvest(rep, sc, c, r, llm, t0, n, via_model=via_model)
    await c.close()
    ss.check_settled(rep, sc, await ss.settle(server))


async def sc_harvest(server, rep, a):
    """4개가 한꺼번에 끝나며 각자 3000자 보고 — 묶인 알림 속 보고가 전부·온전히 모델에 닿는가."""
    await _harvest(server, rep, a, "harvest", "H2201", "[[MAIN n=4 sleep=8 reads=1 rlen=3000]]", 4, llm=a.llm)


async def sc_harvest_big(server, rep, a):
    """3개가 각자 200KB 보고 — 큰 보고도 알림·stdout 프레임을 지나 잘림 없이 오는가(`SDK_MAX_BUFFER_BYTES`)."""
    await _harvest(server, rep, a, "harvest_big", "H2202", "[[MAIN n=3 sleep=8 reads=0 rlen=200000]]", 3, llm=a.llm)


async def sc_harvest_slow_followup(server, rep, a):
    """후속 답변을 쓰는 6초 사이에 다음 에이전트가 끝난다 — 생성 중 도착한 알림도 회수되는가."""
    await _harvest(server, rep, a, "harvest_slow_followup", "H2203",
                   "[[MAIN n=3 sleep=4,8,12 reads=0 rlen=2000 fhold=6]]", 3, llm=a.llm)


async def sc_harvest_fallback(server, rep, a):
    """알림 뒤 후속 답변이 LLM 400으로 실패 — 서버가 알림 summary로 답변을 보강하는가(모델 무의존 안전망)."""
    await _harvest(server, rep, a, "harvest_fallback", "H2204",
                   "[[MAIN n=2 sleep=6 reads=0 rlen=1500 fup=http400]]", 2, via_model=False, llm=a.llm)


async def sc_steer_wait(server, rep, a):
    """서브에이전트를 기다리는 중 사용자가 추가 지시를 보낸다 — 추가 지시가 CLI 큐를 지나 `completed`로 마감되고(tap이 lifecycle을
    받는다) 서브에이전트 결과도 모두 반영되며, 입력을 닫은 뒤 SDK가 턴을 끝낸다."""
    sc = "steer_wait"
    c = Client(server.url, "H2301", tool_delay=0.05)
    await c.connect()
    await c.start_turn("[[MAIN n=2 sleep=10 reads=0]]")
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30 and not any("기다리는 중" in m for _, m in c.statuses):
        await asyncio.sleep(0.1)
    sid = uuid.uuid4().hex
    await c.send("user_steer", {"id": sid, "prompt": "보안 관련 항목을 먼저 정리해 줘"})
    ok = await c.wait_complete(a.timeout)
    states = [st for i, st, _ in c.steers if i == sid]
    reasons = [r for i, st, r in c.steers if i == sid and st in ("rejected", "dropped")]
    resp = c.complete_payloads[-1].get("response", "") if c.complete_payloads else ""
    rep.check(sc, "agent_complete 정확히 1회", ok and len(c.completes) == 1, f"{len(c.completes)}")
    if "gate_blind" in a.faults:
        rep.check(sc, "게이트 맹목: 추가 지시는 조용히 사라지지 않고 turn_ending으로 거절(클라가 다음 메시지로 다시 보낸다)",
                  states == ["rejected"] and reasons == ["turn_ending"], f"{states} {reasons}")
    else:
        rep.check(sc, "추가 지시 accepted → completed", states[:1] == ["accepted"] and states[-1:] == ["completed"],
                  f"{states}")
    rep.check(sc, "서브에이전트 결과 모두 반영", "수신 ['A', 'B']" in resp, resp[:80])
    rep.check(sc, "오류 프레임 없음", not c.errors, json.dumps(c.errors, ensure_ascii=False)[:160])
    await c.close()
    ss.check_settled(rep, sc, await ss.settle(server))


async def sc_disconnect_wait(server, rep, a):
    """서브에이전트 3개가 도는 중 소켓을 끊는다 — 턴이 취소되고 CLI(서브에이전트 포함)·기록이 회수되며, 곁의 세션은 영향이 없다."""
    sc = "disconnect_wait"
    other = Client(server.url, "H2401", tool_delay=0.05)
    victim = Client(server.url, "H2402", tool_delay=0.05)
    await asyncio.gather(other.connect(), victim.connect())
    await victim.start_turn("[[MAIN n=3 sleep=40 reads=1]]")
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30 and not any("기다리는 중" in m for _, m in victim.statuses):
        await asyncio.sleep(0.1)
    rep.check(sc, "게이트 보류 상태 진입", any("기다리는 중" in m for _, m in victim.statuses))
    cli_before = len(server.cli_children())
    await victim.close()
    r = await _turn(other, "[[MAIN n=2 sleep=3 reads=0]]", a.timeout)
    rep.check(sc, "끊은 뒤 곁 세션의 병렬 턴 정상", r["ok"] and "수신 ['A', 'B']" in r["response"], r["response"][:60])
    await other.close()
    s = await ss.settle(server, 40)
    rep.check(sc, "끊기 전 CLI가 떠 있었다", cli_before >= 1, f"cli={cli_before}")
    ss.check_settled(rep, sc, s)


async def sc_custom(server, rep, a):
    """`--spec`의 메인 각본 그대로 한 턴 — 규모·소요·LLM 포화(`--llm-slots`)를 운영 상수 그대로 재현한다.

    예) 10개가 진행을 계속 보고하며 65분 일한다(2026-11-10 — 1.2.9까지는 첫 결과 뒤 3600s 벽시계 상한이 60분에 전부 끊었다):
        --only custom --spec "[[MAIN n=10 sleep=3900 reads=120]]" --timeout 4500 --tool-timeout 300
    """
    sc = "custom"
    a.llm.strict = _kv(_MAIN.search(a.spec).group(1)).get("strict") == "1"
    a.llm.models.clear()
    a.llm.fail_main = int(_kv(_MAIN.search(a.spec).group(1)).get("mfail", "0"))
    c = Client(server.url, "H2999", tool_delay=0.1)
    await c.connect()
    r = await _turn(c, a.spec, a.timeout)
    spec = _kv(_MAIN.search(a.spec).group(1))
    waves = [int(x) for x in spec.get("waves", "").split(",") if x]
    expect = sorted(f"W{w + 1}A{k + 1}" for w, m in enumerate(waves) for k in range(m)) if waves else None
    _check_turn(rep, sc, c, r, int(spec.get("n", "2")), expect=expect)
    mains = [e for e in a.llm.events if e["event"] == "main"]
    print(f"  LLM 호출 모델: {a.llm.models}", flush=True)
    print("  메인 호출: " + " | ".join(f"#{e['n_assist']} 알림{e['seen']} 수신{len(e['got'])}" for e in mains), flush=True)
    rep.check(sc, "agent_complete 정확히 1회", len(c.completes) == 1, f"{len(c.completes)}")
    print(f"  카드 종료: {sorted(c.ended().values())} · 상태 안내: {[m for _, m in c.statuses][:5]}", flush=True)
    await c.close()
    ss.check_settled(rep, sc, await ss.settle(server, 60))


SCENARIOS = {"coalesced": sc_coalesced, "staggered": sc_staggered, "early": sc_early, "failed": sc_failed,
             "foreground": sc_foreground, "stop": sc_stop, "resume": sc_resume, "multi": sc_multi,
             "harvest": sc_harvest, "harvest_big": sc_harvest_big,
             "harvest_slow_followup": sc_harvest_slow_followup, "harvest_fallback": sc_harvest_fallback,
             "steer_wait": sc_steer_wait, "disconnect_wait": sc_disconnect_wait, "custom": sc_custom}


_FAULT_SITE = """
import sys
sys.path.insert(0, {root!r})
from deepassist import orchestrator as _o
_faults = {faults!r}
if "gate_blind" in _faults:
    async def _blind(session, *, idle_seconds=0.0):
        return None
    _o.Orchestrator._end_gate = staticmethod(_blind)
if "no_state" in _faults:
    _o._note_cli_state = lambda session, data: None
if "no_bookkeeping" in _faults:
    _orig = _o.Orchestrator._translate
    async def _translate(self, session, msg):
        rp = await _orig(self, session, msg)
        if isinstance(rp, dict):
            rp["bookkeeping"] = False
        return rp
    _o.Orchestrator._translate = _translate
print("harness fault injected:", sorted(_faults), file=sys.stderr, flush=True)
"""
FAULTS = ("gate_blind", "no_state", "no_bookkeeping")


def _fault_env(faults: list[str], home: Path) -> dict:
    """SDK·CLI 변화로 **우리 판정이 틀리는 상황**을 서버 프로세스에 주입한다(`sitecustomize`). 제품 코드에는 손대지 않는다.

    - `gate_blind` — `_end_gate`가 언제나 "남은 일 없음"(CLI가 신호 이름·순서를 바꿔 장부가 전부 빗나간 최악).
    - `no_state` — CLI가 `session_state_changed`를 내지 않는다(opt-in 노브가 사라진 경우).
    - `no_bookkeeping` — CLI가 알림 병합의 빈 결과 형태를 바꿔 `bookkeeping`으로 가려내지 못한다.
    결과를 잃지 않으면 판정이 틀려도 SDK가 실행 종료를 정한다는 설계(`orchestrator._SETTLE_STREAM_SECONDS` 머리말)가 선 것이다.
    """
    if not faults:
        return {}
    d = home / "fault-site"
    d.mkdir(parents=True, exist_ok=True)
    (d / "sitecustomize.py").write_text(_FAULT_SITE.format(root=str(ss.ROOT), faults=sorted(faults)))
    return {"PYTHONPATH": str(d)}


async def main(a) -> int:
    extra = dict(kv.partition("=")[::2] for kv in a.env)
    popen = ss.subprocess.Popen

    def with_env(*pa, **pk):
        pk["env"] = {**(pk.get("env") or {}), **extra}
        return popen(*pa, **pk)
    ss.subprocess.Popen = with_env
    home = Path(tempfile.mkdtemp(prefix="deepassist-subagent-"))
    faults = list(FAULTS) if a.fault == "all" else [f for f in a.fault.split(",") if f]
    unknown = [f for f in faults if f not in FAULTS]
    if unknown:
        raise SystemExit(f"모르는 --fault: {unknown} (가능: {', '.join(FAULTS)}, all)")
    extra.update(_fault_env(faults, home))
    a.faults = faults
    llm = ScriptedLLM()
    if a.llm_slots:
        slots, decide = threading.Semaphore(a.llm_slots), llm.decide

        def limited(body):
            with slots:
                return decide(body)
        llm.decide = limited
    a.llm = llm
    server = ss.Server(llm.port, home, a.tool_timeout)
    rep = ss.Report()
    names = a.only.split(",") if a.only else [n for n in SCENARIOS if n != "custom"]
    if "custom" in names and not a.spec:
        raise SystemExit("--only custom에는 --spec \"[[MAIN …]]\"이 필요하다")
    if faults and "harness fault injected" not in server.log_text():
        raise SystemExit(f"--fault {faults}가 서버에 주입되지 않았다 — {server.log_path}")
    try:
        for run in range(a.runs):
            for name in names:
                print(f"\n== {name} (run {run + 1}/{a.runs})", flush=True)
                await SCENARIOS[name](server, rep, a)
    finally:
        server.stop()
        log = server.log_text() if not server.log.closed else server.log_path.read_text(errors="replace")
        llm.close()
    bad = [l for l in log.splitlines() if "Traceback" in l or "was never retrieved" in l]
    rep.check("server", "서버 로그에 Traceback·미회수 예외 없음", not bad, bad[0][:200] if bad else "")
    fails = [r for r in rep.rows if not r["ok"]]
    print(f"\n결과: {len(rep.rows) - len(fails)}/{len(rep.rows)} 통과 · 서버 로그 {server.log_path}")
    if a.json:
        Path(a.json).write_text(json.dumps(rep.rows, ensure_ascii=False, indent=1))
    return 1 if fails else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default="", help="쉼표로 구분한 시나리오: " + ",".join(SCENARIOS))
    ap.add_argument("--runs", type=int, default=1, help="시나리오 반복 수(불량률 측정)")
    ap.add_argument("--n", type=int, default=3, help="coalesced의 서브에이전트 수")
    ap.add_argument("--sleep", default="9", help="coalesced·resume·multi의 서브에이전트 소요(초)")
    ap.add_argument("--clients", type=int, default=3, help="multi의 동시 접속 수")
    ap.add_argument("--timeout", type=float, default=240)
    ap.add_argument("--tool-timeout", type=float, default=120)
    ap.add_argument("--env", action="append", default=[], help="서버에 줄 환경변수 KEY=VALUE(반복 가능)")
    ap.add_argument("--fault", default="", help="판정 고장 주입(쉼표): " + ",".join(FAULTS) + " 또는 all")
    ap.add_argument("--spec", default="", help="custom 시나리오의 메인 각본(예: \"[[MAIN n=10 sleep=120 reads=3]]\")")
    ap.add_argument("--llm-slots", type=int, default=0,
                    help="가짜 LLM이 동시에 처리하는 요청 수(vLLM 포화 흉내 — 나머지는 바이트 없이 줄 선다). 0=무제한")
    ap.add_argument("--json", default="")
    sys.exit(asyncio.run(main(ap.parse_args())))
