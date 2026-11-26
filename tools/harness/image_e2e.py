#!/usr/bin/env python3
"""이미지 입력 실검증 — 실제 서버 · 실제 SDK/CLI · **실제 확장 코드로 도구를 실행하는 클라** · 가짜 비전 LLM.

    가짜 클라(node — 확장의 ToolExecutor · capToolResult · parseImageSupport · savePastedImage) ──WS──▶ 실제 DeepAssist 서버
        ──▶ 실제 SDK · CLI ──▶ 가짜 비전 LLM(받은 이미지를 디코드해 가운데 색으로 숫자를 읽는다)

설계: `docs/design/image-input.html` §12 · §13. 단계마다 "의도대로 되는가"와 "켜도 기존 동작이 그대로인가"를 같은 서버로 잰다.

시나리오 (서버 설정별로 서버를 따로 띄운다)
    A  DEEPASSIST_VISION_MODELS='["*"]'
       E1   첨부한 PNG를 모델이 read → 숫자를 맞힌다 · 턴 요약에 "이미지 1장"
       E1j  JPEG도 같다
       E4   모델이 `[Image: source: …]` 서버 경로를 다시 read → 서버가 가로채 이미지로 돌려준다(클라로 위임하지 않는다, D13)
       E6   약 4.5MB PNG(압축 안 되는 잡음) → WS 프레임 · CLI 재인코딩 · 숫자
       E7   메인이 서브에이전트에게 맡기고 서브가 첨부 이미지를 read → 서브가 숫자를 읽고 메인이 받는다
       E8   E6 크기 이미지를 3개 클라가 동시에 read → 모두 맞히고 루프 지연 경고 없음
       P1   (2단계) 붙여넣기 저장(확장의 savePastedImage) → 첨부 → 모델이 read → 숫자  (--paste를 주면)
       T1   이미지가 없는 텍스트 read 턴 — 켠 서버에서도 결과가 종전과 같다(이미지 블록 없음 · 오류 없음)
       M1   한 턴에 이미지 3장 병렬 read → 모두 이미지 · CLI 세션 기록의 가장 큰 줄이 한 줄 상한(4MiB) 안
    B  VISION_MODELS='["other-model"]'(이 턴의 모델이 목록 밖)
       E2   서버가 광고는 하지만 이미지를 넘기지 않고 이유를 붙인다 → 모델은 숫자를 못 읽는다
    C  VISION_MODELS 비움(기능 꺼짐 — 운영 기본)
       E3   광고 없음 → 확장이 종전대로 "바이너리"로 거부 → 모델은 숫자를 못 읽는다(음성 대조)
    D  VISION_MODELS='["*"]' · DEEPASSIST_IMAGE_MAX_BYTES=200000
       E5   상한을 넘는 이미지 → 확장이 읽지 않고 이유를 돌려준다
    S  VISION_MODELS=[MODEL] · 클라가 고를 수 있는 모델 MODEL · text-only(가짜 업스트림은 text-only에 이미지가 오면 400)
       S1   한 대화에서 비전 모델 → text-only → 비전 모델 — 2턴은 기록의 이미지로 400(설계 Q3)이 오류로 도달 · 3턴에서 이어진다
       S2   동시 6클라(비전 3 · text-only 3) — 세션 간 모델 판정이 섞이지 않는다
       S3   이미지 턴 도중 추가 지시(user_steer) — 전달되고 이미지 결과는 그대로
    W  VISION_MODELS='["*"]' · 가짜 클라가 os=windows · Windows 모양 경로(드라이브 문자 · 백슬래시 · 한글 · 공백 — `WIN_PASTED` · `WIN_PHOTO`)
       W1   서버가 위임한 file_path가 슬래시 표기의 Windows 경로 그대로 · 이미지 · 숫자
       W2   두 장 병렬 · W3 서버 스풀 재참조 · W4 서브에이전트 — 서버가 Windows 경로를 스풀로 오인하지 않는다
       (Windows 자체는 재지 않는다 — `docs/ops/image-input-windows-test.html`)

가짜 업스트림의 사용량은 base64를 세지 않고 이미지 한 장을 1,500토큰으로 센다(`E2EVision._stream` — 바이트/4로 세면 CLI가 자동
압축해 기록의 이미지가 사라진다). `E2E_DUMP_DIR`를 주면 업스트림 요청 본문을 모두 남긴다.

판정 끝에 서버 로그의 Traceback · ERROR · 루프 지연 경고를 본다.

실행 (리포 루트, fastapi·uvicorn·websockets·claude-agent-sdk·psutil·Pillow · node 20+ · deepassist-vscode/node_modules)
    python tools/harness/image_e2e.py
    python tools/harness/image_e2e.py --only A --keep-log /tmp/img-e2e
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import image_phase0 as ip  # noqa: E402
import server_stability as ss  # noqa: E402

CLIENT = Path(__file__).resolve().parent / "image_e2e_client.js"
_MODE = re.compile(r"\[\[E2E mode=(\w+)\]\]")
_SUBP = re.compile(r"\[\[SUB file=(.+?)\]\]")
_SOURCE = re.compile(r"\[Image: source: ([^\]]+)\]")
_ATTACHED = re.compile(r"## 첨부된 파일/폴더[^\n]*\n(?:[^\n]*\n)*?- (\S[^\n]*)")


def _tid() -> str:
    """도구 호출 id — 호출마다 새로 만든다. 같은 id를 다시 쓰면 이어지는 대화(resume)에서 CLI가 그 호출을
    `[Tool use interrupted]`로 기록하고 결과를 버린다(2026-11-17 실제 VSCode 하네스에서 확인 — 실제 모델은 매번 새 id를 낸다)."""
    import uuid
    return f"toolu_{uuid.uuid4().hex[:20]}"


def _attached_all(text: str) -> list[str]:
    """첨부 절의 `- 경로` 줄을 모두 — `_ATTACHED`는 첫 줄만 잡는다. 절들은 빈 줄로 이어진다(`_augment_prompt`)."""
    i = text.find("## 첨부된 파일/폴더")
    out: list[str] = []
    for ln in text[i:].splitlines()[1:] if i >= 0 else []:
        if ln.startswith("- "):
            out.append(ln[2:].strip())
        elif out and ln.strip():
            break
    return out


def _results_text(results: list) -> str:
    return json.dumps(results, ensure_ascii=False)


def e2e_answer(body: dict) -> tuple[list[dict], str]:
    """가짜 비전 모델의 각본. **이번 턴**만 본다 — 이어지는 대화(resume)에는 앞 턴의 메시지 · 도구 결과가 함께 실려 온다.
    표식은 **마지막 것**을 쓴다 — 앞 턴이 응답 없이 실패하면 CLI가 그 사용자 메시지와 이번 메시지를 한 메시지로 합쳐 보낸다(실측).

    이번 턴의 시작 = 표식(`[[E2E` · `[[SUB`)이 있는 마지막 사용자 메시지. 서브에이전트의 요청은 첫 메시지가 `[[SUB`다.
    """
    all_msgs = body.get("messages") or []
    start = 0
    for i, m in enumerate(all_msgs):
        if (m.get("role") == "user" and re.search(r"\[\[(E2E|SUB) ", ip._texts(m))
                and not any(b.get("type") == "tool_result" for b in ip._blocks(m))):
            start = i
    msgs = all_msgs[start:]
    first = ip._texts(msgs[0]) if msgs else ""
    last = msgs[-1] if msgs else {}
    results = [b for m in msgs if m.get("role") == "user" for b in ip._blocks(m) if b.get("type") == "tool_result"]
    last_results = [b for b in ip._blocks(last) if b.get("type") == "tool_result"] if last.get("role") == "user" else []
    sub = _SUBP.search(first)
    modes = _MODE.findall(first)
    mode = modes[-1] if modes else "read"
    if sub:
        if not results:
            return [{"type": "tool_use", "id": _tid(), "name": ip.TOOL, "input": {"file_path": sub.group(1)}}], "tool_use"
        codes = [i["code"] for i in ip._describe(ip._images_in(last_results)) if i["code"] is not None]
        return [{"type": "text", "text": f"숫자: {codes[0]}" if codes else "이미지 없음"}], "end_turn"
    attached = _ATTACHED.search(first)
    target = attached.group(1).strip() if attached else ""
    if mode == "recall":
        earlier = [i["code"] for i in ip._describe(ip._images_in(all_msgs[:start])) if i["code"] is not None]
        return [{"type": "text", "text": f"기억한 숫자: {','.join(map(str, earlier)) or '없음'} · 이미지 {len(earlier)}장"}], "end_turn"
    if mode == "slow":
        if not results:
            return [{"type": "tool_use", "id": _tid(), "name": ip.TOOL, "input": {"file_path": target}}], "tool_use"
        if len(results) == 1:
            time.sleep(4)
            return [{"type": "tool_use", "id": _tid(), "name": ip.TOOL, "input": {"file_path": target}}], "tool_use"
        later = json.dumps([m for m in msgs[1:] if m.get("role") == "user"], ensure_ascii=False)
        codes = [i["code"] for i in ip._describe(ip._images_in(results)) if i["code"] is not None]
        return [{"type": "text", "text": f"숫자: {codes[0] if codes else '없음'} · 이미지 {len(codes)}장 · "
                 f"추가 지시 {'반영' if '[[STEER]]' in later else '없음'}"}], "end_turn"
    if mode == "multi":
        if not results:
            return [{"type": "tool_use", "id": _tid(), "name": ip.TOOL, "input": {"file_path": t}}
                    for t in _attached_all(first)], "tool_use"
        codes = [i["code"] for i in ip._describe(ip._images_in(last_results)) if i["code"] is not None]
        return [{"type": "text", "text": f"숫자들: {','.join(map(str, codes)) or '없음'} · 결과 {len(last_results)}개"}], "end_turn"
    if mode == "agent":
        found = re.search(r"숫자: (\d+)", json.dumps(last, ensure_ascii=False)) if last.get("role") == "user" else None
        if found:
            return [{"type": "text", "text": f"최종 정리 — 서브에이전트가 읽은 숫자: {found.group(1)}"}], "end_turn"
        if last_results:
            return [{"type": "text", "text": "서브에이전트의 결과를 기다린다."}], "end_turn"
        return [{"type": "tool_use", "id": _tid(), "name": "Agent", "input": {
            "description": "이미지 확인", "subagent_type": "general-purpose",
            "prompt": f"첨부 이미지의 숫자를 읽어 보고하라. [[SUB file={target}]]"}}], "tool_use"
    if not results:
        if not target:
            return [{"type": "text", "text": "ok — 첨부 없음"}], "end_turn"
        return [{"type": "tool_use", "id": _tid(), "name": ip.TOOL, "input": {"file_path": target}}], "tool_use"
    if not last_results:
        return [{"type": "text", "text": "ok"}], "end_turn"
    codes = [i["code"] for i in ip._describe(ip._images_in(last_results)) if i["code"] is not None]
    text = _results_text(last_results)
    if mode == "reread" and len(results) == 1:
        src = _SOURCE.search(text)
        if src:
            return [{"type": "tool_use", "id": _tid(), "name": ip.TOOL, "input": {"file_path": src.group(1)}}], "tool_use"
        return [{"type": "text", "text": "재참조할 경로 없음"}], "end_turn"
    if codes:
        prefix = "재참조 " if mode == "reread" else ""
        return [{"type": "text", "text": f"{prefix}숫자: {codes[0]}"}], "end_turn"
    reason = re.search(r"\(([^()]*이미지[^()]*전달하지 않았다[^()]*)\)", text)
    body = re.sub(r"\\[nt]", " ", re.sub(r"\s+", " ", text))
    return [{"type": "text", "text": "이미지 없음 — " + (reason.group(1) if reason else body[:400])}], "end_turn"


SKILL_MARK = "SKILLMARK-K"


def _e2e_answer_with_skill(body: dict) -> tuple[list[dict], str]:
    """스킬 본문(`SKILL_MARK`)이 이번 턴 요청에 실려 왔으면 최종 답에 `[스킬 적용]`을 붙인다 — 스킬 + 첨부 턴의 실측용."""
    blocks, stop = e2e_answer(body)
    msgs = body.get("messages") or []
    if stop == "end_turn" and blocks and blocks[0].get("type") == "text" and SKILL_MARK in json.dumps(msgs[-3:], ensure_ascii=False):
        blocks = [{**blocks[0], "text": "[스킬 적용] " + blocks[0]["text"]}] + blocks[1:]
    return blocks, stop


ip.answer_for = _e2e_answer_with_skill

NO_VISION = {"text-only"}
REJECTS: list[dict] = []


class E2EVision(ip.FakeVision):
    """비전을 못 보는 모델(`NO_VISION`)에 이미지가 실려 오면 업스트림처럼 400을 낸다 — 설계 Q3(대화 도중 모델 전환)를 잰다.
    실제 vLLM · LiteLLM의 문구는 미확인이다(설계 D12) — 여기 문구는 흉내다."""

    def do_POST(self):
        import io
        raw = self.rfile.read(int(self.headers.get("content-length") or 0))
        body = json.loads(raw or b"{}")
        dump = __import__("os").environ.get("E2E_DUMP_DIR")
        if dump:
            Path(dump).mkdir(parents=True, exist_ok=True)
            (Path(dump) / f"{time.time_ns()}-{self.path.strip('/').replace('/', '_')}.json").write_bytes(raw)
        if "count_tokens" not in self.path and body.get("model") in NO_VISION and ip._images_in(body):
            with ip.REC.lock:
                REJECTS.append({"model": body.get("model"), "images": len(ip._images_in(body))})
            return self._json(400, {"type": "error", "error": {
                "type": "invalid_request_error", "message": f"{body.get('model')} is not a multimodal model"}})
        self.rfile = io.BytesIO(raw)
        return super().do_POST()

    def _stream(self, body, blocks, stop, tokens):
        """사용량을 실제 모델에 가깝게 — base64 본문을 바이트로 세지 않고 이미지 한 장을 1,500토큰으로 센다.
        바이트/4로 세면 큰 이미지 3장이 21만 토큰으로 보고되어 CLI가 다음 턴 전에 대화를 자동 압축하고 기록의 이미지가
        요약으로 바뀐다(2026-11-17 실측 — 하네스 인공물)."""
        images = ip._images_in(body)
        stripped = len(json.dumps(body)) - sum(len(i["source"].get("data") or "") for i in images)
        return super()._stream(body, blocks, stop, max(1, stripped // 4) + 1500 * len(images))


def run_client(server: ss.Server, workspace: Path, prompt: str, attached: list[str], model: str = ip.MODEL,
               emp: str = "E2E01", paste: dict | None = None, timeout: float = 180, turns: list[dict] | None = None,
               steer: dict | None = None, client: dict | None = None) -> dict:
    """`turns`를 주면 한 연결(= 한 대화)에서 차례로 보낸다 — 각 원소 {prompt, attached, model}.
    `client`는 가짜 클라에 그대로 넘긴다 — 시나리오 W의 `os` · `workspace_label` · `path_map`."""
    arg = {"url": server.url, "workspace": str(workspace), "prompt": prompt, "attached_paths": attached, "model": model,
           "emp": emp, "timeout": timeout, **(client or {})}
    if paste:
        arg["paste"] = paste
    if turns:
        arg["turns"] = turns
    if steer:
        arg["steer"] = steer
    proc = subprocess.run(["node", str(CLIENT), json.dumps(arg)], capture_output=True, text=True, timeout=timeout + 30)
    events = []
    for line in proc.stdout.splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            pass
    by = lambda kind: [e for e in events if e.get("ev") == kind]  # noqa: E731
    done = by("done")
    return {"events": events, "tools": by("tool"), "errors": by("error"), "statuses": by("status"),
            "text": done[0]["text"] if done else "", "done": bool(done), "dones": done, "init": (by("session_init") or [{}])[0],
            "pasted": (by("pasted") or [None])[0], "steer": by("steer"), "stderr": proc.stderr[-800:], "closed": by("closed")}


def make_files(root: Path) -> dict[str, Path]:
    files = {
        "shot.png": ip.make_image(5, (800, 600), "PNG"),
        "photo.jpg": ip.make_image(9, (1200, 900), "JPEG"),
        "big.png": ip.make_image(13, (1230, 1230), "PNG", noise=True),
        "mid.jpg": ip.make_image(7, (1800, 1300), "JPEG", noise=True, quality=92),
    }
    out = {}
    for name, raw in files.items():
        (root / name).write_bytes(raw)
        out[name] = root / name
    (root / "notes.txt").write_text("첫 줄\n둘째 줄\n", encoding="utf-8")
    out["notes.txt"] = root / "notes.txt"
    return out


class Env:
    """서버 하나 — 설정별 env를 `deepassist.main` 자식 프로세스에만 준다."""

    def __init__(self, llm_port: int, tmp: Path, name: str, extra: dict):
        self.home = tmp / f"home-{name}"
        self.home.mkdir()
        popen = ss.subprocess.Popen

        def with_env(cmd, *pa, **pk):
            if "deepassist.main" in cmd:
                pk["env"] = {**(pk.get("env") or {}), **extra}
            return popen(cmd, *pa, **pk)
        ss.subprocess.Popen = with_env
        try:
            self.server = ss.Server(llm_port, self.home, 60.0)
        finally:
            ss.subprocess.Popen = popen


def _num(r: dict) -> str | None:
    found = re.search(r"숫자: (\d+)", r["text"])
    return found.group(1) if found else None


def _line_sizes(server: ss.Server) -> list[int]:
    return [len(ln) for p in server.transcripts() for ln in p.read_bytes().splitlines()]


def scenarios_switch(env: Env, ws: Path, files: dict, rep: ss.Report, want):
    """설계 Q3 · 다중 클라. 서버 목록 = [MODEL], 클라가 고를 수 있는 모델 = MODEL · text-only(가짜 업스트림은 이미지에 400)."""
    s = env.server
    sc = "S"
    if want("S1"):
        REJECTS.clear()
        r = run_client(s, ws, "", [], emp="E2E50", timeout=300, turns=[
            {"prompt": "숫자 [[E2E mode=read]]", "attached": [str(files["shot.png"])], "model": ip.MODEL},
            {"prompt": "모델을 바꿨다 [[E2E mode=read]]", "attached": [], "model": "text-only"},
            {"prompt": "다시 비전 모델로 [[E2E mode=recall]]", "attached": [], "model": ip.MODEL},
        ])
        d = {x["turn"]: x for x in r["dones"]}
        errs = {}
        for e in r["errors"]:
            errs.setdefault(e["turn"], []).append(e)
        rep.check(sc, "S1 1턴(비전 모델) — 숫자(5)", "숫자: 5" in d.get(0, {}).get("text", ""), d.get(0, {}).get("text", "")[:80])
        rep.check(sc, "S1 2턴(비전 미지원 모델로 전환) — 기록의 이미지가 업스트림에 실려 400(설계 Q3 — 알려진 한계)",
                  bool(REJECTS), json.dumps(REJECTS))
        rep.check(sc, "S1 2턴의 실패가 사용자에게 오류로 도달하고 턴은 끝난다(agent_complete)",
                  bool(errs.get(1)) and 1 in d, json.dumps(errs.get(1), ensure_ascii=False)[:300])
        e1 = (errs.get(1) or [{}])[0]
        rep.check(sc, "S1 오류 안내 — 이미지를 볼 수 있는 모델로 바꾸거나 새로고침으로 세션을 초기화하라(원문도 남는다)",
                  e1.get("code") == "llm_image_unsupported" and "새로고침" in e1.get("message", "")
                  and ip.MODEL in e1.get("message", "") and "not a multimodal model" in e1.get("message", ""),
                  json.dumps(e1, ensure_ascii=False)[:400])
        rep.check(sc, "S1 3턴(비전 모델로 되돌림) — 같은 대화가 이어지고 앞의 이미지를 본다",
                  "기억한 숫자: 5" in d.get(2, {}).get("text", "") and not errs.get(2),
                  d.get(2, {}).get("text", "")[:120] + json.dumps(errs.get(2), ensure_ascii=False)[:200])
        rep.check(sc, "S1 연결이 한 번도 끊기지 않았다", len(r["closed"]) == 1 and r["closed"][0].get("code") in (1000, 1005),
                  json.dumps(r["closed"]))
    if want("S3"):
        r = run_client(s, ws, "천천히 [[E2E mode=slow]]", [str(files["shot.png"])], emp="E2E55", timeout=240,
                       steer={"prompt": "결론에 숫자도 적어라 [[STEER]]", "delay_ms": 1000})
        states = [e.get("state") for e in r["steer"]]
        rep.check(sc, "S3 이미지 턴 도중 추가 지시 — 받아들여지고(accepted) 모델에게 전달된다", "accepted" in states
                  and "추가 지시 반영" in r["text"], json.dumps(states) + " " + r["text"][:120])
        rep.check(sc, "S3 추가 지시 뒤에도 이미지를 그대로 읽는다(2회 read 모두 이미지 · 숫자 5) · 오류 없음",
                  "숫자: 5 · 이미지 2장" in r["text"] and not r["errors"], r["text"][:120])
    if want("S2"):
        REJECTS.clear()
        out: dict[str, dict] = {}

        def go(key, model, img, emp):
            out[key] = run_client(s, ws, "숫자 [[E2E mode=read]]", [str(files[img])], model=model, emp=emp)
        threads = [threading.Thread(target=go, args=(f"v{i}", ip.MODEL, "shot.png", f"E2E6{i}")) for i in range(3)]
        threads += [threading.Thread(target=go, args=(f"t{i}", "text-only", "photo.jpg", f"E2E7{i}")) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        vis = [out[f"v{i}"] for i in range(3)]
        txt = [out[f"t{i}"] for i in range(3)]
        rep.check(sc, "S2 동시 6클라 — 비전 모델 세션 3개는 모두 숫자(5)", all(_num(r) == "5" for r in vis),
                  json.dumps([r["text"][:40] for r in vis], ensure_ascii=False))
        rep.check(sc, "S2 동시 — 비전 미지원 세션 3개는 서버가 이미지를 넘기지 않고 이유(세션 간 모델 판정이 섞이지 않는다)",
                  all("이미지를 볼 수 없어" in r["text"] and _num(r) is None for r in txt),
                  json.dumps([r["text"][:60] for r in txt], ensure_ascii=False))
        rep.check(sc, "S2 동시 — 업스트림 400 없음 · 오류 없음", not REJECTS and not any(r["errors"] for r in vis + txt),
                  json.dumps(REJECTS))


def scenarios_a(env: Env, ws: Path, files: dict, rep: ss.Report, want):
    s = env.server
    sc = "A"
    if want("M1"):
        seen: dict[str, int] = {}
        stop = threading.Event()

        def sample():
            while not stop.is_set():
                for p in s.transcripts():
                    try:
                        seen[str(p)] = max([seen.get(str(p), 0)] + [len(x) for x in p.read_bytes().splitlines()])
                        seen[str(p) + "#size"] = max(seen.get(str(p) + "#size", 0), p.stat().st_size)
                    except OSError:
                        pass
                stop.wait(0.2)
        th = threading.Thread(target=sample, daemon=True)
        th.start()
        r = run_client(s, ws, "세 이미지의 숫자 [[E2E mode=multi]]",
                       [str(files["shot.png"]), str(files["photo.jpg"]), str(files["big.png"])], emp="E2E09", timeout=240)
        stop.set()
        th.join()
        rep.check(sc, "M1 한 턴에 이미지 3장 병렬 read — 모두 이미지로 받아 숫자(5,9,13)", "숫자들: 5,9,13" in r["text"]
                  and len(r["tools"]) == 3 and not r["errors"], r["text"][:120])
        sizes = sorted((v for k, v in seen.items() if not k.endswith("#size")), reverse=True)
        total = sum(v for k, v in seen.items() if k.endswith("#size"))
        from deepassist import config as dcfg
        rep.check(sc, "M1 CLI 세션 기록의 가장 큰 줄 < 세션 기록 한 줄 상한(4MiB — 넘으면 이 대화의 동기화가 멈춘다)",
                  bool(sizes) and sizes[0] < dcfg.TRANSCRIPT_MAX_LINE_BYTES,
                  f"파일별 가장 큰 줄 {[round(x / 1024) for x in sizes[:4]]}KB · 파일 합계 {round(total / 1024)}KB "
                  "(연결이 끝나면 서버가 기록을 회수한다 — 도는 동안 0.2초마다 잰 값)")
    if want("E1"):
        r = run_client(s, ws, "첨부한 화면의 숫자를 알려줘 [[E2E mode=read]]", [str(files["shot.png"])])
        img = r["tools"][0]["image"] if r["tools"] else None
        rep.check(sc, "E1 광고를 받았다(image_input · 모델 *)", bool(r["init"].get("image_support")),
                  json.dumps(r["init"].get("image_support"), ensure_ascii=False))
        rep.check(sc, "E1 확장 Read가 이미지 결과를 돌려줬다", bool(img), json.dumps(img, ensure_ascii=False))
        rep.check(sc, "E1 모델이 숫자를 맞혔다(5)", _num(r) == "5", r["text"][:120])
        rep.check(sc, "E1 오류 없음 · agent_complete", r["done"] and not r["errors"], json.dumps(r["errors"], ensure_ascii=False))
    if want("E1j"):
        r = run_client(s, ws, "사진의 숫자 [[E2E mode=read]]", [str(files["photo.jpg"])], emp="E2E02")
        rep.check(sc, "E1j JPEG 숫자(9)", _num(r) == "9", r["text"][:120])
    if want("E4"):
        r = run_client(s, ws, "다시 확인 [[E2E mode=reread]]", [str(files["shot.png"])], emp="E2E03")
        reqs = [t for t in r["tools"]]
        rep.check(sc, "E4 클라에는 Read가 한 번만 위임됐다(재참조는 서버가 가로챔)", len(reqs) == 1,
                  json.dumps([(t["tool"], t["file"]) for t in reqs], ensure_ascii=False))
        rep.check(sc, "E4 재참조 결과가 이미지였다(숫자 5)", "재참조 숫자: 5" in r["text"], r["text"][:200])
    if want("E6"):
        size = files["big.png"].stat().st_size
        r = run_client(s, ws, "큰 이미지 [[E2E mode=read]]", [str(files["big.png"])], emp="E2E04")
        frame = r["tools"][0]["frame_bytes"] if r["tools"] else 0
        rep.check(sc, f"E6 {size / 1048576:.1f}MB PNG — 숫자(13)", _num(r) == "13", r["text"][:120])
        rep.check(sc, "E6 tool_result 프레임이 WS 상한(16MiB) 안", 0 < frame < 16 * 1024 * 1024, f"{frame:,}바이트")
        rep.check(sc, "E6 연결이 1009로 닫히지 않았다", all(c.get("code") != 1009 for c in r["closed"]), str(r["closed"]))
    if want("E7"):
        r = run_client(s, ws, "서브에이전트에게 맡겨라 [[E2E mode=agent]]", [str(files["shot.png"])], emp="E2E05")
        rep.check(sc, "E7 서브에이전트의 Read도 확장 이미지 결과", any(t["image"] for t in r["tools"]),
                  json.dumps([(t["tool"], bool(t["image"])) for t in r["tools"]], ensure_ascii=False))
        rep.check(sc, "E7 메인이 서브의 숫자(5)를 받았다", "서브에이전트가 읽은 숫자: 5" in r["text"], r["text"][:200])
    if want("E8"):
        results: list[dict] = []
        threads = [threading.Thread(target=lambda i=i: results.append(
            run_client(s, ws, "동시 [[E2E mode=read]]", [str(files["big.png"])], emp=f"E2E1{i}"))) for i in range(3)]
        t0 = time.monotonic()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        ok = sum(1 for r in results if _num(r) == "13")
        rep.check(sc, "E8 3개 클라 동시 큰 이미지 — 모두 맞혔다", ok == 3, f"{ok}/3 · {time.monotonic() - t0:.1f}s")
    if want("T1"):
        r = run_client(s, ws, "텍스트 파일 [[E2E mode=read]]", [str(files["notes.txt"])], emp="E2E06")
        t = r["tools"][0] if r["tools"] else {}
        rep.check(sc, "T1 텍스트 read는 종전대로(이미지 없음 · 성공)", t.get("success") is True and t.get("image") is None,
                  json.dumps(t, ensure_ascii=False)[:200])
        rep.check(sc, "T1 오류 없음", r["done"] and not r["errors"], r["text"][:120])


def scenarios_paste(env: Env, ws: Path, files: dict, rep: ss.Report, tmp: Path):
    s = env.server
    store = tmp / "globalStorage"
    r = run_client(s, ws, "붙여넣은 이미지의 숫자 [[E2E mode=read]]", [], emp="E2E07",
                   paste={"file": str(files["photo.jpg"]), "media_type": "image/jpeg", "dir": str(store)})
    pasted = r["pasted"] or {}
    rep.check("A", "P1 붙여넣기 저장(확장 savePastedImage)", bool(pasted.get("ok")), json.dumps(pasted, ensure_ascii=False))
    rep.check("A", "P1 저장 위치가 pasted-images/<uuid>.<ext>",
              bool(re.search(r"pasted-images[/\\][0-9a-f-]{36}\.jpg$", pasted.get("path") or "")), pasted.get("path") or "")
    rep.check("A", "P1 첨부 경로로 모델이 숫자를 읽었다(9)", _num(r) == "9", r["text"][:120])


WIN_USER = "C:\\Users\\홍 길동"
WIN_PASTED_DIR = WIN_USER + "\\AppData\\Roaming\\Code\\User\\globalStorage\\gtas.deepassist\\pasted-images"
WIN_PASTED = WIN_PASTED_DIR + "\\b7e2c1d0-4f3a-4b2e-9c1d-0e5f6a7b8c9d.png"
WIN_WORK = "D:\\work\\new folder"
WIN_PHOTO = WIN_WORK + "\\photo.jpg"


def scenarios_windows(env: Env, ws: Path, files: dict, rep: ss.Report, tmp: Path, want):
    """W — Windows 클라가 보내는 경로 **문자열**을 실제 서버 · SDK · CLI가 어떻게 넘기는가. 서버는 Linux에서 돈다.

    가짜 클라가 `os=windows`로 붙고 Windows 모양 경로(드라이브 문자 · 백슬래시 · 한글 · 공백 · JSON 이스케이프와 겹치는
    `\\b`(uuid 첫 글자) · `\\n`(`new folder`))를 첨부로 보낸다. 서버가 위임한 `file_path`는 가짜 클라가 로컬 파일로 바꿔 실제
    확장 `ToolExecutor`로 읽는다(`image_e2e_client.js` `path_map`). 판정은 **서버가 넘긴 문자열**과 모델이 받은 이미지다.
    ⚠ 이것은 Windows가 아니다 — Windows의 `path`·`fs` · 클립보드 · VSCode는 재지 않는다(`docs/ops/image-input-windows-test.html`).
    ⚠ 가짜 모델은 프롬프트의 경로를 그대로 쓴다 — 실제 LLM이 경로를 JSON에 옮겨 적는 정확도는 재지 않는다.
    """
    s = env.server
    sc = "W"
    local_pasted = tmp / "win-pasted"
    local_work = tmp / "win-work"
    local_pasted.mkdir(exist_ok=True)
    local_work.mkdir(exist_ok=True)
    (local_pasted / WIN_PASTED.rsplit("\\", 1)[1]).write_bytes(files["shot.png"].read_bytes())
    (local_work / "photo.jpg").write_bytes(files["photo.jpg"].read_bytes())
    client = {"os": "windows", "workspace_label": WIN_WORK,
              "path_map": [[WIN_PASTED_DIR, str(local_pasted)], [WIN_WORK, str(local_work)]]}
    slash = lambda p: p.replace("\\", "/")  # noqa: E731
    if want("W1"):
        r = run_client(s, ws, "붙여넣은 이미지의 숫자 [[E2E mode=read]]", [WIN_PASTED], emp="E2E50", client=client)
        t = r["tools"][0] if r["tools"] else {}
        rep.check(sc, "W1 광고를 받았다(os=windows 연결)", bool(r["init"].get("image_support")), "")
        rep.check(sc, "W1 서버가 위임한 file_path = 슬래시 표기의 Windows 경로 그대로(드라이브 · 한글 · 공백 · /b… 보존)",
                  t.get("file") == slash(WIN_PASTED), json.dumps(t.get("file"), ensure_ascii=False))
        rep.check(sc, "W1 확장 Read가 이미지 결과 · 모델이 숫자(5)를 읽었다 · 오류 없음",
                  bool(t.get("image")) and _num(r) == "5" and r["done"] and not r["errors"], r["text"][:120])
    if want("W2"):
        r = run_client(s, ws, "두 이미지 [[E2E mode=multi]]", [WIN_PASTED, WIN_PHOTO], emp="E2E51", client=client)
        got = sorted(t.get("file") or "" for t in r["tools"])
        rep.check(sc, "W2 한 턴 두 장(붙여넣기 저장소 + D:\\work\\new folder\\photo.jpg) — 두 경로 모두 그대로 위임 · 숫자 5,9",
                  got == sorted([slash(WIN_PASTED), slash(WIN_PHOTO)]) and "숫자들: 5,9" in r["text"] and not r["errors"],
                  json.dumps({"files": got, "text": r["text"][:80]}, ensure_ascii=False))
    if want("W3"):
        r = run_client(s, ws, "다시 확인 [[E2E mode=reread]]", [WIN_PASTED], emp="E2E52", client=client)
        rep.check(sc, "W3 [Image: source: …] 재참조는 서버가 가로챈다(클라 위임 1회) · 재참조 숫자 5",
                  len(r["tools"]) == 1 and "재참조 숫자: 5" in r["text"],
                  json.dumps([t.get("file") for t in r["tools"]], ensure_ascii=False) + " " + r["text"][:80])
    if want("W4"):
        r = run_client(s, ws, "서브에이전트에게 맡겨라 [[E2E mode=agent]]", [WIN_PASTED], emp="E2E53", client=client)
        rep.check(sc, "W4 서브에이전트도 Windows 경로를 그대로 위임받아 이미지로 읽는다(숫자 5)",
                  any(t.get("image") and t.get("file") == slash(WIN_PASTED) for t in r["tools"])
                  and "서브에이전트가 읽은 숫자: 5" in r["text"],
                  json.dumps([(t.get("file"), bool(t.get("image"))) for t in r["tools"]], ensure_ascii=False)[:300])
    log = s.log_text()
    denied = [ln for ln in log.splitlines() if "서버 스풀 접근 거부" in ln]
    rep.check(sc, "W 서버가 Windows 경로를 스풀 경로로 오인하지 않는다(거부 경고 0)", not denied, f"{len(denied)}줄", denied[:3])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="A,B,C,D 또는 시나리오 이름(E1,E4 …)")
    ap.add_argument("--paste", action="store_true", help="2단계 붙여넣기 저장 경로(P1)도 돈다")
    ap.add_argument("--keep-log")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None

    def want_group(g):
        return only is None or g in only or any(x.startswith(("E", "T", "P", "M", "S", "W")) for x in only)

    def want(name):
        return only is None or name in only or any(g in only for g in "ABCDSW")

    tmp = Path(tempfile.mkdtemp(prefix="img-e2e-"))
    ws = tmp / "workspace"
    ws.mkdir()
    files = make_files(ws)
    llm = ThreadingHTTPServer(("127.0.0.1", 0), E2EVision)
    llm.daemon_threads = True
    threading.Thread(target=llm.serve_forever, daemon=True).start()
    rep = ss.Report()
    logs = {}
    configs = [("A", {"DEEPASSIST_VISION_MODELS": '["*"]'}),
               ("B", {"DEEPASSIST_VISION_MODELS": '["other-model"]'}),
               ("C", {"DEEPASSIST_VISION_MODELS": ""}),
               ("D", {"DEEPASSIST_VISION_MODELS": '["*"]', "DEEPASSIST_IMAGE_MAX_BYTES": "200000"}),
               ("S", {"DEEPASSIST_VISION_MODELS": json.dumps([ip.MODEL]), "VLLM_MODELS": json.dumps([ip.MODEL, "text-only"])}),
               ("W", {"DEEPASSIST_VISION_MODELS": '["*"]'})]
    try:
        for name, extra in configs:
            if not want_group(name) or (only and name not in only and not any(
                    x in only for x in {"A": ["E1", "E1j", "E4", "E6", "E7", "E8", "T1", "P1", "M1"], "B": ["E2"], "C": ["E3"],
                                        "D": ["E5"], "S": ["S1", "S2", "S3"], "W": ["W1", "W2", "W3", "W4"]}[name])):
                continue
            print(f"\n== 서버 {name}: {extra}", flush=True)
            env = Env(llm.server_address[1], tmp, name, extra)
            try:
                if name == "A":
                    scenarios_a(env, ws, files, rep, want)
                    if args.paste and want("P1"):
                        scenarios_paste(env, ws, files, rep, tmp)
                elif name == "S":
                    scenarios_switch(env, ws, files, rep, want)
                elif name == "W":
                    scenarios_windows(env, ws, files, rep, tmp, want)
                elif name == "B":
                    r = run_client(env.server, ws, "숫자 [[E2E mode=read]]", [str(files["shot.png"])], emp="E2E20")
                    rep.check("B", "E2 광고는 있다(모델 목록 밖)", bool(r["init"].get("image_support")), "")
                    rep.check("B", "E2 서버가 이미지를 넘기지 않고 이유를 붙였다", "이미지를 볼 수 없어" in r["text"], r["text"][:200])
                    rep.check("B", "E2 모델은 숫자를 못 읽는다", _num(r) is None, r["text"][:80])
                elif name == "C":
                    r = run_client(env.server, ws, "숫자 [[E2E mode=read]]", [str(files["shot.png"])], emp="E2E30")
                    t = r["tools"][0] if r["tools"] else {}
                    rep.check("C", "E3 광고 없음", r["init"].get("image_support") is None, "")
                    rep.check("C", "E3 확장이 종전대로 바이너리로 거부", "바이너리 파일로 보입니다" in (t.get("output") or ""),
                              (t.get("output") or "")[:120])
                    rep.check("C", "E3 모델은 숫자를 못 읽는다(음성 대조)", _num(r) is None, r["text"][:80])
                elif name == "D":
                    r = run_client(env.server, ws, "숫자 [[E2E mode=read]]", [str(files["mid.jpg"])], emp="E2E40")
                    t = r["tools"][0] if r["tools"] else {}
                    rep.check("D", "E5 상한 초과 — 확장이 읽지 않고 이유", "이미지가 상한을 넘습니다" in (t.get("output") or "")
                              and t.get("image") is None, (t.get("output") or "")[:160])
                    rep.check("D", "E5 턴은 오류 없이 끝났다", r["done"] and not r["errors"], "")
            finally:
                logs[name] = env.server.log_text()
                env.server.stop()
                if args.keep_log:
                    Path(args.keep_log).mkdir(parents=True, exist_ok=True)
                    shutil.copy(env.home / "server.log", Path(args.keep_log) / f"server-{name}.log")
    finally:
        llm.shutdown()
    text = "\n".join(logs.values())
    bad = [ln for ln in text.splitlines() if re.search(r"Traceback|exception was never retrieved| ERROR", ln)]
    rep.check("log", "서버 로그에 Traceback·ERROR 없음", not bad, f"{len(bad)}줄", bad[:10])
    lag = [ln for ln in text.splitlines() if "이벤트 루프" in ln and "WARNING" in ln]
    rep.check("log", "루프 지연 경고 없음", not lag, f"{len(lag)}줄", lag[:5])
    summ = [ln for ln in logs.get("A", "").splitlines() if "턴 종료 요약" in ln and "이미지 " in ln]
    if "A" in logs:
        rep.check("log", "턴 요약에 이미지 집계가 찍힌다", bool(summ), summ[0][-80:] if summ else "0줄")
    fails = [r for r in rep.rows if not r["ok"]]
    print(f"\n결과: {len(rep.rows) - len(fails)}/{len(rep.rows)} PASS" + (f" · FAIL {len(fails)}" if fails else ""))
    shutil.rmtree(tmp, ignore_errors=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
