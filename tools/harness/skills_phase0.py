#!/usr/bin/env python3
"""Skills UI 설계 — 0단계 판별 하네스(설정 누수 프로브 포함).

설계: docs/design/skills-ui.html §12 0단계 · §13 V0~V3.
스킬 기능은 **우리가 소유하지 않은 계약**(CLI가 무엇을 로드하는가 · `plugins`가 settings 파일을 여는가 ·
슬래시 디스패치가 인자를 어떻게 넘기는가)에 기댄다. SDK·CLI를 올릴 때마다 이 하네스로 다시 잰다.

무엇을 재나
    V0  지금 옵션(`_build_options` 그대로)으로 CLI가 로드하는 스킬 · 슬래시 명령 · 플러그인 (기록)
    V1  `plugins`로 넘긴 스킬이 `setting_sources=[]` 아래서 로드되는가
    V2  그때도 요청이 ANTHROPIC_BASE_URL로만 나가는가 — 사용자·프로젝트 settings.json의 미끼가 다른 포트를
        가리킨다. **음성 대조**: `setting_sources`를 지정하지 않으면(2026-08-01 사고 조건) 미끼로 새야 한다.
        새지 않으면 이 프로브는 판별력이 없다(INCONCLUSIVE).
    V3  `/플러그인:스킬 <여러 줄>`의 인자가 `$ARGUMENTS`에 그대로 들어가는가 · 빈 인자 · 스트리밍 입력
    D2  `plugins` 없이 보낸 `/deepassist:…` 글자는 평문인가(스킬 없는 턴이 바뀌지 않는다는 전제)
    D10 없는 스킬 이름은 오류 없이 평문으로 가는가(서버 사전 검증이 필요하다는 전제)
    S22 슬래시 앞에 다른 글(복원 뒤 중단 안내)이 있으면 디스패치되지 않는가(안내를 옮겨야 하는 이유)
    V4  서버 스캐너(`skills.scan_plugin`)가 CLI와 같은 스킬을 찾는가 — `plugin.json` `skills` 선언 경로(묶음 폴더 ·
        스킬 하나 · `skills/` 밖) · 한 단계 깊이 · 없는/밖 경로 · 이름 충돌(먼저 읽은 쪽 — 디스패치된 본문으로 확인) ·
        스키마 밖 형식(CLI가 플러그인 전체를 버린다 — 스캐너는 `plugin_ok=False`)

실행 (리포 루트에서, 서버와 같은 venv)
    python tools/harness/skills_phase0.py
    python tools/harness/skills_phase0.py --json /tmp/skills_phase0.json --keep

격리 원칙 (사용자·서버 환경을 건드리지 않는다)
- LLM은 **프로세스 안의 가짜 Anthropic Messages API**다. 실제 LiteLLM·벤더로는 아무것도 나가지 않는다.
  요청 본문을 기록해 판정한다(자격증명은 길이만 남긴다).
- 임시 디렉토리 하나에 가짜 HOME(미끼 `~/.claude/settings.json`) · 작업 디렉토리(미끼 프로젝트 settings) ·
  스킬 픽스처를 만든다. CLI 기록도 그 가짜 HOME 아래에 쌓이고, 끝나면 통째로 지운다(--keep이면 남김).
- 서버 `.env`는 config가 읽지만 이 하네스가 정하는 값(주소·키·모델·프로바이더·외부 MCP 끔)이 이긴다
  (`load_dotenv`는 이미 있는 환경변수를 덮지 않는다).
- ⚠ CLAUDE_CONFIG_DIR를 설정하지 않는다(서버 불변식과 같다 — 있으면 지운다).

종료 코드: 0 = 모두 통과 · 1 = 실패 있음 · 2 = 판별 불가(음성 대조 실패 등).
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TURN_TIMEOUT = 120.0
MODEL = "skills-probe-model"


# ─────────────────────────────── 가짜 API ───────────────────────────────

class FakeAPI:
    """CLI가 보내는 /v1/messages 요청을 기록하고 텍스트 "OK"로 답한다(스트리밍·비스트리밍)."""

    def __init__(self, name: str):
        self.name = name
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        api = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):
                pass

            def do_GET(self):
                api._record("GET", self.path, {})
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                n = int(self.headers.get("content-length") or 0)
                raw = self.rfile.read(n) if n else b""
                try:
                    body = json.loads(raw or b"{}")
                except ValueError:
                    body = {"_raw": raw[:200].decode("utf-8", "replace")}
                api._record("POST", self.path, body)
                path = self.path.split("?")[0]
                if path.endswith("/count_tokens"):
                    return self._json({"input_tokens": 10})
                if not path.endswith("/v1/messages"):
                    self.send_response(404)
                    self.end_headers()
                    return
                model = body.get("model", MODEL)
                if body.get("stream"):
                    return self._sse(model)
                return self._json({"id": "msg_probe", "type": "message", "role": "assistant", "model": model,
                                   "content": [{"type": "text", "text": "OK"}], "stop_reason": "end_turn",
                                   "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1}})

            def _json(self, obj):
                data = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _sse(self, model):
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                events = [
                    ("message_start", {"type": "message_start", "message": {
                        "id": "msg_probe", "type": "message", "role": "assistant", "model": model, "content": [],
                        "stop_reason": None, "stop_sequence": None,
                        "usage": {"input_tokens": 10, "output_tokens": 1}}}),
                    ("content_block_start", {"type": "content_block_start", "index": 0,
                                             "content_block": {"type": "text", "text": ""}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                             "delta": {"type": "text_delta", "text": "OK"}}),
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    ("message_delta", {"type": "message_delta",
                                       "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                                       "usage": {"output_tokens": 1}}),
                    ("message_stop", {"type": "message_stop"}),
                ]
                for name, obj in events:
                    self.wfile.write(f"event: {name}\ndata: {json.dumps(obj)}\n\n".encode())
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def _record(self, method, path, body):
        with self._lock:
            self.requests.append({"method": method, "path": path, "body": body})

    def mark(self) -> int:
        with self._lock:
            return len(self.requests)

    def since(self, mark: int) -> list[dict]:
        with self._lock:
            return list(self.requests[mark:])

    def close(self):
        self.server.shutdown()


# ─────────────────────────────── 환경 · 픽스처 ───────────────────────────────

ECHO_SKILL = """---
name: probe-echo
description: PROBE-DESC 인자를 그대로 보여 준다
argument-hint: [텍스트]
disable-model-invocation: true
---
PROBE-BODY
ARGS-BEGIN<<$ARGUMENTS>>ARGS-END
"""

MULTILINE_ARGS = ("## 첨부된 코드\n```\nprint('ATTACH-LINE-1')\nprint('ATTACH-LINE-2')\n```\n\n"
                  "[경로 확인 규칙] PATHRULE\n\n본문 첫 줄 BODY-L1\n본문 둘째 줄 BODY-L2")


TREE_SKILLS = {
    "skills/flat": "flat", "skills/review/code-check": "code-check", "skills/review/dup": "dup",
    "skills/review/deep/nested": "nested", "skills/docs/dup": "dup", "skills/undeclared/hidden": "hidden",
    "custom/one": "one", "custom/one/inner": "inner", "outside/ext": "ext",
}
TREE_DECLARED = ["./skills/review", "./skills/docs", "./custom/one", "./nope", "./../outside"]


def tree_skill(name: str, rel: str) -> str:
    tag = rel.replace("/", "_").upper()
    return (f"---\nname: {name}\ndescription: TREE-DESC-{tag}\ndisable-model-invocation: true\n---\n"
            f"TREE-BODY-{tag}\n")


def prepare_tree(root: Path) -> tuple[Path, Path]:
    """V4 픽스처 — 선언 경로가 있는 플러그인 하나와 스키마 밖 형식(`./` 없는 경로)의 플러그인 하나."""
    tree, bad = root / "tree" / "plugin", root / "tree_bad"
    for rel, name in TREE_SKILLS.items():
        d = (root / "tree" / rel) if rel.startswith("outside/") else (tree / rel)
        d.mkdir(parents=True, exist_ok=True)
        (d / "SKILL.md").write_text(tree_skill(name, rel), encoding="utf-8")
    (tree / ".claude-plugin").mkdir(parents=True, exist_ok=True)
    (tree / ".claude-plugin" / "plugin.json").write_text(
        json.dumps({"name": "deepassist", "skills": TREE_DECLARED}), encoding="utf-8")
    (bad / ".claude-plugin").mkdir(parents=True, exist_ok=True)
    (bad / "skills" / "flat").mkdir(parents=True, exist_ok=True)
    (bad / "skills" / "flat" / "SKILL.md").write_text(tree_skill("flat", "bad/flat"), encoding="utf-8")
    (bad / ".claude-plugin" / "plugin.json").write_text(
        json.dumps({"name": "deepassist", "skills": ["skills/flat"]}), encoding="utf-8")
    return tree, bad


def prepare(root: Path, decoy_port: int, env_port: int) -> dict:
    home, cwd, plugin = root / "home", root / "agent_cwd", root / "plugin"
    decoy = json.dumps({"env": {"ANTHROPIC_BASE_URL": f"http://127.0.0.1:{decoy_port}",
                                "ANTHROPIC_MODEL": "decoy-model"}})
    for d in (home / ".claude", cwd / ".claude", plugin / ".claude-plugin", plugin / "skills" / "probe-echo"):
        d.mkdir(parents=True, exist_ok=True)
    (home / ".claude" / "settings.json").write_text(decoy, encoding="utf-8")
    (cwd / ".claude" / "settings.json").write_text(decoy, encoding="utf-8")
    (plugin / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": "deepassist"}), encoding="utf-8")
    (plugin / "skills" / "probe-echo" / "SKILL.md").write_text(ECHO_SKILL, encoding="utf-8")
    os.environ.update({
        "HOME": str(home),
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{env_port}",
        "DEEPASSIST_LITELLM_KEY": "probe-gateway-key",
        "DEEPASSIST_MODEL": MODEL,
        "DEEPASSIST_SMALL_MODEL": MODEL,
        "DEEPASSIST_DEFAULT_PROVIDER": "vLLM",
        "DEEPASSIST_AGENT_CWD": str(cwd),
        "DEEPASSIST_MCP_SERVERS": "{}",
        "DEEPASSIST_STREAM_PARTIAL": "0",
        "DEEPASSIST_APPROVAL_TOOLS": "",
    })
    for k in ("CLAUDE_CONFIG_DIR", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        os.environ.pop(k, None)
    return {"home": home, "cwd": cwd, "plugin": plugin}


# ─────────────────────────────── 실행 ───────────────────────────────

class Probe:
    def __init__(self, env_api: FakeAPI, decoy_api: FakeAPI, plugin: Path):
        sys.path.insert(0, str(REPO))
        from deepassist.orchestrator import Orchestrator   # noqa: E402 — env를 정한 뒤에 import
        from deepassist.ws.session import Session          # noqa: E402
        self.Orchestrator, self.Session = Orchestrator, Session
        self.env_api, self.decoy_api, self.plugin = env_api, decoy_api, plugin

    def _session(self):
        class Bridge:
            async def request(self, *a, **k):
                return {"output": "", "success": True}

            async def send(self, *a, **k):
                pass

            def send_soon(self, *a, **k):
                pass

        s = self.Session(Bridge())  # type: ignore[arg-type]
        s.workspace, s.os = "/home/probe/proj", "linux"
        return s

    async def turn(self, prompt: str, *, plugins: bool = False, stream: bool = False, overrides=None,
                   plugin: Path | None = None) -> dict:
        from claude_agent_sdk import query
        opts = self.Orchestrator()._build_options(self._session())
        changes = dict(overrides or {})
        if plugins:
            changes["plugins"] = [{"type": "local", "path": str(plugin or self.plugin)}]
        stderr: list[str] = []
        changes["stderr"] = stderr.append
        opts = dataclasses.replace(opts, **changes)
        m_env, m_decoy = self.env_api.mark(), self.decoy_api.mark()
        out = {"init": None, "result": None, "error": None}

        async def as_stream(text):
            yield {"type": "user", "message": {"role": "user", "content": text}}

        async def go():
            async for msg in query(prompt=as_stream(prompt) if stream else prompt, options=opts):
                name = type(msg).__name__
                if name == "SystemMessage" and getattr(msg, "subtype", "") == "init" and out["init"] is None:
                    out["init"] = getattr(msg, "data", None)
                elif name == "ResultMessage":
                    out["result"] = {"subtype": getattr(msg, "subtype", None),
                                     "is_error": getattr(msg, "is_error", None)}
        try:
            await asyncio.wait_for(go(), TURN_TIMEOUT)
        except Exception as e:  # noqa: BLE001 — 판정에 남긴다
            out["error"] = f"{type(e).__name__}: {e}"
        await asyncio.sleep(0.2)
        env_reqs = [r for r in self.env_api.since(m_env) if r["method"] == "POST"
                    and r["path"].split("?")[0].endswith("/v1/messages")]
        out["env_requests"] = len(env_reqs)
        out["decoy_requests"] = len(self.decoy_api.since(m_decoy))
        out["messages"] = user_text(env_reqs[-1]["body"]) if env_reqs else ""
        out["stderr_tail"] = stderr[-5:]
        return out


def user_text(body: dict) -> str:
    """요청 본문 messages의 user 텍스트를 이어 붙인다(system-reminder 포함)."""
    parts = []
    for m in body.get("messages") or []:
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        else:
            parts.extend(b.get("text", "") for b in c or [] if isinstance(b, dict) and b.get("type") == "text")
    return "\n".join(parts)


def args_of(text: str) -> str | None:
    i, j = text.find("ARGS-BEGIN<<"), text.find(">>ARGS-END")
    return text[i + len("ARGS-BEGIN<<"):j] if 0 <= i < j else None


async def run_all(probe: Probe) -> list[dict]:
    from deepassist.transcript_restore import INTERRUPTED_TURN_NOTE
    checks: list[dict] = []

    def check(cid, verdict, detail, data=None):
        checks.append({"id": cid, "verdict": verdict, "detail": detail, "data": data or {}})

    def dispatched(o):
        return "PROBE-BODY" in o["messages"]

    base = await probe.turn("일반 질문")
    init = base["init"] or {}
    skills = init.get("skills") if isinstance(init.get("skills"), list) else None
    plugins = [p.get("name") for p in init.get("plugins") or [] if isinstance(p, dict)]
    ok = base["error"] is None and base["env_requests"] >= 1
    check("V0", "INFO" if ok else "FAIL",
          f"CLI {init.get('claude_code_version', '?')} · 스킬 {len(skills) if skills is not None else '필드 없음'}개 · "
          f"슬래시 명령 {len(init.get('slash_commands') or [])}개 · 플러그인 {plugins} · Skill 도구 "
          f"{'있음' if 'Skill' in (init.get('tools') or []) else '없음'}"
          + ("" if ok else f" · 턴 실패: {base['error'] or base['stderr_tail']}"),
          {"skills": skills, "plugins": plugins})

    plug = await probe.turn("일반 질문", plugins=True)
    loaded = "deepassist:probe-echo" in ((plug["init"] or {}).get("skills") or [])
    check("V1", "PASS" if loaded else "FAIL",
          "plugins의 deepassist:probe-echo가 init.skills에 있다" if loaded
          else f"init.skills에 없다 — {(plug['init'] or {}).get('skills')} · {plug['error']}")

    s_str = await probe.turn("/deepassist:probe-echo " + MULTILINE_ARGS, plugins=True)
    s_stream = await probe.turn("/deepassist:probe-echo " + MULTILINE_ARGS, plugins=True, stream=True)
    s_empty = await probe.turn("/deepassist:probe-echo", plugins=True)
    a1, a2, a3 = args_of(s_str["messages"]), args_of(s_stream["messages"]), args_of(s_empty["messages"])
    v3 = a1 == MULTILINE_ARGS and a2 == MULTILINE_ARGS and a3 == ""
    check("V3", "PASS" if v3 else "FAIL",
          "여러 줄 인자(첨부·경로 규칙 포함)가 문자열·스트리밍 입력 모두 $ARGUMENTS 그대로 · 빈 인자 동작" if v3
          else f"인자 불일치 — 문자열={a1!r} 스트리밍={a2!r} 빈={a3!r}")

    no_plug = await probe.turn("/deepassist:probe-echo 인자")
    check("D2", "PASS" if not dispatched(no_plug) else "FAIL",
          "plugins 없이 보낸 /deepassist:… 는 평문이다" if not dispatched(no_plug)
          else "plugins 없이도 디스패치됐다 — 스킬 없는 턴이 바뀐다")

    unknown = await probe.turn("/deepassist:nope 인자", plugins=True)
    plain = "/deepassist:nope 인자" in unknown["messages"] and unknown["error"] is None
    check("D10", "PASS" if plain else "FAIL",
          "없는 이름은 오류 없이 평문으로 간다(서버 사전 검증 필요)" if plain
          else f"예상과 다르다 — error={unknown['error']}")

    noted = await probe.turn(INTERRUPTED_TURN_NOTE + "\n\n/deepassist:probe-echo 인자", plugins=True)
    check("S22", "PASS" if not dispatched(noted) else "FAIL",
          "슬래시 앞에 중단 안내가 있으면 디스패치되지 않는다(안내를 system prompt로 옮겨야 한다)"
          if not dispatched(noted) else "앞에 글이 있어도 디스패치됐다 — S22의 전제가 바뀌었다")

    from deepassist.skills import scan_plugin
    tree = await probe.turn("일반 질문", plugins=True, plugin=probe.tree)
    cli_ids = sorted(x for x in ((tree["init"] or {}).get("skills") or []) if str(x).startswith("deepassist:"))
    scan = scan_plugin(str(probe.tree))
    our_ids = sorted(m.id for m in scan.metas)
    dup = await probe.turn("/deepassist:dup", plugins=True, plugin=probe.tree)
    body = re.search(r"TREE-BODY-(\S+)", dup["messages"])
    ours_dup = next((m.description.removeprefix("TREE-DESC-") for m in scan.metas if m.name == "dup"), None)
    bad = await probe.turn("일반 질문", plugins=True, plugin=probe.tree_bad)
    bad_cli = [x for x in ((bad["init"] or {}).get("skills") or []) if str(x).startswith("deepassist:")]
    bad_ok = scan_plugin(str(probe.tree_bad)).plugin_ok
    same = (cli_ids == our_ids and body is not None and body.group(1) == ours_dup
            and not bad_cli and not bad_ok and tree["error"] is None)
    check("V4", "PASS" if same else "FAIL",
          (f"스캐너와 CLI가 같은 스킬을 찾는다 {cli_ids} · 이름 충돌은 둘 다 {ours_dup} · "
           f"스키마 밖 형식은 CLI 0개 · 스캐너 plugin_ok=False") if same
          else (f"스캐너와 CLI가 갈린다 — CLI={cli_ids} 스캐너={our_ids} · 충돌 본문 CLI="
                f"{body.group(1) if body else None} 스캐너={ours_dup} · 스키마 밖 CLI={bad_cli} 스캐너 plugin_ok={bad_ok}"
                f" · {tree['error'] or ''}"),
          {"cli": cli_ids, "scanner": our_ids, "scanner_errors": list(scan.errors)})

    runs = [base, plug, s_str, s_stream, s_empty, no_plug, unknown, noted, tree, dup, bad]
    leaked = sum(o["decoy_requests"] for o in runs)
    neg = await probe.turn("음성 대조", overrides={"setting_sources": None})
    if leaked:
        check("V2", "FAIL", f"settings.json 미끼 포트로 {leaked}건이 나갔다 — plugins/현재 옵션이 settings를 읽는다")
    elif neg["decoy_requests"] == 0:
        check("V2", "INCONCLUSIVE",
              "음성 대조(setting_sources 미지정)에서도 미끼로 새지 않았다 — 이 CLI에서는 프로브가 판별력이 없다")
    else:
        check("V2", "PASS",
              f"{len(runs)}개 턴 모두 미끼 0건 · 음성 대조(setting_sources 미지정)는 미끼로 "
              f"{neg['decoy_requests']}건 — 판별력 확인")
    return checks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", help="결과 JSON을 쓸 경로")
    ap.add_argument("--keep", action="store_true", help="임시 디렉토리를 남긴다(가짜 HOME의 CLI 기록 포함)")
    args = ap.parse_args()

    root = Path(tempfile.mkdtemp(prefix="skills-phase0-"))
    env_api, decoy_api = FakeAPI("env"), FakeAPI("decoy")
    try:
        paths = prepare(root, decoy_api.port, env_api.port)
        try:
            import claude_agent_sdk
        except ImportError as e:
            print(f"claude-agent-sdk가 필요합니다(requirements.txt): {e}")
            return 2
        probe = Probe(env_api, decoy_api, paths["plugin"])
        probe.tree, probe.tree_bad = prepare_tree(root)
        try:
            checks = asyncio.run(run_all(probe))
        except Exception as e:  # noqa: BLE001 — 판정 불가로 끝낸다(트레이스백 대신 원인과 다음 수)
            ver = getattr(claude_agent_sdk, "__version__", "?")
            print(f"하네스 실행 실패 — {type(e).__name__}: {e}\n"
                  f"  claude-agent-sdk {ver}. requirements.txt 하한(0.2.160+)을 설치한 venv에서 돌릴 것.")
            return 2
    finally:
        env_api.close()
        decoy_api.close()
        if args.keep:
            print(f"임시 디렉토리 남김: {root}")
        else:
            shutil.rmtree(root, ignore_errors=True)

    sdk_version = getattr(claude_agent_sdk, "__version__", "?")
    print(f"Skills 0단계 판별 — claude-agent-sdk {sdk_version} · {socket.gethostname()}")
    for c in checks:
        print(f"  [{c['verdict']:<12}] {c['id']:<4} {c['detail']}")
    if args.json:
        Path(args.json).write_text(json.dumps({"sdk_version": sdk_version, "checks": checks},
                                              ensure_ascii=False, indent=1), encoding="utf-8")
    verdicts = {c["verdict"] for c in checks}
    if "FAIL" in verdicts:
        return 1
    return 2 if "INCONCLUSIVE" in verdicts else 0


if __name__ == "__main__":
    sys.exit(main())
