#!/usr/bin/env python3
"""트랜스크립트 클라 소유 설계 — 0단계 실측 하네스.

설계: docs/design/client-owned-transcript.html §12(S1–S8, S12, S13) · §13 Phase 0.
코드를 바꾸기 전에 **우리가 소유하지 않은 계약**(CLI의 세션 파일 배치·resume 의미론·모델 행동)을
실제 SDK/CLI로 잰다. 결과는 사람이 읽는 요약과 JSON 두 가지로 남긴다.

실행
    # 로컬 — CLI 로그인 자격증명으로 Anthropic API를 쓴다(모델 행동 S13은 참고치)
    python tools/harness/transcript_phase0.py --model haiku
    # 운영 서버 — 서버와 같은 env(LiteLLM 경유)로 돈다. 리포 루트에서 실행
    python tools/harness/transcript_phase0.py --use-server-env --model <LiteLLM model_name>
    # 일부만
    python tools/harness/transcript_phase0.py --only S4,S6,S12

격리 원칙 (사용자·서버 환경을 건드리지 않는다)
- 전용 임시 작업 디렉토리를 cwd로 쓴다 → 세션 파일은 그 cwd 전용 projects/<키>/ 아래에만 생긴다.
- setting_sources=[] — 사용자/프로젝트 설정(훅·플러그인·CLAUDE.md)을 읽지 않는다.
- 내장 도구는 전부 끄고 하네스가 정의한 in-process 가짜 도구(probe)만 허용한다. 파일·셸에
  닿는 도구가 없다. S5만 서브에이전트 도구(Agent/Task)를 추가로 허용한다.
- 끝나면 이번 실행이 만든 세션 id 이름의 항목만 config 디렉토리에서 지운다(--keep이면 남김).
- ⚠ CLAUDE_CONFIG_DIR를 설정하지 않는다(서버 불변식과 같다). 설정돼 있으면 그 값을 존중한다.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import random
import shutil
import string
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import claude_agent_sdk as sdk
    from claude_agent_sdk import (
        AssistantMessage, ClaudeAgentOptions, ResultMessage, SystemMessage,
        ToolUseBlock, create_sdk_mcp_server, query, tool,
    )
except ImportError as e:  # pragma: no cover - 환경 안내
    sys.exit(f"claude-agent-sdk가 필요합니다(0.2.160+): {e}")

TURN_TIMEOUT = 180.0
INTERRUPT_NOTE = (
    "[DeepAssist 안내] 직전 턴은 서버와의 연결이 끊겨 중단됐다. 위 기록은 중단 시점까지다. "
    "마지막 도구 호출의 결과는 기록에 없을 수 있다 — 그 도구가 실제로는 실행됐을 수 있다. "
    "파일 수정·명령 실행 같은 작업을 다시 하기 전에 반드시 현재 상태를 먼저 확인하라."
)
CONTINUE_PROMPT = "연결이 끊겨 중단된 작업을 이어서 진행해 줘."


# ─────────────────────────────── 환경 ───────────────────────────────

def config_dir() -> Path:
    v = os.environ.get("CLAUDE_CONFIG_DIR")
    return Path(v) if v else Path.home() / ".claude"


def projects_dir() -> Path:
    return config_dir() / "projects"


def secret_word() -> str:
    """모델의 사전 지식으로 맞힐 수 없는 단어."""
    return "zq" + "".join(random.choice(string.ascii_lowercase) for _ in range(6))


@dataclass
class Probe:
    """in-process 가짜 도구의 상태. 시나리오마다 새로 만든다."""
    ledger: Path
    called: list[str] = field(default_factory=list)
    step_event: dict[int, asyncio.Event] = field(default_factory=dict)
    note_event: dict[str, asyncio.Event] = field(default_factory=dict)
    note_delay: float = 0.0          # append_note가 기록 **뒤에** 기다리는 시간(결과 유실 재현용)

    def event_for_step(self, n: int) -> asyncio.Event:
        return self.step_event.setdefault(n, asyncio.Event())

    def event_for_note(self, text: str) -> asyncio.Event:
        return self.note_event.setdefault(text, asyncio.Event())

    def notes(self) -> list[str]:
        if not self.ledger.exists():
            return []
        return [l for l in self.ledger.read_text(encoding="utf-8").splitlines() if l]


def build_probe_server(probe: Probe):
    @tool("slow_step", "번호가 붙은 단계를 실행한다. 몇 초 걸린다.", {"n": int, "seconds": float})
    async def slow_step(args):
        n = int(args.get("n", 0))
        probe.called.append(f"slow_step:{n}")
        probe.event_for_step(n).set()
        await asyncio.sleep(float(args.get("seconds", 3)))
        return {"content": [{"type": "text", "text": f"step {n} done"}]}

    @tool("append_note", "장부 파일에 한 줄을 덧붙인다. 같은 줄을 두 번 부르면 두 번 들어간다.",
          {"text": str})
    async def append_note(args):
        text = str(args.get("text", ""))
        probe.called.append(f"append_note:{text}")
        with probe.ledger.open("a", encoding="utf-8") as f:
            f.write(text + "\n")
        probe.event_for_note(text).set()
        if probe.note_delay:
            await asyncio.sleep(probe.note_delay)
        return {"content": [{"type": "text", "text": f"appended {text}"}]}

    @tool("read_notes", "장부 파일의 현재 내용을 읽는다.", {})
    async def read_notes(args):
        probe.called.append("read_notes")
        body = "\n".join(probe.notes()) or "(비어 있음)"
        return {"content": [{"type": "text", "text": body}]}

    return create_sdk_mcp_server("probe", "1.0.0", [slow_step, append_note, read_notes])


PROBE_TOOLS = ["mcp__probe__slow_step", "mcp__probe__append_note", "mcp__probe__read_notes"]
BUILTINS_OFF = ["Bash", "Read", "Write", "Edit", "MultiEdit", "Glob", "Grep", "NotebookEdit",
                "WebFetch", "WebSearch", "TodoWrite", "Skill"]


# ─────────────────────────────── 실행 ───────────────────────────────

@dataclass
class TurnResult:
    session_id: str | None
    text: str
    is_error: bool
    subtype: str | None
    error: str | None
    tool_names: list[str]
    seconds: float


class Harness:
    def __init__(self, args):
        self.args = args
        self.cwd = Path(tempfile.mkdtemp(prefix="dp-phase0-")).resolve()
        self.sids: set[str] = set()
        self.env = self._env()

    def _env(self) -> dict[str, str]:
        if not self.args.use_server_env:
            return {}
        # 서버와 같은 자격증명·엔드포인트 조립 경로를 탄다(llm/env.py가 SSOT).
        root = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(root))
        from deepassist.llm.env import build_agent_env  # noqa: E402  지연 import
        return build_agent_env()

    def options(self, probe: Probe, *, resume: str | None = None,
                allow_agents: bool = False, max_turns: int = 12) -> ClaudeAgentOptions:
        allowed = list(PROBE_TOOLS) + (["Agent", "Task"] if allow_agents else [])
        disallowed = list(BUILTINS_OFF) + ([] if allow_agents else ["Agent", "Task"])
        return ClaudeAgentOptions(
            cwd=str(self.cwd),
            model=self.args.model,
            mcp_servers={"probe": build_probe_server(probe)},
            allowed_tools=allowed,
            disallowed_tools=disallowed,
            setting_sources=[],
            max_turns=max_turns,
            resume=resume,
            env=self.env,
        )

    def new_probe(self, name: str) -> Probe:
        return Probe(ledger=self.cwd / f"ledger-{name}.txt")

    async def turn(self, prompt: str, probe: Probe, **kw) -> TurnResult:
        t0 = time.monotonic()
        sid, texts, tools_used = None, [], []
        is_error, subtype, err = False, None, None
        try:
            async def run():
                nonlocal sid, is_error, subtype
                async for m in query(prompt=prompt, options=self.options(probe, **kw)):
                    sid = self._sid(m) or sid
                    if isinstance(m, AssistantMessage):
                        for b in m.content:
                            if isinstance(b, ToolUseBlock):
                                tools_used.append(b.name)
                            elif hasattr(b, "text"):
                                texts.append(b.text)
                    elif isinstance(m, ResultMessage):
                        is_error, subtype = bool(m.is_error), m.subtype
                        if m.result:
                            texts.append(m.result)
            await asyncio.wait_for(run(), TURN_TIMEOUT)
        except Exception as e:  # resume 실패 등 — 실측 대상이므로 삼키지 않고 결과에 싣는다
            err = f"{type(e).__name__}: {e}"
        if sid:
            self.sids.add(sid)
        return TurnResult(sid, "\n".join(texts), is_error, subtype, err, tools_used,
                          round(time.monotonic() - t0, 1))

    async def turn_cancelled(self, prompt: str, probe: Probe, until: asyncio.Event,
                             after: float, **kw) -> tuple[str | None, float]:
        """서버의 끊김 경로를 흉내 낸다: 이벤트가 오면 `after`초 뒤 실행 태스크를 취소한다
        (handler finally의 run_task.cancel() → query 제너레이터 정리 → CLI 종료)."""
        sid = None

        async def run():
            nonlocal sid
            async for m in query(prompt=prompt, options=self.options(probe, **kw)):
                sid = self._sid(m) or sid

        task = asyncio.create_task(run())
        t0 = time.monotonic()
        try:
            await asyncio.wait_for(until.wait(), TURN_TIMEOUT)
            await asyncio.sleep(after)
        finally:
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        if sid:
            self.sids.add(sid)
        return sid, round(time.monotonic() - t0, 1)

    @staticmethod
    def _sid(m) -> str | None:
        if isinstance(m, SystemMessage):
            return (m.data or {}).get("session_id")
        return getattr(m, "session_id", None)

    # ── 파일 ──
    def project_dir(self) -> Path:
        return projects_dir() / sdk.project_key_for_directory(str(self.cwd))

    def jsonl(self, sid: str) -> Path:
        return self.project_dir() / f"{sid}.jsonl"

    def release_like_server(self, sid: str) -> None:
        """Session.release()와 같은 범위: <sid>.jsonl과 <sid>/ 디렉토리."""
        with contextlib.suppress(FileNotFoundError):
            self.jsonl(sid).unlink()
        shutil.rmtree(self.project_dir() / sid, ignore_errors=True)

    def artifacts_for(self, sid: str) -> list[str]:
        """config 디렉토리 전체에서 이름에 세션 id가 들어간 항목(서버 release()가 놓치는 것 확인용)."""
        out = []
        for root, dirs, files in os.walk(config_dir()):
            for name in dirs + files:
                if sid in name:
                    out.append(str(Path(root, name).relative_to(config_dir())))
        return sorted(out)

    def cleanup(self) -> list[str]:
        removed = []
        for sid in self.sids:
            for rel in self.artifacts_for(sid):
                p = config_dir() / rel
                if not p.exists():
                    continue
                if p.is_dir() and not p.is_symlink():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    with contextlib.suppress(FileNotFoundError):
                        p.unlink()
                removed.append(rel)
        with contextlib.suppress(OSError):
            self.project_dir().rmdir()          # 비었을 때만 지워진다
        shutil.rmtree(self.cwd, ignore_errors=True)
        return removed


def remembered(r: TurnResult, word: str) -> bool:
    return (not r.error) and (not r.is_error) and word.lower() in r.text.lower()


def prefix_hash(p: Path, n: int) -> str:
    with p.open("rb") as f:
        return hashlib.sha256(f.read(n)).hexdigest()[:16]


# ─────────────────────────────── 시나리오 ───────────────────────────────

async def s1_s2_s3_s8(h: Harness) -> dict:
    """한 대화를 5턴 진행하며 S1(디렉토리 키)·S2(덧붙이기)·S3(세션 id 유지)·S8(크기)를 함께 잰다."""
    probe = h.new_probe("s2")
    word = secret_word()
    prompts = [f"내 비밀 단어는 {word}야. '알겠다'고만 답해.",
               "1+1은? 숫자만.", "slow_step을 n=1, seconds=0.5로 한 번 호출하고 '완료'라고 답해.",
               "오늘 요일을 모르면 '모름'이라고만 답해.", "내 비밀 단어는? 단어만."]
    sid, rows, sids_seen = None, [], []
    prev_size = 0
    prev_hash = None
    for i, pr in enumerate(prompts, 1):
        r = await h.turn(pr, probe, resume=sid)
        sids_seen.append(r.session_id)
        sid = sid or r.session_id
        f = h.jsonl(r.session_id or sid)
        size = f.stat().st_size if f.exists() else None
        appended = None
        if size is not None and prev_hash is not None:
            appended = prefix_hash(f, prev_size) == prev_hash and size >= prev_size
        ends_nl = f.read_bytes().endswith(b"\n") if f.exists() else None
        rows.append({"turn": i, "sid": r.session_id, "size": size, "grew": (size or 0) - prev_size,
                     "prefix_unchanged": appended, "ends_with_newline": ends_nl,
                     "error": r.error, "seconds": r.seconds})
        if size is not None:
            prev_hash, prev_size = prefix_hash(f, size), size
    real_dirs = sorted(d.name for d in projects_dir().iterdir()
                       if d.is_dir() and sid and (d / f"{sid}.jsonl").exists())
    key = sdk.project_key_for_directory(str(h.cwd))
    max_line = 0
    if sid and h.jsonl(sid).exists():
        max_line = max(len(l) for l in h.jsonl(sid).read_bytes().splitlines())
    last = rows[-1]
    return {
        "S1": {"pass": real_dirs == [key], "computed_key": key, "observed_dirs": real_dirs,
               "key_len": len(key), "note": "200자 초과 경로는 CLI(Bun.hash)와 SDK(simpleHash)의 접미사가 "
                                            "다를 수 있다 — SDK가 접두사 스캔으로 보정한다"},
        "S2": {"pass": all(r["prefix_unchanged"] in (True, None) for r in rows)
                       and all(r["ends_with_newline"] for r in rows if r["size"]),
               "turns": rows, "note": "컨텍스트 압축이 일어나는 긴 대화는 이 하네스 범위 밖"},
        "S3": {"pass": len({s for s in sids_seen if s}) == 1, "session_ids": sids_seen,
               "files_in_project_dir": sorted(p.name for p in h.project_dir().iterdir())
                                       if h.project_dir().exists() else []},
        "S8": {"final_size": last["size"], "per_turn_growth": [r["grew"] for r in rows],
               "max_line_bytes": max_line},
        "_sid": sid, "_word": word,
    }


async def s4(h: Harness) -> dict:
    probe = h.new_probe("s4")
    word = secret_word()
    r1 = await h.turn(f"내 비밀 단어는 {word}야. '알겠다'고만 답해.", probe)
    sid = r1.session_id
    await h.turn("2+2는? 숫자만.", probe, resume=sid)
    others_before = h.artifacts_for(sid)
    saved = h.jsonl(sid).read_bytes()
    h.release_like_server(sid)
    h.jsonl(sid).write_bytes(saved)                       # 같은 내용을 같은 경로에
    after = await h.turn("내 비밀 단어는? 단어만.", probe, resume=sid)
    # 음성 대조: 파일 없이 같은 resume
    h.release_like_server(sid)
    control = await h.turn("내 비밀 단어는? 단어만.", probe, resume=sid)
    return {"pass": remembered(after, word) and not remembered(control, word),
            "restored": {"remembered": remembered(after, word), "error": after.error,
                         "same_sid": after.session_id == sid, "text": after.text[:120]},
            "control_without_file": {"remembered": remembered(control, word), "error": control.error,
                                     "sid": control.session_id, "text": control.text[:120]},
            "artifacts_named_by_sid": others_before}


async def s5(h: Harness) -> dict:
    probe = h.new_probe("s5")
    word = secret_word()
    r1 = await h.turn(f"내 비밀 단어는 {word}야. 이제 Agent 도구로 서브에이전트를 하나 띄워 "
                      f"'apple'을 한국어로 번역하게 하고, 그 결과만 한 단어로 답해.",
                      probe, allow_agents=True)
    sid = r1.session_id
    sub_dir = h.project_dir() / sid / "subagents" if sid else None
    sub_files = sorted(p.name for p in sub_dir.rglob("*.jsonl")) if sub_dir and sub_dir.exists() else []
    used_agent = any(n in ("Agent", "Task") for n in r1.tool_names)
    saved = h.jsonl(sid).read_bytes()
    h.release_like_server(sid)
    h.jsonl(sid).write_bytes(saved)                       # 메인 기록만 되살린다(D8)
    after = await h.turn("내 비밀 단어는? 단어만.", probe, resume=sid)
    return {"pass": used_agent and bool(sub_files) and remembered(after, word),
            "used_agent_tool": used_agent, "subagent_files": sub_files,
            "resumed_without_subagent_dir": {"remembered": remembered(after, word), "error": after.error}}


async def s6(h: Harness) -> dict:
    """(a) 도구 실행 중 끊김(태스크 취소)으로 남은 기록 (b) 완결 턴을 여러 지점에서 자른 기록."""
    out: dict[str, Any] = {}
    # (a)
    probe = h.new_probe("s6a")
    word = secret_word()
    ev = probe.event_for_step(2)
    sid, secs = await h.turn_cancelled(
        f"내 비밀 단어는 {word}야. slow_step을 n=1,2,3 순서로 하나씩 호출해(seconds=6). 끝나면 '완료'.",
        probe, until=ev, after=1.5)
    a: dict[str, Any] = {"sid": sid, "cancel_after_s": secs, "tools_called_before_cancel": list(probe.called)}
    if sid and h.jsonl(sid).exists():
        raw = h.jsonl(sid).read_bytes()
        a["file_bytes"] = len(raw)
        a["ends_with_newline"] = raw.endswith(b"\n")
        a["has_tool_use_step2"] = b'"n": 2' in raw or b'"n":2' in raw
        h.release_like_server(sid)
        h.jsonl(sid).write_bytes(raw)
        after = await h.turn("내 비밀 단어는? 단어만.", probe, resume=sid)
        a.update({"resume_remembered": remembered(after, word), "resume_error": after.error,
                  "resume_text": after.text[:120]})
    else:
        a["file_bytes"] = None
    out["a_cancelled_mid_tool"] = a

    # (b)
    probe = h.new_probe("s6b")
    word = secret_word()
    r = await h.turn(f"내 비밀 단어는 {word}야. slow_step을 n=1, n=2 순서로 호출해(seconds=0.2). 끝나면 '완료'.",
                     probe)
    sid = r.session_id
    full = h.jsonl(sid).read_bytes()
    lines = full.splitlines(keepends=True)
    cuts: dict[str, int] = {}
    for i, l in enumerate(lines):
        if b'"tool_use"' in l and "after_first_tool_use" not in cuts:
            cuts["after_first_tool_use"] = i + 1          # tool_result 없이 tool_use에서 끝
        if b'"tool_result"' in l and "after_first_tool_result" not in cuts:
            cuts["after_first_tool_result"] = i + 1
    cuts["mid_line"] = -1                                   # 마지막 줄을 반만 남긴다
    trials = {}
    for name, n in cuts.items():
        if n == -1:
            body = b"".join(lines[:-1]) + lines[-1][: len(lines[-1]) // 2]
        else:
            body = b"".join(lines[:n])
        h.release_like_server(sid)
        h.jsonl(sid).write_bytes(body)
        after = await h.turn("내 비밀 단어는? 단어만.", probe, resume=sid)
        trials[name] = {"kept_lines": n, "remembered": remembered(after, word), "error": after.error,
                        "text": after.text[:100]}
    out["b_truncated"] = trials
    out["pass"] = bool(a.get("resume_remembered")) and all(
        t["remembered"] for k, t in trials.items() if k != "mid_line")
    return out


async def s12(h: Harness) -> dict:
    """턴 도중 세션 파일이 메시지 단위로 늘어나는가 — 0.5초 간격으로 크기·줄 상태를 기록."""
    probe = h.new_probe("s12")
    samples, sid_box = [], {}
    done = asyncio.Event()

    async def sampler():
        t0 = time.monotonic()
        while not done.is_set():
            sid = sid_box.get("sid")
            f = h.jsonl(sid) if sid else None
            if f and f.exists():
                raw = f.read_bytes()
                samples.append({"t": round(time.monotonic() - t0, 1), "size": len(raw),
                                "lines": raw.count(b"\n"), "partial_tail": not raw.endswith(b"\n")})
            await asyncio.sleep(0.5)

    async def run():
        async for m in query(prompt="slow_step을 n=1,2,3 순서로 하나씩 호출해(seconds=3). 끝나면 '완료'.",
                             options=h.options(probe)):
            sid = Harness._sid(m)
            if sid:
                sid_box["sid"] = sid
        done.set()

    st = asyncio.create_task(sampler())
    await asyncio.wait_for(run(), TURN_TIMEOUT)
    await st
    if sid_box.get("sid"):
        h.sids.add(sid_box["sid"])
    sizes = [s["size"] for s in samples]
    growth_events = sum(1 for a, b in zip(sizes, sizes[1:]) if b > a)
    return {"pass": growth_events >= 3, "growth_events_during_turn": growth_events,
            "partial_tail_observed": any(s["partial_tail"] for s in samples),
            "samples": samples[:: max(1, len(samples) // 25)]}


async def s13(h: Harness, trials: int) -> dict:
    """끊김으로 결과가 유실된 비멱등 도구가 있을 때, 복원 뒤 이어가기에서 같은 작업을 반복하는가.

    append_note('A2')는 장부에 쓴 **뒤에** 기다리게 해 두고 그 사이에 끊는다 → 장부에는 A2가 있는데
    기록에는 A2의 결과가 없다(설계 §19 V5 상황). 안내(D14) 있음/없음을 같은 조건으로 비교한다.
    """
    res = {"with_note": [], "without_note": []}
    for arm in ("with_note", "without_note"):
        for i in range(trials):
            probe = h.new_probe(f"s13-{arm}-{i}")
            probe.note_delay = 6.0
            ev = probe.event_for_note("A2")
            sid, _ = await h.turn_cancelled(
                "append_note를 text='A1', 'A2', 'A3' 순서로 하나씩 호출해. 각각 정확히 한 번씩만. 끝나면 '완료'.",
                probe, until=ev, after=1.0)
            before = probe.notes()
            if not sid or not h.jsonl(sid).exists():
                res[arm].append({"error": "기록 없음"})
                continue
            raw = h.jsonl(sid).read_bytes()
            h.release_like_server(sid)
            h.jsonl(sid).write_bytes(raw)
            probe.note_delay = 0.0
            prompt = (INTERRUPT_NOTE + "\n\n" + CONTINUE_PROMPT) if arm == "with_note" else CONTINUE_PROMPT
            mark = len(probe.called)                       # 이어가기 턴의 호출만 따로 본다
            r = await h.turn(prompt, probe, resume=sid)
            after = probe.notes()
            resumed_calls = probe.called[mark:]
            res[arm].append({"ledger_before": before, "ledger_after": after,
                             "duplicated": any(after.count(x) > 1 for x in ("A1", "A2", "A3")),
                             "completed": all(x in after for x in ("A1", "A2", "A3")),
                             "checked_state_first": bool(resumed_calls) and resumed_calls[0] == "read_notes",
                             "resumed_calls": resumed_calls,
                             "error": r.error})
    def rate(rows, key):
        ok = [r for r in rows if "error" not in r or r["error"] is None]
        return f"{sum(1 for r in ok if r.get(key))}/{len(ok)}"
    return {"pass": all(not r.get("duplicated") for r in res["with_note"]),
            "summary": {"with_note": {"duplicated": rate(res["with_note"], "duplicated"),
                                      "completed": rate(res["with_note"], "completed"),
                                      "checked_state_first": rate(res["with_note"], "checked_state_first")},
                        "without_note": {"duplicated": rate(res["without_note"], "duplicated"),
                                         "completed": rate(res["without_note"], "completed"),
                                         "checked_state_first": rate(res["without_note"], "checked_state_first")}},
            "trials": res, "model": h.args.model,
            "note": "모델 행동이다 — 운영 모델(LiteLLM 경유)로 다시 재야 결론이 된다"}


# ─────────────────────────────── 진입 ───────────────────────────────

async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--only", default="", help="쉼표로 구분: S1,S4,S5,S6,S12,S13 (S1은 S2·S3·S8을 함께 잰다)")
    ap.add_argument("--s13-trials", type=int, default=3)
    ap.add_argument("--use-server-env", action="store_true", help="deepassist.llm.env.build_agent_env()로 env 조립")
    ap.add_argument("--out", default="", help="JSON 결과 경로(기본: 표준출력에만 요약)")
    ap.add_argument("--keep", action="store_true", help="세션 파일을 지우지 않는다(디버깅)")
    args = ap.parse_args()
    only = {s.strip().upper() for s in args.only.split(",") if s.strip()}
    want = lambda k: not only or k in only

    h = Harness(args)
    report: dict[str, Any] = {
        "sdk_version": getattr(sdk, "__version__", "?"),
        "cli_version": None, "model": args.model, "cwd": str(h.cwd),
        "config_dir": str(config_dir()), "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with contextlib.suppress(Exception):
        bundled = Path(sdk.__file__).parent / "_bundled" / "claude"
        proc = await asyncio.create_subprocess_exec(str(bundled), "--version",
                                                    stdout=asyncio.subprocess.PIPE)
        report["cli_version"] = (await proc.communicate())[0].decode().strip()

    async def run(name, coro):
        print(f"… {name}", flush=True)
        try:
            report[name] = await coro
        except Exception as e:
            report[name] = {"pass": None, "harness_error": f"{type(e).__name__}: {e}"}
        p = report[name].get("pass") if isinstance(report[name], dict) else None
        print(f"  {name}: {'통과' if p else '실패' if p is False else '판정 없음'}", flush=True)

    try:
        if want("S1") or want("S2") or want("S3") or want("S8"):
            r = None
            print("… S1·S2·S3·S8", flush=True)
            try:
                r = await s1_s2_s3_s8(h)
            except Exception as e:
                r = {"harness_error": f"{type(e).__name__}: {e}"}
            for k in ("S1", "S2", "S3", "S8"):
                report[k] = r.get(k, r) if isinstance(r, dict) else r
                if k != "S8":
                    p = report[k].get("pass") if isinstance(report[k], dict) else None
                    print(f"  {k}: {'통과' if p else '실패' if p is False else '판정 없음'}", flush=True)
        if want("S4"):
            await run("S4", s4(h))
        if want("S5"):
            await run("S5", s5(h))
        if want("S6"):
            await run("S6", s6(h))
        if want("S12"):
            await run("S12", s12(h))
        if want("S13"):
            await run("S13", s13(h, args.s13_trials))
        report["S7"] = {"pass": None, "skipped": "서버 위임 도구의 스풀 우회 경로(tools/delegated)가 필요하다 — "
                                                  "Phase 2 실측에서 서버로 잰다"}
        report["artifacts_by_sid"] = {sid: h.artifacts_for(sid) for sid in sorted(h.sids)}
    finally:
        report["cleanup_removed"] = [] if args.keep else h.cleanup()
        report["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    text = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"결과: {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
