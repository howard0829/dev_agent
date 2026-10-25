"""기동 정리 앞의 고아 CLI 회수 — `transcript_restore.reap_orphan_clis` · `prepare_at_startup` 배선.

## 왜 이 테스트가 있나

서버가 죽어도 SDK가 띄운 CLI는 같이 죽지 않는다. 백그라운드 서브에이전트가 돌던 CLI는 수십 초 더 살며 세션 기록을
쓰고, 새 인스턴스의 기동 정리가 지운 파일을 정리 **뒤에** 되살려 복원이 `exists`로 거절됐다(2026-10-23 종단 실측:
SIGKILL 1/4 · SIGTERM 0/2 성공). 여기서는 실제 CLI 대신 **같은 명령줄 표식을 단 고아 프로세스**가 기록 파일을 계속
다시 쓰게 해 그 경합을 재현한다.

## 음성 대조
  · `test_without_reap_the_orphan_resurrects_the_file` — 회수를 빼면 파일이 되살아난다(재현이 진짜인지).
  · 수정 전 `transcript_restore.py`로 `test_startup_reaps_orphan_so_sweep_sticks`가 실패하는 것을 확인했다(2026-10-26).
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from deepassist import config, transcript_restore as tr

SID = "7b1f0c1e-8a7d-4e43-9a51-3f7c0f2b9d10"
SIG = ["--output-format", "stream-json", "--verbose", "--input-format", "stream-json"]

_WRITER = ("import sys,time,signal\n"
           "if sys.argv[2]=='1': signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
           "while True:\n"
           " open(sys.argv[1],'a').write('{\"type\":\"user\"}\\n') if sys.argv[1] else None\n"
           " time.sleep(0.05)\n")


def _orphan(cwd, target="", ignore_term=False, signature=True) -> int:
    """중간 프로세스가 띄우고 바로 끝나 init에 입양된 프로세스 — 죽은 서버의 CLI와 같은 처지."""
    argv = [sys.executable, "-c", _WRITER, str(target), "1" if ignore_term else "0"] + (SIG if signature else [])
    spawn = ("import subprocess,sys,json;"
             "p=subprocess.Popen(json.loads(sys.argv[1]),cwd=sys.argv[2],start_new_session=True,"
             "stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);print(p.pid)")
    out = subprocess.run([sys.executable, "-c", spawn, json.dumps(argv), str(cwd)],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip())


def _alive(pid) -> bool:
    """살아 있는가 — 좀비는 죽은 것으로 본다(회수 코드와 독립적으로 `ps`로 판정한다)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(st) and not st.startswith(("Z", "X"))


def _wait(cond, timeout=5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return cond()


@pytest.fixture
def env(tmp_path, monkeypatch):
    agent = tmp_path / "agent"
    agent.mkdir()
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.setattr(config, "AGENT_CWD", str(agent))
    monkeypatch.setattr(config, "TRANSCRIPT_SYNC", True)
    monkeypatch.setattr(config, "TRANSCRIPT_RESTORE", True)
    monkeypatch.setattr(tr, "project_dir", lambda: str(proj))
    monkeypatch.setattr(tr, "restore_available", lambda: True)
    pids: list[int] = []
    yield agent, proj, pids
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _startup():
    lock = asyncio.run(tr.prepare_at_startup("x"))
    assert lock is not None
    lock.close()


def test_startup_reaps_orphan_so_sweep_sticks(env):
    agent, proj, pids = env
    f = proj / f"{SID}.jsonl"
    pids.append(_orphan(agent, f))
    assert _wait(f.exists), "고아가 기록 파일을 쓰기 시작해야 재현이다"
    _startup()
    assert not _alive(pids[0]), "이 AGENT_CWD에서 도는 남의 CLI를 끝내지 않았다"
    time.sleep(0.5)
    assert not f.exists(), "정리 뒤 고아가 기록을 되살렸다 — 복원이 exists로 거절된다"


def test_without_reap_the_orphan_resurrects_the_file(env, monkeypatch):
    """음성 대조 — 회수를 빼면 신고 증상이 그대로 난다(정리는 지웠지만 파일이 다시 생긴다)."""
    agent, proj, pids = env
    monkeypatch.setattr(tr, "reap_orphan_clis", lambda: 0)
    f = proj / f"{SID}.jsonl"
    pids.append(_orphan(agent, f))
    assert _wait(f.exists)
    _startup()
    assert _wait(f.exists, 2.0), "고아가 살아 있으면 정리 뒤 파일이 되살아나야 한다"


def test_reap_spares_what_is_not_an_orphan_cli_of_this_agent_cwd(env, tmp_path):
    """다른 디렉토리의 CLI · 표식 없는 프로세스 · 이 프로세스의 자식은 건드리지 않는다(공유 자원은 확실한 키로만)."""
    agent, proj, pids = env
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    other_cwd = _orphan(elsewhere)
    no_sig = _orphan(agent, signature=False)
    pids += [other_cwd, no_sig]
    child = subprocess.Popen([sys.executable, "-c", _WRITER, "", "0"] + SIG, cwd=agent)
    pids.append(child.pid)
    target = _orphan(agent)
    pids.append(target)
    try:
        assert _wait(lambda: all(_alive(p) for p in pids))
        assert tr.reap_orphan_clis() == 1
        assert not _alive(target)
        assert _alive(other_cwd), "다른 AGENT_CWD의 CLI를 끝냈다"
        assert _alive(no_sig), "SDK 표식이 없는 프로세스를 끝냈다"
        assert child.poll() is None, "이 프로세스의 자식을 끝냈다"
    finally:
        child.kill()
        child.wait()


def test_reap_escalates_to_sigkill_when_term_is_ignored(env, monkeypatch):
    agent, proj, pids = env
    monkeypatch.setattr(tr, "_REAP_GRACE", 0.5)
    pid = _orphan(agent, ignore_term=True)
    pids.append(pid)
    assert _wait(lambda: _alive(pid))
    time.sleep(0.3)
    assert tr.reap_orphan_clis() == 1
    assert not _alive(pid)


def test_reap_runs_only_with_lock_but_regardless_of_restore_knob(env, monkeypatch):
    """회수는 잠금을 쥔 인스턴스만 — 노브를 꺼도 돈다(결과를 받을 서버가 없는 CLI다). 잠금을 못 얻으면 돌지 않는다."""
    calls = []
    monkeypatch.setattr(tr, "reap_orphan_clis", lambda: calls.append(1) or 0)
    monkeypatch.setattr(config, "TRANSCRIPT_RESTORE", False)
    monkeypatch.setattr(config, "INSTANCE_LOCK_WAIT", 0)
    _startup()
    assert calls == [1]
    other = tr.acquire_instance_lock()
    try:
        assert asyncio.run(tr.prepare_at_startup("x")) is None
    finally:
        other.close()
    assert calls == [1], "잠금 없이 회수하면 같은 AGENT_CWD의 살아 있는 인스턴스의 CLI를 죽인다"
