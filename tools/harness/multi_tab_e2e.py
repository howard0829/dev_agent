#!/usr/bin/env python3
"""다중 대화 탭 종단 실측 — **실제 서버** · 실제 SDK/CLI · 가짜 LLM · **실제 확장 코드**(node).

설계 docs/design/multi-session-tabs.html §13. `multi_tab_phase0.py`가 서버 불변식을 가짜 클라로 쟀다면, 이 하네스는 구현된 클라
(`SessionManager` · `ChatSession` · 실제 `ws`)가 실제 서버에 붙어 아래를 해내는지 잰다(`multi_tab_e2e_client.js`가 구동한다).

- E1 탭 셋 동시 턴(도구 위임 포함) — 자기 답만 · 오류 없음 · 세션 분리 · 실행 표시 해제
- E2 탭 하나를 닫는다 — 세션을 끝내고 대화를 기록에 보관(closed/archived)
- E3 기록에서 다시 연다 — 새 탭이 실제 서버에 복원을 올리고 다음 턴이 **같은 SDK 세션**으로 이어진다(resume)
- E4 재시작 — 종료(화면 저장 · 잠금 해제) 뒤 다시 띄우면 탭 · 대화가 그대로, 휴면 탭은 보일 때 연결 · 복원
- 서버: 끝난 뒤 load 0 · CLI 자식 0 · 서버 로그 판독(Traceback · WARNING)

⚠ VSCode(확장 호스트 · webview · 탭 API)는 재지 않는다 — 실제 VSCode 점검표(설계 §13)의 몫이다.

실행 (리포 루트, 서버 의존성 · node 20+)
    python tools/harness/multi_tab_e2e.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_stability as H  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DRIVER = Path(__file__).resolve().parent / "multi_tab_e2e_client.js"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", help="작업 폴더를 지우지 않고 이 경로에 남긴다")
    ap.add_argument("--json")
    args = ap.parse_args()
    home = Path(tempfile.mkdtemp(prefix="da-tabs-e2e-"))
    work = Path(args.keep) if args.keep else Path(tempfile.mkdtemp(prefix="da-tabs-cli-"))
    work.mkdir(parents=True, exist_ok=True)
    llm = H.FakeLLM()
    server = H.Server(llm.port, home, 8.0)
    rep = H.Report()
    try:
        h = server.health()
        print(f"서버 기동: v{h.get('version')} · sdk {h.get('sdk_version')} · cli {h.get('cli')}", flush=True)
        proc = subprocess.run(["node", str(DRIVER), "--url", server.url, "--work", str(work)],
                              cwd=str(ROOT / "deepassist-vscode"), capture_output=True, text=True, timeout=900)
        done = None
        for line in proc.stdout.splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "check" in r:
                rep.check("client", r["check"], r["ok"], r.get("detail", ""))
            elif r.get("done"):
                done = r
        if done is None:
            rep.check("client", "구동기가 끝까지 돌았다", False, (proc.stderr or proc.stdout)[-2000:])
        elif done.get("logs"):
            print("구동기 로그(끝):\n  " + "\n  ".join(done["logs"]))
        deadline = time.time() + 30
        while time.time() < deadline and (server.health().get("load", {}).get("sessions") or server.cli_children()):
            time.sleep(0.5)
        load = server.health().get("load", {})
        rep.check("server", "끝난 뒤 연결 0", not load.get("sessions"), json.dumps(load, ensure_ascii=False))
        rep.check("server", "끝난 뒤 CLI 자식 0", not server.cli_children(), str(len(server.cli_children())))
    finally:
        log = server.log_text()
        server.stop()
        llm.close()
    print("\n== log: 서버 로그 판독")
    H.scan_log(rep, log)
    fails = [r for r in rep.rows if not r["ok"]]
    print(f"\n결과: {len(rep.rows) - len(fails)}/{len(rep.rows)} PASS" + (f" · FAIL {len(fails)}" if fails else ""))
    if args.json:
        Path(args.json).write_text(json.dumps(rep.rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    shutil.rmtree(home, ignore_errors=True)
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
