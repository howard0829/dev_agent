#!/usr/bin/env python3
"""다중 대화 탭 UI 종단 실측 — **실제 서버** · 실제 SDK/CLI · 가짜 LLM · 실제 확장 코드 · **실제 Chromium의 실제 webview**.

설계 docs/design/multi-session-tabs.html §13. `multi_tab_e2e.py`가 세션 코드만 돌렸다면, 이 하네스는 화면까지 잇는다 —
`ChatPanelProvider`가 만든 HTML(CSP 포함)을 Chromium에 올리고 webview 안에서 실제로 클릭 · 입력한다(`multi_tab_ui_e2e_client.js`).

- U0 열기 · 헤더 버튼 · 탭 키 저장 · 상태바(세션 하나면 종전 문구) · 포커스 없이 열면 잠그지 않는다
- U3 탭이 하나일 때 닫았다 연다 — 같은 대화가 한 번만 그려진다(연결 유지)
- U1 ＋ 새 탭으로 셋 · 동시 턴 · 한 탭 중지 · 한 탭 재연결 · 나머지 탭 무영향 · 상태바 합계 · 실행 아이콘 · 그룹 잠금 한 번
- U2 실행 중인 탭을 닫는다 → 끝나면 기록에 보관 → 기록 패널에서 다시 연다(화면 · 같은 SDK 세션) · 목록의 상태 배지
- U5 채팅 탭이 남으면 잠금 유지 · 마지막이 떠나면 해제(#18)
- U6 상한 10(11번째 안내) · 탭 10개 동시 턴
- U7 턴 도중 종료(4초 예산) · U4 다시 열면 탭 · 제목 그대로 · 보이는 탭만 넘겨받고 가려 둔 탭은 자기 대화(#20) · 휴면(M15) · 겹친 탭 닫기

⚠ VSCode 워크벤치(탭 그룹 · WebviewPanel · 잠금 명령 · 복원 탭 넘겨주기)는 흉내다 — 실측으로 적어 둔 동작만 따른다. `extension.ts`의 명령 등록 ·
  실제 탭 API · 실제 창 닫기는 `vscode_multi_tab_e2e.py`(실제 VSCode)의 몫이다.

실행 (리포 루트, 서버 의존성 · node 20+ · playwright(chromium))
    python tools/harness/multi_tab_ui_e2e.py
    python tools/harness/multi_tab_ui_e2e.py --only U3,U1 --keep /tmp/tabs-ui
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
DRIVER = Path(__file__).resolve().parent / "multi_tab_ui_e2e_client.js"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", help="작업 폴더를 지우지 않고 이 경로에 남긴다")
    ap.add_argument("--json")
    ap.add_argument("--only", help="U3,U1 … (U0은 언제나 돈다)")
    ap.add_argument("--playwright", default="playwright", help="playwright 패키지 디렉토리(전역에 없을 때)")
    args = ap.parse_args()
    home = Path(tempfile.mkdtemp(prefix="da-tabs-ui-"))
    work = Path(args.keep) if args.keep else Path(tempfile.mkdtemp(prefix="da-tabs-cli-"))
    work.mkdir(parents=True, exist_ok=True)
    llm = H.FakeLLM()
    server = H.Server(llm.port, home, 60.0)
    rep = H.Report()
    try:
        h = server.health()
        print(f"서버 기동: v{h.get('version')} · sdk {h.get('sdk_version')} · cli {h.get('cli')}", flush=True)
        proc = subprocess.run(["node", str(DRIVER), "--url", server.url, "--work", str(work),
                               "--health", f"http://127.0.0.1:{server.port}/api/health", "--playwright", args.playwright,
                               "--only", args.only or ""],
                              cwd=str(ROOT / "deepassist-vscode"), capture_output=True, text=True, timeout=1500)
        done = None
        for line in proc.stdout.splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "check" in r:
                rep.check("client", r["check"], r["ok"], r.get("detail", ""))
            elif "info" in r:
                print(f"    · {r['info']}: {json.dumps({k: v for k, v in r.items() if k != 'info'}, ensure_ascii=False)[:400]}", flush=True)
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
