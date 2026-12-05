#!/usr/bin/env python3
"""편집기를 함께 쓰는 사용자 실측 — **실제 VSCode** · 설치한 vsix(또는 개발 중인 확장) · 실제 서버 · 실제 SDK/CLI · 가짜 LLM(ADR-0019).

다른 하네스는 "에이전트만 일하는 화면"을 잰다. 이 하네스는 에이전트가 도는 동안 **사용자가 편집기에서 타이핑하고 파일을 고치는** 상황을 잰다 —
1.4.0까지 실제 VSCode 시나리오가 모두 통과했는데도 글자와 코드를 잃던 것이 여기 있었다(2026-11-29).

    D  타이핑하는 동안 — 대조군(에이전트 없음) · 에이전트가 다른 파일을 고침 · 옆 채팅의 턴이 끝남. 글자가 전부 사용자의 파일에 들어가는가
    B  채팅 탭을 모두 닫고 타이핑하는 동안 에이전트가 파일을 고침. 글자가 에이전트의 파일에 들어가지 않는가
    R  되돌리기 — 그 턴만 · 그 뒤 바뀌었으면 확인 창(실제 클릭) · 차이 보기 · 강행 · 취소의 취소 · 새 대화 · 두 탭 · 빈 파일 · 새 파일 ·
       저장하지 않은 편집 · 모든 그룹이 채팅일 때 "열기" · 끊긴 턴의 카드 · 다시 로드한 뒤 비활성
    T  읽기 · 입력 · 테마 · 강제 종료 — 위로 올려 읽는 위치(실제 휠) · 내 글의 <…> · 다른 탭의 ↑ 기록 · Switch App 숨김 ·
       테마 열둘의 코드 · 전송 버튼 대비 · 보낸 지 4초 만의 kill -9

음성 대조: `--vsix <1.4.0 vsix>`로 돌리면 D의 수정 · 종료와 B가 매회 실패한다(대조군은 통과).

⚠ VSCode 창이 실제로 뜬다 — **다른 VSCode 하네스와 동시에 돌리지 않는다**(포커스를 잰다). 확인 창은 `window.dialogStyle: custom`으로 띄운다(OS 창은 누를 수 없다).
⚠ `--vsix`는 VSCode CLI로 임시 확장 폴더에 설치한다. macOS에서 HOME만 바꿔 격리하지 말 것 — Electron은 실제 프로필을 쓴다.

실행 (리포 루트 · 서버 의존성 · node 20+ · playwright-core)
    python tools/harness/vscode_editing_e2e.py --playwright /path/to/node_modules/playwright-core --vsix deepassist-vscode/deepassist-1.4.1.vsix
    xvfb-run -a python tools/harness/vscode_editing_e2e.py --playwright … --code /usr/share/code/code --only D,B
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_stability as ss  # noqa: E402
from vscode_multi_tab_e2e import beacon_snapshot, reap_beacons  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "deepassist-vscode"
DRIVER = Path(__file__).resolve().parent / "vscode_editing_driver.js"
CODE = "/Applications/Visual Studio Code.app/Contents/MacOS/Code" if sys.platform == "darwin" else "/usr/share/code/code"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--playwright", required=True, help="playwright(-core) 패키지 디렉토리")
    ap.add_argument("--code", default=CODE)
    ap.add_argument("--only", help="D · B · R · T")
    ap.add_argument("--reps", type=int, default=3, help="타이핑 시행 횟수")
    ap.add_argument("--vsix", help="설치해서 잴 vsix(없으면 개발 중인 확장)")
    ap.add_argument("--keep", help="스크린샷 · 로그를 남길 디렉토리")
    args = ap.parse_args()
    beacons = beacon_snapshot() if sys.platform != "win32" else None

    build = subprocess.run(["node", "esbuild.js"], cwd=EXT, capture_output=True, text=True)
    if build.returncode != 0:
        print("확장 빌드 실패:", build.stderr[-500:])
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="vsc-tabs-"))
    keep = Path(args.keep) if args.keep else tmp / "keep"
    keep.mkdir(parents=True, exist_ok=True)
    ws = tmp / "workspace"
    (ws / "src").mkdir(parents=True)
    for i in range(4):
        (ws / "src" / f"mod_{i}.py").write_text(f"# mod {i}\nprint({i})\n", encoding="utf-8")
    home = tmp / "server-home"
    home.mkdir()
    llm = ss.FakeLLM()
    server_env: dict = {}
    server = ss.Server(llm.port, home, 60.0, extra_env=server_env)
    rep = ss.Report()
    user_data = tmp / "ud"
    (user_data / "User").mkdir(parents=True)
    (user_data / "User" / "settings.json").write_text(json.dumps({
        "gtas.serverUrl": server.url.removesuffix("/ws"), "gtas.llmProvider": "vLLM",
        "gtas.providerConfigs": {"vLLM": {"model": ss.MODEL}}, "gtas.autoUpdate": "off",
        "security.workspace.trust.enabled": False, "workbench.startupEditor": "none", "update.mode": "none",
        "telemetry.telemetryLevel": "off", "extensions.autoUpdate": False, "workbench.tips.enabled": False,
        "window.restoreWindows": "all", "workbench.editor.enablePreview": False, "window.confirmSaveUntitledWorkspace": False,
        "window.dialogStyle": "custom", "accessibility.signalOptions.volume": 0, "files.autoSave": "off",
    }), encoding="utf-8")
    if args.vsix:
        base = Path(args.code).resolve().parent
        cli = base.parent / "Resources" / "app" / "bin" / "code" if sys.platform == "darwin" else base / "bin" / "code"
        r = subprocess.run([str(cli), "--user-data-dir", str(user_data), "--extensions-dir", str(tmp / "ext"),
                            "--install-extension", str(Path(args.vsix).resolve()), "--force"], capture_output=True, text=True, timeout=180)
        rep.check("vscode", "vsix 설치", r.returncode == 0, (r.stdout + r.stderr)[-300:])
    ctl_dir = tmp / "ctl"
    ctl_dir.mkdir()
    cfg = {"playwright": args.playwright, "code": args.code, "ext": str(EXT), "userData": str(user_data),
           "extDir": str(tmp / "ext"), "workspace": str(ws), "shots": str(keep), "ctl": str(ctl_dir),
           "health": f"http://127.0.0.1:{server.port}/api/health", "only": args.only.split(",") if args.only else [],
           "installed": bool(args.vsix), "reps": args.reps}
    infos = []
    prev_logs: list[str] = []
    try:
        h = server.health()
        print(f"서버 기동: v{h.get('version')} · sdk {h.get('sdk_version')} · VSCode {args.code}", flush=True)
        proc = subprocess.Popen(["node", str(DRIVER), json.dumps(cfg)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        done = False
        for line in proc.stdout:
            try:
                o = json.loads(line)
            except ValueError:
                continue
            if "check" in o:
                rep.check("vscode", o["check"], o["ok"], o.get("detail", ""))
            elif "info" in o:
                infos.append(o)
                print(f"    · {o['info']}: {json.dumps({k: v for k, v in o.items() if k != 'info'}, ensure_ascii=False)[:400]}", flush=True)
            elif o.get("ctl") == "stop_server":
                prev_logs.append(server.log_text())
                server.stop()
                (ctl_dir / "stopped").write_text("1")
            elif o.get("ctl") == "start_server":
                server = ss.Server(llm.port, home, 60.0, port=server.port, extra_env=server_env)
                (ctl_dir / "started").write_text("1")
            elif o.get("done"):
                done = True
        proc.wait(timeout=120)
        if not done:
            rep.check("vscode", "드라이버가 끝까지 돌았다", False, proc.stderr.read()[-1500:])

        deadline = time.time() + 30
        while time.time() < deadline and (server.health().get("load", {}).get("sessions") or server.cli_children()):
            time.sleep(0.5)
        load = server.health().get("load", {})
        rep.check("server", "끝난 뒤 연결 0 · CLI 자식 0", not load.get("sessions") and not server.cli_children(), json.dumps(load, ensure_ascii=False))

        exthost = "\n".join(p.read_text(errors="replace") for p in user_data.rglob("exthost.log"))
        bad = [ln for ln in exthost.splitlines() if "deepassist" in ln.lower() and re.search(r"\[error\]|Error:", ln)]
        rep.check("vscode", "확장 호스트 로그에 확장 오류 없음", not bad, f"{len(bad)}줄", bad[:5])
        out_logs = [p for p in user_data.rglob("*.log") if "DeepAssist" in p.name]
        text = "\n".join(p.read_text(errors="replace") for p in out_logs)
        (keep / "deepassist-output.log").write_text(text, encoding="utf-8")
        (keep / "exthost.log").write_text(exthost, encoding="utf-8")
        locks = [ln for ln in text.splitlines() if "채팅 그룹 잠금" in ln]
        print("    · 그룹 잠금 로그:", *[ln.split("] ", 1)[-1] for ln in locks[:12]], sep="\n        ")
        rep.check("vscode", "그룹 잠금 '해제 보류'가 없다(#18)", not any("해제 보류" in ln for ln in locks), f"{len(locks)}줄")
        fails_in_log = [ln for ln in text.splitlines() if re.search(r"실패|판정하다|webview 예외", ln) and "workspace_metadata" not in ln
                        and not (prev_logs and re.search(r"재연결|연결 실패|ECONNREFUSED", ln))]
        rep.check("vscode", "확장 출력 로그에 실패 · webview 예외 없음", not fails_in_log, f"{len(fails_in_log)}줄", fails_in_log[:8])
        if fails_in_log:
            print("      " + "\n      ".join(fails_in_log[:8]))
    finally:
        log = "\n".join(prev_logs + [server.log_text()])
        server.stop()
        llm.close()
        (keep / "server.log").write_text(log, encoding="utf-8")
        if beacons is not None:
            reaped = reap_beacons(beacons)
            if reaped:
                print(f"  · 이 실행이 ~/.deepassist/run에 남긴 죽은 표지 {len(reaped)}개를 거뒀다(T의 kill -9)")
    print("\n== log: 서버 로그 판독")
    ss.scan_log(rep, log)
    fails = [r for r in rep.rows if not r["ok"]]
    print(f"\n결과: {len(rep.rows) - len(fails)}/{len(rep.rows)} PASS" + (f" · FAIL {len(fails)}" if fails else ""))
    (keep / "result.json").write_text(json.dumps({"rows": rep.rows, "infos": infos}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"스크린샷 · 로그: {keep}")
    if not args.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
