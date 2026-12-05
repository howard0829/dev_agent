#!/usr/bin/env python3
"""다중 대화 탭 실측 — **실제 VSCode** · 개발 중인 확장 · 실제 서버 · 실제 SDK/CLI · 가짜 LLM.

설계 docs/design/multi-session-tabs.html §13 "실제 VSCode에서 확인할 것". `multi_tab_e2e.py`가 확장의 세션 코드를 node에서 돌렸다면,
이 하네스는 VSCode 자체를 잰다 — 탭 · 그룹 · 상태바 · 명령 팔레트 · webview 수명(가려진 탭 · 복원된 탭) · 창 닫기와 다시 열기.
`vscode_multi_tab_driver.js`가 Playwright(Electron)로 조작한다.

    V0  채팅 열기 · 연결 하나 · 헤더 버튼 · 상태바(세션 하나면 종전 문구)
    V3  탭이 하나일 때 닫았다 연다 — 같은 대화가 그대로(연결 유지)
    V1  탭 3개 동시 턴 — 한 탭 중지 · 나머지 탭의 답변 · 도구 카드 · 상태바 합계(한 탭의 끊김은 multi_tab_ui_e2e.py가 잰다)
    V2  실행 중인 탭을 닫는다 — 상태바에 남고, 끝나면 기록에 보관 · 기록 패널에서 다시 열면 화면과 맥락(같은 SDK 세션)
    V5  채팅 그룹 잠금 — 채팅 탭이 남으면 잠긴 채 · 마지막이 떠나면 풀린다(#18)
    V6  상한 10(11번째 안내) · 탭 10개 동시 턴(#25) · 메모리(#29)
    V7  턴 도중 창을 닫는다 — 종료 시간(#28) · 다시 열면 화면 사본 · 자동 이어가기 없음
    V4  다시 열면 탭 수 · 제목 그대로 · 가려 둔 탭은 자기 대화(#20) · 휴면(M15)
    V17 (요청할 때만) 승인 게이트 — 서버를 DEEPASSIST_APPROVAL_TOOLS=read,write,bash,edit,web_search,web_fetch로 띄우고 실제 webview 카드에서 승인 · 거절(write · bash · edit는 워크스페이스의 파일로, 웹 도구는 도구 카드로 실행 여부를 잰다)
    V16 (요청할 때만) 같은 작업 공간의 두 창 — 창마다 확장 호스트 · 탭 셋씩 동시 턴 · 다른 창 대화 잠금 · 닫으면 넘겨받기 · 창을 닫으면 잠금만 풀린다
    V18 (요청할 때만) 크래시 뒤 재실행 — 턴 도중 메인 프로세스 SIGKILL · 남은 잠금을 Windows · macOS 형태(시작 표식 없음)로 두고 pid를 살아 있는 다른 프로세스에 준다 → 대화를 되찾고 기록이 "다른 창"이 아니다 · 살아 있는 창의 표지는 빼앗지 않는다

⚠ VSCode 창이 실제로 뜬다(Linux는 Xvfb 권장). 사용자 데이터 · 확장 폴더는 임시 디렉토리다.
⚠ 재지 않는 것: OS IME 실입력 · 탭 끌어 옮기기(드래그) · Windows · Remote-SSH.

실행 (리포 루트 · 서버 의존성 · node 20+ · playwright 또는 playwright-core 패키지 디렉토리)
    xvfb-run -a python tools/harness/vscode_multi_tab_e2e.py --playwright /path/to/node_modules/playwright --code /usr/share/code/code
    … --only V0,V3,V1 --keep /tmp/vsc-tabs
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_stability as ss  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "deepassist-vscode"
DRIVER = Path(__file__).resolve().parent / "vscode_multi_tab_driver.js"
CODE = "/Applications/Visual Studio Code.app/Contents/MacOS/Code" if sys.platform == "darwin" else "/usr/share/code/code"


RUN_DIR = Path.home() / ".deepassist" / "run"


def beacon_snapshot() -> tuple[bool, set[str]]:
    """실행 전 실제 `~/.deepassist/run` — 확장(1.4.4~)은 그 창의 HOME에 생존 표지를 연다. macOS에서는 HOME을 바꿔 격리할 수 없다(키체인 창)."""
    return RUN_DIR.exists(), ({p.name for p in RUN_DIR.iterdir()} if RUN_DIR.exists() else set())


def reap_beacons(snap: tuple[bool, set[str]]) -> list[str]:
    """이 실행이 남긴 죽은 표지(V18의 SIGKILL)만 거둔다 — 새로 생겼고 · 이름이 표지 형식이고 · 듣는 쪽이 없는(ECONNREFUSED) 파일.

    같은 PC에서 사용자의 실제 VSCode가 그동안 연 표지는 살아 있으므로 남는다. 제품은 크래시 소켓을 지우지 않는다(`lease-beacon.ts` 머리말) —
    이것은 하네스가 만든 시험 흔적의 정리다.
    """
    existed, before = snap
    removed: list[str] = []
    if not RUN_DIR.exists():
        return removed
    for f in RUN_DIR.iterdir():
        if f.name in before or not re.fullmatch(r"lease-[0-9a-f]{16}\.sock", f.name):
            continue
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(1.0)
            s.connect(str(f))
        except ConnectionRefusedError:
            f.unlink(missing_ok=True)
            removed.append(f.name)
        except OSError:
            pass
        finally:
            s.close()
    if not existed and not any(RUN_DIR.iterdir()):
        RUN_DIR.rmdir()
    return removed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--playwright", required=True, help="playwright(-core) 패키지 디렉토리")
    ap.add_argument("--code", default=CODE)
    ap.add_argument("--only", help="V1,V2 … (V0은 언제나 돈다 · V8 · V9 · V10 · V11 · V12 · V13은 요청할 때만 — V10은 기록 한도를 2로 낮춰 띄운다 · V11은 4방향 이동 · V12는 2×3 · 3×2 · 3×3 격자 · V13은 마우스 끌기 · 새 창 · V15는 Windows · macOS IME 순서 · V16은 같은 작업 공간의 두 창 · V17은 승인 카드 — 서버를 승인 도구 read · write · bash · edit · web_search · web_fetch로 띄운다 · V18은 크래시 뒤 재실행)")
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
    server_env = {"DEEPASSIST_APPROVAL_TOOLS": "read,write,bash,edit,web_search,web_fetch"} if args.only and "V17" in args.only.split(",") else {}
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
        **({"gtas.transcript.maxConversations": 2} if args.only and "V10" in args.only.split(",") else {}),
    }), encoding="utf-8")
    ctl_dir = tmp / "ctl"
    ctl_dir.mkdir()
    cfg = {"playwright": args.playwright, "code": args.code, "ext": str(EXT), "userData": str(user_data),
           "extDir": str(tmp / "ext"), "workspace": str(ws), "shots": str(keep), "ctl": str(ctl_dir),
           "health": f"http://127.0.0.1:{server.port}/api/health", "only": args.only.split(",") if args.only else []}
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
                print(f"  · 이 실행이 ~/.deepassist/run에 남긴 죽은 표지 {len(reaped)}개를 거뒀다")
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
