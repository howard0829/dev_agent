#!/usr/bin/env python3
"""클라 업데이트 실측 — **실제 VSCode**에 설치한 구버전 vsix가 서버의 게시 알림으로 새 버전에 올라가고, 대화가 이어지는가.

게시 직전 점검(ADR-0008 · `docs/ops/client-update-test.html`의 수동 시나리오를 실제 사용자 경로로 자동화). 사용자가 겪는 순서 그대로다:
  U1  구버전(`--from`, 예: 1.3.2) vsix를 VSCode CLI로 설치 → 채팅에서 한 턴(도구 위임 포함) — 게시본이 없는 서버라 알림이 없다
  U2  운영자 배포 — **실제 `build_client.sh`로** 새 버전을 테스트 배포 디렉토리에 게시하고(서버가 떠 있는 동안 — 게시는 재기동 없이 반영된다)
      서버를 같은 포트로 재시작한다(구버전 클라의 자동 재연결은 3회 · 약 7초라 빌드 시간 동안 내려 두면 재연결을 멈춘다)
  U3  클라가 자동 재연결 → `session_init.client_update` → 알림 "새 버전 v… 이 있습니다" → "지금 업데이트"(확장의 설치 경로) → "지금 다시 로드"
  U4  다시 로드한 창 — 새 버전이 활성 · 그 대화가 탭으로 돌아와(화면 사본) 같은 SDK 세션으로 다음 턴이 이어진다 · 새 버전 기능(＋ 새 탭 · 기록)
  끝: 확장 폴더에 새 버전 · 확장 호스트 · 출력 로그에 확장 오류 없음 · 서버 로그 판독

⚠ 서버 주소: 구버전 vsix에는 운영 주소가 구워져 있으므로 테스트 서버는 사용자 설정 `gtas.serverUrl`로 가리킨다(두 버전 모두 설정이 우선한다).
⚠ VSCode는 **기본 위치**(사용자 데이터 `~/.config/Code` · 확장 `~/.vscode/extensions`)로 띄우고 HOME만 임시 디렉토리로 바꿔 격리한다 — 확장의 CLI 설치는
  `--extensions-dir` 없이 기본 위치에 깔므로, `--extensions-dir`로 띄우면 설치는 "완료"인데 적용되지 않는다(2026-11-28 첫 실행에서 확인 — 사용자가 확장 폴더를
  바꿔 쓰는 경우의 실제 동작이기도 하다). 배포 디렉토리도 임시 — 실제 배포 디렉토리(서버의 `DEEPASSIST_CLIENT_DIST_DIR`)를 건드리지 않는다.

실행 (리포 루트 · 서버 의존성 · node 20+ · playwright(-core) · Linux는 `xvfb-run` · 비root)
    xvfb-run -a python tools/harness/vscode_upgrade_e2e.py --playwright <dir> --code <code 실행 파일> --from deepassist-vscode/deepassist-1.3.2.vsix --keep /tmp/upgrade
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_stability as ss  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "deepassist-vscode"
DRIVER = Path(__file__).resolve().parent / "vscode_upgrade_driver.js"


def vsix_version(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("extension/package.json"))["version"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--playwright", required=True)
    ap.add_argument("--code", required=True, help="VSCode 실행 파일(Electron). CLI는 같은 설치의 bin/code를 쓴다")
    ap.add_argument("--from", dest="old", required=True, help="설치해 둘 구버전 vsix")
    ap.add_argument("--keep", help="스크린샷 · 로그를 남길 디렉토리")
    args = ap.parse_args()
    old = Path(args.old).resolve()
    new_version = json.loads((EXT / "package.json").read_text(encoding="utf-8"))["version"]
    old_version = vsix_version(old)
    tmp = Path(tempfile.mkdtemp(prefix="vsc-upgrade-"))
    keep = Path(args.keep) if args.keep else tmp / "keep"
    keep.mkdir(parents=True, exist_ok=True)
    ws = tmp / "workspace"
    (ws / "src").mkdir(parents=True)
    for i in range(4):
        (ws / "src" / f"mod_{i}.py").write_text(f"# mod {i}\nprint({i})\n", encoding="utf-8")
    home = tmp / "server-home"
    home.mkdir()
    dist = tmp / "dist-client"
    dist.mkdir()
    llm = ss.FakeLLM()
    env = {"DEEPASSIST_CLIENT_DIST_DIR": str(dist)}
    server = ss.Server(llm.port, home, 60.0, extra_env=env)
    rep = ss.Report()
    vhome = tmp / "home"
    user_data, ext_dir = vhome / ".config" / "Code", vhome / ".vscode" / "extensions"
    (user_data / "User").mkdir(parents=True)
    (user_data / "User" / "settings.json").write_text(json.dumps({
        "gtas.serverUrl": server.url.removesuffix("/ws"), "gtas.llmProvider": "vLLM",
        "gtas.providerConfigs": {"vLLM": {"model": ss.MODEL}},
        "security.workspace.trust.enabled": False, "workbench.startupEditor": "none", "update.mode": "none",
        "telemetry.telemetryLevel": "off", "extensions.autoUpdate": False, "extensions.autoCheckUpdates": False,
        "workbench.tips.enabled": False, "window.restoreWindows": "all", "workbench.editor.enablePreview": False,
    }), encoding="utf-8")
    cli = Path(args.code).resolve().parent / "bin" / "code"
    r = subprocess.run([str(cli), "--install-extension", str(old), "--force"], env={**os.environ, "HOME": str(vhome)},
                       capture_output=True, text=True, timeout=180)
    installed = [p.name for p in ext_dir.glob("*deepassist*")] if ext_dir.exists() else []
    rep.check("U1", f"구버전 v{old_version} vsix를 VSCode CLI로 설치", r.returncode == 0 and installed, (r.stdout + r.stderr)[-400:] + f" · {installed}")
    ctl = tmp / "ctl"
    ctl.mkdir()
    cfg = {"playwright": args.playwright, "code": args.code, "home": str(vhome), "workspace": str(ws),
           "shots": str(keep), "ctl": str(ctl), "health": f"http://127.0.0.1:{server.port}/api/health", "old": old_version, "new": new_version,
           "transcripts": str(user_data / "User" / "globalStorage" / "gtas.deepassist" / "transcripts")}
    prev_logs: list[str] = []
    try:
        print(f"서버 기동 · 구버전 v{old_version} → 새 버전 v{new_version}(작업 트리) · VSCode {args.code}", flush=True)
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
                print(f"    · {o['info']}: {json.dumps({k: v for k, v in o.items() if k != 'info'}, ensure_ascii=False)[:400]}", flush=True)
            elif o.get("ctl") == "deploy":
                b = subprocess.run(["bash", str(ROOT / "build_client.sh"), "--notes", "업데이트 실측"], cwd=str(ROOT),
                                   env={**os.environ, "PUBLISH_DIR": str(dist), "GTAS_SERVER_URL": server.url},
                                   capture_output=True, text=True, timeout=600)
                man = json.loads((dist / "latest.json").read_text(encoding="utf-8")) if (dist / "latest.json").exists() else {}
                rep.check("U2", f"build_client.sh가 v{new_version}을 테스트 배포 디렉토리에 게시(매니페스트 · vsix · sha256)",
                          b.returncode == 0 and man.get("version") == new_version and (dist / man.get("filename", "-")).exists(),
                          (b.stdout + b.stderr)[-300:] if b.returncode else json.dumps(man, ensure_ascii=False))
                prev_logs.append(server.log_text())
                server.stop()
                server = ss.Server(llm.port, home, 60.0, port=server.port, extra_env=env)
                (ctl / "deployed").write_text("1")
            elif o.get("done"):
                done = True
        proc.wait(timeout=120)
        if not done:
            rep.check("vscode", "드라이버가 끝까지 돌았다", False, proc.stderr.read()[-1500:])
        now = sorted(p.name for p in ext_dir.glob("*deepassist*"))
        rep.check("U4", f"확장 폴더에 v{new_version}이 설치돼 있다", any(n.endswith(new_version) for n in now), json.dumps(now))
        exthost = "\n".join(p.read_text(errors="replace") for p in user_data.rglob("exthost.log"))
        bad = [ln for ln in exthost.splitlines() if "deepassist" in ln.lower() and re.search(r"\[error\]|Error:", ln)]
        rep.check("vscode", "확장 호스트 로그에 확장 오류 없음", not bad, f"{len(bad)}줄", bad[:5])
        text = "\n".join(p.read_text(errors="replace") for p in user_data.rglob("*.log") if "DeepAssist" in p.name)
        (keep / "deepassist-output.log").write_text(text, encoding="utf-8")
        (keep / "exthost.log").write_text(exthost, encoding="utf-8")
        upd = [ln.split("] ", 1)[-1] for ln in text.splitlines() if "업데이트" in ln]
        print("    · 업데이트 로그:", *upd[:10], sep="\n        ")
    finally:
        log = "\n".join(prev_logs + [server.log_text()])
        server.stop()
        llm.close()
        (keep / "server.log").write_text(log, encoding="utf-8")
    print("\n== log: 서버 로그 판독")
    ss.scan_log(rep, log)
    fails = [r for r in rep.rows if not r["ok"]]
    print(f"\n결과: {len(rep.rows) - len(fails)}/{len(rep.rows)} PASS" + (f" · FAIL {len(fails)}" if fails else ""))
    (keep / "result.json").write_text(json.dumps(rep.rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"스크린샷 · 로그: {keep}")
    if not args.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
