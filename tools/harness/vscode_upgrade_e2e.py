#!/usr/bin/env python3
"""클라 업데이트 실측 — **실제 VSCode**에 설치한 구버전 vsix가 서버의 게시 알림으로 새 버전에 올라가고, 대화가 이어지는가.

게시 직전 점검(ADR-0008 · `docs/ops/client-update-test.html`의 수동 시나리오를 실제 사용자 경로로 자동화). 사용자가 겪는 순서 그대로다:
  U1  구버전(`--from`, 예: 1.3.2) vsix를 VSCode CLI로 설치 → 채팅에서 한 턴(도구 위임 포함) — 게시본이 없는 서버라 알림이 없다
  U2  운영자 배포 — **실제 `build_client.sh`로** 새 버전을 테스트 배포 디렉토리에 게시하고(서버가 떠 있는 동안 — 게시는 재기동 없이 반영된다)
      서버를 같은 포트로 재시작한다(구버전 클라의 자동 재연결은 3회 · 약 7초라 빌드 시간 동안 내려 두면 재연결을 멈춘다)
  U3  클라가 자동 재연결 → `session_init.client_update` → 알림 "새 버전 v… 이 있습니다" → "지금 업데이트"(확장의 설치 경로) → "지금 다시 로드"
  U4  다시 로드한 창 — 새 버전이 활성 · 그 대화가 탭으로 돌아와(화면 사본) 같은 SDK 세션으로 다음 턴이 이어진다 · 새 버전 기능(＋ 새 탭 · 기록)
  끝: 확장 폴더에 새 버전 · 확장 호스트 · 출력 로그에 확장 오류 없음 · 서버 로그 판독

`--scenario legacy` — 구버전이 남긴 기록을 늘려 새 버전이 그것을 읽는가를 잰다(드라이버 `legacyMain` 머리말). 구버전에서 보관한 대화(LA) ·
활성 대화(LB 두 턴) · 입력 기록을 만들고 업데이트한 뒤: LB가 탭으로 이어지고 · ↑가 구버전 입력 기록을 내고 · 기록 패널에서 LA를 열어 구버전이 쓴
SDK 기록으로 복원해 이어간다. 끝에 가짜 LLM이 받은 요청으로 **맥락이 실제로 들어갔는지**(LA2에 LA1이 있고 LB가 없다 · LB3에 LB1 · LB2) 본다.
⚠ 이 시나리오는 `gtas.transcript.onRefresh: keep`을 명시한다 — 1.3.x 기본(delete)에서는 새로고침한 대화가 지워져 남는 것이 활성 대화 하나다(기본 시나리오).

⚠ 서버 주소: 구버전 vsix에는 운영 주소가 구워져 있으므로 테스트 서버는 사용자 설정 `gtas.serverUrl`로 가리킨다(두 버전 모두 설정이 우선한다).
⚠ 격리는 HOME 하나로 한다 — VSCode는 기본 위치(사용자 데이터 `~/.config/Code` · 확장 `~/.vscode/extensions`)로 뜬다. 격리하려고 `--extensions-dir`를 주면 그것이
  사용자가 확장 폴더를 바꿔 쓰는 경우가 되어 다른 분기를 잰다(2026-11-28 첫 실행 — 설치는 "완료"인데 적용되지 않았다). 그 경우는 `--layout extdir`로 일부러 잰다:
    default  기본 위치 · 기본 프로필
    extdir   VSCode와 CLI에 `--extensions-dir <임시>/custom-ext`
    profile  기본이 아닌 프로필 `--profile Work`(드라이버가 그 프로필로 한 번 띄워 만든 뒤 구버전을 그 프로필에 깐다 —
             새 프로필은 기본 프로필의 설정을 물려받지 않으므로 settings.json(테스트 서버 주소)을 그 프로필에도 둔다)
  배포 디렉토리도 임시 — 실제 배포 디렉토리(서버의 `DEEPASSIST_CLIENT_DIST_DIR`)를 건드리지 않는다.

실행 (**Linux 전용** — macOS · Windows에서는 곧바로 끝낸다(`main` 첫머리의 이유) · 리포 루트 · 서버 의존성 · node 20+ · playwright(-core) · `xvfb-run` · 비root)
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


LAYOUTS = {"default", "extdir", "profile"}
PROFILE = "Work"


def layout_args(layout: str, vhome: Path) -> list[str]:
    """VSCode 창과 CLI에 함께 주는 인자 — 사용자가 VSCode를 그렇게 쓰는 경우를 그대로 만든다."""
    if layout == "extdir":
        return ["--extensions-dir", str(vhome / "custom-ext")]
    if layout == "profile":
        return ["--profile", PROFILE]
    return []


def ext_copy(dest: Path, version: str) -> Path:
    """확장 소스의 사본에 version만 바꿔 적는다 — node_modules는 링크, 빌드 산출물 · vsix는 빼고."""
    shutil.copytree(EXT, dest, symlinks=True, ignore=shutil.ignore_patterns("node_modules", "dist", "*.vsix", "out"))
    (dest / "node_modules").symlink_to(EXT / "node_modules")
    pj = dest / "package.json"
    d = json.loads(pj.read_text(encoding="utf-8"))
    d["version"] = version
    pj.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return dest


def vsix_version(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        return json.loads(z.read("extension/package.json"))["version"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--playwright", required=True)
    ap.add_argument("--code", required=True, help="VSCode 실행 파일(Electron). CLI는 같은 설치의 bin/code를 쓴다")
    ap.add_argument("--from", dest="old", required=True, help="설치해 둘 구버전 vsix")
    ap.add_argument("--keep", help="스크린샷 · 로그를 남길 디렉토리")
    ap.add_argument("--to-version", help="게시할 버전을 바꾼다 — 작업 트리의 사본에 이 버전을 적어 빌드한다(작업 트리는 그대로). "
                                         "설치를 하는 것은 **구버전의 설치 코드**이므로 작업 트리의 설치 코드를 재려면 작업 트리로 구운 vsix를 --from에 주고 더 높은 버전으로 올린다")
    ap.add_argument("--scenario", choices=["basic", "legacy"], default="basic",
                    help="basic(활성 대화 하나가 이어진다) · legacy(보관 대화 · 입력 기록까지 구버전 기록을 새 버전이 읽는다)")
    ap.add_argument("--layout", choices=sorted(LAYOUTS), default="default",
                    help="VSCode를 어떻게 띄우는가 — default(기본 위치) · extdir(--extensions-dir) · profile(기본이 아닌 프로필 --profile)")
    args = ap.parse_args()
    if not sys.platform.startswith("linux"):
        print("이 하네스는 Linux 전용이다(xvfb-run 권장). 격리를 HOME 하나로 하는데 macOS에서 HOME을 바꿔 띄운 VSCode가"
              " 키체인 접근 창을 띄웠고(2026-12-05 — 바뀐 HOME에서 로그인 키체인을 찾은 것으로 추정), VSCode CLI 위치(`bin/code`)와 단축키(Control)도 Linux 기준이다."
              " macOS · Windows는 docs/ops/client-update-test.html의 수동 절차로 잰다.")
        return 2
    old = Path(args.old).resolve()
    new_version = args.to_version or json.loads((EXT / "package.json").read_text(encoding="utf-8"))["version"]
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
    user_data = vhome / ".config" / "Code"
    ext_dir = vhome / "custom-ext" if args.layout == "extdir" else vhome / ".vscode" / "extensions"
    lay = layout_args(args.layout, vhome)
    (user_data / "User").mkdir(parents=True)
    (user_data / "User" / "settings.json").write_text(json.dumps({
        "gtas.serverUrl": server.url.removesuffix("/ws"), "gtas.llmProvider": "vLLM",
        "gtas.providerConfigs": {"vLLM": {"model": ss.MODEL}},
        "security.workspace.trust.enabled": False, "workbench.startupEditor": "none", "update.mode": "none",
        "telemetry.telemetryLevel": "off", "extensions.autoUpdate": False, "extensions.autoCheckUpdates": False,
        "workbench.tips.enabled": False, "window.restoreWindows": "all", "workbench.editor.enablePreview": False,
        **({"gtas.transcript.onRefresh": "keep"} if args.scenario == "legacy" else {}),
    }), encoding="utf-8")
    cli = Path(args.code).resolve().parent / "bin" / "code"

    def install_old() -> None:
        r = subprocess.run([str(cli), *lay, "--install-extension", str(old), "--force"], env={**os.environ, "HOME": str(vhome)},
                           capture_output=True, text=True, timeout=180)
        installed = [p.name for p in ext_dir.glob("*deepassist*")] if ext_dir.exists() else []
        rep.check("U1", f"구버전 v{old_version} vsix를 VSCode CLI로 설치({args.layout} {' '.join(lay)})", r.returncode == 0 and installed,
                  (r.stdout + r.stderr)[-400:] + f" · {installed}")

    if args.layout != "profile":
        install_old()
    ctl = tmp / "ctl"
    ctl.mkdir()
    cfg = {"scenario": args.scenario, "playwright": args.playwright, "code": args.code, "home": str(vhome), "workspace": str(ws),
           "shots": str(keep), "ctl": str(ctl), "layout_args": lay, "profile_first": args.layout == "profile", "health": f"http://127.0.0.1:{server.port}/api/health", "old": old_version, "new": new_version,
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
            elif o.get("ctl") == "install-old":
                for prof in (user_data / "User" / "profiles").glob("*/"):
                    shutil.copy(user_data / "User" / "settings.json", prof / "settings.json")
                install_old()
                (ctl / "installed").write_text("1")
            elif o.get("ctl") == "deploy":
                build_env = {**os.environ, "PUBLISH_DIR": str(dist), "GTAS_SERVER_URL": server.url}
                if args.to_version:
                    build_env["EXT_DIR"] = str(ext_copy(tmp / "ext-src", args.to_version))
                b = subprocess.run(["bash", str(ROOT / "build_client.sh"), "--notes", "업데이트 실측"], cwd=str(ROOT),
                                   env=build_env,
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
        if args.layout == "profile":
            lists = {str(p.relative_to(user_data)): p.read_text(errors="replace") for p in (user_data / "User" / "profiles").glob("*/extensions.json")}
            rep.check("U4", f"프로필 {PROFILE}의 확장 목록이 v{new_version}을 가리킨다",
                      any(f"gtas.deepassist-{new_version}" in t for t in lists.values()),
                      json.dumps({k: re.findall(r"gtas\.deepassist-[\d.]+", t) for k, t in lists.items()}))
        exthost = "\n".join(p.read_text(errors="replace") for p in user_data.rglob("exthost.log"))
        bad = [ln for ln in exthost.splitlines() if "deepassist" in ln.lower() and re.search(r"\[error\]|Error:", ln)]
        rep.check("vscode", "확장 호스트 로그에 확장 오류 없음", not bad, f"{len(bad)}줄", bad[:5])
        text = "\n".join(p.read_text(errors="replace") for p in user_data.rglob("*.log") if "DeepAssist" in p.name)
        (keep / "deepassist-output.log").write_text(text, encoding="utf-8")
        (keep / "exthost.log").write_text(exthost, encoding="utf-8")
        upd = [ln.split("] ", 1)[-1] for ln in text.splitlines() if "업데이트" in ln]
        print("    · 업데이트 로그:", *upd[:10], sep="\n        ")
    finally:
        post = server.log_text()
        log = "\n".join(prev_logs + [post])
        server.stop()
        llm.close()
        (keep / "server.log").write_text(log, encoding="utf-8")
    if args.scenario == "legacy":
        ctx = {k: "\n".join(v) for k, v in llm.contexts.items()}
        la2, lb3 = ctx.get("LA2", ""), ctx.get("LB3", "")
        rep.check("L4", "기록에서 연 LA의 다음 턴 요청에 구버전의 LA1이 실려 있고 LB는 없다(복원한 맥락이 모델에 들어갔다)",
                  "LA1 보관될 대화" in la2 and "LB1" not in la2 and "LB2" not in la2, json.dumps({"LA2": [t[:40] for t in llm.contexts.get("LA2", [])]}, ensure_ascii=False))
        rep.check("L4", "탭으로 돌아온 LB의 다음 턴 요청에 구버전의 LB1 · LB2가 실려 있고 LA는 없다",
                  "LB1 열린 대화" in lb3 and "LB2 두 번째 지시" in lb3 and "LA1" not in lb3, json.dumps({"LB3": [t[:40] for t in llm.contexts.get("LB3", [])]}, ensure_ascii=False))
    versions = re.findall(r"클라이언트 접속 — v([\d.]+)", post) if prev_logs else []
    rep.check("U4", f"다시 로드한 창이 v{new_version}으로 접속한다(서버 접속 로그 — 화면 모양으로는 버전을 가를 수 없다)",
              bool(versions) and versions[-1] == new_version, f"배포 뒤 접속 버전(순서대로) {versions}")
    print("\n== log: 서버 로그 판독")
    ss.scan_log(rep, log)
    fails = [r for r in rep.rows if not r["ok"]]
    print(f"\n결과({args.scenario} · {args.layout}): {len(rep.rows) - len(fails)}/{len(rep.rows)} PASS" + (f" · FAIL {len(fails)}" if fails else ""))
    (keep / "result.json").write_text(json.dumps(rep.rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"스크린샷 · 로그: {keep}")
    if not args.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
