#!/usr/bin/env python3
"""이미지 입력 실검증 — **실제 VSCode** · 개발 중인 확장 · 실제 서버 · 실제 SDK/CLI · 가짜 비전 LLM.

    VSCode(Playwright로 조작 — Cmd+V · 📎 · 드롭) ── 확장(extension.ts · ChatController · ToolExecutor) ──WS──▶ 서버 ──▶ CLI
        ──▶ 가짜 비전 LLM(받은 이미지를 디코드해 숫자를 읽는다 — `image_e2e.e2e_answer`)

`image_e2e.py`는 확장 모듈을 node에서 직접 돌리고 `webview_chromium.py`는 webview만 Chrome에 올린다. 이 하네스는 둘이 덮지 못한
**VSCode 자체**를 잰다 — 클립보드가 webview까지 오는가(OS 클립보드 → Cmd/Ctrl+V), `extension.ts`의 배선(광고 수신 · 저장 · 모델 판정 ·
파일 선택 창 · URI 변환), 칩 · 미리보기 · 안내 줄이 실제 화면에 그려지는가. 드롭은 webview 안의 DragEvent다(OS 드래그와 VSCode의
Shift 오버레이는 재지 않는다). ⚠ 합성 드롭은 VSCode 창에 드래그 종료가 가지 않아, VSCode가 드래그 중에 webview에 거는
`pointer-events: none`이 남는다(실측) — 드롭 뒤에 `end_drag`로 창에 드래그 종료를 보낸다(실제 드래그에서는 VSCode가 받는다).

OS — macOS(Cmd · osascript) · Linux(Ctrl · VSCode의 Electron 클립보드 · Xvfb 가능). Linux의 Ctrl+V가 webview로 가는 경로는 Windows와
    같다. Windows는 돌지 않는다 — 같은 머신에 띄우는 서버가 Linux 전용이다(fcntl · getuid). Windows는 체크리스트로 잰다
    (`docs/ops/image-input-windows-test.html`).

서버 설정
    H  `H_CONFIG`(비전 목록 = 실행 모델 · 복원 상한 2.1MB)  한 턴 3장 병렬 · 다음 턴에 기록의 이미지 · 확장 저장소 = 서버 파일(바이트) ·
       복원 상한 80% 안내 · 서버를 빈 HOME으로 재기동 → 확장이 올린 복원으로 대화가 이어지고 기록 속 이미지를 다시 본다 · 복원 뒤 새 이미지 ·
       상한 초과 안내 · 비전 미지원 모델로 바꾼 턴의 오류 카드 안내(모델 변경 · 새로고침) · 되돌리면 이어진다
    A  DEEPASSIST_VISION_MODELS='["*"]'      붙여넣기 · 📎 · 드롭(URI · 파일) · 텍스트 파일 · 일반 대화 · 칩 제거 · 스풀 재참조 · 서브에이전트
    B  '["other-model"]'(지금 모델은 목록 밖)  붙여넣기 거절 안내 · 📎로 첨부한 이미지는 서버가 넘기지 않는다
    C  비움(꺼짐)                              붙여넣기 거절 안내 · 이미지 파일은 종전대로 바이너리(음성 대조)
    K  '["*"]' + 운영자 스킬 하나              첨부 칩 4개(텍스트 · 긴 이름 · 붙여넣은 이미지 · 사진) + 스킬 칩을 함께 — 넓은 창 · 좁은 창에서 겹침 ·
                                             화면 밖 · 가로 넘침 · ×가 눌리는 자리 · 스킬 칩 위치와 들여쓰기 · 칩 제거 · 스킬 해제 · 스킬 + 첨부 전송 · 전송 뒤 비움

⚠ 이 하네스는 OS 클립보드를 쓴다. macOS에서는 시작할 때 텍스트 클립보드를 저장하고 끝나면 되돌린다(이미지 클립보드는
  되돌리지 않는다). Linux는 되돌리지 않는다(Xvfb로 따로 띄운 화면을 권한다).
⚠ VSCode 창이 실제로 뜬다. 사용자 데이터 · 확장 폴더는 임시 디렉토리다(평소 VSCode에 영향 없음).

실행 (리포 루트 · 서버 의존성 + Pillow · node 20+ · playwright-core가 설치된 디렉토리)
    python tools/harness/vscode_image_e2e.py --playwright /path/to/node_modules/playwright-core
    python tools/harness/vscode_image_e2e.py --playwright … --only A --keep /tmp/vsc-e2e
    Linux     xvfb-run -a python tools/harness/vscode_image_e2e.py --playwright … --code /usr/share/code/code
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import image_e2e as e2e  # noqa: E402  (가짜 LLM 각본 — import가 image_phase0.answer_for를 바꾼다)
import image_phase0 as ip  # noqa: E402
import server_stability as ss  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "deepassist-vscode"
DRIVER = Path(__file__).resolve().parent / "vscode_image_driver.js"
CODE = "/Applications/Visual Studio Code.app/Contents/MacOS/Code" if sys.platform == "darwin" else "/usr/share/code/code"
PASTE_KEY = "Cmd+V" if sys.platform == "darwin" else "Ctrl+V"
FILE_MANAGER = "Finder" if sys.platform == "darwin" else "파일 관리자"


def save_text_clipboard() -> bytes | None:
    """텍스트 클립보드를 저장한다(macOS). Linux는 None — 되돌리지 않는다."""
    if sys.platform == "darwin":
        return subprocess.run(["pbpaste"], capture_output=True).stdout
    return None


def restore_text_clipboard(saved: bytes | None) -> None:
    if saved is None:
        return
    if sys.platform == "darwin":
        subprocess.run(["pbcopy"], input=saved)


LONG_NAME = "아주-긴-이름의-설계-검토-회의록-2026년-11월-17일-최종-수정본-v3-확정.txt"
SKILL_MD = """---
name: chip-check
description: 칩 검증용 스킬 — 첨부를 모두 확인한다
argument-hint: [요청]
disable-model-invocation: true
---
SKILLMARK-K 첨부를 모두 읽고 답하라.
ARGS: $ARGUMENTS
"""


def make_skill_plugin(root: Path) -> Path:
    """운영자 기본 스킬 폴더(플러그인 레이아웃, `deepassist/skills.py`) — 스킬 하나."""
    plugin = root / "skills-plugin"
    (plugin / ".claude-plugin").mkdir(parents=True)
    (plugin / "skills" / "chip-check").mkdir(parents=True)
    (plugin / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": "deepassist"}), encoding="utf-8")
    (plugin / "skills" / "chip-check" / "SKILL.md").write_text(SKILL_MD, encoding="utf-8")
    return plugin


def steps_for(name: str, files: dict) -> list[dict]:
    shot = str(files["shot.png"])
    if name == "K":
        return [
            {"name": "k_pick_txt", "kind": "pick", "file": str(files["notes.txt"]), "expect": "notes.txt"},
            {"name": "k_pick_long", "kind": "pick", "file": str(files["long"]), "expect": LONG_NAME},
            {"name": "k_paste", "kind": "paste", "file": shot, "expect": "붙여넣은 이미지 1"},
            {"name": "k_pick_img", "kind": "pick", "file": str(files["photo.jpg"]), "expect": "photo.jpg"},
            {"name": "k_skill", "kind": "pick_skill", "query": "chip"},
            {"name": "k_layout_wide", "kind": "layout"},
            {"name": "k_side", "kind": "resize", "width": 700, "height": 900},
            {"name": "k_layout_side", "kind": "layout"},
            {"name": "k_narrow", "kind": "resize", "width": 560, "height": 900},
            {"name": "k_layout_narrow", "kind": "layout"},
            {"name": "k_wide", "kind": "resize", "width": 1280, "height": 900},
            {"name": "k_rm_long", "kind": "remove_named", "match": "회의록"},
            {"name": "k_skill_x", "kind": "skill_x"},
            {"name": "k_skill2", "kind": "pick_skill", "query": "chip"},
            {"name": "k_layout_before_send", "kind": "layout"},
            {"name": "k_send", "kind": "send", "text": "첨부를 모두 확인해 [[E2E mode=multi]]", "timeout": 180000},
            {"name": "k_layout_after", "kind": "layout"},
            {"name": "k_side_base", "kind": "resize", "width": 700, "height": 900},
            {"name": "k_layout_side_base", "kind": "layout"},
            {"name": "k_narrow_base", "kind": "resize", "width": 560, "height": 900},
            {"name": "k_layout_narrow_base", "kind": "layout"},
            {"name": "k_side_many", "kind": "resize", "width": 700, "height": 900},
            {"name": "k_drop_many", "kind": "drop_uris", "uris": [p.as_uri() for p in files["many"]], "expect": "many-12.txt"},
            {"name": "k_drop_many_end", "kind": "end_drag"},
            {"name": "k_layout_many", "kind": "layout"},
            {"name": "k_short", "kind": "resize", "width": 700, "height": 520},
            {"name": "k_layout_short", "kind": "layout"},
            {"name": "k_clear", "kind": "clear_ctx"},
        ]
    if name == "A":
        return [
            {"name": "a_paste", "kind": "paste", "file": shot, "expect": "붙여넣은 이미지 1"},
            {"name": "a_send_paste", "kind": "send", "text": "붙여넣은 이미지의 숫자를 알려줘 [[E2E mode=read]]"},
            {"name": "a_pick", "kind": "pick", "file": str(files["photo.jpg"]), "expect": "photo.jpg"},
            {"name": "a_send_pick", "kind": "send", "text": "첨부한 사진의 숫자 [[E2E mode=read]]"},
            {"name": "a_drop_text", "kind": "drop_uris", "uris": [files["notes.txt"].as_uri()], "expect": "notes.txt"},
            {"name": "a_drop_text_end", "kind": "end_drag"},
            {"name": "a_send_text", "kind": "send", "text": "텍스트 파일을 읽어줘 [[E2E mode=read]]"},
            {"name": "a_plain", "kind": "send", "text": "안녕하세요 [[E2E mode=read]]"},
            {"name": "a_drop_file", "kind": "drop_file", "b64": base64.b64encode(files["shot.png"].read_bytes()).decode(),
             "expect": "붙여넣은 이미지 2"},
            {"name": "a_drop_file_end", "kind": "end_drag"},
            {"name": "a_remove", "kind": "remove_chip"},
            {"name": "a_paste_reread", "kind": "paste", "file": shot, "expect": "붙여넣은 이미지 3"},
            {"name": "a_send_reread", "kind": "send", "text": "다시 확인 [[E2E mode=reread]]"},
            {"name": "a_paste_agent", "kind": "paste", "file": shot, "expect": "붙여넣은 이미지 4"},
            {"name": "a_send_agent", "kind": "send", "text": "서브에이전트에게 맡겨라 [[E2E mode=agent]]", "timeout": 180000},
            {"name": "a_finder_txt", "kind": "paste_file_url", "file": str(files["notes.txt"])},
            {"name": "a_finder_img", "kind": "paste_file_url", "file": str(files["photo.jpg"])},
            {"name": "a_reopen", "kind": "reopen"},
            {"name": "a_send_after_reopen", "kind": "send", "text": "다시 연 탭에서 [[E2E mode=read]]"},
            {"name": "a_reconnect", "kind": "reconnect"},
            {"name": "a_paste_after_reconnect", "kind": "paste", "file": shot, "expect": "붙여넣은 이미지 6"},
            {"name": "a_send_after_reconnect", "kind": "send", "text": "재연결 뒤 [[E2E mode=read]]"},
        ]
    if name == "H":
        return [
            {"name": "h_paste", "kind": "paste", "file": shot, "expect": "붙여넣은 이미지 1"},
            {"name": "h_pick1", "kind": "pick", "file": str(files["photo.jpg"]), "expect": "photo.jpg"},
            {"name": "h_pick2", "kind": "pick", "file": str(files["big.png"]), "expect": "big.png"},
            {"name": "h_send_multi", "kind": "send", "text": "세 이미지의 숫자 [[E2E mode=multi]]", "timeout": 180000},
            {"name": "h_recall", "kind": "send", "text": "앞에서 본 숫자를 다시 말해줘 [[E2E mode=recall]]"},
            {"name": "h_budget1", "kind": "status_lines", "match": "복원 상한"},
            {"name": "h_restart", "kind": "barrier", "go": str(files["_go"])},
            {"name": "h_reconnected", "kind": "wait_connected", "ms": 8000},
            {"name": "h_recall_after", "kind": "send", "text": "서버가 바뀐 뒤에도 기억하나 [[E2E mode=recall]]"},
            {"name": "h_paste_after", "kind": "paste", "file": shot, "expect": "붙여넣은 이미지 2"},
            {"name": "h_send_after", "kind": "send", "text": "복원 뒤 새 이미지 [[E2E mode=read]]"},
            {"name": "h_budget_after_restore", "kind": "status_lines", "match": "복원 상한"},
            {"name": "h_pick_big2", "kind": "pick", "file": str(files["big.png"]), "expect": "big.png"},
            {"name": "h_send_big2", "kind": "send", "text": "큰 이미지를 하나 더 [[E2E mode=read]]", "timeout": 180000},
            {"name": "h_budget_over", "kind": "status_lines", "match": "복원 상한"},
            {"name": "h_set_text", "kind": "set_model", "model": "text-only"},
            {"name": "h_send_switch", "kind": "send", "text": "모델을 바꿨다 [[E2E mode=read]]"},
            {"name": "h_set_vision", "kind": "set_model", "model": ip.MODEL},
            {"name": "h_send_back", "kind": "send", "text": "다시 비전 모델로 [[E2E mode=recall]]"},
        ]
    if name == "B":
        return [
            {"name": "b_paste", "kind": "paste", "file": shot},
            {"name": "b_pick", "kind": "pick", "file": shot, "expect": "shot.png"},
            {"name": "b_send", "kind": "send", "text": "숫자 [[E2E mode=read]]"},
        ]
    return [
        {"name": "c_paste", "kind": "paste", "file": shot},
        {"name": "c_pick", "kind": "pick", "file": shot, "expect": "shot.png"},
        {"name": "c_send", "kind": "send", "text": "숫자 [[E2E mode=read]]"},
    ]


def judge(name: str, r: dict, rep: ss.Report, pasted_files: int):
    def g(step):
        return r.get(step) or {"ok": False, "error": "실행되지 않음"}

    def chk(label, ok, detail=""):
        rep.check(name, label, bool(ok), detail)

    oc = g("open_chat")
    chk("VSCode에서 채팅이 열리고 서버에 연결됐다", oc.get("ok"), oc.get("error", ""))
    if name == "A":
        p = g("a_paste")
        last = (p.get("chips") or [{}])[-1]
        chk(f"{PASTE_KEY} → 칩 '붙여넣은 이미지 1' + 미리보기가 실제로 그려짐", p.get("ok")
            and last.get("name") == "붙여넣은 이미지 1" and last.get("thumb"), json.dumps(p, ensure_ascii=False)[:300])
        chk("붙여넣은 파일이 확장 전역 저장소 pasted-images/<uuid>에 저장됨", pasted_files >= 1, f"{pasted_files}개")
        s = g("a_send_paste")
        chk("붙여넣은 이미지로 보낸 턴 — 모델이 숫자(5)를 읽었다 · 오류 없음", "숫자: 5" in (s.get("answer") or "") and not s.get("errors"),
            json.dumps(s, ensure_ascii=False)[:300])
        k = g("a_pick")
        kl = (k.get("chips") or [{}])[-1]
        chk("📎 → VSCode 파일 선택 창 → 칩 photo.jpg(🖼)", k.get("ok") and kl.get("name") == "photo.jpg"
            and kl.get("icon") == "🖼", json.dumps(k, ensure_ascii=False)[:300])
        s = g("a_send_pick")
        chk("📎로 첨부한 사진 — 숫자(9)", "숫자: 9" in (s.get("answer") or "") and not s.get("errors"), json.dumps(s, ensure_ascii=False)[:200])
        d = g("a_drop_text")
        dl = (d.get("chips") or [{}])[-1]
        chk("탐색기 URI 드롭 → 칩 notes.txt(📎) — VSCode Uri 변환", dl.get("name") == "notes.txt"
            and dl.get("icon") == "📎", json.dumps(d, ensure_ascii=False)[:300])
        s = g("a_send_text")
        chk("텍스트 파일 첨부 턴은 종전대로(본문을 읽음 · 오류 없음)", "첫 줄" in (s.get("answer") or "") and not s.get("errors"),
            json.dumps(s, ensure_ascii=False)[:300])
        s = g("a_plain")
        chk("첨부 없는 일반 대화는 종전대로", "첨부 없음" in (s.get("answer") or "") and not s.get("errors"), json.dumps(s, ensure_ascii=False)[:200])
        d = g("a_drop_file")
        dl = (d.get("chips") or [{}])[-1]
        chk("경로 없는 이미지 파일 드롭 → 붙여넣기 경로(칩 '붙여넣은 이미지 2')", dl.get("name") == "붙여넣은 이미지 2" and dl.get("thumb"),
            json.dumps(d, ensure_ascii=False)[:300])
        m = g("a_remove")
        chk("칩 × → 첨부에서 빠진다", m.get("ok") and m.get("after") == m.get("before", 0) - 1, json.dumps(m))
        s = g("a_send_reread")
        chk("모델이 [Image: source: …] 서버 경로를 다시 읽어도 이미지로 받는다(숫자 5)", "재참조 숫자: 5" in (s.get("answer") or ""),
            json.dumps(s, ensure_ascii=False)[:300])
        s = g("a_send_agent")
        chk("서브에이전트가 붙여넣은 이미지를 읽어 보고한다(숫자 5)", "서브에이전트가 읽은 숫자: 5" in (s.get("answer") or ""),
            json.dumps(s, ensure_ascii=False)[:300])
        f = g("a_finder_txt")
        chk(f"{FILE_MANAGER}에서 복사한 텍스트 파일 붙여넣기 — 가로채지 않는다(첨부 · 안내 없음)", f.get("ok") and f.get("added") == 0
            and not f.get("hint"), json.dumps(f, ensure_ascii=False)[:300])
        f = g("a_finder_img")
        fl = (f.get("chips") or [{}])[-1]
        chk(f"{FILE_MANAGER}에서 복사한 이미지 파일 붙여넣기 — 이미지로 첨부된다", f.get("added") == 1 and fl.get("name", "").startswith("붙여넣은 이미지")
            and fl.get("thumb"), json.dumps(f, ensure_ascii=False)[:300])
        o = g("a_reopen")
        ol = (o.get("chips") or [{}])[-1]
        chk("채팅 탭을 닫았다 열어도 첨부 칩과 이름은 남는다(미리보기는 메모리 — 사라짐)", o.get("ok") and ol.get("name", "").startswith("붙여넣은 이미지")
            and not ol.get("thumb"), json.dumps(o, ensure_ascii=False)[:300])
        s = g("a_send_after_reopen")
        chk(f"다시 연 탭에서 보낸 턴 — 남은 첨부({FILE_MANAGER} 이미지)를 읽는다(숫자 9)", "숫자: 9" in (s.get("answer") or ""),
            json.dumps(s, ensure_ascii=False)[:200])
        p = g("a_paste_after_reconnect")
        pl = (p.get("chips") or [{}])[-1]
        chk("재연결 뒤 붙여넣기 — 광고를 다시 받아 동작한다", g("a_reconnect").get("ok") and pl.get("name", "").startswith("붙여넣은 이미지"),
            json.dumps(p, ensure_ascii=False)[:300])
        s = g("a_send_after_reconnect")
        chk("재연결 뒤 보낸 턴 — 숫자(5)", "숫자: 5" in (s.get("answer") or ""), json.dumps(s, ensure_ascii=False)[:200])
    elif name == "H":
        s = g("h_send_multi")
        chk("한 턴에 이미지 3장(붙여넣기 · 📎 PNG · 📎 4.5MB 잡음) — 병렬 read로 모두 읽는다(5,9,13)",
            "숫자들: 5,9,13" in (s.get("answer") or "") and not s.get("errors"), json.dumps(s, ensure_ascii=False)[:300])
        s = g("h_recall")
        chk("다음 턴(첨부 없음) — 대화 기록에 앞 턴의 이미지 3장이 남아 모델에게 다시 실린다",
            "기억한 숫자: 5,9,13" in (s.get("answer") or ""), json.dumps(s, ensure_ascii=False)[:300])
        w = g("h_reconnected")
        chk("서버 재기동(빈 HOME) 뒤 확장이 스스로 다시 연결된다", w.get("ok"), json.dumps(w, ensure_ascii=False)[:300])
        s = g("h_recall_after")
        chk("복원 — 새 서버가 확장이 보존한 기록으로 대화를 잇고, 기록 속 이미지 3장을 모델이 다시 본다",
            "기억한 숫자: 5,9,13" in (s.get("answer") or "") and not s.get("errors"), json.dumps(s, ensure_ascii=False)[:300])
        s = g("h_send_after")
        chk("복원한 대화에서 새로 붙여넣은 이미지도 읽는다(숫자 5)", "숫자: 5" in (s.get("answer") or "") and not s.get("errors"),
            json.dumps(s, ensure_ascii=False)[:300])
        b1 = g("h_budget1").get("lines") or []
        chk("복원 상한 안내 — 이미지 3장 턴 뒤 기준(80%)을 넘자 채팅에 한 번 뜬다(다음 턴에는 다시 뜨지 않는다)",
            len(b1) == 1 and "복원 상한의 8" in b1[0] and "새 대화" in b1[0], json.dumps(b1, ensure_ascii=False)[:300])
        bo = g("h_budget_over").get("lines") or []
        chk("복원 상한 초과 안내 — 큰 이미지를 더 읽어 상한을 넘자 '넘었습니다'가 한 번 뜬다",
            sum("넘었습니다" in x for x in bo) == 1, json.dumps(bo[-2:], ensure_ascii=False)[:400])
        s = g("h_send_big2")
        chk("상한을 넘은 뒤에도 그 연결의 대화는 그대로 이어진다(숫자 13)", "숫자: 13" in (s.get("answer") or ""),
            json.dumps(s, ensure_ascii=False)[:200])
        s = g("h_send_switch")
        err = " ".join(s.get("errors") or [])
        chk("이미지가 든 대화에서 비전 미지원 모델로 바꾼 턴 — 오류 카드가 모델을 바꾸거나 새로고침으로 초기화하라고 안내한다",
            "새로고침" in err and "이미지를 볼 수 있는 모델" in err and "text-only" in err, err[:400])
        s = g("h_send_back")
        chk("비전 모델로 되돌리면 같은 대화가 이어진다(기록의 이미지를 다시 본다)", "기억한 숫자: 5,9,13" in (s.get("answer") or "")
            and not s.get("errors"), json.dumps(s, ensure_ascii=False)[:300])
    elif name == "K":
        k = g("k_skill")
        chk("`/` 팝업에 운영자 스킬이 보이고 Enter로 고르면 스킬 칩 '/chip-check'가 생긴다(첨부 칩 4개가 있는 상태)",
            (k.get("popup") or {}).get("visible") and "chip-check" in (k.get("popup") or {}).get("items", [])
            and k.get("skill") == "/chip-check", json.dumps(k, ensure_ascii=False)[:300])
        for step_name, base_name, label in (("k_layout_wide", "k_layout_after", "넓은 창"),
                                            ("k_layout_side", "k_layout_side_base", "사이드바 폭"),
                                            ("k_layout_narrow", "k_layout_narrow_base", "아주 좁은 폭")):
            base = g(base_name)
            L = g(step_name)
            cs = L.get("chips") or []
            by = {c["name"]: c for c in cs}
            sk = L.get("skill") or {}
            chk(f"{label} — 칩 4개(📎 텍스트 · 📎 긴 이름 · 붙여넣은 이미지 미리보기 · 🖼 사진)가 모두 보인다",
                len(cs) == 4 and by.get("notes.txt", {}).get("icon") == "📎" and by.get(LONG_NAME, {}).get("icon") == "📎"
                and by.get("붙여넣은 이미지 1", {}).get("thumb") and by.get("photo.jpg", {}).get("icon") == "🖼",
                json.dumps([(c["name"][:12], c["icon"], c["thumb"]) for c in cs], ensure_ascii=False))
            chk(f"{label}(webview {L.get('vw')}px) — 칩끼리 겹치지 않고 화면 밖으로 나가지 않으며 칩 영역에 가로 넘침이 없다",
                not L.get("overlapping") and not L.get("outside") and not L.get("chips_overflow_x"),
                json.dumps({k2: L.get(k2) for k2 in ("vw", "overlapping", "outside", "chips_overflow_x")},
                           ensure_ascii=False) + " " + json.dumps([(c["name"][:10], c["x"], c["y"], c["w"]) for c in cs], ensure_ascii=False))
            chk(f"{label} — 페이지 가로 넘침이 칩 · 스킬 때문에 생기지 않는다(같은 폭의 첨부 없는 화면과 같다)",
                not L.get("page_overflow_x") or (base.get("vw") == L.get("vw") and bool(base.get("page_overflow_x"))
                                                 and L.get("wide") == base.get("wide")),
                json.dumps({"with": [L.get("page_overflow_x"), L.get("wide")], "base": [base.get("page_overflow_x"), base.get("wide")],
                            "vw": [L.get("vw"), base.get("vw")]}, ensure_ascii=False)[:500])
            chk(f"{label} — 라벨이 첨부 개수를 보인다(· 4)", L.get("count") == " · 4", json.dumps(L.get("count"), ensure_ascii=False))
            if step_name == "k_layout_side":
                chk("사이드바 폭 — 칩 4개가 스크롤 없이 모두 보인다(컨텍스트 바 높이 개선 — 110px이던 때는 4개째가 스크롤 뒤에 숨었다)",
                    cs and not any(c.get("need_scroll") for c in cs) and not L.get("bar_scrolls"),
                    json.dumps({"bar": L.get("bar"), "need_scroll": [c.get("need_scroll") for c in cs]}, ensure_ascii=False))
            hidden = [c["name"][:12] for c in cs if c.get("need_scroll")]
            if hidden:
                print(f"    관찰: {label}(webview {L.get('vw')}px)에서 컨텍스트 바(max-height 110px)를 스크롤해야 보이는 칩 — {hidden}")
            chk(f"{label} — 모든 칩의 ×가 실제로 눌리는 자리에 있다(컨텍스트 바 스크롤 안 — 스크롤이 필요한 칩 표시)",
                cs and all(c.get("x_hit") for c in cs),
                json.dumps([(c["name"][:10], c.get("x_hit"), c.get("need_scroll")) for c in cs], ensure_ascii=False))
            chk(f"{label} — 스킬 칩이 입력창 안 첫 줄에 보이고 컨텍스트 바와 겹치지 않으며, 입력 글자는 칩 뒤에서 시작한다 · × 클릭 가능",
                sk.get("label") == "/chip-check" and sk.get("inside_input") and not sk.get("overlaps_bar")
                and sk.get("indent", 0) >= sk.get("w", 1) and sk.get("x_hit"), json.dumps(sk, ensure_ascii=False)[:300])
            chk(f"{label} — 스킬 설명 줄 · 📎 버튼이 보인다", "칩 검증용 스킬" in (sk.get("desc") or "") and L.get("attach_btn"),
                json.dumps({"desc": sk.get("desc"), "attach": L.get("attach_btn")}, ensure_ascii=False))
        rm = g("k_rm_long")
        chk("스킬 칩이 있을 때 첨부 칩 × — 그 칩만 빠지고 스킬 칩은 남는다", rm.get("after") == 3 and LONG_NAME not in rm.get("names", [])
            and rm.get("skill") == "/chip-check", json.dumps(rm, ensure_ascii=False)[:300])
        x = g("k_skill_x")
        chk("스킬 칩 × — 스킬만 해제되고 첨부 칩 3개는 남는다", x.get("skill") is None and len(x.get("chips") or []) == 3,
            json.dumps({"skill": x.get("skill"), "chips": [c["name"] for c in x.get("chips") or []]}, ensure_ascii=False))
        chk("스킬 다시 선택", g("k_skill2").get("skill") == "/chip-check", json.dumps(g("k_skill2"), ensure_ascii=False)[:200])
        s = g("k_send")
        chk("스킬 + 첨부 3개(텍스트 · 붙여넣은 이미지 · 사진)로 보낸 턴 — 모델이 스킬 본문과 첨부를 함께 받아 모두 읽는다(5,9)",
            "[스킬 적용]" in (s.get("answer") or "") and "숫자들: 5,9" in (s.get("answer") or "") and "결과 3개" in (s.get("answer") or "")
            and not s.get("errors"), json.dumps(s, ensure_ascii=False)[:300])
        m = g("k_layout_many")
        mb = m.get("bar") or {}
        mcs = m.get("chips") or []
        chk("칩 13개(사이드바 폭) — 컨텍스트 바는 상한(220px · 창의 35%) 안에 머문다 · 라벨 · 13",
            mb.get("h", 999) <= min(220, 0.35 * (m.get("vh") or 0)) + 2 and m.get("count") == " · 13"
            and len(mcs) == 13, json.dumps({"bar_h": mb.get("h"), "vh": m.get("vh"), "scrolls": m.get("bar_scrolls"),
                                            "count": m.get("count"), "chips": len(mcs)}, ensure_ascii=False))
        chk("칩 13개 — 스크롤해야 보이는 칩도 ×가 눌리는 자리에 온다 · 겹침 · 화면 밖 없음 · 대화 영역이 남는다",
            mcs and all(c.get("x_hit") for c in mcs) and not m.get("overlapping") and not m.get("outside")
            and (m.get("messages_h") or 0) >= 200, json.dumps({"x_hit": [c.get("x_hit") for c in mcs], "messages_h": m.get("messages_h"),
                                                            "need_scroll": sum(bool(c.get("need_scroll")) for c in mcs)}))
        sh = g("k_layout_short")
        sb = sh.get("bar") or {}
        chk("낮은 창(높이 520) · 칩 13개 — 컨텍스트 바가 창 높이의 35%를 넘지 않고 그 안에서 스크롤된다 · 모든 ×가 스크롤로 닿는다 · 대화 영역이 남는다",
            sb and sb.get("h", 999) <= 0.35 * (sh.get("vh") or 0) + 2 and sh.get("bar_scrolls")
            and all(c.get("x_hit") for c in sh.get("chips") or []) and (sh.get("messages_h") or 0) > 0,
            json.dumps({"bar_h": sb.get("h"), "vh": sh.get("vh"), "scrolls": sh.get("bar_scrolls"), "messages_h": sh.get("messages_h"),
                        "need_scroll": sum(bool(c.get("need_scroll")) for c in sh.get("chips") or [])}))
        cl = g("k_clear")
        chk("비우기 — 칩 13개가 모두 빠지고 컨텍스트 바가 사라진다", cl.get("chips") == 0 and cl.get("bar_hidden"), json.dumps(cl))
        a = g("k_layout_after")
        chk("보낸 뒤 첨부 칩과 스킬 칩이 모두 비워진다", s.get("chips_after") == 0 and s.get("skill_after") is False
            and a.get("bar") is None and a.get("skill") is None, json.dumps({"chips_after": s.get("chips_after"),
                                                                            "skill_after": s.get("skill_after"), "bar": a.get("bar")}))
    elif name == "B":
        p = g("b_paste")
        chk("지금 모델이 목록 밖 — 붙여넣기는 첨부하지 않고 이유를 안내", not p.get("chips") and "볼 수 없습니다" in (p.get("hint") or ""),
            json.dumps(p, ensure_ascii=False)[:300])
        s = g("b_send")
        chk("📎로 첨부한 이미지는 서버가 넘기지 않고 이유를 붙인다", "이미지를 볼 수 없어" in (s.get("answer") or ""),
            json.dumps(s, ensure_ascii=False)[:300])
    else:
        p = g("c_paste")
        chk("기능 꺼짐 — 붙여넣기는 첨부하지 않고 안내", not p.get("chips") and "지원하지 않아" in (p.get("hint") or ""),
            json.dumps(p, ensure_ascii=False)[:300])
        s = g("c_send")
        chk("기능 꺼짐 — 이미지 파일은 종전대로 바이너리로 거부(음성 대조)", "바이너리" in (s.get("answer") or ""),
            json.dumps(s, ensure_ascii=False)[:300])


# H — 비전 목록은 실행 모델 하나 · 클라가 고를 수 있는 모델에 text-only(가짜 업스트림은 이미지에 400) · 복원 상한 2.1MB
# (이미지 3장 턴 뒤 약 84% → 80% 안내, 큰 이미지를 하나 더 읽으면 초과 안내). 재기동한 서버도 같은 설정이다(복원 상한이 같아야 한다).
H_CONFIG = {"DEEPASSIST_VISION_MODELS": json.dumps([ip.MODEL]), "VLLM_MODELS": json.dumps([ip.MODEL, "text-only"]),
            "DEEPASSIST_TRANSCRIPT_RESTORE_MAX_BYTES": "2100000"}


def _client_store(user_data: Path) -> dict[str, bytes]:
    root = user_data / "User" / "globalStorage" / "gtas.deepassist" / "transcripts"
    return {p.name: p.read_bytes() for p in root.rglob("*.jsonl")} if root.exists() else {}


def restart_server(box: dict, llm_port: int, tmp: Path, user_data: Path, rep: ss.Report, go: Path) -> None:
    """H — 확장이 보존한 기록이 서버 파일과 같은지 보고, 서버를 **빈 HOME**으로 같은 포트에 다시 띄운다(운영 재기동 · 다른 서버로 옮김과
    같다 — 새 서버에는 이 대화의 기록이 없다). 그 뒤 대화가 이어지면 그것은 확장이 올린 복원 덕분이다."""
    import time
    env = box["env"]
    time.sleep(4)
    server_files = {p.name: p.read_bytes() for p in env.server.transcripts()}
    client = _client_store(user_data)
    main = max(server_files, key=lambda k: len(server_files[k])) if server_files else ""
    same = bool(main) and client.get(main) == server_files[main]
    lines = server_files.get(main, b"").splitlines()
    rep.check("H", "세션 기록 동기화 — 확장 저장소의 대화 기록이 서버 파일과 바이트까지 같다(이미지 포함)", same,
              f"서버 {len(server_files.get(main, b''))}B · 확장 {len(client.get(main, b''))}B · 줄 {len(lines)} · "
              f"가장 큰 줄 {max((len(x) for x in lines), default=0) // 1024}KB")
    stopped = [ln for ln in env.server.log_text().splitlines() if "동기화를 이 파일에서 멈춘다" in ln]
    rep.check("H", "동기화가 멈춘 파일 없음(이미지 줄이 한 줄 상한에 걸리지 않는다)", not stopped, f"{len(stopped)}줄", stopped[:3])
    port = env.server.port
    env.server.stop()
    free = ss._free_port
    ss._free_port = lambda: port
    try:
        box.setdefault("old", []).append(env)
        box["env"] = e2e.Env(llm_port, tmp, "H2", H_CONFIG)
    finally:
        ss._free_port = free
    rep.check("H", "새 서버에는 이 대화의 기록이 없다(복원 전제)", not box["env"].server.transcripts(), "")
    go.write_text("go")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--playwright", required=True, help="playwright-core 패키지 디렉토리")
    ap.add_argument("--code", default=CODE)
    ap.add_argument("--only", help="A,B,C")
    ap.add_argument("--keep", help="스크린샷 · 로그를 남길 디렉토리")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else {"A", "B", "C", "H", "K"}

    build = subprocess.run(["node", "esbuild.js"], cwd=EXT, capture_output=True, text=True)
    if build.returncode != 0:
        print("확장 빌드 실패:", build.stderr[-500:])
        return 1
    saved_clip = save_text_clipboard()
    tmp = Path(tempfile.mkdtemp(prefix="vsc-img-"))
    keep = Path(args.keep) if args.keep else tmp / "keep"
    keep.mkdir(parents=True, exist_ok=True)
    ws = tmp / "workspace"
    ws.mkdir()
    files = e2e.make_files(ws)
    files["_go"] = tmp / "h_restart.go"
    files["long"] = ws / LONG_NAME
    files["long"].write_text("긴 이름 파일\n", encoding="utf-8")
    files["many"] = []
    for i in range(1, 14):
        f = ws / "many" / f"many-{i:02d}.txt"
        f.parent.mkdir(exist_ok=True)
        f.write_text(f"{i}\n", encoding="utf-8")
        files["many"].append(f)
    plugin = make_skill_plugin(tmp)
    llm = ThreadingHTTPServer(("127.0.0.1", 0), e2e.E2EVision)
    llm.daemon_threads = True
    threading.Thread(target=llm.serve_forever, daemon=True).start()
    rep = ss.Report()
    logs = []
    configs = {"K": {"DEEPASSIST_VISION_MODELS": '["*"]', "DEEPASSIST_SKILLS_DIR": str(plugin)}, "H": H_CONFIG, "A": {"DEEPASSIST_VISION_MODELS": '["*"]'}, "B": {"DEEPASSIST_VISION_MODELS": '["other-model"]'},
               "C": {"DEEPASSIST_VISION_MODELS": ""}}
    try:
        for name in ("A", "B", "C", "H", "K"):
            if name not in only:
                continue
            print(f"\n== VSCode × 서버 {name}: {configs[name]}", flush=True)
            env = e2e.Env(llm.server_address[1], tmp, name, configs[name])
            user_data = tmp / f"ud-{name}"
            (user_data / "User").mkdir(parents=True)
            (user_data / "User" / "settings.json").write_text(json.dumps({
                "gtas.serverUrl": env.server.url, "gtas.llmProvider": "vLLM",
                "gtas.providerConfigs": {"vLLM": {"model": ip.MODEL}}, "gtas.autoUpdate": "off",
                "files.simpleDialog.enable": True, "security.workspace.trust.enabled": False,
                "workbench.startupEditor": "none", "update.mode": "none", "telemetry.telemetryLevel": "off",
                "extensions.autoUpdate": False, "workbench.tips.enabled": False,
            }), encoding="utf-8")
            shots = keep / name
            shots.mkdir(parents=True, exist_ok=True)
            seeded = {}
            if name == "C":
                import os
                import time as _t
                store = user_data / "User" / "globalStorage" / "gtas.deepassist" / "pasted-images"
                store.mkdir(parents=True)
                for key, fname, age_days in (("old", "11111111-2222-3333-4444-555555555555.png", 40),
                                             ("fresh", "66666666-7777-8888-9999-aaaaaaaaaaaa.png", 0),
                                             ("other", "keep-me.png", 60)):
                    f = store / fname
                    f.write_bytes(files["shot.png"].read_bytes())
                    when = _t.time() - age_days * 86400
                    os.utime(f, (when, when))
                    seeded[key] = f
            cfg = {"playwright": args.playwright, "code": args.code, "ext": str(EXT), "userData": str(user_data),
                   "extDir": str(tmp / f"ext-{name}"), "workspace": str(ws), "shots": str(shots),
                   "steps": steps_for(name, files)}
            box = {"env": env}
            try:
                proc = subprocess.Popen(["node", str(DRIVER), json.dumps(cfg)], stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True)
                results = {}
                for line in proc.stdout:
                    try:
                        o = json.loads(line)
                    except ValueError:
                        continue
                    if o.get("step") == "h_restart:ready":
                        restart_server(box, llm.server_address[1], tmp, user_data, rep, files["_go"])
                        continue
                    results[o["step"]] = o
                    print(f"    {o['step']}: {'ok' if o.get('ok') else 'FAIL'} {json.dumps({k: v for k, v in o.items() if k not in ('step', 'ok')}, ensure_ascii=False)[:220]}", flush=True)
                proc.wait(timeout=900)
                env = box["env"]
                if "crash" in results or proc.returncode:
                    print("    드라이버 stderr:", proc.stderr.read()[-600:])
                pasted = list(user_data.rglob("pasted-images/*.*"))
                judge(name, results, rep, len(pasted))
                if seeded:
                    rep.check(name, "확장 활성화 때 보존 기간(30일 — v1.4.0 기본값, M14)이 지난 붙여넣기 파일만 지운다",
                              not seeded["old"].exists() and seeded["fresh"].exists() and seeded["other"].exists(),
                              json.dumps({k: v.exists() for k, v in seeded.items()}))
                exthost = "\n".join(p.read_text(errors="replace") for p in user_data.rglob("exthost.log"))
                bad = [ln for ln in exthost.splitlines() if "deepassist" in ln.lower() and re.search(r"\[error\]|Error:", ln)]
                rep.check(name, "확장 호스트 로그에 확장 오류 없음", not bad, f"{len(bad)}줄", bad[:5])
                for p in user_data.rglob("*DeepAssist*.log"):
                    shutil.copy(p, shots / f"output-{p.name}")
            finally:
                box["env"].server.stop()
                for i, e in enumerate(box.get("old", []) + [box["env"]]):
                    logs.append((e.home / "server.log").read_text(encoding="utf-8", errors="replace"))
                    shutil.copy(e.home / "server.log", shots / f"server{i}.log")
    finally:
        llm.shutdown()
        restore_text_clipboard(saved_clip)
    text = "\n".join(logs)
    bad = [ln for ln in text.splitlines() if re.search(r"Traceback|exception was never retrieved| ERROR", ln)]
    rep.check("log", "서버 로그에 Traceback·ERROR 없음", not bad, f"{len(bad)}줄", bad[:10])
    fails = [r for r in rep.rows if not r["ok"]]
    print(f"\n결과: {len(rep.rows) - len(fails)}/{len(rep.rows)} PASS" + (f" · FAIL {len(fails)}" if fails else ""))
    print(f"스크린샷 · 로그: {keep}")
    if not args.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
