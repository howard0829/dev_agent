#!/usr/bin/env python3
"""채팅 webview를 실제 Chromium(headless Chrome)에서 돌린다 — 이미지 붙여넣기 · 드롭 · 미리보기의 실측.

jsdom에는 canvas · `createImageBitmap` · `ClipboardEvent` · `DataTransfer`가 없거나 흉내뿐이라, 이미지 입력 2·3단계의 인코더와
이벤트 처리는 단위 테스트(`deepassist-vscode/test/chat-image-attach.test.js`)가 스텁으로만 고정한다. 이 하네스는 **실제
`webview/chat/index.html` · `main.js` · `progress.js`**를 Chrome에 올려(VSCode webview도 Chromium이다) 실제 이벤트를 쏘고,
webview가 확장으로 보낸 메시지를 모아 판정한다. VSCode 자체와 클립보드 권한 · 확장 호스트는 재지 않는다.

시나리오
    W1  4000×3000 PNG를 붙여넣기(ClipboardEvent + DataTransfer) → 긴 변 2000으로 줄여 보낸다 · 가운데 색 보존
    W2  작은 PNG를 붙여넣기 → 원본 바이트 그대로 보낸다
    W3  큰 잡음 PNG(상한 초과) → JPEG로 다시 인코딩해 상한 안으로
    W4  텍스트만 붙여넣기 → 가로채지 않는다(기본 동작 유지)
    W5  광고 없음 → 보내지 않고 안내 줄
    W6  (3단계) 이미지 파일을 드롭 → paste_image로 보낸다 · 탐색기 URI 드롭 → drop_uris
    W7  (3단계) paste_image_result 성공 뒤 칩에 미리보기 <img>(data URL) — 실패면 없음
    W8  (3단계) 칩을 지우면 미리보기도 메모리에서 지운다
    W9  (3단계) Windows 경로(`c:\\Users\\…\\pasted-images\\….png` · `D:\\work\\new folder` · UNC) — 칩 이름 · 아이콘 · 미리보기 · ×가
        경로 문자열을 바꾸지 않는다(서버 · 확장과 같은 키를 쓴다)

실행 (리포 루트 — Google Chrome · Pillow)
    python tools/harness/webview_chromium.py
    python tools/harness/webview_chromium.py --chrome "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CHAT = ROOT / "deepassist-vscode" / "webview" / "chat"
SHARED = ROOT / "deepassist-vscode" / "webview" / "shared"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

TEST_JS = r"""
(async () => {
  const out = {};
  const posted = window.__posted;
  const send = (type, payload) => window.dispatchEvent(new MessageEvent('message', { data: { type, payload } }));
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const until = async (fn, ms = 8000) => { const t0 = Date.now(); while (Date.now() - t0 < ms) { if (fn()) return true; await wait(30); } return false; };
  const LIMITS = { max_bytes: 400000, max_edge: 2000, media_types: ['image/png', 'image/jpeg', 'image/gif', 'image/webp'] };
  const input = document.getElementById('prompt-input');
  function canvasFile(w, h, code, noise, name) {
    const c = document.createElement('canvas'); c.width = w; c.height = h;
    const g = c.getContext('2d');
    if (noise) { const d = g.createImageData(w, h); for (let i = 0; i < d.data.length; i += 65536) crypto.getRandomValues(d.data.subarray(i, Math.min(i + 65536, d.data.length))); for (let i = 3; i < d.data.length; i += 4) d.data[i] = 255; g.putImageData(d, 0, 0); }
    else { g.fillStyle = '#204060'; g.fillRect(0, 0, w, h); }
    g.fillStyle = `rgb(${code * 16 + 8},64,192)`; g.fillRect(w / 3, h / 3, w / 3, h / 3);
    return new Promise((res) => c.toBlob((b) => res(new File([b], name, { type: 'image/png' })), 'image/png'));
  }
  function pasteFiles(files, text) {
    const dt = new DataTransfer();
    for (const f of files) dt.items.add(f);
    if (text) dt.setData('text/plain', text);
    const ev = new ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true });
    input.dispatchEvent(ev);
    return ev;
  }
  const pastes = () => posted.filter((m) => m.type === 'paste_image');
  try {
    send('session_init', { apps: [], config: { image_input: true, vision_models: ['*'], image_limits: LIMITS } });
    const big = await canvasFile(4000, 3000, 11, false, 'big.png');
    pasteFiles([big]);
    await until(() => pastes().length >= 1);
    out.W1 = pastes()[0] && { media_type: pastes()[0].payload.media_type, data: pastes()[0].payload.data, src_bytes: big.size };
    const small = await canvasFile(300, 200, 5, false, 'small.png');
    const smallB64 = await new Promise((res) => { const r = new FileReader(); r.onload = () => res(String(r.result).split(',')[1]); r.readAsDataURL(small); });
    pasteFiles([small]);
    await until(() => pastes().length >= 2);
    out.W2 = pastes()[1] && { media_type: pastes()[1].payload.media_type, same: pastes()[1].payload.data === smallB64 };
    const noisy = await canvasFile(900, 900, 13, true, 'noisy.png');
    pasteFiles([noisy]);
    await until(() => pastes().length >= 3);
    out.W3 = pastes()[2] && { media_type: pastes()[2].payload.media_type, data: pastes()[2].payload.data, src_bytes: noisy.size };
    const n0 = pastes().length;
    const ev = pasteFiles([], 'just text');
    await wait(200);
    out.W4 = { prevented: ev.defaultPrevented, sent: pastes().length - n0 };
    send('session_init', { apps: [], config: {} });
    const n1 = pastes().length;
    pasteFiles([small]);
    await wait(300);
    const hint = document.getElementById('attach-hint');
    out.W5 = { sent: pastes().length - n1, hint: hint.hidden ? '' : hint.textContent };
    send('session_init', { apps: [], config: { image_input: true, vision_models: ['*'], image_limits: LIMITS } });
    if (window.__phase3) {
      const composer = document.querySelector('.composer');
      const n2 = pastes().length;
      const dt = new DataTransfer(); dt.items.add(small);
      composer.dispatchEvent(new DragEvent('dragover', { dataTransfer: dt, bubbles: true, cancelable: true }));
      const drop = new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true });
      composer.dispatchEvent(drop);
      await until(() => pastes().length > n2);
      const dt2 = new DataTransfer(); dt2.setData('text/uri-list', 'file:///w/src/main.py\r\nfile:///w/shot.png');
      composer.dispatchEvent(new DragEvent('drop', { dataTransfer: dt2, bubbles: true, cancelable: true }));
      await wait(100);
      const uris = posted.filter((m) => m.type === 'drop_uris').pop();
      out.W6 = { image_sent: pastes().length - n2, prevented: drop.defaultPrevented, uris: uris ? uris.uris : null };
      const tok = pastes()[pastes().length - 1].payload.token;
      send('paste_image_result', { ok: true, token: tok, path: '/s/pasted-images/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee.png' });
      send('context_update', { attached_paths: ['/s/pasted-images/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee.png', '/w/a.py'],
        attached_snippets: [], labels: { '/s/pasted-images/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee.png': '붙여넣은 이미지 1' } });
      const imgs = Array.from(document.querySelectorAll('.ctx-chip img.ctx-thumb'));
      const thumbOk = imgs.length === 1 && imgs[0].src.startsWith('data:image/png') && await new Promise((res) => {
        if (imgs[0].complete && imgs[0].naturalWidth > 0) return res(true);
        imgs[0].onload = () => res(imgs[0].naturalWidth > 0); imgs[0].onerror = () => res(false); });
      pasteFiles([small]);
      await until(() => pastes().length > n2 + 1);
      const tok2 = pastes()[pastes().length - 1].payload.token;
      send('paste_image_result', { ok: false, token: tok2, reason: '거절' });
      send('context_update', { attached_paths: ['/w/a.py'], attached_snippets: [], labels: {} });
      send('context_update', { attached_paths: ['/s/pasted-images/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee.png'], attached_snippets: [],
        labels: { '/s/pasted-images/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee.png': '붙여넣은 이미지 1' } });
      out.W7 = { thumbs: imgs.length, loaded: thumbOk };
      out.W8 = { after_remove: document.querySelectorAll('.ctx-chip img.ctx-thumb').length };
      const WIN_PASTED = 'c:\\Users\\홍 길동\\AppData\\Roaming\\Code\\User\\globalStorage\\gtas.deepassist\\pasted-images\\b7e2c1d0-4f3a-4b2e-9c1d-0e5f6a7b8c9d.png';
      const WIN_PHOTO = 'D:\\work\\new folder\\photo.jpg';
      const WIN_UNC = '\\\\fileserver\\공유\\notes.txt';
      pasteFiles([small]);
      await until(() => pastes().length > n2 + 2);
      const tok3 = pastes()[pastes().length - 1].payload.token;
      send('paste_image_result', { ok: true, token: tok3, path: WIN_PASTED });
      send('context_update', { attached_paths: [WIN_PASTED, WIN_PHOTO, WIN_UNC], attached_snippets: [], labels: { [WIN_PASTED]: '붙여넣은 이미지 1' } });
      const winChips = Array.from(document.querySelectorAll('.ctx-chip[data-role="attached"]'));
      const winImg = winChips[0] && winChips[0].querySelector('img.ctx-thumb');
      const winThumb = !!winImg && await new Promise((res) => {
        if (winImg.complete && winImg.naturalWidth > 0) return res(true);
        winImg.onload = () => res(winImg.naturalWidth > 0); winImg.onerror = () => res(false); });
      const nRm = posted.filter((m) => m.type === 'remove_attached_path').length;
      winChips[1] && winChips[1].querySelector('.ctx-chip-btn').click();
      await wait(100);
      const rm = posted.filter((m) => m.type === 'remove_attached_path').slice(nRm);
      out.W9 = { chips: winChips.map((c) => ({ path: c.dataset.path, name: c.querySelector('.ctx-name').textContent,
        icon: c.querySelector('.ctx-icon').textContent.trim() })), thumb: winThumb, removed: rm.map((m) => m.path),
        want: [WIN_PASTED, WIN_PHOTO, WIN_UNC] };
    }
    out.errors = window.__errors;
  } catch (e) {
    out.crash = String(e && e.stack || e);
  }
  document.getElementById('__out').textContent = JSON.stringify(out);
})();
"""


def build_page(tmp: Path, phase3: bool) -> Path:
    page = (CHAT / "index.html").read_text(encoding="utf-8")
    page = re.sub(r'<meta http-equiv="Content-Security-Policy"[^>]*>', "", page)
    page = page.replace('<link rel="stylesheet" href="{{THEME_CSS}}">', f"<style>{(SHARED / 'theme.css').read_text()}</style>")
    page = page.replace('<link rel="stylesheet" href="{{STYLES_CSS}}">', f"<style>{(CHAT / 'styles.css').read_text()}</style>")
    stub = ("<script>window.__posted=[];window.__errors=[];window.addEventListener('error',e=>window.__errors.push(String(e.message)));"
            "window.acquireVsCodeApi=()=>({postMessage:m=>window.__posted.push(JSON.parse(JSON.stringify(m))),getState:()=>null,"
            "setState:()=>{}});window.GtasMarkdown={render:t=>String(t??''),escapeHtml:s=>String(s??'').replace(/[&<>\"']/g,"
            "c=>({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#039;'}[c]))};window.GtasDiff={render:()=>''};"
            f"window.__phase3={'true' if phase3 else 'false'};</script>")
    progress = f"<script>{(CHAT / 'progress.js').read_text()}</script>"
    main = f"<script>{(CHAT / 'history.js').read_text()}</script><script>{(CHAT / 'main.js').read_text()}</script>"
    page = re.sub(r'<script src="\{\{[A-Z_]+\}\}"></script>\s*', "", page)
    page = page.replace("</body>", f'<pre id="__out"></pre>{stub}{progress}{main}<script>{TEST_JS}</script></body>')
    path = tmp / "chat.html"
    path.write_text(page, encoding="utf-8")
    return path


def run(chrome: str, page: Path, tmp: Path, extra: list[str] | None = None) -> dict:
    """Chrome을 DevTools 포트와 함께 띄우고 페이지의 결과(`#__out`)가 찰 때까지 읽는다.

    `--dump-dom --virtual-time-budget`은 이미지 디코드 · 인코드처럼 실제 스레드에서 도는 비동기 작업을 기다리다 멈춘다(실측) —
    그래서 DevTools 프로토콜로 실제 시간 동안 기다린다.
    """
    import socket
    import time
    import urllib.request
    import websockets.sync.client as wsc
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([chrome, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                             f"--user-data-dir={tmp / 'profile'}", f"--remote-debugging-port={port}", *(extra or []), page.as_uri()],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 90
        target = None
        while time.time() < deadline and target is None:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2) as r:
                    target = next((t for t in json.loads(r.read()) if t.get("type") == "page"), None)
            except OSError:
                time.sleep(0.3)
        if target is None:
            return {"crash": "DevTools에 붙지 못했다"}
        with wsc.connect(target["webSocketDebuggerUrl"], max_size=None) as ws:
            seq = 0
            while time.time() < deadline:
                seq += 1
                ws.send(json.dumps({"id": seq, "method": "Runtime.evaluate", "params": {
                    "expression": "(document.getElementById('__out')||{}).textContent||''", "returnByValue": True}}))
                while True:
                    msg = json.loads(ws.recv(timeout=10))
                    if msg.get("id") == seq:
                        break
                value = ((msg.get("result") or {}).get("result") or {}).get("value") or ""
                if value:
                    return json.loads(value)
                time.sleep(0.3)
        return {"crash": "시간 안에 결과가 오지 않았다"}
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()


def decode(b64: str) -> tuple[tuple[int, int], int, int]:
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = img.size
    r = img.crop((w * 4 // 9, h * 4 // 9, w * 5 // 9, h * 5 // 9)).resize((1, 1), Image.BOX).getpixel((0, 0))[0]
    return (w, h), len(raw), max(0, min(15, r // 16))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chrome", default=CHROME)
    ap.add_argument("--phase3", action="store_true", help="3단계(드롭 · 미리보기 · Windows 경로 칩) 시나리오도 돈다")
    ap.add_argument("--chrome-arg", action="append", default=[], help="Chrome에 더 줄 인자(root로 도는 Linux 컨테이너에서는 --no-sandbox)")
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="webview-chromium-"))
    rows = []

    def check(name, ok, detail=""):
        rows.append(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)

    try:
        out = run(args.chrome, build_page(tmp, args.phase3), tmp, args.chrome_arg)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if out.get("crash"):
        print("실행 실패:", out)
        return 1
    if out.get("W1"):
        dims, size, code = decode(out["W1"]["data"])
        check("W1 4000×3000 → 긴 변 2000 · 가운데 색 보존", max(dims) == 2000 and code == 11,
              f"{out['W1']['media_type']} {dims} {size:,}B (원본 {out['W1']['src_bytes']:,}B) · 숫자 {code}")
    else:
        check("W1 보냈다", False, "paste_image 없음")
    check("W2 작은 PNG는 원본 바이트 그대로", bool(out.get("W2") and out["W2"]["same"]), json.dumps(out.get("W2")))
    if out.get("W3"):
        dims, size, code = decode(out["W3"]["data"])
        check("W3 상한(400,000B) 초과 잡음 PNG → JPEG로 상한 안", out["W3"]["media_type"] == "image/jpeg" and size <= 400000
              and code == 13, f"{dims} {size:,}B (원본 {out['W3']['src_bytes']:,}B) · 숫자 {code}")
    else:
        check("W3 보냈다", False, "paste_image 없음")
    check("W4 텍스트만 붙이면 가로채지 않는다", out.get("W4") == {"prevented": False, "sent": 0}, json.dumps(out.get("W4")))
    w5 = out.get("W5") or {}
    check("W5 광고 없음 → 보내지 않고 안내", w5.get("sent") == 0 and "지원하지 않아" in (w5.get("hint") or ""),
          json.dumps(w5, ensure_ascii=False))
    if args.phase3:
        w6 = out.get("W6") or {}
        check("W6 이미지 파일 드롭 → paste_image · 기본 동작 막음", w6.get("image_sent") == 1 and w6.get("prevented") is True,
              json.dumps(w6, ensure_ascii=False))
        check("W6 탐색기 URI 드롭 → drop_uris", w6.get("uris") == ["file:///w/src/main.py", "file:///w/shot.png"],
              json.dumps(w6.get("uris")))
        w7 = out.get("W7") or {}
        check("W7 성공한 붙여넣기 칩에만 미리보기 <img>가 실제로 그려진다", w7 == {"thumbs": 1, "loaded": True}, json.dumps(w7))
        check("W8 칩을 지우면 미리보기도 지운다", (out.get("W8") or {}).get("after_remove") == 0, json.dumps(out.get("W8")))
        w9 = out.get("W9") or {}
        cs = w9.get("chips") or []
        want = w9.get("want") or []
        check("W9 Windows 경로(드라이브 · 한글 · 공백 · UNC) — 칩 경로가 그대로 · 이름 '붙여넣은 이미지 1' · photo.jpg(🖼) · notes.txt(📎)",
              [c["path"] for c in cs] == want and [c["name"] for c in cs] == ["붙여넣은 이미지 1", "photo.jpg", "notes.txt"]
              and [c["icon"] for c in cs][1:] == ["🖼", "📎"], json.dumps(cs, ensure_ascii=False))
        check("W9 Windows 경로의 붙여넣은 이미지 칩에 미리보기가 그려진다", w9.get("thumb") is True, json.dumps(w9.get("thumb")))
        check("W9 칩 × → remove_attached_path에 Windows 경로 문자열이 그대로 실린다", w9.get("removed") == want[1:2],
              json.dumps(w9.get("removed"), ensure_ascii=False))
    check("페이지 오류 없음", not out.get("errors"), json.dumps(out.get("errors"), ensure_ascii=False))
    fails = rows.count(False)
    print(f"\n결과: {len(rows) - fails}/{len(rows)} PASS" + (f" · FAIL {fails}" if fails else ""))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
