#!/usr/bin/env node
/*
 * 실제 VSCode를 Playwright(Electron)로 띄워 채팅 webview를 조작한다 — tools/harness/vscode_image_e2e.py가 부른다.
 *
 * 무엇이 실제인가: VSCode 앱 · 개발 중인 확장(extension.ts 배선 포함) · 채팅 webview(실제 index.html · main.js) · OS
 * 클립보드(붙여넣기 키로 붙인다 — VSCode가 webview에 붙여넣기를 전달하는 경로 그대로) · VSCode 자체 파일 선택 창
 * (`files.simpleDialog.enable`). 흉내: 드롭은 webview 안에서 DragEvent를 쏜다(OS 드래그 · Shift 오버레이는 재지 않는다).
 *
 * OS별(`setClipImage` · `setClipFile`):
 *   macOS   Cmd · osascript(«class PNGf» · POSIX file)
 *   Linux   Ctrl · VSCode 자체 Electron `clipboard`(image/png · text/uri-list) — root면 `--no-sandbox`. Ctrl+V가 webview로
 *           ⚠ 파일 복사는 `text/uri-list` 한 형식만 쓴다 — 이어서 `x-special/gnome-copied-files`를 `writeBuffer`하면 클립보드가 빈다
 *           (2026-11-26 실측: Electron `availableFormats` [] · webview `paste` 항목 0개).
 *           가는 경로는 Windows와 같다(VSCode webview가 Ctrl 조합을 가로채 붙여넣기를 되돌려 보낸다 — macOS만 Cmd).
 *   Windows 지원하지 않는다 — 같은 머신에 띄우는 서버가 Linux 전용이다(fcntl · getuid). Windows는 체크리스트로 잰다
 *           (`docs/ops/image-input-windows-test.html`).
 *
 * 입력: argv[2] = JSON {playwright, code, ext, userData, extDir, workspace, shots, steps: [...]}
 * 출력: 한 줄에 JSON 하나 — {step, ok, ...}
 */
const { execFileSync } = require('child_process');
const path = require('path');
const cfg = JSON.parse(process.argv[2]);
const { _electron } = require(cfg.playwright);
const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
const PLAT = process.platform;
const MOD = PLAT === 'darwin' ? 'Meta' : 'Control';

async function main() {
    const app = await _electron.launch({
        executablePath: cfg.code,
        args: [`--extensionDevelopmentPath=${cfg.ext}`, `--user-data-dir=${cfg.userData}`, `--extensions-dir=${cfg.extDir}`,
            '--disable-workspace-trust', '--skip-welcome', '--skip-release-notes', '--disable-telemetry', '--new-window',
            ...(PLAT === 'linux' && process.getuid && process.getuid() === 0 ? ['--no-sandbox'] : []),
            cfg.workspace],
        timeout: 90000,
    });
    const win = await app.firstWindow();
    win.setDefaultTimeout(60000);
    let frame = null;

    async function setClipImage(file) {
        if (PLAT === 'darwin') {
            execFileSync('osascript', ['-e', `set the clipboard to (read (POSIX file "${file}") as «class PNGf»)`]);
        } else {
            await app.evaluate(({ clipboard, nativeImage }, f) => clipboard.writeImage(nativeImage.createFromPath(f)), file);
        }
    }
    async function setClipFile(file) {
        if (PLAT === 'darwin') {
            execFileSync('osascript', ['-e', `set the clipboard to (POSIX file "${file}")`]);
        } else {
            await app.evaluate(({ clipboard }, uri) => {
                clipboard.clear();
                clipboard.writeBuffer('text/uri-list', Buffer.from(uri + '\r\n'));
            }, require('url').pathToFileURL(file).href);
        }
    }

    async function findChat(limitMs) {
        const t0 = Date.now();
        while (Date.now() - t0 < limitMs) {
            for (const f of win.frames()) {
                try {
                    if (await f.evaluate(() => !!document.getElementById('prompt-input'))) return f;
                } catch (_) { /* 아직 로드 중인 프레임 */ }
            }
            await win.waitForTimeout(500);
        }
        return null;
    }
    async function runCommand(title) {
        await win.keyboard.press(`${MOD}+Shift+P`);
        await win.waitForSelector('.quick-input-widget input', { state: 'visible' });
        await win.keyboard.type(title);
        await win.waitForTimeout(600);
        await win.keyboard.press('Enter');
    }
    // 붙여넣기 진단 — 클립보드에 무엇이 있었고(Electron `availableFormats`, macOS는 생략) webview의 `paste` 이벤트가 무엇을 받았는가.
    // 판정이 실패했을 때 "하네스가 클립보드를 잘못 채웠다"와 "Chromium이 그 형식을 넘기지 않는다"를 가른다.
    const armPasteProbe = () => frame.evaluate(() => {
        window.__pasteItems = null;
        document.getElementById('prompt-input').addEventListener('paste', (e) => {
            window.__pasteItems = Array.from((e.clipboardData && e.clipboardData.items) || []).map((i) => `${i.kind}:${i.type}`);
        }, { once: true, capture: true });
    });
    const pasteProbe = async () => ({
        clip_formats: PLAT === 'darwin' ? null : await app.evaluate(({ clipboard }) => clipboard.availableFormats()),
        paste_items: await frame.evaluate(() => window.__pasteItems),
    });
    // ⚠ 첨부가 비면 webview는 영역만 숨기고 이전 칩 요소를 남겨 둔다(renderContextBar) — 보이는 칩만 센다.
    const chips = () => frame.evaluate(() => (document.getElementById('context-bar').hidden ? [] : Array.from(
        document.querySelectorAll('.ctx-chip[data-role="attached"]'))).map((c) => ({
        path: c.dataset.path, name: c.querySelector('.ctx-name').textContent,
        icon: c.querySelector('.ctx-icon').textContent.trim(),
        thumb: !!c.querySelector('img.ctx-thumb') && c.querySelector('img.ctx-thumb').naturalWidth > 0,
    })));
    const hint = () => frame.evaluate(() => { const h = document.getElementById('attach-hint'); return h.hidden ? '' : h.textContent; });
    const skillState = () => frame.evaluate(() => {
        const sk = document.getElementById('skill-chip');
        return { skill: sk.hidden ? null : document.getElementById('skill-chip-label').textContent,
            locked: sk.classList.contains('locked') };
    });
    async function waitChips(n, ms = 20000, name = null) {
        const t0 = Date.now();
        while (Date.now() - t0 < ms) {
            const c = await chips();
            if (name ? c.some((x) => x.name === name) : c.length >= n) return c;
            const h = await hint();
            if (h && !/첨부하는 중/.test(h)) return c;
            await win.waitForTimeout(200);
        }
        return chips();
    }
    // ⚠ 오류 카드는 `.message.error`다(main.js `appendErrorCard`). 이 턴에 새로 생긴 카드만 센다 — 2026-11-17까지 `.error-card`를 찾아
    //   "오류 없음" 판정이 언제나 통과했다.
    // ⚠ `frame.waitForFunction`은 webview CSP(unsafe-eval 금지)에 막힌다 — `evaluate`를 되풀이해 기다린다.
    async function until(fn, arg, ms) {
        const t0 = Date.now();
        while (Date.now() - t0 < ms) {
            if (await frame.evaluate(fn, arg)) return true;
            await win.waitForTimeout(250);
        }
        throw new Error(`기다리다 시간 초과(${ms}ms)`);
    }
    async function send(text, ms = 120000) {
        await until(() => !document.getElementById('stop-btn').classList.contains('active'), null, 60000);
        const before = await frame.evaluate(() => document.querySelectorAll('.turn-end').length);
        const errBefore = await frame.evaluate(() => document.querySelectorAll('.message.error').length);
        await frame.fill('#prompt-input', text);
        await frame.press('#prompt-input', 'Enter');
        await until((n) => document.querySelectorAll('.turn-end').length > n, before, ms);
        await win.waitForTimeout(500);
        return frame.evaluate((errBefore) => {
            const skillOn = !document.getElementById('skill-chip').hidden;
            const msgs = Array.from(document.querySelectorAll('.agent-seg'));
            const last = msgs.length ? msgs[msgs.length - 1].textContent : '';
            const errors = Array.from(document.querySelectorAll('.message.error')).slice(errBefore)
                .map((e) => e.textContent.slice(0, 600));
            const ends = Array.from(document.querySelectorAll('.turn-end')).map((e) => e.textContent.trim());
            return { answer: last.trim().slice(0, 400), errors, end: ends[ends.length - 1] || '', skill_after: skillOn };
        }, errBefore);
    }

    async function step(name, fn) {
        try {
            const r = await fn();
            out({ step: name, ok: true, ...(r || {}) });
        } catch (e) {
            out({ step: name, ok: false, error: String((e && e.message) || e).slice(0, 400) });
        }
        await win.screenshot({ path: path.join(cfg.shots, `${name}.png`) }).catch(() => {});
    }

    await step('open_chat', async () => {
        frame = await findChat(20000);
        if (!frame) {
            await runCommand('DeepAssist: Open Chat in Editor');
            frame = await findChat(30000);
        }
        if (!frame) throw new Error('채팅 webview를 찾지 못했다');
        await until(() => document.getElementById('status-dot').classList.contains('connected'), null, 60000);
        await win.waitForTimeout(1500);
        return {};
    });
    if (!frame) { await app.close(); return; }

    for (const s of cfg.steps) {
        if (s.kind === 'paste') {
            await step(s.name, async () => {
                await setClipImage(s.file);
                const n = (await chips()).length;
                await frame.click('#prompt-input');
                await armPasteProbe();
                await win.keyboard.press(`${MOD}+V`);
                const c = await waitChips(n + 1, 20000, s.expect || null);
                await win.waitForTimeout(400);
                return { chips: await chips(), hint: await hint(), added: c.length - n, ...(await pasteProbe()) };
            });
        } else if (s.kind === 'pick') {
            await step(s.name, async () => {
                const n = (await chips()).length;
                await frame.click('#attach-btn');
                const input = await win.waitForSelector('.quick-input-widget input', { state: 'visible' });
                await input.fill(s.file);
                await win.waitForTimeout(500);
                await win.keyboard.press('Enter');
                const c = await waitChips(n + 1, 20000, s.expect || null);
                return { chips: c, added: c.length - n };
            });
        } else if (s.kind === 'drop_uris' || s.kind === 'drop_file') {
            await step(s.name, async () => {
                const n = (await chips()).length;
                await frame.evaluate(async ({ kind, uris, b64, type }) => {
                    const dt = new DataTransfer();
                    if (kind === 'drop_uris') dt.setData('text/uri-list', uris.join('\r\n'));
                    else {
                        const bin = Uint8Array.from(atob(b64), (ch) => ch.charCodeAt(0));
                        dt.items.add(new File([bin], 'dropped.png', { type }));
                    }
                    const composer = document.querySelector('.composer');
                    composer.dispatchEvent(new DragEvent('dragover', { dataTransfer: dt, bubbles: true, cancelable: true }));
                    composer.dispatchEvent(new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true }));
                }, { kind: s.kind, uris: s.uris || [], b64: s.b64 || '', type: s.type || 'image/png' });
                await waitChips(n + 1, 20000, s.expect || null);
                // 드롭한 이미지는 첨부 갱신(context_update) 뒤에 저장 결과(paste_image_result)로 칩이 한 번 더 그려진다 — 그다음을 본다.
                await win.waitForTimeout(600);
                const c = await chips();
                return { chips: c, added: c.length - n, hint: await hint() };
            });
        } else if (s.kind === 'remove_chip') {
            await step(s.name, async () => {
                const n = (await chips()).length;
                await frame.click('.ctx-chip[data-role="attached"] .ctx-chip-btn', { force: true, timeout: 10000 });
                await win.waitForTimeout(800);
                return { before: n, after: (await chips()).length };
            });
        } else if (s.kind === 'probe_chip_x') {
            await step(s.name, async () => frame.evaluate(() => {
                const btn = document.querySelector('#context-bar:not([hidden]) .ctx-chip[data-role="attached"] .ctx-chip-btn');
                if (!btn) return { found: false };
                const r = btn.getBoundingClientRect();
                const top = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
                const desc = (el) => el ? `${el.tagName.toLowerCase()}#${el.id}.${String(el.className).replace(/ /g, '.')}` : 'null';
                const chain = [];
                for (let el = top; el && chain.length < 6; el = el.parentElement) chain.push(desc(el));
                return { found: true, rect: [r.left, r.top, r.width, r.height], hit_is_button: top === btn || btn.contains(top),
                    hit: chain, pe: getComputedStyle(btn).pointerEvents };
            }));
        } else if (s.kind === 'paste_file_url') {
            await step(s.name, async () => {
                await setClipFile(s.file);
                await frame.fill('#prompt-input', '');
                const n = (await chips()).length;
                await frame.click('#prompt-input');
                await armPasteProbe();
                await win.keyboard.press(`${MOD}+V`);
                await win.waitForTimeout(1500);
                const c = await chips();
                return { chips: c, added: c.length - n, hint: await hint(),
                    input: await frame.evaluate(() => document.getElementById('prompt-input').value), ...(await pasteProbe()) };
            });
        } else if (s.kind === 'reopen') {
            await step(s.name, async () => {
                await runCommand('View: Close All Editors');
                await win.waitForTimeout(1500);
                await runCommand('DeepAssist: Open Chat in Editor');
                frame = await findChat(30000);
                if (!frame) throw new Error('다시 연 채팅을 찾지 못했다');
                await until(() => document.getElementById('status-dot').classList.contains('connected'), null, 30000);
                await win.waitForTimeout(800);
                return { chips: await chips() };
            });
        } else if (s.kind === 'reconnect') {
            await step(s.name, async () => {
                await frame.click('#connection-status');
                await win.waitForTimeout(1000);
                await until(() => document.getElementById('status-dot').classList.contains('connected'), null, 60000);
                await win.waitForTimeout(1500);
                return {};
            });
        } else if (s.kind === 'barrier') {
            out({ step: `${s.name}:ready`, ok: true });
            const t0 = Date.now();
            while (!require('fs').existsSync(s.go) && Date.now() - t0 < (s.timeout || 180000)) await win.waitForTimeout(300);
            await step(s.name, async () => ({ released: require('fs').existsSync(s.go) }));
        } else if (s.kind === 'wait_connected') {
            await step(s.name, async () => {
                await until(() => document.getElementById('status-dot').classList.contains('connected'), null, s.timeout || 90000);
                await win.waitForTimeout(s.ms || 5000);
                return { notices: await frame.evaluate(() => document.body.innerText.split('\n')
                    .filter((l) => /복원|맥락|새 대화/.test(l)).slice(-5)) };
            });
        } else if (s.kind === 'pick_skill') {
            await step(s.name, async () => {
                await frame.fill('#prompt-input', '');
                await frame.click('#prompt-input');
                await win.keyboard.type('/' + (s.query || ''));
                await win.waitForTimeout(700);
                const popup = await frame.evaluate(() => {
                    const p = document.getElementById('skill-popup');
                    return { visible: !p.hidden, items: Array.from(p.querySelectorAll('.skill-opt-name')).map((e) => e.textContent) };
                });
                await win.keyboard.press('Enter');
                await win.waitForTimeout(500);
                return { popup, ...(await skillState()) };
            });
        } else if (s.kind === 'clear_ctx') {
            await step(s.name, async () => {
                await frame.click('#context-clear-btn', { timeout: 10000 });
                await win.waitForTimeout(800);
                return { chips: (await chips()).length, bar_hidden: await frame.evaluate(() => document.getElementById('context-bar').hidden) };
            });
        } else if (s.kind === 'skill_x') {
            await step(s.name, async () => {
                await frame.click('#skill-chip-x', { timeout: 10000 });
                await win.waitForTimeout(400);
                return { ...(await skillState()), chips: await chips() };
            });
        } else if (s.kind === 'remove_named') {
            await step(s.name, async () => {
                const n = (await chips()).length;
                await frame.locator('#context-chips .ctx-chip[data-role="attached"]', { hasText: s.match })
                    .locator('.ctx-chip-btn').click({ timeout: 10000 });
                await win.waitForTimeout(800);
                const c = await chips();
                return { before: n, after: c.length, names: c.map((x) => x.name), ...(await skillState()) };
            });
        } else if (s.kind === 'resize') {
            await step(s.name, async () => {
                await app.evaluate(({ BrowserWindow }, size) => {
                    const w = BrowserWindow.getAllWindows()[0];
                    w.setSize(size[0], size[1]);
                }, [s.width, s.height]);
                await win.waitForTimeout(1500);
                return { inner: await frame.evaluate(() => [window.innerWidth, window.innerHeight]) };
            });
        } else if (s.kind === 'layout') {
            await step(s.name, async () => frame.evaluate(() => {
                const rect = (el) => { const b = el.getBoundingClientRect(); return { x: Math.round(b.left), y: Math.round(b.top),
                    w: Math.round(b.width), h: Math.round(b.height), r: Math.round(b.right), b: Math.round(b.bottom) }; };
                const shown = (el) => !!el && !el.hidden && getComputedStyle(el).display !== 'none' && el.getBoundingClientRect().width > 0;
                const hits = (el) => {
                    el.scrollIntoView({ block: 'nearest', inline: 'nearest' });
                    const b = el.getBoundingClientRect();
                    const top = document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2);
                    return !!top && (top === el || el.contains(top));
                };
                const overlap = (a, b) => a.x < b.r && b.x < a.r && a.y < b.b && b.y < a.b;
                const bar = document.getElementById('context-bar');
                const box = document.getElementById('context-chips');
                const chipEls = shown(bar) ? Array.from(box.querySelectorAll('.ctx-chip[data-role="attached"]')) : [];
                const barTop = shown(bar) ? bar.scrollTop : 0;
                const scrolled = (c) => shown(bar) && (c.getBoundingClientRect().bottom > bar.getBoundingClientRect().bottom + 1
                    || c.getBoundingClientRect().top < bar.getBoundingClientRect().top - 1);
                const needScroll = chipEls.map(scrolled);
                const chips = chipEls.map((c, i) => ({ name: c.querySelector('.ctx-name').textContent, ...rect(c), need_scroll: needScroll[i],
                    thumb: !!c.querySelector('img.ctx-thumb') && c.querySelector('img.ctx-thumb').naturalWidth > 0,
                    icon: c.querySelector('.ctx-icon').textContent.trim(),
                    nameClipped: c.querySelector('.ctx-name').scrollWidth > c.querySelector('.ctx-name').clientWidth + 1,
                    x_hit: hits(c.querySelector('.ctx-chip-btn')) }));
                const pairs = [];
                for (let i = 0; i < chips.length; i++) for (let j = i + 1; j < chips.length; j++) {
                    if (overlap(chips[i], chips[j])) pairs.push([chips[i].name, chips[j].name]);
                }
                const sk = document.getElementById('skill-chip');
                const ta = document.getElementById('prompt-input');
                const ci = document.getElementById('composer-input');
                const skill = shown(sk) ? { label: document.getElementById('skill-chip-label').textContent, ...rect(sk),
                    x_hit: hits(document.getElementById('skill-chip-x')),
                    inside_input: rect(sk).x >= rect(ci).x - 1 && rect(sk).r <= rect(ci).r + 1 && rect(sk).y >= rect(ci).y - 1,
                    indent: parseFloat(getComputedStyle(ta).textIndent) || 0,
                    overlaps_bar: shown(bar) && overlap(rect(sk), rect(bar)),
                    desc: (document.getElementById('skill-desc').hidden ? '' : document.getElementById('skill-desc').textContent) } : null;
                if (shown(bar)) bar.scrollTop = barTop;
                const attach = document.getElementById('attach-btn');
                const vw = document.documentElement.clientWidth;
                const desc = (el) => `${el.tagName.toLowerCase()}${el.id ? '#' + el.id : ''}${typeof el.className === 'string' && el.className
                    ? '.' + el.className.trim().split(/\s+/).join('.') : ''}`;
                const wide = Array.from(document.querySelectorAll('body *')).filter((el) => shown(el)
                    && el.getBoundingClientRect().right > vw + 1 && getComputedStyle(el).position !== 'fixed')
                    .filter((el, _i, all) => !all.some((p) => p !== el && p.contains(el) && false))
                    .map((el) => `${desc(el)}→${Math.round(el.getBoundingClientRect().right)}`).slice(0, 8);
                const outside = chips.filter((c) => c.x < 0 || c.r > vw).map((c) => c.name);
                const msgs = document.getElementById('chat-messages');
                return { vw, vh: window.innerHeight, bar: shown(bar) ? rect(bar) : null, chips, overlapping: pairs, outside, wide,
                    count: document.getElementById('context-count') ? document.getElementById('context-count').textContent : null,
                    bar_scrolls: shown(bar) && bar.scrollHeight > bar.clientHeight + 1, messages_h: msgs ? Math.round(msgs.getBoundingClientRect().height) : null,
                    chips_overflow_x: box.scrollWidth > box.clientWidth + 1, page_overflow_x: document.documentElement.scrollWidth > vw + 1,
                    skill, attach_btn: shown(attach) && hits(attach), input: rect(ta) };
            }));
        } else if (s.kind === 'status_lines') {
            await step(s.name, async () => {
                await win.waitForTimeout(s.ms || 2500);
                return { lines: await frame.evaluate((re) => Array.from(document.querySelectorAll('.message.status'))
                    .map((e) => e.textContent).filter((t) => new RegExp(re).test(t)), s.match || '.') };
            });
        } else if (s.kind === 'set_model') {
            await step(s.name, async () => {
                const fs = require('fs');
                const f = path.join(cfg.userData, 'User', 'settings.json');
                const j = JSON.parse(fs.readFileSync(f, 'utf8'));
                j['gtas.providerConfigs'] = { ...(j['gtas.providerConfigs'] || {}), vLLM: { model: s.model } };
                fs.writeFileSync(f, JSON.stringify(j));
                await win.waitForTimeout(2500);
                return { model: s.model };
            });
        } else if (s.kind === 'probe_overlay') {
            await step(s.name, async () => ({
                webviews: await win.evaluate(() => Array.from(document.querySelectorAll('iframe')).map((f) => ({
                    cls: String(f.className), pe: getComputedStyle(f).pointerEvents,
                    parentPe: f.parentElement ? getComputedStyle(f.parentElement).pointerEvents : '' }))),
            }));
        } else if (s.kind === 'end_drag') {
            await step(s.name, async () => {
                await win.evaluate(() => {
                    for (const t of ['dragend', 'drop']) window.dispatchEvent(new DragEvent(t, { bubbles: true }));
                    document.dispatchEvent(new DragEvent('dragend', { bubbles: true }));
                });
                await win.mouse.move(5, 5);
                await win.waitForTimeout(300);
                return {};
            });
        } else if (s.kind === 'remove_chip_js') {
            await step(s.name, async () => {
                const visible = () => frame.evaluate(() => {
                    const bar = document.getElementById('context-bar');
                    return bar.hidden ? 0 : document.querySelectorAll('.ctx-chip[data-role="attached"]').length;
                });
                const n = await visible();
                await frame.evaluate(() => document.querySelector('.ctx-chip[data-role="attached"] .ctx-chip-btn').click());
                await win.waitForTimeout(800);
                return { before: n, after: await visible() };
            });
        } else if (s.kind === 'send') {
            await step(s.name, async () => ({ ...(await send(s.text, s.timeout || 120000)), chips_after: (await chips()).length }));
        }
    }
    await app.close();
}

main().catch((e) => { out({ step: 'crash', ok: false, error: String((e && e.stack) || e).slice(0, 800) }); process.exit(1); });
