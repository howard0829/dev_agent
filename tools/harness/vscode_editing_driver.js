#!/usr/bin/env node
/*
 * 실제 VSCode를 Playwright(Electron)로 띄워 **사용자가 편집기를 함께 쓰는** 상황을 만든다 — tools/harness/vscode_editing_e2e.py가 부른다(ADR-0019).
 *
 * 타이핑은 한 글자씩 넣으며 활성 편집기와 포커스를 함께 적는다(글자가 어디로 갔는지의 근거). 시행은 편집기가 열리고 포커스가 거기 있는 것을
 * 확인한 뒤 시작하고, 아니면 무효로 센다 — Quick Open이 늦으면 입력이 다른 곳에서 시작된다(2026-11-29).
 * 조작 함수(launch · chatFrames · snap · waitFor …)는 vscode_multi_tab_driver.js의 것과 같다.
 *
 * 입력: argv[2] = JSON {playwright, code, ext, installed, userData, extDir, workspace, shots, health, only, reps, ctl}
 * 출력: 한 줄에 JSON 하나 — {check, ok, detail} · {info, …} · {done}
 */
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const cfg = JSON.parse(process.argv[2]);
const { _electron } = require(cfg.playwright);
const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
const check = (name, ok, detail = '') => out({ check: name, ok: !!ok, detail: String(detail).slice(0, 500) });
const info = (name, data) => out({ info: name, ...data });
const MOD = process.platform === 'darwin' ? 'Meta' : 'Control';
const ROOT = process.platform === 'linux' && process.getuid && process.getuid() === 0;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const only = new Set(cfg.only || []);
const want = (k) => only.size === 0 || only.has(k);

let app, win;

async function launch() {
    app = await _electron.launch({
        executablePath: cfg.code,
        args: [...(cfg.installed ? [] : [`--extensionDevelopmentPath=${cfg.ext}`]), `--user-data-dir=${cfg.userData}`, `--extensions-dir=${cfg.extDir}`,
            '--disable-workspace-trust', '--skip-welcome', '--skip-release-notes', '--disable-telemetry', '--new-window',
            ...(ROOT ? ['--no-sandbox'] : []), cfg.workspace],
        timeout: 90000,
    });
    win = await app.firstWindow();
    win.setDefaultTimeout(60000);
}

async function health() {
    const r = await fetch(cfg.health);
    return (await r.json()).load || {};
}

/** 채팅 webview 프레임 전부(가려진 탭의 것도 — retainContextWhenHidden). */
async function chatFrames() {
    const found = [];
    for (const f of win.frames()) {
        try {
            if (await f.evaluate(() => !!document.getElementById('prompt-input'))) found.push(f);
        } catch (_) { /* 로드 중 · 사라진 프레임 */ }
    }
    return found;
}

const SNAP = () => ({
    users: Array.from(document.querySelectorAll('.message.user .message-content')).map((e) => e.textContent.trim()),
    answers: Array.from(document.querySelectorAll('.agent-seg')).map((e) => e.textContent.trim().slice(0, 80)),
    ends: Array.from(document.querySelectorAll('.turn-end')).map((e) => e.textContent.trim()),
    errors: Array.from(document.querySelectorAll('.message.error')).map((e) => e.textContent.trim().slice(0, 300)),
    running: document.getElementById('stop-btn').classList.contains('active'),
    connected: document.getElementById('status-dot').classList.contains('connected'),
    status: document.getElementById('status-text').textContent,
    spinning: document.querySelectorAll('.tool-card.running').length,
    offer: !document.getElementById('continue-offer').hidden,
    notice: (document.getElementById('tab-notice') || { hidden: true }).hidden ? '' : document.getElementById('tab-notice').textContent.trim(),
    visible: document.visibilityState,
});
const snap = (f) => f.evaluate(SNAP);

async function waitFor(fn, ms, what) {
    const t0 = Date.now();
    let last;
    while (Date.now() - t0 < ms) {
        try { last = await fn(); if (last) return last; } catch (e) { last = null; }
        await sleep(250);
    }
    throw new Error(`기다리다 시간 초과(${ms}ms): ${what}`);
}

/** 사용자 메시지에 `text`가 든 프레임. */
async function frameWith(text, ms = 30000) {
    return waitFor(async () => {
        for (const f of await chatFrames()) {
            const s = await snap(f).catch(() => null);
            if (s && s.users.some((u) => u.includes(text))) return f;
        }
        return null;
    }, ms, `"${text}"가 든 채팅 프레임`);
}

async function newFrame(known, ms = 30000) {
    return waitFor(async () => (await chatFrames()).find((f) => !known.includes(f)) || null, ms, '새 채팅 프레임');
}

const ready = (f, ms = 60000) => waitFor(async () => {
    const s = await snap(f);
    return s.connected && s.status === '연결됨';
}, ms, '연결됨');

/** 워크벤치의 탭 목록 — 라벨 · 그룹 번호 · 활성 여부. */
const tabs = () => win.evaluate(() => {
    const groups = Array.from(document.querySelectorAll('.editor-group-container'));
    return Array.from(document.querySelectorAll('.tabs-container .tab')).map((t) => ({
        label: (t.querySelector('.label-name') || t).textContent.trim(),
        group: groups.indexOf(t.closest('.editor-group-container')),
        active: t.classList.contains('active'),
        chat: /chatPanel|webview/i.test(t.getAttribute('data-resource-name') || '') || !/\.\w+$/.test((t.querySelector('.label-name') || t).textContent.trim()),
    }));
});
const groupsInfo = () => win.evaluate(() => Array.from(document.querySelectorAll('.editor-group-container')).map((g, i) => ({
    i, cls: g.className, lockIcon: !!g.querySelector('.title .codicon-lock'),
    tabs: Array.from(g.querySelectorAll('.tabs-container .tab .label-name')).map((e) => e.textContent.trim()),
})));
const statusText = () => win.evaluate(() => Array.from(document.querySelectorAll('.statusbar-item'))
    .map((e) => e.textContent.trim()).filter((t) => /DeepAssist|실행 중|탭 \d/.test(t)).join(' | '));

async function clickTab(prefix) {
    const t = win.locator('.tabs-container .tab', { hasText: prefix }).first();
    await t.click();
    await sleep(700);
}
async function runCommand(title) {
    await win.keyboard.press(`${MOD}+Shift+P`);
    await win.waitForSelector('.quick-input-widget input', { state: 'visible' });
    await win.keyboard.type(title);
    await sleep(700);
    await win.keyboard.press('Enter');
    await sleep(700);
}
async function quickOpen(name) {
    await win.keyboard.press(`${MOD}+P`);
    await win.waitForSelector('.quick-input-widget input', { state: 'visible' });
    await win.keyboard.type(name);
    await sleep(900);
    await win.keyboard.press('Enter');
    await sleep(1200);
}
/**
 * 탭 하나를 닫는다 — 탭을 가운데 버튼으로 누른다(VSCode 기본 동작, 그 탭만 닫힌다).
 * ⚠ 명령 팔레트의 "View: Close Editor"로 닫지 않는다 — 탭이 여럿이면 팔레트가 다른 닫기 명령을 골라 채팅 탭 셋을 한꺼번에 닫았다.
 * ⚠ X 버튼의 선택자(`.codicon-close`)는 VSCode 1.148의 탭 DOM과 맞지 않았다(둘 다 2026-11-27 첫 실행에서 확인).
 */
async function closeTab(prefix) {
    const t = win.locator('.tabs-container .tab', { hasText: prefix }).first();
    await t.click({ button: 'middle' });
    await sleep(1000);
}

/** 보이는 탭에 실제 입력으로 보낸다. */
async function type(f, text) {
    await f.click('#prompt-input');
    await f.fill('#prompt-input', text);
    await f.press('#prompt-input', 'Enter');
}
/** 가려진 탭에도 보낸다(DOM) — 부하 구간용. */
const domSend = (f, text) => f.evaluate((t) => {
    const ta = document.getElementById('prompt-input');
    ta.value = t;
    ta.dispatchEvent(new Event('input', { bubbles: true }));
    document.getElementById('send-btn').click();
}, text);
const turnDone = (f, before, ms = 120000) => waitFor(async () => {
    const s = await snap(f);
    return s.ends.length > before && !s.running ? s : null;
}, ms, '턴 종료');

function metaByTitle(prefix) {
    const dir = path.join(cfg.userData, 'User', 'globalStorage', 'gtas.deepassist', 'transcripts');
    if (!fs.existsSync(dir)) return null;
    for (const id of fs.readdirSync(dir)) {
        try {
            const m = JSON.parse(fs.readFileSync(path.join(dir, id, 'meta.json'), 'utf8'));
            if (String(m.title || '').startsWith(prefix)) return m;
        } catch (_) { /* uuid 폴더가 아닌 것 */ }
    }
    return null;
}
function codeMemoryMb() {
    try {
        const ps = execFileSync('ps', ['-eo', 'rss,args'], { encoding: 'utf8' });
        const rows = ps.split('\n').filter((l) => l.includes(cfg.userData) || l.includes(path.dirname(cfg.code)));
        const sum = (re) => Math.round(rows.filter((l) => re.test(l)).reduce((a, l) => a + (parseInt(l.trim().split(/\s+/)[0], 10) || 0), 0) / 1024);
        return { total: sum(/./), renderer: sum(/--type=renderer/), exthost: sum(/extensionHost|node\.mojom\.NodeService/), procs: rows.length };
    } catch (e) { return { error: String(e) }; }
}
/** 하네스에 서버를 내리거나 올려 달라고 한다(같은 포트) — 표식 파일이 생길 때까지 기다린다. */
async function ctl(cmd) {
    out({ ctl: cmd });
    const flag = path.join(cfg.ctl, cmd === 'stop_server' ? 'stopped' : 'started');
    await waitFor(async () => fs.existsSync(flag) || null, 90000, cmd);
    fs.unlinkSync(flag);
}
const shot = (name) => win.screenshot({ path: path.join(cfg.shots, `${name}.png`) }).catch(() => {});

/** 명령 팔레트에서 제목이 **정확히 같은** 행을 눌러 실행한다(비슷한 명령을 고르지 않게 — "View: Close Editor" 전례). */
async function runExact(title) {
    try { return await runExactOnce(title); } catch (e) { await win.keyboard.press('Escape'); await sleep(800); return runExactOnce(title); }
}
async function runExactOnce(title) {
    await win.keyboard.press(`${MOD}+Shift+P`);
    await win.waitForSelector('.quick-input-widget input', { state: 'visible' });
    await win.keyboard.type(title);
    await sleep(900);
    const idx = await win.evaluate((t) => Array.from(document.querySelectorAll('.quick-input-list .monaco-list-row'))
        .findIndex((r) => { const l = r.querySelector('.label-name'); return l && l.textContent.trim() === t; }), title);
    if (idx < 0) {
        const seen = await win.evaluate(() => Array.from(document.querySelectorAll('.quick-input-list .monaco-list-row .label-name')).map((l) => l.textContent.trim()));
        await win.keyboard.press('Escape');
        throw new Error(`명령 "${title}"이 목록에 없다: ${JSON.stringify(seen.slice(0, 8))}`);
    }
    await win.locator('.quick-input-list .monaco-list-row').nth(idx).click();
    await sleep(1500);
}
const layout = () => win.evaluate(() => Array.from(document.querySelectorAll('.editor-group-container')).map((g) => {
    const r = g.getBoundingClientRect();
    return {
        x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height),
        locked: g.classList.contains('locked'),
        tabs: Array.from(g.querySelectorAll('.tabs-container .tab .label-name')).map((e) => e.textContent.trim()),
    };
}).filter((g) => g.w > 0 && g.h > 0));

async function section(name, fn) {
    try { await fn(); } catch (e) { check(`${name} 실행`, false, (e && e.stack) || e); }
    await shot(name);
}

async function typingSection() {
    const f = await ensureChat();
    const W = cfg.workspace, rd = (p) => fs.readFileSync(path.join(W, p), 'utf8');
    const reset = () => { for (let i = 0; i < 4; i++) fs.writeFileSync(path.join(W, 'src', `mod_${i}.py`), `# mod ${i}\nprint(${i})\n`); };
    const where = () => win.evaluate(() => { const a = document.activeElement; const g = document.querySelector('.editor-group-container.active'); return { el: a ? (a.tagName + '.' + String(a.className).split(' ')[0]) : '', grp: g ? (g.querySelector('.tab.active .label-name') || {}).textContent : '' }; });
    const chatVal = () => f.evaluate(() => [document.getElementById('prompt-input').value.length, document.hasFocus()]);
    // 한 시행: 새 파일을 열고 ms 동안 타이핑하며 글자가 어디로 갔는지 추적
    async function trial(name, prompt, ms, ch) {
        reset(); const file = `t_${name}.txt`; fs.writeFileSync(path.join(W, file), '\n'); await sleep(500);
        let opened = false;
        for (let i = 0; i < 6 && !opened; i++) { await win.keyboard.press('Escape'); await quickOpen(file); await sleep(900); const w = await where(); opened = w.grp === file && /native-edit-context/.test(w.el); }
        if (!opened) { info(`trial ${name}`, { invalid: true, w: await where() }); return null; }
        const n0 = (await snap(f)).ends.length;
        if (prompt) await domSend(f, prompt);
        let typed = 0; const t0 = Date.now(); const tl = []; let last = '';
        while (Date.now() - t0 < ms) {
            await win.keyboard.type(ch); typed++;
            const w = await where(); const s = `${w.el}|${w.grp}`;
            if (s !== last) { tl.push(`${((Date.now() - t0) / 1000).toFixed(1)}s #${typed} ${s}`); last = s; }
            await sleep(100);
        }
        const cv = await chatVal();
        await f.fill('#prompt-input', '');
        for (let i = 0; i < 6; i++) { await win.keyboard.press('Escape'); await quickOpen(file); await sleep(700); const w = await where(); if (w.grp === file && /native-edit-context/.test(w.el)) break; } await win.keyboard.press(`${MOD}+S`); await sleep(800);
        const inFile = rd(file).split(ch).length - 1;
        const mods = [0, 1, 2].map((i) => rd(`src/mod_${i}.py`)).join('').split(ch).length - 1;
        info(`trial ${name}`, { typed, inFile, inChat: cv[0], inMods: mods, lost: typed - inFile - cv[0] - mods, ends: (await snap(f)).ends.length - n0, tl });
        return { typed, inFile, inChat: cv[0], mods };
    }
    const reps = cfg.reps || 4;
    const agg = {};
    for (let k = 0; k < reps; k++) {
        for (const [name, prompt, ms] of [
            ['control', '', 8000],
            ['editOnly', `E${k} [[T tools=2 tool=edit id=Q wait=2 chunks=60 delay=0.5]]`, 9000],   // 턴이 끝나기 전에 관찰을 마친다
            ['endOnly', `R${k} [[T tools=1 tool=read id=Q wait=3 chunks=3 delay=0.3]]`, 8000],
        ]) {
            await section(`D-${name}-${k}`, async () => {
                const r = await trial(`${name}${k}`, prompt, ms, 'q');
                if (r) (agg[name] = agg[name] || []).push(r);
                await waitFor(async () => !(await snap(f)).running, 90000, 'idle');
                for (const t of (await tabs()).filter((x) => /^(mod_\d\.py|t_.*\.txt)$/.test(x.label)).map((x) => x.label)) await closeTab(t);
                await f.fill('#prompt-input', '');
            });
        }
    }
    for (const [n, rs] of Object.entries(agg)) check(`D ${n} — 타이핑이 전부 사용자의 파일에 들어간다 (${rs.length}회)`, rs.every((r) => r.inFile === r.typed), JSON.stringify(rs.map((r) => `${r.inFile}/${r.typed} chat=${r.inChat} mods=${r.mods}`)));
}

async function closedChatSection() {
    const W = cfg.workspace, P = (p) => path.join(W, p), rd = (p) => { try { return fs.readFileSync(P(p), 'utf8'); } catch (e) { return null; } };
    const wr = (p, t) => fs.writeFileSync(P(p), t);
    const reset = () => { for (let i = 0; i < 4; i++) wr(`src/mod_${i}.py`, `# mod ${i}\nprint(${i})\n`); };
    const lastCard = (fr, act, re) => fr.evaluate(([a, r]) => {
        const cs = Array.from(document.querySelectorAll('.modified-file-card')).filter((c) => new RegExp(r).test(c.querySelector('.path').title));
        const c = cs[cs.length - 1]; if (!c) return 'no-card';
        const b = c.querySelector(a); if (!b) return 'no-button'; if (b.disabled) return 'disabled';
        b.click(); return b.textContent;
    }, [act, re]);
    const toasts = () => win.evaluate(() => Array.from(document.querySelectorAll('.notification-list-item-message')).map((e) => e.textContent.trim()));
    const turn = async (fr, text, ms) => { const n = (await snap(fr)).ends.length; await domSend(fr, text); return turnDone(fr, n, ms || 60000); };
    reset();

    for (let k = 0; k < (cfg.reps || 3); k++) await section('B7-' + k, async () => {
        reset(); wr('note7.txt', '\n'); await sleep(800);
        if (!(await chatFrames()).length) { await runCommand('DeepAssist: Open Chat in Editor'); await sleep(1500); }
        const fr = (await chatFrames())[0]; await ready(fr);
        const atNote = () => win.evaluate(() => (document.querySelector('.tab.active .label-name') || {}).textContent === 'note7.txt'
            && /native-edit-context|inputarea/.test(String(document.activeElement.className)));
        for (let i = 0; i < 6 && !(await atNote()); i++) { await win.keyboard.press('Escape'); await quickOpen('note7.txt'); await sleep(700); }
        await domSend(fr, `B7${k} [[T tools=3 tool=edit id=K${k} wait=4 chunks=3 delay=0.2]]`);
        await sleep(300);
        for (const t of (await tabs()).filter((x) => !/\.(py|txt)$/.test(x.label)).map((x) => x.label)) await closeTab(t.slice(0, 6)).catch(() => {});
        await win.locator('.monaco-editor .view-lines').first().click();
        if (!(await atNote())) throw new Error('시작 조건 불충족 — note7.txt에 포커스가 없다(무효 시행)');
        let typed = 0; const t0 = Date.now(); const tl = []; let last = '';
        while (Date.now() - t0 < 16000) {
            await win.keyboard.type('z'); typed++;
            const s = await win.evaluate(() => (document.querySelector('.tab.active .label-name') || {}).textContent + '|' + document.activeElement.tagName + '.' + String(document.activeElement.className).slice(0, 20));
            if (s !== last) { tl.push(`${((Date.now() - t0) / 1000).toFixed(1)}s #${typed} ${s}`); last = s; }
            await sleep(100);
        }
        const tb = await win.evaluate(() => Array.from(document.querySelectorAll('.tab')).map((e) => [e.textContent.trim(), e.classList.contains('dirty')]));
        await shot('B7-after-' + k);
        await runExact('File: Save All Files'); await sleep(2000);
        const cnt = (t) => (t || '').split('z').length - 1;
        const note = cnt(rd('note7.txt')), mods = [0, 1, 2].map((i) => rd(`src/mod_${i}.py`));
        info('B7 trial', { typed, note, mods, tl, tb });
        check('B7 채팅 탭을 닫아 둔 채 타이핑 — 글자가 에이전트가 고친 파일로 들어가지 않는다 #' + k, note === typed && mods.every((m) => cnt(m) === 0), JSON.stringify({ typed, note, inMods: mods.map(cnt) }));
        for (const t of (await tabs()).map((x) => x.label)) await closeTab(t).catch(() => {});
        await sleep(6000);
    });
}

/** 앞 구간의 대화 · 파일이 되돌리기 판정에 섞이지 않게 — 원본 파일로 되돌리고 새 대화에서 시작한다. */
async function freshStart() {
    for (let i = 0; i < 4; i++) fs.writeFileSync(path.join(cfg.workspace, 'src', `mod_${i}.py`), `# mod ${i}\nprint(${i})\n`);
    const f = await ensureChat();
    await waitFor(async () => !(await snap(f)).running, 90000, '유휴');
    await f.click('#reset-chat-btn');
    await sleep(2000);
    await ready(f);
    await waitFor(async () => (await snap(f)).users.length === 0, 15000, '빈 대화');
    return f;
}

async function revertSection() {
    let f = await freshStart();
    const W = cfg.workspace, P = (p) => path.join(W, p), rd = (p) => { try { return fs.readFileSync(P(p), 'utf8'); } catch (e) { return null; } }, wr = (p, t) => fs.writeFileSync(P(p), t);
    const turn = async (fr, text, ms) => { const n = (await snap(fr)).ends.length; await domSend(fr, text); const s = await turnDone(fr, n, ms || 60000); await sleep(600); return s; };
    const press = (fr, act, re) => fr.evaluate(([a, r]) => { const cs = Array.from(document.querySelectorAll('.modified-file-card')).filter((c) => new RegExp(r).test(c.querySelector('.path').title)); const c = cs[cs.length - 1]; if (!c) return 'no-card'; const b = c.querySelector(a); if (!b || b.disabled) return 'off:' + (b && b.title); b.click(); return b.textContent; }, [act, re]);
    const dialog = () => win.evaluate(() => { const d = document.querySelector('.monaco-dialog-box'); return d ? { text: d.innerText, btns: Array.from(d.querySelectorAll('.monaco-button, .monaco-text-button')).map((b) => b.textContent.trim()) } : null; });
    const answer = async (label) => { await win.locator('.monaco-dialog-box .monaco-button', { hasText: label }).first().click(); await sleep(1500); };
    const cancel = async () => { await win.keyboard.press('Escape'); await sleep(800); };
    await section('R1', async () => {
        await turn(f, 'R1a [[T tools=1 tool=edit id=T1]]'); wr('src/mod_0.py', rd('src/mod_0.py') + '# 사용자 줄\n'); await sleep(1500);
        check('R1 고친 파일을 자동으로 열지 않는다', !(await tabs()).some((t) => /mod_0/.test(t.label)), JSON.stringify(await tabs()));
        await turn(f, 'R1b [[T tools=1 tool=edit id=T2]]'); const v3 = rd('src/mod_0.py');
        await press(f, '.btn-revert', 'mod_0'); await sleep(1500);
        check('R1 둘째 카드 — 그 턴만 되돌리고 묻지 않는다', rd('src/mod_0.py') === '# mod 0\nprint(0)  # T1\n# 사용자 줄\n' && !(await dialog()), JSON.stringify([rd('src/mod_0.py'), await dialog()]));
        const st = await f.evaluate(() => Array.from(document.querySelectorAll('.modified-file-card')).map((c) => c.classList.contains('reverted')));
        check('R1 그 턴의 카드만 되돌림 표시', JSON.stringify(st) === '[false,true]', JSON.stringify(st)); await shot('R1-reverted');
        wr('src/mod_0.py', rd('src/mod_0.py') + '# 되돌린 뒤 새 줄\n'); await sleep(1500);
        await press(f, '.btn-revert', 'mod_0'); await sleep(1200);
        const d = await dialog(); await shot('R1-dialog');
        check('R1 되돌리기 취소가 그 뒤의 변경을 덮기 전에 묻는다', !!d && /되돌린 뒤 내용이 바뀌었습니다/.test(d.text) && d.btns.some((b) => b === '차이 보기'), JSON.stringify(d));
        await cancel();
        check('R1 취소하면 파일 그대로', /되돌린 뒤 새 줄/.test(rd('src/mod_0.py')), JSON.stringify(rd('src/mod_0.py')));
        await press(f, '.btn-revert', 'mod_0'); await sleep(1000); await answer('차이 보기'); await sleep(1500); await shot('R1-diff');
        const tb = await win.evaluate(() => Array.from(document.querySelectorAll('.tab')).map((e) => [e.textContent.trim(), e.classList.contains('dirty')]));
        check('R1 차이 보기 — 비교 탭이 열리고 저장 안 된 문서가 남지 않는다', tb.some((t) => /다시 적용한 뒤/.test(t[0])) && !tb.some((t) => t[1]), JSON.stringify(tb));
        const dv = await win.evaluate(() => Array.from(document.querySelectorAll('.monaco-diff-editor .view-line')).map((e) => e.textContent.replace(/ /g, ' ')));
        info('R1 diff', { dv });
        check('R1 비교 화면에 실제 내용이 보인다', dv.some((l) => /되돌린 뒤 새 줄/.test(l)) && dv.some((l) => /T2/.test(l)), JSON.stringify(dv.slice(0, 8)));
        await clickTab('R1a'); await press(f, '.btn-revert', 'mod_0'); await sleep(1000); await answer('그래도 다시 적용');
        check('R1 강행하면 다시 적용된다', rd('src/mod_0.py') === v3, JSON.stringify(rd('src/mod_0.py')));
    });
    await section('R2', async () => {
        wr('src/mod_0.py', '# mod 0\nprint(0)\n'); await sleep(1200); await turn(f, 'R2a [[T tools=1 tool=edit id=C1]]');
        await f.click('#reset-chat-btn'); await sleep(2000); await ready(f); await turn(f, 'R2b [[T tools=1 tool=edit id=C2]]');
        await press(f, '.btn-revert', 'mod_0'); await sleep(1500);
        check('R2 새 대화의 되돌리기 — 이전 대화의 수정은 남는다', rd('src/mod_0.py') === '# mod 0\nprint(0)  # C1\n', JSON.stringify(rd('src/mod_0.py')));
    });
    let a, b;
    await section('R3', async () => {
        wr('src/mod_0.py', '# mod 0\nprint(0)\n'); await sleep(1200);
        let k = await chatFrames(); await f.click('#new-tab-btn'); a = await newFrame(k); await ready(a);
        k = await chatFrames(); await a.click('#new-tab-btn'); b = await newFrame(k); await ready(b);
        await turn(a, 'R3A [[T tools=1 tool=edit id=TA]]'); await turn(b, 'R3B [[T tools=1 tool=edit id=TB]]');
        const v = rd('src/mod_0.py'); await clickTab('R3A'); await press(a, '.btn-revert', 'mod_0'); await sleep(1200);
        const d = await dialog(); await cancel();
        check('R3 다른 탭이 고친 파일은 묻고, 취소하면 그대로', !!d && rd('src/mod_0.py') === v, JSON.stringify([d, rd('src/mod_0.py')]));
    });
    await section('R4', async () => {
        wr('src/approval_EMPTY_0.txt', ''); await sleep(800); await clickTab('R3B'); await turn(b, 'R4 [[T tools=1 tool=write id=EMPTY]]');
        await press(b, '.btn-revert', 'approval_EMPTY'); await sleep(1200);
        check('R4 원래 있던 빈 파일은 빈 파일로', rd('src/approval_EMPTY_0.txt') === '', JSON.stringify(rd('src/approval_EMPTY_0.txt')));
        await turn(b, 'R4b [[T tools=1 tool=write id=FRESH]]'); await press(b, '.btn-revert', 'approval_FRESH'); await sleep(1200);
        check('R4 새로 만든 파일은 지운다', rd('src/approval_FRESH_0.txt') === null, JSON.stringify(rd('src/approval_FRESH_0.txt')));
        await press(b, '.btn-revert', 'approval_FRESH'); await sleep(1200);
        check('R4 되돌리기 취소로 되살아난다', rd('src/approval_FRESH_0.txt') === 'written by FRESH\n', JSON.stringify(rd('src/approval_FRESH_0.txt')));
    });
    await section('R5', async () => {
        wr('src/mod_0.py', '# mod 0\nprint(0)\n'); await sleep(1000); await turn(b, 'R5 [[T tools=1 tool=edit id=DD]]');
        await press(b, '[data-action="open"]', 'mod_0'); await sleep(1500);
        const tb = await tabs(); check('R5 카드의 "열기"가 파일을 연다', tb.some((t) => t.label === 'mod_0.py' && t.active), JSON.stringify(tb));
        await win.locator('.monaco-editor .view-line', { hasText: 'mod 0' }).first().click(); await win.keyboard.press('End'); await win.keyboard.type(' UNSAVED'); await sleep(500);
        await clickTab('R3B'); await press(b, '.btn-revert', 'mod_0'); await sleep(1200);
        const d = await dialog(); check('R5 저장하지 않은 편집이 있으면 묻는다', !!d && /저장하지 않은 편집/.test(d.text), JSON.stringify(d));
        await answer('그래도 되돌리기');
        check('R5 강행 — 디스크와 편집기가 모두 그 턴 전으로', rd('src/mod_0.py') === '# mod 0\nprint(0)\n', JSON.stringify(rd('src/mod_0.py')));
        const dirty = await win.evaluate(() => Array.from(document.querySelectorAll('.tab.dirty')).map((e) => e.textContent)); check('R5 저장 안 된 표시가 남지 않는다', dirty.length === 0, JSON.stringify(dirty));
        await press(b, '.btn-revert', 'mod_0'); await sleep(1200);
        check('R5 되돌리기 취소로 저장하지 않았던 편집까지 되찾는다', /UNSAVED/.test(rd('src/mod_0.py')) && /DD/.test(rd('src/mod_0.py')), JSON.stringify([rd('src/mod_0.py'), await dialog()]));
        if (await dialog()) await cancel();
    });
    await section('R6', async () => {
        const p = await b.evaluate(() => { const c = document.querySelectorAll('.modified-file-card'); const e = c[c.length - 1].querySelector('.path-name'); return { t: e.textContent, w: e.clientWidth, full: e.scrollWidth }; });
        check('R6 카드에 파일 이름이 온전히 보인다', p.t === 'mod_0.py' && p.full <= p.w + 1, JSON.stringify(p)); 
        const rows = await b.evaluate(() => Array.from(document.querySelectorAll('.modified-file-row')).map((x) => {
            const R = (e) => e.getBoundingClientRect(), mid = (r) => (r.top + r.bottom) / 2;
            return { line: Math.abs(mid(R(x.querySelector('.icon'))) - mid(R(x.querySelector('.path')))) < 8, btn: Math.max(...Array.from(x.querySelectorAll('button')).map((e) => R(e).height)) };
        }));
        check('R6 아이콘과 이름은 한 줄, 버튼 글자는 꺾이지 않는다', rows.length > 0 && rows.every((x) => x.line && x.btn < 30), JSON.stringify(rows));
        await shot('R6-card');
        for (const t of (await tabs()).filter((x) => /\.py$/.test(x.label) || /↔/.test(x.label)).map((x) => x.label)) await closeTab(t);
        await clickTab('R3B'); await runExact('View: Move Editor into Right Group'); await sleep(1200);
        const l0 = await layout(); await clickTab('R3A'); await turn(a, 'R6 [[T tools=1 tool=edit id=E6]]');
        await press(a, '[data-action="open"]', 'mod_0'); await sleep(1800);
        const l = await layout(); const ed = await win.evaluate(() => Array.from(document.querySelectorAll('.editor-group-container')).map((g) => (g.querySelector('.tab.active .label-name') || {}).textContent));
        const cut = await a.evaluate(() => Array.from(document.querySelectorAll('.modified-file-row')).map((x) => Math.round(Math.max(...Array.from(x.querySelectorAll('button')).map((e) => e.getBoundingClientRect().height)))));
        check('R6 세 그룹으로 좁아져도 버튼 글자가 꺾이지 않는다', cut.length > 0 && cut.every((x) => x < 30), JSON.stringify(cut));
        check('R6 모든 그룹이 채팅일 때 "열기"는 새 그룹에 연다 — 채팅을 덮지 않는다', l0.every((g) => g.tabs.some((t) => /R\d|새 대화/.test(t))) && l.length === l0.length + 1 && ed.filter((x) => x === 'mod_0.py').length === 1, JSON.stringify({ before: l0.map((g) => g.tabs), after: l.map((g) => g.tabs), ed }));
        await shot('R6-layout');
    });
    await section('R7', async () => {
        for (let i = 0; i < 2; i++) wr(`src/mod_${i}.py`, `# mod ${i}\nprint(${i})\n`); await sleep(1000);
        const c0 = await a.evaluate(() => document.querySelectorAll('.modified-file-card').length);
        await domSend(a, 'R7 [[T tools=2 tool=edit id=CUT chunks=200 delay=0.5]]');
        await waitFor(async () => /CUT/.test(rd('src/mod_1.py') || ''), 30000, 'edit'); await sleep(1200);
        await ctl('stop_server'); await sleep(2500);
        const c1 = await a.evaluate(() => document.querySelectorAll('.modified-file-card').length);
        check('R7 끊겨서 중단된 턴의 수정 파일 카드 2개', c1 === c0 + 2, JSON.stringify([c0, c1])); await shot('R7-cut');
        const r = await press(a, '.btn-revert', 'mod_1'); await sleep(1500);
        check('R7 중단된 턴도 되돌릴 수 있다(서버가 없어도)', rd('src/mod_1.py') === '# mod 1\nprint(1)\n', JSON.stringify([r, rd('src/mod_1.py')]));
        await ctl('start_server'); for (const x of await chatFrames()) await x.evaluate(() => document.getElementById('connection-status').click()).catch(() => {});
        await ready(a, 60000); await sleep(3000); await waitFor(async () => !(await snap(a)).running, 90000, 'idle');
        const html = await a.evaluate(() => Array.from(document.querySelectorAll('.modified-file-card')).map((c) => [c.querySelector('.path-name').textContent, c.classList.contains('reverted')]));
        await runExact('Developer: Reload Window'); await sleep(6000);
        const fr = await frameWith('R3A', 60000); await ready(fr); await sleep(1000);
        const s = await fr.evaluate(() => Array.from(document.querySelectorAll('.modified-file-card')).map((c) => ({ n: c.querySelector('.path-name').textContent, rv: c.classList.contains('reverted'), off: c.querySelector('.btn-revert').disabled, t: c.querySelector('.btn-revert').title.slice(0, 20), open: !c.querySelector('[data-action="open"]').disabled })));
        check('R7 다시 로드 — 카드는 그대로, 되돌리기는 모두 비활성 + 이유', s.length >= html.length && s.every((x) => x.off && x.t && x.open), JSON.stringify({ html, s })); await shot('R7-reload');
    });
}

/** 1.4.1(글자색을 건드리지 않던 때)의 코드 대비 — 한 테마를 고치려다 다른 테마를 나쁘게 하지 않는지 본다(VSCode 1.143 내장 테마). */
const T3_BEFORE = { 'Default Dark Modern': 9.18, 'Default Light Modern': 10.55, 'Default High Contrast': 21, 'Default High Contrast Light': 1.12, 'Solarized Light': 6.63,
    'Solarized Dark': 9.23, Monokai: 9.13, Abyss: 10.55, 'Quiet Light': 6.58, 'Kimbie Dark': 9.81, Red: 10.17, 'Tomorrow Night Blue': 9.34 };

/** 읽기 · 입력 · 테마 · 강제 종료 — 사용자의 손과 눈에 닿는 것(2026-11-29에 찾은 일곱 가지). */
async function comfortSection() {
    let f = await freshStart();
    const send = async (fr, text, ms) => { const n = (await snap(fr)).ends.length; await domSend(fr, text); return turnDone(fr, n, ms || 90000); };
    await section('T1', async () => {
        await domSend(f, 'T1 [[T tools=0 id=T1 long=40 chunks=80 delay=0.15]]');
        await sleep(5000);
        const r = await f.evaluate(async () => {
            const c = document.getElementById('chat-messages'), w = (ms) => new Promise((x) => setTimeout(x, ms));
            const followed = c.scrollHeight - c.scrollTop - c.clientHeight < 30;
            c.scrollTop = 50; await w(60); const set = c.scrollTop; await w(1500);
            const j = document.getElementById('jump-latest'), R = (e) => e.getBoundingClientRect();
            const out = { followed, set, after: c.scrollTop, jump: !!j && !j.hidden && j.textContent };
            if (j && !j.hidden) {
                const b = R(j), m = R(c), x = document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2);
                out.seen = b.height > 0 && b.height < 30 && b.left >= m.left && b.right <= m.right && b.bottom <= m.bottom + 2 && x === j;
            }
            return out;
        });
        await shot('T1-button');
        Object.assign(r, await f.evaluate(async () => {
            const c = document.getElementById('chat-messages'), j = document.getElementById('jump-latest');
            if (!j || j.hidden) return {};
            j.click(); await new Promise((x) => setTimeout(x, 800));
            return { gapAfterJump: Math.round(c.scrollHeight - c.scrollTop - c.clientHeight) };
        }));
        await shot('T1-jump');
        check('T1 따라가다가, 위로 올리면 위치를 지키고 "↓ 새 내용"을 보인다', r.followed && r.set === 50 && Math.abs(r.after - r.set) < 5 && /새 내용/.test(r.jump || '') && r.seen, JSON.stringify(r));
        check('T1 버튼을 누르면 맨 아래로 가서 다시 따라간다', r.gapAfterJump !== undefined && r.gapAfterJump < 30, JSON.stringify(r));
        await waitFor(async () => !(await snap(f)).running, 90000, '유휴');
        // 실제 휠로도 같다(프로그램이 아니라 사용자의 입력)
        await domSend(f, 'T1b [[T tools=0 id=T1b long=40 chunks=80 delay=0.15]]');
        await sleep(4000);
        await f.hover('#chat-messages'); await win.mouse.wheel(0, -900); await sleep(400);
        const pos = () => f.evaluate(() => { const c = document.getElementById('chat-messages'); return { top: Math.round(c.scrollTop), gap: Math.round(c.scrollHeight - c.scrollTop - c.clientHeight) }; });
        const a = await pos(); await sleep(1500); const b = await pos();
        check('T1 실제 휠로 올려도 위치를 지킨다(전제 — 올라가 있고, 그동안 내용이 늘었다)', a.gap > 300 && b.gap > a.gap && Math.abs(a.top - b.top) < 5, JSON.stringify({ a, b }));
        await waitFor(async () => !(await snap(f)).running, 90000, '유휴');
    });
    await section('T2', async () => {
        const msg = '이 코드 봐줘:\n<div class="steer-seg">hello</div>\n#include <stdio.h>\nvector<int> v;\n[[T tools=0 id=T2]]';
        await send(f, msg);
        const d = await f.evaluate(() => { const a = document.querySelectorAll('.message.user .message-content'); const e = a[a.length - 1]; return { t: e.textContent, inner: e.querySelectorAll('.steer-seg').length }; });
        check('T2 내가 보낸 글의 <…>가 그대로 보이고 요소가 되지 않는다', ['<div class="steer-seg">hello</div>', '<stdio.h>', 'vector<int>'].every((x) => d.t.includes(x)) && d.inner === 0, JSON.stringify(d));
        await send(f, 'T2b [[T tools=0 id=T2b angle=1]]');
        const g = await f.evaluate(() => { const a = document.querySelectorAll('.agent-seg'); const e = a[a.length - 1]; return { t: e.textContent, br: e.querySelectorAll('br').length, img: e.querySelectorAll('img').length }; });
        check('T2 답변의 vector<int> · <T> · <map>이 백틱 없이도 보이고, 아는 HTML은 종전대로다', ['vector<int>', 'Map<String, List<Foo>>', '<T> 는', '#include <map>', 'H2O'].every((x) => g.t.includes(x))
            && !/<br>|<sub>|onerror/.test(g.t) && g.br > 0 && g.img === 0, JSON.stringify(g));
        await shot('T2-user');
    });
    await section('T4', async () => {
        const known = await chatFrames(); await f.click('#new-tab-btn'); const g = await newFrame(known); await ready(g);
        await g.fill('#prompt-input', 'T4-다른탭 [[T tools=0 id=T4]]'); await g.press('#prompt-input', 'Enter');
        await waitFor(async () => (await snap(g)).ends.length > 0, 60000, '끝');
        const v = await f.evaluate(() => { const ta = document.getElementById('prompt-input'); ta.value = ''; ta.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowUp', bubbles: true, cancelable: true })); const x = ta.value; ta.value = ''; ta.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true, cancelable: true })); return x; });
        check('T4 다른 탭에서 방금 보낸 지시가 이 탭의 ↑에 나온다', v.startsWith('T4-다른탭'), JSON.stringify(v));
        await closeTab('T4-다른탭'); await sleep(2500);
    });
    await section('T5', async () => {
        await win.keyboard.press(`${MOD}+Shift+P`); await win.waitForSelector('.quick-input-widget input', { state: 'visible' });
        await win.keyboard.type('DeepAssist: Switch App'); await sleep(1200);
        const rows = await win.evaluate(() => Array.from(document.querySelectorAll('.quick-input-list .monaco-list-row .label-name')).map((e) => e.textContent.trim()));
        await win.keyboard.press('Escape'); await sleep(400);
        check('T5 서버가 앱을 보내지 않으면 Switch App이 명령 팔레트에 없다', !rows.includes('DeepAssist: Switch App'), JSON.stringify(rows.slice(0, 6)));
    });
    await section('T3', async () => {
        await send(f, 'T3 [[T tools=1 tool=read id=T3 long=2]]');
        const sp = path.join(cfg.userData, 'User', 'settings.json');
        for (const th of ['Default Dark Modern', 'Default Light Modern', 'Default High Contrast', 'Default High Contrast Light', 'Solarized Light', 'Solarized Dark', 'Monokai', 'Abyss', 'Quiet Light', 'Kimbie Dark', 'Red', 'Tomorrow Night Blue']) {
            const j = JSON.parse(fs.readFileSync(sp, 'utf8')); j['workbench.colorTheme'] = th; fs.writeFileSync(sp, JSON.stringify(j)); await sleep(2200);
            const r = await f.evaluate(() => {
                const c = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
                const rgba = (x) => { c.clearRect(0, 0, 1, 1); c.fillStyle = '#000'; c.fillStyle = x; c.fillRect(0, 0, 1, 1); const d = c.getImageData(0, 0, 1, 1).data; return [d[0], d[1], d[2], d[3] / 255]; };
                const bgOf = (e) => { const st = []; for (let x = e; x; x = x.parentElement) st.push(rgba(getComputedStyle(x).backgroundColor)); let o = rgba(getComputedStyle(document.documentElement).getPropertyValue('--vscode-editor-background') || '#fff'); for (const q of st.reverse()) o = [0, 1, 2].map((i) => q[i] * q[3] + o[i] * (1 - q[3])); return o; };
                const L = (p) => p.slice(0, 3).map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }).reduce((a, v, i) => a + v * [0.2126, 0.7152, 0.0722][i], 0);
                const o = {};
                for (const sel of ['.agent-seg pre code', '.agent-seg li code', '#send-btn']) {
                    const e = document.querySelector(sel); if (!e) continue; let op = 1; for (let x = e; x; x = x.parentElement) op *= parseFloat(getComputedStyle(x).opacity);
                    const b = bgOf(e), q = rgba(getComputedStyle(e).color), al = q[3] * op, fg = [0, 1, 2].map((i) => q[i] * al + b[i] * (1 - al)), x = L(fg), y = L(b);
                    o[sel] = +((Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05)).toFixed(2);
                }
                return { o, theme: document.body.dataset.vscodeThemeId || document.body.className };
            });
            const before = T3_BEFORE[th] || 0, code = r.o['.agent-seg pre code'] || 0;
            check(`T3 ${th} — 코드 · 전송 버튼 대비 3:1 이상, 코드는 종전(${before})보다 나빠지지 않는다`, Object.keys(r.o).length === 3 && Object.values(r.o).every((v) => v >= 3) && code >= before - 0.3, JSON.stringify(r));
            if (/High Contrast Light|Solarized Light/.test(th)) await shot('T3-' + th.replace(/ /g, ''));
        }
        const j = JSON.parse(fs.readFileSync(sp, 'utf8')); delete j['workbench.colorTheme']; fs.writeFileSync(sp, JSON.stringify(j)); await sleep(1500);
    });
    await section('T7', async () => {
        await domSend(f, 'T7 강제종료 [[T tools=1 tool=read id=T7 chunks=80 delay=0.3]]'); await sleep(4000);
        process.kill(app.process().pid, 'SIGKILL'); await sleep(2500);
        try { execFileSync('pkill', ['-9', '-f', cfg.userData]); } catch (_) { /* 남은 것이 없다 */ }
        await sleep(2500);
        await launch(); await sleep(3000);
        f = await waitFor(async () => { for (const x of await chatFrames()) { const s = await snap(x).catch(() => null); if (s && s.users.length) return x; } return null; }, 60000, '되찾은 대화');
        await ready(f, 90000).catch(() => {});
        await sleep(2000);
        const s = await snap(f);
        check('T7 보낸 지 4초 만에 강제 종료해도 그 질문이 남고, 실행 중으로 멈춰 있지 않다', s.users.some((u) => u.includes('T7 강제종료')) && !s.running && s.ends.some((e) => /중단/.test(e)),
            JSON.stringify({ users: s.users.slice(-2), ends: s.ends.slice(-2), running: s.running, offer: s.offer }));
        await waitFor(async () => !(await snap(f)).running, 90000, '유휴');
        const t = await send(f, 'T7B 다음 [[T tools=0 id=T7B]]');
        check('T7 그 뒤 다음 턴이 정상이다', t.answers.some((x) => x.includes('T7B')), JSON.stringify(t.errors));
        await shot('T7');
    });
}

async function ensureChat() {
    let f = (await chatFrames())[0];
    if (!f) {
        await runCommand('DeepAssist: Open Chat in Editor');
        f = await waitFor(async () => (await chatFrames())[0] || null, 60000, '채팅 열기');
    }
    await ready(f);
    return f;
}

async function closeAllFiles() {
    for (const t of (await tabs()).filter((x) => /\.(py|txt)$/.test(x.label) || /↔/.test(x.label)).map((x) => x.label)) await closeTab(t).catch(() => {});
}

async function main() {
    await launch();
    await waitFor(async () => (await chatFrames())[0] || null, 60000, '채팅 자동 열기').catch(() => null);
    await ensureChat();
    if (want('D')) await typingSection();
    await closeAllFiles();
    if (want('B')) await closedChatSection();
    await closeAllFiles();
    if (want('R')) { await revertSection(); await closeAllFiles(); }
    if (want('T')) await comfortSection();
    await app.close().catch(() => {});
    out({ done: true });
}
main().catch((e) => { check('드라이버', false, e && e.stack); out({ done: true }); process.exit(1); });
