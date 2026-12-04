#!/usr/bin/env node
/*
 * 실제 VSCode를 Playwright(Electron)로 띄워 다중 대화 탭을 조작한다 — tools/harness/vscode_multi_tab_e2e.py가 부른다.
 * 설계 docs/design/multi-session-tabs.html §13 "실제 VSCode에서 확인할 것".
 *
 * 무엇이 실제인가: VSCode 앱 · 개발 중인 확장(extension.ts · SessionManager · ChatSession · ChatPanelProvider · ChatGroupLock) ·
 * 채팅 webview(실제 index.html · main.js · history.js) · VSCode의 탭 · 그룹 · 상태바 · 명령 팔레트 · Quick Open · 창 닫기와 다시 열기
 * (같은 user-data-dir · 같은 워크스페이스 — workspaceState와 복원된 webview 탭이 이어진다).
 * 흉내: LLM(가짜 Anthropic API). 부하 구간(V6)의 전송은 가려진 webview에도 보내야 하므로 DOM으로 보낸다(값 넣기 + 전송 버튼 클릭).
 *
 * 입력: argv[2] = JSON {playwright, code, ext, userData, extDir, workspace, shots, health, only}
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
        args: [`--extensionDevelopmentPath=${cfg.ext}`, `--user-data-dir=${cfg.userData}`, `--extensions-dir=${cfg.extDir}`,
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
    notice: document.getElementById('tab-notice').hidden ? '' : document.getElementById('tab-notice').textContent.trim(),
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

async function main() {
    await launch();
    let first;
    // ── V0 열기 ──
    await section('V0', async () => {
        first = await waitFor(async () => (await chatFrames())[0] || null, 30000, '첫 활성화 자동 열기').catch(() => null);
        if (!first) {
            await runCommand('DeepAssist: Open Chat in Editor');
            first = await waitFor(async () => (await chatFrames())[0] || null, 30000, '채팅 열기');
        }
        await ready(first);
        check('V0 채팅이 열리고 서버에 연결된다', true);
        check('V0 연결은 하나(세션 하나)', (await health()).sessions === 1, JSON.stringify(await health()));
        const h = await first.evaluate(() => ({ nt: !document.getElementById('new-tab-btn').hidden, hb: !document.getElementById('history-btn').hidden }));
        check('V0 헤더에 ＋ 새 탭 · 기록 버튼이 보인다', h.nt && h.hb, JSON.stringify(h));
        check('V0 상태바는 세션 하나일 때 종전 문구다', /DeepAssist/.test(await statusText()) && !/탭 \d/.test(await statusText()), await statusText());
    });
    if (!first) { await app.close(); return; }

    // ── V3 탭이 하나일 때 닫았다 연다 — v1.3처럼 같은 대화 ──
    if (want('V3')) await section('V3', async () => {
        await type(first, 'ONE 작업 [[T tools=1 id=ONE]]');
        const s1 = await turnDone(first, 0);
        check('V3 첫 턴 완료(도구 위임 포함)', s1.answers.some((a) => a.includes('완료 ONE')) && s1.errors.length === 0, JSON.stringify(s1.errors));
        check('V3 탭 제목이 대화 제목이 된다', (await tabs()).some((t) => t.label.startsWith('ONE 작업')), JSON.stringify(await tabs()));
        await closeTab('ONE 작업');
        await sleep(2500);
        check('V3 마지막 세션은 탭을 닫아도 연결을 유지한다', (await health()).sessions === 1, JSON.stringify(await health()));
        await runCommand('DeepAssist: Open Chat in Editor');
        first = await frameWith('ONE 작업');
        const s2 = await snap(first);
        check('V3 다시 열면 같은 대화가 그대로(한 번만 그려진다)', s2.users.length === 1 && s2.answers.some((a) => a.includes('완료 ONE')), JSON.stringify(s2.users));
        check('V3 다시 연 탭은 하나', (await tabs()).filter((t) => t.label.startsWith('ONE 작업')).length === 1, JSON.stringify(await tabs()));
    });

    // ── V1 탭 3개 동시 턴 · 한 탭 중지 ──
    // (한 탭의 끊김은 여기서 재지 않는다 — 연결된 동안 연결 상태 버튼은 무동작이고 밖에서 소켓 하나만 끊을 수단이 없다. `multi_tab_ui_e2e.py` U1이 잰다.)
    let fTwo, fThree;
    if (want('V1')) await section('V1', async () => {
        let known = await chatFrames();
        await first.click('#new-tab-btn');
        fTwo = await newFrame(known);
        await ready(fTwo);
        check('V1 ＋ 새 탭이 새 대화 탭을 연다(연결 둘)', (await health()).sessions === 2, JSON.stringify(await health()));
        await type(fTwo, 'TWO 작업 [[T tools=2 id=TWO chunks=60 delay=0.5]]');
        known = await chatFrames();
        await fTwo.click('#new-tab-btn');
        fThree = await newFrame(known);
        await ready(fThree);
        await type(fThree, 'THREE 작업 [[T tools=2 id=THREE chunks=60 delay=0.5]]');
        await clickTab('ONE 작업');
        const oneBefore = (await snap(first)).ends.length;
        await type(first, 'ONE 둘째 [[T tools=2 id=ONEB chunks=50 delay=0.5]]');
        await sleep(2500);
        const g = await tabs();
        const chatGroups = new Set(g.filter((t) => /작업|새 대화/.test(t.label)).map((t) => t.group));
        check('V1 새 탭은 채팅 탭이 있는 그룹에 열린다(M18)', chatGroups.size === 1, JSON.stringify(g));
        const st = await statusText();
        check('V1 상태바 합계 — 실행 중 3 · 탭 3', /실행 중 3 · 탭 3/.test(st), st);
        info('V1 load', await health());

        await clickTab('TWO 작업');
        await fTwo.click('#stop-btn');
        const sTwo = await turnDone(fTwo, 0, 30000);
        check('V1 중지한 탭은 중지로 끝난다', /중지/.test(sTwo.ends[sTwo.ends.length - 1] || ''), sTwo.ends.join(' / '));

        const mid = await snap(first);
        check('V1 다른 탭을 중지해도 이 탭은 실행 중 · 연결됨', mid.running && mid.connected && mid.errors.length === 0, JSON.stringify({ r: mid.running, c: mid.connected, e: mid.errors }));
        const sOne = await turnDone(first, oneBefore, 120000);
        check('V1 나머지 탭의 답변이 끝까지 온다', sOne.answers.some((a) => a.includes('완료 ONEB')) && sOne.errors.length === 0 && !sOne.ends.slice(oneBefore).some((e) => /중단|중지/.test(e)),
            JSON.stringify({ ends: sOne.ends, errors: sOne.errors }));
        check('V1 나머지 탭의 도구 카드가 돌고 있지 않다', sOne.spinning === 0, String(sOne.spinning));
        await waitFor(async () => !(await snap(fThree)).running, 120000, 'THREE 유휴').catch(() => {});
        await sleep(1000);
        const st2 = await statusText();
        check('V1 모두 끝나면 상태바는 유휴 — DeepAssist · 탭 3', /DeepAssist · 탭 3/.test(st2) && !/실행 중/.test(st2), st2);
    });

    // ── V2 실행 중인 탭을 닫는다 → 끝나면 기록으로 → 기록에서 다시 연다 ──
    if (want('V2') && fTwo) await section('V2', async () => {
        await clickTab('TWO 작업');
        const before = (await snap(fTwo)).ends.length;
        await type(fTwo, 'TWO 둘째 [[T tools=2 id=TWOB chunks=30 delay=0.5]]');
        await waitFor(async () => (await snap(fTwo)).running, 15000, 'TWO 실행 중');
        void before;
        await closeTab('TWO 작업');
        await sleep(500);
        const t1 = await tabs();
        check('V2 탭은 닫혔다', !t1.some((t) => t.label.startsWith('TWO 작업')), JSON.stringify(t1.map((t) => t.label)));
        const st = await statusText();
        const h1 = await health();
        check('V2 닫은 탭의 턴은 계속 돈다 — 상태바에 남는다(실행 중 1 · 탭 3)', /실행 중 1 · 탭 3/.test(st) && h1.sessions === 3 && h1.turns_active === 1, `${st} ${JSON.stringify(h1)}`);
        await waitFor(async () => (await health()).sessions === 2, 90000, '턴이 끝난 뒤 세션 종료');
        const m = metaByTitle('TWO 작업');
        check('V2 턴이 끝나면 대화를 기록에 보관하고 연결을 닫는다', !!m && m.state === 'closed' && m.closed_reason === 'archived' && m.completed_turn === m.turns_sent,
            JSON.stringify(m && { state: m.state, why: m.closed_reason, turns: m.turns_sent, completed: m.completed_turn, committed: m.committed_turn }));
        const sidBefore = m && m.main_session_id;
        await sleep(800);
        check('V2 상태바 — 탭 2', /탭 2/.test(await statusText()), await statusText());

        await clickTab('ONE 작업');
        await first.click('#history-btn');
        const rows = await waitFor(async () => {
            const r = await first.evaluate(() => Array.from(document.querySelectorAll('.hist-row')).map((x) => ({
                title: x.querySelector('.hist-title') ? x.querySelector('.hist-title').textContent : '',
                badges: Array.from(x.querySelectorAll('.hist-badge')).map((b) => b.textContent),
            })));
            return r.length >= 3 ? r : null;
        }, 15000, '기록 목록');
        const by = (p) => rows.find((r) => r.title.startsWith(p));
        check('V2 기록 패널 — 이 탭 · 열림 · 보관됨이 갈린다', by('ONE 작업') && by('ONE 작업').badges.includes('이 탭') && by('THREE 작업') && by('THREE 작업').badges.includes('열림')
            && by('TWO 작업') && by('TWO 작업').badges.length === 0, JSON.stringify(rows));
        await shot('V2-history');
        const known = await chatFrames();
        await first.locator('.hist-row', { hasText: 'TWO 작업' }).locator('.hist-main').click();
        const fTwo2 = await newFrame(known);
        await ready(fTwo2, 90000);
        const s = await snap(fTwo2);
        check('V2 기록에서 다시 열면 화면이 돌아온다(두 턴 모두)', s.users.some((u) => u.includes('TWO 작업')) && s.users.some((u) => u.includes('TWO 둘째')) && s.answers.some((a) => a.includes('완료 TWOB')),
            JSON.stringify(s.users));
        check('V2 다시 연 탭에 복원 실패 카드가 없다', s.errors.length === 0, JSON.stringify(s.errors));
        check('V2 다시 연 탭의 제목 · 세션 수', (await tabs()).some((t) => t.label.startsWith('TWO 작업')) && (await health()).sessions === 3, JSON.stringify(await health()));
        const b2 = s.ends.length;
        await type(fTwo2, 'TWO 셋째 [[T tools=1 id=TWOC]]');
        const s3 = await turnDone(fTwo2, b2);
        const m2 = metaByTitle('TWO 작업');
        check('V2 다시 연 대화에서 다음 턴이 돈다 — 같은 SDK 세션(맥락이 돌아왔다)', s3.answers.some((a) => a.includes('완료 TWOC')) && s3.errors.length === 0 && m2.main_session_id === sidBefore && m2.state === 'active',
            JSON.stringify({ errors: s3.errors, before: sidBefore, after: m2.main_session_id, state: m2.state }));
        fTwo = fTwo2;
    });

    // ── V5 채팅 그룹 잠금 — 채팅 탭이 남으면 잠긴 채, 마지막이 떠나면 풀린다(#18) ──
    if (want('V5') && fThree) await section('V5', async () => {
        await clickTab('ONE 작업');
        await first.click('#prompt-input');
        await sleep(800);
        await quickOpen('mod_0.py');
        let t = await tabs();
        const chatGroup = t.find((x) => x.label.startsWith('ONE 작업')).group;
        const f0 = t.find((x) => x.label === 'mod_0.py');
        info('V5 groups', { groups: await groupsInfo() });
        check('V5 채팅에 포커스를 두고 연 파일은 채팅 그룹에 들어오지 않는다(잠금)', !!f0 && f0.group !== chatGroup, JSON.stringify(t));

        await closeTab('THREE 작업');
        await sleep(1500);
        await clickTab('ONE 작업');
        await first.click('#prompt-input');
        await sleep(800);
        await quickOpen('mod_1.py');
        t = await tabs();
        const cg2 = t.find((x) => x.label.startsWith('ONE 작업')).group;
        const f1 = t.find((x) => x.label === 'mod_1.py');
        check('V5 채팅 탭 하나를 닫아도 그룹은 잠긴 채다', !!f1 && f1.group !== cg2, JSON.stringify(t));

        await clickTab('mod_1.py');
        await runCommand(f1.group < cg2 ? 'View: Move Editor into Next Group' : 'View: Move Editor into Previous Group');
        await sleep(1000);
        t = await tabs();
        const cg3 = t.find((x) => x.label.startsWith('ONE 작업')).group;
        check('V5 (준비) 파일 탭을 채팅 그룹으로 옮겼다', t.find((x) => x.label === 'mod_1.py').group === cg3, JSON.stringify(t));
        for (const label of t.filter((x) => x.group === cg3 && x.label !== 'mod_1.py').map((x) => x.label)) await closeTab(label.slice(0, 12));
        await sleep(3500);
        t = await tabs();
        check('V5 (준비) 채팅 탭을 모두 닫았다', !t.some((x) => /작업|새 대화/.test(x.label)), JSON.stringify(t));
        info('V5 groups after', { groups: await groupsInfo() });
        await clickTab('mod_1.py');
        await quickOpen('mod_2.py');
        t = await tabs();
        const g1 = t.find((x) => x.label === 'mod_1.py').group;
        const f2 = t.find((x) => x.label === 'mod_2.py');
        check('V5 마지막 채팅 탭이 떠나면 그룹이 풀린다 — 그 그룹에 파일이 다시 열린다', !!f2 && f2.group === g1, JSON.stringify(t));
        await runCommand('DeepAssist: Open Chat in Editor');
        await sleep(2500);
        info('V5 sessions', await health());
    });

    // ── V6 상한 10 · 탭 10개 동시 턴 ──
    if (want('V6')) await section('V6', async () => {
        let frames = await chatFrames();
        let visible = null;
        for (const f of frames) if ((await snap(f)).visible === 'visible') visible = f;
        visible = visible || frames[frames.length - 1];
        let guard = 0;
        while ((await health()).sessions < 10 && guard++ < 12) {
            const known = await chatFrames();
            await visible.evaluate(() => document.getElementById('new-tab-btn').click());
            const f = await newFrame(known);
            await ready(f);
            visible = f;
        }
        const h = await health();
        check('V6 대화 탭을 10개까지 연다', h.sessions === 10, JSON.stringify(h));
        const before = (await chatFrames()).length;
        await visible.evaluate(() => document.getElementById('new-tab-btn').click());
        await sleep(2000);
        const sN = await snap(visible);
        check('V6 11번째는 열지 않고 그 탭에 안내한다', /10개까지/.test(sN.notice) && (await chatFrames()).length === before && (await health()).sessions === 10, sN.notice);
        await shot('V6-cap');
        await visible.evaluate(() => document.getElementById('tab-notice-x').click());

        frames = await chatFrames();
        const live = [];
        for (const f of frames) { const s = await snap(f); if (s.connected) live.push({ f, ends: s.ends.length }); }
        info('V6 memory before', codeMemoryMb());
        const t0 = Date.now();
        await Promise.all(live.map(({ f }, i) => domSend(f, `LOAD${i} 부하 [[T tools=3 id=LOAD${i} chunks=20 delay=0.15]]`)));
        await sleep(1500);
        info('V6 load mid', { status: await statusText(), health: await health() });
        const results = await Promise.all(live.map(({ f, ends }) => turnDone(f, ends, 240000).catch((e) => ({ timeout: String(e) }))));
        const elapsed = Date.now() - t0;
        const bad = results.map((r, i) => ({ i, ok: !r.timeout && r.answers.some((a) => a.includes(`완료 LOAD${i}`)) && r.errors.length === 0 && r.connected, r }))
            .filter((x) => !x.ok);
        check(`V6 탭 ${live.length}개 동시 턴(도구 3회씩)이 모두 끝난다 — 끊김 · 오류 없음`, live.length === 10 && bad.length === 0,
            `${elapsed}ms · 실패 ${bad.length} ${JSON.stringify(bad.slice(0, 2)).slice(0, 300)}`);
        const hp = await health();
        check('V6 서버가 본 동시 턴 최고치 10', hp.turns_peak >= 10, JSON.stringify(hp));
        info('V6 memory after', { ...codeMemoryMb(), elapsed_ms: elapsed });
        const tKey = Date.now();
        await runCommand('View: Focus Active Editor Group');
        info('V6 명령 팔레트 왕복', { ms: Date.now() - tKey });
    });

    // ── V7 턴 도중 창을 닫는다(4초) → V4 다시 열면 탭 수 그대로 · 가려 둔 탭은 자기 대화 ──
    if (want('V4')) await section('V4', async () => {
        const before = (await tabs()).filter((t) => !/\.py$/.test(t.label)).map((t) => t.label);
        let longF = null;
        for (const f of await chatFrames()) { const s = await snap(f); if (s.visible === 'visible' && s.connected) longF = f; }
        if (!longF) throw new Error('보이는 채팅 탭이 없다');
        const pre = await snap(longF);
        await type(longF, 'LONG 재시작 [[T tools=1 id=LONG chunks=120 delay=1]]');
        await waitFor(async () => (await snap(longF)).answers.length > pre.answers.length, 30000, 'LONG 답변 시작');
        await sleep(1500);
        const sessionsBefore = (await health()).sessions;
        const t0 = Date.now();
        await app.close();
        const closeMs = Date.now() - t0;
        check('V7 턴 도중 창을 닫아도 곧 끝난다(확장 종료 예산 4초 + VSCode 종료)', closeMs < 12000, `${closeMs}ms`);
        info('V7 close', { ms: closeMs, sessionsBefore, tabsBefore: before });
        await waitFor(async () => (await health()).sessions === 0, 20000, '서버 연결 0').catch(() => {});
        check('V7 창을 닫으면 서버 연결이 모두 끊긴다', (await health()).sessions === 0, JSON.stringify(await health()));

        await launch();
        await sleep(9000);
        const after = (await tabs()).filter((t) => !/\.py$/.test(t.label)).map((t) => t.label);
        check('V4 다시 열어도 채팅 탭 수 · 제목이 그대로다(#20)', JSON.stringify([...after].sort()) === JSON.stringify([...before].sort()), `전 ${JSON.stringify(before)} / 후 ${JSON.stringify(after)}`);
        const h0 = await health();
        check('V4 기동 때 전부 연결하지 않는다 — 제어 세션과 보이는 탭만(M15)', h0.sessions >= 1 && h0.sessions <= 2, JSON.stringify(h0));
        const frames0 = (await chatFrames()).length;
        info('V4 after restart', { frames: frames0, health: h0, tabs: after });

        const longTab = after.find((l) => l.startsWith('LONG') || l.startsWith('새 대화')) || after[0];
        const fLong = await frameWith('LONG 재시작', 30000).catch(() => null);
        if (fLong) {
            await ready(fLong, 90000);
            const s = await snap(fLong);
            check('V7 다시 열면 닫을 때 돌던 턴의 화면 사본이 있고 중단으로 닫혀 있다', s.users.some((u) => u.includes('LONG 재시작')) && s.ends.some((e) => /중단/.test(e)) && !s.running,
                JSON.stringify({ ends: s.ends.slice(-2), answers: s.answers.length }));
            const partial = s.errors.length === 1 && /context_partial_restore/.test(s.errors[0]);
            check('V7 재시작으로 끊긴 턴은 자동으로 이어가지 않는다(M5) — 제안 또는 "마지막 턴은 복원되지 않았다" 안내만', s.users.filter((u) => /이어서 진행/.test(u)).length === 0
                && (s.offer ? s.errors.length === 0 : partial), JSON.stringify({ offer: s.offer, errors: s.errors, users: s.users.slice(-2) }));
        } else {
            check('V7 다시 열면 닫을 때 돌던 턴의 화면 사본이 있다', false, `보이는 탭 ${longTab} — LONG 프레임을 찾지 못했다`);
        }

        const hidden = after.filter((l) => /^LOAD\d/.test(l)).slice(0, 3);
        for (const label of hidden) {
            await clickTab(label.slice(0, 6));
            const f = await frameWith(label.split(' ')[0] + ' 부하', 30000).catch(() => null);
            if (!f) { check(`V4 가려 둔 탭 "${label}"을 누르면 자기 대화가 뜬다`, false, '프레임 없음'); continue; }
            await ready(f, 90000);
            const s = await snap(f);
            const own = s.users.every((u) => u.startsWith(label.split(' ')[0]) || !/^LOAD\d/.test(u));
            check(`V4 가려 둔 탭 "${label.slice(0, 10)}"을 누르면 자기 대화가 뜬다`, own && s.users.some((u) => u.startsWith(label.split(' ')[0])) && s.errors.length === 0 && s.visible === 'visible',
                JSON.stringify({ users: s.users, errors: s.errors }));
        }
        const after2 = (await tabs()).filter((t) => !/\.py$/.test(t.label)).map((t) => t.label);
        check('V4 탭을 눌러도 탭 수가 늘지 않는다', after2.length === before.length, JSON.stringify(after2));
        const h1 = await health();
        check('V4 누른 탭만 연결된다(휴면은 그대로)', h1.sessions >= 1 + hidden.length && h1.sessions <= 2 + hidden.length, JSON.stringify(h1));
        if (hidden.length) {
            const f = await frameWith(hidden[0].split(' ')[0] + ' 부하');
            const b = (await snap(f)).ends.length;
            await clickTab(hidden[0].slice(0, 6));
            await type(f, 'AFTER 재시작 뒤 [[T tools=1 id=AFTER]]');
            const s = await turnDone(f, b);
            check('V4 재시작 뒤 그 탭에서 다음 턴이 돈다(복원 실패 없음)', s.answers.some((a) => a.includes('완료 AFTER')) && s.errors.length === 0, JSON.stringify(s.errors));
        }
    });

    // ── V8 감시 — "닫은 편집기 다시 열기"(Ctrl+Shift+T)가 닫은 채팅 탭을 되살리는가. 요청할 때만(--only V8): 다른 시나리오의 탭 수를 바꾼다 ──
    // VSCode 1.148은 되살리지 않는다(파일 탭은 되살린다 — 대조). 되살리기 시작하면 끝내는 절차 중 · 끝난 뒤의 세션 키로 복원 탭이 오므로
    // (`SessionManager.reopenEnding` · 끝난 세션 키는 지금 "모르는 키 → 탭을 닫는다") 이 감시가 실패해 알린다(2026-11-28).
    if (only.has('V8')) await section('V8', async () => {
        const reopenClosed = async () => {
            await win.locator('.monaco-workbench .part.sidebar').first().click({ position: { x: 40, y: 300 } }).catch(() => {});
            await win.keyboard.press(`${MOD}+Shift+T`);
            await sleep(3000);
        };
        await quickOpen('mod_0.py');
        await win.locator('.tabs-container .tab', { hasText: 'mod_0.py' }).first().click({ button: 'middle' });
        await sleep(800);
        const noFile = !(await tabs()).some((t) => t.label === 'mod_0.py');
        await reopenClosed();
        const fileBack = (await tabs()).some((t) => t.label === 'mod_0.py');
        check('V8 (대조) 같은 단축키로 닫은 파일 탭은 다시 열린다', noFile && fileBack, JSON.stringify((await tabs()).map((t) => t.label)));
        if (fileBack) {
            await win.locator('.tabs-container .tab', { hasText: 'mod_0.py' }).first().click({ button: 'middle' });
            await sleep(800);
        }
        let known = await chatFrames();
        await first.click('#new-tab-btn');
        const f8 = await newFrame(known);
        await ready(f8);
        await type(f8, 'EIGHT 작업 [[T tools=1 id=EIGHT]]');
        await turnDone(f8, 0);
        await closeTab('EIGHT 작업');
        await waitFor(async () => (await health()).sessions === 1, 30000, '닫은 탭의 대화를 끝낸다');
        const m = metaByTitle('EIGHT 작업');
        check('V8 (준비) 닫은 탭의 대화는 기록에 보관됐다', !!m && m.state === 'closed', JSON.stringify(m && { state: m.state, why: m.closed_reason }));
        await reopenClosed();
        await shot('V8-reopen');
        const back = await frameWith('EIGHT 작업', 5000).catch(() => null);
        const t8 = (await tabs()).map((t) => t.label);
        const h8 = await health();
        info('V8 reopen', { tabs: t8, health: h8 });
        check('V8 닫은 채팅 탭은 "닫은 편집기 다시 열기"로 돌아오지 않는다(VSCode 1.148 실측 — 다시 열기 기록에 webview 탭이 없다) · 세션 그대로',
            !back && !t8.some((l) => l.startsWith('EIGHT 작업')) && h8.sessions === 1, JSON.stringify({ tabs: t8, health: h8 }));
        const n0 = h8.sessions;
        known = await chatFrames();
        await first.click('#new-tab-btn');
        await newFrame(known);
        await sleep(1500);
        const beforeEmpty = (await tabs()).map((t) => t.label);
        await win.locator('.tabs-container .tab', { hasText: '새 대화' }).last().click({ button: 'middle' });
        await waitFor(async () => (await health()).sessions === n0, 30000, '빈 탭을 끝낸다');
        await reopenClosed();
        const t9 = (await tabs()).map((t) => t.label);
        const h9 = await health();
        info('V8 reopen empty', { before: beforeEmpty, tabs: t9, health: h9 });
        check('V8 빈 채팅 탭도 돌아오지 않는다 · 남은 탭과 세션은 그대로',
            t9.filter((l) => l.startsWith('새 대화')).length === beforeEmpty.filter((l) => l.startsWith('새 대화')).length - 1 && h9.sessions === n0, JSON.stringify({ before: beforeEmpty, tabs: t9, health: h9 }));
    });

    // ── V9 §05 "재연결이 멈춘 분리 세션도 끝낸다" — 🔄(보관) 뒤 서버에 다시 붙지 못하면 전환 표시가 남는다. 요청할 때만(--only V9): 서버를 내린다 ──
    if (only.has('V9')) await section('V9', async () => {
        const known = await chatFrames();
        await first.click('#new-tab-btn');
        const f9 = await newFrame(known);
        await ready(f9);
        await type(f9, 'NINE 작업 [[T tools=1 id=NINE]]');
        await turnDone(f9, 0);
        check('V9 (준비) 탭 둘 · 연결 둘', /탭 2/.test(await statusText()) && (await health()).sessions === 2, await statusText());
        await ctl('stop_server');
        await waitFor(async () => !(await snap(f9)).connected, 30000, 'NINE 탭 끊김');
        await clickTab('NINE 작업');
        await f9.click('#reset-chat-btn');
        await sleep(12000);
        info('V9 halted', { status: await statusText(), nine: (await snap(f9)).status });
        const before = (await tabs()).map((t) => t.label);
        await win.locator('.tabs-container .tab', { hasText: '새 대화' }).last().click({ button: 'middle' });
        const ended = await waitFor(async () => (!/탭 \d/.test(await statusText()) ? true : null), 20000, '세션 수 1').catch(() => false);
        info('V9 after close', { before, tabs: (await tabs()).map((t) => t.label), status: await statusText() });
        check('V9 🔄 뒤 재연결이 멈춘 탭을 닫으면 그 세션을 끝낸다(전환 표시가 남아도 · 상태바 "탭 2" → 없음)', ended, await statusText());
        await shot('V9-ended');
        await ctl('start_server');
        await first.click('#connection-status').catch(() => {});
        await ready(first, 60000);
        const b = (await snap(first)).ends.length;
        await type(first, 'AFTER 서버 재기동 [[T tools=1 id=V9AFTER]]');
        const s = await turnDone(first, b);
        check('V9 남은 탭은 서버가 돌아오면 다시 붙어 턴이 돈다', s.answers.some((a) => a.includes('완료 V9AFTER')) && s.errors.length === 0, JSON.stringify(s.errors));
    });

    // ── V10 기록 한도 · 보관 표시(ADR-0018) — 하네스가 한도를 2로 낮춰 띄운다. 요청할 때만(--only V10) ──
    if (only.has('V10')) await section('V10', async () => {
        /** 기록 패널의 행 — 패널은 열 때 옛 목록을 먼저 그리고 새 목록을 요청한다. `want`가 맞을 때까지 기다린다(없으면 첫 목록). */
        const histRows = async (f, want = () => true, what = '기록 목록') => {
            await f.evaluate(() => { const p = document.getElementById('history-panel'); if (p.hidden) document.getElementById('history-btn').click(); });
            return waitFor(async () => {
                const r = await f.evaluate(() => ({
                    rows: Array.from(document.querySelectorAll('.hist-row')).map((x) => ({
                        title: x.querySelector('.hist-title') ? x.querySelector('.hist-title').textContent : '',
                        kept: x.querySelector('.hist-keep') ? x.querySelector('.hist-keep').getAttribute('aria-pressed') === 'true' : null,
                        badges: Array.from(x.querySelectorAll('.hist-badge')).map((b) => b.textContent),
                    })),
                    limit: (() => { const l = document.querySelector('.hist-limit'); return l && !l.hidden ? l.textContent : ''; })(),
                    loaded: !document.querySelector('.hist-empty') || !/불러오는/.test(document.querySelector('.hist-empty').textContent),
                }));
                return r.loaded && want(r) ? r : null;
            }, 15000, what).catch(async () => f.evaluate(() => ({
                rows: Array.from(document.querySelectorAll('.hist-row .hist-title')).map((e) => ({ title: e.textContent })), limit: '(기다림 초과)',
            })));
        };
        const closeHist = (f) => f.evaluate(() => { const p = document.getElementById('history-panel'); if (!p.hidden) document.querySelector('.hist-close').click(); });
        const conversationTab = async (label, prompt) => {
            const known = await chatFrames();
            await first.click('#new-tab-btn');
            const f = await newFrame(known);
            await ready(f);
            await type(f, prompt);
            await turnDone(f, 0);
            await closeTab(label);
            await waitFor(async () => { const m = metaByTitle(label); return m && m.state === 'closed' ? m : null; }, 30000, `${label} 보관`);
        };
        await type(first, 'K1 작업 [[T tools=1 id=K1]]');
        await turnDone(first, 0);
        await conversationTab('K2 작업', 'K2 작업 [[T tools=1 id=K2]]');
        await clickTab('K1 작업');
        let h = await histRows(first);
        info('V10 rows-1', h);
        check('V10 (준비) 기록 둘 · 한도 표시 "보관 제외 2/2"', h.rows.length === 2 && h.limit === '보관 제외 2/2', JSON.stringify(h));
        await first.locator('.hist-row', { hasText: 'K2 작업' }).locator('.hist-keep').click();
        await waitFor(async () => { const r = await histRows(first); return r.rows.some((x) => x.title.startsWith('K2') && x.kept) ? r : null; }, 15000, 'K2 보관');
        h = await histRows(first);
        const k2 = h.rows.find((x) => x.title.startsWith('K2'));
        await shot('V10-kept');
        check('V10 📌을 누르면 보관 표시가 켜지고 배지가 붙는다 · 한도 표시는 보관 제외로 센다', k2 && k2.kept && k2.badges.includes('📌 보관') && h.limit === '보관 제외 1/2' && metaByTitle('K2 작업').kept === true,
            JSON.stringify(h));
        await closeHist(first);
        await conversationTab('K3 작업', 'K3 작업 [[T tools=1 id=K3]]');
        const m3 = metaByTitle('K3 작업');
        check('V10 한도 안이면 지우지 않는다(보관 제외 2개)', !!m3, JSON.stringify(m3 && m3.state));
        const known = await chatFrames();
        await first.click('#new-tab-btn');
        const f4 = await newFrame(known);
        await ready(f4);
        await type(f4, 'K4 작업 [[T tools=1 id=K4]]');
        await turnDone(f4, 0);
        await waitFor(async () => (!metaByTitle('K3 작업') ? true : null), 15000, 'K3 정리').catch(() => null);
        check('V10 새 대화가 기록에 오르며 한도를 넘으면 보관하지 않은 가장 오래된 닫힌 대화(K3)를 지운다', !metaByTitle('K3 작업'), 'K3가 남았다');
        check('V10 보관한 대화(K2) · 열린 대화(K1 — 가장 오래됐다) · 새 대화(K4)는 남는다', !!metaByTitle('K2 작업') && !!metaByTitle('K1 작업') && !!metaByTitle('K4 작업'),
            JSON.stringify({ k1: !!metaByTitle('K1 작업'), k2: !!metaByTitle('K2 작업'), k4: !!metaByTitle('K4 작업') }));
        await clickTab('K1 작업');
        h = await histRows(first, (r) => r.rows.some((x) => x.title.startsWith('K4')) && !r.rows.some((x) => x.title.startsWith('K3')), 'K4가 오르고 K3가 빠진 목록');
        info('V10 rows-2', h);
        await shot('V10-pruned');
        check('V10 기록 패널 — K1 · K2(보관) · K4만 · 한도 표시 "보관 제외 2/2"', h.rows.length === 3 && !h.rows.some((x) => x.title.startsWith('K3')) && h.limit === '보관 제외 2/2', JSON.stringify(h));
        await first.locator('.hist-row', { hasText: 'K2 작업' }).locator('.hist-keep').click();
        await waitFor(async () => { const r = await histRows(first); return r.rows.some((x) => x.title.startsWith('K2') && !x.kept) ? r : null; }, 15000, 'K2 보관 해제');
        h = await histRows(first);
        await shot('V10-unkept');
        check('V10 보관을 해제해도 곧바로 지우지 않는다(다음 정리가 본다) · 한도 표시 "보관 제외 3/2"', h.rows.some((x) => x.title.startsWith('K2')) && h.limit === '보관 제외 3/2' && !!metaByTitle('K2 작업'),
            JSON.stringify(h));
        await first.locator('.hist-row', { hasText: 'K2 작업' }).locator('.hist-delete').click();
        await first.locator('.hist-confirm-yes').click();
        await waitFor(async () => (!metaByTitle('K2 작업') ? true : null), 15000, 'K2 삭제').catch(() => null);
        h = await histRows(first, (r) => !r.rows.some((x) => x.title.startsWith('K2')), 'K2가 빠진 목록');
        check('V10 🗑 — 확인 줄을 거쳐 지운다', !metaByTitle('K2 작업') && !h.rows.some((x) => x.title.startsWith('K2')), JSON.stringify(h));
        await shot('V10-history');
        await closeHist(first);
    });

    // ── V11 다중 분할 — Move Editor into Right/Left Group · Group Below/Above로 채팅 탭을 여러 그룹에 나눈다. 요청할 때만(--only V11) ──
    if (only.has('V11')) await section('V11', async () => {
        const groupOf = (lay, prefix) => lay.findIndex((g) => g.tabs.some((t) => t.startsWith(prefix)));
        const P = { A: 'MA 작업 [[T tools=1 id=MA]]', B: 'MB 작업 [[T tools=1 id=MB]]', C: 'MC 작업 [[T tools=1 id=MC]]', D: 'MD 작업 [[T tools=1 id=MD]]' };
        /** 그 탭을 눌러 자기 대화 · 연결 · 오류 없음을 본다. */
        const own = async (k) => {
            await clickTab(`M${k} 작업`);
            const f = await frameWith(`M${k} 작업`, 20000).catch(() => null);
            if (!f) return { k, ok: false, why: '프레임 없음' };
            await ready(f, 30000).catch(() => {});
            const s = await snap(f);
            const others = s.users.filter((u) => /^M[ABCD] 작업/.test(u) && !u.startsWith(`M${k} 작업`));
            return { k, ok: s.users.some((u) => u.startsWith(`M${k} 작업`)) && !others.length && s.connected && s.errors.length === 0, users: s.users, errors: s.errors, connected: s.connected };
        };
        const ownAll = async (label) => {
            const r = [];
            for (const k of 'ABCD') r.push(await own(k));
            check(`V11 ${label} — 네 탭이 각자 자기 대화 · 연결됨 · 오류 없음`, r.every((x) => x.ok), JSON.stringify(r.filter((x) => !x.ok)));
            return r;
        };
        const sessionsSame = async (label) => {
            const h = await health();
            check(`V11 ${label} — 세션 수 그대로(4 — 옮기기가 세션을 새로 만들거나 끝내지 않는다)`, h.sessions === 4, JSON.stringify(h));
        };
        const lockedAll = (lay, label) => {
            const chatGroups = lay.filter((g) => g.tabs.some((t) => /^M[ABCD] 작업/.test(t)));
            check(`V11 ${label} — 채팅 탭이 있는 그룹은 모두 잠겨 있다`, chatGroups.length > 0 && chatGroups.every((g) => g.locked), JSON.stringify(lay));
        };

        await type(first, P.A);
        await turnDone(first, 0);
        let cur = first;
        for (const k of 'BCD') {
            const known = await chatFrames();
            await cur.click('#new-tab-btn');
            const f = await newFrame(known);
            cur = f;
            await ready(f);
            await type(f, P[k]);
            await turnDone(f, 0);
        }
        let lay = await layout();
        info('V11 start', { lay });
        check('V11 (준비) 채팅 탭 넷이 한 그룹에', lay.length === 1 && lay[0].tabs.filter((t) => /^M[ABCD] 작업/.test(t)).length === 4, JSON.stringify(lay));
        await shot('V11-0-one-group');

        await clickTab('MD 작업');
        await runExact('View: Move Editor into Right Group');
        lay = await layout();
        info('V11 right', { lay });
        check('V11 ① Move Editor into Right Group — D가 오른쪽 새 그룹으로', lay.length === 2 && groupOf(lay, 'MD') !== groupOf(lay, 'MA') && lay[groupOf(lay, 'MD')].x > lay[groupOf(lay, 'MA')].x, JSON.stringify(lay));
        await shot('V11-1-right');

        await clickTab('MC 작업');
        await runExact('View: Move Editor into Group Below');
        lay = await layout();
        info('V11 below', { lay });
        const a1 = lay[groupOf(lay, 'MA')], c1 = lay[groupOf(lay, 'MC')];
        check('V11 ② Move Editor into Group Below — C가 A 아래 새 그룹으로', lay.length === 3 && c1 && a1 && c1 !== a1 && c1.y > a1.y && Math.abs(c1.x - a1.x) < 5, JSON.stringify(lay));
        await shot('V11-2-below');

        await clickTab('MB 작업');
        await runExact('View: Move Editor into Right Group');
        await clickTab('MB 작업');
        await runExact('View: Move Editor into Group Below');
        lay = await layout();
        info('V11 grid', { lay });
        const g = (k) => lay[groupOf(lay, `M${k}`)];
        const grid = lay.length === 4 && g('A').y < g('C').y && g('D').y < g('B').y && g('A').x < g('D').x && g('C').x < g('B').x;
        check('V11 ③ 2×2 격자 — [A | D] / [C | B] (오른쪽 → 아래로 두 번 옮겨)', grid, JSON.stringify(lay));
        lockedAll(lay, '③ 2×2');
        const vis = [];
        for (const f of await chatFrames()) { const s = await snap(f); if (s.visible === 'visible') vis.push(s.users[0] || ''); }
        check('V11 ③ 2×2 — 네 채팅이 동시에 보인다', vis.length >= 4, JSON.stringify(vis));
        await shot('V11-3-grid');
        await ownAll('③ 2×2');
        await sessionsSame('③ 2×2');

        for (const k of 'BD') {
            await clickTab(`M${k} 작업`);
            const f = await frameWith(`M${k} 작업`);
            const b = (await snap(f)).ends.length;
            await type(f, `M${k} 옮긴 뒤 [[T tools=1 id=M${k}2]]`);
            const s = await turnDone(f, b);
            check(`V11 ③ 옮긴 탭 ${k}에서 다음 턴이 돈다(도구 위임 포함)`, s.answers.some((x) => x.includes(`완료 M${k}2`)) && s.errors.length === 0, JSON.stringify(s.errors));
        }
        await shot('V11-3b-grid-after-turns');

        await clickTab('MB 작업');
        await runExact('View: Move Editor into Left Group');
        lay = await layout();
        info('V11 left', { lay });
        check('V11 ④ Move Editor into Left Group — 2×2의 오른쪽 아래 B가 왼쪽(C의 그룹)으로 · 빈 그룹은 닫힌다', groupOf(lay, 'MB') === groupOf(lay, 'MC') && lay.length === 3, JSON.stringify(lay));
        await shot('V11-4-left');

        await clickTab('MB 작업');
        await runExact('View: Move Editor into Group Above');
        lay = await layout();
        info('V11 above', { lay });
        check('V11 ⑤ Move Editor into Group Above — B가 위(A의 그룹)로', groupOf(lay, 'MB') === groupOf(lay, 'MA'), JSON.stringify(lay));
        lockedAll(lay, '⑤');
        await shot('V11-5-above');
        await ownAll('⑤ 옮긴 뒤');
        await sessionsSame('⑤');

        await clickTab('MA 작업');
        await quickOpen('mod_0.py');
        lay = await layout();
        info('V11 file', { lay });
        const fileG = groupOf(lay, 'mod_0.py');
        check('V11 ⑥ 채팅에 포커스를 두고 연 파일은 채팅 그룹에 들어가지 않는다(모든 그룹이 채팅이면 새 그룹)', fileG >= 0 && !lay[fileG].tabs.some((t) => /^M[ABCD] 작업/.test(t)), JSON.stringify(lay));
        await shot('V11-6-file');
        await win.locator('.tabs-container .tab', { hasText: 'mod_0.py' }).first().click({ button: 'middle' });
        await sleep(1200);

        await clickTab('MD 작업');
        const nBefore = (await layout()).length;
        await runExact('View: Split Editor Right');
        await sleep(2500);
        lay = await layout();
        const dTabs = lay.reduce((n, x) => n + x.tabs.filter((t) => t.startsWith('MD 작업')).length, 0);
        const dFrames = [];
        for (const f of await chatFrames()) { const sn = await snap(f).catch(() => null); if (sn && sn.users.some((u) => u.startsWith('MD 작업'))) dFrames.push(sn.visible); }
        info('V11 split', { nBefore, lay, dTabs, dFrames, health: await health() });
        check('V11 ⑦ Split Editor Right(채팅 탭) — 한 대화가 두 탭에 뜨지 않고 세션도 늘지 않는다(M2)', dTabs === 1 && dFrames.length === 1 && (await health()).sessions === 4,
            JSON.stringify({ dTabs, dFrames, lay, health: await health() }));
        await shot('V11-7-split');
        const before = (await layout()).map((x) => x.tabs.filter((t) => /^M[ABCD] 작업/.test(t)).map((t) => t.slice(0, 2)).sort().join('+')).filter(Boolean).sort();
        await app.close();
        await waitFor(async () => (await health()).sessions === 0, 20000, '서버 연결 0').catch(() => {});
        await launch();
        await sleep(9000);
        lay = await layout();
        const after = lay.map((x) => x.tabs.filter((t) => /^M[ABCD] 작업/.test(t)).map((t) => t.slice(0, 2)).sort().join('+')).filter(Boolean).sort();
        info('V11 restart', { before, after, lay });
        check('V11 ⑧ 재시작 — 그룹 배치 그대로(그룹마다 같은 탭)', JSON.stringify(before) === JSON.stringify(after), `${JSON.stringify(before)} → ${JSON.stringify(after)}`);
        await shot('V11-8-restart');
        await ownAll('⑧ 재시작 뒤');
        const h = await health();
        check('V11 ⑧ 재시작 뒤 탭 수 · 세션 수 그대로(4)', h.sessions === 4 && lay.reduce((n, x) => n + x.tabs.filter((t) => /^M[ABCD] 작업/.test(t)).length, 0) === 4, JSON.stringify(h));
        first = await frameWith('MA 작업').catch(() => first);
    });

    // ── V12 격자 배치 — 2×3 · 3×2 · 3×3(채팅 탭 9개). Move Right/Below로 만들고 Join All로 되돌린다. 요청할 때만(--only V12) ──
    if (only.has('V12')) await section('V12', async () => {
        const N = 9;
        const label = (i) => `G${i} 작업`;
        const prompt = (i) => `G${i} 작업 [[T tools=1 id=G${i}]]`;
        await runExact('View: Close Primary Side Bar').catch((e) => info('V12 sidebar', { e: String(e).slice(0, 200) }));
        await runExact('View: Toggle Secondary Side Bar Visibility').catch((e) => info('V12 auxbar', { e: String(e).slice(0, 200) }));
        await type(first, prompt(1));
        await turnDone(first, 0);
        let cur = first;
        for (let i = 2; i <= N; i++) {
            const known = await chatFrames();
            await cur.click('#new-tab-btn');
            const f = await newFrame(known);
            cur = f;
            await ready(f);
            await type(f, prompt(i));
            await turnDone(f, 0);
        }
        check('V12 (준비) 채팅 탭 9개 · 세션 9', (await health()).sessions === N && (await layout()).length === 1, JSON.stringify(await health()));
        const chatGroups = (lay) => lay.filter((g) => g.tabs.some((t) => /^G\d 작업/.test(t)));
        const near = (vals) => vals.sort((a, b) => a - b).reduce((acc, v) => (acc.length && Math.abs(acc[acc.length - 1] - v) < 6 ? acc : [...acc, v]), []);
        const move = async (i, cmd) => { await clickTab(label(i)); await runExact(cmd); };

        /**
         * R×C 격자를 만든다 — 탭 1은 (1,1)에 남는다. ⚠ 윗줄의 열을 **먼저 모두** 만들고 그다음 열마다 아래로 나눈다: 열이 하나일 때 아래로 나누면
         * VSCode가 아래 행을 전체 폭으로 만들어, 뒤에 만든 열의 "아래로 옮기기"가 모두 그 공용 행으로 들어간다(첫 실행에서 그룹 4~5개).
         * 칸 (r,c)의 탭은 (1,1)에서 오른쪽으로 c-1번 → 아래로 r-1번 옮긴다.
         */
        const build = async (R, C) => {
            const order = [[1, 1]];
            for (let c = 2; c <= C; c++) order.push([1, c]);
            for (let c = 1; c <= C; c++) for (let r = 2; r <= R; r++) order.push([r, c]);
            const placed = [1];
            let i = 2;
            for (const [r, c] of order.slice(1)) {
                for (let k = 1; k < c; k++) await move(i, 'View: Move Editor into Right Group');
                for (let k = 1; k < r; k++) await move(i, 'View: Move Editor into Group Below');
                placed.push(i);
                i++;
            }
            await runExact('View: Reset Editor Group Sizes').catch((e) => info('V12 even', { e: String(e).slice(0, 200) }));
            for (const p of placed) await clickTab(label(p));
            return placed;
        };
        const verify = async (R, C, placed, name) => {
            const lay = await layout();
            const g = chatGroups(lay);
            const xs = near(g.map((x) => x.x)), ys = near(g.map((x) => x.y));
            info(`V12 ${name}`, { lay });
            check(`V12 ${name} — 그룹 ${R * C}개 · 열 ${C} · 행 ${R}`, g.length === R * C && xs.length === C && ys.length === R, JSON.stringify({ groups: g.length, xs, ys }));
            check(`V12 ${name} — 채팅 그룹은 모두 잠겨 있다`, g.every((x) => x.locked), JSON.stringify(g.map((x) => x.locked)));
            const vis = [];
            for (const f of await chatFrames()) {
                const s = await snap(f).catch(() => null);
                if (s && s.visible === 'visible') vis.push({ u: (s.users[0] || '').slice(0, 7), c: s.connected, e: s.errors.length });
            }
            check(`V12 ${name} — ${R * C}칸이 동시에 보이고 각자 연결 · 오류 없음`, vis.length >= R * C && vis.every((v) => v.c && v.e === 0)
                && new Set(vis.map((v) => v.u)).size === vis.length, JSON.stringify(vis));
            const own = [];
            for (const p of placed) {
                const f = await frameWith(label(p), 15000).catch(() => null);
                const s = f ? await snap(f) : null;
                own.push({ p, ok: !!s && s.users.some((u) => u.startsWith(label(p))) && !s.users.some((u) => /^G\d 작업/.test(u) && !u.startsWith(label(p))) });
            }
            check(`V12 ${name} — 칸마다 자기 대화`, own.every((x) => x.ok), JSON.stringify(own.filter((x) => !x.ok)));
            check(`V12 ${name} — 세션 수 그대로(9)`, (await health()).sessions === N, JSON.stringify(await health()));
            const last = placed[placed.length - 1];
            await clickTab(label(last));
            const f = await frameWith(label(last));
            const b = (await snap(f)).ends.length;
            await type(f, `G${last} ${name} [[T tools=1 id=G${last}${name.replace(/\W/g, '')}]]`);
            const s = await turnDone(f, b);
            check(`V12 ${name} — 오른쪽 아래 칸(G${last})에서 턴이 돈다`, s.errors.length === 0 && s.answers.length > 1, JSON.stringify(s.errors));
            await shot(`V12-${name}`);
        };
        const joinAll = async (name) => {
            await runExact('View: Join All Editor Groups');
            const lay = await layout();
            check(`V12 ${name} 뒤 Join All Editor Groups — 한 그룹 · 잠김 · 탭 9`, lay.length === 1 && lay[0].locked && lay[0].tabs.filter((t) => /^G\d 작업/.test(t)).length === N, JSON.stringify(lay));
        };

        let placed = await build(2, 3);
        await verify(2, 3, placed, '2x3');
        await joinAll('2x3');
        placed = await build(3, 2);
        await verify(3, 2, placed, '3x2');
        await joinAll('3x2');
        placed = await build(3, 3);
        await verify(3, 3, placed, '3x3');

        const shape = (lay) => chatGroups(lay).map((x) => x.tabs.filter((t) => /^G\d 작업/.test(t)).map((t) => t.slice(0, 2)).sort().join('+')).sort();
        const before = shape(await layout());
        await app.close();
        await waitFor(async () => (await health()).sessions === 0, 20000, '서버 연결 0').catch(() => {});
        await launch();
        await sleep(10000);
        const lay = await layout();
        const after = shape(lay);
        info('V12 restart', { before, after });
        check('V12 3x3 재시작 — 아홉 칸 배치 그대로', JSON.stringify(before) === JSON.stringify(after), `${JSON.stringify(before)} → ${JSON.stringify(after)}`);
        await sleep(3000);
        const vis = [];
        for (const f of await chatFrames()) { const s = await snap(f).catch(() => null); if (s && s.visible === 'visible') vis.push({ u: (s.users[0] || '').slice(0, 2), c: s.connected }); }
        check('V12 3x3 재시작 — 보이는 아홉 칸이 각자 자기 대화로 다시 붙는다', vis.length >= 9 && new Set(vis.map((v) => v.u)).size === vis.length && vis.every((v) => /^G\d/.test(v.u)),
            JSON.stringify(vis));
        await waitFor(async () => (await health()).sessions === N, 30000, '세션 9').catch(() => {});
        check('V12 3x3 재시작 — 보이는 칸이 모두 연결(세션 9)', (await health()).sessions === N, JSON.stringify(await health()));
        await shot('V12-3x3-restart');
        first = await frameWith('G1 작업').catch(() => first);
    });

    // ── V13 마우스로 탭 끌어 옮기기 · 새 창으로 떼어내기(floating window). 요청할 때만(--only V13) ──
    if (only.has('V13')) await section('V13', async () => {
        const P = (k) => `D${k} 작업 [[T tools=1 id=D${k}]]`;
        const framesIn = async (page) => {
            const found = [];
            for (const f of page.frames()) {
                try { if (await f.evaluate(() => !!document.getElementById('prompt-input'))) found.push(f); } catch (_) { }
            }
            return found;
        };
        const ownIn = async (page, k) => {
            for (const f of await framesIn(page)) {
                const s = await snap(f).catch(() => null);
                if (s && s.users.some((u) => u.startsWith(`D${k} 작업`))) return { f, s };
            }
            return null;
        };
        await type(first, P(1));
        await turnDone(first, 0);
        let cur = first;
        for (const k of [2, 3, 4]) {
            const known = await chatFrames();
            await cur.click('#new-tab-btn');
            const f = await newFrame(known);
            cur = f;
            await ready(f);
            await type(f, P(k));
            await turnDone(f, 0);
        }
        check('V13 (준비) 채팅 탭 넷 · 한 그룹', (await layout()).length === 1 && (await health()).sessions === 4, JSON.stringify(await layout()));

        // ① 탭을 끌어 그룹 오른쪽 가장자리에 놓는다 → 오른쪽 새 그룹
        /**
         * 실제 X 마우스 이벤트로 끈다(xdotool) — Playwright의 합성 마우스는 VSCode 탭의 HTML5 드래그를 시작하지 못했다(2026-11-28 첫 실행).
         * 페이지 좌표에 창의 화면 위치를 더한다.
         */
        const xd = (...args) => execFileSync('xdotool', args.map(String));
        const drag = async (prefix, target, pos) => {
            const tab = win.locator('.tabs-container .tab', { hasText: prefix }).first();
            const a = await tab.boundingBox();
            const b = await target.boundingBox();
            const o = await win.evaluate(() => ({ x: window.screenX + (window.outerWidth - window.innerWidth), y: window.screenY + (window.outerHeight - window.innerHeight) }));
            const from = { x: Math.round(o.x + a.x + a.width / 2), y: Math.round(o.y + a.y + a.height / 2) };
            const to = { x: Math.round(o.x + b.x + b.width * pos.x), y: Math.round(o.y + b.y + b.height * pos.y) };
            xd('mousemove', from.x, from.y);
            await sleep(150);
            xd('mousedown', 1);
            for (let i = 1; i <= 25; i++) {
                xd('mousemove', Math.round(from.x + (to.x - from.x) * i / 25), Math.round(from.y + (to.y - from.y) * i / 25));
                await sleep(40);
            }
            await sleep(500);
            xd('mouseup', 1);
            await sleep(1800);
        };
        await clickTab('D4 작업');
        await drag('D4 작업', win.locator('.editor-group-container').first(), { x: 0.92, y: 0.55 });
        let lay = await layout();
        info('V13 drag-right', { lay });
        check('V13 ① 탭을 끌어 그룹 오른쪽 가장자리에 놓으면 오른쪽 새 그룹이 생기고 그 탭이 옮겨진다', lay.length === 2 && lay[1].tabs.some((t) => t.startsWith('D4')) && lay[1].x > lay[0].x,
            JSON.stringify(lay));
        await shot('V13-1-drag-right');

        // ② 다른 탭을 끌어 오른쪽 그룹의 탭 줄에 놓는다 → 그 그룹으로 들어간다
        await clickTab('D3 작업');
        const rightTabs = win.locator('.editor-group-container').nth(1).locator('.tabs-container');
        await drag('D3 작업', rightTabs, { x: 0.8, y: 0.5 });
        lay = await layout();
        info('V13 drag-into', { lay });
        check('V13 ② 탭을 끌어 다른 그룹의 탭 줄에 놓으면 그 그룹으로 들어간다', lay.length === 2 && lay[1].tabs.some((t) => t.startsWith('D3')) && lay[1].tabs.some((t) => t.startsWith('D4')),
            JSON.stringify(lay));
        check('V13 ② 끌어 옮긴 뒤 — 두 그룹 모두 잠김 · 세션 그대로(4)', lay.every((g) => g.locked) && (await health()).sessions === 4, JSON.stringify({ lay, h: await health() }));
        for (const k of [3, 4]) {
            await clickTab(`D${k} 작업`);
            const r = await ownIn(win, k);
            check(`V13 ② 끌어 옮긴 D${k} — 자기 대화 · 연결됨`, !!r && r.s.connected && r.s.errors.length === 0, JSON.stringify(r && { users: r.s.users, c: r.s.connected }));
        }
        await shot('V13-2-drag-into');

        // ③ 새 창으로 떼어낸다(Move Editor into New Window)
        await clickTab('D2 작업');
        const nWin = app.windows().length;
        await runExact('View: Move Editor into New Window');
        const aux = await waitFor(async () => (app.windows().length > nWin ? app.windows()[app.windows().length - 1] : null), 20000, '새 창');
        await aux.waitForLoadState('domcontentloaded').catch(() => {});
        await sleep(3000);
        const auxTabs = await aux.evaluate(() => Array.from(document.querySelectorAll('.tabs-container .tab .label-name')).map((e) => e.textContent.trim())).catch(() => []);
        const mainTabs = (await tabs()).map((t) => t.label);
        info('V13 aux', { auxTabs, mainTabs, windows: app.windows().length });
        check('V13 ③ 새 창으로 떼어내면 그 탭은 새 창에만 있다', auxTabs.some((t) => t.startsWith('D2')) && !mainTabs.some((t) => t.startsWith('D2')), JSON.stringify({ auxTabs, mainTabs }));
        const r2 = await waitFor(async () => ownIn(aux, 2), 30000, '새 창의 채팅').catch(() => null);
        check('V13 ③ 새 창의 채팅 — 자기 대화 · 연결됨 · 오류 없음 · 세션 그대로', !!r2 && r2.s.connected && r2.s.errors.length === 0 && (await health()).sessions === 4,
            JSON.stringify({ r: r2 && { users: r2.s.users, c: r2.s.connected, e: r2.s.errors }, h: await health() }));
        if (r2) {
            const b = r2.s.ends.length;
            await r2.f.click('#prompt-input');
            await r2.f.fill('#prompt-input', 'D2 새 창에서 [[T tools=1 id=D2W]]');
            await r2.f.press('#prompt-input', 'Enter');
            const s = await waitFor(async () => { const x = await snap(r2.f); return x.ends.length > b && !x.running ? x : null; }, 60000, '새 창 턴');
            check('V13 ③ 새 창에서 턴이 돈다(도구 위임 포함)', s.answers.some((x) => x.includes('완료 D2W')) && s.errors.length === 0, JSON.stringify(s.errors));
            const auxLocked = await aux.evaluate(() => Array.from(document.querySelectorAll('.editor-group-container')).map((g) => g.classList.contains('locked')));
            check('V13 ③ 새 창의 채팅 그룹도 잠긴다', auxLocked.length > 0 && auxLocked.every(Boolean), JSON.stringify(auxLocked));
        }
        await aux.screenshot({ path: path.join(cfg.shots, 'V13-3-aux-window.png') }).catch(() => {});
        await shot('V13-3-main-after-detach');

        // ④ 재시작 — 떼어낸 창도 돌아오는가, 그 탭이 자기 대화로 다시 붙는가
        await app.close();
        await waitFor(async () => (await health()).sessions === 0, 20000, '서버 연결 0').catch(() => {});
        await launch();
        await sleep(10000);
        const wins = app.windows();
        const all = [];
        for (const w of wins) {
            const t = await w.evaluate(() => Array.from(document.querySelectorAll('.tabs-container .tab .label-name')).map((e) => e.textContent.trim())).catch(() => []);
            all.push(t);
        }
        info('V13 restart', { windows: wins.length, tabs: all });
        const flat = all.flat().filter((t) => /^D\d 작업/.test(t));
        check('V13 ④ 재시작 — 채팅 탭 넷이 그대로(떼어낸 창 포함)', flat.length === 4, JSON.stringify(all));
        let auxBack = null;
        for (const w of app.windows()) { if (w !== win) { const r = await ownIn(w, 2).catch(() => null); if (r) auxBack = { w, r }; } }
        if (!auxBack) { await clickTab('D2 작업').catch(() => {}); const r = await ownIn(win, 2); if (r) auxBack = { w: win, r }; }
        check('V13 ④ 재시작 뒤 D2 탭이 자기 대화로 다시 붙는다', !!auxBack && auxBack.r.s.users.some((u) => u.startsWith('D2 작업')) && auxBack.r.s.errors.length === 0,
            JSON.stringify(auxBack && { users: auxBack.r.s.users, e: auxBack.r.s.errors, inAux: auxBack.w !== win }));
        if (auxBack) await auxBack.w.screenshot({ path: path.join(cfg.shots, 'V13-4-restart-D2.png') }).catch(() => {});

        // ⑤ 떼어낸 창을 닫는다 — 그 탭이 닫힌 것으로 다뤄진다(끝낼 수 있으면 기록에 보관)
        if (auxBack && auxBack.w !== win) {
            const before = (await health()).sessions;
            await auxBack.w.close().catch(() => {});
            await sleep(6000);
            const m = metaByTitle('D2 작업');
            info('V13 close-aux', { before, after: await health(), meta: m && { state: m.state, why: m.closed_reason } });
            check('V13 ⑤ 떼어낸 창을 닫으면 그 탭을 닫은 것과 같다 — 대화는 기록에 보관 · 연결은 끝난다', !!m && m.state === 'closed' && (await health()).sessions === before - 1,
                JSON.stringify({ before, after: await health(), meta: m && { state: m.state, why: m.closed_reason } }));
        }
        await shot('V13-5-final');
        first = await frameWith('D1 작업').catch(() => first);
    });

    // ── V16 같은 워크스페이스의 두 창(창마다 확장 호스트 · 같은 기록 저장소) — 요청할 때만(--only V16) ──
    // 창 A · 창 B에 대화 탭을 셋씩 열고 여섯이 동시에 턴을 돈다 → B의 기록에서 A가 쓰는 대화는 "다른 창에서 쓰는 중"이고 열리지 않는다 →
    // A가 탭을 닫으면 B가 그 대화를 넘겨받아 같은 SDK 세션으로 잇는다 → B 창을 닫으면 B의 탭이 기록으로 돌아간다.
    if (only.has('V16')) await section('V16', async () => {
        const framesIn = async (page) => {
            const found = [];
            for (const f of page.frames()) {
                try { if (await f.evaluate(() => !!document.getElementById('prompt-input'))) found.push(f); } catch (_) { }
            }
            return found;
        };
        const ownIn = async (page, prefix) => {
            for (const f of await framesIn(page)) {
                const s = await snap(f).catch(() => null);
                if (s && s.users.some((u) => u.startsWith(prefix))) return f;
            }
            return null;
        };
        /** 두 번째 창의 팔레트는 확장 명령을 범주를 한 번 더 붙여 보인다("DeepAssist: DeepAssist: Open Chat in Editor", 1.148 실측) — 그 형태도 같은 명령으로 본다. */
        const paletteIn = async (page, title) => {
            await page.keyboard.press(`${MOD}+Shift+P`);
            await page.waitForSelector('.quick-input-widget input', { state: 'visible' });
            await page.keyboard.type(title);
            await sleep(900);
            const idx = await page.evaluate((t) => Array.from(document.querySelectorAll('.quick-input-list .monaco-list-row'))
                .findIndex((r) => { const l = r.querySelector('.label-name'); const x = l && l.textContent.trim(); return x === t || x === `DeepAssist: ${t}`; }), title);
            if (idx < 0) {
                const seen = await page.evaluate(() => Array.from(document.querySelectorAll('.quick-input-list .monaco-list-row .label-name')).map((l) => l.textContent.trim()));
                const typed = await page.evaluate(() => (document.querySelector('.quick-input-widget input') || {}).value);
                await page.screenshot({ path: path.join(cfg.shots, 'V16-palette-miss.png') }).catch(() => {});
                await page.keyboard.press('Escape');
                throw new Error(`명령 "${title}"이 목록에 없다: ${JSON.stringify({ typed, seen: seen.slice(0, 8) })}`);
            }
            await page.locator('.quick-input-list .monaco-list-row').nth(idx).click();
            await sleep(1500);
        };
        const histRows = (f) => f.evaluate(() => Array.from(document.querySelectorAll('.hist-row')).map((x) => ({
            title: (x.querySelector('.hist-title') || {}).textContent || '',
            badges: Array.from(x.querySelectorAll('.hist-badge')).map((b) => b.textContent.trim()),
        })));
        const openHistory = async (f) => {
            const open = await f.evaluate(() => !document.getElementById('history-panel').hidden);
            if (open) await f.click('#history-btn');
            await f.click('#history-btn');
            return waitFor(async () => { const r = await histRows(f); return r.length ? r : null; }, 15000, '기록 목록');
        };
        const clickTabIn = async (page, prefix) => {
            await page.locator('.tabs-container .tab', { hasText: prefix }).first().click();
            await sleep(700);
        };
        const shotOf = (page, name) => page.screenshot({ path: path.join(cfg.shots, `${name}.png`) }).catch(() => {});
        const tabsWith = async (page, f, label) => {
            const known = await framesIn(page);
            await f.click('#new-tab-btn');
            const nf = await waitFor(async () => (await framesIn(page)).find((x) => !known.includes(x)) || null, 30000, `${label} 새 탭`);
            await ready(nf);
            await type(nf, `${label} 작업 [[T tools=1 id=${label}]]`);
            await turnDone(nf, 0);
            return nf;
        };

        await type(first, 'A1 작업 [[T tools=1 id=A1]]');
        await turnDone(first, 0);
        const fa = [first];
        fa.push(await tabsWith(win, fa[0], 'A2'));
        fa.push(await tabsWith(win, fa[1], 'A3'));
        check('V16 (준비) 창 A — 대화 탭 셋 · 연결 3', (await health()).sessions === 3, JSON.stringify(await health()));

        const nWin = app.windows().length;
        await runExact('Workspaces: Duplicate As Workspace in New Window');
        const bw = await waitFor(async () => (app.windows().length > nWin ? app.windows()[app.windows().length - 1] : null), 30000, '두 번째 창');
        bw.setDefaultTimeout(60000);
        await bw.waitForLoadState('domcontentloaded').catch(() => {});
        await sleep(6000);
        info('V16 창 목록', { windows: await Promise.all(app.windows().map((w) => w.title().catch(() => '?'))), frames: bw.frames().length });
        await shotOf(bw, 'V16-0-B-opened');
        let fb1 = await waitFor(async () => (await framesIn(bw))[0] || null, 15000, 'B 자동 열기').catch(() => null);
        if (!fb1) {
            await paletteIn(bw, 'DeepAssist: Open Chat in Editor');
            fb1 = await waitFor(async () => (await framesIn(bw))[0] || null, 30000, 'B 채팅 열기');
        }
        await ready(fb1);
        const bFolder = await bw.evaluate(() => document.title);
        check('V16 두 번째 창(같은 폴더)에서 채팅이 열리고 연결된다 — 연결 4', (await health()).sessions === 4, JSON.stringify({ h: await health(), title: bFolder }));
        await type(fb1, 'B1 작업 [[T tools=1 id=B1]]');
        await turnDone(fb1, 0);
        const fb = [fb1];
        fb.push(await tabsWith(bw, fb[0], 'B2'));
        fb.push(await tabsWith(bw, fb[1], 'B3'));
        check('V16 (준비) 창 B — 대화 탭 셋 · 연결 6', (await health()).sessions === 6, JSON.stringify(await health()));

        const all = [...fa.map((f, i) => [f, `A${i + 1}`]), ...fb.map((f, i) => [f, `B${i + 1}`])];
        const befores = await Promise.all(all.map(([f]) => snap(f).then((s) => s.ends.length)));
        await Promise.all(all.map(([f, k]) => domSend(f, `${k} 동시 [[T tools=2 id=${k}C chunks=40 delay=0.12]]`)));
        await sleep(2500);
        const hm = await health();
        info('V16 동시 턴 중', { health: hm, statusA: await statusText(), statusB: await bw.evaluate(() => Array.from(document.querySelectorAll('.statusbar-item')).map((e) => e.textContent.trim()).filter((t) => /DeepAssist|실행 중|탭 \d/.test(t)).join(' | ')) });
        await shotOf(win, 'V16-1-A-running');
        await shotOf(bw, 'V16-1-B-running');
        check('V16 두 창의 탭 여섯이 동시에 돈다(서버 동시 턴 6 · 연결 6)', hm.turns_active === 6 && hm.sessions === 6, JSON.stringify(hm));
        await Promise.all(all.map(([f], i) => turnDone(f, befores[i], 180000)));
        for (const [f, k] of all) {
            const s = await snap(f);
            const got = s.answers.join(' ').match(/완료 [AB]\dC/g) || [];
            check(`V16 ${k} 자기 답만 · 오류 없음`, got.length === 1 && got[0] === `완료 ${k}C` && s.errors.length === 0, JSON.stringify({ got, e: s.errors }));
        }

        await bw.bringToFront();
        await clickTabIn(bw, 'B1 작업');
        const rows = await openHistory(fb[0]);
        const aRows = rows.filter((r) => /^A\d 작업/.test(r.title));
        info('V16 B의 기록', { rows });
        check('V16 B의 기록 — A가 쓰는 대화 셋은 "다른 창에서 쓰는 중"', aRows.length === 3 && aRows.every((r) => r.badges.includes('다른 창에서 쓰는 중')), JSON.stringify(rows));
        const nFrames = (await framesIn(bw)).length;
        await fb[0].locator('.hist-row', { hasText: 'A1 작업' }).locator('.hist-main').click();
        await sleep(2000);
        const note = await fb[0].evaluate(() => (document.querySelector('.hist-note') || {}).textContent || '');
        await shotOf(bw, 'V16-2-B-history-other-window');
        check('V16 B에서 A의 대화를 누르면 열지 않고 안내한다', (await framesIn(bw)).length === nFrames && (await health()).sessions === 6 && /다른 창/.test(note),
            JSON.stringify({ note, frames: (await framesIn(bw)).length, h: await health() }));

        const sidA3 = (metaByTitle('A3 작업') || {}).main_session_id;
        await win.bringToFront();
        await clickTab('A3 작업');
        await closeTab('A3 작업');
        await waitFor(async () => ((metaByTitle('A3 작업') || {}).state === 'closed' && (await health()).sessions === 5) || null, 60000, 'A3 보관');
        check('V16 A에서 탭을 닫으면 그 대화를 기록에 보관하고 연결을 닫는다(연결 5)', true);
        await bw.bringToFront();
        await clickTabIn(bw, 'B1 작업');
        await openHistory(fb[0]);
        const rows2 = await waitFor(async () => {
            const r = await histRows(fb[0]);
            const x = r.find((y) => y.title.startsWith('A3 작업'));
            return x && !x.badges.includes('다른 창에서 쓰는 중') ? r : null;
        }, 15000, '새 기록 목록(A3 잠금 해제)').catch(async () => histRows(fb[0]));
        const a3 = rows2.find((r) => r.title.startsWith('A3 작업'));
        check('V16 B의 기록 — 닫힌 A3은 더 이상 "다른 창"이 아니다', !!a3 && !a3.badges.includes('다른 창에서 쓰는 중'), JSON.stringify(a3));
        const known = await framesIn(bw);
        await fb[0].locator('.hist-row', { hasText: 'A3 작업' }).locator('.hist-main').click();
        const fA3 = await waitFor(async () => {
            for (const f of await framesIn(bw)) {
                if (known.includes(f)) continue;
                const s = await snap(f).catch(() => null);
                if (s && s.users.some((u) => u.startsWith('A3 작업'))) return f;
            }
            return null;
        }, 60000, 'B에서 연 A3');
        await ready(fA3);
        const b0 = (await snap(fA3)).ends.length;
        await type(fA3, 'A3 B에서 이어서 [[T tools=1 id=A3B]]');
        const sA3 = await turnDone(fA3, b0);
        const mA3 = metaByTitle('A3 작업') || {};
        check('V16 B가 A3을 넘겨받아 같은 SDK 세션으로 잇는다 — 화면 · 답 · 오류 없음',
            mA3.main_session_id === sidA3 && sA3.users.some((u) => u.startsWith('A3 작업')) && sA3.answers.some((a) => a.includes('완료 A3B')) && sA3.errors.length === 0,
            JSON.stringify({ sidA3, now: mA3.main_session_id, state: mA3.state, users: sA3.users, e: sA3.errors }));
        await shotOf(bw, 'V16-3-B-took-A3');
        await win.bringToFront();
        await clickTab('A1 작업');
        const rowsA = await openHistory(fa[0]);
        const a3inA = rowsA.find((r) => r.title.startsWith('A3 작업'));
        check('V16 이제 A의 기록에서 A3이 "다른 창에서 쓰는 중"', !!a3inA && a3inA.badges.includes('다른 창에서 쓰는 중'), JSON.stringify(a3inA));
        await shotOf(win, 'V16-3-A-history');
        await fa[0].click('#history-btn').catch(() => {});

        // 창 B를 닫는다 — 창을 닫는 것은 탭을 닫는 것이 아니라 그 창의 종료다: 대화는 그 작업 공간을 다시 열 때 되찾도록 active로 남고 잠금만 풀린다.
        await bw.bringToFront();
        await bw.keyboard.press(`${MOD}+Shift+W`);
        await waitFor(async () => (await health()).sessions === 2 || null, 60000, 'B 창을 닫은 뒤 연결 2').catch(() => {});
        await waitFor(async () => app.windows().length === nWin || null, 20000, '창 닫힘').catch(() => {});
        const leftB = ['B1', 'B2', 'B3', 'A3'].map((k) => [k, (metaByTitle(`${k} 작업`) || {}).state]);
        check('V16 B 창을 닫으면 B의 연결이 끝나고 A는 그대로(연결 2 · 창 하나)', (await health()).sessions === 2 && app.windows().length === nWin,
            JSON.stringify({ h: await health(), leftB, windows: app.windows().length }));
        await win.bringToFront();
        await clickTab('A1 작업');
        await openHistory(fa[0]);
        const rowsA2 = await waitFor(async () => {
            const r = await histRows(fa[0]);
            const x = r.find((y) => y.title.startsWith('A3 작업'));
            return x && !x.badges.includes('다른 창에서 쓰는 중') ? r : null;
        }, 15000, 'A의 새 기록 목록').catch(async () => histRows(fa[0]));
        const freed = rowsA2.filter((r) => /^(A3|B\d) 작업/.test(r.title));
        check('V16 B 창을 닫으면 B가 쥐던 대화 넷(넘겨받은 A3 포함)의 잠금이 풀린다 — A의 기록에서 "다른 창"이 아니다',
            freed.length === 4 && freed.every((r) => !r.badges.includes('다른 창에서 쓰는 중')), JSON.stringify(rowsA2));
        await shot('V16-4-A-history-after-B-closed');
        const knownA = await chatFrames();
        await fa[0].locator('.hist-row', { hasText: 'A3 작업' }).locator('.hist-main').click();
        const fA3back = await waitFor(async () => {
            for (const f of await chatFrames()) {
                if (knownA.includes(f)) continue;
                const s2 = await snap(f).catch(() => null);
                if (s2 && s2.users.some((u) => u.startsWith('A3 작업'))) return f;
            }
            return null;
        }, 60000, 'A에서 다시 연 A3');
        await ready(fA3back);
        const bb = (await snap(fA3back)).ends.length;
        await type(fA3back, 'A3 A로 돌아와서 [[T tools=1 id=A3R]]');
        const sR = await turnDone(fA3back, bb);
        const mR = metaByTitle('A3 작업') || {};
        check('V16 A가 A3을 되찾아 같은 SDK 세션으로 잇는다 — 세 창 거친 화면 그대로 · 답 · 오류 없음',
            mR.main_session_id === sidA3 && sR.users.some((u) => u.startsWith('A3 B에서 이어서')) && sR.answers.some((x) => x.includes('완료 A3R')) && sR.errors.length === 0,
            JSON.stringify({ sidA3, now: mR.main_session_id, users: sR.users, e: sR.errors }));
        await shot('V16-5-A-took-A3-back');
    });

    // ── V17 승인 게이트 — 승인 도구를 켠 서버(read · write · bash · edit · web_search · web_fetch)에서 실제 webview 카드를 눌러 승인 · 거절. 요청할 때만(--only V17 — 하네스가 서버를 DEEPASSIST_APPROVAL_TOOLS=read,write,bash,edit,web_search,web_fetch로 띄운다) ──
    // 서버는 추가 지시 켬(기본)이라 tap transport 경로다 — 2026-11-28 전에는 이 경로에서 승인 요청이 오지 않고 CLI가 곧바로 거부했다(approval_e2e.py 음성 대조).
    if (only.has('V17')) await section('V17', async () => {
        const cardState = (f) => f.evaluate(() => Array.from(document.querySelectorAll('.approval-card')).map((c) => ({
            title: (c.querySelector('.approval-title') || {}).textContent || '',
            files: (c.querySelector('.approval-files') || {}).textContent || '',
            resolved: c.classList.contains('resolved'),
            disabled: Array.from(c.querySelectorAll('.approval-actions button')).every((b) => b.disabled),
            buttons: Array.from(c.querySelectorAll('.approval-actions button')).map((b) => b.textContent.trim()),
            countdown: (c.querySelector('.approval-countdown') || {}).textContent || '',
            summary: (c.querySelector('.approval-summary') || {}).textContent || '',
            decision: (c.querySelector('.approval-decision') || {}).textContent || '',
        })));
        const toolCards = (f) => f.evaluate(() => Array.from(document.querySelectorAll('.tool-card')).map((c) => ({
            cls: c.className, text: c.textContent.replace(/\s+/g, ' ').trim().slice(0, 600),
        })));
        /**
         * 도구별 기대 — 카드 문구(서버 `access` → `approvalWording`)와 "정말 돌았는가"의 판정. write · bash는 실제 확장이 워크스페이스에 파일을 남긴다
         * (가짜 LLM 각본 `server_stability._tool_call`: write는 `src/approval_<id>_0.txt`에 "written by <id>", bash는 같은 파일에 "bash-<id>").
         */
        const target = (id) => path.join(cfg.workspace, 'src', `approval_${id}_0.txt`);
        const fileText = (id) => { try { return fs.readFileSync(target(id), 'utf8'); } catch (_) { return null; } };
        const modText = () => { try { return fs.readFileSync(path.join(cfg.workspace, 'src', 'mod_0.py'), 'utf8'); } catch (_) { return ''; } };
        const EXPECT = {
            read: { title: /read$/, files: () => '읽을 파일 (1개): src/mod_0.py', ran: (id, tools) => tools.some((t) => /\bok\b/.test(t.cls) && /mod_0\.py \(줄 1-/.test(t.text) && /# mod 0/.test(t.text)) },
            write: { title: /write$/, files: (id) => `수정할 파일 (1개): src/approval_${id}_0.txt`, ran: (id) => (fileText(id) || '').startsWith(`written by ${id}`) },
            bash: { title: /bash$/, files: () => '', ran: (id, tools) => (fileText(id) || '').startsWith(`bash-${id}`) && tools.some((t) => t.text.includes(`ran-${id}`)) },
            edit: { title: /edit$/, files: () => '수정할 파일 (1개): src/mod_0.py', ran: (id) => modText().includes(`print(0)  # ${id}`) },
            web_search: { title: /web_search$/, files: () => '', summary: (id) => `deepassist approval ${id}`, ran: (id, tools) => tools.some((t) => /WebSearch/.test(t.text)) },
            web_fetch: { title: /web_fetch$/, files: () => '', summary: () => 'https://example.com/', ran: (id, tools) => tools.some((t) => /WebFetch/.test(t.text)) },
        };
        const run = async (id, decision, tool = 'read') => {
            const want = EXPECT[tool];
            const before = await snap(first);
            const nCards = (await cardState(first)).length;
            const nTools = (await toolCards(first)).length;
            await type(first, `${id} 승인 시험 [[T tools=1 tool=${tool} id=${id}]]`);
            const cards = await waitFor(async () => { const c = await cardState(first); return c.length > nCards ? c : null; }, 60000, `${id} 승인 카드`);
            const card = cards[cards.length - 1];
            const h = await health();
            await shot(`V17-${id}-card`);
            check(`V17 ${id} ${tool} 승인 카드가 뜬다 — 실행 중 · 위임 도구는 아직 돌지 않았다`,
                want.title.test(card.title) && !card.resolved && (await snap(first)).running && (await toolCards(first)).length === nTools && !want.ran(id, [])
                    && (!want.summary || card.summary.includes(want.summary(id))),
                JSON.stringify({ card, turns_active: h.turns_active }));
            check(`V17 ${id} ${tool} 카드 문구 — ${want.files(id) || '파일 줄 없음'} · 다른 지시 · 거부 · 자동 거부("중단" 없음)`,
                card.files === want.files(id) && JSON.stringify(card.buttons) === JSON.stringify(['승인 ▶', '다른 지시…', '거부 ✋'])
                    && /자동 거부/.test(card.countdown) && !/중단/.test(card.files + card.buttons.join('') + card.countdown)
                    && (['write', 'edit'].includes(tool) || !/수정/.test(card.files)),
                JSON.stringify(card));
            await first.locator('.approval-card').last().locator(`.approval-actions button[data-decision="${decision}"]`).click();
            const s = await turnDone(first, before.ends.length, 90000);
            const after = await cardState(first);
            const tools = (await toolCards(first)).slice(nTools);
            info(`V17 ${id}`, { decision, tool, card: after[after.length - 1], tools, file: fileText(id), answers: s.answers.slice(-1), errors: s.errors });
            check(`V17 ${id} 카드가 닫힌다(버튼 잠김) · 결정 표시 ${decision === 'approve' ? '✅ 승인' : '✋ 거부'}`, after[after.length - 1].disabled
                && after[after.length - 1].decision.startsWith(decision === 'approve' ? '✅ 승인' : '✋ 거부'), JSON.stringify(after[after.length - 1]));
            const ran = want.ran(id, tools);
            if (decision === 'approve') {
                check(`V17 ${id} 승인하면 위임 ${tool}가 실제로 돌고(${tool === 'read' ? '파일 내용' : /^web/.test(tool) ? '도구 카드' : '워크스페이스에 흔적'}) 답이 온다 · 오류 없음`,
                    ran && s.answers.some((a) => a.includes(`완료 ${id}`)) && s.errors.length === 0,
                    JSON.stringify({ tools, file: fileText(id), errors: s.errors }));
            } else {
                check(`V17 ${id} 거절하면 위임 ${tool}가 돌지 않고(도구 카드 · 흔적 없음) 턴이 끝난다 · 오류 카드 없음`, !ran && tools.length === 0 && fileText(id) === null
                    && !modText().includes(`# ${id}`) && s.errors.length === 0 && !s.running,
                    JSON.stringify({ tools, file: fileText(id), errors: s.errors, ends: s.ends.slice(-1) }));
            }
            await shot(`V17-${id}-after`);
        };
        await run('AP1', 'approve');
        await run('AP2', 'reject');
        await run('AW1', 'approve', 'write');
        await run('AW2', 'reject', 'write');
        await run('AB1', 'approve', 'bash');
        await run('AB2', 'reject', 'bash');
        await run('AE1', 'approve', 'edit');
        await run('AE2', 'reject', 'edit');
        await run('AS1', 'approve', 'web_search');
        await run('AS2', 'reject', 'web_search');
        await run('AF1', 'approve', 'web_fetch');
        await run('AF2', 'reject', 'web_fetch');
    });

    // ── V14 한글 IME 실입력 — 실제 X 키 입력(xdotool) → ibus-hangul → VSCode webview. 하네스를 ibus와 함께 띄울 때만(--only V14, run_ime.sh) ──
    if (only.has('V14')) await section('V14', async () => {
        const xd = (...args) => execFileSync('xdotool', args.map(String));
        const keys = async (seq) => { for (const k of seq.split(' ')) { xd('key', k); await sleep(120); } };
        const val = (f, sel) => f.evaluate((s) => document.querySelector(s).value, sel);
        await type(first, 'I0 준비 [[T tools=1 id=I0]]');
        await turnDone(first, 0);
        await first.click('#prompt-input');
        await sleep(300);
        await keys('g k s r m f');
        let v = await val(first, '#prompt-input');
        if (v !== '한글') {
            await first.fill('#prompt-input', '');
            await first.click('#prompt-input');
            xd('key', 'Hangul');
            await sleep(300);
            await keys('g k s r m f');
            v = await val(first, '#prompt-input');
        }
        info('V14 ime', { value: v });
        check('V14 (준비) 실제 IME로 "한글"이 조합된다(ibus-hangul · X 키 입력)', v === '한글', JSON.stringify(v));
        const before = (await snap(first)).users.length;
        xd('key', 'Return');
        await sleep(2500);
        let s = await snap(first);
        const left = await val(first, '#prompt-input');
        const sent = s.users.slice(before);
        info('V14 enter', { sent, left });
        check('V14 ① 채팅 입력창 — 마지막 글자를 조합하던 중 Enter: 보낸 글은 "한글" 그대로 · 입력창에 남은 글자 없음',
            sent.length === 1 && sent[0] === '한글' && left === '', JSON.stringify({ sent, left }));
        await shot('V14-1-chat-enter');
        if (s.running) await turnDone(first, s.ends.length).catch(() => {});

        await first.click('#history-btn');
        await waitFor(async () => (await first.evaluate(() => document.querySelectorAll('.hist-row').length)) > 0 || null, 15000, '기록 목록');
        await first.locator('.hist-row').first().locator('.hist-rename').click();
        await sleep(400);
        await first.evaluate(() => { const i = document.querySelector('.hist-rename-input'); i.focus(); i.select(); });
        await keys('r l f h r');
        const rv = await val(first, '.hist-rename-input').catch(() => null);
        info('V14 rename-typed', { value: rv });
        xd('key', 'Return');
        await sleep(1500);
        let still = await first.evaluate(() => !!document.querySelector('.hist-rename-input'));
        let pressed = 1;
        if (still) { xd('key', 'Return'); pressed = 2; await sleep(1500); still = await first.evaluate(() => !!document.querySelector('.hist-rename-input')); }
        await sleep(1500);
        const title = await first.evaluate(() => { const r = document.querySelector('.hist-row .hist-title'); return r ? r.textContent : ''; });
        info('V14 rename', { typed: rv, pressed, still, title });
        check('V14 ② 기록 이름 바꾸기 — 조합 중 Enter: 이름이 "기록" 그대로(마지막 글자가 잘리지 않는다)', title === '기록' && !still, JSON.stringify({ typed: rv, pressed, title }));
        await shot('V14-2-rename');
    });

    // ── V15 Windows · macOS 한글 IME의 조합 중 Enter 순서 — CDP로 실제 Blink 조합 경로에 넣는다. 요청할 때만(--only V15) ──
    // W(Windows 한국어 IME): keydown Enter가 조합 중(keyCode 229 · isComposing)으로 먼저 오고 → 조합이 확정된다(compositionend). Enter 자체는 다시 오지 않는다.
    // M(macOS): 위 순서 뒤에 조합이 끝난 일반 keydown Enter(13)가 한 번 더 온다.
    // 확인: 한 번 누른 Enter로 "한글"이 **한 번** 가고, 입력창에 남는 글자가 없다. 실행 중(추가 지시)에도 같다.
    if (only.has('V15')) await section('V15', async () => {
        const cdp = await win.context().newCDPSession(win);
        const key = (type, code) => cdp.send('Input.dispatchKeyEvent', {
            type, key: 'Enter', code: 'Enter', windowsVirtualKeyCode: code, nativeVirtualKeyCode: code, text: type === 'keyDown' && code === 13 ? '\r' : undefined,
        });
        /** "한"을 확정하고 "글"을 조합 중으로 둔다. */
        const compose = async (f) => {
            await f.click('#prompt-input');
            await f.fill('#prompt-input', '');
            await cdp.send('Input.insertText', { text: '한' });
            await cdp.send('Input.imeSetComposition', { text: '글', selectionStart: 1, selectionEnd: 1 });
            await sleep(150);
            return f.evaluate(() => document.getElementById('prompt-input').value);
        };
        const enterW = async (commit = '글') => {
            await key('rawKeyDown', 229);
            await cdp.send('Input.insertText', { text: commit });
            await key('keyUp', 13);
        };
        const enterM = async () => {
            await enterW();
            await key('keyDown', 13);
            await key('keyUp', 13);
        };
        const run = async (f, name, how, extra = {}) => {
            const v = await compose(f);
            const before = (await snap(f)).users.length;
            const steersBefore = await f.evaluate(() => document.querySelectorAll('.steer-seg').length);
            await how();
            await sleep(1500);
            const s = await snap(f);
            const left = await f.evaluate(() => document.getElementById('prompt-input').value);
            const steers = await f.evaluate(() => Array.from(document.querySelectorAll('.steer-seg')).map((x) => x.textContent.trim()));
            const sent = [...s.users.slice(before), ...steers.slice(steersBefore)];
            info(`V15 ${name}`, { composed: v, sent, left });
            check(`V15 ${name} — 한 번의 Enter로 "한글"이 한 번 가고 입력창에 남은 글자 없음`, v === '한글' && sent.length === 1 && sent[0].includes('한글') && !sent[0].includes('한글글') && left === '',
                JSON.stringify({ composed: v, sent, left }));
            if (!extra.steer && s.running) await turnDone(f, s.ends.length).catch(() => {});
        };
        await type(first, 'I0 준비 [[T tools=1 id=I0]]');
        await turnDone(first, 0);
        await run(first, 'W(Windows식 — 조합 중 Enter → 확정)', enterW);
        await run(first, 'M(macOS식 — 조합 중 Enter → 확정 → 일반 Enter)', enterM);
        await shot('V15-1-idle');

        const b = (await snap(first)).ends.length;
        await type(first, 'I1 긴 작업 [[T tools=1 id=I1 chunks=60 delay=0.3]]');
        await waitFor(async () => (await snap(first)).running || null, 15000, '실행 중');
        await run(first, 'W · 실행 중(추가 지시)', enterW, { steer: true });
        await run(first, 'M · 실행 중(추가 지시)', enterM, { steer: true });
        await shot('V15-2-steer');
        await turnDone(first, b, 120000).catch(() => {});
        const renameW = async (f) => {
            await f.evaluate(() => { const p = document.getElementById('history-panel'); if (p.hidden) document.getElementById('history-btn').click(); });
            await waitFor(async () => (await f.evaluate(() => document.querySelectorAll('.hist-row').length)) > 0 || null, 15000, '기록 목록');
            await f.locator('.hist-row').first().locator('.hist-rename').click();
            await sleep(300);
            await f.evaluate(() => { const i = document.querySelector('.hist-rename-input'); i.focus(); i.select(); });
            await cdp.send('Input.insertText', { text: '기' });
            await cdp.send('Input.imeSetComposition', { text: '록', selectionStart: 1, selectionEnd: 1 });
            await sleep(150);
            const typed = await f.evaluate(() => document.querySelector('.hist-rename-input').value);
            await enterW('록');
            await sleep(1500);
            const still = await f.evaluate(() => !!document.querySelector('.hist-rename-input'));
            const title = await waitFor(async () => {
                const t = await f.evaluate(() => { const r = document.querySelector('.hist-row .hist-title'); return r ? r.textContent : ''; });
                return t === '기록' ? t : null;
            }, 5000, '이름').catch(async () => f.evaluate(() => { const r = document.querySelector('.hist-row .hist-title'); return r ? r.textContent : ''; }));
            info('V15 rename', { typed, still, title });
            check('V15 W · 기록 이름 바꾸기 — 한 번의 Enter로 "기록" 그대로 반영', typed === '기록' && !still && title === '기록', JSON.stringify({ typed, still, title }));
            await shot('V15-3-rename');
        };
        await renameW(first);
    });

    // ── V18 크래시 뒤 재실행 — 남은 잠금의 pid를 다른 프로세스가 받은 경우(Windows · macOS 형태) — 요청할 때만(--only V18) ──
    // 신고(2026-12-04): 턴 도중 VSCode가 비정상 종료 → 다시 열면 그 대화가 기록에서 "다른 창에서 쓰는 중"이고 열리지 않았다.
    // 메인 프로세스를 SIGKILL하면 확장 호스트도 곧 죽고 잠금 파일만 남는다. 그 잠금을 Windows · macOS의 형태(시작 표식 없음)로 두고 pid를 살아 있는
    // 다른 프로세스에 준다(pid 재사용 — 그 OS들에는 그것을 가려 줄 시작 표식이 없다). 수정 전(1.4.0)에는 3/3 재현했다.
    if (only.has('V18')) await section('V18', async () => {
        const { spawn } = require('child_process');
        const { loadTs } = require(path.join(cfg.ext, 'test', 'helpers', 'load-ts'));
        const S = loadTs('transcript/sdk-transcript-store.ts').mod;
        const Bc = loadTs('transcript/lease-beacon.ts').mod;
        const root = path.join(cfg.userData, 'User', 'globalStorage', 'gtas.deepassist', 'transcripts');
        const judge = new S.SdkTranscriptStore(root, Date.now, { endpoint: () => undefined, probe: (e) => Bc.probeBeacon(e), isEndpoint: (v) => Bc.isBeaconEndpoint(v) });
        const histRows = (f) => f.evaluate(() => Array.from(document.querySelectorAll('.hist-row')).map((x) => ({
            title: (x.querySelector('.hist-title') || {}).textContent || '',
            badges: Array.from(x.querySelectorAll('.hist-badge')).map((b) => b.textContent.trim()),
        })));

        const pre = await snap(first);
        await type(first, 'CRASH 작업 [[T tools=1 id=CRASH chunks=200 delay=1]]');
        await waitFor(async () => (await snap(first)).answers.length > pre.answers.length, 30000, 'CRASH 답변 시작');
        await waitFor(async () => {
            const x = metaByTitle('CRASH 작업');
            return x && Object.values(x.files || {}).some((f) => f.synced_offset > 0) ? x : null;
        }, 60000, 'CRASH 기록 동기화(이 PC에 받은 기록이 있어야 복원할 것이 있다)');
        const m = metaByTitle('CRASH 작업');
        const leaseFile = path.join(root, m.conversation_id, 'lease.json');
        const lease0 = JSON.parse(fs.readFileSync(leaseFile, 'utf8'));
        check('V18 (준비) 잠금에 생존 표지와 호스트가 실린다', !!lease0.beacon && !!lease0.host, JSON.stringify(lease0));
        fs.writeFileSync(leaseFile, JSON.stringify({ ...lease0, proc_start: undefined }));
        check('V18 살아 있는 창의 잠금은 시작 표식이 없어도 "다른 창"이다 — 표지가 살아 있다(빼앗지 않는다)',
            await judge.leaseHeldByOther(m.conversation_id, 'another-window'), JSON.stringify(await judge.readLease(m.conversation_id)));

        const mainPid = app.process().pid;
        process.kill(mainPid, 'SIGKILL');
        await waitFor(async () => { try { process.kill(lease0.pid, 0); return null; } catch (_) { return true; } }, 20000, '확장 호스트 종료').catch(() => {});
        await waitFor(async () => (await health()).sessions === 0, 20000, '서버 연결 0').catch(() => {});
        const left = JSON.parse(fs.readFileSync(leaseFile, 'utf8'));
        check('V18 (준비) 크래시 뒤 잠금이 남는다(풀 기회가 없었다)', left.owner === lease0.owner, JSON.stringify(left));
        const squat = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 600000)'], { stdio: 'ignore' });
        try {
            const winLease = { owner: left.owner, pid: squat.pid, renewed_at: left.renewed_at, boot_at: left.boot_at, beacon: left.beacon, host: left.host };
            fs.writeFileSync(leaseFile, JSON.stringify(winLease));
            info('V18 크래시 뒤 잠금(Windows · macOS 형태 + pid 재사용)', winLease);

            await launch();
            await sleep(6000);
            if (!(await chatFrames()).length) await runCommand('DeepAssist: Open Chat in Editor');
            const fCrash = await frameWith('CRASH 작업', 40000).catch(() => null);
            check('V18 다시 열면 크래시한 대화를 되찾는다(빈 탭이 아니다)', !!fCrash, JSON.stringify(await tabs()));
            const f = fCrash || (await chatFrames())[0];
            await f.click('#history-btn');
            const rows = await waitFor(async () => { const r = await histRows(f); return r.length ? r : null; }, 15000, '기록 목록');
            const row = rows.find((r) => r.title.startsWith('CRASH 작업'));
            info('V18 기록', { rows });
            check('V18 기록에서 그 대화가 "다른 창에서 쓰는 중"이 아니다', !!row && !row.badges.includes('다른 창에서 쓰는 중') && row.badges.includes('이 탭'), JSON.stringify(row));
            await shot('V18-history');
            await f.click('#history-btn');
        } finally {
            try { squat.kill('SIGKILL'); } catch (_) { }
        }
    });

    await shot('final');
    await app.close().catch(() => {});
    out({ done: true });
}

main().catch(async (e) => {
    check('드라이버 예외', false, (e && e.stack) || e);
    try { await app.close(); } catch (_) { }
    out({ done: true });
});
