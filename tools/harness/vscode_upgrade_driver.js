#!/usr/bin/env node
/*
 * 클라 업데이트 실측 — 실제 VSCode를 Playwright(Electron)로 조작한다. tools/harness/vscode_upgrade_e2e.py가 부른다.
 * 무엇이 실제인가: VSCode 앱 · CLI로 설치한 구버전 vsix · 확장의 업데이트 알림과 설치 경로(update-notice · installer) · 창 다시 로드 · 새 버전의 기동 복원.
 * 흉내: LLM(가짜 Anthropic API). 서버 배포(내리고 · 게시하고 · 올리기)는 하네스가 한다({ctl: 'deploy'}).
 *
 * 입력: argv[2] = JSON {playwright, code, home, workspace, shots, ctl, health, old, new, transcripts} — VSCode는 기본 위치로 띄우고 HOME만 바꾼다
 * 출력: 한 줄에 JSON 하나 — {check, ok, detail} · {info, …} · {ctl} · {done}
 */
const fs = require('fs');
const path = require('path');
const cfg = JSON.parse(process.argv[2]);
const { _electron } = require(cfg.playwright);
const out = (o) => process.stdout.write(JSON.stringify(o) + '\n');
const check = (name, ok, detail = '') => out({ check: name, ok: !!ok, detail: String(detail).slice(0, 500) });
const info = (name, data) => out({ info: name, ...data });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const ROOT = process.platform === 'linux' && process.getuid && process.getuid() === 0;

let app, win;

async function waitFor(fn, ms, what) {
    const t0 = Date.now();
    let last;
    while (Date.now() - t0 < ms) {
        try { last = await fn(); if (last) return last; } catch (_) { last = null; }
        await sleep(300);
    }
    throw new Error(`기다리다 시간 초과(${ms}ms): ${what}`);
}

async function launch() {
    app = await _electron.launch({
        executablePath: cfg.code,
        args: ['--disable-workspace-trust', '--skip-welcome', '--skip-release-notes', '--disable-telemetry', '--new-window',
            ...(ROOT ? ['--no-sandbox', `--user-data-dir=${path.join(cfg.home, '.config', 'Code')}`] : []), cfg.workspace],
        env: { ...process.env, HOME: cfg.home },
        timeout: 90000,
    });
    win = await app.firstWindow();
    win.setDefaultTimeout(60000);
}

async function health() {
    const r = await fetch(cfg.health);
    return (await r.json()).load || {};
}

async function chatFrames() {
    const found = [];
    for (const f of win.frames()) {
        try { if (await f.evaluate(() => !!document.getElementById('prompt-input'))) found.push(f); } catch (_) { /* 로드 중 */ }
    }
    return found;
}

const SNAP = () => ({
    users: Array.from(document.querySelectorAll('.message.user .message-content')).map((e) => e.textContent.trim()),
    answers: Array.from(document.querySelectorAll('.agent-seg')).map((e) => e.textContent.trim().slice(0, 80)),
    ends: Array.from(document.querySelectorAll('.turn-end')).map((e) => e.textContent.trim()),
    errors: Array.from(document.querySelectorAll('.message.error')).map((e) => e.textContent.trim().slice(0, 300)),
    running: !!document.getElementById('stop-btn') && document.getElementById('stop-btn').classList.contains('active'),
    connected: !!document.getElementById('status-dot') && document.getElementById('status-dot').classList.contains('connected'),
    status: (document.getElementById('status-text') || {}).textContent || '',
    newTab: !!document.getElementById('new-tab-btn') && !document.getElementById('new-tab-btn').hidden,
    history: !!document.getElementById('history-btn') && !document.getElementById('history-btn').hidden,
});
const snap = (f) => f.evaluate(SNAP);
const ready = (f, ms = 90000) => waitFor(async () => { const s = await snap(f); return s.connected && s.status === '연결됨'; }, ms, '연결됨');
const turnDone = (f, before, ms = 120000) => waitFor(async () => { const s = await snap(f); return s.ends.length > before && !s.running ? s : null; }, ms, '턴 종료');
async function type(f, text) {
    await f.click('#prompt-input');
    await f.fill('#prompt-input', text);
    await f.press('#prompt-input', 'Enter');
}
const shot = (name) => win.screenshot({ path: path.join(cfg.shots, `${name}.png`) }).catch(() => {});

/** VSCode 알림 토스트 — 메시지와 버튼. */
const toasts = () => win.evaluate(() => Array.from(document.querySelectorAll('.notifications-toasts .notification-toast, .notification-list-item')).map((t) => ({
    msg: (t.querySelector('.notification-list-item-message') || t).textContent.trim(),
    buttons: Array.from(t.querySelectorAll('.monaco-button, a.monaco-button')).map((b) => b.textContent.trim()).filter(Boolean),
})));
async function clickToastButton(msgRe, label, ms = 90000) {
    const t = await waitFor(async () => (await toasts()).find((x) => msgRe.test(x.msg) && x.buttons.includes(label)) || null, ms, `알림 "${msgRe}"의 "${label}"`);
    const toast = win.locator('.notifications-toasts .notification-toast', { hasText: t.msg.slice(0, 30) }).first();
    await toast.locator('.monaco-button', { hasText: label }).first().click();
    return t;
}

function metaOf(prefix) {
    if (!fs.existsSync(cfg.transcripts)) return null;
    for (const id of fs.readdirSync(cfg.transcripts)) {
        try {
            const m = JSON.parse(fs.readFileSync(path.join(cfg.transcripts, id, 'meta.json'), 'utf8'));
            if (String(m.title || '').startsWith(prefix)) return m;
        } catch (_) { /* uuid 폴더가 아닌 것 */ }
    }
    return null;
}

async function openChat() {
    let f = await waitFor(async () => (await chatFrames())[0] || null, 30000, '채팅 자동 열기').catch(() => null);
    if (!f) {
        await win.keyboard.press('Control+Shift+P');
        await win.waitForSelector('.quick-input-widget input', { state: 'visible' });
        await win.keyboard.type('DeepAssist: Open Chat');
        await sleep(900);
        await win.keyboard.press('Enter');
        f = await waitFor(async () => (await chatFrames())[0] || null, 30000, '채팅 열기');
    }
    return f;
}

async function main() {
    try {
        await launch();
        // ── U1 구버전에서 한 턴 ──
        let f = await openChat();
        await ready(f);
        const s0 = await snap(f);
        check(`U1 구버전 v${cfg.old}의 채팅이 열리고 연결된다 — 대화 탭 버튼이 없는 화면`, s0.connected && !s0.newTab, JSON.stringify({ newTab: s0.newTab, history: s0.history }));
        await type(f, 'UP1 업데이트 전 작업 [[T tools=1 id=UP1]]');
        const s1 = await turnDone(f, 0);
        check('U1 구버전에서 턴이 끝난다(도구 위임 포함) · 오류 없음', s1.answers.some((a) => a.includes('완료 UP1')) && s1.errors.length === 0, JSON.stringify(s1.errors));
        const before = await waitFor(async () => { const m = metaOf('UP1'); return m && m.committed_turn >= 1 ? m : null; }, 30000, '구버전 세션 기록 commit');
        info('U1 meta', { conv: before.conversation_id, sid: before.main_session_id, committed: before.committed_turn });
        check('U1 업데이트 알림이 없다(게시본 없음)', !(await toasts()).some((t) => /새 버전/.test(t.msg)), JSON.stringify(await toasts()));
        await shot('U1-old-version');

        // ── U2 운영자 배포 — 하네스가 서버를 내리고 새 버전을 게시하고 다시 올린다 ──
        out({ ctl: 'deploy' });
        await waitFor(async () => fs.existsSync(path.join(cfg.ctl, 'deployed')) || null, 900000, '배포');

        // ── U3 재연결 → 알림 → 지금 업데이트 → 지금 다시 로드 ──
        const notice = await clickToastButton(new RegExp(`새 버전 v${cfg.new.replace(/\./g, '\\.')}`), '지금 업데이트', 120000);
        info('U3 notice', notice);
        check(`U3 재연결 뒤 알림이 뜬다 — "새 버전 v${cfg.new} … (설치 v${cfg.old})" · 지금 업데이트 · 나중에 · 이 버전 건너뛰기`,
            notice.msg.includes(`(설치 v${cfg.old})`) && ['지금 업데이트', '나중에', '이 버전 건너뛰기'].every((b) => notice.buttons.includes(b)), JSON.stringify(notice));
        await shot('U3-notice-clicked');
        const reload = await waitFor(async () => (await toasts()).find((x) => /설치 완료/.test(x.msg)) || null, 180000, '설치 완료 알림');
        info('U3 reload prompt', reload);
        check(`U3 확장이 v${cfg.new}을 설치하고 다시 로드를 묻는다`, reload.msg.includes(`v${cfg.new} 설치 완료`) && reload.buttons.includes('지금 다시 로드'), JSON.stringify(reload));
        await shot('U3-installed');
        await clickToastButton(/설치 완료/, '지금 다시 로드', 30000);

        // ── U4 다시 로드한 창 ──
        await sleep(4000);
        win = app.windows()[0];
        f = await waitFor(async () => {
            for (const fr of await chatFrames()) {
                const s = await snap(fr).catch(() => null);
                if (s && s.users.some((u) => u.startsWith('UP1'))) return fr;
            }
            return null;
        }, 90000, '다시 로드한 창에서 UP1 대화');
        await ready(f);
        const s2 = await snap(f);
        check(`U4 다시 로드하면 v${cfg.new} — 대화 탭 버튼(＋ 새 탭 · 기록)이 보인다`, s2.newTab && s2.history, JSON.stringify({ newTab: s2.newTab, history: s2.history }));
        check('U4 업데이트 전 대화가 그 탭에 그대로(화면 사본) · 오류 없음', s2.users.some((u) => u.startsWith('UP1')) && s2.answers.some((a) => a.includes('완료 UP1')) && s2.errors.length === 0,
            JSON.stringify({ users: s2.users, errors: s2.errors }));
        await shot('U4-new-version-restored');
        const b2 = s2.ends.length;
        await type(f, 'UP2 업데이트 뒤 이어서 [[T tools=1 id=UP2]]');
        const s3 = await turnDone(f, b2);
        const after = await waitFor(async () => { const m = metaOf('UP1'); return m && m.committed_turn >= 2 ? m : null; }, 30000, '새 버전 세션 기록 commit');
        info('U4 meta', { conv: after.conversation_id, sid: after.main_session_id, committed: after.committed_turn });
        check('U4 새 버전에서 같은 대화 · 같은 SDK 세션으로 다음 턴이 이어진다(복원)',
            after.conversation_id === before.conversation_id && after.main_session_id === before.main_session_id
                && s3.answers.some((a) => a.includes('완료 UP2')) && s3.errors.length === 0,
            JSON.stringify({ before: [before.conversation_id, before.main_session_id], after: [after.conversation_id, after.main_session_id], errors: s3.errors }));
        check('U4 같은 버전 알림이 다시 뜨지 않는다', !(await toasts()).some((t) => /새 버전/.test(t.msg)), JSON.stringify(await toasts()));
        const known = await chatFrames();
        await f.click('#new-tab-btn');
        const nf = await waitFor(async () => (await chatFrames()).find((x) => !known.includes(x)) || null, 30000, '새 탭');
        await ready(nf);
        check('U4 ＋ 새 탭이 새 대화 탭을 연다(연결 둘)', (await health()).sessions === 2, JSON.stringify(await health()));
        await shot('U4-new-tab');
    } catch (e) {
        check('드라이버 예외', false, (e && e.stack) || e);
        await shot('error');
    } finally {
        if (app) await app.close().catch(() => {});
        out({ done: true });
    }
}

main();
