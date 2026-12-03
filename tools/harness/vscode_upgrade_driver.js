#!/usr/bin/env node
/*
 * 클라 업데이트 실측 — 실제 VSCode를 Playwright(Electron)로 조작한다. tools/harness/vscode_upgrade_e2e.py가 부른다.
 * 무엇이 실제인가: VSCode 앱 · CLI로 설치한 구버전 vsix · 확장의 업데이트 알림과 설치 경로(update-notice · installer) · 창 다시 로드 · 새 버전의 기동 복원.
 * 흉내: LLM(가짜 Anthropic API). 서버 배포(내리고 · 게시하고 · 올리기)는 하네스가 한다({ctl: 'deploy'}).
 *
 * 입력: argv[2] = JSON {playwright, code, home, workspace, shots, ctl, health, old, new, transcripts, layout_args, profile_first} — HOME만 바꾸고
 *       layout_args(--extensions-dir · --profile)를 창에 그대로 준다. profile_first면 그 프로필로 한 번 띄워 만든 뒤 하네스에 구버전 설치를 맡긴다({ctl: 'install-old'})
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
            ...(ROOT ? ['--no-sandbox', `--user-data-dir=${path.join(cfg.home, '.config', 'Code')}`] : []), ...(cfg.layout_args || []), cfg.workspace],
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

/**
 * VSCode 알림 — 토스트와 알림 센터의 항목(메시지 · 버튼).
 * ⚠ 같은 알림이 토스트로 뜨지 않고 알림 센터로만 갈 때가 있다(2026-11-28 1.148 — 다른 토스트 · 패널이 떠 있을 때). 그래서 센터도 본다.
 */
const NOTE_SEL = '.notifications-toasts .notification-toast, .notifications-center .notification-list-item';
const toasts = () => win.evaluate((sel) => Array.from(document.querySelectorAll(sel)).map((t) => ({
    msg: (t.querySelector('.notification-list-item-message') || t).textContent.trim(),
    buttons: Array.from(t.querySelectorAll('.monaco-button, a.monaco-button')).map((b) => b.textContent.trim()).filter(Boolean),
})), NOTE_SEL);
async function openNotificationCenter() {
    await win.keyboard.press('Control+Shift+P');
    await win.waitForSelector('.quick-input-widget input', { state: 'visible' });
    await win.keyboard.type('Notifications: Show Notifications');
    await sleep(700);
    await win.keyboard.press('Enter');
    await sleep(700);
}
async function findNotice(msgRe, label, ms, what) {
    const t0 = Date.now();
    let opened = false;
    return waitFor(async () => {
        const hit = (await toasts()).find((x) => msgRe.test(x.msg) && (!label || x.buttons.includes(label)));
        if (hit) return hit;
        if (!opened && Date.now() - t0 > 10000) { opened = true; await openNotificationCenter(); }
        return null;
    }, ms, what);
}
async function clickToastButton(msgRe, label, ms = 90000) {
    const t = await findNotice(msgRe, label, ms, `알림 "${msgRe}"의 "${label}"`);
    const item = win.locator(NOTE_SEL, { hasText: t.msg.slice(0, 30) }).first();
    await item.locator('.monaco-button', { hasText: label }).first().click();
    return t;
}

/** 세션 기록 저장소 — 기본 프로필은 `User/globalStorage`, 다른 프로필은 `User/profiles/<id>/globalStorage` 아래다. */
function transcriptDirs() {
    const user = cfg.transcripts.split(`${path.sep}globalStorage${path.sep}`)[0];
    const dirs = [cfg.transcripts];
    const profiles = path.join(user, 'profiles');
    if (fs.existsSync(profiles)) {
        for (const id of fs.readdirSync(profiles)) dirs.push(path.join(profiles, id, 'globalStorage', 'gtas.deepassist', 'transcripts'));
    }
    return dirs.filter((d) => fs.existsSync(d));
}

function metaOf(prefix) {
    for (const dir of transcriptDirs()) for (const id of fs.readdirSync(dir)) {
        try {
            const m = JSON.parse(fs.readFileSync(path.join(dir, id, 'meta.json'), 'utf8'));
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

/** 구버전 vsix가 설치된 창을 띄운다 — 기본이 아닌 프로필이면 그 프로필을 먼저 만들고 하네스에 구버전 설치를 맡긴다. */
async function start() {
    if (cfg.profile_first) {
        await launch();
        await sleep(5000);
        await app.close();
        out({ ctl: 'install-old' });
        await waitFor(async () => fs.existsSync(path.join(cfg.ctl, 'installed')) || null, 300000, '구버전 설치');
    }
    await launch();
}

/** U2 · U3 — 운영자 배포 → 재연결 → 알림 → 지금 업데이트 → 지금 다시 로드. 시나리오가 공유한다. */
async function upgrade() {
    // ── U2 운영자 배포 — 하네스가 서버를 내리고 새 버전을 게시하고 다시 올린다 ──
    out({ ctl: 'deploy' });
    await waitFor(async () => fs.existsSync(path.join(cfg.ctl, 'deployed')) || null, 900000, '배포');

    // ── U3 재연결 → 알림 → 지금 업데이트 → 지금 다시 로드 ──
    const notice = await clickToastButton(new RegExp(`새 버전 v${cfg.new.replace(/\./g, '\\.')}`), '지금 업데이트', 120000);
    info('U3 notice', notice);
    check(`U3 재연결 뒤 알림이 뜬다 — "새 버전 v${cfg.new} … (설치 v${cfg.old})" · 지금 업데이트 · 나중에 · 이 버전 건너뛰기`,
        notice.msg.includes(`(설치 v${cfg.old})`) && ['지금 업데이트', '나중에', '이 버전 건너뛰기'].every((b) => notice.buttons.includes(b)), JSON.stringify(notice));
    await shot('U3-notice-clicked');
    const reload = await findNotice(/설치 완료/, '', 180000, '설치 완료 알림');
    info('U3 reload prompt', reload);
    check(`U3 확장이 v${cfg.new}을 설치하고 다시 로드를 묻는다`, reload.msg.includes(`v${cfg.new} 설치 완료`) && reload.buttons.includes('지금 다시 로드'), JSON.stringify(reload));
    await shot('U3-installed');
    await clickToastButton(/설치 완료/, '지금 다시 로드', 30000);
}

async function main() {
    try {
        await start();
        // ── U1 구버전에서 한 턴 ──
        let f = await openChat();
        await ready(f);
        const s0 = await snap(f);
        const tabsExpected = !/^(0\.|1\.[0-3]\.)/.test(cfg.old);
        check(`U1 구버전 v${cfg.old}의 채팅이 열리고 연결된다 — 대화 탭 버튼이 ${tabsExpected ? '있는' : '없는'} 화면`, s0.connected && s0.newTab === tabsExpected,
            JSON.stringify({ newTab: s0.newTab, history: s0.history }));
        await type(f, 'UP1 업데이트 전 작업 [[T tools=1 id=UP1]]');
        const s1 = await turnDone(f, 0);
        check('U1 구버전에서 턴이 끝난다(도구 위임 포함) · 오류 없음', s1.answers.some((a) => a.includes('완료 UP1')) && s1.errors.length === 0, JSON.stringify(s1.errors));
        const before = await waitFor(async () => { const m = metaOf('UP1'); return m && m.committed_turn >= 1 ? m : null; }, 30000, '구버전 세션 기록 commit');
        info('U1 meta', { conv: before.conversation_id, sid: before.main_session_id, committed: before.committed_turn });
        check('U1 업데이트 알림이 없다(게시본 없음)', !(await toasts()).some((t) => /새 버전/.test(t.msg)), JSON.stringify(await toasts()));
        await shot('U1-old-version');

        await upgrade();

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
        check('U4 다시 로드한 창 — 대화 탭 버튼(＋ 새 탭 · 기록)이 보인다(버전은 하네스가 서버 접속 로그로 가른다)', s2.newTab && s2.history, JSON.stringify({ newTab: s2.newTab, history: s2.history }));
        const notApplied = (await toasts()).filter((t) => /설치를 마쳤다고 보고했지만/.test(t.msg));
        check('U4 "설치를 보고했지만 아직 구버전" 경고가 없다(다시 로드 뒤 적용 확인)', notApplied.length === 0, JSON.stringify(notApplied));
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

/** 이 프레임의 대화 화면에 이 프롬프트들이 모두 보이는 채팅 프레임. */
async function frameWith(prefixes, ms, what) {
    return waitFor(async () => {
        for (const fr of await chatFrames()) {
            const s = await snap(fr).catch(() => null);
            if (s && prefixes.every((p) => s.users.some((u) => u.startsWith(p)))) return fr;
        }
        return null;
    }, ms, what);
}

/**
 * 보낸다 — 입력창이 비면 나간 것이다. 연결 · 세션 준비 · 복원 전에는 webview가 전송을 막고 입력을 남긴다(D15) — 그러면 다시 누른다.
 * 새로고침 · 기록에서 연 직후처럼 "연결됨" 표시가 재연결보다 먼저 보이는 구간을 하네스가 만든 실패로 세지 않게.
 */
async function send(f, text) {
    await type(f, text);
    await waitFor(async () => {
        if (!(await f.inputValue('#prompt-input'))) return true;
        await f.press('#prompt-input', 'Enter');
        return false;
    }, 60000, `전송 "${text.slice(0, 20)}"`);
}

/** 기록 패널의 행 — 패널은 열 때 옛 목록을 먼저 그리고 새 목록을 요청한다. `want`가 맞을 때까지 기다린다. */
async function histRows(f, want, what) {
    await f.evaluate(() => { const p = document.getElementById('history-panel'); if (p.hidden) document.getElementById('history-btn').click(); });
    return waitFor(async () => {
        const r = await f.evaluate(() => ({
            rows: Array.from(document.querySelectorAll('.hist-row')).map((x) => ({
                title: x.querySelector('.hist-title') ? x.querySelector('.hist-title').textContent : '',
                cls: x.className,
                why: x.querySelector('.hist-why') ? x.querySelector('.hist-why').textContent : '',
                badges: Array.from(x.querySelectorAll('.hist-badge')).map((b) => b.textContent),
            })),
            loaded: !document.querySelector('.hist-empty') || !/불러오는/.test(document.querySelector('.hist-empty').textContent),
        }));
        return r.loaded && want(r) ? r : null;
    }, 20000, what);
}

/**
 * 구버전이 남긴 기록의 종류를 늘린 시나리오(`--scenario legacy`). 하네스가 `gtas.transcript.onRefresh: keep`을 **명시해** 띄운다 —
 * 1.3.x 기본(delete)에서는 새로고침한 대화가 지워져 디스크에 남는 것이 활성 대화 하나뿐이다(그 경우는 기본 시나리오가 잰다).
 *   L1 구버전: LA(한 턴) → 🔄 새로고침(LA는 닫혀 보관) → LB(두 턴, 활성). 입력 기록 셋이 workspaceState에 쌓인다.
 *   U2 · U3 업데이트(기본 시나리오와 같다)
 *   L4 새 버전: LB가 탭으로 돌아와 같은 SDK 세션으로 LB3 · ↑가 구버전의 입력 기록을 낸다 · 기록 패널에 LA가 이어갈 수 있는 대화로 오른다 ·
 *      LA를 기록에서 열면 구버전의 화면 사본이 보이고 구버전이 쓴 SDK 기록으로 복원돼 같은 세션으로 LA2가 이어진다.
 *   맥락이 실제로 모델에 들어갔는지(LA2 요청에 LA1이 있고 LB가 없다 · LB3 요청에 LB1 · LB2가 있다)는 하네스가 가짜 LLM 기록으로 본다.
 */
async function legacyMain() {
    try {
        await start();
        // ── L1 구버전 ──
        let f = await openChat();
        await ready(f);
        check(`L1 구버전 v${cfg.old}의 채팅이 열리고 연결된다`, (await snap(f)).connected);
        await send(f, 'LA1 보관될 대화 [[T tools=1 id=LA1]]');
        const sa = await turnDone(f, 0);
        const la = await waitFor(async () => { const m = metaOf('LA1'); return m && m.committed_turn >= 1 ? m : null; }, 30000, 'LA commit');
        await f.click('#reset-chat-btn');
        const laClosed = await waitFor(async () => { const m = metaOf('LA1'); return m && m.state === 'closed' ? m : null; }, 30000, 'LA 보관(닫힘)');
        await sleep(2000);
        await ready(f);
        await send(f, 'LB1 열린 대화 [[T tools=1 id=LB1]]');
        let s = await turnDone(f, 0);
        await send(f, 'LB2 두 번째 지시 [[T tools=1 id=LB2]]');
        s = await turnDone(f, s.ends.length);
        const lb = await waitFor(async () => { const m = metaOf('LB1'); return m && m.committed_turn >= 2 ? m : null; }, 30000, 'LB commit');
        info('L1 metas', {
            LA: { conv: la.conversation_id, sid: la.main_session_id, state: laClosed.state, reason: laClosed.closed_reason, v: la.client_version },
            LB: { conv: lb.conversation_id, sid: lb.main_session_id, state: lb.state, v: lb.client_version },
        });
        check('L1 구버전이 남긴 기록 — LA(닫혀 보관 · 1턴) · LB(활성 · 2턴) · 화면에는 LB만',
            sa.errors.length === 0 && s.errors.length === 0 && la.conversation_id !== lb.conversation_id && laClosed.state === 'closed'
                && lb.state === 'active' && !s.users.some((u) => u.startsWith('LA1')),
            JSON.stringify({ users: s.users, errors: [...sa.errors, ...s.errors], la: laClosed.state, lb: lb.state }));
        await shot('L1-old-version');

        await upgrade();

        // ── L4 새 버전 ──
        await sleep(4000);
        win = app.windows()[0];
        f = await frameWith(['LB1', 'LB2'], 90000, '다시 로드한 창에서 LB 대화');
        await ready(f);
        const s2 = await snap(f);
        check('L4 구버전의 활성 대화(LB)가 탭으로 돌아온다 — 두 턴 그대로 · 보관한 LA는 섞이지 않는다 · 오류 없음',
            s2.newTab && s2.answers.some((a) => a.includes('완료 LB2')) && !s2.users.some((u) => u.startsWith('LA1')) && s2.errors.length === 0,
            JSON.stringify({ users: s2.users, errors: s2.errors, newTab: s2.newTab }));

        await f.click('#prompt-input');
        await f.fill('#prompt-input', '');
        const recalled = [];
        for (let i = 0; i < 3; i++) {
            await f.press('#prompt-input', 'ArrowUp');
            recalled.push((await f.inputValue('#prompt-input')).slice(0, 12));
        }
        await f.fill('#prompt-input', '');
        check('L4 ↑가 구버전의 입력 기록을 낸다 — LB2 → LB1 → LA1(워크스페이스 입력 기록)',
            recalled[0].startsWith('LB2') && recalled[1].startsWith('LB1') && recalled[2].startsWith('LA1'), JSON.stringify(recalled));

        await send(f, 'LB3 새 버전에서 이어서 [[T tools=1 id=LB3]]');
        const s3 = await turnDone(f, s2.ends.length);
        const lb2 = await waitFor(async () => { const m = metaOf('LB1'); return m && m.committed_turn >= 3 ? m : null; }, 30000, 'LB3 commit');
        check('L4 LB가 같은 대화 · 같은 SDK 세션으로 이어진다',
            lb2.conversation_id === lb.conversation_id && lb2.main_session_id === lb.main_session_id && s3.answers.some((a) => a.includes('완료 LB3')) && s3.errors.length === 0,
            JSON.stringify({ before: [lb.conversation_id, lb.main_session_id], after: [lb2.conversation_id, lb2.main_session_id], errors: s3.errors }));

        const h = await histRows(f, (r) => r.rows.some((x) => x.title.startsWith('LA1')) && r.rows.some((x) => x.title.startsWith('LB1')), '기록 목록에 LA · LB');
        info('L4 history', h);
        const rowA = h.rows.find((x) => x.title.startsWith('LA1'));
        const rowB = h.rows.find((x) => x.title.startsWith('LB1'));
        check('L4 기록 패널에 구버전 대화가 오른다 — LA는 이어갈 수 있는 보관 대화 · LB는 이 탭',
            /status-stored/.test(rowA.cls) && !rowA.why && /status-here/.test(rowB.cls), JSON.stringify(h.rows));
        await shot('L4-history');

        await f.locator('.hist-row', { hasText: 'LA1' }).locator('.hist-main').click();
        const fa = await frameWith(['LA1'], 60000, '기록에서 연 LA');
        await ready(fa);
        const sa2 = await snap(fa);
        check('L4 기록에서 연 LA — 구버전의 화면 사본(LA1 턴과 답)이 새 탭에 보인다 · LB는 섞이지 않는다 · 오류 없음',
            fa !== f && sa2.answers.some((a) => a.includes('완료 LA1')) && !sa2.users.some((u) => u.startsWith('LB')) && sa2.errors.length === 0,
            JSON.stringify({ users: sa2.users, errors: sa2.errors, sameFrame: fa === f }));
        await send(fa, 'LA2 보관했던 대화 이어서 [[T tools=1 id=LA2]]');
        const sa3 = await turnDone(fa, sa2.ends.length);
        const la2 = await waitFor(async () => { const m = metaOf('LA1'); return m && m.committed_turn >= 2 ? m : null; }, 30000, 'LA2 commit');
        check('L4 LA가 같은 대화 · 같은 SDK 세션으로 이어진다(구버전이 쓴 SDK 기록으로 서버 복원)',
            la2.conversation_id === la.conversation_id && la2.main_session_id === la.main_session_id && la2.state === 'active'
                && sa3.answers.some((a) => a.includes('완료 LA2')) && sa3.errors.length === 0,
            JSON.stringify({ before: [la.conversation_id, la.main_session_id], after: [la2.conversation_id, la2.main_session_id, la2.state], errors: sa3.errors }));
        check('L4 탭 둘 · 연결 둘', (await health()).sessions === 2, JSON.stringify(await health()));
        await shot('L4-reopened-LA');
    } catch (e) {
        check('드라이버 예외', false, (e && e.stack) || e);
        await shot('error');
    } finally {
        if (app) await app.close().catch(() => {});
        out({ done: true });
    }
}

(cfg.scenario === 'legacy' ? legacyMain : main)();
