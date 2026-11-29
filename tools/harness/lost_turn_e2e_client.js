#!/usr/bin/env node
/*
 * tools/harness/lost_turn_e2e.py가 띄우는 클라 — 실제 WSClient · 실제 ChatController · 실제 Chromium의 실제 webview(실제 marked/DOMPurify).
 * 가운데에 손실 주입 WS 프록시를 둔다(메시지 삭제 · 좀비 연결 · pong 변조). VSCode 자체와 extension.ts는 없다 —
 * extension.ts의 배선 중 이 검증에 걸린 줄(서버 프레임 → 컨트롤러, agent_complete 후속, 연결선 셋)을 그대로 재현한다.
 *
 * stdin: JSON 한 줄 = 명령 {id, cmd, ...}  /  stdout: JSON 한 줄 = 응답 {id, ok, ...}
 */
const path = require('path');
const fs = require('fs');
const os = require('os');
const readline = require('readline');
const cfg = JSON.parse(process.argv[2]);
const EXT = cfg.ext;
const { loadTs } = require(path.join(EXT, 'test', 'helpers', 'load-ts.js'));
const WebSocket = require(path.join(EXT, 'node_modules', 'ws'));
let chromium;
try { ({ chromium } = require('playwright')); } catch (_) { ({ chromium } = require(cfg.playwright)); }

const WS = loadTs('connection/ws-client.ts');
const CC = loadTs('providers/chat-controller.ts');
CC.vscode.workspace.workspaceFolders = [{ uri: { fsPath: cfg.workspace } }];
const origLog = console.log;
console.log = () => {};
const warnings = [];
console.warn = (...a) => warnings.push(a.map(String).join(' ').slice(0, 200));
console.error = (...a) => warnings.push('ERR ' + a.map(String).join(' ').slice(0, 200));

/* ───────── 손실 주입 프록시 ───────── */
const proxy = {
    upstream: cfg.upstream, dropNext: {}, forcePongFalse: false, zombie: false,
    c2s: {}, s2c: {}, dropped: [], pairs: new Set(),
};
const wss = new WebSocket.Server({ host: '127.0.0.1', port: 0 });
let proxyPort = 0;
wss.on('connection', (cs, req) => {
    const headers = {};
    for (const [k, v] of Object.entries(req.headers)) if (k.startsWith('x-gtas-')) headers[k] = v;
    const us = new WebSocket(proxy.upstream, { headers });
    const pair = { cs, us };
    proxy.pairs.add(pair);
    const queue = [];
    us.on('open', () => { for (const m of queue.splice(0)) us.send(m); });
    cs.on('message', (data) => {
        let text = data.toString();
        let m = null;
        try { m = JSON.parse(text); } catch (_) { }
        const t = m && m.type;
        proxy.c2s[t] = (proxy.c2s[t] || 0) + 1;
        if (t && proxy.dropNext[t] > 0) {
            proxy.dropNext[t] -= 1;
            proxy.dropped.push({ t: Date.now(), type: t });
            return;
        }
        if (proxy.zombie) return;
        if (proxy.stripPingSeq && t === 'ping' && m.payload) { delete m.payload.seq; text = JSON.stringify(m); }
        if (us.readyState === WebSocket.OPEN) us.send(text); else queue.push(text);
    });
    us.on('message', (data) => {
        let text = data.toString();
        let m = null;
        try { m = JSON.parse(text); } catch (_) { }
        const t = m && m.type;
        proxy.s2c[t] = (proxy.s2c[t] || 0) + 1;
        if (proxy.stripPong && t === 'pong') { m.payload = {}; text = JSON.stringify(m); }
        if (proxy.forcePongFalse && t === 'pong' && m.payload && 'turn_running' in m.payload) {
            m.payload.turn_running = false;
            text = JSON.stringify(m);
        }
        if (cs.readyState === WebSocket.OPEN) cs.send(text);
    });
    const abnormal = (c) => !c || c === 1005 || c === 1006 || c === 1015;
    us.on('close', (code) => { if (proxy.zombie) return; if (abnormal(code)) cs.terminate(); else if (cs.readyState === WebSocket.OPEN) cs.close(code); });
    us.on('error', () => { if (!proxy.zombie) cs.terminate(); });
    cs.on('close', () => { proxy.pairs.delete(pair); try { us.close(); } catch (_) { } });
    cs.on('error', () => { });
});

/* ───────── 실제 Chromium에 올릴 실제 webview 페이지 ───────── */
function buildPage(dir) {
    const CHAT = path.join(EXT, 'webview', 'chat'), SHARED = path.join(EXT, 'webview', 'shared'), LIB = path.join(EXT, 'webview', 'lib');
    for (const [src, name] of [[path.join(LIB, 'marked.min.js'), 'marked.min.js'], [path.join(LIB, 'purify.min.js'), 'purify.min.js'],
        [path.join(SHARED, 'markdown.js'), 'markdown.js'], [path.join(CHAT, 'progress.js'), 'progress.js'],
        [path.join(CHAT, 'diff-renderer.js'), 'diff-renderer.js'], [path.join(CHAT, 'history.js'), 'history.js'], [path.join(CHAT, 'main.js'), 'main.js'],
        [path.join(SHARED, 'contrast.js'), 'contrast.js'], [path.join(SHARED, 'theme.css'), 'theme.css'], [path.join(CHAT, 'styles.css'), 'styles.css']]) fs.copyFileSync(src, path.join(dir, name));
    if (cfg.mainOverride) fs.copyFileSync(cfg.mainOverride, path.join(dir, 'main.js'));
    let html = fs.readFileSync(path.join(CHAT, 'index.html'), 'utf8')
        .replace(/<meta http-equiv="Content-Security-Policy"[^>]*>/, '')
        .replace('{{THEME_CSS}}', 'theme.css').replace('{{STYLES_CSS}}', 'styles.css')
        .replace('{{LIB_MARKED}}', 'marked.min.js').replace('{{LIB_PURIFY}}', 'purify.min.js').replace('{{CONTRAST_JS}}', 'contrast.js').replace('{{SHARED_MARKDOWN}}', 'markdown.js')
        .replace('{{PROGRESS_JS}}', 'progress.js').replace('{{DIFF_RENDERER_JS}}', 'diff-renderer.js').replace('{{HISTORY_JS}}', 'history.js').replace('{{MAIN_JS}}', 'main.js');
    const left = html.match(/\{\{[A-Z_]+\}\}/g);
    if (left) throw new Error('치환하지 못한 자리표시자: ' + left.join(','));
    const file = path.join(dir, 'chat.html');
    fs.writeFileSync(file, html);
    return file;
}

/* ───────── 스택(클라 하나) ───────── */
const stacks = [];
let browser = null;
let pageFile = null;

async function makeStack(i) {
    const logs = [];
    const log = (m) => logs.push(`${Date.now()}|${m}`);
    const events = [];
    const settings = { get: (k, d) => (k === 'llmProvider' ? 'vLLM' : k === 'providerConfigs' ? { vLLM: { model: cfg.model } } : d) };
    const client = new WS.mod.WSClient(`ws://127.0.0.1:${proxyPort}/ws`, '', undefined, settings);
    client.setIdentity({ employeeNo: `E2E${i}`, userName: 'e2e', department: 'qa', status: 'ok' });
    let turnEnded = 0;
    const ctl = new CC.mod.ChatController(client, () => {}, () => {}, () => {}, () => {}, () => {}, log);
    ctl.setTurnLostHandler(() => { turnEnded += 1; });
    const onTurnEnded = () => { turnEnded += 1; };

    const ctx = await browser.newContext();
    const page = await ctx.newPage();
    const jsErrors = [];
    page.on('pageerror', (e) => jsErrors.push(String(e.message || e).slice(0, 200)));
    await page.addInitScript(() => {
        window.acquireVsCodeApi = () => ({ postMessage: (m) => window.__toExt(JSON.parse(JSON.stringify(m))), getState: () => null, setState: () => { } });
    });
    let listener = null;
    await page.exposeFunction('__toExt', (m) => { if (listener) return listener(m); });
    let q = Promise.resolve();
    const webview = {
        postMessage(m) {
            const c = JSON.parse(JSON.stringify(m));
            q = q.then(() => page.evaluate((x) => window.dispatchEvent(new MessageEvent('message', { data: x })), c)).catch((e) => jsErrors.push('post:' + e.message));
            return Promise.resolve(true);
        },
        onDidReceiveMessage(fn) { listener = fn; return { dispose() { } }; },
    };
    ctl.attach(webview);

    const fwd = (t) => client.on(t, (msg) => ctl.postMessage(msg));
    ['agent_text', 'progress_update', 'tool_call_start', 'tool_call_update', 'agent_activity', 'finding_added', 'phase_enter', 'phase_exit',
        'modified_file_diff', 'approval_request', 'approval_resolved', 'clarification_request'].forEach(fwd);
    client.on('status_update', (msg) => { log(msg.payload.message || ''); ctl.postMessage(msg); });
    client.on('steer_status', (msg) => {
        const p = msg.payload || {};
        if (p.state === 'rejected' || p.state === 'dropped') log(`추가 지시 ${p.state}: id=${p.id || '-'} reason=${p.reason || '-'}`);
        ctl.postMessage(msg);
    });
    client.on('error', (msg) => { log(`❌ ${(msg.payload || {}).message || ''} (code=${(msg.payload || {}).code || ''})`); ctl.postMessage(msg); });
    client.on('agent_complete', (msg) => { events.push({ t: Date.now(), type: 'agent_complete' }); ctl.postMessage(msg); onTurnEnded(); });
    client.on('session_init', (msg) => { events.push({ t: Date.now(), type: 'session_init' }); ctl.setApps(msg.payload.apps || []); ctl.postMessage(msg); });
    client.on('tool_request', async (msg) => {
        const p = msg.payload;
        const out = Array.from({ length: 20 }, (_, n) => `${String(n + 1).padStart(6)}\tline ${n + 1}`).join('\n');
        client.send('tool_result', p.id, { output: out, success: true, duration: 0.01 });
    });
    client.onConnectionChange((info) => { events.push({ t: Date.now(), type: info.connected ? 'connected' : 'disconnected' }); ctl.notifyConnection(info); });
    client.setTurnProbe(() => ctl.openTurnId());
    const stats = { running: 0, notRunning: 0 };
    client.onServerTurnState(({ turn, running }) => { if (running) stats.running += 1; else stats.notRunning += 1; ctl.noteServerTurnState(turn, running); });

    await page.goto('file://' + pageFile);
    const st = { i, client, ctl, page, logs, events, jsErrors, ctx, stats, get turnEnded() { return turnEnded; }, healOff: false };
    stacks[i] = st;
    return st;
}

const WEBSTATE = () => {
    const $ = (s) => document.querySelector(s), $$ = (s) => Array.from(document.querySelectorAll(s));
    const segs = $$('.agent-seg');
    return {
        sendLabel: ($('#send-btn') || {}).textContent, stopActive: !!$('#stop-btn') && $('#stop-btn').classList.contains('active'),
        inputDisabled: !!$('#prompt-input') && $('#prompt-input').disabled,
        errorCards: $$('.message.error').map((e) => e.textContent.slice(0, 400)),
        turnEnds: $$('.turn-end').map((e) => e.dataset.outcome),
        lastAgent: segs.length ? (segs[segs.length - 1].dataset.raw || '').slice(0, 80) : '',
        userMsgs: $$('.message.user').length || $$('[class*="user"]').length,
        chips: $$('.steer-seg').map((e) => `${e.dataset.state}:${(e.querySelector('.steer-state') || {}).textContent}`),
    };
};

async function handle(cmd) {
    const st = stacks[cmd.s || 0];
    switch (cmd.cmd) {
        case 'init': {
            if (!proxyPort) { await new Promise((r) => (wss.address() ? r() : wss.once('listening', r))); proxyPort = wss.address().port; }
            browser = await chromium.launch({ args: ['--no-sandbox'] });
            const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'e2e-page-'));
            pageFile = buildPage(dir);
            for (let i = 0; i < (cmd.n || 1); i++) await makeStack(i);
            return { proxyPort, stacks: stacks.length };
        }
        case 'connect': {
            await st.client.connect();
            for (let k = 0; k < 100 && !st.events.some((e) => e.type === 'session_init'); k++) await new Promise((r) => setTimeout(r, 50));
            await new Promise((r) => setTimeout(r, 300));
            return { sessionInit: st.events.some((e) => e.type === 'session_init') };
        }
        case 'say': {
            await st.page.fill('#prompt-input', cmd.text);
            await st.page.click('#send-btn');
            return {};
        }
        case 'stop': await st.page.click('#stop-btn'); return {};
        case 'state': {
            const web = await st.page.evaluate(WEBSTATE);
            return { web, jsErrors: st.jsErrors.slice(), openTurn: st.ctl.openTurnId(), completes: st.events.filter((e) => e.type === 'agent_complete').length,
                connected: st.client.isConnected, stats: st.stats, ev: st.events.slice(-6).map((e) => e.type) };
        }
        case 'logs': { const l = st.logs.splice(0); return { logs: l, warnings: warnings.splice(0) }; }
        case 'proxy': {
            if (cmd.dropNext) proxy.dropNext = { ...proxy.dropNext, ...cmd.dropNext };
            if ('forcePongFalse' in cmd) proxy.forcePongFalse = !!cmd.forcePongFalse;
            if ('zombie' in cmd) proxy.zombie = !!cmd.zombie;
            if ('stripPong' in cmd) proxy.stripPong = !!cmd.stripPong;
            if ('stripPingSeq' in cmd) proxy.stripPingSeq = !!cmd.stripPingSeq;
            if (cmd.upstream) proxy.upstream = cmd.upstream;
            return { c2s: proxy.c2s, s2c: proxy.s2c, dropped: proxy.dropped.length };
        }
        case 'cutAll': { for (const p of proxy.pairs) { try { p.cs.terminate(); } catch (_) { } } return {}; }
        case 'ping': {
            st.client.pingIntervalMs = cmd.interval; st.client.livenessTickMs = cmd.tick; st.client.startPingPong();
            return {};
        }
        case 'healOff': { st.client.onServerTurnState(null); st.healOff = true; return {}; }
        case 'inject': { st.ctl.postMessage({ type: cmd.type, payload: cmd.payload }); return {}; }
        case 'quit': { try { await browser.close(); } catch (_) { } setTimeout(() => process.exit(0), 50); return {}; }
        default: throw new Error('모르는 명령 ' + cmd.cmd);
    }
}

const rl = readline.createInterface({ input: process.stdin });
rl.on('line', async (line) => {
    let cmd;
    try { cmd = JSON.parse(line); } catch (_) { return; }
    try {
        const r = await handle(cmd);
        process.stdout.write(JSON.stringify({ id: cmd.id, ok: true, ...r }) + '\n');
    } catch (e) {
        process.stdout.write(JSON.stringify({ id: cmd.id, ok: false, error: String(e && e.stack || e).slice(0, 600) }) + '\n');
    }
});
process.stdout.write(JSON.stringify({ id: 0, ok: true, ready: true }) + '\n');
