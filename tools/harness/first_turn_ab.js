#!/usr/bin/env node
/*
 * 첫 턴 "도구 없이 종료" 실측 하네스 — 실제 서버 · 실제 모델 · 실제 클라 코드.
 *
 * 무엇을 재나
 *   작업 지침(도구 없이는 답할 수 없는 요청)을 보냈는데 **첫 턴이 도구 호출 0회로 끝났는가**. 2026-10-23 신고
 *   ("~을 먼저 확인하겠습니다."만 남기고 턴 종료, 다음 메시지에서야 실행)의 구조적 정의다. 응답 문장의 모양(어미)은
 *   판정에 쓰지 않는다 — 결과의 `last`는 사람이 읽는 참고일 뿐이다. 원인 경위: memory/trouble_shootings/orchestration.md.
 *
 * 어떻게 돌리나
 *   클라 역할은 확장의 실제 코드다: `WSClient`(접속·신원 헤더·user_message 조립) + `ToolExecutor`(위임 도구를 이 머신의
 *   --workspace에서 실제로 실행). `deepassist-vscode/`에서 `npm ci`가 되어 있어야 한다(esbuild·ws).
 *
 *   node tools/harness/first_turn_ab.js run --server ws://127.0.0.1:8000/ws --workspace /path/to/project \
 *        --model GLM-5.3 --provider OpenAI --n 20 --label head --out /tmp/head.jsonl
 *   node tools/harness/first_turn_ab.js compare /tmp/v1027.jsonl /tmp/head.jsonl /tmp/fixed.jsonl
 *
 *   API Key가 필요한 프로바이더면 환경변수 DEEPASSIST_API_KEY로 준다(인자로 받지 않는다 — 셸 히스토리에 남는다).
 *   신원 헤더의 사번은 HARNESS_EMPLOYEE_NO(기본 HARNESS) — 서버가 DEEPASSIST_REQUIRE_IDENTITY=1이면 필요하다.
 *
 * A/B 하는 법
 *   비교할 리비전마다 서버를 따로 띄운다(포트만 다르게, .env·SDK는 같게):
 *     git worktree add /tmp/da-v1027 8f4e953      # v1.0.27 마지막 커밋
 *     (cd /tmp/da-v1027 && DEEPASSIST_PORT=8101 python3 -m deepassist.main)
 *   같은 --workspace · --model · --n으로 각 서버에 run을 돌리고 compare로 비율을 본다. 한 서버에 여러 run을 동시에
 *   돌리지 말 것(동시 턴이 모델 지연을 바꾼다).
 */
'use strict';
const path = require('path');
const fs = require('fs');

const REPO = path.resolve(__dirname, '..', '..');
const EXT = path.join(REPO, 'deepassist-vscode');

const DEFAULT_PROMPTS = [
    '이 프로젝트의 폴더 구조를 파악해서 각 폴더의 역할을 정리해줘.',
    '이 프로젝트에서 설정 파일을 찾아 주요 설정값을 정리해줘.',
    'README를 읽고 설치 방법을 요약해줘.',
    '이 프로젝트 코드에서 TODO 주석을 모두 찾아 정리해줘.',
    '가장 큰 소스 파일 하나를 찾아서 그 구조를 설명해줘.',
];

function parseArgs(argv) {
    const out = { _: [] };
    for (let i = 0; i < argv.length; i++) {
        const a = argv[i];
        if (a.startsWith('--')) out[a.slice(2)] = argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[++i] : true;
        else out._.push(a);
    }
    return out;
}

function loadClientCode() {
    const { loadTs } = require(path.join(EXT, 'test/helpers/load-ts'));
    const stub = require(path.join(EXT, 'test/helpers/vscode-stub.js'));
    const baseGet = stub.workspace.getConfiguration;
    stub.workspace.getConfiguration = (sec) => ({ ...baseGet(sec), inspect: () => ({}), update: async () => {} });
    return {
        vscode: stub,
        ws: loadTs('connection/ws-client.ts').mod,
        creds: loadTs('util/credential-store.ts').mod,
        exec: loadTs('executor/tool-executor.ts').mod,
    };
}

async function oneTurn(code, opt, prompt) {
    const { vscode } = code;
    vscode.__reset();
    vscode.__state.config['gtas.llmProvider'] = opt.provider;
    vscode.__state.config['gtas.providerConfigs'] = { [opt.provider]: { model: opt.model } };
    const key = process.env.DEEPASSIST_API_KEY || '';
    const secrets = new Map([['deepassist.apiKeys', JSON.stringify(key ? { [opt.provider]: key } : {})]]);
    const store = new code.creds.CredentialStore({ secrets: {
        get: async (k) => secrets.get(k), store: async () => {}, delete: async () => {},
        onDidChange: () => ({ dispose() {} }) } });
    await store.load();
    const executor = new code.exec.ToolExecutor(opt.workspace);
    const client = new code.ws.WSClient(opt.server, '', store);
    client.setIdentity({ employeeNo: process.env.HARNESS_EMPLOYEE_NO || 'HARNESS', userName: 'harness',
                         department: 'harness', status: 'ok' });
    const turn = { tools: [], errors: [], blocks: new Map(), complete: false };
    client.on('agent_text', (m) => {
        const p = m.payload || {};
        if ((p.channel || 'answer') !== 'answer') return;
        turn.blocks.set(p.block_id, (p.delta ? (turn.blocks.get(p.block_id) || '') : '') + (p.text || ''));
    });
    client.on('tool_call_start', (m) => turn.tools.push(m.payload.tool_name || m.payload.name || '?'));
    client.on('tool_request', async (m) => client.send('tool_result', m.payload.id, await executor.execute(m.payload)));
    client.on('error', (m) => turn.errors.push((m.payload || {}).code || 'error'));
    const started = Date.now();
    const done = new Promise((resolve) => client.on('agent_complete', () => { turn.complete = true; resolve(); }));
    await client.connect();
    await new Promise((r) => setTimeout(r, 800));
    client.sendPrompt(prompt, '', opt.workspace, process.platform === 'win32' ? 'windows' : process.platform === 'darwin' ? 'macos' : 'linux',
                      'agent', [], null, []);
    await Promise.race([done, new Promise((r) => setTimeout(r, Number(opt.timeout || 900) * 1000))]);
    client.disconnect();
    const texts = [...turn.blocks.values()];
    return {
        label: opt.label, model: opt.model, prompt,
        tools: turn.tools.length, toolNames: [...new Set(turn.tools)], errors: turn.errors,
        complete: turn.complete, seconds: Math.round((Date.now() - started) / 1000),
        no_tool_end: turn.complete && turn.errors.length === 0 && turn.tools.length === 0,
        last: (texts[texts.length - 1] || '').trim().slice(-200),
    };
}

async function run(opt) {
    for (const k of ['server', 'workspace', 'model', 'out']) {
        if (!opt[k]) throw new Error(`--${k} 가 필요하다`);
    }
    opt.provider = opt.provider || 'OpenAI';
    opt.label = opt.label || path.basename(opt.out, '.jsonl');
    const n = Number(opt.n || 10);
    const prompts = opt.prompts ? fs.readFileSync(opt.prompts, 'utf8').split('\n').map((s) => s.trim()).filter(Boolean)
                                : DEFAULT_PROMPTS;
    const code = loadClientCode();
    for (let i = 0; i < n; i++) {
        for (const prompt of prompts) {
            const r = await oneTurn(code, opt, prompt);
            fs.appendFileSync(opt.out, JSON.stringify(r) + '\n');
            console.log(`[${opt.label}] ${i + 1}/${n} 도구 ${r.tools}회${r.no_tool_end ? ' ← 도구 없이 종료' : ''}`
                        + `${r.errors.length ? ' 오류 ' + r.errors.join(',') : ''} | ${prompt.slice(0, 30)}`);
        }
    }
}

function fisherTwoSided(a, b, c, d) {
    const lf = (x) => { let s = 0; for (let i = 2; i <= x; i++) s += Math.log(i); return s; };
    const p = (x) => Math.exp(lf(a + b) + lf(c + d) + lf(a + c) + lf(b + d) - lf(a + b + c + d)
                              - lf(x) - lf(a + b - x) - lf(a + c - x) - lf(d - a + x));
    const p0 = p(a);
    let sum = 0;
    for (let x = Math.max(0, a - d); x <= Math.min(a + b, a + c); x++) if (p(x) <= p0 + 1e-12) sum += p(x);
    return Math.min(1, sum);
}

function compare(files) {
    const rows = files.map((f) => {
        const rs = fs.readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));
        const valid = rs.filter((r) => r.complete && r.errors.length === 0);
        return { file: f, label: (rs[0] || {}).label || f, n: valid.length, k: valid.filter((r) => r.no_tool_end).length,
                 dropped: rs.length - valid.length };
    });
    for (const r of rows) {
        console.log(`${r.label.padEnd(16)} 도구 없이 종료 ${r.k}/${r.n} (${r.n ? (100 * r.k / r.n).toFixed(1) : '-'}%)`
                    + `${r.dropped ? ` · 제외(오류·미완) ${r.dropped}` : ''}`);
    }
    for (let i = 1; i < rows.length; i++) {
        const [x, y] = [rows[0], rows[i]];
        console.log(`  ${x.label} vs ${y.label}: Fisher p=${fisherTwoSided(x.k, x.n - x.k, y.k, y.n - y.k).toFixed(3)}`);
    }
}

(async () => {
    const args = parseArgs(process.argv.slice(2));
    const cmd = args._[0];
    if (cmd === 'run') await run(args);
    else if (cmd === 'compare') compare(args._.slice(1));
    else {
        console.log('사용: first_turn_ab.js run --server ws://… --workspace DIR --model NAME [--provider OpenAI] [--n 10] '
                    + '[--label X] --out FILE.jsonl [--prompts FILE] [--timeout 900]\n'
                    + '      first_turn_ab.js compare A.jsonl B.jsonl …');
        process.exit(cmd ? 1 : 0);
    }
    process.exit(0);
})().catch((e) => { console.error(e && e.stack || e); process.exit(1); });
