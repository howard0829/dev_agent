#!/usr/bin/env node
/*
 * 이미지 입력 실검증용 가짜 클라 — **실제 확장 코드**로 위임 도구를 실행한다(tools/harness/image_e2e.py가 띄운다).
 *
 * 확장에서 그대로 가져오는 것: `ToolExecutor`(Read의 이미지 분기 포함) · `capToolResult` · `parseImageSupport` ·
 * `savePastedImage`(2단계 — 있으면). 흉내 내는 것: WS 연결 · `user_message` · `tool_result` 봉투(ws-client.ts `send`와 같은
 * `{type, payload: {...result, id}}`). VSCode는 띄우지 않는다(`vscode`는 test/helpers의 스텁).
 *
 * 입력: argv[2] = JSON {url, workspace, prompt, attached_paths, model, emp, paste?: {file, dir},
 *       turns?: [{prompt, attached, model}], steer?: {prompt, delay_ms}} — steer는 첫 도구 요청 뒤 delay_ms에 user_steer로 보낸다 — turns를 주면 한 연결(= 한 대화)에서 차례로 보낸다(턴마다 모델을 바꿀 수 있다)
 * 출력: 한 줄에 JSON 하나 — {"ev": "session_init" | "tool" | "status" | "error" | "text" | "done" | "closed", ...}
 */
const path = require('path');
const fs = require('fs');

const EXT = path.resolve(__dirname, '..', '..', 'deepassist-vscode');
const { loadTs } = require(path.join(EXT, 'test', 'helpers', 'load-ts.js'));
const WebSocket = require(path.join(EXT, 'node_modules', 'ws'));

const args = JSON.parse(process.argv[2]);
const { mod: EX } = loadTs('executor/tool-executor.ts');
const { mod: CAP } = loadTs('util/tool-result-cap.ts');
const { mod: SNIFF } = loadTs('util/image-sniff.ts');
const out = (obj) => process.stdout.write(JSON.stringify(obj) + '\n');

async function main() {
    const executor = new EX.ToolExecutor(args.workspace);
    let attached = args.attached_paths || [];
    if (args.paste) {
        const { mod: PASTE } = loadTs('util/pasted-images.ts');
        const raw = fs.readFileSync(args.paste.file);
        const saved = await PASTE.savePastedImage(args.paste.dir, { media_type: args.paste.media_type, data: raw.toString('base64') },
            args.paste.max_bytes || 5 * 1024 * 1024);
        out({ ev: 'pasted', ok: saved.ok, path: saved.path, reason: saved.reason });
        if (saved.ok) attached = [...attached, saved.path];
    }
    const headers = { 'x-gtas-employee-no': args.emp || 'E2E01', 'x-gtas-user-name': 'harness', 'x-gtas-department': 'qa',
        'x-gtas-identity-status': 'ok' };
    const ws = new WebSocket(args.url, { headers, maxPayload: 0 });
    const send = (type, payload) => ws.send(JSON.stringify({ type, payload }));
    let texts = '';
    const turns = args.turns || [{ prompt: args.prompt, attached, model: args.model }];
    let turn = 0;
    const sendTurn = () => {
        const t = turns[turn];
        send('user_message', { prompt: t.prompt, app: '', workspace: args.workspace, os: 'linux', mode: 'agent',
            provider_config: { provider: 'vLLM', model: t.model || args.model }, conversation_history: [],
            attached_paths: turn === 0 && !args.turns ? attached : (t.attached || []), active_file: null,
            attached_snippets: [], client_turn: turn + 1 });
    };
    ws.on('message', async (buf) => {
        const msg = JSON.parse(buf.toString());
        const p = msg.payload || {};
        if (msg.type === 'session_init') {
            const support = SNIFF.parseImageSupport(p.config || {});
            executor.setImageSupport(support);
            out({ ev: 'session_init', image_support: support });
            send('workspace_metadata', { client_version: 'e2e', client_os: 'linux' });
            sendTurn();
        } else if (msg.type === 'steer_status') {
            out({ ev: 'steer', state: p.state, reason: p.reason });
        } else if (msg.type === 'tool_request') {
            if (args.steer && !args.steer.sent) {
                args.steer.sent = true;
                setTimeout(() => send('user_steer', { id: require('crypto').randomUUID(), prompt: args.steer.prompt }), args.steer.delay_ms || 1000);
            }
            const result = await executor.execute(p);
            const capped = CAP.capToolResult(result);
            const frame = JSON.stringify({ type: 'tool_result', payload: { ...capped, id: p.id } });
            out({ ev: 'tool', tool: p.tool_name, file: (p.arguments || {}).file_path, success: result.success,
                image: result.image ? { media_type: result.image.media_type, bytes: result.image.bytes,
                    width: result.image.width, height: result.image.height } : null,
                output: String(result.output).slice(0, 200), frame_bytes: Buffer.byteLength(frame) });
            ws.send(frame);
        } else if (msg.type === 'status_update') {
            out({ ev: 'status', message: p.message, transient: !!p.transient });
        } else if (msg.type === 'error') {
            out({ ev: 'error', turn, code: p.code, message: String(p.message || '').slice(0, 300) });
        } else if (msg.type === 'agent_text') {
            texts += p.delta ? (p.text || '') : (p.text || '');
        } else if (msg.type === 'agent_complete') {
            out({ ev: 'done', turn, text: texts, response: String(p.response || '').slice(0, 300) });
            texts = '';
            turn += 1;
            if (turn < turns.length) sendTurn();
            else ws.close();
        }
    });
    ws.on('close', (code) => { out({ ev: 'closed', code }); process.exit(0); });
    ws.on('error', (e) => { out({ ev: 'ws_error', message: String(e) }); process.exit(1); });
    setTimeout(() => { out({ ev: 'timeout' }); process.exit(2); }, (args.timeout || 120) * 1000);
}

main().catch((e) => { out({ ev: 'crash', message: String(e && e.stack || e) }); process.exit(3); });
