#!/usr/bin/env node
/*
 * 구버전 세션 기록 고정 자료를 **그 버전의 실제 코드로** 만든다 — `test/legacy-transcripts.test.js`가 현재 코드로 읽는다.
 *
 * 손으로 만든 "옛 형식"은 지금 작성자가 이해한 옛 형식일 뿐이다. 여기서는 git의 그 커밋에서 `sdk-transcript-store.ts`와
 * `transcript-buffer.ts`를 꺼내 번들하고, 그 버전의 세션 기록 동기화(`sdk-transcript-sync.ts`)가 하던 순서로 부른다:
 *   create → (첫 메시지) turns_sent · title → 메인 기록 append → commit → 두 번째 메시지(그 턴의 줄은 commit 없이 append) →
 *   열린 턴이 진행 중일 때 화면 사본 저장 — VSCode를 둘째 턴 도중에 닫은 상태다
 * 화면 사본은 그 버전의 저장 방식 그대로다 — v1.0.34는 `screen.json` 하나에 열린 턴까지(`exportState`), v1.0.35 이후는
 * 끝난 턴(`screen.json`)과 열린 턴(`screen-open.json`)을 따로.
 *
 * 메인 기록 줄은 큰 정수 · 지수 표기를 담은 원문 문자열이다 — 다시 직렬화하면 바이트가 달라지므로 "줄은 불투명 문자열"(D3)을 함께 본다.
 *
 * 실행(리포 루트, git 기록이 있어야 한다 — 테스트는 이 스크립트 없이 만들어진 파일만 읽는다):
 *     node deepassist-vscode/test/fixtures/legacy-transcripts/generate.js
 */
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFileSync } = require('child_process');
const esbuild = require('esbuild');

const HERE = __dirname;
const VERSIONS = [
    { version: '1.0.34', commit: '41bcabb', split: false, title: false },
    { version: '1.3.2', commit: '25cb128', split: true, title: true },
];
const SERVER = 'ws://10.0.0.5:8000/ws';
const WORKSPACE = '/home/u/proj';
const SID = '11111111-2222-4333-8444-555555555555';
const T0 = Date.UTC(2026, 10, 1, 3, 0, 0);

function load(commit, rel, tmp) {
    const src = execFileSync('git', ['show', `${commit}:deepassist-vscode/src/${rel}`], { encoding: 'utf8' });
    const file = path.join(tmp, path.basename(rel));
    fs.writeFileSync(file, src);
    const built = esbuild.buildSync({ entryPoints: [file], bundle: true, format: 'cjs', platform: 'node', write: false });
    const mod = { exports: {} };
    new Function('module', 'exports', 'require', built.outputFiles[0].text)(mod, mod.exports, require);
    return mod.exports;
}

async function make({ version, commit, split, title }) {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), `legacy-${version}-`));
    const { SdkTranscriptStore } = load(commit, 'transcript/sdk-transcript-store.ts', tmp);
    const { TranscriptBuffer } = load(commit, 'providers/transcript-buffer.ts', tmp);
    let t = T0;
    const now = () => (t += 1000);
    const out = path.join(HERE, `v${version}`);
    fs.rmSync(out, { recursive: true, force: true });
    const store = new SdkTranscriptStore(out, now);
    const buf = new TranscriptBuffer({ now });

    const meta = await store.create(SERVER, WORKSPACE, version);
    const id = meta.conversation_id;
    const q1 = '첫 질문 — README를 읽어 줘';
    await store.update(id, { turns_sent: 1, ...(title ? { title: q1 } : {}) });
    buf.recordUser(q1, 'agent');
    buf.record({ type: 'tool_call_start', payload: { call_id: 'c1', tool_name: 'read', input: { path: 'README.md' } } });
    buf.record({ type: 'tool_call_update', payload: { call_id: 'c1', status: 'success', output: '# proj' } });
    buf.record({ type: 'agent_text', payload: { text: '답 1 — README는 한 줄입니다.', block_id: 'b1', channel: 'text' } });
    buf.record({ type: 'agent_complete', payload: { stopped: false } });

    const lines = [
        `{"type":"user","sessionId":"${SID}","uuid":"u1","message":{"role":"user","content":"${q1}"},"n":12345678901234567890}`,
        `{"type":"assistant","sessionId":"${SID}","uuid":"a1","message":{"role":"assistant","content":[{"type":"text","text":"답 1"}]},"cost":1.0e-7}`,
    ];
    const bytes = Buffer.byteLength(lines.map((l) => `${l}\n`).join(''));
    const ack = await store.append(id, { session_id: SID, offset: 0, next_offset: bytes, lines });
    if (!ack.ok) throw new Error(`append 실패 ${JSON.stringify(ack)}`);
    await store.commit(id, { client_turn: 1, resume_session_id: SID, complete: true, restorable: true, reason: '',
        files: [{ session_id: SID, size: bytes }] });

    const q2 = '두 번째 — 테스트를 돌려 줘';
    await store.update(id, { turns_sent: 2 });
    buf.recordUser(q2, 'agent');
    const line3 = `{"type":"user","sessionId":"${SID}","uuid":"u2","message":{"role":"user","content":"${q2}"}}`;
    const total = bytes + Buffer.byteLength(`${line3}\n`);
    const ack2 = await store.append(id, { session_id: SID, offset: bytes, next_offset: total, lines: [line3] });
    if (!ack2.ok) throw new Error(`append 실패 ${JSON.stringify(ack2)}`);
    buf.record({ type: 'agent_text', payload: { text: '테스트를 돌리는 중', block_id: 'b2', channel: 'text' } });
    if (split) {
        await store.writeScreen(id, buf.exportHistory());
        await store.writeScreenOpen(id, buf.exportOpen());
    } else {
        await store.writeScreen(id, buf.exportState());
    }
    fs.rmSync(tmp, { recursive: true, force: true });
    fs.writeFileSync(path.join(out, 'expect.json'), JSON.stringify({
        version, commit, conversation_id: id, session_id: SID, server_url: SERVER, workspace: WORKSPACE,
        main_bytes: total, committed_bytes: bytes, prompts: [q1, q2], title: title ? q1 : '',
    }, null, 1) + '\n');
    console.log(`v${version}(${commit}) → ${path.relative(process.cwd(), out)} · ${id}`);
}

(async () => {
    for (const v of VERSIONS) await make(v);
})().catch((e) => { console.error(e); process.exit(1); });
