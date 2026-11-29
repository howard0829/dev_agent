/*
 * `vscode` 모듈 최소 스텁 — 확장 호스트 없이 순수 로직을 돌리기 위한 것.
 *
 * ⚠ 이 스텁은 **호출 계약을 고정하는 용도**다. VSCode의 실제 동작(확장 설치·리로드·
 *   진행 알림 렌더)을 여기에 기대어 "검증됐다"고 하지 말 것 — 그건 가짜 통과다.
 *   여기서 확인할 수 있는 것은 "우리 코드가 무엇을 어떤 인자로 부르는가"까지다.
 *
 * esbuild의 onResolve 플러그인으로 `import * as vscode from 'vscode'`를 이 파일로 돌린다.
 */
const fs = require('fs');
const path = require('path');

class Uri {
    constructor(fsPath) { this.fsPath = fsPath; this.scheme = 'file'; }
    static file(p) { return new Uri(p); }
    static parse(s) { const u = new Uri(s); u.scheme = String(s).split(':')[0]; return u; }
    static from(c) { const u = new Uri(c.path); u.scheme = c.scheme; u.query = c.query || ''; return u; }
    static joinPath(base, ...parts) { return new Uri(path.join(base.fsPath, ...parts)); }
    toString() { return this.fsPath; }
}

/** 실물과 같이 `dispose()`를 부르면 넘겨받은 함수를 실행한다. */
class Disposable {
    constructor(fn) { this._fn = fn; }
    dispose() { if (this._fn) { const fn = this._fn; this._fn = null; fn(); } }
}

const FileType = { Unknown: 0, File: 1, Directory: 2, SymbolicLink: 64 };
const ProgressLocation = { SourceControl: 1, Window: 10, Notification: 15 };

/** 테스트가 읽고 조작하는 기록장. */
const state = {
    calls: [],              // executeCommand 호출 기록 [{command, args}]
    executeThrows: null,    // 설정하면 executeCommand가 그 메시지로 throw
    picks: [],              // showXxxMessage가 차례로 돌려줄 선택값
    messages: [],           // 표시된 메시지 [{kind, text, items}]
    clipboard: '',
    opened: [],             // openExternal 대상
    progress: [],           // 진행률 메시지
    progressTitles: [],     // withProgress로 뜬 알림 제목(무표시 구간 검증용)
    config: {},             // 설정값 {'gtas.autoUpdate': 'auto', ...}
};

function takePick() { return state.picks.length ? state.picks.shift() : undefined; }

const vscode = {
    Uri, FileType, ProgressLocation, Disposable,
    workspace: {
        fs: {
            async createDirectory(uri) { await fs.promises.mkdir(uri.fsPath, { recursive: true }); },
            async writeFile(uri, bytes) { await fs.promises.writeFile(uri.fsPath, bytes); },
            async readFile(uri) { return new Uint8Array(await fs.promises.readFile(uri.fsPath)); },
            async delete(uri) { await fs.promises.rm(uri.fsPath, { recursive: true, force: true }); },
            async readDirectory(uri) {
                const out = [];
                for (const e of await fs.promises.readdir(uri.fsPath, { withFileTypes: true })) {
                    out.push([e.name, e.isDirectory() ? FileType.Directory : FileType.File]);
                }
                return out;
            },
        },
        getConfiguration(section) {
            return {
                get(key, dflt) {
                    const full = section ? `${section}.${key}` : key;
                    return Object.prototype.hasOwnProperty.call(state.config, full)
                        ? state.config[full] : dflt;
                },
            };
        },
    },
    window: {
        async withProgress(opts, task) {
            state.progressTitles.push((opts && opts.title) || '');
            const progress = { report: (r) => state.progress.push(r) };
            const token = {
                isCancellationRequested: false,
                onCancellationRequested() { return { dispose() {} }; },
            };
            return task(progress, token);
        },
        async showInformationMessage(text, ...items) {
            state.messages.push({ kind: 'info', text, items });
            return takePick();
        },
        async showWarningMessage(text, ...items) {
            state.messages.push({ kind: 'warn', text, items });
            return takePick();
        },
        async showErrorMessage(text, ...items) {
            state.messages.push({ kind: 'error', text, items });
            return takePick();
        },
        createOutputChannel() {
            return { appendLine() {}, append() {}, show() {}, clear() {}, dispose() {} };
        },
        createStatusBarItem() {
            return { show() {}, hide() {}, dispose() {}, text: '', tooltip: '', command: '' };
        },
    },
    commands: {
        async executeCommand(command, ...args) {
            state.calls.push({ command, args });
            if (state.executeThrows) throw new Error(state.executeThrows);
        },
    },
    env: {
        /** 설치본 경로 유추의 출발점. 테스트는 기본적으로 비워 PATH 탐색만 태운다. */
        appRoot: '',
        clipboard: { async writeText(t) { state.clipboard = t; } },
        async openExternal(uri) { state.opened.push(String(uri)); return true; },
    },
    /** 상태바 정렬 상수. 값은 실물과 같다(Left=1 · Right=2). */
    StatusBarAlignment: { Left: 1, Right: 2 },
    /** 확장 실행 모드. 값은 실물과 같다(Production=1 · Development=2 · Test=3). */
    ExtensionMode: { Production: 1, Development: 2, Test: 3 },
};

vscode.__state = state;
vscode.__reset = () => {
    state.calls = []; state.executeThrows = null; state.picks = [];
    state.messages = []; state.clipboard = ''; state.opened = []; state.progress = [];
    state.progressTitles = [];
    state.config = {};
    vscode.env.remoteName = undefined;
};

module.exports = vscode;
