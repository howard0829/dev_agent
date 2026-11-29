/**
 * DeepAssist 도구 실행기 — VSCode API + 클라이언트 OS의 native 파일시스템 활용
 *
 * 서버가 tool_request로 위임한 도구를 클라이언트에서 실행.
 *
 * 파일/탐색 도구 5종(Read/Write/Edit/Glob/Grep)도 클라이언트 위임으로
 * 활성화. Windows 경로 native 처리. 워크스페이스 외부 접근도 허용 (재앙 명령만
 * 차단하는 정책과 일관). Bash도 활성화 예정.
 *
 * VSCode-only 도구:
 *   - GetDiagnostics, GetSelection, RunInTerminal
 *   - GetOutline, FindSymbol, FindReferences, GoToDefinition
 *
 * 파일 시스템 도구:
 *   - Read, Write, Edit — fs/promises 직접 호출
 *   - Glob, Grep — JS 자체 구현 (Windows 호환, child_process 의존 없음)
 */

import * as vscode from 'vscode';
import * as fs from 'fs/promises';
import { createReadStream } from 'fs';
import * as readline from 'readline';
import * as path from 'path';
import * as cp from 'child_process';
import { fetch as undiciFetch } from 'undici';
// 사내 CA·프록시 dispatcher는 `util/http-dispatcher.ts`가 SSOT다(웹 도구와 신원 조회가 공유).
// 여기에 CA 조립을 되돌려 놓지 말 것 — 두 벌이 되면 한쪽만 고쳐도 아무 오류가 나지 않는다.
import { getProxyDispatcher } from '../util/http-dispatcher';
import { detectShell } from './shell-detector';
import { checkCatastrophic } from './dangerous-commands';
import {
    decodeFileBuffer, decodeHttpBody, decodeProcessOutput, trimIncompleteUtf8Tail,
    type DecodedFile,
} from './text-encoding';
import { sniffImage, type ImageSupport } from '../util/image-sniff';
import { TurnChanges } from './turn-changes';

/** 이미지 Read의 결과 필드(설계 D5) — 서버 `tools/delegated._image_block`이 읽는다. base64는 여기에만 싣는다. */
export interface ImageResult {
    media_type: string;
    data: string;
    bytes: number;
    width?: number;
    height?: number;
}

export interface ToolResult {
    output: string;
    success: boolean;
    duration: number;
    /** 도구 부수 효과. agent_complete의 modified_files 카드에 사용. */
    side_effects?: {
        modified_files?: string[];
        created_files?: string[];
        deleted_files?: string[];
        /**
         * 수정된 파일별 unified diff. Edit/Write/MultiEdit가 채움.
         * 키는 절대경로, 값은 unified diff 문자열 (`--- a/... +++ b/... @@ ... @@`).
         * 2주차 webview diff 카드 렌더링의 데이터 의존.
         */
        diffs?: Record<string, string>;
    };
    /** Read가 이미지 파일을 읽었을 때만. `output`에는 사람이 읽는 헤더 한 줄만 둔다. */
    image?: ImageResult;
}

/** 카드에 실을 파일 하나. `diff`가 없으면 서버가 보낸 diff를 쓴다. */
export interface TurnChangeFile {
    path: string;
    revertable: boolean;
    diff?: string;
}

/** 묻지 않고는 되돌릴 수 없는 이유 — 그 뒤 바뀜 · 저장하지 않은 편집 · 지워짐 · 턴 도중 다른 곳에서도 고침. */
export type ChangeConflict = 'changed' | 'dirty' | 'missing' | 'mixed';
export interface ChangeResult { ok: boolean; error?: string; conflict?: ChangeConflict }

const NO_RECORD = '변경 전 내용이 남아 있지 않습니다(창을 다시 열었거나 오래된 변경입니다). git 등으로 되돌리세요.';

function sameBytes(a: Buffer | null, b: Buffer | null): boolean {
    return a === null || b === null ? a === b : a.equals(b);
}

export class ToolExecutor {
    /** 턴마다 고친 파일의 전 · 후(되돌리기). 세션마다 하나다 — 탭끼리 공유하지 않는다(ADR-0017 · ADR-0019). */
    readonly changes: TurnChanges;
    // collectGlobMatches가 walk 예산(시간/방문수) 초과로 부분 결과를 반환했는지 — globFiles가 표기.
    private _lastGlobTruncated = false;

    /**
     * [P1] 실행 중인 위임 요청의 AbortController. 키=서버 tool_request의 id.
     *
     * 서버가 위임 왕복을 포기하면(턴 종료·중지·정산 유예 초과) `tool_cancel`을 보낸다.
     * 통지가 없던 시절엔 아무도 읽지 않을 빌드/검색을 사용자 PC가 끝까지 돌렸다.
     * 취소돼도 **결과는 그대로 되돌려 보낸다** — 서버가 부수효과(수정 파일/diff)만 흡수한다.
     */
    private _inflight: Map<string, { ctrl: AbortController; tool: string }> = new Map();

    /**
     * 중단 신호를 **실제로 반영하는** 도구. 나머지(Read/Write/Edit/VSCode API 계열)는
     * 밀리초 단위로 끝나거나 취소 가능한 API가 없어 신호를 받아도 의미가 없다.
     * cancel()이 이 목록을 근거로 정직한 결과를 돌려준다 — 로그가 사실과 어긋나지 않게.
     */
    private static readonly ABORTABLE = new Set(['Bash', 'Glob', 'Grep', 'WebSearch', 'WebFetch']);

    constructor(private workspace: string, onChangesEvicted?: () => void) {
        this.changes = new TurnChanges(onChangesEvicted);
    }

    /**
     * 서버의 이미지 입력 광고(`session_init.config.image_input`) — 연결 단위다. 광고가 없으면(null) Read는 종전대로
     * 이미지 파일을 바이너리로 거부한다. `extension.ts`가 session_init에서 세우고 끊기면 내린다(설계 D4).
     */
    private imageSupport: ImageSupport | null = null;

    setImageSupport(support: ImageSupport | null): void {
        this.imageSupport = support;
    }

    /**
     * 서버 tool_cancel 처리.
     *   'aborted'       — 중단 신호를 보냈고 해당 도구가 실제로 반영한다
     *   'not-abortable' — 실행 중이지만 중단할 수 없는 도구(즉답 계열). 곧 끝난다
     *   'not-found'     — 그 id의 실행이 없다(이미 완료)
     */
    cancel(requestId: string): 'aborted' | 'not-abortable' | 'not-found' {
        const entry = this._inflight.get(requestId);
        if (!entry) return 'not-found';
        if (!ToolExecutor.ABORTABLE.has(entry.tool)) return 'not-abortable';
        entry.ctrl.abort();
        return 'aborted';
    }

    /**
     * 연결이 끊겼을 때(재연결·서버 종료) 실행 중인 위임 도구를 **전부** 중단한다.
     *
     * 끊긴 뒤에는 서버가 `tool_cancel`을 보낼 수 없다 — 소켓이 없기 때문. 클라가 스스로
     * 정리하지 않으면, 결과를 받을 사람이 아무도 없는 빌드/검색이 사용자 PC에서 계속 돈다.
     * 반환값은 실제로 중단 신호를 보낸 개수.
     */
    cancelAll(): number {
        let n = 0;
        for (const { ctrl, tool } of this._inflight.values()) {
            if (!ToolExecutor.ABORTABLE.has(tool)) continue;
            try { ctrl.abort(); n++; } catch (_) { }
        }
        return n;
    }

    /**
     * fs/child I/O를 타임아웃으로 감싼다 — 행 걸린 fs(네트워크 마운트·죽은 심볼릭)에서 단일
     * 호출이 영영 안 끝나면 heartbeat 도구(Glob/Grep)가 서버 timeout 없이 무한 대기하던 갭 방어.
     * 초과 시 reject → 호출자가 그 항목만 스킵. (pending 원 호출은 leak되나 대기는 안 함.)
     */
    private _withTimeout<T>(p: PromiseLike<T>, ms: number, label: string): Promise<T> {
        return Promise.race([
            Promise.resolve(p),
            new Promise<never>((_, reject) =>
                setTimeout(() => reject(new Error(`${label}-timeout`)), ms)),
        ]);
    }

    /**
     * 이 턴이 고친 파일의 묶음을 닫아 카드에 실을 모양으로 내준다. 고친 것이 없으면 null.
     * `withDiffs`가 아니면 diff는 서버가 모르는 것(한 턴에 여러 번 고친 파일)만 싣는다 — 서버의 `agent_complete.diffs`와 중복하지 않게.
     */
    takeTurnChanges(withDiffs: boolean): { set: string; files: TurnChangeFile[] } | null {
        const taken = this.changes.take();
        if (!taken) return null;
        const files = Array.from(taken.files, ([p, c]): TurnChangeFile => {
            const f: TurnChangeFile = { path: p, revertable: c.before !== undefined };
            if (withDiffs || c.edits > 1) {
                f.diff = this._generateUnifiedDiff(c.before ? this._textOf(c.before) : '', this._textOf(c.after), p);
            }
            return f;
        });
        return { set: taken.set, files };
    }

    /** 비교 화면에 쓸 글 — BOM은 보이지 않게 뗀다. */
    _textOf(buf: Buffer | null | undefined): string {
        return buf ? decodeFileBuffer(buf).text : '';
    }

    /** 열려 있고 저장하지 않은 문서. */
    private _dirtyDoc(absPath: string): vscode.TextDocument | undefined {
        const target = vscode.Uri.file(absPath).fsPath;
        return vscode.workspace.textDocuments.find((d) => d.uri.fsPath === target && d.isDirty);
    }

    private async _diskBytes(absPath: string): Promise<Buffer | null> {
        try {
            return await fs.readFile(absPath);
        } catch (e: any) {
            if (e?.code === 'ENOENT') return null;
            throw e;
        }
    }

    /**
     * 이 턴의 변경을 되돌린다. 지금 파일이 그 턴 직후와 다르면 바꾸지 않고 `conflict`를 돌려준다 — 확장이 사용자에게 물은 뒤
     * `force`로 다시 부른다. 강행해도 되돌리기 직전 내용(저장하지 않은 편집 포함)은 `undo`에 남아 취소할 수 있다.
     */
    async revertChange(set: string, absPath: string, force = false): Promise<ChangeResult> {
        const c = this.changes.get(set, absPath);
        if (!c) return { ok: false, error: NO_RECORD };
        if (c.before === undefined) return { ok: false, error: '변경 전 내용을 읽지 못한 파일이라 되돌릴 수 없습니다.' };
        try {
            const current = await this._diskBytes(absPath);
            const dirty = this._dirtyDoc(absPath);
            if (c.reverted && !dirty && sameBytes(current, c.before)) return { ok: true };
            if (!force) {
                const conflict: ChangeConflict | undefined = dirty ? 'dirty'
                    : current === null ? (c.before === null ? undefined : 'missing')
                    : !current.equals(c.after) ? (sameBytes(current, c.before) ? undefined : 'changed')
                    : c.mixed ? 'mixed' : undefined;
                if (conflict) return { ok: false, conflict };
            }
            const undo = dirty ? Buffer.from(dirty.getText(), 'utf-8') : current;
            const res = await this._putBytes(absPath, c.before);
            if (!res.ok) return res;
            c.undo = !dirty && sameBytes(current, c.before) ? c.after : undo;
            c.revertedTo = await this._diskBytes(absPath);
            c.reverted = true;
            return { ok: true };
        } catch (e: any) {
            return { ok: false, error: e?.message || String(e) };
        }
    }

    /** 되돌리기를 취소한다. 되돌린 뒤 파일이 바뀌었으면 `conflict`다. */
    async restoreChange(set: string, absPath: string, force = false): Promise<ChangeResult> {
        const c = this.changes.get(set, absPath);
        if (!c) return { ok: false, error: NO_RECORD };
        if (!c.reverted || c.undo === undefined) return { ok: false, error: '되돌린 적이 없는 변경입니다.' };
        try {
            const current = await this._diskBytes(absPath);
            const dirty = this._dirtyDoc(absPath);
            if (!force) {
                if (dirty) return { ok: false, conflict: 'dirty' };
                if (!sameBytes(current, c.revertedTo ?? null)) return { ok: false, conflict: current === null ? 'missing' : 'changed' };
            }
            const res = await this._putBytes(absPath, c.undo);
            if (!res.ok) return res;
            c.reverted = false;
            return { ok: true };
        } catch (e: any) {
            return { ok: false, error: e?.message || String(e) };
        }
    }

    /**
     * 파일을 이 바이트로 만든다(`null`이면 지운다). 열린 문서가 있으면 편집기 버퍼까지 맞추고(`_writeFileSynced`), 저장할 때
     * 포매터 · 인코딩이 바이트를 바꿨으면 디스크에 원본 바이트를 다시 쓴다 — 되돌린 파일이 원본과 한 바이트라도 다르면 되돌린 것이 아니다.
     */
    private async _putBytes(absPath: string, bytes: Buffer | null): Promise<{ ok: true } | { ok: false; error: string }> {
        if (bytes === null) {
            const r = await this._deleteFileSynced(absPath);
            return r.ok ? { ok: true } : { ok: false, error: r.error || '파일을 지우지 못했습니다.' };
        }
        const target = vscode.Uri.file(absPath).fsPath;
        if (vscode.workspace.textDocuments.some((d) => d.uri.fsPath === target)) {
            const r = await this._writeFileSynced(absPath, this._textOf(bytes));
            if (!r.ok) return r;
            if (sameBytes(await this._diskBytes(absPath), bytes)) return { ok: true };
        } else {
            await fs.mkdir(path.dirname(absPath), { recursive: true });
        }
        return this._writeFileRobust(absPath, bytes);
    }

    async execute(req: { tool_name: string; arguments: Record<string, any>; id?: string }): Promise<ToolResult> {
        const start = Date.now();
        const abort = new AbortController();
        if (req.id) this._inflight.set(req.id, { ctrl: abort, tool: req.tool_name });

        try {

            let result: { output: string; success: boolean; side_effects?: ToolResult['side_effects']; image?: ImageResult };

            const args = req.arguments as any;
            switch (req.tool_name) {
                case 'GetDiagnostics':  result = await this.getDiagnostics(args); break;
                case 'GetSelection':    result = await this.getSelection(args); break;
                case 'RunInTerminal':   result = await this.runInTerminal(args); break;
                case 'GetOutline':      result = await this.getOutline(args); break;
                case 'FindSymbol':      result = await this.findSymbol(args); break;
                case 'FindReferences':  result = await this.findReferences(args); break;
                case 'GoToDefinition':  result = await this.goToDefinition(args); break;
                case 'Read':    result = await this.read(args); break;
                case 'Write':   result = await this.write(args); break;
                case 'Edit':    result = await this.edit(args); break;
                case 'MultiEdit': result = await this.multiEdit(args); break;
                case 'Glob':    result = await this.globFiles(args, abort.signal); break;
                case 'Grep':    result = await this.grep(args, abort.signal); break;
                case 'Bash':    result = await this.bash(args, abort.signal); break;
                case 'WebSearch': result = await this.webSearch(args, abort.signal); break;
                case 'WebFetch':  result = await this.webFetch(args, abort.signal); break;
                default:
                    result = { output: `알 수 없는 도구: ${req.tool_name}`, success: false };
            }

            return { ...result, duration: (Date.now() - start) / 1000 };
        } catch (e: any) {
            return {
                output: `도구 실행 오류 (${req.tool_name}): ${e.message}`,
                success: false,
                duration: (Date.now() - start) / 1000,
            };
        } finally {
            if (req.id) this._inflight.delete(req.id);
        }
    }

    /**
     * 파일 경로를 절대경로로 정규화. 워크스페이스 경계 검사 없음.
     * 절대경로면 그대로, 상대경로면 워크스페이스 기준으로 결합.
     * Windows의 D:\, Linux의 / 양쪽 모두 path.resolve가 native로 처리.
     */
    private resolvePath(filePath: string): string {
        return path.resolve(this.workspace || process.cwd(), filePath);
    }

    /**
     * 텍스트 파일 읽기 — 인코딩을 **판별해서** 디코딩한다.
     *
     * ⚠ `fs.readFile(p, 'utf-8')`을 직접 쓰지 말 것. 한국어 Windows에 흔한 CP949 소스를
     *   UTF-8로 오해석하면 한글이 U+FFFD()가 되고, 그 문자열로 Edit이 성공하면 쓰기가
     *   파일 전체를 UTF-8로 다시 써서 손상이 디스크에 확정된다(되돌리기로도 복구 불가).
     */
    private async _readTextFile(fullPath: string): Promise<DecodedFile> {
        return decodeFileBuffer(await fs.readFile(fullPath));
    }

    /**
     * 이미지 파일이면 이미지 결과를, 아니면 null(종전 텍스트 경로로 간다). 판별은 앞부분 64KB의 바이트로 한다(설계 D2).
     * 상한을 넘으면 파일 전체를 읽지 않고 이유를 돌려준다. 리사이즈하지 않는다 — CLI가 줄인다(설계 D8 · 0단계 실측).
     */
    private async _readImage(fullPath: string, size: number, support: ImageSupport) {
        const fh = await fs.open(fullPath, 'r');
        let head: Buffer;
        try {
            const buf = Buffer.alloc(Math.min(size, 64 * 1024));
            const { bytesRead } = await fh.read(buf, 0, buf.length, 0);
            head = buf.subarray(0, bytesRead);
        } finally {
            await fh.close();
        }
        const sniffed = sniffImage(head);
        if (!sniffed || !support.mediaTypes.includes(sniffed.mediaType)) return null;
        const kb = (n: number) => n >= 1024 * 1024 ? `${(n / (1024 * 1024)).toFixed(1)}MB` : `${Math.max(1, Math.round(n / 1024))}KB`;
        const dims = sniffed.width && sniffed.height ? ` · ${sniffed.width}×${sniffed.height}` : '';
        if (size > support.maxBytes) {
            return {
                output: `❌ 이미지가 상한을 넘습니다: ${fullPath} (${sniffed.mediaType}${dims} · ${kb(size)}, 최대 ${kb(support.maxBytes)}). `
                    + '더 작은 이미지로 저장하거나(해상도·품질을 낮춰), 필요한 부분만 잘라 다시 첨부하세요.',
                success: false,
            };
        }
        const raw = size <= head.length ? head : await fs.readFile(fullPath);
        const image: ImageResult = { media_type: sniffed.mediaType, data: raw.toString('base64'), bytes: raw.length };
        if (sniffed.width && sniffed.height) {
            image.width = sniffed.width;
            image.height = sniffed.height;
        }
        return { output: `🖼 ${fullPath} (이미지 ${sniffed.mediaType}${dims} · ${kb(raw.length)})`, success: true, image };
    }

    /** 파일 앞부분만 읽는다(대용량 파일의 인코딩 판별용). */
    private async _readHead(fullPath: string, bytes: number): Promise<Buffer> {
        const fh = await fs.open(fullPath, 'r');
        try {
            const buf = Buffer.alloc(bytes);
            const { bytesRead } = await fh.read(buf, 0, bytes, 0);
            return trimIncompleteUtf8Tail(buf.subarray(0, bytesRead));
        } finally {
            await fh.close();
        }
    }

    /** 쓰기 직전 BOM 복원. 판별 시 떼어낸 UTF-8 BOM을 잃지 않게 한다. */
    private _withBom(dec: DecodedFile, text: string): string {
        return dec.bom ? '\uFEFF' + text : text;
    }

    /** Read 헤더에 붙는 인코딩 경고. UTF-8이 아니면 **조용히 넘기지 않는다**. */
    private _encodingNote(dec: DecodedFile): string {
        if (dec.editable) return '';
        return ` ⚠ 인코딩 ${dec.encoding} — UTF-8이 아니라 Edit/Write가 차단됩니다`;
    }

    /**
     * UTF-8이 아닌 파일의 수정을 막는다.
     *
     * ⚠ **자동 변환하지 않는다.** 인코딩을 바꾸는 것은 사용자의 결정이고, 조용히 바꾸면
     *   빌드 스크립트·레거시 툴체인이 깨진다. 무엇을 해야 하는지만 정확히 알린다.
     */
    private _encodingBlocked(fullPath: string, dec: DecodedFile) {
        const detail = dec.encoding === 'binary'
            ? '바이너리 파일로 보입니다(NUL 바이트 포함). 텍스트 도구로는 다룰 수 없습니다.'
            : dec.encoding === 'unknown'
                ? '텍스트 인코딩을 판별하지 못했습니다. UTF-8로 덮어쓰면 원문이 손상됩니다.'
                : `UTF-8이 아닙니다(감지: ${dec.encoding}). 이대로 쓰면 파일 전체가 UTF-8로 바뀌며 `
                  + '한글이 깨진 상태로 확정되고 되돌리기로도 복구되지 않습니다.\n'
                  + 'VSCode에서 파일을 연 뒤 상태 표시줄의 인코딩 → "인코딩하여 다시 열기"로 '
                  + `${dec.encoding}을(를) 확인하고, "인코딩하여 저장"으로 UTF-8로 변환한 다음 다시 시도하세요.`;
        return { output: `❌ ${fullPath} — ${detail}`, success: false };
    }

    /**
     * Read. 서버 file_tools.read_file와 출력 형식 호환 유지.
     * 줄 수 캡은 args.max_lines(없으면 500). 서버가 implement/debug 의도에서 정책값을
     * 주입해 상향(리팩토링이 파일 전문을 보게).
     * ≤5MB는 전량 read+slice(정확한 total), >5MB는 readline 스트리밍으로 요청 범위만
     * 수집(전량 메모리 적재 회피). 200MB 초과는 거절.
     */
    private async read(args: { file_path: string; start_line?: number; end_line?: number; max_lines?: number }) {
        const fullPath = this.resolvePath(args.file_path);
        let sizeMB: number;
        let sizeBytes: number;
        let isFile: boolean;
        try {
            const stat = await fs.stat(fullPath);
            sizeBytes = stat.size;
            isFile = stat.isFile();
            sizeMB = stat.size / (1024 * 1024);
        } catch (e: any) {
            return { output: `❌ 파일을 찾을 수 없습니다: ${fullPath}`, success: false };
        }
        if (this.imageSupport && isFile && sizeBytes > 0) {
            const image = await this._readImage(fullPath, sizeBytes, this.imageSupport);
            if (image) return image;
        }

        const start = Math.max(1, args.start_line || 1);
        const cap = (typeof args.max_lines === 'number' && args.max_lines > 0) ? args.max_lines : 500;

        if (sizeMB <= 5) {
            const dec = await this._readTextFile(fullPath);
            if (dec.encoding === 'binary') return this._encodingBlocked(fullPath, dec);
            const lines = dec.text.split('\n');
            const total = lines.length;
            let end = Math.min(total, args.end_line || total);
            if (end - start + 1 > cap) end = start + cap - 1;
            const sliced = lines.slice(start - 1, end).map((l, i) => `${start + i}\t${l.replace(/\s+$/, '')}`);
            const header = `📄 ${fullPath} (줄 ${start}-${end}/${total})${this._encodingNote(dec)}`;
            return { output: `${header}\n${sliced.join('\n')}`, success: true };
        }

        const HARD_MAX_MB = 200;
        if (sizeMB > HARD_MAX_MB) {
            return { output: `❌ 파일이 너무 큽니다: ${sizeMB.toFixed(1)}MB (최대 ${HARD_MAX_MB}MB). 범위를 지정해도 한도를 초과합니다.`, success: false };
        }
        const headDec = decodeFileBuffer(await this._readHead(fullPath, 64 * 1024));
        if (!headDec.editable) return this._encodingBlocked(fullPath, headDec);
        const wantEnd = (typeof args.end_line === 'number' && args.end_line > 0)
            ? Math.min(args.end_line, start + cap - 1)
            : start + cap - 1;
        const collected: string[] = [];
        let lineNo = 0;
        await new Promise<void>((resolve, reject) => {
            const rl = readline.createInterface({
                input: createReadStream(fullPath, { encoding: 'utf-8' }),
                crlfDelay: Infinity,
            });
            rl.on('line', (line) => {
                lineNo++;
                if (lineNo >= start && lineNo <= wantEnd) {
                    collected.push(`${lineNo}\t${line.replace(/\s+$/, '')}`);
                }
                if (lineNo >= wantEnd) { rl.close(); }
            });
            rl.on('close', () => resolve());
            rl.on('error', reject);
        });
        if (collected.length === 0) {
            return { output: `📄 ${fullPath} (대용량 ~${sizeMB.toFixed(1)}MB) — 줄 ${start}부터 읽을 내용이 없습니다 (파일 ${lineNo}줄).`, success: true };
        }
        const actualEnd = start + collected.length - 1;
        const header = `📄 ${fullPath} (줄 ${start}-${actualEnd}, 대용량 ~${sizeMB.toFixed(1)}MB — start_line/end_line으로 범위 지정 권장)`;
        return { output: `${header}\n${collected.join('\n')}`, success: true };
    }

    /**
     * Write. 디렉토리 자동 생성. side_effects.modified_files로 파일 경로 보고.
     * 자동 에디터 오픈은 제거 (배치 작업 시 사용자 방해).
     */
    private async write(args: { file_path: string; content: string }) {
        const fullPath = this.resolvePath(args.file_path);
        const content = args.content || '';
        const sizeMB = Buffer.byteLength(content, 'utf-8') / (1024 * 1024);
        if (sizeMB > 10) {
            return { output: `❌ 내용 크기가 제한을 초과합니다: ${sizeMB.toFixed(1)}MB (최대 10MB)`, success: false };
        }
        await fs.mkdir(path.dirname(fullPath), { recursive: true });
        const isNew = !(await fs.stat(fullPath).then(() => true, () => false));
        let beforeContent = '';
        let existing: DecodedFile | null = null;
        if (!isNew) {
            try { existing = await this._readTextFile(fullPath); } catch { }
            if (existing && !existing.editable) return this._encodingBlocked(fullPath, existing);
            if (existing) beforeContent = existing.text;
        }
        const written = existing ? this._withBom(existing, content) : content;
        const writeRes = await this._writeFileRobust(fullPath, written);
        if (!writeRes.ok) {
            return { output: writeRes.error, success: false };
        }
        this.changes.note(fullPath, isNew ? null : existing ? Buffer.from(this._withBom(existing, beforeContent), 'utf-8') : undefined,
            Buffer.from(written, 'utf-8'));
        const lineCount = (content.match(/\n/g) || []).length + (content && !content.endsWith('\n') ? 1 : 0);
        const diff = this._generateUnifiedDiff(beforeContent, content, fullPath);
        const sideEffects: NonNullable<ToolResult['side_effects']> = isNew
            ? { created_files: [fullPath], modified_files: [fullPath] }
            : { modified_files: [fullPath] };
        if (diff) sideEffects.diffs = { [fullPath]: diff };
        return {
            output: `✅ 파일 작성 완료: ${fullPath} (${lineCount}줄)`,
            success: true,
            side_effects: sideEffects,
        };
    }

    /**
     * Windows EPERM/EBUSY 대응 robust write.
     *
     * 흐름:
     *   1) `fs.writeFile` 시도 (가장 빠름)
     *   2) EPERM/EBUSY/EACCES 발생 시 100ms·300ms 두 번 재시도 (AV/OneDrive 일시 잠금 회피)
     *   3) 여전히 실패하면 읽기 전용 속성 해제 후 1회 재시도
     *   4) 그래도 실패하면 VSCode WorkspaceEdit 폴백 — VSCode가 파일을 직접 열고 있다면
     *      에디터 버퍼를 통해 쓰기 가능 (디스크 직접 접근 우회)
     *   5) 모두 실패 시 사용자 친화 에러 메시지로 가능한 원인 안내
     *
     * 다른 에러(ENOSPC 등)는 즉시 raw 메시지 반환.
     */
    /**
     * 되돌리기/취소용 쓰기 — 열린 에디터 버퍼까지 동기화.
     * fs.writeFile은 디스크만 바꿔, 파일이 에디터 탭에 열려 있으면(특히 dirty
     * 상태거나 자동 리로드가 안 되는 경우) "디스크는 되돌아갔는데 화면은 그대로"
     * 인 문제가 생긴다. 열려 있으면 WorkspaceEdit로 버퍼 전체를 교체하고 save해
     * 버퍼·디스크를 함께 맞춘다. 문서 계층 실패·미열림이면 _writeFileRobust(디스크
     * 직접)로 폴백 — 기존 동작 보존.
     */
    private async _writeFileSynced(
        absPath: string,
        content: string
    ): Promise<{ ok: true } | { ok: false; error: string }> {
        const uri = vscode.Uri.file(absPath);
        const openDoc = vscode.workspace.textDocuments.find(
            (d) => d.uri.fsPath === uri.fsPath
        );
        if (openDoc) {
            try {
                const edit = new vscode.WorkspaceEdit();
                const fullRange = new vscode.Range(0, 0, openDoc.lineCount, 0);
                edit.replace(uri, fullRange, content);
                const applied = await vscode.workspace.applyEdit(edit);
                if (applied) {
                    await openDoc.save();
                    return { ok: true };
                }
            } catch (_docErr: any) {
            }
        }
        return this._writeFileRobust(absPath, content);
    }

    /**
     * 되돌리기/취소용 삭제 — 열린 에디터 탭까지 동기화 + 실패 시 ok:false.
     * 신규 생성 파일을 되돌리면 삭제가 자연스러운데, 기존엔 fs.unlink 에러를
     * catch로 삼켜 삭제 실패에도 ok:true를 반환 → "버튼은 바뀌는데 파일이 남는"
     * 문제가 있었다(갈래 B). 파일이 에디터에 열려 있으면 WorkspaceEdit.deleteFile로
     * 탭까지 닫고, 아니면 fs.unlink. 이미 없으면(ENOENT) 되돌리기 목표가 달성된
     * 것이므로 ok:true, 그 외 실패는 ok:false로 전파.
     */
    private async _deleteFileSynced(
        absPath: string
    ): Promise<{ ok: boolean; error?: string }> {
        const uri = vscode.Uri.file(absPath);
        const openDoc = vscode.workspace.textDocuments.find(
            (d) => d.uri.fsPath === uri.fsPath
        );
        if (openDoc) {
            try {
                const edit = new vscode.WorkspaceEdit();
                edit.deleteFile(uri, { ignoreIfNotExists: true });
                const applied = await vscode.workspace.applyEdit(edit);
                if (applied) {
                    return { ok: true };
                }
            } catch (_docErr: any) {
            }
        }
        try {
            await fs.unlink(absPath);
            return { ok: true };
        } catch (e: any) {
            if (e?.code === 'ENOENT') {
                return { ok: true };
            }
            return { ok: false, error: `❌ 파일 삭제 실패: ${e?.message || e}` };
        }
    }

    private async _writeFileRobust(
        fullPath: string,
        content: string | Buffer
    ): Promise<{ ok: true } | { ok: false; error: string }> {
        const RETRYABLE = new Set(['EPERM', 'EBUSY', 'EACCES']);
        let lastErr: any = null;
        const delays = [0, 100, 300];

        for (const delay of delays) {
            if (delay > 0) await new Promise((r) => setTimeout(r, delay));
            try {
                await fs.writeFile(fullPath, content, 'utf-8');
                return { ok: true };
            } catch (e: any) {
                lastErr = e;
                if (!RETRYABLE.has(e.code)) {
                    return { ok: false, error: `❌ 파일 쓰기 실패: ${e.message}` };
                }
            }
        }

        try {
            await fs.chmod(fullPath, 0o666);
            await fs.writeFile(fullPath, content, 'utf-8');
            return { ok: true };
        } catch (_chmodErr: any) {
        }

        try {
            const uri = vscode.Uri.file(fullPath);
            const doc = await vscode.workspace.openTextDocument(uri);
            const edit = new vscode.WorkspaceEdit();
            const fullRange = new vscode.Range(0, 0, doc.lineCount, 0);
            edit.replace(uri, fullRange, typeof content === 'string' ? content : this._textOf(content));
            const applied = await vscode.workspace.applyEdit(edit);
            if (applied) {
                await doc.save();
                return { ok: true };
            }
        } catch (_vscErr: any) {
        }

        const code = lastErr?.code || 'UNKNOWN';
        return {
            ok: false,
            error:
                `❌ 파일 쓰기 실패 (${code}): ${lastErr?.message || '알 수 없는 오류'}\n` +
                `\n가능한 원인:\n` +
                `  1. 파일이 다른 프로세스에서 잠금 중 (예: 빌드 watcher, 디버거)\n` +
                `  2. Windows Defender / 백신이 파일을 스캔 중 — 잠시 후 재시도\n` +
                `  3. OneDrive / Dropbox 등 클라우드 동기화가 파일을 잡고 있음\n` +
                `  4. 파일에 읽기 전용 속성 (R) 또는 시스템 속성 (S)이 설정됨\n` +
                `  5. 사용자 권한 부족 (Program Files 등 보호 디렉토리)\n` +
                `\n경로: ${fullPath}`,
        };
    }

    /**
     * Edit. old_text/old_string, new_text/new_string 모두 지원.
     * side_effects로 수정된 파일 보고.
     *
     * line-ending 정규화: Read 도구가 LLM에게 보여주는 콘텐츠는
     * `\r\n`을 `\s+$`로 제거하므로 LLM은 항상 `\n` 단일 라인 끝으로 인지.
     * Windows로 작성된 코드(CRLF) 파일에 LLM이 LF로만 구성된 old_text를 보내면
     * `indexOf`가 실패. 파일의 dominant EOL을 감지해 old_text/new_text를
     * 동일 convention으로 정규화 후 매칭 — 매치 성공률 회복 + 디스크 EOL 보존.
     */
    private async edit(args: {
        file_path: string;
        old_text?: string; new_text?: string;
        old_string?: string; new_string?: string;
        replace_all?: boolean;
    }) {
        const fullPath = this.resolvePath(args.file_path);
        const rawOld = args.old_string ?? args.old_text ?? '';
        const rawNew = args.new_string ?? args.new_text ?? '';
        if (!rawOld) return { output: `❌ old_string가 비어 있습니다`, success: false };
        let dec: DecodedFile;
        try { dec = await this._readTextFile(fullPath); }
        catch (e: any) { return { output: `❌ 파일을 찾을 수 없습니다: ${fullPath}`, success: false }; }
        if (!dec.editable) return this._encodingBlocked(fullPath, dec);
        const beforeContent = dec.text;

        const fileEol = this._detectEol(beforeContent);
        const oldText = this._normalizeEol(rawOld, fileEol);
        const newText = this._normalizeEol(rawNew, fileEol);

        let content = beforeContent;
        let replacements = 0;
        if (args.replace_all) {
            const parts = content.split(oldText);
            replacements = parts.length - 1;
            if (replacements > 0) {
                content = parts.join(newText);
            } else {
                const t = this._editFallbackChain(content, oldText, newText, fileEol, true);
                if (t && 'content' in t) {
                    content = t.content; replacements = t.replaced;
                } else {
                    return { output: this._matchFailMessage('old_string', oldText, beforeContent, fileEol), success: false };
                }
            }
        } else {
            const idx = content.indexOf(oldText);
            if (idx !== -1) {
                content = content.slice(0, idx) + newText + content.slice(idx + oldText.length);
                replacements = 1;
            } else {
                const t = this._editFallbackChain(content, oldText, newText, fileEol, false);
                if (t && 'content' in t) {
                    content = t.content; replacements = t.replaced;
                } else if (t && 'ambiguousLines' in t) {
                    return {
                        output: `❌ old_string이 트레일링 공백을 무시하면 ${t.ambiguousLines.length}곳에서 매치됩니다 (lines ${t.ambiguousLines.join(', ')}). 앞뒤 줄을 추가해 고유하게 만들거나 replace_all=true로 시도하세요.`,
                        success: false,
                    };
                } else {
                    return { output: this._matchFailMessage('old_string', oldText, beforeContent, fileEol), success: false };
                }
            }
        }
        const writeRes = await this._writeFileRobust(fullPath, this._withBom(dec, content));
        if (!writeRes.ok) {
            return { output: writeRes.error, success: false };
        }
        this.changes.note(fullPath, Buffer.from(this._withBom(dec, beforeContent), 'utf-8'), Buffer.from(this._withBom(dec, content), 'utf-8'));
        const diff = this._generateUnifiedDiff(beforeContent, content, fullPath);
        const sideEffects: NonNullable<ToolResult['side_effects']> = { modified_files: [fullPath] };
        if (diff) sideEffects.diffs = { [fullPath]: diff };
        return {
            output: `✅ 수정 완료: ${fullPath} (${replacements}건 교체)`,
            success: true,
            side_effects: sideEffects,
        };
    }

    /**
     * 파일의 dominant 줄바꿈 convention 감지.
     * `\r\n` 출현 횟수 > 단독 `\n` 출현 횟수면 CRLF, 아니면 LF.
     * 빈 파일 / 줄바꿈 없는 파일은 LF로 가정 (생성·확장에 안전).
     */
    private _detectEol(content: string): '\r\n' | '\n' {
        const crlf = (content.match(/\r\n/g) || []).length;
        const allLf = (content.match(/\n/g) || []).length;
        const loneLf = allLf - crlf;
        return crlf > loneLf ? '\r\n' : '\n';
    }

    /**
     * 임의 EOL 혼합 문자열을 target convention으로 정규화.
     * 1) `\r\n`을 `\n`으로 통일 (혼합 정리)
     * 2) `\n`을 target으로 통일
     * Idempotent — old/new가 이미 target이어도 안전.
     */
    private _normalizeEol(s: string, target: '\r\n' | '\n'): string {
        if (!s) return s;
        const lf = s.replace(/\r\n/g, '\n');
        return target === '\r\n' ? lf.replace(/\n/g, '\r\n') : lf;
    }

    /**
     * 매치 실패 시 LLM에 진단 힌트 동봉.
     * 파일 EOL이 CRLF이면 LLM이 LF로 보낸 것이라고 가정 후 정규화한 결과를 검색했으므로,
     * 이 시점까지 안 맞았으면 다른 원인(트레일링 공백/탭, 들여쓰기 차이, 콘텐츠 미일치)
     * — 그쪽으로 LLM 자체 수정을 유도.
     */
    private _matchFailMessage(
        argName: string,
        normalizedOld: string,
        beforeContent: string,
        fileEol: '\r\n' | '\n',
    ): string {
        const lines = normalizedOld.split('\n').length;
        const eolHint = fileEol === '\r\n' ? ' (파일은 CRLF, LLM의 LF는 자동 정규화됨)' : '';
        let hint = '';
        const firstLine = normalizedOld.split('\n')[0];
        if (firstLine && lines > 1) {
            const trimmedFirst = firstLine.replace(/\s+$/, '');
            if (
                trimmedFirst &&
                trimmedFirst !== firstLine &&
                beforeContent.includes(trimmedFirst)
            ) {
                hint = '\n힌트: 파일에 트레일링 공백/탭이 있을 수 있습니다 (Read 도구가 이를 자동 제거해 보여주므로 LLM의 old_string에는 누락). old_string을 1~2줄로 줄여 라인 경계를 피하거나 replace_all로 시도하세요.';
            }
        }
        if (!hint && lines > 3) {
            hint = '\n힌트: 다중 라인 매치는 들여쓰기·트레일링 공백·중간 빈 줄 같은 미세 차이에 민감합니다. old_string을 더 짧고 고유한 1~2줄 패턴으로 줄여 시도하세요.';
        }
        const near = this._nearestLineDiff(normalizedOld, beforeContent, fileEol);
        const reread = '\n다음 행동: 이 파일을 Read로 **다시 읽어** 현재 내용을 확인한 뒤, '
            + '실제 본문에서 복사한 짧고 고유한 1~2줄로 old_string을 다시 만드세요 '
            + '(같은 old_string을 그대로 재전송하지 마세요).';
        return `❌ ${argName}을 찾을 수 없습니다${eolHint}.${hint}${near}${reread}`;
    }

    /** 공백을 눈에 보이게 — 스페이스 `·`, 탭 `→`. 차이를 "보여주기" 위한 표시 전용. */
    private _visibleWs(s: string, max = 160): string {
        const cut = s.length > max ? `${s.slice(0, max)}…` : s;
        return cut.replace(/ /g, '·').replace(/\t/g, '→');
    }

    /**
     * 두 줄의 유사도(0~1) — 공통 접두/접미 길이 기반의 값싼 근사.
     *
     * ⚠ 비교 전에 **줄 내부 연속 공백을 축약**한다. 축약하지 않으면 `a = 1` ↔ `a  =  1`이
     *   0.57로 나와, 정작 이 진단이 가장 필요한 "공백만 다른 줄"이 문턱 아래로 떨어진다
     *   (접두/접미 근사는 중간 차이에 약하다 — 실측으로 확인).
     */
    private _lineSimilarity(a: string, b: string): number {
        const norm = (s: string) => s.trim().replace(/[ \t]+/g, ' ');
        const x = norm(a), y = norm(b);
        if (!x || !y) return 0;
        if (x === y) return 1;
        const min = Math.min(x.length, y.length);
        let p = 0;
        while (p < min && x[p] === y[p]) p++;
        let s = 0;
        while (s < min - p && x[x.length - 1 - s] === y[y.length - 1 - s]) s++;
        return (p + s) / Math.max(x.length, y.length);
    }

    /**
     * old_string의 첫 실질 줄과 **가장 비슷한 파일 줄**을 찾아 차이를 나란히 보여준다.
     * 매치 실패의 실제 원인(공백·문장부호·오탈자)은 이 두 줄을 붙여 놓으면 즉시 보인다.
     * 충분히 비슷한 줄이 없으면(= 그 내용이 파일에 아예 없음) 빈 문자열 — 없는 것을
     * 있는 것처럼 가리키지 않는다.
     */
    private _nearestLineDiff(
        normalizedOld: string,
        beforeContent: string,
        fileEol: '\r\n' | '\n',
    ): string {
        const oldLines = normalizedOld.split(fileEol).filter(l => l.trim());
        if (oldLines.length === 0) return '';
        const target = oldLines[0];
        const fileLines = beforeContent.split(fileEol);
        let best = -1;
        let bestScore = 0;
        for (let i = 0; i < fileLines.length; i++) {
            const score = this._lineSimilarity(target, fileLines[i]);
            if (score > bestScore) { bestScore = score; best = i; }
        }
        if (best < 0 || bestScore < 0.6) return '';
        return `\n가장 비슷한 파일 줄 (line ${best + 1}, 유사도 ${Math.round(bestScore * 100)}%) — 공백 표시(·=스페이스, →=탭):`
            + `\n  파일      : ${this._visibleWs(fileLines[best])}`
            + `\n  old_string: ${this._visibleWs(target)}`;
    }

    /**
     * #1 — 트레일링 공백 허용 라인 매칭 (Read↔Edit 디싱크 회복).
     * Read 도구가 줄 끝 공백/탭을 `\s+$`로 제거해 LLM에 보여주므로(이 클래스의 read()),
     * LLM의 old_string에는 줄 끝 공백이 누락된다. 정확 indexOf 매칭이 실패한 경우에만
     * 폴백으로 호출되어, 줄 단위로 트레일링 공백을 무시하고 일치하는 영역을 찾는다.
     *
     * 라인 경계 기준 full-line 비교이므로 mid-line 부분 문자열은 매치되지 않는다 —
     * 그런 케이스는 애초에 정확 indexOf가 성공했을 것이라 이 폴백은 보수적으로 동작한다.
     * 반환: 치환 적용된 content + 건수 / 비 replace_all에서 2곳+면 모호 줄번호 / 매치 없으면 null.
     */
    private _editTrailingWsTolerant(
        content: string,
        oldStr: string,
        newStr: string,
        eol: '\r\n' | '\n',
        replaceAll: boolean,
    ): { content: string; replaced: number } | { ambiguousLines: number[] } | null {
        const fileLines = content.split(eol);
        const oldLines = oldStr.split(eol);
        const rtrim = (s: string) => s.replace(/\s+$/, '');
        const fileRt = fileLines.map(rtrim);
        const oldRt = oldLines.map(rtrim);
        if (oldRt.length === 0) return null;
        const starts: number[] = [];
        for (let i = 0; i + oldRt.length <= fileRt.length; i++) {
            let ok = true;
            for (let j = 0; j < oldRt.length; j++) {
                if (fileRt[i + j] !== oldRt[j]) { ok = false; break; }
            }
            if (ok) {
                starts.push(i);
                if (starts.length > 5) break;
            }
        }
        if (starts.length === 0) return null;
        if (!replaceAll && starts.length > 1) {
            return { ambiguousLines: starts.map(s => s + 1) };
        }
        const newLines = newStr.split(eol);
        const targets = replaceAll ? [...starts].reverse() : [starts[0]];
        let lines = fileLines;
        for (const s of targets) {
            lines = [...lines.slice(0, s), ...newLines, ...lines.slice(s + oldLines.length)];
        }
        return { content: lines.join(eol), replaced: targets.length };
    }

    /**
     * 줄 하나의 공백 정규화 키 — #2 폴백의 비교 단위.
     *
     * - **들여쓰기는 탭을 4칸 탭스톱으로 펼친 "열 수"로만 비교**한다. 탭↔스페이스 스타일 차이는
     *   흡수하되 **깊이가 다르면 다른 줄**로 본다. ⚠ 들여쓰기를 통째로 무시하면 Python·YAML에서
     *   엉뚱한 블록에 매치돼 파일이 조용히 망가진다 — 관용의 상한을 여기서 고정한다.
     * - 줄 **내부**의 연속 공백은 하나로 축약하고 줄 끝 공백은 제거한다(실측 실패의 실제 원인).
     */
    private _wsKey(line: string): string {
        const lead = /^[ \t]*/.exec(line)![0];
        let col = 0;
        for (const ch of lead) col = ch === '\t' ? col + 4 - (col % 4) : col + 1;
        const body = line.slice(lead.length).replace(/[ \t]+/g, ' ').replace(/\s+$/, '');
        return `${col} ${body}`;
    }

    /**
     * #2 — 공백 관용 라인 매칭 (#1 트레일링 공백 폴백으로도 못 잡은 경우).
     *
     * 실측: Read가 줄 끝 공백을 제거해 보여주므로 LLM의 old_string에는 그 공백이 없고, 거기에
     * **줄 내부** 공백(탭↔스페이스, 연속 공백)까지 어긋나면 #1의 full-line 정확 비교도 실패한다.
     * 그 턴은 "old_string을 찾을 수 없습니다 + 추정 힌트"만 남기고 끝났다.
     *
     * ⚠ 관용을 넓히는 폴백이라 **오매치가 곧 파일 손상**이다. 두 가지로 상한을 건다:
     *   ① 들여쓰기 깊이는 여전히 일치해야 한다(`_wsKey`)
     *   ② replace_all이 아닌데 2곳 이상 맞으면 **고르지 않고 모호로 보고**한다.
     * 반환 계약은 `_editTrailingWsTolerant`와 동일.
     */
    private _editWhitespaceTolerant(
        content: string,
        oldStr: string,
        newStr: string,
        eol: '\r\n' | '\n',
        replaceAll: boolean,
    ): { content: string; replaced: number } | { ambiguousLines: number[] } | null {
        const fileLines = content.split(eol);
        const oldLines = oldStr.split(eol);
        if (oldLines.length === 0) return null;
        const fileKeys = fileLines.map(l => this._wsKey(l));
        const oldKeys = oldLines.map(l => this._wsKey(l));
        const starts: number[] = [];
        for (let i = 0; i + oldKeys.length <= fileKeys.length; i++) {
            let ok = true;
            for (let j = 0; j < oldKeys.length; j++) {
                if (fileKeys[i + j] !== oldKeys[j]) { ok = false; break; }
            }
            if (ok) {
                starts.push(i);
                if (starts.length > 5) break;
            }
        }
        if (starts.length === 0) return null;
        if (!replaceAll && starts.length > 1) return { ambiguousLines: starts.map(s => s + 1) };
        const newLines = newStr.split(eol);
        const targets = replaceAll ? [...starts].reverse() : [starts[0]];
        let lines = fileLines;
        for (const s of targets) {
            lines = [...lines.slice(0, s), ...newLines, ...lines.slice(s + oldLines.length)];
        }
        return { content: lines.join(eol), replaced: targets.length };
    }

    /**
     * 폴백 체인 — indexOf(정확) → #1 트레일링 공백 → #2 공백 관용 → 실패.
     * Edit·MultiEdit가 **같은 체인**을 쓰게 한 곳으로 모은다(한쪽만 고쳐 갈라지던 것을 막는다).
     */
    private _editFallbackChain(
        content: string,
        oldStr: string,
        newStr: string,
        eol: '\r\n' | '\n',
        replaceAll: boolean,
    ): { content: string; replaced: number } | { ambiguousLines: number[] } | null {
        const t1 = this._editTrailingWsTolerant(content, oldStr, newStr, eol, replaceAll);
        if (t1 && 'content' in t1) return t1;
        const t2 = this._editWhitespaceTolerant(content, oldStr, newStr, eol, replaceAll);
        if (t2) return t2;
        return t1;
    }

    /**
     * MultiEdit. 한 파일의 여러 위치를 원자적(all-or-nothing)으로 수정.
     *
     * 흐름:
     *   Phase 1 (검증) — 모든 edit를 in-memory simulated 콘텐츠에 순차 적용 시도.
     *                    매치 없음 / 모호 매치(2회+ 출현, replace_all=false) 시 실패 인덱스와
     *                    상세 안내 반환. 디스크 미변경.
     *   Phase 2 (적용) — 모든 검증 통과 시 atomic write로 일괄 적용.
     *                    실패 시 디스크는 변경 전 상태로 그대로 (atomic 보장).
     *
     * 모호 매치 처리: 즉시 reject가 아니라 "어디에 몇 번 매치됐는지"를 알려줌 — LLM이
     * 다음 turn에 더 긴 컨텍스트로 재호출해 자체 수정 가능. (LLM을 Write 우회로 몰아
     * 더 큰 사고를 만드는 것보다 친절한 신호가 더 안전.)
     *
     * `edits[]`의 정본은 old_string/new_string이지만 Edit와 혼동한 old_text/new_text도 받는다(둘 중 있는 값을 쓴다).
     */
    private async multiEdit(args: {
        file_path: string;
        edits?: Array<{ old_string?: string; new_string?: string; old_text?: string; new_text?: string; replace_all?: boolean }>;
    }) {
        const fullPath = this.resolvePath(args.file_path);
        const edits = args.edits || [];
        if (edits.length === 0) {
            return { output: `❌ edits 배열이 비어 있습니다`, success: false };
        }

        let dec: DecodedFile;
        try { dec = await this._readTextFile(fullPath); }
        catch (e: any) { return { output: `❌ 파일을 찾을 수 없습니다: ${fullPath}`, success: false }; }
        if (!dec.editable) return this._encodingBlocked(fullPath, dec);
        const beforeContent = dec.text;

        const fileEol = this._detectEol(beforeContent);

        let simulated = beforeContent;
        const validations: Array<{ index: number; replaced: number }> = [];
        for (let i = 0; i < edits.length; i++) {
            const e = edits[i];
            const rawOld = e ? (typeof e.old_string === 'string' ? e.old_string : e.old_text) : undefined;
            const rawNew = e ? (typeof e.new_string === 'string' ? e.new_string : e.new_text) : undefined;
            if (typeof rawOld !== 'string' || typeof rawNew !== 'string') {
                return { output: `❌ edits[${i}]: old_string과 new_string이 모두 string이어야 합니다`, success: false };
            }
            if (rawOld === '') {
                return { output: `❌ edits[${i}]: old_string이 비어 있습니다`, success: false };
            }
            const oldStr = this._normalizeEol(rawOld, fileEol);
            const newStr = this._normalizeEol(rawNew, fileEol);
            if (e.replace_all) {
                const parts = simulated.split(oldStr);
                const count = parts.length - 1;
                if (count > 0) {
                    simulated = parts.join(newStr);
                    validations.push({ index: i, replaced: count });
                } else {
                    const t = this._editFallbackChain(simulated, oldStr, newStr, fileEol, true);
                    if (t && 'content' in t) {
                        simulated = t.content; validations.push({ index: i, replaced: t.replaced });
                    } else {
                        return {
                            output: `❌ edits[${i}]: ${this._matchFailMessage('old_string', oldStr, simulated, fileEol).replace(/^❌\s*/, '')}`,
                            success: false,
                        };
                    }
                }
            } else {
                const occurrences: number[] = [];
                let p = 0;
                while ((p = simulated.indexOf(oldStr, p)) !== -1) {
                    occurrences.push(p);
                    p += Math.max(1, oldStr.length);
                    if (occurrences.length > 5) break;
                }
                if (occurrences.length === 1) {
                    const idx = occurrences[0];
                    simulated = simulated.slice(0, idx) + newStr + simulated.slice(idx + oldStr.length);
                    validations.push({ index: i, replaced: 1 });
                } else if (occurrences.length > 1) {
                    const lineNumbers = occurrences.map(off => simulated.slice(0, off).split('\n').length);
                    return {
                        output:
                            `❌ edits[${i}]: ${occurrences.length}곳에서 매치됨 (lines ${lineNumbers.join(', ')}). ` +
                            `모두 바꾸려면 replace_all=true, 특정 위치만 바꾸려면 앞뒤 3~5줄을 추가해 패턴을 고유하게 만드세요.`,
                        success: false,
                    };
                } else {
                    const t = this._editFallbackChain(simulated, oldStr, newStr, fileEol, false);
                    if (t && 'content' in t) {
                        simulated = t.content; validations.push({ index: i, replaced: t.replaced });
                    } else if (t && 'ambiguousLines' in t) {
                        return {
                            output: `❌ edits[${i}]: old_string이 트레일링 공백을 무시하면 ${t.ambiguousLines.length}곳에서 매치됩니다 (lines ${t.ambiguousLines.join(', ')}). 앞뒤 줄을 추가해 고유하게 만들거나 replace_all=true로 시도하세요.`,
                            success: false,
                        };
                    } else {
                        return {
                            output: `❌ edits[${i}]: ${this._matchFailMessage('old_string', oldStr, simulated, fileEol).replace(/^❌\s*/, '')}`,
                            success: false,
                        };
                    }
                }
            }
        }

        const writeRes = await this._atomicWrite(fullPath, this._withBom(dec, simulated));
        if (!writeRes.ok) {
            return { output: writeRes.error, success: false };
        }
        this.changes.note(fullPath, Buffer.from(this._withBom(dec, beforeContent), 'utf-8'), Buffer.from(this._withBom(dec, simulated), 'utf-8'));

        const totalReplaced = validations.reduce((s, v) => s + v.replaced, 0);
        const diff = this._generateUnifiedDiff(beforeContent, simulated, fullPath);
        const sideEffects: NonNullable<ToolResult['side_effects']> = { modified_files: [fullPath] };
        if (diff) sideEffects.diffs = { [fullPath]: diff };
        return {
            output: `✅ MultiEdit 적용: ${fullPath} (${edits.length}개 edit, 총 ${totalReplaced}건 교체)`,
            success: true,
            side_effects: sideEffects,
        };
    }

    /**
     * atomic write (POSIX/NTFS 모두 atomic rename 지원).
     * temp 파일에 쓰고 rename — 도중 실패해도 원본은 손상되지 않음.
     * Windows EPERM/EBUSY 등 잠금 상황에서는 _writeFileRobust로 폴백.
     */
    private async _atomicWrite(
        targetPath: string,
        content: string
    ): Promise<{ ok: true } | { ok: false; error: string }> {
        const dir = path.dirname(targetPath);
        const base = path.basename(targetPath);
        const tmpPath = path.join(dir, `.${base}.gtas-tmp.${process.pid}.${Date.now()}`);
        try {
            await fs.writeFile(tmpPath, content, 'utf-8');
            await fs.rename(tmpPath, targetPath);
            return { ok: true };
        } catch (e: any) {
            try { await fs.unlink(tmpPath); } catch { }
            if (['EPERM', 'EBUSY', 'EACCES', 'EXDEV'].includes(e.code)) {
                return await this._writeFileRobust(targetPath, content)
                    .then(r => r.ok ? { ok: true as const } : { ok: false as const, error: r.error });
            }
            return { ok: false, error: `❌ atomic write 실패: ${e.message}` };
        }
    }

    /**
     * Unified diff 생성기. 외부 의존 없음.
     *
     * 알고리즘:
     *   1) 공통 prefix/suffix 라인을 trim
     *   2) interior(차이 영역)를 단일 hunk로 출력 — 모든 before 라인은 '-', 모든 after 라인은 '+'
     *   3) hunk 앞뒤로 contextLines(기본 3) 만큼 컨텍스트 동봉
     *
     * 한계: LCS 기반 최적 diff가 아니라 "변경 영역 단일 hunk" — 분리된 변경이 여러 곳에
     *       있어도 하나의 큰 hunk로 출력됨. 에이전트 코드 편집(보통 인접 영역 변경)에서는
     *       문제 없음. 향후 webview 렌더링이 더 세밀한 hunk를 요구하면 LCS로 업그레이드.
     */
    private _generateUnifiedDiff(
        before: string,
        after: string,
        filePath: string,
        contextLines: number = 3
    ): string {
        if (before === after) return '';
        const a = before.split('\n');
        const b = after.split('\n');

        let prefix = 0;
        const minLen = Math.min(a.length, b.length);
        while (prefix < minLen && a[prefix] === b[prefix]) prefix++;

        let suffix = 0;
        while (
            suffix < a.length - prefix &&
            suffix < b.length - prefix &&
            a[a.length - 1 - suffix] === b[b.length - 1 - suffix]
        ) suffix++;

        const aInterior = a.slice(prefix, a.length - suffix);
        const bInterior = b.slice(prefix, b.length - suffix);
        if (aInterior.length === 0 && bInterior.length === 0) return '';

        const ctxBeforeStart = Math.max(0, prefix - contextLines);
        const ctxAfterEndA = Math.min(a.length, prefix + aInterior.length + contextLines);
        const ctxAfterEndB = Math.min(b.length, prefix + bInterior.length + contextLines);
        const leadCtxLen = prefix - ctxBeforeStart;
        const trailCtxLen = ctxAfterEndA - (prefix + aInterior.length);
        const trailCtxLenSafe = Math.min(trailCtxLen, ctxAfterEndB - (prefix + bInterior.length));

        const aHunkStart = ctxBeforeStart + 1;
        const bHunkStart = ctxBeforeStart + 1;
        const aHunkLen = leadCtxLen + aInterior.length + trailCtxLenSafe;
        const bHunkLen = leadCtxLen + bInterior.length + trailCtxLenSafe;

        const lines: string[] = [];
        for (let i = ctxBeforeStart; i < prefix; i++) lines.push(' ' + a[i]);
        for (const l of aInterior) lines.push('-' + l);
        for (const l of bInterior) lines.push('+' + l);
        for (let i = prefix + aInterior.length; i < prefix + aInterior.length + trailCtxLenSafe; i++) {
            lines.push(' ' + a[i]);
        }

        const out = [
            `--- a/${filePath}`,
            `+++ b/${filePath}`,
            `@@ -${aHunkStart},${aHunkLen} +${bHunkStart},${bHunkLen} @@`,
            ...lines,
        ];
        return out.join('\n') + '\n';
    }

    /**
     * Glob. JS 자체 구현 (Windows 호환). path 인자가 워크스페이스 외부면 그쪽 검색.
     */
    private async globFiles(args: { pattern: string; path?: string; limit?: number },
                            signal?: AbortSignal) {
        const searchPath = args.path ? this.resolvePath(args.path) : this.workspace;
        if (!searchPath) {
            return { output: `❌ 워크스페이스가 지정되지 않았습니다. path 인자로 명시 검색 경로 지정 필요.`, success: false };
        }
        const pattern = args.pattern || '**/*';
        const requested = Math.max(1, Math.min(50000, args.limit || 200));
        const matches = await this.collectGlobMatches(searchPath, pattern, requested, signal);
        if (signal?.aborted) {
            return { output: `⏹️ 서버가 요청을 취소해 탐색을 중단했습니다 (${matches.length}건까지 수집)`,
                     success: false };
        }
        if (matches.length === 0) {
            return { output: `🔍 패턴 '${pattern}'에 일치하는 파일이 없습니다. (검색 경로: ${searchPath})`, success: true };
        }
        const showAll = args.limit !== undefined;
        const visible = showAll ? matches : matches.slice(0, 100);
        const lines = [`🔍 ${matches.length}개 파일 발견 (패턴: ${pattern})`, ...visible];
        if (!showAll && matches.length > 100) lines.push(`... 외 ${matches.length - 100}개`);
        if (this._lastGlobTruncated) {
            lines.push(
                `⚠️ 디렉토리 트리가 커서 탐색을 부분에서 중단했습니다(부분 결과). `
                + `더 좁은 path 인자 또는 하위 디렉토리로 범위를 좁혀 다시 검색하세요.`
            );
        }
        return { output: lines.join('\n'), success: true };
    }

    /**
     * Grep. JS 자체 정규식 매칭. child_process 의존 제거 (Windows 호환).
     * include 패턴(예: "*.py")으로 파일 필터. 결과 캡은 args.max_matches(기본 200, 최대 2000).
     * 캡 도달 시 절단 사실을 출력에 명시 — cross-file 리팩토링에서 사용처 누락을 인지하도록.
     */
    private async grep(args: { pattern: string; path?: string; include?: string; max_matches?: number },
                       signal?: AbortSignal) {
        const searchPath = args.path ? this.resolvePath(args.path) : this.workspace;
        if (!searchPath) {
            return { output: `❌ 워크스페이스가 지정되지 않았습니다. path 인자로 명시 검색 경로 지정 필요.`, success: false };
        }
        if (!args.pattern) return { output: `❌ pattern이 비어 있습니다`, success: false };

        let regex: RegExp;
        try { regex = new RegExp(args.pattern); }
        catch (e: any) { return { output: `❌ 잘못된 정규식: ${e.message}`, success: false }; }

        const includePattern = args.include || '**/*';
        const files = await this.collectGlobMatches(searchPath, includePattern, 5000, signal);

        const matches: string[] = [];
        const MAX_MATCHES = Math.max(1, Math.min(2000, (typeof args.max_matches === 'number' && args.max_matches > 0) ? args.max_matches : 200));
        const PERFILE_MS = 3_000;
        const grepDeadline = Date.now() + 20_000;
        let truncated = false;
        let aborted = false;
        for (const file of files) {
            if (signal?.aborted) { aborted = true; break; }
            if (matches.length >= MAX_MATCHES) { truncated = true; break; }
            if (Date.now() > grepDeadline) { truncated = true; break; }
            try {
                const stat = await this._withTimeout(fs.stat(file), PERFILE_MS, 'stat');
                if (!stat.isFile() || stat.size > 5 * 1024 * 1024) continue;
                const dec = decodeFileBuffer(
                    await this._withTimeout(fs.readFile(file), PERFILE_MS, 'readFile'));
                if (dec.encoding === 'binary') continue;
                const lines = dec.text.split('\n');
                for (let i = 0; i < lines.length; i++) {
                    if (regex.test(lines[i])) {
                        matches.push(`${file}:${i + 1}:${lines[i].trim()}`);
                        if (matches.length >= MAX_MATCHES) { truncated = true; break; }
                    }
                }
            } catch (_) { }
        }
        if (aborted) {
            return { output: `⏹️ 서버가 요청을 취소해 검색을 중단했습니다 (${matches.length}건까지 수집)`,
                     success: false };
        }
        if (matches.length === 0) {
            return { output: `🔍 패턴 '${args.pattern}'에 일치하는 결과가 없습니다.`, success: true };
        }
        const note = truncated ? ` — 상한/시간 초과로 일부 파일이 생략됐을 수 있음 (include로 범위를 좁히거나 max_matches 상향)` : '';
        return { output: `🔍 ${matches.length}건 발견 (패턴: ${args.pattern})${note}\n${matches.join('\n')}`, success: true };
    }

    /**
     * OS별 셸 자동 선택 + 재앙 명령 차단.
     * Linux: /bin/bash. Windows: WSL → Git Bash → PowerShell.
     * cwd는 워크스페이스. 출력 stdout+stderr 합쳐서 10000자 잘림.
     */
    private async bash(args: { command: string; timeout?: number }, signal?: AbortSignal) {
        const command = args.command || '';
        if (!command.trim()) return { output: `❌ command가 비어 있습니다`, success: false };
        const shell = await detectShell();
        const violation = checkCatastrophic(command, shell.kind);
        if (violation) {
            return {
                output: `❌ ${violation}\n명령: ${command.slice(0, 200)}`,
                success: false,
            };
        }
        const timeoutSec = Math.max(1, Math.min(1800, args.timeout || 300));
        const timeoutMs = timeoutSec * 1000;
        const cwd = this.workspace || process.cwd();

        return new Promise<{ output: string; success: boolean }>((resolve) => {
            const outChunks: Buffer[] = [];
            const errChunks: Buffer[] = [];
            let resolved = false;
            let current: cp.ChildProcess | null = null;
            let retries = 0;
            let retryTimer: NodeJS.Timeout | null = null;
            const spawnOpts = { cwd, shell: false, windowsHide: true } as const;
            const killCurrent = () => { try { current?.kill('SIGKILL'); } catch (_) { } };
            const clearRetry = () => { if (retryTimer) { clearTimeout(retryTimer); retryTimer = null; } };

            const timer = setTimeout(() => {
                if (resolved) return;
                resolved = true;
                clearRetry();
                killCurrent();
                resolve({
                    output: `❌ 명령 타임아웃 (${timeoutSec}초 초과): ${command.slice(0, 80)}`,
                    success: false,
                });
            }, timeoutMs);
            const onAbort = () => {
                if (resolved) return;
                resolved = true;
                clearTimeout(timer);
                clearRetry();
                killCurrent();
                resolve({
                    output: `⏹️ 서버가 요청을 취소해 명령을 중단했습니다: ${command.slice(0, 80)}`,
                    success: false,
                });
            };
            if (signal) {
                if (signal.aborted) { onAbort(); return; }
                signal.addEventListener('abort', onAbort, { once: true });
            }

            const attachChild = (c: cp.ChildProcess): void => {
                current = c;
                c.stdout?.on('data', (d: Buffer) => { outChunks.push(d); });
                c.stderr?.on('data', (d: Buffer) => { errChunks.push(d); });
                c.on('error', (e: NodeJS.ErrnoException) => {
                    if (resolved) return;
                    const code = e.code || '';
                    if (ToolExecutor.SPAWN_RETRYABLE.has(code)
                        && retries < ToolExecutor.SPAWN_RETRY_DELAYS_MS.length) {
                        const delay = ToolExecutor.SPAWN_RETRY_DELAYS_MS[retries];
                        retries += 1;
                        current = null;
                        console.warn(`[DeepAssist] spawn ${code} — ${delay}ms 후 재시도 `
                            + `(${retries}/${ToolExecutor.SPAWN_RETRY_DELAYS_MS.length}): ${shell.label}`);
                        retryTimer = setTimeout(() => {
                            retryTimer = null;
                            if (resolved) return;
                            try {
                                attachChild(cp.spawn(shell.executable, [...shell.argsPrefix, command], spawnOpts));
                            } catch (err: any) {
                                if (resolved) return;
                                resolved = true;
                                clearTimeout(timer);
                                resolve({
                                    output: `❌ 셸 실행 오류 (${shell.label}): ${err?.message || err}`,
                                    success: false,
                                });
                            }
                        }, delay);
                        return;
                    }
                    resolved = true;
                    clearTimeout(timer);
                    clearRetry();
                    resolve({
                        output: `❌ 셸 실행 오류 (${shell.label}): ${e.message}`
                            + (retries ? ` (spawn 재시도 ${retries}회 후에도 실패)` : ''),
                        success: false,
                    });
                });
                c.on('close', (code) => {
                    if (resolved) return;
                    resolved = true;
                    clearTimeout(timer);
                    clearRetry();
                    const out = decodeProcessOutput(outChunks);
                    const err = decodeProcessOutput(errChunks);
                    let combined = '';
                    if (out.text.trim()) combined += out.text.trim();
                    if (err.text.trim()) combined += (combined ? '\n' : '') + `[stderr]\n${err.text.trim()}`;
                    if (!combined) combined = '(출력 없음)';
                    if (combined.length > 10000) {
                        const head = combined.slice(0, 5000);
                        const tail = combined.slice(-3000);
                        const skipped = combined.length - head.length - tail.length;
                        combined = `${head}\n\n... (${skipped}자 생략) ...\n\n${tail}`;
                    }
                    const warning = out.warning || err.warning;
                    if (warning) combined = `⚠ ${warning}\n${combined}`;
                    if (code === 0) {
                        resolve({ output: combined, success: true });
                    } else if (code === 1) {
                        const sig = this._stdoutHasSubstance(out.text)
                            ? null
                            : this._stderrLooksRealFailure(err.text);
                        resolve(sig
                            ? { output: `⚠️ 종료 코드: 1 (${sig})\n${combined}`, success: false }
                            : { output: `⚠️ 종료 코드: 1\n${combined}`, success: true });
                    } else {
                        resolve({ output: `⚠️ 종료 코드: ${code}\n${combined}`, success: false });
                    }
                });
            };

            try {
                attachChild(cp.spawn(shell.executable, [...shell.argsPrefix, command], spawnOpts));
            } catch (e: any) {
                clearTimeout(timer);
                resolved = true;
                resolve({ output: `❌ 셸 실행 오류 (${shell.label}): ${e?.message || e}`, success: false });
            }
        });
    }

    /**
     * spawn이 **일시적으로** 거부되는 코드. 명령이 잘못된 것이 아니라 OS가 자식 프로세스
     * 생성을 잠깐 막은 것이다(Windows 안티바이러스/EDR·그룹 정책에서 관측). Write/Edit 경로의
     * `_writeFileRobust`가 같은 코드 집합을 재시도한다 — 그쪽과 다른 판단을 하지 말 것.
     */
    private static readonly SPAWN_RETRYABLE = new Set(['EPERM', 'EBUSY', 'EACCES']);
    /**
     * 재시도 간격(ms). 2회까지만 — AV 잠금은 수백 ms 단위로 풀리고, 영구 거부(정책 차단)라면
     * 오래 매달리는 것보다 **빨리 실패를 보고하는 편**이 낫다(원인이 로그에 그대로 남는다).
     */
    private static readonly SPAWN_RETRY_DELAYS_MS = [120, 400];

    /**
     * stdout에 **실질 결과**가 있는가. 장식/구분자 라인만 있으면 false.
     *
     * `exit 1` 분류에서 "stdout이 비었는가"의 자리를 대신한다. 모델이 즐겨 쓰는
     * `echo "=== 단계 1 ==="; <명령>` 패턴에서 마커 한 줄이 "결과가 있다"로 오판돼,
     * stderr의 입증된 실패 시그니처가 무시되고 실패가 success로 둔갑했다(2026-08-10 실측).
     *
     * ⚠ **보수적으로만 판정한다.** 실질 결과를 장식으로 오판하면 정상 부산물이 실패로 뒤집혀
     *   `0.1.26`이 없앤 WARNING 도배가 재발한다. 그래서 `=`/`-`/`*`/`~` 3개 이상으로만
     *   이뤄졌거나 그것으로 시작/끝나는 라벨 줄만 장식으로 보고, **그 밖의 텍스트가 한 줄이라도
     *   있으면 실질 있음**으로 판정한다.
     */
    private static readonly DECORATION_LINE: RegExp[] = [
        /^[#\s]*[=\-*~]{3,}$/,                 // ===, ---, ***, ~~~, "# ---"
        /^[#\s]*[=\-*~]{3,}[^\n]*[=\-*~]{3,}$/, // === X ===
        /^[#\s]*[=\-*~]{3,}\s*\S[^\n]*$/,      // === X
        /^[^\n]*\S\s*[=\-*~]{3,}$/,            // X ===
    ];

    private _stdoutHasSubstance(stdout: string): boolean {
        for (const raw of (stdout || '').split(/\r?\n/)) {
            const line = raw.trim();
            if (!line) continue;
            if (ToolExecutor.DECORATION_LINE.some(re => re.test(line))) continue;
            return true;
        }
        return false;
    }

    /**
     * `exit 1`이 **진짜 실패**임을 말해주는 stderr 시그니처. 아래 규칙을 반드시 지킬 것.
     *
     * - **실측으로 확인한 것만 넣는다.** 목록이 커질수록 정상 부산물을 실패로 뒤집을 확률이
     *   올라가고, 그것이 `0.1.26`에서 없앤 WARNING 도배의 재발 경로다. 항목을 추가할 땐
     *   **음성 대조**(grep 매치 없음·diff 차이·테스트 실패가 여전히 success인지)를 함께 돌린다.
     * - **판정 방향은 한쪽뿐이다** — 오늘 success인 것 중 입증된 것만 failure로 내린다.
     *   매치되지 않으면 종전 동작 그대로이므로, 목록의 공백은 회귀가 아니라 미탐이다.
     * - ⚠ **로케일 의존이 남은 우회다(근본 해결 아님).** 한국어 Windows에서 PowerShell로
     *   폴백되면 메시지가 지역화돼 매치되지 않는다 → 그 환경의 `cat` 실패는 여전히 success로
     *   보고된다. 종료 코드만으로는 구분할 수 없다는 것이 남은 근본 원인이다.
     *
     * 실측(2026-08-05, GNU coreutils 9.5 / bash): `cat`·`cp`·`rm`·`mkdir`·`cd`의 없는 경로,
     * 권한 거부, 파이썬 예외/모듈 없음이 모두 **exit 1 + stdout 비었음 + 아래 문구**였다.
     */
    private static readonly EXIT1_FAILURE_SIGNATURES: Array<{ re: RegExp; label: string }> = [
        { re: /no such file or directory/i, label: '대상 경로 없음' },
        { re: /permission denied/i, label: '권한 없음' },
        { re: /command not found/i, label: '명령 없음' },
        { re: /no module named/i, label: '파이썬 모듈 없음' },
        { re: /traceback \(most recent call last\)/i, label: '파이썬 예외' },
        // ⚠ 검증(§11) — Windows PowerShell/cmd의 영문 로케일 문구. 이 환경 실측 미완이라
        //   매치되지 않을 수 있다(그 경우 종전 동작 = success 유지).
        { re: /is not recognized as (an internal|the name of)/i, label: '명령 없음(Windows)' },
    ];

    /**
     * `exit 1`의 stderr가 **입증된 실패 시그니처**를 담고 있는가. 매치되면 사람이 읽을 라벨,
     * 아니면 null(= 정상 부산물로 간주). 호출부(`bash()`)는 **stdout이 비었을 때만** 부른다.
     */
    private _stderrLooksRealFailure(stderr: string): string | null {
        const s = (stderr || '').trim();
        if (!s) return null;
        for (const { re, label } of ToolExecutor.EXIT1_FAILURE_SIGNATURES) {
            if (re.test(s)) return label;
        }
        return null;
    }

    /**
     * JS 자체 glob 매칭. node-glob 같은 외부 의존 없이 단순 패턴 처리.
     * 지원: **(임의 깊이), *(임의 문자), ?(1자), {a,b}(대안), 정확 매칭. 흔한 케이스만 — node_modules/.git 자동 스킵.
     */
    private async collectGlobMatches(rootPath: string, pattern: string, limit: number,
                                     signal?: AbortSignal): Promise<string[]> {
        const results: string[] = [];
        const SKIP_DIRS = new Set([
            'node_modules', '.git', '.venv', 'venv', '__pycache__', 'dist', 'build', '.next',
            'out', 'obj', 'bin', 'target', 'vendor', 'third_party', 'thirdparty', 'deps',
            '.deps', '.libs', 'CMakeFiles', '.cache', '.ccache', 'Debug', 'Release',
        ]);
        const regex = this.globToRegex(pattern);

        const MAX_ENTRIES = 300_000;
        const MAX_MS = 20_000;
        const READDIR_TIMEOUT_MS = 4_000;
        const startTime = Date.now();
        const deadline = startTime + MAX_MS;
        let visited = 0;
        let hungSkip = false;
        this._lastGlobTruncated = false;

        const walk = async (dir: string, depth: number): Promise<void> => {
            if (results.length >= limit || depth > 20 || this._lastGlobTruncated) return;
            if (signal?.aborted) { this._lastGlobTruncated = true; return; }
            if (Date.now() > deadline) { this._lastGlobTruncated = true; return; }
            let entries: { name: string; isDir: boolean }[];
            try {
                const dirents = await this._withTimeout(
                    fs.readdir(dir, { withFileTypes: true }), READDIR_TIMEOUT_MS, 'readdir');
                entries = dirents.map(d => ({ name: d.name, isDir: d.isDirectory() }));
            } catch (_) { hungSkip = true; return; }
            for (const entry of entries) {
                if (results.length >= limit || this._lastGlobTruncated) return;
                if (signal?.aborted) { this._lastGlobTruncated = true; return; }
                if (++visited % 5000 === 0) {
                    if (visited > MAX_ENTRIES || (Date.now() - startTime) > MAX_MS) {
                        this._lastGlobTruncated = true;
                        return;
                    }
                    await new Promise<void>(r => setImmediate(r));
                }
                const fullPath = path.join(dir, entry.name);
                if (entry.isDir) {
                    if (SKIP_DIRS.has(entry.name) || entry.name.startsWith('.')
                        || entry.name.startsWith('cmake-build')) continue;
                    await walk(fullPath, depth + 1);
                } else {
                    const rel = path.relative(rootPath, fullPath).split(path.sep).join('/');
                    if (regex.test(rel)) results.push(fullPath);
                }
            }
        };
        await walk(rootPath, 0);
        if (hungSkip) this._lastGlobTruncated = true;
        return results;
    }

    //
    // 단순 glob → 정규식 변환.
    //   doublestar (** ) = 임의 깊이 (/ 포함), single-star (*) = 같은 디렉토리 내 임의 문자,
    //   ? = 1자, 그 외 리터럴
    //   파일명만 매칭하는 단일 패턴(예: "*.py")이면 자동으로 "doublestar/*.py"로 확장
    //   "doublestar/" 다음 패턴은 루트도 매칭 (예: doublestar/foo.py는 foo.py도 매칭)
    //
    // 직접 토큰 단위 변환 (기존 escape→unescape 방식은 별·물음표가 escape set에서 누락되어
    // doublestar/* 같은 일반 패턴이 invalid regex로 떨어졌던 회귀 — review 디렉토리
    // 펼침 실패의 직접 원인).
    //
    // NOTE: 주석에서 doublestar 표기를 풀어쓴 이유는 JSDoc 블록(/**...*/) 안에서 doublestar +
    // slash 시퀀스가 주석을 조기 종료시키기 때문. // 일반 주석으로 전환하여 회피.
    //   중괄호 대안 {a,b} = 정규식 안의 대안 (?:a|b)로 바꾼다 (예: doublestar/*.{c,h} = .c 또는 .h). 중첩 가능.
    //   모델은 확장자 여러 개를 한 번에 찾을 때 이 꼴을 흔히 쓴다 — 글자 그대로 매칭하면 0건이 되고,
    //   모델은 "그런 파일이 없다"고 단정한다(2026-11-15 실측: 프로젝트 파악 3회 모두 .c/.h가 없다고 답했다).
    //   패턴을 대안마다 펼쳐 OR로 묶지 않는 까닭: 경로 하나를 대안 수만큼 다시 매칭해 비용이 대안 수에 비례하고
    //   (확장자 16개 15배 · 64개 60배, 2026-11-15 실측), 곱에 상한을 두면 상한을 넘은 패턴이 다시 0건이 된다.
    //   이 변환은 정규식 길이가 패턴 길이에 비례하므로 상한이 없다.
    //   쉼표 없는 중괄호({a})와 짝 없는 중괄호는 글자 그대로 둔다. 파일명만 준 패턴의 자동 확장은
    //   패턴 전체에 "/"가 없을 때만이다 — {x/*.c,*.h}의 *.h는 루트에서만 찾는다(셸 glob과 같은 뜻).
    private globToRegex(pattern: string): RegExp {
        let p = pattern || '**/*';
        if (!p.includes('/')) p = `**/${p}`;
        const braces = this.braceRoles(p);
        const REGEX_SPECIALS = '.+^${}()|[]\\/';
        let regex = '';
        for (let i = 0; i < p.length; i++) {
            const c = p[i];
            const role = braces.get(i);
            if (role === 'open') {
                regex += '(?:';
            } else if (role === 'sep') {
                regex += '|';
            } else if (role === 'close') {
                regex += ')';
            } else if (c === '*') {
                if (p[i + 1] === '*') {
                    regex += '.*';
                    i++;
                    if (p[i + 1] === '/') i++;
                } else {
                    regex += '[^/]*';
                }
            } else if (c === '?') {
                regex += '[^/]';
            } else if (REGEX_SPECIALS.includes(c)) {
                regex += '\\' + c;
            } else {
                regex += c;
            }
        }
        return new RegExp('^' + regex + '$');
    }

    //
    // 대안으로 읽을 중괄호의 자리를 찾는다: 위치 → 'open'({) · 'sep'(그 묶음 바로 아래의 ,) · 'close'(}).
    //   짝이 맞고 쉼표가 하나 이상인 묶음만 대안이다. 나머지 {, }, ,는 표에 없으므로 글자 그대로 매칭된다.
    //
    private braceRoles(p: string): Map<number, 'open' | 'sep' | 'close'> {
        const roles = new Map<number, 'open' | 'sep' | 'close'>();
        const stack: { open: number; seps: number[] }[] = [];
        for (let i = 0; i < p.length; i++) {
            const c = p[i];
            if (c === '{') {
                stack.push({ open: i, seps: [] });
            } else if (c === ',' && stack.length) {
                stack[stack.length - 1].seps.push(i);
            } else if (c === '}' && stack.length) {
                const group = stack.pop() as { open: number; seps: number[] };
                if (group.seps.length) {
                    roles.set(group.open, 'open');
                    for (const s of group.seps) roles.set(s, 'sep');
                    roles.set(i, 'close');
                }
            }
        }
        return roles;
    }

    // ── VSCode 전용 도구 ────────────────────────────────────────

    private severityName(s: vscode.DiagnosticSeverity): string {
        switch (s) {
            case vscode.DiagnosticSeverity.Error:       return 'error';
            case vscode.DiagnosticSeverity.Warning:     return 'warning';
            case vscode.DiagnosticSeverity.Information: return 'info';
            case vscode.DiagnosticSeverity.Hint:        return 'hint';
            default: return 'unknown';
        }
    }

    private filterDiagBySeverity(
        diag: vscode.Diagnostic,
        filter: string,
    ): boolean {
        if (filter === 'all' || !filter) return true;
        return this.severityName(diag.severity) === filter;
    }

    private async getDiagnostics(
        args: { file_path?: string; severity?: string },
    ): Promise<{ output: string; success: boolean }> {
        const sev = args.severity || 'all';
        const lines: string[] = [];

        if (args.file_path) {
            const fullPath = path.resolve(this.workspace, args.file_path);
            const uri = vscode.Uri.file(fullPath);
            const diags = vscode.languages.getDiagnostics(uri);
            for (const d of diags) {
                if (!this.filterDiagBySeverity(d, sev)) continue;
                lines.push(this.formatDiag(args.file_path, d));
            }
        } else {
            const allDiags = vscode.languages.getDiagnostics();
            for (const [uri, diags] of allDiags) {
                if (uri.scheme !== 'file') continue;
                const rel = path.relative(this.workspace, uri.fsPath);
                if (rel.startsWith('..')) continue;
                for (const d of diags) {
                    if (!this.filterDiagBySeverity(d, sev)) continue;
                    lines.push(this.formatDiag(rel, d));
                }
            }
        }

        if (lines.length === 0) {
            return { output: `(진단 ${sev === 'all' ? '' : sev + ' '}없음)`, success: true };
        }
        const MAX = 200;
        let output = lines.slice(0, MAX).join('\n');
        if (lines.length > MAX) {
            output += `\n\n... (${lines.length - MAX}건 생략)`;
        }
        return { output, success: true };
    }

    private formatDiag(filePath: string, d: vscode.Diagnostic): string {
        const sev = this.severityName(d.severity).toUpperCase();
        const line = d.range.start.line + 1;
        const col = d.range.start.character + 1;
        const src = d.source ? ` [${d.source}]` : '';
        return `${filePath}:${line}:${col} ${sev}${src} ${d.message}`;
    }

    private async getSelection(
        _args: Record<string, never>,
    ): Promise<{ output: string; success: boolean }> {
        const editor = vscode.window.activeTextEditor;
        if (!editor) {
            return {
                output: (
                    '⚠️ 활성 에디터 없음 — 사용자에게 어떤 코드를 가리키는지 명확히 ' +
                    '확인 요청하거나, 첨부된 파일 경로로 작업하세요.'
                ),
                success: false,
            };
        }
        const sel = editor.selection;
        if (sel.isEmpty) {
            const fp = editor.document.uri.scheme === 'file'
                ? path.relative(this.workspace, editor.document.uri.fsPath)
                : editor.document.uri.toString();
            return {
                output: (
                    `⚠️ 활성 에디터에 선택된 텍스트가 없습니다 ` +
                    `(커서만 있음: ${fp}:${sel.active.line + 1}:${sel.active.character + 1}). ` +
                    `사용자에게 코드를 드래그로 선택하거나 어떤 영역을 가리키는지 명확히 알려달라고 요청하세요.`
                ),
                success: false,
            };
        }
        const text = editor.document.getText(sel);
        const fp = editor.document.uri.scheme === 'file'
            ? path.relative(this.workspace, editor.document.uri.fsPath)
            : editor.document.uri.toString();
        const range = `${sel.start.line + 1}:${sel.start.character + 1}-${sel.end.line + 1}:${sel.end.character + 1}`;
        return {
            output: `## 선택 영역 (${fp} ${range})\n\n${text}`,
            success: true,
        };
    }

    private async runInTerminal(
        args: { command: string; name?: string; show?: boolean },
    ): Promise<{ output: string; success: boolean }> {
        if (!args.command) {
            return { output: '명령이 비어있습니다', success: false };
        }
        const name = args.name || 'DeepAssist';
        let term = vscode.window.terminals.find((t) => t.name === name);
        if (!term) {
            term = vscode.window.createTerminal({ name, cwd: this.workspace });
        }
        if (args.show !== false) {
            term.show(true);
        }
        term.sendText(args.command, true);
        return {
            output: (
                `명령을 터미널 '${name}'에 전송했습니다.\n` +
                `명령: ${args.command}\n\n` +
                `⚠️ 이 도구는 출력을 캡처하지 않습니다. 사용자가 결과를 보고 알려주거나, ` +
                `결과 캡처가 필요하면 Bash 도구를 사용하세요.`
            ),
            success: true,
        };
    }

    private symbolKindName(kind: vscode.SymbolKind): string {
        const names = [
            'File', 'Module', 'Namespace', 'Package', 'Class', 'Method',
            'Property', 'Field', 'Constructor', 'Enum', 'Interface', 'Function',
            'Variable', 'Constant', 'String', 'Number', 'Boolean', 'Array',
            'Object', 'Key', 'Null', 'EnumMember', 'Struct', 'Event',
            'Operator', 'TypeParameter',
        ];
        return names[kind] || `Kind${kind}`;
    }

    private formatSymbolTree(
        symbols: vscode.DocumentSymbol[],
        depth: number = 0,
    ): string[] {
        const lines: string[] = [];
        const indent = '  '.repeat(depth);
        for (const s of symbols) {
            const range = `${s.range.start.line + 1}-${s.range.end.line + 1}`;
            lines.push(`${indent}${this.symbolKindName(s.kind)} ${s.name} (${range})`);
            if (s.children && s.children.length > 0) {
                lines.push(...this.formatSymbolTree(s.children, depth + 1));
            }
        }
        return lines;
    }

    private async getOutline(
        args: { file_path: string },
    ): Promise<{ output: string; success: boolean }> {
        const fullPath = path.resolve(this.workspace, args.file_path);
        const uri = vscode.Uri.file(fullPath);
        try {
            await this._withTimeout(vscode.workspace.openTextDocument(uri), 15_000, 'openDoc');
        } catch (e: any) {
            return { output: `파일 열기 실패/지연: ${e.message}`, success: false };
        }
        let symbols: vscode.DocumentSymbol[] | vscode.SymbolInformation[] | undefined;
        try {
            symbols = await this._withTimeout(
                vscode.commands.executeCommand<vscode.DocumentSymbol[] | vscode.SymbolInformation[]>(
                    'vscode.executeDocumentSymbolProvider', uri),
                15_000, 'outline');
        } catch (e: any) {
            return { output: `Outline 조회 지연/실패: ${e.message}`, success: false };
        }
        if (!symbols || symbols.length === 0) {
            return {
                output: '(LSP outline 없음 — 언어 확장이 설치되었는지, 파일이 LSP가 인식하는 형식인지 확인하세요)',
                success: true,
            };
        }
        if ('children' in symbols[0]) {
            const lines = this.formatSymbolTree(symbols as vscode.DocumentSymbol[]);
            return { output: lines.join('\n'), success: true };
        }
        const lines = (symbols as vscode.SymbolInformation[]).map((s) => {
            const range = `${s.location.range.start.line + 1}-${s.location.range.end.line + 1}`;
            return `${this.symbolKindName(s.kind)} ${s.name} (${range})`;
        });
        return { output: lines.join('\n'), success: true };
    }

    private async findSymbol(
        args: { query: string; max_results?: number },
    ): Promise<{ output: string; success: boolean }> {
        const max = args.max_results || 30;
        const symbols = await vscode.commands.executeCommand<vscode.SymbolInformation[]>(
            'vscode.executeWorkspaceSymbolProvider', args.query,
        );
        if (!symbols || symbols.length === 0) {
            return { output: `(심볼 매칭 없음: "${args.query}")`, success: true };
        }
        const lines = symbols.slice(0, max).map((s) => {
            const fp = s.location.uri.scheme === 'file'
                ? path.relative(this.workspace, s.location.uri.fsPath)
                : s.location.uri.toString();
            const line = s.location.range.start.line + 1;
            const cls = s.containerName ? ` <${s.containerName}>` : '';
            return `${this.symbolKindName(s.kind)} ${s.name}${cls} — ${fp}:${line}`;
        });
        let output = lines.join('\n');
        if (symbols.length > max) {
            output += `\n\n... (${symbols.length - max}건 생략, max_results 늘려서 재호출 가능)`;
        }
        return { output, success: true };
    }

    /**
     * LLM이 1-based로 보낸 (line, character)를 VSCode `Position`(0-based)으로 변환하면서
     * 문서 범위 + 식별자 위치 검증. 어긋나면 명시적 에러 메시지를 반환하여 LLM이
     * "참조 없음" / "정의 없음"으로 오해하지 않도록 함.
     *
     * 반환:
     *   - 정상이면 [Position, null]
     *   - 검증 실패면 [null, 사용자에게 보낼 에러 메시지]
     */
    private async _resolvePositionFromOneBased(
        uri: vscode.Uri, oneBasedLine: number, oneBasedChar: number,
    ): Promise<[vscode.Position | null, string | null]> {
        let doc: vscode.TextDocument;
        try {
            doc = await this._withTimeout(vscode.workspace.openTextDocument(uri), 15_000, 'openDoc');
        } catch (e: any) {
            return [null, `파일 열기 실패/지연: ${e.message}`];
        }
        const lineIdx = (oneBasedLine | 0) - 1;
        const charIdx = (oneBasedChar | 0) - 1;
        if (lineIdx < 0 || lineIdx >= doc.lineCount) {
            return [null, (
                `❌ 줄 번호가 파일 범위를 벗어납니다 — 입력 line=${oneBasedLine}, ` +
                `파일 총 ${doc.lineCount}줄. Grep/Read 결과의 줄 번호를 다시 확인하세요.`
            )];
        }
        const lineText = doc.lineAt(lineIdx).text;
        if (charIdx < 0 || charIdx > lineText.length) {
            return [null, (
                `❌ 컬럼이 줄 범위를 벗어납니다 — 입력 character=${oneBasedChar}, ` +
                `줄 ${oneBasedLine} 길이 ${lineText.length}자.`
            )];
        }
        const pos = new vscode.Position(lineIdx, charIdx);
        const wordRange = doc.getWordRangeAtPosition(pos);
        if (!wordRange) {
            return [null, (
                `⚠️ 해당 위치(${oneBasedLine}:${oneBasedChar})에 식별자가 없습니다 — ` +
                `공백·주석·연산자 위치일 수 있습니다. 함수·변수 이름의 정확한 줄/컬럼을 ` +
                `Grep으로 다시 확인하세요. 예: "grep -n 함수명 file" 결과의 줄/콜론 다음 컬럼.`
            )];
        }
        return [pos, null];
    }

    private async findReferences(
        args: { file_path: string; line: number; character: number },
    ): Promise<{ output: string; success: boolean }> {
        const fullPath = path.resolve(this.workspace, args.file_path);
        const uri = vscode.Uri.file(fullPath);
        const [pos, err] = await this._resolvePositionFromOneBased(uri, args.line, args.character);
        if (!pos) {
            return { output: err!, success: false };
        }
        let refs: vscode.Location[] | undefined;
        try {
            refs = await this._withTimeout(
                vscode.commands.executeCommand<vscode.Location[]>('vscode.executeReferenceProvider', uri, pos),
                15_000, 'references');
        } catch (e: any) {
            return { output: `참조 조회 지연/실패: ${e.message}`, success: false };
        }
        if (!refs || refs.length === 0) {
            return { output: '(참조 없음 — 식별자는 확인됐으나 LSP가 사용처를 찾지 못함)', success: true };
        }
        const lines = refs.map((r) => {
            const fp = r.uri.scheme === 'file'
                ? path.relative(this.workspace, r.uri.fsPath)
                : r.uri.toString();
            return `${fp}:${r.range.start.line + 1}:${r.range.start.character + 1}`;
        });
        return { output: lines.join('\n'), success: true };
    }

    private async goToDefinition(
        args: { file_path: string; line: number; character: number },
    ): Promise<{ output: string; success: boolean }> {
        const fullPath = path.resolve(this.workspace, args.file_path);
        const uri = vscode.Uri.file(fullPath);
        const [pos, err] = await this._resolvePositionFromOneBased(uri, args.line, args.character);
        if (!pos) {
            return { output: err!, success: false };
        }
        const defs = await vscode.commands.executeCommand<
            vscode.Location[] | vscode.LocationLink[]
        >('vscode.executeDefinitionProvider', uri, pos);
        if (!defs || defs.length === 0) {
            return { output: '(정의 위치를 찾을 수 없음 — 식별자는 확인됐으나 LSP 매칭 실패)', success: true };
        }
        const lines = defs.map((d) => {
            const u = 'targetUri' in d ? d.targetUri : d.uri;
            const r = 'targetRange' in d ? d.targetRange : d.range;
            const fp = u.scheme === 'file'
                ? path.relative(this.workspace, u.fsPath)
                : u.toString();
            return `${fp}:${r.start.line + 1}:${r.start.character + 1}`;
        });
        return { output: lines.join('\n'), success: true };
    }

    // ── 웹 도구 (무API키) ─────────────────────────────────────────
    // 서버는 폐쇄망이라 인터넷이 안 되므로, 서버 빌트인 WebSearch/WebFetch를 끄고(disallowed)
    // 인터넷이 되는 클라 PC에서 native로 실행한다. 사내 프록시·보안 인터스티셜·SSRF를 여기서 통제.
    // 크로스 플랫폼(Windows/Linux) — Node fetch(undici)와 정규식 파서만 사용, curl/bash 합성 없음.

    private static readonly WEB_UA =
        'Mozilla/5.0 (compatible; DeepAssist/1.0; +vscode-extension)';

    /** DuckDuckGo 엔드포인트 — 한쪽이 503을 뱉어도 다른 쪽은 살아 있는 경우가 많다(마크업이 다르므로
     *  파서가 두 형태를 모두 읽는다 → `_parseDuckDuckGo`). 순서대로 순회한다.
     *  ⚠ 실측(2026-08-05, 데이터센터 IP): html 쪽은 200 + 결과 10건, lite 쪽은 **202 + 봇 챌린지
     *  페이지**(GET·POST 동일)였다. 웹 egress는 서버가 아니라 **사용자 PC**에서 나가므로 이 결과가
     *  배포 환경을 대표하지 않는다 — 그래서 lite를 빼지 않고 남기되, 챌린지 응답을 결과 0건으로
     *  오인하지 않도록 `_looksDdgChallenge`로 따로 분류한다(레이트리밋을 '검색 결과 없음'으로
     *  보고하면 모델이 사실과 다른 결론을 낸다). */
    private static readonly DDG_ENDPOINTS = [
        (q: string) => `https://html.duckduckgo.com/html/?q=${q}`,
        (q: string) => `https://lite.duckduckgo.com/lite/?q=${q}`,
    ];
    /** 총 시도 횟수(엔드포인트 순회 포함)와 시도 사이 대기(지수 백오프). */
    private static readonly WEB_SEARCH_ATTEMPTS = 3;
    private static readonly WEB_SEARCH_BACKOFF_MS = [1_000, 2_000];

    /**
     * WebSearch — DuckDuckGo HTML 엔드포인트를 스크레이핑(무API키, ddgs가 내부적으로 하는 것과 동일).
     * 결과는 제목/URL/스니펫 목록. 모델은 이어서 web_fetch로 볼 URL을 고른다.
     *
     * ⚠ **일시적 실패로 검색 전체를 포기하지 않는다.** 실측에서 DDG의 단발성 503 하나가
     * 그대로 도구 실패가 되고, 모델은 그 한 번의 실패를 보고 검색을 접은 뒤 예고문만 남기고
     * 턴을 끝냈다(서버 턴 요약의 '도구 실패 후 포기'). 그래서 **재시도할 가치가 있는 실패에만**
     * 엔드포인트를 바꿔가며 지수 백오프로 재시도한다.
     * 재시도하지 않는 것: 보안 인터스티셜·4xx(요청 자체가 거부됨)·TLS 실패·서버 취소 —
     * 같은 요청을 다시 보내도 결과가 같으므로 기다림만 늘어난다.
     */
    private async webSearch(args: { query: string; max_results?: number }, signal?: AbortSignal) {
        const query = (args.query || '').trim();
        if (!query) return { output: '❌ query가 비어 있습니다', success: false };
        const maxResults = Math.max(1, Math.min(20, args.max_results || 6));
        const q = encodeURIComponent(query);
        const endpoints = ToolExecutor.DDG_ENDPOINTS;
        let lastError = '';
        let emptyHits = 0;
        const tried: string[] = [];

        for (let attempt = 0; attempt < ToolExecutor.WEB_SEARCH_ATTEMPTS; attempt++) {
            if (attempt > 0) {
                const waitMs = ToolExecutor.WEB_SEARCH_BACKOFF_MS[attempt - 1]
                    ?? ToolExecutor.WEB_SEARCH_BACKOFF_MS[ToolExecutor.WEB_SEARCH_BACKOFF_MS.length - 1];
                if (!await this._sleep(waitMs, signal)) {
                    return { output: `⏹️ 서버가 요청을 취소해 검색을 중단했습니다: ${query}`, success: false };
                }
            }
            const host = endpoints[attempt % endpoints.length];
            const url = host(q);
            tried.push(new URL(url).host);
            const res = await this._httpGet(url, { timeoutMs: 15_000, maxBytes: 2 * 1024 * 1024, signal });
            if (!res.ok) {
                if (!this._isRetryableWebFailure(res)) return { output: res.error!, success: false };
                lastError = res.error!;
                continue;
            }
            const html = res.body!;
            if (this._looksBlocked(html, res.contentType)) {
                return {
                    output: '⚠️ 사내 보안정책으로 차단된 검색 요청으로 보입니다 (보안 게이트웨이 인터스티셜). '
                        + '다른 방법이나 키워드를 시도하세요.',
                    success: false,
                };
            }
            if (this._looksDdgChallenge(html)) {
                lastError = `❌ DuckDuckGo가 봇 차단(레이트리밋) 페이지를 반환했습니다 — ${tried[attempt]}`;
                continue;
            }
            const results = this._parseDuckDuckGo(html, maxResults);
            if (results.length === 0) { emptyHits++; continue; }
            const lines = results.map((r, i) => `${i + 1}. ${r.title}\n   ${r.url}${r.snippet ? `\n   ${r.snippet}` : ''}`);
            const retried = attempt > 0 ? ` [${attempt + 1}번째 시도 · ${tried[attempt]}]` : '';
            return {
                output: `🔍 웹 검색 결과 (${results.length}건) — "${query}"${retried}\n\n${lines.join('\n\n')}`,
                success: true,
            };
        }

        if (emptyHits && !lastError) {
            return {
                output: `🔍 '${query}' 검색 결과를 찾지 못했습니다 (결과 없음 또는 DuckDuckGo 마크업 변경).`,
                success: true,
            };
        }
        return {
            output: `${lastError}\n`
                + `↑ 검색 엔드포인트 ${ToolExecutor.WEB_SEARCH_ATTEMPTS}회 시도(${[...new Set(tried)].join(', ')}) 모두 실패했습니다`
                + `${emptyHits ? ` (그중 ${emptyHits}회는 응답은 왔으나 결과 0건)` : ''}.\n`
                + `일시적 장애일 수 있습니다 — 다른 검색어로 다시 시도하거나, 아는 URL이 있으면 web_fetch로 직접 읽으세요. `
                + `검색이 안 된다는 이유로 답변 없이 끝내지 마세요.`,
            success: false,
        };
    }

    /**
     * DuckDuckGo 봇 차단(anomaly 챌린지) 응답인가. 실측: 상태코드 **202**에 `anomaly.js`·
     * `/anomaly/images/challenge/…`를 담은 페이지가 온다(정상 결과 페이지엔 없는 표식).
     * 이걸 '결과 0건'으로 처리하면 레이트리밋이 "그런 검색 결과는 없다"로 둔갑한다.
     */
    private _looksDdgChallenge(html: string): boolean {
        return /anomaly\.js|\/anomaly\/images\/challenge\//i.test(html);
    }

    /**
     * 재시도할 가치가 있는 웹 실패인가 — 5xx/429(서버가 지금 못 받는 상태)·네트워크 오류·타임아웃만.
     * 4xx(요청 거부)·TLS 검증 실패·서버 취소는 같은 요청을 반복해도 결과가 같으므로 즉시 포기한다.
     */
    private _isRetryableWebFailure(res: { status?: number; kind?: string }): boolean {
        if (res.kind === 'abort') return false;
        if (res.kind === 'tls') return false;
        if (typeof res.status === 'number') return res.status === 429 || res.status >= 500;
        return res.kind === 'network' || res.kind === 'timeout';
    }

    /** 취소 가능한 대기. 반환값 false = 대기 중 취소됨(호출부가 중단으로 처리). */
    private _sleep(ms: number, signal?: AbortSignal): Promise<boolean> {
        if (signal?.aborted) return Promise.resolve(false);
        return new Promise<boolean>((resolve) => {
            let timer: NodeJS.Timeout;
            const onAbort = () => { clearTimeout(timer); resolve(false); };
            timer = setTimeout(() => {
                signal?.removeEventListener('abort', onAbort);
                resolve(true);
            }, ms);
            signal?.addEventListener('abort', onAbort, { once: true });
        });
    }

    /**
     * WebFetch — URL 전문 읽기. HTML → 본문 텍스트 추출(script/style 제거 + 태그 스트립 + 공백 정리).
     * SSRF 방어(사설/루프백/링크로컬 거부) · 리다이렉트 follow · 타임아웃 · 크기 상한 · 차단 감지.
     */
    private async webFetch(args: { url: string }, signal?: AbortSignal) {
        const raw = (args.url || '').trim();
        if (!raw) return { output: '❌ url이 비어 있습니다', success: false };
        let target: URL;
        try { target = new URL(raw); }
        catch { return { output: `❌ 잘못된 URL입니다: ${raw}`, success: false }; }
        if (!/^https?:$/.test(target.protocol)) {
            return { output: `❌ http/https URL만 지원합니다 (받은 프로토콜: ${target.protocol})`, success: false };
        }
        if (this._isBlockedHost(target.hostname)) {
            return {
                output: `❌ 내부망/로컬 주소는 접근할 수 없습니다 (SSRF 방지): ${target.hostname}`,
                success: false,
            };
        }
        const res = await this._httpGet(target.toString(), { timeoutMs: 20_000, maxBytes: 2 * 1024 * 1024, signal });
        if (!res.ok) return { output: res.error!, success: false };
        const body = res.body!;
        if (this._looksBlocked(body, res.contentType)) {
            return {
                output: `⚠️ 사내 보안정책으로 차단된 URL로 보입니다 (보안 게이트웨이 인터스티셜): ${target.hostname}`,
                success: false,
            };
        }
        const ct = res.contentType || '';
        const text = /application\/json|text\/plain|\bxml\b/i.test(ct) ? body.trim() : this._extractText(body);
        const MAX_CHARS = 30_000;
        const truncated = text.length > MAX_CHARS;
        const shown = truncated ? text.slice(0, MAX_CHARS) : text;
        const redirected = res.finalUrl && res.finalUrl !== target.toString() ? ` (→ ${res.finalUrl})` : '';
        const encNote = res.encoding && res.encoding !== 'utf-8' ? ` [인코딩: ${res.encoding}]` : '';
        const warnNote = res.encodingWarning ? `\n⚠ ${res.encodingWarning}` : '';
        const header = `🌐 ${target.toString()}${redirected}${encNote}${warnNote}`;
        if (!shown.trim()) {
            return { output: `${header}\n\n(본문에서 추출할 텍스트가 없습니다 — content-type: ${ct || '미상'})`, success: true };
        }
        return {
            output: `${header}\n\n${shown}${truncated ? `\n\n… (본문이 길어 ${MAX_CHARS}자에서 잘림)` : ''}`,
            success: true,
        };
    }

    /**
     * 공통 GET — undici fetch(전역 fetch가 아닌 undici 제공 fetch를 써 dispatcher 타입 일치 보장).
     * 사내 프록시 dispatcher 장착 · abort 타임아웃 · 스트리밍 크기 상한. 전역 fetch는 HTTP_PROXY를
     * 자동으로 타지 않으므로, VSCode http.proxy(또는 프록시 환경변수)를 ProxyAgent로 명시 장착한다.
     */
    private async _httpGet(
        url: string,
        opts: { timeoutMs: number; maxBytes: number; signal?: AbortSignal },
    ): Promise<{
        ok: boolean; body?: string; contentType?: string; finalUrl?: string; error?: string;
        /** 본문 디코딩에 실제로 쓴 인코딩 라벨. */
        encoding?: string;
        /** 선언된 charset을 그대로 따르지 못했을 때의 사유. */
        encodingWarning?: string;
        /** 실패가 HTTP 응답이었을 때의 상태 코드. 재시도 판단의 근거(webSearch). */
        status?: number;
        /** 실패의 성격 — 사실만 돌려주고 재시도 여부는 호출부가 정한다. */
        kind?: 'http' | 'network' | 'timeout' | 'abort' | 'tls';
    }> {
        const controller = new AbortController();
        const onAbort = () => controller.abort();
        if (opts.signal) {
            if (opts.signal.aborted) controller.abort();
            else opts.signal.addEventListener('abort', onAbort, { once: true });
        }
        let timer: ReturnType<typeof setTimeout> | undefined;
        try {
            const dispatcher = await getProxyDispatcher(url);
            timer = setTimeout(() => controller.abort(), opts.timeoutMs);
            const init: Parameters<typeof undiciFetch>[1] = {
                method: 'GET',
                redirect: 'follow',
                signal: controller.signal,
                headers: {
                    'User-Agent': ToolExecutor.WEB_UA,
                    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                    'Accept-Language': 'ko,en;q=0.8',
                },
            };
            if (dispatcher) (init as any).dispatcher = dispatcher;
            const res = await undiciFetch(url, init);
            const contentType = res.headers.get('content-type') || '';
            const bytes = await this._readCappedBytes(res, opts.maxBytes);
            if (!res.ok) {
                let detailNote = '';
                try {
                    const detail = decodeHttpBody(bytes.subarray(0, 2048), contentType).text.trim();
                    if (detail) detailNote = `\n[응답 본문]\n${detail.slice(0, 2000)}`;
                } catch { }
                return { ok: false, status: res.status, kind: 'http',
                         error: `❌ HTTP ${res.status} ${res.statusText || ''} — ${url}${detailNote}`.trim() };
            }
            const decoded = decodeHttpBody(bytes, contentType);
            return {
                ok: true,
                body: decoded.text,
                contentType,
                finalUrl: res.url,
                encoding: decoded.encoding,
                encodingWarning: decoded.warning,
            };
        } catch (e: any) {
            if (e?.name === 'AbortError') {
                if (opts.signal?.aborted) {
                    return { ok: false, kind: 'abort', error: `⏹️ 서버가 요청을 취소해 중단했습니다 — ${url}` };
                }
                return { ok: false, kind: 'timeout',
                         error: `❌ 요청 실패: 요청 타임아웃 (${Math.round(opts.timeoutMs / 1000)}초 초과) — ${url}` };
            }
            const code = String(e?.cause?.code || e?.code || '');
            if (/CERT|SELF_SIGNED|UNABLE_TO_VERIFY|CHAIN/i.test(code)) {
                return { ok: false, kind: 'tls', error:
                    `❌ 웹 요청 실패: TLS 인증서 검증 실패 (${code}). 사내 보안 프록시(SSL 가로채기) 환경일 수 있습니다.\n`
                    + `   대개 시스템 인증서로 자동 인식되지만, 안 되면 설정 'deepassist.tls.caFile'에 사내 루트 CA(PEM) 경로를 지정하세요.\n`
                    + `   원본: ${e?.cause?.message || e?.message || String(e)} — ${url}` };
            }
            const msg = e?.cause?.message || e?.message || String(e);
            return { ok: false, kind: 'network', error: `❌ 요청 실패: ${msg} — ${url}` };
        } finally {
            if (timer) clearTimeout(timer);
            opts.signal?.removeEventListener('abort', onAbort);
        }
    }

    /**
     * 응답 본문을 maxBytes까지만 스트리밍 수집(대용량 페이지 메모리 폭주·행 방어).
     *
     * ⚠ **바이트로 돌려준다.** 여기서 디코딩하면 charset을 알 수 없어 UTF-8로 단정하게 되고,
     *   EUC-KR로 서빙하는 국내 사이트 본문이 전부 U+FFFD가 된다 — 디코딩은 헤더·BOM·meta를
     *   함께 보는 `decodeHttpBody`의 몫이다.
     */
    private async _readCappedBytes(res: Awaited<ReturnType<typeof undiciFetch>>, maxBytes: number): Promise<Buffer> {
        const stream: any = res.body;
        const reader = stream?.getReader?.();
        if (!reader) {
            try { return Buffer.from((await res.arrayBuffer()).slice(0, maxBytes)); }
            catch { return Buffer.alloc(0); }
        }
        const chunks: Uint8Array[] = [];
        let total = 0;
        while (total < maxBytes) {
            const { done, value } = await reader.read();
            if (done) break;
            if (value) { chunks.push(value); total += value.length; }
        }
        try { await reader.cancel(); } catch { }
        const buf = new Uint8Array(Math.min(total, maxBytes));
        let off = 0;
        for (const c of chunks) {
            if (off >= buf.length) break;
            const slice = c.subarray(0, buf.length - off);
            buf.set(slice, off);
            off += slice.length;
        }
        return Buffer.from(buf);
    }

    /**
     * 보안 게이트웨이 차단 페이지 감지. 벤더 시그니처·차단 문구를 앞부분에서 찾으면 raw HTML을
     * 흘리지 않고 명확한 실패로 처리 → 모델이 다른 소스를 시도. (시그니처는 실환경 PoC로 보강 대상.)
     */
    private _looksBlocked(html: string, contentType?: string): boolean {
        const sample = (html || '').slice(0, 4000).toLowerCase();
        if (!sample) return false;
        const sigs = [
            'zscaler', 'forcepoint', 'websense', 'blue coat', 'bluecoat', 'fortiguard', 'fortinet',
            'palo alto', 'mcafee web gateway', 'symantec web', 'trellix', 'netskope', 'sonicwall',
            'cisco umbrella', 'barracuda', 'web page blocked', 'this website is blocked',
            'access to this website is blocked', 'blocked by your organization', 'content filter',
            'web filter', '웹 필터', '차단된 사이트', '접근이 차단', '보안 정책에 의해', '유해 사이트',
        ];
        return sigs.some((s) => sample.includes(s));
    }

    /**
     * SSRF 방어 — 루프백/사설/링크로컬 호스트 fetch 거부(내부망 스캔 방지). 사내 보안 필수.
     * DNS 리바인딩까지는 막지 않지만(호스트명→IP 재확인은 별도), 리터럴 내부 주소는 차단한다.
     */
    private _isBlockedHost(hostname: string): boolean {
        const h = (hostname || '').toLowerCase().replace(/^\[|\]$/g, '');
        if (!h) return true;
        if (h === 'localhost' || h.endsWith('.localhost') || h === '::1' || h === '::') return true;
        const m = h.match(/^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/);
        if (m) {
            const a = +m[1], b = +m[2];
            if (a === 127 || a === 10 || a === 0) return true;
            if (a === 172 && b >= 16 && b <= 31) return true;
            if (a === 192 && b === 168) return true;
            if (a === 169 && b === 254) return true;
        }
        if (h.startsWith('fe80:') || h.startsWith('fc') || h.startsWith('fd')) return true;
        return false;
    }

    /** DuckDuckGo HTML 결과 파싱 — 결과 링크(result__a)와 스니펫(result__snippet)을 순서로 짝짓는다. */
    private _parseDuckDuckGo(html: string, max: number): Array<{ title: string; url: string; snippet: string }> {
        const out: Array<{ title: string; url: string; snippet: string }> = [];
        const snippets: string[] = [];
        const snippetRe = /<(a|td)\b([^>]*)>([\s\S]*?)<\/\1>/gi;
        let sm: RegExpExecArray | null;
        while ((sm = snippetRe.exec(html)) !== null) {
            if (/class\s*=\s*["'][^"']*result(?:__|-)snippet/i.test(sm[2])) {
                snippets.push(this._stripTags(sm[3]));
            }
        }
        const linkRe = /<a\b([^>]*)>([\s\S]*?)<\/a>/gi;
        let lm: RegExpExecArray | null;
        let idx = 0;
        while ((lm = linkRe.exec(html)) !== null && out.length < max) {
            const attrs = lm[1];
            if (!/class\s*=\s*["'][^"']*result(?:__a|-link)\b/i.test(attrs)) continue;
            const href = /href\s*=\s*["']([^"']+)["']/i.exec(attrs);
            const title = this._stripTags(lm[2]);
            const url = href ? this._resolveDdgUrl(href[1]) : '';
            if (title && url) out.push({ title, url, snippet: (snippets[idx] || '').slice(0, 300) });
            idx++;
        }
        return out;
    }

    /** DuckDuckGo 리다이렉트 링크(//duckduckgo.com/l/?uddg=…)에서 실제 목적지 URL을 복원. */
    private _resolveDdgUrl(href: string): string {
        let h = href;
        if (h.startsWith('//')) h = 'https:' + h;
        try {
            const u = new URL(h);
            const uddg = u.searchParams.get('uddg');
            return uddg ? decodeURIComponent(uddg) : u.toString();
        } catch { return ''; }
    }

    /** HTML → 본문 텍스트. script/style/주석 제거 + 블록태그를 개행으로 + 태그 스트립 + 엔티티 디코드 + 공백 정리. */
    private _extractText(html: string): string {
        let s = html || '';
        s = s.replace(/<script[\s\S]*?<\/script>/gi, ' ')
            .replace(/<style[\s\S]*?<\/style>/gi, ' ')
            .replace(/<!--[\s\S]*?-->/g, ' ')
            .replace(/<(head|nav|footer|noscript|svg)[\s\S]*?<\/\1>/gi, ' ');
        s = s.replace(/<\/(p|div|h[1-6]|li|tr|section|article)>/gi, '\n')
            .replace(/<br\s*\/?>/gi, '\n');
        s = s.replace(/<[^>]+>/g, ' ');
        s = this._decodeEntities(s);
        return s.replace(/[ \t\f\v]+/g, ' ').replace(/ *\n */g, '\n').replace(/\n{3,}/g, '\n\n').trim();
    }

    /** 태그 제거 + 엔티티 디코드 + 공백 축약(제목/스니펫 정리용). */
    private _stripTags(s: string): string {
        return this._decodeEntities((s || '').replace(/<[^>]*>/g, '')).replace(/\s+/g, ' ').trim();
    }

    /** 흔한 HTML 엔티티 디코드(파서·본문 추출 공용). */
    private _decodeEntities(s: string): string {
        return (s || '')
            .replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>')
            .replace(/&quot;/g, '"').replace(/&#0*39;/g, "'").replace(/&#x0*27;/gi, "'")
            .replace(/&apos;/g, "'").replace(/&nbsp;/g, ' ')
            .replace(/&#(\d+);/g, (_, n) => { try { return String.fromCodePoint(+n); } catch { return _; } })
            .replace(/&#x([0-9a-f]+);/gi, (_, n) => { try { return String.fromCodePoint(parseInt(n, 16)); } catch { return _; } });
    }
}
