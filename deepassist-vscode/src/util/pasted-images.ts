/**
 * 붙여넣은 이미지의 저장 · 정리 — 이미지 입력 2단계(`docs/design/image-input.html` D9 · D10).
 *
 * 붙여넣기는 **첨부 경로로 환원한다**: webview가 클립보드 이미지를 줄여 보내면 여기서 확장 전역 저장소
 * (`globalStorageUri/pasted-images/<uuid>.<ext>`)에 파일로 쓰고, 그 경로를 기존 첨부(`ChatController.attachPaths`)로 올린다.
 * 모델은 1단계와 같은 위임 `read`로 읽는다 — 서버 와이어는 바뀌지 않고, base64가 `user_message` · 화면 사본 · 입력 기록에 실리지
 * 않는다. 워크스페이스에 쓰지 않는다(git 작업 트리 오염 — 세션 기록과 같은 이유). Remote-SSH에서도 저장과 `read`가 같은 확장
 * 호스트에서 일어난다.
 *
 * ⚠ 스크린샷에는 개인정보가 담긴다. 보존은 세션 기록과 같은 정책이다(`gtas.transcript.retentionDays`, 기본 3일 — 마지막 갱신부터).
 *   지울 때는 `pasted-images/` 바로 아래의 **uuid 이름 파일만** 지운다(회수 키가 확실해야 한다 — 세션 기록 삭제와 같은 규칙).
 * ⚠ 쓰기는 임시 이름(`.<uuid>.part`)에 쓰고 rename한다 — 반쯤 쓰인 파일이 첨부되지 않게.
 * ⚠ `vscode`를 import하지 않는다(순수 Node — `test/pasted-images.test.js`가 그대로 돌린다).
 */
import * as fs from 'fs/promises';
import * as path from 'path';
import { randomUUID } from 'crypto';
import { sniffImage } from './image-sniff';

export const PASTED_DIR = 'pasted-images';
const EXT: Record<string, string> = { 'image/png': 'png', 'image/jpeg': 'jpg', 'image/gif': 'gif', 'image/webp': 'webp' };
const NAME = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.(png|jpg|gif|webp)$/;
const PART = /^\.[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.part$/;

export type SaveResult = { ok: true; path: string; bytes: number; mediaType: string } | { ok: false; reason: string };

/**
 * webview가 보낸 이미지(`media_type` · base64 `data`)를 저장한다. 형식은 **바이트로 다시 본다**(webview가 말한 형식을 믿지 않는다).
 * 상한을 넘거나 지원하지 않는 형식이면 쓰지 않고 이유를 돌려준다.
 */
export async function savePastedImage(storageDir: string, image: { media_type?: unknown; data?: unknown },
    maxBytes: number): Promise<SaveResult> {
    if (typeof image?.data !== 'string' || !image.data) return { ok: false, reason: '이미지 데이터가 비어 있습니다' };
    const raw = Buffer.from(image.data, 'base64');
    if (raw.length === 0) return { ok: false, reason: '이미지 데이터를 읽지 못했습니다' };
    if (raw.length > maxBytes) {
        return { ok: false, reason: `이미지가 너무 큽니다(${(raw.length / 1048576).toFixed(1)}MB, 최대 ${(maxBytes / 1048576).toFixed(1)}MB)` };
    }
    const sniffed = sniffImage(raw.subarray(0, 64 * 1024));
    if (!sniffed) return { ok: false, reason: 'PNG·JPEG·GIF·WebP 이미지만 붙일 수 있습니다' };
    const dir = path.join(storageDir, PASTED_DIR);
    await fs.mkdir(dir, { recursive: true });
    const id = randomUUID();
    const final = path.join(dir, `${id}.${EXT[sniffed.mediaType]}`);
    const part = path.join(dir, `.${id}.part`);
    try {
        await fs.writeFile(part, raw);
        await fs.rename(part, final);
    } catch (e) {
        await fs.rm(part, { force: true }).catch(() => undefined);
        return { ok: false, reason: `이미지를 저장하지 못했습니다: ${e instanceof Error ? e.message : String(e)}` };
    }
    return { ok: true, path: final, bytes: raw.length, mediaType: sniffed.mediaType };
}

/**
 * 보존 기간이 지난 붙여넣기 이미지를 지운다 — `activate`가 비동기로 부른다. 지운 개수를 돌려준다.
 * 이름 규칙(uuid.확장자 · 남은 `.part`)에 맞지 않는 파일과 하위 디렉토리는 건드리지 않는다.
 */
export async function prunePastedImages(storageDir: string, retentionDays: number, now: number = Date.now()): Promise<number> {
    const dir = path.join(storageDir, PASTED_DIR);
    let names: string[];
    try {
        names = await fs.readdir(dir);
    } catch {
        return 0;
    }
    const keepMs = Math.max(0, retentionDays) * 24 * 3600 * 1000;
    let removed = 0;
    for (const name of names) {
        if (!NAME.test(name) && !PART.test(name)) continue;
        const full = path.join(dir, name);
        try {
            const st = await fs.lstat(full);
            if (!st.isFile()) continue;
            const stale = PART.test(name) ? now - st.mtimeMs > 3600 * 1000 : now - st.mtimeMs > keepMs;
            if (stale) {
                await fs.rm(full, { force: true });
                removed++;
            }
        } catch {
            continue;
        }
    }
    return removed;
}

/** 이 경로가 붙여넣기 저장소의 파일인가 — 첨부 칩을 "붙여넣은 이미지 n"으로 보일지 정한다. */
export function isPastedImagePath(storageDir: string, p: string): boolean {
    const rel = path.relative(path.join(storageDir, PASTED_DIR), p);
    return !rel.startsWith('..') && !path.isAbsolute(rel) && NAME.test(rel);
}
