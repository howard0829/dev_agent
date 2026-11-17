/**
 * 이미지 판별 · 서버의 이미지 입력 광고 해석 — 순수 함수(`vscode`를 import하지 않는다).
 *
 * 설계: `docs/design/image-input.html` D2 · D4. 판별은 **파일 앞부분의 바이트**로만 한다 — 확장자와 경로는 보지 않는다
 * (`.png`인 JPEG도 바르게 판정된다). 대상은 CLI가 받는 네 형식(PNG · JPEG · GIF · WebP)뿐이고, 그 밖의 형식(BMP · TIFF ·
 * SVG)은 종전대로 바이너리로 거부된다. 해상도는 헤더만 읽어 구한다(코덱 없음 — 확장 호스트를 막지 않는다).
 *
 * ⚠ 서버 `tools/delegated.py`의 `_IMAGE_MAGIC` · `_sniff_image`와 같은 규칙이다(서버는 이중 확인용으로 형식만 본다).
 */

export interface SniffedImage {
    mediaType: 'image/png' | 'image/jpeg' | 'image/gif' | 'image/webp';
    width?: number;
    height?: number;
}

/** 서버가 `session_init.config`로 광고한 이미지 입력 — 광고가 없으면 null(종전 동작). */
export interface ImageSupport {
    maxBytes: number;
    maxEdge: number;
    mediaTypes: string[];
    visionModels: string[];
}

/** 이 버퍼(파일 앞부분)가 지원하는 이미지면 형식과 (읽을 수 있으면) 해상도를, 아니면 null. */
export function sniffImage(buf: Uint8Array): SniffedImage | null {
    const b = Buffer.from(buf.buffer, buf.byteOffset, buf.byteLength);
    if (b.length >= 8 && b.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))) {
        const out: SniffedImage = { mediaType: 'image/png' };
        if (b.length >= 24 && b.toString('latin1', 12, 16) === 'IHDR') {
            out.width = b.readUInt32BE(16);
            out.height = b.readUInt32BE(20);
        }
        return out;
    }
    if (b.length >= 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) {
        return { mediaType: 'image/jpeg', ...jpegSize(b) };
    }
    if (b.length >= 6 && (b.toString('latin1', 0, 6) === 'GIF87a' || b.toString('latin1', 0, 6) === 'GIF89a')) {
        const out: SniffedImage = { mediaType: 'image/gif' };
        if (b.length >= 10) {
            out.width = b.readUInt16LE(6);
            out.height = b.readUInt16LE(8);
        }
        return out;
    }
    if (b.length >= 12 && b.toString('latin1', 0, 4) === 'RIFF' && b.toString('latin1', 8, 12) === 'WEBP') {
        return { mediaType: 'image/webp', ...webpSize(b) };
    }
    return null;
}

/** JPEG의 SOF 마커에서 해상도. 앞부분에 없으면 빈 객체(해상도 없이 형식만). */
function jpegSize(b: Buffer): { width?: number; height?: number } {
    let i = 2;
    while (i + 9 < b.length) {
        if (b[i] !== 0xff) { i++; continue; }
        const marker = b[i + 1];
        if (marker === 0xd8 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) { i += 2; continue; }
        if (marker === 0xff) { i++; continue; }
        const len = b.readUInt16BE(i + 2);
        const isSof = marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc;
        if (isSof) return { height: b.readUInt16BE(i + 5), width: b.readUInt16BE(i + 7) };
        if (len < 2) return {};
        i += 2 + len;
    }
    return {};
}

/** WebP의 VP8 · VP8L · VP8X 청크에서 해상도. */
function webpSize(b: Buffer): { width?: number; height?: number } {
    if (b.length < 30) return {};
    const chunk = b.toString('latin1', 12, 16);
    if (chunk === 'VP8 ' && b[23] === 0x9d && b[24] === 0x01 && b[25] === 0x2a) {
        return { width: b.readUInt16LE(26) & 0x3fff, height: b.readUInt16LE(28) & 0x3fff };
    }
    if (chunk === 'VP8L' && b[20] === 0x2f) {
        const bits = b.readUInt32LE(21);
        return { width: (bits & 0x3fff) + 1, height: ((bits >> 14) & 0x3fff) + 1 };
    }
    if (chunk === 'VP8X') {
        return { width: 1 + b.readUIntLE(24, 3), height: 1 + b.readUIntLE(27, 3) };
    }
    return {};
}

/**
 * `session_init.config` → 이미지 입력 광고. `image_input`이 참이고 상한이 온전할 때만 값을 돌려준다 — 형태가 어긋나면
 * 광고가 없는 것으로 본다(구 서버와 같은 종전 동작). 필드 이름은 서버 `ws/handler.py` · `config.image_limits()`와 한 세트다.
 */
export function parseImageSupport(config: unknown): ImageSupport | null {
    const cfg = (config && typeof config === 'object') ? config as Record<string, unknown> : {};
    if (cfg.image_input !== true) return null;
    const limits = (cfg.image_limits && typeof cfg.image_limits === 'object')
        ? cfg.image_limits as Record<string, unknown> : {};
    const maxBytes = Number(limits.max_bytes);
    const maxEdge = Number(limits.max_edge);
    if (!Number.isFinite(maxBytes) || maxBytes <= 0) return null;
    const mediaTypes = Array.isArray(limits.media_types)
        ? limits.media_types.filter((t): t is string => typeof t === 'string') : [];
    const visionModels = Array.isArray(cfg.vision_models)
        ? cfg.vision_models.filter((t): t is string => typeof t === 'string') : [];
    return {
        maxBytes,
        maxEdge: Number.isFinite(maxEdge) && maxEdge > 0 ? maxEdge : 2000,
        mediaTypes: mediaTypes.length ? mediaTypes : ['image/png', 'image/jpeg', 'image/gif', 'image/webp'],
        visionModels,
    };
}

/** 이 모델에 이미지를 보낼 수 있는가 — 서버 `config.vision_allowed`와 같은 규칙(`*`는 전체). */
export function visionAllowed(support: ImageSupport | null, model: string): boolean {
    if (!support || support.visionModels.length === 0) return false;
    return support.visionModels.includes('*') || support.visionModels.includes((model || '').trim());
}
