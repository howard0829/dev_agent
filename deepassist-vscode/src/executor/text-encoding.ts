/**
 * 텍스트 인코딩 판별·디코딩 — 클라이언트 OS의 레거시 코드페이지 대응.
 *
 * **왜 필요한가.** 예전에는 하위 프로세스 출력을 `Buffer.toString()`(인자 없음 = UTF-8 고정)으로,
 * 파일을 `fs.readFile(p, 'utf-8')`로 읽었다. 둘 다 "세상은 UTF-8"이라는 가정이고, 한국어
 * Windows에서 그 가정이 깨진다:
 *
 *  - **셸 출력** — WSL·Git Bash가 없으면 `shell-detector`가 PowerShell로 폴백하는데, 그 출력은
 *    콘솔 코드페이지(한국어 Windows = CP949)다. UTF-8로 오해석하면 한글이 전부 U+FFFD()가
 *    되고, exit code는 0이므로 **성공으로 보고된 채** 깨진 텍스트가 서버(LLM)로 올라간다.
 *  - **파일** — CP949로 저장된 레거시 소스를 UTF-8로 읽으면 한글이 로 오고, 그 상태로
 *    Edit이 성공하면 쓰기가 파일 **전체**를 UTF-8로 다시 써서 손상이 디스크에 확정된다.
 *    `_beforeContentCache`도 이미 손상된 문자열이라 되돌리기로도 복구되지 않는다.
 *
 * ⚠ **코드페이지를 949로 박지 말 것.** "서버는 클라 OS를 가정하지 않는다"와 같은 이유다 —
 *   실제 코드페이지는 `chcp`로 **실측**하고(세션 1회 캐시), 모르면 모른다고 알린다.
 * ⚠ **인코딩을 자동 변환하지 말 것.** 판별만 한다. 레거시 파일을 UTF-8로 바꾸는 것은
 *   사용자의 결정이고, 조용히 바꾸면 빌드 스크립트·레거시 툴체인이 깨진다.
 */

import * as cp from 'child_process';
import * as path from 'path';

/**
 * Windows 코드페이지 → WHATWG 인코딩 라벨.
 * ⚠ 모르는 코드페이지는 **비워 둔다**(추측 금지). 근사 매핑을 넣으면 "깨진 줄도 모르고
 *   그럴듯하게 깨진" 텍스트가 되어 원인 추적이 더 어려워진다.
 */
const CODEPAGE_LABELS: Record<number, string> = {
    874: 'windows-874',
    932: 'shift_jis',
    936: 'gbk',
    949: 'euc-kr',       // 한국어 Windows — CP949(EUC-KR 확장)
    950: 'big5',
    1250: 'windows-1250',
    1251: 'windows-1251',
    1252: 'windows-1252',
    1253: 'windows-1253',
    1254: 'windows-1254',
    1255: 'windows-1255',
    1256: 'windows-1256',
    1257: 'windows-1257',
    1258: 'windows-1258',
    65001: 'utf-8',
};

/** 세션 1회 실측 결과. undefined=미조회, null=모름. */
let _legacyLabel: string | null | undefined;

function decoderAvailable(label: string): boolean {
    try { new TextDecoder(label); return true; } catch { return false; }
}

function safeDecode(label: string, buf: Uint8Array): string | null {
    try { return new TextDecoder(label).decode(buf); } catch { return null; }
}

/**
 * 이 PC의 레거시(비유니코드) 인코딩 라벨. Windows가 아니거나 알 수 없으면 null.
 *
 * `chcp.com`을 1회만 spawn해 실측한다(`shell-detector.isWslUsable`과 같은 패턴).
 * **UTF-8 디코딩이 실패했을 때만** 호출되므로 정상 경로에는 비용이 없다.
 */
export function systemLegacyEncoding(): string | null {
    if (_legacyLabel !== undefined) return _legacyLabel;
    _legacyLabel = null;
    try {
        if (process.platform !== 'win32') return _legacyLabel;
        const exe = path.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'chcp.com');
        const r = cp.spawnSync(exe, [], { timeout: 3000, windowsHide: true });
        if (r.status === 0 && r.stdout) {
            // 출력 문구는 로캘마다 다르다("Active code page: 949" / "활성 코드 페이지: 949").
            // 게다가 그 문구 자체가 CP949로 인코딩돼 있다 — 문구를 파싱하지 않고 latin1로
            // 읽어(바이트 보존) 끝의 숫자만 취한다.
            const m = /(\d{3,5})\D*$/.exec(r.stdout.toString('latin1').trim());
            const label = m ? CODEPAGE_LABELS[parseInt(m[1], 10)] : undefined;
            if (label && decoderAvailable(label)) _legacyLabel = label;
        }
    } catch {
        // 실측 실패 — 모른다(null). 추측하지 않는다.
    }
    return _legacyLabel;
}

/** 엄격 UTF-8 디코딩. UTF-8이 아니면 null(대체문자로 때우지 않는다). */
export function decodeStrictUtf8(buf: Uint8Array): string | null {
    try { return new TextDecoder('utf-8', { fatal: true }).decode(buf); } catch { return null; }
}

/**
 * 버퍼 끝에 걸린 **미완성 UTF-8 시퀀스**를 잘라낸다.
 *
 * 파일 앞부분만 읽어 인코딩을 판정할 때 필요하다 — 자르는 위치가 멀티바이트 문자
 * 한가운데면 엄격 UTF-8 디코딩이 실패해 멀쩡한 UTF-8 파일을 레거시로 오판한다.
 */
export function trimIncompleteUtf8Tail(buf: Buffer): Buffer {
    for (let i = buf.length - 1, back = 0; i >= 0 && back < 4; i--, back++) {
        const b = buf[i];
        if ((b & 0xC0) === 0x80) continue;                  // 연속 바이트 — 더 앞의 리드 바이트로
        const need = b < 0x80 ? 1
            : (b & 0xE0) === 0xC0 ? 2
            : (b & 0xF0) === 0xE0 ? 3
            : (b & 0xF8) === 0xF0 ? 4
            : 0;
        if (need === 0) return buf;                         // 유효한 리드 바이트가 아님 — 그대로 판정
        return buf.length - i >= need ? buf : buf.subarray(0, i);
    }
    return buf;
}

export interface DecodedOutput {
    text: string;
    /** 정확히 디코딩하지 못했을 때의 사유. 조용히 삼키지 않고 호출부가 출력에 실어 보낸다. */
    warning?: string;
}

/**
 * 하위 프로세스 출력 디코딩.
 *
 * ⚠ **청크마다 `toString()`하지 말 것.** 스트림 청크는 문자 경계를 지키지 않으므로
 *   멀티바이트 문자(한글은 UTF-8에서 3바이트)가 경계에 걸리면 UTF-8 환경에서도 깨진다.
 *   버퍼로 모아 **한 번** 디코딩하는 것이 이 함수의 존재 이유 중 하나다.
 *
 * 판정 순서: 엄격 UTF-8 → (실패 시) 실측한 시스템 레거시 코드페이지 → (그것도 없으면)
 * 손실 UTF-8 + 경고. UTF-8을 먼저 시도하므로 WSL·Git Bash·Linux·macOS는 종전과 동일하다.
 */
export function decodeProcessOutput(chunks: Buffer[]): DecodedOutput {
    if (!chunks.length) return { text: '' };
    const buf = Buffer.concat(chunks);
    if (!buf.length) return { text: '' };

    const utf8 = decodeStrictUtf8(buf);
    if (utf8 !== null) return { text: utf8 };

    const legacy = systemLegacyEncoding();
    if (legacy && legacy !== 'utf-8') {
        const text = safeDecode(legacy, buf);
        if (text !== null) return { text };
    }
    return {
        text: new TextDecoder('utf-8', { fatal: false }).decode(buf),
        warning: legacy
            ? `셸 출력이 UTF-8도 ${legacy}도 아니어서 일부 문자가 깨졌을 수 있습니다.`
            : '셸 출력이 UTF-8이 아닌데 시스템 코드페이지를 확인하지 못해 일부 문자가 깨졌을 수 있습니다.',
    };
}

export interface DecodedFile {
    text: string;
    /** 'utf-8' | 'utf-8-bom' | 'utf-16le' | 'utf-16be' | <레거시 라벨> | 'unknown' | 'binary' */
    encoding: string;
    /** UTF-8로 다시 써도 내용·인코딩이 보존되는가. false면 Edit/Write를 차단한다. */
    editable: boolean;
    /** UTF-8 BOM이 있었는가. 쓰기 시 다시 붙여 보존한다. */
    bom: boolean;
}

/**
 * 파일 버퍼의 인코딩을 판별해 디코딩한다.
 *
 * `editable`이 false인 파일을 UTF-8로 덮어쓰면 **원문이 비가역 손상**된다(레거시 인코딩은
 * 이미 로 디코딩됐고, UTF-16은 인코딩 자체가 바뀐다). 호출부는 반드시 이 값을 본다.
 */
export function decodeFileBuffer(buf: Buffer): DecodedFile {
    // UTF-8 BOM — 본문은 UTF-8. BOM은 보존 대상이라 별도 인코딩명으로 구분한다.
    if (buf.length >= 3 && buf[0] === 0xEF && buf[1] === 0xBB && buf[2] === 0xBF) {
        const text = decodeStrictUtf8(buf.subarray(3));
        if (text !== null) return { text, encoding: 'utf-8-bom', editable: true, bom: true };
    }
    // UTF-16 — 쓰기 경로가 UTF-8 고정이라 편집하면 인코딩이 바뀐다. 읽기만 허용.
    for (const [b0, b1, label] of [
        [0xFF, 0xFE, 'utf-16le'] as const,
        [0xFE, 0xFF, 'utf-16be'] as const,
    ]) {
        if (buf.length >= 2 && buf[0] === b0 && buf[1] === b1) {
            const text = safeDecode(label, buf.subarray(2));
            if (text !== null) return { text, encoding: label, editable: false, bom: false };
        }
    }

    const utf8 = decodeStrictUtf8(buf);
    if (utf8 !== null) return { text: utf8, encoding: 'utf-8', editable: true, bom: false };

    // UTF-8이 아니다 — 바이너리인지 레거시 텍스트인지 가른다. NUL 바이트는 텍스트에 없다.
    if (buf.subarray(0, 8192).includes(0)) {
        return { text: '', encoding: 'binary', editable: false, bom: false };
    }
    const legacy = systemLegacyEncoding();
    if (legacy && legacy !== 'utf-8') {
        const text = safeDecode(legacy, buf);
        if (text !== null) return { text, encoding: legacy, editable: false, bom: false };
    }
    // 인코딩 미상 — 읽기는 손실 디코딩으로 내주되 편집은 막는다.
    return {
        text: new TextDecoder('utf-8', { fatal: false }).decode(buf),
        encoding: 'unknown',
        editable: false,
        bom: false,
    };
}
