/**
 * 내 스킬 규칙 — 서버 `deepassist/skills.py`(SSOT)의 **사본**(docs/design/skills-ui.html §06 · D12 · S24).
 *
 * 입력 즉시 사유를 보이기 위한 미리 검사다. 판정의 권위는 서버에 있다 — 동기화 결과의 거부 사유가 최종이다.
 * ⚠ 이름 정규식 · frontmatter allowlist · 제어 문자 · 설명 상한 · 기본 상한을 바꾸면 서버와 **같은 커밋에서**.
 *   `tests/test_skill_rules_pair.py`가 두 소스를 읽어 대조한다.
 * ⚠ vscode를 import하지 않는다(순수 모듈 — node에서 그대로 테스트한다).
 */

/** 디렉토리(= id) 이름 규칙. 소문자만 — Windows의 대소문자 무시 파일 시스템에서 둘이 한 폴더가 되지 않게. */
export const NAME_RE = /^[a-z0-9][a-z0-9-]{0,47}$/;
/** 사용자 스킬 frontmatter allowlist(D12). 그 밖의 키가 있으면 그 스킬을 거부한다. */
export const USER_FM_KEYS = ['name', 'description', 'argument-hint', 'disable-model-invocation', 'user-invocable'];
/** 탭·LF·CR 밖의 C0 제어 문자 — JSON에서 6배로 이스케이프돼 프레임 상한 계산이 깨진다(S24). */
export const CTRL_RE = /[\x00-\x08\x0b\x0c\x0e-\x1f]/;
/** 설명 상한(글자). */
export const DESC_MAX = 200;
/** 서버가 `session_init.config.user_skill_limits`를 싣지 않았을 때만 쓰는 기본값(서버 노브 기본값과 같다). */
export const DEFAULT_LIMITS: SkillLimits = { maxBytes: 64 * 1024, maxCount: 50 };

export interface SkillLimits { maxBytes: number; maxCount: number }

/** 서버 광고(`user_skill_limits`)에서 상한을 읽는다. 없거나 이상하면 기본값. */
export function limitsFrom(raw: unknown): SkillLimits {
    const r = (raw && typeof raw === 'object') ? raw as Record<string, unknown> : {};
    const n = (v: unknown, d: number) => (typeof v === 'number' && Number.isInteger(v) && v > 0 ? v : d);
    return { maxBytes: n(r.max_bytes, DEFAULT_LIMITS.maxBytes), maxCount: n(r.max_count, DEFAULT_LIMITS.maxCount) };
}

export function utf8Bytes(s: string): number {
    return Buffer.byteLength(s, 'utf8');
}

/**
 * SKILL.md의 frontmatter를 `key: value` 한 단계로 읽는다. 없거나 깨지면 null. 서버 `parse_frontmatter`와 같은 규칙:
 * BOM·CRLF 허용, 값의 따옴표 한 겹을 벗기고, 따옴표가 없으면 ` #` 뒤의 줄 끝 주석을 버린다.
 */
export function parseFrontmatter(text: string): { fm: Record<string, string>; body: string } | null {
    if (text.startsWith('﻿')) text = text.slice(1);
    const lines = text.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
    if (!lines.length || lines[0].trim() !== '---') return null;
    const fm: Record<string, string> = {};
    for (let i = 1; i < lines.length; i++) {
        const line = lines[i];
        if (line.trim() === '---') return { fm, body: lines.slice(i + 1).join('\n') };
        if (!line.trim() || line.trimStart().startsWith('#')) continue;
        if (!line.includes(':') || /^\s/.test(line)) return null;
        const at = line.indexOf(':');
        const key = line.slice(0, at).trim();
        let value = line.slice(at + 1).trim();
        if (value.length >= 2 && value[0] === value[value.length - 1] && (value[0] === '"' || value[0] === "'")) {
            value = value.slice(1, -1);
        } else {
            value = value.split(/\s+#/)[0].trimEnd();
        }
        fm[key] = value;
    }
    return null;
}

/** 사용자 스킬 하나를 검사한다. 거부 사유(서버와 같은 문구) 또는 null. */
export function validateUserSkill(name: unknown, content: unknown, limits: SkillLimits): string | null {
    if (typeof name !== 'string' || !NAME_RE.test(name)) {
        return '이름은 소문자·숫자·하이픈만 쓸 수 있습니다(첫 글자는 소문자나 숫자, 48자 이내).';
    }
    if (typeof content !== 'string') return 'SKILL.md 내용이 문자열이 아닙니다.';
    const size = utf8Bytes(content);
    if (size > limits.maxBytes) {
        return `SKILL.md가 너무 큽니다(${size.toLocaleString('en-US')}B > ${limits.maxBytes.toLocaleString('en-US')}B).`;
    }
    const m = CTRL_RE.exec(content);
    if (m) return `SKILL.md에 제어 문자(U+${m[0].charCodeAt(0).toString(16).toUpperCase().padStart(4, '0')})가 있습니다.`;
    const parsed = parseFrontmatter(content);
    if (!parsed) return 'frontmatter(--- … ---)를 읽지 못했습니다.';
    const extra = Object.keys(parsed.fm).filter((k) => !USER_FM_KEYS.includes(k)).sort();
    if (extra.length) return `허용되지 않는 frontmatter 키: ${extra.join(', ')}`;
    const fmName = (parsed.fm.name || '').trim();
    if (fmName && fmName !== name) return `frontmatter name(${fmName})이 폴더 이름(${name})과 다릅니다.`;
    return null;
}

/** 새 스킬 이름 입력 검사 — 형식 · 중복 · 개수 상한. 문제 없으면 null(showInputBox의 validateInput). */
export function newNameProblem(name: string, existing: string[], limits: SkillLimits): string | null {
    if (!NAME_RE.test(name)) return '소문자·숫자·하이픈만, 첫 글자는 소문자나 숫자, 48자 이내';
    if (existing.includes(name)) return '같은 이름의 스킬이 이미 있습니다';
    if (existing.length >= limits.maxCount) return `내 스킬은 ${limits.maxCount}개까지입니다`;
    return null;
}

/** 목록 표시용 설명(한 줄 · 상한에서 자름). */
export function describe(content: string): { description: string; argumentHint: string } {
    const fm = parseFrontmatter(content)?.fm || {};
    let d = (fm.description || '').split(/\s+/).filter(Boolean).join(' ');
    if (d.length > DESC_MAX) d = d.slice(0, DESC_MAX - 1) + '…';
    return { description: d, argumentHint: (fm['argument-hint'] || '').trim() };
}
