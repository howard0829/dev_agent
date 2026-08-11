/**
 * 설정의 **실효값** — `settings.json`에 쓰지 못했을 때도 이번 창에서는 사용자가 고른 값으로
 * 동작하게 하는 얇은 오버레이.
 *
 * **왜 필요한가 (2026-08-11 실사고).** 사용자 User `settings.json`에 콤마 하나가 빠져 있었다.
 * VSCode는 **문법 오류가 있는 `settings.json`에 프로그램적 쓰기를 전부 거부**하므로
 * `cfg.update(…, Global)`이 모두 실패했고, `gtas.llmProvider`가 `package.json` 기본값 `""`에
 * 고정됐다. 그 결과:
 *
 *   저장  `credentials.set(c.llmProvider /* 'OpenAI' *\/, key)`   → 키체인에 **정상 저장됨**
 *   조회  `credentials.get(cfg.get('llmProvider', ''))` = `''`    → **못 찾음**
 *
 * 키는 있는데 **다른 칸에서 찾는** 상태가 되어, 서버에는 빈 프로바이더·빈 키가 도착하고
 * `.env` 기본값으로 폴백해 턴이 거부됐다. 즉 **콤마 하나가 턴 거부까지 번졌다.**
 *
 * ⚠ 근본 원인은 사용자 파일이지만, **설정 파일을 단일 실효값의 출처로 삼은 것**이 그 결함을
 *   여기까지 증폭시켰다. `CredentialStore`가 키체인 쓰기 실패에도 메모리 캐시로 이번 세션을
 *   살려두는 것과 **같은 원리**를 설정에도 적용한다.
 *
 * ⚠ 이것은 **우회가 아니다** — 쓰기 실패는 여전히 사용자에게 알리고(`settings-view.ts`),
 *   오버레이는 **이번 창 한정**임을 로그에 남긴다. 재시작하면 사라지고 다시 안내된다.
 *   오버레이가 "설정을 고치지 않아도 되는 이유"가 되어서는 안 된다.
 *
 * ⚠ **쓰기에 성공하면 오버레이를 즉시 버린다.** 남겨두면 다른 창이나 사용자가 직접 편집한
 *   값이 이 창에서만 무시되는, 더 찾기 어려운 문제가 된다.
 */

import * as vscode from 'vscode';

export interface Logger { log: (m: string) => void }

export class EffectiveSettings {
    /** 쓰기에 실패한 설정만 담긴다. 정상 환경에서는 **항상 비어 있다.** */
    private overrides = new Map<string, unknown>();

    constructor(private section: string, private logger: Logger | null = null) {}

    setLogger(logger: Logger | null): void {
        this.logger = logger;
    }

    /**
     * 실효값 — 오버레이가 있으면 그것, 없으면 VSCode 설정.
     *
     * ⚠ VSCode 쪽은 **병합 읽기**(`cfg.get`)다. 워크스페이스 값이 Global을 가리는 것은
     *   VSCode의 정상 동작이며, 설정 패널이 그 잔재를 지운다(`_updateGlobalOnly`).
     */
    get<T>(key: string, defaultValue: T): T {
        if (this.overrides.has(key)) return this.overrides.get(key) as T;
        return vscode.workspace.getConfiguration(this.section).get<T>(key, defaultValue);
    }

    /** 쓰기 실패 — 이번 창에서만 쓸 값으로 기억한다. */
    noteWriteFailure(key: string, value: unknown): void {
        const first = !this.overrides.has(key);
        this.overrides.set(key, value);
        if (first) {
            this.logger?.log(
                `⚠ ${this.section}.${key}를 settings.json에 쓰지 못해 **이번 창에서만** `
                + `메모리 값으로 사용합니다. VSCode를 재시작하면 사라집니다 — `
                + `User settings.json의 JSON 오류(콤마 누락 등)를 먼저 확인하세요.`);
        }
    }

    /** 쓰기 성공 — 오버레이를 버린다(설정 파일이 다시 진실이 된다). */
    noteWriteSuccess(key: string): void {
        if (this.overrides.delete(key)) {
            this.logger?.log(`✓ ${this.section}.${key} 저장이 복구되어 메모리 값을 해제했습니다.`);
        }
    }

    /** 진단용 — 지금 오버레이로 도는 설정 키 목록(비어 있으면 정상). */
    overriddenKeys(): string[] {
        return [...this.overrides.keys()];
    }
}
