/**
 * 되돌리기 비교 화면의 **읽기 전용** 문서 — "변경 전" · "되돌린 뒤"를 파일로 쓰지 않고 보여 준다.
 *
 * 종전에는 `untitled:<경로>.before` 문서를 만들어 내용을 채웠다 — 비교를 닫아도 저장하지 않은 탭이 남고, "모두 저장"이 소스 옆에
 * `.before` 파일을 만들려 했다(2026-11-29 실측). `registerTextDocumentContentProvider`의 문서는 저장 대상이 아니다.
 */

import * as vscode from 'vscode';
import * as path from 'path';

const SCHEME = 'deepassist-change';
const MAX_DOCS = 40;

const texts: Map<string, string> = new Map();
let seq = 0;

/** 내용을 담은 가상 문서의 URI. 파일 이름을 유지해 언어 강조가 같다. */
export function changeDocUri(absPath: string, text: string): vscode.Uri {
    const id = String(++seq);
    texts.set(id, text);
    for (const k of texts.keys()) {
        if (texts.size <= MAX_DOCS) break;
        texts.delete(k);
    }
    return vscode.Uri.from({ scheme: SCHEME, path: `/${path.basename(absPath)}`, query: id });
}

export function registerChangeDocs(): vscode.Disposable {
    return vscode.workspace.registerTextDocumentContentProvider(SCHEME, {
        provideTextDocumentContent: (uri) => texts.get(uri.query) ?? '',
    });
}
