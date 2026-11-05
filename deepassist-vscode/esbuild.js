// DeepAssist VSCode 확장 번들 빌드.
//
// src/extension.ts를 단일 dist/extension.js로 번들합니다 — ws, marked, dompurify
// 등 모든 production 의존성을 인라인하여 .vsix가 node_modules 없이도 동작.
//
// 사용:
//   node esbuild.js               # 개발 빌드 (sourcemap 포함)
//   node esbuild.js --production  # 프로덕션 빌드 (minify)
//   node esbuild.js --watch       # 변경 감시
//
// vscode 모듈은 host가 주입하므로 external로 제외.

const esbuild = require('esbuild');

const watch = process.argv.includes('--watch');
const production = process.argv.includes('--production');

// ── 기본 서버 URL 주입 ──
// 배포 대상 서버 IP를 **소스에 하드코딩하지 않는다** — 주소가 코드와 `.env` 두 곳으로 갈라지면
// 서버를 옮길 때 한쪽만 고쳐 조용히 어긋난다. 값은 리포 루트 `.env(.sample)`의 GTAS_SERVER_URL
// 하나로 관리하고, build_client.sh가 export한 것을 여기서 굽는다. 확장은 서버와 다른 머신에서
// 돌아 `.env`를 런타임에 읽을 수 없기 때문에 빌드 주입이다.
// 사용자가 VSCode 설정(gtas.serverUrl)이나 환경변수를 주면 그쪽이 항상 우선한다.
const rawDefaultUrl = (process.env.GTAS_SERVER_URL || '').trim();
// 자리표시자(`ws://<서버-IP>:8000` 같은 꺾쇠 포함 값)를 걸러낸다 — 그대로 구우면 사용자에게
// 연결 불가 URL이 배포되고 원인도 안 보인다.
// ⚠ 이 판정(`/[<>]/`)은 build_client.sh의 `URLPLACEHOLDER` 블록과 **한 쌍**이다 — 셸이 같은 값을 "주소 있음"으로 보면
//   게시 차단을 건너뛴다(2026-11-05). 한쪽만 바꾸지 말 것(`tests/test_client_url_guard.py`).
const defaultServerUrl = /[<>]/.test(rawDefaultUrl) ? '' : rawDefaultUrl;
if (rawDefaultUrl && !defaultServerUrl) {
    console.warn(`[esbuild] ⚠ GTAS_SERVER_URL이 자리표시자입니다("${rawDefaultUrl}") — `
        + '기본값 없이 빌드합니다. .env에 실제 주소를 넣으세요.');
} else {
    console.log(`[esbuild] 기본 서버 URL: ${defaultServerUrl || '(없음 — 사용자가 설정해야 함)'}`);
}

// ── 사용자 디렉토리(사번→이름·부서) 조회 URL 주입 ──
// 서버 URL과 **같은 이유·같은 경로**다: 사내 URL을 확장 소스에 하드코딩하면 값이 코드와
// `.env` 두 곳으로 갈라진다. 값은 리포 루트 `.env(.sample)`의 GTAS_DIRECTORY_URL 하나로
// 관리하고 build_client.sh가 export한 것을 여기서 굽는다.
// ⚠ 비워 두면 신원 조회를 **건너뛴다**(사번만 서버에 보고 — 기능 off가 정상 상태다).
const rawDirectoryUrl = (process.env.GTAS_DIRECTORY_URL || '').trim();
const defaultDirectoryUrl = /[<>]/.test(rawDirectoryUrl) ? '' : rawDirectoryUrl;
if (rawDirectoryUrl && !defaultDirectoryUrl) {
    console.warn(`[esbuild] ⚠ GTAS_DIRECTORY_URL이 자리표시자입니다("${rawDirectoryUrl}") — `
        + '신원 조회 없이 빌드합니다.');
} else {
    console.log(`[esbuild] 사용자 디렉토리 URL: ${defaultDirectoryUrl || '(없음 — 신원 조회 생략)'}`);
}

const buildOptions = {
    define: {
        __DEFAULT_SERVER_URL__: JSON.stringify(defaultServerUrl),
        __DEFAULT_DIRECTORY_URL__: JSON.stringify(defaultDirectoryUrl),
    },
    entryPoints: ['src/extension.ts'],
    bundle: true,
    format: 'cjs',
    platform: 'node',
    target: 'node20',
    outfile: 'dist/extension.js',
    external: ['vscode'],          // VSCode 호스트가 제공
    minify: production,
    sourcemap: !production,
    sourcesContent: false,
    logLevel: 'info',
};

async function main() {
    if (watch) {
        const ctx = await esbuild.context(buildOptions);
        await ctx.watch();
        console.log('[esbuild] 감시 모드 시작');
    } else {
        await esbuild.build(buildOptions);
        console.log(`[esbuild] 빌드 완료${production ? ' (production)' : ''}`);
    }
}

main().catch((e) => {
    console.error('[esbuild] 빌드 실패:', e);
    process.exit(1);
});
