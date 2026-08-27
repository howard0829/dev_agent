/*
 * TS 모듈을 esbuild로 번들해 node에서 그대로 돌린다 — `vscode` import는 스텁으로 돌린다.
 *
 * 확장 호스트를 띄우지 않고도 **우리 코드가 무엇을 부르는가**를 고정하기 위한 것이다.
 * (webview 쪽은 jsdom 헬퍼가 따로 있다 — chat-dom.js · settings-dom.js)
 *
 * ⚠ `vscode`를 external로 두고 **require를 가로채** 스텁을 넘긴다. 번들 안에 복사되면
 *   테스트가 조작하는 스텁과 코드가 쓰는 스텁이 **다른 인스턴스**가 되어 기록장이 영원히
 *   비어 보인다. (esbuild의 buildSync는 플러그인을 못 쓰므로 alias/plugin 대신 이 방법이다.)
 */
const path = require('path');
const esbuild = require('esbuild');

const STUB = path.join(__dirname, 'vscode-stub.js');

/**
 * `src/` 아래 TS 파일 하나를 번들해 exports를 돌려준다. vscode 스텁도 함께 준다.
 *
 * `mocks`로 node 내장 모듈을 갈아끼울 수 있다(예: `{'child_process': {spawn}}`) — 하위
 * 프로세스를 진짜로 띄우지 않고 **무엇을 어떤 인자로 실행하려 했는지**를 고정하기 위한 것이다.
 * ⚠ 모킹한 경로는 "우리가 시킨 것"까지만 검증한다 — CLI가 실제로 확장을 설치하는지는
 *   여기서 확인되지 않는다(`docs/ops/client-update-test.html`이 그 몫이다).
 */
function loadTs(relPath, mocks = {}) {
    const built = esbuild.buildSync({
        entryPoints: [path.join(__dirname, '..', '..', 'src', relPath)],
        bundle: true, format: 'cjs', platform: 'node', write: false,
        external: ['vscode', ...Object.keys(mocks)],
    });
    const mod = { exports: {} };
    const req = (id) => {
        if (id === 'vscode') return require(STUB);
        if (Object.prototype.hasOwnProperty.call(mocks, id)) return mocks[id];
        return require(id);
    };
    new Function('module', 'exports', 'require', built.outputFiles[0].text)(mod, mod.exports, req);
    return { mod: mod.exports, vscode: require(STUB) };
}

module.exports = { loadTs };
