#!/bin/bash
# ──────────────────────────────────────────────────────────────
# DeepAssist VSCode 확장 빌드 스크립트
#   .vsix 설치 파일을 생성한다.
#
#   대상 확장 디렉토리:
#     기본  deepassist-vscode/
#     EXT_DIR 환경변수로 강제 지정 가능:  EXT_DIR=/path/to/ext ./build_client.sh
#
#   빌드하면 **게시까지 한다**(자동 업데이트용 구조 생성):
#       dist/client/deepassist-<ver>.vsix   서버가 /api/client/download 로 내보내는 실체
#       dist/client/latest.json             서버가 먼저 읽는 매니페스트(버전·sha256·크기)
#     위치는 PUBLISH_DIR로 바꾼다 — 서버의 DEEPASSIST_CLIENT_DIST_DIR와 같아야 한다.
#     ⚠ 게시하면 그 서버에 접속 중인 **전원**이 다음 접속 때 업데이트 알림을 받는다.
#       빌드만 하려면 --no-publish.
#
#   옵션:
#     --no-publish         게시하지 않고 vsix만 만든다(배포 디렉토리를 건드리지 않는다).
#     --publish            (기본 동작 · 호환용으로 남겨 둔 무동작 플래그)
#     --notes "<한 줄>"    게시 매니페스트에 표시할 변경 요약(PUBLISH_NOTES와 동일).
#     --allow-no-url       GTAS_SERVER_URL 없이도 **게시를 강행**한다. 기본은 거부다 —
#                          주소가 안 구워진 vsix는 받는 사람이 설정을 직접 넣기 전까지
#                          아무 서버에도 붙지 못하는데, 빌드는 멀쩡히 성공하기 때문이다.
#                          사용자가 gtas.serverUrl을 직접 넣는 배포에서만 쓸 것.
#
#   게시 관련 환경변수:
#     PUBLISH_DIR          게시 위치(기본 dist/client). 서버의 DEEPASSIST_CLIENT_DIST_DIR와 맞춘다.
#     PUBLISH_NOTES        --notes와 동일.
#     PUBLISH_MIN_VERSION  서버가 요구하는 **최소 클라 버전**(권고값). 이보다 낮은 확장에는
#                          업데이트 알림이 경고로 뜨고(자동 업데이트를 꺼 뒀어도 뜬다),
#                          서버 접속 로그도 WARNING이 된다. 접속 차단은 하지 않는다.
#   관련: docs/adr/0008-server-hosted-client-update.html
# ──────────────────────────────────────────────────────────────
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# ── 옵션 ──
# 게시가 **기본값**이다 — 빌드 산출물이 서버가 읽는 구조(dist/client/vsix + latest.json)까지
# 갖춰져야 "빌드했는데 아무에게도 안 나간다"가 없어진다. 빌드만 필요하면 --no-publish.
PUBLISH=1
ALLOW_NO_URL=0
while [ $# -gt 0 ]; do
    case "$1" in
        --publish) PUBLISH=1 ;;        # 기본값 — 예전 문서·스크립트 호환용
        --no-publish) PUBLISH=0 ;;
        --allow-no-url) ALLOW_NO_URL=1 ;;
        # ⚠ 값이 없으면 여기서 shift하지 않는다 — 인자가 바닥난 상태로 아래 shift가 돌면
        #   set -e가 **아무 메시지도 없이** 스크립트를 죽인다(오타 한 번에 원인 불명 종료).
        --notes)
            if [ $# -lt 2 ]; then echo "--notes 에 값이 필요합니다 (--help)"; exit 1; fi
            shift; PUBLISH_NOTES="$1" ;;
        --notes=*) PUBLISH_NOTES="${1#--notes=}" ;;
        -h|--help)
            sed -n '2,33p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "알 수 없는 옵션: $1 (--help)"; exit 1 ;;
    esac
    shift
done

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; CYAN='\033[0;36m'; NC='\033[0m'

echo -e "${GREEN}🔨 DeepAssist VSCode 확장 빌드${NC}"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ── 대상 확장 디렉토리 결정 ──
if [ -n "${EXT_DIR:-}" ]; then
    VSCODE_DIR="$EXT_DIR"
elif [ -d "$SCRIPT_DIR/deepassist-vscode" ]; then
    VSCODE_DIR="$SCRIPT_DIR/deepassist-vscode"
else
    echo -e "${RED}   ❌ 확장 디렉토리를 찾을 수 없습니다. EXT_DIR로 지정하세요.${NC}"
    exit 1
fi
echo -e "${CYAN}   대상: ${VSCODE_DIR}${NC}"

# ── 필수 도구 확인 ──
echo -e "\n${CYAN}📋 빌드 환경 확인${NC}"
if ! command -v node &>/dev/null; then
    echo -e "${RED}   ❌ Node.js 미설치 — https://nodejs.org/ LTS 20+${NC}"; exit 1
fi
NODE_VER=$(node --version)
NODE_MAJOR=$(echo "$NODE_VER" | sed -E 's/^v([0-9]+).*/\1/')
if [ "$NODE_MAJOR" -lt 20 ]; then
    echo -e "${RED}   ❌ Node.js ${NODE_VER} — v20 이상 필요 (@vscode/vsce 요구사항).${NC}"
    echo -e "      ${YELLOW}nvm:${NC} nvm install 20 && nvm use 20"
    exit 1
fi
echo -e "${GREEN}   ✅ Node.js ${NODE_VER}${NC}"
command -v npm &>/dev/null || { echo -e "${RED}   ❌ npm 미설치${NC}"; exit 1; }
echo -e "${GREEN}   ✅ npm $(npm --version)${NC}"

# npm 부수 효과 억제
export NPM_CONFIG_LOGS_MAX=0
export NPM_CONFIG_FUND=false
export NPM_CONFIG_AUDIT=false
export NPM_CONFIG_LOGLEVEL=error

cd "$VSCODE_DIR"

# ── 의존성 설치 ──
echo -e "\n${CYAN}📦 의존성 설치${NC}"
if [ ! -d "node_modules" ]; then
    echo -e "   npm install 실행 중..."; npm install
else
    echo -e "${GREEN}   ✅ node_modules 존재 — 스킵 (재설치: rm -rf node_modules)${NC}"
fi

# ── 타입 체크 + esbuild 번들 ──
echo -e "\n${CYAN}⚙️  타입 체크${NC}"
npm run check-types
echo -e "${GREEN}   ✅ 타입 체크 통과${NC}"

# ── 기본 서버 URL을 리포 .env에서 읽어 빌드에 주입 ──
# 배포 대상 서버 IP를 확장 소스에 하드코딩하지 않기 위한 것. 확장은 서버와 다른 머신에서
# 돌아 .env를 런타임에 읽을 수 없으므로, .env가 있는 이 머신(=서버)에서 빌드할 때 굽는다.
# 이미 환경에 GTAS_SERVER_URL이 있으면 그것을 존중한다(.env로 덮지 않는다).
# ⚠ 값 자체보다 **출처**를 찍는 것이 중요하다. 셸에 GTAS_SERVER_URL이 export되어 있으면
#   .env는 읽히지 않는데, 예전엔 로그가 값만 보여줘서 ".env를 고쳐 빌드했다"고 믿은 채
#   옛 주소가 그대로 구워지는 일을 판별할 수 없었다(2026-08-27 실사고).
URL_FROM_ENVVAR=0
URL_SOURCE=""
if [ -n "${GTAS_SERVER_URL:-}" ]; then
    URL_FROM_ENVVAR=1
    URL_SOURCE="셸 환경변수 GTAS_SERVER_URL"
elif [ -f "$SCRIPT_DIR/.env" ]; then
    # .env 전체를 source하지 않는다 — 따옴표·특수문자·다른 키(API KEY 등)까지 셸에 풀리는
    # 것을 막기 위해 이 한 줄만 뽑는다.
    GTAS_SERVER_URL=$(grep -E '^[[:space:]]*GTAS_SERVER_URL[[:space:]]*=' "$SCRIPT_DIR/.env" \
        | tail -1 | cut -d= -f2- | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' \
        -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'$/\1/")
    export GTAS_SERVER_URL
    URL_SOURCE="$SCRIPT_DIR/.env"
fi

# ── 자리표시자는 "주소 없음"이다 ──
# esbuild.js는 꺾쇠(`<`·`>`)가 든 값(`ws://<서버-IP>:8000`)을 자리표시자로 보고 **빈 주소로 굽는다**. 여기서 같은 판정을
# 하지 않으면 셸은 "주소가 있다"고 보아 아래 게시 차단(URLGUARD)을 건너뛰고, 주소 없는 vsix가 전원에게 게시된다
# (2026-11-05 문서 점검 중 발견). 판정 규칙은 esbuild.js와 **한 쌍**이다 — `tests/test_client_url_guard.py`가 대조한다.
# ⚠ 아래 마커 사이는 그 테스트가 **잘라내 그대로 실행**한다. 필요한 입력은 GTAS_SERVER_URL·YELLOW·NC뿐으로 유지할 것.
# >>> URLPLACEHOLDER-BEGIN
case "${GTAS_SERVER_URL:-}" in
    *'<'*|*'>'*)
        echo -e "${YELLOW}   ⚠️  GTAS_SERVER_URL이 자리표시자입니다(\"${GTAS_SERVER_URL}\") — 주소 없는 빌드로 다룹니다.${NC}"
        GTAS_SERVER_URL=""
        export GTAS_SERVER_URL
        ;;
esac
# <<< URLPLACEHOLDER-END

if [ -n "${GTAS_SERVER_URL:-}" ]; then
    echo -e "${CYAN}   🌐 기본 서버 URL 주입: ${GTAS_SERVER_URL}${NC}"
    echo -e "${CYAN}      출처: ${URL_SOURCE}${NC}"
    if [ "$URL_FROM_ENVVAR" = "1" ] && [ -f "$SCRIPT_DIR/.env" ]; then
        echo -e "${YELLOW}      ⚠️  .env가 있는데도 셸 환경변수가 우선해 .env는 읽지 않았습니다."
        echo -e "         .env 값으로 구우려면 unset GTAS_SERVER_URL 후 다시 실행하세요.${NC}"
    fi
else
    echo -e "${YELLOW}   ⚠️  GTAS_SERVER_URL 없음 — 기본값 없이 빌드합니다."
    if [ ! -f "$SCRIPT_DIR/.env" ]; then
        echo -e "      ($SCRIPT_DIR/.env 파일이 없습니다 — .env.sample을 복사해 만드세요.)"
    fi
    echo -e "      (.env에 GTAS_SERVER_URL=ws://<서버-IP>:8000 을 넣거나, 사용자가"
    echo -e "       VSCode 설정 gtas.serverUrl 에 직접 입력해야 연결됩니다.)${NC}"

    # ── 주소 없는 vsix는 **게시하지 않는다** ──
    # 빌드는 성공하고 vsix도 멀쩡히 나오지만, 그것을 받은 사람은 gtas.serverUrl을 손으로
    # 넣기 전까지 **아무 서버에도 붙지 못한다**. 게시는 그 vsix를 전원에게 업데이트로
    # 내보내는 동작이라, 여기서 막지 않으면 빌드한 사람은 정상으로 보이는데 남의 PC에서만
    # 증상이 난다 — 2026-09-14에 실제로 .env 없는 머신에서 이 vsix가 게시됐다.
    # ⚠ 빌드 자체는 막지 않는다(--no-publish는 종전대로 통과). 막는 것은 **게시**뿐이다.
    # ⚠ 아래 `URLGUARD-BEGIN`~`URLGUARD-END` 사이는 `tests/test_client_url_guard.py`가
    #   **잘라내 그대로 실행**한다(npm·vsce 없이 판정만 검증하기 위해). 마커를 지우거나
    #   이 블록이 빌드 산출물에 의존하게 되면 그 테스트가 죽는다 — 필요한 입력은
    #   `PUBLISH`·`ALLOW_NO_URL`·`SCRIPT_DIR`뿐으로 유지할 것.
    # >>> URLGUARD-BEGIN
    if [ "$PUBLISH" = "1" ] && [ "$ALLOW_NO_URL" = "0" ]; then
        echo -e "\n${RED}   ❌ 게시를 중단합니다 — 접속 주소가 구워지지 않은 vsix입니다.${NC}"
        echo -e "${YELLOW}      이대로 게시하면 이 서버에 붙어 있는 전원이 '설정을 직접 넣기 전까지"
        echo -e "      연결되지 않는' 빌드를 업데이트로 받습니다."
        echo -e ""
        echo -e "      다음 중 하나를 고르세요:"
        echo -e "        ① $SCRIPT_DIR/.env 에 GTAS_SERVER_URL=ws://<서버-IP>:8000 을 넣고 다시 실행"
        echo -e "        ② vsix만 만들고 배포 디렉토리는 건드리지 않기   ./build_client.sh --no-publish"
        echo -e "        ③ 사용자가 주소를 직접 넣는 배포임이 확실하다면  ./build_client.sh --allow-no-url${NC}"
        exit 1
    fi
    if [ "$ALLOW_NO_URL" = "1" ] && [ "$PUBLISH" = "1" ]; then
        echo -e "${YELLOW}   ⚠️  --allow-no-url — 주소 없는 빌드를 그대로 게시합니다."
        echo -e "      받는 사람은 gtas.serverUrl을 직접 입력해야 합니다.${NC}"
    fi
    # <<< URLGUARD-END
fi

# ── 사용자 디렉토리(사번→이름·부서) 조회 URL 주입 ──
# 서버 URL과 같은 이유·같은 방식이다(사내 URL을 확장 소스에 하드코딩하지 않는다).
# 비어 있으면 신원 조회를 건너뛰고 사번만 서버에 보고한다 — 그것이 정상 상태다.
if [ -n "${GTAS_DIRECTORY_URL:-}" ]; then
    DIR_URL_SOURCE="셸 환경변수 GTAS_DIRECTORY_URL"
elif [ -f "$SCRIPT_DIR/.env" ]; then
    # .env 전체를 source하지 않는다 — 이 한 줄만 뽑는다(GTAS_SERVER_URL과 같은 이유).
    GTAS_DIRECTORY_URL=$(grep -E '^[[:space:]]*GTAS_DIRECTORY_URL[[:space:]]*=' "$SCRIPT_DIR/.env" \
        | tail -1 | cut -d= -f2- | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' \
        -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'$/\1/")
    export GTAS_DIRECTORY_URL
    DIR_URL_SOURCE="$SCRIPT_DIR/.env"
fi

if [ -n "${GTAS_DIRECTORY_URL:-}" ]; then
    echo -e "${CYAN}   👤 신원 조회 URL 주입: ${GTAS_DIRECTORY_URL}${NC}"
    echo -e "${CYAN}      출처: ${DIR_URL_SOURCE}${NC}"
else
    echo -e "${CYAN}   👤 신원 조회 URL 없음 — 서버 접속 로그에 사번만 남습니다.${NC}"
fi

# ⚠ 사용자 설정(gtas.serverUrl)은 빌드 주입값보다 **언제나 우선**한다. 주소를 바꿔 재배포할
#   때 이걸 모르면 "새로 구웠는데 옛 주소로 붙는다"가 된다 — 확장이 실효 주소와 출처를
#   출력 채널/상태바 툴팁에 찍으니 설치 후 그것으로 확인할 것.

echo -e "\n${CYAN}📦 esbuild 번들 (production)${NC}"
node esbuild.js --production
echo -e "${GREEN}   ✅ dist/extension.js (의존성 인라인)${NC}"

# ── 버전 = package.json에 기록된 값 그대로 사용 ──
# 자동 증가는 하지 않는다. 버전 상향은 코드 수정 시 직접 package.json을 편집한다.
# (VSCode는 같은 버전 vsix를 업데이트로 인식하지 않으므로, 확장을 바꿨으면 커밋 전에
#  version을 올려둘 것 — deepassist-vscode/CLAUDE.md "`version`은 배포 조건이다" · 루트 CLAUDE.md 확산 표 서두의 공통 규칙 ②.)
CUR_VER=$(node -e 'process.stdout.write(require("./package.json").version)')
echo -e "${CYAN}   🔖 기록된 버전으로 빌드 → v${CUR_VER}${NC}"

# ── .vsix 패키징 ──
echo -e "\n${CYAN}📦 .vsix 패키지 생성${NC}"
# ⚠ vsce의 종료 코드를 잃지 말 것. `… | tail -3`은 tail의 코드(0)를 돌려줘, 패키징이 실패해도 `set -e`가 멈추지 않았다.
# ⚠ 산출물을 "가장 새 vsix"로 고르지 말 것. 폴더에 남아 있던 1.2.2 파일이 version 1.4.0 매니페스트로 게시됐다
#   (2026-11-29 재현). 빈 임시 폴더에 만들고, 안에 든 버전을 확인한 뒤 제자리에 놓는다.
# ⚠ 아래 `PACKAGE-BEGIN`~`PACKAGE-END` 사이는 `tests/test_client_package.py`가 **잘라내 그대로 실행**한다.
#   필요한 입력은 `VSCODE_DIR`·`CUR_VER`·색 변수뿐으로 유지할 것.
# >>> PACKAGE-BEGIN
VSIX_NAME="deepassist-${CUR_VER}.vsix"
PKG_TMP=$(mktemp -d "${TMPDIR:-/tmp}/deepassist-vsix.XXXXXX")
trap 'rm -rf "$PKG_TMP"' EXIT
if ! PKG_OUT=$(npx @vscode/vsce package --allow-missing-repository -o "$PKG_TMP/$VSIX_NAME" 2>&1); then
    echo "$PKG_OUT"
    echo -e "\n${RED}❌ .vsix 패키징 실패 — 게시하지 않습니다.${NC}"; exit 1
fi
echo "$PKG_OUT" | tail -3
if [ ! -s "$PKG_TMP/$VSIX_NAME" ]; then
    echo -e "\n${RED}❌ .vsix 생성 실패 — vsce가 파일을 만들지 않았습니다.${NC}"; exit 1
fi
PKG_VER=$(python3 -c 'import json, sys, zipfile; print(json.loads(zipfile.ZipFile(sys.argv[1]).read("extension/package.json"))["version"])' \
    "$PKG_TMP/$VSIX_NAME") || { echo -e "\n${RED}❌ 패키지를 읽지 못했습니다 — 게시하지 않습니다.${NC}"; exit 1; }
if [ "$PKG_VER" != "$CUR_VER" ]; then
    echo -e "\n${RED}❌ 패키지 안의 버전(v${PKG_VER})이 빌드한 버전(v${CUR_VER})과 다릅니다 — 게시하지 않습니다.${NC}"; exit 1
fi
mv -f "$PKG_TMP/$VSIX_NAME" "$VSCODE_DIR/$VSIX_NAME"
VSIX_PATH="$VSCODE_DIR/$VSIX_NAME"
VSIX_FILE="$VSIX_PATH"
# <<< PACKAGE-END

# ── 서버 배포 디렉토리에 게시 (기본 동작 · --no-publish로 끈다) ──
# 서버가 이 디렉토리를 /api/client/* 로 서빙하고, 확장은 session_init.client_update로
# 새 버전을 알게 된다(ADR-0008). 버전·해시의 출처는 여기 하나다 — 서버는 계산하지 않는다.
#
# ⚠ 아래 `PUBLISH-BEGIN`~`PUBLISH-END` 사이는 `tests/test_client_publish.py`가 **잘라내 그대로
#   실행**한다(빌드 없이 게시 순서·원자성만 검증하기 위해). 마커를 지우거나 이 블록이 빌드
#   산출물 외의 것에 의존하게 되면 그 테스트가 죽는다 — 필요한 입력은 `VSIX_PATH`·`CUR_VER`·
#   `PUBLISH_DIR`뿐으로 유지할 것.
PUBLISHED_DIR=""
# >>> PUBLISH-BEGIN
if [ "$PUBLISH" = "1" ]; then
    DIST_DIR="${PUBLISH_DIR:-$SCRIPT_DIR/dist/client}"
    echo -e "\n${CYAN}🚚 서버 배포 디렉토리에 게시${NC}"
    echo -e "${CYAN}   위치: ${DIST_DIR}${NC}"
    mkdir -p "$DIST_DIR"

    # ⚠ **남의 디렉토리를 비우지 않는다.** 게시가 기본 동작이 된 이상, PUBLISH_DIR을 잘못
    #   가리키면(예: 홈 디렉토리) 그 안의 vsix를 통째로 지우게 된다. 그래서 **우리가 만든
    #   배포 디렉토리임이 확실할 때만**(비어 있거나 latest.json이 있을 때) 정리한다.
    STRAY=$(find "$DIST_DIR" -maxdepth 1 -name '*.vsix' -type f | wc -l | tr -d ' ')
    MAY_PRUNE=0
    if [ -f "$DIST_DIR/latest.json" ] || [ "$STRAY" = "0" ]; then
        MAY_PRUNE=1
    else
        echo -e "${YELLOW}   ⚠️  latest.json이 없는데 vsix가 ${STRAY}개 있습니다 — 기존 파일을"
        echo -e "      지우지 않고 그대로 둡니다. 배포 디렉토리가 맞는지 확인하세요."
        echo -e "      (서버는 매니페스트만 보므로 남은 파일은 서빙되지 않습니다)${NC}"
    fi

    VSIX_NAME=$(basename "$VSIX_PATH")

    # ── 순서와 원자성이 계약이다 ──
    # ⚠ **vsix를 먼저 제자리에 놓고, 그 다음 매니페스트를 바꾼다.** 반대로 하거나 중간에
    #   지우는 순간이 있으면, 그 사이에 읽은 클라는 매니페스트가 가리키는 파일을 못 찾거나
    #   (404) 반쯤 쓰인 파일을 받는다(크기·해시 불일치).
    # ⚠ **`cp`로 제자리에 덮어쓰지 않는다.** 같은 버전으로 다시 게시하면 파일명이 같아
    #   `cp`가 **내려받는 중인 파일을 그 자리에서** 잘라 다시 쓴다. 임시 이름에 쓰고
    #   `mv`(rename)로 바꾸면 이미 열린 fd는 옛 inode를 끝까지 읽으므로 진행 중인 다운로드가
    #   깨지지 않는다. (2026-09-04 실사고 — "크기 불일치 — 기대 346706, 실제 346735")
    # ⚠ 임시 이름은 `*.vsix`에 걸리지 않아야 한다(아래 정리 find와 서버의 눈에 띄지 않게).
    cp "$VSIX_PATH" "$DIST_DIR/$VSIX_NAME.part"
    mv -f "$DIST_DIR/$VSIX_NAME.part" "$DIST_DIR/$VSIX_NAME"
    SHA=$(sha256sum "$DIST_DIR/$VSIX_NAME" | cut -d' ' -f1)
    SIZE=$(wc -c < "$DIST_DIR/$VSIX_NAME" | tr -d ' ')

    # ⚠ 매니페스트는 **원자적으로** 교체한다. 게시 도중 읽힌 반쪽 JSON은 서버에서
    #   "배포본 없음"으로 조용히 떨어진다(client_dist.read_manifest).
    #   JSON 조립은 node에 맡긴다 — notes에 따옴표가 들어와도 깨지지 않게.
    VSIX_NAME="$VSIX_NAME" VER="$CUR_VER" SHA="$SHA" SIZE="$SIZE" \
    NOTES="${PUBLISH_NOTES:-}" MINVER="${PUBLISH_MIN_VERSION:-}" \
    node -e '
        const m = {
            version: process.env.VER,
            filename: process.env.VSIX_NAME,
            sha256: process.env.SHA,
            size: Number(process.env.SIZE),
        };
        if (process.env.NOTES) m.notes = process.env.NOTES;
        if (process.env.MINVER) m.min_version = process.env.MINVER;
        process.stdout.write(JSON.stringify(m, null, 2) + "\n");
    ' > "$DIST_DIR/latest.json.tmp"
    mv -f "$DIST_DIR/latest.json.tmp" "$DIST_DIR/latest.json"

    # 이제서야 예전 vsix를 지운다 — 새 매니페스트가 가리키지 않는 파일들이다. 여러 개가
    # 남으면 "어느 것이 최신인가"를 사람이 판단해야 한다(서버는 매니페스트만 본다).
    # ⚠ 매니페스트 교체 **뒤에** 지운다. 먼저 지우면 그 사이 접속한 클라가 옛 매니페스트를
    #   보고 이미 없는 파일을 받으러 간다(404).
    if [ "$MAY_PRUNE" = "1" ]; then
        find "$DIST_DIR" -maxdepth 1 -name '*.vsix' -type f ! -name "$VSIX_NAME" -delete
    fi
    PUBLISHED_DIR="$DIST_DIR"
    echo -e "${GREEN}   ✅ 자동 업데이트 구조 생성 완료${NC}"
    echo -e "${CYAN}      ${DIST_DIR}/"
    echo -e "      ├── ${VSIX_NAME}   (${SIZE} bytes)"
    echo -e "      └── latest.json    v${CUR_VER} · sha256 ${SHA:0:12}…${NC}"
fi
# <<< PUBLISH-END

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo -e "${GREEN}✅ 빌드 완료!${NC}"
echo -e "   파일: ${CYAN}${VSIX_PATH}${NC}   (크기: $(du -h "$VSIX_FILE" | cut -f1))"
echo ""
echo -e "   ${YELLOW}설치:${NC} code --install-extension ${VSIX_PATH}"
echo -e "         또는 VSCode → Extensions → ··· → Install from VSIX..."
echo -e "   ${YELLOW}주소:${NC} 위 주입값으로 자동 연결됩니다 — VSCode 설정은 비워 두세요."
echo -e "         (gtas.serverUrl에 값이 있으면 주입값보다 **우선**해, 재빌드해도 그 값으로 붙습니다."
echo -e "          실효 주소·출처는 상태바 툴팁과 출력 채널 'DeepAssist'에서 확인)"
if [ -n "$PUBLISHED_DIR" ]; then
    echo -e "   ${YELLOW}배포:${NC} ${PUBLISHED_DIR} — 서버 재기동 없이 즉시 반영됩니다."
    echo -e "         확인: curl -s http://localhost:8000/api/client/latest"
    echo -e "         기존 사용자에게는 다음 접속(재연결) 때 업데이트 알림이 뜹니다."
else
    echo -e "   ${YELLOW}배포:${NC} --no-publish 로 게시를 건너뛰었습니다 — 배포 디렉토리는 그대로입니다."
    echo -e "         게시하려면 옵션 없이 다시 실행하세요."
fi
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
