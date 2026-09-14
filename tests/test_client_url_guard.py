"""`build_client.sh` — 접속 주소가 없는 빌드의 **게시 차단**.

## 왜 테스트인가

주소가 안 구워진 vsix는 빌드가 **성공**한다. 파일도 멀쩡히 나오고 크기도 정상이다.
증상은 빌드한 사람에게 전혀 안 보이고, 그것을 업데이트로 받은 **남의 PC에서만** 난다 —
`gtas.serverUrl`을 손으로 넣기 전까지 아무 서버에도 붙지 못한다. 2026-09-14에 실제로
`.env` 없는 머신에서 이 vsix가 게시됐다.

그래서 판정은 "경고를 찍는다"가 아니라 **"게시를 중단한다"** 여야 한다. 경고는 이미
있었고, 그때도 게시는 그대로 나갔다.

⚠ 빌드(npm·vsce)는 돌리지 않는다. `URLGUARD-BEGIN`~`URLGUARD-END` 사이를 **잘라내
  그대로 실행**하므로, 검증되는 것은 실제 스크립트의 그 줄들이다(복제본이 아니다).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = _ROOT / "build_client.sh"
_BEGIN = "# >>> URLGUARD-BEGIN"
_END = "# <<< URLGUARD-END"


def _guard_block() -> str:
    """스크립트에서 가드만 잘라낸다. 마커가 없으면 **실패**한다(조용히 넘기지 않는다)."""
    src = _SCRIPT.read_text(encoding="utf-8")
    assert _BEGIN in src and _END in src, "build_client.sh의 URL 가드 마커가 사라졌다"
    return src.split(_BEGIN, 1)[1].split(_END, 1)[0]


def _run(publish: str, allow_no_url: str) -> subprocess.CompletedProcess:
    """가드만 그 상태로 돌린다. 이 블록이 필요로 하는 입력은 아래 셋뿐이어야 한다."""
    script = (
        "set -e\n"
        f"PUBLISH={publish}\nALLOW_NO_URL={allow_no_url}\n"
        "SCRIPT_DIR=/tmp/does-not-matter\n"
        "RED=''; YELLOW=''; NC=''\n"
        + _guard_block()
        + "\necho REACHED_END\n"
    )
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True)


def test_publish_without_url_is_refused():
    """기본 경로 — 주소가 없으면 게시는 실패로 끝난다."""
    r = _run(publish="1", allow_no_url="0")
    assert r.returncode == 1, f"게시가 차단되지 않았다 (exit={r.returncode})"
    assert "REACHED_END" not in r.stdout, "가드를 지나 게시 단계로 흘러갔다"
    assert "게시를 중단합니다" in r.stdout


def test_refusal_names_the_three_ways_out():
    """막기만 하고 길을 안 알려주면 다음 사람은 마커를 지워 버린다."""
    out = _run(publish="1", allow_no_url="0").stdout
    assert "GTAS_SERVER_URL=" in out          # ① .env에 넣기
    assert "--no-publish" in out              # ② vsix만 만들기
    assert "--allow-no-url" in out            # ③ 의도적 강행


def test_build_only_is_untouched():
    """가드는 **게시**만 막는다 — vsix를 만드는 것 자체는 종전대로 된다."""
    r = _run(publish="0", allow_no_url="0")
    assert r.returncode == 0
    assert "REACHED_END" in r.stdout


def test_explicit_override_passes_but_stays_loud():
    """강행은 허용하되 **조용히 지나가지 않는다**(부득이한 우회는 명시한다 — 리포 원칙)."""
    r = _run(publish="1", allow_no_url="1")
    assert r.returncode == 0
    assert "REACHED_END" in r.stdout
    assert "--allow-no-url" in r.stdout, "강행이 아무 흔적 없이 통과했다"
