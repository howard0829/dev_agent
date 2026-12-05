"""모델에게 알려주는 **실행 환경 문구** — OS·워크스페이스·실측 런타임.

서버는 사용자 PC에 무엇이 깔렸는지 **알 수 없다**(멀티 OS 불변식). 클라가 자기 셸에서
실측해 보낸 것만 프롬프트에 싣고, 실측이 없으면 **아무것도 지어내지 않는다** — 모델의
"리눅스니 python3는 있겠지"라는 추측이 곧 bash 도구의 `exit 127`이었다.

`orchestrator`에서 떼어낸 이유: 이 문구들은 SDK도 세션도 모르는 **순수 문자열 조립**이라
따로 두면 테스트가 쉽고, 옵션 조립부(`_build_options`)가 그만큼 짧아진다.
"""

from __future__ import annotations

import unicodedata


# 클라가 실측해 보고하는 인터프리터. 여기 없는 키는 프롬프트에 싣지 않는다.
INTERPRETER_KEYS = ("python3", "python", "node")
# 경로 하나의 길이 상한. Windows 전통 MAX_PATH(260)보다 넉넉히 잡는다 — 실제 경로가 여기
# 걸리면 안 된다. 이 값의 목적은 경로 절단이 아니라 **프롬프트 비대화 방지**다.
INTERPRETER_VALUE_MAX = 512


def format_interpreters(raw: object) -> str:
    """클라가 **실측해** 보낸 인터프리터 경로를 시스템 프롬프트용 한 줄로 정제한다.

    빈 문자열이면 호출부는 아무 안내도 덧붙이지 않는다 — 목록이 없을 때 지어내면
    "python3가 있다"는 추측이 원인이던 exit 127 실패를 이름만 바꿔 반복하게 된다.

    ⚠ 값은 **클라가 보낸 것**이다. 그대로 시스템 프롬프트에 이어 붙이면 프롬프트 주입
      경로가 된다(다중 사용자 서버에 여러 클라가 붙는다). 알려진 키만 취하고, 줄바꿈·
      제어문자를 제거한다. **이 정제가 주입 방어의 본체**다.
    ⚠ 길이 상한을 넘으면 **자르지 말고 통째로 버린다.** 잘린 경로는
      `C:\\...\\python.ex`처럼 **틀린 경로가 "실측값"의 얼굴로** 프롬프트에 올라가고, 모델은
      그걸 믿고 쓰다 실패한다 — 이 함수가 없애려던 실패(추측한 경로로 실행)를 형태만 바꿔
      되살리는 것이다. 길이 상한의 목적은 경로 절단이 아니라 프롬프트 비대화 방지이고,
      정상 경로는 여기 걸리지 않는다(`INTERPRETER_VALUE_MAX` 참조).
    ⚠ 경로를 파싱·정규화하지 않는다 — Windows `C:\\...`와 POSIX `/usr/bin/...`이 함께 온다
      (멀티 OS 불변식). 불투명 라벨로 그대로 전달한다.
    """
    if not isinstance(raw, dict):
        return ""
    parts: list[str] = []
    for key in INTERPRETER_KEYS:
        value = raw.get(key)
        if not isinstance(value, str):
            continue
        cleaned = "".join(ch for ch in value if ch.isprintable()).strip()
        if cleaned and len(cleaned) <= INTERPRETER_VALUE_MAX:
            parts.append(f"{key}: {cleaned}")
    return " · ".join(parts)


def probe_failed_note() -> str:
    """클라가 실측을 시도했으나 등록 런타임을 **하나도** 잡지 못했을 때의 안내 문단.

    침묵하면 모델이 "리눅스니 python3는 있겠지"로 채워 exit 127을 낸다. 그렇다고 "없다"고
    단정할 수도 없다 — 비대화형 셸에서 안 잡혔을 뿐 대화형 셸엔 있을 수 있다(pyenv·conda).
    사실 그대로 **"모른다"** 를 말하고, 필요하면 **직접 확인하라**고 시킨다.
    """
    probed = " · ".join(INTERPRETER_KEYS)
    probe_cmd = " || ".join(f"command -v {k}" for k in INTERPRETER_KEYS[:2])
    return (
        f"\n사용자 PC 셸에서 런타임을 실측했으나 **{probed} 중 아무것도 잡지 못했다**."
        " bash 도구는 비대화형 셸로 실행되어 pyenv·conda·`~/.local/bin`처럼 init 스크립트로만"
        " PATH에 들어가는 것은 잡히지 않는다 — 즉 **셸에 있는지 없는지 모르는 상태**이지"
        " 없다고 확정된 것이 아니다."
        " **있다고 가정하고 명령을 짜지 마라(exit 127로 끝난다).**"
        f" 파이썬·노드가 필요하면 먼저 `{probe_cmd}`로 실제 위치를"
        " 확인하고, 나온 경로로 실행하라. 확인되지 않으면 read/glob/grep으로 대체하라."
        " **그 밖의 명령(git·npm·cargo 등)은 실측 대상이 아니므로 종전대로 시도하라.**"
    )


def interpreter_note(raw: object) -> str:
    """실측 런타임 안내 문단. 실측 자체가 없었으면 빈 문자열(호출부가 아무것도 덧붙이지 않는다).

    ⚠ **실측 범위를 반드시 함께 밝힌다.** "목록에 없으면 없다고 보라"만 쓰면 모델이 그것을
      일반화해 `git`·`npm`·`cargo`처럼 **실측한 적도 없는 명령까지 "없다"로 읽고 회피**한다.
      추측을 없애려던 지시가 반대편 과잉을 만드는 것이다(로컬 모델일수록 위험하다).
      범위 문구는 `INTERPRETER_KEYS`에서 파생시킨다 — 대상을 늘렸을 때 안내만 낡는 드리프트를
      구조적으로 막는다.

    ⚠ **"실측했는데 하나도 없었다"와 "실측 자체가 없다"는 다른 사건이다**(2026-08-10 실측).
      둘 다 빈 문자열로 뭉개던 시절, Linux 클라에서 셋 다 못 잡힌 세션이 "메타 없음"으로
      붕괴해 **아무 안내도 붙지 않았고**, 모델의 "리눅스니 python3는 있겠지"가 그대로 살아
      exit 127이 됐다. 클라는 프로브가 돌았지만 소득이 없으면 **빈 dict**를, 실측 수단
      자체가 없으면(cmd 폴백·spawn 실패) **null**을 보낸다(`workspace-metadata.ts`).
      여기서 그 둘을 갈라 각각 다른 안내를 낸다.
    """
    runtimes = format_interpreters(raw)
    if not runtimes:
        if isinstance(raw, dict):
            return probe_failed_note()
        return ""
    probed = " · ".join(INTERPRETER_KEYS)
    return (
        f"\n사용자 PC 셸에서 **실측된** 사용 가능 런타임 — {runtimes}."
        f" (실측 대상은 {probed} 뿐이다.)"
        " 이 셋 중 위 목록에 없는 것은 **있다고 가정하지 말 것**: bash 도구는 비대화형 셸로"
        " 실행되어 pyenv·conda·`~/.local/bin`처럼 init 스크립트로만 PATH에 들어가는 것은"
        " 잡히지 않는다(exit 127). 없는 런타임으로 스크립트를 짜지 말고 read/glob/grep으로"
        " 대체하라."
        " **그 밖의 명령(git·npm·cargo 등)은 실측 대상이 아니므로 종전대로 시도하라** —"
        " 위 목록에 없다는 것이 없다는 뜻이 아니다."
    )


# ── 세션 컨텍스트 문단 (시스템 프롬프트에 덧붙는다) ──
_OS_LABELS = {"windows": "Windows", "linux": "Linux", "macos": "macOS"}


def os_label(client_os: str) -> str:
    return _OS_LABELS.get(client_os, "unknown")


def session_context_note(client_os: str, workspace: str, shell: str, interpreters: object) -> str:
    """"[현재 세션] …" 문단 전체를 만든다 — OS 안내 + 실측 런타임 안내.

    ⚠ **경로 형식을 OS별로 명시**하는 것이 핵심이다. 이 문장이 없던 시절 모델은 서버가
      Linux라는 이유로 Windows 경로(`C:\\...`) 접근을 스스로 거부했다 — 실제 파일은
      사용자 PC에 있고 위임 도구가 그 OS에서 실행되므로 거부할 이유가 없다.
    """
    note = f"[현재 세션] 사용자 PC OS: {os_label(client_os)} · 워크스페이스: {workspace or '(미지정)'}"
    if client_os == "windows":
        note += (f"\n사용자 PC는 Windows다. 경로는 `C:\\...`/`D:\\...` 형식이며 위임 도구에 그대로 "
                 f"넘겨 접근하라. bash는 Windows 셸({shell or 'cmd/powershell'})에서 실행되니 OS 종속 "
                 f"명령을 피하고 파일 열람·탐색은 read/glob/grep을 우선 사용하라.")
    elif client_os in ("linux", "macos"):
        note += "\n사용자 PC는 POSIX(경로 `/...`)다. 위임 도구로 접근하라."
    return note + interpreter_note(interpreters)


# ── 프로젝트 규칙 문단 (워크스페이스 루트의 DeepAssist.md) ──
# 서버 쪽 상한(문자). 클라도 20000자에서 자르지만 와이어 값은 신뢰 경계 밖이다. 달라도 깨지지 않는다(한 세트 아님).
PROJECT_RULES_MAX = 20000


def project_rules_note(raw: object) -> str:
    """클라가 보낸 `DeepAssist.md`(프로젝트 규칙) → 시스템 프롬프트 문단. 없거나 비면 빈 문자열.

    ⚠ 지시문이라 줄바꿈은 살리고 제어 문자(Cc)와 짝 없는 서로게이트(Cs)만 지운다 — 공백류 · 결합 문자(NBSP · 전각 공백 · ZWJ)는 둔다. 그 연결의 세션에만 들어간다.
    ⚠ `append`라 이어 가는 대화에서는 첫 턴의 것만 닿는다(`hooks.py`와 같은 제약).
    ⚠ 상한을 넘으면 자르고 잘렸다고 적는다.
    """
    if not isinstance(raw, str):
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch) not in ("Cc", "Cs")).strip()
    if not cleaned:
        return ""
    if len(cleaned) > PROJECT_RULES_MAX:
        cleaned = cleaned[:PROJECT_RULES_MAX] + f"\n\n... (DeepAssist.md가 {PROJECT_RULES_MAX}자에서 잘렸습니다)"
    return ("[프로젝트 규칙 — 사용자 워크스페이스 루트의 DeepAssist.md]\n"
            "아래는 사용자가 이 프로젝트에 대해 정해 둔 규칙이다. 작업할 때 따르라.\n\n" + cleaned)
