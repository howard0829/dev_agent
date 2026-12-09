"""스킬 카탈로그 — 운영자 기본 스킬 폴더를 읽어 UI 목록과 서버 검증의 근거를 만든다(SSOT).

설계: `docs/design/skills-ui.html`(§05 운영자 · §09 서버 · D6/D11/D14).

- 기본 스킬은 **플러그인 레이아웃** 폴더 하나다(`config.SKILLS_DIR`):
  `.claude-plugin/plugin.json`(`{"name": "deepassist"}`) + `skills/<이름>/SKILL.md`.
  CLI에는 스킬 턴에만 `plugins=[{"type": "local", "path": SKILLS_DIR}]`로 넘긴다(D2).
- 스킬을 묶음 폴더로 나누려면 `plugin.json`의 `skills`에 경로를 선언한다(`{"skills": ["./skills/review"]}` →
  `skills/review/<이름>/SKILL.md`). CLI는 하위 폴더를 스스로 찾지 않는다. 스캔은 CLI의 탐색 규칙을 그대로 따른다
  (`_skill_candidates` — 순서 · 한 단계 깊이 · 이름 충돌 · 스키마 밖 형식이면 플러그인 전체 거부). 묶음은 파일 정리일 뿐
  id에 남지 않는다(`deepassist:<이름>`) — 묶음이 달라도 이름이 같으면 충돌이다.
- 카탈로그(`/` 팝업 목록 · `run()` 검증)는 **이 모듈의 스캔으로만** 만든다. CLI `init.skills`로 만들지
  않는다 — 그러면 CLI 내장 스킬이 섞인다(D14: 내장 스킬은 현상 유지, `/`에 노출하지 않는다).
- 스킬 id는 `<네임스페이스>:<디렉토리 이름>`이다. CLI가 `init.skills`에 디렉토리 이름을 싣는다
  (2026-10-11 실측, CLI 2.1.294). frontmatter `name`이 다르면 같은 스킬이 두 이름으로 불리므로 오류다.

⚠ 이벤트 루프를 막지 말 것: `SkillCatalog.refresh()`는 파일 IO를 하므로 `asyncio.to_thread`로 부른다.
  `has()`·`snapshot()`·`health()`는 캐시만 본다(루프에서 불러도 된다).
⚠ 모듈 수준 가변 상태 금지 — 카탈로그 인스턴스는 `main.py`의 `app.state`가 소유한다.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import shutil
import sys
import threading
import time

logger = logging.getLogger(__name__)

# 기본 스킬 플러그인의 이름 = 스킬 id 네임스페이스. 사용자 스킬은 "mine"(2단계).
DEFAULT_NAMESPACE = "deepassist"
# 디렉토리(= id) 이름 규칙. 소문자만 — Windows의 대소문자 무시 파일 시스템에서 둘이 한 폴더가 되지 않게.
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,47}$")
# 설명 상한(글자) — `/` 팝업 한 줄 · 모델 컨텍스트 양쪽. 넘으면 잘라 싣고 경고한다.
DESC_MAX = 200
# 본문 경고 크기(UTF-8 바이트). 큰 스킬은 컨텍스트 창(ADR-0009)을 누른다.
BODY_WARN_BYTES = 64 * 1024
# 재스캔 상한 — 폴더가 커도 루프 밖 스레드 하나를 오래 붙잡지 않게.
MAX_SKILLS = 200

# ── 내 스킬(사용자 PC 원본의 세션 사본, 설계 §06·§09) ──
USER_NAMESPACE = "mine"
# 사용자 스킬 frontmatter allowlist(D12). 그 밖의 키(model·context·allowed-tools·agent…)가 있으면 그 스킬을 거부한다 —
# 사용자 파일 한 줄로 모델 전환·서브에이전트 스폰·도구 사전 승인이 열리지 않게. ⚠ 클라 `src/skills/skill-rules.ts`에
# 사본이 있다(`tests/test_skill_rules_pair.py`가 대조).
USER_FM_KEYS = ("name", "description", "argument-hint", "disable-model-invocation", "user-invocable")
# 탭·LF·CR 밖의 C0 제어 문자 — JSON에서 \u00XX(6배)로 이스케이프돼 프레임 상한 계산(2배)이 깨진다(S24).
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
# 세션 디렉토리 이름 = 연결 id(`Session.id`, uuid4 hex). sweep·회수는 이 형식과 표식이 둘 다 맞을 때만 지운다.
SESSION_DIR_RE = re.compile(r"^[0-9a-f]{32}$")
_VERSION_RE = re.compile(r"^v[0-9]+(\.part)?$")
# 서버가 만든 세션 디렉토리라는 표식 — sweep이 운영자가 둔 다른 파일을 지우지 않게.
SESSION_MARKER = ".deepassist-session-skills"
_ROOT_LOCK_NAME = ".deepassist-instance.lock"


@dataclasses.dataclass(frozen=True)
class SkillMeta:
    """카탈로그 항목 하나. 와이어(`session_init.skills`)에는 `wire()`만 나간다."""
    id: str
    name: str
    description: str
    argument_hint: str
    source: str                       # "default" | "user"
    user_invocable: bool = True
    disable_model_invocation: bool = False

    def wire(self) -> dict:
        return {"id": self.id, "name": self.name, "description": self.description,
                "argument_hint": self.argument_hint, "source": self.source}


@dataclasses.dataclass(frozen=True)
class ScanResult:
    """한 번의 스캔 결과 — 불변 스냅샷으로 통째로 교체한다(루프가 읽는 동안 스레드가 갱신한다)."""
    metas: tuple[SkillMeta, ...] = ()
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    plugin_ok: bool = False           # plugin.json이 있고 이름이 맞는가(아니면 CLI에 넘기지 않는다)


# ─────────────────────────────── 파싱 ───────────────────────────────

def parse_frontmatter(text: str) -> tuple[dict[str, str], str] | None:
    """SKILL.md의 YAML frontmatter를 `key: value` 한 단계로 읽는다. 없거나 깨지면 None.

    BOM·CRLF를 허용한다(Windows에서 만든 파일 — CLI도 읽는다, 실측). 값의 따옴표 한 겹은 벗기고, 따옴표가 없으면
    ` #` 뒤의 줄 끝 주석을 버린다(YAML 규칙).
    중첩 YAML은 지원하지 않는다 — 허용 키는 모두 스칼라다.
    """
    if text.startswith("﻿"):
        text = text[1:]
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if not lines or lines[0].strip() != "---":
        return None
    fm: dict[str, str] = {}
    for i in range(1, len(lines)):
        line = lines[i]
        if line.strip() == "---":
            return fm, "\n".join(lines[i + 1:])
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if ":" not in line or line[:1].isspace():
            return None
        key, _, value = line.partition(":")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
        fm[key.strip()] = value
    return None


def _truthy(v: str | None) -> bool:
    return (v or "").strip().lower() in ("true", "yes", "1")


def _tool_names(v: str) -> list[str]:
    """`allowed-tools` 값(쉼표·공백 구분, `Bash(git:*)` 형태 포함)에서 도구 이름만."""
    return [re.split(r"[(\s]", t.strip(), maxsplit=1)[0] for t in re.split(r"[,\s]+(?![^(]*\))", v) if t.strip()]


# ─────────────────────────────── 스캔 ───────────────────────────────

def _load_manifest(path: str):
    """`.claude-plugin/plugin.json`을 읽는다. 없으면 FileNotFoundError, 깨졌으면 OSError·ValueError."""
    with open(os.path.join(path, ".claude-plugin", "plugin.json"), encoding="utf-8-sig") as f:
        return json.load(f)


def _declared_skill_paths(manifest) -> tuple[list[str], str | None]:
    """`plugin.json`의 `skills` 필드 → 선언 경로 목록. 형식이 CLI 스키마 밖이면 `([], 오류 문구)`.

    CLI 스키마(2.1.310 번들에서 확인): 문자열 하나 또는 그 목록이고, 각 항목은 `"."`이거나 `"./"`로 시작하는
    플러그인 폴더 기준 상대 경로다. 어기면 CLI가 매니페스트 전체를 거부해 **플러그인이 통째로 로드되지 않는다**
    (`skills/`의 스킬까지 사라진다, 2026-12-09 실측) — 그래서 호출측은 이 오류로 `plugin_ok`를 내린다.
    필드가 없으면 빈 목록이다(기본 `skills/`만 훑는다).
    """
    if not isinstance(manifest, dict) or "skills" not in manifest:
        return [], None
    value = manifest["skills"]
    items = [value] if isinstance(value, str) else value
    if isinstance(items, list) and all(isinstance(x, str) and (x == "." or x.startswith("./")) for x in items):
        return items, None
    shown = json.dumps(value, ensure_ascii=False)
    shown = shown if len(shown) <= 80 else shown[:77] + "…"
    return [], (f"plugin.json의 skills({shown})가 형식에 맞지 않는다 — \".\" 또는 \"./\"로 시작하는 상대 경로"
                f"(또는 그 목록)여야 한다. CLI가 플러그인 전체를 읽지 않는다")


def _read_declared(path: str) -> list[str]:
    """`_signature`용 — 매니페스트를 못 읽거나 형식이 틀리면 빈 목록(판정은 `scan_plugin`이 한다)."""
    try:
        return _declared_skill_paths(_load_manifest(path))[0]
    except (OSError, ValueError):
        return []


def _inside(root_real: str, p: str) -> bool:
    real = os.path.realpath(p)
    return real == root_real or real.startswith(root_real.rstrip(os.sep) + os.sep)


def _label(path: str, sdir: str) -> str:
    """오류·경고에 쓰는 스킬 폴더 이름 — 기본 `skills/` 아래면 그 기준(종전 문구와 같다), 밖이면 `./플러그인 기준`."""
    rel = os.path.relpath(sdir, os.path.join(path, "skills"))
    if rel != os.curdir and not rel.startswith(os.pardir):
        return rel.replace(os.sep, "/")
    return "./" + os.path.relpath(sdir, path).replace(os.sep, "/")


def _skill_candidates(path: str, declared: list[str], errors: list[str]) -> list[tuple[str, str, str]]:
    """CLI가 스킬을 찾는 순서대로 `(표시 이름, 디렉토리 이름, 스킬 폴더)` 후보를 만든다. 파일 IO.

    CLI 규칙(2.1.310, 2026-12-09 실측 — `tools/harness/skills_phase0.py` V4가 대조한다):
    - 순서는 기본 `skills/`의 하위 폴더 → `plugin.json` `skills`에 선언한 경로(선언 순)다. 같은 이름은 먼저 읽은 쪽이
      이긴다(호출측이 가린다). 같은 폴더를 두 번 가리키면 한 번만 읽는다.
    - 선언 경로에 `SKILL.md`가 있으면 그 폴더가 스킬 하나다. 없으면 **바로 아래** 폴더들이 스킬이다(묶음 폴더).
      어느 쪽이든 더 깊이는 읽지 않는다.
    - 플러그인 폴더 밖으로 나가는 경로(`./../x` · 밖을 가리키는 심볼릭 링크)와 없는 경로는 CLI가 건너뛴다 — 오류로 알린다.
    - 기본 `skills/` 아래의 묶음 폴더는 스킬 후보에서 뺀다(그 자체는 스킬이 아니다).
    """
    root_real = os.path.realpath(path)
    skills_root = os.path.join(path, "skills")
    groups = {os.path.realpath(skills_root)}
    resolved: list[tuple[bool, str]] = []
    for rel in declared:
        p = os.path.normpath(os.path.join(path, rel))
        if not _inside(root_real, p):
            errors.append(f"plugin.json skills {rel!r}: 플러그인 폴더 밖이다 — CLI가 읽지 않는다")
            continue
        if not os.path.isdir(p):
            errors.append(f"plugin.json skills {rel!r}: 폴더가 없거나 폴더가 아니다 — CLI가 건너뛴다")
            continue
        single = os.path.isfile(os.path.join(p, "SKILL.md"))
        if not single:
            groups.add(os.path.realpath(p))
        resolved.append((single, p))

    def children(d: str, shown: str) -> list[tuple[str, str, str]]:
        try:
            entries = sorted(os.listdir(d)) if os.path.isdir(d) else []
        except OSError as e:
            errors.append(f"{shown}를 나열하지 못했다: {e}")
            return []
        out = []
        for entry in entries:
            sdir = os.path.join(d, entry)
            if entry.startswith(".") or not os.path.isdir(sdir) or os.path.islink(sdir):
                continue
            if os.path.realpath(sdir) in groups:
                continue
            out.append((_label(path, sdir), entry, sdir))
        return out

    found = children(skills_root, "skills/")
    for single, p in resolved:
        if single:
            found.append((_label(path, p), os.path.basename(p), p))
        else:
            found.extend(children(p, _label(path, p) + "/"))
    return found


def _nested_skill_hint(path: str, sdir: str) -> str:
    """`SKILL.md`가 없는 폴더 아래에 `SKILL.md`가 있으면 등록 방법을 덧붙인다(CLI는 하위 폴더를 읽지 않는다)."""
    try:
        nested = any(os.path.isfile(os.path.join(sdir, x, "SKILL.md")) for x in os.listdir(sdir))
    except OSError:
        return ""
    if not nested:
        return ""
    rel = "./" + os.path.relpath(sdir, path).replace(os.sep, "/")
    return f" — 하위 폴더의 SKILL.md는 CLI가 읽지 않는다. 스킬 묶음이면 plugin.json의 skills에 {rel!r}를 등록할 것"


def scan_plugin(path: str, namespace: str = DEFAULT_NAMESPACE, *, source: str = "default",
                disabled_builtins: tuple[str, ...] = (), allow_subagents: bool = True) -> ScanResult:
    """플러그인 폴더를 읽어 카탈로그와 점검 결과를 만든다(§05 표). 파일 IO — 루프 밖에서 부를 것.

    스킬 후보는 CLI와 같은 규칙으로 찾는다(`_skill_candidates` — 기본 `skills/` + `plugin.json` `skills` 선언 경로).
    오류인 스킬은 카탈로그에서 뺀다(CLI가 못 읽거나 다른 id로 읽어 목록과 실제가 갈린다).
    경고는 싣되 사유를 남긴다. 폴더가 없으면 빈 결과(오류 아님 — 기능을 안 쓰는 상태).
    """
    warnings: list[str] = []
    errors: list[str] = []
    if not path or not os.path.isdir(path):
        return ScanResult()

    plugin_ok = False
    declared: list[str] = []
    try:
        data = _load_manifest(path)
        pname = (data or {}).get("name")
        if pname == namespace:
            plugin_ok = True
        else:
            errors.append(f"plugin.json의 name이 {namespace!r}가 아니다({pname!r}) — 스킬 id가 갈린다")
        declared, bad = _declared_skill_paths(data)
        if bad:
            errors.append(bad)
            plugin_ok = False
    except FileNotFoundError:
        errors.append(".claude-plugin/plugin.json이 없다 — CLI가 플러그인으로 읽지 않는다")
    except (OSError, ValueError, AttributeError) as e:
        errors.append(f"plugin.json을 읽지 못했다: {type(e).__name__}: {e}")

    metas: list[SkillMeta] = []
    seen: set[str] = set()
    owners: dict[str, str] = {}
    for label, entry, sdir in _skill_candidates(path, declared, errors):
        real = os.path.realpath(sdir)
        if real in seen:
            continue
        seen.add(real)
        if len(metas) >= MAX_SKILLS:
            warnings.append(f"스킬이 {MAX_SKILLS}개를 넘어 나머지는 읽지 않았다")
            break
        meta = _scan_skill(path, label, entry, sdir, namespace, source, owners, warnings, errors,
                           disabled_builtins, allow_subagents)
        if meta is not None:
            metas.append(meta)
    return ScanResult(tuple(metas), tuple(warnings), tuple(errors), plugin_ok)


def _scan_skill(path: str, label: str, entry: str, sdir: str, namespace: str, source: str, owners: dict[str, str],
                warnings: list[str], errors: list[str], disabled_builtins: tuple[str, ...],
                allow_subagents: bool) -> SkillMeta | None:
    """스킬 폴더 하나를 점검한다. 오류면 None(사유는 `errors`에). `owners`는 이름 → 먼저 읽은 폴더(CLI가 그쪽을 쓴다)."""
    if not NAME_RE.match(entry):
        errors.append(f"{label}: 디렉토리 이름이 규칙(소문자·숫자·하이픈, 48자 이내)에 맞지 않는다")
        return None
    try:
        with open(os.path.join(sdir, "SKILL.md"), encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        errors.append(f"{label}: SKILL.md가 없다" + _nested_skill_hint(path, sdir))
        return None
    except (OSError, UnicodeDecodeError) as e:
        errors.append(f"{label}: SKILL.md를 읽지 못했다({type(e).__name__})")
        return None
    if entry in owners:
        errors.append(f"{label}: 스킬 이름({entry!r})이 {owners[entry]}와 겹친다 — CLI는 먼저 읽은 {owners[entry]}를 쓴다")
        return None
    owners[entry] = label
    parsed = parse_frontmatter(text)
    if parsed is None:
        errors.append(f"{label}: frontmatter(--- … ---)를 읽지 못했다")
        return None
    fm, _body = parsed
    name = fm.get("name", "").strip() or entry
    if name != entry:
        errors.append(f"{label}: frontmatter name({name!r})이 디렉토리 이름과 다르다 — "
                      f"CLI는 디렉토리 이름을 id로 싣는다")
        return None
    desc = " ".join(fm.get("description", "").split())
    if not desc:
        warnings.append(f"{label}: description이 없다 — / 목록에 설명이 비어 보인다")
    elif len(desc) > DESC_MAX:
        warnings.append(f"{label}: description이 {DESC_MAX}자를 넘어 잘린다")
        desc = desc[:DESC_MAX - 1] + "…"
    size = len(text.encode("utf-8"))
    if size > BODY_WARN_BYTES:
        warnings.append(f"{label}: SKILL.md가 {size // 1024}KB — 컨텍스트 창을 누른다(권장 64KB 이하)")
    dmi = _truthy(fm.get("disable-model-invocation"))
    if not dmi:
        warnings.append(f"{label}: disable-model-invocation: true가 없다 — 스킬 턴에 모델이 이 스킬을 "
                        f"스스로 부를 수 있고 설명이 컨텍스트에 실린다")
    tools = _tool_names(fm.get("allowed-tools", ""))
    off = [t for t in tools if t in disabled_builtins]
    if off:
        warnings.append(f"{label}: allowed-tools의 {', '.join(off)}는 서버에서 꺼진 내장 도구다 — "
                        f"위임 도구 이름(mcp__deepassist__…)으로 지시할 것")
    if fm.get("context", "").strip() == "fork" and not allow_subagents:
        warnings.append(f"{label}: context: fork인데 DEEPASSIST_ALLOW_SUBAGENTS=0이다")
    if fm.get("model", "").strip():
        warnings.append(f"{label}: model 지정 — LiteLLM model_name이어야 한다(ADR-0004)")
    extra = sorted(x for x in os.listdir(sdir) if x != "SKILL.md" and not x.startswith("."))
    if extra:
        warnings.append(f"{label}: 동반 파일({', '.join(extra[:5])}) — 모델은 서버 경로로 읽으려 하고 "
                        f"위임 도구는 클라 PC에서 돌아 찾지 못한다. 본문에 직접 넣을 것")
    return SkillMeta(
        id=f"{namespace}:{entry}", name=entry, description=desc, argument_hint=fm.get("argument-hint", "").strip(),
        source=source, user_invocable=not (fm.get("user-invocable", "").strip().lower() == "false"),
        disable_model_invocation=dmi)


def _signature(path: str) -> tuple:
    """재스캔이 필요한지 가르는 값 — 폴더 · plugin.json · 선언 경로 · 각 스킬 폴더와 SKILL.md의 mtime과 크기."""
    sig: list = []

    def add(p: str) -> None:
        try:
            st = os.stat(p)
            sig.append((p, st.st_mtime_ns, st.st_size))
        except OSError:
            sig.append((p, None))

    for p in (path, os.path.join(path, ".claude-plugin", "plugin.json"), os.path.join(path, "skills")):
        add(p)
    declared = _read_declared(path)
    for rel in declared:
        p = os.path.normpath(os.path.join(path, rel))
        add(p)
        add(os.path.join(p, "SKILL.md"))
    if os.path.isdir(path):
        for _label_, _entry, sdir in _skill_candidates(path, declared, [])[:MAX_SKILLS + 1]:
            add(sdir)
            add(os.path.join(sdir, "SKILL.md"))
    return tuple(sig)


def filter_by_skills_option(metas: tuple[SkillMeta, ...], option) -> tuple[SkillMeta, ...]:
    """`DEEPASSIST_SKILLS`(= `config.skills_option()`)로 카탈로그를 거른다 — 보이는 것과 허용되는 것을 맞춘다.

    `"all"`이면 그대로, 빈 목록이면 0개(스킬 기능 끔), 목록이면 id(`deepassist:a`) 또는 이름(`a`)이 든 것만.
    (실측: 사용자의 `/이름` 디스패치는 목록과 무관하지만, 목록 밖 스킬을 UI에 보이지 않는 것이 운영자의 뜻이다.)
    """
    if option == "all":
        return metas
    if not option:
        return ()
    allowed = set(option)
    return tuple(m for m in metas if m.id in allowed or m.name in allowed)


# ─────────────────────────────── 내 스킬 — 규칙 · 세션 사본 ───────────────────────────────

def validate_user_skill(name, content, max_bytes: int) -> tuple[str | None, SkillMeta | None]:
    """사용자 스킬 하나를 검사한다(D12 · S24). 반환: (거부 사유, None) 또는 (None, 카탈로그 항목). 순수 함수.

    거부 사유는 설정 패널·칩 툴팁에 그대로 보인다(사용자 문구). 클라 미리 검사(`skill-rules.ts`)는 같은 규칙의 사본이다.
    """
    if not isinstance(name, str) or not NAME_RE.match(name):
        return "이름은 소문자·숫자·하이픈만 쓸 수 있습니다(첫 글자는 소문자나 숫자, 48자 이내).", None
    if not isinstance(content, str):
        return "SKILL.md 내용이 문자열이 아닙니다.", None
    size = len(content.encode("utf-8"))
    if size > max_bytes:
        return f"SKILL.md가 너무 큽니다({size:,}B > {max_bytes:,}B).", None
    m = CTRL_RE.search(content)
    if m:
        return f"SKILL.md에 제어 문자(U+{ord(m.group()):04X})가 있습니다.", None
    parsed = parse_frontmatter(content)
    if parsed is None:
        return "frontmatter(--- … ---)를 읽지 못했습니다.", None
    fm, _body = parsed
    extra = sorted(k for k in fm if k not in USER_FM_KEYS)
    if extra:
        return f"허용되지 않는 frontmatter 키: {', '.join(extra)}", None
    fm_name = fm.get("name", "").strip()
    if fm_name and fm_name != name:
        return f"frontmatter name({fm_name})이 폴더 이름({name})과 다릅니다.", None
    desc = " ".join(fm.get("description", "").split())
    if len(desc) > DESC_MAX:
        desc = desc[:DESC_MAX - 1] + "…"
    return None, SkillMeta(
        id=f"{USER_NAMESPACE}:{name}", name=name, description=desc,
        argument_hint=fm.get("argument-hint", "").strip(), source="user",
        user_invocable=not (fm.get("user-invocable", "").strip().lower() == "false"),
        disable_model_invocation=_truthy(fm.get("disable-model-invocation")))


def validate_sync(items, max_bytes: int, max_count: int) -> tuple[list[tuple[SkillMeta, str]], list[dict]]:
    """`skills_sync.skills` 전체를 검사한다. 반환: (통과한 (항목, 본문) 목록, 거부 [{name, reason}]). 순수 함수.

    같은 이름이 둘이면 뒤의 것을 거부한다. 통과 개수가 상한에 닿으면 나머지는 거부한다(조용히 버리지 않는다).
    """
    accepted: list[tuple[SkillMeta, str]] = []
    errors: list[dict] = []
    seen: set[str] = set()
    for item in items if isinstance(items, list) else []:
        name = item.get("name") if isinstance(item, dict) else None
        shown = name if isinstance(name, str) else "?"
        shown = shown if len(shown) <= 60 else shown[:57] + "…"
        if not isinstance(item, dict):
            errors.append({"name": shown, "reason": "형식이 맞지 않는 항목입니다."})
            continue
        if isinstance(name, str) and name in seen:
            errors.append({"name": shown, "reason": "같은 이름의 스킬이 이미 있습니다."})
            continue
        reason, meta = validate_user_skill(name, item.get("content"), max_bytes)
        if reason is None and len(accepted) >= max_count:
            reason = f"내 스킬은 {max_count}개까지입니다."
        if reason is not None:
            errors.append({"name": shown, "reason": reason})
            continue
        seen.add(name)
        accepted.append((meta, item["content"]))
    return accepted, errors


def _rmtree(path: str) -> None:
    """서버가 만든 디렉토리를 지운다. 심볼릭 링크는 따라가지 않는다(rmtree가 거부) — 실패는 호출자가 남긴다."""
    if os.path.islink(path):
        os.unlink(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)


def materialize(root: str, session_id: str, version: int, accepted: list[tuple[SkillMeta, str]]) -> str:
    """사용자 스킬 집합을 `<root>/<session_id>/v<version>/`에 플러그인 레이아웃으로 쓴다. 반환: 버전 디렉토리.

    `.part`에 다 쓴 뒤 `os.replace`로 옮겨 **집합 단위로 원자적**이다(D7 — 한 디렉토리 제자리 교체는 SDK 스폰과
    겹치면 반쪽 집합이 된다). 본문은 받은 그대로(BOM·CRLF 포함 — CLI가 읽는다, V8) UTF-8로 쓴다.
    ⚠ 파일 IO — `asyncio.to_thread`에서 부른다.
    """
    if not SESSION_DIR_RE.match(session_id or ""):
        raise ValueError(f"세션 id 형식이 아니다: {session_id!r}")
    sdir = os.path.join(root, session_id)
    os.makedirs(sdir, mode=0o700, exist_ok=True)
    marker = os.path.join(sdir, SESSION_MARKER)
    if not os.path.exists(marker):
        with open(marker, "w", encoding="utf-8") as f:
            f.write(f"{os.getpid()}\n")
    final = os.path.join(sdir, f"v{int(version)}")
    part = final + ".part"
    _rmtree(part)
    os.makedirs(os.path.join(part, ".claude-plugin"))
    with open(os.path.join(part, ".claude-plugin", "plugin.json"), "w", encoding="utf-8") as f:
        json.dump({"name": USER_NAMESPACE}, f)
    for meta, content in accepted:
        d = os.path.join(part, "skills", meta.name)
        os.makedirs(d)
        with open(os.path.join(d, "SKILL.md"), "w", encoding="utf-8", newline="") as f:
            f.write(content)
    _rmtree(final)
    os.replace(part, final)
    return final


def rotate(session_dir: str, keep: set[str]) -> int:
    """세션 디렉토리에서 `keep`(경로)에 없는 버전(`v<n>`·`v<n>.part`)을 지운다. 지운 수. ⚠ 파일 IO — 스레드에서.

    keep = 새 버전 ∪ 실행 중·정리 중인 턴이 고정한 버전(`UserSkills.pinned`) — 턴 도중 동기화가 와도 그 턴은
    옛 버전으로 끝난다(V12).
    """
    removed = 0
    try:
        names = os.listdir(session_dir)
    except FileNotFoundError:
        return 0
    keep_real = {os.path.realpath(k) for k in keep}
    for n in names:
        p = os.path.join(session_dir, n)
        if _VERSION_RE.match(n) and os.path.realpath(p) not in keep_real:
            try:
                _rmtree(p)
                removed += 1
            except OSError:
                logger.warning("내 스킬 옛 버전 삭제 실패 — %s", p, exc_info=True)
    return removed


def remove_session(root: str, session_id: str) -> bool:
    """연결이 끝난 세션의 사본 디렉토리를 지운다(표식이 있을 때만). 지웠으면 True. ⚠ 동기 IO(종료 경로 — §09)."""
    if not root or not SESSION_DIR_RE.match(session_id or ""):
        return False
    sdir = os.path.join(root, session_id)
    if not os.path.isfile(os.path.join(sdir, SESSION_MARKER)):
        return False
    _rmtree(sdir)
    return True


def sweep(root: str) -> int:
    """기동 때 이전 실행의 세션 사본을 치운다 — 이름이 연결 id 형식이고 서버 표식이 있는 자식만. 지운 수.

    ⚠ 루트 잠금(`acquire_root_lock`)을 쥔 인스턴스만 부른다 — 같은 루트를 쓰는 다른 인스턴스의 살아 있는 세션을
      지우지 않게(S23, `transcript_restore.prepare_at_startup`과 같은 교훈). ⚠ 파일 IO — 스레드에서.
    """
    removed = 0
    try:
        names = os.listdir(root)
    except FileNotFoundError:
        return 0
    for n in names:
        p = os.path.join(root, n)
        if SESSION_DIR_RE.match(n) and not os.path.islink(p) and os.path.isfile(os.path.join(p, SESSION_MARKER)):
            try:
                _rmtree(p)
                removed += 1
            except OSError:
                logger.warning("내 스킬 잔여 세션 디렉토리 삭제 실패 — %s", p, exc_info=True)
    return removed


def user_root_problem(root: str, protected: dict[str, str]) -> str | None:
    """세션 사본 루트가 지워도 되는 자리인가. 문제가 있으면 사유, 없으면 None. 순수 함수(경로 정규화만).

    루트가 보호 경로(이름 → 경로)와 같거나 그 조상이면 안 된다 — 회수·sweep이 그 아래를 지운다. 기본 스킬 폴더
    안도 안 된다(기본 스캔과 섞인다).
    """
    if not root:
        return None
    r = os.path.realpath(root)
    if r == os.path.realpath(os.sep):
        return "파일 시스템 루트다"
    for label, path in protected.items():
        if not path:
            continue
        p = os.path.realpath(path)
        if r == p or p.startswith(r.rstrip(os.sep) + os.sep):
            return f"{label}({path})와 같거나 그 상위 폴더다"
        if label == "DEEPASSIST_SKILLS_DIR" and r.startswith(p.rstrip(os.sep) + os.sep):
            return f"{label}({path}) 안이다"
    return None


def acquire_root_lock(root: str):
    """세션 사본 루트의 **인스턴스 잠금**. 얻으면 열린 파일 객체(프로세스 수명 동안 쥔다), 못 얻으면 None.

    잠금은 루트 자체에 둔다 — `AGENT_CWD` 잠금(`transcript_restore.acquire_instance_lock`)으로는 AGENT_CWD는 다르고
    이 루트만 같은 두 인스턴스를 가리지 못한다. 잠금을 쥔 인스턴스만 sweep한다. ⚠ 블로킹 IO — 스레드에서.
    """
    try:
        import fcntl
    except ImportError:
        return None
    os.makedirs(root, mode=0o700, exist_ok=True)
    fh = open(os.path.join(root, _ROOT_LOCK_NAME), "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    fh.seek(0)
    fh.truncate()
    fh.write(f"{os.getpid()}\n")
    fh.flush()
    return fh


# ─────────────────────────────── 카탈로그 ───────────────────────────────

class SkillCatalog:
    """기본 스킬 카탈로그(`app.state` 소유). 스냅샷은 불변 객체로 통째로 교체한다.

    `refresh()`만 IO를 한다 — `asyncio.to_thread`로 부른다. 동시에 두 번 불리면 늦은 쪽은 기다리지 않고
    캐시를 쓴다(`acquire(blocking=False)`) — 시간 초과된 `to_thread`가 기본 스레드 풀을 막힌 스레드로
    채우지 않게.
    """

    def __init__(self, path: str, *, namespace: str = DEFAULT_NAMESPACE, enabled: bool = True,
                 skills_option="all", disabled_builtins: tuple[str, ...] = (), allow_subagents: bool = True):
        self.path = path
        self.namespace = namespace
        self.enabled = enabled
        self._option = skills_option
        self._builtins = tuple(disabled_builtins)
        self._allow_subagents = allow_subagents
        self._lock = threading.Lock()
        self._sig: tuple | None = None
        self._result = ScanResult()
        self._visible: tuple[SkillMeta, ...] = ()
        self._scanned_at = 0.0
        self.plugins_supported: bool | None = None
        self.user_root: str | None = None
        # 내 스킬이 꺼진 이유(켜졌으면 빈 값) — `/api/health`·기동 요약에 싣는다. 클라는 "받지 않는다"만 알 수 있어서
        # 운영자가 원인(빈 노브 · 위험한 루트 · 루트 준비 실패 · 스킬 기능 꺼짐)을 가릴 곳이 서버 로그밖에 없었다.
        self.user_off_reason: str = "DEEPASSIST_SESSION_SKILLS_ROOT가 비어 있다"
        self.user_limits: tuple[int, int] = (64 * 1024, 50)
        self._root_lock = None

    def refresh(self) -> bool:
        """mtime이 바뀌었으면 다시 읽는다. 다시 읽었으면 True. 파일 IO — 루프 밖에서."""
        if not self._lock.acquire(blocking=False):
            return False
        try:
            sig = _signature(self.path)
            if sig == self._sig:
                return False
            result = scan_plugin(self.path, self.namespace, disabled_builtins=self._builtins,
                                 allow_subagents=self._allow_subagents)
            visible = filter_by_skills_option(result.metas, self._option) if result.plugin_ok else ()
            for e in result.errors:
                logger.warning("기본 스킬 오류 — %s (%s)", e, self.path)
            self._result, self._visible, self._sig = result, visible, sig
            self._scanned_at = time.time()
            return True
        finally:
            self._lock.release()

    # ── 아래는 캐시만 본다(루프에서 불러도 된다) ──

    def snapshot(self) -> tuple[SkillMeta, ...]:
        """사용자에게 보일 기본 스킬(`user-invocable: false` 제외). 기능이 꺼져 있으면 빈 목록."""
        if not self.enabled:
            return ()
        return tuple(m for m in self._visible if m.user_invocable)

    def has(self, skill_id: str) -> bool:
        return any(m.id == skill_id for m in self.snapshot())

    def plugin_path(self) -> str | None:
        """스킬 턴에 CLI로 넘길 플러그인 경로. plugin.json이 맞지 않으면 None."""
        return self.path if self.enabled and self._result.plugin_ok else None

    @property
    def user_skills(self) -> bool:
        """이 서버가 내 스킬 동기화를 받는가(`session_init.config.user_skills`)."""
        return bool(self.enabled and self.user_root)

    def health(self) -> dict:
        r = self._result
        return {"enabled": self.enabled, "plugins_supported": self.plugins_supported,
                "dir": self.path, "default_count": len(self.snapshot()),
                "plugin_ok": r.plugin_ok, "warnings": len(r.warnings), "errors": list(r.errors[:10]),
                "user_skills": self.user_skills, "user_root": self.user_root or "",
                "user_skills_off_reason": "" if self.user_skills else self._off_reason()}

    def _off_reason(self) -> str:
        return "스킬 기능이 꺼져 있다" if not self.enabled else self.user_off_reason

    def close(self) -> None:
        """기동 때 쥔 루트 잠금을 놓는다(`main.lifespan` 종료). 프로세스 종료로도 풀린다."""
        if self._root_lock is not None:
            try:
                self._root_lock.close()
            except OSError:
                pass
            self._root_lock = None

    def summary(self) -> str:
        r = self._result
        return (f"기본 스킬 {len(self.snapshot())}개 ({self.path}) · 경고 {len(r.warnings)} · 오류 {len(r.errors)}"
                + ("" if self.enabled else " · 기능 꺼짐")
                + (f" · 내 스킬 켬 ({self.user_root})" if self.user_skills else f" · 내 스킬 꺼짐 ({self._off_reason()})"))


def sdk_supports_plugins() -> bool:
    """설치된 SDK의 `ClaudeAgentOptions`에 `plugins` 필드가 있는가. ⚠ 검증(§11) — 옵션 kwarg명은 런타임 미검증 대상.

    SDK import가 무거우므로 기동 경로에서는 `asyncio.to_thread`로 부른다. 미설치·스텁이면 False.
    """
    try:
        from claude_agent_sdk import ClaudeAgentOptions
        return "plugins" in {f.name for f in dataclasses.fields(ClaudeAgentOptions)}
    except (ImportError, AttributeError, TypeError):
        return False


async def build_catalog() -> SkillCatalog:
    """기동 시 기본 스킬 카탈로그를 만들고 첫 스캔을 한다(`main.lifespan`이 부른다). 실패해도 기동은 계속된다.

    ⚠ SDK import(`plugins` 필드 확인)와 폴더 스캔은 무겁거나 IO라 스레드에서 한다.
    ⚠ `plugins`가 없는 SDK면 기능을 끈다 — 켠 채로 두면 스킬 턴마다 `ClaudeAgentOptions(**opts)`가 TypeError로
      죽는다. 한 번 크게(WARNING) 알리는 편이 매 턴 죽는 것보다 낫다(설계 D1).
    ⚠ `DEEPASSIST_SKILLS=`(빈 값)이면 끈다 — SDK에 빈 목록이 가는 상태에서 스킬 턴을 열지 않는다.
    """
    import asyncio
    from . import config
    option = config.skills_option()
    catalog = SkillCatalog(config.SKILLS_DIR, skills_option=option, enabled=False,
                           disabled_builtins=tuple(config.DISABLED_BUILTINS),
                           allow_subagents=config.ALLOW_SUBAGENTS)
    catalog.plugins_supported = await asyncio.to_thread(sdk_supports_plugins)
    catalog.enabled = bool(catalog.plugins_supported) and option != []
    try:
        await asyncio.to_thread(catalog.refresh)
    except Exception:
        logger.warning("기본 스킬 폴더 스캔 실패 — 기본 스킬 0개로 계속한다 (%s)", config.SKILLS_DIR, exc_info=True)
    await _prepare_user_root(catalog)
    if not catalog.plugins_supported:
        logger.warning("설치된 claude-agent-sdk에 plugins 옵션이 없다 — 스킬 기능을 끈다(/ 목록이 비고 스킬 턴은 "
                       "거절된다). requirements.txt 하한의 SDK를 설치할 것")
    elif option == []:
        logger.info("DEEPASSIST_SKILLS가 비어 있다 — 스킬 기능 꺼짐")
    logger.info("%s", catalog.summary())
    return catalog


async def _prepare_user_root(catalog: SkillCatalog) -> None:
    """내 스킬 세션 사본 루트를 정한다 — 안전장치 · 루트 잠금 · 잔여물 sweep(§09). 실패해도 기동은 계속된다."""
    import asyncio
    from . import config
    root = config.SESSION_SKILLS_ROOT
    catalog.user_limits = (config.USER_SKILL_MAX_BYTES, config.USER_SKILL_MAX_COUNT)
    if not root:
        return
    problem = user_root_problem(root, {
        "DEEPASSIST_SKILLS_DIR": config.SKILLS_DIR, "DEEPASSIST_AGENT_CWD": config.AGENT_CWD,
        "HOME": os.path.expanduser("~"), "CLAUDE_CONFIG_DIR": config.CLAUDE_CONFIG_DIR})
    if problem:
        catalog.user_off_reason = f"DEEPASSIST_SESSION_SKILLS_ROOT({root})가 {problem}"
        logger.warning("DEEPASSIST_SESSION_SKILLS_ROOT(%s)가 %s — 연결이 끝날 때 그 아래를 지우므로 내 스킬을 끈다. "
                       "전용 빈 폴더를 지정할 것", root, problem)
        return
    if not catalog.enabled:
        return
    try:
        catalog._root_lock = await asyncio.to_thread(acquire_root_lock, root)
    except Exception as e:  # noqa: BLE001 — 루트를 만들 수 없으면 내 스킬을 켜지 않는다
        catalog.user_off_reason = f"세션 사본 루트({root})를 준비하지 못했다 — {type(e).__name__}: {e}"
        logger.warning("내 스킬 세션 사본 루트를 준비하지 못했다 — 내 스킬을 끈다 (%s)", root, exc_info=True)
        return
    if catalog._root_lock is None:
        logger.warning("내 스킬 세션 사본 루트(%s)를 다른 DeepAssist 인스턴스가 쥐고 있다 — 기동 정리(sweep)를 건너뛴다. "
                       "인스턴스마다 DEEPASSIST_SESSION_SKILLS_ROOT를 따로 둘 것", root)
    else:
        try:
            n = await asyncio.to_thread(sweep, root)
            if n:
                logger.info("내 스킬 잔여 세션 디렉토리 %d개 정리 (%s)", n, root)
        except Exception:  # noqa: BLE001 — 정리는 부가 기능이다
            logger.warning("내 스킬 잔여 세션 디렉토리 정리 실패 (%s)", root, exc_info=True)
    catalog.user_root = root
    catalog.user_off_reason = ""


# ─────────────────────────────── 점검 명령 ───────────────────────────────

def main(argv: list[str] | None = None) -> int:
    """`python -m deepassist.skills check [DIR]` — 배포 전 기본 스킬 폴더 점검(SDK 없이 돈다)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] != "check":
        print("사용법: python -m deepassist.skills check [DIR]   (DIR 생략 시 DEEPASSIST_SKILLS_DIR)")
        return 2
    from . import config
    path = argv[1] if len(argv) > 1 else config.SKILLS_DIR
    r = scan_plugin(path, DEFAULT_NAMESPACE, disabled_builtins=tuple(config.DISABLED_BUILTINS),
                    allow_subagents=config.ALLOW_SUBAGENTS)
    print(f"기본 스킬 폴더: {path}")
    if not os.path.isdir(path):
        print("  폴더가 없다 — 기본 스킬 0개")
        return 0
    print(f"  plugin.json: {'정상' if r.plugin_ok else '문제 있음 — CLI에 넘기지 않는다'}")
    print(f"  스킬 {len(r.metas)}개")
    for m in r.metas:
        flags = [] if m.user_invocable else ["user-invocable: false — / 목록에서 빠진다"]
        print(f"    /{m.id}  {m.argument_hint}".rstrip())
        print(f"        {m.description or '(설명 없음)'}" + (f"  [{'; '.join(flags)}]" if flags else ""))
    for w in r.warnings:
        print(f"  경고: {w}")
    for e in r.errors:
        print(f"  오류: {e}")
    return 1 if r.errors else 0


if __name__ == "__main__":
    sys.exit(main())
