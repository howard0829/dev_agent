"""스킬 카탈로그 — 운영자 기본 스킬 폴더를 읽어 UI 목록과 서버 검증의 근거를 만든다(SSOT).

설계: `docs/design/skills-ui.html`(§05 운영자 · §09 서버 · D6/D11/D14).

- 기본 스킬은 **플러그인 레이아웃** 폴더 하나다(`config.SKILLS_DIR`):
  `.claude-plugin/plugin.json`(`{"name": "deepassist"}`) + `skills/<이름>/SKILL.md`.
  CLI에는 스킬 턴에만 `plugins=[{"type": "local", "path": SKILLS_DIR}]`로 넘긴다(D2).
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
            return None                 # 중첩·여러 줄 값 — 지원하지 않는 형식
        key, _, value = line.partition(":")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            # YAML처럼 ` #` 뒤는 주석이다 — CLI는 진짜 YAML로 읽으므로 같게 읽어야 이름 대조가 갈리지 않는다.
            value = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
        fm[key.strip()] = value
    return None                         # 닫는 --- 없음


def _truthy(v: str | None) -> bool:
    return (v or "").strip().lower() in ("true", "yes", "1")


def _tool_names(v: str) -> list[str]:
    """`allowed-tools` 값(쉼표·공백 구분, `Bash(git:*)` 형태 포함)에서 도구 이름만."""
    return [re.split(r"[(\s]", t.strip(), maxsplit=1)[0] for t in re.split(r"[,\s]+(?![^(]*\))", v) if t.strip()]


# ─────────────────────────────── 스캔 ───────────────────────────────

def scan_plugin(path: str, namespace: str = DEFAULT_NAMESPACE, *, source: str = "default",
                disabled_builtins: tuple[str, ...] = (), allow_subagents: bool = True) -> ScanResult:
    """플러그인 폴더를 읽어 카탈로그와 점검 결과를 만든다(§05 표). 파일 IO — 루프 밖에서 부를 것.

    오류인 스킬은 카탈로그에서 뺀다(CLI가 못 읽거나 다른 id로 읽어 목록과 실제가 갈린다).
    경고는 싣되 사유를 남긴다. 폴더가 없으면 빈 결과(오류 아님 — 기능을 안 쓰는 상태).
    """
    warnings: list[str] = []
    errors: list[str] = []
    if not path or not os.path.isdir(path):
        return ScanResult()

    plugin_ok = False
    manifest = os.path.join(path, ".claude-plugin", "plugin.json")
    try:
        with open(manifest, encoding="utf-8-sig") as f:
            pname = (json.load(f) or {}).get("name")
        if pname == namespace:
            plugin_ok = True
        else:
            errors.append(f"plugin.json의 name이 {namespace!r}가 아니다({pname!r}) — 스킬 id가 갈린다")
    except FileNotFoundError:
        errors.append(".claude-plugin/plugin.json이 없다 — CLI가 플러그인으로 읽지 않는다")
    except (OSError, ValueError, AttributeError) as e:
        errors.append(f"plugin.json을 읽지 못했다: {type(e).__name__}: {e}")

    skills_root = os.path.join(path, "skills")
    try:
        entries = sorted(os.listdir(skills_root)) if os.path.isdir(skills_root) else []
    except OSError as e:
        errors.append(f"skills/를 나열하지 못했다: {e}")
        entries = []

    metas: list[SkillMeta] = []
    for entry in entries:
        sdir = os.path.join(skills_root, entry)
        if entry.startswith(".") or not os.path.isdir(sdir) or os.path.islink(sdir):
            continue
        if len(metas) >= MAX_SKILLS:
            warnings.append(f"스킬이 {MAX_SKILLS}개를 넘어 나머지는 읽지 않았다")
            break
        sid = f"{namespace}:{entry}"
        if not NAME_RE.match(entry):
            errors.append(f"{entry}: 디렉토리 이름이 규칙(소문자·숫자·하이픈, 48자 이내)에 맞지 않는다")
            continue
        skill_md = os.path.join(sdir, "SKILL.md")
        try:
            with open(skill_md, encoding="utf-8") as f:
                text = f.read()
        except FileNotFoundError:
            errors.append(f"{entry}: SKILL.md가 없다")
            continue
        except (OSError, UnicodeDecodeError) as e:
            errors.append(f"{entry}: SKILL.md를 읽지 못했다({type(e).__name__})")
            continue
        parsed = parse_frontmatter(text)
        if parsed is None:
            errors.append(f"{entry}: frontmatter(--- … ---)를 읽지 못했다")
            continue
        fm, _body = parsed
        name = fm.get("name", "").strip() or entry
        if name != entry:
            errors.append(f"{entry}: frontmatter name({name!r})이 디렉토리 이름과 다르다 — "
                          f"CLI는 디렉토리 이름을 id로 싣는다")
            continue
        desc = " ".join(fm.get("description", "").split())
        if not desc:
            warnings.append(f"{entry}: description이 없다 — / 목록에 설명이 비어 보인다")
        elif len(desc) > DESC_MAX:
            warnings.append(f"{entry}: description이 {DESC_MAX}자를 넘어 잘린다")
            desc = desc[:DESC_MAX - 1] + "…"
        size = len(text.encode("utf-8"))
        if size > BODY_WARN_BYTES:
            warnings.append(f"{entry}: SKILL.md가 {size // 1024}KB — 컨텍스트 창을 누른다(권장 64KB 이하)")
        dmi = _truthy(fm.get("disable-model-invocation"))
        if not dmi:
            warnings.append(f"{entry}: disable-model-invocation: true가 없다 — 스킬 턴에 모델이 이 스킬을 "
                            f"스스로 부를 수 있고 설명이 컨텍스트에 실린다")
        tools = _tool_names(fm.get("allowed-tools", ""))
        off = [t for t in tools if t in disabled_builtins]
        if off:
            warnings.append(f"{entry}: allowed-tools의 {', '.join(off)}는 서버에서 꺼진 내장 도구다 — "
                            f"위임 도구 이름(mcp__deepassist__…)으로 지시할 것")
        if fm.get("context", "").strip() == "fork" and not allow_subagents:
            warnings.append(f"{entry}: context: fork인데 DEEPASSIST_ALLOW_SUBAGENTS=0이다")
        if fm.get("model", "").strip():
            warnings.append(f"{entry}: model 지정 — LiteLLM model_name이어야 한다(ADR-0004)")
        extra = sorted(x for x in os.listdir(sdir) if x != "SKILL.md" and not x.startswith("."))
        if extra:
            warnings.append(f"{entry}: 동반 파일({', '.join(extra[:5])}) — 모델은 서버 경로로 읽으려 하고 "
                            f"위임 도구는 클라 PC에서 돌아 찾지 못한다. 본문에 직접 넣을 것")
        metas.append(SkillMeta(
            id=sid, name=entry, description=desc, argument_hint=fm.get("argument-hint", "").strip(),
            source=source, user_invocable=not (fm.get("user-invocable", "").strip().lower() == "false"),
            disable_model_invocation=dmi))
    return ScanResult(tuple(metas), tuple(warnings), tuple(errors), plugin_ok)


def _signature(path: str) -> tuple:
    """재스캔이 필요한지 가르는 값 — 폴더 · plugin.json · 각 SKILL.md의 mtime과 크기."""
    sig: list = []
    for p in (path, os.path.join(path, ".claude-plugin", "plugin.json"), os.path.join(path, "skills")):
        try:
            st = os.stat(p)
            sig.append((p, st.st_mtime_ns, st.st_size))
        except OSError:
            sig.append((p, None))
    root = os.path.join(path, "skills")
    try:
        for entry in sorted(os.listdir(root))[:MAX_SKILLS + 1]:
            sdir = os.path.join(root, entry)
            for p in (sdir, os.path.join(sdir, "SKILL.md")):
                try:
                    st = os.stat(p)
                    sig.append((p, st.st_mtime_ns, st.st_size))
                except OSError:
                    sig.append((p, None))
    except OSError:
        pass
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
        # 설치 SDK에 `plugins` 필드가 있는가 — 기동 시 `main.lifespan`이 정한다(None = 아직 모름).
        self.plugins_supported: bool | None = None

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

    def health(self) -> dict:
        r = self._result
        return {"enabled": self.enabled, "plugins_supported": self.plugins_supported,
                "dir": self.path, "default_count": len(self.snapshot()),
                "plugin_ok": r.plugin_ok, "warnings": len(r.warnings), "errors": list(r.errors[:10])}

    def summary(self) -> str:
        r = self._result
        return (f"기본 스킬 {len(self.snapshot())}개 ({self.path}) · 경고 {len(r.warnings)} · 오류 {len(r.errors)}"
                + ("" if self.enabled else " · 기능 꺼짐"))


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
    if not catalog.plugins_supported:
        logger.warning("설치된 claude-agent-sdk에 plugins 옵션이 없다 — 스킬 기능을 끈다(/ 목록이 비고 스킬 턴은 "
                       "거절된다). requirements.txt 하한의 SDK를 설치할 것")
    elif option == []:
        logger.info("DEEPASSIST_SKILLS가 비어 있다 — 스킬 기능 꺼짐")
    logger.info("%s", catalog.summary())
    return catalog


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
