"""SDK 트랜스크립트(jsonl)에서 **서브에이전트 산출물을 건져내는** 최후 폴백.

모델이 서브에이전트를 띄우고 회수하지 않은 채 턴을 끝내면 그 작업은 버려진다. 스트림에서
건진 것도 없으면 마지막 수단이 **디스크에 남은 트랜스크립트**다 — 회수는 모델 행동에
의존하지 않는 경로를 하나 더 두는 것이다(개념: `docs/concepts/subagent-spawn-vs-harvest.html`).

`orchestrator`에서 떼어낸 이유: 여기 있는 것은 전부 **파일 파싱**이다(jsonl 레코드 형태·
세션 id 키 이름·sidechain 레이아웃). SDK 스트림이나 턴 흐름과 결합이 없고, 포맷 가정이
`⚠ 검증(§11)`이라 바뀔 때 이 파일만 보면 되게 한다.

⚠ 포맷이 바뀌면 **조용히 빈 리스트**로 떨어진다(턴은 안 깨진다). 은폐가 아니다 —
  호출부가 0건을 WARNING으로 남긴다.
"""

from __future__ import annotations

import asyncio
import glob
import json
import logging
import os

from .ws.session import Session

logger = logging.getLogger(__name__)

# 산출물 1건의 상한(자). 트랜스크립트 폴백은 파일 전체를 담을 수 있어 반드시 자른다 —
# 종합(_synthesize) 프롬프트가 컨텍스트를 넘기면 회수 자체가 실패한다.
_HARVEST_MAX_CHARS = 20000
# 트랜스크립트 폴백이 읽을 파일 수 상한. 서브에이전트 수만큼만 있으면 되고, 그 이상이면
# 대상 산정(turn_sdk_session_ids)이 잘못된 것이므로 무한정 읽지 않는다.
_HARVEST_MAX_FILES = 32
# 보강 sid(⓪)의 "이번 턴 파일인가" 판정에 주는 여유(초). 파일 mtime과 턴 시작 시각을 비교하는데,
# 파일시스템 mtime 해상도·시계 오차로 경계에서 놓치는 것을 막는다(넉넉해도 지난 턴과는 분 단위로
# 벌어지므로 오염 위험이 없다).
_HARVEST_MTIME_SLACK_SECONDS = 5.0


def _read_transcript_outputs(path: str, *, sidechain_only: bool = False) -> list[str]:
    """트랜스크립트 jsonl 1개에서 **assistant 최종 발화**를 뽑는다.

    포맷(실측 확인, 2026-07-30): 한 줄 = 한 레코드.
      `{"type":"assistant","isSidechain":bool,"sessionId":...,"message":{"role":"assistant",
        "content":[{"type":"text"|"thinking"|"tool_use", ...}]}}`
    `thinking`/`tool_use` 블록은 건너뛰고 `text`만 취한다.

    **두 레이아웃을 모두 지원한다** — 어느 쪽인지가 §11 미검증이기 때문이다:
      - `sidechain_only=False`: 서브에이전트가 **자기 세션 파일**을 갖는 경우. 그 파일의 마지막
        assistant 발화 1건 = 그 서브에이전트의 최종 보고.
      - `sidechain_only=True`: 서브에이전트가 부모 파일 안에 `isSidechain: true`로 섞이는 경우.
        연속된 sidechain 구간(run) 하나가 서브에이전트 하나이므로, **구간별 마지막 발화**를 낸다.

    전문을 이어붙이지 않고 마지막 발화만 쓰는 이유: 중간 사고 과정까지 넣으면 종합 프롬프트가
    컨텍스트를 넘기고, 사용자에게도 결론이 아니라 로그가 전달된다.
    ⚠ 포맷이 바뀌면 **조용히 빈 리스트**로 떨어진다(턴은 안 깨진다). 은폐는 아니다 —
      호출부가 0건을 WARNING으로 남긴다.
    """
    outs: list[str] = []
    run: str = ""                     # 현재 sidechain 구간의 마지막 발화
    last: str = ""                    # 비-sidechain(본 세션)의 마지막 발화
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except (ValueError, TypeError):
                continue                      # 잘린 마지막 줄 등 — 무시하고 계속
            if not isinstance(rec, dict):
                continue
            is_side = bool(rec.get("isSidechain"))
            if sidechain_only and not is_side:
                if run:
                    outs.append(run)          # 구간 종료 — 직전 서브에이전트의 최종 보고 확정
                    run = ""
                continue
            if not sidechain_only and is_side:
                continue
            if rec.get("type") not in (None, "assistant"):
                continue                      # user/tool_result/system/mode 등 제외
            msg = rec.get("message")
            if not isinstance(msg, dict) or msg.get("role") not in (None, "assistant"):
                continue
            content = msg.get("content")
            texts: list[str] = []
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "text" and b.get("text"):
                        texts.append(str(b["text"]))
            if not texts:
                continue                      # thinking/tool_use만 있는 줄
            joined = "\n".join(texts).strip()
            if sidechain_only:
                run = joined                  # 뒤에 오는 것이 이긴다
            else:
                last = joined
    if sidechain_only:
        if run:
            outs.append(run)                  # EOF로 끝난 마지막 구간
    elif last:
        outs.append(last)
    return [o[:_HARVEST_MAX_CHARS] for o in outs if o]


# 트랜스크립트에서 SDK 세션 id가 실려 오는 키 이름(표기 흔들림 대비, §11 미검증).
_SID_KEYS = frozenset(("sessionId", "session_id", "agentSessionId", "agent_session_id"))
# 중첩 스캔 깊이 상한 — 한 레코드가 깊어도 폭주하지 않게.
_SID_SCAN_MAX_DEPTH = 8


def _looks_like_sid(value: str) -> bool:
    """세션 id로 볼 만한 문자열인가(uuid류 가정 없이 최소한의 형태만 본다).

    엄격히 uuid를 요구하지 않는 이유: id 형식은 §11 미검증이라 규칙을 좁히면 조용히 놓친다.
    반대로 아무 문자열이나 받으면 회수 대상·로그에 잡음이 섞이므로 최소 형태만 거른다.
    """
    v = value.strip()
    return 8 <= len(v) <= 128 and not any(c.isspace() or c in "/\\" for c in v)


def _scan_transcript_session_ids(path: str) -> set[str]:
    """트랜스크립트 jsonl 1개에서 **언급된 SDK 세션 id를 전부** 긁는다.

    존재 이유: 산출물 디스크 폴백의 대상(`turn_sdk_session_ids`)은 **스트림에서 세션 id를
    관측했을 때만** 채워진다. 서브에이전트가 끝까지 백그라운드로만 돌아 메인 스트림에 메시지를
    한 번도 섞지 않으면 그 id가 기록되지 않고, **마지막 안전망인 폴백이 통째로 무력화**된다.
    메인 트랜스크립트에는 그 왕복이 남아 있으므로 여기서 id 단서를 보강한다.

    ⚠ **우리 세션이 소유한 파일만** 스캔한다(메인 트랜스크립트). 디렉토리를 훑어 시간순으로
      줍는 방식은 절대 쓰지 않는다 — `AGENT_CWD`가 고정이라 `projects/<슬러그>/`에는 **다른
      사용자 세션의 트랜스크립트가 함께** 쌓이고, 그러면 남의 대화를 산출물로 실어 나른다.
      우리 파일 안에서 참조된 id는 정의상 우리 세션(또는 그 서브에이전트)의 것이다.
    """
    sids: set[str] = set()

    def _walk(node, depth: int) -> None:
        # 최상위에만 있으리라 가정하지 않는다 — 서브에이전트 id는 `toolUseResult` 같은
        # **중첩 구조 안**에 실려 올 수 있다(§11 미검증). 깊이 상한으로 폭주만 막는다.
        if depth > _SID_SCAN_MAX_DEPTH:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                if k in _SID_KEYS and isinstance(v, str) and _looks_like_sid(v):
                    sids.add(v)
                elif isinstance(v, (dict, list)):
                    _walk(v, depth + 1)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    _walk(item, depth + 1)

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except (ValueError, TypeError):
                continue                      # 잘린 마지막 줄 등 — 무시하고 계속
            if isinstance(rec, (dict, list)):
                _walk(rec, 0)
    return sids


def _dedupe_outputs(items: list[str]) -> list[str]:
    """산출물 중복 제거. 같은 서브에이전트 결과가 ToolResult와 ResultMessage 양쪽으로 오면
    최종 답변에 두 번 실린다 — 실제로 두 경로가 공존할 수 있으므로(§11) 여기서 거른다."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        text = (raw or "").strip()[:_HARVEST_MAX_CHARS]
        key = " ".join(text.split())          # 공백 정규화 후 비교
        if not text or key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


async def harvest_from_transcripts(session: Session) -> list[str]:
    """최후 폴백 — 스트림으로 아무것도 못 받았을 때 **디스크 트랜스크립트**에서 회수한다.

    서브에이전트는 자기 SDK 세션을 가지며 `<CLAUDE_CONFIG_DIR>/projects/*/<세션id>.jsonl`에
    기록을 남긴다. 스트림 경로(ToolResult 본문 / 터미널 이후 ResultMessage)가 둘 다 비어도
    **작업 결과 자체는 이 파일에 남아 있다.** 예전엔 이걸 읽는 경로가 아예 없어서 6개를 돌리고
    0건으로 끝났다.

    대상은 **이번 턴에 본 id 중 메인(resume 대상)을 뺀 것**이다. 연결 전체를 쓰면 지난 턴
    산출물이 섞이고, 메인을 안 빼면 모델 자신의 예고문을 산출물로 되먹인다.
    ⚠ 그 id는 **스트림에서 관측됐을 때만** 채워진다 — 끝까지 백그라운드로만 돈 서브에이전트는
      기록될 기회가 없어 이 마지막 안전망이 통째로 죽는다. 그래서 대상 산정 전에
      `_scan_transcript_session_ids()`로 **메인 트랜스크립트가 언급하는 id**를 보강한다(⓪).

    ⚠ 호출 시점: SDK `aclose()` **이후**여야 기록이 디스크에 flush돼 있다. `release()`는 연결
      종료 시에만 지우므로 이 시점엔 파일이 살아 있다.
    ⚠ 블로킹 IO(glob+파일 읽기)는 `asyncio.to_thread`로 offload한다 — 이벤트 루프를 막으면
      **다른 사용자 세션의** 위임 왕복·heartbeat·중지 요청이 함께 멈춘다(서버 불변식).
    실패해도 턴을 깨지 않는다(0건 반환). 다만 **조용히 넘기지는 않는다** — 0건이면 경고.
    """
    main_sid = session.sdk_session_id or ""
    sub_sids = set(session.turn_sdk_session_ids) - {main_sid}
    if not sub_sids and not main_sid:
        logger.warning("트랜스크립트 폴백 대상 없음 — 이번 턴에 SDK 세션 id를 한 번도 "
                       "관측하지 못했다(§11 session_id 필드 확인)")
        return []

    def _read_all() -> tuple[list[str], set[str]]:
        out: list[str] = []
        mains = (sorted(session.transcript_paths({main_sid}))[:_HARVEST_MAX_FILES]
                 if main_sid else [])
        # ⓪ **sid 관측 의존성 완화** — 스트림에서 서브에이전트 세션 id를 한 번도 못 봤으면
        #    ①의 대상 집합이 비어 폴백이 통째로 무력화된다(백그라운드 전용 서브에이전트).
        #    메인 트랜스크립트가 언급하는 id를 긁어 대상을 보강한다(우리 파일 안의 id만).
        discovered: set[str] = set()
        for path in mains:
            try:
                discovered |= _scan_transcript_session_ids(path)
            except OSError as e:
                logger.warning("트랜스크립트 세션 id 스캔 실패: %s (%s)", path, e)
        # 메인 계열 id는 제외한다 — 이번 턴 것뿐 아니라 **지난 턴의 메인 id**도 뺀다.
        # resume로 이어온 트랜스크립트에는 지난 턴 id가 남아 있어, 안 빼면 모델 자신의
        # 지난 답변을 "서브에이전트 산출물"로 되먹인다.
        known_main = set(session.sdk_session_ids) - set(session.subagent_sdk_session_ids)
        discovered -= (sub_sids | known_main | {main_sid})
        # ⚠ 보강 id는 **이번 턴에 갱신된 파일**만 회수한다. 같은 트랜스크립트에 지난 턴의
        #   서브에이전트 id도 남아 있어, 거르지 않으면 지난 턴 산출물이 이번 답변에 섞인다
        #   (`turn_sdk_session_ids`로 턴을 가르는 것과 같은 이유). 파일 mtime이 그 경계다.
        cutoff = session.turn_started_at - _HARVEST_MTIME_SLACK_SECONDS
        fresh: set[str] = set()
        for sid in discovered:
            for p in session.transcript_paths({sid}):
                try:
                    if os.path.getmtime(p) >= cutoff:
                        fresh.add(sid)
                        break
                except OSError:
                    continue
        if discovered:
            logger.info("트랜스크립트 폴백 ⓪sid 보강 — 스트림 미관측 세션 %d개 발견"
                        "(이번 턴 갱신 %d개만 회수, 지난 턴 %d개 제외): %s",
                        len(discovered), len(fresh), len(discovered - fresh), sorted(fresh))
        targets = sub_sids | fresh
        # ① 서브에이전트가 **자기 세션 파일**을 갖는 레이아웃.
        paths = sorted(session.transcript_paths(targets))[:_HARVEST_MAX_FILES] if targets else []
        for path in paths:
            try:
                out.extend(_read_transcript_outputs(path))
            except OSError as e:
                logger.warning("트랜스크립트 읽기 실패: %s (%s)", path, e)
        logger.info("트랜스크립트 폴백 ①별도세션 — 세션 %d개(관측 %d + 보강 %d) / 파일 %d개 / "
                    "산출물 %d건", len(targets), len(sub_sids), len(discovered),
                    len(paths), len(out))
        if out or not main_sid:
            return out, discovered
        # ② 서브에이전트가 부모 파일에 `isSidechain: true`로 섞이는 레이아웃.
        #    ①이 0건일 때만 본다 — 둘 다 읽으면 같은 산출물을 두 번 실을 수 있다.
        for path in mains:
            try:
                out.extend(_read_transcript_outputs(path, sidechain_only=True))
            except OSError as e:
                logger.warning("트랜스크립트 읽기 실패: %s (%s)", path, e)
        logger.info("트랜스크립트 폴백 ②sidechain — 파일 %d개 / 산출물 %d건", len(mains), len(out))
        if out:
            return out, discovered
        # ③ 현행 CLI(2.1.27x 실측) 레이아웃 — 서브에이전트 기록이 **메인 세션 디렉토리 아래**
        #    `<메인sid>/subagents/agent-<taskId>.jsonl`에 있고 레코드는 `isSidechain: true`다.
        #    이 파일들은 자기 session_id가 없어 ①의 대상 산정(세션 id)으로는 영영 닿지 않는다.
        #    `tasks/<taskId>.output`는 이 파일로의 심링크라 따로 읽지 않는다.
        #    ①②와 같은 이유로 **이번 턴에 갱신된 파일만** 본다(mtime 경계).
        sub_paths: list[str] = []
        for d in session.spool_dirs({main_sid}):
            for path in sorted(glob.glob(os.path.join(glob.escape(d), "subagents", "agent-*.jsonl"))):
                try:
                    if os.path.getmtime(path) >= cutoff:
                        sub_paths.append(path)
                except OSError:
                    continue
        for path in sub_paths[:_HARVEST_MAX_FILES]:
            try:
                out.extend(_read_transcript_outputs(path, sidechain_only=True))
            except OSError as e:
                logger.warning("트랜스크립트 읽기 실패: %s (%s)", path, e)
        logger.info("트랜스크립트 폴백 ③subagents/ — 파일 %d개 / 산출물 %d건", len(sub_paths), len(out))
        return out, discovered

    try:
        results, discovered = await asyncio.to_thread(_read_all)
    except Exception as e:  # noqa: BLE001 — 폴백 실패가 턴을 깨면 안 된다
        logger.warning("트랜스크립트 폴백 실패 — %s: %s", type(e).__name__, e)
        return []
    # 보강으로 알아낸 세션 id는 **회수 대상에도 등록**한다. 안 하면 그 서브에이전트
    # 트랜스크립트가 `release()`를 빠져나가 사용자 대화가 서버에 무기한 남는다(회수 불변식).
    # ⚠ 세션 상태 변경은 스레드가 아니라 여기(이벤트 루프)에서 한다.
    for sid in discovered:
        session.note_sdk_session(sid, resume_candidate=False)
    if not results:
        logger.warning("트랜스크립트 폴백 0건 — 파일이 없거나 jsonl 포맷 가정이 틀렸다"
                       "(§11 미검증: {\"type\":\"assistant\",\"message\":{\"content\":[...]}})")
    return _dedupe_outputs(results)
