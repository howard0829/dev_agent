"""Orchestrator — DeepAssist 핵심 계층.

세션별로 Claude Agent SDK의 query() 옵션(위임 MCP + RAG MCP + skills + 시스템
프롬프트 + permission)을 조립하고, query()가 yield하는 메시지를 UI 프로토콜로
번역한다.

⚠ SDK 메시지 클래스/필드의 정확한 형태는 구현 초기 검증 대상(§11). 미설치·클래스명
변경에도 모듈 import가 깨지지 않도록 방어적으로 처리한다.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time

from . import config
from .prompts import DEEPASSIST_TOOL_GUIDE
from .protocol import MessageType as MT
from .ws.session import Session

logger = logging.getLogger(__name__)

try:  # SDK는 런타임 의존 — 미설치 환경에서도 서버 import는 가능해야 함
    from claude_agent_sdk import ClaudeAgentOptions, query
    _SDK_OK, _SDK_ERR = True, ""
except Exception as e:  # noqa: BLE001
    _SDK_OK, _SDK_ERR = False, str(e)

# [L-1] ResultMessage는 SDK 계약상 턴의 최종 메시지라 run()이 여기서 break한다. 아래는 알려진
# 종료형 subtype — 예상 밖 subtype이 오면 조기종료 회귀 감시를 위해 경고만 남기고(제어흐름은
# 그대로 break) 넘어간다. break를 subtype으로 게이팅하지 않는 이유: 비종료 subtype을 안 끊으면
# a10ba9a가 고친 '턴 미종료 freeze'가 재발할 수 있어서다(§11).
_TERMINAL_RESULT_SUBTYPES = {"success", "error_max_turns", "error_during_execution"}

# 서브에이전트 스폰 도구명. v2.1.63에서 Task → Agent로 개명됐다(§11 미검증) — 두 이름을
# 모두 사전승인·감시해 SDK 버전에 관계없이 동작하게 한다.
_SUBAGENT_TOOL_NAMES = ("Agent", "Task")

# ── 서브에이전트 흐름제어 정책 ──
# DeepAssist는 서브에이전트를 **정의·통제하지 않는다**. 무엇을 어떻게 스폰할지는 Claude Agent
# SDK/모델이 결정한다(agents= 미지정 → SDK 기본 general-purpose 서브에이전트). DeepAssist의
# 역할은 오직 **흐름제어**다: (1) 메시지 스트림에서 서브에이전트 라이프사이클을 관측해 UI에
# 노출하고, (2) SDK가 서브에이전트를 백그라운드로 돌려 최종 ResultMessage가 먼저 나오더라도
# 남은 서브에이전트가 끝날 때까지 턴 종료(AGENT_COMPLETE)를 미룬다(drain). 아래 두 상수가
# drain의 유한 예산 — 서브에이전트가 종료를 보고하지 않아도 턴이 영구 freeze되지 않게 한다(§11).
# 정상 경로에선 서브에이전트가 끝나며 Agent ToolResult가 스트림에 실려 즉시 drain이 풀리므로,
# 이 예산은 '종료를 영영 보고하지 않는' 병리적 경우의 안전망일 뿐이다(대형 빌드 여유로 30분).
_DRAIN_BUDGET_SECONDS = 1800.0   # 터미널 ResultMessage 이후 서브에이전트 종료 최대 대기(초)


def _resolve_model(session: Session) -> str:
    """실행에 쓸 모델명 결정. 클라 provider_config가 최우선.

    클라가 모델을 비워 보냈고(OpenAI 선택 시 설정 패널이 아직 모델을 안 채운 경우 등)
    provider가 openai면 서버 .env(OPENAI_MODEL)로 폴백한다 → "OpenAI 모델명을 .env에서
    받아온다"를 실행 경로에서도 보장. 그 외에는 기본 DEEPASSIST_MODEL.
    """
    pc = session.provider_config or {}
    model = (pc.get("model") or "").strip()
    if model:
        return model
    if (pc.get("provider") or "").strip().lower() == "openai" and config.OPENAI_MODEL:
        return config.OPENAI_MODEL
    return config.DEEPASSIST_MODEL


class Orchestrator:
    def _build_options(self, session: Session):
        # SDK 의존 모듈은 지연 import — SDK 미설치 시 서버 import가 깨지지 않게.
        from .tools.delegated import build_delegated_server
        from .tools.knowledge import build_knowledge_server

        # 승인 게이트(§11-미검증). APPROVAL_TOOLS에 든 위임 도구는 allowed_tools에서 빼야
        # SDK가 can_use_tool 콜백으로 라우팅한다(사전승인=allowed면 콜백을 스킵함). APPROVAL_TOOLS가
        # 비어 있으면(기본) gated는 공집합이라 아래 목록은 종전과 완전히 동일 → 기본 동작 무변경.
        gated = {t for t in config.DELEGATED_TOOLS if t in config.APPROVAL_TOOLS}
        allowed = [f"mcp__deepassist__{t}" for t in config.DELEGATED_TOOLS if t not in gated]
        allowed += [f"mcp__knowledge__{t}" for t in config.KNOWLEDGE_TOOL_NAMES]

        # in-process MCP(위임·knowledge) + .env로 등록한 외부 MCP 병합.
        mcp_servers = {
            "deepassist": build_delegated_server(session),
            "knowledge": build_knowledge_server(session),
        }
        mcp_servers.update(config.MCP_SERVERS)   # 외부 MCP (.env DEEPASSIST_MCP_SERVERS)
        # [H-2] .env로 등록한 외부 MCP 서버의 도구를 사전승인한다. 서버명만 알고 도구 목록은
        # 몰라도, SDK는 'mcp__<server>__*' glob(리터럴 mcp__<server>__ 프리픽스 뒤 와일드카드)로
        # 서버 전체를 통째 허용한다(introspection 불필요). 프리픽스만('mcp__<server>')은 무시되므로
        # 반드시 '__*'가 필요. 등록 자체가 사용자 opt-in이라 안전 — 없으면(기본) 아무 것도 추가 안 함.
        allowed += [f"mcp__{name}__*" for name in config.MCP_SERVERS]

        # ── 병렬 서브에이전트 (§11 미검증) — 항상 활성 ──
        # DeepAssist는 서브에이전트를 정의하지 않는다(agents= 미지정). SDK 내장 Agent/Task 도구만
        # 사전승인해 **무엇을·몇 개·어떻게 스폰할지는 전적으로 SDK/모델이 결정**하게 한다. DeepAssist는
        # run()의 drain으로 종료만 흐름제어한다(위 _DRAIN_* 정책 참조).
        allowed += list(_SUBAGENT_TOOL_NAMES)   # Agent/Task 사전승인 (정의는 SDK에 위임)

        model = _resolve_model(session)
        # 클라이언트 OS 자동 인식(명시값 → 경로 형식) 후 OS별 지시문 주입 — 모델이 대상 OS를
        # 명확히 인지해 서버(Linux) 기준으로 파일 접근을 거부하지 않게 한다. Windows/Linux 자동 대응.
        client_os = session.client_os()
        os_label = {"windows": "Windows", "linux": "Linux", "macos": "macOS"}.get(client_os, "unknown")
        shell = (session.workspace_meta or {}).get("shell", "")
        workspace = session.workspace or "(미지정)"
        logger.info("클라이언트 OS 인식: %s (shell=%s)", client_os, shell or "-")
        note = f"[현재 세션] 사용자 PC OS: {os_label} · 워크스페이스: {workspace}"
        if client_os == "windows":
            note += (f"\n사용자 PC는 Windows다. 경로는 `C:\\...`/`D:\\...` 형식이며 위임 도구에 그대로 "
                     f"넘겨 접근하라. bash는 Windows 셸({shell or 'cmd/powershell'})에서 실행되니 OS 종속 "
                     f"명령을 피하고 파일 열람·탐색은 read/glob/grep을 우선 사용하라.")
        elif client_os in ("linux", "macos"):
            note += "\n사용자 PC는 POSIX(경로 `/...`)다. 위임 도구로 접근하라."
        guide = f"{DEEPASSIST_TOOL_GUIDE}\n\n{note}"
        opts = dict(
            model=model,
            system_prompt={
                "type": "preset", "preset": "claude_code",
                "append": guide,       # §9.1 도구 지침 + 클라 OS 컨텍스트
            },
            disallowed_tools=list(config.DISABLED_BUILTINS),   # 내장 워크스페이스 도구 제거
            allowed_tools=allowed,                             # 위임/서버직접 사전 승인
            mcp_servers=mcp_servers,
            permission_mode=config.PERMISSION_MODE,
            skills=config.skills_option(),
            include_partial_messages=False,   # MVP: 턴 단위 (§11: 토큰 스트리밍 후속)
            # 전체 부모 환경(PATH·HOME 등) + Anthropic 오버라이드를 함께 전달.
            # small/fast 모델도 같은 LiteLLM 모델로 지정하지 않으면 기본 Haiku 호출로 실패.
            env={
                **os.environ,
                "ANTHROPIC_BASE_URL": config.ANTHROPIC_BASE_URL,
                "ANTHROPIC_AUTH_TOKEN": config.ANTHROPIC_AUTH_TOKEN,
                "ANTHROPIC_API_KEY": config.ANTHROPIC_AUTH_TOKEN,
                "ANTHROPIC_MODEL": model,
                "ANTHROPIC_SMALL_FAST_MODEL": config.SMALL_MODEL,
                # 비필수 트래픽 차단 — 잘 되는 CLI와 동일. 미설정 시 실패/행의 주원인.
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": config.DISABLE_NONESSENTIAL_TRAFFIC,
            },
        )
        # cwd는 클라이언트(다른 OS) 경로가 아니라 서버의 유효 디렉토리로 지정한다.
        # session.workspace(예: d:\KDK\...)를 cwd로 쓰면 SDK 서브프로세스가
        # 'Working directory does not exist'로 실패(멀티 OS 불변식). 실제 파일 접근은
        # 위임 도구가 클라에서 수행하므로 SDK cwd는 무관. 빈 서버 디렉토리라 프로젝트 오염도 없음.
        # [L-3] 세션별 cwd 격리 — 여러 세션이 같은 디렉토리를 공유하면 SDK가 그곳에 쓰는 세션/임시
        # 파일이 동시성 간섭을 일으킬 수 있다. 실제 파일 작업은 위임되어 이 cwd는 플레이스홀더이지만,
        # 세션 id로 하위 디렉토리를 분리해 안전하게 격리한다.
        session_cwd = os.path.join(config.AGENT_CWD, session.id)
        os.makedirs(session_cwd, exist_ok=True)
        opts["cwd"] = session_cwd
        if session.sdk_session_id:
            opts["resume"] = session.sdk_session_id  # 멀티턴 연속성
        # ── 승인 게이트 배선 (§11-미검증) — APPROVAL_TOOLS 설정 시에만 활성 ──
        # SDK가 can_use_tool을 호출하려면 세 조건이 함께 필요: (1) 스트리밍 입력(run()에서 처리)
        # (2) PreToolUse keep-alive 훅 (3) 대상 도구를 allowed에서 제외(위 gated). 실사용 전
        # SDK 스모크 테스트로 검증할 것. APPROVAL_TOOLS가 비면 아래는 건너뛰어 기본 경로 무변경.
        if config.APPROVAL_TOOLS:
            from claude_agent_sdk import HookMatcher
            opts["can_use_tool"] = self._make_can_use_tool(session)
            opts["hooks"] = {"PreToolUse": [HookMatcher(matcher=None, hooks=[self._keepalive_hook])]}
        return ClaudeAgentOptions(**opts)

    # ── 승인 게이트 헬퍼 (§11-미검증) ──
    @staticmethod
    async def _keepalive_hook(input_data, tool_use_id, context):
        """스트리밍 입력을 열어두기 위한 PreToolUse no-op 훅(can_use_tool 동작 요건)."""
        return {"continue_": True}

    @staticmethod
    async def _as_user_stream(text: str):
        """문자열 프롬프트 → SDK 스트리밍 입력(async generator). 승인 게이트 활성 시에만 사용."""
        yield {"type": "user", "message": {"role": "user", "content": text}}

    def _make_can_use_tool(self, session: Session):
        """APPROVAL_TOOLS에 든 도구는 클라에 approval_request를 보내 사용자 결정을 기다린다.

        반환은 SDK의 PermissionResultAllow/Deny. 클라 approval_response payload는 {decision,
        feedback}(decision "approve"/"reject" 등). §11-미검증: SDK 콜백 시그니처·반환 타입 의존.
        """
        from claude_agent_sdk.types import PermissionResultAllow, PermissionResultDeny

        approve_vals = {"approve", "allow", "yes", "accept", "ok"}

        async def _can_use_tool(tool_name, input_data, context):
            bare = str(tool_name).split("__")[-1]
            if tool_name not in config.APPROVAL_TOOLS and bare not in config.APPROVAL_TOOLS:
                return PermissionResultAllow(updated_input=input_data)   # 게이트 대상 아님
            try:
                resp = await session.bridge.request(
                    MT.APPROVAL_REQUEST,
                    {"tool_name": tool_name, "input": input_data},
                    timeout=config.TOOL_MAX_TIMEOUT)
            except (TimeoutError, ConnectionError) as e:
                return PermissionResultDeny(message=f"승인 대기 실패/거부: {e}")
            decision = str(resp.get("decision", "")).lower()
            if decision in approve_vals:
                return PermissionResultAllow(updated_input=input_data)
            return PermissionResultDeny(message=resp.get("feedback") or "사용자가 승인을 거부했습니다")

        return _can_use_tool

    def _augment_prompt(self, session: Session, prompt: str) -> str:
        """UI 첨부 컨텍스트를 프롬프트에 주입.

        - attached_snippets: 선택 코드 본문을 인라인 임베드(파일:라인 헤더 포함).
        - attached_paths: 클라 절대경로 목록을 제시 — 에이전트가 위임 도구
          (mcp__deepassist__read/glob/grep)로 직접 열람하도록 유도.
        """
        parts: list[str] = []

        snippets = session.attached_snippets or []
        if snippets:
            parts.append("## 첨부된 코드")
            for s in snippets:
                f = s.get("file", "")
                a, b = s.get("start_line", ""), s.get("end_line", "")
                text = s.get("text", "")
                parts.append(f"### {f} ({a}-{b})\n```\n{text}\n```")

        paths = session.attached_paths or []
        if paths:
            parts.append("## 첨부된 파일/폴더 (경로는 아래 슬래시 표기 그대로 사용)\n"
                         "폴더면 read하지 말고 glob(pattern=\"**/*\", path=\"<폴더>\")로 파일을 나열한 뒤 "
                         "각 파일을 read하라.")
            parts.extend(f"- {p.replace(chr(92), '/')}" for p in paths)   # 백슬래시 → 슬래시

        parts.append(prompt)
        return "\n\n".join(p for p in parts if p)

    async def run(self, session: Session, prompt: str) -> None:
        if not _SDK_OK:
            await session.send(MT.ERROR, {
                "code": "sdk_missing",
                "message": f"claude-agent-sdk 미설치/로드 실패: {_SDK_ERR}"})
            return

        session.begin_turn()
        model = _resolve_model(session)
        logger.info("query 시작 — model=%s, base_url=%s", model, config.ANTHROPIC_BASE_URL)
        result_payload = None
        saw_result = False
        try:
            options = self._build_options(session)
            full_prompt = self._augment_prompt(session, prompt)
            # 승인 게이트 활성 시 can_use_tool 콜백이 동작하려면 스트리밍 입력이 필요하다(§11-미검증).
            # 비활성(기본)이면 종전처럼 문자열 프롬프트 → 기본 경로 무변경.
            prompt_arg = self._as_user_stream(full_prompt) if config.APPROVAL_TOOLS else full_prompt
            # query()는 async generator. 아래 finally에서 aclose()로 명시적으로 닫아
            # SDK 서브프로세스를 확실히 종료한다(미종료 시 keepalive tool_progress 누수).
            agen = query(prompt=prompt_arg, options=options)
            # async for와 동일 의미로 이터레이터를 확보(직접 __anext__ 호출 위함). 대다수 async
            # generator는 __aiter__가 self라 agen 그대로지만, 방어적으로 해석한다.
            ait = agen.__aiter__() if hasattr(agen, "__aiter__") else agen
            drain_deadline = 0.0
            try:
                # 수동 반복 — 서브에이전트 drain(흐름제어)을 위해 async for 대신 __anext__을 쓴다.
                while True:
                    # ★ 정상 종료: 터미널 ResultMessage를 봤고 남은 서브에이전트가 없음.
                    #   (서브에이전트가 없거나 SDK가 동기 실행했으면 여기서 곧장 끝나 종전 동작 유지 —
                    #    a10ba9a의 'ResultMessage 후 도구 지속' 회귀 방어도 그대로: active 비면 즉시 break.)
                    if saw_result and not session.active_agents:
                        break
                    try:
                        if saw_result:
                            # drain 모드 — 남은 서브에이전트 종료 메시지를 '남은 예산'만큼 유한 대기.
                            # 예산 전체를 timeout으로 한 번만 wait_for → 메시지가 오면 정상 반환(재진입
                            # 안전), 예산 소진 시에만 __anext__ 취소 후 즉시 break(재진입 없음 → 제너레이터
                            # 손상 회피). 서브에이전트가 끝나면 Agent ToolResult가 실려 곧 active가 비워진다.
                            remaining = drain_deadline - time.monotonic()
                            if remaining <= 0:
                                logger.warning("서브에이전트 drain 예산(%.0fs) 초과 — 남은 %d개 미완료로 턴 종료(§11)",
                                               _DRAIN_BUDGET_SECONDS, len(session.active_agents))
                                break
                            msg = await asyncio.wait_for(ait.__anext__(), timeout=remaining)
                        else:
                            msg = await ait.__anext__()
                    except StopAsyncIteration:
                        break                                 # 제너레이터 자연 종료
                    except asyncio.TimeoutError:
                        logger.warning("서브에이전트 drain 예산(%.0fs) 초과 — 남은 %d개 미완료로 턴 종료(§11)",
                                       _DRAIN_BUDGET_SECONDS, len(session.active_agents))
                        break
                    logger.debug("SDK 메시지 수신: %s", type(msg).__name__)
                    rp = await self._translate(session, msg)
                    if rp is not None:                        # 메인 세션 ResultMessage payload
                        result_payload, saw_result = rp, True
                        if session.active_agents:
                            # SDK가 서브에이전트를 백그라운드로 돌려 최종 ResultMessage가 먼저 나온 경우 —
                            # DeepAssist는 서브에이전트를 통제하지 않고, 남은 것들이 끝날 때까지 턴 종료만
                            # 미룬다(흐름제어). 동기 실행됐다면 active는 이미 비어 다음 top에서 곧장 break.
                            drain_deadline = time.monotonic() + _DRAIN_BUDGET_SECONDS
                            logger.info("터미널 ResultMessage 수신 — 서브에이전트 %d개 진행 중, 종료까지 drain 대기",
                                        len(session.active_agents))
            finally:
                aclose = getattr(agen, "aclose", None)
                if aclose is not None:
                    try:
                        await aclose()
                    except Exception:  # noqa: BLE001 — 종료 정리는 best-effort
                        pass
        except asyncio.CancelledError:
            await session.send(MT.STATUS_UPDATE, {"message": "중지됨"})
            raise
        except Exception as e:  # noqa: BLE001
            logger.exception("에이전트 실행 오류")
            # 예외 타입명을 함께 노출 — LiteLLM 연결·SDK 옵션 오류 등 원인 파악용.
            await session.send(MT.ERROR, {
                "code": "agent_error", "message": f"{type(e).__name__}: {e}"})
            return

        # ★ 완료 통지는 루프 종료 후(종료형 ResultMessage에서 break, 또는 제너레이터 자연
        #    종료) 딱 한 번. 이 시점에만 UI가 turn 종료로 인식(전송버튼 재활성화).
        if not saw_result:
            logger.warning("ResultMessage 없이 종료 (SDK 메시지 형태 확인 필요, §11)")
        # 종료 신호를 못 받고 남은 서브에이전트가 있으면(예: drain 예산 초과) UI 라이브 타이머가
        # 좀비로 남지 않게 end로 정리한다. 정상 경로에선 이미 비어 있어 no-op.
        for aid in list(session.active_agents.keys()):
            await self._end_subagent(session, aid, incomplete=True)
        final = result_payload or {}
        await session.send(MT.AGENT_COMPLETE, {
            "response": final.get("response", ""),
            "modified_files": sorted(session.modified_files),
            "diffs": session.diffs,
            "metrics": final.get("metrics", {}),
        })

    async def _translate(self, session: Session, msg):
        """SDK 메시지 → UI 프로토콜 (방어적).

        ResultMessage면 완료 payload(dict)를 반환한다(여기서 agent_complete를 보내지
        않는다 — 조기 종료 방지를 위해 run()이 루프 종료 후 1회만 전송). 그 외 None.
        """
        name = type(msg).__name__
        # 서브에이전트 귀속 — 값이 있으면 이 메시지는 서브에이전트 실행 컨텍스트에서 나온 것.
        # (§11 미검증: 필드명 parent_tool_use_id. 방어적으로 getattr.)
        parent = getattr(msg, "parent_tool_use_id", None)

        if name == "AssistantMessage":
            blocks = getattr(msg, "content", None) or []
            if parent:
                # 서브에이전트 내부 산출 — 메인 답변(agent_text)으로 흘리지 않고 활동만 요약해 노출.
                await self._emit_subagent_progress(session, parent, blocks)
                return None
            for block in blocks:
                bname = type(block).__name__
                if bname == "ToolUseBlock" or getattr(block, "type", None) == "tool_use":
                    tool = getattr(block, "name", "") or ""
                    if tool in _SUBAGENT_TOOL_NAMES:
                        await self._begin_subagent(session, block)   # 서브에이전트 스폰 감지
                        continue
                if bname == "TextBlock" or getattr(block, "type", None) == "text":
                    text = getattr(block, "text", "") or ""
                    if text:
                        await session.send(MT.AGENT_TEXT, {"text": text, "is_final": False})
            return None

        if name == "ResultMessage":
            if parent:
                # 서브에이전트 자체의 ResultMessage — 메인 턴 종료로 오인하면 조기 종료된다.
                # 종료 신호는 Agent ToolResult(아래 UserMessage)가 담당하므로 여기선 진행으로만.
                logger.debug("서브에이전트 ResultMessage(parent=%s) — 메인 종료 아님, 무시", parent)
                return None
            sid = getattr(msg, "session_id", None)
            if sid:
                session.sdk_session_id = sid
            usage = getattr(msg, "usage", None) or {}
            subtype = getattr(msg, "subtype", None)
            logger.info("ResultMessage 수신 (subtype=%s, num_turns=%s)",
                        subtype, getattr(msg, "num_turns", None))
            if subtype not in _TERMINAL_RESULT_SUBTYPES:   # [L-1] 예상 밖 subtype 감시
                logger.warning("ResultMessage subtype 예상 밖: %s — 턴 종료로 처리(§11 회귀 감시)",
                               subtype)
            return {
                "response": getattr(msg, "result", "") or "",
                "metrics": {"usage": usage} if usage else {},
            }

        if name == "SystemMessage":
            sid = getattr(msg, "session_id", None)
            if sid:
                session.sdk_session_id = sid
            return None

        if name == "UserMessage":
            # [L-2] 도구 결과(tool_result) 재주입 메시지. 일반 도구 결과는 UI 번역 대상이 아니지만,
            # ToolResultBlock의 tool_use_id가 살아있는 서브에이전트(Agent 도구)면 그 서브에이전트의
            # **종료 신호**다(SDK가 백그라운드로 돌렸어도 여기서 결과가 메인 세션에 실려 온다).
            blocks = getattr(msg, "content", None)
            if isinstance(blocks, list):
                for block in blocks:
                    is_result = (type(block).__name__ == "ToolResultBlock"
                                 or getattr(block, "type", None) == "tool_result")
                    if not is_result:
                        continue
                    tuid = getattr(block, "tool_use_id", None) or getattr(block, "id", None)
                    if tuid and tuid in session.active_agents:
                        await self._end_subagent(session, tuid, result_block=block)
            if parent:
                # 서브에이전트 내부 도구 결과 — 진행 신호로만.
                await self._emit_subagent_progress(
                    session, parent, blocks if isinstance(blocks, list) else [])
            return None

        logger.debug("미처리 SDK 메시지 타입: %s (§11 감시 — 클래스명 변경 가능성)", name)
        return None

    # ── 서브에이전트 라이프사이클 (흐름제어 관측 — 정의·통제는 SDK 몫) ──
    @staticmethod
    def _subagent_label(block) -> str:
        """Agent ToolUseBlock에서 표시용 이름을 뽑는다(§11: input 스키마 미검증 → 방어적)."""
        inp = getattr(block, "input", None) or {}
        if isinstance(inp, dict):
            for k in ("subagent_type", "agent", "name", "description"):
                v = inp.get(k)
                if v:
                    return str(v).strip().splitlines()[0][:60]
        return "subagent"

    async def _begin_subagent(self, session: Session, block) -> None:
        """메인 세션의 Agent/Task ToolUseBlock → 서브에이전트 시작으로 기록·노출."""
        aid = getattr(block, "id", None) or getattr(block, "tool_use_id", None)
        if not aid:
            logger.debug("Agent ToolUseBlock에 id 없음 — 서브에이전트 추적 생략(§11)")
            return
        if aid in session.active_agents:
            return                                            # 멱등
        label = self._subagent_label(block)
        session.active_agents[aid] = {"name": label, "start": time.monotonic(), "tool_count": 0}
        inp = getattr(block, "input", None) or {}
        detail = ""
        if isinstance(inp, dict):
            detail = str(inp.get("description") or inp.get("prompt") or "").strip().replace("\n", " ")[:120]
        logger.info("서브에이전트 시작: %s (id=%s)", label, aid)
        await session.send(MT.AGENT_ACTIVITY, {
            "event": "start", "agent_id": aid, "name": label,
            "status": "running", "detail": detail,
        })

    async def _end_subagent(self, session: Session, aid: str, result_block=None,
                            incomplete: bool = False) -> None:
        """Agent ToolResult(또는 턴 종료 flush) → 서브에이전트 종료로 기록·노출."""
        info = session.active_agents.pop(aid, None)
        if info is None:
            return
        dur = round(time.monotonic() - info["start"], 1)
        is_err = bool(getattr(result_block, "is_error", False)) if result_block is not None else False
        status = "error" if is_err else ("incomplete" if incomplete else "done")
        logger.info("서브에이전트 종료: %s (id=%s, %.1fs, status=%s)", info["name"], aid, dur, status)
        await session.send(MT.AGENT_ACTIVITY, {
            "event": "end", "agent_id": aid, "name": info["name"],
            "status": status, "duration": dur, "tool_count": info.get("tool_count", 0),
        })

    async def _emit_subagent_progress(self, session: Session, parent_id: str, blocks) -> None:
        """서브에이전트 내부 활동(도구 실행/텍스트)을 진행 신호로 노출. 시작을 못 본 부모는 무시."""
        info = session.active_agents.get(parent_id)
        if info is None:
            return
        detail = ""
        for block in (blocks or []):
            bname = type(block).__name__
            if bname == "ToolUseBlock" or getattr(block, "type", None) == "tool_use":
                detail = f"{getattr(block, 'name', '') or '도구'} 실행"
                info["tool_count"] = info.get("tool_count", 0) + 1
                break
            if bname == "TextBlock" or getattr(block, "type", None) == "text":
                t = (getattr(block, "text", "") or "").strip().replace("\n", " ")
                if t:
                    detail = t[:80]
                    break
        if not detail:
            return
        await session.send(MT.AGENT_ACTIVITY, {
            "event": "progress", "agent_id": parent_id, "name": info["name"],
            "status": "running", "detail": detail, "tool_count": info.get("tool_count", 0),
        })
