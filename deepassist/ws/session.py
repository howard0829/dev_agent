"""Session — 연결 1개의 상태.

브리지(위임 왕복), 워크스페이스 메타, Agent SDK 세션 연속성(resume용
session_id), 그리고 이번 턴의 수정 파일/diff 누적을 보관한다.
"""

from __future__ import annotations

import collections
import glob
import logging
import os
import re
import shutil
import time
import uuid

from .. import cli_cache, config
from ..protocol import MessageType as MT
from ..transcript_sync import TranscriptSync
from ..textstream import AgentTextEmitter
from .bridge import AsyncBridge

logger = logging.getLogger(__name__)

# Windows 드라이브레터 경로 (C:\ , D:/ 등)
_WIN_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")

# 세션 작업 디렉토리 이름 = `uuid4().hex`(32자리 소문자 16진).
# 기동 시 잔여 정리는 **이 형식에 정확히 맞는 디렉토리만** 지운다 — AGENT_CWD 아래에
# 사용자가 둔 다른 파일/폴더는 절대 건드리지 않기 위한 안전장치.
_SESSION_DIR_NAME = re.compile(r"^[0-9a-f]{32}$")

# 세션 디렉토리 소유자 표식(그 디렉토리를 만든 DeepAssist 프로세스의 pid).
# 지금은 **더 이상 만들지 않는다**(cwd 고정) — 구버전이 남긴 디렉토리를 정리할 때
# 그 인스턴스가 아직 살아있는지 확인하는 용도로 읽기만 한다.
_OWNER_FILE = ".deepassist-owner"

# 미분류 SDK 타입 로그의 턴당 상한(설계안 D7). 관측이 목적이므로 종류만 알면 되고,
# 상한이 없으면 포맷이 바뀐 날 로그가 통째로 잡음이 된다.
_UNCLASSIFIED_LOG_CAP = 12

# SDK 세션 id = uuid4 문자열. **삭제 대상 디렉토리 이름을 이 형식으로 못박는다**(`spool_dirs`).
# sid는 SDK가 준 외부 문자열이라 형식을 확인하지 않으면 `rmtree`가 엉뚱한 트리로 번질 수 있다 —
# 파일 하나를 지우는 트랜스크립트 회수와 달리, 여기서의 실수는 디렉토리 통째다.
# 되돌리기 피드백(`note_change_feedback`)의 상한 — 클라가 보내는 값이라 크기를 믿지 않는다.
_FEEDBACK_MAX_FILES = 50
_FEEDBACK_MAX_PENDING = 200
_FEEDBACK_REASON_MAX = 500

_SDK_SESSION_ID = re.compile(r"^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$")


def _owner_pid(path: str) -> int | None:
    try:
        with open(os.path.join(path, _OWNER_FILE), encoding="utf-8") as f:
            return int(f.readline().strip())
    except (OSError, ValueError):
        return None


def _pid_alive(pid: int) -> bool:
    """해당 pid의 프로세스가 살아 있는가. **판단이 애매하면 살아있다고 본다**(보수적).

    실패 방향을 한쪽으로 고정한다 — 최악이 "디렉토리 하나 남김"이지, 절대
    "남의 살아있는 세션을 지움"이 되지 않게 한다.
    """
    if os.name != "posix":
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    return True


def prune_agent_cwd() -> int:
    """기동 시 `AGENT_CWD`에 남은 **구버전 세션 디렉토리**를 정리한다. 제거 개수를 반환.

    지금은 cwd가 고정이라 세션별 하위 디렉토리를 더 이상 만들지 않는다. 이 함수는 세션별
    cwd를 쓰던 버전이 남긴 `<uuid>` 디렉토리(내용은 비어 있다)를 치우는 **이행용**이며,
    한동안 두었다가 현장 정리가 끝나면 제거해도 된다.

    안전장치 두 겹: ① 이름이 `uuid4().hex` 형식인 **디렉토리만** 대상,
    ② 소유자 표식(`.deepassist-owner`)의 pid가 **살아 있으면 건너뛴다** — 같은 `AGENT_CWD`를
    공유하는 구버전 인스턴스의 진행 중인 세션을 보호한다.
    """
    root = config.AGENT_CWD
    if not os.path.isdir(root):
        return 0
    me = os.getpid()
    removed, failed, in_use = 0, 0, 0
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if not _SESSION_DIR_NAME.match(name) or not os.path.isdir(path):
            continue
        owner = _owner_pid(path)
        if owner is not None and owner != me and _pid_alive(owner):
            in_use += 1
            logger.info("잔여 정리 건너뜀 — 다른 인스턴스(pid=%s)가 사용 중: %s", owner, path)
            continue
        try:
            shutil.rmtree(path)
            removed += 1
        except OSError as e:
            failed += 1
            logger.warning("잔여 세션 디렉토리 정리 실패: %s (%s)", path, e)
    if removed or failed or in_use:
        logger.info("기동 정리 — 잔여 세션 작업 디렉토리 %d개 제거%s%s (%s)",
                    removed,
                    f", {failed}개 실패" if failed else "",
                    f", {in_use}개 사용 중 보존" if in_use else "",
                    root)
    return removed



def _agent_cwd_slug() -> set[str]:
    """`AGENT_CWD`의 CLI 슬러그(`project_key_for_directory`). SDK가 없거나 실패하면 빈 집합(그만큼 덜 지운다)."""
    try:
        from claude_agent_sdk import project_key_for_directory
        return {project_key_for_directory(config.AGENT_CWD)}
    except Exception:  # noqa: BLE001 — 회수는 부가 기능이다. 연결 종료를 막지 않는다
        return set()

class Session:
    def __init__(self, bridge: AsyncBridge):
        self.bridge = bridge
        self.id = uuid.uuid4().hex
        self.skill_catalog = None
        self.user_skills = None
        self.workspace: str = ""
        self.os: str = ""
        self.workspace_meta: dict = {}
        self.identity: dict = {}
        self.provider_config: dict = {}
        self.attached_paths: list[str] = []
        self.attached_snippets: list[dict] = []
        self.sdk_session_id: str | None = None
        self.sdk_session_ids: set[str] = set()
        self.created_at: float = time.time()
        self.client_turn: int | None = None
        self.transcript_sync = TranscriptSync(self)
        self.active_steer = None
        self.registry = None
        self.spawn_gate = None
        self.log_reclaimer = None
        self.restored_interrupted: bool = False
        self.change_feedback: dict[str, dict] = {}
        self.turn_sdk_session_ids: set[str] = set()
        self.turn_task_ids: set[str] = set()
        self.subagent_sdk_session_ids: set[str] = set()
        self._sid_locked: bool = False
        self.modified_files: set[str] = set()
        self.diffs: dict[str, str] = {}
        self.active_agents: dict[str, dict] = {}
        self.turn_done: bool = False
        self.turn_tool_calls: int = 0
        self.turn_agents: dict[str, int] = {}
        self.turn_harvests: int = 0
        self.turn_polls: int = 0
        self.turn_agents_spawned: int = 0
        self.turn_tool_uses: dict[str, str] = {}
        self.turn_failed_tool_ids: set[str] = set()
        self.turn_failed_paths: dict[str, int] = {}
        self.turn_repeat_calls: dict[str, int] = {}
        self.turn_empty_searches: int = 0
        self.seen_unknown_args: set[str] = set()
        self.open_tool_calls: dict[str, dict] = {}
        self._tool_call_seq: int = 0
        self._text_block_seq: int = 0
        self.text = AgentTextEmitter(self)
        self.turn_seen_unclassified: set[str] = set()
        self.turn_logged_cli_skills = False
        self.turn_api_retry_statuses: set[str] = set()
        self.context_window: int = 0
        self.turn_model: str = ""
        self.conversation_images: int = 0
        self.turn_images: int = 0
        self.turn_image_bytes: int = 0
        self.turn_context_tokens: int = 0
        self.turn_context_peak: int = 0
        self.turn_context_warned: bool = False
        self.turn_compactions: int = 0
        self.turn_compacting: bool = False
        self.turn_skill: str | None = None
        self.turn_skill_plugin: str | None = None
        self.collected_outputs: list[str] = []
        self.turn_notifications: int = 0
        self.last_notification_at: float = 0.0
        self.last_result_at: float = 0.0
        self.last_answer_at: float = 0.0
        self.last_unadopted_at: float = 0.0
        self.cli_state: str | None = None
        self.answer_open: bool = False
        self.bg_live_tasks: set[str] | None = None
        self.turn_saw_assistant: bool = False
        self.turn_stop_reasons: list[str] = []
        self.turn_started_at: float = time.time()
        self.cli_stderr: collections.deque[str] = collections.deque(
            maxlen=max(1, config.CLI_STDERR_TAIL_LINES))

    async def send(self, msg_type: str, payload: dict) -> None:
        await self.bridge.send(msg_type, payload)

    # ── 진행 표시 식별자 (설계안 progress-streaming.html §05) ──
    def open_tool_call(self, tool: str) -> str:
        """도구 실행 시작을 등록하고 `call_id`를 발급한다.

        발급 지점이 `tools/delegated._delegate` 하나인 이유(설계안 D1): 그 함수가 위임 왕복의
        **양끝**에 서 있어 시작·완료를 같은 곳에서 짝지을 수 있다. SDK 스트림(`ToolUseBlock`)을
        쓰면 모든 도구를 덮는 대신 `tool_use_id` 전달 여부·블록 순서라는 **미검증 가정 두 개**를
        새로 떠안는다 — 그래서 여기다.

        ⚠ **연결 uuid를 반드시 앞에 붙인다.** 예전 형식은 세션 지역 일련번호뿐(`tc1`,`tc2`…)
          이었는데, `Session`은 **WS 연결마다 새로 만들어지므로** 재접속하면 번호가 1부터 다시
          나왔다. 반면 webview는 재접속(`session_init`)에서 타임라인을 지우지 않는다
          (`clearMessages`는 세션 리셋과 transcript 재생 시작에서만 불린다). 그래서 같은 `call_id` 카드가
          DOM에 둘 생기고, 완료 통지를 받은 `querySelector`가 **먼저 있는 옛 카드**를 집었다 —
          옛 카드에 남의 결과가 찍히고 **새 카드는 영원히 "실행 중…"으로 돌았다**(2026-09-01 재현).
          네임스페이스를 연결 단위로 넓히는 것이 근본 해결이다. 값은 클라에 **불투명 문자열**로
          가므로 구버전 확장도 종전대로 동작한다(형식을 파싱하는 곳이 없다).
        """
        self._tool_call_seq += 1
        call_id = f"tc-{self.id}-{self._tool_call_seq}"
        self.open_tool_calls[call_id] = {"tool": tool, "start": time.monotonic()}
        return call_id

    def close_tool_call(self, call_id: str) -> dict | None:
        """완료 통지를 보낸 도구를 추적에서 제거한다(없으면 None — 이중 마감 방어)."""
        return self.open_tool_calls.pop(call_id, None)

    def next_text_block_id(self) -> int:
        """`agent_text` 세그먼트 식별자(턴 단위 단조 증가)."""
        self._text_block_seq += 1
        return self._text_block_seq

    def note_cli_stderr(self, line: str) -> None:
        """SDK `stderr` 콜백 — CLI 한 줄을 링버퍼에 담는다.

        ⚠ **이 함수는 SDK의 stderr 읽기 태스크(같은 이벤트 루프)에서 동기로 불린다.**
        무거운 일을 하면 *모든* 세션의 수신 루프가 함께 멈춘다 — deque append 이상을
        여기서 하지 말 것(로그도 DEBUG 한 줄까지).
        """
        line = (line or "").rstrip()
        if not line:
            return
        self.cli_stderr.append(line)
        logger.debug("CLI stderr: %s", line[:500])

    def cli_stderr_tail(self) -> list[str]:
        """이번 턴에 관측한 CLI stderr 마지막 N줄(오래된 것부터)."""
        return list(self.cli_stderr)

    def clear_steer(self, channel) -> None:
        """실행 태스크의 완료 콜백 — 그 태스크의 채널일 때만 참조를 비운다(다음 턴의 채널을 지우지 않게)."""
        if self.active_steer is channel:
            self.active_steer = None

    def note_unclassified(self, kind: str, name: str) -> bool:
        """분류하지 못한 SDK 블록/메시지 타입을 **턴당 1회만** 로깅하도록 판정한다.

        True면 호출부가 로그를 남긴다. 착수 전 1회성 스파이크 대신 이 관측을 두는 이유
        (설계안 D7): 스파이크는 한 번 보고 버리는 정보라 **회귀를 잡지 못하고**, 같은 질문이
        SDK 업그레이드마다 반복된다. 여기서 `ThinkingBlock` 수신 여부도 함께 드러난다.
        """
        key = f"{kind}:{name}"
        if key in self.turn_seen_unclassified:
            return False
        if len(self.turn_seen_unclassified) >= _UNCLASSIFIED_LOG_CAP:
            return False
        self.turn_seen_unclassified.add(key)
        return True

    async def apply_side_effects(self, side: dict, op: str = "") -> None:
        """위임 도구가 보고한 부수효과를 세션에 반영하고 diff를 즉시 발송.

        정상 왕복(tools/delegated._delegate)과 **지각 결과 흡수**(absorb_late_result)가
        같은 경로를 쓰도록 여기로 모았다 — 한쪽만 고쳐 드리프트하는 것을 막는다.
        """
        side = side or {}
        diffs = side.get("diffs") or {}
        for path in (side.get("modified_files") or []):
            self.modified_files.add(path)
            if diffs.get(path):
                self.diffs[path] = diffs[path]
                await self.send(MT.MODIFIED_FILE_DIFF, {
                    "file_path": path, "diff": diffs[path], "op": op})
        for path in (side.get("created_files") or []):
            self.modified_files.add(path)

    async def absorb_late_result(self, req_id: str, payload: dict) -> None:
        """[P2] 주인 없는(취소·타임아웃 후 지각) tool_result의 부수효과만 흡수한다.

        도구 결과 본문은 이미 갈 곳(SDK 도구 handler)이 사라졌지만, **클라가 사용자 PC에서
        실제로 수행한 파일 수정은 사라지지 않는다.** 이걸 버리면 write/edit이 실제로 일어난
        파일이 UI 변경 목록·diff에서 통째로 누락된다. 결과는 못 쓰더라도 부수효과는 남긴다.
        """
        side = payload.get("side_effects") or {}
        if not (side.get("modified_files") or side.get("created_files")):
            return
        logger.warning("지각 tool_result 부수효과 흡수 id=%s modified=%s created=%s",
                       req_id, side.get("modified_files") or [], side.get("created_files") or [])
        await self.apply_side_effects(side, op="(취소된 도구)")

    def update_from_user_message(self, payload: dict) -> None:
        self.workspace = payload.get("workspace", self.workspace)
        self.os = payload.get("os", self.os)
        self.provider_config = payload.get("provider_config", self.provider_config)
        self.attached_paths = payload.get("attached_paths", []) or []
        self.attached_snippets = payload.get("attached_snippets", []) or []
        ct = payload.get("client_turn")
        self.client_turn = ct if isinstance(ct, int) and not isinstance(ct, bool) and ct >= 0 else None
        sk = payload.get("skill")
        self.turn_skill = None if sk is None or sk == "" else (sk if isinstance(sk, str) else repr(sk))

    def client_os(self) -> str:
        """클라이언트 OS 자동 인식: 명시값(client_os/os) → 경로 형식 추론.

        Returns: "windows" | "linux" | "macos" | "unknown"
        """
        explicit = (self.workspace_meta or {}).get("client_os") or self.os
        if explicit:
            s = explicit.lower()
            if "win" in s:
                return "windows"
            if "mac" in s or "darwin" in s:
                return "macos"
            if "linux" in s or "nix" in s:
                return "linux"

        for p in [self.workspace, *(self.attached_paths or [])]:
            if not p:
                continue
            if _WIN_DRIVE.match(p) or p.startswith("\\\\"):
                return "windows"
            if p.startswith("/"):
                return "linux"
            if "\\" in p and "/" not in p:
                return "windows"
        return "unknown"

    def begin_turn(self) -> None:
        self._sid_locked = False
        self.turn_started_at = time.time()
        self.modified_files.clear()
        self.diffs.clear()
        self.active_agents.clear()
        self.turn_done = False
        self.turn_tool_calls = 0
        self.turn_agents = {}
        self.turn_harvests = 0
        self.turn_polls = 0
        self.turn_agents_spawned = 0
        self.turn_tool_uses = {}
        self.turn_failed_tool_ids = set()
        self.turn_failed_paths = {}
        self.turn_repeat_calls = {}
        self.turn_empty_searches = 0
        self.turn_sdk_session_ids = set()
        self.turn_task_ids = set()
        self.collected_outputs = []
        self.turn_notifications = 0
        self.last_notification_at = 0.0
        self.last_result_at = 0.0
        self.last_answer_at = 0.0
        self.last_unadopted_at = 0.0
        self.cli_state = None
        self.answer_open = False
        self.bg_live_tasks = None
        self.turn_saw_assistant = False
        self.turn_stop_reasons = []
        self._text_block_seq = 0
        self.text = AgentTextEmitter(self)
        self.turn_seen_unclassified = set()
        self.turn_logged_cli_skills = False
        self.turn_api_retry_statuses = set()
        self.turn_images = 0
        self.turn_image_bytes = 0
        self.turn_context_tokens = 0
        self.turn_context_peak = 0
        self.turn_context_warned = False
        self.turn_compactions = 0
        self.turn_compacting = False
        self.turn_skill_plugin = None
        self.cli_stderr.clear()

    def reset(self) -> None:
        self.sdk_session_id = None
        self.restored_interrupted = False
        self.conversation_images = 0
        self.change_feedback = {}
        self.begin_turn()

    # ── 세션 리소스 ──
    @property
    def agent_cwd(self) -> str:
        """SDK 서브프로세스의 작업 디렉토리 — **모든 세션이 공유하는 고정 경로**.

        실측 결과 SDK는 이 디렉토리에 아무것도 쓰지 않는다(빈 껍데기). `cwd`는 프로세스를
        spawn할 때 OS가 요구하는 자리 표시자일 뿐이고, 실제 파일 작업은 전부 클라에 위임된다.
        세션별 상태는 여기가 아니라 `<CLAUDE_CONFIG_DIR>/projects/<cwd 슬러그>/`에 쌓인다.

        ⚠ 예전에는 `AGENT_CWD/<session.id>`로 연결마다 쪼갰다([L-3]). 그 전제("여러 세션이
          같은 cwd를 공유하면 SDK 세션/임시 파일이 간섭한다")가 실측으로 틀린 것이 확인됐다 —
          간섭할 파일 자체가 cwd에 없다. 오히려 cwd를 쪼개면 슬러그가 매번 달라져 **접속 1회당
          프로젝트 디렉토리 1개**가 영구히 생겼다. 고정하면 한 곳에 모이고, 세션 구분은 SDK가
          파일명(`<세션id>.jsonl`)으로 한다 — 동시 세션도 파일이 갈려 안전하다.
        """
        return config.AGENT_CWD

    def ensure_agent_cwd(self) -> str:
        """SDK 작업 디렉토리를 준비하고 경로를 반환(공유 경로라 생성만 한다)."""
        os.makedirs(config.AGENT_CWD, exist_ok=True)
        return config.AGENT_CWD

    def note_change_feedback(self, files, *, reverted: bool, reason=None) -> int:
        """사용자가 수정 파일 카드에서 되돌렸거나(`reverted=True`) 되돌리기를 취소한 파일을 적어 둔다 — 다음 턴에 모델에게 전한다.

        `change_feedback`은 경로 → `{action: "reverted"|"restored", reason}`. 아직 전하지 않은 반대 동작과 만나면 **상쇄**한다
        (되돌렸다가 곧바로 취소하면 모델에게 알릴 것이 없다). 전하는 쪽은 `orchestrator._augment_prompt`이고 전한 뒤 비운다.
        ⚠ `begin_turn`에서 비우지 않는다 — 턴 **사이**에 생긴 사실을 **다음** 턴에 전하는 값이다. 대화를 새로 시작하는
        `reset()`에서만 비운다(그 대화의 수정이 아니다).
        경로는 불투명 라벨이다(서버 불변식 "멀티 OS") — 정규화하지 않고 받은 문자열을 그대로 키로 쓴다.
        잘못된 형태는 무시하고 반영한 파일 수를 돌려준다.
        """
        if not isinstance(files, list):
            return 0
        why = reason.strip()[:_FEEDBACK_REASON_MAX] if isinstance(reason, str) and reason.strip() else None
        noted = 0
        for path in files[:_FEEDBACK_MAX_FILES]:
            if not isinstance(path, str) or not path.strip():
                continue
            prev = self.change_feedback.get(path)
            opposite = "restored" if reverted else "reverted"
            if prev is not None and prev["action"] == opposite:
                del self.change_feedback[path]
            elif prev is not None or len(self.change_feedback) < _FEEDBACK_MAX_PENDING:
                self.change_feedback[path] = ({"action": "reverted", "reason": why} if reverted
                                              else {"action": "restored", "reason": None})
            else:
                continue
            noted += 1
        return noted

    def note_sdk_session(self, sid: str, *, resume_candidate: bool = True) -> None:
        """SDK가 알려준 세션 id를 기록. resume 근거이자 트랜스크립트 회수/폴백 대상이다.

        ⚠ **터미널 ResultMessage 이후에는 resume 대상을 갱신하지 않는다**(`lock_sdk_session`).
          서브에이전트도 자기 `ResultMessage`를 내놓는데(터미널 이후 도착, §13) 그 id로 덮어쓰면
          다음 턴의 `resume`이 **서브에이전트 세션을 이어받아** 메인 대화 맥락이 끊긴다.
          잠금은 `begin_turn()`에서 풀리므로, 턴마다 SDK가 새 id를 줘도 정상 반영된다.
        ⚠ `resume_candidate=False`는 **잠금 이전에도** resume 대상 갱신을 막는다. 서브에이전트
          메시지(`parent_tool_use_id` 보유)는 터미널 **전에도** 도착하므로 잠금만으로는 부족하다 —
          이걸 구분하지 않으면 스트림 중간의 서브에이전트 id가 메인 resume 대상을 덮어쓴다.
        회수 대상(`sdk_session_ids`)에는 **본 것을 모두** 넣는다 — 서브에이전트 트랜스크립트도
        연결 종료 시 함께 지워야 하고, 산출물 디스크 폴백이 읽을 곳도 여기뿐이기 때문.
        """
        if not sid:
            return
        first = sid not in self.sdk_session_ids
        self.sdk_session_ids.add(sid)
        self.turn_sdk_session_ids.add(sid)
        if not resume_candidate:
            self.subagent_sdk_session_ids.add(sid)
            if first:
                logger.info("서브에이전트 SDK 세션 id 기록: %s (resume 대상 아님)", sid)
            return
        if self._sid_locked:
            if sid != self.sdk_session_id:
                logger.debug("터미널 이후 다른 세션 id 관측(%s) — resume 대상은 %s 유지",
                             sid, self.sdk_session_id)
            return
        self.sdk_session_id = sid
        if self.registry is not None:
            self.registry.claim(sid, self.id)

    def reserve_sdk_session(self) -> str:
        """새 대화의 SDK 세션 id를 서버가 정하고 회수 대상에 먼저 올린다 — 반환값을 `ClaudeAgentOptions.session_id`로 넘긴다.

        ⚠ CLI가 id를 보고(init)하기 전에 연결이 끊기면 회수할 id를 몰라, CLI가 이미 쓴 기록(프롬프트 원문)이 다음 기동까지 남았다.
        resume 대상(`sdk_session_id`)은 건드리지 않는다 — CLI가 같은 id를 보고하면 `note_sdk_session`이 세운다.
        ⚠ 검증(§11): SDK `session_id` 옵션 → CLI `--session-id=<uuid>`(SDK 0.2.174 · CLI 2.1.310).
        """
        sid = str(uuid.uuid4())
        self.sdk_session_ids.add(sid)
        return sid

    def lock_sdk_session(self) -> None:
        """터미널 ResultMessage를 본 시점에 호출 — 이후 id 갱신을 막는다."""
        self._sid_locked = True

    def _restore_parts(self) -> list[str]:
        if not config.CLAUDE_CONFIG_DIR or not os.path.isabs(config.CLAUDE_CONFIG_DIR):
            return []
        return glob.glob(os.path.join(config.CLAUDE_CONFIG_DIR, "projects", "*", f".restore-{self.id}.part"))

    def transcript_paths(self, sids: set[str] | None = None) -> list[str]:
        """이 세션이 서버에 남긴 대화 트랜스크립트 경로들(`sids` 미지정 시 본 것 전부).

        cwd 슬러그를 재구성하지 않고 **세션 id(uuid)로 찾는다** — 슬러그 규칙은 Claude Code
        내부 구현(§11 미검증)이라 바뀌면 조용히 빗나가지만, 세션 id는 전역 유일해 안전하다.

        ⚠ 블로킹 IO(glob)다. 요청 처리 경로에서 부를 땐 `asyncio.to_thread`로 감쌀 것 —
          단일 이벤트 루프에 여러 사용자 세션이 함께 타고 있다(루트 CLAUDE.md 서버 불변식).
        """
        if not config.CLAUDE_CONFIG_DIR or not os.path.isabs(config.CLAUDE_CONFIG_DIR):
            logger.warning("CLAUDE_CONFIG_DIR가 절대경로가 아님 — 트랜스크립트 회수 생략: %r",
                           config.CLAUDE_CONFIG_DIR)
            return []
        root = os.path.join(config.CLAUDE_CONFIG_DIR, "projects")
        found: list[str] = []
        for sid in (self.sdk_session_ids if sids is None else sids):
            safe = glob.escape(sid)
            found.extend(glob.glob(os.path.join(root, "*", f"{safe}.jsonl")))
            found.extend(glob.glob(os.path.join(root, "*", f"{safe}.json")))
        return found

    def spool_dirs(self, sids: set[str] | None = None) -> list[str]:
        """이 세션이 서버에 남긴 **부산물 디렉토리**(`projects/*/<세션id>/`)들.

        CLI는 세션 하나당 파일 1개(`<세션id>.jsonl`)와 디렉토리 1개(`<세션id>/`)를 남긴다.
        디렉토리 쪽에는 큰 도구 결과 스풀(`tool-results/`)·`subagents/`·`workflows/`가 들어가는데,
        내용이 **사용자 파일 본문·검색 결과·명령 출력**이라 트랜스크립트와 성격이 같다.
        회수하지 않으면 접속마다 무기한 누적된다(실측: 세션 1개가 49MB를 남긴 사례).

        ⚠ **삭제가 디렉토리 통째라 판정 실패의 파장이 트랜스크립트보다 크다.** 세 겹으로 막는다:
          ① 이름이 uuid 형식인 것만(`_SDK_SESSION_ID`) — sid는 SDK가 준 외부 문자열이다.
          ② 심볼릭 링크는 제외 — 링크를 따라가면 대상 트리가 지워진다.
          ③ realpath가 `projects/` 아래인지 재확인 — 상위 디렉토리가 링크인 경우 방어.
          어느 하나라도 애매하면 **지우지 않는다**(최악이 "하나 남김"이지 "남의 것 삭제"가
          되지 않게 실패 방향을 고정 — `prune_agent_cwd`와 같은 원칙).

        ⚠ 블로킹 IO(glob)다 — 요청 처리 경로에서 부를 땐 `asyncio.to_thread`로 감쌀 것.
        """
        if not config.CLAUDE_CONFIG_DIR or not os.path.isabs(config.CLAUDE_CONFIG_DIR):
            logger.warning("CLAUDE_CONFIG_DIR가 절대경로가 아님 — 스풀 회수 생략: %r",
                           config.CLAUDE_CONFIG_DIR)
            return []
        root = os.path.join(config.CLAUDE_CONFIG_DIR, "projects")
        root_real = os.path.realpath(root)
        found: list[str] = []
        for sid in (self.sdk_session_ids if sids is None else sids):
            if not _SDK_SESSION_ID.match(sid or ""):
                logger.warning("스풀 회수 건너뜀 — SDK 세션 id 형식이 아님: %r", sid)
                continue
            for path in glob.glob(os.path.join(root, "*", glob.escape(sid))):
                if not os.path.isdir(path) or os.path.islink(path):
                    continue
                real = os.path.realpath(path)
                if os.path.commonpath([root_real, real]) != root_real:
                    logger.warning("스풀 회수 건너뜀 — projects 밖을 가리킴: %s → %s", path, real)
                    continue
                found.append(real)
        return found

    def release(self) -> None:
        """세션 리소스 회수 — 연결이 끝날 때 1회.

        회수 대상은 이 세션이 서버에 남긴 **CLI 산출물 한 쌍**이다:
        - 대화 트랜스크립트 `<CLAUDE_CONFIG_DIR>/projects/*/<세션id>.jsonl`
        - 부산물 디렉토리 `<CLAUDE_CONFIG_DIR>/projects/*/<세션id>/`
          (도구 결과 스풀 `tool-results/` · `subagents/` · `workflows/`)

        연결이 끝나면 `sdk_session_id`가 사라져 연결 간 resume이 불가능하므로 **둘 다 기능적으로
        쓰이지 않는데**, 남겨두면 접속할 때마다 모든 사용자의 대화 전문과 파일 내용이 서버에
        무기한 누적된다. 정책상 연결 종료 시 회수한다.

        ⚠ 한동안 파일(`.jsonl`)만 지우고 같은 이름의 디렉토리는 남겨 두었다 — 같은 성격의
          데이터를 절반만 회수하던 상태였다. 정책을 한쪽으로 맞춘 것이 이 변경이다.
        ⚠ 공유 작업 디렉토리(`AGENT_CWD`)는 지우지 않는다 — 다른 세션이 쓰고 있다.
        ⚠ SDK 서브프로세스가 완전히 종료된 뒤에 부를 것(handler가 실행 태스크를 회수한 후).
          아직 기록 중인 트랜스크립트/스풀을 지우면 그쪽에서 오류가 난다. "실행 태스크가 끝났다"가 "CLI가 끝났다"를
          뜻하는 것은 `orchestrator._sdk_query`가 CLI 종료를 기다리기 때문이다 — 공개 `query()`를 쓰던 때는 CLI가 이 회수
          **뒤에** 종료하며 기록 파일(사용자 프롬프트 원문 포함)을 다시 써 서버에 남았다(2026-10-23).
        """
        released_at = time.time()
        mine = {s for s in self.sdk_session_ids
                if self.registry is None or not self.registry.owned_by_other(s, self.id)}
        for part in self._restore_parts():
            try:
                os.remove(part)
            except FileNotFoundError:
                pass
            except OSError as e:
                logger.warning("복원 임시 파일 회수 실패: %s (%s)", part, e)
        removed = 0
        transcripts = self.transcript_paths(mine)
        slugs = {os.path.basename(os.path.dirname(p)) for p in transcripts} | _agent_cwd_slug()
        for path in transcripts:
            try:
                os.remove(path)
                removed += 1
            except OSError as e:
                logger.warning("세션 트랜스크립트 회수 실패: %s (%s)", path, e)
        removed_dirs = 0
        for path in self.spool_dirs(mine):
            try:
                shutil.rmtree(path)
                removed_dirs += 1
            except OSError as e:
                logger.warning("세션 스풀 디렉토리 회수 실패: %s (%s)", path, e)
        if removed or removed_dirs:
            logger.info("세션 산출물 회수: 트랜스크립트 %d개 · 스풀 디렉토리 %d개 (세션 %s)",
                        removed, removed_dirs, ", ".join(sorted(self.sdk_session_ids)))
        if mine:
            self._reclaim_mcp_logs(slugs, mine, released_at)

    def _reclaim_mcp_logs(self, slugs: set[str], sids: set[str], released_at: float) -> None:
        """그 세션 id의 CLI MCP 로그 회수를 서버의 회수기(`cli_cache.LogReclaimer`)에 맡긴다 — 막지 않고 예외를 내지 않는다.

        구간은 `[연결 시작, 연결 종료]`다 — 종료 뒤의 파일은 같은 세션 id를 복원한 다음 연결의 것이다(`cli_cache` 머리말).
        ⚠ 슬러그의 로그를 훑으므로 비용이 서버 전체 사용량에 비례한다 — 루프에서 돌리지 않는다(동시 끊김 30개 · 로그 3000개에 루프 1.5초
          정지, 2026-12-05). 연결마다 스레드를 띄우지 않는다(대량 끊김에 스레드 · 훑기가 끊김 수만큼, 2026-12-08).
        ⚠ 이 호출은 `release()`의 맨 끝이다 — 여기서 새는 예외가 스풀 회수 · `registry.detach`를 건너뛰게 하면 안 된다.
        회수기가 없으면(테스트 · 배선 전) 하지 않는다 — 기동 정리가 지운다.
        """
        if self.log_reclaimer is None:
            return
        try:
            self.log_reclaimer.submit(cli_cache.Claim(frozenset(slugs), frozenset(sids), self.created_at, released_at))
        except Exception:  # noqa: BLE001 — 회수는 부가 기능이다. 연결 종료를 막지 않는다
            logger.exception("MCP 로그 회수 요청 실패")
