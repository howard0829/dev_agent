"""Session — 연결 1개의 상태.

브리지(위임 왕복), 워크스페이스 메타, Agent SDK 세션 연속성(resume용
session_id), 그리고 이번 턴의 수정 파일/diff 누적을 보관한다.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import uuid

from .. import config
from ..protocol import MessageType as MT
from .bridge import AsyncBridge

logger = logging.getLogger(__name__)

# Windows 드라이브레터 경로 (C:\ , D:/ 등)
_WIN_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")

# 세션 작업 디렉토리 이름 = `uuid4().hex`(32자리 소문자 16진).
# 기동 시 잔여 정리는 **이 형식에 정확히 맞는 디렉토리만** 지운다 — AGENT_CWD 아래에
# 사용자가 둔 다른 파일/폴더는 절대 건드리지 않기 위한 안전장치.
_SESSION_DIR_NAME = re.compile(r"^[0-9a-f]{32}$")

# 세션 디렉토리 소유자 표식(그 디렉토리를 만든 DeepAssist 프로세스의 pid).
# 기동 정리가 **살아있는 다른 인스턴스의 세션을 지우지 않도록** 하는 근거다.
_OWNER_FILE = ".deepassist-owner"


def _write_owner(path: str) -> None:
    try:
        with open(os.path.join(path, _OWNER_FILE), "w", encoding="utf-8") as f:
            f.write(f"{os.getpid()}\n")
    except OSError as e:
        # 표식이 없으면 잔여로 간주되어 다음 기동에 지워질 뿐 — 치명적이지 않다.
        logger.debug("소유자 표식 기록 실패: %s (%s)", path, e)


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
        # Windows의 os.kill은 signal 0도 TerminateProcess로 처리해 **대상을 죽인다**.
        # 서버는 Ubuntu 전제지만, 다른 OS에서는 아예 확인하지 않고 보존한다.
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False                 # 확실히 죽었다 → 잔여물
    except PermissionError:
        return True                  # 다른 OS 사용자의 살아있는 프로세스 → 건드리지 않는다
    except OSError:
        return True                  # 판단 불가 → 보존
    return True


def prune_agent_cwd() -> int:
    """기동 시 `AGENT_CWD`에 남은 세션 작업 디렉토리를 정리한다. 제거 개수를 반환.

    정상 경로에서는 연결이 끝날 때 `Session.release()`가 회수하지만, 서버가 비정상
    종료했거나 실행 태스크 정리가 제한 시간을 넘겨 **회수를 보류**한 경우 디렉토리가 남는다.
    기동 시점에는 이 프로세스에 살아있는 세션이 없으므로 남은 것은 전부 잔여물이다.

    ⚠ 전제: 이 저장소는 **서버 1대 단일 인스턴스** 운용이다(`start.sh`가 기존 프로세스를
      정리한다). 같은 `AGENT_CWD`를 공유하는 인스턴스를 동시에 띄우면 서로의 **살아있는**
      세션 디렉토리를 지우게 되므로, 그런 구성에서는 `DEEPASSIST_AGENT_CWD`를 분리할 것.
    """
    root = config.AGENT_CWD
    if not os.path.isdir(root):
        return 0
    me = os.getpid()
    removed, failed, in_use = 0, 0, 0
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if not _SESSION_DIR_NAME.match(name) or not os.path.isdir(path):
            continue                      # 세션 디렉토리 형식이 아니면 손대지 않는다
        # 다른 DeepAssist 인스턴스가 **지금 쓰고 있는** 세션이면 절대 건드리지 않는다.
        # (표식이 없으면 구버전/기록 실패의 잔여물로 보고 정리한다.)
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


class Session:
    def __init__(self, bridge: AsyncBridge):
        self.bridge = bridge
        self.id = uuid.uuid4().hex        # 연결 단위 고유 id — SDK cwd 세션별 격리에 사용(L-3)
        self.workspace: str = ""
        self.os: str = ""                          # 클라이언트 OS (user_message.os)
        self.workspace_meta: dict = {}
        self.provider_config: dict = {}
        # UI 첨부 컨텍스트 (user_message마다 갱신).
        self.attached_paths: list[str] = []        # 클라 절대경로 (위임 도구로 열람)
        self.attached_snippets: list[dict] = []    # {file,start_line,end_line,text}
        # Agent SDK 세션 연속성 (다음 턴 resume). init/result에서 채움.
        self.sdk_session_id: str | None = None
        # 이번 실행에서 위임 도구가 보고한 부수효과.
        self.modified_files: set[str] = set()
        self.diffs: dict[str, str] = {}
        # 이번 턴에 살아있는 서브에이전트(Agent 도구) — {agent_tool_use_id: {name, start, tools}}.
        # orchestrator._translate가 Agent ToolUseBlock(시작)↔ToolResult(종료)로 채우고,
        # run()이 턴 종료 시 남은 항목을 flush해 UI 라이브 타이머가 좀비로 남지 않게 한다.
        self.active_agents: dict[str, dict] = {}
        # 이번 턴의 종료 통지(agent_complete)를 이미 보냈는가. UI는 이 프레임을 받아야만
        # 입력창을 되살리므로 **모든 종료 경로에서 정확히 1회** 보내야 한다(중지·오류 포함).
        # orchestrator.finish_turn()이 이 플래그로 멱등성을 보장한다.
        self.turn_done: bool = False

    async def send(self, msg_type: str, payload: dict) -> None:
        await self.bridge.send(msg_type, payload)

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

        # 명시값이 없으면 경로 형식으로 추론 (워크스페이스 + 첨부 경로).
        for p in [self.workspace, *(self.attached_paths or [])]:
            if not p:
                continue
            if _WIN_DRIVE.match(p) or p.startswith("\\\\"):   # 드라이브레터 / UNC
                return "windows"
            if p.startswith("/"):                              # POSIX 절대경로
                return "linux"
            if "\\" in p and "/" not in p:                     # 백슬래시만 → Windows
                return "windows"
        return "unknown"

    def begin_turn(self) -> None:
        self.modified_files.clear()
        self.diffs.clear()
        self.active_agents.clear()
        self.turn_done = False

    def reset(self) -> None:
        self.sdk_session_id = None
        self.begin_turn()

    # ── 세션 리소스 ──
    @property
    def agent_cwd(self) -> str:
        """이 세션의 SDK 작업 디렉토리 경로(SSOT).

        orchestrator가 `_build_options`에서 만들고, 연결 종료 시 `release()`가 지운다.
        실제 파일 작업은 클라에 위임되므로 여기 남는 건 SDK의 세션/임시 파일뿐이다.
        """
        return os.path.join(config.AGENT_CWD, self.id)

    def ensure_agent_cwd(self) -> str:
        """세션 작업 디렉토리를 만들고 **소유자 표식**을 남긴다. 경로를 반환.

        표식이 있어야 다른 인스턴스의 기동 정리가 이 세션을 살아있는 것으로 알아보고
        건드리지 않는다(`prune_agent_cwd`).
        """
        cwd = self.agent_cwd
        os.makedirs(cwd, exist_ok=True)
        _write_owner(cwd)
        return cwd

    def release(self) -> None:
        """세션 리소스 회수 — 연결이 끝날 때 1회.

        세션 작업 디렉토리는 **연결마다 새 uuid**로 만들어지므로, 지우지 않으면
        재연결할 때마다 `AGENT_CWD` 아래에 디렉토리가 영구 누적된다.
        ⚠ SDK 서브프로세스가 완전히 종료된 뒤에 부를 것(handler가 실행 태스크를 회수한 후).
        """
        cwd = self.agent_cwd
        if not os.path.isdir(cwd):
            return
        try:
            shutil.rmtree(cwd)
            logger.info("세션 작업 디렉토리 회수: %s", cwd)
        except OSError as e:
            # 회수 실패는 치명적이지 않다(다음 기동에서 남을 뿐) — 원인만 남긴다.
            logger.warning("세션 작업 디렉토리 회수 실패: %s (%s)", cwd, e)
