"""Session — 연결 1개의 상태.

브리지(위임 왕복), 워크스페이스 메타, Agent SDK 세션 연속성(resume용
session_id), 그리고 이번 턴의 수정 파일/diff 누적을 보관한다.
"""

from __future__ import annotations

import logging
import re
import uuid

from ..protocol import MessageType as MT
from .bridge import AsyncBridge

logger = logging.getLogger(__name__)

# Windows 드라이브레터 경로 (C:\ , D:/ 등)
_WIN_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")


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
