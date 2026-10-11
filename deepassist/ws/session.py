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

from .. import config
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
        # 연결 단위 고유 id. **UI 진행 표시의 call_id 네임스페이스**다 —
        # `open_tool_call` 주석 참조. (예전엔 SDK cwd를 세션별로 쪼개는 데 썼으나
        # 그 전제가 틀린 것이 확인돼 폐기됐다 — `agent_cwd` [L-3] 참조.)
        self.id = uuid.uuid4().hex
        # 운영자 기본 스킬 카탈로그(skills.SkillCatalog) — handler가 app.state의 것을 넣는다(연결 단위 복사 아님).
        # None이면 스킬 기능이 없는 것으로 본다(테스트·구 경로).
        self.skill_catalog = None
        # 내 스킬(ws/skills_sync.UserSkills) — 서버가 내 스킬을 받을 때만 handler가 만든다. None = 내 스킬 없음.
        self.user_skills = None
        self.workspace: str = ""
        self.os: str = ""                          # 클라이언트 OS (user_message.os)
        self.workspace_meta: dict = {}
        # 접속 사용자 신원 — WS 업그레이드 헤더에서 읽은 {emp_no, name, dept, status}.
        # ⚠ **관측용 라벨이지 인증이 아니다.** 클라가 만들어 보내는 값이므로 인가 판단에 쓰지
        #   말 것(`docs/design/auth-and-analytics.md` §2.2(e)). 지금 용도는 접속 로그 한 줄이고,
        #   나중에 감사 로그(`bridge.request`)·per-user 동시실행 제한이 이 축을 쓴다.
        # ⚠ 연결 수명 동안 불변이다 — 헤더는 소켓을 열 때 한 번 정해진다. `reset()`에서
        #   비우지 않는다(세션 초기화는 대화를 지우는 것이지 접속자가 바뀌는 것이 아니다).
        self.identity: dict = {}
        self.provider_config: dict = {}
        # UI 첨부 컨텍스트 (user_message마다 갱신).
        self.attached_paths: list[str] = []        # 클라 절대경로 (위임 도구로 열람)
        self.attached_snippets: list[dict] = []    # {file,start_line,end_line,text}
        # Agent SDK 세션 연속성 (다음 턴 resume). init/result에서 채움.
        self.sdk_session_id: str | None = None
        # 이 연결에서 본 SDK 세션 id 전부 — 연결 종료 시 트랜스크립트 회수 대상(release).
        self.sdk_session_ids: set[str] = set()
        # 세션 기록을 클라 PC로 복제한다(docs/design/client-owned-transcript.html Phase 1).
        # 노브가 꺼져 있거나 클라가 지원을 알리지 않으면 아무것도 하지 않는다.
        self.client_turn: int | None = None
        self.transcript_sync = TranscriptSync(self)
        # 실행 중인 턴의 추가 지시 채널(steer.SteerChannel) — **참조일 뿐**이다. 소유자는 실행 태스크이고(설계 D10)
        # handler가 run_task와 함께 만들어 넣고 완료 콜백이 **자기 것일 때만** 비운다. `begin_turn`·`reset`은 건드리지
        # 않는다 — 턴 상태로 두면 중지된 턴이 정리되는 동안 시작된 다음 턴이 덮어쓴다(UserSkills.pin과 같은 이유).
        self.active_steer = None
        # 세션 id 소유 등록부(프로세스 단위, handler가 넣는다). 없으면(테스트) claim하지 않는다.
        self.registry = None
        # 복원(Phase 2): 진행 중인 임시 파일 · 복원한 기록이 중단된 턴을 포함하는가(첫 턴에 안내 1회).
        self.restored_interrupted: bool = False
        # 이번 턴에 본 id만(begin_turn에서 초기화). 트랜스크립트 폴백 회수는 **이번 턴 것만**
        # 대상으로 삼아야 한다 — 연결 전체(sdk_session_ids)를 쓰면 지난 턴의 서브에이전트
        # 산출물이 이번 답변에 섞여 들어온다.
        self.turn_sdk_session_ids: set[str] = set()
        # 서브에이전트 컨텍스트(parent_tool_use_id 보유)에서 관측된 id. **resume 대상 금지**이며,
        # "서브에이전트 세션이 몇 개 있었나"를 턴 요약에서 관측하기 위한 진단값이기도 하다.
        self.subagent_sdk_session_ids: set[str] = set()
        # 터미널 이후 서브에이전트 id가 resume 대상을 덮어쓰지 않게 하는 잠금(턴마다 해제).
        self._sid_locked: bool = False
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
        # ── 턴 활동 계수 (진단 전용) ──
        # "모델이 예고만 하고 끝났다"는 신고가 반복되는데, 서버 로그로는 **모델이 실제로 무엇을
        # 했는지** 알 수 없었다(도구를 썼는지, 서브에이전트가 실패했는지). 턴 종료 요약 한 줄로
        # 원인을 가르기 위한 카운터다 — finish_turn()이 읽는다.
        self.turn_tool_calls: int = 0                 # 위임 도구 왕복 완료 수
        self.turn_agents: dict[str, int] = {}         # 서브에이전트 종료 상태별 수
        # 모델이 서브에이전트 산출물을 회수(TaskOutput 등)한 횟수. 0이면 "띄우고 안 읽었다"는
        # 뜻이고, 그 상태로 턴이 끝나면 작업이 버려진다 — 종료 게이트와 요약 경고의 근거.
        self.turn_harvests: int = 0                   # 실제 산출물 읽기(TaskOutput/TaskGet)
        self.turn_polls: int = 0                      # 상태 조회만(TaskList) — 회수가 아니다
        self.turn_agents_spawned: int = 0             # 이번 턴에 스폰한 서브에이전트 수
        # 메인 세션 tool_use id → 도구명. 도구 실패(ToolResultBlock.is_error)에는 이름이 실려
        # 오지 않아, 지금까지 "무엇이 실패했는지" 없이 본문만 남았다. 특히 **회수 도구
        # (TaskOutput 등)가 승인 누락으로 거부되는 경우**를 이 매핑 없이는 가릴 수 없다.
        # 상한은 orchestrator._TURN_TOOL_USE_CAP (무한 증가 방지).
        self.turn_tool_uses: dict[str, str] = {}
        # 그중 **실패한**(ToolResultBlock.is_error) 메인 세션 도구의 tool_use id.
        # 실패한 도구 시도를 활동으로 세면 "도구가 전부 실패해서 포기한 턴"이 정상 턴으로
        # 위장한다 — turn_summary.log_turn_summary의 barren 판정이 이 집합을 빼고 세고,
        # 경고 문구가 실패한 도구명을 지목하는 근거로도 쓴다.
        self.turn_failed_tool_ids: set[str] = set()
        # 이번 턴에 **없는 경로**로 실패한 횟수 — {정규화된 경로: 실패 수}.
        # 실측(2026-08-07): 사용자 PC에 존재하지 않는 프로젝트 경로로 read→bash→bash…를
        # 4회 연속 시도하며 턴을 태웠다. 서버는 실패를 그대로 돌려줄 뿐 "이 경로가 없다"는
        # 사실을 알려주지 않아 모델이 같은 경로를 계속 두드렸다. 반복을 세어
        # tools/delegated._track_missing_path가 결과에 안내를 붙인다(턴 단위 초기화).
        self.turn_failed_paths: dict[str, int] = {}
        # 이번 턴의 **같은 검색(grep/glob) 반복** 수 — {도구+인자 키: 호출 수} — 와 **결과 없는
        # 검색의 연속** 수. 실사용 신고(2026-10-05): 모델이 grep을 패턴만 바꾸며 거듭 부르다 턴이
        # 중단됐는데 서버는 이를 볼 장치가 없었다(0건도 success라 아무 안내가 없었다).
        # tools/delegated._track_search_repeat가 세고 임계부터 결과에 안내를 붙인다. write/edit/bash
        # 뒤에는 비운다(워크스페이스가 바뀌면 같은 검색도 반복이 아니다). 턴 단위 초기화.
        self.turn_repeat_calls: dict[str, int] = {}
        self.turn_empty_searches: int = 0
        # 이 연결에서 한 번이라도 버린 미선언 도구 인자 — {"grep.-i", …}. 같은 것은 세션당 한 번만
        # WARNING으로 남기기 위한 기억이라 **턴이 바뀌어도 비우지 않는다**(`_drop_unknown_args`).
        self.seen_unknown_args: set[str] = set()
        # ── 진행 표시(설계안 progress-streaming.html Phase 1) ──
        # 실행 중인 위임 도구 — {call_id: {"tool": 도구명, "start": monotonic}}.
        # `tool_call_start`를 보낸 뒤 완료 이벤트를 보낼 때까지 남는다. 턴이 끝날 때
        # 남아 있으면 **고아 pending**(UI에 영원히 도는 카드)이므로 finish_turn이 마감한다.
        self.open_tool_calls: dict[str, dict] = {}
        # call_id 일련번호. **턴 경계에서 초기화하지 않는다** — 지각 결과(absorb_late_result)가
        # 다음 턴에 도착할 수 있어, 번호를 재사용하면 남의 카드를 갱신한다.
        # (연결 경계에서는 어차피 세션이 새로 만들어지므로, 유일성은 `self.id`가 책임진다.)
        self._tool_call_seq: int = 0
        # agent_text 블록 식별자 발급기(턴 단위). 클라가 세그먼트를 **덮어쓰지 않고 이어붙이는**
        # 근거이며, 토큰 델타를 켜면 같은 id의 연속 델타를 한 세그먼트로 모으는 키가 된다.
        self._text_block_seq: int = 0
        # `agent_text` 발송기(세그먼트 식별·채널 분리·델타 병합). 턴 단위 상태를 들고 있어
        # begin_turn에서 새로 만든다 — 이전 턴의 분리기 상태가 새 턴에 새면 안 된다.
        self.text = AgentTextEmitter(self)
        # 이번 턴에 **분류하지 못한** SDK 블록/메시지 타입(중복 로그 억제용, 설계안 D7).
        # 착수 전 스파이크 대신 이 로그로 관측한다 — ThinkingBlock 수신 여부가 여기서 드러난다.
        self.turn_seen_unclassified: set[str] = set()
        # 이번 턴에 CLI `init`의 스킬 목록을 이미 남겼는가(orchestrator `_log_cli_skills`). init은 완료 알림마다
        # 다시 오므로 턴당 한 번만 남긴다 — 서브에이전트가 섞여도 "이 턴에 CLI가 무엇을 로드했나"는 하나다.
        self.turn_logged_cli_skills = False
        # 이 턴의 스킬(원문 id)과, 검증을 통과했을 때 CLI에 넘길 플러그인 경로(skills-ui.html D2).
        # turn_skill은 메시지마다(update_from_user_message), turn_skill_plugin은 턴마다(begin_turn) 정한다.
        self.turn_skill: str | None = None
        self.turn_skill_plugin: str | None = None
        # 서버가 스트림에서 건져낸 서브에이전트 산출물 본문(모델 회수와 무관하게 담는다).
        # 자연 완료한 서브에이전트의 Agent ToolResult 본문이 여기 쌓인다 — 예전엔 이 본문을
        # 로깅만 하고 **버렸다**. 모델이 회수했으면(turn_harvests>0) orchestrator가 무시한다.
        self.collected_outputs: list[str] = []
        # ── 백그라운드 서브에이전트 완료 알림 관측(subagent.note_task_* / orchestrator 종료 게이트) ──
        # 이번 턴에 받은 완료 알림(task_notification) 수. 현행 CLI에서 모델의 "회수"는 TaskOutput이
        # 아니라 이 알림에 깨어나 후속 답변을 쓰는 것이다 — turn_harvests와 함께 요약에 쓴다.
        self.turn_notifications: int = 0
        # 마지막 완료 알림 / 마지막 메인 ResultMessage 시각(monotonic). 뒤 것이 앞 것보다 늦으면
        # 모델이 알림을 본 뒤 답을 다시 썼다는 뜻이라 서버 수집분을 덧붙이지 않는다(중복 방지).
        self.last_notification_at: float = 0.0
        self.last_result_at: float = 0.0
        # `background_tasks_changed`가 마지막으로 알려준 살아있는 task_id 집합. None이면 아직
        # 그 이벤트를 못 봤다(옛 CLI) — 그때는 대조를 하지 않는다.
        self.bg_live_tasks: set[str] | None = None
        # 이번 턴에 메인 세션 AssistantMessage를 하나라도 봤는가. resume 프리앰블의 빈 ResultMessage
        # (num_turns=0 — 지난 세션의 미완 에이전트 통지 직후 CLI가 먼저 내놓는다, 실측 2026-09-16)를
        # 모델의 답변으로 오인해 턴을 0자 응답으로 끝내지 않기 위한 근거.
        self.turn_saw_assistant: bool = False
        # 이번 턴이 시작된 **벽시계** 시각(time.time). 트랜스크립트 폴백이 "이번 턴에 갱신된
        # 파일"만 회수 대상으로 삼는 데 쓴다 — monotonic이 아니라 time인 이유는 파일 mtime과
        # 비교해야 하기 때문. 지난 턴 산출물이 이번 답변에 섞이는 것을 막는 경계선이다.
        self.turn_started_at: float = time.time()
        # CLI 서브프로세스 stderr의 **마지막 N줄**(턴 단위). SDK `stderr` 콜백이 채운다.
        # 스트림이 끊긴 턴(§SDK stdout 프레임 상한)에서 CLI측 단서는 이것뿐이다 — 예전엔
        # 콜백을 걸지 않아 stderr가 통째로 버려졌고, 서버 로그에는 예외 한 줄만 남았다.
        # ⚠ 연결 단위 상태다(모듈 전역 금지). deque(maxlen)이라 무한 증가하지 않는다.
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
            return False                  # 폭주 방어 — 턴 하나가 로그를 채우지 않게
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
        # 클라가 대화 안에서 매기는 턴 번호(세션 기록 동기화 설계 §06). 해석하지 않고 그 턴의
        # commit에 되돌려 줄 뿐이다. 없으면(구버전·기능 꺼짐) None.
        ct = payload.get("client_turn")
        self.client_turn = ct if isinstance(ct, int) and not isinstance(ct, bool) and ct >= 0 else None
        # 이 메시지가 고른 스킬 id(skills-ui.html §08 — 클라는 값이 있을 때만 싣는다). **매 메시지 덮어쓴다** —
        # 자동 이어가기·다음 메시지에 앞 스킬이 남지 않는다. 검증은 run()이 한다(형식이 어긋나면 거절,
        # 조용히 일반 턴으로 돌리지 않는다 — D14). 여기서는 원문만 받아 둔다.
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
        # 새 턴에서는 resume 대상을 다시 잡을 수 있게 잠금을 푼다 — 직전 턴 id로 resume한 뒤
        # SDK가 새 id를 주면 그것이 이번 턴의 대상이 된다.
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
        self.collected_outputs = []
        self.turn_notifications = 0
        self.last_notification_at = 0.0
        self.last_result_at = 0.0
        self.bg_live_tasks = None
        self.turn_saw_assistant = False
        # ⚠ open_tool_calls는 **여기서 비우지 않는다** — 비우면 이전 턴의 pending이 마감되지
        #   않은 채 추적에서만 사라져 UI 카드가 영원히 돈다. 마감은 finish_turn이 담당한다.
        self._text_block_seq = 0
        self.text = AgentTextEmitter(self)
        self.turn_seen_unclassified = set()
        self.turn_logged_cli_skills = False
        # 플러그인은 run()이 검증을 통과시킨 그 턴에만 싣는다 — 이전 턴의 값이 남으면 스킬 없는 턴에 plugins가 실린다.
        self.turn_skill_plugin = None
        # 이번 턴의 CLI stderr만 남긴다 — 지난 턴의 잡음이 이번 진단에 섞이면 오진한다.
        self.cli_stderr.clear()

    def reset(self) -> None:
        self.sdk_session_id = None
        self.restored_interrupted = False
        # sdk_session_ids는 일부러 비우지 않는다 — 리셋 이전 턴이 남긴 트랜스크립트도
        # 연결 종료 시 함께 회수해야 한다.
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
        self.sdk_session_ids.add(sid)          # 회수 대상: 전부
        self.turn_sdk_session_ids.add(sid)     # 폴백 회수 대상: 이번 턴 것만
        if not resume_candidate:
            self.subagent_sdk_session_ids.add(sid)
            if first:
                # 예전엔 서브에이전트 id가 **어디에도 기록되지 않아** 트랜스크립트가 서버에
                # 무기한 남고(회수 누락) 산출물 폴백도 읽을 파일을 찾지 못했다. 관측을 남긴다.
                logger.info("서브에이전트 SDK 세션 id 기록: %s (resume 대상 아님)", sid)
            return
        if self._sid_locked:
            if sid != self.sdk_session_id:
                logger.debug("터미널 이후 다른 세션 id 관측(%s) — resume 대상은 %s 유지",
                             sid, self.sdk_session_id)
            return
        self.sdk_session_id = sid
        # resume 주인을 등록부에 적는다 — 다른 연결이 같은 id를 복원하려 하면 이 연결을 퇴거한다.
        # 서브에이전트 id(위에서 return)는 claim하지 않는다(설계 §18 R1).
        if self.registry is not None:
            self.registry.claim(sid, self.id)

    def lock_sdk_session(self) -> None:
        """터미널 ResultMessage를 본 시점에 호출 — 이후 id 갱신을 막는다."""
        self._sid_locked = True

    def _restore_parts(self) -> list[str]:
        if not config.CLAUDE_CONFIG_DIR or not os.path.isabs(config.CLAUDE_CONFIG_DIR):
            return []
        # self.id는 uuid4().hex(32자 hex) — glob 메타문자가 없다.
        return glob.glob(os.path.join(config.CLAUDE_CONFIG_DIR, "projects", "*", f".restore-{self.id}.part"))

    def transcript_paths(self, sids: set[str] | None = None) -> list[str]:
        """이 세션이 서버에 남긴 대화 트랜스크립트 경로들(`sids` 미지정 시 본 것 전부).

        cwd 슬러그를 재구성하지 않고 **세션 id(uuid)로 찾는다** — 슬러그 규칙은 Claude Code
        내부 구현(§11 미검증)이라 바뀌면 조용히 빗나가지만, 세션 id는 전역 유일해 안전하다.

        ⚠ 블로킹 IO(glob)다. 요청 처리 경로에서 부를 땐 `asyncio.to_thread`로 감쌀 것 —
          단일 이벤트 루프에 여러 사용자 세션이 함께 타고 있다(루트 CLAUDE.md 서버 불변식).
        """
        if not config.CLAUDE_CONFIG_DIR or not os.path.isabs(config.CLAUDE_CONFIG_DIR):
            # 상대경로면 서버 프로세스 cwd 기준으로 해석되어 엉뚱한 파일을 지울 수 있다.
            logger.warning("CLAUDE_CONFIG_DIR가 절대경로가 아님 — 트랜스크립트 회수 생략: %r",
                           config.CLAUDE_CONFIG_DIR)
            return []
        root = os.path.join(config.CLAUDE_CONFIG_DIR, "projects")
        found: list[str] = []
        for sid in (self.sdk_session_ids if sids is None else sids):
            # ⚠ sid는 SDK가 준 외부 문자열이다. glob 메타문자(*, ?, [])가 섞이면 **삭제**가
            #   의도치 않게 번진다(예: sid="*" → 모든 세션 기록 삭제). 반드시 escape.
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
                # 형식이 다르면 우리가 아는 그 디렉토리가 아니다 — 조용히 넘기지 않고 남긴다.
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
          아직 기록 중인 트랜스크립트/스풀을 지우면 그쪽에서 오류가 난다.
        """
        # 다른 연결이 claim한 세션 id는 건너뛴다 — 그 연결이 복원한 작업 사본이다(설계 §07, D6).
        # 소유자가 없는 id(서브에이전트)는 종전대로 지운다(§18 R1 — "자기 것만"이 아니라 "남의 것만 빼고").
        mine = {s for s in self.sdk_session_ids
                if self.registry is None or not self.registry.owned_by_other(s, self.id)}
        # 이 연결의 복원 임시 파일 — 이름이 연결 id로 정해져 있어 **찾아서** 지운다. 복원 단계가 취소돼
        # 경로를 기록하지 못했어도(스레드에서 막 만든 경우) 남지 않는다.
        for part in self._restore_parts():
            try:
                os.remove(part)
            except FileNotFoundError:
                pass
            except OSError as e:
                logger.warning("복원 임시 파일 회수 실패: %s (%s)", part, e)
        removed = 0
        for path in self.transcript_paths(mine):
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
