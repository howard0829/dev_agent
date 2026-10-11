"""연결 하나의 내 스킬 — 세션 사본 · 동기화 태스크 · 버전 고정(설계 skills-ui.html D7 · §09).

클라가 `skills_sync {seq, skills}`로 PC 폴더의 SKILL.md **전체 집합**을 보내면, 이 객체가 그 집합을 검사해
`<SESSION_SKILLS_ROOT>/<연결 id>/v<n>/`에 새 버전으로 쓰고(`skills.materialize` — 집합 단위로 원자적), 최신 버전을
가리키게 바꾼 뒤 옛 버전을 지우고, `skills_sync_result`로 합친 카탈로그와 거부 사유를 돌려준다.

- **연결 단위다**(`Session`이 소유) — 세션 간 공유가 없다. 디렉토리 키는 연결 id(`Session.id`)라 퇴거(4409)·복원
  소유(SDK 세션 id 기준)와 엮이지 않는다.
- 수신 루프는 기다리지 않는다(`submit`) — 동기화는 이 객체의 태스크 하나가 순서대로 처리하고, 처리 중에 온
  요청은 **최신 하나만** 남긴다(S16 — inline이면 그 접속의 tool_result·heartbeat가 밀린다).
- 턴은 시작할 때 그 순간의 버전을 고정한다(`pin`) — 턴 도중 동기화가 와도 그 턴은 옛 버전으로 끝나고, 회전은
  고정된 버전을 지우지 않는다(V12). 버전 교체와 보존 집합 계산 사이에는 await가 없다.
- ⚠ 이 태스크는 끊김 때 **취소하지 않는다**(S7) — `to_thread`는 취소돼도 스레드가 계속 써서, 회수가 지운 디렉토리가
  되살아난다. handler `finally`가 같은 `asyncio.wait`로 기다린 뒤 `release()`가 회수를 판정한다.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import os

from .. import skills as _skills
from ..protocol import MessageType as MT

logger = logging.getLogger(__name__)


class UserSkills:
    def __init__(self, session_id: str, bridge, catalog: _skills.SkillCatalog):
        self.session_id = session_id
        self.bridge = bridge
        self.catalog = catalog
        self.root: str = catalog.user_root or ""
        self.max_bytes, self.max_count = catalog.user_limits
        self.dir: str | None = None                     # 최신 완성 버전(없으면 아직 동기화 전)
        self.metas: tuple[_skills.SkillMeta, ...] = ()
        # 실행 중·정리 중인 턴이 고정한 버전(경로 → 개수). 중지된 턴이 정리되는 동안 새 턴이 다른 버전을 고정할 수 있다.
        self.pinned: collections.Counter[str] = collections.Counter()
        self.task: asyncio.Task | None = None
        self._pending: dict | None = None
        self._version = 0                               # 서버가 매기는 버전 번호(디렉토리 이름) — 클라 seq는 에코만

    # ── 수신 루프에서 ──

    def submit(self, payload: dict) -> None:
        """동기화 요청을 넘긴다. 처리 중이면 대기 슬롯을 최신 것으로 바꾼다. 기다리지 않는다."""
        self._pending = payload if isinstance(payload, dict) else {}
        if self.task is None or self.task.done():
            self.task = asyncio.get_running_loop().create_task(self._drain())

    # ── 턴(orchestrator)에서 ──

    def has(self, skill_id: str) -> bool:
        return any(m.id == skill_id and m.user_invocable for m in self.metas)

    def pin(self) -> str | None:
        """지금 버전을 이 턴에 고정하고 그 경로를 돌려준다. 동기화 전이면 None.

        고정은 **부른 태스크(= 그 턴의 실행 태스크)가 끝날 때** 풀린다 — 완료 콜백은 정상 종료·예외·취소 어느 경로든
        aclose·산출물 종합까지 실제로 끝난 뒤 한 번 발화한다(세션 기록의 `on_turn_done`과 같은 근거). 중지된 턴이 뒤에서
        정리되는 동안 다음 턴이 시작돼도 각자의 고정이 따로 풀린다(`begin_turn`이 비우는 턴 상태에 두면 덮인다).
        """
        path = self.dir
        if path is None:
            return None
        self.pinned[path] += 1
        task = asyncio.current_task()
        if task is not None:
            task.add_done_callback(lambda _t, p=path: self.unpin(p))
        return path

    def unpin(self, path: str) -> None:
        self.pinned[path] -= 1
        if self.pinned[path] <= 0:
            del self.pinned[path]

    # ── 동기화 태스크 ──

    async def _drain(self) -> None:
        while self._pending is not None and not self.bridge.is_closed:
            payload, self._pending = self._pending, None
            try:
                await self._apply(payload)
            except Exception:  # noqa: BLE001 — handler finally의 회수가 결과를 조용히 버리므로 여기서 남긴다
                logger.exception("내 스킬 동기화 처리 오류 (세션 %s)", self.session_id)

    def _build(self, items, version: int):
        accepted, errors = _skills.validate_sync(items, self.max_bytes, self.max_count)
        return accepted, errors, _skills.materialize(self.root, self.session_id, version, accepted)

    async def _apply(self, payload: dict) -> None:
        seq = payload.get("seq")
        seq = seq if isinstance(seq, int) and not isinstance(seq, bool) else None
        self._version += 1
        try:
            # 검사(수 MB 문자열의 인코딩·정규식)와 쓰기는 모두 루프 밖에서.
            accepted, errors, vdir = await asyncio.to_thread(self._build, payload.get("skills"), self._version)
        except Exception:  # noqa: BLE001 — 디스크 실패: 직전 버전을 그대로 쓰고 실패를 알린다
            logger.warning("내 스킬 세션 사본 쓰기 실패 — 직전 버전 유지 (세션 %s)", self.session_id, exc_info=True)
            if not self.bridge.is_closed:
                await self.bridge.send(MT.SKILLS_SYNC_RESULT, self._result(
                    seq, False, [{"name": "*", "reason": "서버가 내 스킬을 저장하지 못했습니다(서버 로그 참조)."}]))
            return
        if self.bridge.is_closed:
            return                                      # 회수(release)가 세션 디렉토리째 지운다
        # 교체와 보존 집합 계산은 await 없이 — 이 사이에 시작하는 턴은 없고, 이후의 턴은 새 버전을 고정한다.
        self.dir, self.metas = vdir, tuple(m for m, _ in accepted)
        keep = {vdir} | set(self.pinned)
        try:
            await asyncio.to_thread(_skills.rotate, os.path.join(self.root, self.session_id), keep)
        except Exception:  # noqa: BLE001 — 옛 버전이 남을 뿐이다(회수가 지운다). 결과는 보낸다
            logger.warning("내 스킬 옛 버전 정리 실패 (세션 %s)", self.session_id, exc_info=True)
        logger.info("내 스킬 동기화 v%d — 통과 %d · 거부 %d (세션 %s)",
                    self._version, len(accepted), len(errors), self.session_id)
        if not self.bridge.is_closed:
            await self.bridge.send(MT.SKILLS_SYNC_RESULT, self._result(seq, True, errors))

    def _result(self, seq, ok: bool, errors: list[dict]) -> dict:
        merged = [m.wire() for m in self.catalog.snapshot()] + [m.wire() for m in self.metas if m.user_invocable]
        return {"seq": seq, "ok": ok, "skills": merged, "errors": errors}

    # ── 연결 종료(handler finally) ──

    def release(self, settled: bool) -> None:
        """세션 사본을 지운다. 동기화가 안 끝났거나 아직 고정한 턴이 있으면 보류한다(다음 기동 sweep이 치운다).

        ⚠ 동기 IO — 종료 경로의 await는 재취소에 끊길 수 있다(`Session.release()`와 같은 취급, §09).
        """
        if not settled or self.pinned:
            logger.warning("스킬 동기화 정리 미완 — 세션 스킬 디렉토리 회수 보류 (세션 %s · 동기화 %s · 고정 %d)",
                           self.session_id, "완료" if settled else "진행 중", sum(self.pinned.values()))
            return
        try:
            _skills.remove_session(self.root, self.session_id)
        except OSError:
            logger.warning("세션 스킬 디렉토리 회수 실패 (세션 %s)", self.session_id, exc_info=True)
