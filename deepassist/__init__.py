"""DeepAssist — VSCode UI 기반 AI 코딩 에이전트 오케스트레이터.

Claude Agent SDK를 core agent로 감싸고, 워크스페이스 도구를 WebSocket으로
클라이언트(VSCode 확장)에 위임한다. 설계: docs/design/architecture.md
"""

# 제품 버전 — 릴리스 태그(`vX.Y.Z`)·클라 vsix와 **같은 번호로 맞춘다**.
# ⚠ 이 값은 `/api/health`의 `version`으로 그대로 나간다. 어긋나 있으면(예전에 `0.1.0`으로
#   멈춰 있었다) 사용자가 붙어 있는 서버가 어느 릴리스인지 health로 확인할 수 없다.
__version__ = "1.0.31"
