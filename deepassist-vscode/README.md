# DeepAssist

**Claude Agent SDK 기반 AI 코딩 에이전트/오케스트레이터의 VSCode 클라이언트.**

DeepAssist 서버에 WebSocket으로 연결해, 서버의 에이전트가 요청하는 파일·셸 도구를
**내 PC(워크스페이스)에서 직접 실행**하고 결과만 서버로 돌려줍니다. 서버는 사용자 파일을
직접 만지지 않으며, 실행은 항상 이 확장이 담당합니다(Windows/Linux 모두 지원).

## 주요 기능

- **에이전트/채팅 모드** — 자율 작업 수행 또는 도구 없는 단순 대화
- **위임 도구 실행** — read/write/edit/glob/grep/bash를 내 OS의 native 환경에서 실행
- **실행 중 에이전트 라이브 패널** — SDK가 스폰한 병렬 서브에이전트를 이름·경과초와 함께
  실시간 표시(종료되면 자동 제거)
- **진행 상태·도구 타임라인·수정 파일 diff**(되돌리기 포함) 시각화
- **설정 패널** — LLM 프로바이더(vLLM/OpenAI)·모델·엔드포인트 선택 및 연결 테스트

## 사용법

1. DeepAssist 서버를 기동합니다(기본 포트 8000).
2. VSCode 설정 `gtas.serverUrl`을 `ws://<서버-IP>:8000`으로 지정합니다(localhost 아님 —
   서버는 다른 머신일 수 있습니다).
3. 활동 표시줄의 DeepAssist 아이콘에서 Chat 뷰를 열고 작업을 요청합니다.

> 설치/업데이트 후 webview 캐시로 인해 **Reload Window**가 필요할 수 있습니다.

## 개발자

- **kdkim** — 문의: [kidong.kim1@sk.com](mailto:kidong.kim1@sk.com)
