# 트러블슈팅 로그 (도메인별 누적)

프로젝트에서 만난 문제와 그 **원인·해결·교훈**을 **도메인별로 누적**한다. `CLAUDE.md`를 분할한
기준 — 즉 [`docs/module-map.md`](../../docs/module-map.md)의 **6개 논리 도메인** — 을 그대로 따른다.
문제가 난 코드가 속한 도메인 파일에 기록해 두면, 그 도메인을 작업하는 세션이 시작할 때 바로
참조할 수 있다(폴더 `CLAUDE.md` + 이 파일).

## 도메인 파일

| 파일 | 도메인 | 코드 경로 (owner) |
|---|---|---|
| [ws-transport.md](ws-transport.md) | ws-transport | `deepassist/ws/` |
| [orchestration.md](orchestration.md) | orchestration | `deepassist/orchestrator.py` · `prompts.py` 외(전체 목록은 module-map) |
| [tools.md](tools.md) | tools | `deepassist/tools/` |
| [rag.md](rag.md) | rag | `rag/` |
| [vscode-client.md](vscode-client.md) | vscode-client | `deepassist-vscode/` |
| [core-infra.md](core-infra.md) ⚑ | core/infra (공유 계약층) | `config.py` · `protocol.py` · `llm/` · `main.py` · `client_dist.py` · `serverload.py` · `__init__.py` |

⚑ core/infra 이슈는 대개 여러 도메인에 파급된다 — 루트 [`CLAUDE.md`](../../CLAUDE.md) "변경 시
확산" 표와 함께 본다.

## 어느 파일에 쓰나

문제가 발생/수정된 **코드 파일의 경로**로 도메인을 고른다(위 표). 한 이슈가 여러 도메인을 건드리면
**주 도메인 1곳에 본문**을 쓰고, 나머지 도메인 파일엔 한 줄 교차 링크만 남긴다(중복 방지).

## 엔트리 양식

각 도메인 파일은 상단에 **이슈 목차 표**, 그 아래에 **본문 엔트리**(최신이 위)를 둔다. 새 이슈는
표에 행을 추가하고 아래 양식으로 본문을 붙인다:

~~~markdown
## <제목>
- **날짜** YYYY-MM-DD · **기준 커밋** `xxxxxxx` · **상세 보고서** `docs/rev_history/<파일>`

### 증상
### 원인
### 해결
### 교훈 (재발 방지)
~~~

- 여기는 "무슨 문제를 어떻게 고쳤나 + 교훈"만 **요약**한다. 상세 변경 보고서는 `docs/rev_history/`,
  발생 배경/구조는 `memory/onboarding.html`을 참조로 링크한다.
- 재현 절차·로그 스니펫은 짧게. 코드 식별자는 영어, 설명은 한국어(프로젝트 컨벤션).
- "교훈"에는 **다음에 같은 함정을 피하는 규칙**을 한두 줄로 남긴다 — 이 로그의 존재 이유다.
- ⚠ 목차 앵커는 **GitHub 슬러그 규칙**을 따른다: 구두점 제거 · 공백 하나당 하이픈 하나
  (`—`가 지워지면 **하이픈이 둘**) · **언더스코어는 유지**(`agent_complete`).
  손으로 계산하지 말고 `python -m pytest tests/test_doc_anchors.py`로 확인할 것.
