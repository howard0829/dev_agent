/*
 * 채팅 webview 진입점.
 * - 카드형 앱 스위처
 * - 메시지 렌더링 (마크다운 + 도구 호출 expander)
 * - Progress 패널 갱신
 * - modified_files 카드
 */

(function () {
    'use strict';

    const vscode = acquireVsCodeApi();
    const { ProgressTracker, AgentsTracker } = window.GtasProgress;
    const { render: mdRender, escapeHtml } = window.GtasMarkdown;

    /** 마크다운을 컨테이너에 렌더한다.
     *  ⚠ **마크다운 본문은 반드시 이 함수(또는 템플릿의 `md-body` 클래스)로만 넣는다.**
     *  `theme.css`의 전역 리셋(`* { padding: 0 }`)이 `ul/ol` 들여쓰기를 지우기 때문에,
     *  본문 타이포그래피(목록 들여쓰기·문단 여백·표 테두리·긴 토큰 줄바꿈)는 전부
     *  `styles.css`의 `.md-body` 규칙이 되살린다. 클래스가 빠지면 `list-style-position:
     *  outside` 마커가 패딩 0인 콘텐츠 박스 **왼쪽 바깥**(= 말풍선 밖)에 그려진다.
     *  실제로 v0.1.36에서 본문이 `.message-content` → `.agent-seg`로 옮겨가며 규칙이
     *  적용 대상에서 빠져 불렛·번호가 사이드바 가장자리로 튀어나갔다. */
    function mdInto(el, text) {
        el.classList.add('md-body');
        el.innerHTML = mdRender(text);
        return el;
    }

    const $ = (id) => document.getElementById(id);
    const chatMessages = $('chat-messages');
    // 이 턴이 아직 돌고 있는가. DOM 상태(입력창 disabled)로 유추하지 않는다 — 승인 카드 등
    // 다른 이유로도 disabled가 걸려 "진행 중"을 오판한다.
    let turnRunning = false;
    const progressContainer = $('progress-panel');
    const tracker = new ProgressTracker(progressContainer);
    // 실행 중 서브에이전트 라이브 패널(서버 agent_activity 관측 뷰).
    const agentsTracker = new AgentsTracker($('agents-panel'));

    let apps = [];
    let currentApp = '';
    let currentMode = 'agent'; // 'agent' | 'chat' — vscode.setState로 영속
    let toolCallBuffer = [];
    /** modified_file_diff 메시지로 누적되는 파일별 unified diff.
     *  agent_complete 시 buildModifiedFiles가 이 데이터를 사용해 인라인 diff 렌더.
     *  같은 파일 다회 수정 시 마지막 diff만 보존. clearMessages가 비움. */
    let pendingDiffs = {};
    /** 진행 중인 approval card. request_id → DOM element.
     *  사용자 결정 전송 후 카드를 'resolved' 상태로 잠금. */
    let activeApprovalCards = {};

    /** AskUser — 진행 중인 clarification card. request_id → DOM element.
     *  답변 전송 후 'resolved' 상태로 잠금. clearMessages가 비움. */
    let activeClarificationCards = {};

    // ── 스킬(설계 docs/design/skills-ui.html §07·§10) ──
    // 카탈로그: null = 아직 session_init 없음 또는 **구 서버**(skills 키 부재) · 배열 = 서버가 보낸 목록.
    // ⚠ 내장 스킬(CLI 동봉)은 여기 들어오지 않는다(D14) — 그래도 그리기 직전에 접두로 한 번 더 거른다.
    let skillCatalog = null;
    let userSkillsAccepted = false;      // session_init.config.user_skills (2단계 전까지 false)
    let skillSyncResult = null;          // 이 연결의 내 스킬 동기화 결과(2단계) — session_init마다 비운다
    /** 입력창 앞 칩 — 이 메시지 하나의 명령(D5: 보낼 때 본문과 함께 비운다). */
    let chip = null;
    /** `/` 팝업 상태. suppressed = Esc로 닫은 토큰(같은 토큰에서 다시 열지 않는다). */
    const popup = { open: false, items: [], active: 0, token: '', suppressed: null, tokenEnd: 0 };
    let modeApplied = false;             // 첫 applyMode 전에는 placeholder를 건드리지 않는다(정적 문구 유지)

    // ── 실행 중 추가 지시(설계 docs/design/mid-turn-steering.html §08·§09) ──
    // 서버가 `session_init.config.steer === true`를 광고한 연결에서만 턴 도중 입력창을 열어 둔다. 전달은 서버·CLI 큐가
    // 하고 여기는 보내기 · 칩 상태 · 턴 종료/끊김 마감만 한다. 광고가 없으면(구 서버) 종전대로 잠근다.
    let steerSupported = false;
    let steerLimits = {};                // {max_chars, max_per_turn} — 사전 검사용(값의 SSOT는 서버 config.py)
    let turnSteerCount = 0;              // 이 턴에 보낸 추가 지시 수
    let turnMode = null;                 // 지금 도는 턴을 **보낼 때의** 모드 — 보류분을 다음 메시지로 보낼 때 쓴다
    let steerOrderWarned = false;        // 역행 프레임 경고는 1회

    // 컨텍스트 (extension에서 push, webview는 표시만)
    let attachedPaths = [];
    let attachedSnippets = []; // [{file, start_line, end_line, preview}]

    // 이전 세션의 mode 복원
    const savedState = vscode.getState();
    if (savedState && savedState.mode) {
        currentMode = savedState.mode;
    }

    // ── 리플레이 상태 ──
    // 탭을 닫았다 열면 확장이 기록해 둔 대화를 다시 보낸다(`transcript_replay`). 그 재생은
    // **live와 같은 `dispatch()`·`beginTurn()`을 돈다** — 렌더 경로가 하나라야 두 화면이 같다.
    // 아래 두 값이 가르는 곳만 다르고, 그 목록은 설계 문서 §06의 표가 전부다
    // (docs/design/chat-surface-placement.html). 늘릴 땐 `test/chat-replay.test.js`의 동치
    // 테스트가 그 차이를 덮는지 함께 확인할 것.
    /** null = live · 'history' = 끝난 턴 재생 · 'resume' = 열린 턴 재생(끝나면 live로 잇는다). */
    let replayMode = null;
    /**
     * 재생 중인 항목이 **실제로 도착했던 시각** — 이 화면의 시계로 환산한 값.
     * live에서는 undefined(= 지금).
     *
     * ⚠ 확장이 보내는 것은 시각이 아니라 **나이**(`age`, ms)다. 확장 호스트와 webview는
     *   다른 머신에서 돌 수 있어(Remote-SSH·WSL·컨테이너) 시계를 맞댈 수 없다. 나이를 받아
     *   `Date.now() - age`로 이 화면의 시각을 만든다.
     */
    let replayAt;

    /**
     * 라이브 패널(진행 · 실행 중 에이전트)에 먹이는 호출.
     *
     * 끝난 턴에는 패널이 없으므로 `history`에서는 건너뛴다. `resume`에서는 기록된 시각을
     * 넘겨, 패널이 "지금 시작했다"가 아니라 "그때 시작했다"로 센다.
     */
    function feedPanel(fn) {
        if (replayMode === 'history') return;
        fn(replayAt);
    }

    // ── Extension → Webview 메시지 수신 ──
    window.addEventListener('message', (event) => dispatch(event.data));

    function dispatch(msg) {
        switch (msg.type) {
            case 'session_init':
                handleSessionInit(msg.payload);
                break;
            case 'skills_sync_result':
                handleSkillsSyncResult(msg.payload);
                break;
            case 'transcript_replay':
                handleTranscriptReplay(msg.payload || {});
                break;
            case 'mode_sync':
                // 탭을 다시 열면 모드가 기본값(agent)으로 돌아간다. chat 모드로 쓰던 사용자가
                // 모르는 채 보내면 도구가 실행되므로, 확장이 기억한 모드를 되돌려 준다.
                if (msg.payload && msg.payload.mode) applyMode(msg.payload.mode);
                break;
            case 'connection_state':
                applyConnectionInfo(msg.payload);
                break;
            case 'continue_offer':
                // 이어가기 제안(D14). auto면 여기서 판단해 곧바로 보낸다(아래 handleContinueOffer).
                // 스냅샷으로 다시 연 탭에 오는 것은 언제나 auto가 아니다.
                handleContinueOffer(msg.payload);
                break;
            case 'error':
                // 서버 오류를 **대화에 남긴다.** 예전엔 이 분기가 없어서(extension이 토스트만
                // 띄웠다) 턴이 오류로 끝나면 채팅에 아무 흔적이 없었다 — appendErrorCard 주석 참조.
                appendErrorCard(msg.payload || {});
                break;
            case 'status_update':
                // 서버 정책: ✅/📊로 시작하는 메시지만 UI 라인으로 노출(`ui_visible=true`).
                // 그 외는 ~/.gtas/debug_logs/<session>.jsonl에만 기록되고 UI에서는 숨김.
                // tracker는 활동/phase/turn 메타를 항상 흡수해야 진행 상태 패널이 멈추지 않음.
                if (msg.payload.ui_visible !== false) {
                    appendStatusLine(msg.payload.message);
                }
                feedPanel(() => tracker.onStatus(msg.payload));
                break;
            case 'phase_enter':
                // phase 진입 명시 메시지. 정규식 매칭 의존 없이 정확.
                feedPanel(() => tracker.onPhaseEnter(msg.payload));
                break;
            case 'phase_exit':
                feedPanel(() => tracker.onPhaseExit(msg.payload));
                break;
            case 'progress_update':
                feedPanel(() => tracker.onProgress(msg.payload));
                break;
            case 'tool_call_start':
                // 도구가 **돌기 시작한** 시점. 인자와 함께 pending 카드를 타임라인에 세운다.
                handleToolCallStart(msg.payload);
                break;
            case 'tool_call_update':
                feedPanel((at) => tracker.onToolCall(msg.payload, at));
                // call_id가 있으면 위에서 세운 카드를 제자리에서 갱신한다(신 경로).
                // 없으면 구 경로 — 종전대로 버퍼에 모았다가 agent_complete에서 expander로.
                if (!handleToolCallEnd(msg.payload)) {
                    toolCallBuffer.push(msg.payload);
                }
                break;
            case 'finding_added':
                appendFinding(msg.payload);
                break;
            case 'agent_text':
                handleAgentText(msg.payload);
                // 스트리밍 청크(is_final=false)는 진행 패널 render()를 트리거하지 않음.
                // 과거엔 청크마다(초당 ~10회) onAgentText→render()로 패널 전체 innerHTML이
                // 재생성되어 도구 타임라인이 깜빡였다. 최종(is_final)만 패널 요약 1회 갱신.
                if (msg.payload && msg.payload.is_final) {
                    feedPanel(() => tracker.onAgentText(msg.payload));
                }
                break;
            case 'agent_activity':
                // 서브에이전트 라이프사이클 — 실행 중인 것만 라이브 패널에 표시(종료 시 제거).
                feedPanel((at) => agentsTracker.onActivity(msg.payload, at));
                // 라이브 패널은 끝나면 항목을 지운다. 그러면 "무엇을 시켰고 얼마나 걸렸는지"가
                // 대화에 전혀 남지 않아, 스크롤을 올려도 그 구간이 비어 보였다.
                // 종료 1건당 타임라인에 요약 한 줄을 남긴다.
                if (msg.payload && msg.payload.event === 'end') {
                    appendSubagentSummary(msg.payload);
                }
                break;
            case 'agent_complete':
                handleAgentComplete(msg.payload);
                break;
            case 'steer_status':
                // 추가 지시 칩의 상태 전이(§09). 재생도 같은 경로 — 버퍼가 타임라인 항목으로 든다.
                handleSteerStatus(msg.payload || {});
                break;
            case 'steer_resend':
                // 턴이 끝났다 — 닫힌 창에 와서 거절된 추가 지시를 확장이 모아 "다음 메시지로 보내라"고 한다(§08 경우 C).
                handleSteerResend(msg.payload || {});
                break;
            case 'steer_settled':
                // 종결된 칩을 그 뒤에 어떻게 처리했나 — 확장이 기록한 결과다. live와 재생이 같은 경로(§15 개정 4).
                handleSteerSettled(msg.payload || {});
                break;
            case 'modified_file_diff':
                // 도구 호출 직후 즉시 발송 unified diff. 같은 파일의
                // 마지막 diff만 보존 — agent_complete가 최종 카드 렌더 시 사용.
                pendingDiffs[msg.payload.file_path] = msg.payload.diff;
                break;
            case 'modified_file_reverted':
                // 사용자가 되돌린 파일을 카드에서 시각 갱신.
                // 모든 활성 modified-file-card 중 해당 path를 찾아 reverted 클래스 추가.
                handleModifiedFileReverted(msg.payload || {});
                break;
            case 'modified_file_unreverted':
                // 되돌리기 취소(재적용) 후 카드를 원상 복구 — 반복 토글 지원.
                handleModifiedFileUnreverted(msg.payload || {});
                break;
            case 'approval_request':
                // Plan Mode 승인 요청. Approval Card 렌더.
                handleApprovalRequest(msg.payload);
                break;
            case 'approval_ack':
                // 2.9 fix — extension이 wsClient.send 결과를 ack로 회신.
                // ok=true면 카드 시각 확정, ok=false면 pending 해제 + 재시도 가능 상태로 복원.
                handleApprovalAck(msg.payload || {});
                break;
            case 'approval_resolved':
                // 서버가 승인 게이트를 해소(사용자 클릭 외 timeout 자동승인·오류 폴백 포함).
                // 카드를 닫아 활성 버튼이 좀비로 남지 않게 한다(현상 5).
                handleApprovalResolved(msg.payload || {});
                break;
            case 'clarification_request':
                // AskUser — 구현 중 사용자에게 질문. Clarification Card 렌더.
                handleClarificationRequest(msg.payload);
                break;
            case 'clarification_ack':
                // approval_ack와 동일 — 답변 송신 성공/실패에 따른 카드 상태 갱신.
                handleClarificationAck(msg.payload || {});
                break;
            case 'input_result':
                // VSCode webview sandbox는 window.prompt 미지원 → extension의
                // showInputBox 결과를 이 메시지로 회신. payload.kind로 라우팅.
                handleInputResult(msg.payload || {});
                break;
            case 'focus_input':
                $('prompt-input').focus();
                break;
            case 'app_switched':
                setActiveApp(msg.payload.app);
                break;
            case 'reset_chat':
                clearMessages();
                break;
            case 'context_update':
                attachedPaths = (msg.payload && msg.payload.attached_paths) || [];
                attachedSnippets = (msg.payload && msg.payload.attached_snippets) || [];
                renderContextBar();
                break;
        }
    }

    // ── Transcript 리플레이 ──

    /**
     * 확장이 보낸 대화 사본을 재생한다 — 탭이 새로 열릴 때 **한 번** 온다.
     *
     * 끝난 턴(`history`)은 화면에 남는 것만 그린다. 열린 턴(`open`)은 거기에 더해 "지금 실행
     * 중"이라는 상태까지 되살린다 — 입력 잠금·진행 패널과 그 시작 시각·실행 중인 서브에이전트·
     * 응답을 기다리는 요청. 재생이 끝난 이 webview는 **처음부터 열려 있던 webview와 같은
     * 상태**여야 한다. 그래야 뒤따르는 스트리밍·끊김 처리·턴 종료가 live 코드 그대로 돈다
     * ("중간에 합류했다"는 플래그를 두지 않는 이유다).
     */
    function handleTranscriptReplay(payload) {
        const history = payload.history || [];
        const open = payload.open || null;

        // ⚠ **화면을 비우고 시작한다.** 리플레이는 "지금까지의 전부"다 — 이미 그려진 것 위에
        //   얹으면 같은 대화가 두 번 보인다. 그런 일은 실제로 생긴다: webview의 내용만 다시
        //   로드되면(Reload Webviews · 다른 창으로 옮기기) 같은 webview가 ready를 또 보내고,
        //   그 사이에 live로 도착한 메시지가 리플레이보다 먼저 그려져 있을 수 있다.
        clearMessages();

        const failed = [];
        replayMode = 'history';
        try {
            if (payload.truncated) {
                appendStatusLine('… 이전 대화는 보관 한도를 넘어 생략되었습니다');
            }
            const ctx = { begun: false };
            history.forEach((entry) => replayEntry(entry, ctx, failed));
        } finally {
            replayMode = null;
            replayAt = undefined;
        }

        if (open) {
            replayMode = 'resume';
            // 패널은 항목마다 상태가 바뀐다 — 그때마다 그리지 않고 끝에 한 번 그린다.
            tracker.holdRender();
            try {
                const ctx = { begun: false, startedAt: Date.now() - (open.started_age || 0) };
                (open.entries || []).forEach((entry) => replayEntry(entry, ctx, failed));
            } finally {
                replayMode = null;
                replayAt = undefined;
                tracker.releaseRender();
            }
        }

        // ⚠ 답을 받지 못한 카드는 **맨 끝에 한 번** 닫는다. 끝난 턴의 재생 직후에 닫으면,
        //   사용자가 그 카드에 **나중에** 답한 경우(답은 그 뒤의 항목으로 기록돼 있다)
        //   이미 닫힌 카드라 답이 반영되지 않는다.
        closeUnansweredRequests(open ? new Set(open.pending || []) : null);

        if (failed.length > 0) {
            // 조용히 넘기지 않는다 — 화면에 빠진 것이 있다는 사실은 사용자가 알아야 한다.
            appendStatusLine(`⚠ 대화 일부를 복원하지 못했습니다 (${failed.length}건)`);
        }
        scrollToBottom();
    }

    /**
     * 항목 하나를 재생한다. 실패해도 **다음 항목으로 넘어간다** — live에서는 메시지마다
     * 핸들러가 따로 돌아 하나가 터져도 그 하나만 잃는다. 재생이 한 번의 실패로 멈추면
     * 그 뒤가 전부 사라지고(실행 중 상태 복원 포함), 탭을 열 때마다 되풀이된다.
     */
    function replayEntry(entry, ctx, failed) {
        try {
            replayOne(entry, ctx);
        } catch (e) {
            failed.push(entry);
            console.error('[DeepAssist] 리플레이 항목 복원 실패:', entry && (entry.type || entry.kind), e);
        }
    }

    function replayOne(entry, ctx) {
        replayAt = typeof entry.age === 'number' ? Date.now() - entry.age : undefined;
        switch (entry.kind) {
            case 'user':
                if (entry.steer) {
                    // 실행 중 추가 지시 — 턴을 열지 않는다. 상태는 뒤따르는 steer_status 항목이 다시 적용한다.
                    appendSteerSegment(entry.steer, entry.text, entry.mode, 'sending');
                    break;
                }
                if (replayMode === 'resume' && ctx.begun) {
                    // 같은 턴의 둘째 입력(서버가 busy로 거절한 것) — 턴을 다시 시작하지 않는다.
                    appendUserMessage(entry.text, undefined, entry.skill);
                } else {
                    beginTurn(entry.text, entry.mode,
                        typeof ctx.startedAt === 'number' ? ctx.startedAt : replayAt, !!entry.auto, entry.skill);
                }
                ctx.begun = true;
                break;
            case 'msg':
                dispatch({ type: entry.type, payload: entry.payload || {} });
                break;
            case 'turn_interrupted':
                markTurnInterrupted(entry.reason);
                break;
            case 'request_outcome':
                applyRequestOutcome(entry);
                break;
        }
    }

    /** 사용자가 이미 답한 요청 — 카드를 답한 상태로 마감한다(live의 ack 경로와 같은 표시). */
    function applyRequestOutcome(entry) {
        const out = entry.outcome || {};
        const approval = activeApprovalCards[entry.id];
        if (approval && !approval.classList.contains('resolved')) {
            approval.querySelectorAll('.approval-actions button').forEach((b) => (b.disabled = true));
            _markApprovalResolved(approval, out.decision || 'approve', out.feedback || null);
            return;
        }
        const clar = activeClarificationCards[entry.id];
        if (clar && !clar.classList.contains('resolved')) {
            clar.querySelectorAll('.clarification-actions button').forEach((b) => (b.disabled = true));
            _markClarificationResolved(clar, out.answer || '');
        }
    }

    /**
     * 답을 받지 못한 채 끝난 요청 카드를 닫는다. `pending`에 든 것은 **아직 기다리는 중**이므로
     * 그대로 둔다(열린 턴에서만 있다).
     *
     * ⚠ 버튼만 잠그면 부족하다 — 끝난 턴의 카드가 "N초 뒤 자동 승인"을 계속 약속한다.
     *   `resolved`를 붙여야 카운트다운 tick도 멈춘다(`markTurnInterrupted`와 같은 이유).
     */
    function closeUnansweredRequests(pending) {
        chatMessages.querySelectorAll('.approval-card, .clarification-card').forEach((card) => {
            if (card.classList.contains('resolved')) return;
            if (pending && pending.has(card.dataset.requestId)) return;
            card.classList.add('resolved');
            card.querySelectorAll('.approval-actions button, .clarification-actions button')
                .forEach((btn) => { btn.disabled = true; });
            const cd = card.querySelector('.approval-countdown, .clarification-countdown');
            if (cd) cd.textContent = '⏹ 응답 없이 종료';
        });
    }

    // ── 컨텍스트 바 렌더 ──
    function basename(p) {
        if (!p) return '';
        const norm = p.replace(/\\/g, '/');
        const idx = norm.lastIndexOf('/');
        return idx >= 0 ? norm.slice(idx + 1) || norm : norm;
    }

    function renderContextBar() {
        const bar = $('context-bar');
        const chips = $('context-chips');
        const clearBtn = $('context-clear-btn');
        const hasAttached = attachedPaths.length > 0;
        const hasSnippet = attachedSnippets.length > 0;
        if (!hasAttached && !hasSnippet) {
            bar.hidden = true;
            return;
        }
        bar.hidden = false;
        clearBtn.hidden = !(hasAttached || hasSnippet);

        const parts = [];
        for (const p of attachedPaths) {
            parts.push(
                `<span class="ctx-chip" data-role="attached" data-path="${escapeHtml(p)}" title="${escapeHtml(p)}">
                    <span class="ctx-icon">📎</span>
                    <span class="ctx-name">${escapeHtml(basename(p))}</span>
                    <button class="ctx-chip-btn" data-action="remove" title="제거">×</button>
                </span>`
            );
        }
        for (const s of attachedSnippets) {
            const range = s.start_line === s.end_line
                ? `L${s.start_line}`
                : `L${s.start_line}-${s.end_line}`;
            const title = `선택 영역 — ${s.file}\n줄 ${s.start_line}-${s.end_line}\n\n${s.preview || ''}`;
            parts.push(
                `<span class="ctx-chip ctx-snippet" data-role="snippet"
                    data-file="${escapeHtml(s.file)}"
                    data-start="${s.start_line}" data-end="${s.end_line}"
                    title="${escapeHtml(title)}">
                    <span class="ctx-icon">📋</span>
                    <span class="ctx-name">${escapeHtml(basename(s.file))} ${range}</span>
                    <button class="ctx-chip-btn" data-action="remove" title="제거">×</button>
                </span>`
            );
        }
        chips.innerHTML = parts.join('');

        chips.querySelectorAll('.ctx-chip[data-role="attached"] .ctx-chip-btn').forEach((btn) => {
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                const chip = btn.closest('.ctx-chip');
                const path = chip && chip.dataset.path;
                if (path) {
                    vscode.postMessage({ type: 'remove_attached_path', path });
                }
            });
        });
        chips.querySelectorAll('.ctx-chip[data-role="snippet"] .ctx-chip-btn').forEach((btn) => {
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                const chip = btn.closest('.ctx-chip');
                if (!chip) return;
                vscode.postMessage({
                    type: 'remove_attached_snippet',
                    file: chip.dataset.file,
                    start_line: parseInt(chip.dataset.start, 10),
                    end_line: parseInt(chip.dataset.end, 10),
                });
            });
        });
    }

    $('context-clear-btn').addEventListener('click', () => {
        vscode.postMessage({ type: 'clear_attached_paths' });
    });

    function handleSessionInit(payload) {
        // session_init = 서버가 만든 **새 세션**. 직전 턴이 진행 중이었다면 그 턴은
        // (서버 재시작·재연결로) 회수 불가가 확정이며 agent_complete는 영원히 오지 않는다.
        // 실행 상태를 여기서 풀지 않으면 입력창이 disabled로 잠긴 채 남아, 상태바는
        // "연결됨"인데 쿼리를 보낼 수 없는 상태가 된다(새로고침 외에는 복구 불가였다).
        // 첫 연결에서는 이미 정상 상태라 멱등하게 무해하다.
        restoreIdleState();
        // 턴 도중 재접속·새 세션 — 끊김 통지 없이 올 수 있다. 미종결 추가 지시는 그 턴과 함께 사라졌다(§08).
        closeOpenSteers('disconnected', true);
        // session_init은 서버와 연결된 뒤에만 온다 — 연결됐다는 사실 자체다(D15의 전송 판단).
        // 다시 연 탭의 스냅샷 재생에서는 같은 동기 절차 안에서 곧바로 실제 connection_state가
        // 뒤따라 바로잡는다(chat-controller `_onWebviewReady`의 순서).
        serverConnected = true;
        // 실행 중 추가 지시 — 광고 키가 있을 때만(구 서버는 키가 없다 → 종전대로 잠근다). 상한은 사전 검사용.
        steerSupported = !!(payload && payload.config && payload.config.steer === true);
        steerLimits = (steerSupported && payload.config.steer_limits && typeof payload.config.steer_limits === 'object')
            ? payload.config.steer_limits : {};

        // 새 세션 = 새 카탈로그. 이전 연결의 동기화 결과로 칩을 판정하지 않는다(재접속 직후 잘못 살아나지 않게).
        skillCatalog = payload && Array.isArray(payload.skills) ? payload.skills.filter(isSkillItem) : null;
        userSkillsAccepted = !!(payload && payload.config && payload.config.user_skills === true);
        skillSyncResult = null;
        refreshChipState();

        apps = (payload && payload.apps) || [];
        renderAppSwitcher();
        if (apps.length > 0 && !currentApp) {
            const enabled = apps.find((a) => a.enabled !== false);
            currentApp = (enabled || apps[0]).id;
            setActiveApp(currentApp);
        }
        applyMode(currentMode);
    }

    function applyMode(mode) {
        currentMode = mode;
        document.querySelectorAll('.mode-btn').forEach((el) => {
            el.classList.toggle('active', el.dataset.mode === mode);
        });
        modeApplied = true;
        updatePlaceholder();
        vscode.setState({ ...(vscode.getState() || {}), mode });
        // Chat 모드에서는 앱 카드 비활성화 — apps 로드된 후에만 리렌더
        if (apps.length > 0) renderAppSwitcher();
    }

    document.querySelectorAll('.mode-btn').forEach((el) => {
        el.addEventListener('click', () => {
            const mode = el.dataset.mode;
            closePopup();
            if (mode && mode !== currentMode) {
                applyMode(mode);
                // 확장이 기억해 둔다 — 탭을 닫았다 열면 `mode_sync`로 되돌려 받는다.
                // 사용자가 **고른** 경우에만 알린다(기본값까지 알리면 확장의 기억을 덮는다).
                vscode.postMessage({ type: 'mode_changed', mode });
            }
        });
    });

    // 첫 연결 실패 안내를 세션 당 1회만 표시하기 위한 플래그
    let firstFailureNoticeShown = false;
    // 서버에 연결돼 있는가 — `send()`가 본다(세션 기록 설계 D15). 첫 `connection_state` 전에는 거짓이다.
    let serverConnected = false;
    // 이전 대화 복원 중인가(D15) — 끝날 때까지 `send()`를 막는다. 복원 결과보다 사용자 메시지가 먼저
    // 나가면 서버가 복원을 거절한다(late).
    let restoring = false;

    function applyConnectionInfo(info) {
        const dot = $('status-dot');
        const txt = $('status-text');
        const btn = $('connection-status');
        const connected = !!(info && info.connected);
        // 세션이 맺어진 뒤에만 보낸다 — 소켓이 열린 뒤 session_init까지의 틈은 아직 "연결 중"이다(D15). 구버전
        // 확장 호스트가 이 필드를 싣지 않으면 종전대로 연결됨으로 본다.
        const sessionReady = connected && !(info && info.session_ready === false);
        serverConnected = sessionReady;
        restoring = connected && !!(info && info.restoring);

        // 점 색상 토글
        dot.classList.toggle('connected', connected);
        btn.classList.toggle('connected', connected);

        // 끊김이 확정되면 진행 중 UI를 여기서 마감한다. 기동 직후의 "아직 연결 전"에는
        // turnRunning이 false라 아무 일도 하지 않는다(멱등·무해).
        if (!connected && turnRunning) markTurnInterrupted('서버 연결이 끊겼습니다');

        // 진행 펄스: 자동 재연결이 도는 동안만 (멈추면 펄스도 멈춘다 — 도는 척하지 않는다)
        const rejected = !connected && !!info?.rejected;
        const halted = !connected && !!info?.autoReconnectHalted;
        const isBurst = !connected && (info?.reconnectAttempt || 0) > 0 && !halted && !rejected;
        btn.classList.toggle('attempting', isBurst);

        // 텍스트
        let label;
        let title;
        if (connected && !sessionReady) {
            label = '연결 중…';
            title = '서버와 세션을 맺는 중입니다 — 끝나면 보낼 수 있습니다';
        } else if (connected && restoring) {
            label = '이전 대화 복원 중…';
            title = '재접속해 이전 대화를 복원하는 중입니다 — 끝나면 보낼 수 있습니다';
        } else if (connected) {
            label = '연결됨';
            title = '연결됨';
        } else if (rejected) {
            label = '접속 거부 — 사번 확인 필요 (클릭하여 재시도)';
            title = `서버가 접속을 거절했습니다 — 사번을 확인할 수 없습니다\n확장을 업데이트하거나 사번 계정 PC인지 확인한 뒤 클릭하면 다시 시도\n\n${info.lastError || ''}`;
        } else if (halted) {
            label = '자동 재연결 중단 — 클릭하여 재시도';
            title = `${info.maxAutoAttempts}회 연속 실패해 자동 재연결을 멈췄습니다\n클릭하면 다시 시도\n\n마지막 오류: ${info.lastError || '알 수 없음'}`;
        } else if (isBurst) {
            const n = info.reconnectAttempt;
            const max = info.maxAutoAttempts;
            label = `재연결 시도 중 (${n}/${max})`;
            title = `재연결 시도 중\n클릭하면 즉시 재시도\n\n마지막 오류: ${info.lastError || '알 수 없음'}`;
        } else {
            label = '연결 끊김 — 클릭하여 재시도';
            title = `클릭하면 재시도\n\n마지막 오류: ${info?.lastError || '알 수 없음'}`;
        }
        txt.textContent = label;
        btn.setAttribute('title', title);

        // 첫 연결 실패 1회 안내 (한 번도 성공한 적 없는데 실패가 발생한 경우)
        if (!connected && info && !info.hasEverConnected && info.reconnectAttempt > 0
                && !firstFailureNoticeShown) {
            firstFailureNoticeShown = true;
            appendSystemNotice(
                'DeepAssist 서버에 연결할 수 없습니다.\n서버 주소(Settings)와 서버 실행 여부를 확인하세요. '
                + '자동 재연결은 3회까지만 시도하고, 그 뒤에는 연결 상태 표시를 클릭해 다시 시도하세요.'
            );
        }
    }

    function appendSystemNotice(text) {
        const div = document.createElement('div');
        div.className = 'message status system-notice';
        div.textContent = '💡 ' + text;
        chatMessages.appendChild(div);
        scrollToBottom();
    }

    // 상태 표시줄 클릭 → 수동 재연결
    $('connection-status').addEventListener('click', () => {
        const btn = $('connection-status');
        if (btn.classList.contains('connected')) return;
        vscode.postMessage({ type: 'manual_reconnect' });
    });

    function renderAppSwitcher() {
        const container = $('app-switcher');
        // 앱 카탈로그는 서버가 session_init.apps로 내려줄 때만 존재한다. **DeepAssist 서버는 이
        // 필드를 보내지 않는다**(다중 앱은 전신 g-tas의 개념 — 서버 handler의 session_init은
        // config만 담는다). 즉 이 목록은 항상 비어 있는데, 예전엔 그때 "앱 정보 없음" 안내를
        // 렌더해 **없는 기능의 부재를 헤더에 상시 노출**했다. 보여줄 카드가 없으면 영역 자체를
        // 접는다(빈 그리드가 남기는 레이아웃 gap까지 제거). 서버가 apps를 보내기 시작하면
        // 아래 렌더 경로가 그대로 살아난다 — 기능을 끈 것이 아니라 빈 상태를 안 그리는 것.
        const visible = apps.filter((a) => a.visible !== false);
        container.hidden = visible.length === 0;
        if (container.hidden) {
            container.innerHTML = '';
            return;
        }
        const chatMode = currentMode === 'chat';
        container.innerHTML = visible.map((app) => {
            const disabled = app.enabled === false || chatMode;
            const active = app.id === currentApp;
            const cls = ['app-card', active ? 'active' : '', disabled ? 'disabled' : '']
                .filter(Boolean).join(' ');
            const tooltip = chatMode
                ? '채팅 모드에서는 앱 선택이 적용되지 않습니다'
                : (app.description || '');
            return `
                <div class="${cls}" data-app-id="${escapeHtml(app.id)}" title="${escapeHtml(tooltip)}">
                    <div class="app-card-icon">${escapeHtml(app.icon || '📱')}</div>
                    <div class="app-card-name">${escapeHtml(app.name || app.id)}</div>
                    <div class="app-card-desc">${escapeHtml(app.description || '')}</div>
                </div>
            `;
        }).join('');
        container.querySelectorAll('.app-card').forEach((el) => {
            el.addEventListener('click', () => {
                if (el.classList.contains('disabled')) return;
                const id = el.dataset.appId;
                if (id && id !== currentApp) {
                    currentApp = id;
                    setActiveApp(id);
                    vscode.postMessage({ type: 'switch_app', app: id });
                }
            });
        });
    }

    function setActiveApp(appId) {
        currentApp = appId;
        document.querySelectorAll('.app-card').forEach((el) => {
            el.classList.toggle('active', el.dataset.appId === appId);
        });
    }

    // ── 메시지 렌더링 ──
    function appendUserMessage(text, auto, skill) {
        const div = document.createElement('div');
        div.className = 'message user';
        const content = document.createElement('div');
        content.className = 'message-content';
        const badge = skillBadge(skill);
        if (badge) div.appendChild(badge);   // .message-content의 형제 — mdInto가 덮지 않고 복사·md-body 표면 밖
        if (auto) {
            // 사용자가 쓴 글이 아니다 — 재접속 뒤 확장이 스스로 보낸 이어가기 메시지(D14).
            const badge = document.createElement('div');
            badge.className = 'user-auto-badge';
            badge.textContent = '자동 이어가기';
            div.appendChild(badge);
        }
        mdInto(content, text);
        div.appendChild(content);
        chatMessages.appendChild(div);
        scrollToBottom();
    }

    function ensureAgentBubble() {
        let el = document.getElementById('agent-current');
        if (!el) {
            el = document.createElement('div');
            el.id = 'agent-current';
            el.className = 'message agent';
            const content = document.createElement('div');
            content.className = 'message-content';
            el.appendChild(content);
            // 답변 복사 버튼. 도구 카드·서브에이전트 요약·modified-files 카드가 섞여도
            // **텍스트 세그먼트(.agent-seg)만** 캡처해 답변만 깔끔하게 복사(copyAgentMessage).
            const copyBtn = document.createElement('button');
            copyBtn.type = 'button';
            copyBtn.className = 'msg-copy-btn';
            copyBtn.title = '답변 복사 (markdown + 서식)';
            copyBtn.setAttribute('aria-label', '답변 복사');
            copyBtn.textContent = '📋';
            copyBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                copyAgentMessage(el, copyBtn);
            });
            el.appendChild(copyBtn);
            chatMessages.appendChild(el);
        }
        return el;
    }

    /** 타임라인(도착 순서대로 쌓이는 영역)을 확보한다.
     *  텍스트 세그먼트·도구 카드·서브에이전트 요약이 **같은 컨테이너**에 시간순으로 들어간다. */
    function ensureTimeline() {
        const el = ensureAgentBubble();
        let tl = el.querySelector('.agent-timeline');
        if (!tl) {
            tl = document.createElement('div');
            tl.className = 'agent-timeline';
            // .message-content 바로 뒤 — 기존 구조(복사 버튼·카드)를 건드리지 않는다.
            el.insertBefore(tl, el.querySelector('.msg-copy-btn'));
        }
        return tl;
    }

    /** 추론(reasoning) 세그먼트 — 기본 접힘. 답변 본문과 섞이지 않게 별도 클래스를 쓴다
     *  (복사·mdSource 수집에서 제외되는 근거이기도 하다). */
    function buildReasoningSeg(bid) {
        const el = document.createElement('details');
        el.className = 'reasoning-seg';
        el.dataset.block = bid;
        el.dataset.raw = '';
        // **흐르는 동안은 펼쳐 둔다.** 접어 두면 추론에 20~30초를 쓰는 모델에서 화면이
        // 그대로 멈춰 있어, 이번 개편이 없애려던 "무음 구간"이 추론 구간에 그대로 남는다.
        // 답변이 시작되거나 도구가 호출되면(=추론 국면 종료) collapseReasoning()이 접는다.
        el.open = true;
        const summary = document.createElement('summary');
        summary.textContent = '💭 추론 과정';
        el.appendChild(summary);
        const body = document.createElement('div');
        body.className = 'reasoning-body';
        el.appendChild(body);
        return el;
    }

    /** 추론 국면이 끝났다 — 펼쳐 둔 추론 세그먼트를 접는다(내용은 그대로 남는다).
     *  `except`로 지정한 요소는 건드리지 않는다(방금 갱신 중인 세그먼트). */
    function collapseReasoning(except) {
        chatMessages.querySelectorAll('.reasoning-seg[open]').forEach((el) => {
            if (el !== except) el.open = false;
        });
    }

    /** 추론 본문은 max-height로 잘려 있다 — 새 델타가 붙으면 아래로 따라간다.
     *  ⚠ 사용자가 위로 스크롤해 읽는 중이면 따라가지 않는다(읽던 위치를 뺏지 않는다). */
    function followReasoningTail(body, wasNearBottom) {
        if (wasNearBottom) body.scrollTop = body.scrollHeight;
    }

    /** 이 버블의 텍스트 세그먼트를 순서대로 이어붙인 markdown 원본(복사용). */
    function collectMdSource(el) {
        return Array.from(el.querySelectorAll('.agent-seg'))
            .map((s) => s.dataset.raw || '')
            .filter(Boolean)
            .join('\n\n');
    }

    function handleAgentText(payload) {
        const el = ensureAgentBubble();
        const timeline = ensureTimeline();
        const text = payload.text || '';
        if (!text) return;
        // ⚠ 덮어쓰지 않는다. 서버는 **블록 단위**로 보내므로(텍스트→도구→텍스트) 교체하면
        //   앞 서술이 사라진다. block_id별 세그먼트로 append하고, 같은 id의 후속(델타)만
        //   그 세그먼트 안에서 누적한다.
        const bid = (payload.block_id === undefined || payload.block_id === null)
            ? `legacy-${timeline.childElementCount}`   // 구버전 서버: 매번 새 세그먼트
            : String(payload.block_id);
        // 추론 채널은 접힌 영역에 따로 쌓는다. 서버가 <think> 구간을 분리해 보내므로
        // (deepassist/reasoning.py) 클라는 **지우지 않고 접어서 보여주기만** 한다.
        const isReasoning = payload.channel === 'reasoning';
        let seg = timeline.querySelector(
            `${isReasoning ? '.reasoning-seg' : '.agent-seg'}[data-block="${CSS.escape(bid)}"]`);
        const created = !seg;
        if (!seg) {
            seg = isReasoning ? buildReasoningSeg(bid) : document.createElement('div');
            if (!isReasoning) {
                seg.className = 'agent-seg';
                seg.dataset.block = bid;
                seg.dataset.raw = '';
            }
            timeline.appendChild(seg);
        }
        seg.dataset.raw = payload.delta ? (seg.dataset.raw || '') + text : text;
        const body = isReasoning ? seg.querySelector('.reasoning-body') : seg;
        // 갱신 **전에** 바닥 근처였는지 재둔다 — 갱신 후엔 scrollHeight가 이미 늘어나 판정이 깨진다.
        const nearBottom = isReasoning
            && (body.scrollHeight - body.scrollTop - body.clientHeight) < 32;
        mdInto(body, seg.dataset.raw);
        if (isReasoning) {
            followReasoningTail(body, nearBottom);
        } else if (created) {
            // 답변 세그먼트가 **새로 생겼다** = 추론 국면 종료. 델타마다 부르지 않는 이유는
            // 스트리밍에서 초당 수십 회 DOM 질의가 되기 때문 — 경계에서 한 번이면 충분하다.
            collapseReasoning();
        }
        // 복사용 markdown 원본 — 세그먼트 전체를 이어붙여 재구성.
        el.dataset.mdSource = collectMdSource(el);
        // 회귀 패치 — id 제거는 agent_complete가 단독 담당.
        // 과거에 is_final=true 시 즉시 id를 떼면 후속 agent_complete의
        // getElementById('agent-current')가 null이 되어 도구 호출 expander/
        // modified_files 카드가 표시되지 않던 회귀 차단.
        // is_final 자체는 서버 측 신호로 보존 (스피너 종료 등 향후 활용 가능).
        scrollToBottom();
    }

    function handleAgentComplete(payload) {
        const el = document.getElementById('agent-current');
        if (el) {
            // ⚠ response로 버블 전체를 덮어쓰지 않는다 — 그러면 도구 사이의 중간 서술이
            //   최종 화면에서 통째로 사라진다(이전 동작). 방어 규칙: **마지막 세그먼트와
            //   같으면 무시, 다르면 새 세그먼트로 append.** response가 마지막 발화든
            //   서버 종합 답변이든 어느 쪽이어도 옳고, 불확실하면 append 쪽으로 실패한다
            //   (중복 표시가 누락보다 낫다).
            const response = (payload.response || '').trim();
            if (response) {
                const segs = el.querySelectorAll('.agent-seg');
                const last = segs.length ? (segs[segs.length - 1].dataset.raw || '').trim() : '';
                if (response !== last) {
                    const seg = document.createElement('div');
                    seg.className = 'agent-seg';
                    seg.dataset.block = 'final';
                    seg.dataset.raw = response;
                    mdInto(seg, response);
                    ensureTimeline().appendChild(seg);
                }
                el.dataset.mdSource = collectMdSource(el);
            }
            // 도구 호출 기록 expander
            if (toolCallBuffer.length > 0) {
                el.appendChild(buildToolCallExpander(toolCallBuffer));
            }
            // modified_files 카드 (server diffs 우선, fallback으로 modified_file_diff 누적분 사용)
            if (payload.modified_files && payload.modified_files.length > 0) {
                const diffs = (payload.diffs && Object.keys(payload.diffs).length > 0)
                    ? payload.diffs
                    : pendingDiffs;
                el.appendChild(buildModifiedFiles(payload.modified_files, diffs));
            }
            // 턴이 끝났다 — 펼쳐 둔 추론은 모두 접는다. 최종 화면은 "답변 + 접힌 추론"이며
            // 흐르는 동안 펼치기 **전과 동일**하다(진행 중 화면만 달라진다).
            collapseReasoning();
            el.removeAttribute('id');
        }
        // 추가 지시 칩 확정(§08) — `steers`가 최종이고 늦게 오는 steer_status는 앞으로 가는 전이만 반영한다(§06).
        // 서버가 받았는데 `steers`에 없는 칩은 유실이다. 아직 서버의 답을 못 받은 칩(sending)은 두어 그 답을 기다린다 —
        // 턴이 끝난 뒤 온 것은 `rejected: not_running`으로 돌아와 다음 메시지로 나간다.
        finalizeSteers(payload.steers);
        closeOpenSteers(payload.stopped ? 'stopped' : 'turn_ending', false);
        toolCallBuffer = [];
        pendingDiffs = {};
        tracker.hide();
        agentsTracker.hide();   // 턴 종료 — 남은 서브에이전트 표시 정리(서버가 end로 flush 후 도착).
        restoreIdleState();
        // 재생 중에는 포커스를 가져가지 않는다 — 끝난 턴 수만큼 뺏게 된다.
        if (!replayMode) $('prompt-input').focus();
    }

    /**
     * 실행 중 UI(전송버튼 숨김 · 중지버튼 활성 · 입력창 잠금)를 유휴 상태로 되돌린다.
     * 호출처는 넷뿐이며 **모두 "이 턴은 끝났다"가 확정된 시점**이다:
     *   agent_complete(정상 종료) · clearMessages(세션 리셋·재생 시작) ·
     *   session_init(새 세션 = 이전 턴 소멸) · markTurnInterrupted(연결 끊김, 2026-08-27).
     * 멱등이므로 이미 유휴여도 무해하다.
     */
    function restoreIdleState() {
        turnRunning = false;
        turnMode = null;
        turnSteerCount = 0;
        $('send-btn').classList.remove('hidden');
        $('send-btn').textContent = '전송';       // 추가 지시 턴에서는 "추가 지시"였다(beginTurn)
        $('stop-btn').classList.remove('active');
        $('prompt-input').disabled = false;
        $('skill-chip').classList.remove('locked');
        hideSteerHint();
        updatePlaceholder();
    }

    /**
     * 연결이 끊겨 이 턴이 회수 불가로 확정됐음을 UI에 반영한다.
     *
     * ⚠ 서버는 WS가 끊기면 `handler.py`의 finally에서 실행 태스크를 **취소한다.** 즉 이 턴의
     *   `agent_complete`도 `tool_call_update`도 **영원히 오지 않는다.** 예전에는 여기서 아무것도
     *   하지 않아, 사용자 PC에서 이미 끝난 도구의 카드가 계속 돌고 진행 패널이 남았다 —
     *   "도구 호출을 완료했는데도 핑이 도는 아이콘"의 정체다(2026-08-27 사내 HCP 환경).
     * ⚠ 재연결의 `session_init`을 기다리지 말 것. 재연결이 몇 분 뒤일 수도, 영영 아닐 수도 있고
     *   그동안 입력창이 잠긴 채 남는다.
     */
    function markTurnInterrupted(reason) {
        let n = 0;
        chatMessages.querySelectorAll('.tool-card.running').forEach((card) => {
            n += 1;
            card.classList.remove('running');
            card.classList.add('failed');
            const state = card.querySelector('.tc-state');
            if (state) state.textContent = '중단됨 (연결 끊김)';
            const spin = card.querySelector('.tc-spin');
            if (spin) spin.textContent = '✕';
        });
        // 응답을 기다리던 승인·확인 카드도 함께 마감한다. 버튼이 살아 있으면 사용자는 죽은
        // 턴에 대고 "승인"을 누르고, 그 응답은 아무 데도 도달하지 않는다(같은 종류의 거짓 UI다).
        // ⚠ 버튼만 잠그면 부족하다 — 카운트다운이 계속 돌며 "N초 무응답 시 자동 승인"이라는
        //   **일어나지 않을 일**을 약속한다. `resolved`를 붙여야 tick 루프도 멈춘다.
        let pending = 0;
        chatMessages.querySelectorAll('.approval-card, .clarification-card').forEach((card) => {
            if (card.classList.contains('resolved')) return;
            const btns = card.querySelectorAll(
                '.approval-actions button, .clarification-actions button');
            if (btns.length === 0) return;
            pending += 1;
            card.classList.add('resolved');            // 카운트다운 tick 종료 조건
            btns.forEach((btn) => { btn.disabled = true; });
            const cd = card.querySelector('.approval-countdown, .clarification-countdown');
            if (cd) cd.textContent = '⏹ 연결이 끊겨 무효';
        });
        // 이 턴의 말풍선을 마감한다(정상 종료에서는 handleAgentComplete가 한다).
        // ⚠ `agent-current`를 남기면 **다음 턴의 답변이 이 말풍선에 들어간다** — 새 질문보다
        //   위에 그려지고, block_id가 겹치면 끊긴 턴의 글을 덮어쓴다(block_id는 턴마다 1부터다).
        const bubble = document.getElementById('agent-current');
        if (bubble) bubble.removeAttribute('id');
        // 미종결 추가 지시도 이 턴과 함께 죽었다 — 서버의 상태 프레임은 오지 않는다(§08).
        closeOpenSteers('disconnected', true);
        tracker.hide();
        agentsTracker.hide();
        restoreIdleState();
        appendStatusLine(`⚠ ${reason} — 진행 중이던 턴이 중단되었습니다`
            + `${n ? ` (실행 중이던 도구 ${n}건 포함)` : ''}`
            + `${pending ? `, 대기 중이던 승인/확인 ${pending}건도 무효가 되었습니다` : ''}`
            + `. 재연결된 뒤 다시 요청하세요.`);
    }

    // 답변 메시지 복사 (markdown 원본 + 렌더된 HTML 동시 클립보드 쓰기).
    // 사용처:
    //   - 터미널/텍스트 에디터 붙여넣기 → text/plain (markdown 원본)
    //   - Word/Notion/Confluence 붙여넣기 → text/html (서식 보존)
    // ClipboardItem 미지원 환경(구 Electron 등)에서는 writeText 폴백 — markdown만 살림.
    async function copyAgentMessage(bubbleEl, btnEl) {
        const md = (bubbleEl && bubbleEl.dataset && bubbleEl.dataset.mdSource) || '';
        // 답변 텍스트만 캡처한다(도구 카드·서브에이전트 요약 제외). 에이전트 버블은
        // 타임라인의 `.agent-seg`들이 본문이고, 사용자 메시지·구형 버블은 `.message-content`다
        // — 한쪽만 보면 한쪽이 빈 클립보드가 된다.
        const segs = bubbleEl.querySelectorAll('.agent-seg');
        const contentEl = bubbleEl.querySelector('.message-content');
        const html = segs.length
            ? Array.from(segs).map((s) => s.innerHTML).join('\n')
            : (contentEl ? contentEl.innerHTML : '');
        if (!md && !html) return;

        const plainText = md || _stripHtmlToText(html);
        const wrappedHtml = `<!DOCTYPE html><html><body>${html}</body></html>`;

        let copied = false;
        try {
            if (navigator.clipboard && typeof window.ClipboardItem === 'function') {
                const item = new ClipboardItem({
                    'text/plain': new Blob([plainText], { type: 'text/plain' }),
                    'text/html': new Blob([wrappedHtml], { type: 'text/html' }),
                });
                await navigator.clipboard.write([item]);
                copied = true;
            }
        } catch (_e) {
            // ClipboardItem 미지원/거부 — fallback
        }
        if (!copied) {
            try {
                await navigator.clipboard.writeText(plainText);
                copied = true;
            } catch (_e) { /* 클립보드 접근 실패 */ }
        }

        // 시각 피드백 (1.5초)
        const orig = btnEl.textContent;
        btnEl.textContent = copied ? '✅' : '⚠️';
        btnEl.classList.add(copied ? 'copied' : 'failed');
        setTimeout(() => {
            btnEl.textContent = orig;
            btnEl.classList.remove('copied', 'failed');
        }, 1500);
    }

    function _stripHtmlToText(html) {
        const tmp = document.createElement('div');
        tmp.innerHTML = html || '';
        return tmp.textContent || tmp.innerText || '';
    }

    /** 도구 인자를 한 줄로 요약 — 카드 접힘 상태에서도 "무엇에 대해"가 보이게. */
    function toolArgSummary(args) {
        const a = args || {};
        const one = a.file_path || a.path || a.pattern || a.command || a.url || a.query || '';
        return String(one).slice(0, 120);
    }

    /** `tool_call_start` — 실행 중 카드를 타임라인에 세운다. */
    function handleToolCallStart(payload) {
        const callId = payload && payload.call_id;
        if (!callId) return;                        // call_id 없는 발송은 무시(구 경로 보호)
        const timeline = ensureTimeline();
        const card = document.createElement('details');
        card.className = 'tool-card running';
        card.dataset.callId = String(callId);
        const summary = document.createElement('summary');
        summary.innerHTML = `<span class="tc-spin"></span>`
            + `<span class="tc-name">${escapeHtml(payload.tool_name || '도구')}</span>`
            + `<span class="tc-arg">${escapeHtml(toolArgSummary(payload.arguments))}</span>`
            + `<span class="tc-state">실행 중…</span>`;
        card.appendChild(summary);
        const body = document.createElement('div');
        body.className = 'tc-body';
        body.innerHTML = `<pre>${escapeHtml(JSON.stringify(payload.arguments || {}, null, 2).slice(0, 400))}</pre>`;
        card.appendChild(body);
        timeline.appendChild(card);
        collapseReasoning();      // 도구를 부르기 시작했다 = 추론 국면 종료
        scrollToBottom();
    }

    /** `tool_call_update` — 같은 call_id 카드를 결과로 채운다.
     *  처리했으면 true(구 경로 버퍼로 넘기지 않음). */
    function handleToolCallEnd(payload) {
        const callId = payload && payload.call_id;
        if (!callId) return false;
        const card = chatMessages.querySelector(`.tool-card[data-call-id="${CSS.escape(String(callId))}"]`);
        if (!card) return false;                    // 시작을 못 본 경우 — 구 경로로 넘긴다
        const ok = payload.ok !== false;
        card.classList.remove('running');
        card.classList.add(ok ? 'ok' : 'failed');
        const state = card.querySelector('.tc-state');
        if (state) state.textContent = `${ok ? '완료' : '실패'} · ${(payload.duration || 0).toFixed(1)}s`;
        const spin = card.querySelector('.tc-spin');
        if (spin) spin.textContent = ok ? '✓' : '✕';
        const result = (payload.result_preview || '').slice(0, 400);
        if (result) {
            const pre = document.createElement('pre');
            pre.textContent = result;
            card.querySelector('.tc-body').appendChild(pre);
        }
        return true;
    }

    /** 서브에이전트 종료 요약 — 라이브 패널에서 지워져도 대화에는 남는다. */
    function appendSubagentSummary(payload) {
        const row = document.createElement('div');
        row.className = 'subagent-summary';
        const status = payload.status || 'done';
        const tools = payload.tool_count || 0;
        row.innerHTML = `<span class="sa-icon">🤖</span>`
            + `<span class="sa-name">${escapeHtml(payload.name || '서브에이전트')}</span>`
            + `<span class="sa-meta">${escapeHtml(status)} · 도구 ${tools}회 · ${(payload.duration || 0).toFixed(1)}s</span>`;
        ensureTimeline().appendChild(row);
        scrollToBottom();
    }

    function buildToolCallExpander(records) {
        const details = document.createElement('details');
        details.className = 'tool-calls-expander';
        const summary = document.createElement('summary');
        summary.textContent = `🔧 도구 호출 기록 (${records.length})`;
        details.appendChild(summary);
        const list = document.createElement('div');
        list.className = 'tool-calls-list';
        records.forEach((r) => {
            const row = document.createElement('div');
            row.className = 'tool-call-record';
            const argsStr = JSON.stringify(r.arguments || {}, null, 2).slice(0, 400);
            const result = (r.result_preview || '').slice(0, 300);
            row.innerHTML = `
                <div><span class="name">${escapeHtml(r.tool_name || '?')}</span>
                    <span style="opacity:0.6;font-size:0.75rem">· ${(r.duration || 0).toFixed(1)}s</span>
                </div>
                <pre>${escapeHtml(argsStr)}</pre>
                ${result ? `<pre>${escapeHtml(result)}</pre>` : ''}
            `;
            list.appendChild(row);
        });
        details.appendChild(list);
        return details;
    }

    function buildModifiedFiles(files, diffs) {
        // diffs 인자 추가. 펼치면 인라인 unified diff, "VSCode Diff" 버튼은
        // git 무관 native diff(임시 untitled URI). diffs 미전달 시 기존 동작 유지.
        const wrap = document.createElement('div');
        wrap.className = 'modified-files';
        wrap.innerHTML = `<div class="modified-files-title">📁 수정된 파일 (${files.length})</div>`;
        files.forEach((path) => {
            const card = document.createElement('div');
            card.className = 'modified-file-card';
            const diffText = (diffs && diffs[path]) || '';
            const hasDiff = !!diffText;
            // 카드 내부 행은 path + 액션 버튼들. diff가 있으면 펼침 토글 표시.
            const row = document.createElement('div');
            row.className = 'modified-file-row';
            row.innerHTML = `
                <span class="icon">${hasDiff ? '<span class="toggle-diff"></span>' : ''}📄</span>
                <span class="path" title="${escapeHtml(path)}">${escapeHtml(path)}</span>
                <div class="actions">
                    <button class="action-btn" data-action="open">열기</button>
                    <button class="action-btn" data-action="vscode_diff" ${hasDiff ? '' : 'disabled'}>VSCode Diff</button>
                    <button class="action-btn btn-revert" data-action="revert" ${hasDiff ? '' : 'disabled'}>되돌리기</button>
                </div>
            `;
            card.appendChild(row);

            const diffArea = document.createElement('div');
            diffArea.className = 'modified-file-diff-area';
            if (hasDiff) {
                try {
                    diffArea.innerHTML = (window.GtasDiffRenderer || {}).renderUnifiedDiff
                        ? window.GtasDiffRenderer.renderUnifiedDiff(diffText)
                        : `<pre class="diff-block">${escapeHtml(diffText)}</pre>`;
                } catch (_e) {
                    diffArea.innerHTML = `<pre class="diff-block">${escapeHtml(diffText)}</pre>`;
                }
            }
            card.appendChild(diffArea);

            row.querySelectorAll('.action-btn').forEach((btn) => {
                btn.addEventListener('click', (e) => {
                    e.stopPropagation();
                    if (btn.disabled) return;
                    // action은 클릭 시점의 data-action을 읽음 — 되돌리기/취소 토글을 그대로 전달.
                    const action = btn.dataset.action;
                    vscode.postMessage({
                        type: 'modified_file_action',
                        action,
                        path,
                    });
                });
            });
            // 카드 본문(path 영역) 클릭 → 펼침 토글 (diff 있을 때만)
            row.addEventListener('click', (e) => {
                if (e.target.closest('.action-btn')) return;
                if (hasDiff) {
                    card.classList.toggle('expanded');
                } else {
                    vscode.postMessage({ type: 'modified_file_action', action: 'open', path });
                }
            });
            wrap.appendChild(card);
        });
        return wrap;
    }

    /**
     * 응답 요청의 마감 시각(epoch ms, 이 화면의 시계).
     *
     * 기준은 **요청이 도착한 시각**이다. live에서는 지금이고, 재생에서는 `replayAt`이다.
     * 카드를 그리는 시각을 기준으로 잡으면, 요청이 온 뒤에 열린 탭에서 카운트다운이 처음부터
     * 다시 돈다 — 서버는 이미 기다린 만큼 덜 기다려 주므로 화면이 거짓말을 하게 된다.
     */
    function requestDeadline(payload, defaultSeconds) {
        const base = typeof replayAt === 'number' ? replayAt : Date.now();
        return base + (payload.timeout_seconds || defaultSeconds) * 1000;
    }

    /** 마감까지 남은 초 — 카드의 첫 문구와 카운트다운 tick이 같은 계산을 쓴다. */
    function secondsLeft(deadline) {
        return Math.max(0, Math.round((deadline - Date.now()) / 1000));
    }

    // Plan Mode Approval Card
    function handleApprovalRequest(payload) {
        // 서버 승인 게이트는 `request_id`와 브리지 키 `id`를 같은 값으로 싣는다. 예전 서버는 `id`만 실어 카드가
        // 그려지지 않았다(2026-10-11 수정) — 둘 다 받는다. 응답은 이 값을 `id`로 돌려보낸다.
        const requestId = payload.request_id || payload.id;
        if (!requestId) return;
        // 무응답 처리 문구는 서버가 정한다(`on_timeout`). 승인 게이트는 거부다 — "자동 승인"이라 쓰면 거짓 약속이 된다.
        const timeoutVerb = payload.on_timeout === 'reject' ? '자동 중단' : '자동 승인';
        // 채팅 영역에 카드 삽입
        const chatMessages = $('chat-messages');
        if (!chatMessages) return;
        const card = document.createElement('div');
        card.className = 'approval-card';
        card.dataset.requestId = requestId;

        const approvalDeadline = requestDeadline(payload, 120);
        const planItems = (payload.plan || []).slice(0, 20);
        const filesPreview = (payload.estimated_files || []).slice(0, 8);
        const filesText = filesPreview.length > 0
            ? `예상 수정 파일 (${(payload.estimated_files || []).length}개): ${filesPreview.map(escapeHtml).join(', ')}`
            : '예상 수정 파일: 알 수 없음';

        card.innerHTML = `
            <div class="approval-title">${escapeHtml(payload.title || 'Implementation Phase 진입 승인')}</div>
            <div class="approval-summary md-body">${mdRender(payload.summary || '')}</div>
            ${planItems.length > 0 ? `<ul class="approval-plan">${planItems.map(p => `<li>${escapeHtml(p)}</li>`).join('')}</ul>` : ''}
            <div class="approval-files">${filesText}</div>
            <div class="approval-actions">
                <button data-decision="approve">승인 ▶</button>
                <button data-decision="modify" class="btn-modify">수정 요청…</button>
                <button data-decision="reject" class="btn-reject">중단 ⏹</button>
            </div>
            <div class="approval-countdown" data-deadline="${approvalDeadline}">
                ⏱ ${secondsLeft(approvalDeadline)}초 무응답 시 ${timeoutVerb}
            </div>
        `;
        card.querySelectorAll('.approval-actions button').forEach((btn) => {
            btn.addEventListener('click', () => {
                const decision = btn.dataset.decision;
                if (decision === 'modify') {
                    // VSCode webview는 window.prompt 미지원 → extension에 showInputBox
                    // 요청을 보내고 input_result 회신을 기다림. 카드는 응답 도착 전까지
                    // 다중 클릭 방지를 위해 잠시 disable.
                    card.querySelectorAll('.approval-actions button').forEach((b) => (b.disabled = true));
                    vscode.postMessage({
                        type: 'request_input',
                        payload: {
                            kind: 'approval_modify',
                            requestId,
                            prompt: 'Implementation Phase 진행 시 추가로 반영할 지시 사항',
                            placeHolder: '예: 특정 파일은 건드리지 말 것 / 테스트 먼저 작성',
                        },
                    });
                    return;
                }
                // 2.9 fix — extension의 approval_ack 도착 전까지 pending 표시.
                // 미연결 등으로 송신이 실패하면 ack가 ok=false로 와서 카드를 재시도 가능 상태로
                // 복원 — 사용자가 "눌렀는데 120s 후 자동 승인" 무음 회귀 차단.
                _setApprovalPending(card, decision, null);
                vscode.postMessage({
                    type: 'approval_response',
                    payload: { id: requestId, decision, feedback: null },
                });
            });
        });
        chatMessages.appendChild(card);
        activeApprovalCards[requestId] = card;
        scrollToBottom();

        // 카운트다운 자동 갱신
        const countdownEl = card.querySelector('.approval-countdown');
        const deadline = parseInt(countdownEl.dataset.deadline, 10);
        const tick = () => {
            // ⚠ 종료 조건을 **문구를 쓰기 전에** 본다. 이미 예약된 tick은 카드가 잠긴 뒤에도
            //   한 번 더 발화하는데, 순서가 뒤바뀌면 그 한 번이 markTurnInterrupted가 써 둔
            //   '⏹ 연결이 끊겨 무효'를 덮어 **일어날 수 없는 자동 처리를 영구히 약속**한다.
            //   `resolved`는 끊김뿐 아니라 사용자가 답한 경우에도 붙으므로 두 경로를 함께 막는다.
            if (card.classList.contains('resolved')) return;
            const remain = Math.max(0, Math.round((deadline - Date.now()) / 1000));
            countdownEl.textContent = `⏱ ${remain}초 무응답 시 ${timeoutVerb}`;
            if (remain > 0) {
                setTimeout(tick, 1000);
            }
        };
        setTimeout(tick, 1000);
    }

    function _markApprovalResolved(card, decision, feedback) {
        card.classList.add('resolved');
        const labels = { approve: '✅ 승인', reject: '⏹ 중단', modify: '✏️ 수정 요청' };
        const note = document.createElement('div');
        note.className = 'approval-decision';
        note.textContent = labels[decision] + (feedback ? ` — "${feedback.slice(0, 100)}"` : '');
        card.appendChild(note);
    }

    // 2.9 fix — Approval Card pending/ack 처리.
    // 클릭 즉시 잠그던 기존 동작은 미연결 시 무음 실패(서버 무응답 → 120s 자동승인)를
    // 감추는 원인이었다. 이제 클릭은 pending 상태만 만들고, extension의 approval_ack를
    // 받아야 시각 확정. 이전 에러 표시는 새 ack가 ok=false로 다시 와도 갱신되도록 텍스트만 교체.
    function _setApprovalPending(card, decision, feedback) {
        card.classList.add('pending');
        card.dataset.pendingDecision = decision;
        card.dataset.pendingFeedback = feedback == null ? '' : feedback;
        card.querySelectorAll('.approval-actions button').forEach((b) => (b.disabled = true));
        const prevErr = card.querySelector('.approval-send-error');
        if (prevErr) prevErr.remove();
    }

    // 서버 승인 해소 통지(현상 5) — 사용자 클릭뿐 아니라 timeout 자동승인·오류 폴백에도 도착.
    // 카드 버튼을 잠그고 결정을 표시해 좀비 카드(활성 버튼 잔류)를 방지. 이미 확정된 카드는 멱등 무시.
    function handleApprovalResolved(payload) {
        const requestId = payload && payload.request_id;
        if (!requestId) return;
        const card = activeApprovalCards[requestId];
        if (!card) return;
        if (card.classList.contains('resolved')) return;   // 사용자 ack로 이미 확정 — 멱등
        card.classList.remove('pending');
        delete card.dataset.pendingDecision;
        delete card.dataset.pendingFeedback;
        card.querySelectorAll('.approval-actions button').forEach((b) => (b.disabled = true));
        const decision = payload.decision || 'approve';
        _markApprovalResolved(card, decision, null);
        if (payload.auto) {
            const note = card.querySelector('.approval-decision');
            if (note) note.textContent += payload.reason ? ` (자동 — ${payload.reason})` : ' (자동)';
        }
    }

    function handleApprovalAck(payload) {
        const requestId = payload && payload.id;
        if (!requestId) return;
        const card = activeApprovalCards[requestId];
        if (!card) return;
        if (payload.ok) {
            const decision = card.dataset.pendingDecision || 'approve';
            const feedback = card.dataset.pendingFeedback || null;
            card.classList.remove('pending');
            delete card.dataset.pendingDecision;
            delete card.dataset.pendingFeedback;
            _markApprovalResolved(card, decision, feedback);
        } else {
            card.classList.remove('pending');
            delete card.dataset.pendingDecision;
            delete card.dataset.pendingFeedback;
            card.querySelectorAll('.approval-actions button').forEach((b) => (b.disabled = false));
            let errEl = card.querySelector('.approval-send-error');
            if (!errEl) {
                errEl = document.createElement('div');
                errEl.className = 'approval-send-error';
                card.appendChild(errEl);
            }
            errEl.textContent = '⚠️ ' + (payload.reason || '전송 실패 — 연결 복구 후 다시 시도하세요.');
        }
    }

    // VSCode webview sandbox는 window.prompt 미지원이라 extension의 showInputBox를
    // 거쳐 결과만 input_result로 받음. payload.kind로 후속 동작을 라우팅.
    // payload.cancelled=true는 사용자가 ESC로 취소했음을 의미 — 카드 상태 복원만.
    function handleInputResult(payload) {
        const kind = payload && payload.kind;
        if (kind === 'approval_modify') {
            const requestId = payload.requestId;
            const card = activeApprovalCards[requestId];
            if (!card) return;
            if (payload.cancelled) {
                // 사용자 취소 — 클릭 직전 disable했던 버튼 복원
                card.querySelectorAll('.approval-actions button').forEach((b) => (b.disabled = false));
                return;
            }
            const feedback = payload.value == null ? '' : String(payload.value);
            _setApprovalPending(card, 'modify', feedback);
            vscode.postMessage({
                type: 'approval_response',
                payload: { id: requestId, decision: 'modify', feedback },
            });
        } else if (kind === 'clarification_answer') {
            const requestId = payload.requestId;
            const card = activeClarificationCards[requestId];
            if (!card) return;
            if (payload.cancelled || payload.value == null || !String(payload.value).trim()) {
                // 취소·빈 답변 — 버튼 복원. (서버는 무응답을 timeout으로 처리해 가정 후 진행)
                card.querySelectorAll('.clarification-actions button').forEach((b) => (b.disabled = false));
                return;
            }
            const answer = String(payload.value);
            _setClarificationPending(card, answer);
            vscode.postMessage({
                type: 'clarification_response',
                payload: { id: requestId, answer },
            });
        }
    }

    // AskUser — 서버 CLARIFICATION_REQUEST 수신 시 질문 카드 렌더.
    // Approval Card와 동일 구조지만 결정 버튼 대신 '답변 입력' 1개, 타임아웃 시
    // 자동 승인이 아니라 '가정 후 진행'. 답변 입력은 request_input(showInputBox) 경유.
    function handleClarificationRequest(payload) {
        const requestId = payload.request_id;
        if (!requestId) return;
        const chatMessages = $('chat-messages');
        if (!chatMessages) return;
        const card = document.createElement('div');
        card.className = 'clarification-card';
        card.dataset.requestId = requestId;
        const clarificationDeadline = requestDeadline(payload, 180);

        card.innerHTML = `
            <div class="clarification-title">🤔 에이전트의 질문</div>
            <div class="clarification-question md-body">${mdRender(payload.question || '')}</div>
            <div class="clarification-actions">
                <button data-action="answer">답변 입력…</button>
            </div>
            <div class="clarification-countdown" data-deadline="${clarificationDeadline}">
                ⏱ ${secondsLeft(clarificationDeadline)}초 무응답 시 가정 후 진행
            </div>
        `;
        card.querySelector('.clarification-actions button').addEventListener('click', () => {
            // VSCode webview는 window.prompt 미지원 → extension에 showInputBox 요청.
            // 응답 도착(input_result) 전까지 버튼 disable.
            card.querySelectorAll('.clarification-actions button').forEach((b) => (b.disabled = true));
            vscode.postMessage({
                type: 'request_input',
                payload: {
                    kind: 'clarification_answer',
                    requestId,
                    prompt: payload.question || '에이전트에게 전달할 답변',
                    placeHolder: '예: src/auth 모듈을 사용하세요',
                },
            });
        });
        chatMessages.appendChild(card);
        activeClarificationCards[requestId] = card;
        scrollToBottom();

        // 카운트다운 자동 갱신
        const countdownEl = card.querySelector('.clarification-countdown');
        const deadline = parseInt(countdownEl.dataset.deadline, 10);
        const tick = () => {
            // ⚠ 종료 조건을 **문구를 쓰기 전에** 본다. 이미 예약된 tick은 카드가 잠긴 뒤에도
            //   한 번 더 발화하는데, 순서가 뒤바뀌면 그 한 번이 markTurnInterrupted가 써 둔
            //   '⏹ 연결이 끊겨 무효'를 덮어 **일어날 수 없는 자동 처리를 영구히 약속**한다.
            //   `resolved`는 끊김뿐 아니라 사용자가 답한 경우에도 붙으므로 두 경로를 함께 막는다.
            if (card.classList.contains('resolved')) return;
            const remain = Math.max(0, Math.round((deadline - Date.now()) / 1000));
            countdownEl.textContent = `⏱ ${remain}초 무응답 시 가정 후 진행`;
            if (remain > 0) {
                setTimeout(tick, 1000);
            }
        };
        setTimeout(tick, 1000);
    }

    function _setClarificationPending(card, answer) {
        card.classList.add('pending');
        card.dataset.pendingAnswer = answer == null ? '' : answer;
        card.querySelectorAll('.clarification-actions button').forEach((b) => (b.disabled = true));
        const prevErr = card.querySelector('.clarification-send-error');
        if (prevErr) prevErr.remove();
    }

    function _markClarificationResolved(card, answer) {
        card.classList.add('resolved');
        const note = document.createElement('div');
        note.className = 'clarification-decision';
        note.textContent = '✅ 답변 전송' + (answer ? ` — "${String(answer).slice(0, 100)}"` : '');
        card.appendChild(note);
    }

    function handleClarificationAck(payload) {
        const requestId = payload && payload.id;
        if (!requestId) return;
        const card = activeClarificationCards[requestId];
        if (!card) return;
        if (payload.ok) {
            const answer = card.dataset.pendingAnswer || '';
            card.classList.remove('pending');
            delete card.dataset.pendingAnswer;
            _markClarificationResolved(card, answer);
        } else {
            card.classList.remove('pending');
            delete card.dataset.pendingAnswer;
            card.querySelectorAll('.clarification-actions button').forEach((b) => (b.disabled = false));
            let errEl = card.querySelector('.clarification-send-error');
            if (!errEl) {
                errEl = document.createElement('div');
                errEl.className = 'clarification-send-error';
                card.appendChild(errEl);
            }
            errEl.textContent = '⚠️ ' + (payload.reason || '전송 실패 — 연결 복구 후 다시 시도하세요.');
        }
    }

    // 해당 path의 modified-file-card에 콜백 적용 (반복 토글 공용 헬퍼).
    function _forEachCardByPath(targetPath, fn) {
        if (!targetPath) return;
        document.querySelectorAll('.modified-file-card').forEach((card) => {
            const pathSpan = card.querySelector('.path');
            if (!pathSpan) return;
            const cardPath = (pathSpan.getAttribute('title') || pathSpan.textContent || '').trim();
            if (cardPath !== targetPath) return;
            fn(card);
        });
    }

    // 되돌리기 후 카드 시각 갱신.
    // 되돌리기 버튼을 "되돌리기 취소"(data-action=unrevert)로 토글 — 재적용 가능.
    // VSCode Diff는 비활성(파일이 변경 전 상태라 비교 무의미).
    function handleModifiedFileReverted(payload) {
        _forEachCardByPath(payload.path, (card) => {
            card.classList.add('reverted');
            const revertBtn = card.querySelector('.btn-revert');
            if (revertBtn) {
                revertBtn.dataset.action = 'unrevert';
                revertBtn.textContent = '되돌리기 취소';
                revertBtn.disabled = false;
            }
            const diffBtn = card.querySelector('[data-action="vscode_diff"]');
            if (diffBtn) diffBtn.disabled = true;
            if (!card.querySelector('.reverted-note')) {
                const note = document.createElement('div');
                note.className = 'reverted-note';
                note.textContent = '↩️ 되돌림';
                card.appendChild(note);
            }
        });
    }

    // 되돌리기 취소(재적용) 후 카드 원상 복구 — 버튼을 다시 "되돌리기"로 토글.
    function handleModifiedFileUnreverted(payload) {
        _forEachCardByPath(payload.path, (card) => {
            card.classList.remove('reverted');
            const revertBtn = card.querySelector('.btn-revert');
            if (revertBtn) {
                revertBtn.dataset.action = 'revert';
                revertBtn.textContent = '되돌리기';
                revertBtn.disabled = false;
            }
            const diffBtn = card.querySelector('[data-action="vscode_diff"]');
            if (diffBtn) diffBtn.disabled = false;
            const note = card.querySelector('.reverted-note');
            if (note) note.remove();
        });
    }

    function appendStatusLine(text) {
        if (!text) return;
        const div = document.createElement('div');
        div.className = 'message status';
        div.textContent = text;
        chatMessages.appendChild(div);
        scrollToBottom();
    }

    /**
     * 서버 오류를 타임라인에 남긴다.
     *
     * ⚠ **토스트만으로 끝내지 말 것.** 2026-09-03 실사고: 대규모 코드 리뷰 도중 SDK↔CLI
     *   스트림이 프레임 상한(1MB)에 걸려 턴이 통째로 죽었는데, 서버가 보낸 error 프레임을
     *   확장이 `showErrorMessage`로만 띄우고 webview에는 이 분기 자체가 없었다. 사용자에게는
     *   "리뷰가 쓰다 말고 조용히 멈춤"으로 보였고, 스크롤을 올려도 이유가 남아 있지 않았다.
     *   토스트는 **놓치면 끝**이고 대화 기록에 남지 않는다 — 오류는 대화의 일부다.
     *
     * `code`를 함께 보여 주는 이유: 서버 로그와 대조할 수 있는 유일한 키다(`sdk_stream_broken`
     * 처럼 문구는 바뀌어도 코드는 남는다).
     * 본문은 마크다운으로 렌더한다 — 서버 안내 문구가 **강조**를 쓴다(그대로 두면 별표가 보인다).
     */
    /** 끊긴 동안 보내려 했다 — 연결 표시를 잠깐 강조한다(글은 지우지 않는다). */
    function nudgeConnection() {
        const btn = $('connection-status');
        if (!btn) return;
        btn.classList.remove('nudge');
        void btn.offsetWidth;            // 애니메이션을 처음부터 다시
        btn.classList.add('nudge');
        btn.setAttribute('data-hint', restoring
            ? '이전 대화 복원이 끝나면 다시 보내세요 — 입력한 글은 그대로 있습니다'
            : '서버에 연결되면 다시 보내세요 — 입력한 글은 그대로 있습니다');
        setTimeout(() => btn.classList.remove('nudge'), 1600);
    }

    function appendErrorCard(payload) {
        const text = (payload && payload.message) || '알 수 없는 에러';
        const code = (payload && payload.code) || '';
        const card = document.createElement('div');
        card.className = 'message error';
        const head = document.createElement('div');
        head.className = 'error-head';
        head.textContent = code ? `⚠️ 오류 (${code})` : '⚠️ 오류';
        card.appendChild(head);
        const body = document.createElement('div');
        mdInto(body, text);
        card.appendChild(body);
        chatMessages.appendChild(card);
        scrollToBottom();
    }

    function clearMessages() {
        chatMessages.innerHTML = '';
        toolCallBuffer = [];
        pendingDiffs = {};
        activeApprovalCards = {};
        activeClarificationCards = {};
        findingsBuffer = [];
        findingsFilter = 'all';
        const fs = document.getElementById('findings-section');
        if (fs) fs.remove();
        tracker.hide();
        agentsTracker.hide();
        // 새로고침 = 처음부터 모두 새로 시작. 진행 중이던 pending UI(중지 버튼 active /
        // 입력 disabled)도 즉시 정상 상태로 복원해 다음 입력을 막지 않음. 서버 측에서
        // _handle_session_reset이 stop_requested=True로 agent를 멈추므로 늦게 도착하는
        // agent_complete가 와도 같은 상태로 멱등 처리됨.
        restoreIdleState();
    }

    // ── 리뷰 발견사항 ──
    let findingsBuffer = [];
    let findingsFilter = 'all';  // 'all' | 'critical' | 'warning' | 'info'

    function ensureFindingsPanel() {
        let section = document.getElementById('findings-section');
        if (section) return section.querySelector('#findings-panel');
        section = document.createElement('div');
        section.id = 'findings-section';
        section.className = 'collapsible-section visible';
        section.innerHTML = `
            <div class="collapsible-header" data-toggle-section="findings">
                <span class="collapsible-chevron">▼</span>
                <span class="collapsible-title">🔍 리뷰 발견사항 <span id="findings-count">0</span></span>
            </div>
            <div class="collapsible-body">
                <div id="findings-panel" class="findings-panel">
                    <div class="findings-filters">
                        <button class="ff-btn active" data-filter="all">All</button>
                        <button class="ff-btn" data-filter="critical">🔴 Critical</button>
                        <button class="ff-btn" data-filter="warning">🟡 Warning</button>
                        <button class="ff-btn" data-filter="info">🔵 Info</button>
                    </div>
                    <div class="findings-list" id="findings-list"></div>
                </div>
            </div>
        `;
        chatMessages.parentElement.insertBefore(section, chatMessages);

        // 필터 버튼 이벤트
        section.querySelectorAll('.ff-btn').forEach((btn) => {
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                findingsFilter = btn.dataset.filter || 'all';
                section.querySelectorAll('.ff-btn').forEach((b) => b.classList.toggle('active', b === btn));
                renderFindings();
            });
        });
        // 동적 생성된 collapsible 헤더에 토글 핸들러 부착 + 저장된 상태 복원
        attachCollapsibleHandlers(section);
        return section.querySelector('#findings-panel');
    }

    function appendFinding(payload) {
        if (!payload || !payload.message) return;
        findingsBuffer.push(payload);
        ensureFindingsPanel();
        renderFindings();
    }

    function renderFindings() {
        const list = document.getElementById('findings-list');
        const counter = document.getElementById('findings-count');
        if (!list) return;
        const filtered = findingsFilter === 'all'
            ? findingsBuffer
            : findingsBuffer.filter((f) => f.severity === findingsFilter);
        if (counter) {
            const total = findingsBuffer.length;
            const sev = { critical: 0, warning: 0, info: 0 };
            findingsBuffer.forEach((f) => { sev[f.severity] = (sev[f.severity] || 0) + 1; });
            counter.textContent = `${total}건 (🔴${sev.critical} 🟡${sev.warning} 🔵${sev.info})`;
        }
        if (filtered.length === 0) {
            list.innerHTML = '<div class="ff-empty">표시할 발견사항이 없습니다.</div>';
            return;
        }
        const sevIcon = { critical: '🔴', warning: '🟡', info: '🔵' };
        list.innerHTML = filtered.map((f) => {
            const file = f.file ? f.file.split(/[\\/]/).pop() : '?';
            const loc = f.line ? `${file}:${f.line}` : file;
            const sym = f.symbol ? ` <span class="ff-sym">${escapeHtml(f.symbol)}</span>` : '';
            const cat = f.category ? ` <span class="ff-cat">${escapeHtml(f.category)}</span>` : '';
            const fix = f.fix_hint
                ? `<div class="ff-fix">💡 ${escapeHtml(f.fix_hint)}</div>`
                : '';
            return `
                <div class="ff-card ff-${escapeHtml(f.severity)}" title="${escapeHtml(f.file || '')}">
                    <div class="ff-head">
                        <span class="ff-sev">${sevIcon[f.severity] || '🔵'}</span>
                        <span class="ff-loc">${escapeHtml(loc)}</span>${sym}${cat}
                    </div>
                    <div class="ff-msg">${escapeHtml(f.message)}</div>
                    ${fix}
                </div>
            `;
        }).join('');
    }

    function scrollToBottom() {
        // 재생 중에는 항목마다 내리지 않는다 — 끝에 한 번 내린다(handleTranscriptReplay).
        if (replayMode) return;
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    // ── 입력 처리 ──

    /**
     * 턴 시작의 **화면 쪽** 절반 — 말풍선을 세우고 실행 중 상태로 들어간다.
     *
     * `send()`에서 떼어 낸 이유: 다시 연 탭도 같은 일을 해야 한다(서버로 보내는 것만 빼고).
     * 끝난 턴을 재생할 때(`history`)는 말풍선만 남긴다 — 그 턴은 이미 끝났다.
     *
     * @param mode 그 턴을 **보낼 때의** 모드. 지금 선택된 모드가 아니다.
     * @param at   턴이 실제로 시작한 시각. live에서는 넘기지 않는다(= 지금).
     */
    function beginTurn(prompt, mode, at, auto, skill) {
        appendUserMessage(prompt, auto, skill);
        toolCallBuffer = [];
        if (replayMode === 'history') return;
        closePopup();
        $('skill-chip').classList.add('locked');     // 칩도 입력창의 잠금을 따른다(restoreIdleState가 푼다)
        turnRunning = true;
        turnMode = mode;
        turnSteerCount = 0;
        if (steerSupported) {
            // 광고한 연결 — 입력창을 열어 두고 전송 버튼을 "추가 지시"로 바꾼다(mid-turn-steering.html §08).
            // 칩은 계속 잠근다(스킬은 턴 단위 plugins라 턴 도중에 바꿀 수 없다 — D8).
            $('prompt-input').disabled = false;
            $('send-btn').classList.remove('hidden');
            $('send-btn').textContent = '추가 지시';
        } else {
            $('prompt-input').disabled = true;
            $('send-btn').classList.add('hidden');
        }
        $('stop-btn').classList.add('active');
        updatePlaceholder();
        // 채팅 모드는 도구/Phase 없이 단순 대화 — Progress 패널 숨김
        if (mode === 'agent') {
            tracker.start(at);
            agentsTracker.start();   // 새 턴 — 이전 서브에이전트 표시 초기화(첫 start 도착 시 노출)
        } else {
            tracker.hide();
            agentsTracker.hide();
        }
    }

    /**
     * 메시지 하나를 보낸다 — 입력창(`send`)과 이어가기 제안 버튼이 같은 경로를 탄다.
     * @returns 보냈는가
     */
    function submitPrompt(prompt, mode, auto, skill, settles) {
        // 연결이 끊긴 동안·복원 중에는 보내지 않는다 — 보내면 서버는 모르는데 화면만 실행 중으로
        // 잠기고 글은 지워져 사라졌다(세션 기록 설계 D15). 글은 입력창에 그대로 두고 연결 표시로 알린다.
        if (!serverConnected || restoring) {
            if (!auto) nudgeConnection();
            return false;
        }
        if (mode !== currentMode) {
            // 이어가기는 중단된 턴의 모드로 보낸다 — 선택된 모드도 그쪽으로 맞춰 화면과 실행이 갈리지 않게.
            applyMode(mode);
            vscode.postMessage({ type: 'mode_changed', mode });
        }
        applyContinueOffer(null);
        beginTurn(prompt, mode, undefined, !!auto, skill);
        const msg = { type: 'user_message', prompt, app: currentApp, mode };
        if (auto) msg.auto = true;
        if (skill) msg.skill = skill;            // 있을 때만(D9) — 슬래시는 서버가 붙인다
        // 추가 지시를 다시 보내는 메시지면 원래 칩 — 확장이 전송 결과와 함께 기록한다(서버로는 나가지 않는다).
        if (settles) msg.settles = settles;
        vscode.postMessage(msg);
        return true;
    }

    // ── 스킬: 카탈로그 · 칩 · `/` 팝업 (설계 docs/design/skills-ui.html §07·§10) ──

    const SKILL_ID_RE = /^(deepassist|mine):[a-z0-9][a-z0-9-]{0,47}$/;

    /** 서버 항목의 형식 검사 — 화면은 `deepassist:`·`mine:`만 그린다(D14: 내장 스킬은 보이지 않는다). */
    function isSkillItem(it) {
        return !!it && typeof it.id === 'string' && SKILL_ID_RE.test(it.id);
    }

    /** 말풍선 배지 — **id 접두에서만** 만든다. 카탈로그를 보면 재생(카탈로그 도착 전)과 live가 갈린다. */
    function skillBadge(skill) {
        if (typeof skill !== 'string' || !SKILL_ID_RE.test(skill)) return null;   // 디스크 사본에서 온 값일 수 있다
        const badge = document.createElement('div');
        badge.className = 'skill-badge';
        const name = document.createElement('span');
        name.textContent = '/' + skill.slice(skill.indexOf(':') + 1);
        const src = document.createElement('span');
        src.className = 'skill-badge-src';
        src.textContent = skill.startsWith('mine:') ? '내 스킬' : '기본';
        badge.append(name, src);
        return badge;
    }

    /**
     * 칩을 쓸 수 있는가 — 카탈로그나 서버 광고가 바뀔 때마다 이것 하나로 판정한다.
     * 기다리면 풀리는 상태(동기화 중)와 기다려도 안 풀리는 상태를 문구로 구분한다(§10 표).
     */
    function chipAvailability(id) {
        if (skillCatalog && skillCatalog.some((s) => s.id === id)) return { ok: true };
        if (skillCatalog === null) return { ok: false, reason: '서버 버전이 스킬을 지원하지 않습니다' };
        if (id.startsWith('deepassist:')) return { ok: false, reason: '서버에서 제거된 스킬입니다' };
        if (!userSkillsAccepted) return { ok: false, reason: '이 서버는 내 스킬을 받지 않습니다' };
        if (!skillSyncResult) return { ok: false, reason: '동기화 중…', waiting: true };
        const err = (skillSyncResult.errors || []).find((x) => 'mine:' + x.name === id);
        if (err) return { ok: false, reason: '거부: ' + err.reason };
        return { ok: false, reason: '내 스킬 폴더에 없습니다' };
    }

    function setChip(item) {
        chip = item ? { id: item.id, name: item.name || item.id.slice(item.id.indexOf(':') + 1),
                        description: item.description || '', argument_hint: item.argument_hint || '' } : null;
        const el = $('skill-chip');
        const ta = $('prompt-input');
        el.hidden = !chip;
        $('skill-chip-label').textContent = chip ? '/' + chip.name : '';
        el.setAttribute('aria-label', chip ? '선택한 스킬 /' + chip.name : '');
        // 첫 줄만 비운다(text-indent) — 줄바꿈 뒤 줄은 정상. jsdom은 레이아웃이 없어 너비가 0이면 글자 수로 어림한다.
        const w = chip ? (el.offsetWidth || 0) : 0;
        ta.style.textIndent = chip ? (w ? (w + 6) + 'px' : 'calc(' + (chip.name.length + 1) + 'ch + 2.4em)') : '';
        refreshChipState();
        syncChipScroll();
        updatePlaceholder();
    }

    /** 칩 상태를 화면에 반영 — 사용 불가면 흐리게 하고 사유를 설명 줄·툴팁에 둔다. */
    function refreshChipState() {
        const el = $('skill-chip');
        const desc = $('skill-desc');
        if (!chip) {
            el.classList.remove('unavailable');
            el.removeAttribute('title');
            desc.hidden = true;
            desc.textContent = '';
            return;
        }
        const av = chipAvailability(chip.id);
        if (av.ok) {
            const cur = skillCatalog.find((s) => s.id === chip.id);
            if (cur) Object.assign(chip, { description: cur.description || '', argument_hint: cur.argument_hint || '' });
        }
        el.classList.toggle('unavailable', !av.ok);
        if (av.ok) el.removeAttribute('title'); else el.title = av.reason;
        desc.classList.toggle('warn', !av.ok);
        desc.textContent = av.ok ? [chip.description, chip.argument_hint].filter(Boolean).join(' · ') : av.reason;
        desc.hidden = !desc.textContent;
    }

    function nudgeChip(reason) {
        const el = $('skill-chip');
        el.classList.remove('nudge');
        void el.offsetWidth;                     // 애니메이션을 처음부터 다시
        el.classList.add('nudge');
        const desc = $('skill-desc');
        desc.textContent = reason;
        desc.classList.add('warn');
        desc.hidden = false;
        setTimeout(() => el.classList.remove('nudge'), 1600);
    }

    /** textarea가 120px을 넘겨 스크롤되면 칩도 첫 줄과 함께 올라간다(래퍼가 잘라낸다) — 고정하면 다른 줄을 덮는다. */
    function syncChipScroll() {
        $('skill-chip').style.transform = 'translateY(' + (-$('prompt-input').scrollTop) + 'px)';
    }

    /** 높이 재계산은 여기 하나 — 코드가 값·들여쓰기를 바꾸면 input 이벤트가 없다. */
    function resizeInput() {
        const ta = $('prompt-input');
        ta.style.height = 'auto';
        ta.style.height = Math.min(ta.scrollHeight, 120) + 'px';
        syncChipScroll();
    }

    /** placeholder는 여기서만 조립한다 — 우선순위: 실행 중 추가 지시 > 칩의 인자 힌트 > 모드 문구(+ `/` 힌트). */
    function updatePlaceholder() {
        if (!modeApplied) return;                // 첫 applyMode 전에는 index.html의 정적 문구를 둔다
        const input = $('prompt-input');
        if (turnRunning && steerSupported) {
            // 실행 중에 보낸 글은 새 요청이 아니라 진행 중 작업에 주는 지시다(§15 Q1) — 문구로 가른다.
            input.placeholder = '추가 지시 — 진행 중인 작업에 바로 반영됩니다 (Enter 전송 · 새 요청은 턴이 끝난 뒤)';
            return;
        }
        if (chip) {
            input.placeholder = chip.argument_hint
                ? '인자 ' + chip.argument_hint + ' — 비워 두고 보내도 됩니다 (Enter 전송)'
                : '이 스킬에 줄 내용을 적거나 그대로 보내세요 (Enter 전송)';
            return;
        }
        const hint = visibleSkills().length ? ' · / 스킬' : '';
        input.placeholder = currentMode === 'chat'
            ? '💬 채팅 모드 — LLM과 대화 (Enter 전송' + hint + ')'
            : '🤖 에이전트 모드 — 자율 작업 수행 (Enter 전송' + hint + ')';
    }

    function visibleSkills() {
        return (skillCatalog || []).filter(isSkillItem);
    }

    /**
     * 내 스킬 동기화 결과(skills-ui.html §08) — 카탈로그를 기본 + 내 스킬로 바꾸고 칩을 다시 판정한다. 이 연결의 결과만 온다
     * (확장이 오래된 seq를 버리고, 다시 연 탭에는 session_init 뒤로 보낸다). 광고가 없는 연결이면 무시한다.
     */
    function handleSkillsSyncResult(p) {
        if (!userSkillsAccepted || !p || typeof p !== 'object') return;
        skillSyncResult = { ok: p.ok === true, errors: Array.isArray(p.errors) ? p.errors : [] };
        if (Array.isArray(p.skills)) skillCatalog = p.skills.filter(isSkillItem);
        refreshChipState();
        updatePlaceholder();
        if (popup.open) updatePopup();
    }

    /** `/` 팝업 바닥의 "＋ 새 스킬 만들기" — 확장이 gtas.newSkill을 실행한다(이름·설명 입력 → 템플릿 → 에디터). */
    function requestNewSkill() {
        closePopup();
        vscode.postMessage({ type: 'skill_action', action: 'new' });
    }

    function closePopup() {
        if (!popup.open) return;
        popup.open = false;
        popup.items = [];
        $('skill-popup').hidden = true;
        $('skill-popup').textContent = '';
        const ta = $('prompt-input');
        ta.setAttribute('aria-expanded', 'false');
        ta.removeAttribute('aria-activedescendant');
    }

    /** 첫 토큰이 `/…`이고 커서가 그 안이면 열고, 아니면 닫는다(§07 표). */
    function updatePopup() {
        const ta = $('prompt-input');
        const v = ta.value;
        // ⚠ `turnRunning`도 본다 — 추가 지시 턴에서는 입력창이 열려 있어 `disabled`만으로는 턴 도중 `/`로 팝업이 열린다(D8).
        if (chip || skillCatalog === null || ta.disabled || turnRunning || !v.startsWith('/')) {
            popup.suppressed = null;
            closePopup();
            return;
        }
        const ws = v.search(/\s/);
        const tokenEnd = ws === -1 ? v.length : ws;
        const caret = ta.selectionStart;
        const token = v.slice(1, tokenEnd);
        if (caret < 1 || caret > tokenEnd || token.includes('/') || popup.suppressed === token) {
            closePopup();
            return;
        }
        popup.suppressed = null;
        const q = token.toLowerCase();
        const ranked = [];
        for (const s of visibleSkills()) {
            const name = (s.name || '').toLowerCase();
            const desc = (s.description || '').toLowerCase();
            const rank = name.startsWith(q) ? 0 : name.includes(q) ? 1 : (q && desc.includes(q)) ? 2 : -1;
            if (rank >= 0) ranked.push({ s, rank });
        }
        ranked.sort((a, b) => a.rank - b.rank
            || (a.s.id.startsWith('mine:') ? 1 : 0) - (b.s.id.startsWith('mine:') ? 1 : 0)
            || (a.s.name || '').localeCompare(b.s.name || ''));
        const items = ranked.map((r) => r.s);
        const catalogEmpty = visibleSkills().length === 0;
        if (!items.length && !(catalogEmpty && v === '/')) {
            closePopup();                         // 일치 없음 — 그 토큰은 평문이다(경로 등)
            return;
        }
        popup.open = true;
        popup.items = items;
        popup.token = token;
        popup.tokenEnd = tokenEnd;
        popup.active = Math.min(popup.active, Math.max(items.length - 1, 0));
        renderPopup();
    }

    function renderPopup() {
        const box = $('skill-popup');
        box.textContent = '';
        const syncing = userSkillsAccepted && !skillSyncResult;
        if (!popup.items.length && !syncing) {
            const empty = document.createElement('div');
            empty.className = 'skill-opt empty';
            empty.textContent = '사용 가능한 스킬이 없습니다';
            box.appendChild(empty);
        }
        popup.items.forEach((s, i) => {
            const row = document.createElement('div');
            row.className = 'skill-opt' + (i === popup.active ? ' active' : '');
            row.id = 'skill-opt-' + i;
            row.setAttribute('role', 'option');
            row.setAttribute('aria-selected', i === popup.active ? 'true' : 'false');
            const head = document.createElement('div');
            head.className = 'skill-opt-head';
            const name = document.createElement('span');
            name.className = 'skill-opt-name';
            name.textContent = s.name || s.id;
            const badge = document.createElement('span');
            badge.className = 'skill-opt-badge';
            badge.textContent = s.id.startsWith('mine:') ? '내 스킬' : '기본';
            head.append(name, badge);
            if (s.argument_hint) {
                const hint = document.createElement('span');
                hint.className = 'skill-opt-hint';
                hint.textContent = s.argument_hint;
                head.appendChild(hint);
            }
            row.appendChild(head);
            if (s.description) {
                const desc = document.createElement('div');
                desc.className = 'skill-opt-desc';
                desc.textContent = s.description;
                row.title = s.description;
                row.appendChild(desc);
            }
            // mousedown — 입력창 포커스를 잃기 전에 고른다(blur가 팝업을 닫는다)
            row.addEventListener('mousedown', (e) => { e.preventDefault(); selectSkill(i); });
            row.addEventListener('mousemove', () => { if (popup.active !== i) { popup.active = i; renderPopup(); } });
            box.appendChild(row);
        });
        if (syncing) {
            // 내 스킬이 아직 오지 않았다 — 고를 수 없는 흐린 행(§07 "내 스킬 동기화 중")
            const wait = document.createElement('div');
            wait.className = 'skill-opt empty syncing';
            wait.textContent = '내 스킬 동기화 중…';
            box.appendChild(wait);
        }
        if (userSkillsAccepted) {
            // 서버가 내 스킬을 받을 때만 — 받지 않는 서버에서 만들라고 권하지 않는다.
            const add = document.createElement('div');
            add.className = 'skill-new';
            add.textContent = '＋ 새 스킬 만들기';
            add.addEventListener('mousedown', (e) => { e.preventDefault(); requestNewSkill(); });
            box.appendChild(add);
        }
        const foot = document.createElement('div');
        foot.className = 'skill-popup-foot';
        foot.textContent = popup.items.length ? '↑↓ 이동 · Enter 선택 · Esc 닫기'
            : (userSkillsAccepted ? 'Tab 새 스킬 · Esc 닫기' : 'Esc 닫기');
        box.appendChild(foot);
        box.hidden = false;
        const ta = $('prompt-input');
        ta.setAttribute('aria-expanded', 'true');
        if (popup.items.length) {
            ta.setAttribute('aria-activedescendant', 'skill-opt-' + popup.active);
            const act = $('skill-opt-' + popup.active);
            if (act && act.scrollIntoView) act.scrollIntoView({ block: 'nearest' });
        } else {
            ta.removeAttribute('aria-activedescendant');
        }
    }

    function selectSkill(i) {
        const s = popup.items[i];
        if (!s) return;
        const ta = $('prompt-input');
        // `/토큰`을 지우고 남은 본문은 그대로 — 커서는 본문 맨 앞
        ta.value = ta.value.slice(popup.tokenEnd).replace(/^ /, '');
        closePopup();
        setChip(s);
        ta.focus();
        ta.setSelectionRange(0, 0);
        resizeInput();
    }

    /** 칩을 `/이름` 텍스트로 되돌린다(커서 맨 앞 Backspace) — 되돌릴 수 있는 해제라 오입력 비용이 작다. */
    function releaseChipToText() {
        const ta = $('prompt-input');
        const name = chip.name;
        const rest = ta.value;
        setChip(null);
        ta.value = '/' + name + (rest ? ' ' + rest : '');
        ta.setSelectionRange(name.length + 1, name.length + 1);
        resizeInput();
        updatePopup();
    }

    /**
     * 키 처리(§10 순서). 처리했으면 true — 호출부는 기존 Enter 경로로 가지 않는다.
     * ① 팝업이 열려 있고 IME 조합 중 → 아무것도 하지 않는다(조합 확정만, 전송되지 않게)
     * ② 팝업이 열려 있고 고를 행이 있으면 ↑↓·Enter·Tab·Esc / 고를 행이 없으면 Esc만
     * ③ 팝업이 닫혀 있고 칩이 있고 커서 맨 앞 · 선택 없음 · 조합 아님 → Backspace가 칩을 텍스트로 되돌린다
     * ④ 그 밖은 기존 경로(Enter = 전송) 그대로
     */
    function handleSkillKey(e) {
        const ta = $('prompt-input');
        if (popup.open) {
            if (e.isComposing || e.keyCode === 229) return true;
            if (e.key === 'Escape') {
                e.preventDefault();
                popup.suppressed = popup.token;
                closePopup();
                return true;
            }
            if (popup.items.length) {
                if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
                    e.preventDefault();
                    const n = popup.items.length;
                    popup.active = (popup.active + (e.key === 'ArrowDown' ? 1 : n - 1)) % n;
                    renderPopup();
                    return true;
                }
                if ((e.key === 'Enter' && !e.shiftKey) || e.key === 'Tab') {
                    e.preventDefault();
                    selectSkill(popup.active);
                    return true;
                }
            } else if (e.key === 'Tab' && userSkillsAccepted) {
                // 고를 행이 없을 때 "새 스킬 만들기"는 Tab·클릭으로만 — Enter는 가로채지 않는다(§07 빈 카탈로그)
                e.preventDefault();
                requestNewSkill();
                return true;
            }
            return false;
        }
        // 잠긴 칩(턴 도중)은 되돌리지 않는다 — 추가 지시 턴에서는 입력창이 열려 있어 `disabled`만으로는 막히지 않는다.
        if (chip && e.key === 'Backspace' && !e.isComposing && !ta.disabled && !turnRunning
                && ta.selectionStart === 0 && ta.selectionEnd === 0) {
            e.preventDefault();
            releaseChipToText();
            return true;
        }
        return false;
    }

    function send() {
        const input = $('prompt-input');
        const prompt = input.value.trim();
        if (turnRunning && steerSupported) {
            // 실행 중 — 새 턴이 아니라 추가 지시다(§08 전송 분기). 실패하면 글을 입력창에 남긴다(D15 규칙).
            if (!submitSteer(prompt)) return;
            input.value = '';
            resizeInput();
            return;
        }
        // 판단은 **칩 상태**로 한다(팝업 상태가 아니다) — 본문 없이 스킬만 보내는 것은 유효하다.
        if (!prompt && !chip) return;
        if (chip) {
            const av = chipAvailability(chip.id);
            if (!av.ok) { nudgeChip(av.reason); return; }
        }
        closePopup();
        if (!submitPrompt(prompt, currentMode, false, chip ? chip.id : undefined)) return;
        input.value = '';
        setChip(null);                           // 칩은 본문과 같은 규칙(D5) — 실제로 나갔을 때만 비운다
        resizeInput();
    }

    // ── 실행 중 추가 지시 (설계 docs/design/mid-turn-steering.html §08·§09) ──
    //
    // 추가 지시는 새 사용자 말풍선이 아니라 **현재 에이전트 타임라인의 세그먼트**(`.steer-seg`)다. 말풍선을 새로 세우면
    // `agent-current`가 그 위에 남아 이후 에이전트 텍스트가 추가 지시보다 위에 쌓인다. `.agent-seg`가 아니므로 복사·
    // mdSource·"마지막 세그먼트와 같으면 무시" 판정에서 구조상 빠진다(test/chat-steer.test.js가 고정).
    // 상태는 **앞으로만** 간다(§09) — 늦게 온 프레임이 종결된 칩을 되돌리지 않는다. `agent_complete.steers`가 최종이다.

    const STEER_ORDER = { sending: 0, accepted: 1, queued: 2, started: 3, completed: 4, dropped: 4, rejected: 4 };
    const STEER_TERMINAL = new Set(['completed', 'dropped', 'rejected']);
    /** 거절 사유 가운데 "다음 메시지로 보낸다"로 처리하는 것(§09 표). */
    const STEER_DEFER = new Set(['turn_ending', 'not_running']);
    const STEER_REJECT_WHY = {
        disconnected: '연결 끊김', too_long: '너무 깁니다', too_many: '이 턴의 상한을 넘었습니다',
        unsupported: '서버가 지원하지 않습니다', bad_id: '형식 오류', stopped: '중지됨',
    };

    function steerLabel(state, reason) {
        switch (state) {
            case 'sending': return '보내는 중';
            case 'accepted': case 'queued': return '대기';          // accepted는 "반영됨"이 아니다(§06)
            case 'started': case 'completed': return '전달됨';
            case 'dropped':
                return reason === 'stopped' ? '반영되지 않음 — 중지됨'
                    : reason === 'disconnected' ? '반영되지 않음 — 연결 끊김' : '반영되지 않음';
            case 'rejected':
                if (STEER_DEFER.has(reason)) return '다음 메시지로 보냄';
                return '보내지 못함' + (STEER_REJECT_WHY[reason] ? ' — ' + STEER_REJECT_WHY[reason] : '');
            default: return String(state || '');
        }
    }

    /** CLI `uuid`로 그대로 쓰인다(서버 `_ID_RE`: 영숫자·`-` 8~64자). */
    function newSteerId() {
        const c = window.crypto;
        if (c && typeof c.randomUUID === 'function') return c.randomUUID();
        if (c && typeof c.getRandomValues === 'function') {
            const a = new Uint8Array(16);
            c.getRandomValues(a);
            return Array.from(a, (b) => b.toString(16).padStart(2, '0')).join('');
        }
        let s = '';
        while (s.length < 32) s += Math.random().toString(16).slice(2);
        return s.slice(0, 32);
    }

    function findSteerSeg(id) {
        return chatMessages.querySelector(`.steer-seg[data-steer-id="${CSS.escape(String(id))}"]`);
    }

    /** composer 아래 한 줄 안내 — 다음 입력에서 사라진다. 대화에 남기지 않는다(재생과 무관한 입력 안내다). */
    function steerHint(text) {
        const el = $('steer-hint');
        if (!el) return;
        el.textContent = text;
        el.hidden = false;
    }
    function hideSteerHint() {
        const el = $('steer-hint');
        if (el && !el.hidden) { el.hidden = true; el.textContent = ''; }
    }

    /**
     * 추가 지시 하나를 보낸다(§08 전송 분기). 보냈으면 true — 호출자가 그때만 입력창을 비운다.
     * 본문 텍스트만 싣는다(D8): 칩이 있으면 거부하고, `/`로 시작하면 CLI가 슬래시 명령으로 읽어 `later`로 미루므로 막는다.
     */
    function submitSteer(text, settles) {
        if (!text) return false;
        if (chip) { nudgeChip('실행 중에는 스킬을 쓸 수 없습니다 — 턴이 끝난 뒤 보내세요'); return false; }
        if (text.startsWith('/')) {
            // 코딩 대화에는 `/src/a.ts …`처럼 경로로 시작하는 본문이 흔하다 — 우회법을 함께 적는다.
            steerHint('추가 지시는 /로 시작할 수 없습니다(명령으로 읽힙니다) — 앞에 한 단어를 붙여 보내세요. 예: "파일 /src/a.ts도 봐 줘"');
            return false;
        }
        if (!serverConnected || restoring) { nudgeConnection(); return false; }
        const maxChars = Number(steerLimits.max_chars) || 0;
        if (maxChars && text.length > maxChars) {
            steerHint(`추가 지시가 너무 깁니다 — 최대 ${maxChars}자 (지금 ${text.length}자)`);
            return false;
        }
        const maxPer = Number(steerLimits.max_per_turn) || 0;
        if (maxPer && turnSteerCount >= maxPer) {
            steerHint(`이 턴에는 추가 지시를 더 보낼 수 없습니다 — 최대 ${maxPer}건`);
            return false;
        }
        const id = newSteerId();
        appendSteerSegment(id, text, turnMode, 'sending');
        turnSteerCount += 1;
        const msg = { type: 'user_steer', id, prompt: text };
        if (settles) msg.settles = settles;          // "다시 보내기"로 보낸 경우 원래 칩
        vscode.postMessage(msg);
        return true;
    }

    /**
     * 추가 지시 세그먼트를 현재 타임라인 끝에 세운다. live(`submitSteer`)와 재생(`replayOne`)이 같은 함수를 쓴다.
     * 본문은 마크다운이 아니라 텍스트로 넣는다 — 사용자가 친 글이고 `md-body` 표면이 아니다.
     * @param mode 그 턴을 보낼 때의 모드 — 보류분을 다음 메시지로 보낼 때 쓴다.
     */
    function appendSteerSegment(id, text, mode, state, reason) {
        const seg = document.createElement('div');
        seg.className = 'steer-seg';
        seg.dataset.steerId = String(id);
        seg.dataset.text = text;
        seg.dataset.mode = mode || '';
        const head = document.createElement('div');
        head.className = 'steer-head';
        const label = document.createElement('span');
        label.className = 'steer-label';
        label.textContent = '↳ 추가 지시';
        const st = document.createElement('span');
        st.className = 'steer-state';
        head.append(label, st);
        const body = document.createElement('div');
        body.className = 'steer-text';
        body.textContent = text;
        seg.append(head, body);
        ensureTimeline().appendChild(seg);
        renderSteerState(seg, state || 'sending', reason);
        scrollToBottom();
        return seg;
    }

    /** 칩의 표시를 상태에 맞춘다 — 순서 검사 없이. 종결 상태 가운데 되살릴 수 있는 것에는 "다시 보내기"를 붙인다. */
    function renderSteerState(seg, state, reason) {
        seg.dataset.state = state;
        if (reason) seg.dataset.reason = reason; else delete seg.dataset.reason;
        const st = seg.querySelector('.steer-state');
        st.className = 'steer-state st-' + state;
        st.textContent = steerLabel(state, reason);
        const resendable = state === 'dropped' || (state === 'rejected' && !STEER_DEFER.has(reason));
        setSteerResend(seg, resendable);
    }

    function setSteerResend(seg, on) {
        const old = seg.querySelector('.steer-resend');
        if (!on) { if (old) old.remove(); return; }
        if (old) return;
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'steer-resend';
        btn.textContent = '다시 보내기';
        btn.addEventListener('click', (e) => { e.stopPropagation(); resendSteer(seg); });
        seg.querySelector('.steer-head').appendChild(btn);
    }

    /** 종결된 뒤 한 번 더 바꾸는 표시(보냈다 · 못 보냈다) — 상태 기계 밖의 메모다. */
    function setSteerNote(seg, text, withResend) {
        const st = seg.querySelector('.steer-state');
        st.textContent = text;
        setSteerResend(seg, withResend);
    }

    /**
     * 상태 전이(§09). 앞으로 가는 전이만 받는다 — 같은 상태의 재통지는 무해, 역행은 서버 버그라 버리고 1회 경고한다.
     * @returns 반영했는가
     */
    function applySteerState(seg, state, reason) {
        const next = STEER_ORDER[state];
        if (next === undefined) return false;
        const cur = seg.dataset.state || 'sending';
        const curOrder = STEER_ORDER[cur] === undefined ? 0 : STEER_ORDER[cur];
        if (STEER_TERMINAL.has(cur) || next < curOrder || (next === curOrder && state === cur)) {
            if (next < curOrder && !steerOrderWarned) {
                steerOrderWarned = true;
                console.warn('[DeepAssist] 추가 지시 상태가 역행했다 — 버린다:', cur, '→', state, seg.dataset.steerId);
            }
            return false;
        }
        renderSteerState(seg, state, reason);
        return true;
    }

    function handleSteerStatus(p) {
        const id = p && p.id;
        if (!id) return;
        const seg = findSteerSeg(id);
        if (!seg) return;                       // 모르는 id — 닫힌 턴에 늦게 온 프레임의 재생 등. 무해.
        applySteerState(seg, p.state, p.reason);
        // turn_ending·not_running("다음 메시지로 보냄")을 언제 보낼지는 확장이 정한다 — 턴이 끝났으면 곧바로, 아니면
        // 그 턴의 agent_complete 뒤(`steer_resend`). 여기서 보내지 않는다: 보낸 결과가 이 탭에만 남으면 다시 연 탭과 갈린다.
    }

    /** `agent_complete.steers` — 이 턴에 받은 추가 지시의 최종 상태. 항목이 없으면 아무것도 하지 않는다. */
    function finalizeSteers(steers) {
        if (!Array.isArray(steers)) return;
        steers.forEach((s) => {
            if (!s || !s.id) return;
            const seg = findSteerSeg(s.id);
            if (seg) applySteerState(seg, s.state, s.reason);
        });
    }

    /**
     * 미종결 칩 마감(§08) — 한 함수로. 호출처: 턴 종료(`steers` 적용 뒤 잔여) · 끊김 · 턴 도중 session_init.
     * @param includeSending 서버의 답을 아직 못 받은 칩(`sending`)까지 닫는가. 턴 종료에서는 두어 그 답(`not_running`)을
     *   기다리고, 끊김·새 세션에서는 그 답이 오지 않으므로 닫는다.
     */
    function closeOpenSteers(reason, includeSending) {
        chatMessages.querySelectorAll('.steer-seg').forEach((seg) => {
            const cur = seg.dataset.state || 'sending';
            if (STEER_TERMINAL.has(cur)) return;
            if (cur === 'sending' && !includeSending) return;
            renderSteerState(seg, 'dropped', reason);
        });
    }

    /** 확장이 모아 보낸 보류분(경우 C) — 그 턴의 모드로 새 메시지 하나를 보낸다. 재생 중에는 오지 않는다(ONE_SHOT). */
    function handleSteerResend(p) {
        const ids = (Array.isArray(p.ids) ? p.ids : []).map(String);
        const prompt = String(p.prompt || '');
        if (replayMode || ids.length === 0) return;
        const settles = { ids, how: 'deferred' };
        const ok = !!prompt && !turnRunning && submitPrompt(prompt, p.mode === 'chat' ? 'chat' : 'agent', false, undefined, settles);
        // 보냈으면 확장이 그 결과(steer_settled)를 돌려준다. 이 탭이 보낼 수 없었으면(끊김 · 복원 중 · 다른 턴이 도는 중)
        // 그 사실도 확장이 기록해야 한다 — 이 탭에만 표시하면 다시 연 탭에서는 "다음 메시지로 보냄"에 멈춘다.
        if (!ok) vscode.postMessage({ type: 'steer_resend_failed', ids, how: 'deferred' });
    }

    /** 확장이 기록한 처리 결과(`steer_settled`) — 칩의 종결 상태는 그대로 두고 표시와 "다시 보내기" 버튼만 바꾼다. */
    function handleSteerSettled(p) {
        const ids = Array.isArray(p.ids) ? p.ids : [];
        const sent = p.sent === true;
        const note = sent ? (p.how === 'manual' ? '다시 보냄 ✓' : '다음 메시지로 보냄 ✓')
            : (p.how === 'stopped' ? '보내지 않음 — 중지됨' : '보내지 못함');
        ids.map(findSteerSeg).filter(Boolean).forEach((seg) => setSteerNote(seg, note, !sent));
    }

    /**
     * "다시 보내기" — 턴이 돌고 있으면 새 추가 지시로(새 id), 아니면 지금 모드의 새 메시지로. 결과 표시는 확장의
     * `steer_settled`가 한다(보냈다고 이 탭만 바꾸면 다시 연 탭에 버튼이 되살아나 같은 지시를 두 번 보낼 수 있었다).
     */
    function resendSteer(seg) {
        const text = seg.dataset.text || '';
        if (!text) return;
        const settles = { ids: [seg.dataset.steerId], how: 'manual' };
        if (turnRunning && steerSupported) submitSteer(text, settles);
        else if (!turnRunning) submitPrompt(text, currentMode, false, undefined, settles);
    }

    // ── 이어가기 제안 (세션 기록 설계 D14) ──
    let continueOffer = null;
    function applyContinueOffer(offer) {
        continueOffer = offer && offer.active ? offer : null;
        const box = $('continue-offer');
        if (!box) return;
        box.hidden = !continueOffer;
        $('continue-offer-reason').textContent = continueOffer && continueOffer.reason
            ? `자동으로 이어가지 않은 이유: ${continueOffer.reason}` : '';
    }
    $('continue-offer-btn').addEventListener('click', () => {
        if (!continueOffer || turnRunning) return;
        // 누르면 같은 고정 문구를 **일반 메시지로** 보낸다 — 사용자가 고른 것이다.
        submitPrompt(continueOffer.prompt, continueOffer.mode || currentMode);
    });

    /**
     * 확장이 보낸 제안. auto면 **여기서** 안전장치 ④를 본다 — 입력창은 이 스레드의 상태라, 확장이
     * 보고를 받아 판단하면 그 왕복 사이의 타이핑과 경합한다. 비었고 보낼 수 있으면 곧바로 보내고,
     * 아니면 이유를 단 제안으로 내린다.
     */
    function handleContinueOffer(offer) {
        if (offer && offer.active && offer.auto) {
            const typing = !!$('prompt-input').value.trim() || !!chip;   // 칩만 있어도 쓰는 중이다
            if (!typing && !turnRunning
                    && submitPrompt(offer.prompt, offer.mode || currentMode, true)) return;
            offer = { ...offer, auto: false,
                reason: typing ? '입력창에 작성 중인 글이 있습니다' : '지금은 보낼 수 없습니다' };
            // 확장이 저장한 제안(다시 연 탭용)에 실제 이유를 남긴다.
            vscode.postMessage({ type: 'continue_declined', reason: offer.reason });
        }
        applyContinueOffer(offer);
    }

    $('send-btn').addEventListener('click', send);
    $('stop-btn').addEventListener('click', () => {
        vscode.postMessage({ type: 'stop_request' });
    });

    $('prompt-input').addEventListener('keydown', (e) => {
        if (handleSkillKey(e)) return;           // 팝업·칩이 처리했다(§10 키 처리 순서)
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            // IME 조합 중의 Enter는 조합 확정이지 전송이 아니다. 기본 경로는 그대로 두되(오발송이 busy나 새 턴으로 끝난다)
            // 추가 지시는 곧바로 모델 큐에 들어가고 철회가 없으므로 여기서 거른다(mid-turn-steering.html §08 IME).
            if (turnRunning && steerSupported && (e.isComposing || e.keyCode === 229)) return;
            send();
        }
    });

    // 자동 높이 조절 + `/` 팝업
    $('prompt-input').addEventListener('input', () => {
        resizeInput();
        updatePopup();
        hideSteerHint();
    });
    $('prompt-input').addEventListener('keyup', (e) => {
        if (e.key === 'ArrowLeft' || e.key === 'ArrowRight' || e.key === 'Home' || e.key === 'End') updatePopup();
    });
    $('prompt-input').addEventListener('click', () => updatePopup());
    $('prompt-input').addEventListener('blur', () => closePopup());
    $('prompt-input').addEventListener('scroll', () => syncChipScroll());
    $('skill-chip-x').addEventListener('click', () => {
        if ($('skill-chip').classList.contains('locked')) return;
        setChip(null);
        $('prompt-input').focus();
    });
    $('skill-chip-x').addEventListener('keydown', (e) => {
        if (['Backspace', 'Delete', 'Escape'].includes(e.key) && !$('skill-chip').classList.contains('locked')) {
            e.preventDefault();
            setChip(null);
            $('prompt-input').focus();
        }
    });

    // 헤더 액션
    $('reset-chat-btn').addEventListener('click', () => {
        closePopup();
        clearMessages();
        applyContinueOffer(null);
        vscode.postMessage({ type: 'reset_chat' });
    });
    $('conversations-btn').addEventListener('click', () => {
        vscode.postMessage({ type: 'show_conversations' });
    });
    $('open-settings-btn').addEventListener('click', () => {
        vscode.postMessage({ type: 'open_settings' });
    });

    // ── Collapsible 섹션 (progress, findings 등) ──
    // header 클릭으로 본문 접고 펼침. vscode.setState()로 상태 영속화 — 다음 webview
    // 라이프사이클(reload)에서도 펼침/접힘 유지.
    function getCollapsedState() {
        const s = vscode.getState() || {};
        return s.collapsedSections || {};
    }
    function setCollapsedState(id, collapsed) {
        const s = vscode.getState() || {};
        s.collapsedSections = s.collapsedSections || {};
        s.collapsedSections[id] = collapsed;
        vscode.setState(s);
    }
    function attachCollapsibleHandlers(root) {
        const headers = (root || document).querySelectorAll('.collapsible-header');
        const saved = getCollapsedState();
        headers.forEach((header) => {
            if (header.dataset.collapsibleBound === '1') return;
            header.dataset.collapsibleBound = '1';
            const section = header.closest('.collapsible-section');
            if (!section) return;
            const id = header.dataset.toggleSection || section.id || 'unknown';
            // 저장된 상태 복원
            if (saved[id]) section.classList.add('collapsed');
            header.addEventListener('click', (e) => {
                // 헤더 안의 인터랙티브 자식(필터 버튼 등)은 자체 stopPropagation 처리
                if (e.target.closest('.ff-btn')) return;
                section.classList.toggle('collapsed');
                setCollapsedState(id, section.classList.contains('collapsed'));
            });
        });
    }
    // 페이지 초기화 시점에 정적 collapsible(progress-section 등)에 핸들러 부착
    attachCollapsibleHandlers();

    // 초기 상태 알림
    vscode.postMessage({ type: 'webview_ready' });
})();
