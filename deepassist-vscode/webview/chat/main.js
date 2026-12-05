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
    const { ProgressTracker, AgentsTracker, TurnStatus, formatDuration } = window.GtasProgress;
    const { render: mdRender, renderUser, escapeHtml } = window.GtasMarkdown;

    /** 마크다운을 컨테이너에 렌더한다.
     *  ⚠ **마크다운 본문은 반드시 이 함수(또는 템플릿의 `md-body` 클래스)로만 넣는다.**
     *  `theme.css`의 전역 리셋(`* { padding: 0 }`)이 `ul/ol` 들여쓰기를 지우기 때문에,
     *  본문 타이포그래피(목록 들여쓰기·문단 여백·표 테두리·긴 토큰 줄바꿈)는 전부
     *  `styles.css`의 `.md-body` 규칙이 되살린다. 클래스가 빠지면 `list-style-position:
     *  outside` 마커가 패딩 0인 콘텐츠 박스 **왼쪽 바깥**(= 말풍선 밖)에 그려진다.
     *  실제로 v0.1.36에서 본문이 `.message-content` → `.agent-seg`로 옮겨가며 규칙이
     *  적용 대상에서 빠져 불렛·번호가 사이드바 가장자리로 튀어나갔다. */
    function mdInto(el, text, render) {
        el.classList.add('md-body');
        el.innerHTML = (render || mdRender)(text);
        return el;
    }

    const $ = (id) => document.getElementById(id);
    const chatMessages = $('chat-messages');
    // 이 턴이 아직 돌고 있는가. DOM 상태(입력창 disabled)로 유추하지 않는다 — 승인 카드 등
    // 다른 이유로도 disabled가 걸려 "진행 중"을 오판한다.
    let turnRunning = false;
    const WEBVIEW_ERROR_REPORT_MAX = 5;
    let webviewErrorsReported = 0;
    const progressContainer = $('progress-panel');
    const tracker = new ProgressTracker(progressContainer);
    // 실행 중 서브에이전트 라이브 패널(서버 agent_activity 관측 뷰).
    const agentsTracker = new AgentsTracker($('agents-panel'));
    // 입력창 위 상태 줄 — "지금 무엇을 하는가"의 단일 판단. 진행 패널 아바타는 그 판단을 받아 그린다.
    const turnStatus = new TurnStatus($('turn-status'), (activity) => tracker.setActivity(activity));
    /**
     * 이 턴이 시작한 시각과 오류 프레임을 받았는가 — 턴 끝 표시 줄(`appendTurnEnd`)의 재료.
     * `beginTurn`이 **재생 모드와 무관하게** 세운다(끝난 턴의 재생에도 걸린 시간을 적어야 한다).
     */
    let turnStartedAt = null;
    let turnErrored = false;

    let apps = [];
    let currentApp = '';
    let currentMode = 'agent'; // 'agent' | 'chat' — vscode.setState로 영속
    let toolCallBuffer = [];
    /** modified_file_diff 메시지로 누적되는 파일별 unified diff.
     *  agent_complete 시 buildModifiedFiles가 이 데이터를 사용해 인라인 diff 렌더.
     *  같은 파일 다회 수정 시 마지막 diff만 보존. clearMessages가 비움. */
    let pendingDiffs = {};
    /** 이 턴이 고친 파일의 묶음(`turn_changes{set, files}`) — 턴을 닫는 통지 앞에 온다. 카드를 그릴 때 쓰고 비운다(ADR-0019). */
    let pendingChanges = null;
    /** 아직 되돌릴 수 있는 묶음의 id. 확장이 ready 때 리플레이 **앞에** 보낸다 — 없는 묶음의 카드는 버튼이 비활성이다. */
    let aliveSets = new Set();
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
    let attachedLabels = {};   // 경로 → 칩 이름(붙여넣은 이미지는 "붙여넣은 이미지 n" — 파일 이름이 uuid다)

    // ── 이미지 입력(설계 docs/design/image-input.html 2·3단계) ──
    // 서버가 `session_init.config.image_input`을 광고한 연결에서만 붙여넣은 이미지를 가로챈다. 여기서는 긴 변·바이트 상한에
    // 맞춰 줄이기만 하고, 저장(PC 전역 저장소) · 모델 판정은 확장이 한다 — 결과는 `paste_image_result`로 온다. 텍스트 붙여넣기는
    // 건드리지 않는다. 광고가 없으면 가로채지 않고 안내만 한다.
    let imageInput = null;             // {max_bytes, max_edge, media_types} — 값의 SSOT는 서버 config.py
    let pasteToken = 0;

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
                if (msg.payload && msg.payload.mode) applyMode(msg.payload.mode);
                break;
            case 'connection_state':
                applyConnectionInfo(msg.payload);
                break;
            case 'continue_offer':
                handleContinueOffer(msg.payload);
                break;
            case 'error':
                if (!msg.payload || msg.payload.code !== 'busy') turnErrored = true;
                appendErrorCard(msg.payload || {});
                break;
            case 'status_update':
                if (msg.payload.ui_visible !== false && msg.payload.transient !== true) {
                    appendStatusLine(msg.payload.message);
                }
                feedPanel(() => tracker.onStatus(msg.payload));
                feedPanel(() => turnStatus.onStatus(msg.payload));
                break;
            case 'phase_enter':
                feedPanel(() => tracker.onPhaseEnter(msg.payload));
                break;
            case 'phase_exit':
                feedPanel(() => tracker.onPhaseExit(msg.payload));
                break;
            case 'progress_update':
                feedPanel(() => tracker.onProgress(msg.payload));
                break;
            case 'tool_call_start':
                handleToolCallStart(msg.payload);
                feedPanel(() => turnStatus.onToolStart(msg.payload));
                break;
            case 'tool_call_update':
                feedPanel((at) => tracker.onToolCall(msg.payload, at));
                feedPanel(() => turnStatus.onToolEnd(msg.payload));
                if (!handleToolCallEnd(msg.payload)) {
                    toolCallBuffer.push(msg.payload);
                }
                break;
            case 'finding_added':
                appendFinding(msg.payload);
                break;
            case 'agent_text':
                handleAgentText(msg.payload);
                feedPanel(() => turnStatus.onText(msg.payload));
                if (msg.payload && msg.payload.is_final) {
                    feedPanel(() => tracker.onAgentText(msg.payload));
                }
                break;
            case 'agent_activity':
                feedPanel((at) => agentsTracker.onActivity(msg.payload, at));
                feedPanel(() => turnStatus.onAgentActivity(msg.payload));
                if (msg.payload && msg.payload.event === 'end') {
                    appendSubagentSummary(msg.payload);
                }
                break;
            case 'agent_complete':
                handleAgentComplete(msg.payload);
                break;
            case 'steer_status':
                handleSteerStatus(msg.payload || {});
                break;
            case 'steer_resend':
                handleSteerResend(msg.payload || {});
                break;
            case 'steer_settled':
                handleSteerSettled(msg.payload || {});
                break;
            case 'modified_file_diff':
                pendingDiffs[msg.payload.file_path] = msg.payload.diff;
                break;
            case 'turn_changes':
                pendingChanges = msg.payload || null;
                if (!replayMode && pendingChanges && pendingChanges.set) aliveSets.add(pendingChanges.set);
                break;
            case 'change_sets':
                aliveSets = new Set((msg.payload && msg.payload.alive) || []);
                chatMessages.querySelectorAll('.modified-file-card').forEach(refreshFileCard);
                break;
            case 'modified_file_reverted':
                handleModifiedFileReverted(msg.payload || {});
                break;
            case 'modified_file_unreverted':
                handleModifiedFileUnreverted(msg.payload || {});
                break;
            case 'approval_request':
                handleApprovalRequest(msg.payload);
                break;
            case 'approval_ack':
                handleApprovalAck(msg.payload || {});
                break;
            case 'approval_resolved':
                handleApprovalResolved(msg.payload || {});
                break;
            case 'clarification_request':
                handleClarificationRequest(msg.payload);
                break;
            case 'clarification_ack':
                handleClarificationAck(msg.payload || {});
                break;
            case 'input_result':
                handleInputResult(msg.payload || {});
                break;
            case 'focus_input':
                $('prompt-input').focus();
                break;
            case 'prompt_history':
                applyPromptHistory(msg.payload);
                break;
            case 'tab_info':
                applyTabInfo(msg.payload || {});
                break;
            case 'tab_notice':
                showTabNotice(msg.payload || {});
                break;
            case 'history_list':
                if (historyPanel) historyPanel.setList(msg.payload || {});
                break;
            case 'history_result':
                if (historyPanel) historyPanel.onResult(msg.payload || {});
                break;
            case 'history_changed':
                if (historyPanel) historyPanel.onChanged();
                break;
            case 'history_show':
                if (historyPanel) historyPanel.show();
                break;
            case 'app_switched':
                setActiveApp(msg.payload.app);
                break;
            case 'reset_chat':
                clearMessages();
                break;
            case 'context_update':
                attachedPaths = (msg.payload && msg.payload.attached_paths) || [];
                for (const p of Array.from(pathThumbs.keys())) {
                    if (!attachedPaths.includes(p)) pathThumbs.delete(p);
                }
                attachedSnippets = (msg.payload && msg.payload.attached_snippets) || [];
                attachedLabels = (msg.payload && msg.payload.labels && typeof msg.payload.labels === 'object')
                    ? msg.payload.labels : {};
                renderContextBar();
                break;
            case 'paste_image_result':
                handlePasteImageResult(msg.payload || {});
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

        closeUnansweredRequests(open ? new Set(open.pending || []) : null);

        if (failed.length > 0) {
            appendStatusLine(`⚠ 대화 일부를 복원하지 못했습니다 (${failed.length}건)`);
        }
        scrollToBottom(true);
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
                    appendSteerSegment(entry.steer, entry.text, entry.mode, 'sending');
                    break;
                }
                if (replayMode === 'resume' && ctx.begun) {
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
        $('context-count').textContent = ' · ' + (attachedPaths.length + attachedSnippets.length);

        const parts = [];
        for (const p of attachedPaths) {
            const label = typeof attachedLabels[p] === 'string' && attachedLabels[p] ? attachedLabels[p] : basename(p);
            const thumb = pathThumbs.get(p);
            const icon = thumb
                ? `<img class="ctx-thumb" src="${escapeHtml(thumb)}" alt="">`
                : (IMAGE_NAME.test(p) ? '🖼' : '📎');
            parts.push(
                `<span class="ctx-chip" data-role="attached" data-path="${escapeHtml(p)}" title="${escapeHtml(p)}">
                    <span class="ctx-icon">${icon}</span>
                    <span class="ctx-name">${escapeHtml(label)}</span>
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

    // ── 이미지 붙여넣기 · 파일 추가 ──
    const IMAGE_NAME = /\.(png|jpe?g|gif|webp)$/i;

    function parseImageInput(config) {
        if (!config || config.image_input !== true) return null;
        const lim = (config.image_limits && typeof config.image_limits === 'object') ? config.image_limits : {};
        const maxBytes = Number(lim.max_bytes);
        if (!Number.isFinite(maxBytes) || maxBytes <= 0) return null;
        const maxEdge = Number(lim.max_edge);
        return {
            max_bytes: maxBytes,
            max_edge: Number.isFinite(maxEdge) && maxEdge > 0 ? maxEdge : 2000,
            media_types: Array.isArray(lim.media_types) && lim.media_types.length
                ? lim.media_types.filter((t) => typeof t === 'string')
                : ['image/png', 'image/jpeg', 'image/gif', 'image/webp'],
        };
    }

    /** 입력창 아래 한 줄 — 붙여넣기 · 파일 추가의 결과. 대화에 남기지 않는다. 다음 입력에서 사라진다. */
    function attachHint(text, warn) {
        const el = $('attach-hint');
        if (!el) return;
        el.textContent = text;
        el.classList.toggle('warn', !!warn);
        el.hidden = false;
    }
    function hideAttachHint() {
        const el = $('attach-hint');
        if (el && !el.hidden) { el.hidden = true; el.textContent = ''; }
    }

    function blobToBase64(blob) {
        return new Promise((resolve, reject) => {
            const r = new FileReader();
            r.onload = () => resolve(String(r.result || '').replace(/^data:[^,]*,/, ''));
            r.onerror = () => reject(r.error || new Error('읽기 실패'));
            r.readAsDataURL(blob);
        });
    }

    function canvasBlob(canvas, type, quality) {
        return new Promise((resolve) => canvas.toBlob((b) => resolve(b), type, quality));
    }

    /**
     * 이미지 파일 → {media_type, data(base64), width, height, thumb} 또는 {error}. 긴 변이 `max_edge`를 넘거나 바이트가 상한을
     * 넘거나 형식이 목록 밖이면 canvas로 다시 그린다(PNG → 넘으면 JPEG 품질을 낮춘다). 아니면 원본 그대로 보낸다(화질 유지).
     * CLI도 긴 변 2000px로 줄이므로 그보다 크게 보내는 것은 전송 낭비다(0단계 실측). 테스트는 `window.deepassistImageEncoder`로
     * 갈아끼운다(jsdom에는 canvas가 없다).
     */
    async function defaultImageEncoder(file, limits) {
        const bitmap = await createImageBitmap(file);
        const w = bitmap.width, h = bitmap.height;
        const scale = Math.min(1, limits.max_edge / Math.max(w, h));
        const thumb = makeThumb(bitmap);
        if (scale === 1 && file.size <= limits.max_bytes && limits.media_types.includes(file.type)) {
            return { media_type: file.type, data: await blobToBase64(file), width: w, height: h, thumb };
        }
        const canvas = document.createElement('canvas');
        canvas.width = Math.max(1, Math.round(w * scale));
        canvas.height = Math.max(1, Math.round(h * scale));
        canvas.getContext('2d').drawImage(bitmap, 0, 0, canvas.width, canvas.height);
        let blob = await canvasBlob(canvas, 'image/png');
        let type = 'image/png';
        for (const q of [0.92, 0.85, 0.75, 0.6, 0.45]) {
            if (blob && blob.size <= limits.max_bytes) break;
            blob = await canvasBlob(canvas, 'image/jpeg', q);
            type = 'image/jpeg';
        }
        if (!blob || blob.size > limits.max_bytes) return { error: '이미지를 상한 안으로 줄이지 못했습니다' };
        return { media_type: type, data: await blobToBase64(blob), width: canvas.width, height: canvas.height, thumb };
    }

    /** 칩에 보일 작은 미리보기(data URL) — webview 메모리에만 둔다(화면 사본·대화 기록에 싣지 않는다). */
    function makeThumb(bitmap) {
        try {
            const edge = 32;
            const s = Math.min(1, edge / Math.max(bitmap.width, bitmap.height));
            const c = document.createElement('canvas');
            c.width = Math.max(1, Math.round(bitmap.width * s));
            c.height = Math.max(1, Math.round(bitmap.height * s));
            c.getContext('2d').drawImage(bitmap, 0, 0, c.width, c.height);
            return c.toDataURL('image/png');
        } catch (_) {
            return '';
        }
    }

    const pendingThumbs = new Map();   // 붙여넣기 token → 미리보기 — 결과가 오면 경로에 옮긴다
    const pathThumbs = new Map();      // 첨부 경로 → 미리보기

    /** 이미지 파일들을 첨부로 올린다(붙여넣기 · 드롭 공통). 광고가 없으면 안내만 한다. */
    async function attachImageFiles(files, how) {
        if (!imageInput) {
            attachHint(`연결된 서버가 이미지 입력을 지원하지 않아 ${how}한 이미지를 첨부하지 않았습니다.`, true);
            return;
        }
        const encoder = window.deepassistImageEncoder || defaultImageEncoder;
        for (const file of files) {
            attachHint(`이미지를 첨부하는 중…`);
            let out;
            try {
                out = await encoder(file, imageInput);
            } catch (e) {
                out = { error: '이미지를 읽지 못했습니다' };
            }
            if (!out || out.error) {
                attachHint(`이미지를 첨부하지 못했습니다 — ${(out && out.error) || '알 수 없는 오류'}`, true);
                continue;
            }
            const token = ++pasteToken;
            if (out.thumb) pendingThumbs.set(token, out.thumb);
            vscode.postMessage({ type: 'paste_image', payload: { token, media_type: out.media_type, data: out.data } });
        }
    }

    function handlePasteImageResult(p) {
        const thumb = pendingThumbs.get(p.token);
        pendingThumbs.delete(p.token);
        if (p.ok) {
            if (thumb && p.path) pathThumbs.set(p.path, thumb);
            hideAttachHint();
            renderContextBar();
        } else {
            attachHint(`이미지를 첨부하지 못했습니다 — ${p.reason || '알 수 없는 오류'}`, true);
        }
    }

    $('prompt-input').addEventListener('paste', (e) => {
        const items = Array.from((e.clipboardData && e.clipboardData.items) || []);
        const files = items.filter((it) => it && it.kind === 'file' && /^image\//.test(it.type || ''))
            .map((it) => it.getAsFile()).filter(Boolean);
        if (files.length === 0) return;
        const hasText = items.some((it) => it && it.kind === 'string' && it.type === 'text/plain');
        if (!hasText) e.preventDefault();
        void attachImageFiles(files, '붙여넣기');
    });

    // ── 드래그앤드롭(3단계) ──
    // VSCode는 webview로의 드롭에 Shift를 요구한다(그 전에는 이벤트가 오지 않는다). 탐색기에서 끌면 파일 경로(URI 목록)가 오고,
    // OS 파일 관리자에서 끌면 File만 온다(webview에는 그 경로가 없다). 경로가 있으면 경로로 첨부하고(복사본을 만들지 않는다),
    // 없으면 이미지 파일만 붙여넣기와 같은 길로 저장해 첨부한다.
    const DROP_TYPES = ['Files', 'text/uri-list', 'application/vnd.code.uri-list'];
    function dropUris(dt) {
        const raw = dt.getData('application/vnd.code.uri-list') || dt.getData('text/uri-list') || '';
        return raw.split(/\r?\n/).map((s) => s.trim()).filter((s) => s && !s.startsWith('#'));
    }
    const composer = document.querySelector('.composer');
    composer.addEventListener('dragover', (e) => {
        const types = Array.from((e.dataTransfer && e.dataTransfer.types) || []);
        if (!types.some((t) => DROP_TYPES.includes(t))) return;
        e.preventDefault();
        composer.classList.add('drop-target');
    });
    composer.addEventListener('dragleave', (e) => {
        if (!composer.contains(e.relatedTarget)) composer.classList.remove('drop-target');
    });
    composer.addEventListener('drop', (e) => {
        composer.classList.remove('drop-target');
        const dt = e.dataTransfer;
        if (!dt) return;
        const uris = dropUris(dt);
        const files = Array.from(dt.files || []);
        if (uris.length === 0 && files.length === 0) return;
        e.preventDefault();
        hideAttachHint();
        if (uris.length > 0) {
            vscode.postMessage({ type: 'drop_uris', uris });
            return;
        }
        const images = files.filter((f) => /^image\//.test(f.type || ''));
        if (images.length > 0) void attachImageFiles(images, '드롭');
        if (images.length < files.length) {
            attachHint('이미지가 아닌 파일은 경로를 알 수 없어 첨부하지 않았습니다 — 탐색기에서 끌어 오거나 📎 버튼을 쓰세요.', true);
        }
    });

    $('attach-btn').addEventListener('click', () => {
        hideAttachHint();
        vscode.postMessage({ type: 'pick_attachment' });
    });

    function handleSessionInit(payload) {
        restoreIdleState();
        closeOpenSteers('disconnected', true);
        serverConnected = true;
        steerSupported = !!(payload && payload.config && payload.config.steer === true);
        steerLimits = (steerSupported && payload.config.steer_limits && typeof payload.config.steer_limits === 'object')
            ? payload.config.steer_limits : {};

        imageInput = parseImageInput(payload && payload.config);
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
        if (apps.length > 0) renderAppSwitcher();
    }

    document.querySelectorAll('.mode-btn').forEach((el) => {
        el.addEventListener('click', () => {
            const mode = el.dataset.mode;
            closePopup();
            if (mode && mode !== currentMode) {
                applyMode(mode);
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
        const sessionReady = connected && !(info && info.session_ready === false);
        serverConnected = sessionReady;
        restoring = connected && !!(info && info.restoring);

        dot.classList.toggle('connected', connected);
        btn.classList.toggle('connected', connected);

        if (!connected && turnRunning) markTurnInterrupted('서버 연결이 끊겼습니다');

        const rejected = !connected && !!info?.rejected;
        const halted = !connected && !!info?.autoReconnectHalted;
        const isBurst = !connected && (info?.reconnectAttempt || 0) > 0 && !halted && !rejected;
        btn.classList.toggle('attempting', isBurst);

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
        if (badge) div.appendChild(badge);
        if (auto) {
            const badge = document.createElement('div');
            badge.className = 'user-auto-badge';
            badge.textContent = '자동 이어가기';
            div.appendChild(badge);
        }
        mdInto(content, text, renderUser);
        div.appendChild(content);
        chatMessages.appendChild(div);
        scrollToBottom(true);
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
        const bid = (payload.block_id === undefined || payload.block_id === null)
            ? `legacy-${timeline.childElementCount}`
            : String(payload.block_id);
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
        const nearBottom = isReasoning
            && (body.scrollHeight - body.scrollTop - body.clientHeight) < 32;
        mdInto(body, seg.dataset.raw);
        if (isReasoning) {
            followReasoningTail(body, nearBottom);
        } else if (created) {
            collapseReasoning();
        }
        el.dataset.mdSource = collectMdSource(el);
        scrollToBottom();
    }

    /**
     * webview에서 난 예외를 확장 로그로 올린다(`webview_error`). 개발자 도구를 열지 않으면 보이지 않던 예외가 서버 로그와 같은
     * 시각으로 대조된다 — "서버는 끝났는데 화면은 실행 중" 같은 어긋남의 원인 판별 수단이다. 폭주하지 않게 페이지당 상한을 둔다.
     */
    function reportWebviewError(where, err) {
        console.error('[DeepAssist]', where, err);
        if (webviewErrorsReported >= WEBVIEW_ERROR_REPORT_MAX) return;
        webviewErrorsReported += 1;
        vscode.postMessage({
            type: 'webview_error', where,
            message: String((err && err.message) || err),
            stack: String((err && err.stack) || ''),
        });
    }

    /** 한 단계의 실패가 뒤 단계를 막지 않게 격리한다. 삼키지 않는다 — `reportWebviewError`로 드러낸다. */
    function guarded(where, fn) {
        try {
            fn();
        } catch (e) {
            reportWebviewError(where, e);
        }
    }

    /** 답변 말풍선 마감 — 최종 답변 세그먼트 · 도구 호출 접힘 · 수정 파일 카드. */
    function finishAgentBubble(payload) {
        const hasChanges = !!(pendingChanges && pendingChanges.files && pendingChanges.files.length);
        const el = document.getElementById('agent-current') || (hasChanges ? ensureAgentBubble() : null);
        if (!el) return;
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
        if (toolCallBuffer.length > 0) {
            el.appendChild(buildToolCallExpander(toolCallBuffer));
        }
        appendFileCards(el, payload.modified_files, payload.diffs);
    }

    /**
     * 턴 종료 통지. ⚠ **단계마다 격리하고 `restoreIdleState()`는 무슨 일이 있어도 부른다.** 예전에는 한 몸통이라 말풍선·턴 끝 줄·
     * 추가 지시 마감 어디서든 예외가 나면 맨 끝의 `restoreIdleState()`가 건너뛰어졌다 — 확장 버퍼는 턴을 닫았는데 webview만
     * `turnRunning=true`로 남아, 입력은 계속 추가 지시로 나가 `not_running`으로 거절되고 중지는 서버가 유휴라 무동작인
     * 막다른 길이 된다. 끝나는 통지는 "이 턴은 끝났다"가 확정된 사실이므로 화면 갱신의 실패와 무관하게 상태를 풀어야 한다.
     */
    function handleAgentComplete(raw) {
        const payload = raw && typeof raw === 'object' ? raw : {};
        const stopped = !!payload.stopped;
        const outcome = stopped ? 'stopped' : (turnErrored ? 'error' : 'done');
        guarded('agent_complete: 답변 말풍선', () => finishAgentBubble(payload));
        guarded('agent_complete: 말풍선 닫기', () => {
            const el = document.getElementById('agent-current');
            if (!el) return;
            collapseReasoning();
            el.removeAttribute('id');
        });
        guarded('agent_complete: 턴 끝 줄', () => appendTurnEnd(outcome));
        guarded('agent_complete: 추가 지시 마감', () => {
            finalizeSteers(payload.steers);
            closeOpenSteers(stopped ? 'stopped' : 'turn_ending', false);
        });
        toolCallBuffer = [];
        pendingDiffs = {};
        pendingChanges = null;
        guarded('agent_complete: 패널 닫기', () => {
            tracker.hide();
            agentsTracker.hide();
        });
        restoreIdleState();
        if (!replayMode && mayTakeFocus()) $('prompt-input').focus();
    }

    /**
     * 턴이 끝났을 때 입력창에 커서를 둬도 되는가 — **사용자가 이 채팅 안에 있을 때만**이다.
     *
     * 무조건 `focus()`하면 편집기 · 터미널 · 옆 채팅 탭에서 타이핑하던 사용자의 커서를 빼앗아, 그 뒤의 글자가 이 입력창에 들어갔다
     * (v1.4.0까지, 2026-11-29 실제 VSCode 실측 — 나란히 놓은 두 채팅에서는 글이 다른 대화로 갔다). 이 채팅 안에서도 다른 입력란
     * (기록 검색 · 이름 편집)을 쓰고 있으면 빼앗지 않는다.
     */
    function mayTakeFocus() {
        if (!document.hasFocus()) return false;
        const a = document.activeElement;
        return !a || a === $('prompt-input') || !/^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName);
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
        guarded('restoreIdleState: 상태 줄', () => turnStatus.stop());
        turnMode = null;
        turnSteerCount = 0;
        $('send-btn').classList.remove('hidden');
        $('send-btn').textContent = '전송';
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
     * 고친 파일은 이미 사용자 PC에서 바뀌었으므로 여기서도 수정 파일 카드를 그린다(v1.4.1). 예전에는 카드가 `agent_complete`에서만
     * 그려져, 끊긴 턴이 무엇을 고쳤는지 보이지 않고 되돌릴 길도 없었다(2026-11-29 실측). 재료는 확장이 이 통지 앞에 보낸
     * `turn_changes`이고, 없으면(창이 닫히며 중단된 턴의 재생) 받아 둔 diff다. 그린 뒤 비운다 — 버퍼의 diff 구간도 여기서 끊는다.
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
        let pending = 0;
        chatMessages.querySelectorAll('.approval-card, .clarification-card').forEach((card) => {
            if (card.classList.contains('resolved')) return;
            const btns = card.querySelectorAll(
                '.approval-actions button, .clarification-actions button');
            if (btns.length === 0) return;
            pending += 1;
            card.classList.add('resolved');
            btns.forEach((btn) => { btn.disabled = true; });
            const cd = card.querySelector('.approval-countdown, .clarification-countdown');
            if (cd) cd.textContent = '⏹ 연결이 끊겨 무효';
        });
        guarded('끊긴 턴의 수정 파일 카드', () => {
            const changed = Object.keys(pendingDiffs).length > 0 || !!(pendingChanges && pendingChanges.files && pendingChanges.files.length);
            if (changed) appendFileCards(ensureAgentBubble(), Object.keys(pendingDiffs), null);
        });
        pendingDiffs = {};
        pendingChanges = null;
        const bubble = document.getElementById('agent-current');
        if (bubble) bubble.removeAttribute('id');
        closeOpenSteers('disconnected', true);
        tracker.hide();
        agentsTracker.hide();
        restoreIdleState();
        appendTurnEnd('interrupted');
        appendStatusLine(`⚠ ${reason} — 진행 중이던 턴이 중단되었습니다`
            + `${n ? ` (실행 중이던 도구 ${n}건 포함)` : ''}`
            + `${pending ? `, 대기 중이던 승인/확인 ${pending}건도 무효가 되었습니다` : ''}`
            + `. 재연결된 뒤 다시 요청하세요.`);
    }

    const TURN_END = {
        done: { icon: '✓', text: '완료' },
        stopped: { icon: '⏹', text: '중지됨' },
        error: { icon: '⚠', text: '오류로 종료' },
        interrupted: { icon: '✕', text: '중단됨 (연결 끊김)' },
    };

    /**
     * 턴 끝 표시 줄 — **끝났다는 사실과 끝난 방식**을 대화에 남긴다(`✓ 완료 · 1분 23초`).
     *
     * 예전에는 턴이 끝나면 진행 표시가 사라지기만 해서, 사용자는 "무언가 없어졌다"로 종료를 짐작해야 했고
     * 종합 경로의 "수집한 결과를 종합하는 중입니다…"가 끝난 뒤에도 마지막 줄로 남아 아직 일하는 것처럼 보였다
     * (2026-11-05 code-server 실측). 부르는 곳은 둘 — `handleAgentComplete`(완료·중지·오류) · `markTurnInterrupted`(끊김).
     *
     * - `error`는 이 턴에 `busy`가 아닌 `error` 프레임을 받았다는 뜻이다. 서버가 턴 안에서 보내는 오류는 모두 그 턴을
     *   끝내는 오류다(`orchestrator.run`의 오류 분기 — 직후 `finish_turn`).
     * - 걸린 시간의 끝은 **이 항목이 도착한 시각**이다 — 재생이면 기록된 시각(`replayAt`), live면 지금.
     *   시작 시각이 없으면(앞부분이 보관 한도로 잘린 재생) 시간을 적지 않는다.
     */
    function appendTurnEnd(outcome) {
        const o = TURN_END[outcome] || TURN_END.done;
        const row = document.createElement('div');
        row.className = 'turn-end';
        row.dataset.outcome = outcome;
        const icon = document.createElement('span');
        icon.className = 'te-icon';
        icon.textContent = o.icon;
        const text = document.createElement('span');
        text.className = 'te-text';
        text.textContent = o.text;
        row.append(icon, text);
        if (typeof turnStartedAt === 'number') {
            const end = typeof replayAt === 'number' ? replayAt : Date.now();
            const time = document.createElement('span');
            time.className = 'te-time';
            time.textContent = `· ${formatDuration(end - turnStartedAt)}`;
            row.appendChild(time);
        }
        chatMessages.appendChild(row);
        turnStartedAt = null;
        turnErrored = false;
        scrollToBottom();
    }

    // 답변 메시지 복사 (markdown 원본 + 렌더된 HTML 동시 클립보드 쓰기).
    // 사용처:
    //   - 터미널/텍스트 에디터 붙여넣기 → text/plain (markdown 원본)
    //   - Word/Notion/Confluence 붙여넣기 → text/html (서식 보존)
    // ClipboardItem 미지원 환경(구 Electron 등)에서는 writeText 폴백 — markdown만 살림.
    async function copyAgentMessage(bubbleEl, btnEl) {
        const md = (bubbleEl && bubbleEl.dataset && bubbleEl.dataset.mdSource) || '';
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
        }
        if (!copied) {
            try {
                await navigator.clipboard.writeText(plainText);
                copied = true;
            } catch (_e) { }
        }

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
        if (!callId) return;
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
        collapseReasoning();
        scrollToBottom();
    }

    /** `tool_call_update` — 같은 call_id 카드를 결과로 채운다.
     *  처리했으면 true(구 경로 버퍼로 넘기지 않음). */
    function handleToolCallEnd(payload) {
        const callId = payload && payload.call_id;
        if (!callId) return false;
        const card = chatMessages.querySelector(`.tool-card[data-call-id="${CSS.escape(String(callId))}"]`);
        if (!card) return false;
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

    /** 경로를 파일 이름과 디렉토리로 — 카드가 좁아도 **이름**이 남게 따로 그린다. */
    function splitPath(p) {
        const i = Math.max(p.lastIndexOf('/'), p.lastIndexOf('\\'));
        return i < 0 ? { name: p, dir: '' } : { name: p.slice(i + 1) || p, dir: p.slice(0, i) };
    }

    /**
     * 이 턴의 수정 파일 카드를 붙인다 — `agent_complete`와 끊긴 턴이 함께 쓴다.
     * 서버의 목록(`files` · `diffs`)에 확장의 묶음(`pendingChanges`)을 합친다: 파일은 합집합, diff는 묶음의 것(한 턴에 여러 번 고친
     * 파일은 서버가 마지막 수정의 diff만 안다) → 서버의 것 → 받아 둔 것 순이다.
     */
    function appendFileCards(el, files, diffs) {
        const changes = pendingChanges && Array.isArray(pendingChanges.files) ? pendingChanges.files : [];
        const byPath = new Map(changes.map((f) => [f.path, f]));
        const paths = Array.from(new Set([...(files || []), ...byPath.keys()]));
        if (paths.length === 0) return;
        const fromServer = diffs && Object.keys(diffs).length > 0 ? diffs : pendingDiffs;
        el.appendChild(buildModifiedFiles(paths.map((path) => {
            const f = byPath.get(path);
            return {
                path, diff: (f && f.diff) || fromServer[path] || pendingDiffs[path] || '',
                set: f ? pendingChanges.set : '', revertable: !!f && f.revertable !== false,
            };
        })));
    }

    const NO_RECORD_HINT = '변경 전 내용이 남아 있지 않습니다(창을 다시 열었거나 오래된 변경입니다) — git 등으로 되돌리세요';
    const UNREADABLE_HINT = '변경 전 내용을 읽지 못한 파일이라 되돌릴 수 없습니다 — git 등으로 되돌리세요';

    /**
     * 카드 버튼의 활성 여부를 지금 상태(묶음이 살아 있는가 · 되돌렸는가)에 맞춘다. 되돌릴 수 없는 카드는 그 카드의 되돌리기 · Diff만 끄고
     * **이유를 카드에 보인다**(`.modified-file-note` — 툴팁만으로는 마우스를 올리기 전에 모른다). "열기"는 언제나 쓸 수 있다.
     */
    function refreshFileCard(card) {
        const alive = !!card.dataset.set && aliveSets.has(card.dataset.set);
        const unreadable = card.dataset.revertable !== '1';
        const reverted = card.classList.contains('reverted');
        const revert = card.querySelector('.btn-revert');
        const diff = card.querySelector('[data-action="vscode_diff"]');
        const reason = !alive ? NO_RECORD_HINT : unreadable ? UNREADABLE_HINT : '';
        if (revert) {
            revert.dataset.action = reverted ? 'unrevert' : 'revert';
            revert.textContent = reverted ? '되돌리기 취소' : '되돌리기';
            revert.disabled = !!reason;
            revert.title = reason;
        }
        if (diff) {
            diff.disabled = !!reason || reverted;
            diff.title = reason;
        }
        const note = card.querySelector('.modified-file-note');
        if (note) {
            note.textContent = reason;
            note.hidden = !reason;
        }
    }

    function buildModifiedFiles(files) {
        const wrap = document.createElement('div');
        wrap.className = 'modified-files';
        wrap.innerHTML = `<div class="modified-files-title">📁 수정된 파일 (${files.length})</div>`;
        files.forEach(({ path, diff: diffText, set, revertable }) => {
            const card = document.createElement('div');
            card.className = 'modified-file-card';
            card.dataset.set = set;
            card.dataset.revertable = revertable ? '1' : '0';
            const hasDiff = !!diffText;
            const { name, dir } = splitPath(path);
            const row = document.createElement('div');
            row.className = 'modified-file-row';
            row.innerHTML = `
                <span class="icon">${hasDiff ? '<span class="toggle-diff"></span>' : ''}📄</span>
                <span class="path" title="${escapeHtml(path)}"><span class="path-name">${escapeHtml(name)}</span><span class="path-dir">${escapeHtml(dir)}</span></span>
                <div class="actions">
                    <button class="action-btn" data-action="open">열기</button>
                    <button class="action-btn" data-action="vscode_diff">VSCode Diff</button>
                    <button class="action-btn btn-revert" data-action="revert">되돌리기</button>
                </div>
            `;
            card.appendChild(row);
            const note = document.createElement('div');
            note.className = 'modified-file-note';
            note.setAttribute('role', 'note');
            note.hidden = true;
            card.appendChild(note);
            refreshFileCard(card);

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
                    vscode.postMessage({ type: 'modified_file_action', action: btn.dataset.action, path, set });
                });
            });
            row.addEventListener('click', (e) => {
                if (e.target.closest('.action-btn')) return;
                if (hasDiff) {
                    card.classList.toggle('expanded');
                } else {
                    vscode.postMessage({ type: 'modified_file_action', action: 'open', path, set });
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
    /**
     * 승인 카드의 문구 — 도구 승인(`tool_name`이 있다)이면 도구의 성격(`access`: read · write · exec · web, 서버 `tools/registry.py`)에 맞춘다.
     * 카드는 원래 Plan Mode 승인용이라 "예상 수정 파일" · "중단 ⏹" · "Implementation Phase…"를 그렸고, 도구 승인에서는 읽기 도구에도 그 문구가 나왔다
     * (2026-11-28). 도구 승인의 거부는 그 호출 하나를 거부할 뿐 턴은 이어진다 — "중단"이 아니라 "거부"다. `tool_name`이 없는 카드(Plan Mode)는 종전 문구 그대로다.
     */
    function approvalWording(payload) {
        if (!payload.tool_name) {
            return {
                tool: false, filesLabel: '예상 수정 파일', emptyFiles: '예상 수정 파일: 알 수 없음',
                modifyButton: '수정 요청…', rejectButton: '중단 ⏹',
                timeoutVerb: payload.on_timeout === 'reject' ? '자동 중단' : '자동 승인',
                modifyPrompt: 'Implementation Phase 진행 시 추가로 반영할 지시 사항',
                modifyPlaceHolder: '예: 특정 파일은 건드리지 말 것 / 테스트 먼저 작성',
            };
        }
        const bare = String(payload.tool_name).split('__').pop();
        const access = payload.access || '';
        const filesLabel = access === 'read' ? (bare === 'read' ? '읽을 파일' : '찾을 위치')
            : access === 'write' ? '수정할 파일' : '대상';
        const hint = {
            read: '예: 이 파일 말고 src/main.c를 먼저 읽어라',
            write: '예: 이 파일은 건드리지 말고 새 파일로 만들어라',
            exec: '예: 설치는 하지 말고 테스트만 실행하라',
            web: '예: 검색하지 말고 아는 범위에서 답하라',
        }[access] || '예: 다른 방법을 찾아라';
        return {
            tool: true, filesLabel, emptyFiles: '',
            modifyButton: '다른 지시…', rejectButton: '거부 ✋',
            timeoutVerb: payload.on_timeout === 'reject' ? '자동 거부' : '자동 승인',
            modifyPrompt: '이 도구를 실행하지 않고 대신 전할 지시',
            modifyPlaceHolder: hint,
        };
    }

    function handleApprovalRequest(payload) {
        const requestId = payload.request_id || payload.id;
        if (!requestId) return;
        const words = approvalWording(payload);
        const timeoutVerb = words.timeoutVerb;
        const chatMessages = $('chat-messages');
        if (!chatMessages) return;
        const card = document.createElement('div');
        card.className = 'approval-card';
        card.dataset.requestId = requestId;
        if (words.tool) card.dataset.kind = 'tool';

        const approvalDeadline = requestDeadline(payload, 120);
        const planItems = (payload.plan || []).slice(0, 20);
        const filesPreview = (payload.estimated_files || []).slice(0, 8);
        const filesText = filesPreview.length > 0
            ? `${words.filesLabel} (${(payload.estimated_files || []).length}개): ${filesPreview.map(escapeHtml).join(', ')}`
            : words.emptyFiles;

        card.innerHTML = `
            <div class="approval-title">${escapeHtml(payload.title || 'Implementation Phase 진입 승인')}</div>
            <div class="approval-summary md-body">${mdRender(payload.summary || '')}</div>
            ${planItems.length > 0 ? `<ul class="approval-plan">${planItems.map(p => `<li>${escapeHtml(p)}</li>`).join('')}</ul>` : ''}
            ${filesText ? `<div class="approval-files">${filesText}</div>` : ''}
            <div class="approval-actions">
                <button data-decision="approve">승인 ▶</button>
                <button data-decision="modify" class="btn-modify">${words.modifyButton}</button>
                <button data-decision="reject" class="btn-reject">${words.rejectButton}</button>
            </div>
            <div class="approval-countdown" data-deadline="${approvalDeadline}">
                ⏱ ${secondsLeft(approvalDeadline)}초 무응답 시 ${timeoutVerb}
            </div>
        `;
        card.querySelectorAll('.approval-actions button').forEach((btn) => {
            btn.addEventListener('click', () => {
                const decision = btn.dataset.decision;
                if (decision === 'modify') {
                    card.querySelectorAll('.approval-actions button').forEach((b) => (b.disabled = true));
                    vscode.postMessage({
                        type: 'request_input',
                        payload: {
                            kind: 'approval_modify',
                            requestId,
                            prompt: words.modifyPrompt,
                            placeHolder: words.modifyPlaceHolder,
                        },
                    });
                    return;
                }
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

        const countdownEl = card.querySelector('.approval-countdown');
        const deadline = parseInt(countdownEl.dataset.deadline, 10);
        const tick = () => {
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
        if (!$('jump-latest').hidden) showJump();
        const labels = card.dataset.kind === 'tool'
            ? { approve: '✅ 승인', reject: '✋ 거부', modify: '✏️ 다른 지시' }
            : { approve: '✅ 승인', reject: '⏹ 중단', modify: '✏️ 수정 요청' };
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
        if (card.classList.contains('resolved')) return;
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

        const countdownEl = card.querySelector('.clarification-countdown');
        const deadline = parseInt(countdownEl.dataset.deadline, 10);
        const tick = () => {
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
        if (!$('jump-latest').hidden) showJump();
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

    /**
     * 되돌렸다 · 취소했다는 통지를 받은 카드들 — 같은 파일이어도 **그 턴의 카드만**이다(`set`). `set`이 없는 통지는 v1.4.0 이하의
     * 화면 사본이 재생하는 것이라 종전처럼 경로로 찾는다.
     */
    function _forEachCard(payload, fn) {
        if (!payload.path) return;
        document.querySelectorAll('.modified-file-card').forEach((card) => {
            const pathSpan = card.querySelector('.path');
            if (!pathSpan || (pathSpan.getAttribute('title') || '') !== payload.path) return;
            if (payload.set && card.dataset.set !== payload.set) return;
            fn(card);
        });
    }

    /** 되돌린 카드 — 버튼이 "되돌리기 취소"가 되고 VSCode Diff는 잠긴다(파일이 변경 전 상태라 비교할 것이 없다). */
    function handleModifiedFileReverted(payload) {
        _forEachCard(payload, (card) => {
            card.classList.add('reverted');
            if (!card.querySelector('.reverted-note')) {
                const note = document.createElement('div');
                note.className = 'reverted-note';
                note.textContent = '↩️ 되돌림';
                card.appendChild(note);
            }
            refreshFileCard(card);
        });
    }

    /** 되돌리기를 취소한 카드 — 원래 모양으로. */
    function handleModifiedFileUnreverted(payload) {
        _forEachCard(payload, (card) => {
            card.classList.remove('reverted');
            const note = card.querySelector('.reverted-note');
            if (note) note.remove();
            refreshFileCard(card);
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
        void btn.offsetWidth;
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
        pendingChanges = null;
        activeApprovalCards = {};
        activeClarificationCards = {};
        findingsBuffer = [];
        findingsFilter = 'all';
        const fs = document.getElementById('findings-section');
        if (fs) fs.remove();
        tracker.hide();
        agentsTracker.hide();
        restoreIdleState();
        turnStartedAt = null;
        turnErrored = false;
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

        section.querySelectorAll('.ff-btn').forEach((btn) => {
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                findingsFilter = btn.dataset.filter || 'all';
                section.querySelectorAll('.ff-btn').forEach((b) => b.classList.toggle('active', b === btn));
                renderFindings();
            });
        });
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

    /**
     * 새 내용을 따라 맨 아래로 — **사용자가 위로 올려 읽는 중이면 따라가지 않는다.** 예전에는 델타마다 무조건 내려, 흐르는 동안 앞을 읽을 수 없었다
     * (2026-11-29 실측). 따라가지 않을 때 새 내용이 오면 "↓ 새 내용" 버튼을 띄운다. 내가 보낸 메시지 · 재생 끝에는 `force`로 부른다.
     *
     * ⚠ "사용자가 올렸는가"를 **맨 아래인가로 판정하지 말 것** — 우리가 내린 스크롤의 이벤트는 다음 내용이 붙은 뒤에 와서 "맨 아래가 아니다"로
     *   읽힌다(`pinBottomOnResize`의 함정과 같다). 우리가 마지막으로 놓은 위치(`lastTop`)보다 **위로** 갔고 아래에 남은 것이 있을 때만 올린 것이다.
     *   내용이 줄어(추론 접힘) 위치가 함께 내려간 것은 남은 것이 없으므로 걸리지 않는다.
     */
    let following = true;
    let lastTop = 0;
    const NEAR_BOTTOM = 24;

    /** 아래에 새 내용이 있다 — 응답을 기다리는 카드가 있으면 그렇게 말한다(제한 시간이 있어 놓치면 안 된다). */
    function showJump() {
        const waiting = chatMessages.querySelector('.approval-card:not(.resolved), .clarification-card:not(.resolved)');
        const btn = $('jump-latest');
        btn.textContent = waiting ? '↓ 응답을 기다립니다' : '↓ 새 내용';
        btn.classList.toggle('waiting', !!waiting);
        btn.hidden = false;
    }

    function bottomGap() {
        return chatMessages.scrollHeight - chatMessages.scrollTop - chatMessages.clientHeight;
    }

    function scrollToBottom(force) {
        if (replayMode) return;
        if (force) following = true;
        if (!following) {
            if (bottomGap() > NEAR_BOTTOM) showJump();
            return;
        }
        chatMessages.scrollTop = chatMessages.scrollHeight;
        lastTop = chatMessages.scrollTop;
        $('jump-latest').hidden = true;
    }

    chatMessages.addEventListener('scroll', () => {
        const top = chatMessages.scrollTop;
        if (bottomGap() <= NEAR_BOTTOM) {
            following = true;
            $('jump-latest').hidden = true;
        } else if (top < lastTop - 1) {
            following = false;
        }
        lastTop = top;
    }, { passive: true });
    $('jump-latest').addEventListener('click', () => scrollToBottom(true));

    /**
     * 맨 아래에 붙어 있던 목록은 **보이는 높이가 바뀐 뒤에도** 맨 아래에 붙어 있게 한다.
     *
     * 목록 주변(위의 진행 패널·서브에이전트 패널, 아래의 실행 중 상태 줄 `#turn-status`)이 나타나거나 커지면 목록의
     * 높이가 줄지만 `scrollTop`은 그대로라 맨 아래가 가려진다. `beginTurn`은 내 메시지를 붙이고 `scrollToBottom()`한
     * **뒤에** 패널과 상태 줄을 띄우므로, 보낸 직후 그 메시지가 잘려 보였다(2026-11-05 code-server 실측 — 에이전트
     * 모드에서 154px 가려짐 · 내 메시지 136px 잘림. 진행 패널 몫은 그 전부터 있던 결함이고 상태 줄이 같은 경로로 더했다).
     * 표시 요소마다 스크롤을 다시 맞추면 새 표면이 생길 때마다 빠뜨리므로 **목록의 크기 변화 하나**에 건다.
     *
     * ⚠ "맨 아래였는가"는 **바뀌기 전 높이**(`lastHeight`)로 판정한다. `scroll` 이벤트로 상태를 들고 있으면 안 된다 —
     *   `scrollToBottom()`이 만든 스크롤의 이벤트는 다음 렌더링 단계, 즉 높이가 줄어든 **뒤에** 처리되어 "맨 아래가
     *   아니다"로 읽히고, 그 값을 본 관찰자는 아무것도 하지 않았다(같은 날 실측: 첫 구현이 그래서 154px을 그대로 남겼다).
     * 사용자가 위로 올려 읽는 중이면 건드리지 않는다. `ResizeObserver`가 없는 환경(jsdom)에서는 무동작.
     */
    function pinBottomOnResize() {
        if (typeof ResizeObserver !== 'function') return;
        let lastHeight = chatMessages.clientHeight;
        new ResizeObserver(() => {
            const wasAtBottom = chatMessages.scrollHeight - chatMessages.scrollTop - lastHeight < 8;
            lastHeight = chatMessages.clientHeight;
            if (!wasAtBottom) return;
            chatMessages.scrollTop = chatMessages.scrollHeight;
            lastTop = chatMessages.scrollTop;
        }).observe(chatMessages);
    }
    pinBottomOnResize();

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
        turnStartedAt = typeof at === 'number' ? at : Date.now();
        turnErrored = false;
        if (replayMode === 'history') return;
        closePopup();
        $('skill-chip').classList.add('locked');
        turnRunning = true;
        turnMode = mode;
        turnSteerCount = 0;
        if (steerSupported) {
            $('prompt-input').disabled = false;
            $('send-btn').classList.remove('hidden');
            $('send-btn').textContent = '추가 지시';
        } else {
            $('prompt-input').disabled = true;
            $('send-btn').classList.add('hidden');
        }
        $('stop-btn').classList.add('active');
        updatePlaceholder();
        if (mode === 'agent') {
            tracker.start(at);
            agentsTracker.start();
        } else {
            tracker.hide();
            agentsTracker.hide();
        }
        turnStatus.start(at);
    }

    /**
     * 메시지 하나를 보낸다 — 입력창(`send`)과 이어가기 제안 버튼이 같은 경로를 탄다.
     * @returns 보냈는가
     */
    function submitPrompt(prompt, mode, auto, skill, settles) {
        if (!serverConnected || restoring) {
            if (!auto) nudgeConnection();
            return false;
        }
        if (mode !== currentMode) {
            applyMode(mode);
            vscode.postMessage({ type: 'mode_changed', mode });
        }
        applyContinueOffer(null);
        beginTurn(prompt, mode, undefined, !!auto, skill);
        const msg = { type: 'user_message', prompt, app: currentApp, mode };
        if (auto) msg.auto = true;
        if (skill) msg.skill = skill;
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
        if (typeof skill !== 'string' || !SKILL_ID_RE.test(skill)) return null;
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
        void el.offsetWidth;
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
        if (!modeApplied) return;
        const input = $('prompt-input');
        if (turnRunning && steerSupported) {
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
            closePopup();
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
            row.addEventListener('mousedown', (e) => { e.preventDefault(); selectSkill(i); });
            row.addEventListener('mousemove', () => { if (popup.active !== i) { popup.active = i; renderPopup(); } });
            box.appendChild(row);
        });
        if (syncing) {
            const wait = document.createElement('div');
            wait.className = 'skill-opt empty syncing';
            wait.textContent = '내 스킬 동기화 중…';
            box.appendChild(wait);
        }
        if (userSkillsAccepted) {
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
                e.preventDefault();
                requestNewSkill();
                return true;
            }
            return false;
        }
        if (chip && e.key === 'Backspace' && !e.isComposing && !ta.disabled && !turnRunning
                && ta.selectionStart === 0 && ta.selectionEnd === 0) {
            e.preventDefault();
            releaseChipToText();
            return true;
        }
        return false;
    }

    // ── 입력 기록 ↑↓ (저장·상한은 확장 `providers/prompt-history.ts`) ──
    // 목록은 확장이 보낸 것을 그대로 쓴다(오래된 것 → 최근). 탐색 중 위치·탐색 전 초안은 이 webview에만 있다.
    let promptHistory = [];
    const histNav = { index: -1, draft: null, shown: null };

    /** 다른 탭에서 보낸 지시가 실린 새 목록 — 탐색 중이면 끝난 뒤에 쓴다(보던 위치와 초안을 잃지 않게). */
    let nextPromptHistory = null;

    function applyPromptHistory(p) {
        const items = (p && Array.isArray(p.items) ? p.items : [])
            .filter((e) => e && typeof e.text === 'string');
        if (histNav.index >= 0) {
            nextPromptHistory = items;
            return;
        }
        promptHistory = items;
        resetHistoryNav();
    }

    function resetHistoryNav() {
        histNav.index = -1;
        histNav.draft = null;
        histNav.shown = null;
        if (nextPromptHistory) {
            promptHistory = nextPromptHistory;
            nextPromptHistory = null;
        }
        renderHistoryPos();
    }

    /** 탐색 위치 — 1이 가장 최근이라 ↑를 누를수록 커진다. 탐색 중이 아니면 숨긴다. */
    function renderHistoryPos() {
        const el = $('history-pos');
        if (!el) return;
        if (histNav.index < 0 || !promptHistory.length) {
            el.hidden = true;
            el.textContent = '';
            return;
        }
        const total = promptHistory.length;
        const pos = total - histNav.index;
        el.textContent = `이전 지시 ${pos}/${total}` + (pos === total ? ' · 가장 오래된 지시' : ' · ↑ 더 이전 · ↓ 최근');
        el.hidden = false;
    }

    /** 항목을 입력창에 놓는다. 스킬 항목은 카탈로그에 있으면 칩으로, 없으면 `/이름 본문` 텍스트로. */
    function showHistoryEntry(entry) {
        const ta = $('prompt-input');
        let text = entry.text || '';
        let item = null;
        if (entry.skill) {
            item = (skillCatalog || []).find((s) => s.id === entry.skill) || null;
            if (!item) {
                const name = String(entry.skill).slice(String(entry.skill).indexOf(':') + 1);
                text = '/' + name + (text ? ' ' + text : '');
            }
        }
        closePopup();
        setChip(item);
        ta.value = text;
        ta.setSelectionRange(text.length, text.length);
        histNav.shown = text;
        renderHistoryPos();
        resizeInput();
    }

    /**
     * ↑↓로 기록을 오간다. 처리했으면 true. 여러 줄을 쓰는 중에는 커서 이동을 뺏지 않는다 — 입력이 비었거나 불러온 항목을
     * 고치지 않았을 때, 아니면 커서가 맨 앞(↑)·맨 끝(↓)이고 선택이 없을 때만. IME 조합 중·수식키·잠긴 입력창은 건드리지 않는다.
     */
    function handleHistoryKey(e) {
        if (e.key !== 'ArrowUp' && e.key !== 'ArrowDown') return false;
        if (e.isComposing || e.keyCode === 229 || e.shiftKey || e.altKey || e.ctrlKey || e.metaKey) return false;
        const ta = $('prompt-input');
        if (ta.disabled || ta.selectionStart !== ta.selectionEnd) return false;
        const browsing = histNav.index >= 0;
        const untouched = (!ta.value && !chip) || (browsing && ta.value === histNav.shown);
        if (e.key === 'ArrowUp') {
            if (!promptHistory.length || (!untouched && ta.selectionStart !== 0)) return false;
            if (browsing && histNav.index === 0) { e.preventDefault(); return true; }
            if (!browsing) histNav.draft = { text: ta.value, chip };
            histNav.index = browsing ? histNav.index - 1 : promptHistory.length - 1;
            e.preventDefault();
            showHistoryEntry(promptHistory[histNav.index]);
            return true;
        }
        if (!browsing || (!untouched && ta.selectionStart !== ta.value.length)) return false;
        e.preventDefault();
        if (histNav.index < promptHistory.length - 1) {
            histNav.index += 1;
            showHistoryEntry(promptHistory[histNav.index]);
            return true;
        }
        const draft = histNav.draft || { text: '', chip: null };
        resetHistoryNav();
        setChip(draft.chip);
        ta.value = draft.text;
        ta.setSelectionRange(draft.text.length, draft.text.length);
        resizeInput();
        return true;
    }

    function send() {
        const input = $('prompt-input');
        const prompt = input.value.trim();
        if (turnRunning && steerSupported) {
            if (!submitSteer(prompt)) return;
            input.value = '';
            resetHistoryNav();
            resizeInput();
            return;
        }
        if (!prompt && !chip) return;
        if (chip) {
            const av = chipAvailability(chip.id);
            if (!av.ok) { nudgeChip(av.reason); return; }
        }
        closePopup();
        if (!submitPrompt(prompt, currentMode, false, chip ? chip.id : undefined)) return;
        input.value = '';
        resetHistoryNav();
        setChip(null);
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
            case 'accepted': case 'queued': return '대기';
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
        if (settles) msg.settles = settles;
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
        scrollToBottom(true);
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
        if (!seg) return;
        applySteerState(seg, p.state, p.reason);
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
        submitPrompt(continueOffer.prompt, continueOffer.mode || currentMode);
    });

    /**
     * 확장이 보낸 제안. auto면 **여기서** 안전장치 ④를 본다 — 입력창은 이 스레드의 상태라, 확장이
     * 보고를 받아 판단하면 그 왕복 사이의 타이핑과 경합한다. 비었고 보낼 수 있으면 곧바로 보내고,
     * 아니면 이유를 단 제안으로 내린다.
     */
    function handleContinueOffer(offer) {
        if (offer && offer.active && offer.auto) {
            const typing = !!$('prompt-input').value.trim() || !!chip;
            if (!typing && !turnRunning
                    && submitPrompt(offer.prompt, offer.mode || currentMode, true)) return;
            offer = { ...offer, auto: false,
                reason: typing ? '입력창에 작성 중인 글이 있습니다' : '지금은 보낼 수 없습니다' };
            vscode.postMessage({ type: 'continue_declined', reason: offer.reason });
        }
        applyContinueOffer(offer);
    }

    $('send-btn').addEventListener('click', send);
    $('stop-btn').addEventListener('click', () => {
        vscode.postMessage({ type: 'stop_request' });
    });

    /**
     * IME 조합 중에 누른 Enter — 조합이 확정되면(compositionend) 보낸다.
     * Windows 한국어 IME는 마지막 글자를 조합하던 중 누른 Enter를 조합 중 keydown(keyCode 229)으로만 보내고 Enter를 다시 보내지 않는다.
     * 그 자리에서 보내면 보낸 뒤 확정이 마지막 글자를 빈 입력창에 다시 넣었고(유휴 — "한글"을 보내고 "글"이 남는다),
     * 버리면 한 번 누른 Enter로는 아무것도 가지 않았다(실행 중 추가 지시). macOS처럼 확정 뒤 일반 Enter가 한 번 더 오면 그때는
     * 입력창이 이미 비어 있어 아무 일도 하지 않는다(send의 빈 입력 검사) — 어느 순서든 한 번만 간다(2026-11-28 실제 VSCode webview 재현, V15).
     * Linux ibus는 확정한 뒤 일반 Enter를 보내 이 경로를 타지 않는다(V14). 다른 키가 먼저 오면(조합이 Enter로 끝나지 않았다) 예약을 버린다.
     */
    let enterAfterComposition = false;
    $('prompt-input').addEventListener('keydown', (e) => {
        if (handleSkillKey(e)) return;
        if (handleHistoryKey(e)) return;
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            if (e.isComposing || e.keyCode === 229) {
                enterAfterComposition = true;
                return;
            }
            enterAfterComposition = false;
            send();
            return;
        }
        enterAfterComposition = false;
    });
    $('prompt-input').addEventListener('compositionend', () => {
        if (!enterAfterComposition) return;
        enterAfterComposition = false;
        setTimeout(send, 0);
    });
    $('prompt-input').addEventListener('blur', () => { enterAfterComposition = false; });

    // 자동 높이 조절 + `/` 팝업
    $('prompt-input').addEventListener('input', () => {
        resizeInput();
        updatePopup();
        hideSteerHint();
        hideAttachHint();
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

    // ── 대화 탭(설계 docs/design/multi-session-tabs.html §06 · §07) ──
    // 탭 키는 `vscode.setState`에 넣는다 — VSCode가 창을 다시 열 때 복원한 탭을 넘겨주며(`deserializeWebviewPanel(panel, state)`)
    // 이 값이 돌아와 확장이 그 탭을 자기 세션과 짝짓는다. 이 메시지들은 대화가 아니다(확장이 버퍼에 남기지 않는다).
    let tabCap = 0;
    function applyTabInfo(info) {
        if (typeof info.key === 'string' && info.key) {
            const s = vscode.getState() || {};
            if (s.tabKey !== info.key) vscode.setState({ ...s, tabKey: info.key });
        }
        tabCap = Number(info.cap) || 0;
        if (info.multi === true) {
            $('reset-chat-btn').title = info.keep_on_refresh === false
                ? '새 대화 — 이 탭에서 대화를 새로 시작합니다(설정에 따라 이전 대화의 기록은 지웁니다)'
                : '새 대화 — 이 탭에서 대화를 새로 시작합니다(이전 대화는 기록에 남습니다)';
        }
    }
    function showTabNotice(p) {
        $('tab-notice-title').textContent = String(p.text || (tabCap ? `대화 탭은 ${tabCap}개까지 열 수 있습니다.` : ''));
        $('tab-notice-detail').textContent = p.kind === 'cap'
            ? '쓰지 않는 탭을 닫으면 새 탭을 열 수 있습니다. 닫은 대화는 기록에 남습니다.' : String(p.detail || '');
        $('tab-notice-open').hidden = p.kind !== 'cap';
        $('tab-notice').hidden = false;
    }
    $('tab-notice-x').addEventListener('click', () => { $('tab-notice').hidden = true; });
    $('tab-notice-open').addEventListener('click', () => {
        $('tab-notice').hidden = true;
        vscode.postMessage({ type: 'show_open_chats' });
    });
    $('new-tab-btn').addEventListener('click', () => {
        vscode.postMessage({ type: 'new_tab' });
    });
    const historyPanel = window.GtasHistory
        ? window.GtasHistory.create($('history-panel'), (m) => vscode.postMessage(m)) : null;
    $('history-btn').addEventListener('click', () => {
        if (historyPanel) historyPanel.toggle();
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
            if (saved[id]) section.classList.add('collapsed');
            header.addEventListener('click', (e) => {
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
