/*
 * Progress UI — 8 시각 기능.
 * 원본 core/chat_ui.py의 render_progress() + _render_status_panel()를 포팅.
 *
 * 입력 데이터 (서버가 status_update / progress_update / tool_call_update / agent_text로 push):
 *   - status_update.payload: {message, phase, activity, turn, max_turns}
 *   - progress_update.payload: {phases: [...], sub_tasks: [...]}
 *   - tool_call_update.payload: {tool_name, arguments, result_preview, duration}
 *   - agent_text.payload: {text, is_final}
 */

(function () {
    'use strict';

    const ACTIVITY_MAP = {
        analyzing:  ['🤔', '분석 중...'],
        searching:  ['🔍', '검색 중...'],
        coding:     ['⌨️', '코드 작성 중...'],
        testing:    ['🧪', '검증 중...'],
        thinking:   ['💭', '생각 중...'],
        error:      ['😓', '오류 발생'],
        stopped:    ['⏹️', '중지됨'],
        done:       ['🎉', '완료!'],
        idle:       ['🤖', '대기 중'],
    };

    const THINKING_MESSAGES = {
        research:       '코드를 분석하고 있어요...',
        synthesis:      '설계 전략을 수립하고 있어요...',
        implementation: '코드를 작성하고 있어요...',
        review:         '코드를 리뷰하고 있어요...',
        debug:          '버그를 추적하고 있어요...',
        default:        '생각하고 있어요...',
    };

    const TOOL_ICONS = {
        Read: '📄', Write: '✏️', Edit: '✏️',
        Bash: '🖥️', Grep: '🔍', Glob: '📂',
        SearchWeb: '🌐', SearchWikipedia: '📚', SearchKnowledge: '🧠',
        LookupSymbol: '🔤', FileOutline: '📋', CallGraph: '🕸',
    };

    const STATUS_ICONS = {
        completed: '✅',
        in_progress: '🔄',
        failed: '❌',
        skipped: '⏭️',
        pending: '⬜',
    };

    /**
     * 진행 상태 컨테이너. 메시지 핸들러가 update*() 메서드를 호출하면
     * 내부 상태가 누적되고 render()에서 DOM을 갱신.
     */
    class ProgressTracker {
        constructor(container) {
            this.container = container;
            this.reset();
        }

        reset() {
            this.state = {
                activity: 'idle',
                phase: '',
                isThinking: false,
                startTime: 0,
                toolCallCount: 0,
                llmCallCount: 0,
                currentTurn: 0,
                maxTurns: 0,
                toolEntries: [],
                lastDiff: null,
                lastAgentSummary: '',
                phases: [],
                subTasks: [],
            };
            this.timerHandle = null;
        }

        /**
         * 턴 시작.
         *
         * `at`은 **이 턴이 실제로 시작한 시각**(epoch ms)이다. 턴 도중에 탭을 다시 열면
         * 확장이 기록해 둔 시각을 넘긴다 — 안 넘기면 10분째 도는 턴이 0초부터 다시 센다.
         * live 호출부는 넘기지 않는다(= 지금).
         *
         * ⚠ 시각을 **포착하는 곳**에만 `at`을 받는다. 표시하는 곳(`_elapsedText`)은 언제나
         *   실제 시계에서 시작 시각을 뺀다 — 그쪽까지 기록 시각을 읽게 하면 타이머가 멈춘다.
         */
        start(at) {
            this.reset();
            this.state.startTime = typeof at === 'number' ? at : Date.now();
            this.container.classList.add('visible');
            // collapsible wrapper의 visible도 같이 토글 (헤더+본문 표시)
            const section = document.getElementById('progress-section');
            if (section) section.classList.add('visible');
            if (this.timerHandle) clearInterval(this.timerHandle);
            // ⚠ 여기서 render()를 부르지 말 것 — tick()이어야 한다(tick 주석 참조).
            this.timerHandle = setInterval(() => this.tick(), 1000);
            this.render();
        }

        /**
         * 1초 타이머가 부르는 갱신 — **경과 시간 숫자만** 고쳐 쓴다.
         *
         * ⚠ 예전엔 타이머가 `render()`를 불렀다. render()는 컨테이너 `innerHTML`을 통째로
         *   다시 쓰므로 **매초 DOM 노드가 새로 만들어지고, 그 안의 CSS 애니메이션도 0초부터
         *   다시 시작한다.** 그래서 아바타 pulseGlow(2s)는 절반만 반복하고 '생각 중' 점
         *   (bounceDot 1.2s)은 매초 튀었다 — 사용자에게는 "애니메이션이 멈춰 있다"로 보인다
         *   (2026-09-01 재현: render() 전후로 노드 동일성 false).
         *   상태가 실제로 바뀔 때(onStatus/onProgress/onToolCall…)만 render()가 돈다.
         */
        tick() {
            const el = this.container.querySelector('[data-role="elapsed"]');
            if (!el) {            // 아직 한 번도 그리지 않았다 — 이때만 전체 렌더
                this.render();
                return;
            }
            el.textContent = this._elapsedText();
        }

        stop() {
            if (this.timerHandle) {
                clearInterval(this.timerHandle);
                this.timerHandle = null;
            }
        }

        hide() {
            this.stop();
            this.container.classList.remove('visible');
            const section = document.getElementById('progress-section');
            if (section) section.classList.remove('visible');
        }

        /**
         * 렌더를 잠시 미룬다 — `releaseRender()`가 한 번에 그린다.
         *
         * `render()`는 컨테이너를 통째로 다시 쓴다. 다시 연 탭에 열린 턴을 재생할 때는 기록된
         * 메시지 수만큼 상태가 바뀌는데, 그때마다 그리면 버려질 DOM을 그만큼 만든다.
         */
        holdRender() {
            this._renderHeld = true;
            this._renderDirty = false;
        }

        releaseRender() {
            const dirty = this._renderDirty;
            this._renderHeld = false;
            this._renderDirty = false;
            if (dirty) this.render();
        }

        /** status_update 메시지 처리 */
        onStatus(payload) {
            const { phase, activity, turn, max_turns, message } = payload || {};
            if (phase) this.state.phase = phase;
            if (activity) this.state.activity = activity;
            if (typeof turn === 'number') this.state.currentTurn = turn;
            if (typeof max_turns === 'number') this.state.maxTurns = max_turns;
            // LLM 대기 토글 + 호출 카운트 — 서버가 _call_llm 진입 시점에 매번 1회 발송
            if (message && message.includes('LLM 응답 대기')) {
                this.state.isThinking = true;
                this.state.activity = 'thinking';
                this.state.llmCallCount += 1;
            } else if (message && message.includes('LLM 응답 수신')) {
                this.state.isThinking = false;
            }
            this.render();
        }

        /** phase_enter 메시지 처리. 정규식 매칭 의존 없이 정확.
         *
         * 서버가 _enter_phase()로 발송. payload: {phase, label, activity, turn, max_turns, timestamp}.
         * 기존 onStatus의 정규식 매칭은 미마이그레이션 사이트(direct on_status 호출만)
         * 폴백으로 남아 있음. 양쪽이 같은 phase를 보내도 마지막 호출이 이김 (멱등).
         */
        onPhaseEnter(payload) {
            const { phase, activity, turn, max_turns } = payload || {};
            if (phase) this.state.phase = phase;
            if (activity) this.state.activity = activity;
            if (typeof turn === 'number') this.state.currentTurn = turn;
            if (typeof max_turns === 'number') this.state.maxTurns = max_turns;
            this.render();
        }

        /** phase_exit 메시지 처리. duration_seconds로 phase별 누적 시간 표시 가능.
         * 현재는 state 변경 없이 수신만 (향후 phase별 duration 시각화 시 활용). */
        onPhaseExit(_payload) {
            // 현재는 phase가 끝났음을 알리지만 상태 변경은 다음 phase_enter나 progress_update로
            // 처리. 단순 수신 + 디버그 로그.
        }

        /** progress_update 메시지 처리 — Phase + sub_tasks 계층 */
        onProgress(payload) {
            this.state.phases = (payload && payload.phases) || [];
            this.state.subTasks = (payload && payload.sub_tasks) || [];
            this.render();
        }

        /** tool_call_update 메시지 처리 — 타임라인 + diff. `at`은 start()와 같은 뜻이다. */
        onToolCall(payload, at) {
            const { tool_name, arguments: args = {}, duration = 0 } = payload || {};
            const summary = this._toolSummary(tool_name, args);
            this.state.toolEntries.push({
                tool: tool_name,
                summary,
                duration,
                timestamp: typeof at === 'number' ? at : Date.now(),
            });
            this.state.toolCallCount += 1;
            this.state.isThinking = false;

            if (tool_name === 'Edit') {
                this.state.lastDiff = {
                    type: 'edit',
                    file_path: args.file_path || '',
                    old_text: args.old_text || args.old_string || '',
                    new_text: args.new_text || args.new_string || '',
                };
            } else if (tool_name === 'Write') {
                const content = args.content || '';
                this.state.lastDiff = {
                    type: 'write',
                    file_path: args.file_path || '',
                    content_preview: content.split('\n').slice(0, 5).join('\n'),
                };
            }
            this.render();
        }

        /** agent_text 메시지 처리 — 행동 요약 카드 */
        onAgentText(payload) {
            const text = (payload && payload.text) || '';
            this.state.isThinking = false;
            // 추론 채널은 요약 카드에 올리지 않는다(답변만 요약한다).
            if (payload && payload.channel === 'reasoning') return;
            // ⚠ 예전엔 여기서 `<think>` 구간을 정규식으로 지웠다. 그런데 채팅 버블은 지우지
            //   않아(sanitizer가 태그만 제거) **같은 응답이 두 화면에서 다르게 보였다.**
            //   지금은 서버가 채널로 분리해 보내므로(deepassist/reasoning.py) 여기서 지울
            //   것이 없다 — 규칙이 서버 한 곳에 있다.
            const clean = text.trim();
            if (!clean) return;
            const lines = clean.split('\n')
                .map((l) => l.trim())
                .filter((l) => l && !l.startsWith('```'));
            let preview = lines.slice(0, 3).join('\n');
            if (lines.length > 3) preview += ' …';
            this.state.lastAgentSummary = preview;
            this.render();
        }

        incrementLlmCount() {
            this.state.llmCallCount += 1;
            this.render();
        }

        _toolSummary(toolName, args) {
            if (!toolName) return '도구';
            if (['Read', 'Write', 'Edit'].includes(toolName)) {
                const p = args.file_path || args.path || '';
                const short = p.split('/').pop() || '';
                return `${toolName} — ${short}`;
            }
            if (toolName === 'Bash') {
                const cmd = (args.command || '').slice(0, 50);
                return `Bash — ${cmd}`;
            }
            if (toolName === 'Glob' || toolName === 'Grep') {
                const pat = (args.pattern || '').slice(0, 40);
                return `${toolName} — ${pat}`;
            }
            if (toolName.startsWith('Search')) {
                const q = (args.query || args.keyword || '').slice(0, 40);
                return `${toolName} — ${q}`;
            }
            return toolName;
        }

        render() {
            if (this._renderHeld) {
                this._renderDirty = true;
                return;
            }
            const html = [];
            html.push(this._renderAvatar());
            html.push(this._renderMetricsAndRing());
            if (this.state.isThinking) html.push(this._renderThinkingBubble());
            // ⚠ 도구 타임라인은 **의도적으로 렌더하지 않는다**(_renderToolTimeline 주석 참조).
            //   채팅 타임라인의 인라인 카드가 같은 정보를 실행 시점부터 보여주므로 중복이다.
            if (this.state.lastDiff) html.push(this._renderDiffPreview());
            if (this.state.phases.length || this.state.subTasks.length) {
                html.push(this._renderPhaseProgress());
            }
            // 답변 요약(행동 요약 카드)은 progress 로그 맨 하단에 — 도구
            // 타임라인/Phase Progress 사이에 끼면 "답변이 로그 중간에 나온다"는
            // UX 저하. 최신 답변이 로그의 결말로 읽히도록 마지막에 push.
            if (this.state.lastAgentSummary) html.push(this._renderAgentSummary());
            this.container.innerHTML = html.filter(Boolean).join('');
        }

        _renderAvatar() {
            const [emoji, text] = ACTIVITY_MAP[this.state.activity] || ACTIVITY_MAP.idle;
            let extraCls = '';
            if (this.state.activity === 'done') extraCls = ' av-done';
            else if (['error', 'stopped'].includes(this.state.activity)) extraCls = ' av-error';
            const phaseHtml = this.state.phase
                ? `<span class="av-phase">${escapeHtml(this.state.phase)}</span>`
                : '';
            return `
                <div class="agent-avatar${extraCls}">
                    <span class="av-emoji">${emoji}</span>
                    <span class="av-text">${escapeHtml(text)}</span>
                    ${phaseHtml}
                </div>
            `;
        }

        /** 경과 시간 표시 문자열. render()와 tick()이 **같은 규칙**을 쓰도록 여기 하나에 둔다. */
        _elapsedText() {
            const elapsed = this.state.startTime
                ? Math.floor((Date.now() - this.state.startTime) / 1000)
                : 0;
            const mins = Math.floor(elapsed / 60);
            const secs = elapsed % 60;
            return `${mins}:${String(secs).padStart(2, '0')}`;
        }

        _renderMetricsAndRing() {
            const cur = this.state.currentTurn;
            const max = this.state.maxTurns;
            const pct = max > 0 ? Math.min(Math.floor((cur / max) * 100), 100) : 0;
            const conic = `conic-gradient(var(--vscode-textLink-foreground) ${pct}%, var(--vscode-panel-border) ${pct}%)`;
            return `
                <div class="metrics-row">
                    <div class="metric-card">
                        <div class="m-value" data-role="elapsed">${this._elapsedText()}</div>
                        <div class="m-label">경과</div>
                    </div>
                    <div class="metric-card">
                        <div class="m-value">${this.state.toolCallCount}</div>
                        <div class="m-label">도구</div>
                    </div>
                    <div class="metric-card">
                        <div class="m-value">${this.state.llmCallCount}</div>
                        <div class="m-label">LLM</div>
                    </div>
                    <div class="progress-ring-wrap">
                        <div class="progress-ring" style="background: ${conic};">
                            <div class="progress-ring-inner">
                                <span class="pr-pct">${pct}%</span>
                                <span class="pr-label">${cur}/${max}</span>
                            </div>
                        </div>
                    </div>
                </div>
            `;
        }

        _renderThinkingBubble() {
            const key = this.state.phase || 'default';
            const msg = THINKING_MESSAGES[key] || THINKING_MESSAGES.default;
            return `
                <div class="thinking-bubble">
                    <div class="thinking-dots"><span></span><span></span><span></span></div>
                    <span class="thinking-text">${escapeHtml(msg)}</span>
                </div>
            `;
        }

        _renderAgentSummary() {
            const txt = escapeHtml(this.state.lastAgentSummary).replace(/\n/g, '<br>');
            return `
                <div class="agent-summary">
                    <span class="as-icon">💬</span>
                    <span class="as-text">${txt}</span>
                </div>
            `;
        }

        /** 도구 타임라인 — **현재 render()에서 호출하지 않는다.**
         *
         * 채팅 타임라인에 인라인 도구 카드가 생기면서(진행 표시 개편, v0.1.37) 같은 내용이
         * 두 곳에 뜨게 됐다. 인라인 카드는 **실행 시점부터** 인자와 함께 보이고 턴이 끝나도
         * 기록으로 남는 반면, 이 패널은 완료된 최근 8건만 보여주고 턴 종료 시 사라진다 —
         * 남길 이유가 없는 쪽이 이쪽이다.
         *
         * ⚠ 함수는 지우지 않고 남긴다: `state.toolEntries` 수집은 계속되고 있어(onToolCall),
         *   인라인 카드에 문제가 생기면 render()에 한 줄 되돌리는 것으로 즉시 복구된다.
         *   되돌릴 일이 없다고 판단되면 그때 이 함수와 toolEntries를 함께 제거할 것.
         */
        _renderToolTimeline() {
            const recent = this.state.toolEntries.slice(-8);
            if (!recent.length) return '';
            const rows = recent.map((e) => {
                const icon = TOOL_ICONS[e.tool] || '🔧';
                let cls = `tl-${(e.tool || '').toLowerCase()}`;
                if (e.tool && e.tool.startsWith('Search')) cls = 'tl-search';
                const dur = e.duration > 0 ? `${e.duration.toFixed(1)}s` : '...';
                return `
                    <div class="tl-entry ${cls}">
                        <span class="tl-icon">${icon}</span>
                        <span class="tl-info">${escapeHtml(e.summary)}</span>
                        <span class="tl-time">${dur}</span>
                    </div>
                `;
            }).join('');
            return `<div class="tool-timeline">${rows}</div>`;
        }

        _renderDiffPreview() {
            const d = this.state.lastDiff;
            const fname = (d.file_path || '').split('/').pop();
            let body = '';
            if (d.type === 'edit') {
                body += `<div class="diff-hdr">✏️ ${escapeHtml(fname)}</div>`;
                (d.old_text || '').split('\n').slice(0, 4).forEach((line) => {
                    body += `<div class="diff-del">- ${escapeHtml(line)}</div>`;
                });
                (d.new_text || '').split('\n').slice(0, 4).forEach((line) => {
                    body += `<div class="diff-add">+ ${escapeHtml(line)}</div>`;
                });
            } else {
                body += `<div class="diff-hdr">📝 ${escapeHtml(fname)}</div>`;
                (d.content_preview || '').split('\n').slice(0, 5).forEach((line) => {
                    body += `<div class="diff-add">+ ${escapeHtml(line)}</div>`;
                });
            }
            return `<div class="diff-preview">${body}</div>`;
        }

        _renderPhaseProgress() {
            const all = [...this.state.phases, ...this.state.subTasks];
            const total = all.length;
            const done = all.filter((t) => t.status === 'completed').length;
            const failed = all.filter((t) => t.status === 'failed').length;
            const skipped = all.filter((t) => t.status === 'skipped').length;
            const finished = done + failed + skipped;
            const pct = total > 0 ? (finished / total) * 100 : 0;

            const childrenByPhase = new Map();
            for (const t of this.state.subTasks) {
                const pn = t.phase_num || 0;
                if (!childrenByPhase.has(pn)) childrenByPhase.set(pn, []);
                childrenByPhase.get(pn).push(t);
            }

            const lines = [];
            for (const p of this.state.phases) {
                lines.push(this._renderPhaseLine(p, childrenByPhase.get(p.num) || []));
            }
            const orphans = childrenByPhase.get(0) || [];
            for (const t of orphans) lines.push(this._renderSubTaskLine(t));

            return `
                <div class="phase-progress">
                    <div class="phase-progress-header">📋 Progress (${finished}/${total})</div>
                    <div class="phase-progress-bar"><div style="width: ${pct}%"></div></div>
                    <div class="phase-list">${lines.join('')}</div>
                </div>
            `;
        }

        _renderPhaseLine(phase, children) {
            const status = phase.status || 'pending';
            const icon = STATUS_ICONS[status] || '';
            const text = escapeHtml(phase.text || '');
            const num = phase.num || '';
            const collapsed = ['completed', 'failed', 'skipped'].includes(status);
            const cls = collapsed ? 'phase-item done' : 'phase-item';
            const summary = collapsed && children.length
                ? ` <small>(${children.filter((c) => ['completed', 'skipped'].includes(c.status)).length}/${children.length})</small>`
                : '';
            const head = `
                <div class="${cls}">
                    <span class="icon">${icon}</span>
                    <span class="label"><strong>Phase ${num}</strong> ${text}${summary}</span>
                </div>
            `;
            if (collapsed) return head;
            const sub = children.map((t) => this._renderSubTaskLine(t)).join('');
            return head + sub;
        }

        _renderSubTaskLine(item) {
            const status = item.status || 'pending';
            const icon = STATUS_ICONS[status] || '';
            const num = item.num || '';
            const text = escapeHtml(item.text || '');
            const cls = ['completed', 'failed', 'skipped'].includes(status)
                ? 'phase-item sub-task done'
                : 'phase-item sub-task';
            return `
                <div class="${cls}">
                    <span class="icon">${icon}</span>
                    <span class="label">Task ${num} ${text}</span>
                </div>
            `;
        }
    }

    /**
     * 실행 중 서브에이전트(Agent 도구) 라이브 패널.
     *
     * 서버가 흐름제어로 관측한 라이프사이클을 agent_activity 이벤트로 push:
     *   {event:'start'|'progress'|'end', agent_id, name, status, detail, tool_count, duration}
     * 정책: **실행 중인 서브에이전트만 모두 표시하고, 종료되면 즉시 제거한다.** agent_id로
     * 로스터를 유지하고 실행 중 항목은 클라 타이머로 경과초를 매초 갱신한다. 로스터가 비면
     * 패널을 숨긴다. 서버가 서브에이전트를 정의·통제하지 않으므로(SDK 몫) 순수 관측 뷰다.
     */
    class AgentsTracker {
        constructor(container) {
            this.container = container;
            this.section = document.getElementById('agents-section');
            this.countEl = document.getElementById('agents-count');
            this.reset();
        }

        reset() {
            // 삽입 순서 보존 위해 Map 사용. 실행 중 항목만 보관 — value: {name,detail,toolCount,startTime}
            this.agents = new Map();
            // agent_id → 그 항목의 DOM 행. **행을 재사용하기 위한 캐시**다(render 주석 참조).
            this.rows = new Map();
            if (this.container) this.container.innerHTML = '';
            if (this.timerHandle) { clearInterval(this.timerHandle); this.timerHandle = null; }
        }

        /** 턴 시작 — 이전 로스터 비우고 숨김(첫 start 도착 시 표시). */
        start() {
            this.reset();
            this.render();
            this._hideSection();
        }

        stop() {
            if (this.timerHandle) { clearInterval(this.timerHandle); this.timerHandle = null; }
        }

        hide() {
            this.stop();
            this.reset();
            this.render();
            this._hideSection();
        }

        _showSection() {
            if (this.section) this.section.classList.add('visible');
        }
        _hideSection() {
            if (this.section) this.section.classList.remove('visible');
        }

        _ensureTimer() {
            if (this.timerHandle) return;
            this.timerHandle = setInterval(() => {
                // 실행 중 항목이 없으면 타이머 정지(종료 항목은 이미 제거됨).
                if (this.agents.size === 0) { this.stop(); return; }
                this.render();
            }, 1000);
        }

        /** 실행 중 항목이 없으면 패널을 감추고 타이머를 멈춘다. */
        _syncVisibility() {
            if (this.agents.size === 0) {
                this.stop();
                this._hideSection();
            } else {
                this._showSection();
                this._ensureTimer();
            }
        }

        /**
         * `at`은 **이 이벤트가 실제로 도착한 시각**이다(`ProgressTracker.start` 주석 참조).
         * 새 항목의 시작 시각으로만 쓰인다 — 이미 있는 항목의 시작 시각은 바꾸지 않는다.
         */
        onActivity(payload, at) {
            const p = payload || {};
            const id = p.agent_id;
            if (!id) return;
            const event = p.event || 'progress';

            if (event === 'end') {
                // 종료 — 즉시 로스터에서 제거. 마지막 하나가 끝나면 패널을 감춘다.
                this.agents.delete(id);
            } else {
                // start / progress — 실행 중 항목으로 upsert.
                const a = this.agents.get(id);
                if (a) {
                    if (p.name) a.name = p.name;
                    if (p.detail) a.detail = p.detail;
                    if (typeof p.tool_count === 'number') a.toolCount = p.tool_count;
                } else {
                    this.agents.set(id, {
                        name: p.name || 'subagent',
                        detail: p.detail || '',
                        toolCount: p.tool_count || 0,
                        startTime: typeof at === 'number' ? at : Date.now(),
                    });
                }
            }
            this._syncVisibility();
            this.render();
        }

        _elapsedStr(a) {
            const secs = Math.max(0, (Date.now() - a.startTime) / 1000);
            const m = Math.floor(secs / 60);
            const s = Math.floor(secs % 60);
            return m > 0 ? `${m}:${String(s).padStart(2, '0')}` : `${secs.toFixed(secs < 10 ? 1 : 0)}s`;
        }

        /**
         * 로스터를 DOM에 반영한다 — **행 단위 증분 갱신**(전면 교체 금지).
         *
         * ⚠ 예전엔 `container.innerHTML = rows`로 매번 통째로 다시 그렸다. 이 패널은 1초
         *   타이머로 경과초를 갱신하므로 **매초 `.ag-spinner` 노드가 새로 만들어졌고, 회전
         *   애니메이션(agSpin 0.8s)이 그때마다 0초부터 다시 시작했다** — 0.8초짜리 회전이
         *   1초마다 리셋되니 사용자에게는 "돌다가 처음으로 튀는" 고장 난 스피너로 보인다
         *   (2026-09-01 재현: render() 전후 노드 동일성 false).
         *   그래서 살아 있는 행은 **텍스트만** 고쳐 쓰고 노드는 그대로 둔다.
         *
         * 순서: 새 항목은 append, 사라진 항목은 remove뿐이라 DOM 순서가 로스터(Map) 삽입
         * 순서와 저절로 일치한다 — 별도 정렬이 필요 없다.
         */
        render() {
            if (!this.container) return;
            if (!this.rows) this.rows = new Map();
            if (this.countEl) {
                const n = this.agents.size;
                this.countEl.textContent = n ? `(${n} 실행 중)` : '';
            }
            // 사라진 항목 제거
            for (const [id, row] of Array.from(this.rows.entries())) {
                if (this.agents.has(id)) continue;
                if (row.parentNode) row.parentNode.removeChild(row);
                this.rows.delete(id);
            }
            // 남아 있는/새로 들어온 항목 갱신
            for (const [id, a] of this.agents.entries()) {
                let row = this.rows.get(id);
                if (!row) {
                    row = this._createRow();
                    this.rows.set(id, row);
                    this.container.appendChild(row);
                }
                this._updateRow(row, a);
            }
        }

        /** 실행 중 항목 한 줄의 뼈대. 스피너 노드는 여기서 **한 번만** 만든다. */
        _createRow() {
            const row = document.createElement('div');
            row.className = 'ag-entry ag-running';
            row.innerHTML = '<div class="ag-head">'
                + '<span class="ag-status"><span class="ag-spinner"></span></span>'
                + '<span class="ag-name"></span>'
                + '<span class="ag-tools"></span>'
                + '<span class="ag-time"></span>'
                + '</div>'
                + '<div class="ag-detail"></div>';
            return row;
        }

        /** 값만 고쳐 쓴다 — textContent라 이스케이프가 필요 없다(escapeHtml 불필요). */
        _updateRow(row, a) {
            row.querySelector('.ag-name').textContent = a.name || '';
            const tools = row.querySelector('.ag-tools');
            tools.textContent = a.toolCount ? `🔧 ${a.toolCount}` : '';
            tools.hidden = !a.toolCount;
            row.querySelector('.ag-time').textContent = this._elapsedStr(a);
            const detail = row.querySelector('.ag-detail');
            detail.textContent = a.detail || '';
            detail.hidden = !a.detail;
        }
    }

    function escapeHtml(s) {
        return String(s == null ? '' : s)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }

    window.GtasProgress = { ProgressTracker, AgentsTracker };
})();
