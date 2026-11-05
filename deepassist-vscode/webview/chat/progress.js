/*
 * 실행 중 표시 — 진행 패널(`ProgressTracker`) · 서브에이전트 패널(`AgentsTracker`) · 입력창 위 상태 줄(`TurnStatus`).
 * 원본은 core/chat_ui.py의 render_progress() + _render_status_panel() 포팅이다.
 *
 * ⚠ **"지금 무엇을 하는가"는 `TurnStatus` 하나가 정한다** — 진행 패널의 아바타와 상태 줄은 그 결과를 받아 그리기만 한다.
 *   근거는 **클라가 실제로 받은 프레임**뿐이다(`tool_call_start`/`update` · `agent_activity` · `agent_text`의 채널 ·
 *   `status_update.message`). 서버가 보내지 않는 값(`activity`·`phase`·`turn`/`max_turns`·"LLM 응답 대기" 문구)을
 *   기다리던 시절 패널은 실행 내내 "🤖 대기 중" · LLM 0 · 0/0을 그렸다(2026-11-05 code-server 실측) — 같은 이유로
 *   도구·LLM 횟수 칸과 턴 진행 링을 걷어냈다. 경위: memory/trouble_shootings/vscode-client.md 2026-11-05.
 *
 * 입력 데이터:
 *   - tool_call_start / tool_call_update: {call_id, tool_name, arguments, …}
 *   - agent_activity: {event: start|progress|end, agent_id, …}
 *   - agent_text: {text, channel: answer|reasoning, …}
 *   - status_update: {message, ui_visible}
 *   - progress_update: {phases, sub_tasks} — 지금 서버는 보내지 않는다(구 서버 호환으로 렌더만 남겨 둔다)
 */

(function () {
    'use strict';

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

    /** 턴이 막 시작했거나 도구·텍스트 사이에 있을 때 — 모델이 다음 출력을 만드는 중이다. */
    const DEFAULT_ACTIVITY = Object.freeze({ icon: '💭', label: '생각하는 중' });

    /** 경과 시간 `m:ss` — 진행 패널과 상태 줄이 같은 규칙을 쓴다. */
    function formatClock(ms) {
        const total = Math.max(0, Math.floor((ms || 0) / 1000));
        const mins = Math.floor(total / 60);
        const secs = total % 60;
        return `${mins}:${String(secs).padStart(2, '0')}`;
    }

    /** 걸린 시간 문장형 — 턴 끝 표시 줄(`main.js` `appendTurnEnd`)이 쓴다. */
    function formatDuration(ms) {
        const total = Math.max(0, Math.floor((ms || 0) / 1000));
        if (total < 60) return `${total}초`;
        const h = Math.floor(total / 3600);
        const m = Math.floor((total % 3600) / 60);
        const sec = total % 60;
        if (h > 0) return m ? `${h}시간 ${m}분` : `${h}시간`;
        return sec ? `${m}분 ${sec}초` : `${m}분`;
    }

    /**
     * 도구 인자에서 "무엇에 대해"를 한 토막 뽑는다. 경로는 마지막 조각만 —
     * 서버는 클라 OS를 가정하지 않으므로 `/`와 `\`를 모두 구분자로 본다(`C:\work\a.py` · `/home/a.py`).
     */
    function toolTarget(args) {
        const a = args || {};
        const path = a.file_path || a.path || a.notebook_path;
        if (path) {
            const parts = String(path).split(/[\\/]/).filter(Boolean);
            return parts.length ? parts[parts.length - 1] : String(path);
        }
        const one = a.pattern || a.command || a.url || a.query || a.description || '';
        return String(one).replace(/\s+/g, ' ').trim().slice(0, 60);
    }

    /**
     * 이 턴이 **지금 무엇을 하고 있는가** — 입력창 위 상태 줄을 그리고, 같은 판단을 진행 패널 아바타에 넘긴다.
     *
     * 판단 순서(위가 이긴다):
     *   ① 실행 중인 서브에이전트가 있으면 "서브에이전트 N개 실행 중"(그 안에서 도는 도구 수를 덧붙인다)
     *   ② 실행 중인 도구가 하나면 "<도구> 실행 중 — <대상>", 여럿이면 "도구 N개 실행 중"
     *   ③ 서버 안내(`status_update.message`, 화면에 보이는 것만) — 다음 도구·텍스트가 오면 내려간다
     *   ④ 마지막으로 받은 텍스트가 답변이면 "응답 작성 중", 그 밖(시작 직후·추론·도구 사이)은 "생각하는 중"
     *
     * ⚠ **병렬 서브에이전트의 호출이 섞인다** — 위임 도구의 `tool_call_*`는 누가 불렀는지 싣지 않는다(서버 불변식
     *   "멀티 에이전트"). 그래서 도구는 **이름이 아니라 개수**로 합산하고(둘 이상이면 이름을 대지 않는다), 서브에이전트가
     *   있으면 그쪽을 앞세운다. 어느 쪽이 부른 호출이든 "지금 N개가 돈다"는 참이다.
     * ⚠ **`call_id`로 짝을 맞춘다** — 종료(`tool_call_update`)가 안 오면 그 도구는 턴 끝까지 "실행 중"으로 남는다.
     *   서버는 실패·타임아웃·취소·턴 종료 마감까지 모두 종료 통지를 보낸다(`tools/delegated._emit_tool_end`).
     * ⚠ **서브에이전트의 시작·종료는 개수 말고는 아무것도 바꾸지 않는다** — `agent_activity`는 라이브 패널 전용이라 버퍼가
     *   끝난 에이전트의 항목을 지운다(`transcript-buffer.ts` panelOnly). 종료에 다른 상태(예: "응답 작성 중" 해제)를 걸면
     *   다시 연 탭만 그 전이를 못 보고 처음부터 열려 있던 탭과 갈린다(`test/chat-replay.test.js` 분할 동치가 잡았다).
     * ⚠ 1초 타이머는 **경과 시간 텍스트만** 고쳐 쓴다 — 스피너 노드를 다시 만들면 회전이 매초 처음으로 튄다
     *   (진행 패널 `tick()`과 같은 교훈, 2026-09-01).
     *
     * `start(at)`의 `at`은 `ProgressTracker.start`와 같은 뜻(다시 연 탭에서 턴이 실제로 시작한 시각).
     */
    class TurnStatus {
        /**
         * @param root     `#turn-status` — 안에 `.ts-label`·`.ts-elapsed`가 있다(index.html).
         * @param onChange 판단이 바뀔 때마다 `{icon, label, title}`로 불린다(진행 패널 아바타).
         */
        constructor(root, onChange) {
            this.root = root;
            this.onChange = typeof onChange === 'function' ? onChange : null;
            this.labelEl = root ? root.querySelector('.ts-label') : null;
            this.elapsedEl = root ? root.querySelector('.ts-elapsed') : null;
            this.timerHandle = null;
            this.running = false;
            this._reset();
        }

        _reset() {
            this.startTime = 0;
            this.tools = new Map();
            this.agents = new Set();
            this.notice = '';
            this.writing = false;
            this.last = null;
        }

        start(at) {
            this._stopTimer();
            this._reset();
            this.running = true;
            this.startTime = typeof at === 'number' ? at : Date.now();
            if (this.root) this.root.hidden = false;
            this.timerHandle = setInterval(() => this.tick(), 1000);
            this._update();
        }

        /** 턴이 끝났다(어떤 경로로든) — 숨기고 타이머를 멈춘다. 멱등. */
        stop() {
            this._stopTimer();
            this.running = false;
            this._reset();
            if (this.root) this.root.hidden = true;
            if (this.labelEl) {
                this.labelEl.textContent = '';
                this.labelEl.removeAttribute('title');
            }
            if (this.elapsedEl) this.elapsedEl.textContent = '';
        }

        _stopTimer() {
            if (this.timerHandle) {
                clearInterval(this.timerHandle);
                this.timerHandle = null;
            }
        }

        tick() {
            if (this.elapsedEl) this.elapsedEl.textContent = this.elapsedText();
        }

        elapsedText() {
            return formatClock(this.startTime ? Date.now() - this.startTime : 0);
        }

        onToolStart(payload) {
            if (!this.running) return;
            const p = payload || {};
            if (!p.call_id) return;
            this.tools.set(String(p.call_id), { name: p.tool_name || '도구', target: toolTarget(p.arguments) });
            this.notice = '';
            this._update();
        }

        onToolEnd(payload) {
            if (!this.running) return;
            const p = payload || {};
            if (!p.call_id || !this.tools.delete(String(p.call_id))) return;
            this.writing = false;
            this._update();
        }

        onAgentActivity(payload) {
            if (!this.running) return;
            const p = payload || {};
            if (!p.agent_id) return;
            const id = String(p.agent_id);
            if (p.event === 'end') {
                if (!this.agents.delete(id)) return;
            } else {
                if (this.agents.has(id)) return;
                this.agents.add(id);
            }
            this._update();
        }

        onText(payload) {
            if (!this.running) return;
            const p = payload || {};
            if (!p.text) return;
            this.writing = p.channel !== 'reasoning';
            this.notice = '';
            this._update();
        }

        onStatus(payload) {
            if (!this.running) return;
            const p = payload || {};
            if (p.ui_visible === false || !p.message) return;
            this.notice = String(p.message);
            this._update();
        }

        /** 지금의 판단 — `{icon, label, title}`. `title`은 줄임표로 잘릴 수 있는 문구의 전문이다. */
        current() {
            const nTools = this.tools.size;
            if (this.agents.size > 0) {
                const extra = nTools ? ` · 도구 ${nTools}개` : '';
                return { icon: '🤖', label: `서브에이전트 ${this.agents.size}개 실행 중${extra}` };
            }
            if (nTools === 1) {
                const t = this.tools.values().next().value;
                const label = t.target ? `${t.name} 실행 중 — ${t.target}` : `${t.name} 실행 중`;
                return { icon: TOOL_ICONS[t.name] || '🔧', label };
            }
            if (nTools > 1) return { icon: '🔧', label: `도구 ${nTools}개 실행 중` };
            if (this.notice) return { icon: '⏳', label: this.notice, title: this.notice };
            if (this.writing) return { icon: '✍️', label: '응답 작성 중' };
            return DEFAULT_ACTIVITY;
        }

        _update() {
            const a = this.current();
            const key = `${a.icon}\u0000${a.label}`;
            if (this.labelEl) {
                this.labelEl.textContent = a.label;
                if (a.title) this.labelEl.title = a.title;
                else this.labelEl.removeAttribute('title');
            }
            this.tick();
            if (key === this.last) return;
            this.last = key;
            if (this.onChange) this.onChange(a);
        }
    }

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
                activity: { icon: DEFAULT_ACTIVITY.icon, label: DEFAULT_ACTIVITY.label },
                phase: '',
                startTime: 0,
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
            const section = document.getElementById('progress-section');
            if (section) section.classList.add('visible');
            if (this.timerHandle) clearInterval(this.timerHandle);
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
            if (!el) {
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

        /**
         * 지금 하는 일 — `TurnStatus`가 정해 넘긴다(아바타가 스스로 판단하지 않는다).
         * 같은 값이면 다시 그리지 않는다(`render()`는 컨테이너를 통째로 다시 써서 아바타 애니메이션이 처음부터 돈다).
         */
        setActivity(activity) {
            const a = activity || DEFAULT_ACTIVITY;
            const cur = this.state.activity;
            if (cur.icon === a.icon && cur.label === a.label && cur.title === a.title) return;
            this.state.activity = { icon: a.icon, label: a.label, title: a.title };
            this.render();
        }

        /** status_update — 서버가 `phase`를 실어 보낼 때만 아바타 옆에 적는다(지금 서버는 싣지 않는다). */
        onStatus(payload) {
            const phase = payload && payload.phase;
            if (!phase || phase === this.state.phase) return;
            this.state.phase = phase;
            this.render();
        }

        /** phase_enter — 위와 같은 뜻. 지금 서버는 보내지 않는다. */
        onPhaseEnter(payload) {
            this.onStatus(payload);
        }

        /** phase_exit 메시지 처리. duration_seconds로 phase별 누적 시간 표시 가능.
         * 현재는 state 변경 없이 수신만 (향후 phase별 duration 시각화 시 활용). */
        onPhaseExit(_payload) {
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
            if (payload && payload.channel === 'reasoning') return;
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
            if (this.state.lastDiff) html.push(this._renderDiffPreview());
            if (this.state.phases.length || this.state.subTasks.length) {
                html.push(this._renderPhaseProgress());
            }
            if (this.state.lastAgentSummary) html.push(this._renderAgentSummary());
            this.container.innerHTML = html.filter(Boolean).join('');
        }

        /**
         * 아바타 한 줄 — 지금 하는 일과 경과 시간.
         * ⚠ 경과 시간 노드(`data-role="elapsed"`)는 `tick()`이 텍스트만 고쳐 쓰는 자리다 — 이름을 바꾸지 말 것.
         */
        _renderAvatar() {
            const a = this.state.activity;
            const phaseHtml = this.state.phase
                ? `<span class="av-phase">${escapeHtml(this.state.phase)}</span>`
                : '';
            const title = a.title ? ` title="${escapeHtml(a.title)}"` : '';
            return `
                <div class="agent-avatar">
                    <span class="av-emoji">${escapeHtml(a.icon)}</span>
                    <span class="av-text"${title}>${escapeHtml(a.label)}</span>
                    ${phaseHtml}
                    <span class="av-elapsed" data-role="elapsed">${this._elapsedText()}</span>
                </div>
            `;
        }

        /** 경과 시간 표시 문자열. render()와 tick()이 **같은 규칙**을 쓰도록 여기 하나에 둔다. */
        _elapsedText() {
            return formatClock(this.state.startTime ? Date.now() - this.state.startTime : 0);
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
            this.agents = new Map();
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
                this.agents.delete(id);
            } else {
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
            for (const [id, row] of Array.from(this.rows.entries())) {
                if (this.agents.has(id)) continue;
                if (row.parentNode) row.parentNode.removeChild(row);
                this.rows.delete(id);
            }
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

    window.GtasProgress = { ProgressTracker, AgentsTracker, TurnStatus, formatClock, formatDuration };
})();
