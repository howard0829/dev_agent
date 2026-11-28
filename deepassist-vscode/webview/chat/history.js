/*
 * 기록 패널 — 보관된 대화를 다시 열고, 이름을 바꾸고, 보관 표시를 켜고 끄고, 지운다(docs/design/multi-session-tabs.html §04 B · §06 · ADR-0018).
 *
 * 확장과 주고받는 것(와이어가 아니다 — 서버로 가지 않는다):
 *   webview → 확장  history_request · history_open{id} · history_rename{id, title} · history_keep{id, kept} · history_delete{id}
 *   확장 → webview  history_list{items, open, max, limit{used, max}} · history_result{op, id, ok, error} · history_changed · history_show
 * 항목: id · title · turns · age(ms) · status(here | open | closing | other_window | stored | blocked) · why · running · deletable · kept.
 * 보관 표시(📌)는 기록 한도(보관 제외 `limit.max`개)와 자동 정리에서 빠진다. 켜고 끄는 결과는 확장이 정한다 — 화면은 다시 받은 목록으로만 바뀐다.
 *
 * ⚠ 시각이 아니라 나이(`age`)를 받는다 — 확장 호스트와 webview는 다른 머신일 수 있다(Remote-SSH · WSL). 묶음(오늘 · 어제 · 지난 7일 ·
 *   이전)은 이 화면의 시계로 낸다.
 * ⚠ 제목은 사용자 입력이다 — 언제나 `textContent`로 넣는다.
 * ⚠ 확인은 행 아래 확인 줄이다 — webview sandbox에서 `confirm()`·`prompt()`는 즉시 돌아온다.
 * ⚠ 이름 편집: IME 조합 중 Enter는 그 자리에서 반영하지 않고 **조합이 확정되면** 반영한다(그 자리에서 반영하면 마지막 글자가 잘리고, 버리면
 *   Windows 한국어 IME에서는 확정 뒤 Enter가 다시 오지 않아 한 번 누른 Enter가 무시됐다 — 2026-11-28 V15) · Esc는 취소 · 포커스를 잃으면 취소.
 */
(function () {
    'use strict';

    const STATUS_LABEL = {
        here: '이 탭', open: '열림', closing: '닫는 중', other_window: '다른 창에서 쓰는 중', blocked: '이어갈 수 없음',
    };
    const GROUPS = ['오늘', '어제', '지난 7일', '이전'];
    const DAY = 24 * 3600 * 1000;
    const FILTERS = [['all', '전체'], ['open', '열린 탭'], ['running', '실행 중'], ['kept', '보관']];

    function startOfDay(t) {
        const d = new Date(t);
        d.setHours(0, 0, 0, 0);
        return d.getTime();
    }

    /** 이 화면의 시계로 묶음을 정한다. */
    function groupOf(age, now) {
        const at = now - Math.max(0, Number(age) || 0);
        const today = startOfDay(now);
        if (at >= today) return GROUPS[0];
        if (at >= today - DAY) return GROUPS[1];
        if (at >= today - 6 * DAY) return GROUPS[2];
        return GROUPS[3];
    }

    function ago(age) {
        const m = Math.max(0, Math.round((Number(age) || 0) / 60000));
        return m < 1 ? '방금' : m < 60 ? `${m}분 전` : m < 1440 ? `${Math.round(m / 60)}시간 전` : `${Math.round(m / 1440)}일 전`;
    }

    function el(tag, cls, text) {
        const e = document.createElement(tag);
        if (cls) e.className = cls;
        if (text !== undefined) e.textContent = text;
        return e;
    }

    function create(root, post, opts) {
        const now = (opts && opts.now) || (() => Date.now());
        const st = { open: false, items: [], limit: null, filter: 'all', query: '', editing: null, confirming: null, note: '', loaded: false };

        root.textContent = '';
        root.classList.add('history-panel');
        const head = el('div', 'hist-head');
        head.appendChild(el('span', 'hist-heading', '기록'));
        const search = el('input', 'hist-search');
        search.type = 'search';
        search.placeholder = '제목으로 찾기';
        search.setAttribute('aria-label', '기록 검색');
        head.appendChild(search);
        const close = el('button', 'icon-btn hist-close', '×');
        close.type = 'button';
        close.title = '기록 닫기';
        close.setAttribute('aria-label', '기록 닫기');
        head.appendChild(close);
        const filters = el('div', 'hist-filters');
        filters.setAttribute('role', 'tablist');
        for (const [id, label] of FILTERS) {
            const b = el('button', 'hist-filter', label);
            b.type = 'button';
            b.dataset.filter = id;
            filters.appendChild(b);
        }
        const limitLine = el('span', 'hist-limit');
        limitLine.hidden = true;
        filters.appendChild(limitLine);
        const list = el('div', 'hist-list');
        const foot = el('div', 'hist-note');
        foot.setAttribute('aria-live', 'polite');
        root.appendChild(head);
        root.appendChild(filters);
        root.appendChild(list);
        root.appendChild(foot);

        search.addEventListener('input', () => { st.query = search.value; render(); });
        close.addEventListener('click', () => hide());
        filters.addEventListener('click', (e) => {
            const b = e.target.closest('.hist-filter');
            if (!b) return;
            st.filter = b.dataset.filter;
            render();
        });

        function visible() {
            const q = st.query.trim().toLowerCase();
            return st.items.filter((it) => {
                if (st.filter === 'open' && !['here', 'open', 'closing'].includes(it.status)) return false;
                if (st.filter === 'running' && !it.running) return false;
                if (st.filter === 'kept' && !it.kept) return false;
                return !q || String(it.title || '').toLowerCase().includes(q);
            });
        }

        function setNote(text) {
            st.note = text || '';
            foot.textContent = st.note;
            foot.hidden = !st.note;
        }

        function renderLimit() {
            const l = st.limit;
            const show = !!l && Number(l.max) > 0;
            limitLine.hidden = !show;
            if (!show) return;
            limitLine.textContent = `보관 제외 ${Number(l.used) || 0}/${Number(l.max)}`;
            limitLine.title = `보관(📌)하지 않은 대화는 ${Number(l.max)}개까지 남깁니다 — 넘으면 마지막 갱신이 오래된 것부터 지웁니다(열려 있는 대화는 지우지 않습니다)`;
        }

        function render() {
            renderLimit();
            for (const b of filters.querySelectorAll('.hist-filter')) {
                const on = b.dataset.filter === st.filter;
                b.classList.toggle('active', on);
                b.setAttribute('aria-selected', on ? 'true' : 'false');
            }
            list.textContent = '';
            const items = visible();
            if (!st.loaded) {
                list.appendChild(el('div', 'hist-empty', '불러오는 중…'));
                return;
            }
            if (items.length === 0) {
                list.appendChild(el('div', 'hist-empty', st.items.length ? '조건에 맞는 대화가 없습니다' : '보관된 대화가 없습니다'));
                return;
            }
            const t = now();
            let current = '';
            for (const it of items) {
                const g = groupOf(it.age, t);
                if (g !== current) {
                    current = g;
                    list.appendChild(el('div', 'hist-group', g));
                }
                list.appendChild(row(it));
                if (st.confirming === it.id) list.appendChild(confirmRow(it));
            }
        }

        function row(it) {
            const r = el('div', `hist-row status-${it.status}`);
            r.dataset.id = it.id;
            const main = el('button', 'hist-main');
            main.type = 'button';
            if (st.editing === it.id) {
                const input = el('input', 'hist-rename-input');
                input.value = it.title || '';
                input.maxLength = 80;
                input.setAttribute('aria-label', '새 이름');
                let enterAfterComposition = false;
                const commit = () => {
                    if (st.editing !== it.id) return;
                    const title = input.value.trim();
                    st.editing = null;
                    if (title && title !== it.title) post({ type: 'history_rename', id: it.id, title });
                    render();
                };
                input.addEventListener('keydown', (e) => {
                    if (e.key === 'Enter') {
                        e.preventDefault();
                        if (e.isComposing || e.keyCode === 229) { enterAfterComposition = true; return; }
                        enterAfterComposition = false;
                        commit();
                    } else if (e.key === 'Escape') {
                        enterAfterComposition = false;
                        e.preventDefault();
                        st.editing = null;
                        render();
                    } else {
                        enterAfterComposition = false;
                    }
                });
                input.addEventListener('compositionend', () => {
                    if (!enterAfterComposition) return;
                    enterAfterComposition = false;
                    setTimeout(commit, 0);
                });
                input.addEventListener('blur', () => {
                    if (st.editing !== it.id) return;
                    st.editing = null;
                    render();
                });
                r.appendChild(input);
                setTimeout(() => { input.focus(); input.select(); }, 0);
            } else {
                main.appendChild(el('span', 'hist-title', it.title || '(제목 없음)'));
                const meta = el('span', 'hist-meta', `${it.turns}턴 · ${ago(it.age)}`);
                if (it.kept) meta.appendChild(el('span', 'hist-badge kept', '📌 보관'));
                if (it.running) meta.appendChild(el('span', 'hist-badge running', '실행 중'));
                if (STATUS_LABEL[it.status]) meta.appendChild(el('span', `hist-badge ${it.status}`, STATUS_LABEL[it.status]));
                main.appendChild(meta);
                if (it.status === 'blocked' && it.why) main.appendChild(el('span', 'hist-why', it.why));
                main.title = it.why || '이 대화를 엽니다';
                main.addEventListener('click', () => onOpen(it));
                r.appendChild(main);
            }
            const actions = el('span', 'hist-actions');
            const ren = el('button', 'icon-btn hist-rename', '✎');
            ren.type = 'button';
            ren.title = '이름 바꾸기';
            ren.setAttribute('aria-label', '이름 바꾸기');
            ren.disabled = it.status === 'other_window';
            ren.addEventListener('click', () => { st.editing = it.id; st.confirming = null; render(); });
            const keep = el('button', 'icon-btn hist-keep', '📌');
            keep.type = 'button';
            keep.title = it.kept
                ? '보관 해제 — 다시 자동 정리(기록 한도 · 보존 기간)의 대상이 됩니다'
                : '보관 설정 — 기록 한도와 자동 정리가 지우지 않습니다';
            keep.setAttribute('aria-label', it.kept ? '보관 해제' : '보관 설정');
            keep.setAttribute('aria-pressed', it.kept ? 'true' : 'false');
            keep.classList.toggle('on', !!it.kept);
            keep.disabled = it.status === 'other_window';
            keep.addEventListener('click', () => {
                st.confirming = null;
                post({ type: 'history_keep', id: it.id, kept: !it.kept });
            });
            const del = el('button', 'icon-btn hist-delete', '🗑');
            del.type = 'button';
            del.title = it.deletable ? '지우기' : deleteBlockedReason(it);
            del.setAttribute('aria-label', '지우기');
            del.setAttribute('aria-disabled', it.deletable ? 'false' : 'true');
            del.addEventListener('click', () => {
                if (!it.deletable) { setNote(deleteBlockedReason(it)); return; }
                st.confirming = st.confirming === it.id ? null : it.id;
                render();
            });
            actions.appendChild(ren);
            actions.appendChild(keep);
            actions.appendChild(del);
            r.appendChild(actions);
            return r;
        }

        function deleteBlockedReason(it) {
            return it.status === 'here' ? '탭을 닫은 뒤 지울 수 있습니다'
                : it.status === 'open' ? '열려 있는 대화는 지울 수 없습니다 — 그 탭을 닫은 뒤 지울 수 있습니다'
                : it.status === 'closing' ? '기록에 보관하는 중입니다'
                : it.status === 'other_window' ? '다른 창에서 쓰고 있는 대화입니다' : '지울 수 없습니다';
        }

        function confirmRow(it) {
            const c = el('div', 'hist-confirm');
            c.appendChild(el('span', 'hist-confirm-text', it.kept
                ? `"${it.title || '(제목 없음)'}"은(는) 보관한 대화입니다. 지울까요? 되돌릴 수 없습니다.`
                : `"${it.title || '(제목 없음)'}"을(를) 지울까요? 되돌릴 수 없습니다.`));
            const yes = el('button', 'hist-confirm-yes', '삭제');
            yes.type = 'button';
            yes.addEventListener('click', () => {
                st.confirming = null;
                post({ type: 'history_delete', id: it.id });
                render();
            });
            const no = el('button', 'hist-confirm-no', '취소');
            no.type = 'button';
            no.addEventListener('click', () => { st.confirming = null; render(); });
            c.appendChild(yes);
            c.appendChild(no);
            return c;
        }

        function onOpen(it) {
            if (it.status === 'other_window' || it.status === 'blocked') {
                setNote(it.why || STATUS_LABEL[it.status]);
                return;
            }
            setNote('');
            if (it.status !== 'here') post({ type: 'history_open', id: it.id });
            hide();
        }

        function show() {
            st.open = true;
            root.hidden = false;
            setNote('');
            render();
            post({ type: 'history_request' });
            setTimeout(() => search.focus(), 0);
        }

        function hide() {
            st.open = false;
            st.editing = null;
            st.confirming = null;
            root.hidden = true;
        }

        render();
        return {
            show, hide,
            toggle() { if (st.open) hide(); else show(); },
            isOpen: () => st.open,
            setList(p) {
                st.items = Array.isArray(p && p.items) ? p.items : [];
                st.limit = p && p.limit && typeof p.limit === 'object' ? p.limit : null;
                st.loaded = true;
                if (st.confirming && !st.items.some((i) => i.id === st.confirming)) st.confirming = null;
                if (st.open) render();
            },
            onResult(p) {
                if (!p || p.ok) return;
                if (!st.open) show();
                setNote(String(p.error || '실패했습니다'));
            },
            onChanged() {
                if (st.open) post({ type: 'history_request' });
            },
            state: st,
        };
    }

    window.GtasHistory = { create, groupOf, ago, STATUS_LABEL };
})();
