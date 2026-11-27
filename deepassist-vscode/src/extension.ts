/**
 * DeepAssist VSCode 확장 — 진입점.
 *
 * - WSClient: 서버 통신
 * - ChatController: 채팅 상태 + 대화 사본 + webview 메시지 라우팅
 * - ChatPanelProvider: editor 영역 WebviewPanel — **채팅 표면은 이것 하나다**
 * - SettingsViewProvider: 설정 webview (사이드바 — Activity Bar의 DeepAssist 컨테이너)
 * - OutputChannelLogger: 상태 로그 누적 + 파일 저장
 * - GtasStatusBar: 상태바
 * - ToolExecutor: 위임 도구 실행 (LLM 호출은 서버 측 직접 — chat·agent 모드 모두)
 */

import * as vscode from 'vscode';
import * as path from 'path';
import { WSClient } from './connection/ws-client';
import { AuthManager } from './connection/auth';
import { ChatController } from './providers/chat-controller';
import { PromptHistory } from './providers/prompt-history';
import { ChatPanelProvider } from './providers/chat-panel';
import { SettingsViewProvider } from './providers/settings-view';
import { SkillsState } from './skills/skill-sync';
import { SkillActions, skillsDir } from './skills/skill-commands';
import { skillsDirProblem } from './skills/skill-folder';
import { EffectiveSettings } from './util/effective-settings';
import { CredentialStore } from './util/credential-store';
import { OutputChannelLogger } from './providers/output-channel';
import { GtasStatusBar } from './providers/status-bar';
import { ToolExecutor } from './executor/tool-executor';
import { resolveWorkspace } from './util/workspace-default';
import { capToolResult, TOOL_RESULT_MAX_BYTES } from './util/tool-result-cap';
import { parseImageSupport, visionAllowed, type ImageSupport } from './util/image-sniff';
import { prunePastedImages, savePastedImage } from './util/pasted-images';
import { buildWorkspaceMetadata } from './util/workspace-metadata';
import { resolveIdentity } from './util/identity';
import { UpdateNotifier } from './update/update-notice';
import { LEASE_RENEW_MS, SdkTranscriptStore } from './transcript/sdk-transcript-store';
import {
    ConversationItem, RESTART_INTERRUPTED_REASON, SWITCHED_INTERRUPTED_REASON, SdkTranscriptSync,
} from './transcript/sdk-transcript-sync';
import { ScreenPersister } from './transcript/screen-persister';
import { CONVERSATION_LIST_ENABLED } from './features';

/** 이 워크스페이스의 활성 대화 id(Phase 3) — `workspaceState` 키. */
const ACTIVE_CONVERSATION_KEY = 'gtas.transcript.activeConversation';
/** 확장 종료 시 화면 사본 저장·잠금 해제(Phase 3). `deactivate`가 기다린다. */
let shutdownTranscript: (() => Promise<void>) | undefined;
import {
    openEditedFile, showFile, showDiff, focusFileColumn, hasChatTab,
} from './util/editor-target';

/** 첫 활성화 자동 열기를 이미 했는가(`globalState`). 머신마다 한 번이다. */
const CHAT_AUTO_OPENED_FLAG = 'deepassist.chatAutoOpened';

/**
 * 빌드 시점에 주입되는 기본 서버 URL. `esbuild.js`가 리포 `.env`의 `GTAS_SERVER_URL`을
 * define으로 굽는다(값이 없으면 빈 문자열). 배포 대상 IP를 소스에 남기지 않기 위한 것.
 */
declare const __DEFAULT_SERVER_URL__: string;

export async function activate(context: vscode.ExtensionContext) {
    const config = vscode.workspace.getConfiguration('gtas');
    const cfgServerUrl = (config.get<string>('serverUrl', '') || '').trim();
    const envServerUrl = (process.env.GTAS_SERVER_URL || '').trim();
    const bakedServerUrl = (typeof __DEFAULT_SERVER_URL__ === 'string'
        ? __DEFAULT_SERVER_URL__ : '').trim();
    const serverUrl = cfgServerUrl || envServerUrl || bakedServerUrl;
    const serverUrlSource = cfgServerUrl ? '설정 gtas.serverUrl'
        : envServerUrl ? '환경변수 GTAS_SERVER_URL'
            : bakedServerUrl ? '빌드 주입값(.env GTAS_SERVER_URL)'
                : '없음';

    const auth = new AuthManager(context);
    const token = await auth.ensureAuthenticated(serverUrl);

    const credentials = new CredentialStore(context);
    context.subscriptions.push(credentials);

    const wsUrl = serverUrl
        ? `${serverUrl.replace(/\/+$/, '').replace(/\/ws$/, '')}/ws`
        : '';
    if (!wsUrl) {
        void vscode.window.showWarningMessage(
            'DeepAssist: 서버 주소가 설정되지 않았습니다. 설정 gtas.serverUrl 에 '
            + 'ws://<서버-IP>:8000 형식으로 입력하세요.',
            '설정 열기',
        ).then((sel) => {
            if (sel) {
                void vscode.commands.executeCommand(
                    'workbench.action.openSettings', 'gtas.serverUrl');
            }
        });
    }

    const effectiveSettings = new EffectiveSettings('gtas');
    const wsClient = new WSClient(wsUrl, token, credentials, effectiveSettings);

    const workspace = resolveWorkspace();
    const toolExecutor = new ToolExecutor(workspace);
    /** 서버의 이미지 입력 광고(연결 단위) · 서버가 내려준 프로바이더 메타 — session_init에서 세우고 끊기면 내린다. */
    let currentImageSupport: ImageSupport | null = null;
    let serverProviders: any[] = [];

    const logger = new OutputChannelLogger('DeepAssist');
    const statusBar = new GtasStatusBar();
    context.subscriptions.push(statusBar, logger);

    logger.log(`서버 URL: ${wsUrl || '(미설정)'} — 출처: ${serverUrlSource}`);
    statusBar.setServerInfo(wsUrl, serverUrlSource);
    wsClient.setLogger(logger);

    const updateNotifier = new UpdateNotifier(
        context, logger, wsUrl || serverUrl, () => statusBar.isRunning());

    effectiveSettings.setLogger(logger);
    await credentials.load(logger);
    await migrateLegacySettings(context, logger);
    await migrateToProviderScopedSettings(context, logger);

    const refreshPolicy = (): 'keep' | 'delete' => vscode.workspace.getConfiguration('gtas.transcript')
        .get<string>('onRefresh', 'delete') === 'keep' ? 'keep' : 'delete';
    const transcriptSync = new SdkTranscriptSync({
        store: new SdkTranscriptStore(path.join(context.globalStorageUri.fsPath, 'transcripts')),
        sendAck: (id, ack) => { wsClient.send('sdk_transcript_ack', id, ack as any); },
        send: (type, id, payload) => wsClient.send(type as any, id, payload),
        postToChat: (m) => chatController.postMessage(m as any),
        setRestoring: (on) => chatController.setRestoring(on),
        offerContinue: (offer) => chatController.setContinueOffer(offer),
        status: (text) => { vscode.window.setStatusBarMessage(text, 8000); },
        log: (m) => logger.log(m),
        settings: () => {
            const c = vscode.workspace.getConfiguration('gtas.transcript');
            return {
                enabled: c.get<boolean>('enabled', true) !== false,
                retentionDays: Math.max(0, Number(c.get<number>('retentionDays', 3)) || 0),
                maxTotalMb: Math.max(0, Number(c.get<number>('maxTotalMb', 500)) || 0),
                autoContinue: c.get<boolean>('autoContinue', true) !== false,
            };
        },
        serverUrl: wsUrl || serverUrl,
        workspace: () => resolveWorkspace(),
        clientVersion: String(context.extension?.packageJSON?.version || ''),
        pointer: {
            get: () => context.workspaceState.get<string>(ACTIVE_CONVERSATION_KEY),
            set: (id) => { void context.workspaceState.update(ACTIVE_CONVERSATION_KEY, id); },
        },
        onLeaseLost: () => { wsClient.manualReconnect(); },
        refreshPolicy: () => refreshPolicy(),
        screenTurn: () => chatController.currentTurnId(),
    });
    function safeTranscript(what: string, fn: () => void): void {
        try {
            fn();
        } catch (e: any) {
            logger.log(`세션 기록 — ${what} 실패(기존 동작은 계속): ${e?.stack || e}`);
        }
    }
    wsClient.on('sdk_transcript_append', (msg) => transcriptSync.onAppend(msg.payload as any));
    wsClient.on('sdk_transcript_commit', (msg) => transcriptSync.onCommit(msg.payload as any));
    wsClient.on('sdk_transcript_restore_result', (msg) => transcriptSync.onRestoreResult(msg.payload));
    const transcriptPruneTimer = setInterval(() => { void transcriptSync.prune(); }, 6 * 3600 * 1000);
    context.subscriptions.push({ dispose: () => clearInterval(transcriptPruneTimer) });

    const chatController = new ChatController(
        wsClient,
        () => statusBar.setRunning('실행 중'),
        (action, filepath, extra) => handleModifiedFileAction(action, filepath, workspace, toolExecutor, wsClient, chatController, extra),
        () => {
            logger.log('새로고침 — UI 초기화 + 서버 세션 리셋 + 재연결');
            void (async () => {
                if (refreshPolicy() === 'keep' && !statusBar.isRunning()) {
                    chatController.setSwitching(true);
                    await transcriptSync.waitForCommit(3000);
                }
                transcriptSync.onRefresh();
                wsClient.sendSessionReset();
                wsClient.manualReconnect();
            })();
        },
        () => vscode.commands.executeCommand('gtas.openSettingsView'),
        () => { void chatPanelProvider.reveal({ preserveFocus: true }); },
        (m) => logger.log(m),
    );

    chatController.setTurnCounter(transcriptSync);
    chatController.setPromptHistory(new PromptHistory(context.workspaceState));

    // ── 이미지 첨부(붙여넣기 · 📎 · 드롭) — docs/design/image-input.html 2·3단계 ──
    // 광고(`currentImageSupport`)와 모델 판정은 연결 단위다. 지금 모델은 서버 실행과 같은 규칙으로 정한다:
    // 사용자가 고른 프로바이더의 모델 → 비면 서버가 내려준 그 프로바이더의 기본 모델(`default_model`).
    const pastedStorage = context.globalStorageUri.fsPath;
    const currentModel = (): string => {
        const provider = effectiveSettings.get<string>('llmProvider', '') || '';
        const per = effectiveSettings.get<Record<string, { model?: string }>>('providerConfigs', {}) || {};
        const chosen = (per[provider] || {}).model || '';
        if (chosen) return chosen;
        const meta = serverProviders.find((p: any) => p && p.id === provider) as any;
        return String((meta && meta.default_model) || '');
    };
    chatController.setImageAttach({
        paste: async (image) => {
            const support = currentImageSupport;
            if (!support) return { ok: false, reason: '연결된 서버가 이미지 입력을 켜지 않았습니다' };
            if (!visionAllowed(support, currentModel())) {
                return { ok: false, reason: `지금 모델(${currentModel() || '기본값'})은 이미지를 볼 수 없습니다 — 설정에서 이미지를 볼 수 있는 모델을 고르세요` };
            }
            return savePastedImage(pastedStorage, image, support.maxBytes);
        },
        pick: async () => {
            const folder = vscode.workspace.workspaceFolders?.[0]?.uri;
            const picked = await vscode.window.showOpenDialog({
                canSelectMany: true, canSelectFiles: true, canSelectFolders: true, openLabel: '첨부', defaultUri: folder,
            });
            return (picked || []).filter((u) => u.scheme === 'file' || u.scheme === 'vscode-remote').map((u) => u.fsPath);
        },
        resolveUris: (uris) => {
            const out: string[] = [];
            for (const raw of uris) {
                try {
                    const u = vscode.Uri.parse(raw.trim(), true);
                    if (u.scheme === 'file' || u.scheme === 'vscode-remote') out.push(u.fsPath);
                } catch { /* 경로가 아닌 항목(텍스트 등)은 버린다 */ }
            }
            return out;
        },
    });
    void (async () => {
        try {
            const days = Math.max(0, Number(vscode.workspace.getConfiguration('gtas.transcript').get<number>('retentionDays', 3)) || 0);
            const removed = await prunePastedImages(pastedStorage, days);
            if (removed > 0) logger.log(`붙여넣은 이미지 정리 — 보존 기간(${days}일)이 지난 ${removed}개를 지웠다`);
        } catch (e) {
            logger.log(`붙여넣은 이미지 정리 실패(기능은 계속): ${e instanceof Error ? e.message : String(e)}`);
        }
    })();
    chatController.onShowConversations(() => { void vscode.commands.executeCommand('gtas.showConversations'); });
    void vscode.commands.executeCommand('setContext', 'gtas.conversationListEnabled', CONVERSATION_LIST_ENABLED);
    chatController.onBeforeReset((screen) => {
        if (refreshPolicy() === 'keep') transcriptSync.archiveScreen(screen());
    });

    async function showConversationList(): Promise<void> {
        if (!CONVERSATION_LIST_ENABLED) return;
        if (statusBar.isRunning() || transcriptSync.isRestoring()) {
            vscode.window.showInformationMessage('DeepAssist: 실행 중인 작업이나 복원이 끝난 뒤에 대화 목록을 여세요.');
            return;
        }
        type Pick = vscode.QuickPickItem & { item?: ConversationItem; fresh?: boolean };
        const trash = { iconPath: new vscode.ThemeIcon('trash'), tooltip: '이 대화의 기록 삭제' };
        const ago = (t: number) => {
            const m = Math.max(0, Math.round((Date.now() - t) / 60000));
            return m < 1 ? '방금' : m < 60 ? `${m}분 전` : m < 1440 ? `${Math.round(m / 60)}시간 전` : `${Math.round(m / 1440)}일 전`;
        };
        const build = async (): Promise<Pick[]> => {
            const items = await transcriptSync.listConversations();
            return [
                {
                    label: '$(add) 새 대화 시작', fresh: true,
                    description: transcriptSync.activeConversationId()
                        ? '지금 대화는 목록에 남깁니다' : '지금 대화는 저장돼 있지 않아 목록에 남지 않습니다',
                },
                ...items.map((it): Pick => ({
                    label: `${it.current ? '$(circle-filled) ' : ''}${it.title}`,
                    description: `${it.turns}턴 · ${ago(it.updatedAt)}`,
                    detail: it.resumable ? undefined : it.why,
                    buttons: it.current || it.heldByOther ? [] : [trash],
                    item: it,
                })),
            ];
        };
        const qp = vscode.window.createQuickPick<Pick>();
        qp.ignoreFocusOut = true;
        qp.title = 'DeepAssist: 대화 목록';
        qp.placeholder = '이어갈 대화를 고르세요 — 지금 대화는 지우지 않고 남깁니다';
        qp.matchOnDescription = true;
        qp.items = await build();
        qp.onDidTriggerItemButton(async (e) => {
            const it = e.item.item;
            if (!it) return;
            const ok = await vscode.window.showWarningMessage(
                `"${it.title}" 대화의 기록을 삭제할까요? 되돌릴 수 없습니다.`, { modal: true }, '삭제');
            if (ok !== '삭제') return;
            const r = await transcriptSync.deleteConversation(it.id);
            if (r.error) vscode.window.showWarningMessage(`DeepAssist: ${r.error}`);
            qp.items = await build();
        });
        const picked = await new Promise<Pick | undefined>((resolve) => {
            qp.onDidAccept(() => resolve(qp.selectedItems[0]));
            qp.onDidHide(() => resolve(undefined));
            qp.show();
        });
        qp.dispose();
        if (!picked) return;
        if (picked.item?.current) return;
        if (statusBar.isRunning() || transcriptSync.isRestoring()) {
            vscode.window.showInformationMessage('DeepAssist: 실행 중인 작업이 있어 대화를 바꾸지 않았습니다.');
            return;
        }
        if (picked.item && !picked.item.resumable) {
            vscode.window.showInformationMessage(`DeepAssist: 이 대화는 이어갈 수 없습니다 — ${picked.item.why}`);
            return;
        }
        chatController.setSwitching(true);
        await screenPersister.flush();
        await transcriptSync.waitForCommit(3000);
        if (picked.fresh) {
            logger.log('대화 목록 — 새 대화 시작(지금 대화는 보관)');
            transcriptSync.onRefresh('keep');
            chatController.replaceScreen(null, '');
        } else {
            const it = picked.item!;
            const r = await transcriptSync.switchTo(it.id);
            if ('error' in r) {
                chatController.setSwitching(false);
                vscode.window.showWarningMessage(`DeepAssist: 대화를 바꾸지 못했습니다 — ${r.error}`);
                return;
            }
            logger.log(`대화 목록 — "${it.title}"(으)로 전환`);
            try {
                chatController.replaceScreen(r.screen, SWITCHED_INTERRUPTED_REASON);
            } catch (e: any) {
                logger.log(`대화 목록 — 화면 사본을 되살리지 못했다(빈 화면으로): ${e?.message || e}`);
                chatController.replaceScreen(null, '');
            }
            void chatPanelProvider.reveal();
        }
        wsClient.sendSessionReset();
        wsClient.manualReconnect();
    }

    const screenPersister = new ScreenPersister({
        source: chatController.screenSource(),
        canSave: () => transcriptSync.canSaveScreen(),
        save: (part) => transcriptSync.saveScreen(part),
        log: (m) => logger.log(m),
    });
    chatController.onTranscriptChange(() => screenPersister.schedule());
    const adopted = await transcriptSync.adopt();
    void transcriptSync.prune();
    if (adopted?.screen) {
        try {
            chatController.restoreScreen(adopted.screen, RESTART_INTERRUPTED_REASON);
            const savedAt = Number((adopted.screen as any)?.saved_at) || 0;
            if (savedAt) logger.log(`세션 기록 — 화면 사본 복원(${Math.round((Date.now() - savedAt) / 60000)}분 전 저장)`);
        } catch (e: any) {
            logger.log(`세션 기록 — 화면 사본을 되살리지 못했다(새 화면으로 시작): ${e?.message || e}`);
        }
    }
    const leaseTimer = setInterval(() => { void transcriptSync.renewLease(); }, LEASE_RENEW_MS);
    context.subscriptions.push({ dispose: () => clearInterval(leaseTimer) });
    shutdownTranscript = async () => {
        clearInterval(leaseTimer);
        transcriptSync.stopWaiting();
        await screenPersister.dispose();
        await transcriptSync.dispose();
    };
    const chatPanelProvider = new ChatPanelProvider(context, chatController, (m) => logger.log(m));
    const settingsProvider = new SettingsViewProvider(context, wsClient, credentials, effectiveSettings);

    context.subscriptions.push(
        vscode.window.registerWebviewViewProvider(
            SettingsViewProvider.viewType,
            settingsProvider,
            { webviewOptions: { retainContextWhenHidden: true } },
        ),
        vscode.window.registerWebviewPanelSerializer(ChatPanelProvider.viewType, chatPanelProvider),
    );

    const skillsState = new SkillsState(wsClient, skillsDir, (m) => logger.log(m));
    const skillActions = new SkillActions(skillsState, (m) => logger.log(m));
    skillsState.onChange((v) => settingsProvider.setUserSkills(v));
    const runSkillAction = (action: string, name?: string) => {
        const job = action === 'new' ? skillActions.newSkill()
            : action === 'import' ? skillActions.importSkill()
            : action === 'open_folder' ? skillActions.openFolder()
            : action === 'edit' && name ? skillActions.editSkill(name)
            : action === 'delete' && name ? skillActions.removeSkill(name)
            : Promise.resolve();
        job.catch((e) => {
            const m = e instanceof Error ? e.message : String(e);
            logger.log(`내 스킬 동작(${action}) 실패: ${m}`);
            void vscode.window.showErrorMessage(`DeepAssist: ${m}`);
        });
    };
    settingsProvider.setSkillAction(runSkillAction);
    chatController.setSkillAction((a) => { if (a === 'new') runSkillAction('new'); });
    const noteSkillsDir = () => {
        const why = skillsDirProblem(vscode.workspace.getConfiguration('gtas').get<string>('skillsDir', ''));
        logger.log(why ? `⚠ ${why}` : `내 스킬 폴더: ${skillsDir()}`);
    };
    noteSkillsDir();
    void skillActions.watch();
    context.subscriptions.push(
        skillActions,
        { dispose: () => skillsState.dispose() },
        vscode.workspace.onDidSaveTextDocument((d) => skillActions.onSaved(d)),
        vscode.workspace.onDidChangeConfiguration((e) => {
            if (e.affectsConfiguration('gtas.skillsDir')) {
                noteSkillsDir();
                void skillActions.watch();
                void skillsState.syncNow();
            }
        }),
        vscode.commands.registerCommand('gtas.newSkill', () => runSkillAction('new')),
        vscode.commands.registerCommand('gtas.importSkill', () => runSkillAction('import')),
        vscode.commands.registerCommand('gtas.openSkillsFolder', () => runSkillAction('open_folder')),
    );
    wsClient.on('skills_sync_result', (msg) => {
        if (skillsState.onSyncResult(msg.payload || {})) chatController.postMessage(msg);
    });


    wsClient.on('tool_request', async (msg) => {
        const requestId: string = msg.payload.id;
        const toolName: string = msg.payload.tool_name || '';
        const HEARTBEAT_TOOLS = new Set([
            'Bash', 'RunInTerminal',
            'GetDiagnostics', 'Glob', 'Grep', 'GetOutline', 'FindReferences',
        ]);
        let heartbeatTimer: NodeJS.Timeout | undefined;
        let heartbeatStart = Date.now();
        if (HEARTBEAT_TOOLS.has(toolName)) {
            heartbeatTimer = setInterval(() => {
                const elapsed = (Date.now() - heartbeatStart) / 1000;
                wsClient.sendToolProgress(requestId, elapsed);
            }, 25_000);
        }
        let result;
        try {
            result = await toolExecutor.execute(msg.payload as any);
        } finally {
            if (heartbeatTimer) clearInterval(heartbeatTimer);
        }
        const capped = capToolResult(result);
        if (capped !== result) {
            logger.log(`⚠️ 도구 결과가 너무 커서 잘라 보냈다 — ${toolName} · `
                + `${Buffer.byteLength(String((result as any)?.output ?? ''), 'utf-8')}바이트 → ${TOOL_RESULT_MAX_BYTES}바이트`);
        }
        wsClient.send('tool_result', requestId, capped);
        if (['Write', 'Edit'].includes(msg.payload.tool_name) && msg.payload.arguments?.file_path) {
            try {
                const uri = vscode.Uri.file(
                    path.resolve(workspace, msg.payload.arguments.file_path)
                );
                await openEditedFile(uri);
            } catch (_) { }
        }
    });

    wsClient.on('tool_cancel', (msg) => {
        const id: string = msg.payload?.id || '';
        const outcome = toolExecutor.cancel(id);
        const label = {
            'aborted': '실행 중단',
            'not-abortable': '중단 불가 도구 — 곧 끝남(즉답 계열)',
            'not-found': '해당 실행 없음(이미 완료)',
        }[outcome];
        logger.log(`서버 취소 통지: id=${id} reason=${msg.payload?.reason || '-'} → ${label}`);
    });

    wsClient.on('status_update', (msg) => {
        logger.log(msg.payload.message || '');
        chatController.postMessage(msg);
        if (msg.payload.phase) {
            statusBar.setRunning(msg.payload.phase, msg.payload.turn, msg.payload.max_turns);
        }
    });

    wsClient.on('agent_text', (msg) => chatController.postMessage(msg));
    wsClient.on('progress_update', (msg) => chatController.postMessage(msg));
    wsClient.on('tool_call_start' as any, (msg) => chatController.postMessage(msg));
    wsClient.on('tool_call_update', (msg) => chatController.postMessage(msg));
    wsClient.on('agent_activity' as any, (msg) => chatController.postMessage(msg));
    wsClient.on('finding_added', (msg) => chatController.postMessage(msg));
    wsClient.on('phase_enter' as any, (msg) => chatController.postMessage(msg));
    wsClient.on('phase_exit' as any, (msg) => chatController.postMessage(msg));
    wsClient.on('modified_file_diff' as any, (msg) => chatController.postMessage(msg));
    wsClient.on('approval_request' as any, (msg) => chatController.postMessage(msg));
    wsClient.on('approval_resolved' as any, (msg) => chatController.postMessage(msg));
    wsClient.on('clarification_request' as any, (msg) => chatController.postMessage(msg));
    wsClient.on('steer_status', (msg) => {
        const p = msg.payload || {};
        if (p.state === 'rejected' || p.state === 'dropped') {
            logger.log(`추가 지시 ${p.state}: id=${p.id || '-'} reason=${p.reason || '-'}`);
        }
        chatController.postMessage(msg);
    });

    const onTurnEnded = (): void => {
        statusBar.setIdle();
        safeTranscript('onTurnCompleted', () => transcriptSync.onTurnCompleted());
        void updateNotifier.notifyTurnIdle();
    };
    chatController.setTurnLostHandler(onTurnEnded);
    wsClient.setTurnProbe(() => chatController.openTurnId());
    wsClient.onServerTurnState(({ turn, running }) => chatController.noteServerTurnState(turn, running));
    wsClient.on('agent_complete', (msg) => {
        chatController.postMessage(msg);
        onTurnEnded();
    });

    wsClient.on('session_init', (msg) => {
        chatController.setApps(msg.payload.apps || []);
        safeTranscript('onSessionInit', () => transcriptSync.onSessionInit(msg.payload));
        chatController.postMessage(msg);
        void updateNotifier.handleSessionInit(msg.payload);
        try { settingsProvider.setSkillsFromServer(msg.payload || {}); }
        catch (e) { logger.log(`설정 패널 스킬 반영 실패: ${e instanceof Error ? e.message : String(e)}`); }
        try { skillsState.onSessionInit(msg.payload || {}); }
        catch (e) { logger.log(`내 스킬 동기화 시작 실패: ${e instanceof Error ? e.message : String(e)}`); }
        const cfg = msg.payload.config || {};
        const imageSupport = parseImageSupport(cfg);
        currentImageSupport = imageSupport;
        serverProviders = Array.isArray(cfg.providers) ? cfg.providers : [];
        toolExecutor.setImageSupport(imageSupport);
        logger.log(imageSupport
            ? `이미지 입력: 켜짐 — 모델 ${imageSupport.visionModels.join(', ')} · 최대 ${imageSupport.maxBytes}바이트`
            : '이미지 입력: 서버가 광고하지 않음(이미지 파일은 종전대로 바이너리로 다룬다)');
        if (cfg.providers || cfg.LLM_PROVIDERS) {
            settingsProvider.setProvidersFromServer(
                cfg.providers || cfg.LLM_PROVIDERS,
                cfg.default_provider,
            );
        }
    });

    wsClient.on('test_llm_connection_result' as any, (msg) => {
        const p = msg.payload || {};
        settingsProvider.handleTestResult(p.id || '', !!p.ok, p.message || '');
    });


    wsClient.on('error', (msg) => {
        const p = msg.payload || {};
        const m = p.message || '알 수 없는 에러';
        logger.log(`❌ ${m}${p.code ? ` (code=${p.code})` : ''}`);
        chatController.postMessage(msg);
        safeTranscript('onError', () => transcriptSync.onError(p));
        if (p.code !== 'busy') vscode.window.showErrorMessage(`DeepAssist: ${m}`);
    });

    wsClient.onConnectionChange((info) => {
        safeTranscript('onConnection', () => transcriptSync.onConnection(info, statusBar.isRunning()));
        statusBar.setConnected(info.connected);
        chatController.notifyConnection(info);
        settingsProvider.setSkillsConnection(info.connected);
        skillsState.onConnection(info.connected);
        if (!info.connected) {
            toolExecutor.setImageSupport(null);
            currentImageSupport = null;
            const n = toolExecutor.cancelAll();
            if (n > 0) logger.log(`연결 끊김 — 실행 중이던 위임 도구 ${n}건 중단`);
        }
        if (info.connected) {
            void (async () => {
                try {
                    const meta = await buildWorkspaceMetadata();
                    meta.client_version = String(context.extension?.packageJSON?.version || '');
                    meta.transcript = transcriptSync.metadataFields();
                    if (!wsClient.isConnected) return;
                    wsClient.sendWorkspaceMetadata(meta);
                    logger.log(`✓ workspace_metadata 전송 [os=${meta.client_os} shell=${meta.shell}`
                        + ` runtimes=${Object.keys(meta.interpreters || {}).join(',') || '-'}]`);
                } catch (e: any) {
                    logger.log(`⚠️ workspace_metadata 빌드 실패: ${e?.message || e}`);
                }
            })();
        }
    });

    context.subscriptions.push(
        vscode.commands.registerCommand('gtas.showConversations', () => showConversationList()),
        vscode.commands.registerCommand('gtas.deleteTranscripts', async () => {
            const ok = await vscode.window.showWarningMessage(
                'DeepAssist가 이 PC에 저장한 대화 기록을 모두 삭제할까요? 되돌릴 수 없습니다.',
                { modal: true }, '삭제');
            if (ok !== '삭제') return;
            const n = await transcriptSync.deleteAll();
            vscode.window.showInformationMessage(`DeepAssist: 저장된 대화 기록 ${n ?? 0}개를 삭제했습니다.`);
        }),
        vscode.commands.registerCommand('gtas.sendPrompt', async () => {
            await chatPanelProvider.reveal();
            chatController.focusInput();
        }),
        vscode.commands.registerCommand('gtas.openChatInEditor', () => chatPanelProvider.reveal()),
        vscode.commands.registerCommand('gtas.stop', () => {
            safeTranscript('noteStopRequested', () => transcriptSync.noteStopRequested());
            wsClient.send('stop_request', '', {});
        }),
        vscode.commands.registerCommand('gtas.switchApp', async () => {
            const apps = chatController.getApps();
            const picked = await vscode.window.showQuickPick(
                apps.filter((a) => a.enabled !== false).map((a) => ({
                    label: `${a.icon} ${a.name}`,
                    description: a.description,
                    appId: a.id,
                })),
                { placeHolder: 'Agent App 선택' },
            );
            if (picked) {
                chatController.switchApp((picked as any).appId);
            }
        }),
        vscode.commands.registerCommand('gtas.configure', () => {
            vscode.commands.executeCommand('workbench.action.openSettings', 'gtas');
        }),
        vscode.commands.registerCommand('gtas.openSettingsView', () => {
            vscode.commands.executeCommand('gtas.settingsView.focus');
        }),
        vscode.commands.registerCommand('gtas.showLogs', () => {
            logger.show();
        }),
        vscode.commands.registerCommand('gtas.checkForUpdate', () => {
            void updateNotifier.checkNow();
        }),
        vscode.commands.registerCommand(
            'gtas.attachToContext',
            (uri?: vscode.Uri, uris?: vscode.Uri[]) => {
                if (uris && uris.length > 0) {
                    const paths = uris
                        .filter((u) => u.scheme === 'file')
                        .map((u) => u.fsPath);
                    if (paths.length > 0) {
                        chatController.attachPaths(paths);
                        void chatPanelProvider.reveal();
                        return;
                    }
                }

                const editor = vscode.window.activeTextEditor;
                const targetUri = uri || editor?.document?.uri;
                if (!targetUri || targetUri.scheme !== 'file') {
                    vscode.window.showWarningMessage('DeepAssist: 첨부할 파일/폴더를 찾을 수 없습니다.');
                    return;
                }

                const isSameDoc = editor && editor.document.uri.toString() === targetUri.toString();
                if (isSameDoc && editor && !editor.selection.isEmpty) {
                    const sel = editor.selection;
                    const text = editor.document.getText(sel);
                    chatController.attachSnippet({
                        file: targetUri.fsPath,
                        start_line: sel.start.line + 1,
                        end_line: sel.end.line + 1,
                        text,
                    });
                    void chatPanelProvider.reveal();
                    return;
                }

                chatController.attachPaths([targetUri.fsPath]);
                void chatPanelProvider.reveal();
            },
        ),
    );


    if (!context.globalState.get<boolean>(CHAT_AUTO_OPENED_FLAG)) {
        if (!hasChatTab()) void chatPanelProvider.reveal({ preserveFocus: true });
        void context.globalState.update(CHAT_AUTO_OPENED_FLAG, true);
    }

    try {
        wsClient.setIdentity(await resolveIdentity(context, logger, wsUrl || serverUrl));
    } catch (e: any) {
        logger.log(`⚠️ 신원 해석 실패 — 신원 미보고로 접속합니다: ${e?.message || e}`);
    }

    try {
        await wsClient.connect();
        logger.log('DeepAssist Server 연결 성공');
    } catch (e: any) {
        logger.log(`DeepAssist Server 연결 실패: ${e.message}`);
        vscode.window.showWarningMessage(
            `DeepAssist 서버 연결 실패. Settings에서 서버 주소를 확인하세요. (${e.message})`,
        );
    }
}

/**
 * modified_files 카드의 액션 처리.
 * action: 'open' → 파일 열기, 'diff' → SCM Diff 뷰, 'vscode_diff' → git 무관 임시 비교,
 *         'revert' → 변경 전 콘텐츠로 되돌리고 서버에 `user_reject_change` 송신,
 *         'unrevert' → 되돌리기를 취소하고 서버에 `user_unreject_change` 송신.
 * 서버는 둘을 연결 단위로 모아 **다음 턴**에 모델에게 전한다(`Session.note_change_feedback` · `prompts.change_feedback_note`).
 * ⚠ 둘 다 보내야 한다 — 취소를 알리지 않으면 모델은 "사용자가 거부했다"는 사실과 다른 피드백을 받는다(v1.2.6까지 그랬다).
 */
async function handleModifiedFileAction(
    action: string,
    filepath: string,
    workspace: string,
    toolExecutor?: ToolExecutor,
    wsClient?: any,
    chatController?: any,
    extra?: { reason?: string | null },
): Promise<void> {
    try {
        const absPath = path.isAbsolute(filepath)
            ? filepath
            : path.resolve(workspace, filepath);
        const uri = vscode.Uri.file(absPath);
        if (action === 'revert') {
            if (!toolExecutor) {
                vscode.window.showErrorMessage('되돌리기: ToolExecutor 미초기화');
                return;
            }
            const res = await toolExecutor.revertFile(absPath);
            if (!res.ok) {
                vscode.window.showErrorMessage(`되돌리기 실패: ${res.error || '원인 불명'}`);
                return;
            }
            if (wsClient && typeof wsClient.send === 'function') {
                wsClient.send('user_reject_change', '', {
                    files: [absPath],
                    reason: extra?.reason ?? null,
                    timestamp: Date.now() / 1000,
                });
            }
            if (chatController && typeof chatController.postMessage === 'function') {
                chatController.postMessage({
                    type: 'modified_file_reverted' as any,
                    payload: { path: absPath },
                });
            }
            return;
        }
        if (action === 'unrevert') {
            if (!toolExecutor) {
                vscode.window.showErrorMessage('되돌리기 취소: ToolExecutor 미초기화');
                return;
            }
            const res = await toolExecutor.unrevertFile(absPath);
            if (!res.ok) {
                vscode.window.showErrorMessage(`되돌리기 취소 실패: ${res.error || '원인 불명'}`);
                return;
            }
            if (wsClient && typeof wsClient.send === 'function') {
                wsClient.send('user_unreject_change', '', {
                    files: [absPath],
                    timestamp: Date.now() / 1000,
                });
            }
            if (chatController && typeof chatController.postMessage === 'function') {
                chatController.postMessage({
                    type: 'modified_file_unreverted' as any,
                    payload: { path: absPath },
                });
            }
            return;
        }
        if (action === 'vscode_diff') {
            const before = toolExecutor?.getBeforeContent(absPath);
            if (before !== null && before !== undefined) {
                try {
                    const beforeUri = vscode.Uri.parse(`untitled:${absPath}.before`);
                    const doc = await vscode.workspace.openTextDocument(beforeUri);
                    const editor = await showFile(doc, { preview: true, preserveFocus: true });
                    if (doc.getText() !== before) {
                        await editor.edit((eb) => {
                            eb.replace(new vscode.Range(0, 0, doc.lineCount, 0), before);
                        });
                    }
                    const title = `${path.basename(absPath)} (변경 전 ↔ 변경 후)`;
                    await showDiff(beforeUri, uri, title);
                    return;
                } catch (e: any) {
                }
            }
            await showFile(uri, { preview: false });
            return;
        }
        if (action === 'diff') {
            try {
                await focusFileColumn();
                await vscode.commands.executeCommand('git.openChange', uri);
                return;
            } catch (_) {
            }
        }
        await showFile(uri, { preview: false });
    } catch (e: any) {
        vscode.window.showErrorMessage(`파일 열기 실패: ${e.message}`);
    }
}

/**
 * 구버전 설정 1회 정리 (v0.1.12).
 *
 * **왜 필요한가.** 예전에는 프로바이더마다 별도 URL 키(`gtas.ollamaUrl`·`gtas.vllmUrl`·
 * `gtas.openaiBaseUrl`)를 썼고, settings.json에 남은 stale 값이 서버 `.env`를 이기는 문제가
 * 있었다. 그걸 "전송 시점에 URL·모델을 강제로 비운다"로 덮어 왔는데, 그 회피 때문에 설정
 * 패널의 모델 선택이 아예 반영되지 않았다(장식). 회피를 걷어내려면 **원인인 stale 값을
 * 실제로 제거**해야 한다 — 그게 이 마이그레이션이다.
 *
 * 한 번만 돌고(globalState 플래그), 실패해도 확장 기동을 막지 않는다.
 */
async function migrateLegacySettings(
    context: vscode.ExtensionContext,
    logger: { log: (m: string) => void },
): Promise<void> {
    const FLAG = 'deepassist.migratedSettings.v0_1_12';
    if (context.globalState.get<boolean>(FLAG)) return;

    const cfg = vscode.workspace.getConfiguration('gtas');
    const removed: string[] = [];

    for (const key of ['ollamaUrl', 'vllmUrl', 'openaiBaseUrl']) {
        for (const scope of [
            vscode.ConfigurationTarget.Global,
            vscode.ConfigurationTarget.Workspace,
            vscode.ConfigurationTarget.WorkspaceFolder,
        ]) {
            try {
                if (cfg.inspect(key) === undefined) continue;
                await cfg.update(key, undefined, scope);
            } catch (_) {
            }
        }
        removed.push(key);
    }

    try {
        const provider = cfg.inspect<string>('llmProvider')?.globalValue;
        if (provider && provider.toLowerCase() === 'ollama') {
            await cfg.update('llmProvider', undefined, vscode.ConfigurationTarget.Global);
            await cfg.update('model', undefined, vscode.ConfigurationTarget.Global);
            removed.push('llmProvider(Ollama)');
        }
    } catch (_) { }

    await context.globalState.update(FLAG, true);
    logger.log(`⚙ 구버전 설정 정리 완료: ${removed.join(', ')}`);
}

/**
 * 단일 설정 → 프로바이더별 설정 이관 (v0.1.22 / ADR-0005).
 *
 * **왜 필요한가.** `gtas.model`은 모든 프로바이더가 공유하는 칸이었다. vLLM에서 적은 모델이
 * OpenAI를 골라도 그대로 따라가는 사용자 신고의 원인이고, `gtas.baseUrl`은 서버 `.env`를
 * 이기는 stale 값의 원인이었다. 두 키를 **실제로 제거**해야 회피 코드를 걷어낼 수 있다.
 *
 * `gtas.model`의 값은 버리지 않고 **그때 선택돼 있던 프로바이더의 칸**으로 옮긴다.
 * `gtas.baseUrl`은 옮길 곳이 없다 — 엔드포인트는 이제 서버 `.env`만 결정하므로 삭제한다.
 *
 * 한 번만 돌고(globalState 플래그), 실패해도 확장 기동을 막지 않는다.
 */
async function migrateToProviderScopedSettings(
    context: vscode.ExtensionContext,
    logger: { log: (m: string) => void },
): Promise<void> {
    const FLAG = 'deepassist.migratedSettings.v0_1_22';
    if (context.globalState.get<boolean>(FLAG)) return;

    const cfg = vscode.workspace.getConfiguration('gtas');
    const notes: string[] = [];

    try {
        const provider = cfg.get<string>('llmProvider', '') || '';
        const legacyModel = (cfg.get<string>('model', '') || '').trim();
        if (provider && legacyModel) {
            const configs = cfg.get<Record<string, any>>('providerConfigs', {}) || {};
            if (!configs[provider]) {
                configs[provider] = { model: legacyModel };
                await cfg.update('providerConfigs', configs, vscode.ConfigurationTarget.Global);
                notes.push(`model → providerConfigs.${provider}`);
            }
        }
    } catch (_) { }

    for (const key of ['model', 'baseUrl']) {
        for (const scope of [
            vscode.ConfigurationTarget.Global,
            vscode.ConfigurationTarget.Workspace,
            vscode.ConfigurationTarget.WorkspaceFolder,
        ]) {
            try {
                await cfg.update(key, undefined, scope);
            } catch (_) {
            }
        }
        notes.push(`-${key}`);
    }

    await context.globalState.update(FLAG, true);
    logger.log(`⚙ 프로바이더별 설정으로 이관 완료: ${notes.join(', ')}`);
}

/** 종료 — 화면 사본을 마저 쓰고 창 간 잠금을 푼다(Phase 3). VSCode가 이 프라미스를 잠시 기다린다. */
export function deactivate(): Promise<void> | undefined {
    if (!shutdownTranscript) return undefined;
    const done = shutdownTranscript().catch(() => { });
    return Promise.race([done, new Promise<void>((r) => setTimeout(r, 4000))]);
}
