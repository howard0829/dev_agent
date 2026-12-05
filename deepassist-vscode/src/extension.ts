/**
 * DeepAssist VSCode 확장 — 진입점.
 *
 * 창 전체가 공유하는 것을 만들고 대화 세션 관리자(`session/session-manager.ts`)에 넘긴다. **연결 하나와 거기 딸린 것**
 * (WSClient · ChatController · 세션 기록 동기화 · 도구 실행기 · 내 스킬 동기화 · 실행 중 표시)은 세션마다 한 벌이다
 * (`session/chat-session.ts`, docs/design/multi-session-tabs.html §08).
 *
 * - ChatPanelProvider: editor 영역 WebviewPanel — **채팅 표면은 세션마다 하나다**
 * - SettingsViewProvider: 설정 webview (사이드바 — Activity Bar의 DeepAssist 컨테이너) — 제어 세션의 연결을 본다
 * - OutputChannelLogger: 상태 로그 누적 + 파일 저장
 * - GtasStatusBar: 상태바(세션마다 슬롯)
 * 명령은 활성 세션(마지막으로 포커스된 탭)을 향한다.
 */

import * as vscode from 'vscode';
import * as path from 'path';
import { randomUUID } from 'crypto';
import { AuthManager } from './connection/auth';
import { PromptHistory } from './providers/prompt-history';
import { ChatPanelProvider } from './providers/chat-panel';
import { SettingsViewProvider } from './providers/settings-view';
import { SkillActions, skillsDir } from './skills/skill-commands';
import { skillsDirProblem } from './skills/skill-folder';
import { EffectiveSettings } from './util/effective-settings';
import { CredentialStore } from './util/credential-store';
import { OutputChannelLogger } from './providers/output-channel';
import { GtasStatusBar } from './providers/status-bar';
import { resolveWorkspace } from './util/workspace-default';
import { prunePastedImages } from './util/pasted-images';
import { resolveIdentity } from './util/identity';
import { UpdateNotifier } from './update/update-notice';
import { SdkTranscriptStore } from './transcript/sdk-transcript-store';
import { BeaconProber, LeaseBeacon, isBeaconEndpoint } from './transcript/lease-beacon';
import { ConversationItem, SWITCHED_INTERRUPTED_REASON } from './transcript/sdk-transcript-sync';
import { CONVERSATION_LIST_ENABLED, MULTI_TAB_ENABLED, chatSessionCap } from './features';
import { SessionManager } from './session/session-manager';
import { OpenTabs } from './session/open-tabs';
import { hasChatTab } from './util/editor-target';
import { registerChangeDocs } from './util/change-docs';

/**
 * 보존 기본값(multi-session-tabs.html M14) — 기록에서 다시 여는 기능의 전제다. 다중 탭이 켜져 있으면 보존 30일 · 새로고침(새 대화)은
 * 이전 대화를 기록에 남긴다(Claude Code의 기본 정책: cleanupPeriodDays 30 · /clear는 이전 세션을 남긴다). 꺼져 있으면 종전 값(3일 ·
 * 즉시 삭제)이다. **사용자가 직접 정한 값은 그대로다**(어느 범위든 값이 있으면 그 값). `package.json`의 default는 켠 쪽의 값이다.
 * 기록 개수 한도(ADR-0018)도 같다 — 켜져 있으면 보관 표시 제외 50개, 꺼져 있으면 한도 없음(기록 패널이 없다 — 종전 동작).
 */
const TRANSCRIPT_DEFAULTS: Record<string, { multi: unknown; single: unknown }> = {
    retentionDays: { multi: 30, single: 3 },
    onRefresh: { multi: 'keep', single: 'delete' },
    maxConversations: { multi: 50, single: 0 },
};

function transcriptSetting<T>(key: 'retentionDays' | 'onRefresh' | 'maxConversations', multi: boolean = MULTI_TAB_ENABLED): T {
    const c = vscode.workspace.getConfiguration('gtas.transcript');
    const i = c.inspect<T>(key);
    const explicit = !!i && (i.globalValue !== undefined || i.workspaceValue !== undefined || i.workspaceFolderValue !== undefined);
    const d = TRANSCRIPT_DEFAULTS[key];
    return explicit ? c.get<T>(key) as T : (multi ? d.multi : d.single) as T;
}

/** 확장 종료 시 화면 사본 저장·잠금 해제(Phase 3) — 모든 세션을 병렬로. `deactivate`가 기다린다. */
let shutdownTranscript: (() => Promise<void>) | undefined;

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
    const workspace = resolveWorkspace();

    const logger = new OutputChannelLogger('DeepAssist');
    const statusBar = new GtasStatusBar();
    context.subscriptions.push(statusBar, logger);

    logger.log(`서버 URL: ${wsUrl || '(미설정)'} — 출처: ${serverUrlSource}`);
    statusBar.setServerInfo(wsUrl, serverUrlSource);

    const updateNotifier = new UpdateNotifier(
        context, logger, wsUrl || serverUrl, () => statusBar.isAnyRunning());
    updateNotifier.checkAppliedAfterReload().catch((err) => logger.log(`⚠️ 업데이트: 적용 확인 실패 — ${err?.message || err}`));

    effectiveSettings.setLogger(logger);
    await credentials.load(logger);
    await migrateLegacySettings(context, logger);
    await migrateToProviderScopedSettings(context, logger);

    const refreshPolicy = (): 'keep' | 'delete' => transcriptSetting<string>('onRefresh') === 'keep' ? 'keep' : 'delete';
    const transcriptSettings = () => {
        const c = vscode.workspace.getConfiguration('gtas.transcript');
        return {
            enabled: c.get<boolean>('enabled', true) !== false,
            retentionDays: Math.max(0, Number(transcriptSetting<number>('retentionDays')) || 0),
            maxTotalMb: Math.max(0, Number(c.get<number>('maxTotalMb', 500)) || 0),
            maxConversations: Math.max(0, Math.floor(Number(transcriptSetting<number>('maxConversations')) || 0)),
            autoContinue: c.get<boolean>('autoContinue', true) !== false,
        };
    };

    const pastedStorage = context.globalStorageUri.fsPath;
    void (async () => {
        try {
            const days = Math.max(0, Number(transcriptSetting<number>('retentionDays')) || 0);
            const removed = await prunePastedImages(pastedStorage, days);
            if (removed > 0) logger.log(`붙여넣은 이미지 정리 — 보존 기간(${days}일)이 지난 ${removed}개를 지웠다`);
        } catch (e) {
            logger.log(`붙여넣은 이미지 정리 실패(기능은 계속): ${e instanceof Error ? e.message : String(e)}`);
        }
    })();

    const settingsProvider = new SettingsViewProvider(
        context, () => manager?.control()?.wsClient, credentials, effectiveSettings);

    const skillActions = new SkillActions({
        scheduleSync: () => { for (const s of manager.list()) s.skillsState.scheduleSync(); },
        currentLimits: () => manager.control()!.skillsState.currentLimits(),
    }, (m) => logger.log(m));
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

    const leaseBeacon = new LeaseBeacon((m) => logger.log(m));
    await Promise.race([leaseBeacon.start(), new Promise<void>((r) => setTimeout(r, 2000))]);
    const beaconProber = new BeaconProber();
    const manager: SessionManager = new SessionManager({
        env: {
            context, wsUrl, serverUrl, token, credentials, effectiveSettings,
            log: (m) => logger.log(m),
            store: new SdkTranscriptStore(path.join(context.globalStorageUri.fsPath, 'transcripts'), Date.now, {
                endpoint: () => leaseBeacon.endpoint(),
                probe: (e) => beaconProber.probe(e),
                isEndpoint: (v): v is string => isBeaconEndpoint(v),
            }),
            promptHistory: new PromptHistory(context.workspaceState),
            workspace, pastedStorage, statusBar,
            clientVersion: String(context.extension?.packageJSON?.version || ''),
            refreshPolicy, transcriptSettings,
            multi: MULTI_TAB_ENABLED,
        },
        openTabs: new OpenTabs(context.workspaceState, () => randomUUID()),
        cap: chatSessionCap(),
        multi: MULTI_TAB_ENABLED,
        settings: settingsProvider,
        updateNotifier,
        runSkillAction,
        showConversations: () => { void vscode.commands.executeCommand('gtas.showConversations'); },
        openSettings: () => { void vscode.commands.executeCommand('gtas.openSettingsView'); },
    });
    void vscode.commands.executeCommand('setContext', 'gtas.conversationListEnabled', CONVERSATION_LIST_ENABLED);
    void vscode.commands.executeCommand('setContext', 'gtas.multiTabEnabled', MULTI_TAB_ENABLED);

    await manager.startup();
    void manager.prune();
    const transcriptPruneTimer = setInterval(() => { void manager.prune(); }, 6 * 3600 * 1000);
    context.subscriptions.push(
        { dispose: () => clearInterval(transcriptPruneTimer) },
        { dispose: () => { for (const s of manager.list()) s.releaseTimers(); } },
    );
    shutdownTranscript = () => manager.shutdown().finally(() => leaseBeacon.dispose());

    async function showConversationList(): Promise<void> {
        if (!CONVERSATION_LIST_ENABLED) return;
        const session = manager.active();
        if (!session) return;
        const { chatController, transcriptSync, wsClient } = session;
        if (session.isRunning() || transcriptSync.isRestoring()) {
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
        if (session.isRunning() || transcriptSync.isRestoring()) {
            vscode.window.showInformationMessage('DeepAssist: 실행 중인 작업이 있어 대화를 바꾸지 않았습니다.');
            return;
        }
        if (picked.item && !picked.item.resumable) {
            vscode.window.showInformationMessage(`DeepAssist: 이 대화는 이어갈 수 없습니다 — ${picked.item.why}`);
            return;
        }
        chatController.setSwitching(true);
        session.clearChanges();
        await session.screenPersister.flush();
        await transcriptSync.waitForCommit(3000);
        if (picked.fresh) {
            logger.log('대화 목록 — 새 대화 시작(지금 대화는 보관)');
            transcriptSync.onRefresh('keep');
            chatController.replaceScreen(null, '');
            session.setTitle('');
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
            session.setTitle(r.title || it.title);
            void manager.reveal(session);
        }
        wsClient.sendSessionReset();
        wsClient.manualReconnect();
    }

    const chatPanelProvider = new ChatPanelProvider(context, manager, (m) => logger.log(m));
    manager.setPanels(chatPanelProvider);

    context.subscriptions.push(
        vscode.window.registerWebviewViewProvider(
            SettingsViewProvider.viewType,
            settingsProvider,
            { webviewOptions: { retainContextWhenHidden: true } },
        ),
        vscode.window.registerWebviewPanelSerializer(ChatPanelProvider.viewType, chatPanelProvider),
        registerChangeDocs(),
        vscode.window.tabGroups.onDidChangeTabs(() => manager.reconcileOrphans()),
    );

    const noteSkillsDir = () => {
        const why = skillsDirProblem(vscode.workspace.getConfiguration('gtas').get<string>('skillsDir', ''));
        logger.log(why ? `⚠ ${why}` : `내 스킬 폴더: ${skillsDir()}`);
    };
    noteSkillsDir();
    void skillActions.watch();
    context.subscriptions.push(
        skillActions,
        vscode.workspace.onDidSaveTextDocument((d) => skillActions.onSaved(d)),
        vscode.workspace.onDidChangeConfiguration((e) => {
            if (e.affectsConfiguration('gtas.transcript.onRefresh')) manager.refreshTabInfo();
            if (e.affectsConfiguration('gtas.skillsDir')) {
                noteSkillsDir();
                void skillActions.watch();
                for (const s of manager.list()) void s.skillsState.syncNow();
            }
        }),
        vscode.commands.registerCommand('gtas.newSkill', () => runSkillAction('new')),
        vscode.commands.registerCommand('gtas.importSkill', () => runSkillAction('import')),
        vscode.commands.registerCommand('gtas.openSkillsFolder', () => runSkillAction('open_folder')),
    );

    context.subscriptions.push(
        vscode.commands.registerCommand('gtas.showConversations', () => showConversationList()),
        vscode.commands.registerCommand('gtas.deleteTranscripts', async () => {
            const ok = await vscode.window.showWarningMessage(
                'DeepAssist가 이 PC에 저장한 대화 기록을 모두 삭제할까요? 되돌릴 수 없습니다.',
                { modal: true }, '삭제');
            if (ok !== '삭제') return;
            const n = await manager.deleteAll();
            vscode.window.showInformationMessage(`DeepAssist: 저장된 대화 기록 ${n ?? 0}개를 삭제했습니다.`);
        }),
        vscode.commands.registerCommand('gtas.sendPrompt', async () => {
            await manager.reveal();
            manager.active()?.chatController.focusInput();
        }),
        vscode.commands.registerCommand('gtas.openChatInEditor', () => manager.reveal()),
        vscode.commands.registerCommand('gtas.newChatTab', () => {
            if (!MULTI_TAB_ENABLED) return manager.reveal();
            manager.newTab(manager.active());
        }),
        vscode.commands.registerCommand('gtas.showHistory', () => {
            if (!MULTI_TAB_ENABLED) return manager.reveal();
            return manager.showHistory();
        }),
        vscode.commands.registerCommand('gtas.showOpenChats', () => {
            if (manager.count() <= 1) return manager.reveal();
            return manager.showOpenChats();
        }),
        vscode.commands.registerCommand('gtas.stop', () => manager.active()?.stop()),
        vscode.commands.registerCommand('gtas.switchApp', async () => {
            const chatController = manager.active()?.chatController;
            if (!chatController) return;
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
                const session = manager.active();
                if (!session) return;
                const chatController = session.chatController;
                if (uris && uris.length > 0) {
                    const paths = uris
                        .filter((u) => u.scheme === 'file')
                        .map((u) => u.fsPath);
                    if (paths.length > 0) {
                        chatController.attachPaths(paths);
                        void manager.reveal(session);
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
                    void manager.reveal(session);
                    return;
                }

                chatController.attachPaths([targetUri.fsPath]);
                void manager.reveal(session);
            },
        ),
    );


    if (!context.globalState.get<boolean>(CHAT_AUTO_OPENED_FLAG)) {
        if (!hasChatTab()) void manager.reveal(undefined, { preserveFocus: true });
        void context.globalState.update(CHAT_AUTO_OPENED_FLAG, true);
    }
    manager.reconcileOrphans();

    try {
        manager.setIdentity(await resolveIdentity(context, logger, wsUrl || serverUrl));
    } catch (e: any) {
        logger.log(`⚠️ 신원 해석 실패 — 신원 미보고로 접속합니다: ${e?.message || e}`);
    }

    try {
        await manager.allowConnect();
        logger.log('DeepAssist Server 연결 성공');
    } catch (e: any) {
        logger.log(`DeepAssist Server 연결 실패: ${e.message}`);
        vscode.window.showWarningMessage(
            `DeepAssist 서버 연결 실패. Settings에서 서버 주소를 확인하세요. (${e.message})`,
        );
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

/** 종료 — 모든 세션의 화면 사본을 마저 쓰고 창 간 잠금을 푼다(Phase 3). 병렬로 돌리고 예산은 합쳐서 4초다. */
export function deactivate(): Promise<void> | undefined {
    if (!shutdownTranscript) return undefined;
    const done = shutdownTranscript().catch(() => { });
    return Promise.race([done, new Promise<void>((r) => setTimeout(r, 4000))]);
}
