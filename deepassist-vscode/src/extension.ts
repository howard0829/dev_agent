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
    // 우선순위: VSCode 설정 gtas.serverUrl → 환경변수 GTAS_SERVER_URL → 빌드 주입 기본값.
    // Settings webview의 서버 URL 입력란이 숨겨져 있으므로, 외부 배포 환경에서는
    // GTAS_SERVER_URL 환경변수로 설정하거나 settings.json에 직접 기재한다.
    //
    // ⚠ 기본값을 **소스에 하드코딩하지 않는다.** 배포 대상 서버 IP는 리포의 `.env(.sample)`
    //   (GTAS_SERVER_URL)에 두고 `build_client.sh` → esbuild define으로 빌드 시점에 굽는다.
    //   확장은 서버와 **다른 머신**에서 돌아 `.env`를 런타임에 읽을 수 없기 때문이다.
    //   여기에 되돌려 적으면 주소가 두 곳으로 갈라져, 서버를 옮길 때 한쪽만 고치게 된다.
    //   `.env`에 값이 없으면 빈 문자열로 주입되고, 그 경우 사용자가 설정으로 지정해야 한다.
    const cfgServerUrl = (config.get<string>('serverUrl', '') || '').trim();
    const envServerUrl = (process.env.GTAS_SERVER_URL || '').trim();
    const bakedServerUrl = (typeof __DEFAULT_SERVER_URL__ === 'string'
        ? __DEFAULT_SERVER_URL__ : '').trim();
    const serverUrl = cfgServerUrl || envServerUrl || bakedServerUrl;
    // ⚠ **어느 출처가 이겼는지**를 반드시 남긴다. 예전엔 세 경로 중 무엇이 쓰였는지 로그에도
    //   UI에도 흔적이 없어, `.env`를 새 주소로 고쳐 재빌드해도 settings.json에 남은 옛 값이
    //   계속 1순위로 이기는 상태를 아무도 판별하지 못했다(2026-08-27 실사고). 값만 찍으면
    //   같은 일이 반복된다 — 출처가 있어야 "어디를 고쳐야 하는가"가 즉시 나온다.
    const serverUrlSource = cfgServerUrl ? '설정 gtas.serverUrl'
        : envServerUrl ? '환경변수 GTAS_SERVER_URL'
            : bakedServerUrl ? '빌드 주입값(.env GTAS_SERVER_URL)'
                : '없음';

    const auth = new AuthManager(context);
    const token = await auth.ensureAuthenticated(serverUrl);

    // API Key는 OS 키체인에 둔다(평문 settings.json 금지). sendPrompt가 동기 경로라
    // **여기서 미리 로드해 캐시**해야 한다 — 구 gtas.apiKey 이관도 이 시점에 일어난다.
    const credentials = new CredentialStore(context);
    context.subscriptions.push(credentials);

    // 세 경로(설정·환경변수·빌드 주입)가 `/ws` 유무를 제각각으로 줄 수 있어 여기서 한 번만
    // 정규화한다 — 예전엔 설정값에만 `/ws`를 붙이고 기본값은 이미 붙은 채로 들어와 둘의
    // 형식이 달랐다. 끝의 슬래시·중복 `/ws`를 떼고 다시 붙인다.
    const wsUrl = serverUrl
        ? `${serverUrl.replace(/\/+$/, '').replace(/\/ws$/, '')}/ws`
        : '';
    if (!wsUrl) {
        // 기본값 없이 빌드된 vsix — 여기서 알리지 않으면 사용자는 "연결 안 됨"만 보고
        // 무엇을 해야 하는지 알 수 없다(빈 URL로 조용히 재연결만 반복한다).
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

    // 설정 실효값의 단일 출처 — WSClient(조회)와 SettingsViewProvider(저장)가 **같은
    // 인스턴스**를 공유해야 한다. settings.json 쓰기가 실패해도(사용자 파일의 JSON 문법
    // 오류 등) 이번 창에서는 사용자가 고른 값으로 동작한다 — 2026-08-11 실사고 참조.
    const effectiveSettings = new EffectiveSettings('gtas');
    const wsClient = new WSClient(wsUrl, token, credentials, effectiveSettings);

    // VSCode 워크스페이스 폴더가 없으면 ~/gtas_workspace로 폴백 (자동 생성).
    // 도구 실행과 user_message.workspace 둘 다 같은 경로를 사용하도록 보장.
    const workspace = resolveWorkspace();
    const toolExecutor = new ToolExecutor(workspace);

    const logger = new OutputChannelLogger('DeepAssist');
    const statusBar = new GtasStatusBar();
    context.subscriptions.push(statusBar, logger);

    // 실효 서버 주소를 로그와 상태바 툴팁 양쪽에 노출한다 — 출력 채널을 열지 않아도
    // "지금 어디로 붙고 있는가"가 보여야 옛 주소로 붙는 상황을 사용자가 스스로 알아챈다.
    logger.log(`서버 URL: ${wsUrl || '(미설정)'} — 출처: ${serverUrlSource}`);
    statusBar.setServerInfo(wsUrl, serverUrlSource);
    // 전송 실패·재전송처럼 **사용자가 알아야 하는** WS 사건을 출력 채널로 끌어낸다.
    // 없으면 tool_result 유실이 console에만 남아 아무도 못 본다.
    wsClient.setLogger(logger);

    // 확장 자동 업데이트 판정기. 서버 주소를 그대로 받는다 — 다운로드 호스트는 **지금 붙어
    // 있는 서버**에서만 파생한다(매니페스트가 임의 호스트로 유도하지 못하게).
    // 넷째 인자는 **리로드를 제안해도 되는가**의 판정자다 — 턴이 도는 동안 리로드하면
    // WS가 끊겨 그 턴이 서버에서 취소된다(ADR-0007).
    const updateNotifier = new UpdateNotifier(
        context, logger, wsUrl || serverUrl, () => statusBar.isRunning());

    // ⚠ 순서 주의: credentials.load()가 `gtas.llmProvider`를 근거로 구 단일 키를 그 프로바이더
    //    칸으로 이관한다. 프로바이더 값을 건드리는 마이그레이션보다 **먼저** 돌아야 한다.
    effectiveSettings.setLogger(logger);   // 오버레이 발생/해제를 로그로 남긴다
    await credentials.load(logger);
    await migrateLegacySettings(context, logger);
    await migrateToProviderScopedSettings(context, logger);

    // ── 세션 기록(트랜스크립트) 클라 보존 — docs/design/client-owned-transcript.html ──
    // 서버가 복제해 보내는 SDK 세션 기록을 확장 전역 저장소에 둔다(D11 — 워크스페이스에 두면 git
    // 작업 트리를 오염시킨다). 재접속하면 그 기록을 올려 이전 대화를 복원하고(Phase 2), 중단된
    // 턴이면 안전장치(D17)를 통과할 때 이어가기 메시지를 스스로 보낸다(D14).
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
        // VSCode를 다시 열어도 이어가기(Phase 3) — 이 워크스페이스의 활성 대화를 기억한다.
        pointer: {
            get: () => context.workspaceState.get<string>(ACTIVE_CONVERSATION_KEY),
            set: (id) => { void context.workspaceState.update(ACTIVE_CONVERSATION_KEY, id); },
        },
        // 다른 창이 이 대화를 가져갔다 — 서버 세션을 새로 시작해 "새 대화로 처리"를 사실로 만든다.
        onLeaseLost: () => { wsClient.manualReconnect(); },
        // 새로고침한 대화를 지울지 남길지(D16 · Phase 4). 기본은 삭제다.
        refreshPolicy: () => refreshPolicy(),
        // 새 대화의 화면 사본이 어디서부터인지 — 맥락을 잃기 전 대화의 턴을 그 대화의 화면으로 남기지 않게.
        screenTurn: () => chatController.currentTurnId(),
    });
    /**
     * 세션 기록 호출은 기존 단계보다 **앞에** 놓인 곳이 있다(session_init 전달 · 상태 표시줄 · 도구 회수 앞).
     * 지금은 던지지 않지만, 던지면 뒤의 기존 단계(입력창 풀기 · 끊김 시 도구 회수)가 건너뛰어진다 — 부가 기능의
     * 실패가 본 기능을 막지 않게 여기서 가둔다. 실패는 로그에 남긴다(삼키지 않는다).
     */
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
    // 보존 정책(마지막 갱신 후 3일 · 총량) — 기동 시(아래 되찾기 뒤)와 6시간마다.
    const transcriptPruneTimer = setInterval(() => { void transcriptSync.prune(); }, 6 * 3600 * 1000);
    context.subscriptions.push({ dispose: () => clearInterval(transcriptPruneTimer) });

    // ── 채팅 컨트롤러 + panel ──
    const chatController = new ChatController(
        wsClient,
        () => statusBar.setRunning('실행 중'),
        (action, filepath, extra) => handleModifiedFileAction(action, filepath, workspace, toolExecutor, wsClient, chatController, extra),
        () => {
            // 새로고침: UI는 webview에서 이미 clearMessages()로 비웠음. 서버 세션 리셋 →
            // WebSocket 재연결. 리셋 메시지가 close 전에 서버에 도달하지 못해도 새 연결은
            // 새 session_id를 발급받으므로 안전 (구 세션은 서버 TTL로 정리).
            logger.log('새로고침 — UI 초기화 + 서버 세션 리셋 + 재연결');
            void (async () => {
                // 보관 정책이면 직전 턴의 마지막 commit을 받고 리셋한다 — 서버의 리셋은 진행 중인 마지막 동기화와
                // commit을 버린다(그 대화를 지웠다고 본다). 턴이 끝나거나 중지된 직후 누르면 보관한 대화가 마지막
                // 바이트를 잃었다(2026-10-11 검증). 기다리는 동안은 전환 중 표시로 전송을 막는다 — 그 사이 보낸
                // 메시지는 옛 세션으로 간다. 다음 session_init이 푼다. 턴이 도는 중이면 그 턴은 어차피 끊긴다.
                if (refreshPolicy() === 'keep' && !statusBar.isRunning()) {
                    chatController.setSwitching(true);
                    await transcriptSync.waitForCommit(3000);
                }
                transcriptSync.onRefresh();      // 정책대로 지우거나 목록에 남긴다(D16 · P4-6)
                wsClient.sendSessionReset();
                wsClient.manualReconnect();
            })();
        },
        () => vscode.commands.executeCommand('gtas.openSettingsView'),
        // 사용자 응답이 필요한 요청이 왔는데 채팅 탭이 닫혀 있다 — 열지 않으면 요청이 아무에게도
        // 보이지 않은 채 서버 타임아웃까지 매달린다. 사용자가 시킨 것이 아니므로 포커스는 두고 연다.
        () => { void chatPanelProvider.reveal({ preserveFocus: true }); },
        (m) => logger.log(m),
    );

    chatController.setTurnCounter(transcriptSync);
    chatController.onShowConversations(() => { void vscode.commands.executeCommand('gtas.showConversations'); });
    // 팔레트 노출은 package.json menus.commandPalette의 when 절이 이 키를 본다.
    void vscode.commands.executeCommand('setContext', 'gtas.conversationListEnabled', CONVERSATION_LIST_ENABLED);
    // 보관 정책의 새로고침 — 버퍼를 비우기 직전의 화면을 그 대화에 남긴다(Phase 4).
    chatController.onBeforeReset((screen) => {
        if (refreshPolicy() === 'keep') transcriptSync.archiveScreen(screen());
    });

    /**
     * 대화 목록(Phase 4, 설계 §27). 고른 대화로 바꾸거나 지금 대화를 남긴 채 새로 시작한다.
     * ⚠ 턴이 도는 중·복원 중에는 열지 않는다 — 전환은 서버 세션을 새로 맺으므로(재연결) 도는 턴이 죽는다.
     * ⚠ 전환·새 대화 모두 **서버 세션을 새로 맺는다**(세션 리셋 + 재연결 — 새로고침과 같은 길). 그래야 새 session_init이
     *   고른 대화를 Phase 2 복원으로 되살리고, 새 대화는 이전 맥락을 갖지 않는다.
     */
    async function showConversationList(): Promise<void> {
        if (!CONVERSATION_LIST_ENABLED) return;                              // UI 진입점 꺼짐(features.ts) — 기능 코드는 그대로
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
                    // 저장된 대화가 없으면(보존 꺼짐·서버가 동기화를 알리지 않음) 남길 것도 없다 — 사실대로 적는다.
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
        qp.ignoreFocusOut = true;                   // 삭제 확인 창이 떠도 목록을 닫지 않는다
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
        if (picked.item?.current) return;                                     // 지금 대화 — 할 일이 없다
        if (statusBar.isRunning() || transcriptSync.isRestoring()) {          // 목록을 보는 사이 시작했다
            vscode.window.showInformationMessage('DeepAssist: 실행 중인 작업이 있어 대화를 바꾸지 않았습니다.');
            return;
        }
        if (picked.item && !picked.item.resumable) {
            vscode.window.showInformationMessage(`DeepAssist: 이 대화는 이어갈 수 없습니다 — ${picked.item.why}`);
            return;
        }
        // 여기서부터 새 session_init까지 전송을 막는다 — 그 사이 메시지는 이전 대화의 턴으로 나갔다가 재연결에 죽는다.
        chatController.setSwitching(true);
        // 지금 대화의 화면 사본을 마저 쓰고, 서버가 보낼 마지막 commit을 잠깐 기다린다(세션 리셋이 그 정리를 끊는다).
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
        // 서버 세션을 새로 맺는다 — 새로고침과 같은 길.
        wsClient.sendSessionReset();
        wsClient.manualReconnect();
    }

    // ── 재시작 후 이어가기 (Phase 3, 설계 client-owned-transcript §24) ──
    // ⚠ 채팅 패널(serializer)을 등록하기 **전에** — 복원된 탭이 ready로 리플레이를 받기 전에 버퍼가 차 있어야
    //   한다. 되찾은 대화의 맥락은 연결 뒤 session_init에서 Phase 2 복원이 되살린다.
    const screenPersister = new ScreenPersister({
        source: chatController.screenSource(),
        canSave: () => transcriptSync.canSaveScreen(),
        save: (part) => transcriptSync.saveScreen(part),
        log: (m) => logger.log(m),
    });
    chatController.onTranscriptChange(() => screenPersister.schedule());
    // 되찾기를 정리보다 **먼저** — 기동이 보존 정리(디렉토리 순회)를 기다리지 않는다. 되찾기가 보존 기간을 직접 본다.
    const adopted = await transcriptSync.adopt();
    void transcriptSync.prune();
    if (adopted?.screen) {
        // ⚠ 화면 사본은 디스크에서 온 데이터다 — 되살리기가 던지면 activate 전체(명령·패널·연결)가 죽는다.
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
        clearInterval(leaseTimer);                  // 푼 잠금을 갱신 타이머가 다시 쓰지 않게
        transcriptSync.stopWaiting();               // 화면 저장이 복원 대기(최대 60초) 뒤에 줄 서지 않게
        await screenPersister.dispose();
        await transcriptSync.dispose();
    };
    const chatPanelProvider = new ChatPanelProvider(context, chatController, (m) => logger.log(m));
    const settingsProvider = new SettingsViewProvider(context, wsClient, credentials, effectiveSettings);

    // webviewOptions.retainContextWhenHidden — 사용자가 Settings 뷰를 다른 위치(panel,
    // secondary sidebar)로 끌어다 놓을 때 webview의 DOM/JS 상태를 유지한다. VSCode는 view를
    // 옮길 때 일시적으로 hidden 상태를 거치는데, 이 옵션이 없으면 매번 webview가 재생성된다.
    context.subscriptions.push(
        vscode.window.registerWebviewViewProvider(
            SettingsViewProvider.viewType,
            settingsProvider,
            { webviewOptions: { retainContextWhenHidden: true } },
        ),
        vscode.window.registerWebviewPanelSerializer(ChatPanelProvider.viewType, chatPanelProvider),
    );

    // ── 내 스킬(skills-ui.html §06 · §10) — PC 폴더 원본 → 서버 세션 사본 ──
    // 상태는 SkillsState 하나가 소유하고(연결 단위 광고 · seq · 이 연결의 결과), 설정 패널에 알린다. 채팅 webview는
    // 서버 결과를 그대로 받는다. 서버가 광고하지 않으면(구 서버 · 내 스킬 꺼짐) 아무것도 보내지 않는다.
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
    // 쓰지 않은 설정값은 로그에 남긴다 — 원격 창에는 로컬 PC의 값이 새어 들어올 수 있다(resolveSkillsDir 주석).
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
    // 서버 결과 — 오래된 것(마지막으로 보낸 seq보다 작은 것)은 SkillsState가 버리고, 받아들인 것만 채팅에 전달한다.
    wsClient.on('skills_sync_result', (msg) => {
        if (skillsState.onSyncResult(msg.payload || {})) chatController.postMessage(msg);
    });

    // ── 서버 → 클라이언트 핸들러 ──

    wsClient.on('tool_request', async (msg) => {
        const requestId: string = msg.payload.id;
        const toolName: string = msg.payload.tool_name || '';
        // 장시간 도구는 25s 간격 heartbeat로 서버 bridge timeout 연장.
        // Bash/RunInTerminal은 빌드 등 분 단위 작업 가능. GetDiagnostics/Glob/Grep도
        // 대형 코드베이스에서 길어질 수 있어 포함. Read/Write/Edit 등 즉답 도구는 제외.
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
        wsClient.send('tool_result', requestId, result);
        if (['Write', 'Edit'].includes(msg.payload.tool_name) && msg.payload.arguments?.file_path) {
            try {
                const uri = vscode.Uri.file(
                    path.resolve(workspace, msg.payload.arguments.file_path)
                );
                // 채팅 탭이 열려 있으면 그 그룹을 피해 열고, 그 경우에만 포커스를 뺏지
                // 않는다(턴 중 커서 유지). 탭이 없으면 종전과 동일 — openEditedFile 주석.
                await openEditedFile(uri);
            } catch (_) { /* 무시 */ }
        }
    });

    // 서버가 이 위임 왕복을 포기했다(턴 종료·중지·정산 유예 초과). 아무도 읽지 않을 빌드/검색을
    // 사용자 PC가 끝까지 돌리지 않도록 중단한다. 결과는 그대로 보내 서버가 부수효과만 흡수한다.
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
    // 도구 실행 시작 — webview가 인자와 함께 pending 카드를 세운다(완료는 tool_call_update).
    wsClient.on('tool_call_start' as any, (msg) => chatController.postMessage(msg));
    wsClient.on('tool_call_update', (msg) => chatController.postMessage(msg));
    // 서브에이전트(Agent 도구) 라이프사이클 — webview가 '실행 중 에이전트' 라이브 패널에 렌더.
    wsClient.on('agent_activity' as any, (msg) => chatController.postMessage(msg));
    wsClient.on('finding_added', (msg) => chatController.postMessage(msg));
    wsClient.on('phase_enter' as any, (msg) => chatController.postMessage(msg));
    wsClient.on('phase_exit' as any, (msg) => chatController.postMessage(msg));
    // 도구 호출 직후 즉시 발송된 unified diff. webview가 누적해 카드 펼침 영역에 사용.
    wsClient.on('modified_file_diff' as any, (msg) => chatController.postMessage(msg));
    // Plan Mode 승인 요청. webview가 Approval Card 렌더 → 응답을 wsClient로 송신.
    wsClient.on('approval_request' as any, (msg) => chatController.postMessage(msg));
    // 승인 게이트 해소 통지(현상 5) — timeout 자동승인·오류 폴백 포함. webview가 카드를 닫음.
    wsClient.on('approval_resolved' as any, (msg) => chatController.postMessage(msg));
    // AskUser 질문. webview가 Clarification Card 렌더 → 답변을 wsClient로 송신.
    wsClient.on('clarification_request' as any, (msg) => chatController.postMessage(msg));
    // 실행 중 추가 지시의 상태(mid-turn-steering.html §09) — webview의 칩이 바뀐다. 토스트는 띄우지 않는다(busy와 같은 판단).
    // ⚠ 이 등록이 없으면 버퍼 분류표와 무관하게 webview에 닿지 않는다(라우팅은 타입별 명시 등록이다).
    wsClient.on('steer_status', (msg) => {
        const p = msg.payload || {};
        if (p.state === 'rejected' || p.state === 'dropped') {
            logger.log(`추가 지시 ${p.state}: id=${p.id || '-'} reason=${p.reason || '-'}`);
        }
        chatController.postMessage(msg);
    });

    wsClient.on('agent_complete', (msg) => {
        chatController.postMessage(msg);
        statusBar.setIdle();
        // 끊김 없이 끝났다(정상·중지·오류) — 중단 표시와 자동 이어가기 횟수를 지운다(D17 ①·③).
        safeTranscript('onTurnCompleted', () => transcriptSync.onTurnCompleted());
        // 턴이 끝났다 — 설치는 끝났는데 미뤄 둔 리로드 제안이 있으면 지금 한다.
        void updateNotifier.notifyTurnIdle();
        // git.refresh는 호출하지 않음 — git 저장소 없는 워크스페이스에서 VSCode Git
        // 확장이 "There are no available repositories" 알림을 띄움. SCM 뷰는 파일시스템
        // 감시로 자동 갱신되므로 명시 refresh 불필요.
        // 사용자 정책: 워크스페이스에 status_log_*.txt를 생성하지 않음.
        // 상태 로그는 OutputChannel(View)에만 누적 — 'DeepAssist: Show Logs' 명령으로 확인.
    });

    wsClient.on('session_init', (msg) => {
        chatController.setApps(msg.payload.apps || []);
        // 새 서버 세션 — 이전 대화를 복원하거나(Phase 2), 할 수 없으면 맥락이 초기화됐다고 남긴다.
        // ⚠ `session_init`을 webview에 보내기 **전에** 부른다. 복원이면 여기서 `restoring`을 세우는데,
        //   webview는 `session_init`을 받는 순간 전송을 허용하므로 순서가 뒤집히면 그 사이에 보낸
        //   메시지가 복원보다 먼저 나간다(서버가 late로 복원을 거절한다).
        safeTranscript('onSessionInit', () => transcriptSync.onSessionInit(msg.payload));
        chatController.postMessage(msg);
        // 확장 자동 업데이트 — 서버가 게시한 vsix가 지금 설치본보다 새로우면 알린다.
        // 폴링하지 않는 이유: 접속·재접속마다 이 핸드셰이크가 오므로 그것으로 충분하다(ADR-0008).
        void updateNotifier.handleSessionInit(msg.payload);
        // 설정 패널의 스킬 목록 — providers 게이트 **밖**에서(구 서버 판정은 skills 키의 부재). 던져도 아래를 막지 않는다.
        try { settingsProvider.setSkillsFromServer(msg.payload || {}); }
        catch (e) { logger.log(`설정 패널 스킬 반영 실패: ${e instanceof Error ? e.message : String(e)}`); }
        // 내 스킬 — 광고를 세우고(받으면) 전체 집합을 보낸다. 같은 예외 격리(던져도 아래를 막지 않는다).
        try { skillsState.onSessionInit(msg.payload || {}); }
        catch (e) { logger.log(`내 스킬 동기화 시작 실패: ${e instanceof Error ? e.message : String(e)}`); }
        // session_init.config의 LLM_PROVIDERS + 기본 활성 프로바이더를 설정 webview에 전달
        const cfg = msg.payload.config || {};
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

    // ⚠ `fetch_models`(+구 `fetch_vllm_models`)는 **더 이상 요청하지 않는다.** 모델은 직접
    //    입력하고 유효성은 연결 테스트가 확인한다(ADR-0005 §3 갱신). 서버는 구버전 vsix를
    //    위해 두 메시지를 계속 처리하므로 protocol에는 남아 있다 — 여기서 되살리지 말 것.

    // ⚠ **오류는 채팅에도 남긴다 — 토스트만으로 끝내지 말 것.**
    //    예전엔 여기서 `showErrorMessage`만 띄웠고 webview에는 `case 'error'` 자체가 없어서,
    //    턴이 오류로 끝나면 대화에 아무 흔적이 남지 않았다. 2026-09-03 실사고: SDK↔CLI 스트림이
    //    1MB 프레임 상한에 걸려 턴이 통째로 죽었는데, 사용자에게는 "리뷰가 쓰다 말고 조용히
    //    멈춤"으로 보였다(토스트는 놓치면 끝이고, 스크롤을 올려도 이유가 없다).
    //    서버는 종료 통지(agent_complete)를 반드시 보내지만 그것만으로는 **왜**가 전달되지 않는다.
    wsClient.on('error', (msg) => {
        const p = msg.payload || {};
        const m = p.message || '알 수 없는 에러';
        logger.log(`❌ ${m}${p.code ? ` (code=${p.code})` : ''}`);
        chatController.postMessage(msg);
        safeTranscript('onError', () => transcriptSync.onError(p));   // busy 거절이면 그 턴 번호를 되돌린다
        // 토스트는 **조치가 필요한 오류만**. `busy`는 채팅 줄로 충분하고, 사용자가 응답이
        // 없다고 연타하는 상황에서 토스트가 쌓이면 그것 자체가 방해가 된다.
        if (p.code !== 'busy') vscode.window.showErrorMessage(`DeepAssist: ${m}`);
    });

    wsClient.onConnectionChange((info) => {
        // ⚠ statusBar보다 먼저 — 끊기면 statusBar가 실행 중을 푼다. 실행 중에 끊긴 턴은 세션 기록에
        //   "끊김으로 중단됨"으로 적어야 자동 이어가기 대상이 된다(D17 ①).
        safeTranscript('onConnection', () => transcriptSync.onConnection(info, statusBar.isRunning()));
        statusBar.setConnected(info.connected);
        chatController.notifyConnection(info);
        settingsProvider.setSkillsConnection(info.connected);
        // ⚠ onConnectionChange는 콜백을 하나만 받는다 — 내 스킬도 여기서 알린다(끊기면 광고를 내린다).
        skillsState.onConnection(info.connected);
        // 연결이 끊기면(재연결·서버 종료) 이 세션이 시키던 위임 도구를 전부 중단한다.
        // 끊긴 뒤엔 서버가 tool_cancel을 보낼 수 없으므로 클라가 스스로 회수해야 한다 —
        // 안 하면 결과를 받을 사람이 없는 빌드/검색이 사용자 PC에서 계속 돈다.
        if (!info.connected) {
            const n = toolExecutor.cancelAll();
            if (n > 0) logger.log(`연결 끊김 — 실행 중이던 위임 도구 ${n}건 중단`);
        }
        // 연결 성공 시마다 환경 메타 push (재연결 후 서버 재시작 시도 시도 양쪽 커버)
        //
        // ⚠ 빌드는 **비동기**다 — 셸 감지·인터프리터 실측이 프로세스를 띄우므로 동기로 하면
        //   그동안 확장 호스트가 통째로 멈춘다(타이핑·IntelliSense·다른 확장 포함). 이 콜백은
        //   기동 직후에 불리므로 체감이 크다. 메타가 1~2초 늦게 도착해도 무해하다: 서버는
        //   `user_message` 시점에 읽는다.
        // ⚠ 콜백 자체를 async로 만들지 않는다 — 호출부(notifyState)가 반환값을 버려
        //   미처리 rejection이 된다. 안에서 잡는다.
        if (info.connected) {
            void (async () => {
                try {
                    const meta = await buildWorkspaceMetadata();
                    // 설치된 확장 버전을 함께 보고한다 — 서버 로그에서 구버전 접속을 가린다.
                    // 여기서 붙이는 이유: buildWorkspaceMetadata는 실측 전용이라 확장
                    // 컨텍스트를 모른다(그 함수에 context를 끌어들이지 않는다).
                    meta.client_version = String(context.extension?.packageJSON?.version || '');
                    // 세션 기록 동기화 지원 광고 — 서버는 이 키를 본 뒤에만 조각을 보낸다(설계 §18 P1).
                    meta.transcript = transcriptSync.metadataFields();
                    // 실측을 기다리는 동안 끊겼을 수 있다 — 죽은 소켓에 쏘지 않는다.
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

    // ── 명령 등록 ──
    context.subscriptions.push(
        // 사용자 PC에 보존한 세션 기록(대화 본문·명령 출력이 평문으로 남는다)을 모두 지운다.
        vscode.commands.registerCommand('gtas.showConversations', () => showConversationList()),
        vscode.commands.registerCommand('gtas.deleteTranscripts', async () => {
            const ok = await vscode.window.showWarningMessage(
                'DeepAssist가 이 PC에 저장한 대화 기록을 모두 삭제할까요? 되돌릴 수 없습니다.',
                { modal: true }, '삭제');
            if (ok !== '삭제') return;
            const n = await transcriptSync.deleteAll();
            vscode.window.showInformationMessage(`DeepAssist: 저장된 대화 기록 ${n ?? 0}개를 삭제했습니다.`);
        }),
        // ⚠ 채팅을 여는 경로는 **전부 `chatPanelProvider.reveal()`**이다(이 둘 + 컨텍스트
        //   첨부 + 첫 활성화 + 응답 요청). 다른 방법으로 열지 말 것 — 사이드바 뷰 시절의
        //   focus 명령은 뷰가 없으면 **조용히 무동작**이라 하나만 남아도 화면이 안 뜬다.
        vscode.commands.registerCommand('gtas.sendPrompt', async () => {
            await chatPanelProvider.reveal();
            chatController.focusInput();
        }),
        vscode.commands.registerCommand('gtas.openChatInEditor', () => chatPanelProvider.reveal()),
        vscode.commands.registerCommand('gtas.stop', () => {
            // webview의 중지 버튼과 같은 기록 — 멈춘 턴이 끊김으로 이어지면 자동 이어가기 대상이 되지 않게(D17 ①).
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
        // 컨텍스트 첨부 — explorer 우클릭(uri, uris) + editor 우클릭(uri) 양쪽 수용.
        // editor 우클릭이고 텍스트가 선택되어 있으면 path 대신 *스니펫*으로 첨부 —
        // 선택한 코드 본문을 LLM 프롬프트에 직접 임베드하여 "이 부분 무슨 내용?" 같은
        // 질문에 정확히 답하게 함. explorer 다중 선택은 기존대로 path 첨부.
        vscode.commands.registerCommand(
            'gtas.attachToContext',
            (uri?: vscode.Uri, uris?: vscode.Uri[]) => {
                // 1) explorer 다중 선택 — 그대로 path 첨부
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

                // 2) 단일 uri 또는 활성 에디터
                const editor = vscode.window.activeTextEditor;
                const targetUri = uri || editor?.document?.uri;
                if (!targetUri || targetUri.scheme !== 'file') {
                    vscode.window.showWarningMessage('DeepAssist: 첨부할 파일/폴더를 찾을 수 없습니다.');
                    return;
                }

                // 3) editor 컨텍스트에서 호출됐고 선택 영역이 있으면 → 스니펫 첨부
                const isSameDoc = editor && editor.document.uri.toString() === targetUri.toString();
                if (isSameDoc && editor && !editor.selection.isEmpty) {
                    const sel = editor.selection;
                    const text = editor.document.getText(sel);
                    chatController.attachSnippet({
                        file: targetUri.fsPath,
                        start_line: sel.start.line + 1,  // 1-based
                        end_line: sel.end.line + 1,
                        text,
                    });
                    void chatPanelProvider.reveal();
                    return;
                }

                // 4) 선택 없음 — 단순 path 첨부 (기존 동작)
                chatController.attachPaths([targetUri.fsPath]);
                void chatPanelProvider.reveal();
            },
        ),
    );

    // ── 활성 에디터 자동 추적 제거 ──
    // 활성 파일 자동 첨부는 폐지: 거대/부하 큰 파일이 활성 에디터일 때 매턴 prefetch
    // 재-Read + VSCode 자체 부하가 단일 스레드 확장 호스트를 굶겨 Bash/Read/Glob이
    // 균일 타임아웃 나던 문제(96 KI). 컨텍스트 첨부는 명시적 직접 추가(📎 경로/📋 스니펫)만 유지.

    // ── 워크스페이스 변경 이벤트 발송 (서버 측 도구 캐시 무효화) ──
    // 디바운스 100ms — 자동 저장 multi-file 시 폭발 방지.
    let pendingPaths = new Set<string>();
    let flushTimer: ReturnType<typeof setTimeout> | null = null;
    const flushWorkspaceEvents = () => {
        flushTimer = null;
        for (const p of pendingPaths) {
            wsClient.sendWorkspaceEvent('file_changed', p);
        }
        pendingPaths.clear();
    };
    const queueWorkspaceEvent = (filePath: string) => {
        pendingPaths.add(filePath);
        if (flushTimer === null) {
            flushTimer = setTimeout(flushWorkspaceEvents, 100);
        }
    };
    context.subscriptions.push(
        vscode.workspace.onDidSaveTextDocument((doc) => {
            if (doc.uri.scheme === 'file') queueWorkspaceEvent(doc.uri.fsPath);
        }),
        vscode.workspace.onDidDeleteFiles((e) => {
            for (const f of e.files) {
                if (f.scheme === 'file') wsClient.sendWorkspaceEvent('file_deleted', f.fsPath);
            }
        }),
        vscode.workspace.onDidRenameFiles((e) => {
            // 이름 변경은 양쪽 path를 캐시 무효화 (이전 키 + 새 키)
            for (const r of e.files) {
                if (r.oldUri.scheme === 'file') wsClient.sendWorkspaceEvent('file_deleted', r.oldUri.fsPath);
                if (r.newUri.scheme === 'file') wsClient.sendWorkspaceEvent('file_changed', r.newUri.fsPath);
            }
        }),
    );

    // ── 첫 활성화: 채팅을 한 번 열어 준다 ──
    // 채팅은 에디터 탭에만 있다. 새로 설치한 사용자도, 사이드바에 채팅이 있던 버전에서 올라온
    // 사용자도 **어디서 여는지 모른다** — 한 번 열어 위치를 알려 준다. 닫으면 다시 열지 않는다
    // (매번 열면 탭을 닫은 사용자의 결정을 덮는다). 다시 여는 길은 Settings 뷰 타이틀 버튼 ·
    // 상태바 · 단축키다.
    //
    // ⚠ 판정은 **탭 목록**으로 한다(`hasChatTab`). 윈도우 리로드로 복원되는 탭은 provider가
    //   넘겨받기 전에도 목록에 있어, provider에게 물으면 패널이 하나 더 만들어진다.
    // ⚠ 접속 **전에** 한다 — 아래 신원 조회와 접속은 초 단위로 걸릴 수 있고, 그동안 화면에
    //   아무것도 없으면 설치가 된 것인지 알 수 없다.
    if (!context.globalState.get<boolean>(CHAT_AUTO_OPENED_FLAG)) {
        if (!hasChatTab()) void chatPanelProvider.reveal({ preserveFocus: true });
        void context.globalState.update(CHAT_AUTO_OPENED_FLAG, true);
    }

    // ── 접속 사용자 신원 ──
    // ⚠ **`connect()` 전에** 끝내야 첫 접속부터 헤더에 실린다(소켓 헤더는 열 때 한 번 정해진다).
    //   사번은 `os.userInfo()`라 스폰이 없고, 디렉토리 조회는 캐시가 있으면 즉시다 — 최초 설치
    //   직후 한 번만 왕복(상한 3s)이 있다. 조회(이름·부서)가 실패해도 그대로 접속한다 — 다만
    //   **사번(OS 계정명)이 없으면 서버가 accept 뒤 close(4401)로 거절**하고 자동 재연결도
    //   멈춘다(`ws-client.ts` IDENTITY_REQUIRED_CLOSE_CODE · 서버 DEEPASSIST_REQUIRE_IDENTITY).
    try {
        // ⚠ `wsUrl`을 넘기는 이유: 내부 IP를 **서버로 나가는 경로의 출발지 주소**로 정한다
        //   (인터페이스 목록에서 추측하지 않는다 — `util/identity.ts` `probeLocalIp`).
        wsClient.setIdentity(await resolveIdentity(context, logger, wsUrl || serverUrl));
    } catch (e: any) {
        logger.log(`⚠️ 신원 해석 실패 — 신원 미보고로 접속합니다: ${e?.message || e}`);
    }

    // ── 서버 연결 ──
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
 *         'revert' → 변경 전 콘텐츠로 되돌리고 서버에 USER_REJECT_CHANGE 송신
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
            // 변경 전 콘텐츠로 되돌리기
            if (!toolExecutor) {
                vscode.window.showErrorMessage('되돌리기: ToolExecutor 미초기화');
                return;
            }
            const res = await toolExecutor.revertFile(absPath);
            if (!res.ok) {
                vscode.window.showErrorMessage(`되돌리기 실패: ${res.error || '원인 불명'}`);
                return;
            }
            // 서버에 USER_REJECT_CHANGE 송신 — agent의 다음 turn에 LLM 피드백 주입
            if (wsClient && typeof wsClient.send === 'function') {
                wsClient.send('user_reject_change', '', {
                    files: [absPath],
                    reason: extra?.reason ?? null,
                    timestamp: Date.now() / 1000,
                });
            }
            // webview에 시각 갱신 — 카드를 reverted 상태로 표시
            if (chatController && typeof chatController.postMessage === 'function') {
                chatController.postMessage({
                    type: 'modified_file_reverted' as any,
                    payload: { path: absPath },
                });
            }
            return;
        }
        if (action === 'unrevert') {
            // 되돌리기 취소 — revertFile이 캡처한 변경 후 콘텐츠로 재적용. 로컬 전용
            // (B-3): 서버엔 거부가 그대로 남아 LLM은 다음 턴까지 '거부됨'으로 인지.
            if (!toolExecutor) {
                vscode.window.showErrorMessage('되돌리기 취소: ToolExecutor 미초기화');
                return;
            }
            const res = await toolExecutor.unrevertFile(absPath);
            if (!res.ok) {
                vscode.window.showErrorMessage(`되돌리기 취소 실패: ${res.error || '원인 불명'}`);
                return;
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
            // git 무관 native diff. tool-executor가 메모리에 보관한
            // 변경 전 콘텐츠를 임시 untitled URI로 띄우고 vscode.diff로 비교.
            // cache miss(toolExecutor가 없거나 before-content 부재) 시 일반 열기로 fallback.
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
                    // diff 명령 실패 시 일반 열기로 fallback
                }
            }
            // before-content 없으면 일반 열기
            await showFile(uri, { preview: false });
            return;
        }
        if (action === 'diff') {
            // git.openChange는 파일이 SCM에서 추적될 때 동작
            try {
                // git.openChange는 컬럼 인자가 없어 **활성 그룹**에 연다 — 사용자가 채팅
                // 안의 버튼을 눌렀으면 그 그룹이 활성이라 채팅을 덮는다. 그래서 부르기 전에
                // 활성 그룹을 목표 컬럼으로 옮긴다(채팅 탭이 없으면 focusFileColumn이 무동작).
                await focusFileColumn();
                await vscode.commands.executeCommand('git.openChange', uri);
                return;
            } catch (_) {
                // git이 없거나 staging이 아니면 일반 열기로 fallback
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

    // ① 폐기된 프로바이더별 URL 키. 모든 스코프에서 지운다(워크스페이스 값이 Global을 가린다).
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
                // 워크스페이스 미오픈 등으로 쓰기 불가 — 무시(다음 기동에 다시 시도되지는 않지만
                // 서버가 모르는 키라 남아 있어도 해가 없다).
            }
        }
        removed.push(key);
    }

    // ② 폐기된 프로바이더(Ollama)가 선택돼 있으면 비운다 → 서버 .env 기본값으로 다시 시드된다.
    try {
        const provider = cfg.inspect<string>('llmProvider')?.globalValue;
        if (provider && provider.toLowerCase() === 'ollama') {
            await cfg.update('llmProvider', undefined, vscode.ConfigurationTarget.Global);
            await cfg.update('model', undefined, vscode.ConfigurationTarget.Global);
            removed.push('llmProvider(Ollama)');
        }
    } catch (_) { /* 무시 */ }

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
    } catch (_) { /* 이관 실패해도 아래 삭제는 진행 — 값이 남아 있는 편이 더 해롭다 */ }

    // 폐기된 키를 모든 스코프에서 제거(워크스페이스 값이 Global을 가린다).
    for (const key of ['model', 'baseUrl']) {
        for (const scope of [
            vscode.ConfigurationTarget.Global,
            vscode.ConfigurationTarget.Workspace,
            vscode.ConfigurationTarget.WorkspaceFolder,
        ]) {
            try {
                await cfg.update(key, undefined, scope);
            } catch (_) {
                // 워크스페이스 미오픈 등으로 쓰기 불가 — 무시(서버가 모르는 키라 해가 없다).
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
    // 상한을 둔다 — 종료를 붙잡지 않는다. 못 마치면 마지막 몇 초의 화면만 빠지고(맥락은 서버 복원이 되살린다),
    // 남은 잠금은 다음 기동의 묵은 잠금 판정(주인 프로세스 없음)이 받아낸다.
    const done = shutdownTranscript().catch(() => { /* 종료 경로 */ });
    return Promise.race([done, new Promise<void>((r) => setTimeout(r, 4000))]);
}
